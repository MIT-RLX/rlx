// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `RocmExecutable` — sister to `rlx-cuda::CudaExecutable`.
//!
//! Full IR walk, memory plan, Step emission, and HIP kernel dispatch
//! mirroring `rlx-cuda` with `HipBuffer` / hipBLAS / MIOpen types.

#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::sync::Arc;

use rlx_ir::{Graph, NodeId};

use std::sync::Mutex;

use crate::arena::Arena;
use crate::device::RocmContext;
use crate::hip::HipBuffer;
use crate::hipblas::HipblasContext;
use crate::hipblaslt::HipblasLtContext;
use crate::host_staging::F32HostSlot;
use crate::miopen::MiopenContext;

const MIOPEN_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const HIPBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

mod helpers;
mod step;
mod weight_packs;

pub(crate) use helpers::*;
pub(crate) use step::*;

mod compile;
mod fill;
mod output;
mod run;
mod set;
mod stream_order;

// ── Modes ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompileMode {
    #[default]
    Jit,
    Aot,
}

/// `Stream` (default single-stream dispatch). `Graph` captures the
/// schedule into a hipGraph on first run and replays it on subsequent
/// runs — eliminates per-launch dispatch overhead. `Eager` is a
/// one-shot compile + run + drop helper. `MultiStream(n)` allocates a
/// pool of `n` streams and runs independent elementwise and shape steps on
/// them; the others run in order on the default stream (`stream_order`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecMode {
    #[default]
    Stream,
    Graph,
    Eager,
    MultiStream(usize),
}

// ── RocmExecutable ────────────────────────────────────────────────────

pub struct RocmExecutable {
    pub(crate) ctx: Arc<RocmContext>,
    /// hipBLAS handle bound to the same default stream as `ctx`. Used
    /// for plain matmul (no fused bias/activation); falls back to the
    /// custom kernel when libhipblas isn't available.
    pub(crate) blas: Option<Arc<Mutex<HipblasContext>>>,
    /// hipBLASLt handle for fused matmul + bias + relu/gelu. Falls
    /// back to plain sgemm + matmul_epilogue.cu when unavailable.
    pub(crate) blas_lt: Option<Arc<HipblasLtContext>>,
    /// 4 MiB scratch workspace for hipBLASLt heuristic-selected algos.
    pub(crate) blas_lt_workspace: Option<HipBuffer<u8>>,
    /// MIOpen handle for conv2d. Falls back to the custom direct-conv
    /// kernel when libMIOpen isn't available.
    pub(crate) dnn: Option<Arc<MiopenContext>>,
    /// Scratch workspace for MIOpen-selected conv algorithms (32 MiB
    /// — same shape as rlx-cuda's cuDNN workspace).
    pub(crate) dnn_workspace: Option<HipBuffer<u8>>,
    /// Run 3-D convolutions with f16 input and filter (f32 accumulation and
    /// output), converting at the f32 arena's boundary. See
    /// [`Self::set_conv_f16`].
    pub(crate) conv_f16: bool,
    /// Half scratch for [`Self::conv_f16`]: one conv's input and filter,
    /// sized for the largest at `set_conv_f16`.
    pub(crate) conv_half_scratch: Option<HipBuffer<u16>>,
    /// Byte offset in the f32 arena for GGUF dequant scratch (0 = none).
    pub(crate) dequant_scratch_off: usize,
    pub(crate) graph: Graph,
    pub(crate) arena: Arena,
    pub(crate) schedule: Vec<Step>,
    /// Schedule indices that materialise a static weight pack (`Concat` over
    /// `Param`s — the fused QKV / gate+up weights). Invariant across runs, so
    /// they are launched once and skipped after. See `compile.rs` for the two
    /// conditions that make skipping sound.
    pub(crate) static_once_steps: std::collections::HashSet<usize>,
    /// Whether those steps have run at least once, i.e. the skip is armed.
    /// Cleared by any `set_param*`, or a re-bound weight would never reach the
    /// pack and the GEMM would silently use stale weights.
    pub(crate) static_once_done: bool,
    /// Weights stored as slices of a pack param (`weight_packs`), by name.
    pub(crate) pack_parts: HashMap<String, weight_packs::PackPart>,
    pub(crate) input_offsets: HashMap<String, NodeId>,
    pub(crate) param_offsets: HashMap<String, NodeId>,
    pub(crate) meta_buffers: Vec<HipBuffer<u32>>,
    pub(crate) exec_mode: ExecMode,
    pub(crate) half_act_scratch: Option<HipBuffer<u16>>,
    /// Captured hipGraphExec from `ExecMode::Graph`'s first-run
    /// capture; replayed via `hipGraphLaunch` on subsequent runs.
    pub(crate) captured_graph: Option<crate::hip::HipGraphExec>,
    /// Stream pool for `ExecMode::MultiStream(n)`. Empty otherwise.
    /// Each entry was created via `hipStreamCreate` and gets dropped
    /// when this struct is dropped.
    pub(crate) streams: Vec<crate::hip::HipStream>,
    /// Active-extent hint (PLAN L1). Mirrors rlx-cuda — bypasses
    /// hipGraph capture (recorded at full extent) when set + every
    /// step in the safe set.
    pub(crate) active_extent: Option<(usize, usize)>,
    /// Pinned or pageable host slots for output download.
    pub(crate) output_staging: Vec<F32HostSlot>,
    /// Pinned input staging when `RLX_ROCM_PINNED_IO=1` or graph mode.
    pub(crate) input_staging: HashMap<String, F32HostSlot>,
    /// Persistent KV inputs (host mirror + device upload each run).
    gpu_handles: HashMap<String, Vec<f32>>,
    gpu_handle_feeds: HashMap<String, usize>,
    /// Resident-KV row feeds: `output_index` per `past_k/v` handle. `feed_kv_row`
    /// copies one row (the new token) from that output into the handle in-arena.
    kv_row_feeds: HashMap<String, usize>,
    /// Handles updated in place in the arena by `feed_kv_row` (device D2D) — they
    /// must NOT be re-uploaded from the (now-stale) host mirror in `stage_gpu_handle_inputs`.
    gpu_handle_resident: std::collections::HashSet<String>,
    /// When set, only these output indices (+ feed outputs) are read back from device.
    pending_read_indices: Option<Vec<usize>>,
    /// Graph input names in declaration order (parallel to `input_slots`).
    input_slot_names: Vec<String>,
    /// Graph inputs in declaration order: `(arena_byte_offset, max_f32_elems)`.
    input_slots: Vec<(usize, usize)>,
    /// Host readback layout: `(byte_offset_in_host_arena, f32_elems)` per graph output.
    output_slots: Vec<(usize, usize)>,
    /// Pageable host mirror for `run_slots` / `arena_ptr` (not the GPU arena).
    host_arena: Vec<f32>,
    /// Runtime-mutable RNG policy for in-graph random ops.
    rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    /// Per-MoE-layer GPU residency mask (hot experts). When set, the plain
    /// `GroupedMatmul` step computes the hot (resident) experts on-device and
    /// offloads the cold (non-resident) experts to the host via
    /// `rlx_gpu_host::run_moe_cold_experts_from_arena` — the hot-on-GPU /
    /// cold-on-CPU split. Layer index = (plain-GroupedMatmul ordinal) / 3.
    moe_resident_layers: Option<Vec<std::sync::Arc<[bool]>>>,
    /// Merged (union) residency mask, used when no per-layer table is set.
    moe_resident_merged: Option<std::sync::Arc<[bool]>>,
    /// Per-executable hipBLASLt FP16 weight & tuned heuristic cache.
    #[cfg(feature = "hipblaslt-lt-cache")]
    pub(crate) lt_cache: crate::hipblaslt::LtGemmCache,
}

impl RocmExecutable {
    /// Run this graph's 3-D convolutions reading f16 (half the bytes;
    /// ~1e-3 relative error, as f16 storage gives): each conv converts its
    /// input and filter into a half buffer and `conv3d_cot_h` reads them,
    /// accumulating and writing f32. Ungrouped, at most 27 taps; others stay
    /// f32. Call before the first run.
    pub fn set_conv_f16(&mut self, on: bool) {
        self.conv_f16 = on;
        self.conv_half_scratch = None;
        if !on {
            return;
        }
        let need = self
            .schedule
            .iter()
            .filter_map(|s| match s {
                Step::Conv3d {
                    n,
                    c_in,
                    c_out,
                    d,
                    h,
                    w,
                    kd,
                    kh,
                    kw,
                    groups,
                    ..
                } => Some(
                    (*n * *c_in * *d * *h * *w) as usize
                        + (*c_out * (*c_in / (*groups).max(1)) * *kd * *kh * *kw) as usize,
                ),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if need > 0 {
            self.conv_half_scratch = HipBuffer::<u16>::alloc_zeros(&self.ctx.runtime, need).ok();
        }
    }

    /// Install a per-MoE-layer GPU residency table (hot experts). Enables the
    /// hot-on-GPU / cold-on-CPU split in the plain `GroupedMatmul` step.
    pub fn set_moe_resident_experts_per_layer(&mut self, masks: &[&[bool]]) {
        let _device = crate::device::device_lock();
        self.moe_resident_merged = None;
        self.moe_resident_layers = Some(masks.iter().map(|m| std::sync::Arc::from(*m)).collect());
    }

    /// Install a merged (union) residency mask applied to every MoE layer.
    pub fn set_moe_resident_experts(&mut self, mask: &[bool]) {
        let _device = crate::device::device_lock();
        self.moe_resident_layers = None;
        self.moe_resident_merged = Some(std::sync::Arc::from(mask));
    }

    /// Residency mask for MoE `layer` (per-layer table, else merged, else none).
    fn moe_resident_for_layer(&self, layer: usize) -> Option<std::sync::Arc<[bool]>> {
        if let Some(layers) = self.moe_resident_layers.as_ref() {
            return layers.get(layer).cloned();
        }
        self.moe_resident_merged.clone()
    }

    pub fn set_rng(&mut self, rng: rlx_ir::RngOptions) {
        // A captured hipGraph bakes the Philox seed / backend into kernel args,
        // so a policy change must drop (and destroy) the capture: the next run
        // re-captures or falls back to eager under the new policy, matching
        // eager dispatch which re-reads the policy every run.
        let changed = *self.rng.read().expect("rng lock") != rng;
        if changed {
            if let Some(g) = self.captured_graph.take() {
                // SAFETY: `g` is a live hipGraphExec captured by this
                // executable; destroy it before dropping the handle (mirrors
                // `Drop`).
                unsafe {
                    let _ = (self.ctx.runtime.hip_graph_exec_destroy)(g);
                }
            }
        }
        *self.rng.write().expect("rng lock") = rng;
    }

    pub fn rng(&self) -> rlx_ir::RngOptions {
        *self.rng.read().expect("rng lock")
    }
}

impl Drop for RocmExecutable {
    fn drop(&mut self) {
        unsafe {
            if let Some(g) = self.captured_graph.take() {
                let _ = (self.ctx.runtime.hip_graph_exec_destroy)(g);
            }
            for s in self.streams.drain(..) {
                let _ = (self.ctx.runtime.hip_stream_destroy)(s);
            }
        }
    }
}

impl RocmExecutable {
    /// One-shot eager run.
    pub fn eager(graph: Graph, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        let mut exec = Self::compile_with(graph, CompileMode::Jit, ExecMode::Eager);
        exec.run(inputs)
    }

    /// Host buffer base for reading outputs after [`Self::run_slots`].
    /// Offsets in the returned slot pairs are **byte** offsets into this buffer.
    pub fn arena_ptr(&self) -> *const u8 {
        self.host_arena.as_ptr() as *const u8
    }

    pub(crate) fn upload_slot_inputs(&mut self, inputs: &[&[f32]]) {
        let rt = &self.ctx.runtime;
        let arena_base = self.arena.buffer.ptr;
        for (i, data) in inputs.iter().enumerate() {
            let Some(&(byte_off, max_elems)) = self.input_slots.get(i) else {
                break;
            };
            let off_f32 = byte_off / 4;
            let len = data.len().min(max_elems);
            if len == 0 {
                continue;
            }
            let dst = arena_base + (off_f32 as u64) * 4;
            if let Some(name) = self.input_slot_names.get(i) {
                if let Some(host) = self.input_staging.get_mut(name.as_str()) {
                    host.copy_from_host(&data[..len]);
                    host.htod(rt, dst, len)
                        .expect("rlx-rocm: pinned slot input upload failed");
                    continue;
                }
            }
            unsafe {
                let _ = (rt.hip_memcpy_htod)(
                    dst,
                    data.as_ptr() as *const _,
                    len * std::mem::size_of::<f32>(),
                );
            }
        }
    }

    pub(crate) fn pack_host_arena(&mut self) {
        let plan = self.readback_plan();
        for &i in &plan {
            if i >= self.output_staging.len() || i >= self.output_slots.len() {
                continue;
            }
            let (byte_off, n) = self.output_slots[i];
            if n == 0 {
                continue;
            }
            let start = byte_off / 4;
            let end = start + n;
            if end <= self.host_arena.len() {
                self.output_staging[i].copy_into(&mut self.host_arena[start..end]);
            }
        }
    }

    pub(crate) fn all_safe_for_active(&self) -> bool {
        self.schedule.iter().all(|s| s.safe_for_active_extent())
    }

    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        let _device = crate::device::device_lock();
        if !self.input_offsets.contains_key(name) {
            return false;
        }
        // Rebinding re-seeds the handle from host → it is no longer resident-only.
        self.gpu_handle_resident.remove(name);
        self.gpu_handles.insert(name.to_string(), data.to_vec());
        true
    }

    /// Update a slice of a GPU input handle in-place on device and mark it
    /// resident so subsequent runs do not overwrite it from a host mirror.
    pub fn update_gpu_handle_slice(
        &mut self,
        name: &str,
        offset_elems: usize,
        data: &[f32],
    ) -> bool {
        let _device = crate::device::device_lock();
        let Some(&id) = self.input_offsets.get(name) else {
            return false;
        };
        if !self.arena.has(id) {
            return false;
        }
        let cap = self.arena.len_of(id) / 4;
        if offset_elems + data.len() > cap {
            return false;
        }
        let dst_base = self.arena.buffer.ptr + self.arena.offset(id) as u64;
        if !self.gpu_handle_resident.contains(name) {
            if let Some(pending) = self.gpu_handles.get(name)
                && !pending.is_empty()
                && pending.len() <= cap
            {
                let ok = unsafe {
                    (self.ctx.runtime.hip_memcpy_htod)(
                        dst_base,
                        pending.as_ptr() as *const _,
                        std::mem::size_of_val(pending.as_slice()),
                    )
                    .ok()
                    .is_ok()
                };
                if !ok {
                    return false;
                }
            }
            self.gpu_handle_resident.insert(name.to_string());
            self.gpu_handles.insert(name.to_string(), Vec::new());
        }
        if data.is_empty() {
            return true;
        }
        let dst = dst_base + (offset_elems * 4) as u64;
        unsafe {
            (self.ctx.runtime.hip_memcpy_htod)(
                dst,
                data.as_ptr() as *const _,
                std::mem::size_of_val(data),
            )
            .ok()
            .is_ok()
        }
    }

    /// Register a resident-KV row feed (see [`Self::feed_kv_row`]).
    pub fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) {
        self.kv_row_feeds
            .insert(handle_name.to_string(), output_index);
    }

    /// Device-side D2D copy of one KV row (the new token, output row `src_row`) from
    /// each registered decode output into its resident `past_k/v` handle, in the
    /// arena — no host round-trip. Marks the handle resident so
    /// `stage_gpu_handle_inputs` won't re-upload a stale host mirror over it. This
    /// is the ROCm twin of rlx-cuda's `feed_kv_row`.
    pub fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) {
        let _device = crate::device::device_lock();
        if row_elems == 0 {
            return;
        }
        use crate::kernels::*;
        let stream = self.ctx.default_stream;
        let feeds: Vec<(String, usize)> = self
            .kv_row_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in &feeds {
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                continue;
            };
            if *out_idx >= self.graph.outputs.len() {
                continue;
            }
            let out_id = self.graph.outputs[*out_idx];
            if in_id == out_id || !self.arena.has(in_id) || !self.arena.has(out_id) {
                continue;
            }
            let base_out = self.arena.offset(out_id) / 4;
            let base_in = self.arena.offset(in_id) / 4;
            let rel_src = src_row * row_elems;
            let rel_dst = dst_row * row_elems;
            let cap_in = self.arena.len_of(in_id) / 4;
            let cap_out = self.arena.len_of(out_id) / 4;
            if rel_src + row_elems > cap_out || rel_dst + row_elems > cap_in {
                continue;
            }
            let src_off = (base_out + rel_src) as u32;
            let dst_off = (base_in + rel_dst) as u32;
            let n = row_elems as u32;
            let kernel = copy_kernel(&self.ctx);
            let mut arena_ptr = self.arena.buffer.ptr;
            let (grid, block) = dispatch_grid_1d(n, 256);
            crate::launch_kernel!(
                kernel,
                stream,
                (grid, 1, 1),
                (block, 1, 1),
                [&mut arena_ptr, &n, &src_off, &dst_off]
            );
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
    }

    /// Read one `row_inner`-wide row from output `out_idx` of the last run (a D2H of
    /// just that row). Caller must ensure the run has synced.
    pub fn read_output_row(
        &self,
        out_idx: usize,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        let _device = crate::device::device_lock();
        if row_inner == 0 || out_idx >= self.graph.outputs.len() {
            return None;
        }
        let id = self.graph.outputs[out_idx];
        if !self.arena.has(id) {
            return None;
        }
        let cap = self.arena.len_of(id) / 4;
        let rel = row * row_inner;
        if rel + row_inner > cap {
            return None;
        }
        let base = self.arena.offset(id) / 4;
        let off = base + rel;
        let src = self.arena.buffer.ptr + (off as u64) * 4;
        let mut host = vec![0f32; row_inner];
        let bytes = row_inner * 4;
        let ok = unsafe {
            (self.ctx.runtime.hip_memcpy_dtoh)(host.as_mut_ptr() as *mut _, src, bytes)
                .ok()
                .is_ok()
        };
        if ok { Some(host) } else { None }
    }

    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.gpu_handles.contains_key(name)
    }

    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        let _device = crate::device::device_lock();
        // `feed_kv_row` wrote a resident handle in the arena only: its host
        // mirror is empty.
        if self.gpu_handle_resident.contains(name)
            && let Some(&id) = self.input_offsets.get(name)
            && self.arena.has(id)
        {
            let mut host = vec![0f32; self.graph.node(id).shape.num_elements()?];
            let src = self.arena.buffer.ptr + self.arena.offset(id) as u64;
            let bytes = std::mem::size_of_val(host.as_slice());
            let read = unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
                (self.ctx.runtime.hip_memcpy_dtoh)(host.as_mut_ptr() as *mut _, src, bytes).ok()
            };
            return read.is_ok().then_some(host);
        }
        self.gpu_handles.get(name).cloned()
    }

    /// Mark a graph input as device-resident without a host mirror or H2D upload.
    pub fn prepare_resident_gpu_handle(&mut self, name: &str) -> bool {
        let _device = crate::device::device_lock();
        if !self.input_offsets.contains_key(name) {
            return false;
        }
        self.gpu_handle_resident.insert(name.to_string());
        self.gpu_handles.remove(name);
        true
    }

    /// Read one row from a resident GPU input handle without full-tensor D2H.
    pub fn read_gpu_handle_row(
        &self,
        name: &str,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        let _device = crate::device::device_lock();
        if row_inner == 0 {
            return None;
        }
        let &id = self.input_offsets.get(name)?;
        if !self.arena.has(id) {
            return None;
        }
        let cap_f32 = self.arena.len_of(id) / 4;
        let rel = row.checked_mul(row_inner)?;
        if rel + row_inner > cap_f32 {
            return None;
        }
        let base_off = self.arena.offset(id);
        let src = self.arena.buffer.ptr + (base_off + rel * 4) as u64;
        let mut host = vec![0f32; row_inner];
        let ok = unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
            (self.ctx.runtime.hip_memcpy_dtoh)(host.as_mut_ptr() as *mut _, src, row_inner * 4)
                .ok()
                .is_ok()
        };
        ok.then_some(host)
    }

    /// Copy a resident K/V prefix from another executable (bucket rollover).
    pub fn copy_resident_kv_rows_from(
        &mut self,
        src: &Self,
        from_row: usize,
        to_row: usize,
        outgoing_upper: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> bool {
        let _device = crate::device::device_lock();
        if from_row >= to_row || n_layers == 0 || kv_dim == 0 {
            return true;
        }
        let stream = self.ctx.default_stream;
        let need_top = to_row > outgoing_upper;
        let top_global = outgoing_upper;
        if need_top {
            unsafe {
                let _ = (src.ctx.runtime.hip_stream_sync)(src.ctx.default_stream);
            }
        }

        for i in 0..n_layers {
            let k_name = format!("past_k_{i}");
            let v_name = format!("past_v_{i}");
            let Some(&dst_k) = self.input_offsets.get(k_name.as_str()) else {
                return false;
            };
            let Some(&dst_v) = self.input_offsets.get(v_name.as_str()) else {
                return false;
            };
            let Some(&src_k) = src.input_offsets.get(k_name.as_str()) else {
                return false;
            };
            let Some(&src_v) = src.input_offsets.get(v_name.as_str()) else {
                return false;
            };
            if !self.arena.has(dst_k)
                || !self.arena.has(dst_v)
                || !src.arena.has(src_k)
                || !src.arena.has(src_v)
            {
                return false;
            }

            self.gpu_handle_resident.insert(k_name.clone());
            self.gpu_handle_resident.insert(v_name.clone());
            self.gpu_handles.remove(&k_name);
            self.gpu_handles.remove(&v_name);

            let dst_k_base = self.arena.buffer.ptr + self.arena.offset(dst_k) as u64;
            let dst_v_base = self.arena.buffer.ptr + self.arena.offset(dst_v) as u64;
            let src_k_base = src.arena.buffer.ptr + src.arena.offset(src_k) as u64;
            let src_v_base = src.arena.buffer.ptr + src.arena.offset(src_v) as u64;
            let k_out = 1 + 2 * i;
            let v_out = 2 + 2 * i;
            if k_out >= src.graph.outputs.len() || v_out >= src.graph.outputs.len() {
                return false;
            }
            let cap_rows = self.arena.len_of(dst_k) / 4 / kv_dim.max(1);
            if to_row > cap_rows || to_row * kv_dim > self.arena.len_of(dst_v) / 4 {
                return false;
            }

            let copy_end = if need_top {
                top_global.min(to_row)
            } else {
                to_row
            };
            if copy_end > from_row {
                let bytes = (copy_end - from_row) * kv_dim * 4;
                let rel_bytes = (from_row * kv_dim * 4) as u64;
                unsafe {
                    if (self.ctx.runtime.hip_memcpy_dtod)(
                        dst_k_base + rel_bytes,
                        src_k_base + rel_bytes,
                        bytes,
                    )
                    .ok()
                    .is_err()
                        || (self.ctx.runtime.hip_memcpy_dtod)(
                            dst_v_base + rel_bytes,
                            src_v_base + rel_bytes,
                            bytes,
                        )
                        .ok()
                        .is_err()
                    {
                        return false;
                    }
                }
            }

            if need_top && top_global < to_row {
                let Some(host_k) = src.read_output_row(k_out, top_global, kv_dim) else {
                    return false;
                };
                let Some(host_v) = src.read_output_row(v_out, top_global, kv_dim) else {
                    return false;
                };
                let rel_bytes = (top_global * kv_dim * 4) as u64;
                unsafe {
                    if (self.ctx.runtime.hip_memcpy_htod)(
                        dst_k_base + rel_bytes,
                        host_k.as_ptr() as *const _,
                        kv_dim * 4,
                    )
                    .ok()
                    .is_err()
                        || (self.ctx.runtime.hip_memcpy_htod)(
                            dst_v_base + rel_bytes,
                            host_v.as_ptr() as *const _,
                            kv_dim * 4,
                        )
                        .ok()
                        .is_err()
                    {
                        return false;
                    }
                }
            }

            if to_row < cap_rows {
                let tail_bytes = (cap_rows - to_row) * kv_dim * 4;
                let tail_off = (to_row * kv_dim * 4) as u64;
                if self
                    .ctx
                    .runtime
                    .memset_zero(dst_k_base + tail_off, tail_bytes)
                    .is_err()
                    || self
                        .ctx
                        .runtime
                        .memset_zero(dst_v_base + tail_off, tail_bytes)
                        .is_err()
                {
                    return false;
                }
            }
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
        }
        true
    }

    /// D2D copy of a resident KV prefix from another executable (bucket rollover).
    pub fn seed_resident_kv_prefix_from(
        &mut self,
        src: &Self,
        prefix_tokens: usize,
        outgoing_upper: usize,
        kv_dim: usize,
        n_layers: usize,
    ) -> bool {
        self.copy_resident_kv_rows_from(src, 0, prefix_tokens, outgoing_upper, kv_dim, n_layers)
    }

    /// Clone into an independent executable (recompiles from the stored graph).
    pub fn clone_for_cache(&self) -> Self {
        let _device = crate::device::device_lock();
        let mut exe = Self::compile_with_rng(
            self.graph.clone(),
            CompileMode::Jit,
            self.exec_mode,
            self.rng(),
        );
        exe.set_conv_f16(self.conv_f16);
        for k in self.gpu_handles.keys() {
            // What the device holds: a fed handle's host mirror is empty.
            if let Some(v) = self.read_gpu_handle(k) {
                exe.bind_gpu_handle(k, &v);
            }
        }
        for (k, &idx) in &self.gpu_handle_feeds {
            exe.set_gpu_handle_feed(k, idx);
        }
        for (k, &idx) in &self.kv_row_feeds {
            exe.register_kv_row_feed(k, idx);
        }
        exe.set_active_extent(self.active_extent);
        exe.copy_params_from(self);
        exe.moe_resident_layers = self.moe_resident_layers.clone();
        exe.moe_resident_merged = self.moe_resident_merged.clone();
        exe
    }

    /// Copy every param's slot from `src`'s arena: compiling again bakes the
    /// constants, but params were uploaded to `src` alone. Half weights are
    /// read from their f32 slots here, as on rlx-cuda.
    fn copy_params_from(&mut self, src: &Self) {
        for (name, &id) in &self.param_offsets {
            let Some(&from) = src.param_offsets.get(name) else {
                continue;
            };
            if !(self.arena.has(id) && src.arena.has(from)) {
                continue;
            }
            let bytes = self.arena.len_of(id).min(src.arena.len_of(from));
            if bytes == 0 {
                continue;
            }
            unsafe {
                (self.ctx.runtime.hip_memcpy_dtod)(
                    self.arena.buffer.ptr + self.arena.offset(id) as u64,
                    src.arena.buffer.ptr + src.arena.offset(from) as u64,
                    bytes,
                )
                .ok()
                .expect("rlx-rocm: copying a param into the clone failed");
            }
        }
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
        }
    }

    pub(crate) fn readback_plan(&self) -> Vec<usize> {
        let n = self.graph.outputs.len();
        if self.pending_read_indices.is_none() && self.gpu_handle_feeds.is_empty() {
            return (0..n).collect();
        }
        let mut set = std::collections::HashSet::new();
        if let Some(ref want) = self.pending_read_indices {
            set.extend(want.iter().copied());
        } else {
            return (0..n).collect();
        }
        for &idx in self.gpu_handle_feeds.values() {
            set.insert(idx);
        }
        let mut v: Vec<_> = set.into_iter().collect();
        v.sort_unstable();
        v
    }

    pub(crate) fn stage_gpu_handle_inputs(&mut self, inputs: &[(&str, &[f32])]) {
        let arena_base = self.arena.buffer.ptr;
        for (name, data) in &self.gpu_handles {
            if inputs.iter().any(|(n, _)| n == name) {
                continue;
            }
            // Resident handles are updated in place in the arena by `feed_kv_row`;
            // their host mirror is stale (empty) — do NOT re-upload over the device data.
            if self.gpu_handle_resident.contains(name) {
                continue;
            }
            if let Some(&id) = self.input_offsets.get(name.as_str())
                && self.arena.has(id)
            {
                let off_f32 = self.arena.offset(id) / 4;
                let dst = arena_base + (off_f32 as u64) * 4;
                if let Some(host) = self.input_staging.get_mut(name.as_str()) {
                    host.copy_from_host(data);
                    host.htod(&self.ctx.runtime, dst, data.len())
                        .expect("rlx-rocm: gpu handle upload failed");
                } else {
                    unsafe {
                        let _ = (self.ctx.runtime.hip_memcpy_htod)(
                            dst,
                            data.as_ptr() as *const _,
                            std::mem::size_of_val(data.as_slice()),
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn refresh_gpu_handles_from_staging(&mut self, plan: &[usize]) {
        for (name, &out_idx) in &self.gpu_handle_feeds {
            if plan.contains(&out_idx) && out_idx < self.output_staging.len() {
                self.gpu_handles
                    .insert(name.clone(), self.output_staging[out_idx].to_vec());
            }
        }
    }

    pub(crate) fn finalize_outputs(&mut self) -> Vec<Vec<f32>> {
        let plan = self.readback_plan();
        if plan.len() == self.graph.outputs.len() {
            self.fill_output_staging_all();
        } else {
            self.fill_output_staging_indices(&plan);
        }
        self.refresh_gpu_handles_from_staging(&plan);
        self.outputs_from_staging_plan(&plan)
    }

    pub(crate) fn outputs_from_staging_plan(&self, plan: &[usize]) -> Vec<Vec<f32>> {
        if self.pending_read_indices.is_none() && plan.len() == self.graph.outputs.len() {
            return self
                .output_staging
                .iter()
                .map(F32HostSlot::to_vec)
                .collect();
        }
        let want = self.pending_read_indices.as_deref().unwrap_or(plan);
        want.iter()
            .map(|&i| self.output_staging[i].to_vec())
            .collect()
    }
}

/// An f32-element index into the arena, for a step field that is `u32` (the
/// kernels take 32-bit element indices). That covers 16 GiB; a tensor past
/// it would wrap onto another one silently, so refuse instead — large-memory
/// GPUs (H200 141 GB, B200 192 GB, MI300X 192 GB) can hold arenas that big.
pub(crate) fn elem_off_u32(byte_off: usize) -> u32 {
    u32::try_from(byte_off / 4).unwrap_or_else(|_| {
        panic!(
            "{}: a tensor is {:.1} GiB into the arena, past the 16 GiB a 32-bit \
             element index reaches. Split the graph (pipeline / tensor parallel) \
             or keep the weights out of the arena.",
            env!("CARGO_PKG_NAME"),
            byte_off as f64 / (1u64 << 30) as f64
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_offsets_binary() {
        let s = Step::Binary {
            n: 4,
            a_off: 0,
            b_off: 4,
            c_off: 8,
            op: 0,
        };
        let (r, w) = step_offsets(&s);
        assert_eq!(r, vec![0, 4]);
        assert_eq!(w, vec![8]);
    }

    #[test]
    fn step_offsets_matmul_with_bias() {
        let s = Step::Matmul {
            m: 4,
            k: 8,
            n: 4,
            a_off_f32: 10,
            b_off_f32: 20,
            c_off_f32: 30,
            batch: 1,
            a_batch_stride: 0,
            b_batch_stride: 0,
            c_batch_stride: 0,
            has_bias: 1,
            bias_off_f32: 40,
            act_id: 0xFFFF,
        };
        let (r, w) = step_offsets(&s);
        assert_eq!(r, vec![10, 20, 40]);
        assert_eq!(w, vec![30]);
    }

    #[test]
    fn step_offsets_matmul_no_bias() {
        let s = Step::Matmul {
            m: 4,
            k: 8,
            n: 4,
            a_off_f32: 10,
            b_off_f32: 20,
            c_off_f32: 30,
            batch: 1,
            a_batch_stride: 0,
            b_batch_stride: 0,
            c_batch_stride: 0,
            has_bias: 0,
            bias_off_f32: 0,
            act_id: 0xFFFF,
        };
        let (r, w) = step_offsets(&s);
        assert_eq!(r, vec![10, 20]);
        assert_eq!(w, vec![30]);
    }

    #[test]
    fn step_offsets_attention_causal_no_mask_arg() {
        let (mb, mh, mq, mk) = rlx_ir::mask_strides_bhsd(1, 8, 8);
        let (qb, qh, qs) = rlx_ir::strides_bhsd(1, 64, 8);
        let s = Step::Attention {
            batch: 1,
            heads: 1,
            seq_q: 8,
            seq_k: 8,
            head_dim: 64,
            q_off: 0,
            k_off: 100,
            v_off: 200,
            out_off: 300,
            mask_off: 9999,
            mask_kind: 1, // causal — mask_off ignored
            scale_bits: 0,
            softcap_bits: 0,
            window: 0,
            seq_q_stride: mq,
            seq_k_stride: mk,
            mask_batch_stride: mb,
            mask_head_stride: mh,
            q_batch_stride: qb,
            q_head_stride: qh,
            q_seq_stride: qs,
            k_batch_stride: qb,
            k_head_stride: qh,
            k_seq_stride: qs,
            v_batch_stride: qb,
            v_head_stride: qh,
            v_seq_stride: qs,
            o_batch_stride: qb,
            o_head_stride: qh,
            o_seq_stride: qs,
        };
        let (r, _) = step_offsets(&s);
        assert!(!r.contains(&9999), "causal mask must not consume mask_off");
        assert_eq!(r, vec![0, 100, 200]);
    }

    #[test]
    fn step_offsets_attention_custom_mask_pulls_mask() {
        let (mb, mh, mq, mk) = rlx_ir::mask_strides_bhsd(1, 8, 8);
        let (qb, qh, qs) = rlx_ir::strides_bhsd(1, 64, 8);
        let s = Step::Attention {
            batch: 1,
            heads: 1,
            seq_q: 8,
            seq_k: 8,
            head_dim: 64,
            q_off: 0,
            k_off: 100,
            v_off: 200,
            out_off: 300,
            mask_off: 9999,
            mask_kind: 2, // custom mask
            scale_bits: 0,
            softcap_bits: 0,
            window: 0,
            seq_q_stride: mq,
            seq_k_stride: mk,
            mask_batch_stride: mb,
            mask_head_stride: mh,
            q_batch_stride: qb,
            q_head_stride: qh,
            q_seq_stride: qs,
            k_batch_stride: qb,
            k_head_stride: qh,
            k_seq_stride: qs,
            v_batch_stride: qb,
            v_head_stride: qh,
            v_seq_stride: qs,
            o_batch_stride: qb,
            o_head_stride: qh,
            o_seq_stride: qs,
        };
        let (r, _) = step_offsets(&s);
        assert!(r.contains(&9999));
    }

    #[test]
    fn step_offsets_scatter_add_acc_marks_out_as_rmw() {
        let s = Step::ScatterAddAcc {
            out_off: 100,
            upd_off: 200,
            idx_off: 300,
            num_updates: 4,
            trailing: 1,
            out_dim: 16,
        };
        let (r, w) = step_offsets(&s);
        // out is read-modify-write: present in BOTH reads and writes
        // so multi-stream sees the prior ScatterAddZero as a producer.
        assert!(r.contains(&100));
        assert!(w.contains(&100));
    }

    #[test]
    fn fuse_elementwise_merges_binary_then_unary() {
        let schedule = vec![
            Step::Binary {
                n: 4,
                a_off: 0,
                b_off: 4,
                c_off: 8,
                op: 0,
            },
            Step::Unary {
                n: 4,
                in_off: 8,
                out_off: 12,
                op: 0,
            },
        ];
        let fused = fuse_elementwise_chains(schedule);
        assert_eq!(fused.len(), 1);
        assert!(matches!(&fused[0], Step::FusedBinaryUnary { .. }));
    }

    #[test]
    fn fuse_elementwise_skips_when_intermediate_has_two_consumers() {
        let schedule = vec![
            Step::Binary {
                n: 4,
                a_off: 0,
                b_off: 4,
                c_off: 8,
                op: 0,
            },
            Step::Unary {
                n: 4,
                in_off: 8,
                out_off: 12,
                op: 0,
            },
            Step::Binary {
                n: 4,
                a_off: 8,
                b_off: 8,
                c_off: 16,
                op: 2,
            },
        ];
        let fused = fuse_elementwise_chains(schedule);
        assert_eq!(fused.len(), 3);
    }
}
