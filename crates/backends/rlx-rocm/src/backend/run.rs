// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `run` — extracted from the `backend` module for navigability (see `mod.rs`).

#![allow(unused_imports)]

use crate::arena::{Arena, HalfDtype, plan_f32_uniform};
use crate::device::{RocmContext, rocm_blas, rocm_blas_lt, rocm_context, rocm_dnn};
use crate::hip::{HipBuffer, HipDeviceptr};
use crate::hipblas::{
    HipblasComputeType, HipblasContext, HipblasDatatype, HipblasOperation, hipblas_gemm_default,
};
use crate::hipblaslt::HipblasLtContext;
use crate::host_staging::F32HostSlot;
use crate::miopen::MiopenContext;
use rlx_gpu_dispatch::indexing::KernelKind as IndexingNdKind;
use rlx_ir::op::{Activation, BinaryOp, CmpOp, MaskKind, ReduceOp};
use rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

use super::stream_order::StreamOrder;
use super::*;

impl RocmExecutable {
    /// Fast path: positional inputs, D2H into `Self::host_arena`, no per-output `Vec`.
    pub fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        let _device = crate::device::device_lock();
        self.upload_slot_inputs(inputs);
        let _ = self.run_inner(&[]);
        self.pack_host_arena();
        &self.output_slots
    }

    /// `(steps marked static-once, skip armed)` — diagnostics for the
    /// weight-pack skip.
    ///
    /// The two halves are independent: lowering can mark steps (`.0 > 0`) while
    /// no executed path ever arms the flag (`.1 == false`), leaving the
    /// optimisation dead and the packs rebuilt every run. `rlx-wgpu` sat in
    /// exactly that state with green re-bind guards, so this is asserted rather
    /// than assumed.
    pub fn static_once_report(&self) -> (usize, bool) {
        (
            self.static_once_steps.len() + self.pack_parts.len(),
            self.static_once_done,
        )
    }

    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.run_read_outputs(inputs, None)
    }

    /// Run and read back only selected outputs (+ GPU handle feed outputs).
    pub fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        let _device = crate::device::device_lock();
        self.pending_read_indices = read_indices.map(|s| s.to_vec());
        let outs = self.run_inner(inputs);
        self.pending_read_indices = None;
        // NaN/Inf output-boundary scan (RLX_DEBUG_NANS). ROCm runs op-by-op on
        // the device; per-op D2H would perturb timing, so we scan the outputs
        // here (when reading all of them, where they align with graph.outputs).
        // For internal localization replay the same graph on the CPU backend.
        let scanner = rlx_ir::numeric_check::DebugScanner::from_env("rocm");
        if scanner.enabled() && read_indices.is_none() {
            for (buf, &id) in outs.iter().zip(self.graph.outputs.iter()) {
                scanner.check(&self.graph, id, buf, &[]);
            }
        }
        outs
    }

    pub(crate) fn run_inner(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        use crate::kernels::*;

        let stream = self.ctx.default_stream;
        let arena_base = self.arena.buffer.ptr;

        self.stage_gpu_handle_inputs(inputs);

        // Copy inputs to device. Always done outside any graph capture
        // — inputs change between runs and shouldn't be baked into a
        // captured hipGraph.
        for &(name, data) in inputs {
            if let Some(&id) = self.input_offsets.get(name)
                && self.arena.has(id)
            {
                // An I8/U8 slot holds packed codes, as a param's does, so narrow
                // the f32 values back to bytes; writing them as f32 lanes
                // overran the slot.
                if let dt @ (rlx_ir::DType::U8 | rlx_ir::DType::I8) =
                    self.graph.node(id).shape.dtype()
                {
                    let bytes: Vec<u8> = data
                        .iter()
                        .map(|&v| {
                            if dt == rlx_ir::DType::I8 {
                                v as i8 as u8
                            } else {
                                v as u8
                            }
                        })
                        .collect();
                    let byte_off = self.arena.offset(id);
                    crate::gguf_host::upload_param_bytes(
                        &self.ctx,
                        &mut self.arena.buffer,
                        byte_off,
                        &bytes,
                    );
                    continue;
                }
                let off_f32 = self.arena.offset(id) / 4;
                let dst = arena_base + (off_f32 as u64) * 4;
                if let Some(host) = self.input_staging.get_mut(name) {
                    host.copy_from_host(data);
                    host.htod(&self.ctx.runtime, dst, data.len())
                        .expect("rlx-rocm: pinned input upload failed");
                } else {
                    unsafe {
                        let _ = (self.ctx.runtime.hip_memcpy_htod)(
                            dst,
                            data.as_ptr() as *const _,
                            std::mem::size_of_val(data),
                        );
                    }
                }
            }
        }

        // Active-extent (PLAN L1): when set + every Step safe, bypass
        // hipGraph capture/replay (recorded at full extent) and dispatch
        // per-step with scaled launch dims via the normal loop.
        let active = self.active_extent.filter(|_| self.all_safe_for_active());
        let scale = |full: u32| -> u32 {
            match active {
                Some((a, u)) if u > 0 => {
                    let f = full as usize;
                    (f * a).div_ceil(u).min(f) as u32
                }
                _ => full,
            }
        };

        // hipGraph fast path: replay the previously-captured schedule.
        // RNG steps are capture-safe only under an on-device policy (Philox /
        // Zero); `set_rng` drops the captured graph when the policy changes.
        let rng_on_device = matches!(
            self.rng.read().expect("rng lock").backend,
            rlx_ir::RngBackend::Philox | rlx_ir::RngBackend::Zero
        );
        let graph_eligible = active.is_none()
            && self.exec_mode == ExecMode::Graph
            && schedule_graph_capture_safe(&self.schedule, rng_on_device);
        let do_replay = graph_eligible && self.captured_graph.is_some();
        let do_capture = graph_eligible && self.captured_graph.is_none();
        if do_replay {
            unsafe {
                let _ = (self.ctx.runtime.hip_graph_launch)(self.captured_graph.unwrap(), stream);
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
            self.run_tail_host_audio_ops(false);
            return self.finalize_outputs();
        }
        if do_capture {
            // hipStreamCaptureMode_Relaxed = 2 (matches CUDA value).
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_begin_capture)(stream, 2);
            }
        }

        // Multi-stream scheduler state: see `stream_order`. Each run starts with
        // every stream idle, its inputs uploaded.
        let multi_stream =
            matches!(self.exec_mode, ExecMode::MultiStream(_)) && !self.streams.is_empty();
        let mut order = multi_stream.then(|| {
            let slots = self.arena.offsets.iter().map(|(id, &at)| {
                let lo = at / 4;
                let hi = lo + self.arena.lens.get(id).map_or(0, |l| l.div_ceil(4));
                (lo as u32, hi as u32)
            });
            StreamOrder::new(self.streams.len(), slots.collect())
        });
        let mut events: Vec<crate::hip::HipEvent> = Vec::new();

        // Dispatch each step on the default stream.
        // RLX_ROCM_TRACE_STEPS: eprintln each step (synced) so a crashing kernel's
        // last line names the exact op — a tool-free tracer for hosts without rocgdb.
        let trace_steps = rlx_ir::env::flag("RLX_ROCM_TRACE_STEPS");
        // RLX_ROCM_PROFILE_STEPS: attribute wall time to each op KIND by syncing
        // between steps (serial, so totals inflate vs the async run, but the
        // per-kind split + µs/launch reveal WHERE the launch-bound time goes).
        let profile_steps = rlx_ir::env::flag("RLX_ROCM_PROFILE_STEPS");
        let mut prof: std::collections::HashMap<String, (u64, u128)> =
            std::collections::HashMap::new();
        let mut prof_last = std::time::Instant::now();
        let mut prof_prev: Option<String> = None;
        // Monotonic plain-GroupedMatmul ordinal within this forward → MoE layer
        // index (= ord/3) for the hot/cold residency table. Matches rlx-cuda + CPU.
        let mut moe_gmm_ord = 0usize;
        for (step_i, step) in self.schedule.iter().enumerate() {
            // A static weight pack (fused QKV / gate+up `Concat` over `Param`s)
            // is invariant across runs — materialise it once, then skip.
            //
            // NOT while capturing. `hipStreamBeginCapture` RECORDS WITHOUT
            // EXECUTING, so a capture run leaves the packs unwritten; skipping
            // during capture would additionally record a graph that never builds
            // the pack. The replay path returns before this loop and its graph
            // already contains the pack, so nothing is lost by deferring to it.
            if self.static_once_done
                && !do_capture
                && rlx_opt::memory::static_weight_pack_skip_enabled()
                && self.static_once_steps.contains(&step_i)
            {
                continue;
            }
            if profile_steps {
                unsafe {
                    let _ = (self.ctx.runtime.hip_stream_sync)(stream);
                }
                let now = std::time::Instant::now();
                if let Some(prev) = prof_prev.take() {
                    let e = prof.entry(prev).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += now.duration_since(prof_last).as_nanos();
                }
                prof_last = now;
                prof_prev = Some(
                    step_name(step)
                        .split_whitespace()
                        .next()
                        .unwrap_or("?")
                        .to_string(),
                );
            }
            if trace_steps {
                // Sync first so a *previous* step's async fault surfaces here, and
                // stop there: every launch after a fault fails too, so carrying on
                // would print names that are not the culprit.
                let rc = unsafe { (self.ctx.runtime.hip_stream_sync)(stream) };
                if rc.0 != 0 {
                    if let Some(Step::Matmul {
                        m,
                        k,
                        n,
                        a_off_f32,
                        b_off_f32,
                        c_off_f32,
                        batch,
                        a_batch_stride,
                        b_batch_stride,
                        c_batch_stride,
                        ..
                    }) = step_i.checked_sub(1).map(|i| &self.schedule[i])
                    {
                        eprintln!(
                            "rlx-rocm: failed matmul m {m} k {k} n {n} batch {batch}, offsets a {a_off_f32} b {b_off_f32} c {c_off_f32}, strides {a_batch_stride}/{b_batch_stride}/{c_batch_stride}, arena {} bytes",
                            self.arena.size
                        );
                    }
                    panic!(
                        "rlx-rocm: step {} ({}) failed: hipError {}",
                        step_i.saturating_sub(1),
                        step_i
                            .checked_sub(1)
                            .map_or("none", |i| step_name(&self.schedule[i])),
                        rc.0
                    );
                }
                eprintln!("[rocm-step] {}", step_name(step));
            }
            let _roctx = crate::roctx::scoped_range(step_name(step));
            // PLAN L3: cross-backend Perfetto trace; no-op when env
            // var RLX_TRACE_PERFETTO unset.
            let _perf = rlx_ir::perfetto::TraceSpan::new(step_name(step), "rocm");
            let mut arena_ptr = arena_base;

            // Shadow the outer `stream` with this step's (multi-stream mode only).
            let stream = match order.as_mut() {
                None => stream,
                Some(order) => {
                    let (chosen, after) = if step.runs_on_any_stream() {
                        let (reads, writes) = step_offsets(step);
                        order.step(&reads, &writes)
                    } else {
                        order.barrier()
                    };
                    // The default stream's index is one past the pool's.
                    let of = |i: usize| self.streams.get(i).copied().unwrap_or(stream);
                    for s in after {
                        // Recorded now, it covers all that `s` was given so far.
                        let mut evt: crate::hip::HipEvent = std::ptr::null_mut();
                        let rt = &self.ctx.runtime;
                        unsafe {
                            let waits = (rt.hip_event_create)(&mut evt, 0).ok().is_ok()
                                && (rt.hip_event_record)(evt, of(s)).ok().is_ok()
                                && (rt.hip_stream_wait_event)(of(chosen), evt, 0).ok().is_ok();
                            if !waits {
                                let _ = (rt.hip_stream_sync)(of(s));
                            }
                        }
                        if !evt.is_null() {
                            events.push(evt);
                        }
                    }
                    of(chosen)
                }
            };
            match step {
                Step::Binary {
                    n,
                    a_off,
                    b_off,
                    c_off,
                    op,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = binary_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, a_off, b_off, c_off, op]
                    );
                }
                Step::BinaryBroadcast {
                    n,
                    a_off,
                    b_off,
                    c_off,
                    op,
                    rank,
                    meta_idx,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = crate::kernels::binary_broadcast_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            &n_s,
                            a_off,
                            b_off,
                            c_off,
                            op,
                            rank,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::RocmGpuKernel {
                    name,
                    out_off,
                    out_len,
                    in_offs,
                } => {
                    // Raw-GPU custom op: hipRTC-compile (cached) + launch against
                    // the whole arena. Offsets are scalar args (copied into the
                    // launch params at enqueue, so no async lifetime hazard).
                    let gk = crate::rocm_gpu_kernels::lookup(name)
                        .expect("RocmGpuKernel vanished from the registry between compile and run");
                    let gpu_kernel = crate::rocm_gpu_kernels::get_or_build(&self.ctx, &*gk);
                    let bs = gk.block_size();
                    let (grid, block) = dispatch_grid_1d(*out_len, bs);
                    // Pad (off,len) to MAX_INPUTS with (0,0); `n_inputs` says how
                    // many are real. Matches the fixed 12-arg kernel signature.
                    let n_inputs = in_offs.len() as u32;
                    let mut io = [0u32; crate::rocm_gpu_kernels::MAX_INPUTS * 2];
                    for (i, (o, l)) in in_offs.iter().enumerate() {
                        io[i * 2] = *o;
                        io[i * 2 + 1] = *l;
                    }
                    crate::launch_kernel!(
                        gpu_kernel.as_ref(),
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            out_off,
                            out_len,
                            &n_inputs,
                            &io[0],
                            &io[1],
                            &io[2],
                            &io[3],
                            &io[4],
                            &io[5],
                            &io[6],
                            &io[7]
                        ]
                    );
                }
                Step::Compare {
                    n,
                    a_off,
                    b_off,
                    c_off,
                    op,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = compare_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, a_off, b_off, c_off, op]
                    );
                }
                Step::Unary {
                    n,
                    in_off,
                    out_off,
                    op,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = unary_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, in_off, out_off, op]
                    );
                }
                Step::Where {
                    n,
                    cond_off,
                    x_off,
                    y_off,
                    out_off,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = where_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, cond_off, x_off, y_off, out_off]
                    );
                }
                Step::Fma {
                    n,
                    a_off,
                    b_off,
                    c_off,
                    out_off,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = fma_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, a_off, b_off, c_off, out_off]
                    );
                }
                Step::FusedBinaryUnary {
                    n,
                    a_off,
                    b_off,
                    out_off,
                    bin_op,
                    un_op,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = fused_binary_unary_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, a_off, b_off, out_off, bin_op, un_op]
                    );
                }
                Step::ElementwiseRegion {
                    len,
                    num_inputs,
                    num_steps,
                    dst_off,
                    input_offs: _,
                    scalar_input_mask,
                    input_modulus,
                    meta_idx,
                    spatial_prologue,
                    prologue_w,
                    prologue_h,
                    prologue_nc,
                } => {
                    let len_s = scale(*len);
                    if len_s == 0 {
                        continue;
                    }
                    let kernel = elementwise_region_kernel(&self.ctx);
                    let ((gx, gy, gz), (bx, by, bz)) = if *spatial_prologue {
                        dispatch_grid_prologue_nchw(*prologue_w, *prologue_h, *prologue_nc)
                    } else {
                        let (grid, block) = dispatch_grid_1d(len_s, 256);
                        ((grid, 1, 1), (block, 1, 1))
                    };
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (gx, gy, gz),
                        (bx, by, bz),
                        [
                            &mut arena_ptr,
                            &len_s,
                            num_inputs,
                            num_steps,
                            dst_off,
                            &mut meta_ptr,
                            scalar_input_mask,
                            input_modulus
                        ]
                    );
                }
                Step::BatchElementwiseRegion {
                    slice_len,
                    num_batch,
                    num_steps,
                    base_dst_off,
                    slice_elems,
                    batch_offs_idx,
                    meta_idx,
                    scalar_input_mask,
                    input_modulus,
                    ..
                } => {
                    let slice_len_s = scale(*slice_len);
                    let num_batch_s = scale(*num_batch);
                    if slice_len_s == 0 || num_batch_s == 0 {
                        continue;
                    }
                    let kernel = batch_elementwise_region_kernel(&self.ctx);
                    let (grid_x, block_x) = dispatch_grid_1d(slice_len_s, 256);
                    let mut batch_ptr = self.meta_buffers[*batch_offs_idx].ptr;
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid_x, 1, num_batch_s),
                        (block_x, 1, 1),
                        [
                            &mut arena_ptr,
                            &slice_len_s,
                            &num_batch_s,
                            num_steps,
                            base_dst_off,
                            slice_elems,
                            &mut batch_ptr,
                            &mut meta_ptr,
                            scalar_input_mask,
                            input_modulus
                        ]
                    );
                }
                Step::Reduce {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    op,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    // Rows of a few elements (a 2x2x2 pool's): a thread a row,
                    // not a block (`reduce_rows`, same accumulation).
                    let short = *inner <= REDUCE_ROWS_MAX;
                    let kernel = if short {
                        crate::kernels::reduce_rows_kernel(&self.ctx)
                    } else {
                        reduce_kernel(&self.ctx)
                    };
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (
                            if short {
                                outer_s.div_ceil(256)
                            } else {
                                outer_s
                            },
                            1,
                            1
                        ),
                        (256, 1, 1),
                        [&mut arena_ptr, &outer_s, inner, in_off, out_off, op]
                    );
                }
                Step::Softmax {
                    outer,
                    inner,
                    stride,
                    in_off,
                    out_off,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    // Short axes: a warp a vector when contiguous, a thread a
                    // vector when strided (coalesced across vectors).
                    let short = *inner <= SOFTMAX_ROWS_MAX;
                    let (kernel, grid) = if short && *stride == 1 {
                        (
                            crate::kernels::softmax_warp_kernel(&self.ctx),
                            outer_s.div_ceil(8),
                        )
                    } else if short {
                        (
                            crate::kernels::softmax_rows_kernel(&self.ctx),
                            outer_s.div_ceil(256),
                        )
                    } else {
                        (softmax_kernel(&self.ctx), outer_s)
                    };
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (256, 1, 1),
                        [&mut arena_ptr, &outer_s, inner, stride, in_off, out_off]
                    );
                }
                Step::ReluBackward {
                    n,
                    x_off,
                    dy_off,
                    dx_off,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = relu_backward_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, x_off, dy_off, dx_off]
                    );
                }
                Step::ActivationBackward {
                    n,
                    x_off,
                    dy_off,
                    dx_off,
                    op,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = activation_backward_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, x_off, dy_off, dx_off, op]
                    );
                }
                Step::SoftmaxCrossEntropy {
                    outer,
                    inner,
                    logits_off,
                    targets_off,
                    out_off,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = softmax_cross_entropy_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            logits_off,
                            targets_off,
                            out_off
                        ]
                    );
                }
                Step::SoftmaxCrossEntropyWithLogits {
                    outer,
                    inner,
                    logits_off,
                    labels_off,
                    out_off,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = softmax_cross_entropy_with_logits_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            logits_off,
                            labels_off,
                            out_off
                        ]
                    );
                }
                Step::SoftmaxCrossEntropyBackward {
                    outer,
                    inner,
                    logits_off,
                    labels_off,
                    d_loss_off,
                    out_off,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = softmax_cross_entropy_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            logits_off,
                            labels_off,
                            d_loss_off,
                            out_off
                        ]
                    );
                }
                Step::LayerNorm {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    gamma_off,
                    beta_off,
                    eps_bits,
                    op,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = layernorm_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            in_off,
                            out_off,
                            gamma_off,
                            beta_off,
                            eps_bits,
                            op
                        ]
                    );
                }
                Step::FusedResidualLn {
                    outer,
                    inner,
                    in_off,
                    residual_off,
                    bias_off,
                    gamma_off,
                    beta_off,
                    out_off,
                    eps_bits,
                    has_bias,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = fused_residual_ln_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            in_off,
                            residual_off,
                            bias_off,
                            gamma_off,
                            beta_off,
                            out_off,
                            eps_bits,
                            has_bias
                        ]
                    );
                }
                Step::FusedResidualRmsNorm {
                    outer,
                    inner,
                    in_off,
                    residual_off,
                    bias_off,
                    gamma_off,
                    beta_off,
                    out_off,
                    eps_bits,
                    has_bias,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = fused_residual_rms_norm_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            in_off,
                            residual_off,
                            bias_off,
                            gamma_off,
                            beta_off,
                            out_off,
                            eps_bits,
                            has_bias
                        ]
                    );
                }
                Step::AdaLayerNorm {
                    outer,
                    inner,
                    in_off,
                    scale_off,
                    shift_off,
                    out_off,
                    eps_bits,
                    layer_norm,
                    meta_idx,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = ada_layer_norm_kernel(&self.ctx);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (outer_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            in_off,
                            scale_off,
                            shift_off,
                            out_off,
                            eps_bits,
                            layer_norm,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::GatedResidual {
                    total,
                    inner,
                    x_off,
                    y_off,
                    gate_off,
                    out_off,
                    meta_idx,
                } => {
                    let total_s = scale(*total);
                    if total_s == 0 {
                        continue;
                    }
                    let kernel = gated_residual_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(total_s, 256);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            &total_s,
                            inner,
                            x_off,
                            y_off,
                            gate_off,
                            out_off,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::AdaLayerNormBackward {
                    mod_rows,
                    seq_per_mod,
                    inner,
                    x_off,
                    scale_off,
                    dy_off,
                    out_off,
                    eps_bits,
                    layer_norm,
                } => {
                    let mod_rows_s = scale(*mod_rows);
                    if mod_rows_s == 0 {
                        continue;
                    }
                    let kernel = ada_layer_norm_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (mod_rows_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &mod_rows_s,
                            seq_per_mod,
                            inner,
                            x_off,
                            scale_off,
                            dy_off,
                            out_off,
                            eps_bits,
                            layer_norm
                        ]
                    );
                }
                Step::GatedResidualBackward {
                    mod_rows,
                    seq_per_mod,
                    inner,
                    y_off,
                    gate_off,
                    dy_off,
                    out_off,
                } => {
                    let mod_rows_s = scale(*mod_rows);
                    if mod_rows_s == 0 {
                        continue;
                    }
                    let kernel = gated_residual_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (mod_rows_s, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            &mod_rows_s,
                            seq_per_mod,
                            inner,
                            y_off,
                            gate_off,
                            dy_off,
                            out_off
                        ]
                    );
                }
                Step::Argmax {
                    outer,
                    inner,
                    in_off,
                    out_off,
                } => {
                    let kernel = argmax_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*outer, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, outer, inner, in_off, out_off]
                    );
                }
                Step::Cumsum {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    exclusive,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = cumsum_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(outer_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &outer_s, inner, in_off, out_off, exclusive]
                    );
                }
                Step::CumScan {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    exclusive,
                    is_max,
                } => {
                    let outer_s = scale(*outer);
                    if outer_s == 0 {
                        continue;
                    }
                    let kernel = cum_scan_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(outer_s, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            &outer_s,
                            inner,
                            in_off,
                            out_off,
                            exclusive,
                            is_max
                        ]
                    );
                }
                Step::TopK {
                    outer,
                    inner,
                    k,
                    in_off,
                    out_off,
                } => {
                    let kernel = topk_kernel(&self.ctx);
                    // One block of 256 (`TOPK_BLOCK` in topk.cu) per row.
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        ((*outer).max(1), 1, 1),
                        (256, 1, 1),
                        [&mut arena_ptr, outer, inner, k, in_off, out_off]
                    );
                }
                Step::Sample {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    top_k,
                    top_p_bits,
                    temp_bits,
                    seed_lo,
                    seed_hi,
                } => {
                    let kernel = sample_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*outer, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            outer,
                            inner,
                            in_off,
                            out_off,
                            top_k,
                            top_p_bits,
                            temp_bits,
                            seed_lo,
                            seed_hi
                        ]
                    );
                }
                Step::RngNormal {
                    dst_byte_off,
                    len,
                    mean,
                    scale,
                    key,
                    op_seed,
                } => {
                    let opts = *self.rng.read().expect("rng lock");
                    match opts.backend {
                        // On-device Philox / Zero fills — no host round-trip,
                        // hipGraph-capture-safe (see `graph_capture_safe`).
                        rlx_ir::RngBackend::Philox => {
                            let seed = rlx_ir::combine_seed(opts.seed, *key);
                            let seed_lo = (seed & 0xFFFF_FFFF) as u32;
                            let seed_hi = (seed >> 32) as u32;
                            let dst_off = *dst_byte_off / 4;
                            let len = *len;
                            let mean = *mean;
                            let scale = *scale;
                            let kernel = rng_normal_philox_kernel(&self.ctx);
                            let (grid, block) = dispatch_grid_1d(len, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    &dst_off,
                                    &len,
                                    &mean,
                                    &scale,
                                    &seed_lo,
                                    &seed_hi
                                ]
                            );
                        }
                        rlx_ir::RngBackend::Zero => {
                            let dst_off = *dst_byte_off / 4;
                            let len = *len;
                            let kernel = rng_fill_zero_kernel(&self.ctx);
                            let (grid, block) = dispatch_grid_1d(len, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [&mut arena_ptr, &dst_off, &len]
                            );
                        }
                        // Ort / Bnns: ONNX-Runtime / Apple-BNNS parity streams
                        // have no on-device kernel → host fill (D2H→CPU→H2D).
                        rlx_ir::RngBackend::Ort | rlx_ir::RngBackend::Bnns => {
                            crate::rng_host::run_rng_normal(
                                &self.ctx,
                                &self.arena.buffer,
                                *dst_byte_off as usize,
                                *len as usize,
                                *mean,
                                *scale,
                                *key,
                                *op_seed,
                                opts,
                            );
                        }
                    }
                }
                Step::RngUniform {
                    dst_byte_off,
                    len,
                    low,
                    high,
                    key,
                    op_seed,
                } => {
                    let opts = *self.rng.read().expect("rng lock");
                    match opts.backend {
                        rlx_ir::RngBackend::Philox => {
                            let seed = rlx_ir::combine_seed(opts.seed, *key);
                            let seed_lo = (seed & 0xFFFF_FFFF) as u32;
                            let seed_hi = (seed >> 32) as u32;
                            let dst_off = *dst_byte_off / 4;
                            let len = *len;
                            let low = *low;
                            let high = *high;
                            let kernel = rng_uniform_philox_kernel(&self.ctx);
                            let (grid, block) = dispatch_grid_1d(len, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    &dst_off,
                                    &len,
                                    &low,
                                    &high,
                                    &seed_lo,
                                    &seed_hi
                                ]
                            );
                        }
                        rlx_ir::RngBackend::Zero => {
                            let dst_off = *dst_byte_off / 4;
                            let len = *len;
                            let kernel = rng_fill_zero_kernel(&self.ctx);
                            let (grid, block) = dispatch_grid_1d(len, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [&mut arena_ptr, &dst_off, &len]
                            );
                        }
                        rlx_ir::RngBackend::Ort | rlx_ir::RngBackend::Bnns => {
                            crate::rng_host::run_rng_uniform(
                                &self.ctx,
                                &self.arena.buffer,
                                *dst_byte_off as usize,
                                *len as usize,
                                *low,
                                *high,
                                *key,
                                *op_seed,
                                opts,
                            );
                        }
                    }
                }
                Step::Gather {
                    n_out,
                    n_idx,
                    dim,
                    vocab,
                    in_off,
                    idx_off,
                    out_off,
                } => {
                    let kernel = gather_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n_out, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n_out,
                            n_idx,
                            dim,
                            vocab,
                            in_off,
                            idx_off,
                            out_off
                        ]
                    );
                }
                Step::GatherAxis {
                    total,
                    outer,
                    axis_dim,
                    num_idx,
                    trailing,
                    table_off,
                    idx_off,
                    out_off,
                } => {
                    let kernel = gather_axis_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            total,
                            outer,
                            axis_dim,
                            num_idx,
                            trailing,
                            table_off,
                            idx_off,
                            out_off
                        ]
                    );
                }
                Step::KvAppend {
                    src_off,
                    dst_off,
                    outer,
                    seq_cap,
                    pos,
                    inner,
                } => {
                    let total = outer.saturating_mul(*inner);
                    if total > 0 {
                        let kernel = kv_append_kernel(&self.ctx);
                        let (grid, block) = dispatch_grid_1d(total, 256);
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (grid, 1, 1),
                            (block, 1, 1),
                            [&mut arena_ptr, src_off, dst_off, outer, seq_cap, pos, inner]
                        );
                    }
                }
                Step::Narrow {
                    total,
                    outer,
                    inner,
                    axis_in_size,
                    axis_out_size,
                    start,
                    in_off,
                    out_off,
                } => {
                    let kernel = narrow_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            total,
                            outer,
                            inner,
                            axis_in_size,
                            axis_out_size,
                            start,
                            in_off,
                            out_off
                        ]
                    );
                }
                Step::Concat {
                    total,
                    outer,
                    inner,
                    axis_in_size,
                    axis_out_size,
                    start,
                    in_off,
                    out_off,
                } => {
                    let kernel = concat_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            total,
                            outer,
                            inner,
                            axis_in_size,
                            axis_out_size,
                            start,
                            in_off,
                            out_off
                        ]
                    );
                }
                Step::Transpose {
                    rank,
                    out_total,
                    in_off,
                    out_off,
                    meta_idx,
                } => {
                    let kernel = transpose_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*out_total, 256);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            rank,
                            out_total,
                            in_off,
                            out_off,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::Expand {
                    rank,
                    out_total,
                    in_off,
                    out_off,
                    meta_idx,
                } => {
                    let kernel = expand_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*out_total, 256);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            rank,
                            out_total,
                            in_off,
                            out_off,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::Rope {
                    n_total,
                    seq,
                    head_dim,
                    half,
                    rot_half,
                    in_off,
                    cos_off,
                    sin_off,
                    out_off,
                    last_dim,
                    interleaved,
                } => {
                    let kernel = rope_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n_total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n_total,
                            seq,
                            head_dim,
                            half,
                            rot_half,
                            in_off,
                            cos_off,
                            sin_off,
                            out_off,
                            last_dim,
                            interleaved
                        ]
                    );
                }
                Step::Attention {
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_off,
                    k_off,
                    v_off,
                    out_off,
                    mask_off,
                    mask_kind,
                    scale_bits,
                    softcap_bits,
                    window,
                    seq_q_stride,
                    seq_k_stride,
                    mask_batch_stride,
                    mask_head_stride,
                    q_batch_stride,
                    q_head_stride,
                    q_seq_stride,
                    k_batch_stride,
                    k_head_stride,
                    k_seq_stride,
                    v_batch_stride,
                    v_head_stride,
                    v_seq_stride,
                    o_batch_stride,
                    o_head_stride,
                    o_seq_stride,
                } => {
                    let use_row = rlx_ir::attention_dispatch_use_row(
                        *head_dim,
                        "RLX_ROCM_FORCE_ATTENTION_ROW",
                    );
                    // Split-KV decode (`attention_warp_split`, one block per
                    // row, seq_k divided across its groups) when the row count
                    // is too small to fill the device; replaces both the flash
                    // kernel and `attention_warp` there. Shape rule shared with
                    // rlx-cuda; `RLX_ROCM_ATTENTION_KV_SPLITS=<n>` pins the
                    // group count (0 = off).
                    let legacy_row = rlx_ir::env::flag("RLX_ROCM_LEGACY_ATTENTION_ROW");
                    let split_groups = if legacy_row {
                        0
                    } else {
                        rlx_gpu_kernels::attention_kv_split_groups(
                            batch * heads * seq_q,
                            *seq_k,
                            *head_dim,
                            rlx_ir::env::var("RLX_ROCM_ATTENTION_KV_SPLITS")
                                .and_then(|v| v.trim().parse::<u32>().ok()),
                        )
                    };
                    if use_row || split_groups > 0 {
                        let total = batch * heads * seq_q;
                        // `attention_row` runs one THREAD per (batch, head,
                        // q_row): at decode seq_q == 1, so the launch is
                        // `heads` live threads on one CU, and its head-dim
                        // accumulators (sized at MAX_HEAD_DIM, indexed by the
                        // runtime head_dim) spill to scratch. `attention_warp`
                        // is a drop-in with the identical parameter list that
                        // gives each row a 32-lane group; its butterfly is
                        // width-32, so it is correct on wave32 and wave64
                        // alike. A/B: RLX_ROCM_LEGACY_ATTENTION_ROW=1.
                        let use_warp = !legacy_row;
                        const LANES: u32 = 32;
                        const GROUPS_PER_BLOCK: u32 = 4;
                        let (kernel, grid, block_dim, shmem) = if split_groups > 0 {
                            (
                                attention_warp_split_kernel(&self.ctx),
                                (total, 1, 1),
                                (split_groups * LANES, 1, 1),
                                rlx_gpu_kernels::attention_kv_split_smem_bytes(
                                    split_groups,
                                    *head_dim,
                                ),
                            )
                        } else if use_warp {
                            (
                                attention_warp_kernel(&self.ctx),
                                (total.div_ceil(GROUPS_PER_BLOCK), 1, 1),
                                (GROUPS_PER_BLOCK * LANES, 1, 1),
                                0,
                            )
                        } else {
                            let block = 256u32;
                            (
                                attention_row_kernel(&self.ctx),
                                (total.div_ceil(block), 1, 1),
                                (block, 1, 1),
                                0,
                            )
                        };
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            grid,
                            block_dim,
                            shmem = shmem,
                            [
                                &mut arena_ptr,
                                batch,
                                heads,
                                seq_q,
                                seq_k,
                                head_dim,
                                q_off,
                                k_off,
                                v_off,
                                out_off,
                                mask_off,
                                mask_kind,
                                scale_bits,
                                window,
                                seq_q_stride,
                                seq_k_stride,
                                mask_batch_stride,
                                mask_head_stride,
                                q_batch_stride,
                                q_head_stride,
                                q_seq_stride,
                                k_batch_stride,
                                k_head_stride,
                                k_seq_stride,
                                v_batch_stride,
                                v_head_stride,
                                v_seq_stride,
                                o_batch_stride,
                                o_head_stride,
                                o_seq_stride,
                                softcap_bits
                            ]
                        );
                    } else {
                        let q_blocks = (*seq_q).div_ceil(16);
                        crate::launch_kernel!(
                            attention_kernel(&self.ctx),
                            stream,
                            (q_blocks, batch * heads, 1),
                            (128, 1, 1),
                            [
                                &mut arena_ptr,
                                batch,
                                heads,
                                seq_q,
                                seq_k,
                                head_dim,
                                q_off,
                                k_off,
                                v_off,
                                out_off,
                                mask_off,
                                mask_kind,
                                scale_bits,
                                window,
                                seq_q_stride,
                                seq_k_stride,
                                mask_batch_stride,
                                mask_head_stride,
                                q_batch_stride,
                                q_head_stride,
                                q_seq_stride,
                                k_batch_stride,
                                k_head_stride,
                                k_seq_stride,
                                v_batch_stride,
                                v_head_stride,
                                v_seq_stride,
                                o_batch_stride,
                                o_head_stride,
                                o_seq_stride,
                                softcap_bits
                            ]
                        );
                    }
                }
                Step::AttentionBackward {
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim,
                    q_off,
                    k_off,
                    v_off,
                    dy_off,
                    out_off,
                    mask_off,
                    mask_kind,
                    scale_bits,
                    window,
                    wrt,
                } => {
                    let kernel = attention_bwd_kernel(&self.ctx);
                    let seq_axis = if *wrt == 0 { *seq_q } else { *seq_k };
                    let y_blocks = seq_axis.div_ceil(256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (batch * heads, y_blocks, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            batch,
                            heads,
                            seq_q,
                            seq_k,
                            head_dim,
                            q_off,
                            k_off,
                            v_off,
                            dy_off,
                            out_off,
                            mask_off,
                            mask_kind,
                            scale_bits,
                            window,
                            wrt
                        ]
                    );
                }
                Step::ScaledQuantScale {
                    x_off_f32,
                    scale_off_f32,
                    n,
                    max_finite,
                } => {
                    let kernel = crate::kernels::scaled_quant_scale_kernel(&self.ctx);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (1, 1, 1),
                        (256, 1, 1),
                        [&mut arena_ptr, x_off_f32, scale_off_f32, n, max_finite]
                    );
                }
                Step::ScaledQuantizeFp8 {
                    x_off_f32,
                    scale_off_f32,
                    out_byte_off,
                    n,
                    e5m2,
                } => {
                    let kernel = crate::kernels::scaled_quantize_fp8_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n, 256);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            x_off_f32,
                            scale_off_f32,
                            out_byte_off,
                            n,
                            e5m2
                        ]
                    );
                }
                Step::ScaledMatMul {
                    m,
                    k,
                    n,
                    lhs_byte_off,
                    rhs_byte_off,
                    lhs_scale_byte_off,
                    rhs_scale_byte_off,
                    out_byte_off,
                    has_bias,
                    bias_byte_off,
                    lhs_e5m2,
                    rhs_e5m2,
                } => {
                    crate::fp8_native::run(
                        &self.ctx,
                        self.blas_lt.as_deref(),
                        self.blas_lt_workspace
                            .as_ref()
                            .map(|w| (w.ptr, HIPBLASLT_WORKSPACE_BYTES)),
                        arena_base,
                        stream,
                        crate::fp8_native::Fp8Gemm {
                            m: *m,
                            k: *k,
                            n: *n,
                            lhs: *lhs_byte_off,
                            rhs: *rhs_byte_off,
                            lhs_scale: *lhs_scale_byte_off,
                            rhs_scale: *rhs_scale_byte_off,
                            out: *out_byte_off,
                            bias: (*has_bias != 0).then_some(*bias_byte_off),
                            lhs_e5m2: *lhs_e5m2 != 0,
                            rhs_e5m2: *rhs_e5m2 != 0,
                        },
                    );
                }
                Step::ScaledQuantScaleGeneral {
                    x_off_f32,
                    scale_byte_off,
                    rows,
                    cols,
                    fmt,
                    scale_mode,
                    block,
                } => {
                    let nblk = if *scale_mode == 0 {
                        1
                    } else {
                        cols.div_ceil(*block)
                    };
                    let total = if *scale_mode == 0 { 1 } else { rows * nblk };
                    let kernel = crate::kernels::scaled_quant_scale_general_kernel(&self.ctx);
                    let (grid, blk) = dispatch_grid_1d(total, 128);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (blk, 1, 1),
                        [
                            &mut arena_ptr,
                            x_off_f32,
                            scale_byte_off,
                            rows,
                            cols,
                            fmt,
                            scale_mode,
                            block
                        ]
                    );
                }
                Step::ScaledQuantizeGeneral {
                    x_off_f32,
                    scale_byte_off,
                    out_byte_off,
                    rows,
                    cols,
                    fmt,
                    scale_mode,
                    block,
                } => {
                    let total = rows * cols;
                    let kernel = crate::kernels::scaled_quantize_general_kernel(&self.ctx);
                    let (grid, blk) = dispatch_grid_1d(total, 256);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (blk, 1, 1),
                        [
                            &mut arena_ptr,
                            x_off_f32,
                            scale_byte_off,
                            out_byte_off,
                            rows,
                            cols,
                            fmt,
                            scale_mode,
                            block
                        ]
                    );
                }
                Step::ScaledDequantizeGeneral {
                    codes_byte_off,
                    scale_byte_off,
                    out_off_f32,
                    rows,
                    cols,
                    fmt,
                    scale_mode,
                    block,
                } => {
                    let total = rows * cols;
                    let kernel = crate::kernels::scaled_dequantize_general_kernel(&self.ctx);
                    let (grid, blk) = dispatch_grid_1d(total, 256);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (blk, 1, 1),
                        [
                            &mut arena_ptr,
                            codes_byte_off,
                            scale_byte_off,
                            out_off_f32,
                            rows,
                            cols,
                            fmt,
                            scale_mode,
                            block
                        ]
                    );
                }
                Step::ScaledMatMulDecode {
                    m,
                    k,
                    n,
                    lhs_byte_off,
                    rhs_byte_off,
                    lhs_scale_byte_off,
                    rhs_scale_byte_off,
                    out_off_f32,
                    lhs_fmt,
                    rhs_fmt,
                    scale_mode,
                    block,
                    has_bias,
                    bias_off_f32,
                } => {
                    let kernel = crate::kernels::scaled_matmul_decode_kernel(&self.ctx);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        ((*n).div_ceil(16), (*m).div_ceil(16), 1),
                        (16, 16, 1),
                        [
                            &mut arena_ptr,
                            lhs_byte_off,
                            rhs_byte_off,
                            lhs_scale_byte_off,
                            rhs_scale_byte_off,
                            out_off_f32,
                            m,
                            k,
                            n,
                            lhs_fmt,
                            rhs_fmt,
                            scale_mode,
                            block,
                            has_bias,
                            bias_off_f32
                        ]
                    );
                }
                Step::ScaledGroupedMatMulDecode {
                    m,
                    k,
                    n,
                    num_experts,
                    input_byte_off,
                    weight_byte_off,
                    input_scale_byte_off,
                    weight_scale_byte_off,
                    idx_off_f32,
                    out_off_f32,
                    bias_off_f32,
                    lhs_fmt,
                    rhs_fmt,
                    scale_mode,
                    block,
                    has_bias,
                } => {
                    let kernel = crate::kernels::scaled_grouped_matmul_decode_kernel(&self.ctx);
                    let mut arena_ptr = arena_base;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        ((*n).div_ceil(16), (*m).div_ceil(16), 1),
                        (16, 16, 1),
                        [
                            &mut arena_ptr,
                            input_byte_off,
                            weight_byte_off,
                            input_scale_byte_off,
                            weight_scale_byte_off,
                            idx_off_f32,
                            out_off_f32,
                            bias_off_f32,
                            m,
                            k,
                            n,
                            num_experts,
                            lhs_fmt,
                            rhs_fmt,
                            scale_mode,
                            block,
                            has_bias
                        ]
                    );
                }
                Step::Matmul {
                    m,
                    k,
                    n,
                    a_off_f32,
                    b_off_f32,
                    c_off_f32,
                    batch,
                    a_batch_stride,
                    b_batch_stride,
                    c_batch_stride,
                    has_bias,
                    bias_off_f32,
                    act_id,
                } => {
                    // Tier 0: mixed-precision GemmEx — when B is in
                    // the half-arena, cast activations to f16/bf16
                    // and call hipblasGemmEx with both inputs half +
                    // f32 accumulator. Bias / activation epilogue
                    // runs through the shared matmul_epilogue kernel.
                    // A host whose hipBLAS/Tensile logic library lacks this GPU arch's
                    // GEMM kernels (mixed-GPU rig, incomplete ROCm/Tensile install) makes
                    // hipblasGemmEx / hipBLASLt SEGFAULT *inside* the vendor lib — before
                    // it can return an error we could catch and fall back on. `RLX_ROCM_
                    // NO_VENDOR_GEMM=1` skips the vendor tiers and routes matmul straight
                    // to the custom Tier-4 kernel (no Tensile), which computes correctly.
                    // A one-row matmul (decode) on RDNA goes to the split-K
                    // GEMV first: on a 780M (gfx1103) Qwen3.5-0.8B's decode
                    // matmuls took 1.39 ms there against hipBLAS's 1.81 ms
                    // and the tiled kernel's 1.82 ms. CDNA (MI100) keeps its
                    // order — the GEMV lost there (see Tier 3.5).
                    let gemv_first = *m == 1 && rdna_decode_gemv();
                    let no_vendor = rlx_ir::env::flag("RLX_ROCM_NO_VENDOR_GEMM") || gemv_first;
                    let used_mixed = !no_vendor
                        && try_mixed_precision_gemm_rocm(
                            &self.ctx,
                            &mut self.arena,
                            &mut self.half_act_scratch,
                            self.blas.as_ref(),
                            *m,
                            *k,
                            *n,
                            *batch,
                            *a_off_f32,
                            *b_off_f32,
                            *c_off_f32,
                        );
                    if used_mixed {
                        if *has_bias != 0 || *act_id != 0xFFFFu32 {
                            let kernel = matmul_epilogue_kernel(&self.ctx);
                            let total = m * n * batch;
                            let (grid, block) = dispatch_grid_1d(total, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    &total,
                                    n,
                                    c_off_f32,
                                    has_bias,
                                    bias_off_f32,
                                    act_id
                                ]
                            );
                        }
                        continue;
                    }

                    // Tier 1: hipBLASLt fused (matmul + bias + relu/gelu
                    // in one launch). Only when activation is one of
                    // the two natively fusable; other acts fall through
                    // to plain sgemm + epilogue kernel. Strided-batch
                    // is handled via LAYOUT_ATTR_BATCH_COUNT /
                    // STRIDED_BATCH_OFFSET in matmul_fused.
                    let try_lt = !no_vendor
                        && self.blas_lt.is_some()
                        && self.blas_lt_workspace.is_some()
                        && crate::hipblaslt::act_supported(*act_id);
                    let used_lt = if try_lt {
                        let lt = self.blas_lt.as_ref().unwrap();
                        let workspace = self.blas_lt_workspace.as_ref().unwrap();
                        let epilogue = crate::hipblaslt::epilogue_for(*act_id, *has_bias != 0)
                            .expect("rlx-rocm: act_supported lied");
                        let r = unsafe {
                            crate::hipblaslt::matmul_fused(
                                lt,
                                workspace.ptr,
                                HIPBLASLT_WORKSPACE_BYTES,
                                arena_base,
                                *m,
                                *k,
                                *n,
                                *a_off_f32,
                                *b_off_f32,
                                *c_off_f32,
                                *has_bias != 0,
                                *bias_off_f32,
                                epilogue,
                                *batch,
                                *a_batch_stride,
                                *b_batch_stride,
                                *c_batch_stride,
                                stream,
                            )
                        };
                        if let Err(ref e) = r {
                            log_fallback("matmul.hipblaslt", e);
                        }
                        r.is_ok()
                    } else {
                        false
                    };
                    if used_lt {
                        continue;
                    }

                    // Tier 2: hipBLAS sgemm via raw pointers. Same A↔B
                    // swap trick as the cuBLAS path in rlx-cuda — we
                    // compute the column-major transpose of our row-
                    // major matmul, which gives the right result back.
                    let used_hipblas = if no_vendor {
                        false
                    } else if let Some(blas) = self.blas.as_ref() {
                        let blas = blas.lock().unwrap();
                        let alpha: f32 = 1.0;
                        let beta: f32 = 0.0;
                        let a_dev = arena_base + (*a_off_f32 as u64) * 4;
                        let b_dev = arena_base + (*b_off_f32 as u64) * 4;
                        let c_dev = arena_base + (*c_off_f32 as u64) * 4;
                        let result = unsafe {
                            if *batch == 1 {
                                (blas.runtime.sgemm)(
                                    blas.handle,
                                    HipblasOperation::N,
                                    HipblasOperation::N,
                                    *n as i32,
                                    *m as i32,
                                    *k as i32,
                                    &alpha as *const f32,
                                    b_dev as *const f32,
                                    *n as i32,
                                    a_dev as *const f32,
                                    *k as i32,
                                    &beta as *const f32,
                                    c_dev as *mut f32,
                                    *n as i32,
                                )
                            } else {
                                (blas.runtime.sgemm_strided)(
                                    blas.handle,
                                    HipblasOperation::N,
                                    HipblasOperation::N,
                                    *n as i32,
                                    *m as i32,
                                    *k as i32,
                                    &alpha as *const f32,
                                    b_dev as *const f32,
                                    *n as i32,
                                    *b_batch_stride as i64,
                                    a_dev as *const f32,
                                    *k as i32,
                                    *a_batch_stride as i64,
                                    &beta as *const f32,
                                    c_dev as *mut f32,
                                    *n as i32,
                                    *c_batch_stride as i64,
                                    *batch as i32,
                                )
                            }
                        };
                        if let Err(e) = result.ok() {
                            log_fallback("matmul.hipblasSgemm", e);
                            false
                        } else {
                            true
                        }
                    } else {
                        false
                    };
                    if used_hipblas {
                        // Optional bias / activation post-pass via the
                        // matmul_epilogue kernel (same shared kernel
                        // as rlx-cuda's cuBLAS path).
                        if *has_bias != 0 || *act_id != 0xFFFFu32 {
                            let kernel = matmul_epilogue_kernel(&self.ctx);
                            let total = m * n * batch;
                            let (grid, block) = dispatch_grid_1d(total, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    &total,
                                    n,
                                    c_off_f32,
                                    has_bias,
                                    bias_off_f32,
                                    act_id
                                ]
                            );
                        }
                        continue;
                    }

                    // Tier 3: rocWMMA matrix-core kernel. Opt-in via
                    // `RLX_ROCM_MFMA=1`. f16 multiply / f32 accumulate
                    // — bias / activation run through the shared
                    // matmul_epilogue kernel afterward.
                    if use_mfma() {
                        let kernel = matmul_mfma_kernel(&self.ctx);
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            ((*n).div_ceil(32), (*m).div_ceil(32), *batch),
                            (256, 1, 1),
                            [
                                &mut arena_ptr,
                                m,
                                k,
                                n,
                                a_off_f32,
                                b_off_f32,
                                c_off_f32,
                                batch,
                                a_batch_stride,
                                b_batch_stride,
                                c_batch_stride
                            ]
                        );
                        if *has_bias != 0 || *act_id != 0xFFFFu32 {
                            let kernel = matmul_epilogue_kernel(&self.ctx);
                            let total = m * n * batch;
                            let (grid, block) = dispatch_grid_1d(total, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    &total,
                                    n,
                                    c_off_f32,
                                    has_bias,
                                    bias_off_f32,
                                    act_id
                                ]
                            );
                        }
                        continue;
                    }

                    // Tier 3.5 (opt-in, `RLX_ROCM_GEMV=1`): skinny-m split-K GEMV.
                    // The idea was that for small m (decode) the Tier-4 tiled kernel's
                    // grid is (n/64, 1, batch) — a few dozen blocks that leave the CU
                    // array idle — so splitting K across grid.y should fill the GPU.
                    // MEASURED on the gfx908 MI100 (qwen3-0.6B, RLX_ROCM_NO_VENDOR_GEMM):
                    // neutral at seq=8 (~45ms either way) and a ~31% REGRESSION at
                    // seq=16 (m=16: 61.8ms vs the tiled kernel's 47.1ms). The forward
                    // is launch-bound (1439 kernels ≈ 31µs each), not matmul-bandwidth-
                    // bound, so the extra occupancy is invisible while the acc[16]
                    // register pressure, atomicAdd contention, and 3-launches-per-matmul
                    // cost real time. Kept behind a flag as a documented non-win; the
                    // default rocm fallback stays the faster Tier-4 tiled kernel below.
                    if *m > 0 && *m <= 16 && (gemv_first || rlx_ir::env::flag("RLX_ROCM_GEMV")) {
                        let total = m * n * batch;
                        // Zero C — it is the atomicAdd accumulator.
                        let zk = rms_norm_bwd_zero_kernel(&self.ctx);
                        let (zgrid, zblock) = dispatch_grid_1d(total, 256);
                        crate::launch_kernel!(
                            zk,
                            stream,
                            (zgrid, 1, 1),
                            (zblock, 1, 1),
                            [&mut arena_ptr, c_off_f32, &total]
                        );
                        // Target ~512 concurrent blocks over N by splitting K.
                        let bn = 64u32;
                        let n_blocks = (*n).div_ceil(bn);
                        let k_cap = (*k / 128).clamp(1, 8);
                        let k_splits = (512u32 / n_blocks.max(1)).clamp(1, k_cap);
                        let gk = gemv_splitk_kernel(&self.ctx);
                        crate::launch_kernel!(
                            gk,
                            stream,
                            (n_blocks, k_splits, *batch),
                            (bn, 1, 1),
                            [
                                &mut arena_ptr,
                                m,
                                k,
                                n,
                                a_off_f32,
                                b_off_f32,
                                c_off_f32,
                                batch,
                                a_batch_stride,
                                b_batch_stride,
                                c_batch_stride,
                                &k_splits
                            ]
                        );
                        if *has_bias != 0 || *act_id != 0xFFFFu32 {
                            let kernel = matmul_epilogue_kernel(&self.ctx);
                            let (grid, block) = dispatch_grid_1d(total, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    &total,
                                    n,
                                    c_off_f32,
                                    has_bias,
                                    bias_off_f32,
                                    act_id
                                ]
                            );
                        }
                        continue;
                    }

                    // Tier 4: rlx's own register-tiled kernel. The tile is a
                    // data lookup keyed by (arch, op, shape bucket) rather than
                    // the historical hardcoded 64×64×16 — untuned, the table
                    // returns exactly that tile, so this is the same schedule
                    // until a measurement on this gfx target says otherwise. A
                    // tile this device cannot launch degrades to the default:
                    // the table is a performance hint, never a correctness
                    // dependency.
                    let mut tile = match rlx_gpu_kernels::dispatch::resolve_matmul(
                        crate::kernels::gpu_arch(),
                        *m as usize,
                        *k as usize,
                        *n as usize,
                    ) {
                        rlx_gpu_kernels::dispatch::Choice::MatmulTiled(t) => t,
                        _ => rlx_gpu_kernels::tiles::TileParams::DEFAULT_MATMUL,
                    };
                    let tiled = crate::kernels::matmul_kernel_tiled(&self.ctx, tile);
                    if tiled.is_none() {
                        tile = rlx_gpu_kernels::tiles::TileParams::DEFAULT_MATMUL;
                    }
                    let kernel = match tiled {
                        Some(k) => k,
                        None => matmul_kernel(&self.ctx),
                    };
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        ((*n).div_ceil(tile.bn), (*m).div_ceil(tile.bm), *batch),
                        (tile.bdx, tile.bdy, 1),
                        [
                            &mut arena_ptr,
                            m,
                            k,
                            n,
                            a_off_f32,
                            b_off_f32,
                            c_off_f32,
                            batch,
                            a_batch_stride,
                            b_batch_stride,
                            c_batch_stride,
                            has_bias,
                            bias_off_f32,
                            act_id
                        ]
                    );
                }
                Step::GroupedMatmul {
                    m,
                    k,
                    n,
                    num_experts,
                    in_off,
                    w_off,
                    idx_off,
                    out_off,
                } => {
                    // Hot-on-GPU / cold-on-CPU split (mirrors rlx-cuda). When a
                    // residency mask is installed for this MoE layer (and hipBLAS is
                    // available), hot experts run on-device and cold experts are
                    // offloaded to the host, so cold weights needn't occupy VRAM.
                    let moe_layer = moe_gmm_ord / 3;
                    moe_gmm_ord += 1;
                    let split_mask = self
                        .blas
                        .as_ref()
                        .and(self.moe_resident_for_layer(moe_layer));
                    if let Some(mask) = split_mask {
                        unsafe {
                            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
                        }
                        let mn = *m as usize;
                        let mut idx_host = vec![0.0_f32; mn];
                        let idx_dev = arena_base + (*idx_off as u64) * 4;
                        let dtoh_ok = unsafe {
                            (self.ctx.runtime.hip_memcpy_dtoh)(
                                idx_host.as_mut_ptr() as *mut _,
                                idx_dev,
                                mn * 4,
                            )
                            .ok()
                            .is_ok()
                        };
                        if dtoh_ok {
                            let mut runs: Vec<(u32, u32, u32)> = Vec::new();
                            let mut i = 0usize;
                            while i < mn {
                                let e = idx_host[i] as u32;
                                let mut j = i + 1;
                                while j < mn && (idx_host[j] as u32) == e {
                                    j += 1;
                                }
                                if e < *num_experts {
                                    runs.push((i as u32, j as u32, e));
                                }
                                i = j;
                            }
                            // Hot runs → hipBLAS over the on-device expert stack.
                            if let Some(blas) = self.blas.as_ref() {
                                let blas = blas.lock().unwrap();
                                let alpha: f32 = 1.0;
                                let beta: f32 = 0.0;
                                for (lo, hi, e) in &runs {
                                    // Cold experts handled on the host below.
                                    if !mask.get(*e as usize).copied().unwrap_or(true) {
                                        continue;
                                    }
                                    let rows = hi - lo;
                                    let a_dev = arena_base + ((*in_off + lo * k) as u64) * 4;
                                    let b_dev = arena_base + ((*w_off + e * k * n) as u64) * 4;
                                    let c_dev = arena_base + ((*out_off + lo * n) as u64) * 4;
                                    let r = unsafe {
                                        (blas.runtime.sgemm)(
                                            blas.handle,
                                            HipblasOperation::N,
                                            HipblasOperation::N,
                                            *n as i32,
                                            rows as i32,
                                            *k as i32,
                                            &alpha as *const f32,
                                            b_dev as *const f32,
                                            *n as i32,
                                            a_dev as *const f32,
                                            *k as i32,
                                            &beta as *const f32,
                                            c_dev as *mut f32,
                                            *n as i32,
                                        )
                                    };
                                    if r.ok().is_err() {
                                        log_fallback("grouped_matmul.hipblas.split", r);
                                    }
                                }
                            }
                            // Cold experts → host round-trip.
                            crate::gguf_host::run_moe_cold_experts_from_arena(
                                &self.ctx,
                                &self.arena.buffer,
                                *m as usize,
                                *k as usize,
                                *n as usize,
                                *num_experts as usize,
                                *in_off as usize * 4,
                                *w_off as usize * 4,
                                *idx_off as usize * 4,
                                *out_off as usize * 4,
                                &mask,
                            );
                            continue;
                        }
                        // idx dtoh failed → fall through to the normal path.
                    }
                    // Tier 1: sorted-batch dispatch via hipBLAS. Direct
                    // port from rlx-cuda — sync the stream so prior
                    // writes to idx are visible, dtoh-copy the idx
                    // buffer, walk it for runs, issue one
                    // hipblasSgemm per run when run count <= m/4.
                    // Random idx falls back to the per-token kernel.
                    let used_sorted = if let Some(blas) = self.blas.as_ref() {
                        unsafe {
                            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
                        }
                        let mn = *m as usize;
                        let mut idx_host = vec![0.0_f32; mn];
                        let idx_dev = arena_base + (*idx_off as u64) * 4;
                        let dtoh_ok = unsafe {
                            (self.ctx.runtime.hip_memcpy_dtoh)(
                                idx_host.as_mut_ptr() as *mut _,
                                idx_dev,
                                mn * 4,
                            )
                            .ok()
                            .is_ok()
                        };
                        if dtoh_ok {
                            let mut runs: Vec<(u32, u32, u32)> = Vec::new();
                            let mut i = 0usize;
                            while i < mn {
                                let e = idx_host[i] as u32;
                                let mut j = i + 1;
                                while j < mn && (idx_host[j] as u32) == e {
                                    j += 1;
                                }
                                if e < *num_experts {
                                    runs.push((i as u32, j as u32, e));
                                }
                                i = j;
                            }
                            let threshold = (mn / 4).max(2);
                            if !runs.is_empty() && runs.len() <= threshold {
                                let blas = blas.lock().unwrap();
                                let alpha: f32 = 1.0;
                                let beta: f32 = 0.0;
                                let mut all_ok = true;
                                for (lo, hi, e) in &runs {
                                    let rows = hi - lo;
                                    let a_dev = arena_base + ((*in_off + lo * k) as u64) * 4;
                                    let b_dev = arena_base + ((*w_off + e * k * n) as u64) * 4;
                                    let c_dev = arena_base + ((*out_off + lo * n) as u64) * 4;
                                    let r = unsafe {
                                        (blas.runtime.sgemm)(
                                            blas.handle,
                                            HipblasOperation::N,
                                            HipblasOperation::N,
                                            *n as i32,
                                            rows as i32,
                                            *k as i32,
                                            &alpha as *const f32,
                                            b_dev as *const f32,
                                            *n as i32,
                                            a_dev as *const f32,
                                            *k as i32,
                                            &beta as *const f32,
                                            c_dev as *mut f32,
                                            *n as i32,
                                        )
                                    };
                                    if r.ok().is_err() {
                                        log_fallback("grouped_matmul.hipblas", r);
                                        all_ok = false;
                                        break;
                                    }
                                }
                                all_ok
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if used_sorted {
                        continue;
                    }

                    // Fallback: per-token expert-lookup kernel.
                    let kernel = grouped_matmul_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        ((*n).div_ceil(8), (*m).div_ceil(8), 1),
                        (8, 8, 1),
                        [
                            &mut arena_ptr,
                            m,
                            k,
                            n,
                            num_experts,
                            in_off,
                            w_off,
                            idx_off,
                            out_off
                        ]
                    );
                }
                Step::ScatterAddZero { out_off, out_total } => {
                    let kernel = scatter_add_zero_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*out_total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, out_off, out_total]
                    );
                }
                Step::ScatterAddAcc {
                    out_off,
                    upd_off,
                    idx_off,
                    num_updates,
                    trailing,
                    out_dim,
                } => {
                    let kernel = scatter_add_acc_kernel(&self.ctx);
                    let total = num_updates * trailing;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            out_off,
                            upd_off,
                            idx_off,
                            num_updates,
                            trailing,
                            out_dim
                        ]
                    );
                }
                Step::DequantMatmul {
                    m,
                    k,
                    n,
                    block_size,
                    scheme_id,
                    x_off,
                    w_off,
                    scale_off,
                    zp_off,
                    out_off,
                } => {
                    let kernel = dequant_matmul_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        ((*n).div_ceil(8), (*m).div_ceil(8), 1),
                        (8, 8, 1),
                        [
                            &mut arena_ptr,
                            m,
                            k,
                            n,
                            block_size,
                            scheme_id,
                            x_off,
                            w_off,
                            scale_off,
                            zp_off,
                            out_off
                        ]
                    );
                }
                Step::DequantMatmulMlx {
                    m,
                    k,
                    n,
                    scheme,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    zp_byte_off,
                    out_byte_off,
                } => {
                    if rlx_gpu_host::mlx_dequant_gpu_disabled() {
                        crate::gguf_host::run_dequant_matmul_mlx(
                            &self.ctx,
                            &self.arena.buffer,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                            *scheme,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *scale_byte_off as usize,
                            *zp_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    } else {
                        let (kind, bits, group_size) =
                            scheme.mlx_gpu_launch().unwrap_or_else(|| {
                                panic!("rlx-rocm DequantMatmulMlx: unexpected {scheme:?}")
                            });
                        if *m == 1 {
                            let kernel = dequant_matmul_mlx_gemv_kernel(&self.ctx);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (*n, 1, 1),
                                (256, 1, 1),
                                [
                                    &mut arena_ptr,
                                    k,
                                    n,
                                    &kind,
                                    &bits,
                                    &group_size,
                                    x_byte_off,
                                    w_byte_off,
                                    scale_byte_off,
                                    zp_byte_off,
                                    out_byte_off
                                ]
                            );
                        } else {
                            let n_row_tiles = (*m).div_ceil(8);
                            let kernel = dequant_matmul_mlx_gemm_kernel(&self.ctx);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (*n, n_row_tiles, 1),
                                (256, 1, 1),
                                [
                                    &mut arena_ptr,
                                    m,
                                    k,
                                    n,
                                    &kind,
                                    &bits,
                                    &group_size,
                                    x_byte_off,
                                    w_byte_off,
                                    scale_byte_off,
                                    zp_byte_off,
                                    out_byte_off
                                ]
                            );
                        }
                    }
                }
                Step::DequantMatmulGguf {
                    m,
                    k,
                    n,
                    scheme_id,
                    x_byte_off,
                    w_byte_off,
                    out_byte_off,
                } => {
                    // `RLX_ROCM_GGUF_HOST=1` forces the CPU dequant path — the
                    // twin of rlx-cuda's `RLX_CUDA_GGUF_HOST`, which ROCm lacked.
                    // Bisects "is the GPU dequant/gemm wrong?" from "are the
                    // packed weights even right in the arena?".
                    let use_gpu = self.dequant_scratch_off > 0
                        && self.blas.is_some()
                        && !rlx_ir::env::flag("RLX_ROCM_GGUF_HOST");
                    if rlx_ir::env::flag("RLX_ROCM_GGUF_DIAG") {
                        eprintln!(
                            "[rlx-rocm] DequantMatmulGguf m={m} k={k} n={n} scheme={scheme_id} \
                             use_gpu={use_gpu} scratch_off={} blas={}",
                            self.dequant_scratch_off,
                            self.blas.is_some()
                        );
                    }
                    // Fused m==1 GEMV first: reads the packed weight directly,
                    // so it skips the f32 dequant scratch entirely.
                    if use_gpu
                        && crate::gguf_gpu::gguf_fused_gemv_m1_supported(
                            *scheme_id,
                            *m as usize,
                            *k as usize,
                        )
                        // Default ON since the shared kernel is now HIP-clean
                        // (see RLX_SHFL_ALL_LANES in dequant_matmul_gguf.cu).
                        // 12.5 s -> 1.14 s per token on an MI100, bit-identical
                        // output. Disable with RLX_ROCM_GGUF_FUSED_DISABLE=1.
                        && !rlx_ir::env::flag("RLX_ROCM_GGUF_FUSED_DISABLE")
                    {
                        crate::gguf_gpu::run_dequant_matmul_gguf_gemv_m1(
                            &self.ctx,
                            stream,
                            &self.arena.buffer,
                            *n as usize,
                            *k as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    } else if use_gpu
                        && crate::gguf_gpu::gguf_gemv_rows_supported(
                            *scheme_id,
                            *m as usize,
                            *k as usize,
                        )
                        && !rlx_ir::env::flag("RLX_ROCM_GGUF_FUSED_DISABLE")
                    {
                        // A verify step's 2–4 rows: the GEMV, each row as at m = 1.
                        crate::gguf_gpu::run_dequant_matmul_gguf_gemv_rows(
                            &self.ctx,
                            stream,
                            &self.arena.buffer,
                            *m as usize,
                            *n as usize,
                            *k as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    } else if use_gpu {
                        let blas = self.blas.as_ref().unwrap();
                        crate::gguf_gpu::run_dequant_matmul_gguf_gpu(
                            &self.ctx,
                            stream,
                            &self.arena.buffer,
                            blas,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            self.dequant_scratch_off,
                            *out_byte_off as usize,
                        );
                    } else {
                        crate::gguf_host::run_dequant_matmul_gguf(
                            &self.ctx,
                            &self.arena.buffer,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    }
                }
                Step::DequantMatmulMxFp4x2 {
                    m,
                    k,
                    n,
                    group,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    out_byte_off,
                } => {
                    let use_gpu = self.dequant_scratch_off > 0 && self.blas.is_some();
                    assert!(
                        use_gpu,
                        "rlx-rocm DequantMatMul(MxFp4x2): needs hipBLAS + dequant scratch"
                    );
                    let blas = self.blas.as_ref().unwrap();
                    crate::gguf_gpu::run_dequant_matmul_mxfp4x2_gpu(
                        &self.ctx,
                        stream,
                        &self.arena.buffer,
                        blas,
                        *m as usize,
                        *k as usize,
                        *n as usize,
                        *group as usize,
                        *x_byte_off as usize,
                        *w_byte_off as usize,
                        *scale_byte_off as usize,
                        self.dequant_scratch_off,
                        *out_byte_off as usize,
                    );
                }
                Step::DequantGroupedMatmulGguf {
                    m,
                    k,
                    n,
                    num_experts,
                    scheme_id,
                    x_byte_off,
                    w_byte_off,
                    idx_byte_off,
                    out_byte_off,
                } => {
                    let use_gpu = self.dequant_scratch_off > 0 && self.blas.is_some();
                    if use_gpu {
                        let blas = self.blas.as_ref().unwrap();
                        unsafe {
                            crate::gguf_gpu::run_dequant_grouped_matmul_gguf_gpu(
                                &self.ctx,
                                stream,
                                &self.arena.buffer,
                                blas,
                                *m as usize,
                                *k as usize,
                                *n as usize,
                                *num_experts as usize,
                                *scheme_id,
                                *x_byte_off as usize,
                                *w_byte_off as usize,
                                *idx_byte_off as usize,
                                self.dequant_scratch_off,
                                *out_byte_off as usize,
                            );
                        }
                    } else {
                        crate::gguf_host::run_dequant_grouped_matmul_gguf(
                            &self.ctx,
                            &self.arena.buffer,
                            *m as usize,
                            *k as usize,
                            *n as usize,
                            *num_experts as usize,
                            *scheme_id,
                            *x_byte_off as usize,
                            *w_byte_off as usize,
                            *idx_byte_off as usize,
                            *out_byte_off as usize,
                        );
                    }
                }
                Step::DequantGroupedMatmulMlxHost {
                    m,
                    k,
                    n,
                    num_experts,
                    scheme,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    zp_byte_off,
                    idx_byte_off,
                    out_byte_off,
                    scale_bf16,
                } => {
                    crate::gguf_host::run_dequant_grouped_matmul_mlx(
                        &self.ctx,
                        &self.arena.buffer,
                        *m as usize,
                        *k as usize,
                        *n as usize,
                        *num_experts as usize,
                        *scheme,
                        *x_byte_off as usize,
                        *w_byte_off as usize,
                        *scale_byte_off as usize,
                        *zp_byte_off as usize,
                        *idx_byte_off as usize,
                        *out_byte_off as usize,
                        *scale_bf16,
                    );
                }
                Step::DequantGroupedMatmulMlxNative {
                    m,
                    k,
                    n,
                    num_experts,
                    group_size,
                    x_byte_off,
                    w_byte_off,
                    scale_byte_off,
                    idx_byte_off,
                    out_byte_off,
                } => {
                    // m>1 (prefill, register-safe count) → amortized kernel (decode each
                    // fired expert once, reuse across its rows); else per-element (decode).
                    let amort = *m > 1 && *m <= 16;
                    let kernel = if amort {
                        crate::kernels::dequant_grouped_matmul_mlx_mxfp4_amort_kernel(&self.ctx)
                    } else {
                        crate::kernels::dequant_grouped_matmul_mlx_mxfp4_kernel(&self.ctx)
                    };
                    let grid = if amort {
                        ((*n).div_ceil(256), 1, 1)
                    } else {
                        ((*n).div_ceil(16), (*m).div_ceil(16), 1)
                    };
                    let block = if amort { (256, 1, 1) } else { (16, 16, 1) };
                    let mut arena_ptr = arena_base;
                    // Kernel offsets are u64 (shared with CUDA >4 GiB arenas); widen u32.
                    let x64 = *x_byte_off;
                    let w64 = *w_byte_off;
                    let s64 = *scale_byte_off;
                    let idx64 = *idx_byte_off;
                    let out64 = *out_byte_off;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        grid,
                        block,
                        [
                            &mut arena_ptr,
                            m,
                            k,
                            n,
                            num_experts,
                            group_size,
                            &x64,
                            &w64,
                            &s64,
                            &idx64,
                            &out64
                        ]
                    );
                }
                Step::SelectiveScan {
                    batch,
                    seq,
                    hidden,
                    state_size,
                    x_off,
                    delta_off,
                    a_off,
                    b_off,
                    c_off,
                    out_off,
                } => {
                    let kernel = selective_scan_kernel(&self.ctx);
                    let total = batch * hidden;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            batch,
                            seq,
                            hidden,
                            state_size,
                            x_off,
                            delta_off,
                            a_off,
                            b_off,
                            c_off,
                            out_off
                        ]
                    );
                }
                Step::Fft {
                    src_byte_off,
                    dst_byte_off,
                    outer,
                    n_complex,
                    inverse,
                    norm_tag,
                    dtype_tag,
                    use_gpu,
                } => {
                    if *use_gpu {
                        let norm = rlx_ir::fft::FftNorm::from_tag(*norm_tag);
                        let scale = norm.output_scale(*n_complex as usize, *inverse) as f32;
                        crate::fft_dispatch::run_fft_gpu(
                            &self.ctx,
                            stream,
                            arena_ptr,
                            // FFT dispatch takes f32-element offsets as u32.
                            (*src_byte_off / 4) as u32,
                            (*dst_byte_off / 4) as u32,
                            *outer,
                            *n_complex,
                            *inverse,
                            scale,
                        );
                    } else {
                        crate::fft_host::run_fft1d(
                            &self.ctx,
                            &self.arena.buffer,
                            self.arena.size,
                            *src_byte_off as usize,
                            *dst_byte_off as usize,
                            *outer as usize,
                            *n_complex as usize,
                            *inverse,
                            *norm_tag,
                            rocm_fft_dtype_from_tag(*dtype_tag),
                        );
                    }
                }
                Step::FftQ {
                    src_byte_off,
                    dst_byte_off,
                    outer,
                    n_complex,
                    inverse,
                    norm_tag,
                    scale_tag,
                } => {
                    crate::fft_host::run_fft1d_q(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *n_complex as usize,
                        *inverse,
                        *norm_tag,
                        *scale_tag,
                    );
                }
                Step::WelchPeaksGpu {
                    spec_off,
                    dst_off,
                    welch_batch,
                    n_fft,
                    n_segments,
                    k,
                    n_bins,
                } => {
                    crate::welch_peaks_dispatch::run_welch_peaks_gpu(
                        &self.ctx,
                        stream,
                        arena_ptr,
                        *spec_off,
                        *dst_off,
                        *welch_batch,
                        *n_fft,
                        *n_segments,
                        *k,
                        *n_bins,
                    );
                }
                Step::FftButterflyStage {
                    state_off,
                    out_off,
                    gate_off,
                    rev_off,
                    tw_re_off,
                    tw_im_off,
                    batch,
                    n_fft,
                    stage,
                } => {
                    let kernel = fft_butterfly_stage_kernel(&self.ctx);
                    let block = 256u32;
                    let grid = (*batch).max(1);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            state_off,
                            out_off,
                            gate_off,
                            rev_off,
                            tw_re_off,
                            tw_im_off,
                            batch,
                            n_fft,
                            stage
                        ]
                    );
                }
                Step::LogMelHost { .. }
                | Step::LogMelBackwardHost { .. }
                | Step::WelchPeaksHost { .. } => {}
                Step::Im2ColHost {
                    x_byte_off,
                    col_byte_off,
                    n,
                    c_in,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw_dil,
                    use_gpu,
                } => {
                    if *use_gpu {
                        let kernel = im2col_kernel(&self.ctx);
                        let m_dim = *n * *h_out * *w_out;
                        let k_dim = *c_in * *kh * *kw;
                        let total = m_dim * k_dim;
                        let (grid, block) = dispatch_grid_1d(total, 256);
                        let x_off = *x_byte_off / 4;
                        let col_off = *col_byte_off / 4;
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (grid, 1, 1),
                            (block, 1, 1),
                            [
                                &mut arena_ptr,
                                n,
                                c_in,
                                h,
                                w,
                                h_out,
                                w_out,
                                kh,
                                kw,
                                sh,
                                sw,
                                ph,
                                pw,
                                dh,
                                dw_dil,
                                &x_off,
                                &col_off
                            ]
                        );
                    } else {
                        crate::im2col_host::run_im2col(
                            &self.ctx,
                            &self.arena.buffer,
                            *x_byte_off as usize,
                            *col_byte_off as usize,
                            *n,
                            *c_in,
                            *h,
                            *w,
                            *h_out,
                            *w_out,
                            *kh,
                            *kw,
                            *sh,
                            *sw,
                            *ph,
                            *pw,
                            *dh,
                            *dw_dil,
                        );
                    }
                }
                Step::ReverseHost {
                    src_byte_off,
                    dst_byte_off,
                    dims,
                    rev_mask,
                    elem_bytes,
                } => {
                    crate::host_misc::run_reverse(
                        &self.ctx,
                        &self.arena.buffer,
                        *src_byte_off as usize,
                        *dst_byte_off as usize,
                        dims,
                        rev_mask,
                        *elem_bytes as usize,
                    );
                }
                Step::ArgReduce {
                    src_byte_off,
                    dst_byte_off,
                    outer,
                    reduced,
                    inner,
                    is_max,
                } => {
                    // A block a row for long last-axis rows, else a thread an
                    // output (coalesced over `inner`).
                    let row = *inner == 1 && *reduced > ARGREDUCE_ROW_MIN;
                    let (kernel, grid) = if row {
                        (crate::kernels::argreduce_row_kernel(&self.ctx), *outer)
                    } else {
                        let total = *outer as u64 * *inner as u64;
                        (
                            crate::kernels::argreduce_kernel(&self.ctx),
                            total.div_ceil(256) as u32,
                        )
                    };
                    let (in_off, out_off) = (*src_byte_off / 4, *dst_byte_off / 4);
                    let is_max = *is_max as u32;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            outer,
                            reduced,
                            inner,
                            &in_off,
                            &out_off,
                            &is_max
                        ]
                    );
                }
                Step::AxialRope2d {
                    in_off,
                    out_off,
                    batch,
                    seq,
                    hidden,
                    end_x,
                    end_y,
                    head_dim,
                    num_heads,
                    theta,
                    repeat_factor,
                } => {
                    let n_total = batch * seq * hidden;
                    let kernel = axial_rope2d_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            batch,
                            seq,
                            hidden,
                            end_x,
                            end_y,
                            head_dim,
                            num_heads,
                            repeat_factor,
                            theta,
                            in_off,
                            out_off,
                            &n_total
                        ]
                    );
                }
                Step::GatedDeltaNet {
                    q_byte_off,
                    k_byte_off,
                    v_byte_off,
                    g_byte_off,
                    beta_byte_off,
                    state_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    heads,
                    state_size,
                    use_carry,
                    gate_per_channel,
                } if super::step::gdn_on_device(*use_carry, *state_size) => {
                    // On the GPU, with the state carried in the arena (a decode
                    // step's recurrent state). The host path below downloaded
                    // the operands, ran the recurrence on the CPU and uploaded
                    // the result: 512 ms a launch on a 780M for Qwen3.5-0.8B's
                    // 16 heads × 128², 95% of its stage.
                    let kernel = gated_delta_net_kernel(&self.ctx);
                    // `unsigned long long` offsets in the kernel (f32 elements).
                    let q_off = *q_byte_off / 4;
                    let k_off = *k_byte_off / 4;
                    let v_off = *v_byte_off / 4;
                    let g_off = *g_byte_off / 4;
                    let beta_off = *beta_byte_off / 4;
                    let state_off = *state_byte_off / 4;
                    let dst_off = *dst_byte_off / 4;
                    let carry_u: u32 = 1;
                    let gate_pc_u: u32 = if *gate_per_channel { 1 } else { 0 };
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*batch * *heads, 1, 1),
                        (*state_size, 1, 1),
                        [
                            &mut arena_ptr,
                            &q_off,
                            &k_off,
                            &v_off,
                            &g_off,
                            &beta_off,
                            &state_off,
                            &dst_off,
                            batch,
                            seq,
                            heads,
                            state_size,
                            &carry_u,
                            &gate_pc_u
                        ]
                    );
                }
                Step::GatedDeltaNet {
                    q_byte_off,
                    k_byte_off,
                    v_byte_off,
                    g_byte_off,
                    beta_byte_off,
                    state_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    heads,
                    state_size,
                    use_carry,
                    gate_per_channel,
                } => {
                    crate::gdn_host::run_gated_delta_net(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *q_byte_off as usize,
                        *k_byte_off as usize,
                        *v_byte_off as usize,
                        *g_byte_off as usize,
                        *beta_byte_off as usize,
                        *state_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *heads as usize,
                        *state_size as usize,
                        *use_carry,
                        *gate_per_channel,
                    );
                }
                Step::Lstm {
                    x_byte_off,
                    w_ih_byte_off,
                    w_hh_byte_off,
                    bias_byte_off,
                    h0_byte_off,
                    c0_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    carry,
                } => {
                    crate::lstm_host::run_lstm(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *x_byte_off as usize,
                        *w_ih_byte_off as usize,
                        *w_hh_byte_off as usize,
                        *bias_byte_off as usize,
                        *h0_byte_off as usize,
                        *c0_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *carry,
                    );
                }
                Step::Gru {
                    x_byte_off,
                    w_ih_byte_off,
                    w_hh_byte_off,
                    b_ih_byte_off,
                    b_hh_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    h0_byte_off,
                } => {
                    crate::gru_gpu::run_gru(
                        &self.ctx,
                        stream,
                        &self.arena.buffer,
                        *x_byte_off as usize,
                        *w_ih_byte_off as usize,
                        *w_hh_byte_off as usize,
                        *b_ih_byte_off as usize,
                        *b_hh_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *h0_byte_off as usize,
                    );
                }
                Step::GruHost {
                    x_byte_off,
                    w_ih_byte_off,
                    w_hh_byte_off,
                    b_ih_byte_off,
                    b_hh_byte_off,
                    h0_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    carry,
                } => {
                    crate::gru_host::run_gru(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *x_byte_off as usize,
                        *w_ih_byte_off as usize,
                        *w_hh_byte_off as usize,
                        *b_ih_byte_off as usize,
                        *b_hh_byte_off as usize,
                        *h0_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *carry,
                    );
                }
                Step::Rnn {
                    x_byte_off,
                    w_ih_byte_off,
                    w_hh_byte_off,
                    bias_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    h0_byte_off,
                    relu,
                } => {
                    crate::rnn_gpu::run_rnn(
                        &self.ctx,
                        stream,
                        &self.arena.buffer,
                        *x_byte_off as usize,
                        *w_ih_byte_off as usize,
                        *w_hh_byte_off as usize,
                        *bias_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *h0_byte_off as usize,
                        *relu,
                    );
                }
                Step::RnnHost {
                    x_byte_off,
                    w_ih_byte_off,
                    w_hh_byte_off,
                    bias_byte_off,
                    h0_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    input_size,
                    hidden,
                    num_layers,
                    bidirectional,
                    carry,
                    relu,
                } => {
                    crate::rnn_host::run_rnn(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *x_byte_off as usize,
                        *w_ih_byte_off as usize,
                        *w_hh_byte_off as usize,
                        *bias_byte_off as usize,
                        *h0_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *input_size as usize,
                        *hidden as usize,
                        *num_layers as usize,
                        *bidirectional,
                        *carry,
                        *relu,
                    );
                }
                Step::Mamba2 {
                    x_byte_off,
                    dt_byte_off,
                    a_byte_off,
                    b_byte_off,
                    c_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    heads,
                    head_dim,
                    state_size,
                } => {
                    crate::mamba2_gpu::run_mamba2(
                        &self.ctx,
                        stream,
                        &self.arena.buffer,
                        *x_byte_off as usize,
                        *dt_byte_off as usize,
                        *a_byte_off as usize,
                        *b_byte_off as usize,
                        *c_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *heads as usize,
                        *head_dim as usize,
                        *state_size as usize,
                    );
                }
                Step::Mamba2Host {
                    x_byte_off,
                    dt_byte_off,
                    a_byte_off,
                    b_byte_off,
                    c_byte_off,
                    dst_byte_off,
                    batch,
                    seq,
                    heads,
                    head_dim,
                    state_size,
                } => {
                    crate::mamba2_host::run_mamba2(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *x_byte_off as usize,
                        *dt_byte_off as usize,
                        *a_byte_off as usize,
                        *b_byte_off as usize,
                        *c_byte_off as usize,
                        *dst_byte_off as usize,
                        *batch as usize,
                        *seq as usize,
                        *heads as usize,
                        *head_dim as usize,
                        *state_size as usize,
                    );
                }
                Step::ScanHost { desc } => {
                    crate::scan_host::run_scan(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        desc,
                    );
                }
                Step::HostOp { desc } => {
                    crate::scan_host::run_host_op(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        desc,
                    );
                }
                Step::CpuIndexing { thunk } => {
                    // Anything still here is a shape `plan_indexing` declined at
                    // compile time. No on-device retry: the decision was made
                    // once, on the schedule.
                    crate::scan_host::run_indexing(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        thunk,
                    );
                }
                Step::IndexingNd {
                    kind,
                    n,
                    data_off,
                    idx_off,
                    upd_off,
                    dst_off,
                    dst_len,
                    prologue,
                    meta_idx,
                } => {
                    // Deliberately NOT `scale(*n)`. The `meta` strides are baked
                    // from the full shape, so shrinking only the thread count
                    // would decompose flat positions against the wrong extents.
                    // Running the full count writes a few slots past the active
                    // prefix — slots the arena owns and nothing reads.
                    if *n == 0 {
                        continue;
                    }
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;

                    // Scatter prologue: seed `dst` from `data` (and, for
                    // ScatterElements, zero non-finite slots) before any update
                    // lands. Gathers write every output slot, so they skip it.
                    if let Some(p) = prologue
                        && *dst_len > 0
                    {
                        let kernel = copy_sanitize_kernel(&self.ctx);
                        let (grid, block) = dispatch_grid_1d(*dst_len, 256);
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (grid, 1, 1),
                            (block, 1, 1),
                            [
                                &mut arena_ptr,
                                dst_len,
                                data_off,
                                dst_off,
                                &p.src_len,
                                &p.do_copy,
                                &p.do_sanitize
                            ]
                        );
                    }

                    let (grid, block) = dispatch_grid_1d(*n, 256);
                    match kind {
                        IndexingNdKind::GatherNd {
                            k,
                            slice,
                            tuples_per_batch,
                            batch_stride,
                        } => {
                            let kernel = gather_nd_kernel(&self.ctx);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    n,
                                    data_off,
                                    idx_off,
                                    dst_off,
                                    k,
                                    slice,
                                    tuples_per_batch,
                                    batch_stride,
                                    &mut meta_ptr
                                ]
                            );
                        }
                        IndexingNdKind::GatherElements {
                            rank,
                            axis,
                            axis_dim,
                            data_len,
                        } => {
                            let kernel = gather_elements_kernel(&self.ctx);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    n,
                                    data_off,
                                    idx_off,
                                    dst_off,
                                    data_len,
                                    rank,
                                    axis,
                                    axis_dim,
                                    &mut meta_ptr
                                ]
                            );
                        }
                        IndexingNdKind::ScatterElements {
                            rank,
                            axis,
                            reduction,
                        } => {
                            let red = reduction.code();
                            let kernel = scatter_elements_kernel(&self.ctx);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    n,
                                    upd_off,
                                    idx_off,
                                    dst_off,
                                    dst_len,
                                    rank,
                                    axis,
                                    &red,
                                    &mut meta_ptr
                                ]
                            );
                        }
                        IndexingNdKind::ScatterNd {
                            k,
                            slice,
                            reduction,
                        } => {
                            let red = reduction.code();
                            let kernel = scatter_nd_reduce_kernel(&self.ctx);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [
                                    &mut arena_ptr,
                                    n,
                                    idx_off,
                                    upd_off,
                                    dst_off,
                                    dst_len,
                                    k,
                                    slice,
                                    &red,
                                    &mut meta_ptr
                                ]
                            );
                        }
                    }
                }
                Step::SpdHost {
                    op,
                    out_off,
                    out_shape,
                    inputs,
                } => {
                    crate::spd_host::run_spd(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        op,
                        *out_off,
                        out_shape,
                        inputs,
                    );
                }
                Step::EighNative {
                    in_off,
                    out_off,
                    n,
                    batch,
                } => {
                    crate::eigh_native::run(
                        &self.ctx,
                        stream,
                        &self.arena.buffer,
                        *in_off,
                        *out_off,
                        *n,
                        *batch,
                    );
                }
                Step::DenseSolveNative {
                    a_off,
                    b_off,
                    x_off,
                    n,
                    nrhs,
                } => {
                    crate::dense_solve_native::run_dense(
                        &self.ctx,
                        stream,
                        &self.arena.buffer,
                        *a_off,
                        *b_off,
                        *x_off,
                        *n,
                        *nrhs,
                    );
                }
                Step::BatchedDenseSolveNative {
                    a_off,
                    b_off,
                    x_off,
                    batch,
                    n,
                    nrhs,
                } => {
                    let blas = self
                        .blas
                        .as_ref()
                        .expect("rlx-rocm: BatchedDenseSolveNative requires hipBLAS");
                    let blas = blas.lock().unwrap();
                    crate::dense_solve_native::run_batched(
                        &self.ctx,
                        stream,
                        &blas,
                        &self.arena.buffer,
                        *a_off,
                        *b_off,
                        *x_off,
                        *batch,
                        *n,
                        *nrhs,
                    );
                }
                Step::Llada2GroupLimitedGate {
                    sig_off,
                    route_off,
                    out_off,
                    n_elems,
                    attrs,
                } => {
                    crate::llada2_gate_host::run_llada2_group_limited_gate(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *sig_off as usize,
                        *route_off as usize,
                        *out_off as usize,
                        *n_elems as usize,
                        attrs,
                    );
                }
                Step::MsDeformAttnHost {
                    in_offs,
                    out_off,
                    out_len,
                    attrs,
                } => {
                    crate::ms_deform_attn_host::run_ms_deform_attn(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        in_offs,
                        *out_off as usize,
                        *out_len as usize,
                        attrs,
                    );
                }
                Step::CollectiveHost {
                    name,
                    in_off,
                    in_len,
                    out_off,
                    out_len,
                    attrs,
                } => {
                    crate::collective_host::run_collective(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        name,
                        *in_off as usize,
                        *in_len as usize,
                        *out_off as usize,
                        *out_len as usize,
                        attrs,
                    );
                }
                Step::UmapKnn {
                    pairwise_off,
                    out_off,
                    n,
                    k,
                } if *k >= 1
                    && *k <= 64
                    && !matches!(
                        rlx_ir::env::var("RLX_GPU_UMAP_KNN").as_deref(),
                        Some("0" | "false" | "off")
                    ) =>
                {
                    // On-device top-k: one 256-thread block per row, no copy
                    // of the [n, n] matrix to the host.
                    let kernel = umap_knn_topk_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*n, 1, 1),
                        (256, 1, 1),
                        [&mut arena_ptr, pairwise_off, out_off, n, k]
                    );
                }
                Step::UmapKnn {
                    pairwise_off,
                    out_off,
                    n,
                    k,
                } => {
                    crate::umap_knn_host::run_umap_knn(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *pairwise_off as usize,
                        *out_off as usize,
                        *n as usize,
                        *k as usize,
                    );
                }
                Step::GaussianSplatRender {
                    positions_off,
                    positions_len,
                    scales_off,
                    scales_len,
                    rotations_off,
                    rotations_len,
                    opacities_off,
                    opacities_len,
                    colors_off,
                    colors_len,
                    sh_coeffs_off,
                    sh_coeffs_len,
                    meta_off,
                    dst_off,
                    dst_len,
                    width,
                    height,
                    tile_size,
                    radius_scale,
                    alpha_cutoff,
                    max_splat_steps,
                    transmittance_threshold,
                    max_list_entries,
                } => {
                    #[cfg(feature = "native-splat")]
                    crate::splat_native::run_gaussian_splat_render_native(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *positions_off as usize,
                        *positions_len as usize,
                        *scales_off as usize,
                        *scales_len as usize,
                        *rotations_off as usize,
                        *rotations_len as usize,
                        *opacities_off as usize,
                        *opacities_len as usize,
                        *colors_off as usize,
                        *colors_len as usize,
                        *sh_coeffs_off as usize,
                        *sh_coeffs_len as usize,
                        *meta_off as usize,
                        *dst_off as usize,
                        *width,
                        *height,
                        *tile_size,
                        *radius_scale,
                        *alpha_cutoff,
                        *max_splat_steps,
                        *transmittance_threshold,
                        *max_list_entries,
                    );
                    #[cfg(not(feature = "native-splat"))]
                    crate::splat_host::run_gaussian_splat_render(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *positions_off as usize,
                        *positions_len as usize,
                        *scales_off as usize,
                        *scales_len as usize,
                        *rotations_off as usize,
                        *rotations_len as usize,
                        *opacities_off as usize,
                        *opacities_len as usize,
                        *colors_off as usize,
                        *colors_len as usize,
                        *sh_coeffs_off as usize,
                        *sh_coeffs_len as usize,
                        *meta_off as usize,
                        *dst_off as usize,
                        *dst_len as usize,
                        *width,
                        *height,
                        *tile_size,
                        *radius_scale,
                        *alpha_cutoff,
                        *max_splat_steps,
                        *transmittance_threshold,
                        *max_list_entries,
                    );
                }
                Step::GaussianSplatRenderBackward {
                    positions_off,
                    positions_len,
                    scales_off,
                    scales_len,
                    rotations_off,
                    rotations_len,
                    opacities_off,
                    opacities_len,
                    colors_off,
                    colors_len,
                    sh_coeffs_off,
                    sh_coeffs_len,
                    meta_off,
                    d_loss_off,
                    d_loss_len,
                    packed_off,
                    packed_len,
                    width,
                    height,
                    tile_size,
                    radius_scale,
                    alpha_cutoff,
                    max_splat_steps,
                    transmittance_threshold,
                    max_list_entries,
                    loss_grad_clip,
                    sh_band,
                    max_anisotropy,
                } => {
                    crate::splat_host::run_gaussian_splat_render_backward(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *positions_off as usize,
                        *positions_len as usize,
                        *scales_off as usize,
                        *scales_len as usize,
                        *rotations_off as usize,
                        *rotations_len as usize,
                        *opacities_off as usize,
                        *opacities_len as usize,
                        *colors_off as usize,
                        *colors_len as usize,
                        *sh_coeffs_off as usize,
                        *sh_coeffs_len as usize,
                        *meta_off as usize,
                        *d_loss_off as usize,
                        *d_loss_len as usize,
                        *packed_off as usize,
                        *packed_len as usize,
                        *width,
                        *height,
                        *tile_size,
                        *radius_scale,
                        *alpha_cutoff,
                        *max_splat_steps,
                        *transmittance_threshold,
                        *max_list_entries,
                        *loss_grad_clip,
                        *sh_band,
                        *max_anisotropy,
                    );
                }
                Step::GaussianSplatPrepare {
                    positions_off,
                    positions_len,
                    scales_off,
                    scales_len,
                    rotations_off,
                    rotations_len,
                    opacities_off,
                    opacities_len,
                    colors_off,
                    colors_len,
                    sh_coeffs_off,
                    sh_coeffs_len,
                    meta_off,
                    meta_len,
                    prep_off,
                    prep_len,
                    width,
                    height,
                    tile_size,
                    radius_scale,
                    alpha_cutoff,
                    max_splat_steps,
                    transmittance_threshold,
                    max_list_entries,
                } => {
                    crate::splat_host::run_gaussian_splat_prepare(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *positions_off as usize,
                        *positions_len as usize,
                        *scales_off as usize,
                        *scales_len as usize,
                        *rotations_off as usize,
                        *rotations_len as usize,
                        *opacities_off as usize,
                        *opacities_len as usize,
                        *colors_off as usize,
                        *colors_len as usize,
                        *sh_coeffs_off as usize,
                        *sh_coeffs_len as usize,
                        *meta_off as usize,
                        *meta_len as usize,
                        *prep_off as usize,
                        *prep_len as usize,
                        *width,
                        *height,
                        *tile_size,
                        *radius_scale,
                        *alpha_cutoff,
                        *max_splat_steps,
                        *transmittance_threshold,
                        *max_list_entries,
                    );
                }
                Step::GaussianSplatRasterize {
                    prep_off,
                    prep_len,
                    meta_off,
                    meta_len,
                    dst_off,
                    dst_len,
                    count,
                    width,
                    height,
                    tile_size,
                    alpha_cutoff,
                    max_splat_steps,
                    transmittance_threshold,
                    max_list_entries,
                } => {
                    crate::splat_host::run_gaussian_splat_rasterize(
                        &self.ctx,
                        &self.arena.buffer,
                        self.arena.size,
                        *prep_off as usize,
                        *prep_len as usize,
                        *meta_off as usize,
                        *meta_len as usize,
                        *dst_off as usize,
                        *dst_len as usize,
                        *count as usize,
                        *width,
                        *height,
                        *tile_size,
                        *alpha_cutoff,
                        *max_splat_steps,
                        *transmittance_threshold,
                        *max_list_entries,
                    );
                }
                Step::RmsNormBackwardInput {
                    x_byte_off,
                    gamma_byte_off,
                    beta_byte_off,
                    dy_byte_off,
                    dx_byte_off,
                    rows,
                    h,
                    eps_bits,
                } => {
                    let x_off = *x_byte_off / 4;
                    let gamma_off = *gamma_byte_off / 4;
                    let beta_off = *beta_byte_off / 4;
                    let dy_off = *dy_byte_off / 4;
                    let dx_off = *dx_byte_off / 4;
                    // `unsigned int` parameters: HIP copies the low 4 bytes.
                    debug_assert!(
                        [x_off, gamma_off, beta_off, dy_off, dx_off]
                            .iter()
                            .all(|&o| o <= u32::MAX as u64)
                    );
                    let wrt = 0u32;
                    let kernel = rms_norm_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*rows, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            rows,
                            h,
                            &x_off,
                            &gamma_off,
                            &beta_off,
                            &dy_off,
                            &dx_off,
                            eps_bits,
                            &wrt
                        ]
                    );
                }
                Step::RmsNormBackwardGamma {
                    x_byte_off,
                    gamma_byte_off,
                    beta_byte_off,
                    dy_byte_off,
                    dgamma_byte_off,
                    rows,
                    h,
                    eps_bits,
                } => {
                    let x_off = *x_byte_off / 4;
                    let gamma_off = *gamma_byte_off / 4;
                    let beta_off = *beta_byte_off / 4;
                    let dy_off = *dy_byte_off / 4;
                    let dgamma_off = *dgamma_byte_off / 4;
                    // `unsigned int` parameters: HIP copies the low 4 bytes.
                    debug_assert!(
                        [x_off, gamma_off, beta_off, dy_off, dgamma_off]
                            .iter()
                            .all(|&o| o <= u32::MAX as u64)
                    );
                    let wrt = 1u32;
                    let zk = rms_norm_bwd_zero_kernel(&self.ctx);
                    let (zgrid, zblock) = dispatch_grid_1d(*h, 256);
                    crate::launch_kernel!(
                        zk,
                        stream,
                        (zgrid, 1, 1),
                        (zblock, 1, 1),
                        [&mut arena_ptr, &dgamma_off, h]
                    );
                    let kernel = rms_norm_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*rows, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            rows,
                            h,
                            &x_off,
                            &gamma_off,
                            &beta_off,
                            &dy_off,
                            &dgamma_off,
                            eps_bits,
                            &wrt
                        ]
                    );
                }
                Step::RmsNormBackwardBeta {
                    x_byte_off,
                    gamma_byte_off,
                    beta_byte_off,
                    dy_byte_off,
                    dbeta_byte_off,
                    rows,
                    h,
                    eps_bits,
                } => {
                    let x_off = *x_byte_off / 4;
                    let gamma_off = *gamma_byte_off / 4;
                    let beta_off = *beta_byte_off / 4;
                    let dy_off = *dy_byte_off / 4;
                    let dbeta_off = *dbeta_byte_off / 4;
                    // `unsigned int` parameters: HIP copies the low 4 bytes.
                    debug_assert!(
                        [x_off, gamma_off, beta_off, dy_off, dbeta_off]
                            .iter()
                            .all(|&o| o <= u32::MAX as u64)
                    );
                    let wrt = 2u32;
                    let zk = rms_norm_bwd_zero_kernel(&self.ctx);
                    let (zgrid, zblock) = dispatch_grid_1d(*h, 256);
                    crate::launch_kernel!(
                        zk,
                        stream,
                        (zgrid, 1, 1),
                        (zblock, 1, 1),
                        [&mut arena_ptr, &dbeta_off, h]
                    );
                    let kernel = rms_norm_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*rows, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            rows,
                            h,
                            &x_off,
                            &gamma_off,
                            &beta_off,
                            &dy_off,
                            &dbeta_off,
                            eps_bits,
                            &wrt
                        ]
                    );
                }
                Step::RopeBackward {
                    dy_byte_off,
                    cos_byte_off,
                    sin_byte_off,
                    dx_byte_off,
                    batch,
                    seq,
                    hidden,
                    head_dim,
                    n_rot,
                    cos_len,
                    cos_row_stride,
                    interleaved,
                } => {
                    let dy_off = *dy_byte_off / 4;
                    let cos_off = *cos_byte_off / 4;
                    let sin_off = *sin_byte_off / 4;
                    let dx_off = *dx_byte_off / 4;
                    // `unsigned int` parameters: HIP copies the low 4 bytes.
                    debug_assert!(
                        [dy_off, cos_off, sin_off, dx_off]
                            .iter()
                            .all(|&o| o <= u32::MAX as u64)
                    );
                    let interleaved_u: u32 = *interleaved as u32;
                    let kernel = rope_backward_kernel(&self.ctx);
                    let total = batch * seq * hidden;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            batch,
                            seq,
                            hidden,
                            head_dim,
                            n_rot,
                            &dy_off,
                            &cos_off,
                            &sin_off,
                            &dx_off,
                            cos_len,
                            cos_row_stride,
                            &interleaved_u
                        ]
                    );
                }
                Step::CumsumBackward {
                    dy_byte_off,
                    dx_byte_off,
                    rows,
                    cols,
                    exclusive,
                } => {
                    let dy_off = *dy_byte_off / 4;
                    let dx_off = *dx_byte_off / 4;
                    let excl = if *exclusive { 1u32 } else { 0u32 };
                    let kernel = cumsum_backward_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*rows, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, rows, cols, &dy_off, &dx_off, &excl]
                    );
                }
                Step::GatherBackward {
                    dy_byte_off,
                    indices_byte_off,
                    dst_byte_off,
                    outer,
                    axis_dim,
                    num_idx,
                    trailing,
                } => {
                    let dy_off = *dy_byte_off / 4;
                    let idx_off = *indices_byte_off / 4;
                    let dst_off = *dst_byte_off / 4;
                    let total = *outer * *axis_dim * *trailing;
                    if total > 0 {
                        let zk = rms_norm_bwd_zero_kernel(&self.ctx);
                        let (zgrid, zblock) = dispatch_grid_1d(total, 256);
                        crate::launch_kernel!(
                            zk,
                            stream,
                            (zgrid, 1, 1),
                            (zblock, 1, 1),
                            [&mut arena_ptr, &dst_off, &total]
                        );
                    }
                    let kernel = gather_backward_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*outer, (num_idx * trailing).div_ceil(256), 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            outer,
                            axis_dim,
                            num_idx,
                            trailing,
                            &dy_off,
                            &idx_off,
                            &dst_off
                        ]
                    );
                }
                Step::MaxPool2dBackward {
                    x_byte_off,
                    dy_byte_off,
                    dx_byte_off,
                    n,
                    c,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                } => {
                    let kernel = maxpool2d_backward_kernel(&self.ctx);
                    let total = n * c * h * w;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    let x_o = (*x_byte_off / 4) as u32;
                    let dy_o = (*dy_byte_off / 4) as u32;
                    let dx_o = (*dx_byte_off / 4) as u32;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c,
                            h,
                            w,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            &x_o,
                            &dy_o,
                            &dx_o
                        ]
                    );
                }
                Step::Conv2dBackwardInput {
                    dy_byte_off,
                    w_byte_off,
                    dx_byte_off,
                    n,
                    c_in,
                    h,
                    w_in,
                    c_out,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    groups,
                } => {
                    // Shared gather kernel (CUDA falls back here when cuDNN is
                    // absent / forced off). No MIOpen backward path yet.
                    let kernel = conv2d_backward_input_kernel(&self.ctx);
                    let total = n * c_in * h * w_in;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    let (dy_e, w_e, dx_e) = (
                        (*dy_byte_off / 4) as u32,
                        (*w_byte_off / 4) as u32,
                        (*dx_byte_off / 4) as u32,
                    );
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            h,
                            w_in,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw,
                            groups,
                            &dy_e,
                            &w_e,
                            &dx_e
                        ]
                    );
                }
                Step::Conv2dBackwardWeight {
                    x_byte_off,
                    dy_byte_off,
                    dw_byte_off,
                    n,
                    c_in,
                    h,
                    w,
                    c_out,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw_dil,
                    groups,
                } => {
                    let kernel = conv2d_backward_weight_kernel(&self.ctx);
                    let c_in_per_g = c_in / groups;
                    let total = c_out * c_in_per_g * kh * kw;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    let (x_e, dy_e, dw_e) = (
                        (*x_byte_off / 4) as u32,
                        (*dy_byte_off / 4) as u32,
                        (*dw_byte_off / 4) as u32,
                    );
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            h,
                            w,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw_dil,
                            groups,
                            &x_e,
                            &dy_e,
                            &dw_e
                        ]
                    );
                }
                Step::MaxPool3dBackward {
                    x_byte_off,
                    dy_byte_off,
                    dx_byte_off,
                    n,
                    c,
                    d,
                    h,
                    w,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                } => {
                    let kernel = maxpool3d_backward_kernel(&self.ctx);
                    let total = n * c * d * h * w;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    let x_o = (*x_byte_off / 4) as u32;
                    let dy_o = (*dy_byte_off / 4) as u32;
                    let dx_o = (*dx_byte_off / 4) as u32;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c,
                            d,
                            h,
                            w,
                            d_out,
                            h_out,
                            w_out,
                            kd,
                            kh,
                            kw,
                            sd,
                            sh,
                            sw,
                            pd,
                            ph,
                            pw,
                            &x_o,
                            &dy_o,
                            &dx_o
                        ]
                    );
                }
                Step::Conv3dBackwardInput {
                    dy_byte_off,
                    w_byte_off,
                    dx_byte_off,
                    n,
                    c_in,
                    d,
                    h,
                    w_in,
                    c_out,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    dd,
                    dh,
                    dw,
                    groups,
                } => {
                    let kernel = conv3d_backward_input_kernel(&self.ctx);
                    let total = n * c_in * d * h * w_in;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    let (dy_e, w_e, dx_e) = (
                        (*dy_byte_off / 4) as u32,
                        (*w_byte_off / 4) as u32,
                        (*dx_byte_off / 4) as u32,
                    );
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            d,
                            h,
                            w_in,
                            d_out,
                            h_out,
                            w_out,
                            kd,
                            kh,
                            kw,
                            sd,
                            sh,
                            sw,
                            pd,
                            ph,
                            pw,
                            dd,
                            dh,
                            dw,
                            groups,
                            &dy_e,
                            &w_e,
                            &dx_e
                        ]
                    );
                }
                Step::Conv3dBackwardWeight {
                    x_byte_off,
                    dy_byte_off,
                    dw_byte_off,
                    n,
                    c_in,
                    d,
                    h,
                    w,
                    c_out,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    dd,
                    dh,
                    dw_dil,
                    groups,
                } => {
                    let kernel = conv3d_backward_weight_kernel(&self.ctx);
                    let c_in_per_g = c_in / groups;
                    let total = c_out * c_in_per_g * kd * kh * kw;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    let (x_e, dy_e, dw_e) = (
                        (*x_byte_off / 4) as u32,
                        (*dy_byte_off / 4) as u32,
                        (*dw_byte_off / 4) as u32,
                    );
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            d,
                            h,
                            w,
                            d_out,
                            h_out,
                            w_out,
                            kd,
                            kh,
                            kw,
                            sd,
                            sh,
                            sw,
                            pd,
                            ph,
                            pw,
                            dd,
                            dh,
                            dw_dil,
                            groups,
                            &x_e,
                            &dy_e,
                            &dw_e
                        ]
                    );
                }
                Step::LayerNorm2d {
                    src_off,
                    g_off,
                    b_off,
                    dst_off,
                    n,
                    c,
                    h,
                    w,
                    eps_bits,
                } => {
                    let kernel = layer_norm2d_kernel(&self.ctx);
                    let total = n * h * w;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            src_off,
                            g_off,
                            b_off,
                            dst_off,
                            n,
                            c,
                            h,
                            w,
                            eps_bits
                        ]
                    );
                }
                Step::ConvTranspose2d {
                    src_off,
                    w_off,
                    dst_off,
                    n,
                    c_in,
                    h,
                    w_in,
                    c_out,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    groups,
                } => {
                    let kernel = conv_transpose2d_kernel(&self.ctx);
                    let total = n * c_out * h_out * w_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            src_off,
                            w_off,
                            dst_off,
                            n,
                            c_in,
                            h,
                            w_in,
                            c_out,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw,
                            groups
                        ]
                    );
                }
                Step::ConvTranspose3d {
                    n,
                    c_in,
                    c_out,
                    d,
                    h,
                    w,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    dd,
                    dh,
                    dw,
                    groups,
                    in_off,
                    w_off,
                    out_off,
                } => {
                    let kernel = conv_transpose3d_kernel(&self.ctx);
                    let total = n * c_out * d_out * h_out * w_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            d,
                            h,
                            w,
                            d_out,
                            h_out,
                            w_out,
                            kd,
                            kh,
                            kw,
                            sd,
                            sh,
                            sw,
                            pd,
                            ph,
                            pw,
                            dd,
                            dh,
                            dw,
                            groups,
                            in_off,
                            w_off,
                            out_off
                        ]
                    );
                }
                Step::FusedSwiGLU {
                    in_off,
                    out_off,
                    n_half,
                    total,
                    gate_first,
                } => {
                    let kernel = fused_swiglu_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, n_half, total, gate_first, in_off, out_off]
                    );
                }
                Step::GroupNorm {
                    src_off,
                    g_off,
                    b_off,
                    dst_off,
                    n,
                    c,
                    h,
                    w,
                    num_groups,
                    eps_bits,
                    act,
                    alpha_bits,
                    stats_off,
                } => {
                    // Split: per-chunk statistics, then merge + normalise, one
                    // block a chunk (`group_norm.cu`), as rlx-cuda.
                    let plane = *h * *w;
                    let count = (*c / (*num_groups).max(1)) * plane;
                    let chunks = count.div_ceil(super::compile::GN_CHUNK).max(1);
                    let stats = group_norm_stats_kernel(&self.ctx);
                    crate::launch_kernel!(
                        stats,
                        stream,
                        (chunks, *n * *num_groups, 1),
                        (256, 1, 1),
                        [&mut arena_ptr, src_off, stats_off, c, &plane, num_groups]
                    );
                    let apply = group_norm_apply_kernel(&self.ctx);
                    crate::launch_kernel!(
                        apply,
                        stream,
                        (chunks, *n * *num_groups, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            src_off,
                            g_off,
                            b_off,
                            dst_off,
                            stats_off,
                            c,
                            &plane,
                            num_groups,
                            eps_bits,
                            act,
                            alpha_bits
                        ]
                    );
                }
                Step::GroupNormBackwardInput {
                    x_off,
                    gamma_off,
                    dy_off,
                    out_off,
                    n,
                    c,
                    h,
                    w,
                    num_groups,
                    eps_bits,
                } => {
                    let kernel = group_norm_bwd_input_kernel(&self.ctx);
                    let grid = n * num_groups;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            x_off,
                            gamma_off,
                            dy_off,
                            out_off,
                            n,
                            c,
                            h,
                            w,
                            num_groups,
                            eps_bits
                        ]
                    );
                }
                Step::GroupNormBackwardGamma {
                    x_off,
                    dy_off,
                    out_off,
                    n,
                    c,
                    h,
                    w,
                    num_groups,
                    eps_bits,
                } => {
                    let kernel = group_norm_bwd_gamma_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (1, 1, 1),
                        (1, 1, 1),
                        [
                            &mut arena_ptr,
                            x_off,
                            dy_off,
                            out_off,
                            n,
                            c,
                            h,
                            w,
                            num_groups,
                            eps_bits
                        ]
                    );
                }
                Step::GroupNormBackwardBeta {
                    dy_off,
                    out_off,
                    n,
                    c,
                    h,
                    w,
                } => {
                    let kernel = group_norm_bwd_beta_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (1, 1, 1),
                        (1, 1, 1),
                        [&mut arena_ptr, dy_off, out_off, n, c, h, w]
                    );
                }
                Step::BatchNormInference {
                    src_off,
                    g_off,
                    b_off,
                    mean_off,
                    var_off,
                    dst_off,
                    count,
                    channels,
                    eps_bits,
                } => {
                    let kernel = batch_norm_inference_kernel(&self.ctx);
                    let n = count * channels;
                    let (grid, block) = dispatch_grid_1d(n, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            src_off,
                            g_off,
                            b_off,
                            mean_off,
                            var_off,
                            dst_off,
                            count,
                            channels,
                            eps_bits
                        ]
                    );
                }
                Step::BatchNormInferenceBackwardInput {
                    gamma_off,
                    var_off,
                    dy_off,
                    out_off,
                    count,
                    channels,
                    eps_bits,
                } => {
                    let kernel = batch_norm_inference_bwd_input_kernel(&self.ctx);
                    let n = count * channels;
                    let (grid, block) = dispatch_grid_1d(n, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            gamma_off,
                            var_off,
                            dy_off,
                            out_off,
                            count,
                            channels,
                            eps_bits
                        ]
                    );
                }
                Step::BatchNormInferenceBackwardGamma {
                    x_off,
                    mean_off,
                    var_off,
                    dy_off,
                    out_off,
                    count,
                    channels,
                    eps_bits,
                } => {
                    let kernel = batch_norm_inference_bwd_gamma_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*channels, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            x_off,
                            mean_off,
                            var_off,
                            dy_off,
                            out_off,
                            count,
                            channels,
                            eps_bits
                        ]
                    );
                }
                Step::BatchNormInferenceBackwardBeta {
                    dy_off,
                    out_off,
                    count,
                    channels,
                } => {
                    let kernel = batch_norm_inference_bwd_beta_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*channels, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, dy_off, out_off, count, channels]
                    );
                }
                Step::LayerNormBackwardInput {
                    x_off,
                    gamma_off,
                    dy_off,
                    out_off,
                    rows,
                    h,
                    eps_bits,
                } => {
                    let kernel = layer_norm_bwd_input_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (*rows, 1, 1),
                        (256, 1, 1),
                        [
                            &mut arena_ptr,
                            rows,
                            h,
                            x_off,
                            gamma_off,
                            dy_off,
                            out_off,
                            eps_bits
                        ]
                    );
                }
                Step::LayerNormBackwardGamma {
                    x_off,
                    dy_off,
                    out_off,
                    rows,
                    h,
                    eps_bits,
                } => {
                    let kernel = layer_norm_bwd_gamma_kernel(&self.ctx);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (1, 1, 1),
                        (1, 1, 1),
                        [&mut arena_ptr, rows, h, x_off, dy_off, out_off, eps_bits]
                    );
                }
                Step::FakeQuantizeFixed {
                    in_off,
                    scale_off,
                    out_off,
                    n,
                    chan_dim,
                    inner,
                    q_max_bits,
                } => {
                    let kernel = fake_quantize_fixed_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_max_bits,
                            in_off,
                            scale_off,
                            out_off
                        ]
                    );
                }
                Step::DoubleSingle { args } => {
                    if args.len > 0 {
                        let kernel = crate::kernels::double_single_kernel(&self.ctx);
                        let (grid, block_dim) = dispatch_grid_1d(args.len, 256);
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (grid, 1, 1),
                            (block_dim, 1, 1),
                            [&mut arena_ptr, args]
                        );
                    }
                }
                Step::RoundToFormat {
                    in_off,
                    amax_off,
                    out_off,
                    n,
                    last_dim,
                    block,
                    mode,
                    man_bits,
                    emin,
                    emax,
                    max_bits,
                } => {
                    let kernel = round_to_format_kernel(&self.ctx);
                    let threads = if *mode >= 2 {
                        (*n / (*last_dim).max(1)) * (*last_dim).max(1).div_ceil((*block).max(1))
                    } else {
                        *n
                    };
                    let (grid, block_dim) = dispatch_grid_1d(threads.max(1), 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block_dim, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            last_dim,
                            block,
                            mode,
                            man_bits,
                            emin,
                            emax,
                            max_bits,
                            in_off,
                            amax_off,
                            out_off
                        ]
                    );
                }
                Step::FakeQuantizePerBatch {
                    in_off,
                    out_off,
                    n,
                    chan_dim,
                    inner,
                    q_max_bits,
                } => {
                    let kernel = fake_quantize_perbatch_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*chan_dim, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_max_bits,
                            in_off,
                            out_off
                        ]
                    );
                }
                Step::FakeQuantizeEma {
                    in_off,
                    scale_off,
                    out_off,
                    n,
                    chan_dim,
                    inner,
                    q_max_bits,
                    decay_bits,
                } => {
                    let kernel = fake_quantize_ema_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*chan_dim, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_max_bits,
                            decay_bits,
                            in_off,
                            scale_off,
                            out_off
                        ]
                    );
                }
                Step::QuantizeI8 {
                    in_off,
                    q_byte_off,
                    n,
                    chan_dim,
                    inner,
                    meta_idx,
                } => {
                    let kernel = quantize_i8_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n, 256);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            in_off,
                            q_byte_off,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::DequantizeI8 {
                    q_byte_off,
                    out_off,
                    n,
                    chan_dim,
                    inner,
                    meta_idx,
                } => {
                    let kernel = dequantize_i8_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n, 256);
                    let mut meta_ptr = self.meta_buffers[*meta_idx].ptr;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_byte_off,
                            out_off,
                            &mut meta_ptr
                        ]
                    );
                }
                Step::QMatMul {
                    m,
                    k,
                    n,
                    x_byte_off,
                    w_byte_off,
                    bias_off,
                    out_byte_off,
                    x_zp,
                    w_zp,
                    out_zp,
                    mult_bits,
                } => {
                    let total = *m * *n;
                    let kernel = q_matmul_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            m,
                            k,
                            n,
                            x_byte_off,
                            w_byte_off,
                            bias_off,
                            out_byte_off,
                            x_zp,
                            w_zp,
                            out_zp,
                            mult_bits
                        ]
                    );
                }
                Step::QConv2d {
                    n,
                    c_in,
                    c_out,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    groups,
                    x_byte_off,
                    w_byte_off,
                    bias_off,
                    out_byte_off,
                    x_zp,
                    w_zp,
                    out_zp,
                    mult_bits,
                } => {
                    let total = *n * *c_out * *h_out * *w_out;
                    let kernel = q_conv2d_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            h,
                            w,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            dh,
                            dw,
                            groups,
                            x_byte_off,
                            w_byte_off,
                            bias_off,
                            out_byte_off,
                            x_zp,
                            w_zp,
                            out_zp,
                            mult_bits
                        ]
                    );
                }
                Step::FakeQuantizeLsqBwdX {
                    x_off,
                    scale_off,
                    dy_off,
                    dx_off,
                    n,
                    chan_dim,
                    inner,
                    q_max_bits,
                } => {
                    let kernel = fake_quantize_lsq_bwd_x_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*n, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_max_bits,
                            x_off,
                            scale_off,
                            dy_off,
                            dx_off
                        ]
                    );
                }
                Step::FakeQuantizeLsqBwdScale {
                    x_off,
                    scale_off,
                    dy_off,
                    dscale_off,
                    n,
                    chan_dim,
                    inner,
                    q_max_bits,
                } => {
                    let kernel = fake_quantize_lsq_bwd_scale_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*chan_dim, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_max_bits,
                            x_off,
                            scale_off,
                            dy_off,
                            dscale_off
                        ]
                    );
                }
                Step::FakeQuantizeBackward {
                    x_off,
                    dy_off,
                    dx_off,
                    n,
                    chan_dim,
                    inner,
                    q_max_bits,
                    ste_kind,
                } => {
                    let kernel = fake_quantize_backward_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(*chan_dim, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            chan_dim,
                            inner,
                            q_max_bits,
                            ste_kind,
                            x_off,
                            dy_off,
                            dx_off
                        ]
                    );
                }
                Step::ResizeNearest2x {
                    src_off,
                    dst_off,
                    n,
                    c,
                    h,
                    w,
                } => {
                    let kernel = resize_nearest_2x_kernel(&self.ctx);
                    let total = n * c * h * 2 * w * 2;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, src_off, dst_off, n, c, h, w]
                    );
                }
                Step::Interpolate3d {
                    src_off,
                    dst_off,
                    n,
                    c,
                    d_in,
                    h_in,
                    w_in,
                    d_out,
                    h_out,
                    w_out,
                } => {
                    let kernel = interpolate3d_kernel(&self.ctx);
                    let total = n * c * d_out * h_out * w_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            src_off,
                            dst_off,
                            n,
                            c,
                            d_in,
                            h_in,
                            w_in,
                            d_out,
                            h_out,
                            w_out
                        ]
                    );
                }
                Step::ComplexCast {
                    n,
                    in_byte_off,
                    out_byte_off,
                    mode,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = complex_cast_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    // f32-element offsets as u64 — the kernel declares its offset
                    // params `unsigned long long`, so passing a u32 here would
                    // leave the high word as stack garbage → illegal address.
                    let in_off: u64 = *in_byte_off / 4;
                    let out_off: u64 = *out_byte_off / 4;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, &in_off, &out_off, mode]
                    );
                }
                Step::BinaryC64 {
                    n,
                    a_byte_off,
                    b_byte_off,
                    c_byte_off,
                    op,
                    n_a,
                    n_b,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = binary_c64_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    // f32-element offsets as u64 (kernel params are u64 — see above).
                    let a_off: u64 = *a_byte_off / 4;
                    let b_off: u64 = *b_byte_off / 4;
                    let c_off: u64 = *c_byte_off / 4;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, &a_off, &b_off, &c_off, op, n_a, n_b]
                    );
                }
                Step::ComplexNormSq {
                    n,
                    src_byte_off,
                    dst_byte_off,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = complex_norm_sq_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    let src_off: u64 = *src_byte_off / 4;
                    let dst_off: u64 = *dst_byte_off / 4;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, &src_off, &dst_off]
                    );
                }
                Step::ComplexNormSqBackward {
                    n,
                    z_byte_off,
                    g_byte_off,
                    dz_byte_off,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = complex_norm_sq_backward_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    let z_off: u64 = *z_byte_off / 4;
                    let g_off: u64 = *g_byte_off / 4;
                    let dz_off: u64 = *dz_byte_off / 4;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, &z_off, &g_off, &dz_off]
                    );
                }
                Step::ConjugateC64 {
                    n,
                    src_byte_off,
                    dst_byte_off,
                } => {
                    let n_s = scale(*n);
                    if n_s == 0 {
                        continue;
                    }
                    let kernel = conjugate_c64_kernel(&self.ctx);
                    let (grid, block) = dispatch_grid_1d(n_s, 256);
                    let src_off: u64 = *src_byte_off / 4;
                    let dst_off: u64 = *dst_byte_off / 4;
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [&mut arena_ptr, &n_s, &src_off, &dst_off]
                    );
                }
                Step::Pool1d {
                    n,
                    c,
                    l,
                    l_out,
                    kl,
                    sl,
                    pl,
                    op,
                    in_off,
                    out_off,
                } => {
                    let kernel = pool1d_kernel(&self.ctx);
                    let total = n * c * l_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c,
                            l,
                            l_out,
                            kl,
                            sl,
                            pl,
                            op,
                            in_off,
                            out_off
                        ]
                    );
                }
                Step::Pool2d {
                    n,
                    c,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    op,
                    in_off,
                    out_off,
                } => {
                    let kernel = pool2d_kernel(&self.ctx);
                    let total = n * c * h_out * w_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c,
                            h,
                            w,
                            h_out,
                            w_out,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            op,
                            in_off,
                            out_off
                        ]
                    );
                }
                Step::Pool3d {
                    n,
                    c,
                    d,
                    h,
                    w,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    op,
                    in_off,
                    out_off,
                } => {
                    let kernel = pool3d_kernel(&self.ctx);
                    let total = n * c * d_out * h_out * w_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c,
                            d,
                            h,
                            w,
                            d_out,
                            h_out,
                            w_out,
                            kd,
                            kh,
                            kw,
                            sd,
                            sh,
                            sw,
                            pd,
                            ph,
                            pw,
                            op,
                            in_off,
                            out_off
                        ]
                    );
                }
                Step::Conv1d {
                    n,
                    c_in,
                    c_out,
                    l,
                    l_out,
                    kl,
                    sl,
                    pl,
                    dl,
                    groups,
                    in_off,
                    w_off,
                    out_off,
                } => {
                    // Tier 1: MIOpen forward conv as a degenerate 2-D
                    // conv (H=kh=sh=1, ph=0, dh=1). Same trick rlx-cuda
                    // uses in conv1d.
                    let used_miopen = if let (Some(dnn), Some(workspace)) =
                        (self.dnn.as_ref(), self.dnn_workspace.as_ref())
                    {
                        let r = unsafe {
                            crate::miopen::conv2d_forward(
                                dnn,
                                workspace.ptr,
                                MIOPEN_WORKSPACE_BYTES,
                                arena_base,
                                *n,
                                *c_in,
                                *c_out,
                                /*h*/ 1,
                                *l,
                                /*h_out*/ 1,
                                *l_out,
                                /*kh*/ 1,
                                *kl,
                                /*sh*/ 1,
                                *sl,
                                /*ph*/ 0,
                                *pl,
                                *groups,
                                *in_off,
                                *w_off,
                                *out_off,
                            )
                        };
                        if let Err(ref e) = r {
                            log_fallback("conv1d.miopen", e);
                        }
                        r.is_ok() && *dl == 1
                    } else {
                        false
                    };
                    if used_miopen {
                        continue;
                    }

                    let kernel = conv1d_kernel(&self.ctx);
                    let total = n * c_out * l_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            l,
                            l_out,
                            kl,
                            sl,
                            pl,
                            dl,
                            groups,
                            in_off,
                            w_off,
                            out_off
                        ]
                    );
                }
                Step::Conv2d {
                    n,
                    c_in,
                    c_out,
                    h,
                    w,
                    h_out,
                    w_out,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    dh,
                    dw,
                    groups,
                    in_off,
                    w_off,
                    out_off,
                    has_bias,
                    bias_off_f32,
                    act_id,
                    has_residual,
                    residual_off_f32,
                } => {
                    // Tier 1: MIOpen forward conv. Bounded to dilation=1
                    // for now since MIOpen's miopenInitConvolutionDescriptor
                    // takes a dilation_h/dilation_w pair (no nd version
                    // here); when dh != 1 || dw != 1 we fall through.
                    // MIOpen has no fused conv-bias-act; epilogue runs below
                    // after either MIOpen or the direct kernel.
                    let used_miopen = if let (Some(dnn), Some(workspace), 1, 1) =
                        (self.dnn.as_ref(), self.dnn_workspace.as_ref(), *dh, *dw)
                    {
                        let r = unsafe {
                            crate::miopen::conv2d_forward(
                                dnn,
                                workspace.ptr,
                                MIOPEN_WORKSPACE_BYTES,
                                arena_base,
                                *n,
                                *c_in,
                                *c_out,
                                *h,
                                *w,
                                *h_out,
                                *w_out,
                                *kh,
                                *kw,
                                *sh,
                                *sw,
                                *ph,
                                *pw,
                                *groups,
                                *in_off,
                                *w_off,
                                *out_off,
                            )
                        };
                        if let Err(ref e) = r {
                            log_fallback("conv2d.miopen", e);
                        }
                        r.is_ok()
                    } else {
                        false
                    };
                    if !used_miopen {
                        // Fallback: custom direct-convolution kernel.
                        let kernel = conv2d_kernel(&self.ctx);
                        let total = n * c_out * h_out * w_out;
                        let (grid, block) = dispatch_grid_1d(total, 256);
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (grid, 1, 1),
                            (block, 1, 1),
                            [
                                &mut arena_ptr,
                                n,
                                c_in,
                                c_out,
                                h,
                                w,
                                h_out,
                                w_out,
                                kh,
                                kw,
                                sh,
                                sw,
                                ph,
                                pw,
                                dh,
                                dw,
                                groups,
                                in_off,
                                w_off,
                                out_off
                            ]
                        );
                    }
                    // Fold bias + activation (+ optional residual) after the
                    // forward conv — same epilogue CUDA uses without cuDNN.
                    if *has_bias != 0 {
                        let ep = conv_bias_act_epilogue_kernel(&self.ctx);
                        let total = n * c_out * h_out * w_out;
                        let hw = h_out * w_out;
                        let (grid, block) = dispatch_grid_1d(total, 256);
                        crate::launch_kernel!(
                            ep,
                            stream,
                            (grid, 1, 1),
                            (block, 1, 1),
                            [
                                &mut arena_ptr,
                                &total,
                                &hw,
                                c_out,
                                out_off,
                                has_bias,
                                bias_off_f32,
                                act_id,
                                has_residual,
                                residual_off_f32
                            ]
                        );
                    }
                }
                Step::Conv3d {
                    n,
                    c_in,
                    c_out,
                    d,
                    h,
                    w,
                    d_out,
                    h_out,
                    w_out,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    dd,
                    dh,
                    dw,
                    groups,
                    in_off,
                    w_off,
                    out_off,
                } => {
                    // Tier 1: MIOpen nd-conv. NCDHW input/output, 5-D
                    // KCDHW filter, 3-D pads/strides/dilations.
                    let used_miopen = if let (Some(dnn), Some(workspace)) =
                        (self.dnn.as_ref(), self.dnn_workspace.as_ref())
                    {
                        let r = unsafe {
                            crate::miopen::conv3d_forward(
                                dnn,
                                workspace.ptr,
                                MIOPEN_WORKSPACE_BYTES,
                                arena_base,
                                *n,
                                *c_in,
                                *c_out,
                                *d,
                                *h,
                                *w,
                                *d_out,
                                *h_out,
                                *w_out,
                                *kd,
                                *kh,
                                *kw,
                                *sd,
                                *sh,
                                *sw,
                                *pd,
                                *ph,
                                *pw,
                                *dd,
                                *dh,
                                *dw,
                                *groups,
                                *in_off,
                                *w_off,
                                *out_off,
                            )
                        };
                        if let Err(ref e) = r {
                            log_fallback("conv3d.miopen", e);
                        }
                        r.is_ok()
                    } else {
                        false
                    };
                    if used_miopen {
                        continue;
                    }

                    // f16 on RDNA3's matrix cores (`conv3d_wmma`): reads the f32
                    // arena, rounds to f16 as it stages, f32 out. gfx11 only;
                    // `RLX_ROCM_CONV3D_F16=cot` takes the path below instead.
                    if self.conv_f16
                        && *groups <= 1
                        // K tiles are whole channels of at most 32 padded taps.
                        && *kd * *kh * *kw <= 32
                        && wmma_conv3d_available()
                        && rlx_ir::env::var("RLX_ROCM_CONV3D_F16").is_none_or(|v| v != "cot")
                    {
                        // Stride 1, dilation 1, filters up to 3^3: the input patch
                        // a 4 x 16 output box reads is staged once a channel
                        // (`conv3d_wmma_patch`). `RLX_ROCM_CONV3D_F16=gather`
                        // keeps the per-element gather.
                        if [*sd, *sh, *sw, *dd, *dh, *dw] == [1; 6]
                            && *kd <= 3
                            && *kh <= 3
                            && *kw <= 3
                            && rlx_ir::env::var("RLX_ROCM_CONV3D_F16").is_none_or(|v| v != "gather")
                        {
                            let (kernel, bn) = if *c_out >= 64 {
                                (conv3d_wmma_patch_n64_kernel(&self.ctx), 64)
                            } else {
                                (conv3d_wmma_patch_kernel(&self.ctx), 32)
                            };
                            let blocks = *n * *d_out * h_out.div_ceil(4) * w_out.div_ceil(16);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (blocks, c_out.div_ceil(bn), 1),
                                (128, 1, 1),
                                [
                                    &mut arena_ptr,
                                    n,
                                    c_in,
                                    c_out,
                                    d,
                                    h,
                                    w,
                                    d_out,
                                    h_out,
                                    w_out,
                                    kd,
                                    kh,
                                    kw,
                                    pd,
                                    ph,
                                    pw,
                                    in_off,
                                    w_off,
                                    out_off
                                ]
                            );
                            continue;
                        }
                        // 64-channel tiles once there are 64 channels to fill them.
                        let (kernel, bn) = if *c_out >= 64 {
                            (conv3d_wmma_n64_kernel(&self.ctx), 64)
                        } else {
                            (conv3d_wmma_kernel(&self.ctx), 32)
                        };
                        let m = *n * *d_out * *h_out * *w_out;
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (m.div_ceil(64), c_out.div_ceil(bn), 1),
                            (128, 1, 1),
                            [
                                &mut arena_ptr,
                                n,
                                c_in,
                                c_out,
                                d,
                                h,
                                w,
                                d_out,
                                h_out,
                                w_out,
                                kd,
                                kh,
                                kw,
                                sd,
                                sh,
                                sw,
                                pd,
                                ph,
                                pw,
                                dd,
                                dh,
                                dw,
                                in_off,
                                w_off,
                                out_off
                            ]
                        );
                        continue;
                    }
                    // f16 (`set_conv_f16`): input and filter cast into the half
                    // scratch, read by `conv3d_cot_h`, output f32 in place.
                    if self.conv_f16
                        && *groups <= 1
                        && *kh * *kw <= 27
                        && let Some(scratch) = self.conv_half_scratch.as_ref()
                    {
                        let nx = *n * *c_in * *d * *h * *w;
                        let nw = *c_out * *c_in * *kd * *kh * *kw;
                        let xh = scratch.ptr;
                        let wh = xh + nx as u64 * 2;
                        let f16 = 0u32;
                        for (src_off, len, dst) in [(*in_off, nx, xh), (*w_off, nw, wh)] {
                            let src = arena_base + src_off as u64 * 4;
                            let kernel = cast_f32_to_half_kernel(&self.ctx);
                            let (grid, block) = dispatch_grid_1d(len, 256);
                            crate::launch_kernel!(
                                kernel,
                                stream,
                                (grid, 1, 1),
                                (block, 1, 1),
                                [&src, &dst, &len, &f16]
                            );
                        }
                        let kernel = conv3d_cot_h_kernel(&self.ctx);
                        let m = *n * *d_out * *h_out * *w_out;
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (m.div_ceil(256), c_out.div_ceil(8), 1),
                            (256, 1, 1),
                            [
                                &xh,
                                &wh,
                                &mut arena_ptr,
                                n,
                                c_in,
                                c_out,
                                d,
                                h,
                                w,
                                d_out,
                                h_out,
                                w_out,
                                kd,
                                kh,
                                kw,
                                sd,
                                sh,
                                sw,
                                pd,
                                ph,
                                pw,
                                dd,
                                dh,
                                dw,
                                out_off
                            ]
                        );
                        continue;
                    }
                    // Register-blocked kernel (`conv3d_cot`): eight output
                    // channels a thread, the filter in shared memory.
                    // `RLX_ROCM_CONV3D=naive` keeps the one-output kernel.
                    if *groups <= 1
                        && *kh * *kw <= 27
                        && rlx_ir::env::var("RLX_ROCM_CONV3D").is_none_or(|v| v != "naive")
                    {
                        let kernel = conv3d_cot_kernel(&self.ctx);
                        let m = *n * *d_out * *h_out * *w_out;
                        crate::launch_kernel!(
                            kernel,
                            stream,
                            (m.div_ceil(256), c_out.div_ceil(8), 1),
                            (256, 1, 1),
                            [
                                &mut arena_ptr,
                                n,
                                c_in,
                                c_out,
                                d,
                                h,
                                w,
                                d_out,
                                h_out,
                                w_out,
                                kd,
                                kh,
                                kw,
                                sd,
                                sh,
                                sw,
                                pd,
                                ph,
                                pw,
                                dd,
                                dh,
                                dw,
                                in_off,
                                w_off,
                                out_off
                            ]
                        );
                        continue;
                    }
                    let kernel = conv3d_kernel(&self.ctx);
                    let total = n * c_out * d_out * h_out * w_out;
                    let (grid, block) = dispatch_grid_1d(total, 256);
                    crate::launch_kernel!(
                        kernel,
                        stream,
                        (grid, 1, 1),
                        (block, 1, 1),
                        [
                            &mut arena_ptr,
                            n,
                            c_in,
                            c_out,
                            d,
                            h,
                            w,
                            d_out,
                            h_out,
                            w_out,
                            kd,
                            kh,
                            kw,
                            sd,
                            sh,
                            sw,
                            pd,
                            ph,
                            pw,
                            dd,
                            dh,
                            dw,
                            groups,
                            in_off,
                            w_off,
                            out_off
                        ]
                    );
                }
            }
        }

        // Every static weight pack has now been launched for real, so later runs
        // may skip re-launching them.
        //
        // Only on a non-capture run: `hipStreamBeginCapture` records without
        // executing, so arming after a capture run would make the next run skip
        // a pack that was never materialised and read an unwritten slot.
        if !do_capture
            && !self.static_once_done
            && (!self.static_once_steps.is_empty() || !self.pack_parts.is_empty())
        {
            self.static_once_done = true;
        }

        // Multi-stream: sync every pool stream + clean up events so
        // output reads see all produced data.
        if multi_stream {
            for s in &self.streams {
                unsafe {
                    let _ = (self.ctx.runtime.hip_stream_sync)(*s);
                }
            }
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(stream);
            }
            for evt in events {
                unsafe {
                    let _ = (self.ctx.runtime.hip_event_destroy)(evt);
                }
            }
        }

        if do_capture {
            unsafe {
                let mut graph: crate::hip::HipGraph = std::ptr::null_mut();
                let mut graph_exec: crate::hip::HipGraphExec = std::ptr::null_mut();
                if (self.ctx.runtime.hip_stream_end_capture)(stream, &mut graph)
                    .ok()
                    .is_ok()
                    && !graph.is_null()
                {
                    let r = (self.ctx.runtime.hip_graph_instantiate)(
                        &mut graph_exec,
                        graph,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0,
                    );
                    let _ = (self.ctx.runtime.hip_graph_destroy)(graph);
                    if r.ok().is_ok() {
                        // First-run launch: actually compute outputs.
                        let _ = (self.ctx.runtime.hip_graph_launch)(graph_exec, stream);
                        self.captured_graph = Some(graph_exec);
                    }
                }
            }
        }

        // Sync stream + read outputs.
        unsafe {
            let _ = (self.ctx.runtime.hip_stream_sync)(stream);
        }
        if profile_steps {
            if let Some(prev) = prof_prev.take() {
                let now = std::time::Instant::now();
                let e = prof.entry(prev).or_insert((0, 0));
                e.0 += 1;
                e.1 += now.duration_since(prof_last).as_nanos();
            }
            let total: u128 = prof.values().map(|v| v.1).sum();
            let mut rows: Vec<_> = prof.into_iter().collect();
            rows.sort_by_key(|b| std::cmp::Reverse(b.1.1));
            eprintln!(
                "[rocm-profile] per-op-kind GPU time (synced serial), total {:.2}ms:",
                total as f64 / 1e6
            );
            for (k, (n, ns)) in rows {
                eprintln!(
                    "  {:>26}  {:>5} launches  {:>8.3}ms  {:>5.1}%  {:>6.1}µs/launch",
                    k,
                    n,
                    ns as f64 / 1e6,
                    ns as f64 / total as f64 * 100.0,
                    ns as f64 / 1e3 / (n as f64)
                );
            }
        }
        self.run_tail_host_audio_ops(false);
        self.finalize_outputs()
    }

    pub(crate) fn run_tail_host_audio_ops(&self, pre_sync: bool) {
        if !self.schedule.iter().any(step_is_tail_host) {
            return;
        }
        if pre_sync {
            unsafe {
                let _ = (self.ctx.runtime.hip_stream_sync)(self.ctx.default_stream);
            }
        }
        for step in &self.schedule {
            match step {
                Step::LogMelHost {
                    spec_byte_off,
                    filt_byte_off,
                    dst_byte_off,
                    outer,
                    n_fft,
                    n_bins,
                    n_mels,
                } => {
                    crate::log_mel_host::run_log_mel(
                        &self.ctx,
                        &self.arena.buffer,
                        *spec_byte_off as usize,
                        *filt_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *n_fft as usize,
                        *n_bins as usize,
                        *n_mels as usize,
                        false,
                    );
                }
                Step::LogMelBackwardHost {
                    spec_byte_off,
                    filt_byte_off,
                    dy_byte_off,
                    dst_byte_off,
                    outer,
                    n_fft,
                    n_bins,
                    n_mels,
                } => {
                    crate::log_mel_backward_host::run_log_mel_backward(
                        &self.ctx,
                        &self.arena.buffer,
                        *spec_byte_off as usize,
                        *filt_byte_off as usize,
                        *dy_byte_off as usize,
                        *dst_byte_off as usize,
                        *outer as usize,
                        *n_fft as usize,
                        *n_bins as usize,
                        *n_mels as usize,
                        false,
                    );
                }
                Step::WelchPeaksHost {
                    spec_byte_off,
                    dst_byte_off,
                    welch_batch,
                    n_fft,
                    n_segments,
                    k,
                } => {
                    crate::welch_peaks_host::run_welch_peaks(
                        &self.ctx,
                        &self.arena.buffer,
                        *spec_byte_off as usize,
                        *dst_byte_off as usize,
                        *welch_batch as usize,
                        *n_fft as usize,
                        *n_segments as usize,
                        *k as usize,
                        false,
                    );
                }
                _ => {}
            }
        }
    }
}

/// Whether one-row matmuls on this GPU take the split-K GEMV before the
/// vendor GEMM: RDNA (`gfx10*`/`gfx11*`/`gfx12*`), unless
/// `RLX_ROCM_NO_DECODE_GEMV` is set.
pub(super) fn rdna_decode_gemv() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !rlx_ir::env::flag("RLX_ROCM_NO_DECODE_GEMV")
            && crate::hip::rocm_target_arch()
                .is_some_and(|a| ["gfx10", "gfx11", "gfx12"].iter().any(|p| a.starts_with(p)))
    })
}

/// RDNA3 (gfx11) has the WMMA instructions `conv3d_wmma` is built on.
fn wmma_conv3d_available() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::hip::rocm_target_arch().is_some_and(|a| a.starts_with("gfx11")))
}

/// Longest reduced row `reduce_rows` takes (one thread a row); longer
/// rows take `reduce`, a block a row.
pub(super) const REDUCE_ROWS_MAX: u32 = 32;

/// Longest softmax axis `softmax_rows` takes (one thread a vector); longer
/// axes take `softmax`, a block a vector.
const SOFTMAX_ROWS_MAX: u32 = 64;

/// Shortest last-axis row `argreduce_row` (a block a row) takes; shorter
/// rows and middle axes take `argreduce`, a thread an output.
const ARGREDUCE_ROW_MIN: u32 = 1024;
