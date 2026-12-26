// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `WgpuExecutable` — compiles an rlx-ir Graph into a sequence of
//! kernel dispatches against a pre-allocated arena buffer.
//!
//! v2 op coverage: MatMul + element-wise families (Binary 7, Unary 12,
//! Compare 6, Where) + leaves. Anything else panics at compile time.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use rlx_ir::dynamic::{bind_graph, infer_bindings_from_f32_inputs, same_binding};
use rlx_ir::op::Activation;
use rlx_ir::shape::DimBinding;
use rlx_ir::{Graph, NodeId, Op};

use crate::buffer::{Arena, ReadbackStaging, TinyReadbackStaging};
use crate::device::wgpu_device;
use crate::kernels::{GatherParams, Kernel, gather_split_kernel, matmul_coop_f16_vulkan_kernel};
/// Compute the maximum tail-scratch bytes any single op needs across
/// the graph. Currently only `Op::LayerNormBackwardGamma` uses scratch
/// — it stores `num_workgroups * H` f32 partial sums.
pub(crate) fn compute_scratch_bytes(graph: &rlx_ir::Graph) -> usize {
    const ROWS_PER_WG: u32 = 16;
    let mut max_bytes = 0usize;
    for node in graph.nodes() {
        // Norm staging: when params live far from activations in the arena,
        // wgpu's `max_storage_buffer_binding_size` can prevent binding a
        // single window that covers both. We reserve a small scratch tail
        // zone so we can copy gamma/beta next to activations via
        // `copy_buffer_to_buffer` and keep shader bindings local.
        if matches!(
            &node.op,
            rlx_ir::Op::LayerNorm { .. } | rlx_ir::Op::RmsNorm { .. }
        ) {
            let x_shape = &graph.node(node.inputs[0]).shape;
            let h_dim = x_shape.dim(x_shape.rank() - 1);
            if h_dim.is_static() {
                let h = h_dim.unwrap_static();
                // gamma + beta, 256B-aligned for binding offsets.
                let bytes = ((h * 4).div_ceil(256) * 256) * 2;
                if bytes > max_bytes {
                    max_bytes = bytes;
                }
            }
        }
        if let rlx_ir::Op::LayerNormBackwardGamma { .. } = &node.op {
            let x_shape = &graph.node(node.inputs[0]).shape;
            let Some(elems) = x_shape.num_elements() else {
                continue;
            };
            let h_dim = x_shape.dim(x_shape.rank() - 1);
            if !h_dim.is_static() {
                continue;
            }
            let h = h_dim.unwrap_static();
            if h == 0 {
                continue;
            }
            let rows = (elems / h) as u32;
            let num_workgroups = rows.div_ceil(ROWS_PER_WG.max(1));
            let bytes = (num_workgroups as usize) * h * 4;
            if bytes > max_bytes {
                max_bytes = bytes;
            }
        }
    }
    // Reserve extra scratch for staging small far-apart operands when the
    // arena exceeds wgpu's binding window. This keeps compile-time simple
    // and avoids per-op scratch sizing plumbing.
    max_bytes.max(64 * 1024 * 1024)
}

/// Shared ephemeral state for `Op::GatedDeltaNet` with `carry_state=false`
/// (one slab reused across layers — same sizing as Metal/CUDA).
fn gdn_ephemeral_state_bytes(graph: &rlx_ir::Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::GatedDeltaNet {
            carry_state,
            state_size,
            ..
        } = &node.op
            && !*carry_state
        {
            let q_shape = &graph.node(node.inputs[0]).shape;
            let elems = q_shape.dim(0).unwrap_static()
                * q_shape.dim(2).unwrap_static()
                * state_size
                * state_size;
            max = max.max(elems * std::mem::size_of::<f32>());
        }
    }
    max
}

/// Scratch bytes for native multi-layer GRU / Elman RNN / LSTM: a ping-pong pair
/// of `[batch, seq, dirs·hidden]` f32 buffers holding intermediate layer outputs
/// (the LSTM cell state stays in registers, so no extra scratch). Only
/// `num_layers > 1` needs it (single-layer writes straight to its output slot;
/// both directions own disjoint output slices). Shared/reused across ops
/// (sequential execution) → the max over nodes.
fn rnn_gru_scratch_bytes(graph: &rlx_ir::Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        let (hidden, num_layers, bidirectional) = match &node.op {
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            }
            | Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            }
            | Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            } => (*hidden_size, *num_layers, *bidirectional),
            _ => continue,
        };
        if num_layers <= 1 {
            continue;
        }
        let x_shape = &graph.node(node.inputs[0]).shape;
        let batch = x_shape.dim(0).unwrap_static();
        let seq = x_shape.dim(1).unwrap_static();
        let dirs = if bidirectional { 2 } else { 1 };
        let layer_elems = batch * seq * dirs * hidden;
        max = max.max(2 * layer_elems * std::mem::size_of::<f32>());
    }
    max
}

/// Hard cap on the col scratch matrix (bytes). Convs whose col would exceed
/// this fall back to the direct conv kernel (keeps the arena well under the
/// 4 GiB storage-binding limit).
const CONV_IM2COL_MAX_COL_BYTES: u64 = 1024 * 1024 * 1024;

// Defaults live in [`crate::config::WgpuRuntimeConfig::from_env`].
const _CONV_IM2COL_DEFAULTS: (u64, u64, u64) = (2048, 256, 64);

fn im2col_min_spatial() -> u64 {
    crate::runtime_config().im2col_min_spatial as u64
}
fn im2col_min_k() -> u64 {
    crate::runtime_config().im2col_min_k as u64
}
fn im2col_min_cout() -> u64 {
    crate::runtime_config().im2col_min_cout as u64
}

/// Minimum output length for routing a `one_d` conv through the register-blocked
/// `conv1d_tiled` kernel. Short convs stay on the direct kernel (the tile setup
/// isn't worth it). Overridable via `RLX_WGPU_TILED_MIN_SPATIAL`.
const CONV_TILED_MIN_SPATIAL: u64 = 256;
fn conv_tiled_min_spatial() -> u64 {
    rlx_ir::env::parse_or("RLX_WGPU_TILED_MIN_SPATIAL", CONV_TILED_MIN_SPATIAL)
}

/// Element count of the im2col `col[c_in*kh*kw, spatial]` matrix if this conv
/// node qualifies for the im2col+GEMM path (2D / 1D-as-2D NCHW, `N==1`,
/// `groups==1`, real spatial kernel, spatial ≥ [`CONV_IM2COL_MIN_SPATIAL`]).
/// Returns `None` otherwise. Mirrors the shape math in the `Op::Conv` compile
/// arm so scratch sizing and lowering agree on which convs are routed.
fn conv_im2col_col_elems(
    op: &Op,
    in_shape: &rlx_ir::Shape,
    w_shape: &rlx_ir::Shape,
    out_shape: &rlx_ir::Shape,
) -> Option<u64> {
    let Op::Conv {
        kernel_size,
        groups,
        ..
    } = op
    else {
        return None;
    };
    if *groups != 1 {
        return None;
    }
    if !(kernel_size.len() == 2
        && in_shape.rank() == 4
        && w_shape.rank() == 4
        && out_shape.rank() == 4)
    {
        return None;
    }
    for d in [
        in_shape.dim(0),
        in_shape.dim(1),
        in_shape.dim(2),
        in_shape.dim(3),
    ] {
        if !d.is_static() {
            return None;
        }
    }
    if !out_shape.dim(2).is_static() || !out_shape.dim(3).is_static() {
        return None;
    }
    if !out_shape.dim(1).is_static() {
        return None;
    }
    if in_shape.dim(0).unwrap_static() != 1 {
        return None;
    }
    let c_in = in_shape.dim(1).unwrap_static() as u64;
    let c_out = out_shape.dim(1).unwrap_static() as u64;
    let h_in = in_shape.dim(2).unwrap_static() as u32;
    let w_in = in_shape.dim(3).unwrap_static() as u32;
    // As the conv lowering: a `[1,k]` conv along W over a one-row input runs as
    // `[k,1]` along H (same bytes).
    let one_d = h_in == 1
        && w_in > 1
        && kernel_size[0] == 1
        && kernel_size.get(1).copied().unwrap_or(1) > 1;
    let (kh, kw, spatial) = if one_d {
        (
            kernel_size[1] as u64,
            1u64,
            out_shape.dim(3).unwrap_static() as u64,
        )
    } else {
        (
            kernel_size[0] as u64,
            kernel_size.get(1).copied().unwrap_or(1) as u64,
            out_shape.dim(2).unwrap_static() as u64 * out_shape.dim(3).unwrap_static() as u64,
        )
    };
    let k_total = c_in * kh * kw;
    if kh * kw < 2 {
        return None;
    }
    if spatial < im2col_min_spatial() || k_total < im2col_min_k() || c_out < im2col_min_cout() {
        return None;
    }
    Some(k_total * spatial)
}

/// Extra arena scratch (bytes, 256-aligned) needed to hold the largest conv
/// col matrix that will be routed through im2col+GEMM. Capped so the whole
/// arena still binds in a single storage-binding window. Returns 0 when no
/// conv qualifies or none fits.
fn conv_im2col_scratch_bytes(graph: &Graph, planned_arena_size: usize, max_binding: u64) -> usize {
    let mut max_col_bytes: u64 = 0;
    for node in graph.nodes() {
        if node.inputs.len() < 2 {
            continue;
        }
        let in_shape = &graph.node(node.inputs[0]).shape;
        let w_shape = &graph.node(node.inputs[1]).shape;
        let Some(elems) = conv_im2col_col_elems(&node.op, in_shape, w_shape, &node.shape) else {
            continue;
        };
        let col_bytes = elems.saturating_mul(4);
        if col_bytes > CONV_IM2COL_MAX_COL_BYTES {
            continue;
        }
        if (planned_arena_size as u64).saturating_add(col_bytes) > max_binding {
            continue;
        }
        max_col_bytes = max_col_bytes.max(col_bytes);
    }
    (max_col_bytes.div_ceil(256) * 256) as usize
}

/// Inner-FMA precision for matmul.
///   F32    — full f32 path (matmul.wgsl / matmul_wide.wgsl).
///   F16    — f16 multiply, f32 acc (matmul_f16_compute.wgsl).
///   Coop16 — cooperative-matrix 8×8 hardware GEMM
///            (matmul_coop16.wgsl, simdgroup_multiply_accumulate on
///             Apple, OpCooperativeMatrixMulAddKHR on Vulkan).
///            Requires M/N/K multiples of 8, b is a Param, and
///            both SHADER_F16 + EXPERIMENTAL_COOPERATIVE_MATRIX.
///            Caller must ensure A is mirrored to arena_f16 first
///            (the lowering inserts a `Step::CastF32ToF16` pre-pass).
pub struct WgpuExecutable {
    graph: Graph,
    arena: Arena,
    /// Byte offset of GGUF dequant scratch slab (0 when host fallback).
    dequant_scratch_off: usize,
    /// Byte offset of ephemeral GatedDeltaNet state (`carry_state=false`).
    gdn_scratch_off: usize,
    schedule: Vec<Step>,
    /// Which graph node produced each schedule step, parallel to `schedule`.
    ///
    /// A node with no entry here was never written by any step — it was elided,
    /// folded into a consumer, or is a pure view. That is invisible in a
    /// post-hoc arena read, where an unwritten slot and a slot a kernel wrongly
    /// filled with zeros look identical; conflating the two produced three
    /// separate wrong diagnoses of the `rlx-vieeg` divergence.
    step_nodes: Vec<NodeId>,
    /// Guard so the snapshot replay does not re-enter itself.
    in_snapshot: bool,
    /// Stop the schedule after this many steps (snapshot replay only).
    snapshot_stop: Option<usize>,
    input_offsets: HashMap<String, NodeId>,
    param_offsets: HashMap<String, NodeId>,
    /// One uniform buffer + bind group per dispatch step. Pre-allocated
    /// so run() just writes new bytes per step.
    uniforms: Vec<wgpu::Buffer>,
    bind_groups: Vec<wgpu::BindGroup>,
    /// Per-step metadata storage buffers (only Transpose uses them).
    /// Indexed by `Step::Transpose.meta_idx`.
    meta_buffers: Vec<wgpu::Buffer>,

    // ── Lazy dynamic-shape state ─────────────────────────────────
    /// The originally-supplied graph (pre-resolution). Only set when
    /// the input graph contained `Dim::Dynamic` entries — otherwise
    /// `None` and the compiled fields above are authoritative. On each
    /// `run()` we infer a `DimBinding` from the live input data, and
    /// if it differs from `last_binding` we re-resolve + recompile.
    unresolved: Option<Graph>,
    last_binding: Option<DimBinding>,
    /// Buffered params written via `set_param` / `set_param_bytes`
    /// before the first `run()`. Replayed against the freshly compiled
    /// arena once shapes resolve.
    pending_params: HashMap<String, Vec<f32>>,
    pending_param_bytes: HashMap<String, Vec<u8>>,
    /// Active-extent hint (PLAN L1). When set + every Step in the
    /// safe set, both the uniform write and the dispatch workgroup
    /// count are scaled by `actual / upper`. Otherwise full-extent.
    pub(crate) active_extent: Option<(usize, usize)>,
    /// Skip-redundant-uniform-writes guard. Each `run()` would
    /// otherwise re-`queue.write_buffer` ~115 per-step uniforms (one
    /// per dispatched op in BERT) even when their bytes are identical
    /// to the previous call's. At small batches, that fixed write +
    /// staging-copy overhead is the dominant cost. We track the last
    /// active-extent value the uniforms were written for; subsequent
    /// `run()`s with the same `active_extent` (and `recompile`-clean
    /// schedule) skip the entire uniform-write loop. `None` ⇒ never
    /// written; `Some(x)` ⇒ uniforms hold params for active_extent=x.
    uniforms_active_extent: Option<Option<(usize, usize)>>,
    /// True when the schedule contains CoopF16Vk matmul.
    coop_f16_vk: bool,
    /// CoopF16Vk Param B offsets (f32 arena / 4) → param name for wide routing.
    coop_f16_b_param: HashMap<u32, String>,
    /// Param names flagged by the oscillation probe for wide f32 fallback.
    coop_f16_vk_wide_b: HashSet<String>,
    /// Wide f32 bind groups for CoopF16Vk steps (schedule index → bg).
    coop_f16_vk_wide_bind_groups: HashMap<usize, wgpu::BindGroup>,
    /// A's element offset in the f16 window a CoopF16Vk matmul step binds
    /// (schedule index → offset), written into `MatmulParams::_pad0`. The f32
    /// `a_off` is relative to the f32 arena window and is still what the wide
    /// f32 fallback reads; the two windows do not share an origin.
    coop_f16_vk_a_off: HashMap<usize, u32>,
    /// CoopF16Vk activation operands mirrored on the host each `run()` (f32+f16).
    coop_f16_host_activations: Vec<(NodeId, Activation, String)>,
    /// Last `set_param` f32 payload per name (for host activation mirrors).
    stashed_params: HashMap<String, Vec<f32>>,
    /// Reused output readback staging (avoids per-run buffer alloc).
    readback_staging: Option<ReadbackStaging>,
    /// Persistent tiny readback buffer for single scalar outputs.
    tiny_readback: Option<TinyReadbackStaging>,
    /// When set, `run_inner` dispatches + submits all compute but skips the
    /// blocking output readback (results stay in the arena). Used by the wasm
    /// `run_async` path, which then reads outputs back asynchronously — the
    /// browser event loop cannot be blocked. Always false on native.
    dispatch_only: bool,
    /// Per-`FftGpu` step: isolated uniform buffers + bind groups (one vec entry per op).
    fft_gpu_steps: Vec<crate::fft_dispatch::FftGpuResources>,
    /// Persistent KV inputs (host staging uploaded each run).
    gpu_handles: HashMap<String, Vec<f32>>,
    gpu_handle_feeds: HashMap<String, usize>,
    /// GGUF GEMV steps encoded in place in the arena, by (schedule index,
    /// rows): built on a step's first run and reused (`None` = the step takes
    /// the general path). Cleared whenever the arena or weight buffer changes.
    gemv_plans: std::sync::Mutex<HashMap<(usize, usize), Option<crate::gguf_gpu::GemvPlan>>>,
    /// Inputs copied aside by `save_inputs`: the copy, and each slot's
    /// (arena offset, byte length, offset in the copy).
    saved_inputs: Option<(wgpu::Buffer, Vec<(usize, u64, u64)>)>,
    /// Arena input slots authoritative — skip host KV mirror each decode step.
    gpu_handle_resident: HashSet<String>,
    /// Resident-KV row feeds: handle name -> graph output index. See
    /// `register_kv_row_feed`.
    kv_row_feeds: HashMap<String, usize>,
    /// Bounce buffer for `feed_kv_row` — WebGPU refuses same-buffer copies, so
    /// the arena row goes arena -> here -> arena. Cached and grown on demand
    /// rather than allocated per feed (28 layers x every token otherwise).
    kv_feed_staging: Option<wgpu::Buffer>,
    pending_read_indices: Option<Vec<usize>>,
    /// Runtime-mutable RNG policy for [`Step::RngNormalHost`] / [`Step::RngUniformHost`].
    rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    /// Schedule indices that only pack Param/Constant subgraphs (F5 weight
    /// Concat, static Expand, …). Executed on the first `run()`, then skipped
    /// so the NFE loop stays device-resident like ORT I/O binding. Safe because
    /// the memory planner pins those packed tensors through graph end (see
    /// `extend_static_weight_pack_liveness`).
    static_once_steps: HashSet<usize>,
    static_once_done: bool,
}

mod compile;
mod dispatch;
mod helpers;
mod host_plan;
mod run;
mod set;
/// Static-string label for each Step variant — used by the Perfetto
/// trace layer (PLAN L3) to mark per-step events without allocating.
mod step;
mod test;

pub(crate) use helpers::*;
pub(crate) use host_plan::plan as host_plan;
pub use host_plan::{HostBatch, HostGroup, HostIo, HostPlan, Region};
pub(crate) use step::*;

/// Process-wide count of packed-BF16 (`matmul_bf16w`) matmul dispatches.
/// Test/telemetry hook proving the packed path was actually taken.
pub(crate) static BF16_PACKED_DISPATCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Increment the packed-BF16 dispatch counter (called from the run loop).
#[inline]
pub(crate) fn bf16_packed_dispatch_inc() {
    BF16_PACKED_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Total packed-BF16 matmul dispatches since process start.
pub fn bf16_packed_dispatch_count() -> u64 {
    BF16_PACKED_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed)
}

impl WgpuExecutable {
    /// Resolve the deferred graph against bindings inferred from
    /// `inputs`, recompile the inner state if the bindings changed
    /// since the last call, and replay any pending params.
    pub(crate) fn lazy_compile_for_inputs(&mut self, inputs: &[(&str, &[f32])]) {
        let unresolved = self
            .unresolved
            .as_ref()
            .expect("lazy_compile_for_inputs called without an unresolved graph");
        let binding = infer_bindings_from_f32_inputs(unresolved, inputs)
            .expect("rlx-wgpu lazy compile: could not infer DimBinding from inputs");

        // No-op if shapes haven't changed since the last compile.
        if let Some(prev) = &self.last_binding
            && same_binding(prev, &binding)
        {
            return;
        }

        // Resolve and recompile.
        let resolved = bind_graph(unresolved, &binding);
        let original = self.unresolved.take();
        let pending_params = std::mem::take(&mut self.pending_params);
        let pending_bytes = std::mem::take(&mut self.pending_param_bytes);

        let fresh = Self::compile_static_inner(resolved, self.rng.clone());

        // Move the freshly-compiled fields into self, preserve the
        // unresolved+binding state for the next round.
        self.graph = fresh.graph;
        self.arena = fresh.arena;
        self.gemv_plans
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.dequant_scratch_off = fresh.dequant_scratch_off;
        self.gdn_scratch_off = fresh.gdn_scratch_off;
        self.schedule = fresh.schedule;
        self.input_offsets = fresh.input_offsets;
        self.param_offsets = fresh.param_offsets;
        self.uniforms = fresh.uniforms;
        self.bind_groups = fresh.bind_groups;
        self.meta_buffers = fresh.meta_buffers;
        self.unresolved = original;
        self.last_binding = Some(binding);
        // Recompiled — uniforms are now empty buffers; force re-write
        // on next run().
        self.uniforms_active_extent = None;
        self.coop_f16_vk = fresh.coop_f16_vk;
        self.coop_f16_b_param = fresh.coop_f16_b_param;
        self.coop_f16_vk_wide_bind_groups = fresh.coop_f16_vk_wide_bind_groups;
        self.coop_f16_vk_a_off = fresh.coop_f16_vk_a_off;
        self.coop_f16_host_activations = fresh.coop_f16_host_activations;

        // Replay pending param uploads against the new arena.
        for (name, data) in pending_params {
            self.set_param(&name, &data);
        }
        for (name, data) in pending_bytes {
            self.set_param_bytes(&name, &data);
        }
    }

    /// Current RNG compile/execute policy.
    pub fn rng(&self) -> rlx_ir::RngOptions {
        *self.rng.read().expect("rng lock")
    }

    /// Compile placeholder for a graph with `Dim::Dynamic` entries.
    /// The real compile happens on the first `run()` once input data
    /// reveals the symbol → size bindings. Buffered params (set via
    /// `set_param` / `set_param_bytes` before run) are replayed.
    pub(crate) fn deferred(
        graph: Graph,
        rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    ) -> Self {
        let dev = wgpu_device().expect("rlx-wgpu: no compatible adapter found");
        // Minimal valid arena buffer. Replaced on first run().
        let placeholder = dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rlx-wgpu deferred placeholder"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let arena = Arena {
            buffer: placeholder,
            extra_shards: Vec::new(),
            staging: None,
            shard_size: 0,
            f16_buffer: None,
            bf16_weight_buffer: None,
            bf16_packed_nodes: std::collections::HashSet::new(),
            offsets: HashMap::new(),
            lens: HashMap::new(),
            size: 0,
            scratch_off: 0,
            scratch_bytes: 0,
            weight_buffer: None,
            weight_extra_shards: Vec::new(),
            weight_shard_size: 0,
            weight_offsets: HashMap::new(),
        };
        Self {
            graph: graph.clone(),
            arena,
            dequant_scratch_off: 0,
            gdn_scratch_off: 0,
            schedule: Vec::new(),
            step_nodes: Vec::new(),
            in_snapshot: false,
            snapshot_stop: None,
            input_offsets: HashMap::new(),
            param_offsets: HashMap::new(),
            uniforms: Vec::new(),
            bind_groups: Vec::new(),
            meta_buffers: Vec::new(),
            unresolved: Some(graph),
            last_binding: None,
            pending_params: HashMap::new(),
            pending_param_bytes: HashMap::new(),
            active_extent: None,
            uniforms_active_extent: None,
            coop_f16_vk: false,
            coop_f16_b_param: HashMap::new(),
            coop_f16_vk_wide_b: HashSet::new(),
            coop_f16_vk_wide_bind_groups: HashMap::new(),
            coop_f16_vk_a_off: HashMap::new(),
            coop_f16_host_activations: Vec::new(),
            stashed_params: HashMap::new(),
            readback_staging: None,
            tiny_readback: None,
            dispatch_only: false,
            fft_gpu_steps: Vec::new(),
            gpu_handles: HashMap::new(),
            gpu_handle_feeds: HashMap::new(),
            gemv_plans: std::sync::Mutex::new(HashMap::new()),
            saved_inputs: None,
            gpu_handle_resident: HashSet::new(),
            kv_row_feeds: HashMap::new(),
            kv_feed_staging: None,
            pending_read_indices: None,
            rng,
            static_once_steps: HashSet::new(),
            static_once_done: false,
        }
    }

    pub(crate) fn all_safe_for_active(&self) -> bool {
        self.schedule.iter().all(|s| s.safe_for_active_extent())
    }

    /// Debug helper: run forward, then read every node slot back and
    /// report the first node whose output contains a NaN, plus a
    /// summary of the *previous* finite node's value range so the
    /// caller can see the input that broke. Slow — diagnosis only.
    pub fn debug_first_nan_node(
        &mut self,
        inputs: &[(&str, &[f32])],
    ) -> Option<(usize, String, String)> {
        let _ = self.run(inputs);
        let dev = wgpu_device().expect("rlx-wgpu: device gone");
        let mut prev_summary = String::from("(none)");
        for (i, node) in self.graph.nodes().iter().enumerate() {
            if !self.arena.has(node.id) {
                continue;
            }
            let elems = node.shape.num_elements().unwrap_or(0);
            if elems == 0 {
                continue;
            }
            let data = self.arena.read_f32(&dev.device, &dev.queue, node.id);
            let nan_count = data.iter().filter(|v| v.is_nan()).count();
            let inf_count = data.iter().filter(|v| v.is_infinite()).count();
            if nan_count > 0 || inf_count > 0 {
                return Some((i, format!("{:?}", node.op), prev_summary));
            }
            let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let min = data.iter().copied().fold(f32::INFINITY, f32::min);
            let abs_max = data.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            prev_summary = format!(
                "node #{i} {:?} shape={:?}  min={min:.6e} max={max:.6e} |max|={abs_max:.6e}",
                node.op,
                node.shape
                    .dims()
                    .iter()
                    .map(|d| format!("{d:?}"))
                    .collect::<Vec<_>>()
            );
        }
        None
    }

    /// Declared output dtypes (one per graph output). Used by the
    /// runtime wrapper's `run_typed` to narrow F32 results back to
    /// F16/BF16 etc. on the way out.
    pub fn output_dtypes(&self) -> Vec<rlx_ir::DType> {
        self.graph
            .outputs
            .iter()
            .map(|&id| self.graph.node(id).shape.dtype())
            .collect()
    }

    pub(crate) fn dump_node_stats_if_requested(&self, dev: &crate::device::WgpuDevice) {
        if !rlx_ir::env::flag("RLX_WGPU_DUMP_NODES") {
            return;
        }
        let flat_probe = rlx_ir::env::parse_or::<usize>("RLX_WGPU_DUMP_FLAT", usize::MAX);
        let limit = rlx_ir::env::parse_or("RLX_WGPU_DUMP_NODES_LIMIT", 40usize);
        let from_end = rlx_ir::env::flag("RLX_WGPU_DUMP_TAIL");
        eprintln!("[rlx-wgpu-dump] per-node max |x| (limit={limit}, from_end={from_end})");
        let mut candidates: Vec<(usize, &rlx_ir::Node)> = self
            .graph
            .nodes()
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                if !self.arena.has(node.id) {
                    return false;
                }
                if let Some(spec) = rlx_ir::env::var("RLX_WGPU_DUMP_IDS") {
                    let want: std::collections::HashSet<u32> = spec
                        .split(',')
                        .filter_map(|s| s.trim().parse().ok())
                        .collect();
                    return want.contains(&node.id.0);
                }
                !matches!(
                    node.op,
                    rlx_ir::Op::Input { .. }
                        | rlx_ir::Op::Param { .. }
                        | rlx_ir::Op::Constant { .. }
                        | rlx_ir::Op::Cast { .. }
                )
            })
            .collect();
        if from_end {
            candidates.reverse();
        }
        for (shown, (i, node)) in candidates.into_iter().take(limit).enumerate() {
            let _ = shown;
            let data = self.arena.read_f32(&dev.device, &dev.queue, node.id);
            let max = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let nz = data.iter().filter(|&&v| v != 0.0).count();
            let flat_s = if flat_probe < data.len() {
                format!(" flat[{flat_probe}]={:.6}", data[flat_probe])
            } else {
                String::new()
            };
            // A node no step writes has no value of its own — it was elided,
            // folded into a consumer, or is a pure view. Saying `max=0` for it
            // is how a post-hoc dump invents divergences that are not there.
            let written = self.step_nodes.contains(&node.id);
            eprintln!(
                "  [{i:>3}] {:?} id={:?} off={} max={max:.6} nonzero={}/{}{flat_s}{}",
                node.op,
                node.id,
                self.arena.offset(node.id),
                nz,
                data.len(),
                if written {
                    ""
                } else {
                    "  [no writer: elided/fused/view]"
                }
            );
            if rlx_ir::env::flag("RLX_WGPU_DUMP_INPUTS") {
                for (j, &inp) in node.inputs.iter().enumerate() {
                    if self.arena.has(inp) {
                        let d = self.arena.read_f32(&dev.device, &dev.queue, inp);
                        let mx = d.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        eprintln!(
                            "       in[{j}] {:?} op={:?} off={} max={mx:.6} n={}",
                            inp,
                            self.graph.node(inp).op,
                            self.arena.offset(inp),
                            d.len()
                        );
                    }
                }
            }
        }
    }

    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        if !self.input_offsets.contains_key(name) {
            return false;
        }
        self.gpu_handle_resident.remove(name);
        self.gpu_handles.insert(name.to_string(), data.to_vec());
        true
    }

    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.gpu_handles.contains_key(name)
    }

    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        if let Some(&out_idx) = self.gpu_handle_feeds.get(name) {
            if out_idx < self.graph.outputs.len() {
                let id = self.graph.outputs[out_idx];
                if self.arena.has(id) {
                    let dev = wgpu_device().expect("rlx-wgpu: device gone");
                    return Some(self.arena.read_f32(&dev.device, &dev.queue, id));
                }
            }
        }
        if let Some(held) = self.read_resident_handle(name) {
            return Some(held);
        }
        self.gpu_handles.get(name).cloned()
    }

    /// A resident handle's contents, from the device.
    fn read_resident_handle(&self, name: &str) -> Option<Vec<f32>> {
        if !self.gpu_handle_resident.contains(name) {
            return None;
        }
        let &id = self.input_offsets.get(name)?;
        self.arena.has(id).then(|| {
            let dev = wgpu_device().expect("rlx-wgpu: device gone");
            self.arena.read_f32(&dev.device, &dev.queue, id)
        })
    }

    /// Clone into an independent executable (recompiles from the stored graph).
    pub fn clone_for_cache(&self) -> Self {
        let graph = self
            .unresolved
            .clone()
            .unwrap_or_else(|| self.graph.clone());
        let mut exe = Self::compile_rng(graph, self.rng());
        for (k, v) in &self.stashed_params {
            exe.set_param(k, v);
        }
        for (k, v) in &self.pending_params {
            exe.set_param(k, v);
        }
        for (k, v) in &self.pending_param_bytes {
            exe.set_param_bytes(k, v);
        }
        for (k, v) in &self.gpu_handles {
            // A fed handle's host mirror is empty: its rows are on the device.
            match self.read_resident_handle(k) {
                Some(held) => exe.bind_gpu_handle(k, &held),
                None => exe.bind_gpu_handle(k, v),
            };
        }
        for (k, &idx) in &self.gpu_handle_feeds {
            exe.set_gpu_handle_feed(k, idx);
        }
        for (k, &idx) in &self.kv_row_feeds {
            exe.register_kv_row_feed(k, idx);
        }
        exe.set_active_extent(self.active_extent);
        exe.set_rng(self.rng());
        exe
    }

    pub(crate) fn readback_plan(&self) -> Vec<usize> {
        let n = self.graph.outputs.len();
        if self.pending_read_indices.is_none() && self.gpu_handle_feeds.is_empty() {
            return (0..n).collect();
        }
        if let Some(ref want) = self.pending_read_indices {
            let mut v: Vec<_> = want.to_vec();
            v.sort_unstable();
            return v;
        }
        (0..n).collect()
    }

    pub(crate) fn propagate_gpu_handle_feeds_on_gpu(
        &mut self,
        dev: &crate::device::WgpuDevice,
        enc: &mut wgpu::CommandEncoder,
    ) {
        let extent = self.active_extent;
        let feeds: Vec<(String, usize)> = self
            .gpu_handle_feeds
            .iter()
            .map(|(n, &i)| (n.clone(), i))
            .collect();
        for (name, out_idx) in feeds {
            if out_idx >= self.graph.outputs.len() {
                continue;
            }
            let out_id = self.graph.outputs[out_idx];
            let Some(&in_id) = self.input_offsets.get(name.as_str()) else {
                continue;
            };
            if in_id != out_id {
                let out_bytes = self.arena.len_of(out_id);
                let copy_bytes = match extent {
                    Some((actual, upper)) if upper > 0 => {
                        let stride = (out_bytes / (upper + 1)).max(4);
                        (actual * stride).min(out_bytes)
                    }
                    _ => out_bytes,
                };
                if rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
                    eprintln!(
                        "[feed] {name}: out#{} id={:?} -> in id={:?}  out_bytes={out_bytes} copy={copy_bytes} extent={extent:?}                          out_len={} in_len={}",
                        out_idx,
                        out_id,
                        in_id,
                        self.arena.len_of(out_id),
                        self.arena.len_of(in_id)
                    );
                }
                self.dispatch_arena_copy_bytes(dev, enc, out_id, in_id, copy_bytes);
            } else if rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
                eprintln!("[feed] {name}: in_id == out_id ({in_id:?}) — aliased, no copy");
            }
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
    }

    pub(crate) fn stage_gpu_handle_inputs(
        &mut self,
        dev: &crate::device::WgpuDevice,
        inputs: &[(&str, &[f32])],
    ) {
        if rlx_ir::env::flag("RLX_WGPU_FEED_TRACE") {
            let mut names: Vec<String> = self.gpu_handle_feeds.keys().cloned().collect();
            // Also the per-step scalars: lr, the Adam bias corrections and the
            // per-parameter gate. These change every step and are fed as inputs.
            for k in self.input_offsets.keys() {
                if k.starts_with("__") || k.ends_with("__scale") {
                    names.push(k.clone());
                }
            }
            for name in names {
                if let Some(&id) = self.input_offsets.get(name.as_str())
                    && self.arena.has(id)
                {
                    let v = self.arena.read_f32(&dev.device, &dev.queue, id);
                    eprintln!(
                        "[stage] {name}: in id={id:?} first={:?} resident={} host_len={}",
                        v.first(),
                        self.gpu_handle_resident.contains(&name),
                        self.gpu_handles.get(&name).map(|h| h.len()).unwrap_or(0)
                    );
                }
            }
        }
        for (name, data) in &self.gpu_handles {
            if self.gpu_handle_resident.contains(name) || inputs.iter().any(|(n, _)| n == name) {
                continue;
            }
            if let Some(&id) = self.input_offsets.get(name.as_str())
                && self.arena.has(id)
            {
                self.arena.write_f32(&dev.queue, id, data);
            }
        }
    }

    pub(crate) fn pack_readback_outputs(
        &mut self,
        plan: &[usize],
        partial: Vec<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        if self.pending_read_indices.is_none() {
            for (pos, &out_i) in plan.iter().enumerate() {
                if let Some(data) = partial.get(pos) {
                    for (name, &feed_i) in &self.gpu_handle_feeds {
                        if feed_i == out_i {
                            self.gpu_handles.insert(name.clone(), data.clone());
                        }
                    }
                }
            }
        }
        if self.pending_read_indices.is_none() && plan.len() == self.graph.outputs.len() {
            return partial;
        }
        let want = self.pending_read_indices.as_deref().unwrap_or(plan);
        let mut by_idx = std::collections::HashMap::new();
        for (pos, &i) in plan.iter().enumerate() {
            if let Some(d) = partial.get(pos) {
                by_idx.insert(i, d.clone());
            }
        }
        want.iter()
            .map(|&i| {
                by_idx
                    .get(&i)
                    .cloned()
                    .expect("readback plan missing output")
            })
            .collect()
    }
}

/// Compute a (X, Y, 1) workgroup grid for a 1-D workload.
///
/// WebGPU caps `dispatch_workgroups` per-dimension at 65535. For
/// workloads beyond `65535 × workgroup_size_x` threads we split into
/// a 2-D grid; kernels recover the linear thread index via
/// `gid.x + gid.y * num_workgroups.x * 64u`.
fn dispatch_prologue_nchw(w: u32, h: u32, nc: u32) -> (u32, u32, u32) {
    (w.div_ceil(8).max(1), h.div_ceil(8).max(1), nc.max(1))
}

fn dispatch_dims(threads_total: u32, workgroup_size: u32) -> (u32, u32, u32) {
    let groups = threads_total.div_ceil(workgroup_size);
    if groups <= 65535 {
        (groups, 1, 1)
    } else {
        let gx = 65535u32;
        let gy = groups.div_ceil(gx);
        (gx, gy, 1)
    }
}

/// Shape/feature gate for CoopF16Vk (no operand tracing — avoids circular
/// dependency with compile-time f16 mirror planning).
///
/// **Default OFF.** The Vulkan/DX12 cooperative-matrix matmul path
/// silently produces wrong output on BERT-family attention chains on at
/// least NVIDIA GPU (verified empirically against Bio_ClinicalBERT:
/// encoder cosine collapses from ≈1.0 on the wide-F32 fallback to ≈0.09
/// when the coop path runs, regardless of whether the kernel uses
/// F16-acc or F32-acc accumulators). The root cause is upstream — likely
/// in how wgpu's `coopLoadT` / `coopMultiplyAdd` interact with strided
/// arena buffers on non-Apple drivers — and needs a focused
/// reproducer before it can be fixed in `rlx-wgpu`. Until then the
/// correctness-first default is to route Vulkan/DX12 matmuls through the
/// wide-F32 path, even though it's substantially slower (~80× on this
/// shape).
///
/// Opt back in (at the user's risk) with `RLX_WGPU_COOP_F16_VK_ENABLE=1`
/// — useful for measuring the perf headroom or for non-BERT models
/// where the precision loss may be acceptable. Legacy
/// `RLX_WGPU_NO_COOP_F16_VK=1` and explicit
/// `RLX_WGPU_COOP_F16_VK_DISABLE=1` are honored for completeness.
fn coop_f16_vk_eligible(dev: &wgpu::Device, m: u32, k: u32, n: u32) -> bool {
    if rlx_ir::env::flag("RLX_WGPU_NO_COOP_F16_VK")
        || rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_DISABLE")
    {
        return false;
    }
    if !rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_ENABLE") {
        return false;
    }
    m.is_multiple_of(16)
        && k.is_multiple_of(16)
        && n.is_multiple_of(16)
        && dev
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && dev.features().contains(wgpu::Features::SHADER_F16)
        && crate::device::coop_discrete_backend()
        && crate::device::coop_f16_16x16_supported()
}

fn dispatch_wide_f32_matmul(
    pass: &mut wgpu::ComputePass<'_>,
    mm_w_active: &Kernel,
    mm_k: &Kernel,
    m_s: u32,
    n: u32,
    batch: u32,
) {
    // Tile-size selection differs by GPU backend.
    //
    // **Vulkan / DX12** (`matmul_wide_nv`, 64×64 tile): when `m_s < 64`
    // the bottom rows of every workgroup's M-axis tile contain padded
    // zeros that the kernel still computes and writes back — pure
    // wasted work on small-M shapes like BERT-base prefill (m=32). The
    // regular 32×32-tile kernel sidesteps the M-axis padding and is
    // ~8% faster end-to-end on NVIDIA GPU (verified on Bio_ClinicalBERT:
    // encoder forward 58.9 ms → 54.1 ms at cosine 0.9999995 vs HF).
    //
    // **Metal / other** (`matmul_wide`, 64×64 tile): the wider tile
    // wins even on small M — Apple GPUs prefer the larger workgroup
    // and amortize the M-padding well. Forcing the 32×32 kernel here
    // regresses Mac WGPU encoder time (26.6 → 29.1 ms verified).
    let backend = wgpu_device()
        .map(|d| d.backend)
        .unwrap_or(wgpu::Backend::Noop);
    let is_vulkan_dx12 = matches!(backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12);
    let prefer_small_for_m = is_vulkan_dx12 && m_s < 64;
    let use_wide = !prefer_small_for_m && m_s >= 32 && n >= 64;
    if use_wide {
        pass.set_pipeline(&mm_w_active.pipeline);
        let (gx, gy) = if is_vulkan_dx12 {
            (n.div_ceil(64), m_s.div_ceil(64))
        } else {
            (n.div_ceil(64), m_s.div_ceil(32))
        };
        pass.dispatch_workgroups(gx, gy, batch);
    } else {
        pass.set_pipeline(&mm_k.pipeline);
        pass.dispatch_workgroups(n.div_ceil(32), m_s.div_ceil(32), batch);
    }
}

/// The bind group for a CoopF16Vk step. The wide-f32 fallback's groups are
/// keyed by SCHEDULE index (that is what compile has when it inserts them), not
/// by `gpu_bi`, which host steps do not advance: looking them up by `gpu_bi`
/// picked another step's group after any host op, and wgpu rejected it.
fn coop_f16_vk_bind_group(
    exe: &WgpuExecutable,
    step_i: usize,
    gpu_bi: usize,
    use_wide: bool,
) -> &wgpu::BindGroup {
    if use_wide {
        exe.coop_f16_vk_wide_bind_groups
            .get(&step_i)
            .unwrap_or(&exe.bind_groups[gpu_bi])
    } else {
        &exe.bind_groups[gpu_bi]
    }
}

fn require_equal_shapes(graph: &Graph, ids: &[NodeId], op_name: &str) {
    let s0 = graph.node(ids[0]).shape.num_elements().unwrap_or(0);
    for &id in &ids[1..] {
        let si = graph.node(id).shape.num_elements().unwrap_or(0);
        if si != s0 {
            panic!(
                "rlx-wgpu {op_name}: broadcasting not yet implemented; \
                    inputs must have the same element count (got {s0} vs {si})"
            );
        }
    }
}

/// Bind the entire arena in one storage buffer range when it fits the device limit.
/// Can a kernel that addresses the arena with ABSOLUTE offsets be bound?
///
/// `bind_op_output_window` rebases the binding onto a window around the op's
/// operands when the arena is sharded or larger than one storage binding, and an
/// absolute offset is meaningless against a rebased window — it would read and
/// write the wrong slots, silently. Kernels that carry absolute offsets (the
/// `scaled_lowp` / `quant_i8` / `q_matmul` / `q_conv2d` family, matching the
/// `ScaledGroupedMatMul` convention) must ask this first and keep the CPU host
/// route when it says no.
///
/// **Not exercised by the test suite, and not for lack of trying.** The sharded
/// branch is unreachable on wgpu — `buffer.rs` hard-panics on a striped arena
/// before any of this runs, deliberately (striping produced silently wrong
/// SynthStrip output). The other branch needs an arena larger than the device's
/// real `max_storage_buffer_binding_size`, and `RLX_WGPU_MAX_BIND_MB` only caps
/// the GGUF path, not this helper. So this is correct by construction — it asks
/// exactly the question `bind_op_output_window` answers — rather than by
/// measurement. Worth a synthetic cap on the limit if that regime ever matters.
pub(crate) fn arena_binds_whole_at_zero(dev: &wgpu::Device, arena: &Arena) -> bool {
    arena_whole_arena_bind(arena, dev.limits().max_storage_buffer_binding_size)
        .is_some_and(|(base, _)| base == 0)
}

/// Can one bind window hold the activations `act_ids` together with staged
/// copies of whichever of `maybe_parked` live in the separate weight buffer?
///
/// A generic op reads a parked weight by copying it into the arena's scratch
/// tail and widening its bind window to cover the copy. When the activations
/// sit far from that tail — any arena larger than the storage-binding limit
/// (2 GiB on NVIDIA) — no single window reaches both, and the op would read its
/// weight from outside the binding. Callers host the op instead.
pub(crate) fn parked_operands_reachable(
    dev: &wgpu::Device,
    arena: &Arena,
    act_ids: &[NodeId],
    maybe_parked: &[NodeId],
) -> bool {
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    if arena.is_sharded() || arena_whole_arena_bind(arena, max_binding).is_some() {
        return true;
    }
    let staged: u64 = maybe_parked
        .iter()
        .filter(|&&id| crate::buffer::is_weight_off(arena.offset(id)))
        .map(|&id| (arena.len_of(id) as u64).div_ceil(256) * 256)
        .sum();
    if staged == 0 {
        return true;
    }
    let scratch = arena.scratch_off as u64;
    let mut lo = scratch;
    let mut hi = scratch + staged;
    for &id in act_ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        lo = lo.min(off as u64);
        hi = hi.max(off as u64 + arena.len_of(id) as u64);
    }
    (hi - (lo / 256) * 256) <= max_binding
}

fn arena_whole_arena_bind(arena: &Arena, max_binding: u64) -> Option<(u64, u64)> {
    if arena.is_sharded() {
        return None;
    }
    let need = arena.size as u64;
    if need > max_binding {
        return None;
    }
    // Bind size must not exceed the allocated buffer (planner may leave a small tail gap).
    let buf_bytes = arena.buffer.size();
    let size = need.min(buf_bytes).max(256);
    Some((0, size))
}

/// Clamp `[base, base+size)` so it never runs past the physical buffer.
/// `aligned_bind_size` already truncates silently — without this, lower.rs
/// keeps computing locals against the *requested* size and the shader sees
/// zeros past the real bind (F5 DiT on a single >4 GiB Metal buffer).
fn arena_clamp_bind_window(arena: &Arena, base: &mut u64, size: &mut u64) {
    let buf = if arena.is_sharded() {
        arena_bind_buf(arena, *base).0.size()
    } else {
        arena.buffer.size()
    };
    let local_base = if arena.is_sharded() {
        arena_bind_buf(arena, *base).1
    } else {
        *base
    };
    let cap = buf.saturating_sub(local_base).max(256);
    if *size > cap {
        // On a SHARDED arena this truncation is the silent-wrong-answer path.
        //
        // A kernel binds one stripe. Clamping the window here means the op asked
        // for more than the stripe holds, so whatever lay past the boundary is
        // simply not bound — and reads of it come back as **zero**. No error, no
        // warning, and a result that is entirely plausible: a convolution in that
        // state returns its bias for every voxel, which looks like a real feature
        // map. `Arena::straddles_shards` exists to catch this at compile time,
        // before any wrong number exists; this is the last line of defence for
        // whatever it does not cover.
        //
        // Unsharded arenas clamp benignly (the caller over-requested against the
        // single buffer's tail), so the report is gated on `is_sharded`.
        // A whole-stripe window on the LAST stripe over-requests by design: that
        // stripe is shorter, and the clamp only drops addresses past the end
        // of the arena, where nothing lives. Kitten under a 2 GiB cap printed
        // this warning for exactly that.
        let cuts_live_bytes = base.saturating_add(cap) < arena.size as u64;
        if arena.is_sharded() && cuts_live_bytes {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "[rlx-wgpu] WARNING: bind window clamped on a sharded arena \
                     (base={base} requested={size} available={cap}). Operands of \
                     this op do not share a stripe; the part outside the bound \
                     window reads as ZERO, silently. Host the op \
                     (`RLX_WGPU_FORCE_HOST=1`) or raise the shard size. \
                     Reported once per process."
                );
            }
        }
        *size = cap;
    }
}

/// Map a logical rebase (window start in arena address space) to the physical
/// buffer + local bind offset.
fn arena_bind_buf(arena: &Arena, rebase: u64) -> (&wgpu::Buffer, u64) {
    if arena.is_sharded() {
        let (buf, local) = arena.resolve_act(rebase as usize);
        (buf, local as u64)
    } else {
        (&arena.buffer, rebase)
    }
}

/// Bind arena storage at a logical rebase window (shard-aware).
fn bind_arena_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    mut rebase: u64,
    mut size: u64,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    arena_clamp_bind_window(arena, &mut rebase, &mut size);
    let (buf, local) = arena_bind_buf(arena, rebase);
    bind_two_buf0_window(device, kernel, buf, local, size, params)
}

/// A [`crate::kernels::two_window_kernel`] bind group: binding 0 the input's
/// window, 2 the output's — disjoint ranges (they lie in different stripes),
/// so both may be writable.
fn bind_two_windows(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    (mut b0, mut s0): (u64, u64),
    (mut b1, mut s1): (u64, u64),
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    arena_clamp_bind_window(arena, &mut b0, &mut s0);
    arena_clamp_bind_window(arena, &mut b1, &mut s1);
    assert!(
        b0 + s0 <= b1 || b1 + s1 <= b0,
        "rlx-wgpu: two-window op with overlapping windows ({b0}+{s0}, {b1}+{s1})"
    );
    let (buf0, l0) = arena_bind_buf(arena, b0);
    let (buf1, l1) = arena_bind_buf(arena, b1);
    fn entry(binding: u32, buf: &wgpu::Buffer, off: u64, size: u64) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf,
                offset: off,
                size: aligned_bind_size(size, off, buf.size()),
            }),
        }
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rlx-wgpu two-window"),
        layout: &kernel.bgl,
        entries: &[
            entry(0, buf0, l0, s0),
            wgpu::BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
            entry(2, buf1, l1, s1),
        ],
    })
}

/// True when activation nodes do not all lie in one shard stripe.
fn arena_span_crosses_shard(arena: &Arena, ids: &[NodeId]) -> bool {
    if !arena.is_sharded() {
        return false;
    }
    let s = arena.shard_size as u64;
    let mut shard: Option<u64> = None;
    for &id in ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let end = o.saturating_add(arena.len_of(id) as u64).saturating_sub(1);
        let s0 = o / s;
        let s1 = end / s;
        if s0 != s1 {
            return true;
        }
        match shard {
            None => shard = Some(s0),
            Some(prev) if prev != s0 => return true,
            _ => {}
        }
    }
    false
}

/// Pick a single-shard subset for windowing when `ids` span multiple shards.
/// Prefers the shard of the **first** activation id (callers put the op output
/// first) so GPU writes land in the real output slot; inputs are staged in.
fn arena_ids_for_shard_window(arena: &Arena, ids: &[NodeId]) -> Vec<NodeId> {
    if !arena_span_crosses_shard(arena, ids) {
        let acts: Vec<NodeId> = ids
            .iter()
            .copied()
            .filter(|&id| !crate::buffer::is_weight_off(arena.offset(id)))
            .collect();
        return acts;
    }
    let s = arena.shard_size as u64;
    let prefer_shard = ids
        .iter()
        .find(|&&id| !crate::buffer::is_weight_off(arena.offset(id)))
        .map(|&id| (arena.offset(id) as u64) / s);
    let Some(want) = prefer_shard else {
        return Vec::new();
    };
    ids.iter()
        .copied()
        .filter(|&id| {
            let off = arena.offset(id);
            !crate::buffer::is_weight_off(off) && (off as u64) / s == want
        })
        .collect()
}

fn arena_window_for_nodes(dev: &wgpu::Device, arena: &Arena, ids: &[NodeId]) -> (u64, u64) {
    if arena.is_sharded() {
        let local_ids = arena_ids_for_shard_window(arena, ids);
        let spec = arena.bind_spec_for_nodes(dev, &local_ids);
        return (spec.rebase, spec.size);
    }
    // wgpu requires storage buffer binding offsets aligned to 256 bytes.
    const ALIGN: u64 = 256;
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    if let Some(w) = arena_whole_arena_bind(arena, max_binding) {
        return w;
    }
    let mut lo: u64 = u64::MAX;
    let mut hi: u64 = 0;
    for &id in ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let len = arena.len_of(id) as u64;
        lo = lo.min(o);
        hi = hi.max(o.saturating_add(len));
    }
    if lo == u64::MAX {
        return (0, max_binding.max(256));
    }
    let span = hi.saturating_sub(lo).max(1);
    if span > max_binding {
        let mut details = String::new();
        for &id in ids.iter().take(6) {
            let off = arena.offset(id);
            let len = arena.len_of(id);
            details.push_str(&format!(" id={id:?}@{off}+{len};"));
        }
        panic!(
            "rlx-wgpu: op needs {} bytes of arena span (>{});{}",
            span, max_binding, details
        );
    }
    let mut base = (lo / ALIGN) * ALIGN;
    // Bind only the byte span the op needs (not the full 4 GiB cap) so we
    // don't slide the window to the arena tail and drop low-offset tensors.
    let mut size = span.div_ceil(ALIGN) * ALIGN;
    size = size.max(256).min(max_binding);
    if base.saturating_add(size) > arena.size as u64 {
        base = (arena.size as u64).saturating_sub(size);
        base = (base / ALIGN) * ALIGN;
    }
    if base > lo || base.saturating_add(size) < hi {
        base = (lo / ALIGN) * ALIGN;
        size = hi.saturating_sub(base).div_ceil(ALIGN) * ALIGN;
        size = size.max(256).min(max_binding);
        if base.saturating_add(size) > arena.size as u64 {
            base = hi.saturating_sub(size);
            base = (base / ALIGN) * ALIGN;
        }
    }
    arena_clamp_bind_window(arena, &mut base, &mut size);
    (base, size)
}

fn arena_local_off_f32(arena: &Arena, id: NodeId, base: u64) -> u32 {
    let off = arena.offset(id);
    // A weight-buffer offset carries `WEIGHT_BUF_TAG` (bit 62) and indexes a
    // *different buffer*. Rebasing it against an act-arena window is not just
    // wrong, it is SILENTLY wrong: `(tagged - base) / 4` truncated to u32 comes
    // out as a small, perfectly plausible index (bit 62 vanishes in the cast),
    // so the kernel reads whatever activation happens to sit there — usually
    // zeros, this early in a graph. That is how Qwen3-0.6B F32 on a >4 GiB
    // arena produced an all-zero token embedding and emitted token id 0
    // forever. Callers must stage weight params into the act window
    // (`arena_off_in_window_or_stage`) or bind the weight buffer separately
    // (`run_gather_split`, fused GGUF GEMV); there is no correct rebase here.
    assert!(
        !crate::buffer::is_weight_off(off),
        "rlx-wgpu: arena_local_off_f32 on weight-buffer node {id:?} (off={off:#x}) - stage it into the act window or bind the weight buffer separately"
    );
    (((off as u64).saturating_sub(base)) / 4) as u32
}

/// Split-binding embedding gather for >4 GiB arenas (see `Step::GatherSplit`).
///
/// The table and the idx/output slots can be more than one ≤4 GiB binding
/// window apart, so they're bound as separate read-only windows of the arena;
/// the output goes to a dedicated read-write buffer that is copied back into
/// the arena afterwards (the arena cannot also be bound read-write in the same
/// dispatch — wgpu treats STORAGE_READ_WRITE as exclusive per buffer). Mirrors
/// [`crate::gguf_gpu::run_dequant_matmul_gguf_gemv`].
#[allow(clippy::too_many_arguments)]
fn run_gather_split(
    arena: &Arena,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    n_out: u32,
    n_idx: u32,
    dim: u32,
    vocab: u32,
    table_byte_off: usize,
    idx_byte_off: usize,
    out_byte_off: usize,
) {
    const ALIGN: u64 = 256;
    let max_bind = device.limits().max_storage_buffer_binding_size;

    // Table / idx may live in the weight buffer (tagged offsets) or the act
    // arena — always `resolve_w` so bit-62 tags are stripped correctly.
    let t_bytes = (vocab as u64) * (dim as u64) * 4;
    let (t_buf, t_raw) = arena.resolve_w(table_byte_off);
    let t_base = (t_raw as u64 / ALIGN) * ALIGN;
    let t_local = t_base;
    let t_size = ((t_raw as u64 + t_bytes - t_base).div_ceil(16) * 16)
        .min(t_buf.size().saturating_sub(t_local));

    // Index window: cover [idx_byte_off, + n_idx*4).
    let i_bytes = ((n_idx as u64) * 4).max(4);
    let (i_buf, i_raw) = arena.resolve_w(idx_byte_off);
    let i_base = (i_raw as u64 / ALIGN) * ALIGN;
    let i_local = i_base;
    let i_size = ((i_raw as u64 + i_bytes - i_base).div_ceil(16) * 16)
        .min(i_buf.size().saturating_sub(i_local));

    assert!(
        t_size <= max_bind && i_size <= max_bind,
        "rlx-wgpu gather_split: window too large (table={t_size}, idx={i_size}, max={max_bind})"
    );

    // Separate output buffer (rw) — copied into the arena after the dispatch.
    let out_bytes = ((n_out as u64) * 4).max(4);
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rlx-wgpu gather_split out"),
        size: out_bytes.div_ceil(16) * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let p = GatherParams {
        n_out,
        n_idx,
        dim,
        vocab,
        in_off: ((t_raw as u64 - t_base) / 4) as u32,
        idx_off: ((i_raw as u64 - i_base) / 4) as u32,
        out_off: 0,
        _p0: 0,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rlx-wgpu gather_split uniform"),
        size: std::mem::size_of::<GatherParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));

    let gk = gather_split_kernel(device);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rlx-wgpu gather_split bg"),
        layout: &gk.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: t_buf,
                    offset: t_local,
                    size: wgpu::BufferSize::new(t_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: i_buf,
                    offset: i_local,
                    size: wgpu::BufferSize::new(i_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("rlx-wgpu gather_split"),
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rlx-wgpu gather_split pass"),
            ..Default::default()
        });
        pass.set_pipeline(&gk.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        let (gx, gy, gz) = dispatch_dims(n_out, 64);
        pass.dispatch_workgroups(gx, gy, gz);
    }
    // Copy the embedding back into the arena (distinct buffers → legal).
    let (dst, dst_off) = arena.resolve_w(out_byte_off);
    enc.copy_buffer_to_buffer(&out_buf, 0, dst, dst_off as u64, out_bytes);
    queue.submit(std::iter::once(enc.finish()));
}

fn arena_tensor_in_window(arena: &Arena, id: NodeId, base: u64, size: u64) -> bool {
    let src_tagged = arena.offset(id);
    // Weight-buffer params are never inside the act bind window; callers stage
    // them (or bind the weight buffer separately for packed GGUF).
    if crate::buffer::is_weight_off(src_tagged) {
        return false;
    }
    let src = src_tagged as u64;
    let len = arena.len_of(id) as u64;
    src >= base && src.saturating_add(len) <= base.saturating_add(size)
}

/// True when two planned arena slots share any byte (memory planner reuse).
fn arena_tensors_overlap(arena: &Arena, a: NodeId, b: NodeId) -> bool {
    if a == b {
        return true;
    }
    // The `a == b` shortcut above is about node identity, not bytes, and stays:
    // a node trivially overlaps itself even at zero length. The interval test
    // itself delegates to the planner's primitive, so this is no longer a
    // separate definition of overlap that can drift from the others.
    let r = |id: NodeId| rlx_ir::arena_range::ByteRange::new(arena.offset(id), arena.len_of(id));
    r(a).overlaps(&r(b))
}

/// Arena bind window for matmul: when the weight alone fits the bind limit but
/// activations + weight do not, anchor on the param tensor (e.g. tied `LmHead`).
fn arena_matmul_bind_window(
    device: &wgpu::Device,
    arena: &Arena,
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    out_id: NodeId,
    a_id: NodeId,
    b_id: NodeId,
    b_in_arena: bool,
) -> (u64, u64, bool) {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if let Some((base, size)) = arena_whole_arena_bind(arena, max_binding) {
        return (base, size, false);
    }
    if !b_in_arena {
        // B is read from the separate f16 shadow buffer (F16 / Coop16 /
        // CoopF16Vk), so the arena binding only carries the activation A and
        // the output C. Anchor on [out, a] — NOT on B. Anchoring on a >4 GiB
        // param B (e.g. the tied F32 lm_head/embedding) would push the window
        // onto the weight and leave C outside it, dropping the output write
        // (logits stayed mostly zero → argmax = STOP).
        let (base, size) = arena_window_for_nodes(device, arena, &[out_id, a_id]);
        return (base, size, false);
    }
    let ids = [out_id, a_id, b_id];
    let all_fits =
        arena_span_bytes(arena, &ids) <= max_binding && !arena_span_crosses_shard(arena, &ids);
    let b_bytes = arena.len_of(b_id) as u64;
    let b_is_param = tensor_is_graph_param(graph, param_offsets, b_id);
    // Param-anchor is unsafe on sharded arenas: the weight stripe rarely holds
    // the matmul output, so C writes land at bogus local offsets.
    let param_anchor = !arena.is_sharded()
        && b_is_param
        && b_bytes <= max_binding
        && (!all_fits || b_bytes > arena_stage_cap());
    let (mut base, mut size) = if param_anchor {
        arena_window_for_nodes(device, arena, &[b_id])
    } else if all_fits {
        arena_window_for_nodes(device, arena, &ids)
    } else if arena_span_bytes(arena, &[out_id, b_id]) <= max_binding
        && !arena_span_crosses_shard(arena, &[out_id, b_id])
    {
        // Prefer covering activation+weight over staging a huge B (F5 packs a
        // 0.5 GiB Concat weight at off=0; staging it into a far output window
        // exceeds arena_stage_cap()).
        arena_window_for_nodes(device, arena, &[out_id, b_id])
    } else if arena_span_bytes(arena, &[out_id, a_id]) <= max_binding
        && !arena_span_crosses_shard(arena, &[out_id, a_id])
    {
        arena_window_for_nodes(device, arena, &[out_id, a_id])
    } else {
        // Prefer the matmul output stripe on sharded arenas.
        arena_window_for_nodes(device, arena, &[out_id])
    };
    let param_anchor = param_anchor
        || (!arena.is_sharded()
            && b_is_param
            && b_bytes <= max_binding
            && !arena_tensor_in_window(arena, b_id, base, size));
    if param_anchor && !arena_tensor_in_window(arena, b_id, base, size) {
        (base, size) = arena_window_for_nodes(device, arena, &[b_id]);
    }
    (base, size, param_anchor)
}

/// Grow `[base, base+size)` to cover all listed tensors when the span still
/// fits `max_storage_buffer_binding_size` (avoids spurious staging copies).
fn arena_expand_bind_window(
    arena: &Arena,
    ids: &[NodeId],
    base: &mut u64,
    size: &mut u64,
    max_binding: u64,
) {
    const ALIGN: u64 = 256;
    let mut lo = *base;
    let mut hi = base.saturating_add(*size);
    for &id in ids {
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            continue;
        }
        let o = off as u64;
        let len = arena.len_of(id) as u64;
        lo = lo.min(o);
        hi = hi.max(o.saturating_add(len));
    }
    let span = hi.saturating_sub(lo).max(1);
    if span > max_binding {
        return;
    }
    if arena.is_sharded() {
        let s = arena.shard_size as u64;
        if lo / s != (hi.saturating_sub(1)) / s {
            return; // would cross shard — keep existing window
        }
        // Keep the whole stripe bound so the per-shard stage reserve stays
        // addressable. Tight sub-windows forced huge BufferCopies / panics and
        // left staged bytes outside the bind range.
        let shard_base = (lo / s) * s;
        *base = shard_base;
        *size = s.min(max_binding).max(256);
        return;
    }
    *base = (lo / ALIGN) * ALIGN;
    *size = span.div_ceil(ALIGN) * ALIGN;
    *size = (*size).max(256).min(max_binding);
    if (*base).saturating_add(*size) > arena.size as u64 {
        *base = (arena.size as u64).saturating_sub(*size);
        *base = (*base / ALIGN) * ALIGN;
    }
}

fn arena_off_in_bind_window(
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    device: &wgpu::Device,
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    id: NodeId,
    base: &mut u64,
    size: &mut u64,
) -> u32 {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if let Some((b, s)) = arena_whole_arena_bind(arena, max_binding) {
        *base = b;
        *size = s;
        // …but only activations live in that window. A param parked in the
        // separate weight buffer has to be staged in even when the whole act
        // arena binds — which is precisely the case this used to miss, because
        // "arena fits one binding" and "params are in another buffer" are
        // independent conditions. `from_plan_split` parks every param once
        // act + params + scratch exceed the bind cap, so a model whose
        // activations alone stay small (Qwen3-0.6B F32) hit the shortcut for
        // every weight it read.
        if !crate::buffer::is_weight_off(arena.offset(id)) {
            return arena_local_off_f32(arena, id, b);
        }
    }
    if arena_tensor_in_window(arena, id, *base, *size) {
        arena_local_off_f32(arena, id, *base)
    } else {
        let len = arena.len_of(id) as u64;
        if tensor_is_graph_param(graph, param_offsets, id) && len > max_binding {
            panic!(
                "rlx-wgpu: param node {:?} ({} bytes) exceeds max_storage_buffer_binding_size \
                 ({max_binding}); split weights or use f16 shadow binds",
                id, len
            );
        }
        if len > arena_stage_cap() {
            let op = &graph.node(id).op;
            panic!(
                "rlx-wgpu: bind_window would stage {} bytes for {:?} op={op:?} \
                 (off={}, base={}, bind_size={})",
                len,
                id,
                arena.offset(id),
                *base,
                *size,
            );
        }
        arena_off_in_window_or_stage(arena, schedule, scratch, base, size, max_binding, id)
    }
}

/// Bind window for ops that read/write multiple arena tensors (conv, concat, …).
/// Returns `(base, size)` and rebased f32 offsets; stages operands that fall outside
/// the window when the full span exceeds `max_storage_buffer_binding_size`.
fn arena_multi_op_window(
    dev: &wgpu::Device,
    arena: &Arena,
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    _schedule: &mut Vec<Step>,
    scratch: &mut u64,
    ids: &[NodeId],
) -> (u64, u64, bool) {
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    if let Some((base, size)) = arena_whole_arena_bind(arena, max_binding) {
        *scratch = arena.scratch_off as u64;
        return (base, size, false);
    }
    let param_anchor = if arena.is_sharded() {
        // On striped arenas, never anchor on a far param — that leaves the
        // op output outside the bound shard and `arena_local_off_f32` writes
        // corrupt the wrong stripe. Stage params into the output shard instead.
        None
    } else if arena_span_bytes(arena, ids) > max_binding || arena_span_crosses_shard(arena, ids) {
        ids.iter()
            .find(|&&id| {
                let nbytes = arena.len_of(id) as u64;
                tensor_is_graph_param(graph, param_offsets, id) && nbytes <= max_binding
            })
            .copied()
    } else {
        None
    };
    let mut param_anchored = param_anchor.is_some();
    let (mut base, mut size) =
        if arena_span_bytes(arena, ids) <= max_binding && !arena_span_crosses_shard(arena, ids) {
            arena_window_for_nodes(dev, arena, ids)
        } else if let Some(id) = param_anchor {
            arena_window_for_nodes(dev, arena, &[id])
        } else {
            // Span exceeds one storage bind (unsharded >4 GiB arenas) or crosses
            // shards: anchor on the op output (first non-param) and stage far
            // inputs into that window.
            let outish = ids
                .iter()
                .copied()
                .find(|&id| !tensor_is_graph_param(graph, param_offsets, id))
                .unwrap_or(ids[0]);
            arena_window_for_nodes(dev, arena, &[outish])
        };
    if let Some(id) = param_anchor {
        if !arena_tensor_in_window(arena, id, base, size) {
            (base, size) = arena_window_for_nodes(dev, arena, &[id]);
        }
        param_anchored = true;
    } else if !arena.is_sharded() {
        for &id in ids {
            let nbytes = arena.len_of(id) as u64;
            if tensor_is_graph_param(graph, param_offsets, id)
                && nbytes <= max_binding
                && !arena_tensor_in_window(arena, id, base, size)
            {
                (base, size) = arena_window_for_nodes(dev, arena, &[id]);
                param_anchored = true;
                break;
            }
        }
    }
    *scratch = arena.scratch_off as u64;
    // Staging into scratch must land inside the bound window.
    if param_anchored
        || arena_span_crosses_shard(arena, ids)
        || arena_span_bytes(arena, ids) > max_binding
    {
        arena_ensure_scratch_for_window(arena, scratch, base, size);
    }
    (base, size, param_anchored)
}

fn arena_bind_window_covering_scratch_if_needed(
    arena: &Arena,
    base: u64,
    size: u64,
    scratch: u64,
) -> u64 {
    // Planner places scratch at the arena tail; do not relocate the bind
    // window until this op has actually started staging into scratch.
    if scratch <= arena.scratch_off as u64 {
        return base;
    }
    if scratch >= base && scratch.saturating_add(arena_stage_cap()) <= base.saturating_add(size) {
        return base;
    }
    arena_window_covering_scratch(arena, base, size)
}

/// Keep staging writes inside `[base, base+size)` when the bind window is anchored on a
/// param far from the arena tail scratch zone.
fn arena_ensure_scratch_in_window(scratch: &mut u64, base: u64, size: u64) {
    let cap = arena_stage_cap().min(size);
    let end = base.saturating_add(size);
    if *scratch < base || scratch.saturating_add(cap) > end {
        *scratch = end.saturating_sub(cap);
        *scratch = (*scratch / 256) * 256;
    }
}

/// Prefer the dedicated stage reserve (never overlaps live tensors) when the
/// arena is striped **or** unsharded-but-oversized with a compile-time scratch
/// tail. Falling back to “scratch at bind-window end” on a single >4 GiB
/// buffer parked staging on top of F5 params at the arena tail and zeroed the
/// whole DiT (`RLX_WGPU_LARGE_BUFFERS=1`).
fn arena_ensure_scratch_for_window(arena: &Arena, scratch: &mut u64, base: u64, size: u64) {
    if arena.is_sharded() {
        let stage = arena.shard_stage_off(base as usize) as u64;
        let stage_end = arena.shard_stage_end(base as usize) as u64;
        // Keep an already-bumping cursor inside this stripe's reserve. Resetting
        // to `stage` on every call made the second staged tensor (e.g. LN beta)
        // overwrite the first (gamma) — F5 FusedResidualLN then read gamma=0
        // and wrote an all-zero normalized row.
        if *scratch >= stage && *scratch < stage_end {
            return;
        }
        if stage >= base
            && stage.saturating_add(arena_stage_cap().min(size)) <= base.saturating_add(size)
        {
            *scratch = stage;
            return;
        }
        // Window doesn't cover the reserve (sub-window bind) — slide scratch to
        // the reserve and rely on callers binding the whole shard when staging.
        *scratch = stage;
        return;
    }
    if arena.scratch_bytes > 0 {
        let stage = arena.scratch_off as u64;
        let reserve = arena.scratch_bytes as u64;
        let stage_end = stage.saturating_add(reserve);
        if *scratch >= stage && *scratch < stage_end {
            return;
        }
        if stage >= base && stage < base.saturating_add(size) {
            *scratch = stage;
            return;
        }
        // Point at the safe tail even when the current window doesn't cover it;
        // `arena_off_in_window_or_stage` widens the bind to include `dst`.
        let _ = stage_end;
        *scratch = stage;
        return;
    }
    arena_ensure_scratch_in_window(scratch, base, size);
}

#[allow(dead_code)]
fn arena_off_for_window(
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    id: NodeId,
    _window_ids: &[NodeId],
    mut base: u64,
    mut size: u64,
    max_binding: u64,
    _fits_in_one_binding: bool,
) -> u32 {
    let src = arena.offset(id) as u64;
    let len = arena.len_of(id) as u64;
    if src >= base && src.saturating_add(len) <= base.saturating_add(size) {
        arena_local_off_f32(arena, id, base)
    } else {
        arena_off_in_window_or_stage(
            arena,
            schedule,
            scratch,
            &mut base,
            &mut size,
            max_binding,
            id,
        )
    }
}

/// Window into `f16_buffer` for matmul weight reads (`params.b_off` is in
/// f16-element indices, matching the f32 arena word index).
fn f16_weight_bind_range(
    dev: &wgpu::Device,
    f16_buf_bytes: u64,
    b_off: u32,
    k: u32,
    n: u32,
    batch: u32,
    b_batch_stride: u32,
) -> (u64, u64, u32) {
    const ALIGN: u64 = 256;
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    let b0 = b_off as u64;
    let span = (k as u64).saturating_mul(n as u64);
    let batch_n = batch.max(1) as u64;
    let stride = if batch_n > 1 {
        b_batch_stride as u64
    } else {
        span
    };
    let hi_elems = b0
        .saturating_add((batch_n - 1).saturating_mul(stride))
        .saturating_add(span);
    let lo_byte = b0.saturating_mul(2);
    let hi_byte = hi_elems.saturating_mul(2).saturating_add(8);
    let need = hi_byte.saturating_sub(lo_byte).max(1);
    if need > max_binding {
        panic!(
            "rlx-wgpu: f16 weight region needs {need} bytes (> {max_binding}); \
             matmul k={k} n={n} batch={batch}"
        );
    }
    let mut base = (lo_byte / ALIGN) * ALIGN;
    let mut size = need.div_ceil(ALIGN) * ALIGN;
    size = size.max(256).min(max_binding).min(f16_buf_bytes);
    if base.saturating_add(size) < hi_byte {
        base = hi_byte.saturating_sub(size);
        base = (base / ALIGN) * ALIGN;
    }
    if base.saturating_add(size) > f16_buf_bytes {
        base = f16_buf_bytes.saturating_sub(size);
        base = (base / ALIGN) * ALIGN;
    }
    let rebased = b_off.saturating_sub((base / 2) as u32);
    (base, size, rebased)
}

/// Window into `f16_buffer` covering every `(first_elem, len)` range a
/// CoopF16Vk kernel reads — A and B both live in the f16 shadow, at their f32
/// arena word index. Returns `(base_bytes, size_bytes, base_elem)`; each range
/// is read at `first_elem - base_elem` inside the window.
///
/// The kernels used to get B's offset rebased into a window sized for B alone
/// and A's offset relative to the *f32* arena window, so A was read from the
/// wrong place (often outside the binding) unless both windows started at 0:
/// a 32×16×32 product came out ~100× off on an RTX 3080 Ti.
pub(crate) fn coop_f16_vk_window(
    dev: &wgpu::Device,
    f16_buf_bytes: u64,
    ranges: &[(u64, u64)],
) -> (u64, u64, u32) {
    const ALIGN: u64 = 256;
    let lo = ranges.iter().map(|r| r.0).min().unwrap_or(0) * 2;
    let hi = ranges.iter().map(|r| r.0 + r.1).max().unwrap_or(0) * 2;
    let base = (lo / ALIGN) * ALIGN;
    let size = (hi - base).max(1).div_ceil(ALIGN) * ALIGN;
    let size = size.min(f16_buf_bytes - base);
    let max_binding = dev.limits().max_storage_buffer_binding_size;
    assert!(
        size <= max_binding && base + size >= hi.min(f16_buf_bytes),
        "rlx-wgpu CoopF16Vk: operands span {} bytes of the f16 shadow (> {max_binding})",
        hi - base
    );
    (base, size, (base / 2) as u32)
}

/// The most one staging copy may hold: the stage reserve in effect (smaller
/// in wasm, or under `RLX_WGPU_SHARD_STAGE_MIB`), which is all the room there
/// is. The full constant here let a copy run past a smaller reserve.
fn arena_stage_cap() -> u64 {
    crate::buffer::shard_stage_reserve() as u64
}

/// Output spatial positions computed per thread by `conv2d.wgsl` (register
/// tiling for weight reuse). MUST equal `TILE` in that kernel.
const CONV2D_TILE: u32 = 4;

/// Return a window-local f32 offset, staging into scratch when the tensor lies
/// outside the bind window (via `copy_buffer_to_buffer`).
fn arena_off_in_window_or_stage(
    arena: &Arena,
    schedule: &mut Vec<Step>,
    scratch: &mut u64,
    base: &mut u64,
    size: &mut u64,
    max_binding: u64,
    id: NodeId,
) -> u32 {
    let src_tagged = arena.offset(id);
    let len = arena.len_of(id) as u64;
    if crate::buffer::is_weight_off(src_tagged) {
        // Params live in a separate buffer — always stage into the act window.
        if len > arena_stage_cap() {
            panic!(
                "rlx-wgpu: cannot stage {} bytes for weight node {:?} (cap {})",
                len,
                id,
                arena_stage_cap()
            );
        }
        if arena.is_sharded() {
            let s = arena.shard_size as u64;
            let win_shard = *base / s;
            let stage_cap = crate::buffer::shard_stage_reserve() as u64;
            if len > stage_cap {
                panic!(
                    "rlx-wgpu: cannot stage {} bytes for weight node {:?} \
                     (shard reserve {stage_cap})",
                    len, id
                );
            }
            *base = win_shard * s;
            *size = s.min(max_binding).max(256);
            arena_ensure_scratch_for_window(arena, scratch, *base, *size);
            let stage_begin = arena.shard_stage_off(*base as usize) as u64;
            let stage_end = arena.shard_stage_end(*base as usize) as u64;
            let aligned = len.div_ceil(256) * 256;
            assert!(
                aligned <= stage_end - stage_begin,
                "rlx-wgpu: cannot stage {len} bytes for weight node {id:?}: the stripe's \
                 stage reserve is {} bytes",
                stage_end - stage_begin
            );
            // Bump-allocate inside the reserve; wrap if this op's stages fill it.
            if scratch.saturating_add(aligned) > stage_end {
                *scratch = stage_begin;
            }
            let dst = *scratch;
            *scratch = scratch.saturating_add(aligned);
            schedule.push(Step::BufferCopy {
                src_byte_off: src_tagged as u64,
                dst_byte_off: dst,
                bytes: len as u32,
            });
            return ((dst.saturating_sub(*base)) / 4) as u32;
        }
        // Unsharded act arena: bump-allocate inside the dedicated scratch
        // tail and wrap when an op stages more than fits in one pass.
        // Without wrapping, parking many F32 params in the weight buffer
        // walked `scratch` past `arena.size` and matmul/gather read zeros.
        let aligned = len.div_ceil(256) * 256;
        let stage_begin = arena.scratch_off as u64;
        let stage_end = stage_begin.saturating_add(arena.scratch_bytes.max(1) as u64);
        if (arena.scratch_bytes as u64) < len {
            panic!(
                "rlx-wgpu: cannot stage {} bytes for weight node {:?} \
                 (scratch reserve {} bytes)",
                len, id, arena.scratch_bytes
            );
        }
        if *scratch < stage_begin || scratch.saturating_add(aligned) > stage_end {
            *scratch = stage_begin;
        }
        let dst = *scratch;
        *scratch = scratch.saturating_add(aligned);
        schedule.push(Step::BufferCopy {
            src_byte_off: src_tagged as u64,
            dst_byte_off: dst,
            bytes: len as u32,
        });
        // Widen the act bind window so the shader can see the staged copy
        // (same as the non-weight staging path below).
        let lo = (*base).min(dst);
        let hi = (*base)
            .saturating_add(*size)
            .max(dst.saturating_add(aligned));
        let span = hi.saturating_sub(lo).max(1);
        if span <= max_binding {
            const ALIGN: u64 = 256;
            *base = (lo / ALIGN) * ALIGN;
            *size = span.div_ceil(ALIGN) * ALIGN;
            *size = (*size).max(256).min(max_binding);
            if (*base).saturating_add(*size) > arena.size as u64 {
                *base = (arena.size as u64).saturating_sub(*size);
                *base = (*base / ALIGN) * ALIGN;
            }
            arena_clamp_bind_window(arena, base, size);
        } else {
            // The staged copy cannot share a binding with this op's window: the
            // offset returned would point outside the binding and the shader
            // would read zeros. Callers check `parked_operands_reachable` and
            // host the op first; reaching here means one did not.
            panic!(
                "rlx-wgpu: staged weight {id:?} at {dst} is out of reach of bind window \
                 [{}, {}) (max binding {max_binding}); host the op instead",
                *base,
                *base + *size
            );
        }
        return ((dst.saturating_sub(*base)) / 4) as u32;
    }
    let src = src_tagged as u64;
    if src >= *base && src.saturating_add(len) <= (*base).saturating_add(*size) {
        return arena_local_off_f32(arena, id, *base);
    }
    if len > arena_stage_cap() {
        panic!(
            "rlx-wgpu: cannot stage {} bytes for node {:?} (cap {})",
            len,
            id,
            arena_stage_cap()
        );
    }
    if arena.is_sharded() {
        let s = arena.shard_size as u64;
        let win_shard = *base / s;
        let src_shard = src / s;
        let src_end_shard = src.saturating_add(len).saturating_sub(1) / s;
        // Same stripe: open the whole shard instead of copying into the reserve.
        // Requires the WHOLE tensor (not just its start byte) to sit inside
        // `win_shard` — a tensor straddling into the next stripe (e.g. a
        // large per-block param tail-appended near a shard boundary) would
        // otherwise get a local offset whose tail reads past this shard's
        // physical buffer (silently clamped/zeroed by wgpu), corrupting
        // exactly the columns/rows that spilled over — this produced a
        // small-but-correlated wrong result (e.g. AdaLN modulation Gemm)
        // instead of a loud failure.
        if src_shard == win_shard && src_end_shard == win_shard {
            *base = win_shard * s;
            *size = s.min(max_binding).max(256);
            arena_clamp_bind_window(arena, base, size);
            return arena_local_off_f32(arena, id, *base);
        }
        let stage_cap = crate::buffer::shard_stage_reserve() as u64;
        if len > stage_cap {
            // Too large to stage: open a whole-stripe window on the tensor's
            // own shard. Callers that need both this tensor and the previous
            // window's contents must have already packed or used a host path.
            // Prefer keeping the write target (current window) and erroring
            // only when we cannot address the tensor at all.
            panic!(
                "rlx-wgpu: cannot stage {} bytes for node {:?} across shards \
                 (shard reserve {stage_cap}; src_shard={src_shard} win_shard={win_shard}). \
                 Shrink max_seq or raise SHARD_STAGE_RESERVE.",
                len, id
            );
        }
        // Bind the whole destination stripe so the stage reserve is in-range.
        *base = win_shard * s;
        *size = s.min(max_binding).max(256);
        arena_clamp_bind_window(arena, base, size);
        // Keep staging inside this stripe's reserved tail — never expand the
        // bind window across a shard boundary (that used to clobber live slots).
        arena_ensure_scratch_for_window(arena, scratch, *base, *size);
        let stage_cap = crate::buffer::shard_stage_reserve() as u64;
        let stage_begin = arena.shard_stage_off(*base as usize) as u64;
        let stage_end = stage_begin.saturating_add(stage_cap);
        let aligned = len.div_ceil(256) * 256;
        if scratch.saturating_add(aligned) > stage_end {
            *scratch = stage_begin;
        }
        let dst = *scratch;
        *scratch = scratch.saturating_add(aligned);
        schedule.push(Step::BufferCopy {
            src_byte_off: src,
            dst_byte_off: dst,
            bytes: len as u32,
        });
        return ((dst.saturating_sub(*base)) / 4) as u32;
    }
    let aligned = len.div_ceil(256) * 256;
    // Prefer the dedicated tail reserve when present (oversized unsharded
    // arenas). Window-end parking used to clobber live params on F5 DiT.
    arena_ensure_scratch_for_window(arena, scratch, *base, *size);
    if arena.scratch_bytes > 0 {
        let stage_begin = arena.scratch_off as u64;
        let stage_end = stage_begin.saturating_add(arena.scratch_bytes as u64);
        if scratch.saturating_add(aligned) > stage_end {
            *scratch = stage_begin;
        }
    } else if scratch.saturating_add(aligned) > (*base).saturating_add(*size) {
        arena_ensure_scratch_in_window(scratch, *base, *size);
    }
    let dst = *scratch;
    *scratch = scratch.saturating_add(aligned);
    schedule.push(Step::BufferCopy {
        src_byte_off: src,
        dst_byte_off: dst,
        bytes: len as u32,
    });
    let lo = (*base).min(dst);
    let hi = (*base)
        .saturating_add(*size)
        .max(dst.saturating_add(aligned));
    let span = hi.saturating_sub(lo).max(1);
    if span <= max_binding {
        const ALIGN: u64 = 256;
        *base = (lo / ALIGN) * ALIGN;
        *size = span.div_ceil(ALIGN) * ALIGN;
        *size = (*size).max(256).min(max_binding);
        if (*base).saturating_add(*size) > arena.size as u64 {
            *base = (arena.size as u64).saturating_sub(*size);
            *base = (*base / ALIGN) * ALIGN;
        }
        arena_clamp_bind_window(arena, base, size);
    }
    if arena_tensor_in_window(arena, id, *base, *size) {
        arena_local_off_f32(arena, id, *base)
    } else {
        ((dst.saturating_sub(*base)) / 4) as u32
    }
}

/// If scratch does not fall inside `[base, base+size)`, slide the window to the tail.
fn arena_window_covering_scratch(arena: &Arena, base: u64, size: u64) -> u64 {
    let scratch = arena.scratch_off as u64;
    if scratch >= base && scratch.saturating_add(arena_stage_cap()) <= base.saturating_add(size) {
        return base;
    }
    if arena.is_sharded() {
        // Sliding to the logical arena tail would move the bind onto a
        // different stripe, invalidating every previously rebased offset
        // (Attention/QKV, norms, …) and writing outputs into the wrong
        // shard. Keep the current stripe; staging uses `shard_stage_off`.
        return base;
    }
    let new_base = (arena.size as u64).saturating_sub(size);
    (new_base / 256) * 256
}

fn arena_span_bytes(arena: &Arena, ids: &[NodeId]) -> u64 {
    let mut lo: u64 = u64::MAX;
    let mut hi: u64 = 0;
    for &id in ids {
        // Zero-byte tensors (a zero-length dimension, e.g. LuxTTS's `Expand [0,1,512]`) carry
        // an explicit empty slot at offset 0 — see the plan fixup in `compile_static_inner`.
        // They occupy nothing, so they must not anchor the window: including offset 0 here
        // would stretch it back to the head of the arena.
        if !arena.has(id) || arena.len_of(id) == 0 {
            continue;
        }
        let off = arena.offset(id);
        if crate::buffer::is_weight_off(off) {
            // Weight-buffer tensors don't enlarge the activation bind span;
            // callers stage them into the act window separately.
            continue;
        }
        let o = off as u64;
        let len = arena.len_of(id) as u64;
        lo = lo.min(o);
        hi = hi.max(o.saturating_add(len));
    }
    if lo == u64::MAX {
        0
    } else {
        hi.saturating_sub(lo)
    }
}

#[allow(dead_code)]
fn bind_two(
    device: &wgpu::Device,
    kernel: &Kernel,
    buf0: &wgpu::Buffer,
    buf1: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    if buf0.size() > max_binding {
        panic!(
            "rlx-wgpu: bind_two buffer {} bytes exceeds max_storage_buffer_binding_size {}; \
             use bind_two_buf0_window or bind_op_output_window",
            buf0.size(),
            max_binding
        );
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rlx-wgpu bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf1.as_entire_binding(),
            },
        ],
    })
}

/// Windowed arena bind. When `operand_ids` is non-empty and their span with
/// `out_id` exceeds the binding limit, falls back to output-only window
/// (callers should stage operands and rebase offsets).
fn bind_op_output_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    out_id: NodeId,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    bind_op_window(device, kernel, arena, &[out_id], params)
}

fn bind_op_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    arena: &Arena,
    ids: &[NodeId],
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let max_binding = device.limits().max_storage_buffer_binding_size;
    let (base, size) = if arena_span_bytes(arena, ids) <= max_binding {
        arena_window_for_nodes(device, arena, ids)
    } else {
        arena_window_for_nodes(device, arena, &[ids[0]])
    };
    bind_arena_window(device, kernel, arena, base, size, params)
}

/// Storage-buffer binding size for an arena window. wgpu 30 validates that
/// storage-buffer binding sizes are a multiple of 4; arena windows can end on
/// a non-4 byte (u8-packed GGUF / f16 buffers), so round up — clamped to the
/// buffer's tail so the binding never runs past the buffer end.
pub(crate) fn aligned_bind_size(size: u64, base: u64, buffer_size: u64) -> Option<NonZeroU64> {
    // Round the window up to a multiple of 4, clamped to the buffer's 4-aligned
    // capacity (the arena buffer may itself end on a non-4 byte, so `& !3`).
    let cap = (buffer_size & !3).saturating_sub(base);
    NonZeroU64::new(size.next_multiple_of(4).min(cap))
}

fn bind_two_buf0_window(
    device: &wgpu::Device,
    kernel: &Kernel,
    buf0: &wgpu::Buffer,
    buf0_base: u64,
    buf0_size: u64,
    buf1: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rlx-wgpu bg window"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf0,
                    offset: buf0_base,
                    size: aligned_bind_size(buf0_size, buf0_base, buf0.size()),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf1.as_entire_binding(),
            },
        ],
    })
}

/// Compute precision selector: derive from IR dtypes of A and B and
/// the device features.
///
/// Priority:
///   1. Coop16 — if EXPERIMENTAL_COOPERATIVE_MATRIX + SHADER_F16 +
///      F16 IR tag + b traces to a Param + M/K/N are 32/8/32 aligned.
///      Unlocks Apple's `simdgroup_matrix` / Vulkan's KHR_cooperative
///      hardware GEMM units (~18× faster than f32 ALU on Apple M-series).
///   2. F32 — every other case, *including* when AutoMixedPrecision
///      tagged the matmul as F16 but it failed Coop16's alignment
///      check. The non-coop F16 path (`matmul_f16_compute.wgsl`) was
///      empirically measured 4-5× SLOWER than the f32 baseline on
///      Apple via wgpu/naga 29 — the WGSL→MSL emit doesn't unlock
///      Apple's f16 ALU through portable WGSL ALU. So at small /
///      unaligned shapes we lose nothing by ignoring the IR's f16
///      tag and using f32 — precision improves AND speed wins.
///
/// (The F16 variant of `MatmulCompute` and `matmul_f16_compute.wgsl`
/// remain for future use — e.g. when naga gains a portable subgroup-
/// matrix surface that lowers efficiently without needing the full
/// coop-matrix dance, or when bf16 hardware lands. Today no path
/// dispatches them.)
///
/// Three layers, in increasing authority: this cascade (the compile-time
/// default), then a **measured override** from the shared dispatch table, then
/// the `RLX_WGPU_*` env pins. The override is accepted only for a path this
/// same function judged *eligible* — see [`derive_matmul_compute`]. Almost
/// every condition below is eligibility rather than preference (dtype tags,
/// device features, alignment the kernel assumes, and two known-bad-kernel
/// guards), which is exactly why the table may not reach into them.
fn derive_matmul_compute_default(
    dev: &wgpu::Device,
    graph: &Graph,
    mirror_acts: &HashSet<NodeId>,
    a_id: NodeId,
    b_id: NodeId,
    m: u32,
    k: u32,
    n: u32,
) -> (MatmulCompute, MatmulEligibility) {
    if rlx_ir::env::flag("RLX_WGPU_MATMUL_F32_ONLY") {
        // An explicit pin: F32 is the only admissible path, so it is also the
        // only eligible one — the table must not be able to route around it.
        return (MatmulCompute::F32, MatmulEligibility::only_f32());
    }
    use rlx_ir::DType;
    let a_dt = graph.node(a_id).shape.dtype();
    let b_dt = graph.node(b_id).shape.dtype();
    let any_low =
        matches!(a_dt, DType::F16 | DType::BF16) || matches!(b_dt, DType::F16 | DType::BF16);
    // A genuine BF16 weight (e.g. a bf16-resident LM head fed via
    // `set_param_typed(name, bytes, DType::BF16)`) is already widened to
    // f32 in the f32-uniform arena — the plain F32 kernel reads correct
    // values and is bit-exact. It must NOT be routed to the f16-shadow
    // coop path: (a) the f16 shadow downcast (f32→f16) discards bf16's
    // wider exponent range, and (b) the `matmul_coop16` kernel produced
    // orthogonal garbage on Metal for aligned bf16-tagged weights. Keep
    // bf16 in `any_low` (so it never falls into the `!any_low`
    // CoopF16Vk branch) but exclude it from Coop16 below → it lands on
    // F32 (or opt-in CoopF32, which reads the correct f32 arena weight).
    let any_bf16 = matches!(a_dt, DType::BF16) || matches!(b_dt, DType::BF16);
    // CoopF32 (`simdgroup_float8x8`) needs K and N aligned to 8 and 32
    // (one micro-tile per K-iter, one 32-col workgroup per N-tile).
    // M can be arbitrary — the kernel pads to the next multiple of 32
    // and bounds-checks the output writes so out-of-range rows stay
    // untouched. (The Coop16 / matmul_qkv paths still require m%32==0;
    // their kernels don't have the same bounds check.)
    //
    // Vulkan uses `matmul_coop_f32_portable` (8×8 tiles, coopLoadT) which
    // only requires k%8 and n%8.
    let coop16_aligned = m.is_multiple_of(32) && k.is_multiple_of(8) && n.is_multiple_of(32);
    let coop_f32_metal_aligned = k.is_multiple_of(8) && n.is_multiple_of(32);
    let coop_f32_portable_aligned = k.is_multiple_of(8) && n.is_multiple_of(8);
    let has_coop = dev
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
    let backend = crate::device::wgpu_device().map(|d| d.backend);
    let b_is_param = traces_to_param(graph, b_id);

    // ── Eligibility, computed ONCE ──────────────────────────────────────────
    //
    // Nearly every condition here is a correctness gate rather than a
    // preference — dtype tags, device features, the alignment each kernel
    // assumes, and two known-bad-kernel guards. Computing them once and having
    // both the cascade below and the dispatch-table override read the SAME
    // values is the point: restating a predicate for the override check is how
    // a tuning table starts admitting a kernel that produces garbage.

    // Coop16 has an f16 accumulator (Naga 29 can't compile the mixed
    // f32-acc / f16-operand form). Sums of 3072 BERT-FFN activations
    // overflow f16, so we only enter on F16/BF16 IR tags — AutoMixed
    // users have already opted into the precision tradeoff.
    let coop16_ok = any_low
        && !any_bf16
        && has_coop
        && dev.features().contains(wgpu::Features::SHADER_F16)
        && b_is_param
        && coop16_aligned
        && crate::coop_probe::coop16_path_ok();

    let coop_f16_vk_ok = !any_low
        && coop_f16_vk_eligible(dev, m, k, n)
        && b_is_param
        && !mirror_acts.contains(&a_id)
        && !mirror_acts.contains(&b_id)
        && crate::coop_probe::f16_vk_path_ok(n);

    // CoopF32 (`simdgroup_float8x8` on Apple): the f32 hardware-GEMM
    // path. Used whenever cooperative-matrix is available, B is a
    // Param, and shapes align — gives ~5-10× speedup over the
    // tiled `matmul_wide` path with no precision loss vs the f32
    // baseline (BERT max|Δ| stays at 2.3e-3 vs CPU on Apple).
    //
    // CoopF32: on by default on Metal. Vulkan portable 8×8 is opt-in via
    // RLX_WGPU_FORCE_COOP_F32 (RTX lacks 8×8 f32 coop; output is unreliable).
    let disabled = rlx_ir::env::flag("RLX_WGPU_NO_COOP_F32");
    let forced = rlx_ir::env::flag("RLX_WGPU_FORCE_COOP_F32");
    // This was opt-in because Metal `simdgroup_float8x8` CoopF32 produced
    // ORTHOGONAL GARBAGE (not mere imprecision) on Gemma-4 vision/audio f32
    // param-weight matmuls — scaled[1,64,768] @ input_proj[768,768], all axes
    // aligned, gave cos 0.016 vs CPU. GGUF text models dodged it via the
    // DequantMatMul path.
    //
    // ROOT CAUSE, and why "orthogonal" was the exact right word: the kernel
    // computed `b·a` instead of `a·b`. For two unrelated matrices those are
    // near-orthogonal, hence cos≈0 rather than a merely noisy cos≈1. Every
    // `coopLoad` from row-major memory yields the transpose under this path's
    // column-major fragment convention, so `ã·b̃ = aᵀbᵀ = (b·a)ᵀ`, and the
    // equally-transposed `coopStore` writes that back as `b·a`. Loading each
    // operand into the OTHER fragment role fixes it; see the note in
    // `kernels/matmul_coop_f32.wgsl`. The same bug was in
    // `matmul_qkv_coop_f32.wgsl` and `matmul_coop16.wgsl`.
    //
    // Measured after the fix, M4 Pro, f32 square GEMM against `matmul_wide`:
    //   512³   88 → 403 GF/s   (4.6×)
    //   1024³  96 → 745 GF/s   (7.8×)
    //   2048³ 100 → 990 GF/s   (9.9×)
    // and the Gemma-4 shape above is now BIT-EXACT vs CPU (cos 1.000000,
    // max|Δ| 0.0). `RLX_WGPU_NO_COOP_F32=1` opts back out.
    // A BF16 rhs param keeps the PACKED path (`matmul_bf16w`), which reads 2 B
    // per element instead of 4 and is installed by the caller only when this
    // function answers `F32`. Letting default-on CoopF32 outrank it silently
    // disabled the packed path for every aligned bf16 shape — correct numbers,
    // but twice the weight bandwidth, and
    // `rlx-runtime/tests/wgpu_bf16_weight_matmul.rs` asserts the packed
    // dispatch actually happens. `RLX_WGPU_FORCE_COOP_F32` still overrides.
    let metal_coop = !disabled
        && has_coop
        && coop_f32_metal_aligned
        && b_is_param
        && (forced || (matches!(backend, Some(wgpu::Backend::Metal)) && !(any_bf16 && b_is_param)));
    // Metal, pure f32, any K/N, B a Param OR an activation: unaligned shapes go
    // to `matmul_coop_f32_edge` (zero-padded staging), aligned ones to the
    // kernel above — `kernels::matmul_coop_f32_kernel_for` decides. Without
    // this, attention (`[S,dh]·[dh,S]`, B an activation, dh=25) and any
    // d_model not a multiple of 32 fell to the scalar tiled kernel.
    // `RLX_WGPU_NO_COOP_F32_EDGE=1` restores the param-and-aligned-only gate.
    let metal_coop_any = !disabled
        && has_coop
        && !any_low
        && matches!(backend, Some(wgpu::Backend::Metal))
        && !rlx_ir::env::flag("RLX_WGPU_NO_COOP_F32_EDGE")
        && (coop_f32_metal_aligned || crate::kernels::matmul_coop_f32_edge_kernel(dev).is_some());
    let metal_coop = metal_coop || metal_coop_any;
    let vulkan_coop = !disabled
        && has_coop
        && coop_f32_portable_aligned
        && b_is_param
        && crate::device::coop_discrete_backend()
        && crate::device::coop_f32_8x8_supported();
    let coop_f32_ok = (metal_coop
        || vulkan_coop
        || (forced
            && has_coop
            && b_is_param
            && (coop_f32_metal_aligned || coop_f32_portable_aligned)))
        // Final gate: the kernel must have been shown to compute `a·b` ON THIS
        // DEVICE. `coopLoad`/`coopLoadT` mean different things on Metal and
        // Vulkan (naga's one `row_major` bool becomes Metal's
        // `transpose_matrix` but SPIR-V's `RowMajorKHR`/`ColumnMajorKHR`), so
        // no compile-time choice can be right everywhere. Memoized; see
        // `crate::coop_probe`.
        && crate::coop_probe::f32_path_ok(backend);

    let eligible = MatmulEligibility {
        coop16: coop16_ok,
        coop_f16_vk: coop_f16_vk_ok,
        coop_f32: coop_f32_ok,
        // The plain tiled f32 kernel has no alignment or feature requirement —
        // it is the path everything else falls back to, so it is always legal.
        f32: true,
    };

    // ── The cascade: preference order among the eligible ────────────────────
    let default = if coop16_ok {
        MatmulCompute::Coop16
    } else if coop_f16_vk_ok {
        MatmulCompute::CoopF16Vk
    } else if coop_f32_ok {
        MatmulCompute::CoopF32
    } else {
        MatmulCompute::F32
    };
    (default, eligible)
}

/// Which dense-matmul compute paths are legal for one specific call.
///
/// `Bf16Packed` and `F16` are absent on purpose: neither is chosen by
/// `derive_matmul_compute` — `Bf16Packed` is installed later by the caller when
/// it sees a BF16 `Param` rhs, and no path dispatches `F16` today. A tuning
/// table must not be able to conjure either one here.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MatmulEligibility {
    pub coop16: bool,
    pub coop_f16_vk: bool,
    pub coop_f32: bool,
    pub f32: bool,
}

impl MatmulEligibility {
    /// Under `RLX_WGPU_MATMUL_F32_ONLY` the pin is absolute.
    fn only_f32() -> Self {
        Self {
            coop16: false,
            coop_f16_vk: false,
            coop_f32: false,
            f32: true,
        }
    }

    fn allows(&self, v: MatmulCompute) -> bool {
        match v {
            MatmulCompute::Coop16 => self.coop16,
            MatmulCompute::CoopF16Vk => self.coop_f16_vk,
            MatmulCompute::CoopF32 => self.coop_f32,
            MatmulCompute::F32 => self.f32,
            // Never selectable from the table — see the struct doc.
            MatmulCompute::F16 | MatmulCompute::Bf16Packed => false,
        }
    }
}

/// Pick the dense-matmul compute path, letting a measured override from the
/// shared dispatch table retune the choice **within** what is legal here.
///
/// The table proposes; eligibility disposes. An override naming a path this
/// call cannot run — a stale cache, or one copied from another adapter — is
/// discarded in favour of the cascade's answer rather than honoured.
#[allow(clippy::too_many_arguments)]
fn derive_matmul_compute(
    dev: &wgpu::Device,
    graph: &Graph,
    mirror_acts: &HashSet<NodeId>,
    a_id: NodeId,
    b_id: NodeId,
    m: u32,
    k: u32,
    n: u32,
) -> MatmulCompute {
    let (default, eligible) =
        derive_matmul_compute_default(dev, graph, mirror_acts, a_id, b_id, m, k, n);
    let Some(want) = rlx_gpu_dispatch::dispatch::resolve_matmul(
        crate::tuning::gpu_arch(),
        m as usize,
        k as usize,
        n as usize,
    )
    .as_wgpu_matmul()
    .map(matmul_compute_from_dispatch) else {
        return default;
    };
    if want == default {
        return default;
    }
    if eligible.allows(want) {
        want
    } else {
        if rlx_ir::env::flag("RLX_VERBOSE") {
            eprintln!(
                "rlx-wgpu: tuning cache picks {want:?} for m={m} k={k} n={n} \
                 but it is not eligible there — using {default:?}"
            );
        }
        default
    }
}

/// Bridge to the shared table's backend-agnostic variant enum. A test pins the
/// mapping in both directions so a new variant cannot silently become another.
///
/// Only the `from_` direction is on the hot path today (the table proposes, this
/// crate consumes). `to_` exists so the mapping is stated as a bijection and can
/// be checked as one — and it is what a tuner writing measured winners back into
/// the table will call.
#[allow(dead_code)]
pub(crate) fn matmul_compute_to_dispatch(
    v: MatmulCompute,
) -> rlx_gpu_dispatch::dispatch::WgpuMatmul {
    use rlx_gpu_dispatch::dispatch::WgpuMatmul as D;
    match v {
        MatmulCompute::F32 => D::F32,
        MatmulCompute::F16 => D::F16,
        MatmulCompute::Coop16 => D::Coop16,
        MatmulCompute::CoopF32 => D::CoopF32,
        MatmulCompute::CoopF16Vk => D::CoopF16Vk,
        MatmulCompute::Bf16Packed => D::Bf16Packed,
    }
}

pub(crate) fn matmul_compute_from_dispatch(
    v: rlx_gpu_dispatch::dispatch::WgpuMatmul,
) -> MatmulCompute {
    use rlx_gpu_dispatch::dispatch::WgpuMatmul as D;
    match v {
        D::F32 => MatmulCompute::F32,
        D::F16 => MatmulCompute::F16,
        D::Coop16 => MatmulCompute::Coop16,
        D::CoopF32 => MatmulCompute::CoopF32,
        D::CoopF16Vk => MatmulCompute::CoopF16Vk,
        D::Bf16Packed => MatmulCompute::Bf16Packed,
    }
}

/// Detects the BERT-style fused-QKV-then-narrow-then-attention
/// pattern. When all three of an attention's Q/K/V inputs are
/// `Op::Narrow` of a single source tensor on the last axis with
/// sequential offsets `(0, H·D, 2·H·D)` and equal lengths `H·D`,
/// returns `Some((qkv_source_node, h_d))` — naming the source
/// tensor and per-slice width.
///
/// EMPIRICAL FINDING: the obvious "skip the narrow + read attention
/// directly from QKV with stride 3·H·D" optimization REGRESSED end-
/// to-end perf 7-15× on Apple M4 Pro. The narrow's apparent overhead
/// (~3 dispatches per attention block, ~150µs at small batch) is
/// dwarfed by the cost of strided attention reads — stepping by
/// 3·H·D = 4.6 KB between sequence positions defeats the hardware
/// prefetcher (prefetch distance maxes around 1-2 KB on M-series).
/// Cosine stayed 0.9999+ (output is correct, just slow).
///
/// Kept as a helper for future smarter fusions — e.g. a coop kernel
/// that reads Q/K/V cooperatively from QKV in a single pass over
/// the sequence dim, avoiding the random-access stride pattern.
#[allow(dead_code)]
fn detect_qkv_narrow_pattern(
    graph: &Graph,
    q_id: NodeId,
    k_id: NodeId,
    v_id: NodeId,
) -> Option<(NodeId, u32)> {
    let unwrap_narrow = |id: NodeId| -> Option<(NodeId, usize, usize, usize)> {
        let node = graph.node(id);
        match &node.op {
            Op::Narrow { axis, start, len } => Some((node.inputs[0], *axis, *start, *len)),
            _ => None,
        }
    };
    let (q_src, q_axis, q_start, q_len) = unwrap_narrow(q_id)?;
    let (k_src, k_axis, k_start, k_len) = unwrap_narrow(k_id)?;
    let (v_src, v_axis, v_start, v_len) = unwrap_narrow(v_id)?;
    // Same source tensor.
    if q_src != k_src || k_src != v_src {
        return None;
    }
    // Equal slice widths (= H · D).
    if q_len != k_len || k_len != v_len {
        return None;
    }
    // Sequential offsets 0, H·D, 2·H·D.
    if q_start != 0 || k_start != q_len || v_start != q_len * 2 {
        return None;
    }
    // All on the LAST axis of the source.
    let src_rank = graph.node(q_src).shape.dims().len();
    if q_axis + 1 != src_rank || k_axis + 1 != src_rank || v_axis + 1 != src_rank {
        return None;
    }
    Some((q_src, q_len as u32))
}

/// Detects the (FusedMatMulBiasAct → Narrow×3) split-QKV pattern that
/// shows up at the start of every BERT-style attention block. Returns
/// a map `parent_fmb_id → (q_narrow_id, k_narrow_id, v_narrow_id)`
/// for every site where the pattern can be replaced by one
/// `Step::MatmulQkv` dispatch.
///
/// Pattern requirements:
///   - Parent is `Op::FusedMatMulBiasAct { activation: None }` with
///     output shape `[..., 3·head_width]`.
///   - The parent's *only* consumers are exactly 3 `Op::Narrow` nodes,
///     all on the last axis, with offsets `(0, head_width, 2·head_width)`
///     and equal `len = head_width`.
///
/// The win is purely structural: same FMA work, but the 3 narrow
/// dispatches (and their full-tensor read+write of the QKV intermediate)
/// disappear. Different from the reverted "skip narrow + read attention
/// strided" approach because reads from each Q/K/V buffer remain
/// sequential — the prefetcher stays happy.
/// Detects (`Op::Binary(Add) → Op::LayerNorm | Op::RmsNorm`) where the Add has
/// more than one consumer in the graph — the case `FuseResidualLN` /
/// `FuseResidualRmsNorm` decline because their single-consumer guard would
/// force materializing the sum.
///
/// That guard makes the fusion miss EVERY transformer layer, because the
/// residual sum feeds both the norm and the next residual
/// (`h += attn; n = norm(h); h += ffn(n)`). On an 8-block probe wgpu emitted 8
/// standalone Binary + 8 standalone norms where this collapses them to 8.
///
/// Returns:
///   - `ln_to_tee`: `ln_id → (h, delta, gamma, beta, sum_id)` so the
///     wgpu LayerNorm lowering can emit `Step::FusedResidualLnTee`
///     using the existing arena slot for the sum (= the Add's slot).
///   - `skip_adds`: the set of Add `NodeId`s whose normal Step emission
///     should be suppressed; their output value is written by the tee
///     step instead.
fn detect_residual_ln_tee_pattern(
    graph: &Graph,
) -> (
    HashMap<NodeId, (NodeId, NodeId, NodeId, NodeId, NodeId)>,
    HashSet<NodeId>,
) {
    use rlx_ir::op::BinaryOp;
    // Consumer counts (output references count once each).
    let mut consumers: HashMap<NodeId, usize> = HashMap::new();
    // …and the consuming nodes themselves, so we can check *when* they run.
    let mut consumer_nodes: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            *consumers.entry(input).or_insert(0) += 1;
            consumer_nodes.entry(input).or_default().push(node.id);
        }
    }
    for &out in &graph.outputs {
        *consumers.entry(out).or_insert(0) += 1;
    }
    // Emission order: steps are pushed while walking `graph.nodes()`.
    let order: HashMap<NodeId, usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();

    let mut ln_to_tee = HashMap::new();
    let mut skip_adds = HashSet::new();
    for node in graph.nodes() {
        // BOTH norms. They share this shape — the residual sum feeds the norm
        // and the next residual — and share the wgpu lowering arm; only the
        // final scaling differs, which the kernel selects on `is_rms`. RmsNorm
        // is the one that matters for Llama-class models, and it was excluded
        // here purely because the pattern was written for a LayerNorm vision
        // transformer.
        if !matches!(&node.op, Op::LayerNorm { .. } | Op::RmsNorm { .. }) {
            continue;
        }
        if node.inputs.len() < 3 {
            continue;
        } // need [in, gamma, beta]
        let in_id = node.inputs[0];
        let in_node = graph.node(in_id);
        if !matches!(in_node.op, Op::Binary(BinaryOp::Add)) {
            continue;
        }
        // Only fire when Add has >= 2 consumers (otherwise `FuseResidualLN`
        // already collapses it into Op::FusedResidualLN upstream).
        if consumers.get(&in_id).copied().unwrap_or(0) < 2 {
            continue;
        }
        // Add must be plain — both operands shape-equal to LN's input
        // and to each other.
        if in_node.inputs.len() != 2 {
            continue;
        }
        let h_id = in_node.inputs[0];
        let delta_id = in_node.inputs[1];
        if graph.node(h_id).shape.dims() != node.shape.dims() {
            continue;
        }
        if graph.node(delta_id).shape.dims() != node.shape.dims() {
            continue;
        }
        // The tee writes the sum as a side effect of the *norm's* step, and the
        // Add's own step is suppressed. That is only sound if every other reader
        // of the Add runs after the norm — otherwise it reads a slot nothing has
        // written yet. `rlx-vieeg` is exactly that shape: the residual also
        // feeds a mean-pool head five steps earlier, so on wgpu the head read
        // zeros and every hierarchy level came out wrong, but only when the
        // graph had two or more distinct outputs (with one, the head is dead
        // code and the early reader disappears). Graph outputs are read after
        // the whole schedule, so they do not constrain this.
        let ln_pos = order.get(&node.id).copied().unwrap_or(usize::MAX);
        let early_reader = consumer_nodes.get(&in_id).is_some_and(|cs| {
            cs.iter()
                .any(|c| *c != node.id && order.get(c).copied().unwrap_or(usize::MAX) < ln_pos)
        });
        if early_reader {
            continue;
        }
        let gamma_id = node.inputs[1];
        let beta_id = node.inputs[2];
        ln_to_tee.insert(node.id, (h_id, delta_id, gamma_id, beta_id, in_id));
        skip_adds.insert(in_id);
    }
    (ln_to_tee, skip_adds)
}

fn detect_split_qkv_pattern(graph: &Graph) -> HashMap<NodeId, (NodeId, NodeId, NodeId)> {
    // consumers[parent] = list of node ids that read parent
    let mut consumers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for node in graph.nodes() {
        for &input in &node.inputs {
            consumers.entry(input).or_default().push(node.id);
        }
    }
    // Output nodes also count as consumers — would prevent QKV elision
    // if the matmul output is ever read externally.
    for &out_id in &graph.outputs {
        consumers.entry(out_id).or_default().push(NodeId(u32::MAX));
    }

    let mut result = HashMap::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::FusedMatMulBiasAct { activation: None }) {
            continue;
        }
        let cs = match consumers.get(&node.id) {
            Some(c) if c.len() == 3 => c,
            _ => continue,
        };
        let dims = node.shape.dims();
        if dims.is_empty() {
            continue;
        }
        let last_axis = dims.len() - 1;
        let n = dims[last_axis].unwrap_static();
        if n % 3 != 0 {
            continue;
        }
        let head_width = n / 3;

        // Each consumer must be a Narrow on the last axis, len = head_width.
        let mut narrows: Vec<(usize, NodeId)> = Vec::with_capacity(3);
        let mut all_match = true;
        for &c in cs {
            let cn = graph.node(c);
            match cn.op {
                Op::Narrow { axis, start, len }
                    if axis == last_axis && len == head_width && cn.inputs[0] == node.id =>
                {
                    narrows.push((start, c));
                }
                _ => {
                    all_match = false;
                    break;
                }
            }
        }
        if !all_match {
            continue;
        }
        narrows.sort_by_key(|&(start, _)| start);
        if narrows[0].0 != 0 || narrows[1].0 != head_width || narrows[2].0 != 2 * head_width {
            continue;
        }
        result.insert(node.id, (narrows[0].1, narrows[1].1, narrows[2].1));
    }
    result
}

/// Walk through Cast/Reshape nodes (which alias the underlying arena
/// slot, per `plan_f32_uniform`) to find whether `id` ultimately
/// refers to an `Op::Param`. AutoMixedPrecision wraps params in
/// Cast(F32→F16) nodes, so a literal `matches!(node.op, Op::Param)`
/// check on the matmul's `b_id` would miss the Cast(Param) case.
fn node_is_arena_param(param_offsets: &HashMap<String, NodeId>, id: NodeId) -> bool {
    param_offsets.values().any(|&nid| nid == id)
}

fn traces_to_param(graph: &Graph, mut id: NodeId) -> bool {
    loop {
        let node = graph.node(id);
        match &node.op {
            Op::Param { .. } => return true,
            Op::Cast { .. } | Op::Reshape { .. } | Op::Transpose { .. } => {
                if node.inputs.is_empty() {
                    return false;
                }
                id = node.inputs[0];
            }
            _ => return false,
        }
    }
}

/// Re-export of the planner's predicate. `lower.rs` calls it unqualified; the
/// definition lives in `rlx_compile::memory` so it cannot drift from the one
/// that decides which packs get pinned.
pub(crate) use rlx_compile::memory::is_static_weight_tensor;

fn tensor_is_graph_param(
    graph: &Graph,
    param_offsets: &HashMap<String, NodeId>,
    id: NodeId,
) -> bool {
    node_is_arena_param(param_offsets, id) || traces_to_param(graph, id)
}

fn traces_to_input(graph: &Graph, mut id: NodeId) -> bool {
    loop {
        let node = graph.node(id);
        match &node.op {
            Op::Input { .. } => return true,
            Op::Cast { .. } | Op::Reshape { .. } => {
                if node.inputs.is_empty() {
                    return false;
                }
                id = node.inputs[0];
            }
            _ => return false,
        }
    }
}

/// Mirror A/B into the f16 shadow buffer before CoopF16Vk when the operand
/// is not already mirrored (Inputs/Params are written via `write_f32`).
fn schedule_uses_coop_f16_vk(schedule: &[Step]) -> bool {
    schedule.iter().any(|s| {
        matches!(
            s,
            Step::Matmul {
                compute_precision: MatmulCompute::CoopF16Vk,
                ..
            } | Step::MatmulQkv {
                kind: MatmulQkvKind::CoopF16Vk,
                ..
            }
        )
    })
}

fn register_coop_f16_vk_b_param(
    map: &mut HashMap<u32, String>,
    param_offsets: &HashMap<String, NodeId>,
    b_id: NodeId,
    b_off_f32: u32,
    compute: MatmulCompute,
) {
    if compute != MatmulCompute::CoopF16Vk {
        return;
    }
    for (name, &id) in param_offsets {
        if id == b_id {
            map.insert(b_off_f32, name.clone());
            return;
        }
    }
}

fn tensor_host_name(
    input_offsets: &HashMap<String, NodeId>,
    param_offsets: &HashMap<String, NodeId>,
    id: NodeId,
) -> String {
    for (name, &nid) in input_offsets {
        if nid == id {
            return name.clone();
        }
    }
    for (name, &nid) in param_offsets {
        if nid == id {
            return name.clone();
        }
    }
    panic!("rlx-wgpu: CoopF16Vk host activation source {id} is not an input or param");
}

fn host_tensor_f32<'a>(
    name: &str,
    inputs: &'a [(&str, &[f32])],
    stashed_params: &'a HashMap<String, Vec<f32>>,
) -> Option<&'a [f32]> {
    inputs
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, d)| *d)
        .or_else(|| stashed_params.get(name).map(|v| v.as_slice()))
}

fn apply_activation_host(act: Activation, data: &[f32]) -> Vec<f32> {
    data.iter()
        .map(|&x| match act {
            Activation::Relu => x.max(0.0),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Tanh => x.tanh(),
            Activation::Exp => x.exp(),
            Activation::Log => x.ln(),
            Activation::Sqrt => x.sqrt(),
            Activation::Rsqrt => 1.0 / x.sqrt(),
            Activation::Neg => -x,
            Activation::Abs => x.abs(),
            Activation::Gelu | Activation::GeluApprox => {
                let c = 0.797_884_6_f32;
                let x3 = x * x * x;
                let inner = (c * (x + 0.044_715 * x3)).clamp(-15.0, 15.0);
                0.5 * x * (1.0 + inner.tanh())
            }
            Activation::Silu => {
                let nx = (-x).clamp(-88.0, 88.0);
                x / (1.0 + nx.exp())
            }
            Activation::Round => x.round(),
            Activation::Sin => x.sin(),
            Activation::Cos => x.cos(),
            Activation::Tan => x.tan(),
            Activation::Atan => x.atan(),
            Activation::Recip => 1.0 / x,
            Activation::Floor => x.floor(),
            Activation::Ceil => x.ceil(),
            Activation::Trunc => x.trunc(),
            Activation::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Activation::Softplus => x.max(0.0) + (-(x.abs())).exp().ln_1p(),
            Activation::Elu => {
                if x > 0.0 {
                    x
                } else {
                    x.exp() - 1.0
                }
            }
            Activation::Erf => {
                let s = x.signum();
                let ax = x.abs();
                let t = 1.0 / (1.0 + 0.327_591_1 * ax);
                s * (1.0
                    - (((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_74)
                        * t
                        + 0.254_829_6)
                        * t)
                        * (-ax * ax).exp())
            }
            Activation::HardSwish => x * (x + 3.0).clamp(0.0, 6.0) / 6.0,
            Activation::HardSigmoid => (x / 6.0 + 0.5).clamp(0.0, 1.0),
            Activation::Mish => x * (x.max(0.0) + (-(x.abs())).exp().ln_1p()).tanh(),
            Activation::Softsign => x / (1.0 + x.abs()),
            Activation::LogSigmoid => x.min(0.0) - (-(x.abs())).exp().ln_1p(),
        })
        .collect()
}

/// Activation node ids consumed as CoopF16Vk matmul A/B operands.
fn collect_coop_f16_vk_mirror_activations(graph: &Graph, dev: &wgpu::Device) -> HashSet<NodeId> {
    let mut acts = HashSet::new();
    for node in graph.nodes() {
        if !matches!(node.op, Op::MatMul) {
            continue;
        }
        let a_id = node.inputs[0];
        let b_id = node.inputs[1];
        let a_shape = graph.node(a_id).shape.dims();
        let b_shape = graph.node(b_id).shape.dims();
        if a_shape.len() != 2 || b_shape.len() != 2 {
            continue;
        }
        let m = a_shape[0].unwrap_static() as u32;
        let k = a_shape[1].unwrap_static() as u32;
        let n = b_shape[1].unwrap_static() as u32;
        if !coop_f16_vk_eligible(dev, m, k, n) || !traces_to_param(graph, b_id) {
            continue;
        }
        if matches!(graph.node(a_id).op, Op::Activation(_)) {
            acts.insert(a_id);
        }
        if matches!(graph.node(b_id).op, Op::Activation(_)) {
            acts.insert(b_id);
        }
    }
    acts
}

/// When A/B are computed (not Input/Param), mirror f32 arena into f16 shadow
/// via `cast_f32_to_f16` before CoopF16Vk matmul (non-activation intermediates).
fn maybe_push_coop_f16_vk_casts(
    graph: &Graph,
    a_id: NodeId,
    b_id: NodeId,
    mirror_acts: &HashSet<NodeId>,
    device: &wgpu::Device,
    arena: &Arena,
    schedule: &mut Vec<Step>,
    uniforms: &mut Vec<wgpu::Buffer>,
    bind_groups: &mut Vec<wgpu::BindGroup>,
    mm_cast: &Option<&'static Kernel>,
    compute_precision: MatmulCompute,
    m: u32,
    k: u32,
    batch: u32,
    n: u32,
) {
    if compute_precision != MatmulCompute::CoopF16Vk {
        return;
    }
    let batch_n = batch.max(1);
    if !traces_to_input(graph, a_id)
        && !traces_to_param(graph, a_id)
        && !mirror_acts.contains(&a_id)
    {
        let a_elems = m.saturating_mul(k).saturating_mul(batch_n);
        let (base, size) = arena_window_for_nodes(device, arena, &[a_id]);
        push_cast_f32_to_f16_step(
            device,
            arena,
            base,
            size,
            schedule,
            uniforms,
            bind_groups,
            mm_cast,
            (arena.offset(a_id) / 4) as u32,
            a_elems,
        );
    }
    if !traces_to_input(graph, b_id)
        && !traces_to_param(graph, b_id)
        && !mirror_acts.contains(&b_id)
    {
        let b_elems = k.saturating_mul(n).saturating_mul(batch_n);
        let (base, size) = arena_window_for_nodes(device, arena, &[b_id]);
        push_cast_f32_to_f16_step(
            device,
            arena,
            base,
            size,
            schedule,
            uniforms,
            bind_groups,
            mm_cast,
            (arena.offset(b_id) / 4) as u32,
            b_elems,
        );
    }
}

fn build_matmul_qkv_coop_f16_vk_bind_group(
    device: &wgpu::Device,
    mqk: &Kernel,
    arena: &Arena,
    arena_base: u64,
    arena_size: u64,
    params: &wgpu::Buffer,
    k: u32,
    n: u32,
    b_off: u32,
    a_f16: (u64, u64),
) -> (wgpu::BindGroup, u32, u32) {
    let f16_buf = arena
        .f16_buffer
        .as_ref()
        .expect("CoopF16Vk QKV requires SHADER_F16 f16 shadow arena");
    // A and B both come from the f16 shadow: one window covering both.
    let (base, size, base_elem) = coop_f16_vk_window(
        device,
        f16_buf.size(),
        &[a_f16, (b_off as u64, k as u64 * n as u64)],
    );
    let f16_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: f16_buf,
        offset: base,
        size: NonZeroU64::new(size),
    });
    let rebased_b = b_off - base_elem;
    let rebased_a = a_f16.0 as u32 - base_elem;
    (
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rlx-wgpu matmul_qkv_coop_f16_vk bg"),
            layout: &mqk.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: f16_res,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: {
                        let (b, l) = arena_bind_buf(arena, arena_base);
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: b,
                            offset: l,
                            size: NonZeroU64::new(arena_size),
                        })
                    },
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        }),
        rebased_b,
        rebased_a,
    )
}
/// Append a CastF32ToF16 pre-pass: mirrors `arena[off..off+len]` (f32) into
/// `arena_f16[off..off+len]` (f16) so coop matmul kernels can read operands
/// as f16. Used before CoopF16Vk when A/B are computed activations.
fn push_cast_f32_to_f16_step(
    device: &wgpu::Device,
    arena: &Arena,
    arena_base: u64,
    arena_size: u64,
    schedule: &mut Vec<Step>,
    uniforms: &mut Vec<wgpu::Buffer>,
    bind_groups: &mut Vec<wgpu::BindGroup>,
    mm_cast: &Option<&'static Kernel>,
    src_off: u32,
    len: u32,
) {
    let kernel = match mm_cast {
        Some(k) => *k,
        None => return, // device lacks SHADER_F16; fall through, dispatch will skip
    };
    let f16_buf = match &arena.f16_buffer {
        Some(b) => b,
        None => return,
    };
    // `src_off` is the global f32 word index; the f16 shadow mirrors it at the
    // same element index, but its window is aligned on its own, so the write
    // offset is rebased separately.
    let (f16_base, f16_size, f16_base_elem) =
        coop_f16_vk_window(device, f16_buf.size(), &[(src_off as u64, len as u64)]);
    let p = CastF32ToF16Params {
        src_off: src_off - (arena_base / 4) as u32,
        len,
        dst_off: src_off - f16_base_elem,
        _p1: 0,
    };
    let u = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rlx-wgpu cast_f32_to_f16 uniform"),
        size: std::mem::size_of::<CastF32ToF16Params>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Write params at compile (kernel doesn't depend on active extent).
    let dev = wgpu_device().expect("rlx-wgpu: device gone");
    dev.queue.write_buffer(&u, 0, bytemuck::bytes_of(&p));
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rlx-wgpu cast_f32_to_f16 bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: f16_buf,
                    offset: f16_base,
                    size: NonZeroU64::new(f16_size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: arena_bind_buf(arena, arena_base).0,
                    offset: arena_bind_buf(arena, arena_base).1,
                    size: NonZeroU64::new(arena_size),
                }),
            },
        ],
    });
    schedule.push(Step::CastF32ToF16 { params: p });
    uniforms.push(u);
    bind_groups.push(bg);
}

/// Per-Matmul-step bind group builder. Returns `(bind_group, rebased_b_off)`;
/// `rebased_b_off` adjusts `MatmulParams.b_off` when the f16 weight buffer is
/// window-bound.
fn build_matmul_bind_group(
    device: &wgpu::Device,
    mm_k: &Kernel,
    _mm_w: &Kernel,
    mm_f16w: &Option<&'static Kernel>,
    mm_bf16w: &'static Kernel,
    mm_f16c: &Option<&'static Kernel>,
    mm_coop: &Option<&'static Kernel>,
    _mm_coop_f32: &Option<&'static Kernel>,
    arena: &Arena,
    arena_base: u64,
    arena_size: u64,
    params: &wgpu::Buffer,
    b_is_param: bool,
    compute_precision: MatmulCompute,
    k: u32,
    n: u32,
    batch: u32,
    b_off: u32,
    b_batch_stride: u32,
    a_f16: (u64, u64),
    a_off_f16: &mut u32,
) -> (wgpu::BindGroup, u32) {
    // PACKED-BF16 weight: 3-binding layout (arena rw for A/C, params, packed
    // bf16 weight buffer bound WHOLE at offset 0 so `b_off` stays the global
    // bf16-element index). No f16 shadow / rebase.
    if b_is_param
        && compute_precision == MatmulCompute::Bf16Packed
        && let Some(bf16_buf) = &arena.bf16_weight_buffer
    {
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rlx-wgpu matmul_bf16w bg"),
                layout: &mm_bf16w.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: bf16_buf.as_entire_binding(),
                    },
                ],
            }),
            b_off,
        );
    }
    let f16_bind = |b_off: u32| -> (wgpu::BindingResource<'_>, u32) {
        let f16_buf = arena
            .f16_buffer
            .as_ref()
            .expect("f16 weight bind without f16_buffer");
        let (base, size, rebased) =
            f16_weight_bind_range(device, f16_buf.size(), b_off, k, n, batch, b_batch_stride);
        (
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: f16_buf,
                offset: base,
                size: NonZeroU64::new(size),
            }),
            rebased,
        )
    };
    if compute_precision == MatmulCompute::CoopF16Vk
        && let (Some(coop_vk), Some(f16_buf)) =
            (matmul_coop_f16_vulkan_kernel(device), &arena.f16_buffer)
    {
        // A and B both come from the f16 shadow: one window covering both.
        let b_span = (batch.max(1) as u64 - 1) * b_batch_stride as u64 + k as u64 * n as u64;
        let (f16_base, f16_size, base_elem) =
            coop_f16_vk_window(device, f16_buf.size(), &[a_f16, (b_off as u64, b_span)]);
        *a_off_f16 = a_f16.0 as u32 - base_elem;
        let rebased_b = b_off - base_elem;
        let f16_res = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: f16_buf,
            offset: f16_base,
            size: NonZeroU64::new(f16_size),
        });
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rlx-wgpu matmul_coop_f16_vulkan bg"),
                layout: &coop_vk.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: f16_res,
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ],
            }),
            rebased_b,
        );
    }
    // CoopF32 reads A and B from the f32 arena, so B need not be a Param. The
    // kernel (aligned vs edge) must match the one `run` dispatches.
    if compute_precision == MatmulCompute::CoopF32
        && let Some(coop_f32) = crate::kernels::matmul_coop_f32_kernel_for(device, k, n)
    {
        // 2-binding layout — both A and B come from the f32 arena
        // (no f16 shadow buffer needed for the pure-f32 path).
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rlx-wgpu matmul_coop_f32 bg"),
                layout: &coop_f32.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                ],
            }),
            b_off,
        );
    }
    if b_is_param
        && compute_precision == MatmulCompute::Coop16
        && let (Some(_f16_buf), Some(coop)) = (&arena.f16_buffer, mm_coop)
    {
        let (f16_res, rebased_b) = f16_bind(b_off);
        // 3-binding layout — A is staged from arena (f32) through
        // workgroup-shared memory inside the kernel, no separate
        // f16 binding for A.
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rlx-wgpu matmul_coop16 bg"),
                layout: &coop.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    }, // weights
                ],
            }),
            rebased_b,
        );
    }
    if b_is_param
        && compute_precision == MatmulCompute::F16
        && let (Some(_f16_buf), Some(f16c)) = (&arena.f16_buffer, mm_f16c)
    {
        let (f16_res, rebased_b) = f16_bind(b_off);
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rlx-wgpu matmul_f16_compute bg"),
                layout: &f16c.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    },
                ],
            }),
            rebased_b,
        );
    }
    let f16w_opt_in = rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS");
    if b_is_param
        && f16w_opt_in
        && let (Some(_f16_buf), Some(f16w)) = (&arena.f16_buffer, mm_f16w)
    {
        let (f16_res, rebased_b) = f16_bind(b_off);
        return (
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rlx-wgpu matmul_f16w bg"),
                layout: &f16w.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: arena_bind_buf(arena, arena_base).0,
                            offset: arena_bind_buf(arena, arena_base).1,
                            size: NonZeroU64::new(arena_size),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: f16_res,
                    },
                ],
            }),
            rebased_b,
        );
    }
    (
        bind_arena_window(device, mm_k, arena, arena_base, arena_size, params),
        b_off,
    )
}
