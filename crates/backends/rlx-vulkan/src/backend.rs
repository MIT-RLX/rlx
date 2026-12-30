// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `VulkanExecutable` — compile an IR graph into a flat schedule of compute
//! dispatches over a single f32 arena buffer, then execute it.
//!
//! Design (mirrors rlx-cuda / rlx-wgpu): every tensor is an f32 slot in one
//! arena `VkBuffer`; each schedule `Step` is one compute pipeline + push
//! constants + a workgroup count. A single descriptor set binds the whole
//! arena; per-op offsets/dims ride in push constants. Between dispatches we
//! insert a global shader-memory barrier (every kernel reads/writes the shared
//! arena), submit once per `run`, and read outputs back from the host-visible
//! mapping.
//!
//! Op coverage is the transformer-inference hot path plus vision / QAT /
//! spectral / SPD host fallbacks claimed to CUDA parity (153 OpKinds).
//! Native SPIR-V covers elementwise, matmul (+ fused bias/act compose),
//! norms (+ bwd), fused residual norms / SwiGLU, C64 Wirtinger, RoPE,
//! attention, conv2d/3d (+ transpose2d/3d, fused conv-bias-act), gather/
//! cumsum, FFT butterfly, simple Gru/Rnn/Lstm/Mamba2, and shape ops via
//! strided-copy. Region / GatedDeltaNet forms decompose before schedule.
//! Composed ops (LoraMatMul, FTL, DotGeneral, If/While) expand via
//! `crate::unfuse`. Host-fallback covers oversized RNN, FFT, splat, solves,
//! and QAT LSQ EMA.

use crate::buffer::{Arena, is_weight_elem, raw_elem_off, shard_stage_reserve};
use crate::device::vulkan_device;
use crate::host_stage::VulkanArena;
use crate::kernels::kernels;
use ash::vk;
use rlx_compile::memory::MemoryPlan;
use rlx_gpu_dispatch::indexing::{KernelKind as IndexKind, Reduction as IndexReduction};
use rlx_ir::op::{
    Activation, AttentionBwdWrt, BinaryOp, CmpOp, MaskKind, ReduceOp, RopeStyle, SteKind,
};
use rlx_ir::{DType, Graph, NodeId, Op, RngOptions};
use std::collections::{HashMap, HashSet};

/// OpKinds this backend lowers natively. Everything else is either decomposed
/// into this set by the rewrite pass or rejected at legalize time.
pub const SUPPORTED_OPS: &[rlx_ir::OpKind] = {
    use rlx_ir::OpKind::*;
    &[
        Input,
        Param,
        Constant,
        Cast,
        StopGradient,
        Reshape, // structural / alias
        Binary,
        Compare,
        Where,
        Fma,
        // Claimed; `DecomposeFusionRegions` + `UnfuseElementwiseRegions`
        // expand to ResizeNearest2x / Binary / Activation before schedule.
        ElementwiseRegion,
        TransformRegion,
        BatchElementwiseRegion,
        Activation, // elementwise
        MatMul,
        // Claimed; `unfuse` expands DotGeneral → MatMul (+ reshape/transpose).
        DotGeneral,
        // Native: schedule composes MatMul + Binary(Add bias) + Activation.
        FusedMatMulBiasAct,
        Reduce,
        Softmax,
        SoftmaxCrossEntropy,
        SoftmaxCrossEntropyWithLogits,
        SoftmaxCrossEntropyBackward, // contraction / reduction / loss
        LayerNorm,
        RmsNorm,
        LayerNorm2d,
        GroupNorm,
        GroupNormBackwardInput,
        GroupNormBackwardGamma,
        GroupNormBackwardBeta, // normalization
        FusedResidualLN,
        FusedResidualRmsNorm,
        FusedSwiGLU, // fused residual+norm / MLP
        ComplexNormSq,
        ComplexNormSqBackward,
        Conjugate, // C64 Wirtinger
        Rope,
        Attention, // transformer
        // Claimed so the block is a first-class op; `compile_rng` runs
        // `unfuse_attention_block` to lower it to the chain above (matmul
        // → narrow → rope → attention → matmul) before legalization.
        FusedAttentionBlock,
        // DiT modulation — claimed for fusion; `unfuse_dit_modulation`
        // expands forward Ada/Gated to primitives before SPIR-V.
        AdaLayerNorm,
        GatedResidual,
        // Packed DiT reverse — native SPIR-V (`ada_layer_norm_backward` /
        // `gated_residual_backward` shaders).
        AdaLayerNormBackward,
        GatedResidualBackward,
        // QAT: Fixed/PerBatch native SPIR-V; EMA / LSQ / STE HostOp.
        FakeQuantize,
        RoundToFormat,
        DoubleSingle,
        FakeQuantizeLSQ,
        FakeQuantizeLSQBackwardX,
        FakeQuantizeLSQBackwardScale,
        FakeQuantizeBackward,
        // INT8 Quantize/Dequantize + QMatMul/QConv2d — native SPIR-V with
        // packed i8 byte slots (CAS stores into the uint arena view).
        Quantize,
        Dequantize,
        // Inference BN + closed-form bwd trio (native SPIR-V).
        BatchNormInference,
        BatchNormInferenceBackwardInput,
        BatchNormInferenceBackwardGamma,
        BatchNormInferenceBackwardBeta,
        // 3-D conv / transposed — native SPIR-V.
        Conv3d,
        ConvTranspose3d,
        // SAM2 axial 2-D RoPE — native SPIR-V.
        AxialRope2d,
        // Norm reverse — native SPIR-V (GroupNorm bwd already native).
        LayerNormBackwardInput,
        LayerNormBackwardGamma,
        RmsNormBackwardInput,
        RmsNormBackwardGamma,
        RmsNormBackwardBeta,
        // Activation reverse — native SPIR-V (`activation_backward`).
        ReluBackward,
        ActivationBackward,
        // Fused conv+bias+act — native (conv2d + epilogue).
        FusedConvBiasAct,
        // Training reverse / vision — native SPIR-V (Cumsum/Gather bwd included).
        AttentionBackward,
        RopeBackward,
        CumsumBackward,
        GatherBackward,
        Conv2dBackwardInput,
        Conv2dBackwardWeight,
        MaxPool2dBackward,
        Conv3dBackwardInput,
        Conv3dBackwardWeight,
        MaxPool3dBackward,
        Transpose,
        Narrow,
        Concat,
        KvAppend,
        Expand,
        Gather,
        Cumsum,
        CumProd,
        CumMax,
        Reverse, // shape / indexing
        ArgMax,
        ArgMin,
        Pool,
        ResizeNearest2x,
        Interpolate3d,
        Conv,                // reductions / vision
        GroupedMatMul,       // MoE
        ScaledGroupedMatMul, // native MXFP4 grouped MoE decode-GEMM
        SelectiveScan,       // SSM / Mamba
        Im2Col,
        ScatterAdd,
        ScatterNd,
        ScatterElements,
        GatherNd,
        GatherElements,
        TopK, // vision / indexing / generation
        // Gru / Rnn / Lstm / Mamba2: native SPIR-V when simple + size caps;
        // oversized / multi-layer / bidir / carry still host via schedule arms.
        Lstm,
        Gru,
        Rnn,
        Mamba2,
        // Claimed; `expand_gated_delta_net` → MatMul/Mul/Add primitives.
        GatedDeltaNet,
        // General Op::Scan (arbitrary-body recurrence, e.g. IIR biquad) — the
        // host fallback builds a one-op CPU graph and runs rlx-cpu's native
        // Scan against the mapped arena.
        Scan,
        ScanBackward,
        ScanBackwardXs,
        // Native SPIR-V (`conv_transpose2d`).
        ConvTranspose2d,
        Fft,
        FftButterflyStage, // native SPIR-V
        LogMel,            // packed HostOpDesc (no WGSL/SPIR-V LogMel; same as wgpu)
        LogMelBackward,    // packed HostOpDesc
        WelchPeaks,        // native when `welch_peaks_gpu_native_eligible`; else HostOp
        DequantMatMul,
        DequantGroupedMatMul,
        DequantGroupedMatMulMlx, // MLX-affine MoE (host-delegate)
        DequantMoEWeights,       // GGUF quant
        // Native low-precision scaled GEMM (FP8/FP6/FP4 + parameterized `fNeXmY`
        // minifloats). No FP8/FP4 matrix HW on the current SPIR-V path, so these
        // decode-and-accumulate on the CPU reference against the mapped arena.
        ScaledMatMul,
        ScaledQuantScale,
        ScaledQuantize,
        ScaledDequantize,
        RngNormal,
        RngUniform,
        Sample, // RNG / generation
        // Unfuse expands LoraMatMul / FusedTransformerLayer / If / While.
        LoraMatMul,
        FusedTransformerLayer,
        If,
        While,
        // Packed HostOpDesc → rlx-cpu LAPACK (`sgesv`) on mapped arena (wgpu-shaped).
        // No device-side solver on Vulkan (no cuSOLVER/oneMKL equivalent here).
        DenseSolve,
        BatchedDenseSolve,
        // Host-staged to rlx-cpu LAPACK (potrf / trsm / getrf) on the mapped
        // arena, same HostOpDesc contract as DenseSolve.
        Cholesky,
        TriangularSolve,
        Det,
        LogDet,
        // Sort / ArgSort host-stage to CPU (stable strided sort) on the
        // mapped f32 arena, same HostOpDesc contract as Det / LogDet.
        Sort,
        ArgSort,
        // The scheduler has routed `Qr` / `Svd` to `Step::HostOp` alongside the
        // other LAPACK ops all along; only these two claims were missing, so
        // legalize rejected the graph before the scheduler ever saw it.
        Qr,
        Svd,
        // Native SPIR-V packed-INT8 matmul / conv (see quantize_i8 / q_matmul).
        QMatMul,
        QConv2d,
        PartitionedConv,
        CustomFn,
        GaussianSplatRender,
        GaussianSplatRenderBackward,
        GaussianSplatPrepare,
        GaussianSplatRasterize,
        // Core Riemannian / SPD-manifold ops — no native SPIR-V eigen kernel,
        // so they host-fallback to `rlx_cpu::spd` (F64) against the mapped
        // arena. See `crate::spd`.
        BiMap,
        ReEig,
        LogEig,
        SpdBatchNorm,
        SpdKarcherMean,
        SpdKarcherMeanWeighted,
        SpdLogMap,
        SpdExpMap,
        SpdParallelTransport,
        SpdMatrixFnBatch,
        ReEigBackward,
        LogEigBackward,
        SpdBatchNormBackwardX,
        SpdBatchNormBackwardG,
        SpdLogMapBackward,
        SpdExpMapBackward,
        SpdParallelTransportBackward,
        SpdMatrixFnBatchBackward,
        Eigh,
        EighBackward,
        EighBatch,
        EighBatchBackward,
        // In-graph collectives (`collective.*` Custom ops) — no SPIR-V kernel;
        // claimed so legalize passes, then `is_host_fallback` routes to
        // `Step::Host` → rlx-cpu (rlx-collectives kernel). Required for
        // data-parallel trainers (rlx-vision-bench) on Vulkan.
        Custom,
    ]
};

/// Ops with no native kernel that route to the CPU host-fallback path.
///
/// `DequantMatMul` is handled by its own scheduler arm: Q1_0 prefill uses
/// tiled `dequant_gemm_q1_0`; Q4_K / Q6_K / Q1_0 decode (and Q4/Q6 prefill)
/// use row-loop `dequant_matmul` GEMV. Other schemes fall back to CPU.
///
/// Anything routed here must be an op **rlx-cpu can actually run**. See
/// [`routes_to_cpu_host`] for why that is not a given, and
/// `rlx-runtime/tests/host_fallback_never_nops.rs` for the gate that enforces
/// it rather than trusting the comment below.
/// `uvec4 meta[4]` in the indexing shaders' push blocks.
///
/// Vulkan's descriptor set here is fixed at binding 0 = activations, binding 1 =
/// weights, so unlike CUDA/wgpu there is no spare storage buffer for the shape
/// and stride table — it rides in the push block instead. The guaranteed
/// `maxPushConstantsSize` is 128 bytes and the largest scalar head below is 32,
/// which leaves exactly these 16 words. In practice that caps GatherND/ScatterND
/// at `k <= 8`, GatherElements at rank 4 and ScatterElements at rank 5; anything
/// larger keeps the CPU route, which is correct, just slower.
const INDEXING_META_WORDS: usize = 16;

fn is_host_fallback(op: &Op) -> bool {
    // Any `Op::Custom` (in-graph collectives, onnx.* host kernels, …) — no
    // SPIR-V kernel; `host::eval` runs the registered rlx-cpu kernel against
    // the mapped arena. Collective names are listed only for documentation —
    // the catch-all keeps legalize (`OpKind::Custom` claimed) and schedule in
    // sync when new Custom ops appear.
    if matches!(op, Op::Custom { .. }) {
        return true;
    }
    matches!(
        op,
        // ScaledMatMul / ScaledQuantScale / ScaledQuantize / ScaledDequantize
        // used to be listed here. They now lower to `scaled_lowp_*.comp`
        // unconditionally with no residual host path, so listing them would
        // claim a route that no longer exists — and this predicate is read from
        // outside the crate precisely to reason about what can reach rlx-cpu.
        //
        // Lstm / Gru / Rnn / Mamba2 / ConvTranspose2d / FusedMatMulBiasAct /
        // ElementwiseRegion* / GatedDeltaNet: native or decomposed before
        // schedule (oversized RNN still uses dedicated Host schedule arms).
        Op::Fft { .. }
            // `DequantGroupedMatMul` reaches here only for the schemes
            // `dequant_grouped_matmul.comp` does not decode (anything other
            // than Q4_K / Q6_K / Q1_0) or a non-static shape; those three go
            // native in `build_schedule`. Listed because this predicate answers
            // "can this op reach rlx-cpu", and for the rest it still can.
            | Op::DequantGroupedMatMul { .. }
            | Op::DequantGroupedMatMulMlx { .. }
            // `DequantMoEWeights` likewise reaches here only for the schemes
            // `dequant_moe_weights.comp` does not decode, or a non-`[E, K, N]`
            // output shape.
            | Op::DequantMoEWeights { .. }
            // RngNormal / RngUniform reach here only for the `Ort` / `Bnns`
            // parity streams; `Philox` and `Zero` take the native
            // `rng_*_philox` / `rng_fill_zero` shaders in `build_schedule`.
            // Listed anyway because this predicate answers "can this op reach
            // rlx-cpu", and for those two backends it still can.
            | Op::RngNormal { .. }
            | Op::RngUniform { .. }
            // `Sample` (multinomial from a probability row) stays on the host:
            // unlike the RNG fills it needs a per-row prefix scan, so it is a
            // different kernel rather than a port of the Philox one.
            | Op::Sample { .. } // ScanBackward* uses dedicated `Step::HostOp` / `HostOpDesc`.
            // Packed-INT8 Quantize/Dequantize/QMatMul/QConv2d: native SPIR-V.
            // DenseSolve / LogMel / WelchPeaks(ineligible) / CumsumBackward /
            // GatherBackward use dedicated schedule arms (HostOpDesc or SPIR-V).
            // `PartitionedConv` is deliberately NOT here: rlx-cpu expands it
            // before building thunks, so the host path Nops it into a buffer of
            // zeros. `unfuse::expand_partitioned_conv` removes it at compile
            // time; if one ever survives, failing loudly beats zeroes.
            | Op::CustomFn { .. }
            | Op::GaussianSplatRender { .. }
            | Op::GaussianSplatRenderBackward { .. }
            | Op::GaussianSplatPrepare { .. }
            | Op::GaussianSplatRasterize { .. }
            | Op::FakeQuantize {
                scale_mode: rlx_ir::op::ScaleMode::EMA { .. },
                ..
            }
            | Op::Interpolate3d { .. }
            | Op::MaxPool3dBackward { .. }
            | Op::Conv3dBackwardInput { .. }
            | Op::Conv3dBackwardWeight { .. }
    )
}

/// Does this op get handed to rlx-cpu instead of a SPIR-V kernel?
///
/// Exposed so the routing can be checked from outside the crate without a
/// Vulkan device. The composition this exists to guard is not visible to any
/// single-crate test: `SUPPORTED_OPS` claims an op (so nothing upstream expands
/// it), no shader lowers it, `is_host_fallback` accepts it, and rlx-cpu has
/// no thunk arm for it either — the result is a Nop over a zeroed slot, with no
/// panic and no unsupported-op error. `PartitionedConv` shipped that way.
pub fn routes_to_cpu_host(op: &Op) -> bool {
    is_host_fallback(op)
}

/// `RLX_VULKAN_HOST_OPS=conv,matmul,reindex,binary,unary,reduce,gather,norm,attn,scatter,all`
/// forces listed GPU op families through the CPU host fallback (diagnosis / parity).
fn host_ops_forced(op: &Op) -> bool {
    let Some(raw) = rlx_ir::env::var("RLX_VULKAN_HOST_OPS") else {
        return false;
    };
    let tags: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    let all = tags.iter().any(|t| t == "all");
    let hit = |names: &[&str]| all || tags.iter().any(|t| names.contains(&t.as_str()));
    match op {
        Op::Conv { .. } => hit(&["conv", "conv2d"]),
        Op::MatMul | Op::GroupedMatMul => hit(&["matmul", "gemm"]),
        Op::Transpose { .. } | Op::Narrow { .. } | Op::Expand { .. } | Op::Concat { .. } => hit(&[
            "reindex",
            "shape",
            "transpose",
            "narrow",
            "expand",
            "concat",
        ]),
        Op::Binary(_) | Op::Compare(_) | Op::Where | Op::Fma => hit(&["binary", "elemwise", "fma"]),
        Op::Activation(_) | Op::Cast { .. } => hit(&["unary", "activation", "cast"]),
        Op::Reduce { .. } => hit(&["reduce"]),
        Op::Softmax { .. }
        | Op::SoftmaxCrossEntropy
        | Op::SoftmaxCrossEntropyWithLogits
        | Op::SoftmaxCrossEntropyBackward => hit(&["softmax", "loss"]),
        Op::ArgMax { .. } | Op::ArgMin { .. } => hit(&["reduce", "argreduce"]),
        Op::Gather { .. } => hit(&["gather"]),
        Op::Cumsum { .. } | Op::Reverse { .. } => hit(&["cumsum", "reverse", "reindex"]),
        Op::CumProd { .. } | Op::CumMax { .. } => hit(&["cum_scan"]),
        Op::Pool { .. } | Op::Im2Col { .. } | Op::ResizeNearest2x => {
            hit(&["pool", "im2col", "vision", "conv"])
        }
        Op::RmsNorm { .. }
        | Op::LayerNorm { .. }
        | Op::LayerNorm2d { .. }
        | Op::GroupNorm { .. }
        | Op::GroupNormBackwardInput { .. }
        | Op::GroupNormBackwardGamma { .. }
        | Op::GroupNormBackwardBeta { .. }
        | Op::FusedResidualLN { .. }
        | Op::FusedResidualRmsNorm { .. } => hit(&["norm", "rmsnorm", "layernorm", "groupnorm"]),
        Op::FusedSwiGLU { .. } => hit(&["swiglu", "mlp", "unary"]),
        Op::ComplexNormSq | Op::ComplexNormSqBackward | Op::Conjugate => {
            hit(&["complex", "binary", "elemwise"])
        }
        Op::Attention { .. } | Op::Rope { .. } => hit(&["attn", "attention", "rope"]),
        Op::ScatterAdd { .. } | Op::TopK { .. } => hit(&["scatter", "topk"]),
        Op::Fft { .. } => hit(&["fft"]),
        Op::SelectiveScan { .. } => hit(&["scan", "selective_scan"]),
        _ => all,
    }
}

/// One scheduled step: either a GPU compute dispatch or a CPU host-fallback
/// op (for families with no native SPIR-V kernel yet).
#[derive(Clone)]
enum Step {
    /// Host-visible memcpy staging for cross-shard operands (sharded arenas).
    ActCopy {
        src_byte: usize,
        dst_byte: usize,
        bytes: usize,
    },
    Gpu {
        kernel: &'static str,
        push: Vec<u8>,
        groups: (u32, u32, u32),
        /// Activation descriptor set index (binding 0) for this dispatch.
        act_shard: u32,
    },
    Host {
        op: Op,
        out: NodeId,
        out_shape: rlx_ir::Shape,
        inputs: Vec<NodeId>,
    },
    /// A core Riemannian / SPD-manifold op (BiMap / ReEig / LogEig /
    /// SpdBatchNorm / SpdKarcherMean + backwards) evaluated on the CPU
    /// reference. Kept distinct from `Host` because the SPD kernels compute in
    /// F64 (`rlx_cpu::spd`) while the arena is f32 — the f32↔f64 widening lives
    /// in [`crate::spd::eval`], not the generic `host::eval` thunk path.
    SpdHost {
        op: Op,
        out: NodeId,
        out_shape: rlx_ir::Shape,
        inputs: Vec<NodeId>,
    },
    /// General `Op::Scan` via `execute_scan_host_desc` on the mapped arena.
    ScanHost { desc: rlx_cpu::thunk::ScanHostDesc },
    /// Nested-body AD / DenseSolve / LogMel via shared HostOpDesc
    /// (rlx-cpu LAPACK for solves; mapped-arena packed eval).
    HostOp { desc: rlx_cpu::thunk::HostOpDesc },
    /// ScatterNd / ScatterElements / GatherNd / GatherElements on the mapped
    /// f32-uniform arena. Uses [`rlx_cpu::thunk::IndexingThunk::force_indices_f32`]
    /// — same fix as wgpu — so float-encoded indices are not re-read as i64
    /// (that zeroed Kitten alignment → quiet NSF mush on discrete NVIDIA).
    ///
    /// Now the *residual* route: `gather_nd` / `gather_elements` /
    /// `scatter_elements_nd` / `scatter_nd_write` handle the shapes
    /// `rlx_gpu_host::indexing_plan` plans and the push block can carry. This
    /// keeps the rest — packed I64 indices, non-f32 gathered elements,
    /// accumulating scatters, the CPU-only ScatterElements branches, and
    /// anything past [`INDEXING_META_WORDS`].
    CpuIndexing {
        thunk: rlx_cpu::thunk::IndexingThunk,
    },
}

/// Dispatches one GPU segment records at most (`RLX_VULKAN_SEGMENT_DISPATCHES`,
/// `0` = no limit).
///
/// A segment is one submission, and a driver kills a submission that runs past
/// its job timeout: amdgpu resets the ring after about 2 s, which a long graph
/// on an integrated GPU reaches in one command buffer (a 44.1 kHz codec
/// decode on RADV: the ring reset, the context lost, the output garbage). Runs
/// longer than this are split into consecutive submissions, each waited on
/// before the next, so a hazard across the split is ordered by the wait.
pub(crate) const SEGMENT_DISPATCHES: usize = 256;

/// Workgroups one GPU segment dispatches at most (`RLX_VULKAN_SEGMENT_WORKGROUPS`,
/// `0` = no limit) — the bound that tracks a segment's running time, since a
/// dispatch's work grows with its input where the dispatch count does not.
/// [`SEGMENT_DISPATCHES`] stays as a backstop for many small dispatches.
pub(crate) const SEGMENT_WORKGROUPS: u64 = 1 << 21;

fn limit(name: &str, default: u64) -> u64 {
    match rlx_ir::env::var(name).map(|v| v.parse::<u64>()) {
        Some(Ok(0)) => u64::MAX,
        Some(Ok(n)) => n,
        _ => default,
    }
}

/// What `step` counts against [`SEGMENT_WORKGROUPS`]: its workgroups, times the
/// row length for `dequant_matmul`, whose every invocation decodes a whole
/// weight row. Counted plainly, a few 6656-wide Q4_K layers fit one segment
/// that ran 3.8 s on a Radeon 780M, and amdgpu reset the ring.
fn segment_work(step: &Step) -> u64 {
    let Step::Gpu {
        kernel,
        groups,
        push,
        ..
    } = step
    else {
        return 0;
    };
    let n = groups.0 as u64 * groups.1 as u64 * groups.2 as u64;
    match (*kernel, push.get(4..8)) {
        // Push constants: n, k, …
        ("dequant_matmul", Some(k)) => {
            n.saturating_mul(u32::from_le_bytes([k[0], k[1], k[2], k[3]]) as u64)
        }
        _ => n,
    }
}

/// Where the segment starting at `start` ends, within `start..end`: before the
/// dispatch that would pass either limit, but never empty.
fn segment_end(schedule: &[Step], start: usize, end: usize) -> usize {
    let dispatches = if rlx_ir::env::flag("RLX_VULKAN_PROFILE") {
        1
    } else {
        limit("RLX_VULKAN_SEGMENT_DISPATCHES", SEGMENT_DISPATCHES as u64)
    };
    let budget = limit("RLX_VULKAN_SEGMENT_WORKGROUPS", SEGMENT_WORKGROUPS);
    let mut work = 0u64;
    let mut j = start;
    while j < end {
        let groups = segment_work(&schedule[j]);
        let count = (j - start) as u64;
        if j > start && (count >= dispatches || work.saturating_add(groups) > budget) {
            break;
        }
        work = work.saturating_add(groups);
        j += 1;
    }
    if rlx_ir::env::flag("RLX_VULKAN_DEBUG") {
        eprintln!(
            "rlx-vulkan: segment of {} dispatches, {work} workgroups",
            j - start
        );
    }
    j
}

/// A pre-recorded execution segment. The schedule is partitioned into maximal
/// runs of GPU dispatches (each recorded ONCE into a reusable command buffer at
/// compile time) separated by CPU host-fallback ops. At run time a GPU segment
/// is a single `queue_submit` of its prebuilt command buffer — no per-step
/// allocation, recording, or fence churn. See [`record_segments`].
enum Segment {
    /// A prebuilt command buffer covering a run of consecutive GPU dispatches,
    /// and the kernel of its first dispatch (the whole segment's under
    /// `RLX_VULKAN_PROFILE`, which records one dispatch per segment).
    Gpu {
        cmd: vk::CommandBuffer,
        label: &'static str,
        /// The schedule steps it covers.
        steps: std::ops::Range<usize>,
    },
    /// Cross-shard staging copy on the host-visible arena mapping.
    ActCopy {
        src_byte: usize,
        dst_byte: usize,
        bytes: usize,
    },
    /// A CPU host-fallback op, evaluated against the mapped arena between GPU
    /// segments (HOST_COHERENT memory, queue idle here — see `run_read_outputs`).
    Host {
        op: Op,
        out: NodeId,
        out_shape: rlx_ir::Shape,
        inputs: Vec<NodeId>,
    },
    /// A core SPD-manifold op evaluated on the CPU reference in F64 (see the
    /// [`Step::SpdHost`] note).
    SpdHost {
        op: Op,
        out: NodeId,
        out_shape: rlx_ir::Shape,
        inputs: Vec<NodeId>,
    },
    /// General `Op::Scan` on the mapped arena (see [`Step::ScanHost`]).
    ScanHost { desc: rlx_cpu::thunk::ScanHostDesc },
    /// Nested-body AD on the mapped arena (see [`Step::HostOp`]).
    HostOp { desc: rlx_cpu::thunk::HostOpDesc },
    /// Indexing ops on the mapped arena (see [`Step::CpuIndexing`]).
    CpuIndexing {
        thunk: rlx_cpu::thunk::IndexingThunk,
    },
}

/// A pre-recorded copy of every graph output into host-cached staging,
/// submitted in the same `vkQueueSubmit` as the last GPU segment. The host
/// reads host-mapped VRAM uncached, and a separate staged copy cost a
/// submit-and-wait: on a TrOCR decode step the logits and 12 K/V rows took
/// ~0.9 ms to read either way, against ~1.9 ms of GPU work.
struct Readback {
    cmd: vk::CommandBuffer,
    /// Mapping of the staging buffer (owned by the arena).
    base: usize,
    /// Per graph output: byte offset in staging and f32 count.
    slots: Vec<(usize, usize)>,
    /// The last run's submit included the copy (cleared once read).
    fresh: bool,
}

pub struct VulkanExecutable {
    /// Post-legalize, f32-uniform graph (kept for `clone_for_cache`).
    graph: Graph,
    arena: Arena,
    schedule: Vec<Step>,
    /// Per-step slot reads/writes, kept to re-record a segment.
    deps: Vec<StepDep>,
    /// On-device random fills in `schedule`, with the node each one computes:
    /// what [`Self::set_rng`] has to patch.
    rng_steps: Vec<(usize, NodeId)>,
    /// Step indices that materialise a static weight pack — replayed once, then
    /// skipped. See `build_schedule` for the two conditions that make that sound.
    static_once_steps: std::collections::HashSet<usize>,
    /// Whether those steps have run, i.e. the skip is armed. Cleared by any
    /// `set_param*`, or a re-bound weight never reaches the pack and the GEMM
    /// silently computes with stale weights.
    static_once_done: bool,
    /// Pre-recorded segments (GPU command buffers + interleaved host ops). Built
    /// once from `schedule`; reused every `run`. Empty when caching is disabled
    /// (`RLX_VULKAN_NOCACHE=1`), in which case the legacy per-run record path
    /// drives `schedule` directly.
    segments: Vec<Segment>,
    /// Reusable fence for the cached submit path (reset after each wait).
    fence: vk::Fence,
    /// Outputs copied to host-cached staging by a command buffer submitted
    /// with the last segment (VRAM arenas; see [`Readback`]).
    readback: Option<Readback>,
    /// Whether the cached pre-recorded path is active.
    cached: bool,
    input_ids: HashMap<String, NodeId>,
    param_ids: HashMap<String, NodeId>,
    /// Param names stored PACKED as raw bf16 bytes (matmul weights unpacked in
    /// the `matmul_bf16` shader). The runtime wrapper feeds these via
    /// `set_param_bytes` instead of host-widening to f32.
    packed_bf16_params: HashSet<String>,
    /// I8/U8 params and inputs read only through `Cast`s: stored one f32 lane
    /// per element like every other dtype, not as packed codes
    /// (see [`Self::is_lane_int_param`]).
    lane_int_params: HashSet<String>,
    output_ids: Vec<NodeId>,
    output_dtypes: Vec<DType>,
    desc_pool: vk::DescriptorPool,
    /// Per-shard descriptor sets (binding 0 = activation shard, binding 1 = weights).
    act_desc_sets: Vec<vk::DescriptorSet>,
    rng: RngOptions,
    active_extent: Option<(usize, usize)>,
    /// GPU-resident input handles (KV-cache style). Host mirror is kept only
    /// until the handle becomes resident (fed in-arena from an output), after
    /// which it is cleared — the value lives purely in the arena slot.
    gpu_handles: HashMap<String, Vec<f32>>,
    /// `handle_name → output index`: after each run, that output's arena slot
    /// is folded back into the handle's input slot (in-place, no host copy).
    gpu_handle_feeds: HashMap<String, usize>,
    /// Handles whose value is live in the arena (skip host re-upload).
    gpu_handle_resident: HashSet<String>,
    /// `handle_name → output index` for the *row* feed (decode graphs that emit
    /// the new K/V token at the LAST row of a bucket-padded output, e.g. llama32
    /// `concat(past_k, k_new)`). Driven explicitly via [`feed_kv_row`] after a
    /// logits-only run; kept separate from `gpu_handle_feeds` so the generic
    /// prefix propagation never fires for these.
    kv_row_feeds: HashMap<String, usize>,
}

unsafe impl Send for VulkanExecutable {}

// ── memory plan (f32-uniform + liveness reuse; same as rlx-wgpu) ───────────
//
// The previous bump allocator summed every intermediate (~5 GiB for Kokoro's
// longer decoder), which exceeds Vulkan's typical `maxStorageBufferRange`
// (~4 GiB). Binding / addressing past that range yields silent zeros. Reuse
// drops the peak live set under the limit the same way wgpu does.

fn plan_f32_uniform(graph: &Graph, align: usize) -> MemoryPlan {
    // Keeps what a fused Gather step reads live until it runs (`gather_fold`, `fft_fold`).
    rlx_compile::memory::plan_memory_f32_uniform_folds(graph, align)
}

/// Native-width sibling of [`plan_f32_uniform`] — every slot at its true dtype
/// byte width. For a uniformly low-precision graph run with native-dtype kernels.
#[allow(dead_code)]
fn plan_native(graph: &Graph, align: usize) -> MemoryPlan {
    rlx_compile::memory::plan_memory_native(graph, align)
}

/// Hybrid sibling of [`plan_f32_uniform`] — packs `Param` weights + F16/BF16
/// activations at native width, keeps bool/int (widen-at-compute) tensors
/// f32-uniform. Best-of-both for a mixed-precision Vulkan graph.
#[allow(dead_code)]
fn plan_hybrid(graph: &Graph, align: usize) -> MemoryPlan {
    rlx_compile::memory::plan_memory_hybrid(graph, align)
}

// ── small shape helpers ────────────────────────────────────────────────────

/// The 32 push-constant words of `double_single.comp` for `plan` (layout in
/// that shader's header) and the thread count. Ranks above 6 do not fit the
/// 128-byte push block; the double-single decomposition never produces them.
fn double_single_push(
    op: &rlx_ir::double_single::DfOp,
    plan: &rlx_ir::double_single::DfPlan,
    a_off: u32,
    b_off: u32,
    out_off: u32,
) -> (Vec<u8>, usize) {
    use rlx_ir::double_single::DfPlan;
    const RANK: usize = 6;
    let fits = |r: usize| {
        assert!(
            r <= RANK,
            "rlx-vulkan: double-single supports rank <= {RANK}, got {r}"
        );
    };
    let mut w = [0u32; 32];
    let (kind, len) = match plan {
        DfPlan::Elementwise {
            len,
            rank,
            out_dims,
            a_strides,
            b_strides,
        } => {
            fits(*rank);
            w[6] = *rank as u32;
            w[7..13].copy_from_slice(&out_dims[..RANK]);
            w[13..19].copy_from_slice(&a_strides[..RANK]);
            w[19..25].copy_from_slice(&b_strides[..RANK]);
            (0u32, *len)
        }
        DfPlan::MatMul {
            batch,
            m,
            k,
            n,
            a_batch,
            b_batch,
        } => {
            w[6..11].copy_from_slice(&[
                *m as u32,
                *n as u32,
                *k as u32,
                *a_batch as u32,
                *b_batch as u32,
            ]);
            (1, batch * m * n)
        }
        DfPlan::Sum {
            out_len,
            kept_rank,
            kept_dims,
            kept_strides,
            red_rank,
            red_dims,
            red_strides,
            ..
        } => {
            fits(*kept_rank);
            fits(*red_rank);
            w[6] = *kept_rank as u32 | (*red_rank as u32) << 8;
            w[7..13].copy_from_slice(&kept_dims[..RANK]);
            w[13..19].copy_from_slice(&kept_strides[..RANK]);
            w[19..25].copy_from_slice(&red_dims[..RANK]);
            w[25..31].copy_from_slice(&red_strides[..RANK]);
            (2, *out_len)
        }
    };
    w[0] = kind | op.code() << 8;
    w[1] = 0; // the fast-math guard's runtime zero
    w[2] = len as u32;
    w[3] = a_off;
    w[4] = b_off;
    w[5] = out_off;
    (w.iter().flat_map(|x| x.to_le_bytes()).collect(), len)
}

fn dims(graph: &Graph, id: NodeId) -> Vec<usize> {
    graph
        .node(id)
        .shape
        .dims()
        .iter()
        .map(|d| match d {
            rlx_ir::Dim::Static(s) => *s,
            _ => 0,
        })
        .collect()
}

fn numel(d: &[usize]) -> usize {
    d.iter()
        .product::<usize>()
        .max(if d.is_empty() { 1 } else { 0 })
}

/// Number of f32 lanes a node occupies in the f32-uniform arena's host-readback
/// view. Complex is simulated on f32 lanes — C64 = 2 lanes/elem, C128 = 4 lanes
/// (df64); every OTHER dtype is exactly ONE f32 lane per element (I64/Bool/… are
/// widened to a single lane, so `size_bytes()` must NOT be blanket-applied here).
/// Used to read a complex output back with ALL its lanes rather than just
/// `num_elements` (which would truncate to the real parts).
fn arena_lane_count(shape: &rlx_ir::Shape) -> usize {
    let elems = shape.num_elements().unwrap_or(0);
    match shape.dtype() {
        DType::C64 => elems * 2,
        DType::C128 => elems * 4,
        _ => elems,
    }
}

/// Cast op ids for the `unary` shader (`unary.comp` cases 100–106). Kept in
/// sync with rlx-cuda / rlx-rocm (unary.cu) and rlx-oneapi (unary.cl).
const CAST_F32_TO_I8: u32 = 100;
const CAST_F32_TO_I16: u32 = 101;
const CAST_F32_TO_I32: u32 = 102;
const CAST_F32_TO_I64: u32 = 103;
const CAST_F32_TO_U8: u32 = 104;
const CAST_F32_TO_U32: u32 = 105;
const CAST_TO_BOOL: u32 = 106;
/// `unary` op id whose default branch is a value-preserving f32 copy.
const CAST_IDENTITY_COPY: u32 = 255;

/// How an `Op::Cast` lowers on the f32-uniform arena.
enum CastLower {
    /// Value-preserving relabel: a same-slot no-op, or (distinct slot) an
    /// identity f32 copy. Covers int→float, float→float (F16/BF16/F64 are all
    /// f32-stored here), int→int, bool→int/float, same-dtype.
    Identity,
    /// A real elementwise conversion via the `unary` shader with this op id
    /// (float→int trunc-saturate, or →Bool `x != 0`).
    Kernel(u32),
    /// A complex cast (real↔C64, real↔C128, C64↔C128) — pure f32-lane moves via
    /// the standalone `complex_cast` shader. Carries the mode (0..5, see
    /// `complex_cast.comp`). Needs its own (complex-sized) slot, not an alias.
    Complex(u32),
    /// Not representable in an f32 arena (an F64 real component has no lane
    /// storage here) — reject at lowering.
    Reject,
}

/// Classify a `Cast(src → dst)` on the f32-uniform arena. float→int truncates
/// toward zero + saturates (Rust `as` / rlx-cpu); →Bool is `x != 0`. F16/BF16/
/// F64 are demoted to f32 storage so casts to/from them are identity copies.
/// Complex casts (real↔C64, real↔C128, C64↔C128) are pure f32-lane moves on the
/// simulated-complex arena (C64 = 2 lanes/elem, C128 = 4 lanes df64); only a
/// complex cast touching the one non-lane-storable real component (F64) rejects.
fn classify_cast(src: DType, dst: DType) -> CastLower {
    if src == dst {
        return CastLower::Identity; // pure relabel (also covers C64→C64 / C128→C128)
    }
    if src.is_complex() || dst.is_complex() {
        // F64 is the one component type with no f32-lane storage here, so a
        // complex cast touching it (real side) is still rejected.
        if src == DType::F64 || dst == DType::F64 {
            return CastLower::Reject;
        }
        let mode = match (src, dst) {
            (s, DType::C64) if !s.is_complex() => 0,  // real → C64
            (DType::C64, d) if !d.is_complex() => 1,  // C64 → real
            (s, DType::C128) if !s.is_complex() => 2, // real → C128
            (DType::C128, d) if !d.is_complex() => 3, // C128 → real
            (DType::C64, DType::C128) => 4,
            (DType::C128, DType::C64) => 5,
            _ => return CastLower::Reject,
        };
        return CastLower::Complex(mode);
    }
    if dst == DType::Bool {
        return CastLower::Kernel(CAST_TO_BOOL);
    }
    if src.is_float() && dst.is_int() {
        return CastLower::Kernel(match dst {
            DType::I8 => CAST_F32_TO_I8,
            DType::I16 => CAST_F32_TO_I16,
            DType::I32 => CAST_F32_TO_I32,
            DType::I64 => CAST_F32_TO_I64,
            DType::U8 => CAST_F32_TO_U8,
            DType::U32 => CAST_F32_TO_U32,
            _ => unreachable!("is_int() covers all integer dtypes"),
        });
    }
    CastLower::Identity
}

/// Row-major contiguous strides for `d`.
fn contig_strides(d: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; d.len()];
    for i in (0..d.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * d[i + 1];
    }
    s
}

fn norm_axis(axis: i32, rank: usize) -> usize {
    if axis < 0 {
        (rank as i32 + axis).max(0) as usize
    } else {
        (axis as usize).min(rank.saturating_sub(1))
    }
}

// ── push-constant builder (std430, all 4-byte scalars / scalar arrays) ─────

#[derive(Default)]
struct Push {
    words: Vec<u32>,
}
impl Push {
    fn u(mut self, v: u32) -> Self {
        self.words.push(v);
        self
    }
    fn f(mut self, v: f32) -> Self {
        self.words.push(v.to_bits());
        self
    }
    fn us(mut self, vs: &[u32]) -> Self {
        self.words.extend_from_slice(vs);
        self
    }
    fn append(mut self, other: Push) -> Self {
        self.words.extend(other.words);
        self
    }
    fn i(self, v: i32) -> Self {
        self.u(v as u32)
    }
    fn bytes(self) -> Vec<u8> {
        let mut b = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            b.extend_from_slice(&w.to_le_bytes());
        }
        b
    }
}

fn ceil_div(n: usize, d: u32) -> u32 {
    (n as u64).div_ceil(d as u64) as u32
}

/// The `matmul_coop` kernel writes a full 16×16 output tile per workgroup, so M
/// and N must be 16-aligned — a partial output tile would store out of bounds.
/// K is unconstrained: the kernel zero-pads its final partial K-tile. Shapes
/// with non-16-aligned M/N fall back to the (fully general, fp32-exact) tiled
/// kernel, which is the better fit for them anyway.
fn coop_eligible(m: usize, _k: usize, n: usize) -> bool {
    m.is_multiple_of(16) && n.is_multiple_of(16)
}

/// Kernel and grid for a 2-D conv: `conv2d_tiled` (16×16 output tiles × 8
/// channels, input patch in shared memory) for the dense case it covers —
/// groups 1, kernels ≤ 7×7, stride and dilation ≤ 2 — else the direct
/// one-thread-per-output `conv2d` (depthwise and the rest). Same push block.
#[allow(clippy::too_many_arguments)]
fn conv_dispatch(
    groups: usize,
    k: [usize; 2],
    stride: [usize; 2],
    dilation: [usize; 2],
    nn: usize,
    cout: usize,
    oh: usize,
    ow: usize,
) -> (&'static str, (u32, u32, u32)) {
    let tiled = groups == 1
        && k.iter().all(|&v| (1..=7).contains(&v))
        && stride.iter().all(|&v| (1..=2).contains(&v))
        && dilation.iter().all(|&v| (1..=2).contains(&v))
        && rlx_ir::env::var("RLX_VULKAN_CONV").as_deref() != Some("direct");
    if tiled {
        let z = nn * cout.div_ceil(8);
        if let Ok(z) = u32::try_from(z)
            && z <= 65535
        {
            return ("conv2d_tiled", (ceil_div(ow, 16), ceil_div(oh, 16), z));
        }
    }
    ("conv2d", groups1d(nn * cout * oh * ow, 64))
}

/// `matmul_rows`' push block: the matmul fields plus its epilogue — bias
/// offset, bias length (`0` = no bias; indexed `out % len`) and an activation
/// op id (`None` = identity).
fn matmul_rows_epilogue(
    mut push: Vec<u8>,
    bias_off: u32,
    bias_len: u32,
    act: Option<u32>,
) -> Vec<u8> {
    for v in [bias_off, bias_len, act.unwrap_or(u32::MAX)] {
        push.extend_from_slice(&v.to_le_bytes());
    }
    push
}

/// Rows (`m`) up to which a matmul runs `matmul_rows` — the decode-step
/// shape, where the one-output-per-thread kernels leave most threads idle.
const MATMUL_ROWS_MAX_M: usize = 8;

/// Kernel and workgroup grid for one batched matmul. Packed bf16 weights keep
/// their own kernel; few-row products take `matmul_rows`, which reads either
/// arena (weights included); otherwise weight operands take the scalar kernel
/// and activations [`matmul_kernel`]'s pick. All share one push layout.
fn matmul_dispatch(
    bf16_rhs: bool,
    a_off: u32,
    b_off: u32,
    m: usize,
    k: usize,
    n: usize,
    batch: usize,
) -> (&'static str, (u32, u32, u32)) {
    let tiles = (ceil_div(n, 16), ceil_div(m, 16), batch.max(1) as u32);
    if bf16_rhs {
        // Packed bf16 rhs — unpacked in-shader (b_off is a u32-word base,
        // tagged when in the weight buffer).
        return ("matmul_bf16", tiles);
    }
    if m <= MATMUL_ROWS_MAX_M && rlx_ir::env::var("RLX_VULKAN_MATMUL").is_none() {
        return ("matmul_rows", (ceil_div(n, 32), 1, batch.max(1) as u32));
    }
    if is_weight_elem(a_off) || is_weight_elem(b_off) {
        return ("matmul", tiles);
    }
    (matmul_kernel(m, k, n), tiles)
}

/// Which matmul kernel to dispatch:
/// - default: `matmul_tiled` (shared-memory blocked **fp32**, exact) on native
///   drivers; `matmul` (scalar) on portability drivers (MoltenVK), where
///   tiling + barriers regress under Vulkan→Metal translation.
/// - `RLX_VULKAN_MATMUL=coop`: `matmul_coop`, the tensor-core path (f16·f16→f32
///   cooperative matrix). It is **opt-in** because f16 operands trade precision
///   for throughput (not fp32-exact), so it is never auto-selected — that would
///   silently degrade accuracy. Used only when the device advertises a usable
///   config (`coop_matmul`) and M,N are 16-aligned (K is arbitrary); otherwise
///   falls back to the exact tiled kernel (see `coop_eligible`).
/// - `RLX_VULKAN_MATMUL=scalar|tiled`: force that fp32 kernel (A/B benching).
fn matmul_kernel(m: usize, k: usize, n: usize) -> &'static str {
    let dev = vulkan_device();
    let portability = dev.map(|d| d.portability).unwrap_or(false);
    let coop = dev.map(|d| d.coop_matmul).unwrap_or(false);
    // A generated schedule replaces `matmul_tiled` and only where that kernel
    // would have run: same K alignment rule, same non-portability gate. Letting
    // it take shapes the shipping tiled kernel refuses would change two things
    // at once and make the A/B unreadable.
    #[cfg(feature = "schedule-codegen")]
    if let Some(name) = crate::kernel_schedule_emit::scheduled_kernel_name()
        && !portability
        && k.is_multiple_of(16)
    {
        return name;
    }
    match rlx_ir::env::var("RLX_VULKAN_MATMUL").as_deref() {
        Some("scalar") => "matmul",
        Some("tiled") => "matmul_tiled",
        Some("coop") if coop && coop_eligible(m, k, n) => "matmul_coop",
        Some("coop") => "matmul_tiled",
        Some("tiled-unsafe") => "matmul_tiled", // opt-in for benching the raw tiled path
        _ if portability => "matmul",
        // The tiled kernel is exact for aligned K, but mishandles a *trailing
        // partial* K-tile (full tiles followed by a k%16 remainder), e.g.
        // 32x50x64 → max|Δ|~0.2 vs CPU while 32x48x64 is exact. Until that shader
        // bug is root-caused, route non-16-aligned-K shapes to the fully general,
        // bounds-checked (fp32-exact) scalar kernel. Aligned K keeps the fast path.
        _ if !k.is_multiple_of(16) => "matmul",
        _ => "matmul_tiled",
    }
}

/// Whether a last-axis row op runs a workgroup per row (`cumscan_row.comp`,
/// `sce_row.comp`, `sce_backward_row.comp`): rows long enough to share one,
/// few enough to dispatch. One thread per row walks it serially.
fn workgroup_per_row(rows: usize, cols: usize) -> bool {
    // Below 512, many short rows are as fast a thread each (4096 × 256).
    cols >= 512 && rows <= COOP_ATTENTION_MAX_ROWS
}

/// Push block of `fused_residual_norm_row.comp` for a plain last-axis
/// `Op::LayerNorm` / `Op::RmsNorm` (no residual), when its rows are long
/// enough to share a workgroup each and few enough to dispatch: the
/// one-thread-per-row `layernorm` / `rmsnorm` walk a row serially.
fn norm_row_push(
    rows: usize,
    n: usize,
    x: u32,
    (gamma, beta, has_beta): (u32, u32, bool),
    out: u32,
    eps: f32,
    rms: bool,
) -> Option<Vec<u8>> {
    (n >= 128 && rows <= COOP_ATTENTION_MAX_ROWS).then(|| {
        Push::default()
            .u(rows as u32)
            .u(n as u32)
            .u(x)
            .u(x)
            .u(x)
            .u(gamma)
            .u(beta)
            .u(out)
            .u(0)
            .f(eps)
            .u(u32::from(rms))
            .u(1 | if has_beta { 0 } else { 2 })
            .bytes()
    })
}

/// 1-D workgroup count for `n` items at `local` threads/group. Assumes the
/// device's `maxComputeWorkGroupCount[0]` is large (true on desktop GPUs;
/// the Vulkan minimum of 65535 caps ~16M elements/dispatch — a follow-up
/// would switch to a grid-stride loop).
/// Attention rows (batch · heads · queries) `attention_coop` takes — one
/// workgroup per row, so capped by the 65 535-workgroup dispatch limit; past
/// it the one-thread-per-row `attention` runs. Measured decode: 20× on an
/// RTX 3080 Ti (DAN, 4 heads × 3.9K keys: 264 s → 13 s for 371 steps), 3.3×
/// (TrOCR-small) there and 4.6× on a Radeon 780M; a 3.5K-row prefill 1.3×.
const COOP_ATTENTION_MAX_ROWS: usize = 65535;

/// Hidden units up to which `Op::Lstm` (no carried state) runs as
/// `lstm_proj` + `lstm_rec` per layer.
const GPU_LSTM_MAX_HIDDEN: usize = 512;

/// Scratch an `Op::Lstm` node needs on the GPU path, or `None` if it takes
/// another path: the gate projections of both directions
/// (`dirs · rows · 4h`), two layer buffers (`rows · dirs · h` each) that
/// alternate between layers, and one layer's transposed `W_hh`
/// (`dirs · h · 4h`).
fn lstm_scratch_elems(graph: &Graph, node: &rlx_ir::Node) -> Option<usize> {
    let Op::Lstm {
        hidden_size,
        bidirectional,
        carry,
        ..
    } = &node.op
    else {
        return None;
    };
    // `lstm_rec` is a 1024-thread workgroup; Vulkan only guarantees 128.
    let wide_groups = vulkan_device().is_some_and(|d| {
        d.limits.max_compute_work_group_invocations >= 1024
            && d.limits.max_compute_work_group_size[0] >= 1024
    });
    if *carry
        || *hidden_size > GPU_LSTM_MAX_HIDDEN
        || !wide_groups
        || rlx_ir::env::var("RLX_VULKAN_LSTM").as_deref() == Some("host")
    {
        return None;
    }
    let xd = dims(graph, node.inputs[0]);
    let rows = xd[0] * xd[1];
    let dirs = if *bidirectional { 2 } else { 1 };
    Some(
        dirs * rows * 4 * hidden_size
            + 2 * rows * dirs * hidden_size
            + dirs * 4 * hidden_size * hidden_size,
    )
}

/// Keys per split-K slice of decode attention (≤ the kernels' 2048 chunk).
const SPLIT_ATTENTION_KEYS: usize = 256;

/// Attention nodes that read their K and V `concat(past, new)` in place:
/// attention → `[past_k, new_k, past_v, new_v]`. A decode step builds each
/// layer's keys as a 2-input concat along the sequence axis and then copies
/// both inputs into it (TrOCR: 4 of a layer's ~18 dispatches); when that
/// concat feeds only the attention and the attention runs `attention_coop`
/// (fewer than 16 queries, no split-K), the kernel reads keys `[0, split)`
/// from `past` and the rest from `new`, and the concat emits nothing.
/// `RLX_VULKAN_KV_FOLD=0` keeps the copies.
fn kv_concat_folds(graph: &Graph, arena: &Arena) -> HashMap<NodeId, [NodeId; 4]> {
    let mut folds = HashMap::new();
    if arena.is_sharded() || rlx_ir::env::var("RLX_VULKAN_KV_FOLD").as_deref() == Some("0") {
        return folds;
    }
    let outputs: std::collections::HashSet<NodeId> = graph.outputs.iter().copied().collect();
    for node in graph.nodes() {
        let Op::Attention {
            num_heads,
            head_dim,
            v_head_dim,
            ..
        } = &node.op
        else {
            continue;
        };
        if v_head_dim.is_some_and(|v| v != *head_dim) {
            continue;
        }
        let qd = dims(graph, node.inputs[0]);
        let kd = dims(graph, node.inputs[1]);
        let nh = *num_heads;
        let (batch, q_s, k_s, seq_axis) = if qd.len() == 4 {
            if qd[1] == nh {
                (qd[0], qd[2], kd[2], 2)
            } else {
                (qd[0], qd[1], kd[1], 1)
            }
        } else if qd.len() >= 3 {
            (qd[0], qd[1], kd[1], 1)
        } else {
            (1, qd[0], kd[0], 0)
        };
        let rows = batch * nh * q_s;
        if q_s >= 16
            || rows > COOP_ATTENTION_MAX_ROWS
            || *head_dim > 256
            || attention_split(rows, k_s, *head_dim).is_some()
        {
            continue;
        }
        let parts = |id: NodeId| -> Option<(NodeId, NodeId, usize)> {
            let c = graph.node(id);
            match &c.op {
                Op::Concat { axis }
                    if *axis == seq_axis
                        && c.inputs.len() == 2
                        && graph.use_count(id) == 1
                        && !outputs.contains(&id)
                        && c.inputs
                            .iter()
                            .all(|&i| arena.has(i) && !arena.is_weight_node(i)) =>
                {
                    Some((c.inputs[0], c.inputs[1], dims(graph, c.inputs[0])[seq_axis]))
                }
                _ => None,
            }
        };
        if let (Some((pk, nk, sk)), Some((pv, nv, sv))) =
            (parts(node.inputs[1]), parts(node.inputs[2]))
            && sk == sv
            && sk > 0
            && sk < k_s
        {
            folds.insert(node.id, [pk, nk, pv, nv]);
        }
    }
    folds
}

/// `(keys per slice, slices)` when a decode attention of `rows` (batch ·
/// heads · queries) rows over `k_s` keys should split its keys across
/// workgroups: few rows (≤ 64) and at least four slices. `RLX_VULKAN_ATTN_SPLIT=0`
/// keeps every row on `attention_coop`.
fn attention_split(rows: usize, k_s: usize, dh: usize) -> Option<(usize, usize)> {
    if rows == 0
        || rows > 64
        || dh > 256
        || rlx_ir::env::var("RLX_VULKAN_ATTN_SPLIT").as_deref() == Some("0")
    {
        return None;
    }
    let splits = k_s
        .div_ceil(SPLIT_ATTENTION_KEYS)
        .min(65535 / rows.max(1))
        .min(1024);
    // Below four slices the extra combine dispatch costs what the split
    // saves: TrOCR's 577-key cross-attention (3 slices) timed the same on
    // `attention_coop` on an RTX 3080 Ti and on MoltenVK, one dispatch fewer.
    if splits < 4 {
        return None;
    }
    // Every slice non-empty: the combine pass reads all of them.
    let kps = k_s.div_ceil(splits);
    Some((kps, k_s.div_ceil(kps)))
}

/// Scratch (f32 elements) `graph`'s kernels need: the largest split-K
/// attention (`[m, l, acc[dh]]` per (row, slice)) or GPU LSTM (see
/// [`lstm_scratch_elems`]). One region serves all of them — each step's
/// footprint names it, so barriers order the users.
fn scratch_elems(graph: &Graph) -> usize {
    let mut need = 0usize;
    for node in graph.nodes() {
        if let Some(n) = lstm_scratch_elems(graph, node) {
            need = need.max(n);
            continue;
        }
        let Op::Attention {
            num_heads,
            head_dim,
            ..
        } = &node.op
        else {
            continue;
        };
        let qd = dims(graph, node.inputs[0]);
        let kd = dims(graph, node.inputs[1]);
        let nh = *num_heads;
        let (batch, q_s, k_s) = if qd.len() == 4 {
            if qd[1] == nh {
                (qd[0], qd[2], kd[2])
            } else {
                (qd[0], qd[1], kd[1])
            }
        } else if qd.len() >= 3 {
            (qd[0], qd[1], kd[1])
        } else {
            (1, qd[0], kd[0])
        };
        let rows = batch * nh * q_s;
        if let Some((_, splits)) = attention_split(rows, k_s, *head_dim) {
            need = need.max(rows * splits * (head_dim + 2));
        }
    }
    need
}

/// Largest `out_dim * num_updates` that `ScatterAdd` runs with the
/// deterministic scan kernel; larger scatters use `scatter_add_atomic`.
const SCATTER_SCAN_MAX: u64 = 1 << 24;

fn groups1d(n: usize, local: u32) -> (u32, u32, u32) {
    (ceil_div(n, local).max(1), 1, 1)
}

/// Op ids for the forward `unary.comp` switch (Vulkan/oneAPI "gelu-first"
/// scheme). Canonical table lives in `rlx_ir::opcodes`.
fn act_id(a: Activation) -> u32 {
    a.opcode_gelu_first()
}

/// Op ids for `activation_backward.comp` — "relu-first" scheme (matches
/// CUDA / wgpu, not the forward unary switch). Canonical table in
/// `rlx_ir::opcodes`.
fn activation_bwd_op_id(a: Activation) -> u32 {
    a.opcode_relu_first()
}

fn fake_quantize_q_max(bits: u8) -> f32 {
    match bits {
        8 => 127.0,
        4 => 7.0,
        2 => 1.0,
        other => panic!("rlx-vulkan FakeQuantize: unsupported bits {other}"),
    }
}

fn fake_quantize_layout(axis: Option<usize>, dims: &[usize], n: usize) -> (usize, usize) {
    match axis {
        None => (1, n.max(1)),
        Some(d) => {
            let chan = dims[d];
            let inn: usize = dims[d + 1..].iter().product::<usize>().max(1);
            (chan, inn)
        }
    }
}

/// Channels whose affine (scale, zero-point) pair fits the quantize/dequantize
/// push block.
///
/// 13 before: 5 scalar words + a tightly packed `uint affine[26]` = 124 of the
/// 128 available bytes. That packing was the bug — naga lays a bare `uint[]`
/// push array out with std140's 16-byte stride, so the shader read the table
/// from the wrong offsets and every quantized tensor came out zero. The table is
/// `uvec4` now, which both sides agree on, and the head is padded to its 16-byte
/// boundary: 32 bytes of scalars + 6 uvec4 = 128 exactly, i.e. 12 channels.
/// Anything wider takes the CPU packed path, as before.
const QUANTIZE_I8_MAX_CHAN: usize = 12;

/// The `uvec4 affine[6]` table, preceded by the three padding words that align
/// it to a 16-byte boundary. Must stay in lockstep with the push blocks in
/// `quantize_i8.comp` / `dequantize_i8.comp`.
fn push_quantize_affine(scales: &[f32], zero_points: &[i32], chan_dim: usize) -> Push {
    // Pad the 5-word scalar head out to the uvec4 boundary.
    let mut p = Push::default().u(0).u(0).u(0);
    for c in 0..QUANTIZE_I8_MAX_CHAN {
        if c < chan_dim {
            p = p.u(scales[c].to_bits()).u(zero_points[c] as u32);
        } else {
            p = p.u(0).u(0);
        }
    }
    p
}

fn binop_id(op: BinaryOp) -> u32 {
    op.opcode()
}

fn cmp_id(op: CmpOp) -> u32 {
    op.opcode()
}

/// `(outer, r, inner)` when `axes` is one contiguous run of `x`'s dims
/// (the case `reduce.comp` handles), else `None`.
fn reduce_axis_range(graph: &Graph, x: NodeId, axes: &[usize]) -> Option<(usize, usize, usize)> {
    let d = dims(graph, x);
    let mut ax = axes.to_vec();
    ax.sort_unstable();
    ax.dedup();
    let (&lo, &hi) = (ax.first()?, ax.last()?);
    if hi >= d.len() || hi - lo + 1 != ax.len() {
        return None;
    }
    Some((numel(&d[..lo]), numel(&d[lo..=hi]), numel(&d[hi + 1..])))
}

fn reduce_id(op: ReduceOp) -> u32 {
    op.opcode()
}

impl VulkanExecutable {
    pub fn compile(graph: Graph) -> Self {
        Self::compile_rng(graph, RngOptions::default())
    }

    /// Prepare the graph (legalize → primitive set), plan the arena, and build
    /// the dispatch schedule. Panics with a clear message if the graph
    /// contains an op no decomposition rule can reduce to [`SUPPORTED_OPS`].
    pub fn compile_rng(graph: Graph, rng: RngOptions) -> Self {
        Self::compile_rng_with_options(graph, rng, 64)
    }

    pub fn compile_rng_with_options(
        graph: Graph,
        rng: RngOptions,
        scan_unroll_max_length: u32,
    ) -> Self {
        use rlx_opt::pass::Pass as _;

        let graph = rlx_opt::LowerControlFlow.run(graph);
        // Full GPU-family unfuse (LoraMatMul / FTL / DotGeneral / If / While /
        // FAB) plus DiT modulation expand. Idempotent when no composed ops.
        // Folds biased projections into FusedMatMulBiasAct (native compose).
        let graph = crate::unfuse::unfuse(graph);
        let graph = rlx_opt::unfuse::unfuse_dit_modulation(graph);
        // GatedDeltaNet → MatMul/Mul/Add time-unroll (no dedicated GDN kernel).
        let graph = crate::unfuse::expand_gated_delta_net(graph);
        // PartitionedConv → rfft/matmul/irfft. Claimed for legalize, so nothing
        // upstream expands it, and the CPU host fallback Nops it — see
        // `expand_partitioned_conv`.
        let graph = crate::unfuse::expand_partitioned_conv(graph);
        // TransformRegion / BatchElementwiseRegion → Resize + ElementwiseRegion;
        // then ElementwiseRegion → Binary / Activation / … primitives.
        let graph = rlx_opt::rlx_fusion::DecomposeFusionRegions.run(graph);
        let graph = rlx_opt::UnfuseElementwiseRegions::FOR_CPU.run(graph);
        // K / V with fewer heads than Q: this kernel reads them as `num_heads`
        // heads, so repeat them first (`ExpandSharedKvHeads`).
        let graph = rlx_opt::rlx_fusion::expand_shared_kv::ExpandSharedKvHeads.run(graph);
        // This kernel has one head width: asymmetric (MLA) attention is padded
        // to it, exactly (`PadAttentionWidth`).
        let graph = rlx_opt::rlx_fusion::pad_attention_width::PadAttentionWidth.run(graph);
        let graph = rlx_opt::legalize_or_rewrite_for_backend(graph, SUPPORTED_OPS)
            .unwrap_or_else(|errs| panic!("{}", rlx_opt::format_legalize_error("vulkan", &errs)));
        let graph = rlx_cpu::rlx_maybe_unroll_scans!(graph, scan_unroll_max_length);
        let graph = rlx_opt::maybe_unroll_scans_budget(graph, 4096);
        // Materialize mid-axis broadcasts so Binary operands are equal-shaped
        // or trailing-broadcast (our kernels only do trailing modulus).
        let graph = rlx_opt::LegalizeBroadcast.run(graph);
        let graph = crate::unfuse::fold_activation_into_linear(graph);

        Self::build(graph, rng)
    }

    fn build(graph: Graph, rng: RngOptions) -> Self {
        let dev = vulkan_device().expect("rlx-vulkan: no device");
        let kern = kernels().expect("rlx-vulkan: no kernels");

        let mut plan = plan_f32_uniform(&graph, 16);
        crate::buffer::pack_i8_u8_slot_sizes(&graph, &mut plan);
        let max_range = dev.limits.max_storage_buffer_range as usize;
        // Kernel scratch (split-K decode attention, the LSTM's projections and
        // layer hand-off): a tail after the planned slots, on single-buffer
        // arenas only (a sharded arena binds one shard per op, and the tail
        // need not share it).
        // Parameter blocks of the fused Gather steps and offset maps of the
        // mapped FFTs (`gather_fold`), also a tail on single-buffer arenas;
        // without one nothing is folded.
        let mut fold_meta = None;
        if plan.arena_size <= max_range {
            let words = crate::gather_fold::tail_words(&graph, &crate::gather_fold::plan(&graph));
            let start = plan.arena_size.div_ceil(256) * 256;
            if words > 0 && start + words * 4 <= max_range {
                plan.arena_size = start + words * 4;
                fold_meta = Some(SlotSpan {
                    start: (start / 4) as u32,
                    len: words as u32,
                });
            }
        }
        let mut attn_scratch = None;
        if plan.arena_size <= max_range {
            let elems = scratch_elems(&graph);
            let start = plan.arena_size.div_ceil(256) * 256;
            if elems > 0 && start + elems * 4 <= max_range {
                plan.arena_size = start + elems * 4;
                attn_scratch = Some(SlotSpan {
                    start: (start / 4) as u32,
                    len: elems as u32,
                });
            }
        }
        let make_arena = |vram: bool| {
            if plan.arena_size > max_range {
                Arena::from_plan_split(&graph, vram)
            } else {
                Arena::from_plan(&plan, vram)
            }
        };
        let mut arena = make_arena(true);
        // Host steps read and write the mapped arena, and the host reads VRAM
        // uncached (PyLaia's LSTM ran 6× slower there): any host step keeps
        // the arena in system RAM. Offsets come from the plan, not the memory,
        // so the same plan serves either buffer.
        if arena.in_vram() {
            let (probe, ..) = build_schedule(&graph, &arena, rng, attn_scratch, fold_meta);
            if probe
                .iter()
                .any(|st| !matches!(st, Step::Gpu { .. } | Step::ActCopy { .. }))
            {
                drop(arena);
                arena = make_arena(false);
            }
        }

        // Upload constants. U8/I8 stay packed bytes (Quantize codes / QMatMul
        // weights); every other dtype widens to f32 for the f32-uniform arena.
        for node in graph.nodes() {
            if let Op::Constant { data } = &node.op
                && arena.has(node.id)
                && !data.is_empty()
            {
                let dt = node.shape.dtype();
                if matches!(dt, DType::U8 | DType::I8) {
                    arena.write_bytes(node.id, data);
                } else {
                    let f = widen_const_to_f32(data, dt);
                    arena.write_f32(node.id, &f);
                }
            }
        }

        let mut input_ids = HashMap::new();
        let mut param_ids = HashMap::new();
        let packed_ids = crate::buffer::bf16_packed_matmul_weights(&graph);
        let mut packed_bf16_params = HashSet::new();
        let lane_ids = crate::buffer::lane_int_params(&graph);
        let mut lane_int_params = HashSet::new();
        for node in graph.nodes() {
            match &node.op {
                Op::Input { name } => {
                    input_ids.insert(name.clone(), node.id);
                    if lane_ids.contains(&node.id) {
                        lane_int_params.insert(name.clone());
                    }
                }
                Op::Param { name } => {
                    param_ids.insert(name.clone(), node.id);
                    if packed_ids.contains(&node.id) {
                        packed_bf16_params.insert(name.clone());
                    }
                    if lane_ids.contains(&node.id) {
                        lane_int_params.insert(name.clone());
                    }
                }
                _ => {}
            }
        }

        let output_ids = graph.outputs.clone();
        let output_dtypes = output_ids
            .iter()
            .map(|&id| graph.node(id).shape.dtype())
            .collect();

        let (schedule, deps, static_once_steps, rng_steps) =
            build_schedule(&graph, &arena, rng, attn_scratch, fold_meta);
        if rlx_ir::env::var("RLX_VULKAN_CHECK_CAST").as_deref() == Some("1") {
            let mut bad = 0usize;
            let mut ok = 0usize;
            for node in graph.nodes() {
                if !matches!(node.op, Op::Cast { .. }) {
                    continue;
                }
                if node.inputs.is_empty() || !arena.has(node.id) || !arena.has(node.inputs[0]) {
                    continue;
                }
                let same = arena.byte_offset(node.id) == arena.byte_offset(node.inputs[0])
                    && arena.slot_elems(node.id) == arena.slot_elems(node.inputs[0]);
                let in_dt = graph.node(node.inputs[0]).shape.dtype();
                let out_dt = node.shape.dtype();
                if same {
                    ok += 1;
                } else {
                    bad += 1;
                    if bad <= 12 {
                        eprintln!(
                            "[rlx-vulkan] Cast NOT aliased: {:?} -> {:?} elems_in={} elems_out={} off_in={} off_out={}",
                            in_dt,
                            out_dt,
                            arena.slot_elems(node.inputs[0]),
                            arena.slot_elems(node.id),
                            arena.byte_offset(node.inputs[0]),
                            arena.byte_offset(node.id),
                        );
                    }
                }
            }
            eprintln!("[rlx-vulkan] Cast alias check: ok={ok} bad={bad}");
        }

        // Descriptor sets: binding 0 = activation shard(s), binding 1 = weights.
        let n_act_sets = arena.shard_count();
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count((n_act_sets * 2) as u32)];
        let desc_pool = unsafe {
            dev.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(n_act_sets as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .expect("vk descriptor_pool");
        let set_layouts = vec![kern.dsl; n_act_sets];
        let act_desc_sets = unsafe {
            dev.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&set_layouts),
            )
        }
        .expect("vk descriptor_set");
        // Bind only the GPU-consumed prefix of the weight buffer. Host-only
        // params (MLX dequant matmuls) sit past it and are read via the mapped
        // pointer, so a weight buffer larger than `maxStorageBufferRange` stays
        // legal (the descriptor range must be ≤ that limit).
        let weight_range = match arena.weight_bind_bytes() {
            0 => vk::WHOLE_SIZE,
            n => n as u64,
        };
        let weight_info = vk::DescriptorBufferInfo::default()
            .buffer(arena.weight_buffer())
            .offset(0)
            .range(weight_range);
        let mut act_infos = Vec::with_capacity(n_act_sets);
        for i in 0..n_act_sets {
            act_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(arena.act_buffer(i))
                    .offset(0)
                    .range(vk::WHOLE_SIZE),
            );
        }
        let mut writes = Vec::with_capacity(n_act_sets * 2);
        for (i, &set) in act_desc_sets.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&act_infos[i])),
            );
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&weight_info)),
            );
        }
        unsafe { dev.device.update_descriptor_sets(&writes, &[]) };

        // Pre-record the static schedule into reusable command buffers (one per
        // maximal GPU run). The whole schedule — kernels, push constants,
        // workgroup counts — is fixed at compile time; per-step inputs are
        // memcpy'd into the host-visible arena, never the command stream
        // (`set_rng` re-records what it changes). So a single recording is
        // valid for every `run`, turning each step into one
        // `queue_submit` instead of allocate → record → fence → free.
        let cached = rlx_ir::env::var("RLX_VULKAN_NOCACHE").as_deref() != Some("1");
        let (segments, fence) = if cached {
            let segs = record_segments(dev, kern, &act_desc_sets, &schedule, &deps);
            (segs, dev.create_reusable_fence())
        } else {
            (Vec::new(), vk::Fence::null())
        };
        let readback = if cached
            && arena.in_vram()
            && !arena.is_sharded()
            && !segments.is_empty()
            && segments.iter().all(|sg| matches!(sg, Segment::Gpu { .. }))
        {
            record_readback(dev, &mut arena, &graph)
        } else {
            None
        };

        if rlx_ir::env::var_os("RLX_VULKAN_DEBUG").is_some() {
            let gpu = schedule
                .iter()
                .filter(|s| matches!(s, Step::Gpu { .. }))
                .count();
            let host = schedule.len() - gpu;
            let gpu_segs = segments
                .iter()
                .filter(|s| matches!(s, Segment::Gpu { .. }))
                .count();
            let mut hist: HashMap<&'static str, usize> = HashMap::new();
            for s in &schedule {
                if let Step::Gpu { kernel, .. } = s {
                    *hist.entry(kernel).or_default() += 1;
                }
            }
            let mut by_count: Vec<_> = hist.into_iter().collect();
            by_count.sort_by_key(|&(_, c)| std::cmp::Reverse(c));
            eprintln!(
                "[rlx-vulkan] schedule: {gpu} gpu dispatches, {host} host ops; \
                 cached={cached} ({gpu_segs} gpu submit(s)/run)"
            );
            eprintln!("[rlx-vulkan] dispatch histogram: {by_count:?}");
            let host_steps: Vec<String> = schedule
                .iter()
                .filter_map(|s| match s {
                    Step::Gpu { .. } => None,
                    Step::ActCopy { .. } => Some("ActCopy".to_string()),
                    Step::Host { op, .. } | Step::SpdHost { op, .. } => {
                        Some(format!("{:?}", op.kind()))
                    }
                    Step::ScanHost { .. } => Some("ScanHost".to_string()),
                    Step::HostOp { .. } => Some("HostOp".to_string()),
                    Step::CpuIndexing { .. } => Some("CpuIndexing".to_string()),
                    #[allow(unreachable_patterns)]
                    _ => Some("other".to_string()),
                })
                .collect();
            if !host_steps.is_empty() {
                eprintln!("[rlx-vulkan] host steps: {host_steps:?}");
            }
        }

        Self {
            graph,
            arena,
            schedule,
            deps,
            rng_steps,
            static_once_steps,
            static_once_done: false,
            segments,
            fence,
            readback,
            cached,
            input_ids,
            param_ids,
            packed_bf16_params,
            lane_int_params,
            output_ids,
            output_dtypes,
            desc_pool,
            act_desc_sets,
            rng,
            active_extent: None,
            gpu_handles: HashMap::new(),
            gpu_handle_feeds: HashMap::new(),
            gpu_handle_resident: HashSet::new(),
            kv_row_feeds: HashMap::new(),
        }
    }

    /// Un-arm the static-weight-pack skip: a param write makes every pack that
    /// consumes it stale.
    ///
    /// Without this, `run(); set_param(w, ..); run()` keeps the FIRST run's
    /// fused pack and the consuming GEMM silently computes with the old
    /// weights — no error, just a wrong answer.
    fn invalidate_static_weight_packs(&mut self) {
        self.static_once_done = false;
    }

    /// `(steps marked static-once, skip armed)` — diagnostics for the skip.
    ///
    /// Both halves matter independently: lowering can mark steps while no
    /// executed path ever arms the flag, leaving the optimisation dead. That is
    /// exactly the state `rlx-wgpu` was in, with green re-bind guards.
    pub fn static_once_report(&self) -> (usize, bool) {
        (self.static_once_steps.len(), self.static_once_done)
    }

    pub fn set_param(&mut self, name: &str, data: &[f32]) {
        self.invalidate_static_weight_packs();
        if let Some(&id) = self.param_ids.get(name) {
            self.arena.write_f32(id, data);
        }
    }

    /// Raw-byte param upload (packed weights). The arena is f32-uniform, so
    /// callers should normally use `set_param`; this exists for symmetry.
    pub fn set_param_bytes(&mut self, name: &str, data: &[u8]) {
        self.invalidate_static_weight_packs();
        if let Some(&id) = self.param_ids.get(name) {
            self.arena.write_bytes(id, data);
        }
    }

    /// Whether `name` is a bf16 matmul weight stored PACKED (raw bf16 bytes,
    /// unpacked in the `matmul_bf16` shader). Such a param is fed via
    /// `set_param_bytes` (raw) instead of host-widening to f32.
    pub fn is_packed_bf16_param(&self, name: &str) -> bool {
        self.packed_bf16_params.contains(name)
    }

    /// Whether `name` is an I8/U8 param or input read only through `Cast`s (e.g.
    /// `LowerDynQuantMatMul`'s `Cast(w, F32)`). The cast is a lane copy on the
    /// f32-uniform arena, so such a param must be fed widened to f32 lanes; fed
    /// as packed codes (what quantized kernels read), the cast would
    /// reinterpret four code bytes as one float.
    pub fn is_lane_int_param(&self, name: &str) -> bool {
        self.lane_int_params.contains(name)
    }

    pub fn output_dtypes(&self) -> Vec<DType> {
        self.output_dtypes.clone()
    }

    pub fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.active_extent = extent;
    }

    /// Persistent input buffer for KV-cache style graphs. Writes `data` into the
    /// input's arena slot once; subsequent decode steps reuse it (and, with a
    /// feed wired, update it in place on-device). Returns false if `name` is not
    /// a graph input. Mirrors the rlx-metal handle semantics.
    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        let Some(&id) = self.input_ids.get(name) else {
            return false;
        };
        // A fresh bind re-seeds from host, so it is no longer purely resident.
        self.gpu_handle_resident.remove(name);
        self.arena.write_f32(id, data);
        // Keep a host mirror only until the first in-arena feed makes it resident.
        self.gpu_handles.insert(name.to_string(), data.to_vec());
        true
    }

    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.gpu_handles.contains_key(name)
    }

    pub fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) {
        self.gpu_handle_feeds
            .insert(handle_name.to_string(), output_index);
    }

    /// Register a *row* feed (vs the generic prefix feed): after a decode run,
    /// row `src_row` of output `output_index` is folded into handle
    /// `handle_name`'s input slot at row `dst_row`. For decode graphs that emit
    /// the new K/V token at the last bucket-padded output row (llama32). Driven
    /// explicitly via `feed_kv_row`; does NOT trigger the auto-propagation in
    /// `run_read_outputs`.
    pub fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) {
        self.kv_row_feeds
            .insert(handle_name.to_string(), output_index);
    }

    /// Fold each registered row-feed's new-token row into its resident handle
    /// slot, in-place on the arena (no host round-trip). Call after a
    /// logits-only `run_read_outputs(.., Some(&[0]))`. `row_elems` is kv_dim.
    pub fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) {
        let feeds: Vec<(String, usize)> = self
            .kv_row_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in feeds {
            let Some(&out_id) = self.output_ids.get(out_idx) else {
                continue;
            };
            let Some(&in_id) = self.input_ids.get(name.as_str()) else {
                continue;
            };
            if in_id != out_id {
                self.arena.copy_node_f32_range(
                    in_id,
                    dst_row * row_elems,
                    out_id,
                    src_row * row_elems,
                    row_elems,
                );
            }
            self.gpu_handle_resident.insert(name.clone());
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
    }

    /// Read a handle back to host: from its fed output slot if wired, else the
    /// resident arena slot, else the host mirror. Used on bucket change / sync.
    pub fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        if let Some(&out_idx) = self.gpu_handle_feeds.get(name)
            && let Some(&out_id) = self.output_ids.get(out_idx)
        {
            let n = self.graph.node(out_id).shape.num_elements().unwrap_or(0);
            return Some(self.arena.read_f32(out_id, n));
        }
        if self.gpu_handle_resident.contains(name)
            && let Some(&id) = self.input_ids.get(name)
        {
            let n = self.graph.node(id).shape.num_elements().unwrap_or(0);
            return Some(self.arena.read_f32(id, n));
        }
        self.gpu_handles.get(name).cloned()
    }

    /// Read one row (`row_inner` f32 elements at `row`) from graph output
    /// `out_idx`, directly from the arena. Used by resident KV decode to pull
    /// just the new-token K/V row to the host cache (for bucket transitions)
    /// without a full-output readback.
    pub fn read_output_row(
        &self,
        out_idx: usize,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        let id = *self.output_ids.get(out_idx)?;
        let base = self
            .arena
            .elem_offset(id)
            .wrapping_add((row * row_inner) as u32);
        Some(self.arena.read_f32_at_elem(base, row_inner))
    }

    /// Read one row (`row_inner` f32 elements at `row`) of a named handle,
    /// resolving the slot exactly as [`Self::read_gpu_handle`] does (fed
    /// output slot, else resident arena slot, else host mirror). Row-granular
    /// counterpart used by resident-KV decode at bucket transitions.
    pub fn read_gpu_handle_row(
        &self,
        name: &str,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        if let Some(&out_idx) = self.gpu_handle_feeds.get(name)
            && let Some(&out_id) = self.output_ids.get(out_idx)
        {
            let base = self
                .arena
                .elem_offset(out_id)
                .wrapping_add((row * row_inner) as u32);
            return Some(self.arena.read_f32_at_elem(base, row_inner));
        }
        if self.gpu_handle_resident.contains(name)
            && let Some(&id) = self.input_ids.get(name)
        {
            let base = self
                .arena
                .elem_offset(id)
                .wrapping_add((row * row_inner) as u32);
            return Some(self.arena.read_f32_at_elem(base, row_inner));
        }
        self.gpu_handles.get(name).map(|v| {
            let start = (row * row_inner).min(v.len());
            let end = (start + row_inner).min(v.len());
            v[start..end].to_vec()
        })
    }

    /// Fold each fed output's arena slot back into its handle input slot,
    /// in-place (no host round-trip). The copy length honors `active_extent`
    /// `(actual_rows, upper)` so only the valid prefix (incl. the new token row)
    /// is carried — the rest of the bucket-padded slot stays zero.
    fn propagate_gpu_handle_feeds_in_arena(&mut self) {
        let extent = self.active_extent;
        let feeds: Vec<(String, usize)> = self
            .gpu_handle_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in feeds {
            let Some(&out_id) = self.output_ids.get(out_idx) else {
                continue;
            };
            let Some(&in_id) = self.input_ids.get(name.as_str()) else {
                continue;
            };
            if in_id != out_id {
                let out_elems = self.graph.node(out_id).shape.num_elements().unwrap_or(0);
                let copy_elems = match extent {
                    Some((actual, upper)) if upper > 0 => actual * (out_elems / (upper + 1)).max(1),
                    _ => out_elems,
                };
                self.arena
                    .copy_node_f32_prefix(in_id, out_id, copy_elems.min(out_elems));
            }
            self.gpu_handle_resident.insert(name.clone());
            // Drop the host mirror — the value now lives in the arena.
            self.gpu_handles.insert(name.clone(), Vec::new());
        }
    }

    /// Refresh host mirrors from fed outputs (only when all outputs are read).
    fn refresh_gpu_handles_from_outputs(&mut self) {
        let feeds: Vec<(String, usize)> = self
            .gpu_handle_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in feeds {
            let Some(&out_id) = self.output_ids.get(out_idx) else {
                continue;
            };
            let n = self.graph.node(out_id).shape.num_elements().unwrap_or(0);
            let src = self.arena.read_f32(out_id, n);
            self.gpu_handles.insert(name, src);
        }
    }

    /// Override the RNG policy for in-graph random ops without recompiling.
    ///
    /// The seed is a push constant recorded into the segments' command
    /// buffers, so a change rewrites the random fills' steps and re-records
    /// the segments that hold them. Moving between an on-device stream
    /// (`Philox` / `Zero`) and a host one (`Ort` / `Bnns`) swaps shaders for
    /// host steps and rebuilds the executable around the same arena contents.
    pub fn set_rng(&mut self, rng: RngOptions) {
        let was = std::mem::replace(&mut self.rng, rng);
        if was == rng {
            return;
        }
        if rng_on_device(was) != rng_on_device(rng) {
            let has_rng =
                |n: &rlx_ir::Node| matches!(n.op, Op::RngNormal { .. } | Op::RngUniform { .. });
            if self.graph.nodes().iter().any(has_rng) {
                *self = self.clone_for_cache();
            }
            return;
        }
        // Host streams read `self.rng` when they run.
        for &(i, node) in &self.rng_steps {
            let (new_kernel, seed) = rng_fill(&self.graph.node(node).op, rng);
            let Step::Gpu { kernel, push, .. } = &mut self.schedule[i] else {
                unreachable!("rng step {i} is not a dispatch");
            };
            *kernel = new_kernel;
            push[RNG_SEED_BYTE..RNG_SEED_BYTE + 8].copy_from_slice(&seed.to_le_bytes());
        }
        let dev = vulkan_device().expect("rlx-vulkan: no device");
        let kern = kernels().expect("rlx-vulkan: no kernels");
        for segment in &self.segments {
            if let Segment::Gpu { cmd, steps, .. } = segment
                && self.rng_steps.iter().any(|(i, _)| steps.contains(i))
            {
                // Every run waits for its submits, so the buffer is idle.
                record_dispatches(
                    dev,
                    kern,
                    &self.act_desc_sets,
                    &self.schedule[steps.clone()],
                    &self.deps[steps.clone()],
                    *cmd,
                );
            }
        }
    }

    pub fn rng(&self) -> RngOptions {
        self.rng
    }

    /// Write a packed-byte input (U8/I8 — quantized weight blobs, code
    /// streams) straight into its arena slot.
    ///
    /// `run` only accepts `&[f32]`, so `run_typed` used to widen these to f32
    /// and hand them to `write_f32`. U8/I8 slots are sized at 1 B/elem (see
    /// `Arena::slot_bytes`), and `write_f32` clamps to `cap / 4` — so a 2160
    /// byte blob became 540 f32 lanes written over the first 2160 bytes, and
    /// every consumer decoded the lane bytes as quant codes. Constants already
    /// took the byte path here; inputs did not.
    pub fn write_input_bytes(&self, name: &str, data: &[u8]) -> bool {
        match self.input_ids.get(name) {
            Some(&id) => {
                self.arena.write_bytes(id, data);
                true
            }
            None => false,
        }
    }

    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.run_read_outputs(inputs, None)
    }

    pub fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        // Re-seed any GPU handle that is neither resident in the arena nor about
        // to be overwritten by an explicit input this step (first step after a
        // bind, or a bucket reinstall). Resident handles are skipped — their
        // value already lives in the arena from the previous step's feed.
        for (name, data) in &self.gpu_handles {
            if self.gpu_handle_resident.contains(name) || inputs.iter().any(|(n, _)| n == name) {
                continue;
            }
            if let Some(&id) = self.input_ids.get(name) {
                self.arena.write_f32(id, data);
            }
        }
        // Upload inputs.
        for &(name, data) in inputs {
            if let Some(&id) = self.input_ids.get(name) {
                self.arena.write_f32(id, data);
            }
        }

        // Execute the schedule in segments: runs of consecutive GPU dispatches
        // are submitted together; a host-fallback step flushes the queue, runs
        // on the CPU directly against the host-visible arena, and the next GPU
        // segment picks up its result (HOST_COHERENT memory).
        let dev = vulkan_device().expect("rlx-vulkan: no device");
        let kern = kernels().expect("rlx-vulkan: no kernels");
        let desc_sets = &self.act_desc_sets;
        let layout = kern.pipeline_layout;

        if self.cached {
            // Fast path: each GPU segment is a single submit of its pre-recorded
            // command buffer; host segments run on the CPU between submits. Arena
            // reads/writes are `&self` (interior mutability via the mapped ptr),
            // so the whole loop borrows `self` immutably.
            let nseg = self.segments.len();
            let mut readback_ran = false;
            // `RLX_VULKAN_PROFILE=1`: wall time per kernel (one dispatch per
            // segment, so each submit-and-wait times exactly one kernel).
            let mut profile: Option<HashMap<&'static str, (f64, usize)>> =
                rlx_ir::env::flag("RLX_VULKAN_PROFILE").then(HashMap::new);
            for si in 0..nseg {
                match &self.segments[si] {
                    Segment::Gpu { cmd, label, .. } => {
                        let cmd = *cmd;
                        let t0 = profile.as_ref().map(|_| std::time::Instant::now());
                        match self.readback.as_ref().filter(|_| {
                            si + 1 == nseg
                                && self.gpu_handle_feeds.is_empty()
                                && self.kv_row_feeds.is_empty()
                        }) {
                            Some(rb) => {
                                dev.submit_recorded_wait_many(&[cmd, rb.cmd], self.fence);
                                readback_ran = true;
                            }
                            None => dev.submit_recorded_wait(cmd, self.fence),
                        }
                        if let (Some(p), Some(t0)) = (profile.as_mut(), t0) {
                            let e = p.entry(*label).or_insert((0.0, 0));
                            e.0 += t0.elapsed().as_secs_f64();
                            e.1 += 1;
                        }
                        // Discrete GPUs + host ConvTranspose: make shader
                        // writes visible before the CPU reads the arena.
                        self.arena.sync_host_after_gpu();
                    }
                    Segment::ActCopy {
                        src_byte,
                        dst_byte,
                        bytes,
                    } => {
                        self.arena.copy_bytes_range(*src_byte, *dst_byte, *bytes);
                        self.arena.sync_gpu_after_host();
                    }
                    Segment::Host {
                        op,
                        out,
                        out_shape,
                        inputs: in_ids,
                    } => {
                        let in_specs: Vec<(rlx_ir::Shape, crate::host::HostBuf)> = in_ids
                            .iter()
                            .map(|&id| {
                                let sh = self.graph.node(id).shape.clone();
                                let nn = sh.num_elements().unwrap_or(0);
                                let buf = if matches!(sh.dtype(), DType::U8 | DType::I8) {
                                    crate::host::HostBuf::Bytes(self.arena.read_bytes(id, nn))
                                } else {
                                    crate::host::HostBuf::F32(self.arena.read_f32(id, nn))
                                };
                                (sh, buf)
                            })
                            .collect();
                        let ev = crate::host::eval_full(op, out_shape, &in_specs, self.rng);
                        match ev.out {
                            crate::host::HostOut::F32(v) => self.arena.write_f32(*out, &v),
                            crate::host::HostOut::Bytes(b) => self.arena.write_bytes(*out, &b),
                        }
                        // Operands the op rewrote in place (RNN `carry` state)
                        // live in `eval`'s private arena until copied back.
                        for (i, buf) in ev.inplace {
                            let id = in_ids[i];
                            match buf {
                                crate::host::HostOut::F32(v) => self.arena.write_f32(id, &v),
                                crate::host::HostOut::Bytes(b) => self.arena.write_bytes(id, &b),
                            }
                        }
                        self.arena.sync_gpu_after_host();
                    }
                    Segment::SpdHost {
                        op,
                        out,
                        out_shape,
                        inputs: in_ids,
                    } => {
                        self.run_spd_host(op, *out, out_shape, in_ids);
                        self.arena.sync_gpu_after_host();
                    }
                    Segment::ScanHost { desc } => {
                        let mut a = VulkanArena { arena: &self.arena };
                        if self.arena.is_sharded() {
                            rlx_gpu_host::run_scan_span(&mut a, desc.clone());
                        } else {
                            unsafe {
                                rlx_cpu::rlx_execute_scan_on_bytes!(self.arena.mapped_ptr(), desc);
                            }
                            self.arena.sync_gpu_after_host();
                        }
                    }
                    Segment::HostOp { desc } => {
                        let mut a = VulkanArena { arena: &self.arena };
                        if self.arena.is_sharded() {
                            rlx_gpu_host::run_host_op_packed(&mut a, desc);
                        } else {
                            unsafe {
                                rlx_cpu::rlx_execute_host_op_on_bytes!(
                                    self.arena.mapped_ptr(),
                                    desc
                                );
                            }
                            self.arena.sync_gpu_after_host();
                        }
                    }
                    Segment::CpuIndexing { thunk } => {
                        // Always stage via DeviceArena: sharded arenas SIGSEGV
                        // if we pass shard-0 `mapped_ptr()` alone (KittenTTS
                        // wave≥64k). Unsharded is a cheap in-process memcpy.
                        let mut a = VulkanArena { arena: &self.arena };
                        rlx_gpu_host::run_indexing(&mut a, 0, thunk, usize::MAX);
                    }
                }
            }
            if let Some(p) = profile {
                let mut rows: Vec<_> = p.into_iter().collect();
                rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                let total: f64 = rows.iter().map(|r| r.1.0).sum();
                eprintln!("[vulkan-profile] {:.1} ms across kernels:", total * 1e3);
                for (k, (t, n)) in rows.iter().take(12) {
                    eprintln!("  {k:<28} {:8.1} ms  ({n} dispatches)", t * 1e3);
                }
            }
            // Fall through to the feed/readback tail below.
            if let Some(rb) = self.readback.as_mut() {
                rb.fresh = readback_ran;
            }
            return self.finish_run(read_indices);
        }

        let n = self.schedule.len();
        let mut i = 0;
        while i < n {
            if let Step::ActCopy {
                src_byte,
                dst_byte,
                bytes,
            } = &self.schedule[i]
            {
                self.arena.copy_bytes_range(*src_byte, *dst_byte, *bytes);
                self.arena.sync_gpu_after_host();
                i += 1;
                continue;
            }
            let start = i;
            while i < n && matches!(self.schedule[i], Step::Gpu { .. }) {
                i += 1;
            }
            if i > start {
                // Static weight packs (the fused QKV / gate+up `Concat` over
                // `Param`s) are invariant across runs. Unlike the other
                // backends there is no per-step loop to `continue` — steps are
                // batched into ONE command buffer here — so the skip filters
                // them out of the batch instead. A batch that ends up empty is
                // not submitted at all.
                let skipping = self.static_once_done
                    && rlx_opt::memory::static_weight_pack_skip_enabled()
                    && !self.static_once_steps.is_empty();
                let gpu: Vec<Step> = (start..i)
                    .filter(|j| !(skipping && self.static_once_steps.contains(j)))
                    .map(|j| self.schedule[j].clone())
                    .collect();
                if gpu.is_empty() {
                    continue;
                }
                // Bounded submissions, as `record_segments` makes them.
                let mut bounds = vec![0];
                while *bounds.last().unwrap() < gpu.len() {
                    let at = *bounds.last().unwrap();
                    bounds.push(segment_end(&gpu, at, gpu.len()));
                }
                for gpu in bounds.windows(2).map(|w| &gpu[w[0]..w[1]]) {
                    dev.submit_and_wait(|cmd| unsafe {
                        let barrier = vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            );
                        for (j, step) in gpu.iter().enumerate() {
                            if let Step::Gpu {
                                kernel,
                                push,
                                groups,
                                act_shard,
                            } = step
                            {
                                let desc_set = desc_sets
                                    .get(*act_shard as usize)
                                    .copied()
                                    .unwrap_or(desc_sets[0]);
                                dev.device.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    layout,
                                    0,
                                    &[desc_set],
                                    &[],
                                );
                                let pipeline = kern.pipeline(kernel);
                                dev.device.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    pipeline,
                                );
                                dev.device.cmd_push_constants(
                                    cmd,
                                    layout,
                                    vk::ShaderStageFlags::COMPUTE,
                                    0,
                                    push,
                                );
                                dev.device.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
                                if j + 1 < gpu.len() {
                                    dev.device.cmd_pipeline_barrier(
                                        cmd,
                                        vk::PipelineStageFlags::COMPUTE_SHADER,
                                        vk::PipelineStageFlags::COMPUTE_SHADER,
                                        vk::DependencyFlags::empty(),
                                        &[barrier],
                                        &[],
                                        &[],
                                    );
                                }
                            }
                        }
                    });
                }
                self.arena.sync_host_after_gpu();
            }
            // A copy right after GPU work (`Op::KvAppend` writing a computed
            // row) is the loop head's to run: consuming it here skipped it,
            // and the cache kept its old row.
            if i < n && !matches!(self.schedule[i], Step::ActCopy { .. }) {
                match self.schedule[i].clone() {
                    Step::ActCopy { .. } => {}
                    Step::Host {
                        op,
                        out,
                        out_shape,
                        inputs: in_ids,
                    } => {
                        let in_specs: Vec<(rlx_ir::Shape, crate::host::HostBuf)> = in_ids
                            .iter()
                            .map(|&id| {
                                let sh = self.graph.node(id).shape.clone();
                                let nn = sh.num_elements().unwrap_or(0);
                                // Packed quant weights (U8/I8) are read as raw bytes;
                                // everything else is f32 from the uniform arena.
                                let buf = if matches!(sh.dtype(), DType::U8 | DType::I8) {
                                    crate::host::HostBuf::Bytes(self.arena.read_bytes(id, nn))
                                } else {
                                    crate::host::HostBuf::F32(self.arena.read_f32(id, nn))
                                };
                                (sh, buf)
                            })
                            .collect();
                        let ev = crate::host::eval_full(&op, &out_shape, &in_specs, self.rng);
                        match ev.out {
                            crate::host::HostOut::F32(v) => self.arena.write_f32(out, &v),
                            crate::host::HostOut::Bytes(b) => self.arena.write_bytes(out, &b),
                        }
                        // Same in-place writeback as the segmented path above.
                        for (i, buf) in ev.inplace {
                            let id = in_ids[i];
                            match buf {
                                crate::host::HostOut::F32(v) => self.arena.write_f32(id, &v),
                                crate::host::HostOut::Bytes(b) => self.arena.write_bytes(id, &b),
                            }
                        }
                        self.arena.sync_gpu_after_host();
                    }
                    Step::SpdHost {
                        op,
                        out,
                        out_shape,
                        inputs: in_ids,
                    } => {
                        self.run_spd_host(&op, out, &out_shape, &in_ids);
                        self.arena.sync_gpu_after_host();
                    }
                    Step::ScanHost { desc } => {
                        let mut a = VulkanArena { arena: &self.arena };
                        if self.arena.is_sharded() {
                            rlx_gpu_host::run_scan_span(&mut a, desc.clone());
                        } else {
                            unsafe {
                                rlx_cpu::rlx_execute_scan_on_bytes!(self.arena.mapped_ptr(), &desc);
                            }
                            self.arena.sync_gpu_after_host();
                        }
                    }
                    Step::HostOp { desc } => {
                        let mut a = VulkanArena { arena: &self.arena };
                        if self.arena.is_sharded() {
                            rlx_gpu_host::run_host_op_packed(&mut a, &desc);
                        } else {
                            unsafe {
                                rlx_cpu::rlx_execute_host_op_on_bytes!(
                                    self.arena.mapped_ptr(),
                                    &desc
                                );
                            }
                            self.arena.sync_gpu_after_host();
                        }
                    }
                    Step::CpuIndexing { thunk } => {
                        let mut a = VulkanArena { arena: &self.arena };
                        rlx_gpu_host::run_indexing(&mut a, 0, &thunk, usize::MAX);
                    }
                    Step::Gpu { .. } => {}
                }
                i += 1;
            }
        }

        self.finish_run(read_indices)
    }

    /// Evaluate one SPD-manifold op (BiMap / ReEig / … + backwards) on the CPU
    /// reference against the mapped arena. Reads each operand as f32, hands the
    /// f32 buffers + declared shapes to [`crate::spd::eval`] (which widens to
    /// F64, calls `rlx_cpu::spd`, and narrows back), then writes the f32 result
    /// into the output slot. The queue is idle here (this runs between GPU
    /// segments), and the arena is HOST_COHERENT, so the plain mapped I/O is
    /// visible to the next dispatch.
    fn run_spd_host(&self, op: &Op, out: NodeId, out_shape: &rlx_ir::Shape, in_ids: &[NodeId]) {
        let inputs: Vec<(rlx_ir::Shape, Vec<f32>)> = in_ids
            .iter()
            .map(|&id| {
                let sh = self.graph.node(id).shape.clone();
                let nn = sh.num_elements().unwrap_or(0);
                (sh, self.arena.read_f32(id, nn))
            })
            .collect();
        let y = crate::spd::eval(op, out_shape, &inputs);
        self.arena.write_f32(out, &y);
    }

    /// Shared post-execution tail for both the cached and legacy run paths: fold
    /// fed outputs (new-token K/V) back into their handle input slots in-place on
    /// the arena — the queue is idle here so the mapped memory is coherent. When
    /// all outputs are read back, also refresh host mirrors; for logits-only
    /// decode (`read_indices == Some([0])`) the K/V never leaves the arena, which
    /// is the whole point. Then read the requested outputs.
    /// Arm the static-weight-pack skip: the schedule has run, so every pack has
    /// been materialised and later runs may skip re-recording it.
    ///
    /// Called from `finish_run`, which every dispatch path funnels through, so
    /// the skip cannot end up armed on one route and dead on another — the
    /// defect that left `rlx-wgpu`'s equivalent silently doing nothing.
    fn finish_run(&mut self, read_indices: Option<&[usize]>) -> Vec<Vec<f32>> {
        if rlx_opt::memory::static_weight_pack_skip_enabled()
            && !self.static_once_done
            && !self.static_once_steps.is_empty()
        {
            self.static_once_done = true;
        }
        // Last GPU segment may have left the host mapping stale.
        self.arena.sync_host_after_gpu();
        if !self.gpu_handle_feeds.is_empty() {
            self.propagate_gpu_handle_feeds_in_arena();
            if read_indices.is_none() {
                self.refresh_gpu_handles_from_outputs();
            }
        }

        let want: Vec<usize> = match read_indices {
            Some(ix) => ix.to_vec(),
            None => (0..self.output_ids.len()).collect(),
        };
        // NaN/Inf output-boundary scan (RLX_DEBUG_NANS). GPU segments are
        // pre-recorded command buffers with no per-op host boundary; the arena
        // is HOST_COHERENT so reading outputs back is free. Scan them here and
        // point provenance at the offending output node. Host-fallback ops that
        // run on the CPU can be localized per-op by replaying on the CPU backend.
        let scanner = rlx_ir::numeric_check::DebugScanner::from_env("vulkan");
        // Full-graph culprit scan: read EVERY node's slot (the arena is
        // HOST_COHERENT and has no slot reuse) with its real operands, so the
        // first node whose output is non-finite while its inputs are finite is
        // the true source (Inf as well as NaN). The default output-only scan
        // passes empty inputs, mislabelling every non-finite output a "culprit".
        if scanner.enabled() && rlx_ir::env::var("RLX_VULKAN_SCAN_ALL").is_some() {
            for node in self.graph.nodes() {
                let id = node.id;
                let n = node.shape.num_elements().unwrap_or(0);
                if n == 0 || !self.arena.has(id) {
                    continue;
                }
                let out = self.arena.read_f32(id, n);
                let ins: Vec<(NodeId, Vec<f32>)> = node
                    .inputs
                    .iter()
                    .filter_map(|&inp| {
                        let m = self.graph.node(inp).shape.num_elements().unwrap_or(0);
                        if m == 0 || !self.arena.has(inp) {
                            return None;
                        }
                        Some((inp, self.arena.read_f32(inp, m)))
                    })
                    .collect();
                let refs: Vec<(NodeId, &[f32])> =
                    ins.iter().map(|(i, b)| (*i, b.as_slice())).collect();
                if scanner.check(&self.graph, id, &out, &refs).is_some() {
                    break;
                }
            }
        }
        // Lane count, not element count: a complex output occupies 2 (C64)
        // / 4 (C128) f32 lanes per element, so reading `num_elements`
        // would truncate the readback to the real parts (and a slot-sizing
        // regression would surface here as a short buffer). Every other
        // dtype is one lane per element, so this is `num_elements` there.
        let want_idx: Vec<usize> = want
            .iter()
            .copied()
            .filter(|&i| i < self.output_ids.len())
            .collect();
        let reads: Vec<(NodeId, usize)> = want
            .into_iter()
            .filter_map(|i| {
                let id = *self.output_ids.get(i)?;
                Some((id, arena_lane_count(&self.graph.node(id).shape)))
            })
            .collect();
        // Copied with the last segment's submit, or one staged copy for all
        // of them (see `Arena::read_f32_many`).
        let pre = self.readback.as_mut().filter(|rb| rb.fresh).map(|rb| {
            rb.fresh = false;
            (rb.base, &rb.slots)
        });
        let bufs = match pre {
            Some((base, slots)) => want_idx
                .iter()
                .map(|&i| {
                    let (off, n) = slots[i];
                    let mut out = vec![0.0f32; n];
                    // SAFETY: staging holds every output at `slots`, written by
                    // the readback that ran with this run's last submit.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (base + off) as *const f32,
                            out.as_mut_ptr(),
                            n,
                        );
                    }
                    out
                })
                .collect(),
            None => self.arena.read_f32_many(&reads),
        };
        if scanner.enabled() {
            for (&(id, _), buf) in reads.iter().zip(&bufs) {
                scanner.check(&self.graph, id, buf, &[]);
            }
        }
        bufs
    }

    /// Deep copy for `clone_box`: fresh arena/descriptors with the same params
    /// and constants already resident.
    pub fn clone_for_cache(&self) -> Self {
        let mut twin = Self::build(self.graph.clone(), self.rng);
        twin.active_extent = self.active_extent;
        // Copy the whole arena (params + constants, plus any resident K/V)
        // byte-for-byte, then carry the GPU-handle bookkeeping so the twin keeps
        // feeding/resident semantics identical to the source.
        self.arena.copy_into(&twin.arena);
        twin.gpu_handles = self.gpu_handles.clone();
        twin.gpu_handle_feeds = self.gpu_handle_feeds.clone();
        twin.gpu_handle_resident = self.gpu_handle_resident.clone();
        twin.kv_row_feeds = self.kv_row_feeds.clone();
        twin
    }
}

impl Drop for VulkanExecutable {
    fn drop(&mut self) {
        if let Some(dev) = vulkan_device() {
            // Free the pre-recorded command buffers and the reusable fence
            // before tearing down the pool they came from.
            let cmds: Vec<vk::CommandBuffer> = self
                .segments
                .iter()
                .filter_map(|s| match s {
                    Segment::Gpu { cmd, .. } => Some(*cmd),
                    Segment::Host { .. }
                    | Segment::SpdHost { .. }
                    | Segment::ScanHost { .. }
                    | Segment::HostOp { .. }
                    | Segment::CpuIndexing { .. }
                    | Segment::ActCopy { .. } => None,
                })
                .collect();
            if !cmds.is_empty() {
                dev.free_cmds(&cmds);
            }
            if let Some(rb) = self.readback.take() {
                dev.free_cmds(&[rb.cmd]);
            }
            if self.fence != vk::Fence::null() {
                dev.destroy_fence(self.fence);
            }
            unsafe {
                dev.device.destroy_descriptor_pool(self.desc_pool, None);
            }
        }
    }
}

/// Pre-record the static schedule into reusable command buffers. The schedule is
/// partitioned into maximal runs of consecutive GPU dispatches; each run is
/// recorded once into a primary command buffer that is resubmitted unchanged
/// every `run`. Host-fallback ops become `Segment::Host` markers, executed on the
/// CPU between GPU submits. Recorded WITHOUT `ONE_TIME_SUBMIT` so the buffers can
/// be resubmitted.
///
/// Barriers are placed only where a real memory hazard exists (per `deps`): a
/// dispatch that reads/writes a slot touched since the last barrier flushes with
/// one global shader-memory barrier, which both lets the driver overlap
/// independent dispatches and — decisively on MoltenVK, where each barrier forces
/// a Metal compute-encoder restart — slashes the barrier count for the typical
/// MLP/CNN graph (most of whose 100+ dispatches are independent elementwise/shape
/// glue). `RLX_VULKAN_FULLBARRIER=1` restores a barrier between every pair
/// (conservative fallback); `RLX_VULKAN_NOBARRIER=1` drops them all (unsafe —
/// diagnostic only).
/// Record [`Readback`]: wait for compute, copy every graph output's slot into
/// a host-cached staging buffer, make it visible to the host. `None` when an
/// output has no activation slot (a weight-buffer node, a view).
fn record_readback(
    dev: &crate::device::VulkanDevice,
    arena: &mut Arena,
    graph: &Graph,
) -> Option<Readback> {
    let mut slots = Vec::with_capacity(graph.outputs.len());
    let mut regions = Vec::with_capacity(graph.outputs.len());
    let mut cursor = 0usize;
    for &id in &graph.outputs {
        let src = arena.act_byte_offset(id)?;
        let n = arena_lane_count(&graph.node(id).shape).min(arena.slot_elems(id));
        let bytes = (n * 4).max(4);
        regions.push(vk::BufferCopy {
            src_offset: src as u64,
            dst_offset: cursor as u64,
            size: bytes as u64,
        });
        slots.push((cursor, n));
        cursor += bytes.div_ceil(16) * 16;
    }
    let (dst, base) = arena.out_staging(cursor);
    let src = arena.buffer;
    let cmd = dev.alloc_primary_cmd();
    unsafe {
        dev.device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .expect("vk begin cmd");
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        dev.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[before],
            &[],
            &[],
        );
        dev.device.cmd_copy_buffer(cmd, src, dst, &regions);
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        dev.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[after],
            &[],
            &[],
        );
        dev.device.end_command_buffer(cmd).expect("vk end cmd");
    }
    Some(Readback {
        cmd,
        base: base as usize,
        slots,
        fresh: false,
    })
}

/// Record a run of dispatches into `cmd`, replacing what it held (the pool
/// allows resetting single buffers). `deps` is the run's part of the schedule's.
fn record_dispatches(
    dev: &crate::device::VulkanDevice,
    kern: &crate::kernels::Kernels,
    act_desc_sets: &[vk::DescriptorSet],
    run: &[Step],
    run_deps: &[StepDep],
    cmd: vk::CommandBuffer,
) {
    let layout = kern.pipeline_layout;
    let no_barrier = rlx_ir::env::var("RLX_VULKAN_NOBARRIER").as_deref() == Some("1");
    let full_barrier = rlx_ir::env::var("RLX_VULKAN_FULLBARRIER").as_deref() == Some("1");
    unsafe {
        dev.device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .expect("vk begin cmd");
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        let mut wrote: Vec<SlotSpan> = Vec::new();
        let mut read: Vec<SlotSpan> = Vec::new();
        for (j, step) in run.iter().enumerate() {
            if let Step::Gpu {
                kernel,
                push,
                groups,
                act_shard,
            } = step
            {
                let dep = &run_deps[j];
                let raw = dep
                    .reads
                    .iter()
                    .any(|r| wrote.iter().any(|w| r.overlaps(*w)));
                let waw = wrote.iter().any(|w| dep.write.overlaps(*w));
                let war = read.iter().any(|r| dep.write.overlaps(*r));
                let hazard = raw || waw || war;
                let emit_barrier = j > 0 && !no_barrier && (full_barrier || hazard);
                if emit_barrier {
                    dev.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                    wrote.clear();
                    read.clear();
                }
                let desc_set = act_desc_sets
                    .get(*act_shard as usize)
                    .copied()
                    .unwrap_or(act_desc_sets[0]);
                dev.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[desc_set],
                    &[],
                );
                let pipeline = kern.pipeline(kernel);
                dev.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.device
                    .cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
                dev.device.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
                if dep.write.len > 0 {
                    wrote.push(dep.write);
                }
                for &r in &dep.reads {
                    if r.len > 0 {
                        read.push(r);
                    }
                }
            }
        }
        dev.device.end_command_buffer(cmd).expect("vk end cmd");
    }
}

fn record_segments(
    dev: &crate::device::VulkanDevice,
    kern: &crate::kernels::Kernels,
    act_desc_sets: &[vk::DescriptorSet],
    schedule: &[Step],
    deps: &[StepDep],
) -> Vec<Segment> {
    let mut segments = Vec::new();
    let n = schedule.len();
    let mut i = 0;
    while i < n {
        if matches!(schedule[i], Step::ActCopy { .. }) {
            if let Step::ActCopy {
                src_byte,
                dst_byte,
                bytes,
            } = &schedule[i]
            {
                segments.push(Segment::ActCopy {
                    src_byte: *src_byte,
                    dst_byte: *dst_byte,
                    bytes: *bytes,
                });
            }
            i += 1;
            continue;
        }
        let start = i;
        while i < n && matches!(schedule[i], Step::Gpu { .. }) {
            i += 1;
        }
        let mut chunk_start = start;
        while chunk_start < i {
            let chunk_end = segment_end(schedule, chunk_start, i);
            let run = &schedule[chunk_start..chunk_end];
            let label = match run.first() {
                Some(Step::Gpu { kernel, .. }) => *kernel,
                _ => "",
            };
            let run_deps = &deps[chunk_start..chunk_end];
            let cmd = dev.alloc_primary_cmd();
            record_dispatches(dev, kern, act_desc_sets, run, run_deps, cmd);
            segments.push(Segment::Gpu {
                cmd,
                label,
                steps: chunk_start..chunk_end,
            });
            chunk_start = chunk_end;
        }
        // A copy right after GPU work is the loop head's (its segment and its
        // dep): consuming it here dropped `Op::KvAppend`'s row write and set
        // every later step's barrier info off by one.
        if i < n && !matches!(schedule[i], Step::ActCopy { .. }) {
            match &schedule[i] {
                Step::ActCopy { .. } => {}
                Step::Host {
                    op,
                    out,
                    out_shape,
                    inputs,
                } => segments.push(Segment::Host {
                    op: op.clone(),
                    out: *out,
                    out_shape: out_shape.clone(),
                    inputs: inputs.clone(),
                }),
                Step::SpdHost {
                    op,
                    out,
                    out_shape,
                    inputs,
                } => segments.push(Segment::SpdHost {
                    op: op.clone(),
                    out: *out,
                    out_shape: out_shape.clone(),
                    inputs: inputs.clone(),
                }),
                Step::ScanHost { desc } => segments.push(Segment::ScanHost { desc: desc.clone() }),
                Step::HostOp { desc } => segments.push(Segment::HostOp { desc: desc.clone() }),
                Step::CpuIndexing { thunk } => segments.push(Segment::CpuIndexing {
                    thunk: thunk.clone(),
                }),
                Step::Gpu { .. } => {}
            }
            i += 1;
        }
    }
    segments
}

/// Widen a constant byte blob (any IR dtype) to f32 for the f32-uniform arena.
fn widen_const_to_f32(data: &[u8], dt: DType) -> Vec<f32> {
    match dt {
        DType::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        DType::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        DType::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        DType::F64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
            .collect(),
        DType::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
            .collect(),
        DType::I32 | DType::U32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
            .collect(),
        DType::I16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
            .collect(),
        DType::I8 => data.iter().map(|&b| b as i8 as f32).collect(),
        DType::U8 | DType::Bool => data.iter().map(|&b| b as f32).collect(),
        // C64 = 2 interleaved f32 lanes `[re, im]`; the host already stores it as
        // f32 pairs, so widening is a pure reinterpret (N complex → 2N lanes).
        DType::C64 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        // C128 = 4 f32 lanes df64 `[re_hi, re_lo, im_hi, im_lo]`, host-stored as
        // 2×f64 (16 B/elem). This is the df64 SPLIT boundary: each f64 `v` →
        // `hi=(f32)v` + `lo=(f32)(v-(f64)hi)`, so `(f64)hi+(f64)lo` reconstructs
        // `v` to double precision. Bit-identical to the shared
        // `rlx_runtime::backend::widen_bytes_to_f32` (the CPU↔GPU boundary the
        // complex-cast kernels round-trip against).
        DType::C128 => {
            let split = |v: f64| -> [f32; 2] {
                let hi = v as f32;
                let lo = (v - hi as f64) as f32;
                [hi, lo]
            };
            let mut out = Vec::with_capacity((data.len() / 16) * 4);
            for elem in data.as_chunks::<16>().0 {
                let re = f64::from_le_bytes(elem[0..8].try_into().unwrap());
                let im = f64::from_le_bytes(elem[8..16].try_into().unwrap());
                out.extend_from_slice(&split(re));
                out.extend_from_slice(&split(im));
            }
            out
        }
    }
}

// ── schedule construction ──────────────────────────────────────────────────

/// Per-GPU-op activation shard binding + cross-shard staging (mirrors rlx-wgpu).
struct ActBinder {
    bind_shard: u32,
    bind_base: usize,
    scratch: usize,
    begun: bool,
    pending_copies: Vec<(usize, usize, usize)>,
}

impl ActBinder {
    fn new() -> Self {
        Self {
            bind_shard: 0,
            bind_base: 0,
            scratch: 0,
            begun: false,
            pending_copies: Vec::new(),
        }
    }

    fn drain_copies(&mut self, steps: &mut Vec<Step>, deps: &mut Vec<StepDep>) {
        for (src_byte, dst_byte, bytes) in self.pending_copies.drain(..) {
            steps.push(Step::ActCopy {
                src_byte,
                dst_byte,
                bytes,
            });
            deps.push(StepDep::default());
        }
    }

    fn reset_op(&mut self) {
        self.bind_shard = 0;
        self.bind_base = 0;
        self.scratch = 0;
        self.begun = false;
        self.pending_copies.clear();
    }

    fn act_shard(&self) -> u32 {
        self.bind_shard
    }

    fn begin_op(&mut self, arena: &Arena, act_ids: &[NodeId]) {
        if !arena.is_sharded() {
            self.bind_shard = 0;
            self.begun = true;
            return;
        }
        let s = arena.shard_size;
        let pick = act_ids
            .iter()
            .find(|&&id| !arena.is_weight_node(id))
            .map(|&id| arena.byte_offset(id))
            .unwrap_or(0);
        self.bind_shard = (pick / s) as u32;
        self.bind_base = self.bind_shard as usize * s;
        self.scratch = arena.shard_stage_off(pick);
        self.begun = true;
    }

    fn off(&mut self, arena: &Arena, id: NodeId) -> u32 {
        let raw = arena.elem_offset(id);
        if is_weight_elem(raw) {
            return raw;
        }
        if !arena.is_sharded() {
            return raw;
        }
        if !self.begun {
            self.begin_op(arena, &[id]);
        }
        let byte = arena.byte_offset(id);
        let len = arena.byte_len(id).max(4);
        let s = arena.shard_size;
        let end = byte.saturating_add(len);
        let shard_lo = byte / s;
        let shard_hi = end.saturating_sub(1) / s;
        if shard_lo == self.bind_shard as usize && shard_hi == self.bind_shard as usize {
            let rebase_elem = (self.bind_base / 4) as u32;
            return raw_elem_off(raw).saturating_sub(rebase_elem);
        }
        self.stage_activation(arena, id, byte, len)
    }

    fn stage_activation(&mut self, arena: &Arena, id: NodeId, byte: usize, len: usize) -> u32 {
        let reserve = shard_stage_reserve();
        if len > reserve {
            eprintln!(
                "[rlx-vulkan] cross-shard staging: tensor {id:?} is {len} bytes \
                 (>{reserve} reserve); cannot run this op on sharded arena"
            );
            panic!(
                "rlx-vulkan: cannot stage {len} bytes for {id:?} across activation shards \
                 (reserve {reserve})"
            );
        }
        let stage_begin = arena.shard_stage_off(self.bind_base);
        let stage_end = stage_begin.saturating_add(reserve);
        let aligned = len.div_ceil(256) * 256;
        // The operands staged for one op must all fit: wrapping around would
        // overwrite an operand staged earlier for the same dispatch.
        if self.scratch.saturating_add(aligned) > stage_end {
            panic!(
                "rlx-vulkan: staging {len} bytes for {id:?} overflows the {reserve}-byte \
                 cross-shard stage reserve (operands of one op staged together)"
            );
        }
        let dst = self.scratch;
        self.scratch = self.scratch.saturating_add(aligned);
        self.pending_copies.push((byte, dst, len));
        ((dst.saturating_sub(self.bind_base)) / 4) as u32
    }
}

/// Half-open arena span `[start, start+len)` in f32 elements.
#[derive(Clone, Copy, Debug, Default)]
struct SlotSpan {
    start: u32,
    len: u32,
}

impl SlotSpan {
    fn overlaps(self, other: SlotSpan) -> bool {
        let self_w = is_weight_elem(self.start);
        let other_w = is_weight_elem(other.start);
        if self_w != other_w {
            return false;
        }
        let a = crate::buffer::raw_elem_off(self.start);
        let b = crate::buffer::raw_elem_off(other.start);
        self.len > 0
            && other.len > 0
            && a < b.saturating_add(other.len)
            && b < a.saturating_add(self.len)
    }
}

/// Per-GPU-step memory footprint, used to place barriers only where a real data
/// hazard exists. Arena slots are assigned by liveness reuse (`plan_memory_f32_uniform`),
/// so distinct nodes may share storage across non-overlapping lifetimes, and a
/// free-list pack can place a later tensor inside a previously larger span.
/// Hazards therefore compare **byte/element ranges**, not base offsets alone —
/// base-only tracking misses RAW/WAR when spans overlap without sharing a start.
#[derive(Clone, Default)]
struct StepDep {
    reads: Vec<SlotSpan>,
    write: SlotSpan,
}

/// Whether `rng`'s stream has a shader; the other streams are host steps.
fn rng_on_device(rng: RngOptions) -> bool {
    use rlx_ir::RngBackend::{Philox, Zero};
    matches!(rng.backend, Philox | Zero)
}

/// Byte offset of the 64-bit seed in the `rng_*` shaders' push block, after
/// `n`, `out_off`, `mean` / `low` and `scale` / `high`.
const RNG_SEED_BYTE: usize = 16;

/// The shader and seed that fill `op`'s output under an on-device stream.
fn rng_fill(op: &Op, rng: RngOptions) -> (&'static str, u64) {
    let (kernel, key) = match op {
        Op::RngNormal { key, .. } => ("rng_normal_philox", *key),
        Op::RngUniform { key, .. } => ("rng_uniform_philox", *key),
        other => unreachable!("{:?} is not a random fill", other.kind()),
    };
    if rng.backend == rlx_ir::RngBackend::Zero {
        return ("rng_fill_zero", 0);
    }
    (kernel, rlx_ir::combine_seed(rng.seed, key))
}

fn push_gpu_step(
    binder: &mut ActBinder,
    steps: &mut Vec<Step>,
    deps: &mut Vec<StepDep>,
    kernel: &'static str,
    push: Vec<u8>,
    groups: (u32, u32, u32),
) {
    binder.drain_copies(steps, deps);
    steps.push(Step::Gpu {
        kernel,
        push,
        groups,
        act_shard: binder.act_shard(),
    });
}

/// Build the dispatch schedule plus, in lockstep, the per-step dependency info
/// (`StepDep`) that [`record_segments`] uses to elide redundant barriers. Each
/// graph node contributes its node-level footprint to every `Step` it emits
/// (most nodes emit one; `Concat` emits one per input — conservatively sharing
/// the node footprint, which over-serializes only a concat's own sub-copies).
/// Lower the graph to a step list.
///
/// The third return is the set of step indices that materialise a **static
/// weight pack** — a `Concat` over `Param`s, i.e. the fused QKV / gate+up
/// weights the matmul-fusion passes build. Their value is fixed once params are
/// bound, so the runner replays them on the first `run()` and skips them after;
/// on a Llama decode those packs are ~48% of all DRAM traffic (measured on
/// Metal), and rebuilding a constant every token is pure waste.
///
/// The fourth lists the on-device random fills as (step, node).
fn build_schedule(
    graph: &Graph,
    arena: &Arena,
    rng: RngOptions,
    attn_scratch: Option<SlotSpan>,
    fold_meta: Option<SlotSpan>,
) -> (
    Vec<Step>,
    Vec<StepDep>,
    std::collections::HashSet<usize>,
    Vec<(usize, NodeId)>,
) {
    let mut steps = Vec::new();
    let mut deps: Vec<StepDep> = Vec::new();
    // Both conditions are required, same as Metal / wgpu / CUDA / ROCm:
    //   1. the planner's OWN `is_static_weight_tensor`, so this can never arm a
    //      skip for a pack `plan_memory` did not pin to graph end, and
    //   2. arena-slot exclusivity — a pin is not a guarantee, and where it
    //      failed the slot is liveness-reused, so a skipped pack would read
    //      bytes some later node clobbered.
    let mut static_weight_memo: std::collections::HashMap<rlx_ir::NodeId, bool> =
        std::collections::HashMap::new();
    let offset_owner_count: std::collections::HashMap<usize, usize> = {
        let mut m = std::collections::HashMap::new();
        for n in graph.nodes() {
            if rlx_opt::memory::is_pure_view(graph, n) || !arena.has(n.id) {
                continue;
            }
            *m.entry(arena.byte_offset(n.id)).or_insert(0usize) += 1;
        }
        m
    };
    let mut static_once_steps: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut rng_steps: Vec<(usize, NodeId)> = Vec::new();
    let mut binder = ActBinder::new();
    let kv_folds = kv_concat_folds(graph, arena);
    let folded_concats: std::collections::HashSet<NodeId> = kv_folds
        .keys()
        .flat_map(|&a| [graph.node(a).inputs[1], graph.node(a).inputs[2]])
        .collect();
    // BF16 matmul weights stored packed (2 bytes/elem) → `matmul_bf16` kernel.
    let bf16_weights = crate::buffer::bf16_packed_matmul_weights(graph);
    if rlx_ir::env::var("RLX_VULKAN_DUMP_OPS").as_deref() == Some("1") {
        let mut hist: std::collections::BTreeMap<&'static str, usize> = Default::default();
        let mut host_n = 0usize;
        for node in graph.nodes() {
            let k = match &node.op {
                Op::Input { .. }
                | Op::Param { .. }
                | Op::Constant { .. }
                | Op::Reshape { .. }
                | Op::Cast { .. }
                | Op::StopGradient => continue,
                Op::Binary(_) => "binary",
                Op::Compare(_) => "compare",
                Op::Where => "where",
                Op::Activation(_) => "unary",
                Op::MatMul | Op::GroupedMatMul => "matmul",
                Op::Conv { .. } => "conv2d",
                Op::ConvTranspose2d { .. } => "conv_transpose2d",
                Op::Transpose { .. }
                | Op::Narrow { .. }
                | Op::Expand { .. }
                | Op::Concat { .. } => "reindex",
                Op::Gather { .. } => "gather",
                Op::Reduce { .. } => "reduce",
                Op::Softmax { .. } => "softmax",
                Op::RmsNorm { .. } | Op::LayerNorm { .. } | Op::LayerNorm2d { .. } => "norm",
                Op::Fft { .. } => "fft(host)",
                Op::Cumsum { .. } => "cumsum",
                Op::CumProd { .. } => "cumprod",
                Op::CumMax { .. } => "cummax",
                Op::Pool { .. } => "pool",
                Op::Im2Col { .. } => "im2col",
                Op::Attention { .. } => "attention",
                Op::Rope { .. } => "rope",
                Op::ScatterAdd { .. } => "scatter_add",
                other => {
                    if is_host_fallback(other) {
                        host_n += 1;
                        "other_host"
                    } else {
                        "other_gpu"
                    }
                }
            };
            if k.contains("host") {
                host_n += 1;
            }
            *hist.entry(k).or_default() += 1;
        }
        eprintln!("[rlx-vulkan] op hist ({host_n} host-ish): {hist:?}");
    }
    // Fused Gather steps and mapped FFTs (`gather_fold`), on a single-buffer
    // arena with room for their parameter blocks and maps.
    let folds = fold_meta
        .filter(|_| !arena.is_sharded())
        .map(|_| crate::gather_fold::plan(graph));
    let mut next_meta = fold_meta.map_or(0, |m| m.start);
    for node in graph.nodes() {
        binder.reset_op();
        let out = node.id;
        // Bind the shard holding the output: operands in other shards are
        // staged into it before the dispatch, but nothing copies a staged
        // output back, so an output outside the bound shard would be lost.
        if arena.is_sharded() && arena.has(out) && !arena.is_weight_node(out) {
            binder.begin_op(arena, &[out]);
        }
        let before = steps.len();
        if let Some(f) = &folds {
            if f.skip.contains(&out) {
                continue;
            }
            if let Some(fold) = f.ffts.get(&out) {
                let x = node.inputs[0];
                let meta = rlx_ir::fft_meta(&graph.node(x).shape);
                let Op::Fft { inverse, norm, .. } = &node.op else {
                    unreachable!("FFT fold on {:?}", node.op)
                };
                let (in_map, out_map) = rlx_opt::fft_fold::fft_fold_maps(graph, out, fold);
                let mut put = |map: Vec<u32>| {
                    let at = next_meta;
                    next_meta += map.len() as u32;
                    let bytes: Vec<u8> = map.iter().flat_map(|w| w.to_le_bytes()).collect();
                    arena.write_bytes_at(at as usize * 4, &bytes);
                    at
                };
                const NONE: u32 = u32::MAX;
                let in_at = if fold.input.is_some() {
                    put(in_map)
                } else {
                    NONE
                };
                let out_at = if fold.output.is_some() {
                    put(out_map)
                } else {
                    NONE
                };
                let src = fold.input.map_or(x, |(s, _)| s);
                let dst = fold.output.unwrap_or(out);
                let scale =
                    norm.output_scale(meta.n_complex, *inverse) as f32 * fold.scale.unwrap_or(1.0);
                let push = Push::default()
                    .u(arena.elem_offset(src))
                    .u(arena.elem_offset(dst))
                    .u(meta.n_complex as u32)
                    .u((meta.n_complex as u32).trailing_zeros())
                    .u(u32::from(*inverse))
                    .f(scale)
                    .u(meta.outer as u32)
                    .u(in_at)
                    .u(out_at)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fft_mapped",
                    push,
                    (meta.outer as u32, 1, 1),
                );
                let span = |id: NodeId| SlotSpan {
                    start: crate::buffer::raw_elem_off(arena.elem_offset(id)),
                    len: arena.slot_elems(id) as u32,
                };
                deps.push(StepDep {
                    reads: vec![span(src)],
                    write: span(dst),
                });
                continue;
            }
            if let Some(fold) = f.gathers.by_out.get(&out) {
                let folds = &f.gathers;
                let mut fused = crate::gather_fold::lower(graph, arena, folds, fold, out);
                if let Some(t) = fused.through {
                    let map = rlx_opt::fft_fold::write_through_map(graph, t);
                    fused.meta[67] = next_meta;
                    next_meta += map.len() as u32;
                    let bytes: Vec<u8> = map.iter().flat_map(|w| w.to_le_bytes()).collect();
                    arena.write_bytes_at(fused.meta[67] as usize * 4, &bytes);
                }
                let at = next_meta;
                next_meta += crate::gather_fold::META_WORDS as u32;
                let bytes: Vec<u8> = fused.meta.iter().flat_map(|w| w.to_le_bytes()).collect();
                arena.write_bytes_at(at as usize * 4, &bytes);
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "gather_fused",
                    Push::default().u(at).bytes(),
                    fused.groups,
                );
                // It reads the Gathers' tables and indices, not its node's
                // inputs: barriers must see those.
                let span = |id: NodeId| SlotSpan {
                    start: crate::buffer::raw_elem_off(arena.elem_offset(id)),
                    len: arena.slot_elems(id) as u32,
                };
                deps.push(StepDep {
                    reads: fused.reads.iter().map(|&id| span(id)).collect(),
                    write: span(fused.through.unwrap_or(out)),
                });
                continue;
            }
        }
        match &node.op {
            // Leaves / view aliases — no dispatch when the planner colocated
            // the output with its parent. `Cast` is handled below: same-slot is
            // a no-op, but Bool→F32 (and other dtype-changing casts) get their
            // own slot and must copy (see wgpu's Cast lowering — silent zeros
            // otherwise kill TTS masks / Kokoro decoder).
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } | Op::Reshape { .. } => {}

            // Forward identity — but unlike `Reshape` the memory planner does NOT
            // alias it to its parent (`rlx_compile::memory::pure_view_offset`),
            // so it owns a slot that must be written. Skipping it left that slot
            // stale: VQ codebook loss read as 0 and the softmax max-shift of a
            // real T5 overflowed to inf (CLEF on Vulkan).
            Op::StopGradient => {
                let x = node.inputs[0];
                if arena.has(out) && arena.has(x) && arena.byte_offset(out) != arena.byte_offset(x)
                {
                    let n = numel(&dims(graph, out))
                        .min(arena.slot_elems(out))
                        .min(arena.slot_elems(x));
                    let push = Push::default()
                        .u(n as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, out))
                        .u(CAST_IDENTITY_COPY)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "unary",
                        push,
                        groups1d(n, 256),
                    );
                }
            }

            Op::Cast { to } => {
                let x = node.inputs[0];
                // Same-slot (planner-aliased same-dtype view) is a pure no-op.
                // A distinct out slot means the planner saw a dtype-changing
                // cast. Complex casts (real↔C64, real↔C128, C64↔C128) route to
                // the standalone `complex_cast` shader (pure f32-lane moves,
                // dispatched over the complex-element index — the fused/unary
                // scalar-per-lane path can't re-pair `[re, im]` lanes). Every
                // other cast emits the `unary` shader: an identity f32 copy
                // (255) for value-preserving casts, or a real conversion
                // (float→int trunc-saturate, →Bool).
                if arena.has(out) && arena.has(x) && arena.byte_offset(out) != arena.byte_offset(x)
                {
                    let src_dtype = graph.node(x).shape.dtype();
                    if let CastLower::Complex(mode) = classify_cast(src_dtype, *to) {
                        // `n` is the complex-element count (identical for src and
                        // dst — a cast preserves element count, only the lane
                        // width changes). The kernel reads/writes the right lanes
                        // per `mode`. Falls through to the node footprint attach
                        // (the standalone complex slot is sized 2N/4N lanes by the
                        // planner, so the barrier span it records is correct).
                        let n = numel(&dims(graph, out));
                        let push = Push::default()
                            .u(n as u32)
                            .u(binder.off(arena, x)) // in_off (f32-lane start)
                            .u(binder.off(arena, out)) // out_off
                            .u(mode)
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "complex_cast",
                            push,
                            groups1d(n, 256),
                        );
                    } else {
                        let op = match classify_cast(src_dtype, *to) {
                            CastLower::Identity => CAST_IDENTITY_COPY,
                            CastLower::Kernel(op) => op,
                            CastLower::Complex(_) => unreachable!("handled above"),
                            CastLower::Reject => panic!(
                                "rlx-vulkan: Cast {src_dtype:?} → {to:?} involves an F64 \
                                 real component, which has no f32-lane storage in the \
                                 uniform arena — run this cast on CPU"
                            ),
                        };
                        let n = numel(&dims(graph, out))
                            .min(arena.slot_elems(out))
                            .min(arena.slot_elems(x));
                        let push = Push::default()
                            .u(n as u32)
                            .u(binder.off(arena, x))
                            .u(binder.off(arena, out))
                            .u(op)
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "unary",
                            push,
                            groups1d(n, 256),
                        );
                    }
                }
            }

            // Diagnosis: force GPU families onto the host fallback first so
            // dedicated arms below do not take precedence.
            op if host_ops_forced(op) => {
                steps.push(Step::Host {
                    op: node.op.clone(),
                    out: node.id,
                    out_shape: node.shape.clone(),
                    inputs: node.inputs.clone(),
                });
            }

            Op::Binary(op) if node.shape.dtype().is_complex() => {
                // C64 add/sub/mul/div reads BOTH `[re, im]` lanes per element, so
                // it cannot ride the scalar-per-thread `binary` kernel — lower to
                // a standalone `binary_c64` dispatch over the complex-element
                // index. C128 arithmetic is out of scope (rlx-cpu has none
                // either) → reject; C64 max/min/pow are undefined for complex →
                // reject (matches the CPU). Broadcast is carried by per-operand
                // complex-element counts (`k % n_x`), matching the CPU modulo
                // fallback. Mirrors rlx-wgpu / rlx-cuda binary_c64 lowering.
                let out_dt = node.shape.dtype();
                if out_dt == DType::C128 {
                    panic!(
                        "rlx-vulkan: Binary on C128: complex-f64 arithmetic is \
                         unsupported (rlx-cpu has none either) — only C64 \
                         add/sub/mul/div are wired"
                    );
                }
                let op_code = binop_id(*op);
                if op_code > 3 {
                    panic!(
                        "rlx-vulkan: C64 Binary: {op:?} is undefined for complex \
                         (only Add/Sub/Mul/Div); matches rlx-cpu rejection"
                    );
                }
                let a = node.inputs[0];
                let b = node.inputs[1];
                let n = numel(&dims(graph, out)); // output complex-element count
                let na = numel(&dims(graph, a));
                let nb = numel(&dims(graph, b));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, a)) // a_off (f32-lane start)
                    .u(binder.off(arena, b)) // b_off
                    .u(binder.off(arena, out)) // c_off
                    .u(op_code)
                    .u(na.max(1) as u32) // n_a (broadcast, complex-element units)
                    .u(nb.max(1) as u32) // n_b
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "binary_c64",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Binary(op) => {
                let a = node.inputs[0];
                let b = node.inputs[1];
                let n = numel(&dims(graph, out));
                let an = numel(&dims(graph, a));
                let bn = numel(&dims(graph, b));
                // Trailing-broadcast check: a (or b) must equal n or evenly
                // tile n. Mid-axis broadcasts that slip past LegalizeBroadcast
                // silently corrupt TTS decoders (Kokoro cos≈0.09).
                let trailing_ok = |m: usize| m == 0 || m == n || n.is_multiple_of(m);
                if rlx_ir::env::var("RLX_VULKAN_CHECK_BCAST").as_deref() == Some("1")
                    && (!trailing_ok(an) || !trailing_ok(bn))
                {
                    eprintln!(
                        "[rlx-vulkan] non-trailing Binary {:?} out_n={n} a_n={an} b_n={bn} \
                         a_dims={:?} b_dims={:?} out_dims={:?}",
                        op,
                        dims(graph, a),
                        dims(graph, b),
                        dims(graph, out)
                    );
                }
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, b))
                    .u(binder.off(arena, out))
                    .u(if an == n { 0 } else { an as u32 })
                    .u(if bn == n { 0 } else { bn as u32 })
                    .u(binop_id(*op))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "binary",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Fma => {
                let a = node.inputs[0];
                let b = node.inputs[1];
                let c = node.inputs[2];
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, b))
                    .u(binder.off(arena, c))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fma",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::ComplexNormSq => {
                let src = node.inputs[0];
                if graph.node(src).shape.dtype() != DType::C64 {
                    panic!(
                        "rlx-vulkan ComplexNormSq: expected C64 input, got {:?}",
                        graph.node(src).shape.dtype()
                    );
                }
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, src))
                    .u(0) // b unused
                    .u(binder.off(arena, out))
                    .u(0) // mode: ComplexNormSq
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "complex_wirtinger",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::ComplexNormSqBackward => {
                let z = node.inputs[0];
                let g = node.inputs[1];
                if graph.node(z).shape.dtype() != DType::C64 {
                    panic!(
                        "rlx-vulkan ComplexNormSqBackward: expected C64 z, got {:?}",
                        graph.node(z).shape.dtype()
                    );
                }
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, z))
                    .u(binder.off(arena, g))
                    .u(binder.off(arena, out))
                    .u(1) // mode: ComplexNormSqBackward
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "complex_wirtinger",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Conjugate => {
                let src = node.inputs[0];
                if graph.node(src).shape.dtype() != DType::C64 {
                    panic!(
                        "rlx-vulkan Conjugate: expected C64 input, got {:?}",
                        graph.node(src).shape.dtype()
                    );
                }
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, src))
                    .u(0)
                    .u(binder.off(arena, out))
                    .u(2) // mode: Conjugate
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "complex_wirtinger",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Compare(op) => {
                let a = node.inputs[0];
                let b = node.inputs[1];
                let n = numel(&dims(graph, out));
                let an = numel(&dims(graph, a));
                let bn = numel(&dims(graph, b));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, b))
                    .u(binder.off(arena, out))
                    .u(if an == n { 0 } else { an as u32 })
                    .u(if bn == n { 0 } else { bn as u32 })
                    .u(cmp_id(*op))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "compare",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Where => {
                let c = node.inputs[0];
                let a = node.inputs[1];
                let b = node.inputs[2];
                let n = numel(&dims(graph, out));
                let cn = numel(&dims(graph, c));
                let an = numel(&dims(graph, a));
                let bn = numel(&dims(graph, b));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, c))
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, b))
                    .u(binder.off(arena, out))
                    .u(if cn == n { 0 } else { cn as u32 })
                    .u(if an == n { 0 } else { an as u32 })
                    .u(if bn == n { 0 } else { bn as u32 })
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "where",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Activation(act) => {
                let x = node.inputs[0];
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(act_id(*act))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "unary",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::MatMul => {
                let a = node.inputs[0];
                let b = node.inputs[1];
                let ad = dims(graph, a);
                let bd = dims(graph, b);
                let od = dims(graph, out);
                let (m, k) = (ad[ad.len() - 2], ad[ad.len() - 1]);
                let n = bd[bd.len() - 1];
                let batch = if od.len() > 2 {
                    numel(&od[..od.len() - 2])
                } else {
                    1
                };
                let a_batch = if ad.len() > 2 {
                    numel(&ad[..ad.len() - 2])
                } else {
                    1
                };
                let b_batch = if bd.len() > 2 {
                    numel(&bd[..bd.len() - 2])
                } else {
                    1
                };
                let a_bs = if a_batch <= 1 { 0 } else { m * k };
                let b_bs = if b_batch <= 1 { 0 } else { k * n };
                let push = Push::default()
                    .u(m as u32)
                    .u(k as u32)
                    .u(n as u32)
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, b))
                    .u(binder.off(arena, out))
                    .u(batch as u32)
                    .u(a_bs as u32)
                    .u(b_bs as u32)
                    .u((m * n) as u32)
                    .bytes();
                let (kernel, groups) = matmul_dispatch(
                    bf16_weights.contains(&b),
                    binder.off(arena, a),
                    binder.off(arena, b),
                    m,
                    k,
                    n,
                    batch,
                );
                let push = if kernel == "matmul_rows" {
                    matmul_rows_epilogue(push, 0, 0, None)
                } else {
                    push
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::FusedMatMulBiasAct { activation } => {
                // `matmul_rows` (few rows) folds bias + activation into its
                // epilogue; the other kernels compose matmul + Binary(Add) +
                // optional Activation into `out`.
                let a = node.inputs[0];
                let b = node.inputs[1];
                let bias = node.inputs[2];
                let ad = dims(graph, a);
                let bd = dims(graph, b);
                let od = dims(graph, out);
                let (m, k) = (ad[ad.len() - 2], ad[ad.len() - 1]);
                let n = bd[bd.len() - 1];
                let batch = if od.len() > 2 {
                    numel(&od[..od.len() - 2])
                } else {
                    1
                };
                let a_batch = if ad.len() > 2 {
                    numel(&ad[..ad.len() - 2])
                } else {
                    1
                };
                let b_batch = if bd.len() > 2 {
                    numel(&bd[..bd.len() - 2])
                } else {
                    1
                };
                let a_bs = if a_batch <= 1 { 0 } else { m * k };
                let b_bs = if b_batch <= 1 { 0 } else { k * n };
                let push = Push::default()
                    .u(m as u32)
                    .u(k as u32)
                    .u(n as u32)
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, b))
                    .u(binder.off(arena, out))
                    .u(batch as u32)
                    .u(a_bs as u32)
                    .u(b_bs as u32)
                    .u((m * n) as u32)
                    .bytes();
                let (kernel, groups) = matmul_dispatch(
                    bf16_weights.contains(&b),
                    binder.off(arena, a),
                    binder.off(arena, b),
                    m,
                    k,
                    n,
                    batch,
                );
                let total = numel(&od);
                let bn = numel(&dims(graph, bias));
                if kernel == "matmul_rows" {
                    // Bias and activation in the kernel's epilogue: one
                    // dispatch for the whole linear.
                    let push = matmul_rows_epilogue(
                        push,
                        binder.off(arena, bias),
                        bn as u32,
                        activation.map(act_id),
                    );
                    push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
                } else {
                    push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
                    let add = Push::default()
                        .u(total as u32)
                        .u(binder.off(arena, out))
                        .u(binder.off(arena, bias))
                        .u(binder.off(arena, out))
                        .u(0) // a contiguous (matmul result)
                        .u(if bn == total { 0 } else { bn as u32 })
                        .u(binop_id(BinaryOp::Add))
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "binary",
                        add,
                        groups1d(total, 256),
                    );
                    if let Some(act) = activation {
                        let act_push = Push::default()
                            .u(total as u32)
                            .u(binder.off(arena, out))
                            .u(binder.off(arena, out))
                            .u(act_id(*act))
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "unary",
                            act_push,
                            groups1d(total, 256),
                        );
                    }
                }
            }

            Op::Reduce { op, axes, .. }
                if reduce_axis_range(graph, node.inputs[0], axes).is_some()
                    && graph.node(node.inputs[0]).shape.dtype() == DType::F32
                    && node.shape.dtype() == DType::F32 =>
            {
                // One contiguous range of reduced axes (any position): the input
                // is [outer, r, inner] and `reduce.comp` strides over `r`.
                let x = node.inputs[0];
                let (outer, r, inner) = reduce_axis_range(graph, x, axes).unwrap();
                let push = Push::default()
                    .u(outer as u32)
                    .u(r as u32)
                    .u(inner as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(reduce_id(*op))
                    .bytes();
                // Few outputs over a long range: a workgroup each (one thread
                // each summed [66848, 16] over axis 0 in 18.7 ms).
                let (kernel, groups) = if r >= 256 && outer * inner < 16384 {
                    ("reduce_tree", ((outer * inner) as u32, 1, 1))
                } else {
                    ("reduce", groups1d(outer * inner, 256))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::Reduce { .. } => {
                // Non-contiguous axis sets and non-F32 dtypes stay on the host.
                steps.push(Step::Host {
                    op: node.op.clone(),
                    out: node.id,
                    out_shape: node.shape.clone(),
                    inputs: node.inputs.clone(),
                });
            }

            Op::Softmax { axis } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let ax = norm_axis(*axis, xd.len());
                let axis_len = xd[ax];
                let outer = numel(&xd[..ax]);
                let inner = numel(&xd[ax + 1..]);
                let push = Push::default()
                    .u(outer as u32)
                    .u(axis_len as u32)
                    .u(inner as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .bytes();
                // Long rows: a workgroup each, within the 65 535-workgroup
                // dispatch limit (one thread each took 31.8 ms for [16, 65536]).
                let (kernel, groups) =
                    if axis_len >= 128 && outer * inner <= COOP_ATTENTION_MAX_ROWS {
                        ("softmax_tree", ((outer * inner) as u32, 1, 1))
                    } else {
                        ("softmax", groups1d(outer * inner, 256))
                    };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::RmsNorm { axis, eps } => {
                // Op::RmsNorm carries (x, gamma, beta): y = x*rsqrt(ms+eps)*gamma + beta.
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let beta = node.inputs[2];
                let xd = dims(graph, x);
                let ax = norm_axis(*axis, xd.len());
                debug_assert_eq!(ax, xd.len().saturating_sub(1), "rmsnorm expects last axis");
                let n = xd[ax];
                let rows = numel(&xd) / n.max(1);
                if let Some(row) = norm_row_push(
                    rows,
                    n,
                    binder.off(arena, x),
                    (binder.off(arena, gamma), binder.off(arena, beta), true),
                    binder.off(arena, out),
                    *eps,
                    true,
                ) {
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "fused_residual_norm_row",
                        row,
                        (rows as u32, 1, 1),
                    );
                } else {
                    let push = Push::default()
                        .u(rows as u32)
                        .u(n as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, gamma))
                        .u(binder.off(arena, beta))
                        .u(binder.off(arena, out))
                        .f(*eps)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "rmsnorm",
                        push,
                        groups1d(rows, 64),
                    );
                }
            }

            Op::LayerNorm { axis, eps } => {
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let has_beta = node.inputs.len() >= 3;
                let beta = if has_beta { node.inputs[2] } else { gamma };
                let xd = dims(graph, x);
                let ax = norm_axis(*axis, xd.len());
                let n = xd[ax];
                let rows = numel(&xd) / n.max(1);
                if let Some(row) = norm_row_push(
                    rows,
                    n,
                    binder.off(arena, x),
                    (binder.off(arena, gamma), binder.off(arena, beta), has_beta),
                    binder.off(arena, out),
                    *eps,
                    false,
                ) {
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "fused_residual_norm_row",
                        row,
                        (rows as u32, 1, 1),
                    );
                } else {
                    let push = Push::default()
                        .u(rows as u32)
                        .u(n as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, gamma))
                        .u(binder.off(arena, beta))
                        .u(binder.off(arena, out))
                        .u(if has_beta { 1 } else { 0 })
                        .f(*eps)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "layernorm",
                        push,
                        groups1d(rows, 64),
                    );
                }
            }

            Op::SoftmaxCrossEntropy | Op::SoftmaxCrossEntropyWithLogits => {
                let logits = node.inputs[0];
                let targets = node.inputs[1];
                let ld = dims(graph, logits);
                let inner = *ld.last().unwrap_or(&1);
                let outer = numel(&ld) / inner.max(1);
                let integer_labels = matches!(node.op, Op::SoftmaxCrossEntropyWithLogits) as u32;
                let push = Push::default()
                    .u(outer as u32)
                    .u(inner as u32)
                    .u(binder.off(arena, logits))
                    .u(binder.off(arena, targets))
                    .u(binder.off(arena, out))
                    .u(integer_labels)
                    .bytes();
                let (kernel, groups) = if workgroup_per_row(outer, inner) {
                    ("sce_row", (outer as u32, 1, 1))
                } else {
                    ("softmax_cross_entropy", groups1d(outer, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::SoftmaxCrossEntropyBackward => {
                let logits = node.inputs[0];
                let labels = node.inputs[1];
                let d_loss = node.inputs[2];
                let ld = dims(graph, logits);
                let inner = *ld.last().unwrap_or(&1);
                let outer = numel(&ld) / inner.max(1);
                let push = Push::default()
                    .u(outer as u32)
                    .u(inner as u32)
                    .u(binder.off(arena, logits))
                    .u(binder.off(arena, labels))
                    .u(binder.off(arena, d_loss))
                    .u(binder.off(arena, out))
                    .bytes();
                let (kernel, groups) = if workgroup_per_row(outer, inner) {
                    ("sce_backward_row", (outer as u32, 1, 1))
                } else {
                    ("softmax_cross_entropy_backward", groups1d(outer, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::GroupNorm { num_groups, eps } => {
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let beta = node.inputs[2];
                let xd = dims(graph, x);
                assert!(
                    xd.len() == 4,
                    "rlx-vulkan GroupNorm expects NCHW rank-4, got {xd:?}"
                );
                let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
                let push = Push::default()
                    .u(n as u32)
                    .u(c as u32)
                    .u(h as u32)
                    .u(w as u32)
                    .u(*num_groups as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, beta))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "group_norm",
                    push,
                    // One 256-thread workgroup per (batch, group).
                    ((n * *num_groups).max(1) as u32, 1, 1),
                );
            }

            Op::GroupNormBackwardInput { num_groups, eps } => {
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                // inputs[2] unused in CUDA/Metal path for dx
                let dy = node.inputs[3];
                let xd = dims(graph, x);
                assert!(
                    xd.len() == 4,
                    "rlx-vulkan GroupNormBackwardInput expects NCHW rank-4, got {xd:?}"
                );
                let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
                let push = Push::default()
                    .u(n as u32)
                    .u(c as u32)
                    .u(h as u32)
                    .u(w as u32)
                    .u(*num_groups as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .bytes();
                // A workgroup per (batch, group): one invocation walked the
                // whole group (cpg · H · W) four times.
                let blocks = n * (*num_groups);
                let (kernel, groups) = if blocks <= COOP_ATTENTION_MAX_ROWS {
                    ("group_norm_backward_input_row", (blocks as u32, 1, 1))
                } else {
                    ("group_norm_backward_input", groups1d(blocks, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::GroupNormBackwardGamma { num_groups, eps } => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let xd = dims(graph, x);
                assert!(
                    xd.len() == 4,
                    "rlx-vulkan GroupNormBackwardGamma expects NCHW rank-4, got {xd:?}"
                );
                let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
                let push = Push::default()
                    .u(n as u32)
                    .u(c as u32)
                    .u(h as u32)
                    .u(w as u32)
                    .u(*num_groups as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .bytes();
                // Single serial invocation (local_size_x = 1).
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "group_norm_backward_gamma",
                    push,
                    (1, 1, 1),
                );
            }

            Op::GroupNormBackwardBeta {
                num_groups: _,
                eps: _,
            } => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let xd = dims(graph, x);
                assert!(
                    xd.len() == 4,
                    "rlx-vulkan GroupNormBackwardBeta expects NCHW rank-4, got {xd:?}"
                );
                let (n, c, h, w) = (xd[0], xd[1], xd[2], xd[3]);
                let push = Push::default()
                    .u(n as u32)
                    .u(c as u32)
                    .u(h as u32)
                    .u(w as u32)
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "group_norm_backward_beta",
                    push,
                    (1, 1, 1),
                );
            }

            Op::FusedResidualLN { has_bias, eps } | Op::FusedResidualRmsNorm { has_bias, eps } => {
                let x = node.inputs[0];
                let residual = node.inputs[1];
                let (bias, gamma, beta) = if *has_bias {
                    (node.inputs[2], node.inputs[3], node.inputs[4])
                } else {
                    (x, node.inputs[2], node.inputs[3])
                };
                let od = dims(graph, out);
                let inner = *od.last().unwrap_or(&1);
                let outer = numel(&od) / inner.max(1);
                let is_rms = matches!(node.op, Op::FusedResidualRmsNorm { .. });
                let push = Push::default()
                    .u(outer as u32)
                    .u(inner as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, residual))
                    .u(binder.off(arena, bias))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, beta))
                    .u(binder.off(arena, out))
                    .u(if *has_bias { 1 } else { 0 })
                    .f(*eps);
                // A workgroup per row (decode has one row); past the dispatch
                // limit, the thread-per-row kernels.
                let (kernel, push, groups) = if outer <= 65535 {
                    (
                        "fused_residual_norm_row",
                        push.u(u32::from(is_rms)).u(0).bytes(),
                        (outer.max(1) as u32, 1, 1),
                    )
                } else if is_rms {
                    ("fused_residual_rms_norm", push.bytes(), groups1d(outer, 64))
                } else {
                    ("fused_residual_ln", push.bytes(), groups1d(outer, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::FusedSwiGLU {
                cast_to: _,
                gate_first,
            } => {
                let x = node.inputs[0];
                let od = dims(graph, out);
                let n_half = *od.last().unwrap_or(&1);
                let total = numel(&od);
                let push = Push::default()
                    .u(n_half as u32)
                    .u(total as u32)
                    .u(if *gate_first { 1 } else { 0 })
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fused_swiglu",
                    push,
                    groups1d(total, 256),
                );
            }

            Op::AdaLayerNormBackward { norm, eps } => {
                use rlx_ir::ada_modulation_launch;
                use rlx_ir::op::AdaNormKind;
                let x = node.inputs[0];
                let scale = node.inputs[1];
                // inputs[2] = shift (unused in reverse kernel; same shape as scale)
                let dy = node.inputs[3];
                let x_dims = dims(graph, x);
                let mod_dims = dims(graph, scale);
                let inner = *x_dims.last().unwrap_or(&1) as u32;
                let (mod_rows, seq_per_mod) = ada_modulation_launch(&x_dims, &mod_dims);
                let layer_norm = matches!(norm, AdaNormKind::LayerNorm) as u32;
                let push = Push::default()
                    .u(mod_rows)
                    .u(seq_per_mod)
                    .u(inner)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, scale))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .u(layer_norm)
                    .f(*eps)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "ada_layer_norm_backward",
                    push,
                    groups1d(mod_rows as usize, 64),
                );
            }

            Op::GatedResidualBackward => {
                use rlx_ir::ada_modulation_launch;
                let _x = node.inputs[0];
                let y = node.inputs[1];
                let gate = node.inputs[2];
                let dy = node.inputs[3];
                let x_dims = dims(graph, dy);
                let gate_dims = dims(graph, gate);
                let inner = *x_dims.last().unwrap_or(&1) as u32;
                let (mod_rows, seq_per_mod) = ada_modulation_launch(&x_dims, &gate_dims);
                let push = Push::default()
                    .u(mod_rows)
                    .u(seq_per_mod)
                    .u(inner)
                    .u(binder.off(arena, y))
                    .u(binder.off(arena, gate))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "gated_residual_backward",
                    push,
                    groups1d(mod_rows as usize, 64),
                );
            }

            Op::DoubleSingle(op) => {
                let ins: Vec<Vec<usize>> = node.inputs.iter().map(|&i| dims(graph, i)).collect();
                let refs: Vec<&[usize]> = ins.iter().map(|v| v.as_slice()).collect();
                let plan =
                    rlx_ir::double_single::DfPlan::from_pair_shapes(op, &refs, &dims(graph, out))
                        .unwrap_or_else(|e| panic!("rlx-vulkan: {e}"));
                let a = binder.off(arena, node.inputs[0]);
                let b = node.inputs.get(1).map_or(a, |&b| binder.off(arena, b));
                let (push, len) = double_single_push(op, &plan, a, b, binder.off(arena, out));
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "double_single",
                    push,
                    groups1d(len, 64),
                );
            }

            Op::RoundToFormat { format, scaling } => {
                use rlx_ir::FormatScaling;
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (mode, block) = match scaling {
                    FormatScaling::None => (0u32, 1u32),
                    FormatScaling::PerTensor => (1, 1),
                    FormatScaling::Block(b) => (2, (*b).max(1)),
                    FormatScaling::FineBlock(b) => (3, (*b).max(1)),
                };
                let last_dim = xd.last().copied().unwrap_or(1).max(1);
                let x = node.inputs[0];
                let amax_off = node.inputs.get(1).map_or(0, |&a| binder.off(arena, a));
                let push = Push::default()
                    .u(n as u32)
                    .u(last_dim as u32)
                    .u(block)
                    .u(mode)
                    .i(format.man_bits as i32)
                    .i(format.emin())
                    .i(format.emax())
                    .f(format.max_normal)
                    .u(binder.off(arena, x))
                    .u(amax_off)
                    .u(binder.off(arena, out))
                    .bytes();
                let threads = if mode >= 2 {
                    (n / last_dim) * last_dim.div_ceil(block as usize)
                } else {
                    n
                };
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "round_to_format",
                    push,
                    groups1d(threads, 64),
                );
            }

            Op::FakeQuantize {
                bits,
                axis,
                scale_mode,
                ..
            } => {
                use rlx_ir::op::ScaleMode;
                let q_max = fake_quantize_q_max(*bits);
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                match scale_mode {
                    ScaleMode::EMA { .. } => {
                        steps.push(Step::Host {
                            op: node.op.clone(),
                            out: node.id,
                            out_shape: node.shape.clone(),
                            inputs: node.inputs.clone(),
                        });
                    }
                    ScaleMode::Fixed => {
                        let x = node.inputs[0];
                        let scale = node.inputs[1];
                        let push = Push::default()
                            .u(n as u32)
                            .u(chan_dim as u32)
                            .u(inner as u32)
                            .f(q_max)
                            .u(binder.off(arena, x))
                            .u(binder.off(arena, scale))
                            .u(binder.off(arena, out))
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "fake_quantize_fixed",
                            push,
                            groups1d(n, 256),
                        );
                    }
                    ScaleMode::PerBatch => {
                        let x = node.inputs[0];
                        let push = Push::default()
                            .u(n as u32)
                            .u(chan_dim as u32)
                            .u(inner as u32)
                            .f(q_max)
                            .u(binder.off(arena, x))
                            .u(binder.off(arena, out))
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "fake_quantize_perbatch",
                            push,
                            groups1d(chan_dim, 64),
                        );
                    }
                }
            }

            // FakeQuantizeLSQ forward is identical to Fixed — reuse the shader.
            Op::FakeQuantizeLSQ { bits, axis } => {
                let q_max = fake_quantize_q_max(*bits);
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                let x = node.inputs[0];
                let scale = node.inputs[1];
                let push = Push::default()
                    .u(n as u32)
                    .u(chan_dim as u32)
                    .u(inner as u32)
                    .f(q_max)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, scale))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fake_quantize_fixed",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::FakeQuantizeLSQBackwardX { bits, axis } => {
                let q_max = fake_quantize_q_max(*bits);
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                let push = Push::default()
                    .u(n as u32)
                    .u(chan_dim as u32)
                    .u(inner as u32)
                    .f(q_max)
                    .u(binder.off(arena, node.inputs[0]))
                    .u(binder.off(arena, node.inputs[1]))
                    .u(binder.off(arena, node.inputs[2]))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fake_quantize_lsq_bwd_x",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::FakeQuantizeLSQBackwardScale { bits, axis } => {
                let q_max = fake_quantize_q_max(*bits);
                let xd = dims(graph, node.inputs[0]);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                let push = Push::default()
                    .u(n as u32)
                    .u(chan_dim as u32)
                    .u(inner as u32)
                    .f(q_max)
                    .u(binder.off(arena, node.inputs[0]))
                    .u(binder.off(arena, node.inputs[1]))
                    .u(binder.off(arena, node.inputs[2]))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fake_quantize_lsq_bwd_scale",
                    push,
                    groups1d(chan_dim, 64),
                );
            }

            Op::FakeQuantizeBackward { bits, axis, ste } => {
                let q_max = fake_quantize_q_max(*bits);
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                let ste_kind = match ste {
                    SteKind::Identity => 0u32,
                    SteKind::ClippedIdentity => 1,
                    SteKind::Tanh => 2,
                    SteKind::HardTanh => 3,
                };
                let push = Push::default()
                    .u(n as u32)
                    .u(chan_dim as u32)
                    .u(inner as u32)
                    .f(q_max)
                    .u(ste_kind)
                    .u(binder.off(arena, node.inputs[0]))
                    .u(binder.off(arena, node.inputs[1]))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fake_quantize_backward",
                    push,
                    groups1d(chan_dim, 64),
                );
            }

            Op::Quantize {
                axis,
                scales,
                zero_points,
            } => {
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                if chan_dim > QUANTIZE_I8_MAX_CHAN {
                    // Affine table exceeds push-constant budget — CPU packed path.
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                } else {
                    let x = node.inputs[0];
                    let push = Push::default()
                        .u(n as u32)
                        .u(chan_dim as u32)
                        .u(inner as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, out))
                        .append(push_quantize_affine(scales, zero_points, chan_dim))
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "quantize_i8",
                        push,
                        groups1d(n, 256),
                    );
                }
            }

            Op::Dequantize {
                axis,
                scales,
                zero_points,
            } => {
                let xd = dims(graph, out);
                let n = numel(&xd);
                let (chan_dim, inner) = fake_quantize_layout(*axis, &xd, n);
                if chan_dim > QUANTIZE_I8_MAX_CHAN {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                } else {
                    let q = node.inputs[0];
                    let push = Push::default()
                        .u(n as u32)
                        .u(chan_dim as u32)
                        .u(inner as u32)
                        .u(binder.off(arena, q))
                        .u(binder.off(arena, out))
                        .append(push_quantize_affine(scales, zero_points, chan_dim))
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "dequantize_i8",
                        push,
                        groups1d(n, 256),
                    );
                }
            }

            Op::QMatMul {
                x_zp,
                w_zp,
                out_zp,
                mult,
            } => {
                let x = node.inputs[0];
                let w = node.inputs[1];
                let bias = node.inputs[2];
                let x_shape = &graph.node(x).shape;
                let w_shape = &graph.node(w).shape;
                let m = x_shape.dim(0).unwrap_static();
                let k = x_shape.dim(1).unwrap_static();
                let n = w_shape.dim(1).unwrap_static();
                let push = Push::default()
                    .u(m as u32)
                    .u(k as u32)
                    .u(n as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, w))
                    .u(binder.off(arena, bias))
                    .u(binder.off(arena, out))
                    .i(*x_zp)
                    .i(*w_zp)
                    .i(*out_zp)
                    .u(mult.to_bits())
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "q_matmul",
                    push,
                    groups1d(m * n, 256),
                );
            }

            Op::QConv2d {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                x_zp,
                w_zp,
                out_zp,
                mult,
            } => {
                let x = node.inputs[0];
                let w = node.inputs[1];
                let bias = node.inputs[2];
                let in_shape = &graph.node(x).shape;
                let out_shape = &node.shape;
                let total = out_shape.num_elements().unwrap_or(0);
                let push = Push::default()
                    .u(in_shape.dim(0).unwrap_static() as u32)
                    .u(in_shape.dim(1).unwrap_static() as u32)
                    .u(out_shape.dim(1).unwrap_static() as u32)
                    .u(in_shape.dim(2).unwrap_static() as u32)
                    .u(in_shape.dim(3).unwrap_static() as u32)
                    .u(out_shape.dim(2).unwrap_static() as u32)
                    .u(out_shape.dim(3).unwrap_static() as u32)
                    .u(kernel_size[0] as u32)
                    .u(kernel_size[1] as u32)
                    .u(stride.first().copied().unwrap_or(1) as u32)
                    .u(stride.get(1).copied().unwrap_or(1) as u32)
                    .u(padding.first().copied().unwrap_or(0) as u32)
                    .u(padding.get(1).copied().unwrap_or(0) as u32)
                    .u(dilation.first().copied().unwrap_or(1) as u32)
                    .u(dilation.get(1).copied().unwrap_or(1) as u32)
                    .u(*groups as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, w))
                    .u(binder.off(arena, bias))
                    .u(binder.off(arena, out))
                    .i(*x_zp)
                    .i(*w_zp)
                    .i(*out_zp)
                    .u(mult.to_bits())
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "q_conv2d",
                    push,
                    groups1d(total, 256),
                );
            }

            Op::BatchNormInference { eps } => {
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let beta = node.inputs[2];
                let mean = node.inputs[3];
                let var = node.inputs[4];
                let xd = dims(graph, x);
                let channels = *xd.last().unwrap_or(&1);
                let n = numel(&xd);
                let push = Push::default()
                    .u(n as u32)
                    .u(channels as u32)
                    .f(*eps)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, beta))
                    .u(binder.off(arena, mean))
                    .u(binder.off(arena, var))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "batch_norm_inference",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::BatchNormInferenceBackwardInput { eps } => {
                // inputs: [x, gamma, mean, var, dy] — x/mean unused on GPU path
                let gamma = node.inputs[1];
                let var = node.inputs[3];
                let dy = node.inputs[4];
                let xd = dims(graph, dy);
                let channels = *xd.last().unwrap_or(&1);
                let n = numel(&xd);
                let push = Push::default()
                    .u(n as u32)
                    .u(channels as u32)
                    .f(*eps)
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, var))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "batch_norm_inference_bwd_input",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::BatchNormInferenceBackwardGamma { eps } => {
                // inputs: [x, mean, var, dy]
                let x = node.inputs[0];
                let mean = node.inputs[1];
                let var = node.inputs[2];
                let dy = node.inputs[3];
                let xd = dims(graph, x);
                let channels = *xd.last().unwrap_or(&1);
                let n = numel(&xd);
                let count = n / channels.max(1);
                let push = Push::default()
                    .u(count as u32)
                    .u(channels as u32)
                    .f(*eps)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, mean))
                    .u(binder.off(arena, var))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "batch_norm_inference_bwd_gamma",
                    push,
                    groups1d(channels, 64),
                );
            }

            Op::BatchNormInferenceBackwardBeta => {
                let dy = node.inputs[0];
                let xd = dims(graph, dy);
                let channels = *xd.last().unwrap_or(&1);
                let n = numel(&xd);
                let count = n / channels.max(1);
                let push = Push::default()
                    .u(count as u32)
                    .u(channels as u32)
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "batch_norm_inference_bwd_beta",
                    push,
                    groups1d(channels, 64),
                );
            }

            Op::ReluBackward => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .u(0) // relu
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "activation_backward",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::ActivationBackward { kind } => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let n = numel(&dims(graph, out));
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .u(activation_bwd_op_id(*kind))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "activation_backward",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::AxialRope2d {
                end_x,
                end_y,
                head_dim,
                num_heads,
                theta,
                repeat_factor,
            } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let (batch, seq, hidden) = if xd.len() >= 3 {
                    (xd[0], xd[1], xd[2])
                } else {
                    panic!("rlx-vulkan AxialRope2d: expected rank ≥ 3, got {xd:?}");
                };
                let n_total = batch * seq * hidden;
                let push = Push::default()
                    .u(batch as u32)
                    .u(seq as u32)
                    .u(hidden as u32)
                    .u(*end_x as u32)
                    .u(*end_y as u32)
                    .u(*head_dim as u32)
                    .u(*num_heads as u32)
                    .u(*repeat_factor as u32)
                    .f(*theta)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(n_total as u32)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "axial_rope2d",
                    push,
                    groups1d(n_total, 256),
                );
            }

            Op::Rope {
                head_dim,
                n_rot,
                style,
            } => {
                let x = node.inputs[0];
                let cos = node.inputs[1];
                let sin = node.inputs[2];
                let xd = dims(graph, x);
                let (batch, seq, hidden) = if xd.len() >= 3 {
                    // The shader walks `[batch, seq, hidden]`: positions index the
                    // second-to-last axis and a row holds `hidden / head_dim`
                    // heads. Fold leading axes into `batch` instead of reading
                    // dims 0/1/2 positionally — rank 4 `[B, H, S, D]` (BHSD
                    // packing) otherwise takes `seq = H` and `hidden = S`,
                    // dispatching `B*H*S` rows of `S` elements over a `B*H*S*D`
                    // buffer and leaving the rest zero.
                    let rank = xd.len();
                    let hidden = xd[rank - 1];
                    let seq = xd[rank - 2];
                    let batch: usize = xd[..rank - 2].iter().product();
                    (batch, seq, hidden)
                } else {
                    let total = numel(&xd);
                    (1, xd[0], total / xd[0].max(1))
                };
                let hd = *head_dim;
                let nh = hidden / hd.max(1);
                let tab_half = hd / 2;
                let cos_len = numel(&dims(graph, cos));
                let cos_rows = cos_len / tab_half.max(1);
                let per_token = (cos_rows == batch * seq && cos_rows != seq) as u32;
                let style_id = match style {
                    RopeStyle::NeoX => 0u32,
                    RopeStyle::GptJ => 1u32,
                };
                let push = Push::default()
                    .u(batch as u32)
                    .u(seq as u32)
                    .u(hidden as u32)
                    .u(hd as u32)
                    .u(*n_rot as u32)
                    .u(nh as u32)
                    .u(tab_half as u32)
                    .u(hidden as u32) // src_row_stride (no Narrow→Rope fusion)
                    .u(per_token)
                    .u(style_id)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, cos))
                    .u(binder.off(arena, sin))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "rope",
                    push,
                    groups1d(batch * seq * nh, 64),
                );
            }

            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim,
                mask_kind,
                score_scale,
                ..
            } => {
                assert!(
                    v_head_dim.is_none_or(|v| v == *head_dim),
                    "rlx-vulkan: asymmetric v_head_dim (MLA) not yet supported"
                );
                let q = node.inputs[0];
                let k = node.inputs[1];
                let v = node.inputs[2];
                let fold = kv_folds.get(&node.id).copied();
                let qd = dims(graph, q);
                let kd = dims(graph, k);
                let nh = *num_heads;
                let dh = *head_dim;
                let (batch, q_s, k_s, bhsd) = if qd.len() == 4 {
                    if qd[1] == nh {
                        (qd[0], qd[2], kd[2], 1u32) // [B,H,S,D]
                    } else {
                        (qd[0], qd[1], kd[1], 0u32) // [B,S,H,D]
                    }
                } else if qd.len() >= 3 {
                    (qd[0], qd[1], kd[1], 0u32)
                } else {
                    (1, qd[0], kd[0], 0u32)
                };
                let hs = (nh * dh) as u32;
                let (mask_kind_id, mask_off, window) = match mask_kind {
                    MaskKind::None => (0u32, 0u32, 0u32),
                    MaskKind::Causal => (1, 0, 0),
                    MaskKind::SlidingWindow(w) => (2, 0, *w as u32),
                    MaskKind::Custom => (3, binder.off(arena, node.inputs[3]), 0),
                    MaskKind::Bias => (4, binder.off(arena, node.inputs[3]), 0),
                };
                let scale = score_scale.unwrap_or((dh as f32).powf(-0.5));
                let push = Push::default()
                    .u(batch as u32)
                    .u(nh as u32)
                    .u(q_s as u32)
                    .u(k_s as u32)
                    .u(dh as u32)
                    .u(binder.off(arena, q))
                    .u(binder.off(arena, fold.map_or(k, |f| f[0])))
                    .u(binder.off(arena, fold.map_or(v, |f| f[2])))
                    .u(binder.off(arena, out))
                    .u(hs)
                    .u(hs)
                    .u(hs)
                    .u(bhsd)
                    .u(mask_kind_id)
                    .u(mask_off)
                    .u(window)
                    .f(scale)
                    .f(-1.0e30)
                    .f(0.5)
                    .bytes();
                // A workgroup per row splits the keys (decode has only B·H
                // rows); few rows over many keys also split the keys across
                // workgroups; beyond the dispatch limit, a thread per row.
                let rows = batch * nh * q_s;
                let split = attention_split(rows, k_s, dh)
                    .zip(attn_scratch)
                    .filter(|&((_, splits), scr)| rows * splits * (dh + 2) <= scr.len as usize);
                if let Some(((kps, splits), scr)) = split {
                    let mut push = push;
                    for v in [scr.start, kps as u32, splits as u32] {
                        push.extend_from_slice(&v.to_le_bytes());
                    }
                    let used = SlotSpan {
                        start: scr.start,
                        len: (rows * splits * (dh + 2)) as u32,
                    };
                    let span = |id: NodeId| SlotSpan {
                        start: crate::buffer::raw_elem_off(arena.elem_offset(id)),
                        len: arena.slot_elems(id) as u32,
                    };
                    let reads: Vec<SlotSpan> = node
                        .inputs
                        .iter()
                        .filter(|&&id| arena.has(id))
                        .map(|&id| span(id))
                        .collect();
                    // Each pass carries its own footprint (the scratch is no
                    // node's slot): split writes the scratch, combine reads
                    // it and writes the output.
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "attention_split",
                        push.clone(),
                        (rows as u32, splits as u32, 1),
                    );
                    deps.push(StepDep { reads, write: used });
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "attention_combine",
                        push,
                        (rows as u32, 1, 1),
                    );
                    deps.push(StepDep {
                        reads: vec![used],
                        write: span(out),
                    });
                } else {
                    // 16 queries of a head per workgroup share each K/V tile.
                    let tiled = q_s >= 16
                        && dh <= 128
                        && batch * nh <= 65535
                        && q_s.div_ceil(16) <= 65535
                        && rlx_ir::env::var("RLX_VULKAN_ATTN_TILED").as_deref() != Some("0");
                    let (kernel, groups) = if tiled {
                        (
                            "attention_tiled",
                            (q_s.div_ceil(16) as u32, (batch * nh) as u32, 1),
                        )
                    } else if rows <= COOP_ATTENTION_MAX_ROWS && dh <= 256 {
                        ("attention_coop", (rows.max(1) as u32, 1, 1))
                    } else {
                        ("attention", groups1d(rows, 64))
                    };
                    let mut push = push;
                    if kernel == "attention_coop" {
                        // Second K/V buffer for a folded concat; `k_split` 0 = none.
                        let seq_axis = if bhsd != 0 {
                            2
                        } else if qd.len() >= 3 {
                            1
                        } else {
                            0
                        };
                        let (k2, v2, split) = match fold {
                            Some(f) => (
                                binder.off(arena, f[1]),
                                binder.off(arena, f[3]),
                                dims(graph, f[0])[seq_axis] as u32,
                            ),
                            None => (0, 0, 0),
                        };
                        for w in [k2, v2, split] {
                            push.extend_from_slice(&w.to_le_bytes());
                        }
                    }
                    debug_assert!(fold.is_none() || kernel == "attention_coop");
                    push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
                    if let Some(f) = fold {
                        // The concat slots are never written: read the parts.
                        let span = |id: NodeId| SlotSpan {
                            start: crate::buffer::raw_elem_off(arena.elem_offset(id)),
                            len: arena.slot_elems(id) as u32,
                        };
                        let mut reads: Vec<SlotSpan> = f.iter().map(|&id| span(id)).collect();
                        reads.push(span(q));
                        for &extra in node.inputs.iter().skip(3) {
                            if arena.has(extra) {
                                reads.push(span(extra));
                            }
                        }
                        deps.push(StepDep {
                            reads,
                            write: span(out),
                        });
                    }
                }
            }

            Op::AttentionBackward {
                num_heads,
                head_dim,
                mask_kind,
                wrt,
            } => {
                let q = node.inputs[0];
                let k = node.inputs[1];
                let v = node.inputs[2];
                let dy = node.inputs[3];
                let qd = dims(graph, q);
                let kd = dims(graph, k);
                // SPIR-V kernel is BHSD [B,H,S,D]; host for other layouts or
                // when private-array caps are exceeded (hd≤256, seq≤512).
                let native = qd.len() == 4
                    && qd[1] == *num_heads
                    && *head_dim <= 256
                    && qd[2] <= 512
                    && kd[2] <= 512;
                if native {
                    let batch = qd[0];
                    let nh = *num_heads;
                    let dh = *head_dim;
                    let q_s = qd[2];
                    let k_s = kd[2];
                    let scale = 1.0_f32 / (dh as f32).sqrt();
                    let (mask_kind_id, mask_off, window) = match mask_kind {
                        MaskKind::None => (0u32, 0u32, 0u32),
                        MaskKind::Causal => (1, 0, 0),
                        MaskKind::Custom => (2, binder.off(arena, node.inputs[4]), 0),
                        MaskKind::SlidingWindow(w) => (3, 0, *w as u32),
                        MaskKind::Bias => (4, binder.off(arena, node.inputs[4]), 0),
                    };
                    let wrt_id = match wrt {
                        AttentionBwdWrt::Query => 0u32,
                        AttentionBwdWrt::Key => 1,
                        AttentionBwdWrt::Value => 2,
                    };
                    let axis_len = if wrt_id == 0 { q_s } else { k_s };
                    let push = Push::default()
                        .u(batch as u32)
                        .u(nh as u32)
                        .u(q_s as u32)
                        .u(k_s as u32)
                        .u(dh as u32)
                        .u(binder.off(arena, q))
                        .u(binder.off(arena, k))
                        .u(binder.off(arena, v))
                        .u(binder.off(arena, dy))
                        .u(binder.off(arena, out))
                        .u(mask_off)
                        .u(mask_kind_id)
                        .u(scale.to_bits())
                        .u(window)
                        .u(wrt_id)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "attention_backward",
                        push,
                        groups1d(batch * nh * axis_len, 64),
                    );
                } else {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                }
            }

            Op::RopeBackward {
                head_dim,
                n_rot,
                style,
            } => {
                let dy = node.inputs[0];
                let cos = node.inputs[1];
                let sin = node.inputs[2];
                let dy_d = dims(graph, dy);
                let (batch, seq, hidden) = if dy_d.len() >= 3 {
                    // Fold leading axes into `batch` — same defect as the
                    // forward path, on the gradient. See `Op::Rope` above.
                    let rank = dy_d.len();
                    (
                        dy_d[..rank - 2].iter().product::<usize>(),
                        dy_d[rank - 2],
                        dy_d[rank - 1],
                    )
                } else {
                    (1, dy_d[0], dy_d[1])
                };
                let cos_len = numel(&dims(graph, cos));
                let push = Push::default()
                    .u(batch as u32)
                    .u(seq as u32)
                    .u(hidden as u32)
                    .u(*head_dim as u32)
                    .u(*n_rot as u32)
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, cos))
                    .u(binder.off(arena, sin))
                    .u(binder.off(arena, out))
                    .u(cos_len as u32)
                    .u(match style {
                        RopeStyle::NeoX => 0u32,
                        RopeStyle::GptJ => 1u32,
                    })
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "rope_backward",
                    push,
                    groups1d(batch * seq * hidden, 64),
                );
            }

            Op::Transpose { perm } => {
                let x = node.inputs[0];
                let mut xd = dims(graph, x);
                let mut od = dims(graph, out);
                // Complex tensors pack `lanes` contiguous f32 per element
                // (C64=2 [re,im], C128=4 df64). The `reindex` kernel copies one
                // f32 per "element" via reindexed strides, so append an INNERMOST
                // lane axis to input+output dims and extend the permutation so the
                // lane axis maps to ITSELF (never permuted). `contig_strides` then
                // yields lane-unit strides on the element axes and stride-1 on the
                // lane axis in BOTH istr/ostr, so each thread copies a whole
                // complex element's lanes as a group instead of shattering [re,im].
                // lanes=1 (real/int) ⇒ dims/perm/rank unchanged ⇒ strict no-op.
                let lanes: usize = match node.shape.dtype() {
                    DType::C64 => 2,
                    DType::C128 => 4,
                    _ => 1,
                };
                let mut perm: Vec<usize> = perm.to_vec();
                if lanes > 1 {
                    // The fixed [u32; 6] push arrays cap rank at 6; the appended
                    // lane axis therefore limits complex Transpose to element-rank
                    // ≤ 5. Guard rather than overflow.
                    assert!(
                        od.len() < 6,
                        "rlx-vulkan: complex Transpose element-rank {} exceeds 5 \
                         (lane axis + [u32; 6] cap)",
                        od.len()
                    );
                    // Lane axis is input axis `xd.len()` (appended innermost);
                    // it maps to itself as the output's innermost axis.
                    let lane_ax = xd.len();
                    xd.push(lanes);
                    od.push(lanes);
                    perm.push(lane_ax);
                }
                let in_str = contig_strides(&xd);
                let out_str = contig_strides(&od);
                let rank = od.len();
                let mut shape = [1u32; 6];
                let mut istr = [0u32; 6];
                let mut ostr = [0u32; 6];
                for ax in 0..rank {
                    shape[ax] = od[ax] as u32;
                    istr[ax] = in_str[perm[ax]] as u32;
                    ostr[ax] = out_str[ax] as u32;
                }
                let n = numel(&od);
                let push = Push::default()
                    .u(n as u32)
                    .u(rank as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .us(&shape)
                    .us(&istr)
                    .us(&ostr)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "reindex",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Narrow { axis, start, .. } => {
                let x = node.inputs[0];
                let mut xd = dims(graph, x);
                let mut od = dims(graph, out);
                // Complex packs `lanes` contiguous f32 per element; the `reindex`
                // kernel copies one f32 per "element". Append an INNERMOST lane
                // axis to input+output dims so `contig_strides`/`numel` follow in
                // lane units: `axis`/`start` stay element-indexed, but `in_str
                // [*axis]` is now lane-scaled so the source offset lands on the
                // right complex element. lanes=1 ⇒ dims/rank unchanged ⇒ no-op.
                let lanes: usize = match node.shape.dtype() {
                    DType::C64 => 2,
                    DType::C128 => 4,
                    _ => 1,
                };
                if lanes > 1 {
                    assert!(
                        od.len() < 6,
                        "rlx-vulkan: complex Narrow element-rank {} exceeds 5 \
                         (lane axis + [u32; 6] cap)",
                        od.len()
                    );
                    xd.push(lanes);
                    od.push(lanes);
                }
                let in_str = contig_strides(&xd);
                let out_str = contig_strides(&od);
                let rank = od.len();
                let mut shape = [1u32; 6];
                let mut istr = [0u32; 6];
                let mut ostr = [0u32; 6];
                for ax in 0..rank {
                    shape[ax] = od[ax] as u32;
                    istr[ax] = in_str[ax] as u32;
                    ostr[ax] = out_str[ax] as u32;
                }
                let in_off = binder.off(arena, x) + (*start * in_str[*axis]) as u32;
                let n = numel(&od);
                let push = Push::default()
                    .u(n as u32)
                    .u(rank as u32)
                    .u(in_off)
                    .u(binder.off(arena, out))
                    .us(&shape)
                    .us(&istr)
                    .us(&ostr)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "reindex",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::Expand { .. } => {
                let x = node.inputs[0];
                let mut xd = dims(graph, x);
                let mut od = dims(graph, out);
                // Complex tensors pack `lanes` contiguous f32 per element
                // (C64=2 [re,im], C128=4 df64). The `reindex` kernel copies one
                // f32 per "element", so append an INNERMOST lane axis (xd==od==
                // lanes, never a 1→N broadcast). `contig_strides` then yields
                // lane-unit strides on the element axes and stride-1 on the lane
                // axis in BOTH istr/ostr, so each thread copies a whole complex
                // element's lanes as a contiguous group instead of shattering
                // [re,im]. `rank` and `n = numel(&od)` follow automatically.
                // lanes=1 (real/int) ⇒ dims/rank unchanged ⇒ strict no-op.
                let lanes: usize = match node.shape.dtype() {
                    DType::C64 => 2,
                    DType::C128 => 4,
                    _ => 1,
                };
                if lanes > 1 {
                    // The fixed [u32; 6] push arrays cap rank at 6; the appended
                    // lane axis therefore limits complex Expand to element-rank
                    // ≤ 5 (fine for real graphs). Guard rather than overflow.
                    assert!(
                        od.len() < 6,
                        "rlx-vulkan: complex Expand element-rank {} exceeds 5 \
                         (lane axis + [u32; 6] cap)",
                        od.len()
                    );
                    xd.push(lanes);
                    od.push(lanes);
                }
                let rank = od.len();
                // Right-align input dims to output rank.
                let pad = rank - xd.len();
                let in_str_full = contig_strides(&xd);
                let out_str = contig_strides(&od);
                let mut shape = [1u32; 6];
                let mut istr = [0u32; 6];
                let mut ostr = [0u32; 6];
                for ax in 0..rank {
                    shape[ax] = od[ax] as u32;
                    ostr[ax] = out_str[ax] as u32;
                    if ax < pad {
                        istr[ax] = 0;
                    } else {
                        let xi = ax - pad;
                        istr[ax] = if xd[xi] == 1 && od[ax] != 1 {
                            0
                        } else {
                            in_str_full[xi] as u32
                        };
                    }
                }
                let n = numel(&od);
                let push = Push::default()
                    .u(n as u32)
                    .u(rank as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .us(&shape)
                    .us(&istr)
                    .us(&ostr)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "reindex",
                    push,
                    groups1d(n, 256),
                );
            }

            // In-place KV append: the output aliases the cache (the planner
            // gives it input 0's slot), so the op is one contiguous copy of the
            // new row to `pos` along `axis`.
            //
            // `outer == 1` is guaranteed, not assumed: `rewrite_for_backend`
            // lowers any `KvAppend` whose `[..pos+1]` prefix is non-contiguous
            // — anything with a dim > 1 before `axis` — back to narrow + concat
            // on every backend. That is what lets a single `ActCopy` stand in
            // for a strided kernel.
            Op::KvAppend { axis, pos } => {
                let cache = graph.node(node.inputs[0]);
                let inner_elems: usize = (*axis + 1..cache.shape.rank())
                    .map(|i| cache.shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                // The arena is f32-UNIFORM (see `buffer.rs`): every real / int /
                // bool tensor occupies one f32 lane per element whatever its
                // dtype says — F16/BF16 are widened on upload — while U8/I8
                // stay byte-packed and complex genuinely spans several lanes.
                // `dtype().size_bytes()` is the stride for the last two only; on
                // an F16 cache it would step 2 bytes through a buffer laid out 4
                // bytes per element and cover half the row. rlx-wgpu had exactly
                // this bug (its `kv_append_strides_a_narrow_cache_by_its_own_
                // element_size` case caught it); this mirrors the fix.
                let dt = cache.shape.dtype();
                let elem_bytes = match dt {
                    DType::U8 | DType::I8 => 1,
                    _ if dt.is_complex() => dt.size_bytes(),
                    _ => 4,
                };
                let inner_bytes = inner_elems * elem_bytes;
                steps.push(Step::ActCopy {
                    src_byte: arena.byte_offset(node.inputs[1]),
                    dst_byte: arena.byte_offset(node.id) + pos * inner_bytes,
                    bytes: inner_bytes,
                });
            }
            // Read in place by its attention (`kv_concat_folds`).
            Op::Concat { .. } if folded_concats.contains(&node.id) => {}

            Op::Concat { axis } => {
                let sched_before = steps.len();
                // Complex packs `lanes` contiguous f32 per element; the `reindex`
                // kernel copies one f32 per "element". Append an INNERMOST lane
                // axis to the output AND each input's dims so `contig_strides`/
                // `numel` follow in lane units: `axis`/`axis_cursor` stay element-
                // indexed, but `out_str[*axis]` is now lane-scaled so each input
                // lands at the right complex offset. lanes=1 ⇒ dims unchanged.
                let lanes: usize = match node.shape.dtype() {
                    DType::C64 => 2,
                    DType::C128 => 4,
                    _ => 1,
                };
                let mut od = dims(graph, out);
                if lanes > 1 {
                    assert!(
                        od.len() < 6,
                        "rlx-vulkan: complex Concat element-rank {} exceeds 5 \
                         (lane axis + [u32; 6] cap)",
                        od.len()
                    );
                    od.push(lanes);
                }
                let out_str = contig_strides(&od);
                let rank = od.len();
                let mut axis_cursor = 0usize;
                let contiguous_parts = !arena.is_sharded()
                    && arena.has(out)
                    && !arena.is_weight_node(out)
                    && od[..*axis].iter().product::<usize>() == 1
                    && node.inputs.iter().all(|&i| arena.has(i));
                for &inp in &node.inputs {
                    let mut id_dims = dims(graph, inp);
                    if lanes > 1 {
                        id_dims.push(lanes);
                    }
                    let in_str = contig_strides(&id_dims);
                    let mut shape = [1u32; 6];
                    let mut istr = [0u32; 6];
                    let mut ostr = [0u32; 6];
                    for ax in 0..rank {
                        shape[ax] = *id_dims.get(ax).unwrap_or(&1) as u32;
                        istr[ax] = *in_str.get(ax).unwrap_or(&0) as u32;
                        ostr[ax] = out_str[ax] as u32;
                    }
                    let out_off = binder.off(arena, out) + (axis_cursor * out_str[*axis]) as u32;
                    let n = numel(&id_dims);
                    let push = Push::default()
                        .u(n as u32)
                        .u(rank as u32)
                        .u(binder.off(arena, inp))
                        .u(out_off)
                        .us(&shape)
                        .us(&istr)
                        .us(&ostr)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "reindex",
                        push,
                        groups1d(n, 256),
                    );
                    // A copy whose part of `out` is one contiguous range (no
                    // axis outside the concat one) carries that range, not the
                    // whole output: the copies are disjoint, and the shared
                    // footprint made each wait on the last (a TrOCR decode
                    // step had a barrier inside each of its 12 KV concats).
                    if contiguous_parts && arena.has(inp) {
                        let start = raw_elem_off(arena.elem_offset(out))
                            + (axis_cursor * out_str[*axis]) as u32;
                        deps.push(StepDep {
                            reads: vec![SlotSpan {
                                start: raw_elem_off(arena.elem_offset(inp)),
                                len: arena.slot_elems(inp) as u32,
                            }],
                            write: SlotSpan {
                                start,
                                len: n as u32,
                            },
                        });
                    }
                    axis_cursor += *id_dims.get(*axis).unwrap_or(&1);
                }
                if rlx_opt::memory::is_static_weight_tensor(graph, node.id, &mut static_weight_memo)
                    && arena.has(node.id)
                    && offset_owner_count.get(&arena.byte_offset(node.id)).copied() == Some(1)
                {
                    for i in sched_before..steps.len() {
                        static_once_steps.insert(i);
                    }
                }
            }

            Op::Gather { axis } => {
                let data = node.inputs[0];
                let idx = node.inputs[1];
                let dd = dims(graph, data);
                let ax = *axis;
                // Complex packs `lanes` contiguous f32 per element. Index values
                // select ELEMENTS (indices stay unscaled, one f32 lane each), but
                // each gathered element is `lanes` contiguous f32 — so the inner
                // contiguous copy span (`out_inner`) and the total copy count
                // scale by lanes. `out_outer`/`axis_dim`/`n_idx` stay element
                // units. lanes=1 (real/int) ⇒ strict no-op.
                let lanes: usize = match node.shape.dtype() {
                    DType::C64 => 2,
                    DType::C128 => 4,
                    _ => 1,
                };
                let out_outer = numel(&dd[..ax]);
                let axis_dim = dd[ax];
                let out_inner = numel(&dd[ax + 1..]) * lanes;
                let n_idx = numel(&dims(graph, idx));
                let total = out_outer * n_idx * out_inner;
                let push = Push::default()
                    .u(out_outer as u32)
                    .u(n_idx as u32)
                    .u(out_inner as u32)
                    .u(axis_dim as u32)
                    .u(binder.off(arena, data))
                    .u(binder.off(arena, idx))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "gather",
                    push,
                    groups1d(total, 256),
                );
            }

            Op::Cumsum { axis, exclusive } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let ax = norm_axis(*axis, xd.len());
                debug_assert_eq!(ax, xd.len().saturating_sub(1), "cumsum expects last axis");
                let cols = *xd.get(ax).unwrap_or(&1);
                let rows = numel(&xd) / cols.max(1);
                let push = Push::default()
                    .u(rows as u32)
                    .u(cols as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(if *exclusive { 1 } else { 0 });
                let (kernel, push, groups) = if workgroup_per_row(rows, cols) {
                    ("cumscan_row", push.u(0).u(0).bytes(), (rows as u32, 1, 1))
                } else {
                    ("cumsum", push.bytes(), groups1d(rows, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::CumProd { axis, exclusive } | Op::CumMax { axis, exclusive } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let ax = norm_axis(*axis, xd.len());
                debug_assert_eq!(ax, xd.len().saturating_sub(1), "cum_scan expects last axis");
                let cols = *xd.get(ax).unwrap_or(&1);
                let rows = numel(&xd) / cols.max(1);
                let is_max = matches!(node.op, Op::CumMax { .. });
                let push = Push::default()
                    .u(rows as u32)
                    .u(cols as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(if *exclusive { 1 } else { 0 });
                let (kernel, push, groups) = if workgroup_per_row(rows, cols) {
                    let op = if is_max { 2 } else { 1 };
                    ("cumscan_row", push.u(op).u(0).bytes(), (rows as u32, 1, 1))
                } else {
                    (
                        "cum_scan",
                        push.u(is_max as u32).bytes(),
                        groups1d(rows, 64),
                    )
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::Reverse { axes } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let rank = xd.len();
                let mut shape = [1u32; 6];
                let mut flip = [0u32; 6];
                for ax in 0..rank {
                    shape[ax] = xd[ax] as u32;
                    flip[ax] = if axes.contains(&ax) { 1 } else { 0 };
                }
                let n = numel(&xd);
                let push = Push::default()
                    .u(n as u32)
                    .u(rank as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .us(&shape)
                    .us(&flip)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "reverse",
                    push,
                    groups1d(n, 256),
                );
            }

            Op::ArgMax { axis, .. } | Op::ArgMin { axis, .. } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let ax = (*axis).min(xd.len().saturating_sub(1));
                let axis_len = xd[ax];
                let outer = numel(&xd[..ax]);
                let inner = numel(&xd[ax + 1..]);
                let op_id = if matches!(node.op, Op::ArgMax { .. }) {
                    0
                } else {
                    1
                };
                let push = Push::default()
                    .u(outer as u32)
                    .u(axis_len as u32)
                    .u(inner as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(op_id)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "argreduce",
                    push,
                    groups1d(outer * inner, 256),
                );
            }

            Op::LayerNorm2d { eps } => {
                // x [N,C,H,W], gamma, beta [C].
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let beta = node.inputs[2];
                let xd = dims(graph, x);
                let (nn, cc, hw) = (xd[0], xd[1], xd[2] * xd[3]);
                let positions = nn * hw;
                let push = Push::default()
                    .u(positions as u32)
                    .u(cc as u32)
                    .u(hw as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, beta))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "layernorm2d",
                    push,
                    groups1d(positions, 64),
                );
            }

            Op::Pool {
                kind,
                kernel_size,
                stride,
                padding,
            } => {
                // 2-D pooling on NCHW (kernel_size.len() == 2).
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let od = dims(graph, out);
                let (nn, cc, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let (oh, ow) = (od[2], od[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let (sh, sw) = (stride[0], stride[1]);
                let (ph, pw) = (padding[0], padding[1]);
                let kind_id = reduce_id(*kind); // Max=2, Mean=1
                let push = Push::default()
                    .us(&[nn as u32, cc as u32, hh as u32, ww as u32])
                    .us(&[oh as u32, ow as u32])
                    .us(&[
                        kh as u32, kw as u32, sh as u32, sw as u32, ph as u32, pw as u32,
                    ])
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .u(kind_id)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "pool2d",
                    push,
                    groups1d(nn * cc * oh * ow, 64),
                );
            }

            Op::MaxPool2dBackward {
                kernel_size,
                stride,
                padding,
            } => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let xd = dims(graph, x);
                let dyd = dims(graph, dy);
                let (nn, cc, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let (oh, ow) = (dyd[2], dyd[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let sh = stride.first().copied().unwrap_or(1);
                let sw = stride.get(1).copied().unwrap_or(1);
                let ph = padding.first().copied().unwrap_or(0);
                let pw = padding.get(1).copied().unwrap_or(0);
                let push = Push::default()
                    .us(&[nn as u32, cc as u32, hh as u32, ww as u32])
                    .us(&[oh as u32, ow as u32])
                    .us(&[
                        kh as u32, kw as u32, sh as u32, sw as u32, ph as u32, pw as u32,
                    ])
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "maxpool2d_backward",
                    push,
                    groups1d(nn * cc * hh * ww, 64),
                );
            }

            Op::ResizeNearest2x => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let (nn, cc, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let push = Push::default()
                    .us(&[nn as u32, cc as u32, hh as u32, ww as u32])
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "resize2x",
                    push,
                    groups1d(nn * cc * hh * 4 * ww, 256),
                );
            }

            Op::GroupedMatMul => {
                // inputs: [input [M,K], weight [E,K,N], expert_idx [M]] → [M,N]
                let input = node.inputs[0];
                let weight = node.inputs[1];
                let idx = node.inputs[2];
                // Checked, not trusted: `n` comes off the expert bank while the
                // output slot is sized from the node's shape, so a bank still in
                // `[E, N, K]` order silently under- or over-writes it.
                let gd = rlx_ir::shape::grouped_matmul_dims(
                    &graph.node(input).shape,
                    &graph.node(weight).shape,
                    Some(&graph.node(out).shape),
                )
                .unwrap_or_else(|e| panic!("rlx-vulkan: node {:?}: {e}", out));
                let (m, k, n) = (gd.m, gd.k, gd.n);
                let push = Push::default()
                    .u(m as u32)
                    .u(k as u32)
                    .u(n as u32)
                    .u(binder.off(arena, input))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, idx))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "grouped_matmul",
                    push,
                    (ceil_div(n, 16), ceil_div(m, 16), 1),
                );
            }

            Op::ScaledGroupedMatMul {
                lhs_format,
                rhs_format,
                scale_layout,
                has_bias,
            } => {
                // Native MXFP4 (E2M1) grouped decode-GEMM. The .comp specializes
                // the FP4 E2M1 codec (the MX default); other ScaledFormats are
                // not lowered natively on Vulkan.
                assert!(
                    *lhs_format == rlx_ir::ScaledFormat::F4E2M1
                        && *rhs_format == rlx_ir::ScaledFormat::F4E2M1,
                    "rlx-vulkan: ScaledGroupedMatMul native path is MXFP4 (F4E2M1) only, got \
                     {lhs_format:?}×{rhs_format:?}"
                );
                // input codes [M,K], weight codes [E,N,K], input_s, weight_s,
                // expert_idx [M], (bias [E,N]).
                let input = node.inputs[0];
                let weight = node.inputs[1];
                let is = node.inputs[2];
                let ws = node.inputs[3];
                let idx = node.inputs[4];
                let id = dims(graph, input);
                let wd = dims(graph, weight);
                let (m, k) = (id[id.len() - 2], id[id.len() - 1]);
                let n = wd[wd.len() - 2]; // weight [E, N, K]
                let ne = wd[0];
                let (scale_mode, block) = scale_layout.mode_block();
                let bias_off = if *has_bias {
                    binder.off(arena, node.inputs[5])
                } else {
                    0
                };
                let push = Push::default()
                    .u(m as u32)
                    .u(k as u32)
                    .u(n as u32)
                    .u(ne as u32)
                    .u(binder.off(arena, input))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, is))
                    .u(binder.off(arena, ws))
                    .u(binder.off(arena, idx))
                    .u(binder.off(arena, out))
                    .u(bias_off)
                    .u(scale_mode)
                    .u(block)
                    .u(u32::from(*has_bias))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "scaled_grouped_matmul_decode",
                    push,
                    (ceil_div(n, 16), ceil_div(m, 16), 1),
                );
            }

            Op::Conv {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                // Opt-in CPU path for diagnosing SPIR-V conv2d (Kokoro ISTFTNet).
                if rlx_ir::env::var("RLX_VULKAN_HOST_CONV").as_deref() == Some("1") {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                } else {
                    // 2-D conv (kernel_size.len() == 2). inputs: [x, weight, bias?].
                    let x = node.inputs[0];
                    let weight = node.inputs[1];
                    let has_bias = node.inputs.len() > 2;
                    let bias = if has_bias { node.inputs[2] } else { weight };
                    let xd = dims(graph, x);
                    let od = dims(graph, out);
                    let (nn, cin, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                    let (cout, oh, ow) = (od[1], od[2], od[3]);
                    let (kh, kw) = (kernel_size[0], kernel_size[1]);
                    let (sh, sw) = (stride[0], stride[1]);
                    let (ph, pw) = (padding[0], padding[1]);
                    let (dh, dw) = (dilation[0], dilation[1]);
                    let push = Push::default()
                        .us(&[nn as u32, cin as u32, hh as u32, ww as u32])
                        .us(&[cout as u32, kh as u32, kw as u32])
                        .us(&[oh as u32, ow as u32])
                        .us(&[
                            sh as u32, sw as u32, ph as u32, pw as u32, dh as u32, dw as u32,
                        ])
                        .u(*groups as u32)
                        .u(if has_bias { 1 } else { 0 })
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, weight))
                        .u(binder.off(arena, bias))
                        .u(binder.off(arena, out))
                        .bytes();
                    let (kernel, grid) =
                        conv_dispatch(*groups, [kh, kw], [sh, sw], [dh, dw], nn, cout, oh, ow);
                    push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, grid);
                }
            }

            Op::ConvTranspose2d {
                kernel_size,
                stride,
                padding,
                dilation,
                output_padding: _,
                groups,
            } => {
                let x = node.inputs[0];
                let weight = node.inputs[1];
                let xd = dims(graph, x);
                let od = dims(graph, out);
                let (nn, cin, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let (cout, oh, ow) = (od[1], od[2], od[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, hh as u32, ww as u32])
                    .us(&[cout as u32, oh as u32, ow as u32])
                    .us(&[kh as u32, kw as u32])
                    .us(&[
                        stride[0] as u32,
                        stride[1] as u32,
                        padding[0] as u32,
                        padding[1] as u32,
                        dilation[0] as u32,
                        dilation[1] as u32,
                    ])
                    .u((*groups).max(1) as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "conv_transpose2d",
                    push,
                    groups1d(nn * cout * oh * ow, 64),
                );
            }

            Op::Conv2dBackwardInput {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                // inputs [dy, w]; output dx [n, c_in, h, w].
                let dy = node.inputs[0];
                let weight = node.inputs[1];
                let dyd = dims(graph, dy);
                let dxd = dims(graph, out);
                let (nn, cin, hh, ww) = (dxd[0], dxd[1], dxd[2], dxd[3]);
                let (cout, oh, ow) = (dyd[1], dyd[2], dyd[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let sh = stride.first().copied().unwrap_or(1);
                let sw = stride.get(1).copied().unwrap_or(1);
                let ph = padding.first().copied().unwrap_or(0);
                let pw = padding.get(1).copied().unwrap_or(0);
                let dh = dilation.first().copied().unwrap_or(1);
                let dw = dilation.get(1).copied().unwrap_or(1);
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, cout as u32])
                    .us(&[hh as u32, ww as u32])
                    .us(&[oh as u32, ow as u32])
                    .us(&[kh as u32, kw as u32])
                    .us(&[
                        sh as u32, sw as u32, ph as u32, pw as u32, dh as u32, dw as u32,
                    ])
                    .u((*groups).max(1) as u32)
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "conv2d_backward_input",
                    push,
                    groups1d(nn * cin * hh * ww, 64),
                );
            }

            Op::Conv2dBackwardWeight {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let xd = dims(graph, x);
                let dyd = dims(graph, dy);
                let (nn, cin, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let (cout, oh, ow) = (dyd[1], dyd[2], dyd[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let sh = stride.first().copied().unwrap_or(1);
                let sw = stride.get(1).copied().unwrap_or(1);
                let ph = padding.first().copied().unwrap_or(0);
                let pw = padding.get(1).copied().unwrap_or(0);
                let dh = dilation.first().copied().unwrap_or(1);
                let dw = dilation.get(1).copied().unwrap_or(1);
                let g = (*groups).max(1);
                let cin_pg = cin / g;
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, cout as u32])
                    .us(&[hh as u32, ww as u32])
                    .us(&[oh as u32, ow as u32])
                    .us(&[kh as u32, kw as u32])
                    .us(&[
                        sh as u32, sw as u32, ph as u32, pw as u32, dh as u32, dw as u32,
                    ])
                    .u(g as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "conv2d_backward_weight",
                    push,
                    groups1d(cout * cin_pg * kh * kw, 64),
                );
            }

            Op::Conv3d {
                stride,
                padding,
                dilation,
                groups,
            } => {
                let x = node.inputs[0];
                let weight = node.inputs[1];
                let xd = dims(graph, x);
                let wd = dims(graph, weight);
                let od = dims(graph, out);
                let (nn, cin, d, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
                let (cout, kd, kh, kw) = (wd[0], wd[2], wd[3], wd[4]);
                let (d_out, h_out, w_out) = (od[2], od[3], od[4]);
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, cout as u32])
                    .us(&[d as u32, h as u32, w as u32])
                    .us(&[d_out as u32, h_out as u32, w_out as u32])
                    .us(&[kd as u32, kh as u32, kw as u32])
                    .us(&[
                        stride[0] as u32,
                        stride[1] as u32,
                        stride[2] as u32,
                        padding[0] as u32,
                        padding[1] as u32,
                        padding[2] as u32,
                        dilation[0] as u32,
                        dilation[1] as u32,
                        dilation[2] as u32,
                    ])
                    .u((*groups).max(1) as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "conv3d",
                    push,
                    groups1d(nn * cout * d_out * h_out * w_out, 64),
                );
            }

            Op::ConvTranspose3d {
                stride,
                padding,
                dilation,
                output_padding: _,
                groups,
            } => {
                let x = node.inputs[0];
                let weight = node.inputs[1];
                let xd = dims(graph, x);
                let wd = dims(graph, weight);
                let od = dims(graph, out);
                let (nn, cin, d, h, w) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
                let (cout, kd, kh, kw) = (od[1], wd[2], wd[3], wd[4]);
                let (d_out, h_out, w_out) = (od[2], od[3], od[4]);
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, cout as u32])
                    .us(&[d as u32, h as u32, w as u32])
                    .us(&[d_out as u32, h_out as u32, w_out as u32])
                    .us(&[kd as u32, kh as u32, kw as u32])
                    .us(&[
                        stride[0] as u32,
                        stride[1] as u32,
                        stride[2] as u32,
                        padding[0] as u32,
                        padding[1] as u32,
                        padding[2] as u32,
                        dilation[0] as u32,
                        dilation[1] as u32,
                        dilation[2] as u32,
                    ])
                    .u((*groups).max(1) as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "conv_transpose3d",
                    push,
                    groups1d(nn * cout * d_out * h_out * w_out, 64),
                );
            }

            Op::FusedConvBiasAct {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                activation,
                has_residual,
            } => {
                // 2-D only (matches FuseConvBiasAct). Plain conv into `out`, then
                // bias + optional residual + activation epilogue in-place.
                let x = node.inputs[0];
                let weight = node.inputs[1];
                let bias = node.inputs[2];
                let xd = dims(graph, x);
                let od = dims(graph, out);
                let (nn, cin, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let (cout, oh, ow) = (od[1], od[2], od[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, hh as u32, ww as u32])
                    .us(&[cout as u32, kh as u32, kw as u32])
                    .us(&[oh as u32, ow as u32])
                    .us(&[
                        stride[0] as u32,
                        stride[1] as u32,
                        padding[0] as u32,
                        padding[1] as u32,
                        dilation[0] as u32,
                        dilation[1] as u32,
                    ])
                    .u(*groups as u32)
                    .u(0) // bias applied in epilogue
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, weight))
                    .u(binder.off(arena, bias))
                    .u(binder.off(arena, out))
                    .bytes();
                let (kernel, grid) = conv_dispatch(
                    *groups,
                    [kh, kw],
                    [stride[0], stride[1]],
                    [dilation[0], dilation[1]],
                    nn,
                    cout,
                    oh,
                    ow,
                );
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, grid);
                let act = match activation {
                    None => 0xFFFFu32,
                    Some(a) => act_id(*a),
                };
                let (has_res, res_off) = if *has_residual {
                    (1u32, binder.off(arena, node.inputs[3]))
                } else {
                    (0u32, 0u32)
                };
                let total = nn * cout * oh * ow;
                let ep = Push::default()
                    .u(total as u32)
                    .u((oh * ow) as u32)
                    .u(cout as u32)
                    .u(binder.off(arena, out))
                    .u(1)
                    .u(binder.off(arena, bias))
                    .u(act)
                    .u(has_res)
                    .u(res_off)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "conv_bias_act_epilogue",
                    ep,
                    groups1d(total, 256),
                );
            }

            Op::LayerNormBackwardInput { eps, .. } => {
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let dy = node.inputs[2];
                let xd = dims(graph, x);
                let h = *xd.last().unwrap_or(&1);
                let rows = numel(&xd) / h.max(1);
                let push = Push::default()
                    .u(rows as u32)
                    .u(h as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .bytes();
                // Long rows: a workgroup each, as the forward norms.
                let (kernel, groups) = if h >= 128 && rows <= COOP_ATTENTION_MAX_ROWS {
                    ("layer_norm_backward_input_row", (rows as u32, 1, 1))
                } else {
                    ("layer_norm_backward_input", groups1d(rows, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::LayerNormBackwardGamma { eps, .. } => {
                let x = node.inputs[0];
                let dy = node.inputs[1];
                let xd = dims(graph, x);
                let h = *xd.last().unwrap_or(&1);
                let rows = numel(&xd) / h.max(1);
                let push = Push::default()
                    .u(rows as u32)
                    .u(h as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "layer_norm_backward_gamma",
                    push,
                    groups1d(1, 64),
                );
            }

            Op::RmsNormBackwardInput { eps, .. }
            | Op::RmsNormBackwardGamma { eps, .. }
            | Op::RmsNormBackwardBeta { eps, .. } => {
                let x = node.inputs[0];
                let gamma = node.inputs[1];
                let beta = node.inputs[2];
                let dy = node.inputs[3];
                let xd = dims(graph, x);
                let h = *xd.last().unwrap_or(&1);
                let rows = numel(&xd) / h.max(1);
                let wrt = match &node.op {
                    Op::RmsNormBackwardInput { .. } => 0u32,
                    Op::RmsNormBackwardGamma { .. } => 1u32,
                    Op::RmsNormBackwardBeta { .. } => 2u32,
                    _ => unreachable!(),
                };
                let push = Push::default()
                    .u(rows as u32)
                    .u(h as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, gamma))
                    .u(binder.off(arena, beta))
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .f(*eps)
                    .u(wrt)
                    .bytes();
                let groups = if wrt == 0 {
                    groups1d(rows, 64)
                } else {
                    groups1d(1, 64)
                };
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "rms_norm_backward",
                    push,
                    groups,
                );
            }

            Op::FftButterflyStage { stage, n_fft } => {
                let state = node.inputs[0];
                assert_eq!(
                    graph.node(state).shape.dtype(),
                    DType::F32,
                    "rlx-vulkan Op::FftButterflyStage requires F32 state"
                );
                let gate = node.inputs[1];
                let rev = node.inputs[2];
                let tw_re = node.inputs[3];
                let tw_im = node.inputs[4];
                let sd = dims(graph, state);
                let batch = if sd.len() >= 2 {
                    numel(&sd[..sd.len() - 2])
                } else {
                    1
                };
                let half = (*n_fft as usize / 2).max(1);
                let push = Push::default()
                    .u(batch as u32)
                    .u(*n_fft)
                    .u(*stage)
                    .u(half as u32)
                    .u(binder.off(arena, state))
                    .u(binder.off(arena, out))
                    .u(binder.off(arena, gate))
                    .u(binder.off(arena, rev))
                    .u(binder.off(arena, tw_re))
                    .u(binder.off(arena, tw_im))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "fft_butterfly_stage",
                    push,
                    groups1d(batch * half, 64),
                );
            }

            Op::SelectiveScan { state_size } => {
                // inputs: [x, delta, a, b, c]; x,delta [B,S,H], a [H,N], b,c [B,S,N]
                let x = node.inputs[0];
                let delta = node.inputs[1];
                let a = node.inputs[2];
                let bmat = node.inputs[3];
                let cmat = node.inputs[4];
                let xd = dims(graph, x);
                let (bb, ss, hh) = (xd[0], xd[1], xd[2]);
                let nn = *state_size;
                let push = Push::default()
                    .u(bb as u32)
                    .u(ss as u32)
                    .u(hh as u32)
                    .u(nn as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, delta))
                    .u(binder.off(arena, a))
                    .u(binder.off(arena, bmat))
                    .u(binder.off(arena, cmat))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "selective_scan",
                    push,
                    groups1d(bb * hh, 64),
                );
            }

            Op::Mamba2 {
                head_dim,
                state_size,
            } => {
                if *state_size > 256 {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                } else {
                    let x = node.inputs[0];
                    let xd = dims(graph, x); // [B,S,H,P]
                    let (batch, seq, heads) = (xd[0], xd[1], xd[2]);
                    let push = Push::default()
                        .u(batch as u32)
                        .u(seq as u32)
                        .u(heads as u32)
                        .u(*head_dim as u32)
                        .u(*state_size as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, node.inputs[1]))
                        .u(binder.off(arena, node.inputs[2]))
                        .u(binder.off(arena, node.inputs[3]))
                        .u(binder.off(arena, node.inputs[4]))
                        .u(binder.off(arena, out))
                        .u(seq as u32)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "mamba2",
                        push,
                        groups1d(batch * heads * *head_dim, 64),
                    );
                }
            }

            Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let x = node.inputs[0];
                let xd = dims(graph, x); // [B,S,In]
                let (batch, seq, input_size) = (xd[0], xd[1], xd[2]);
                let hidden = *hidden_size;
                let simple = *num_layers == 1 && !*bidirectional && !*carry && hidden <= 256;
                let gpu = lstm_scratch_elems(graph, node)
                    .zip(attn_scratch)
                    .filter(|&(need, scr)| need <= scr.len as usize);
                if let Some((_, scr)) = gpu {
                    // Per layer: the input projection of every (batch, t) row
                    // for both directions, then the recurrence, as the CPU
                    // reference splits it; W_hh is transposed first so the
                    // recurrence reads it coalesced. Scratch:
                    // [zin | layer A | layer B | W_hhᵀ].
                    let dirs = if *bidirectional { 2 } else { 1 };
                    let rows = batch * seq;
                    let four_h = 4 * hidden;
                    let out_w = dirs * hidden;
                    let zin = scr.start;
                    let layer_buf = [
                        zin + (dirs * rows * four_h) as u32,
                        zin + (dirs * rows * four_h + rows * out_w) as u32,
                    ];
                    let wt = zin + (dirs * rows * four_h + 2 * rows * out_w) as u32;
                    let used = SlotSpan {
                        start: scr.start,
                        len: (dirs * rows * four_h + 2 * rows * out_w + dirs * four_h * hidden)
                            as u32,
                    };
                    let span = |id: NodeId| SlotSpan {
                        start: crate::buffer::raw_elem_off(arena.elem_offset(id)),
                        len: arena.slot_elems(id) as u32,
                    };
                    let mut reads: Vec<SlotSpan> = node
                        .inputs
                        .iter()
                        .filter(|&&id| arena.has(id))
                        .map(|&id| span(id))
                        .collect();
                    reads.push(used);
                    let (w_ih, w_hh, bias) = (
                        binder.off(arena, node.inputs[1]),
                        binder.off(arena, node.inputs[2]),
                        binder.off(arena, node.inputs[3]),
                    );
                    let x_off = binder.off(arena, x);
                    let out_off = binder.off(arena, out);
                    let mut wih_cursor = 0u32;
                    let mut in_l = input_size;
                    for l in 0..*num_layers {
                        let last = l + 1 == *num_layers;
                        let src = if l == 0 {
                            x_off
                        } else {
                            layer_buf[(l - 1) % 2]
                        };
                        let dst = if last { out_off } else { layer_buf[l % 2] };
                        let proj = Push::default()
                            .u(rows as u32)
                            .u(in_l as u32)
                            .u(four_h as u32)
                            .u(src)
                            .u(w_ih + wih_cursor)
                            .u(bias + (l * dirs * four_h) as u32)
                            .u(zin)
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "lstm_proj",
                            proj,
                            (ceil_div(four_h, 16), ceil_div(rows, 16), dirs as u32),
                        );
                        deps.push(StepDep {
                            reads: reads.clone(),
                            write: used,
                        });
                        let tr = Push::default()
                            .u(four_h as u32)
                            .u(hidden as u32)
                            .u(w_hh + (l * dirs * four_h * hidden) as u32)
                            .u(wt)
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "lstm_whh_t",
                            tr,
                            (ceil_div(hidden, 16), ceil_div(four_h, 16), dirs as u32),
                        );
                        deps.push(StepDep {
                            reads: reads.clone(),
                            write: used,
                        });
                        let rec = Push::default()
                            .u(batch as u32)
                            .u(seq as u32)
                            .u(hidden as u32)
                            .u(zin)
                            .u(wt)
                            .u(dst)
                            .u(out_w as u32)
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "lstm_rec",
                            rec,
                            (batch as u32, dirs as u32, 1),
                        );
                        deps.push(StepDep {
                            reads: reads.clone(),
                            write: if last { span(out) } else { used },
                        });
                        wih_cursor += (dirs * four_h * in_l) as u32;
                        in_l = out_w;
                    }
                } else if simple {
                    let push = Push::default()
                        .u(batch as u32)
                        .u(seq as u32)
                        .u(input_size as u32)
                        .u(hidden as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, node.inputs[1]))
                        .u(binder.off(arena, node.inputs[2]))
                        .u(binder.off(arena, node.inputs[3]))
                        .u(binder.off(arena, out))
                        .u(seq as u32)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "lstm",
                        push,
                        groups1d(batch, 64),
                    );
                } else {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                }
            }

            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let x = node.inputs[0];
                let xd = dims(graph, x); // [B,S,In]
                let (batch, seq, input_size) = (xd[0], xd[1], xd[2]);
                let hidden = *hidden_size;
                let simple = *num_layers == 1 && !*bidirectional && !*carry && hidden <= 256;
                if simple {
                    let push = Push::default()
                        .u(batch as u32)
                        .u(seq as u32)
                        .u(input_size as u32)
                        .u(hidden as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, node.inputs[1]))
                        .u(binder.off(arena, node.inputs[2]))
                        .u(binder.off(arena, node.inputs[3]))
                        .u(binder.off(arena, node.inputs[4]))
                        .u(binder.off(arena, out))
                        .u(seq as u32)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "gru",
                        push,
                        groups1d(batch, 64),
                    );
                } else {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                }
            }

            Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
                relu,
            } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let (batch, seq, input_size) = (xd[0], xd[1], xd[2]);
                let hidden = *hidden_size;
                let simple = *num_layers == 1 && !*bidirectional && !*carry && hidden <= 256;
                if simple {
                    let push = Push::default()
                        .u(batch as u32)
                        .u(seq as u32)
                        .u(input_size as u32)
                        .u(hidden as u32)
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, node.inputs[1]))
                        .u(binder.off(arena, node.inputs[2]))
                        .u(binder.off(arena, node.inputs[3]))
                        .u(binder.off(arena, out))
                        .u(seq as u32)
                        .u(u32::from(*relu))
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "rnn",
                        push,
                        groups1d(batch, 64),
                    );
                } else {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                }
            }

            Op::Im2Col {
                kernel_size,
                stride,
                padding,
                dilation,
            } => {
                // x [N,Cin,H,W] → [N*Ho*Wo, Cin*kH*kW]. out dims give Ho*Wo / cols.
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let (nn, cin, hh, ww) = (xd[0], xd[1], xd[2], xd[3]);
                let (kh, kw) = (kernel_size[0], kernel_size[1]);
                let (sh, sw) = (stride[0], stride[1]);
                let (ph, pw) = (padding[0], padding[1]);
                let (dh, dw) = (dilation[0], dilation[1]);
                let eff_h = dh * (kh - 1) + 1;
                let eff_w = dw * (kw - 1) + 1;
                let ho = (hh + 2 * ph - eff_h) / sh + 1;
                let wo = (ww + 2 * pw - eff_w) / sw + 1;
                let push = Push::default()
                    .us(&[nn as u32, cin as u32, hh as u32, ww as u32])
                    .us(&[ho as u32, wo as u32])
                    .us(&[
                        kh as u32, kw as u32, sh as u32, sw as u32, ph as u32, pw as u32,
                        dh as u32, dw as u32,
                    ])
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "im2col",
                    push,
                    groups1d(nn * ho * wo * cin * kh * kw, 256),
                );
            }

            Op::ScatterAdd { axis } => {
                // The kernel implements the axis-0 form only;
                // `rlx_fusion::LowerScatterAddAxis` normalizes every other axis
                // before lowering. Reaching here with axis != 0 would scatter
                // along the wrong dimension in silence.
                assert_eq!(
                    *axis, 0,
                    "rlx-vulkan: ScatterAdd axis {axis} reached the backend; \
                     LowerScatterAddAxis must run first"
                );
                // updates [U, ...trailing], indices [U] → out [out_dim, ...trailing]
                let updates = node.inputs[0];
                let indices = node.inputs[1];
                let ud = dims(graph, updates);
                let od = dims(graph, out);
                let num_updates = ud[0];
                let trailing = numel(&ud[1..]);
                let out_dim = od[0];
                let (upd_off, idx_off, out_off) = (
                    binder.off(arena, updates),
                    binder.off(arena, indices),
                    binder.off(arena, out),
                );
                let push = |mode: Option<u32>| {
                    let p = Push::default()
                        .u(out_dim as u32)
                        .u(trailing as u32)
                        .u(num_updates as u32)
                        .u(upd_off)
                        .u(idx_off)
                        .u(out_off);
                    match mode {
                        Some(m) => p.u(m).bytes(),
                        None => p.bytes(),
                    }
                };
                // `scatter_add` scans all updates per output element
                // (deterministic, out_dim * U work); past SCATTER_SCAN_MAX
                // that takes seconds, so zero then add per update with atomics.
                if (out_dim as u64) * (num_updates as u64) <= SCATTER_SCAN_MAX {
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "scatter_add",
                        push(None),
                        groups1d(out_dim * trailing, 256),
                    );
                } else {
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "scatter_add_atomic",
                        push(Some(0)),
                        groups1d(out_dim * trailing, 256),
                    );
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "scatter_add_atomic",
                        push(Some(1)),
                        groups1d(num_updates * trailing, 256),
                    );
                }
            }

            Op::TopK { k } => {
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let n = *xd.last().unwrap_or(&1);
                let rows = numel(&xd) / n.max(1);
                let push = Push::default()
                    .u(rows as u32)
                    .u(n as u32)
                    .u(*k as u32)
                    .u(binder.off(arena, x))
                    .u(binder.off(arena, out))
                    .bytes();
                // A workgroup per row, 2-D past the per-dimension limit.
                let gx = rows.clamp(1, 65535);
                let gy = rows.div_ceil(gx).max(1);
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "topk",
                    push,
                    (gx as u32, gy as u32, 1),
                );
            }

            // GGUF K-quant / Q1_0 dequant + matmul. Q1_0 prefill (m>1) uses the
            // tiled GEMM kernel (Metal/wgpu parity). Decode GEMV (m==1) and
            // Q4_K/Q6_K prefill keep the row-loop GEMV. Other schemes → host.
            Op::DequantMatMul { scheme } => {
                use rlx_ir::quant::QuantScheme;
                let x = node.inputs[0];
                let xd = dims(graph, x);
                let od = dims(graph, out);
                let n = *od.last().unwrap_or(&1);
                let m = numel(&od) / n.max(1);
                let k = numel(&xd) / m.max(1);
                if let Some((kind, bits, gs)) = scheme.mlx_gpu_launch() {
                    // The native SPIR-V `dequant_matmul_mlx` kernel is currently
                    // wrong (per-layer cos ~0.96 vs CPU; host-delegate is bit-
                    // exact). Host-delegate MLX dequant by default until the
                    // kernel is fixed; opt into the native path with
                    // `RLX_VULKAN_MLX_NATIVE=1`.
                    if rlx_gpu_host::mlx_dequant_gpu_disabled()
                        || !rlx_ir::env::flag("RLX_VULKAN_MLX_NATIVE")
                        || !k.is_multiple_of(gs as usize)
                        || m < 1
                        || n < 1
                    {
                        steps.push(Step::Host {
                            op: node.op.clone(),
                            out: node.id,
                            out_shape: node.shape.clone(),
                            inputs: node.inputs.clone(),
                        });
                    } else {
                        let w = node.inputs[1];
                        let scale = node.inputs[2];
                        let zp = node.inputs[3];
                        // One workgroup per (col, row_tile); local_size=256
                        // stages X + splits K (matches Metal/CUDA GEMM).
                        const TM: usize = 8;
                        let n_row_tiles = m.div_ceil(TM);
                        let total = n * n_row_tiles;
                        let push = Push::default()
                            .u(m as u32)
                            .u(k as u32)
                            .u(n as u32)
                            .u(kind)
                            .u(bits)
                            .u(gs)
                            .u(binder.off(arena, x))
                            .u(binder.off(arena, w))
                            .u(binder.off(arena, scale))
                            .u(binder.off(arena, zp))
                            .u(binder.off(arena, out))
                            .bytes();
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            "dequant_matmul_mlx",
                            push,
                            (total as u32, 1, 1),
                        );
                    }
                } else {
                    let gpu_scheme = match scheme {
                        QuantScheme::GgufQ4K => Some((0u32, 256usize)),
                        QuantScheme::GgufQ6K => Some((1u32, 256usize)),
                        QuantScheme::GgufQ1_0 => Some((2u32, 128usize)),
                        // Decode only: the GEMV runs one dispatch per row, so a
                        // prompt-length m costs m × (layers × 7) dispatches —
                        // 150 s for a 297-token prefill, against ~10 s on the
                        // exact host path that `None` falls back to.
                        QuantScheme::GgufQ2_0 if m == 1 => Some((3u32, 128usize)),
                        _ => None,
                    };
                    match gpu_scheme {
                        // Q1_0 prefill: one tiled GEMM (1-D grid — MoltenVK dropped
                        // the Y dimension of the earlier 2-D dispatch).
                        Some((2, blk)) if m > 1 && k.is_multiple_of(blk) && n >= 1 => {
                            let w = node.inputs[1];
                            const TM: usize = 8;
                            let n_row_tiles = m.div_ceil(TM);
                            let total = n * n_row_tiles;
                            let push = Push::default()
                                .u(m as u32)
                                .u(k as u32)
                                .u(n as u32)
                                .u(binder.off(arena, x))
                                .u(binder.off(arena, w))
                                .u(binder.off(arena, out))
                                .bytes();
                            push_gpu_step(
                                &mut binder,
                                &mut steps,
                                &mut deps,
                                "dequant_gemm_q1_0",
                                push,
                                groups1d(total, 64),
                            );
                        }
                        // Decode (m==1) or Q4_K/Q6_K prefill: row-loop GEMV on-device.
                        Some((sc, blk)) if k.is_multiple_of(blk) && n >= 1 && m >= 1 => {
                            let w = node.inputs[1];
                            let x_base = binder.off(arena, x);
                            let out_base = binder.off(arena, out);
                            for r in 0..m {
                                let push = Push::default()
                                    .u(n as u32)
                                    .u(k as u32)
                                    .u(x_base + (r * k) as u32)
                                    .u(binder.off(arena, w))
                                    .u(out_base + (r * n) as u32)
                                    .u(sc)
                                    .bytes();
                                push_gpu_step(
                                    &mut binder,
                                    &mut steps,
                                    &mut deps,
                                    "dequant_matmul",
                                    push,
                                    groups1d(n, 64),
                                );
                            }
                        }
                        _ => {
                            steps.push(Step::Host {
                                op: node.op.clone(),
                                out: node.id,
                                out_shape: node.shape.clone(),
                                inputs: node.inputs.clone(),
                            });
                        }
                    }
                }
            }

            // Native on-device FFT for f32 power-of-two rows up to 1024
            // (one workgroup per batch row, radix-2 in shared memory). Larger
            // n / non-f32 fall back to the host path. This keeps `Op::Fft` off
            // the host-fallback path, which crashes on discrete GPUs.
            Op::Fft { inverse, norm, .. } => {
                let x = node.inputs[0];
                let in_shape = graph.node(x).shape.clone();
                let meta = rlx_ir::fft_meta(&in_shape);
                let native = matches!(in_shape.dtype(), DType::F32)
                    && meta.n_complex.is_power_of_two()
                    && meta.n_complex >= 2
                    && meta.n_complex <= 1024
                    && !is_weight_elem(binder.off(arena, x))
                    && !is_weight_elem(binder.off(arena, out));
                if native {
                    let scale = norm.output_scale(meta.n_complex, *inverse) as f32;
                    let push = Push::default()
                        .u(binder.off(arena, x))
                        .u(binder.off(arena, out))
                        .u(meta.n_complex as u32)
                        .u((meta.n_complex as u32).trailing_zeros())
                        .u(if *inverse { 1 } else { 0 })
                        .f(scale)
                        .u(meta.outer as u32)
                        .u(0)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "fft",
                        push,
                        (meta.outer as u32, 1, 1),
                    );
                } else {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                }
            }

            // Core SPD-manifold ops run on the CPU reference in F64 (their
            // eigen-decompositions have no SPIR-V kernel). Distinct from the
            // generic host-fallback below because the f32↔f64 conversion lives
            // in `crate::spd::eval`, not the thunk-based `host::eval`.
            op if crate::spd::is_spd_host(op) => {
                steps.push(Step::SpdHost {
                    op: node.op.clone(),
                    out: node.id,
                    out_shape: node.shape.clone(),
                    inputs: node.inputs.clone(),
                });
            }

            Op::Scan { .. } => {
                steps.push(Step::ScanHost {
                    desc: rlx_cpu::rlx_scan_host_desc!(graph, node, |id| arena.byte_offset(id)),
                });
            }

            Op::ScanBackward { .. }
            | Op::ScanBackwardXs { .. }
            | Op::DenseSolve
            | Op::BatchedDenseSolve
            | Op::Cholesky
            | Op::TriangularSolve { .. }
            | Op::Det
            | Op::LogDet
            | Op::Sort { .. }
            | Op::Svd { .. }
            | Op::Qr { .. }
            | Op::ArgSort { .. }
            | Op::LogMel
            | Op::LogMelBackward => {
                // DenseSolve / Cholesky / TriangularSolve / Det / LogDet →
                // rlx-cpu LAPACK on the mapped f32 arena (same HostOpDesc
                // contract as wgpu). LogMel has no SPIR-V twin.
                steps.push(Step::HostOp {
                    desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.byte_offset(id)),
                });
            }

            Op::CumsumBackward { exclusive, .. } => {
                let dy = node.inputs[0];
                let xd = dims(graph, dy);
                let cols = *xd.last().unwrap_or(&1);
                let rows = numel(&xd) / cols.max(1);
                let push = Push::default()
                    .u(rows as u32)
                    .u(cols as u32)
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, out))
                    .u(if *exclusive { 1 } else { 0 });
                // A suffix sum: the row scan run from the end.
                let (kernel, push, groups) = if workgroup_per_row(rows, cols) {
                    ("cumscan_row", push.u(0).u(1).bytes(), (rows as u32, 1, 1))
                } else {
                    ("cumsum_backward", push.bytes(), groups1d(rows, 64))
                };
                push_gpu_step(&mut binder, &mut steps, &mut deps, kernel, push, groups);
            }

            Op::GatherBackward { axis } => {
                let dy = node.inputs[0];
                let idx = node.inputs[1];
                let dy_d = dims(graph, dy);
                let out_d = dims(graph, out);
                let rank = out_d.len();
                let ax = if *axis < 0 {
                    (rank as i32 + *axis) as usize
                } else {
                    *axis as usize
                };
                let outer = numel(&dy_d[..ax]).max(1);
                let num_idx = dims(graph, idx).get(ax).copied().unwrap_or(1);
                let trailing = numel(&dy_d[ax + 1..]).max(1);
                let axis_dim = out_d.get(ax).copied().unwrap_or(1);
                let push = Push::default()
                    .u(outer as u32)
                    .u(axis_dim as u32)
                    .u(num_idx as u32)
                    .u(trailing as u32)
                    .u(binder.off(arena, dy))
                    .u(binder.off(arena, idx))
                    .u(binder.off(arena, out))
                    .bytes();
                let n_zero = outer * axis_dim * trailing;
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "gather_backward_zero",
                    push.clone(),
                    groups1d(n_zero, 256),
                );
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "gather_backward_acc",
                    push,
                    groups1d(outer, 1),
                );
            }

            Op::WelchPeaks { k, n_segments } => {
                let spec = node.inputs[0];
                let spec_shape = graph.node(spec).shape.clone();
                let meta = rlx_ir::audio::welch_peaks_meta(&spec_shape, *k, *n_segments)
                    .unwrap_or_else(|e| panic!("Op::WelchPeaks: {e}"));
                let use_gpu =
                    rlx_ir::audio::welch_peaks_gpu_native_eligible(&spec_shape, *k, *n_segments)
                        .unwrap_or(false);
                if use_gpu {
                    let push = Push::default()
                        .u(binder.off(arena, spec))
                        .u(binder.off(arena, out))
                        .u(meta.welch_batch as u32)
                        .u(meta.n_fft as u32)
                        .u(meta.n_segments as u32)
                        .u(meta.k as u32)
                        .u(meta.n_bins as u32)
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "welch_peaks",
                        push,
                        groups1d(meta.welch_batch, 64),
                    );
                } else {
                    steps.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.byte_offset(id)),
                    });
                }
            }

            Op::ScatterNd { .. }
            | Op::ScatterElements { .. }
            | Op::GatherNd { .. }
            | Op::GatherElements { .. } => {
                // f32-uniform arena: indices are float-encoded. Mirror wgpu —
                // HostOpDesc would set indices_i64 from IR dtype and re-read
                // float bits as i64 (Kitten alignment → NSF mush on NVIDIA).
                let thunk = rlx_cpu::rlx_indexing_thunk!(graph, node, |id| arena.byte_offset(id))
                    .force_indices_f32();
                // ...and *because* they are float-encoded, `gather_nd.comp` and
                // friends can read them directly. Whatever the shared planner or
                // the push-constant budget declines keeps the host route below.
                let planned = if rlx_ir::env::flag("RLX_VULKAN_INDEXING_HOST") {
                    None
                } else {
                    rlx_gpu_host::indexing_plan::plan_indexing(&thunk)
                };
                let planned = planned.filter(|l| {
                    // Overwrite only: no guaranteed f32 atomics in core Vulkan.
                    let overwrite = !matches!(
                        l.kind,
                        IndexKind::ScatterElements {
                            reduction: IndexReduction::Add,
                            ..
                        } | IndexKind::ScatterNd {
                            reduction: IndexReduction::Add,
                            ..
                        }
                    );
                    // Shapes and strides travel in the push block (no spare
                    // descriptor binding), so the meta budget is a hard cap.
                    overwrite && l.meta.len() <= INDEXING_META_WORDS
                });

                match planned {
                    Some(l) => {
                        let is_scatter =
                            matches!(node.op, Op::ScatterNd { .. } | Op::ScatterElements { .. });
                        let data_id = node.inputs[0];
                        let idx_id = node.inputs[1];
                        let upd_id = if is_scatter { node.inputs[2] } else { data_id };
                        let data_off = binder.off(arena, data_id);
                        let idx_off = binder.off(arena, idx_id);
                        let upd_off = binder.off(arena, upd_id);
                        let dst_off = binder.off(arena, out);

                        // Prologue: seed `dst` from `data` before any update
                        // lands (and, for ScatterElements, zero non-finite slots).
                        if let Some(pro) = l.prologue
                            && l.dst_len > 0
                        {
                            let push = Push::default()
                                .u(l.dst_len)
                                .u(data_off)
                                .u(dst_off)
                                .u(pro.src_len)
                                .u(pro.do_copy)
                                .u(pro.do_sanitize)
                                .bytes();
                            push_gpu_step(
                                &mut binder,
                                &mut steps,
                                &mut deps,
                                "indexing_copy_sanitize",
                                push,
                                groups1d(l.dst_len as usize, 256),
                            );
                        }

                        let mut meta = l.meta.clone();
                        meta.resize(INDEXING_META_WORDS, 0);
                        let (kernel, head) = match l.kind {
                            IndexKind::GatherNd {
                                k,
                                slice,
                                tuples_per_batch,
                                batch_stride,
                            } => (
                                "gather_nd",
                                Push::default()
                                    .u(l.n)
                                    .u(data_off)
                                    .u(idx_off)
                                    .u(dst_off)
                                    .u(k)
                                    .u(slice)
                                    .u(tuples_per_batch)
                                    .u(batch_stride),
                            ),
                            IndexKind::GatherElements {
                                rank,
                                axis,
                                axis_dim,
                                data_len,
                            } => (
                                "gather_elements",
                                Push::default()
                                    .u(l.n)
                                    .u(data_off)
                                    .u(idx_off)
                                    .u(dst_off)
                                    .u(data_len)
                                    .u(rank)
                                    .u(axis)
                                    .i(axis_dim),
                            ),
                            IndexKind::ScatterElements { rank, axis, .. } => (
                                "scatter_elements_nd",
                                Push::default()
                                    .u(l.n)
                                    .u(upd_off)
                                    .u(idx_off)
                                    .u(dst_off)
                                    .u(l.dst_len)
                                    .u(rank)
                                    .u(axis)
                                    .u(0),
                            ),
                            IndexKind::ScatterNd { k, slice, .. } => (
                                "scatter_nd_write",
                                Push::default()
                                    .u(l.n)
                                    .u(idx_off)
                                    .u(upd_off)
                                    .u(dst_off)
                                    .u(l.dst_len)
                                    .u(k)
                                    .u(slice)
                                    .u(0),
                            ),
                        };
                        push_gpu_step(
                            &mut binder,
                            &mut steps,
                            &mut deps,
                            kernel,
                            head.us(&meta).bytes(),
                            groups1d(l.n as usize, 256),
                        );
                    }
                    None => steps.push(Step::CpuIndexing { thunk }),
                }
            }

            // On-device Philox — the one-shot dispatch that replaces a
            // readback → CPU generator → upload stall per RNG node. Only the
            // Philox and Zero streams have a shader; `Ort`/`Bnns` are parity
            // streams and keep the host route below.
            //
            // The seed here is the compile-time one; `set_rng` patches it.
            Op::RngNormal { mean, scale, .. }
            | Op::RngUniform {
                low: mean,
                high: scale,
                ..
            } if rng_on_device(rng) => {
                let n = numel(&dims(graph, out));
                let (kernel, seed) = rng_fill(&node.op, rng);
                let push = Push::default()
                    .u(n as u32)
                    .u(binder.off(arena, out))
                    .f(*mean)
                    .f(*scale)
                    .u(seed as u32)
                    .u((seed >> 32) as u32)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    kernel,
                    push,
                    groups1d(n, 256),
                );
                rng_steps.push((steps.len() - 1, out));
            }

            // ── Native general low-precision path (`scaled_lowp_*.comp`) ──
            //
            // These four used to take the CPU host route even though the harder
            // grouped (MoE) variant already had a native decode kernel next
            // door. That one is MXFP4-only, so this is a full codec port
            // (`lowp_codec.inc`) rather than a rewire.
            Op::ScaledQuantScale {
                format,
                scale_layout,
            } => {
                let x_id = node.inputs[0];
                let xs = dims(graph, x_id);
                let cols = *xs.last().unwrap_or(&1) as u32;
                let rows = numel(&xs) as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                // Per-tensor is a single-invocation reduction; block modes write
                // one scale BYTE per block, four to an invocation.
                let threads = if scale_mode == 0 {
                    1
                } else {
                    (rows * cols.div_ceil(block.max(1))).div_ceil(4)
                } as usize;
                let push = Push::default()
                    .u(binder.off(arena, x_id))
                    .u(binder.off(arena, out))
                    .u(rows)
                    .u(cols)
                    .u(format.kernel_id())
                    .u(scale_mode)
                    .u(block)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "scaled_lowp_quant_scale",
                    push,
                    groups1d(threads, 256),
                );
            }
            Op::ScaledQuantize {
                format,
                scale_layout,
            } => {
                let x_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let xs = dims(graph, x_id);
                let cols = *xs.last().unwrap_or(&1) as u32;
                let rows = numel(&xs) as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let push = Push::default()
                    .u(binder.off(arena, x_id))
                    .u(binder.off(arena, scale_id))
                    .u(binder.off(arena, out))
                    .u(rows)
                    .u(cols)
                    .u(format.kernel_id())
                    .u(scale_mode)
                    .u(block)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "scaled_lowp_quantize",
                    push,
                    // One invocation per output WORD (four codes).
                    groups1d((rows * cols).div_ceil(4) as usize, 256),
                );
            }
            Op::ScaledDequantize {
                format,
                scale_layout,
            } => {
                let codes_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let cs = dims(graph, codes_id);
                let cols = *cs.last().unwrap_or(&1) as u32;
                let rows = numel(&cs) as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let push = Push::default()
                    .u(binder.off(arena, codes_id))
                    .u(binder.off(arena, scale_id))
                    .u(binder.off(arena, out))
                    .u(rows)
                    .u(cols)
                    .u(format.kernel_id())
                    .u(scale_mode)
                    .u(block)
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "scaled_lowp_dequantize",
                    push,
                    groups1d((rows * cols) as usize, 256),
                );
            }
            Op::ScaledMatMul {
                lhs_format,
                rhs_format,
                scale_layout,
                has_bias,
            } => {
                // TN: lhs [m,k], rhs [n,k] (K-last on both), out [m,n].
                let lhs_id = node.inputs[0];
                let rhs_id = node.inputs[1];
                let ls_id = node.inputs[2];
                let rs_id = node.inputs[3];
                let ld = dims(graph, lhs_id);
                let rd = dims(graph, rhs_id);
                let m = ld[ld.len() - 2] as u32;
                let k = ld[ld.len() - 1] as u32;
                let n = rd[rd.len() - 2] as u32;
                let (scale_mode, block) = scale_layout.mode_block();
                let bias_off = if *has_bias {
                    binder.off(arena, node.inputs[4])
                } else {
                    0
                };
                let push = Push::default()
                    .u(binder.off(arena, lhs_id))
                    .u(binder.off(arena, rhs_id))
                    .u(binder.off(arena, ls_id))
                    .u(binder.off(arena, rs_id))
                    .u(binder.off(arena, out))
                    .u(bias_off)
                    .u(m)
                    .u(k)
                    .u(n)
                    .u(lhs_format.kernel_id())
                    .u(rhs_format.kernel_id())
                    .u(scale_mode)
                    .u(block)
                    .u(u32::from(*has_bias))
                    .bytes();
                push_gpu_step(
                    &mut binder,
                    &mut steps,
                    &mut deps,
                    "scaled_lowp_matmul",
                    push,
                    // 16x16 output tiles, matching local_size in the shader.
                    (n.div_ceil(16), m.div_ceil(16), 1),
                );
            }

            // Dequantise a packed MoE expert stack to dense F32 `[E, K, N]`.
            //
            // Materialises `E*K*N` floats by definition — `dequant_grouped_matmul`
            // avoids that entirely and is the better choice when the consumer is
            // a grouped GEMM. This is for graphs that genuinely want dense expert
            // weights, where on-device still beats readback + CPU + upload of the
            // same tensor.
            Op::DequantMoEWeights { scheme } => {
                let w_id = node.inputs[0];
                let od = dims(graph, out);
                let gpu_scheme = match scheme {
                    rlx_ir::QuantScheme::GgufQ4K => Some(0u32),
                    rlx_ir::QuantScheme::GgufQ6K => Some(1u32),
                    rlx_ir::QuantScheme::GgufQ1_0 => Some(2u32),
                    _ => None,
                };
                // Output is declared `[E, K, N]`.
                let experts = od.first().copied().unwrap_or(0);
                let k = od.get(1).copied().unwrap_or(0);
                let n = od.get(2).copied().unwrap_or(0);
                let block_elems = scheme.gguf_block_size() as usize;
                let block_bytes = scheme.gguf_block_bytes() as usize;
                let slab_bytes = (k * n)
                    .checked_div(block_elems)
                    .map_or(0, |blocks| blocks * block_bytes);
                let eligible = gpu_scheme.is_some()
                    && od.len() == 3
                    && experts > 0
                    && k > 0
                    && n > 0
                    && block_elems > 0
                    && (k * n) % block_elems == 0
                    && slab_bytes % 4 == 0;
                if !eligible {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                } else {
                    let push = Push::default()
                        .u(k as u32)
                        .u(n as u32)
                        .u(experts as u32)
                        .u(binder.off(arena, w_id))
                        .u(binder.off(arena, out))
                        .u(slab_bytes as u32)
                        .u(gpu_scheme.unwrap_or(0))
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "dequant_moe_weights",
                        push,
                        groups1d(experts * k * n, 64),
                    );
                }
            }

            // Fused GGUF dequant + grouped (MoE) GEMM, for the three schemes
            // `dequant_grouped_matmul.comp` decodes. Decoding in the loop rather
            // than staging a dequantised slab is what keeps this viable on large
            // expert stacks — CUDA's grouped path needs `k*n*4` bytes of scratch
            // plus a host round trip to sort tokens by expert; this needs
            // neither.
            Op::DequantGroupedMatMul { scheme } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let idx_id = node.inputs[2];
                let in_dims = dims(graph, in_id);
                let out_dims = dims(graph, out);
                let gpu_scheme = match scheme {
                    rlx_ir::QuantScheme::GgufQ4K => Some(0u32),
                    rlx_ir::QuantScheme::GgufQ6K => Some(1u32),
                    rlx_ir::QuantScheme::GgufQ1_0 => Some(2u32),
                    _ => None,
                };
                let m = in_dims.first().copied().unwrap_or(0);
                let k = in_dims.get(1).copied().unwrap_or(0);
                let n = out_dims.last().copied().unwrap_or(0);
                let block_elems = scheme.gguf_block_size() as usize;
                let block_bytes = scheme.gguf_block_bytes() as usize;
                let slab_bytes = (k * n)
                    .checked_div(block_elems)
                    .map_or(0, |blocks| blocks * block_bytes);
                let total_bytes = graph.node(w_id).shape.num_elements().unwrap_or(0);
                let num_experts = total_bytes.checked_div(slab_bytes).unwrap_or(0);
                // The shader indexes whole blocks per row, so K must divide
                // evenly; and a slab has to be word-aligned for the expert
                // offset to convert to a word base.
                let eligible = gpu_scheme.is_some()
                    && m > 0
                    && k > 0
                    && n > 0
                    && num_experts > 0
                    && block_elems > 0
                    && k % block_elems == 0
                    && slab_bytes % 4 == 0;
                if !eligible {
                    steps.push(Step::Host {
                        op: node.op.clone(),
                        out: node.id,
                        out_shape: node.shape.clone(),
                        inputs: node.inputs.clone(),
                    });
                } else {
                    let push = Push::default()
                        .u(m as u32)
                        .u(n as u32)
                        .u(k as u32)
                        .u(binder.off(arena, in_id))
                        .u(binder.off(arena, w_id))
                        .u(binder.off(arena, idx_id))
                        .u(binder.off(arena, out))
                        .u(slab_bytes as u32)
                        .u(num_experts as u32)
                        .u(gpu_scheme.unwrap_or(0))
                        .bytes();
                    push_gpu_step(
                        &mut binder,
                        &mut steps,
                        &mut deps,
                        "dequant_grouped_matmul",
                        push,
                        groups1d(m * n, 64),
                    );
                }
            }

            op if is_host_fallback(op) => {
                steps.push(Step::Host {
                    op: node.op.clone(),
                    out: node.id,
                    out_shape: node.shape.clone(),
                    inputs: node.inputs.clone(),
                });
            }

            other => panic!(
                "rlx-vulkan: op {:?} reached the scheduler but has no kernel \
                 (should have been rejected at legalize). Pin this graph to Device::Cpu.",
                other.kind()
            ),
        }

        // Attach the node's memory footprint to each Step it just produced. GPU
        // steps read the node's input slots and write its output slot; host
        // steps get an entry too (kept parallel to `steps`, unused at record
        // time since host ops sit on their own segment boundary).
        let added = steps.len() - before;
        if added > 0 {
            let span = |id: NodeId| -> SlotSpan {
                if !arena.has(id) {
                    return SlotSpan::default();
                }
                SlotSpan {
                    // Barriers compare ranges in the *activation* buffer only;
                    // strip the weight tag so param spans don't look like 2 GiB+.
                    start: crate::buffer::raw_elem_off(arena.elem_offset(id)),
                    len: arena.slot_elems(id) as u32,
                }
            };
            let reads: Vec<SlotSpan> = node
                .inputs
                .iter()
                .filter(|&&id| arena.has(id))
                .map(|&id| span(id))
                .collect();
            let write = span(out);
            // `record_segments` indexes `steps` and `deps` in lockstep, so every
            // Step needs a StepDep at the same index. Copies the binder queued
            // already got theirs from `drain_copies` (which pushes both), and
            // they sit at the front of this op's range — so fill exactly the
            // tail that has none.
            //
            // This used to skip *every* `ActCopy`, which was right only while
            // the binder was the only thing producing one. `Op::KvAppend` pushes
            // an `ActCopy` directly — no binder, no dep — so it emitted 1 step
            // and 0 deps and tripped `debug_assert_eq!` below. Only in debug,
            // where it also meant every later step's barrier info was read off
            // by one in release.
            while deps.len() < steps.len() {
                deps.push(StepDep {
                    reads: reads.clone(),
                    write,
                });
            }
        }
        binder.reset_op();
    }
    binder.drain_copies(&mut steps, &mut deps);
    debug_assert_eq!(steps.len(), deps.len(), "schedule/deps length mismatch");
    (steps, deps, static_once_steps, rng_steps)
}

#[cfg(test)]
mod segment_tests {
    use super::*;

    fn gemv(n: u32, k: u32) -> Step {
        Step::Gpu {
            kernel: "dequant_matmul",
            push: Push::default().u(n).u(k).bytes(),
            groups: (n.div_ceil(64), 1, 1),
            act_shard: 0,
        }
    }

    /// A submission holds about 2²⁷ weights of row-loop GEMVs, however few
    /// workgroups those are.
    #[test]
    fn wide_dequant_gemvs_are_split() {
        let wide = vec![gemv(19968, 6656); 4];
        assert_eq!(segment_end(&wide, 0, 4), 1);
        assert_eq!(segment_end(&wide, 1, 4), 2);
        let small = vec![gemv(1024, 1024); 100];
        assert_eq!(segment_end(&small, 0, 100), 100);
    }
}
