// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Centralized fusion pass pipelines per backend target.
//!
//! [`fusion_passes_for_supported`] selects passes from a backend's
//! [`rlx_ir::OpKind`] claim set so fusion never emits fused ops the
//! target cannot lower. [`fusion_passes`] keeps the legacy
//! [`FusionTarget`] entry point and delegates to the same selector.

use rlx_ir::OpKind;

use crate::DeadCodeElimination;
use crate::io_output_gate::SelectPeaksOnlyOutputs;
use rlx_fusion::control_flow::{LowerControlFlow, LowerIf};
use rlx_fusion::fk_fusion::{
    DecomposeFusionRegions, FuseBatchPreprocess, FuseRegionPrologue, MarkBatchSliceRegions,
    MarkTransformRegions,
};
use rlx_fusion::fusion::{
    FuseAdaLayerNorm, FuseAttentionBackwardAll, FuseAttentionBlock, FuseConvAffineAct,
    FuseConvBiasAct, FuseGatedResidual, FuseMatMulBiasAct, FuseMatMulResidual, FuseResidualLN,
    FuseResidualRmsNorm, FuseRmsNormReshape, FuseSharedInputMatMul, FuseSwiGLU,
    FuseSwiGLUDualMatmul, FuseTransformerLayer, MarkElementwiseRegions, UnfuseElementwiseRegions,
};
use rlx_fusion::limits::{FusionLimits, with_fusion_limits};
use rlx_fusion::lower_dot_general::LowerDotGeneral;
use rlx_fusion::pass::{Pass, run_passes};
use rlx_ir::Graph;

use crate::fusion_target::with_fusion_target;

/// Compile target that selects a fusion pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionTarget {
    Cpu,
    Metal,
    Mlx,
    Wgpu,
    Cuda,
    Rocm,
    Tpu,
}

/// Per-target fusion toggles (env-driven on Metal today).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionOptions {
    /// Skip all pattern fusions (Metal: `RLX_METAL_NO_FUSION`).
    pub skip_fusion: bool,
    /// Only fuse element-wise chains (`MarkElementwiseRegions`) — none of the
    /// pattern fusions that rewrite matmuls and norms. For graphs whose
    /// matmuls must stay as built (packed GGUF `DequantMatMul`), which used to
    /// get `skip_fusion` and with it hundreds of separate tiny dispatches.
    pub elementwise_only: bool,
    /// Break `ElementwiseRegion` back into primitives after marking.
    pub unfuse_elementwise_regions: bool,
    /// Keep fused `ElementwiseRegion` through lowering (env: `RLX_KEEP_ELEMENTWISE_REGIONS`).
    pub keep_elementwise_regions: bool,
    /// Decompose FKL-style transform / batch regions before backend lowering.
    pub decompose_fusion_regions: bool,
    /// Run FKL passes (`MarkTransformRegions`, prologue, batch). Env: `RLX_NO_FK_FUSION=1` disables.
    pub fk_fusion: bool,
    /// Fold `ResizeNearest2x` into `ElementwiseRegion` prologue. Env: `RLX_FUSE_REGION_PROLOGUE=0` disables.
    pub fuse_region_prologue: bool,
    /// Merge parallel region slices into `BatchElementwiseRegion`. Env: `RLX_FUSE_BATCH_PREPROCESS=0` disables.
    pub fuse_batch_preprocess: bool,
    /// Keep `TransformRegion` / `BatchElementwiseRegion` in MIR for native lowering. Env: `RLX_NATIVE_FK_REGIONS=1`.
    pub native_fk_regions: bool,
    /// Caps for fused elementwise chains (encoder / scratch limits).
    pub fusion_limits: FusionLimits,
    /// Skip Conv+Bias+Act fusion (`RLX_DISABLE_CONV_BIAS_ACT_FUSION`).
    pub disable_conv_bias_act_fusion: bool,
    /// Disable IO-gated peaks-only output selection (`RLX_NO_IO_PEAKS_OUTPUT`).
    pub no_io_peaks_output: bool,
    /// Skip the fusions that build a combined weight by concatenating weight
    /// params (QKV, gate/up): the matmuls read their weights in place. The
    /// combined weight is a second resident copy of most of a transformer's
    /// weights, so a model short of memory goes without it. Env:
    /// `RLX_NO_WEIGHT_CONCAT_FUSION`.
    pub no_weight_concat: bool,
}

impl Default for FusionOptions {
    fn default() -> Self {
        Self {
            skip_fusion: false,
            elementwise_only: false,
            unfuse_elementwise_regions: false,
            keep_elementwise_regions: false,
            decompose_fusion_regions: false,
            fk_fusion: true,
            fuse_region_prologue: true,
            fuse_batch_preprocess: true,
            native_fk_regions: false,
            fusion_limits: FusionLimits::default(),
            disable_conv_bias_act_fusion: false,
            no_io_peaks_output: false,
            no_weight_concat: false,
        }
    }
}

impl FusionOptions {
    /// Read Metal-specific env overrides.
    pub fn from_metal_env() -> Self {
        Self {
            skip_fusion: rlx_ir::env::flag("RLX_METAL_NO_FUSION"),
            unfuse_elementwise_regions: rlx_ir::env::flag("RLX_METAL_UNFUSE_REGIONS"),
            keep_elementwise_regions: rlx_ir::env::flag("RLX_KEEP_ELEMENTWISE_REGIONS"),
            decompose_fusion_regions: rlx_ir::env::flag("RLX_DECOMPOSE_FUSION_REGIONS"),
            fk_fusion: !rlx_ir::env::flag("RLX_NO_FK_FUSION"),
            fuse_region_prologue: if rlx_ir::env::is_unset("RLX_FUSE_REGION_PROLOGUE") {
                true
            } else {
                rlx_ir::env::flag("RLX_FUSE_REGION_PROLOGUE")
            },
            fuse_batch_preprocess: if rlx_ir::env::is_unset("RLX_FUSE_BATCH_PREPROCESS") {
                true
            } else {
                rlx_ir::env::flag("RLX_FUSE_BATCH_PREPROCESS")
            },
            native_fk_regions: rlx_ir::env::flag("RLX_NATIVE_FK_REGIONS"),
            ..Self::default()
        }
    }

    /// Merge session options with compile-time env overrides.
    pub fn merge_env(mut self) -> Self {
        if rlx_ir::env::flag("RLX_METAL_NO_FUSION") {
            self.skip_fusion = true;
        }
        if rlx_ir::env::flag("RLX_METAL_UNFUSE_REGIONS") {
            self.unfuse_elementwise_regions = true;
        }
        if rlx_ir::env::flag("RLX_KEEP_ELEMENTWISE_REGIONS") {
            self.keep_elementwise_regions = true;
        }
        if rlx_ir::env::flag("RLX_DECOMPOSE_FUSION_REGIONS") {
            self.decompose_fusion_regions = true;
        }
        if rlx_ir::env::flag("RLX_NO_FK_FUSION") {
            self.fk_fusion = false;
        }
        if !rlx_ir::env::is_unset("RLX_FUSE_REGION_PROLOGUE") {
            self.fuse_region_prologue = rlx_ir::env::flag("RLX_FUSE_REGION_PROLOGUE");
        }
        if !rlx_ir::env::is_unset("RLX_FUSE_BATCH_PREPROCESS") {
            self.fuse_batch_preprocess = rlx_ir::env::flag("RLX_FUSE_BATCH_PREPROCESS");
        }
        if rlx_ir::env::flag("RLX_NATIVE_FK_REGIONS") {
            self.native_fk_regions = true;
        }
        if rlx_ir::env_registry::flag("RLX_NO_NATIVE_FK_REGIONS") {
            self.native_fk_regions = false;
        }
        if rlx_ir::env_registry::flag("RLX_DISABLE_CONV_BIAS_ACT_FUSION") {
            self.disable_conv_bias_act_fusion = true;
        }
        if rlx_ir::env_registry::flag("RLX_NO_IO_PEAKS_OUTPUT") {
            self.no_io_peaks_output = true;
        }
        self
    }

    /// GPU-class targets keep native FKL regions unless opted out.
    pub fn apply_native_fk_defaults(mut self, target: FusionTarget) -> Self {
        if rlx_ir::env::flag("RLX_NO_NATIVE_FK_REGIONS") {
            self.native_fk_regions = false;
            return self;
        }
        if self.native_fk_regions || rlx_ir::env::flag("RLX_NATIVE_FK_REGIONS") {
            self.native_fk_regions = true;
            return self;
        }
        if matches!(
            target,
            FusionTarget::Metal
                | FusionTarget::Cuda
                | FusionTarget::Rocm
                | FusionTarget::Wgpu
                | FusionTarget::Mlx
                | FusionTarget::Tpu
        ) {
            self.native_fk_regions = true;
        }
        self
    }

    /// CPU executes element-wise chains as per-op thunks — mark then unfuse.
    pub fn for_cpu() -> Self {
        Self {
            unfuse_elementwise_regions: true,
            fusion_limits: FusionLimits::UNBOUNDED,
            ..Self::default()
        }
    }

    /// Metal keeps RMSNorm / matmul fusions but unfuses `ElementwiseRegion` by
    /// default (fused MSL mis-lowers *long* chains on deep transformer graphs) —
    /// UNLESS `RLX_KEEP_ELEMENTWISE_REGIONS` asks to keep them (short chains lower
    /// fine and stay fused → fewer dispatches on the dispatch-bound backward).
    pub fn for_metal() -> Self {
        let mut opts = Self::from_metal_env();
        if !opts.keep_elementwise_regions {
            opts.unfuse_elementwise_regions = true;
        }
        opts
    }

    /// wgpu unfuses `ElementwiseRegion` by default. Kept regions are correct
    /// (`MarkElementwiseRegions` only admits scalar / trailing broadcasts, the
    /// ones its `gid % len` reads express), but on EEGNet training they removed
    /// 5 of 185 dispatches and no measurable time, so the default stays
    /// unfused; `RLX_KEEP_ELEMENTWISE_REGIONS` keeps them.
    pub fn for_wgpu() -> Self {
        let keep = rlx_ir::env::flag("RLX_KEEP_ELEMENTWISE_REGIONS");
        Self {
            unfuse_elementwise_regions: !keep,
            keep_elementwise_regions: keep,
            ..Self::default()
        }
    }
}

/// The limits a compile should actually run with: the target's caps, bounded by
/// what a region implementation can express whenever regions will survive.
///
/// Both this crate's `fuse` entry point and `rlx_runtime::stages::pipeline_for`
/// need this, and they used to each carry their own copy of the target-default
/// line. They drifted the moment a clamp was added to one of them — which is
/// the same failure mode as every other duplicated platform list in this tree,
/// so there is one function now.
///
/// **Why the clamp.** `UNBOUNDED` is only safe while regions are unfused again
/// straight afterwards, which is why CPU asks for it. When a region instead
/// survives to execution it has to be expressible, and CPU's region interpreter
/// carries a fixed `[0f32; 32]` scratch that it indexes by chain step:
///
/// ```text
/// panicked at rlx-cpu/src/thunk/ops/elementwise.rs:
/// index out of bounds: the len is 32 but the index is 32
/// ```
///
/// Reachable today via `RLX_KEEP_ELEMENTWISE_REGIONS=1`, which removes the
/// unfuse for CPU, MLX, Metal and wgpu at once without touching their limits.
pub fn resolve_fusion_limits(target: FusionTarget, opts: &FusionOptions) -> FusionLimits {
    let mut limits = if opts.fusion_limits == FusionLimits::default() {
        fusion_limits_for_target(target)
    } else {
        opts.fusion_limits
    };
    if !opts.unfuse_elementwise_regions {
        let native = FusionLimits::GPU_NATIVE;
        limits.max_elementwise_steps = limits
            .max_elementwise_steps
            .min(native.max_elementwise_steps);
        limits.max_elementwise_inputs = limits
            .max_elementwise_inputs
            .min(native.max_elementwise_inputs);
    }
    limits
}

/// Elementwise-region caps for `target` (matches GPU kernel encoders).
pub fn fusion_limits_for_target(target: FusionTarget) -> FusionLimits {
    match target {
        FusionTarget::Cpu => FusionLimits::UNBOUNDED,
        FusionTarget::Tpu => FusionLimits {
            max_elementwise_steps: 32,
            max_elementwise_inputs: 16,
        },
        _ => FusionLimits::GPU_NATIVE,
    }
}

/// True when `supported` is empty (no claim) or contains `kind`.
#[inline]
pub fn supports_op(supported: &[OpKind], kind: OpKind) -> bool {
    supported.is_empty() || supported.contains(&kind)
}

/// Return the ordered fusion passes allowed for `supported`.
///
/// When `supported` is empty every fusion pass runs (legacy "accept
/// all" backends). When non-empty, each pattern fusion pass is
/// included only if the backend claims the fused [`OpKind`] it
/// emits. Lowering passes (`LowerControlFlow`, `LowerDotGeneral`) and
/// `FuseRmsNormReshape` (topology-only) always run unless
/// `skip_fusion` is set.
pub fn fusion_passes_for_supported(
    supported: &[OpKind],
    opts: FusionOptions,
    target: FusionTarget,
) -> Vec<&'static dyn Pass> {
    let opts = opts.apply_native_fk_defaults(target);
    // A backend that runs `Op::While` keeps it (a loop at run time, unbounded
    // or not); the others unroll it.
    let control: &'static dyn Pass = if supports_op(supported, OpKind::While) {
        &LowerIf
    } else {
        &LowerControlFlow
    };
    if opts.skip_fusion {
        return vec![control, &LowerDotGeneral];
    }
    if opts.elementwise_only {
        let mut passes: Vec<&'static dyn Pass> = vec![control, &LowerDotGeneral];
        if supports_op(supported, OpKind::ElementwiseRegion) && !opts.unfuse_elementwise_regions {
            passes.push(&MarkElementwiseRegions);
        }
        return finish_pipeline(passes);
    }

    let mut passes: Vec<&'static dyn Pass> = vec![control, &LowerDotGeneral];

    // ORDER: FuseMatMulBiasAct first, then FuseAttentionBlock. The block-level
    // pass matches the post-fusion shape
    //   FusedMatMulBiasAct(qkv) → narrow×3 → Attention → FusedMatMulBiasAct(out)
    // which is the pattern BERT-family encoders actually present after the
    // per-layer matmul+bias fusion has collapsed Q, K, V, and out projections.
    // `RLX_DISABLE_MATMUL_BIAS_FUSION=1` keeps `matmul → add(bias)` decomposed.
    // Ablation knob: two ports (`rlx-vieeg` on wgpu, `rlx-tinymyo` on every
    // accelerator) diverge from CPU at the op immediately *after* such a pair,
    // and there was no way to take the fusion out of the picture to confirm it.
    if supports_op(supported, OpKind::FusedMatMulBiasAct)
        && rlx_ir::env::var("RLX_DISABLE_MATMUL_BIAS_FUSION").as_deref() != Some("1")
    {
        passes.push(&FuseMatMulBiasAct);
    }
    // Conv + bias + activation → cuDNN's fused conv-bias-activation (CUDA only
    // claims `FusedConvBiasAct`; every other backend keeps it decomposed).
    // `RLX_DISABLE_CONV_BIAS_ACT_FUSION=1` skips it (ablation / A-B benchmarking
    // vs the unfused conv+bias+act path). `FuseConvAffineAct` folds a
    // host-pre-folded BatchNorm affine (`conv→Mul→Add→relu`) into the same op.
    if supports_op(supported, OpKind::FusedConvBiasAct) && !opts.disable_conv_bias_act_fusion {
        passes.push(&FuseConvBiasAct);
        passes.push(&FuseConvAffineAct);
    }
    // Block-level fusion: `Op::FusedAttentionBlock`. All backends that claim
    // this op now produce parity-correct output (the MLX
    // `Op::FusedAttentionBlock` lowering at `rlx-mlx/src/lower.rs:1689`
    // historically diverged on `MaskKind::Custom` BERT masks because it
    // bypassed the binary→additive conversion and the contiguous
    // materialization the unfused `Op::Attention` path applies — fixed
    // alongside this pass landing).
    if supports_op(supported, OpKind::FusedAttentionBlock) {
        passes.push(&FuseAttentionBlock);
    }
    // Collapse the 3 sibling AttentionBackward ops (dQ/dK/dV) into one
    // AttentionBackwardAll (single score+softmax recompute). Backend-gated:
    // only fires where the op is lowered (CPU), leaving other backends' own
    // attention-backward handling untouched.
    if supports_op(supported, OpKind::AttentionBackwardAll) {
        passes.push(&FuseAttentionBackwardAll);
    }
    // FuseResidualLN must run BEFORE FuseTransformerLayer: the layer-level
    // pass matches `FAB → FusedResidualLN → FMBA(GeLU) → FMBA → FusedResidualLN`
    // and needs the residual+LN ops already collapsed.
    // `RLX_DISABLE_RESIDUAL_LN_FUSION=1` keeps `residual + LayerNorm` apart.
    // The fused form *tees*: it writes both the normed output and the residual
    // sum, so it is the only op in these graphs that writes a slot it does not
    // own — worth being able to take out of the picture.
    if rlx_ir::env::var("RLX_DISABLE_RESIDUAL_LN_FUSION").as_deref() != Some("1")
        && supports_op(supported, OpKind::FusedResidualLN)
    {
        passes.push(&FuseResidualLN);
    }
    if supports_op(supported, OpKind::FusedResidualRmsNorm) {
        passes.push(&FuseResidualRmsNorm);
    }
    // DiT adaLN-Zero / gated residual — after residual-LN so we don't
    // compete for Add→LN patterns; gated residual is independent.
    if supports_op(supported, OpKind::AdaLayerNorm) {
        passes.push(&FuseAdaLayerNorm);
    }
    // `RLX_DISABLE_GATED_RESIDUAL_FUSION=1` keeps the gated residual decomposed.
    // Ablation knob: it is one of the few fused ops with a distinct kernel per
    // backend, so it is a candidate whenever CPU disagrees with every
    // accelerator on an otherwise identical graph.
    if supports_op(supported, OpKind::GatedResidual)
        && rlx_ir::env::var("RLX_DISABLE_GATED_RESIDUAL_FUSION").as_deref() != Some("1")
    {
        passes.push(&FuseGatedResidual);
    }
    passes.push(&FuseRmsNormReshape);

    // Layer-level fusion runs AFTER FuseResidualLN so it can match the
    // post-fusion shape `FAB → FusedResidualLN → FMBA(GeLU) → FMBA →
    // FusedResidualLN`. Opt-in via `RLX_ENABLE_FUSE_TRANSFORMER_LAYER`
    // because backend perf wins are uneven: WGPU un-fuses with no
    // dispatch reduction; MLX's lowering is correct (per the FAB fix
    // above) but the MLX `compile()` already collapses sub-ops, so the
    // extra IR-level fusion doesn't beat the natural pipeline. The pass
    // exists for backends planning a monolithic transformer-layer kernel.
    if rlx_ir::env::flag("RLX_ENABLE_FUSE_TRANSFORMER_LAYER")
        && supports_op(supported, OpKind::FusedTransformerLayer)
        && supports_op(supported, OpKind::FusedAttentionBlock)
    {
        passes.push(&FuseTransformerLayer);
    }

    // Option B (`RLX_NO_WEIGHT_CONCAT_FUSION`): skip the two fusions that build a
    // combined weight via a runtime `concat` of the individual weight params
    // (gate/up here, QKV below). For batch-1 decode that concat re-copies ~1.18GB
    // of CONSTANT weights every token (≈2× the weight bandwidth) — reading the
    // weights in place (separate matmuls) is faster. The activation-only
    // `FuseSwiGLU` (silu·mul) still runs. Always so on the CPU, which re-runs
    // the whole schedule: GPU backends build the pack once and skip it, there it
    // was zeroed and rebuilt before every run (`=0` brings it back, and with it
    // rlx-cpu's `FusedNomicLayer`, which is matched on the packed gate/up).
    let no_weight_concat = opts.no_weight_concat
        || rlx_ir::env::flag_or("RLX_NO_WEIGHT_CONCAT_FUSION", target == FusionTarget::Cpu);
    if supports_op(supported, OpKind::FusedSwiGLU) && !no_weight_concat {
        passes.push(&FuseSwiGLUDualMatmul);
    }
    // Fold `add(skip, matmul)` residuals into the matmul store. Metal-only
    // today (one fewer dispatch on the launch-latency-bound decode); other
    // backends never claim the op, so the pass never runs for them and the
    // plain MatMul + Add stays.
    if supports_op(supported, OpKind::FusedMatMulResidual) {
        passes.push(&FuseMatMulResidual);
    }
    // Opt out: `RLX_NO_SHARED_INPUT_MATMUL=1` (debug / parity vs unfused AdaLN)
    // or `RLX_NO_WEIGHT_CONCAT_FUSION=1` (Option B — read QKV weights in place).
    if supports_op(supported, OpKind::MatMul)
        && !rlx_ir::env::flag("RLX_NO_SHARED_INPUT_MATMUL")
        && !no_weight_concat
    {
        passes.push(&FuseSharedInputMatMul);
    }
    if supports_op(supported, OpKind::FusedSwiGLU) {
        passes.push(&FuseSwiGLU);
    }

    // Mark eligible element-wise chains only when the backend keeps regions.
    // CPU/Metal unfuse immediately afterward — marking first duplicates the
    // full graph for no benefit.
    let keep_regions =
        supports_op(supported, OpKind::ElementwiseRegion) && !opts.unfuse_elementwise_regions;
    if keep_regions {
        passes.push(&MarkElementwiseRegions);
    }
    if opts.fk_fusion {
        passes.push(&MarkBatchSliceRegions);
        passes.push(&MarkTransformRegions);
        if opts.fuse_region_prologue {
            passes.push(&FuseRegionPrologue);
        }
        if opts.fuse_batch_preprocess {
            passes.push(&FuseBatchPreprocess);
        }
    }
    let backend_native_fk = supports_op(supported, OpKind::TransformRegion)
        && supports_op(supported, OpKind::BatchElementwiseRegion);
    let keep_native_fk = opts.native_fk_regions && backend_native_fk;
    if opts.decompose_fusion_regions || !keep_native_fk {
        passes.push(&DecomposeFusionRegions);
    }
    if !keep_regions {
        let unfuse = if matches!(target, FusionTarget::Cpu) {
            &UnfuseElementwiseRegions::FOR_CPU
        } else {
            &UnfuseElementwiseRegions::FOR_GPU
        };
        passes.push(unfuse);
    }

    if supports_op(supported, OpKind::Fft) && supports_op(supported, OpKind::WelchPeaks) {
        passes.push(&SelectPeaksOnlyOutputs);
    }

    finish_pipeline(passes)
}

/// FKL passes to run after [`MarkElementwiseRegions`] (e.g. `TpuExecutable::compile`).
pub fn fk_passes_after_elementwise_regions(
    supported: &[OpKind],
    opts: FusionOptions,
) -> Vec<&'static dyn Pass> {
    let mut passes: Vec<&'static dyn Pass> = Vec::new();
    if !opts.fk_fusion {
        let backend_native_fk = supports_op(supported, OpKind::TransformRegion)
            && supports_op(supported, OpKind::BatchElementwiseRegion);
        let keep_native_fk = opts.native_fk_regions && backend_native_fk;
        if opts.decompose_fusion_regions || !keep_native_fk {
            passes.push(&DecomposeFusionRegions);
        }
        return finish_pipeline(passes);
    }
    passes.push(&MarkBatchSliceRegions);
    passes.push(&MarkTransformRegions);
    if opts.fuse_region_prologue {
        passes.push(&FuseRegionPrologue);
    }
    if opts.fuse_batch_preprocess {
        passes.push(&FuseBatchPreprocess);
    }
    let backend_native_fk = supports_op(supported, OpKind::TransformRegion)
        && supports_op(supported, OpKind::BatchElementwiseRegion);
    let keep_native_fk = opts.native_fk_regions && backend_native_fk;
    if opts.decompose_fusion_regions || !keep_native_fk {
        passes.push(&DecomposeFusionRegions);
    }
    finish_pipeline(passes)
}

/// IO gate decision for a rewrite on `target` (convenience for compile passes / model crates).
pub fn should_fuse_with_target(
    target: FusionTarget,
    before: &crate::fusion_benefit::GraphIoProfile,
    after: &crate::fusion_benefit::GraphIoProfile,
) -> bool {
    io_fusion_gate_for_target(target).should_fuse(before, after)
}

/// Phase 3 — IO-aware gate defaults for fusion rewrites on `target`.
pub fn io_fusion_gate_for_target(target: FusionTarget) -> crate::fusion_benefit::IoFusionGate {
    use crate::fusion_benefit::IoFusionGate;
    match target {
        FusionTarget::Metal | FusionTarget::Mlx => IoFusionGate {
            dispatch_ns: 500.0,
            roundtrip_ns: 5_000.0,
            memory_bw: 200.0,
            host_readback_bw: 200.0,
            unified_memory: true,
            host_thunk_penalty_ns: 2_000_000.0,
            min_gain_ns: 1_000.0,
        },
        FusionTarget::Cuda | FusionTarget::Rocm => IoFusionGate {
            dispatch_ns: 2_000.0,
            roundtrip_ns: 20_000.0,
            memory_bw: 800.0,
            host_readback_bw: 50.0,
            unified_memory: false,
            host_thunk_penalty_ns: 15_000_000.0,
            min_gain_ns: 5_000.0,
        },
        FusionTarget::Wgpu | FusionTarget::Tpu => IoFusionGate {
            dispatch_ns: 3_000.0,
            roundtrip_ns: 30_000.0,
            memory_bw: 100.0,
            host_readback_bw: 40.0,
            unified_memory: false,
            host_thunk_penalty_ns: 25_000_000.0,
            min_gain_ns: 10_000.0,
        },
        FusionTarget::Cpu => IoFusionGate {
            dispatch_ns: 50.0,
            roundtrip_ns: 0.0,
            memory_bw: 50.0,
            host_readback_bw: 50.0,
            unified_memory: true,
            host_thunk_penalty_ns: 0.0,
            min_gain_ns: 0.0,
        },
    }
}

/// Return the ordered fusion passes for `target`.
pub fn fusion_passes(target: FusionTarget, opts: FusionOptions) -> Vec<&'static dyn Pass> {
    let mut opts = opts;
    // CPU thunks execute element-wise chains per-op. Metal's fused
    // `ElementwiseRegion` MSL kernel mis-lowers long chains on deep
    // transformer graphs (NaNs past ~14 blocks); keep FAB/RMSNorm fusions.
    if !opts.keep_elementwise_regions
        && matches!(target, FusionTarget::Cpu | FusionTarget::Metal)
        && !opts.unfuse_elementwise_regions
    {
        opts.unfuse_elementwise_regions = true;
    }
    if opts.fusion_limits == FusionLimits::default() {
        opts.fusion_limits = fusion_limits_for_target(target);
    }
    opts = opts.apply_native_fk_defaults(target);
    fusion_passes_for_supported(supported_for_target(target), opts, target)
}

/// Every [`OpKind`] whose claim changes what [`fusion_passes_for_supported`]
/// builds. Two claim sets that agree on these kinds produce the same pass
/// list; `rlx-runtime/tests/fusions_fire_on_model_blocks.rs` compares
/// [`supported_for_target`] with each registered backend's real claim on
/// exactly this set.
pub const FUSION_GATING_KINDS: &[OpKind] = &[
    OpKind::MatMul,
    OpKind::ElementwiseRegion,
    OpKind::TransformRegion,
    OpKind::BatchElementwiseRegion,
    OpKind::FusedSwiGLU,
    OpKind::FusedMatMulBiasAct,
    OpKind::FusedMatMulResidual,
    OpKind::FusedConvBiasAct,
    OpKind::FusedResidualLN,
    OpKind::FusedResidualRmsNorm,
    OpKind::FusedAttentionBlock,
    OpKind::AttentionBackwardAll,
    OpKind::FusedTransformerLayer,
    OpKind::AdaLayerNorm,
    OpKind::GatedResidual,
    OpKind::Fft,
    OpKind::WelchPeaks,
    OpKind::While,
];

/// Per-target op claims used when a backend doesn't supply an explicit
/// `supported_ops` slice ([`fuse`], [`Fuse`], a bare [`CompilePipeline`]).
/// Must agree with each backend's `SUPPORTED_OPS`
/// (`crates/backends/rlx-*/src/supported_ops.rs`) on
/// [`FUSION_GATING_KINDS`]; the runtime test named there checks it for every
/// backend compiled in. Only the gating kinds matter here — a claim on any
/// other kind changes nothing about fusion.
///
/// [`CompilePipeline`]: crate::CompilePipeline
pub fn supported_for_target(target: FusionTarget) -> &'static [OpKind] {
    use OpKind::*;
    // Claimed by every backend. `FusedMatMulResidual` is deliberately absent:
    // Metal has the kernel but does not claim it (decode is weight-read bound,
    // see rlx-metal's `supported_ops.rs`), so no backend runs that fusion.
    macro_rules! common {
        ($($extra:ident),*) => {
            &[
                MatMul,
                DotGeneral,
                ElementwiseRegion,
                TransformRegion,
                BatchElementwiseRegion,
                FusedSwiGLU,
                FusedMatMulBiasAct,
                FusedConvBiasAct,
                FusedResidualLN,
                FusedResidualRmsNorm,
                FusedAttentionBlock,
                FusedTransformerLayer,
                AdaLayerNorm,
                GatedResidual,
                Fft,
                WelchPeaks,
                While,
                $($extra),*
            ]
        };
    }
    match target {
        // The two backends with a native `AttentionBackwardAll`.
        FusionTarget::Cpu | FusionTarget::Metal => common!(AttentionBackwardAll),
        FusionTarget::Mlx
        | FusionTarget::Wgpu
        | FusionTarget::Cuda
        | FusionTarget::Rocm
        | FusionTarget::Tpu => common!(),
    }
}

fn finish_pipeline(mut passes: Vec<&'static dyn Pass>) -> Vec<&'static dyn Pass> {
    passes.push(&DeadCodeElimination);
    passes
}

/// Run the fusion pipeline for `target` on a MIR graph (IO-gated passes included).
pub fn run_fusion_pipeline(
    graph: Graph,
    target: FusionTarget,
    supported: &[OpKind],
    opts: FusionOptions,
) -> Graph {
    let mut opts = opts.apply_native_fk_defaults(target);
    opts.fusion_limits = resolve_fusion_limits(target, &opts);
    let limits = opts.fusion_limits;
    let passes = fusion_passes_for_supported(supported, opts, target);
    with_fusion_target(target, || {
        with_fusion_limits(limits, || run_passes(graph, &passes, false))
    })
}

impl FusionOptions {
    /// Canonical option set for a target, matching what each backend's
    /// compile path uses: CPU unfuses element-wise regions (it executes them
    /// as per-op thunks), Metal/MLX keep matmul/norm fusions but unfuse long
    /// element-wise chains, wgpu/CUDA/ROCm unfuse as `rlx_runtime`'s
    /// `pipeline_for` does, and TPU takes the defaults (native FKL regions
    /// are then enabled by [`apply_native_fk_defaults`](Self::apply_native_fk_defaults)).
    /// This is the option set the one-call [`fuse`] / [`Fuse`] entries pick.
    pub fn for_target(target: FusionTarget) -> Self {
        match target {
            FusionTarget::Cpu => Self::for_cpu(),
            FusionTarget::Metal | FusionTarget::Mlx => Self::for_metal(),
            // `pipeline_for` unfuses regions for CUDA/ROCm as it does for wgpu.
            FusionTarget::Wgpu | FusionTarget::Cuda | FusionTarget::Rocm => Self::for_wgpu(),
            FusionTarget::Tpu => Self::default(),
        }
    }
}

/// One-call fusion: optimize `graph` for `target` with canonical defaults.
///
/// The ergonomic front door over [`run_fusion_pipeline`]. Callers no longer
/// assemble the supported-op table or pick a per-target [`FusionOptions`] —
/// both easy to get wrong. Exactly equivalent to:
///
/// ```ignore
/// run_fusion_pipeline(
///     graph, target,
///     supported_for_target(target),
///     FusionOptions::for_target(target),
/// )
/// ```
///
/// `Op::Input` / `Op::Param` leaves survive fusion, so recover handles into
/// the rewritten graph by name with [`rlx_ir::Graph::node_id_by_name`];
/// outputs stay positionally stable in `graph.outputs`. For custom limits,
/// skip-fusion, or a change report, use the [`Fuse`] builder.
pub fn fuse(graph: Graph, target: FusionTarget) -> Graph {
    Fuse::new(target).run(graph)
}

/// Fluent fusion builder. `Fuse::new(target)` starts from the canonical
/// [`FusionOptions::for_target`] defaults; setters override individual toggles
/// before [`run`](Self::run) / [`run_with_report`](Self::run_with_report).
///
/// ```ignore
/// let (fused, report) = Fuse::new(FusionTarget::Cpu)
///     .limits(FusionLimits::UNBOUNDED)
///     .run_with_report(graph);
/// eprintln!("{}", report.summary_line());
/// ```
#[derive(Debug, Clone)]
pub struct Fuse {
    target: FusionTarget,
    options: FusionOptions,
}

impl Fuse {
    /// Start from the canonical defaults for `target`.
    pub fn new(target: FusionTarget) -> Self {
        Self {
            target,
            options: FusionOptions::for_target(target),
        }
    }

    /// Replace the whole option set.
    pub fn options(mut self, options: FusionOptions) -> Self {
        self.options = options;
        self
    }

    /// Override the element-wise fusion limits.
    pub fn limits(mut self, limits: FusionLimits) -> Self {
        self.options.fusion_limits = limits;
        self
    }

    /// Disable all pattern fusion (lowering legalization only).
    pub fn skip_fusion(mut self, skip: bool) -> Self {
        self.options.skip_fusion = skip;
        self
    }

    /// Layer compile-time env overrides (`RLX_*`) on top of the builder state.
    pub fn merge_env(mut self) -> Self {
        self.options = self.options.merge_env();
        self
    }

    /// Run the pipeline, returning the optimized graph.
    pub fn run(self, graph: Graph) -> Graph {
        run_fusion_pipeline(
            graph,
            self.target,
            supported_for_target(self.target),
            self.options,
        )
    }

    /// Run the pipeline and also return a [`FusionReport`] describing the
    /// before→after change (op/region deltas, fusions left on the table) for
    /// logging or assertions.
    ///
    /// [`FusionReport`]: rlx_fusion::fusion_report::FusionReport
    pub fn run_with_report(self, graph: Graph) -> (Graph, rlx_fusion::fusion_report::FusionReport) {
        let before = graph.clone();
        let after = self.run(graph);
        let report = rlx_fusion::fusion_report::FusionReport::analyze(&before, &after);
        (after, report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes every test that builds a pass list.
    ///
    /// `RLX_NO_NATIVE_FK_REGIONS` is a *process-global* env var that
    /// `apply_native_fk_defaults` reads for **every** target, and
    /// `tpu_native_fk_region_pass_policy` sets it. Any test calling
    /// `fusion_passes` or `apply_native_fk_defaults` concurrently with that
    /// one sees `native_fk_regions = false` and fails on an assertion that
    /// has nothing to do with what it is testing. Hold this lock in any new
    /// test here that builds a pass list.
    static ENV_FK_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Take [`ENV_FK_TEST_LOCK`], ignoring poisoning.
    ///
    /// The mutex orders env-var access; it guards no invariant that a panicking
    /// test could leave broken. Unwrapping instead would turn one real failure
    /// into a cascade of `PoisonError` panics in every sibling test.
    fn env_fk_lock() -> std::sync::MutexGuard<'static, ()> {
        ENV_FK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The one-call `fuse` / `Fuse` API folds matmul+bias+act on CPU and keeps
    /// Input/Param leaves recoverable by name in the rewritten graph — the
    /// ergonomic contract callers rely on instead of threading a remap table.
    #[test]
    fn fuse_one_call_collapses_matmul_bias_act_and_keeps_handles() {
        use rlx_ir::op::{Activation, BinaryOp};
        use rlx_ir::{DType, Graph, Shape};

        let f = DType::F32;
        let mut g = Graph::new("mm_bias_act");
        let x = g.input("x", Shape::new(&[4, 8], f));
        let w = g.param("w", Shape::new(&[8, 16], f));
        let bias = g.param("bias", Shape::new(&[16], f));
        let mm = g.matmul(x, w, Shape::new(&[4, 16], f));
        let ba = g.binary(BinaryOp::Add, mm, bias, Shape::new(&[4, 16], f));
        let act = g.activation(Activation::Relu, ba, Shape::new(&[4, 16], f));
        g.set_outputs(vec![act]);
        let before = g.len();

        let (fused, report) = Fuse::new(FusionTarget::Cpu).run_with_report(g);

        assert!(
            fused.len() < before,
            "matmul+bias+relu should fuse on CPU: {before} -> {} ({})",
            fused.len(),
            report.summary_line()
        );
        // Leaves survive a fusion rewrite; handles recoverable by name.
        assert!(fused.input_id("x").is_some(), "input x lost after fusion");
        assert!(fused.param_id("w").is_some(), "param w lost after fusion");
        assert!(fused.param_id("bias").is_some(), "param bias lost");
        assert!(fused.node_id_by_name("w").is_some());
        // Outputs stay positionally stable.
        assert_eq!(fused.outputs.len(), 1);
    }

    #[test]
    fn cpu_pipeline_includes_attention_block() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(FusionTarget::Cpu, FusionOptions::default());
        assert_eq!(
            passes.len(),
            21,
            "CPU claims While (LowerIf), conv-bias-act, attention-backward-all and \
             Fft+WelchPeaks; no mark_elementwise (unfuse-only backends skip mark), \
             no weight-concat fusions (it would rebuild the packs every run)"
        );
        assert_eq!(passes[0].name(), "LowerIf");
        assert_eq!(passes[2].name(), "fuse_matmul_bias_act");
        assert_eq!(passes[5].name(), "fuse_attention_block");
        assert!(
            passes.iter().any(|p| p.name() == "fuse_region_prologue"),
            "default CPU pipeline should run FKL prologue fusion"
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "mark_elementwise_regions"),
            "CPU unfuse backends should not mark elementwise regions before unfusing"
        );
        assert_eq!(passes.last().unwrap().name(), "dead_code_elimination");
    }

    #[test]
    fn metal_skip_fusion_only_lowers_dot() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Metal,
            FusionOptions {
                skip_fusion: true,
                ..FusionOptions::default()
            },
        );
        assert_eq!(passes.len(), 2);
        // Metal claims `Op::While` (a host loop), so it keeps loops: `LowerIf`.
        assert_eq!(passes[0].name(), "LowerIf");
        assert_eq!(passes[1].name(), "lower_dot_general");
    }

    #[test]
    fn elementwise_only_marks_regions_and_nothing_else() {
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Wgpu),
            FusionOptions {
                elementwise_only: true,
                ..FusionOptions::default()
            },
            FusionTarget::Wgpu,
        );
        let names: Vec<&str> = passes.iter().map(|p| p.name()).collect();
        assert!(
            names
                .iter()
                .any(|n| n.to_lowercase().contains("elementwise")),
            "{names:?}"
        );
        assert!(
            !names.iter().any(|n| n.to_lowercase().contains("matmul")
                || n.to_lowercase().contains("norm")
                || n.to_lowercase().contains("swiglu")),
            "{names:?}"
        );
    }

    #[test]
    fn metal_supported_ops_fuse_attention_block() {
        // `rlx_metal::SUPPORTED_OPS` claims FusedAttentionBlock, and the Metal
        // backend compiles with that claim set.
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Metal),
            FusionOptions::default(),
            FusionTarget::Metal,
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_attention_block"),
            "Metal should run FuseAttentionBlock"
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_matmul_bias_act"),
            "Metal should fuse matmul+bias+act"
        );
    }

    #[test]
    fn cuda_supported_ops_fuse_matmul_bias_act() {
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Cuda),
            FusionOptions::default(),
            FusionTarget::Cuda,
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_matmul_bias_act"),
            "CUDA should fuse matmul+bias+act when claimed"
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_swiglu"),
            "CUDA claims FusedSwiGLU, so it should fuse SwiGLU"
        );
    }

    #[test]
    fn cpu_unfuses_elementwise_regions() {
        let passes = fusion_passes_for_supported(
            supported_for_target(FusionTarget::Cpu),
            FusionOptions::for_cpu(),
            FusionTarget::Cpu,
        );
        assert!(
            passes
                .iter()
                .any(|p| p.name() == "unfuse_elementwise_regions")
        );
    }

    /// The CPU rebuilds a concatenated weight on every run, so it keeps the
    /// weights apart; a backend that builds the pack once still makes one.
    #[test]
    fn only_backends_that_keep_weight_packs_build_them() {
        let has = |target| {
            fusion_passes(target, FusionOptions::default())
                .iter()
                .any(|p| p.name() == "fuse_shared_input_matmul")
        };
        assert!(!has(FusionTarget::Cpu));
        assert!(has(FusionTarget::Cuda));
    }

    #[test]
    fn metal_unfuses_elementwise_regions_by_default() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(FusionTarget::Metal, FusionOptions::default());
        assert!(
            passes
                .iter()
                .any(|p| p.name() == "unfuse_elementwise_regions")
        );
    }

    #[test]
    fn metal_default_unfuse_preserves_prologue_regions() {
        let _lock = env_fk_lock();
        let mut g = rlx_ir::Graph::new("t");
        let shape_in = rlx_ir::Shape::new(&[1, 3, 8, 8], rlx_ir::DType::F32);
        let shape_out = rlx_ir::Shape::new(&[1, 3, 16, 16], rlx_ir::DType::F32);
        let x = g.input("x", shape_in);
        let up = g.add_node(rlx_ir::Op::ResizeNearest2x, vec![x], shape_out.clone());
        let r = g.add_node(
            rlx_ir::Op::Activation(rlx_ir::op::Activation::Relu),
            vec![up],
            shape_out,
        );
        g.set_outputs(vec![r]);

        let passes = fusion_passes(FusionTarget::Metal, FusionOptions::default());
        let out = rlx_fusion::pass::run_passes(g, &passes, false);
        assert!(out.nodes().iter().any(|n| {
            matches!(
                n.op,
                rlx_ir::Op::ElementwiseRegion {
                    prologue: rlx_ir::RegionPrologue::ResizeNearest2x,
                    ..
                }
            )
        }));
    }

    #[test]
    fn fk_passes_after_elementwise_includes_batch_fusion() {
        let _lock = env_fk_lock();
        let opts = FusionOptions::default().apply_native_fk_defaults(FusionTarget::Tpu);
        let passes =
            fk_passes_after_elementwise_regions(supported_for_target(FusionTarget::Tpu), opts);
        let names: Vec<_> = passes.iter().map(|p| p.name()).collect();
        assert!(names.contains(&"mark_batch_slice_regions"));
        assert!(names.contains(&"fuse_batch_preprocess"));
        assert!(
            !names.contains(&"decompose_fusion_regions"),
            "TPU native FK defaults should keep batch/transform regions"
        );
    }

    #[test]
    fn tpu_native_fk_region_pass_policy() {
        let _lock = env_fk_lock();
        let default_passes = fusion_passes(FusionTarget::Tpu, FusionOptions::default());
        assert!(
            !default_passes
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "default TPU pipeline keeps batch/transform regions via native_fk_defaults"
        );

        rlx_ir::env::set("RLX_NO_NATIVE_FK_REGIONS", "1");
        let opt_out = fusion_passes(FusionTarget::Tpu, FusionOptions::default());
        rlx_ir::env::unset("RLX_NO_NATIVE_FK_REGIONS");
        assert!(
            opt_out
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "RLX_NO_NATIVE_FK_REGIONS should force decompose on TPU"
        );
    }

    #[test]
    fn native_fk_regions_skips_decompose_on_tpu() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Tpu,
            FusionOptions {
                native_fk_regions: true,
                decompose_fusion_regions: false,
                unfuse_elementwise_regions: false,
                ..FusionOptions::default()
            },
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "native_fk_regions should skip decompose on TPU when batch/transform are supported"
        );
    }

    #[test]
    fn native_fk_regions_skips_decompose_on_metal() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Metal,
            FusionOptions {
                native_fk_regions: true,
                decompose_fusion_regions: false,
                unfuse_elementwise_regions: false,
                ..FusionOptions::default()
            },
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "decompose_fusion_regions"),
            "native_fk_regions should skip decompose when backend claims batch/transform ops"
        );
    }

    #[test]
    fn metal_keeps_elementwise_regions_when_requested() {
        let _lock = env_fk_lock();
        let passes = fusion_passes(
            FusionTarget::Metal,
            FusionOptions {
                keep_elementwise_regions: true,
                unfuse_elementwise_regions: false,
                ..FusionOptions::default()
            },
        );
        assert!(
            !passes
                .iter()
                .any(|p| p.name() == "unfuse_elementwise_regions"),
            "keep_elementwise_regions should skip unfuse pass"
        );
        assert!(
            passes.iter().any(|p| p.name() == "fuse_region_prologue"),
            "FKL prologue fusion should still run"
        );
    }

    #[test]
    fn metal_audio_ops_pipeline_includes_peaks_output_gate() {
        let mut supported = supported_for_target(FusionTarget::Metal).to_vec();
        supported.push(OpKind::Fft);
        supported.push(OpKind::WelchPeaks);
        let passes =
            fusion_passes_for_supported(&supported, FusionOptions::default(), FusionTarget::Metal);
        assert!(
            passes
                .iter()
                .any(|p| p.name() == "select_peaks_only_outputs"),
            "Metal + Fft/WelchPeaks should run IO peaks-only output gate"
        );
    }

    #[test]
    fn should_fuse_with_target_matches_gate() {
        use crate::fusion_benefit::GraphIoProfile;
        let dense = GraphIoProfile {
            kernel_launches: 3,
            sync_points: 0,
            host_output_bytes: 33_554_432,
            device_traffic_bytes: 184_549_376,
        };
        let fused = GraphIoProfile {
            kernel_launches: 4,
            sync_points: 1,
            host_output_bytes: 1_048_576,
            device_traffic_bytes: 219_152_384,
        };
        assert!(should_fuse_with_target(FusionTarget::Metal, &dense, &fused));
        assert!(!should_fuse_with_target(FusionTarget::Wgpu, &dense, &fused));
    }
}
