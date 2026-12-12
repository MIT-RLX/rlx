// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph lowering match + schedule emission.

#![allow(unused_imports)]
// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `compile` — extracted from the `backend` module for navigability (see `mod.rs`).

use super::super::arena_binds_whole_at_zero;
use crate::buffer::{
    Arena, ReadbackLayout, ReadbackStaging, TinyReadbackStaging, decode_mapped_readback_f32,
    decode_tiny_mapped_f32, encode_readback_copies, plan_f32_uniform, read_f32_many_pooled,
    schedule_readback_map, use_tiny_readback, wait_readback_map,
};
use crate::device::wgpu_device;
use crate::kernels::{
    ActivationBackwardParams, AdaLayerNormBackwardParams, AdaLayerNormParams, ArgmaxParams,
    AttentionBwdParams, AttentionParams, AxialRope2dParams, BatchElementwiseRegionParams,
    BatchNormInferenceParams, BinaryC64Params, BinaryParams, CastParams, ComplexCastParams,
    ComplexWirtingerParams, Conv1dParams, Conv2dParams, Conv3dBwdInputParams,
    Conv3dBwdWeightParams, Conv3dParams, CopyParams, CumScanParams, CumsumBwdParams, CumsumParams,
    DequantMatmulMlxParams, DequantMatmulParams, ElementwiseRegionParams, ExpandParams,
    FakeQuantizeParams, FftButterflyStageParams, FmaParams, FusedConvBiasActParams,
    FusedResidualLnParams, FusedResidualLnTeeParams, FusedResidualRmsNormParams, FusedSwiGLUParams,
    GatedDeltaNetParams, GatedResidualBackwardParams, GatedResidualParams, GatherAxisParams,
    GatherBwdParams, GatherParams, GroupNormBwdParams, GroupNormParams, GroupedMatmulParams,
    GruParams, Im2Col2dParams, IndexingNdParams, Kernel, LayerNormBwdParams, LayerNormParams,
    LstmParams, Mamba2Params, MatmulParams, MatmulQkvParams, MatmulStridedParams,
    MaxPool2dBwdParams, MaxPool3dBwdParams, NarrowConcatParams, Pool1dParams, Pool2dParams,
    Pool3dParams, QConv2dParams, QMatMulParams, QUANT_I8_MAX_CHAN, QuantI8Params, ReduceParams,
    ResizeNearest2xParams, RmsNormBwdParams, RnnParams, RopeBwdParams, RopeParams,
    RoundToFormatParams, SampleParams, ScaledGroupedMatmulParams, ScaledLowpParams,
    ScatterAddParams, SceBwdParams, SceParams, SelectiveScanParams, SoftmaxParams, TopKParams,
    TransposeParams, UmapKnnParams, UnaryParams, WelchPeaksGpuParams, WhereParams,
    activation_backward_kernel, ada_layer_norm_backward_kernel, ada_layer_norm_kernel,
    argmax_kernel, attention_bwd_kernel, attention_kernel, axial_rope2d_kernel,
    batch_elementwise_region_kernel, batch_norm_inference_bwd_beta_kernel,
    batch_norm_inference_bwd_gamma_kernel, batch_norm_inference_bwd_input_kernel,
    batch_norm_inference_kernel, binary_c64_kernel, binary_kernel, cast_f32_to_f16_kernel,
    cast_kernel, compare_kernel, complex_cast_kernel, complex_norm_sq_backward_kernel,
    complex_norm_sq_kernel, concat_kernel, conjugate_c64_kernel, conv_transpose3d_kernel,
    conv1d_kernel, conv1d_tiled_kernel, conv2d_kernel, conv3d_backward_input_kernel,
    conv3d_backward_weight_kernel, conv3d_kernel, copy_kernel, copy_sanitize_kernel,
    cum_scan_kernel, cumsum_backward_kernel, cumsum_kernel, dequant_matmul_kernel,
    dequant_matmul_mlx_kernel, dequantize_i8_kernel, elementwise_region_kernel,
    elementwise_region_spatial_kernel, expand_kernel, fake_quantize_fixed_kernel,
    fake_quantize_perbatch_kernel, fft_butterfly_stage_kernel, fma_kernel,
    fused_conv_bias_act_kernel, fused_residual_ln_kernel, fused_residual_ln_tee_kernel,
    fused_residual_rms_norm_kernel, fused_swiglu_kernel, gated_delta_net_kernel,
    gated_residual_backward_kernel, gated_residual_kernel, gather_axis_kernel,
    gather_backward_acc_kernel, gather_backward_zero_kernel, gather_elements_kernel, gather_kernel,
    gather_nd_kernel, gather_split_kernel, group_norm_backward_beta_kernel,
    group_norm_backward_gamma_kernel, group_norm_backward_input_kernel, group_norm_kernel,
    grouped_matmul_kernel, gru_kernel, im2col2d_kernel, layer_norm_backward_gamma_partial_kernel,
    layer_norm_backward_gamma_reduce_kernel, layer_norm_backward_input_kernel, layernorm_kernel,
    lead_pack_uniform, lstm_kernel, mamba2_kernel, matmul_bf16w_kernel,
    matmul_coop_f16_vulkan_active_kernel, matmul_coop_f16_vulkan_kernel,
    matmul_coop_f32_active_kernel, matmul_coop16_kernel, matmul_f16_compute_kernel,
    matmul_f16w_kernel, matmul_kernel, matmul_qkv_coop_f16_vk_active_kernel,
    matmul_qkv_coop_f16_vk_kernel, matmul_qkv_coop_f32_kernel, matmul_qkv_kernel,
    matmul_wide_active_kernel, matmul_wide_kernel, maxpool2d_backward_kernel,
    maxpool3d_backward_kernel, narrow_kernel, pool1d_kernel, pool2d_kernel, pool3d_kernel,
    q_conv2d_kernel, q_matmul_kernel, quantize_i8_kernel, reduce_kernel, resize_nearest2x_kernel,
    rms_norm_backward_kernel, rms_norm_backward_param_kernel, rnn_kernel, rope_backward_kernel,
    rope_kernel, round_to_format_kernel, sample_kernel, scaled_dequantize_kernel,
    scaled_grouped_matmul_decode_kernel, scaled_matmul_decode_kernel, scaled_quant_scale_kernel,
    scaled_quantize_kernel, scatter_add_kernel, scatter_elements_kernel, scatter_nd_reduce_kernel,
    selective_scan_kernel, softmax_cross_entropy_backward_kernel, softmax_cross_entropy_kernel,
    softmax_cross_entropy_with_logits_kernel, softmax_kernel, topk_kernel, transpose_kernel,
    umap_knn_kernel, unary_f16_mirror_kernel, unary_kernel, welch_peaks_gpu_kernel, where_kernel,
};
use rlx_gpu_dispatch::indexing::{KernelKind as IndexKind, Reduction as IndexReduction};
use rlx_ir::dynamic::{bind_graph, has_dynamic_dims, infer_bindings_from_f32_inputs, same_binding};
use rlx_ir::op::{Activation, AdaNormKind, BinaryOp, CmpOp, MaskKind, ReduceOp};
use rlx_ir::shape::DimBinding;
use rlx_ir::{Graph, NodeId, Op, ada_modulation_launch, ada_modulation_lead_pack};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;

use super::super::*;
use crate::backend::WgpuExecutable;

/// f32 clamp bounds `[lo, hi]` for a float→int Cast destination (`Op::Cast`
/// truncate+saturate on the f32-uniform arena). Endpoints are the exact int
/// range; `i32::MAX`/`u32::MAX`/i64 bounds are not f32-representable and round
/// to the nearest f32 (an inherent arena limit at the extreme int values).
/// Re-express a bind-window offset recorded while the window started at `at`
/// against the final window start `base`.
///
/// Where the hand-staged elementwise arms (`Compare`, `Where`, `Fma`) copy an operand
/// that lies outside the output's window. A striped arena binds the output's
/// whole stripe, so its own stage reserve is always addressable; the global
/// `scratch_off` is in some other stripe. Those arms used to stage there and
/// then rebase the window onto the arena tail even when nothing needed
/// staging — every offset then pointed into the wrong stripe, and KittenTTS's
/// attention mask (`Compare(Eq)` of two zeros) came out all false under a
/// 2 GiB binding limit.
fn elementwise_stage_slot(arena: &Arena, base: u64) -> u64 {
    if arena.is_sharded() {
        arena.shard_stage_off(base as usize) as u64
    } else {
        arena.scratch_off as u64
    }
}

/// Placing a later operand can move the window: staging a weight parked in the
/// separate weight buffer copies it into the scratch tail and widens the window
/// down to cover the copy. An offset taken before that is relative to the old
/// start. The fused matmul+bias lowering placed A, then B, then the bias, and
/// kept A's and B's offsets as they were, so once the arena outgrew the
/// binding limit (all params parked) every `x·W + b` read the wrong rows —
/// KittenTTS on a 2 GiB-binding RTX came out silent.
fn rebase_window_off_f32(off: u32, at: u64, base: u64) -> u32 {
    let abs = at + off as u64 * 4;
    assert!(
        abs >= base,
        "rlx-wgpu: bind window moved past an operand placed earlier ({abs} < {base})"
    );
    ((abs - base) / 4) as u32
}

/// Can `node` use a whole-arena host step (`Step::ConvTranspose2d`,
/// `Step::ConvTranspose3dHost`)? Those copy the activation arena to the host
/// and address that copy with `u32` byte offsets. A weight parked in the
/// separate weight buffer carries the `WEIGHT_BUF_TAG` high bit, and `as u32`
/// truncated it to an address inside unrelated activations — KittenTTS's
/// iSTFT ConvTranspose read garbage weights and its waveform came out silent
/// once the arena outgrew a 2 GiB binding. Offsets past 4 GiB truncate the same
/// way. Such nodes take the packed `HostOp`, which resolves both.
fn whole_arena_host_ok(arena: &crate::buffer::Arena, node: &rlx_ir::Node) -> bool {
    node.inputs
        .iter()
        .chain(std::iter::once(&node.id))
        .all(|&id| {
            if !arena.has(id) {
                return true;
            }
            let off = arena.offset(id);
            !crate::buffer::is_weight_off(off) && off + arena.len_of(id) <= u32::MAX as usize
        })
}

/// Ops whose lowering emits a host step holding absolute `u32` byte offsets.
/// See the guard at the top of the node loop. `ConvTranspose2d`/`3d` check
/// [`whole_arena_host_ok`] in their own arms.
fn lowers_to_u32_offset_host_step(op: &Op) -> bool {
    crate::unfuse::group_norm_act(op).is_some()
        || matches!(
            op,
            Op::Fft { .. }
                | Op::FftQ { .. }
                | Op::WelchPeaks { .. }
                | Op::LogMel
                | Op::LogMelBackward
                | Op::Im2Col { .. }
                | Op::RngNormal { .. }
                | Op::RngUniform { .. }
                | Op::Lstm { .. }
                | Op::GroupNorm { .. }
                | Op::LayerNorm2d { .. }
                | Op::ResizeNearest2x
                | Op::Reverse { .. }
                | Op::ArgMax { .. }
                | Op::ArgMin { .. }
                | Op::AxialRope2d { .. }
        )
}

/// Ops whose GPU lowering binds the output's arena window
/// (`bind_op_output_window`) but passes absolute `arena.offset / 4` element
/// offsets. Past the binding limit the window starts at its stripe, so for
/// any op outside stripe 0 — or reading a parked param — those offsets point
/// at the wrong data. See [`absolute_offsets_ok`].
fn lowers_with_absolute_offsets(op: &Op) -> bool {
    matches!(
        op,
        Op::AttentionBackward { .. }
            | Op::Sample { .. }
            | Op::Pool { .. }
            | Op::Cumsum { .. }
            | Op::CumProd { .. }
            | Op::CumMax { .. }
            | Op::SelectiveScan { .. }
            | Op::Mamba2 { .. }
            | Op::Gru { .. }
            | Op::Rnn { .. }
            | Op::BatchNormInference { .. }
            | Op::BatchNormInferenceBackwardInput { .. }
            | Op::BatchNormInferenceBackwardGamma { .. }
            | Op::BatchNormInferenceBackwardBeta
            | Op::Quantize { .. }
            | Op::QMatMul { .. }
            | Op::QConv2d { .. }
            | Op::ScaledQuantScale { .. }
            | Op::ScaledQuantize { .. }
            | Op::ScaledDequantize { .. }
            | Op::ScaledMatMul { .. }
            | Op::GroupedMatMul
            | Op::ScaledGroupedMatMul { .. }
            | Op::TopK { .. }
            | Op::ScatterAdd { .. }
            | Op::RmsNormBackwardInput { .. }
            | Op::LayerNormBackwardInput { .. }
            | Op::LayerNormBackwardGamma { .. }
            | Op::RopeBackward { .. }
            | Op::CumsumBackward { .. }
            | Op::GatherBackward { .. }
    )
}

/// Whether absolute element offsets address `node`'s operands correctly
/// inside the output's bind window: no parked param, the window starts at 0,
/// and every operand ends inside it.
fn absolute_offsets_ok(
    device: &wgpu::Device,
    arena: &crate::buffer::Arena,
    node: &rlx_ir::Node,
) -> bool {
    let ids: Vec<NodeId> = node
        .inputs
        .iter()
        .chain(std::iter::once(&node.id))
        .copied()
        .filter(|&id| arena.has(id))
        .collect();
    if ids
        .iter()
        .any(|&id| crate::buffer::is_weight_off(arena.offset(id)))
    {
        return false;
    }
    let (base, size) = arena_window_for_nodes(device, arena, &[node.id]);
    base == 0
        && ids
            .iter()
            .all(|&id| (arena.offset(id) + arena.len_of(id)) as u64 <= size)
}

/// A bind window holding all of `ids`, when a kernel can address them in it:
/// none is a parked param, they sit in one stripe, and the span fits a
/// binding. `None` sends the op to its host step.
fn builtin_gpu_window(
    device: &wgpu::Device,
    arena: &crate::buffer::Arena,
    ids: &[NodeId],
) -> Option<(u64, u64)> {
    if ids
        .iter()
        .any(|&id| !arena.has(id) || crate::buffer::is_weight_off(arena.offset(id)))
    {
        return None;
    }
    if arena.is_sharded() {
        let s = arena.shard_size;
        let first = arena.offset(ids[0]) / s;
        if ids.iter().any(|&id| {
            arena.offset(id) / s != first || (arena.offset(id) + arena.len_of(id) - 1) / s != first
        }) {
            return None;
        }
    }
    let lo = ids.iter().map(|&id| arena.offset(id)).min()? as u64;
    let hi = ids
        .iter()
        .map(|&id| arena.offset(id) + arena.len_of(id))
        .max()? as u64;
    if hi - lo > device.limits().max_storage_buffer_binding_size {
        return None;
    }
    let (base, size) = arena_window_for_nodes(device, arena, ids);
    ids.iter()
        .all(|&id| {
            let o = arena.offset(id) as u64;
            o >= base && o + arena.len_of(id) as u64 <= base + size && (o - base).is_multiple_of(4)
        })
        .then_some((base, size))
}

/// Push a [`crate::builtin_gpu_kernels`] kernel as a `WgpuGpuKernel` step.
#[allow(clippy::too_many_arguments)]
fn push_builtin_gpu_kernel(
    device: &wgpu::Device,
    arena: &crate::buffer::Arena,
    name: &str,
    params: &[u32],
    out_elems: u32,
    base: u64,
    size: u64,
    schedule: &mut Vec<Step>,
    uniforms: &mut Vec<wgpu::Buffer>,
    bind_groups: &mut Vec<wgpu::BindGroup>,
) {
    crate::builtin_gpu_kernels::ensure_registered();
    let gk = crate::wgpu_gpu_custom::lookup(name).expect("built-in kernel registered");
    let kernel = crate::wgpu_gpu_custom::get_or_build_pipeline(device, &*gk);
    let pbuf = crate::wgpu_gpu_custom::make_params_buffer(device, params);
    let bg = bind_arena_window(device, kernel.as_ref(), arena, base, size, &pbuf);
    schedule.push(Step::WgpuGpuKernel {
        name: name.to_string(),
        workgroups: gk.workgroups(out_elems),
    });
    uniforms.push(pbuf);
    bind_groups.push(bg);
}

fn int_range_f32(dt: rlx_ir::DType) -> (f32, f32) {
    match dt {
        rlx_ir::DType::I8 => (i8::MIN as f32, i8::MAX as f32),
        rlx_ir::DType::I16 => (i16::MIN as f32, i16::MAX as f32),
        rlx_ir::DType::I32 => (i32::MIN as f32, i32::MAX as f32),
        rlx_ir::DType::I64 => (i64::MIN as f32, i64::MAX as f32),
        rlx_ir::DType::U8 => (0.0, u8::MAX as f32),
        rlx_ir::DType::U32 => (0.0, u32::MAX as f32),
        // Non-int dst never reaches here (guarded by is_int at the call site).
        _ => (f32::NEG_INFINITY, f32::INFINITY),
    }
}

/// Cast target-class code for a fused `ChainStep::Cast`, packed into the chain
/// step's `sub` word (op_kind==1) and decoded by `apply_cast` in
/// `elementwise_region.wgsl`. The fused chain carries only the TARGET dtype, so
/// the source is assumed float for int targets (the common case; an int→int
/// narrow inside a region would saturate rather than wrap — unrepresentable in
/// the f32 arena either way). Float targets (incl. F16/BF16 kept as f32) map to
/// identity; F64/C64 targets are rejected before this is reached.
fn cast_region_sub(dt: rlx_ir::DType) -> u32 {
    match dt {
        rlx_ir::DType::Bool => 1,
        rlx_ir::DType::I8 => 2,
        rlx_ir::DType::I16 => 3,
        rlx_ir::DType::I32 => 4,
        rlx_ir::DType::I64 => 5,
        rlx_ir::DType::U8 => 6,
        rlx_ir::DType::U32 => 7,
        _ => 0,
    }
}

/// Overwrite each fused `Cast` step's `sub` word with its target-class code
/// (see [`cast_region_sub`]). The shared `rlx_ir::encode_chain_steps` drops the
/// Cast dtype (encodes `sub=0` = identity); wgpu re-injects it so the region
/// kernel performs the real float→int / →Bool conversion.
fn patch_region_cast_subs(chain: &[rlx_ir::op::ChainStep], chain_enc: &mut [u32]) {
    for (k, step) in chain.iter().enumerate() {
        if let rlx_ir::op::ChainStep::Cast(to, _) = step {
            // F64 has no f32-arena storage — a fused F64 cast can't run here.
            if matches!(to, rlx_ir::DType::F64) {
                panic!(
                    "rlx-wgpu fused Cast->{to:?}: the f32-uniform arena has no \
                     F64 storage — run this cast on CPU/Metal"
                );
            }
            // Complex casts must never reach a fused region: `mark_elementwise`
            // excludes complex ops (the f32-scalar region kernel can't re-pair
            // `[re, im]` lanes), so they stay standalone and route through the
            // `complex_cast` pass. Reaching here means the exclusion regressed —
            // panic loudly rather than emit a silently-wrong lane-move.
            if to.is_complex() {
                panic!(
                    "rlx-wgpu fused Cast->{to:?}: complex casts must be excluded \
                     from region fusion (mark_elementwise) and lowered as a \
                     standalone complex_cast pass — this is a fusion-exclusion bug"
                );
            }
            let idx = k * 4 + 1;
            if idx < chain_enc.len() {
                chain_enc[idx] = cast_region_sub(*to);
            }
        }
    }
}

/// True when SPIR-V paths should host-fallback.
///
/// Virtually-sharded arenas (NVIDIA 2 GiB bind) force host for most ops.
/// Discrete Vulkan/DX12 runs elementwise, norm and structural ops on the GPU
/// like Metal does. `RLX_WGPU_DISCRETE_HOST=1` hosts them instead
/// ([`crate::device::discrete_hosts_ops`]): elementwise via
/// [`should_pack_host_op`], Expand/Concat/Transpose/Narrow/Conv via
/// [`wgpu_prefer_structure_host`] / [`wgpu_prefer_conv_host`]. Virtually
/// sharded arenas still host unless `RLX_WGPU_SHARD_GPU=1`.
fn wgpu_prefer_host_fallback(arena: &crate::buffer::Arena) -> bool {
    if rlx_ir::env::flag("RLX_WGPU_FORCE_HOST") {
        return true;
    }
    if rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    if arena.is_sharded() {
        return true;
    }
    rlx_ir::env::flag("RLX_WGPU_DISCRETE_HOST") && crate::device::coop_discrete_backend()
}

/// Expand / Concat / Transpose / Narrow: host when virtually sharded, under
/// `RLX_WGPU_FORCE_HOST`, or on discrete Vulkan/DX12 with
/// `RLX_WGPU_DISCRETE_HOST=1`.
/// `Op::ResizeNearest2x`, bare or wrapped alone in a `TransformRegion`.
fn is_resize_nearest2x(op: &Op) -> bool {
    match op {
        Op::ResizeNearest2x => true,
        Op::TransformRegion { steps, .. } => {
            steps.len() == 1
                && matches!(
                    steps[0],
                    rlx_ir::op::TransformStep::ResizeNearest2x(rlx_ir::op::ChainOperand::Input(0))
                )
        }
        _ => false,
    }
}

fn wgpu_prefer_structure_host(arena: &crate::buffer::Arena) -> bool {
    if rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    wgpu_prefer_host_fallback(arena) || crate::device::discrete_hosts_ops()
}

/// Debug: `RLX_WGPU_STAGE_SKIP=a-b,c` keeps those node ids off the staging
/// stripe (they host).
fn stage_skipped(id: usize) -> bool {
    let Some(s) = rlx_ir::env::var("RLX_WGPU_STAGE_SKIP") else {
        return false;
    };
    s.split(',').any(|p| match p.split_once('-') {
        Some((a, b)) => {
            a.parse().is_ok_and(|a: usize| id >= a) && b.parse().is_ok_and(|b: usize| id <= b)
        }
        None => p.parse() == Ok(id),
    })
}

/// Bytes an op's operands and output take (each 256-aligned, aliases once)
/// when they do not all lie in one arena stripe and the op has no
/// two-window kernel; `None` when it needs no staging.
fn straddle_footprint(
    arena: &crate::buffer::Arena,
    node: &rlx_ir::Node,
    graph: &Graph,
) -> Option<usize> {
    if two_window_ok(arena, node, graph) {
        return None;
    }
    let mut ids: Vec<NodeId> = node.inputs.clone();
    ids.push(node.id);
    let mut spans = Vec::new();
    let mut seen: Vec<usize> = Vec::new();
    let mut bytes = 0usize;
    for id in ids {
        let Some(&off) = arena.offsets.get(&id) else {
            continue;
        };
        let len = arena.len_of(id);
        spans.push((off, len));
        if !seen.contains(&off) {
            seen.push(off);
            bytes += len.max(1).div_ceil(256) * 256;
        }
    }
    arena.straddles_shards(&spans).map(|_| bytes)
}

/// Ops routed to packed [`Step::HostOp`] when hosting is required.
/// Expand / Conv / Transpose / Narrow / Concat / DequantMatMul / Custom keep
/// dedicated host paths. View-like Gather stays on GPU GatherSplit / axis
/// kernels unless separately hosted.
/// True when this op's operands and output do not all lie in one arena stripe.
///
/// Wraps [`crate::buffer::Arena::straddles_shards`], which is the general form
/// of the older matmul-only `arena_span_crosses_shard`. Reports once per process
/// so a striped run says why an op left the GPU instead of silently getting
/// slower.
fn op_straddles_shards(arena: &crate::buffer::Arena, node: &rlx_ir::Node, graph: &Graph) -> bool {
    let span = |id: rlx_ir::NodeId| -> Option<(usize, usize)> {
        if !arena.has(id) {
            return None;
        }
        let n = graph.node(id);
        let bytes = n
            .shape
            .num_elements()
            .unwrap_or(0)
            .saturating_mul(n.shape.dtype().size_bytes());
        Some((arena.offset(id), bytes))
    };
    let mut spans: Vec<(usize, usize)> = node.inputs.iter().filter_map(|&i| span(i)).collect();
    if let Some(o) = span(node.id) {
        spans.push(o);
    }
    let Some(bad) = arena.straddles_shards(&spans) else {
        return false;
    };
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
        eprintln!(
            "[rlx-wgpu] straddles: {:?} node {} ({} spans)",
            node.op.kind(),
            node.id.0,
            bad.len()
        );
    }
    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "[rlx-wgpu] note: hosting {:?} — its operands span more than one arena \
             stripe ({} spans, e.g. {:?}), which a single-stripe binding would read \
             as zeros. Reported once per process.",
            node.op.kind(),
            bad.len(),
            &bad[..bad.len().min(3)]
        );
    }
    true
}

/// Whether `node` runs on the GPU with its input and output in separate
/// windows ([`crate::kernels::two_window_kernel`]) on a striped arena: an
/// ungrouped conv3d (plain, folded, LeakyReLU, or the argmax head) or a group
/// norm. Each tensor lies inside one stripe; an op whose input and output do
/// not share one used to run on the host — every layer of MindGrab under a
/// 1 GiB binding. `RLX_WGPU_NO_TWO_WINDOW` turns it off.
fn two_window_ok(arena: &crate::buffer::Arena, node: &rlx_ir::Node, graph: &Graph) -> bool {
    if !arena.is_sharded() || rlx_ir::env::flag("RLX_WGPU_NO_TWO_WINDOW") {
        return false;
    }
    // the weights are staged into the input stripe's reserve: there must be
    // a stripe beyond it (a reserve as large as the stripe overlaps the
    // tensors — 3% of labels wrong in `folds_on_striped_arena`)
    if crate::buffer::shard_stage_reserve() >= arena.shard_size {
        return false;
    }
    let conv = crate::unfuse::conv3d_geometry(&node.op).is_some_and(|g| g.3 <= 1)
        && node.inputs.len() >= 2;
    let norm = crate::unfuse::group_norm_act(&node.op).is_some();
    // each activation operand inside one stripe
    let one_stripe = |id: NodeId| {
        let o = arena.offset(id);
        crate::buffer::is_weight_off(o)
            || arena
                .straddles_shards(&[(o, 1), (o + arena.len_of(id).max(1) - 1, 1)])
                .is_none()
    };
    let f32 = |id: NodeId| {
        graph.node(id).shape.dtype() == rlx_ir::DType::F32 || crate::unfuse::is_half(graph.node(id))
    };
    // and clear of its stripe's stage reserve: a tensor past the stripe's
    // usable part gets a stripe of its own, reserve and all
    // (`snap_plan_to_shards_ex`), and the weights staged there would
    // overwrite its end (6% of a 1.1 MB input's conv wrong at 2 MiB stripes,
    // 1 MiB reserve)
    let clear_of_reserve = |id: NodeId| {
        let o = arena.offset(id);
        if crate::buffer::is_weight_off(o) {
            return true;
        }
        let end = o + arena.len_of(id).max(1);
        end <= arena.shard_stage_off(o) || o >= arena.shard_stage_end(o)
    };
    // input and output in different stripes: in one, the windows coincide.
    // (A weight left in another stripe — the browser keeps f32 params in the
    // arena — made such a conv not "fit" one window; binding two panicked.)
    let s = arena.shard_size;
    let apart = node.inputs.first().is_some_and(|&i| {
        let o = arena.offset(i);
        crate::buffer::is_weight_off(o) || o / s != arena.offset(node.id) / s
    });
    (conv || norm)
        && apart
        && f32(node.id)
        && one_stripe(node.id)
        && node
            .inputs
            .iter()
            .all(|&i| f32(i) && one_stripe(i) && clear_of_reserve(i))
}

/// A striped arena's op whose data input and output lie in one stripe (each
/// whole inside it): one window binds both, its parameters staged beside them.
fn same_stripe_ok(arena: &crate::buffer::Arena, node: &rlx_ir::Node) -> bool {
    if !arena.is_sharded() || rlx_ir::env::flag("RLX_WGPU_NO_TWO_WINDOW") {
        return false;
    }
    let Some(&i) = node.inputs.first() else {
        return false;
    };
    let s = arena.shard_size;
    let stripe = |id: NodeId| {
        let o = arena.offset(id);
        let last = o + arena.len_of(id).max(1) - 1;
        (!crate::buffer::is_weight_off(o) && o / s == last / s).then_some(o / s)
    };
    stripe(i).is_some() && stripe(i) == stripe(node.id)
}

fn should_pack_host_op(
    arena: &crate::buffer::Arena,
    op: &Op,
    node: &rlx_ir::Node,
    graph: &Graph,
) -> bool {
    // COMPLEX NEVER HOSTS.
    //
    // The host fallback packs the arena as plain f32 and replays the op through
    // rlx-cpu's real-valued kernel. For a C64 tensor that arena is interleaved
    // `[re, im]` lanes, so a complex multiply came back as the LANE-WISE product
    // `(ar*br, ai*bi)` instead of `(ar*br - ai*bi, ar*bi + ai*br)`.
    //
    // It hid well: complex ADD is lane-wise addition, so `c64_add_sub_bit_exact`
    // passed and only mul/div failed. And it only fires where this function
    // actually hosts elementwise ops — `coop_discrete_backend()`, i.e. discrete
    // NVIDIA Vulkan — so Metal-backed wgpu was always correct and the whole thing
    // read as a "Vulkan-only complex bug" in the kernel rather than a routing
    // decision made before any kernel was chosen.
    //
    // Complex ops have dedicated kernels (`binary_c64`, `complex_cast`,
    // `complex_wirtinger`) precisely because a scalar-per-lane model cannot reach
    // the partner lane. Sending them to a lane-blind path is never right.
    //
    // Verified on discrete NVIDIA Vulkan (`complex_parity`): without this
    // guard `c64_mul_div_close` and `c64_scalar_vector_broadcast_mul` both fail;
    // with it they pass. `expand_complex_materialized` fails either way — a
    // separate, pre-existing complex-Expand bug on that backend, not a routing
    // decision this can reach.
    if node.shape.dtype().is_complex()
        || node
            .inputs
            .iter()
            .any(|&i| graph.node(i).shape.dtype().is_complex())
    {
        return false;
    }
    // STRIPE-STRADDLING OPS ALWAYS HOST, even under `RLX_WGPU_SHARD_GPU`.
    //
    // A kernel binds ONE stripe. Slot placement guarantees no single tensor
    // straddles a boundary, which is not the same as guaranteeing an op's
    // *operands* share one — nothing in the planner knows which tensors are used
    // together. When they do not, the operand outside the bound window reads as
    // **zero**: no error, no warning, and a plausible-looking result. Measured:
    // a 3-op f32 chain with a 4 MiB shard cap returned 0.0 for 786432/786432
    // outputs instead of 18.0 (`shard_straddle_guard`).
    //
    // `RLX_WGPU_SHARD_GPU` asks to keep work on the GPU when the arena is
    // striped; it is a throughput preference, and it cannot be allowed to mean
    // "return zeros". So the straddle test runs BEFORE that opt-out and hosting
    // wins — the host path reads whole tensors and is stripe-agnostic, so the
    // answer is right and only this one op pays.
    if arena.is_sharded()
        && !two_window_ok(arena, node, graph)
        && op_straddles_shards(arena, node, graph)
    {
        return true;
    }
    if rlx_ir::env::flag("RLX_WGPU_SHARD_GPU") {
        return false;
    }
    if matches!(op, Op::MatMul) {
        return rlx_ir::env::flag("RLX_WGPU_HOST_MATMUL");
    }
    if matches!(
        op,
        Op::Softmax { .. }
            | Op::LayerNorm { .. }
            | Op::RmsNorm { .. }
            | Op::FusedResidualLN { .. }
            | Op::FusedResidualRmsNorm { .. }
    ) {
        if rlx_ir::env::flag("RLX_WGPU_GPU_NORM") {
            return false;
        }
        // Norms: host whenever the arena is virtually sharded, or on discrete
        // Vulkan/DX12 under `RLX_WGPU_DISCRETE_HOST=1`.
        return wgpu_prefer_host_fallback(arena)
            || crate::device::discrete_hosts_ops()
            || rlx_ir::env::flag("RLX_WGPU_HOST_NORM");
    }
    if matches!(
        op,
        Op::Binary(_) | Op::Where | Op::Fma | Op::Activation(_) | Op::GatedResidual
    ) {
        // Host on sharded arenas (and on discrete Vulkan/DX12 only under
        // `RLX_WGPU_DISCRETE_HOST=1`); `RLX_WGPU_SHARD_GPU=1` keeps them on
        // the GPU in both cases.
        return wgpu_prefer_host_fallback(arena) || crate::device::discrete_hosts_ops();
    }
    false
}

/// Workgroups per group for the native group norm: one per 16 Ki elements,
/// at most 256 (one partial per thread when they are combined). A norm whose
/// output overlaps its input keeps one: the split kernels park partials in
/// the output before the input is read in full.
/// `RLX_WGPU_GROUP_NORM_ONE_WG=1` keeps one everywhere.
fn group_norm_chunks(span: u32, in_byte: usize, out_byte: usize, out_bytes: usize) -> u32 {
    let overlap = in_byte < out_byte + out_bytes && out_byte < in_byte + out_bytes;
    if overlap || rlx_ir::env::flag("RLX_WGPU_GROUP_NORM_ONE_WG") {
        return 1;
    }
    span.div_ceil(16 << 10).clamp(1, 256)
}

/// `(n, c, 1, prod(rest))` for a GroupNorm input `[N, C, ...]` of rank >= 2.
fn group_norm_nchw_dims(shape: &rlx_ir::Shape) -> (u32, u32, u32, u32) {
    let dims: Vec<usize> = shape.dims().iter().map(|d| d.unwrap_static()).collect();
    assert!(
        dims.len() >= 2,
        "GroupNorm input needs rank >= 2, got {dims:?}"
    );
    let rest: usize = dims[2..].iter().product();
    (dims[0] as u32, dims[1] as u32, 1, rest as u32)
}

/// Whether `Op::GroupNorm` must fall back to the whole-arena host step.
///
/// Mirrors the LayerNorm/RmsNorm policy in [`wgpu_prefer_host_fallback`]:
/// virtually-sharded arenas keep the host path (the native kernel binds a
/// single arena window). `RLX_WGPU_HOST_NORM` forces it; `RLX_WGPU_GPU_NORM`
/// forces the kernel.
fn wgpu_prefer_host_norm(arena: &crate::buffer::Arena) -> bool {
    if rlx_ir::env::flag("RLX_WGPU_GPU_NORM") {
        return false;
    }
    wgpu_prefer_host_fallback(arena) || rlx_ir::env::flag("RLX_WGPU_HOST_NORM")
}

/// Conv2d hosts with the structural ops, or alone under `RLX_WGPU_CONV_HOST`.
fn wgpu_prefer_conv_host(arena: &crate::buffer::Arena) -> bool {
    wgpu_prefer_structure_host(arena) || rlx_ir::env::flag("RLX_WGPU_CONV_HOST")
}

thread_local! {
    /// Set when a node only the GPU kernels run ([`crate::unfuse::is_folded`])
    /// was about to be replayed on the host.
    static FOLDED_HOSTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A packed host replay of `node`. A folded node would replay wrong, so it
/// marks the compile for a retry without the folds.
fn host_op_step(graph: &Graph, node: &rlx_ir::Node, arena: &crate::buffer::Arena) -> Step {
    note_host_reads(graph, node);
    Step::HostOp {
        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
    }
}

/// A node about to run on the host: if the GPU kernels alone know its form
/// (a fold) or its storage (a packed half tensor, in or out), `compile`
/// starts again without the folds and packing.
fn note_host_reads(graph: &Graph, node: &rlx_ir::Node) {
    let half = crate::unfuse::is_half(node)
        || node
            .inputs
            .iter()
            .any(|&i| crate::unfuse::is_half(graph.node(i)));
    if half {
        if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!(
                "[rlx-wgpu] half-packed {:?} node {} would host",
                node.op.kind(),
                node.id.0
            );
        }
        FOLDED_HOSTED.with(|f| f.set(true));
    }
    if crate::unfuse::is_folded(node) {
        if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!(
                "[rlx-wgpu] folded {:?} node {} would host",
                node.op.kind(),
                node.id.0
            );
        }
        FOLDED_HOSTED.with(|f| f.set(true));
    }
}

pub(crate) fn compile_static_inner(
    graph: Graph,
    rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
) -> crate::backend::WgpuExecutable {
    // The activation folds are GPU-kernel forms. Where a folded node would
    // leave the GPU (a striped arena hosts ops whose operands span stripes),
    // compile again without them: the host replays the plain ops correctly,
    // and that op is slow either way.
    FOLDED_HOSTED.with(|f| f.set(false));
    let exe = compile_static_with(graph.clone(), rng.clone(), true);
    if !FOLDED_HOSTED.with(|f| f.replace(false)) {
        return exe;
    }
    if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
        eprintln!("[rlx-wgpu] a folded activation would run on the host: compiling without folds");
    }
    drop(exe);
    compile_static_with(graph, rng, false)
}

fn compile_static_with(
    graph: Graph,
    rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    folds: bool,
) -> crate::backend::WgpuExecutable {
    let dev = wgpu_device().expect("rlx-wgpu: no compatible adapter found");

    // Decompose composed/fused ops (FusedMatMulBiasAct, LoraMatMul,
    // FusedAttentionBlock, FusedTransformerLayer, ...) into primitive
    // sequences before memory planning so every intermediate gets a
    // regular arena slot. CPU/Metal/MLX lower the fused variants
    // directly with bespoke kernels; we choose simplicity over peak
    // throughput here.
    let graph = crate::unfuse::unfuse_with(graph, folds);
    // Elide the redundant reshapes unfuse/matmul-lowering emit — they alias
    // parents and block the planner's slot reuse (see collapse_reshapes).
    let graph = crate::unfuse::collapse_reshapes(graph);
    // Let broadcast `Binary` operands read through `(rep, len)` rather than a
    // materialised `Expand` (see fold_expand_into_binary).
    let graph = crate::unfuse::fold_expand_into_binary(graph);
    // Multi-head attention matmuls read Q / Kᵀ / V through strided views of the
    // qkv projection instead of narrow + transpose copies (Metal coop only).
    let graph = if matches!(dev.backend, wgpu::Backend::Metal)
        && crate::kernels::matmul_coop_f32_strided_kernel(&dev.device).is_some()
        && !rlx_ir::env::flag("RLX_WGPU_NO_STRIDED_BMM")
    {
        crate::unfuse::fold_strided_bmm(graph)
    } else {
        graph
    };

    if rlx_ir::env::flag("RLX_WGPU_DEBUG_OP_HIST") {
        let mut hist: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for node in graph.nodes() {
            *hist.entry(format!("{:?}", node.op.kind())).or_insert(0) += 1;
        }
        let mut sorted: Vec<_> = hist.into_iter().collect();
        sorted.sort_by_key(|a| std::cmp::Reverse(a.1));
        eprintln!("rlx-wgpu op histogram: {sorted:?}");
    }

    // conv/norm activations as f16, two to a word (`RLX_WGPU_HALF_ACTIVATIONS`);
    // a packed tensor bound for the host restarts without folds or packing
    let graph = if folds {
        crate::unfuse::maybe_pack_half(graph)
    } else {
        crate::unfuse::set_half_packed(false);
        graph
    };
    // f32-uniform slots + liveness reuse (pairwise `[n,n]` graphs); a packed
    // graph's halves at two bytes (the hybrid planner)
    let mut plan = if crate::unfuse::half_packed() {
        crate::buffer::plan_hybrid(&graph, 16)
    } else {
        plan_f32_uniform(&graph, 16)
    };
    // The shared planner only allocates a slot when its byte size is non-zero
    // (`rlx_compile::memory`), so a tensor with a zero-length dimension gets no entry at all —
    // LuxTTS's flow decoder builds an `Expand [0,1,512]`. Every arena lookup in this backend
    // (`Arena::offset`, bind-window checks, dispatch lowering) then panicked on a node the
    // planner had deliberately skipped. Give each one an explicit empty slot: zero bytes to
    // read or write, so any offset is as correct as any other, and the lookups all resolve.
    // `arena_span_bytes` skips zero-length ids so these never anchor a bind window.
    for node in graph.nodes() {
        if node.shape.num_elements() == Some(0) {
            plan.assignments
                .entry(node.id)
                .or_insert(rlx_compile::memory::BufferSlot { offset: 0, size: 0 });
        }
    }
    if rlx_ir::env::flag("RLX_WGPU_HAZARD_REPORT") {
        report_slot_hazards(&graph, &plan);
    }
    // `RLX_WGPU_ARENA_REPORT=1` says where the arena went. Striping is refused
    // outright, so when a graph is too big the only useful question is which
    // tensors made it that way.
    if rlx_ir::env::flag("RLX_WGPU_ARENA_REPORT") {
        let mut by_op: std::collections::HashMap<String, (usize, usize)> =
            std::collections::HashMap::new();
        let mut slots: Vec<(usize, String)> = Vec::new();
        for (id, slot) in &plan.assignments {
            let node = graph.nodes().iter().find(|n| n.id == *id);
            let name = node
                .map(|n| format!("{:?}", n.op.kind()))
                .unwrap_or_else(|| "?".into());
            let e = by_op.entry(name.clone()).or_insert((0, 0));
            e.0 += 1;
            e.1 += slot.size;
            let shape = node
                .map(|n| format!("{:?}", n.shape.dims()))
                .unwrap_or_default();
            slots.push((slot.size, format!("{name} {id:?} {shape} @{}", slot.offset)));
        }
        slots.sort_by_key(|s| std::cmp::Reverse(s.0));
        let mut agg: Vec<_> = by_op.into_iter().collect();
        agg.sort_by_key(|(_, (_, b))| std::cmp::Reverse(*b));
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[rlx-wgpu] arena {:.2} GiB over {} slots; distinct-slot sum {:.2} GiB",
            gib(plan.arena_size),
            plan.assignments.len(),
            gib(slots.iter().map(|s| s.0).sum::<usize>()),
        );
        for (op, (n, bytes)) in agg.iter().take(8) {
            eprintln!("    {op:<22} {n:>4} slots  {:.2} GiB", gib(*bytes));
        }
        // and the tensors themselves: a too-big arena is usually a few of them
        for (bytes, what) in slots.iter().take(12) {
            eprintln!(
                "    {:>9.1} MiB  {what}",
                *bytes as f64 / (1u64 << 20) as f64
            );
        }
    }
    let dequant_scratch = crate::gguf_gpu::dequant_gguf_scratch_bytes(&graph);
    let dequant_scratch_off = if dequant_scratch > 0 {
        let aligned = plan.arena_size.div_ceil(16) * 16;
        let new_size = aligned + dequant_scratch.div_ceil(16) * 16;
        if (new_size as u64) <= dev.device.limits().max_buffer_size {
            plan.arena_size = new_size;
            aligned
        } else {
            0
        }
    } else {
        0
    };
    // Ephemeral GatedDeltaNet state (`carry_state=false`) — shared across
    // layers like Metal/CUDA. Host fallback allocates on the CPU heap.
    let gdn_scratch = gdn_ephemeral_state_bytes(&graph);
    let gdn_scratch_off = if gdn_scratch > 0 {
        let aligned = plan.arena_size.div_ceil(16) * 16;
        let new_size = aligned + gdn_scratch.div_ceil(16) * 16;
        if (new_size as u64) <= dev.device.limits().max_buffer_size {
            plan.arena_size = new_size;
            aligned
        } else {
            0
        }
    } else {
        0
    };
    // Ping-pong scratch (pair) for native multi-layer GRU / Elman RNN
    // intermediate layer outputs; shared across ops like gdn_scratch.
    let rnn_gru_scratch = rnn_gru_scratch_bytes(&graph);
    let rnn_gru_scratch_off = if rnn_gru_scratch > 0 {
        let aligned = plan.arena_size.div_ceil(16) * 16;
        let new_size = aligned + rnn_gru_scratch.div_ceil(16) * 16;
        if (new_size as u64) <= dev.device.limits().max_buffer_size {
            plan.arena_size = new_size;
            aligned
        } else {
            0
        }
    } else {
        0
    };
    // Pre-walk to compute the max scratch any single op needs.
    // Currently only `Op::LayerNormBackwardGamma` uses scratch
    // (`num_workgroups * H * 4` bytes for the partial-sums buffer).
    let base_scratch_bytes = compute_scratch_bytes(&graph);
    // Reserve tail scratch for the im2col `col` matrix only when the opt-in
    // im2col+GEMM conv path is enabled (the default tiled/direct convs need
    // no extra scratch, so the arena stays lean).
    let conv_col_scratch = if rlx_ir::env::flag("RLX_WGPU_CONV_IM2COL") {
        conv_im2col_scratch_bytes(
            &graph,
            plan.arena_size,
            dev.device.limits().max_storage_buffer_binding_size,
        )
    } else {
        0
    };
    let scratch_bytes = {
        let max_bind = dev.device.limits().max_storage_buffer_binding_size;
        let max_buf = dev.device.limits().max_buffer_size;
        // Large unsharded arenas (> storage bind cap) stage far operands into
        // a dedicated tail so `scratch_off` is not stuck at `arena.size`.
        // On ~2 GiB max_buffer adapters (VirtIO/DX12), a full 768 MiB stage
        // on top of a nearly-full act arena + weight buffer OOMs — keep a
        // modest tail; `RLX_WGPU_SHARD_STAGE_MIB` still overrides.
        let stage = if (plan.arena_size as u64) > max_bind {
            let full = crate::buffer::shard_stage_reserve();
            if max_buf <= (2u64 << 30) && rlx_ir::env::var("RLX_WGPU_SHARD_STAGE_MIB").is_none() {
                full.min(64 * 1024 * 1024)
            } else {
                full
            }
        } else {
            0
        };
        base_scratch_bytes.max(conv_col_scratch).max(stage)
    };
    // When the single-buffer arena would exceed the storage bind limit (or
    // max_buffer_size), split params into a separate weight buffer so the act
    // arena stays compact. Needed for NVIDIA ~2 GiB binds (Qwen3 F32 GGUF /
    // safetensors) and 27B-class packed GGUF. Only fused GGUF GEMV binds the
    // weight buffer directly; other ops stage params into the act window.
    let max_buf = dev.device.limits().max_buffer_size;
    let max_bind = dev.device.limits().max_storage_buffer_binding_size;
    // Use the split/view-alias planner when the arena exceeds one storage bind
    // window (not only when it exceeds max_buffer_size). On Metal we raise
    // max_buffer_size to ~40 GiB so F5 fits in one buffer, but Param→Reshape
    // views still need the split pass or they stay zeroed and DiT collapses.
    // Weight-buffer offsets start at the weight split: on wasm32 that is
    // 3 GiB unless an earlier arena moved it, so an arena crossing it would
    // read its own offsets as weight offsets. Split before it can (the split
    // path then admits the arena, `tag32::admit_arena`) — a no-op on 64-bit.
    let split_at = max_bind.min(crate::buffer::weight_buf_tag() as u64);
    // Packed GGUF weights read only by the fused GEMV can also live in the
    // weight buffer when the arena is small: the GEMV binds it in place, and
    // a second executable over the same weights (another decode rung, the
    // prefill graph) can then adopt it (`share_weights_from`) instead of
    // holding a copy of its own. Not when a tail scratch zone was reserved
    // above — `from_plan_split` re-plans the activations and would not keep it.
    let packed_in_place = !rlx_ir::env::flag("RLX_WGPU_PACKED_IN_ARENA")
        && dequant_scratch == 0
        && gdn_scratch == 0
        && rnn_gru_scratch == 0
        && crate::gguf_gpu::packed_weights_bind_in_place(&graph);
    let one_buffer = (plan.arena_size + scratch_bytes) as u64 <= split_at && !packed_in_place;
    let mut arena = if (plan.arena_size + scratch_bytes) as u64 > split_at {
        Arena::from_plan_split(&dev.device, &plan, &graph, scratch_bytes)
    } else if packed_in_place {
        Arena::from_plan_split_opts(&dev.device, &plan, &graph, scratch_bytes, false)
    } else {
        Arena::from_plan_with_scratch(&dev.device, &plan, scratch_bytes)
    };
    let _ = max_buf;
    // The f16 shadow (half the arena again) is read only by Coop16 matmuls
    // (an f16 operand), Vulkan/DX12's CoopF16Vk, the f16 mirror of weights
    // spanning more than one binding, and the `RLX_WGPU_F16_WEIGHTS` /
    // `RLX_WGPU_F16_MIRROR` opt-ins. On a one-buffer arena within one binding
    // none of those can apply to an f16-free graph: drop it before any
    // parameter is written. Kept, an f32 model held 1.5x its weights, which
    // across MLX-Reason-CT's decoder stages ran past Metal's working set; its
    // command buffers then failed without an error and outputs read zeros.
    if one_buffer
        && arena.f16_buffer.is_some()
        && arena.size as u64 <= max_bind
        && !arena.is_sharded()
        && !rlx_ir::env::flag("RLX_WGPU_F16_WEIGHTS")
        && !rlx_ir::env::flag("RLX_WGPU_F16_MIRROR")
        // CoopF16Vk runs only when opted in (`coop_f16_vk_eligible`); kept
        // for every graph on a discrete Vulkan/DX12 GPU, the shadow made each
        // input upload twice, converted to f16 on the host (a 512 KB input:
        // ~170 µs of a run).
        && !(crate::device::coop_discrete_backend()
            && rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_ENABLE")
            && !rlx_ir::env::flag("RLX_WGPU_NO_COOP_F16_VK")
            && !rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_DISABLE"))
        && !graph
            .nodes()
            .iter()
            .any(|n| matches!(n.shape.dtype(), rlx_ir::DType::F16))
    {
        arena.f16_buffer = None;
    }
    if rlx_ir::env::flag("RLX_WGPU_ARENA_REPORT") {
        eprintln!(
            "[rlx-wgpu] arena build: plan {} + scratch {} vs split_at {} -> size {} sharded {}",
            plan.arena_size,
            scratch_bytes,
            split_at,
            arena.size,
            arena.is_sharded()
        );
    }
    // Override slot lengths with the actual elem*4 byte counts so
    // readback returns the right element count (slots may be
    // padded for alignment).
    for node in graph.nodes() {
        let elems = node.shape.num_elements().unwrap_or(0);
        // Actual byte length = (# of f32 lanes) × 4. Real/int/bool tensors are
        // widened to exactly ONE f32 lane per element (→ `elems * 4`). Complex
        // tensors genuinely occupy MULTIPLE f32 lanes — C64 = 2 lanes (8 B),
        // C128 = 4 lanes (16 B) — so `elems * 4` would truncate the slot and
        // drop the imaginary (and df64 lo) lanes on readback / aliasing copies.
        let dt = node.shape.dtype();
        let actual = if dt.is_complex() {
            elems * dt.size_bytes()
        } else if crate::unfuse::is_half(node) {
            // two halves to a word (`pack_half_activations`)
            (elems * 2).div_ceil(4) * 4
        } else {
            elems * 4
        };
        arena.set_actual_len(node.id, actual);
    }

    // Initialize Constants directly into the arena. The wgpu arena is f32-
    // uniform (4 bytes/elem; integer inputs are widened on upload), so integer
    // and bool constants must be converted to f32 here too — writing their raw
    // bytes would corrupt them (e.g. the VITS sequence-mask `arange` i64 const,
    // 8 bytes/elem, read back as f32 garbage → all-zero mask → dead encoder).
    for node in graph.nodes() {
        if let Op::Constant { data } = &node.op
            && arena.has(node.id)
            && !data.is_empty()
        {
            let widened: Option<Vec<u8>> = match node.shape.dtype() {
                rlx_ir::DType::I64 => Some(
                    data.as_chunks::<8>()
                        .0
                        .iter()
                        .flat_map(|c| (i64::from_le_bytes(*c) as f32).to_le_bytes())
                        .collect(),
                ),
                rlx_ir::DType::I32 => Some(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|c| (i32::from_le_bytes(*c) as f32).to_le_bytes())
                        .collect(),
                ),
                rlx_ir::DType::U32 => Some(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .flat_map(|c| (u32::from_le_bytes(*c) as f32).to_le_bytes())
                        .collect(),
                ),
                rlx_ir::DType::Bool | rlx_ir::DType::U8 => Some(
                    data.iter()
                        .flat_map(|&b| (b as f32).to_le_bytes())
                        .collect(),
                ),
                rlx_ir::DType::I8 => Some(
                    data.iter()
                        .flat_map(|&b| ((b as i8) as f32).to_le_bytes())
                        .collect(),
                ),
                _ => None,
            };
            let bytes: &[u8] = widened.as_deref().unwrap_or(data);
            let bytes_to_write = bytes.len().min(arena.len_of(node.id));
            // Chunked + shard-safe — a single `queue.write_buffer` of a
            // large F5 weight tile can truncate on Metal/wgpu and leave
            // the tail as zeros (teacher-forced peaks then sit ~5% low).
            arena.write_bytes_range(&dev.queue, arena.offset(node.id), &bytes[..bytes_to_write]);
        }
    }

    let mut input_offsets = HashMap::new();
    let mut param_offsets = HashMap::new();
    for node in graph.nodes() {
        match &node.op {
            Op::Input { name } => {
                input_offsets.insert(name.clone(), node.id);
            }
            Op::Param { name } => {
                param_offsets.insert(name.clone(), node.id);
            }
            _ => {}
        }
    }

    let mm_k = matmul_kernel(&dev.device);
    let mm_w = matmul_wide_kernel(&dev.device);
    let _mm_w_active = matmul_wide_active_kernel(&dev.device);
    let mm_f16w = matmul_f16w_kernel(&dev.device);
    let mm_bf16w = matmul_bf16w_kernel(&dev.device);
    let mm_f16c = matmul_f16_compute_kernel(&dev.device);
    let mm_coop = matmul_coop16_kernel(&dev.device);
    let mm_coop_f32 = matmul_coop_f32_active_kernel(&dev.device);
    let mm_cast = cast_f32_to_f16_kernel(&dev.device);
    let bk = binary_kernel(&dev.device);
    let uk = unary_kernel(&dev.device);
    let ck = compare_kernel(&dev.device);
    let wk = where_kernel(&dev.device);
    let fk = fma_kernel(&dev.device);
    let abk = activation_backward_kernel(&dev.device);

    let mut schedule = Vec::new();
    let mut uniforms = Vec::new();
    let mut bind_groups = Vec::new();
    let mut fft_gpu_steps: Vec<crate::fft_dispatch::FftGpuResources> = Vec::new();
    let mut meta_buffers: Vec<wgpu::Buffer> = Vec::new();
    let mut coop_f16_b_param: HashMap<u32, String> = HashMap::new();
    let mut coop_f16_vk_wide_bind_groups: HashMap<usize, wgpu::BindGroup> = HashMap::new();
    let mut coop_f16_vk_a_off: HashMap<usize, u32> = HashMap::new();
    let mm_w_active_compile = matmul_wide_active_kernel(&dev.device);

    // CoopF16Vk reads A and B from the f16 shadow. Without one (never built
    // when the adapter's max buffer is not above 2 GiB: RADV on a Radeon 780M
    // reports 2^31 − 1) its bind group fell through to the plain matmul layout
    // while `run` dispatched the coop pipeline — a wgpu validation panic. Such
    // matmuls take the F32 path, and no activation is mirrored for them.
    let coop_f16_vk_shadow = arena.f16_buffer.is_some();
    let coop_f16_vk_mirror_acts = if coop_f16_vk_shadow {
        collect_coop_f16_vk_mirror_activations(&graph, &dev.device)
    } else {
        HashSet::new()
    };
    let no_coop_f16_vk_without_shadow = |cp: MatmulCompute| {
        if cp == MatmulCompute::CoopF16Vk && !coop_f16_vk_shadow {
            MatmulCompute::F32
        } else {
            cp
        }
    };

    // Detect (FusedMatMulBiasAct → Narrow×3) split-QKV pattern. Returns
    // a map parent_node_id → (q_narrow_id, k_narrow_id, v_narrow_id).
    // The matmul_qkv kernel collapses the matmul + 3 narrows into one
    // dispatch by routing each output column to the right Q/K/V sink.
    //
    // CRITICAL: only mark a pattern site for elision when the parent
    // FMB will actually take the MatmulQkv path (which only fires
    // for F32 compute precision). For Coop16/CoopF32-eligible FMBs,
    // those kernels write to the FMB's *own* output slot, NOT the
    // 3 narrow slots — skipping the narrows would leave Q/K/V
    // uninitialized and attention would read garbage. Predict the
    // compute precision the FMB will receive; only skip when F32.
    // Emission order, and the last step that reads each node — together these
    // say whether a tensor is still live at some other node's step, which is
    // what the fused-write guards below need and the memory plan cannot tell
    // them (the plan is built before these folds are chosen).
    let node_pos: HashMap<NodeId, usize> = graph
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i))
        .collect();
    let last_use: HashMap<NodeId, usize> = {
        let mut m: HashMap<NodeId, usize> = HashMap::new();
        for (i, n) in graph.nodes().iter().enumerate() {
            for &inp in &n.inputs {
                let e = m.entry(inp).or_insert(0);
                *e = (*e).max(i);
            }
        }
        // Graph outputs are read after the whole schedule.
        for &o in &graph.outputs {
            m.insert(o, graph.nodes().len());
        }
        m
    };
    let mut qkv_split: HashMap<NodeId, (NodeId, NodeId, NodeId)> = HashMap::new();
    for (parent_id, qkv) in detect_split_qkv_pattern(&graph) {
        let parent = graph.node(parent_id);
        // Mirror the lowering's precision derivation. FMB inputs:
        // [a, w, bias]; we need (m, k, n) to query.
        let a_id = parent.inputs[0];
        let b_id = parent.inputs[1];
        let a_dims = graph.node(a_id).shape.dims();
        let b_dims = graph.node(b_id).shape.dims();
        let out_dims = parent.shape.dims();
        let (m, k, n) = if a_dims.len() >= 2 && b_dims.len() == 2 && out_dims.len() == a_dims.len()
        {
            let leading: usize = a_dims[..a_dims.len() - 2]
                .iter()
                .map(|d| d.unwrap_static())
                .product();
            let m_inner = a_dims[a_dims.len() - 2].unwrap_static();
            let k_inner = a_dims[a_dims.len() - 1].unwrap_static();
            let n_inner = b_dims[1].unwrap_static();
            ((leading * m_inner) as u32, k_inner as u32, n_inner as u32)
        } else if a_dims.len() == 2 && b_dims.len() == 2 {
            (
                a_dims[0].unwrap_static() as u32,
                a_dims[1].unwrap_static() as u32,
                b_dims[1].unwrap_static() as u32,
            )
        } else {
            continue; // unusual shape — let the regular FMB path handle
        };
        let cp = no_coop_f16_vk_without_shadow(derive_matmul_compute(
            &dev.device,
            &graph,
            &coop_f16_vk_mirror_acts,
            a_id,
            b_id,
            m,
            k,
            n,
        ));
        // F32 → matmul_qkv. CoopF32 → matmul_qkv_coop_f32. Both write
        // Q/K/V into the narrow output slots, so the narrows can be
        // elided. Coop16 still falls back to FMB+narrows (kernel
        // would need an f16-acc variant; deferred).
        if cp == MatmulCompute::F32 || cp == MatmulCompute::CoopF32 {
            // Slot-safety: the fused kernel writes Q/K/V into the narrow slots
            // *during the same dispatch that reads the matmul inputs* (A activation,
            // weight, bias). The memory planner, however, sees the narrows as born
            // at their (later) narrow step — after A's last read at this matmul —
            // so under liveness-aware reuse it may place a Q/K/V slot on top of a
            // still-being-read input (commonly Q reusing A's just-freed slot). The
            // fused write then clobbers A mid-dispatch and the K/V lanes that still
            // need A read corrupted input → nondeterministic drift on reused arenas
            // (bit-exact only under RLX_ARENA_NO_REUSE). Only elide the narrows when
            // no Q/K/V output aliases any matmul input; otherwise fall back to the
            // standard FMB (writes its own slot) + real Narrow steps, which read the
            // materialized parent after A is dead — always safe.
            let (q, k, v) = qkv;
            // The parent's own inputs are the common case, but they are not the
            // only tensor that can be sitting in a Q/K/V slot at the parent's
            // step. The planner believes Q/K/V are BORN at their (later) narrow
            // steps, so it is free to park ANY tensor whose live range spans the
            // parent there — and the fused write destroys it. `rlx-lightbeam` is
            // the repro: its GRU gate projection is shaped exactly like a QKV
            // split (one FMB → three axis-1 narrows of 24), and an unrelated
            // live activation shared a gate's slot, so wgpu alone drifted to
            // cos=0.958 while CPU/Metal/MLX/CoreML held 1e-8. Check every node
            // live across the parent's step, which subsumes the input check.
            let live_across = |t: NodeId| -> bool {
                graph.nodes().iter().any(|n| {
                    if n.id == t || n.id == parent_id || n.id == q || n.id == k || n.id == v {
                        return false;
                    }
                    let Some(&npos) = node_pos.get(&n.id) else {
                        return false;
                    };
                    let Some(&ppos) = node_pos.get(&parent_id) else {
                        return false;
                    };
                    if npos >= ppos || last_use.get(&n.id).copied().unwrap_or(0) < ppos {
                        return false;
                    }
                    arena_tensors_overlap(&arena, n.id, t)
                })
            };
            // The three sinks must also be disjoint from EACH OTHER, which
            // `live_across` cannot see: it excludes q, k and v from its scan by
            // construction, so an aliasing *among* them reads as safe. They
            // alias routinely. A `qkv_heads` helper emits
            // `narrow(q) → reshape → transpose → narrow(k) → …`, so each narrow
            // dies at its own transpose, one step before the next is born — and
            // the planner, correctly for the unfused order, hands all three the
            // same offset. Fused, one dispatch writes Q, K and V into those same
            // bytes at once, so all three heads end up holding a race-dependent
            // mix of one projection. AXON (`MannasAI/axon-eeg`) is the repro:
            // `block0_attn` at cos 0.61–0.80 varying run to run, with the three
            // narrows all at arena offset 278969856 and Q and K coming back with
            // an identical max. Exact under `RLX_ARENA_NO_REUSE=1`, which is
            // what made it look like an arena bug — the plan was always valid.
            let sinks_alias = arena_tensors_overlap(&arena, q, k)
                || arena_tensors_overlap(&arena, q, v)
                || arena_tensors_overlap(&arena, k, v);
            let unsafe_slot = sinks_alias || live_across(q) || live_across(k) || live_across(v);
            if !unsafe_slot {
                qkv_split.insert(parent_id, qkv);
            }
        }
    }
    let qkv_skip_narrows: HashSet<NodeId> = qkv_split
        .values()
        .flat_map(|&(q, k, v)| [q, k, v])
        .collect();

    // EEG-DINO / packed QKV: FMB → [B,S,3,H,D] → Narrow×3 (axis 2) → Attention.
    // Match CPU `compile_thunks` fused_strided_attn: read Q/K/V from the
    // packed parent with seq stride 3·H·D instead of materializing narrows.
    let mut packed_bshd_attn: HashMap<NodeId, (NodeId, u32)> = HashMap::new();
    let mut packed_bshd_skip_narrows: HashSet<NodeId> = HashSet::new();
    if !rlx_ir::env::flag("RLX_WGPU_NO_PACKED_BSHD_ATTN") {
        for node in graph.nodes() {
            let Op::Attention { .. } = &node.op else {
                continue;
            };
            if node.inputs.len() < 3 {
                continue;
            }
            if let Some((parent, head_width, narrows)) = rlx_ir::detect_packed_bshd_qkv_attention(
                &graph,
                node.inputs[0],
                node.inputs[1],
                node.inputs[2],
            ) {
                packed_bshd_attn.insert(node.id, (parent, head_width as u32));
                for narrow in narrows {
                    if rlx_ir::packed_bshd_narrow_elidable(&graph, narrow, node.id) {
                        packed_bshd_skip_narrows.insert(narrow);
                    }
                }
            }
        }
    }

    // Detect (Add → LayerNorm) where Add has multi-consumer downstream.
    // The standard `FuseResidualLN` pass declines to fuse these (its
    // single-consumer guard forces materializing the sum); we collapse
    // them here at the wgpu lowering level via `Step::FusedResidualLnTee`.
    // Returns:
    //   ln_to_tee: ln_id  → (h, delta, gamma, beta, sum_arena_id)
    //   skip_adds: { add_id }  — these Add nodes are computed by the
    //                            tee step; their normal Step emission
    //                            is suppressed.
    let (mut ln_to_tee, mut skip_adds) = detect_residual_ln_tee_pattern(&graph);

    // ── Arena-safety veto for the tee ────────────────────────────────
    // The tee moves the Add's work to the NORM's step, so `h` and `delta` are
    // read at `ln_pos` rather than at `add_pos`. The memory planner never sees
    // that edge — this fold happens here, after planning, so as far as liveness
    // is concerned both operands died at the Add. Anything emitted in between
    // may therefore have been given their bytes, including the norm's OWN
    // output slot, and the tee then adds whatever overwrote them.
    //
    // `rlx-eegdm` is the repro: LayerNorm node 76's output was placed at the
    // same offset (526336) as `h` (node 68), so the norm read its own partly
    // written output as the residual. Every magnitude survived — same max, same
    // per-row |sum| — while the row means shifted, which is why it presented as
    // a plausible cos=0.994 rather than as garbage. Correct on CPU/Metal/MLX/
    // CoreML (no such fold) and correct here under RLX_ARENA_NO_REUSE=1 or
    // RLX_PIN_OUTPUT_ANCESTORS=1, both of which stop the slot being reused.
    //
    // Veto rather than re-plan: in a real transformer `h` feeds the *next*
    // residual add, so it is still live across the norm and no writer can take
    // its slot — the fold this exists for is kept. It is only dropped where it
    // was never sound.
    {
        let order: HashMap<NodeId, usize> = graph
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i))
            .collect();
        let span = |id: NodeId| -> Option<(usize, usize)> {
            arena
                .has(id)
                .then(|| (arena.offset(id), arena.offset(id) + arena.len_of(id)))
        };
        let unsafe_tees: Vec<NodeId> = ln_to_tee
            .iter()
            .filter(|(ln_id, (h_id, delta_id, _, _, sum_id))| {
                let (Some(ln_pos), Some(add_pos)) =
                    (order.get(ln_id).copied(), order.get(sum_id).copied())
                else {
                    return true;
                };
                let operands: Vec<(usize, usize)> =
                    [*h_id, *delta_id].iter().filter_map(|&o| span(o)).collect();
                if operands.len() != 2 {
                    return true;
                }
                graph.nodes().iter().any(|n| {
                    let pos = order.get(&n.id).copied().unwrap_or(usize::MAX);
                    if pos <= add_pos || pos > ln_pos {
                        return false;
                    }
                    if rlx_compile::memory::is_pure_view(&graph, n) {
                        return false;
                    }
                    let Some((ws, we)) = span(n.id) else {
                        return false;
                    };
                    // The tee is one invocation per row, and it reads the
                    // whole of that row before writing any of it. So the norm
                    // aliasing an operand EXACTLY — same offset, same length —
                    // is safe: row r's write lands on row r's bytes, which that
                    // same invocation has already consumed, and no other row
                    // touches them. Only a partial or shifted overlap is fatal,
                    // and only from a *different* dispatch, which clobbers the
                    // bytes for good before the tee ever runs.
                    let hit = operands.iter().any(|&(os, oe)| {
                        let overlaps = ws < oe && we > os;
                        let exact_self_alias = n.id == **ln_id && ws == os && we == oe;
                        overlaps && !exact_self_alias
                    });
                    if hit && rlx_ir::env::flag("RLX_WGPU_TEE_VETO_LOG") {
                        eprintln!(
                            "[tee-veto]   ln={:?} add={:?} h={:?}{:?} delta={:?}{:?} clobbered by {:?} {:?} [{},{})",
                            ln_id, sum_id, h_id, span(*h_id), delta_id, span(*delta_id),
                            n.id, n.op, ws, we
                        );
                    }
                    hit
                })
            })
            .map(|(ln_id, _)| *ln_id)
            .collect();
        if rlx_ir::env::flag("RLX_WGPU_TEE_VETO_LOG") {
            eprintln!(
                "[tee-veto] {} tee(s) detected, {} vetoed as arena-unsafe",
                ln_to_tee.len(),
                unsafe_tees.len()
            );
        }
        for ln_id in unsafe_tees {
            if let Some((_, _, _, _, sum_id)) = ln_to_tee.remove(&ln_id) {
                // The Add must emit its own step again now that nothing else
                // computes it.
                skip_adds.remove(&sum_id);
            }
        }
    }

    // ── Post-fold write-set hazard check ─────────────────────────────
    // `report_slot_hazards` near the top of this function runs on the graph and
    // the plan, which is to say BEFORE any fold below has been chosen. Every
    // step's write set there is the slot its own node owns, so a fold that
    // writes slots belonging to *other* nodes is structurally invisible to it —
    // and that is the whole bug class. On AXON it reported 66 write-after-read
    // hazards, 0 of them not view-explained, while the split-QKV elision was
    // writing Q, K and V into one shared offset.
    //
    // Every fold that writes a slot it does not own registers its targets here,
    // and one check covers all of them. The first thing it checks is the
    // cheapest and the one nobody thought to: that a fold's own targets do not
    // alias EACH OTHER. `live_across` scans every other tensor live across the
    // fold's step and excludes q/k/v from that scan by construction, so three
    // sinks on one offset read as safe.
    let fold_writes: Vec<(NodeId, Vec<NodeId>, &'static str)> = qkv_split
        .iter()
        .map(|(&parent, &(q, k, v))| (parent, vec![q, k, v], "split-QKV elision"))
        .chain(
            ln_to_tee
                .iter()
                .map(|(&ln, &(_, _, _, _, sum))| (ln, vec![sum], "residual-LN tee")),
        )
        .collect();
    report_fold_write_hazards(&graph, &arena, &fold_writes);

    let mut coop_f16_host_activations: Vec<(NodeId, Activation, String)> = Vec::new();
    let mut static_once_steps: HashSet<usize> = HashSet::new();
    let mut static_weight_memo: HashMap<NodeId, bool> = HashMap::new();

    // Slot-safety for `static_once`: a static-weight pack may only skip recompute
    // on a graph re-run if it OWNS its arena slot exclusively. `plan_memory`'s
    // `extend_static_weight_pack_liveness` pins such packs to graph-end so they
    // get a private slot — but any pack the planner failed to pin shares a
    // liveness-reused slot, and a later node clobbers it, so run 2+ (bucketed LM
    // decode reuses one graph per token) reads stale data → zeroed lm_head
    // logits. Count materialized owners per arena offset; only offset-exclusive
    // (count==1) packs are marked run-once. Trusts the pin where it worked, falls
    // back to recompute where it didn't. Repro/verify: rlx-models backend_sweep.
    let mut offset_owner_count: HashMap<usize, usize> = HashMap::new();
    for n in graph.nodes() {
        if rlx_compile::memory::is_pure_view(&graph, n) || !arena.has(n.id) {
            continue;
        }
        *offset_owner_count.entry(arena.offset(n.id)).or_insert(0) += 1;
    }
    let slot_is_exclusive = |arena: &crate::buffer::Arena, id: NodeId| -> bool {
        arena.has(id) && offset_owner_count.get(&arena.offset(id)).copied() == Some(1)
    };

    let emit_uniform = |size: usize| -> wgpu::Buffer {
        dev.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rlx-wgpu uniform"),
            size: size as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };

    // STAGING STRIPE (`RLX_WGPU_STRADDLE_STAGE`). An op whose operands lie in
    // more than one arena stripe would otherwise run on the host (see
    // `op_straddles_shards`), which the browser refuses. Instead its operands
    // are copied, on the GPU (`Step::BufferCopy`, two-window copies), into one
    // extra stripe kept for this; the op runs there with its offsets pointing
    // at the copies, and its output is copied back before the next op lowers.
    // The stripe is one full stripe and keeps its stage reserve (weights an
    // op stages beside its operands); an op whose operands do not fit the
    // rest still hosts.
    let mut staging: Option<(usize, usize)> = None; // (logical base, bytes)
    // Only with `RLX_WGPU_SHARD_GPU` (ops kept on the GPU): a striped arena
    // otherwise hosts most ops, and a host step needs no staging (it reads
    // whole tensors) — reading staged copies it would race the GPU copies.
    if arena.is_sharded()
        && !arena.extra_shards.is_empty()
        && rlx_ir::env::flag("RLX_WGPU_STRADDLE_STAGE")
        && rlx_ir::env::flag("RLX_WGPU_SHARD_GPU")
    {
        let cap = arena.shard_size;
        // Ops whose operands fit one stripe; a larger one still hosts.
        let mut need = 0usize;
        let mut too_large = 0usize;
        for node in graph.nodes() {
            if matches!(
                node.op,
                Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
            ) {
                continue;
            }
            match straddle_footprint(&arena, node, &graph) {
                Some(bytes) if bytes + crate::buffer::shard_stage_reserve() <= cap => {
                    need = need.max(bytes)
                }
                Some(bytes) => {
                    too_large += 1;
                    if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
                        eprintln!(
                            "[rlx-wgpu] staging: {:?} node {} needs {:.2} GiB, out {:?}",
                            node.op.kind(),
                            node.id.0,
                            bytes as f64 / (1u64 << 30) as f64,
                            node.shape.dims()
                        );
                    }
                }
                None => {}
            }
        }
        if too_large > 0 && rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
            eprintln!("[rlx-wgpu] staging: {too_large} straddling ops exceed one stripe and host");
        }
        if need > 0 {
            let base = (1 + arena.extra_shards.len()) * cap;
            // A whole stripe: arena reads split at stripe boundaries and take
            // every stripe but the last as full.
            let size = cap;
            let buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rlx-wgpu staging stripe"),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            arena.extra_shards.push(buf);
            arena.staging = Some((base, size));
            staging = Some((base, size));
            if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
                eprintln!(
                    "[rlx-wgpu] staging stripe: {:.3} GiB at {base:#x}",
                    size as f64 / (1u64 << 30) as f64
                );
            }
        }
    }
    // The staged op's real offsets and its output's real offset, restored
    // (and the output copied back) at the top of the next iteration.
    let mut pending_stage: Option<(Vec<(NodeId, usize)>, Option<(usize, usize, usize)>)> = None;

    // Which node each emitted step belongs to. Recorded at the *top* of the next
    // iteration so the many `continue`s in the match below cannot skip it.
    let mut step_nodes: Vec<NodeId> = Vec::new();
    let mut prev_node: Option<NodeId> = None;
    // Leading-axis Gathers fused with what reads them (`rlx_opt::gather_fold`):
    // on an arena bound whole, with every fused tensor in it (not the weight
    // buffer, not half-packed); else none, and the Gathers run as they are.
    let fold_window =
        arena_whole_arena_bind(&arena, dev.device.limits().max_storage_buffer_binding_size)
            .filter(|_| !crate::unfuse::half_packed());
    let gather_folds = fold_window.and_then(|(base, _)| {
        use rlx_opt::gather_fold::{GatherFoldOptions, fold_params, gather_folds};
        let in_arena =
            |id: NodeId| arena.has(id) && !crate::buffer::is_weight_off(arena.offset(id));
        // FFTs through their Transposes: the `fft_radix2_full` lengths, f32
        // source and destination in the arena.
        let (ffts, fft_replaced) =
            rlx_opt::fft_fold::fft_folds(&graph, |n| n <= 1024 && !arena.is_sharded());
        let ffts_ok = ffts.iter().all(|(&fft, f)| {
            let src = f.input.map_or(graph.node(fft).inputs[0], |(s, _)| s);
            in_arena(src) && in_arena(f.output.unwrap_or(fft))
        });
        let (ffts, fft_replaced) = if ffts_ok {
            (ffts, fft_replaced)
        } else {
            (Default::default(), Default::default())
        };
        let folds = gather_folds(&graph, GatherFoldOptions::ALL, &fft_replaced);
        folds
            .by_out
            .iter()
            .all(|(&out, fold)| {
                let p = fold_params(&graph, &folds, fold, out, |_| base as u32);
                in_arena(out) && p.reads.iter().all(|&id| in_arena(id))
            })
            .then(|| {
                let skip = rlx_opt::gather_fold::fold_skips(&graph, &folds, &ffts, &fft_replaced);
                (folds, ffts, skip)
            })
    });
    for node in graph.nodes() {
        if let Some((saved, out)) = pending_stage.take() {
            if let Some((staged, real, bytes)) = out {
                schedule.push(Step::BufferCopy {
                    src_byte_off: staged as u64,
                    dst_byte_off: real as u64,
                    bytes: bytes as u32,
                });
            }
            for (id, off) in saved {
                arena.offsets.insert(id, off);
            }
        }
        if let Some(prev) = prev_node {
            while step_nodes.len() < schedule.len() {
                step_nodes.push(prev);
            }
        }
        prev_node = Some(node.id);
        if let (Some((folds, ffts, skip)), Some((base, size))) = (&gather_folds, fold_window) {
            if skip.contains(&node.id) {
                continue;
            }
            if let (Some(fold), Op::Fft { inverse, norm, .. }) = (ffts.get(&node.id), &node.op) {
                use wgpu::util::DeviceExt as _;
                const NONE: u32 = u32::MAX;
                let x = node.inputs[0];
                let meta = rlx_ir::fft::fft_meta(&graph.node(x).shape);
                let (in_map, out_map) = rlx_opt::fft_fold::fft_fold_maps(&graph, node.id, fold);
                let mut maps: Vec<u32> = Vec::new();
                let mut put = |m: Vec<u32>| {
                    let at = maps.len() as u32;
                    maps.extend(m);
                    at
                };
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
                if maps.is_empty() {
                    maps.push(0);
                }
                let src = fold.input.map_or(x, |(s, _)| s);
                let dst = fold.output.unwrap_or(node.id);
                let params = crate::kernels::FftMappedParams {
                    src: arena_local_off_f32(&arena, src, base),
                    dst: arena_local_off_f32(&arena, dst, base),
                    n: meta.n_complex as u32,
                    log2n: (meta.n_complex as u32).trailing_zeros(),
                    inverse: u32::from(*inverse),
                    norm_scale: norm.output_scale(meta.n_complex, *inverse) as f32
                        * fold.scale.unwrap_or(1.0),
                    outer: meta.outer as u32,
                    in_map: in_at,
                    out_map: out_at,
                    _pad: [0; 3],
                };
                schedule.push(Step::FftMapped { params });
                let fk = crate::kernels::fft_mapped_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<crate::kernels::FftMappedParams>());
                let map_buf = dev
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rlx-wgpu fft_mapped maps"),
                        contents: bytemuck::cast_slice(&maps),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let bg =
                    bind_arena_window_and_maps(&dev.device, fk, &arena, base, size, &u, &map_buf);
                uniforms.push(u);
                bind_groups.push(bg);
                continue;
            }
            if let Some(fold) = folds.by_out.get(&node.id) {
                use wgpu::util::DeviceExt as _;
                let mut p = rlx_opt::gather_fold::fold_params(&graph, folds, fold, node.id, |id| {
                    arena_local_off_f32(&arena, id, base)
                });
                // A Transpose written through: its write map, at offset 0.
                let maps = match p.through {
                    Some(t) => {
                        p.words[67] = 0;
                        rlx_opt::fft_fold::write_through_map(&graph, t)
                    }
                    None => vec![0],
                };
                schedule.push(Step::GatherFused {
                    params: crate::kernels::GatherFusedParams { w: p.words },
                });
                let fk = crate::kernels::gather_fused_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<crate::kernels::GatherFusedParams>());
                let map_buf = dev
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("rlx-wgpu gather_fused map"),
                        contents: bytemuck::cast_slice(&maps),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let bg =
                    bind_arena_window_and_maps(&dev.device, fk, &arena, base, size, &u, &map_buf);
                uniforms.push(u);
                bind_groups.push(bg);
                continue;
            }
        }
        // A straddling concat is a set of GPU copies, however large (no
        // staging): for each of the `outer` rows before its axis, each input's
        // row goes to its slice of the output's row. Up to 4096 copies.
        if staging.is_some()
            && !rlx_ir::env::flag("RLX_WGPU_NO_CONCAT_COPY")
            && let Op::Concat { axis } = node.op
            && arena.offsets.contains_key(&node.id)
            && node
                .inputs
                .iter()
                .all(|i| arena.offsets.contains_key(i) && arena.len_of(*i) > 0)
            && straddle_footprint(&arena, node, &graph).is_some()
        {
            let dims: Vec<usize> = node
                .shape
                .dims()
                .iter()
                .map(|d| d.unwrap_static())
                .collect();
            let outer: usize = dims[..axis].iter().product();
            let out_row = arena.len_of(node.id) / outer.max(1);
            if outer >= 1
                && outer * node.inputs.len() <= 4096
                && out_row * outer == arena.len_of(node.id)
            {
                let out = arena.offsets[&node.id];
                let mut col = 0usize;
                for &i in &node.inputs {
                    let in_row = arena.len_of(i) / outer;
                    for r in 0..outer {
                        schedule.push(Step::BufferCopy {
                            src_byte_off: (arena.offsets[&i] + r * in_row) as u64,
                            dst_byte_off: (out + r * out_row + col) as u64,
                            bytes: in_row as u32,
                        });
                    }
                    col += in_row;
                }
                continue;
            }
        }
        if let Some((base, size)) = staging
            && !matches!(
                node.op,
                Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
            )
            && straddle_footprint(&arena, node, &graph)
                .is_some_and(|b| b + crate::buffer::shard_stage_reserve() <= size)
            && !stage_skipped(node.id.0 as usize)
        {
            if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
                eprintln!(
                    "[rlx-wgpu] staged {:?} node {} inputs {:?} out {:?}",
                    node.op.kind(),
                    node.id.0,
                    node.inputs.iter().map(|i| i.0).collect::<Vec<_>>(),
                    node.shape.dims()
                );
            }
            // Distinct real offsets (aliases share one copy), inputs then output.
            let mut placed: Vec<(usize, usize)> = Vec::new(); // (real, staged)
            let mut cursor = base;
            let mut saved = Vec::new();
            let mut ids: Vec<NodeId> = node.inputs.clone();
            ids.push(node.id);
            for (k, &id) in ids.iter().enumerate() {
                if !arena.offsets.contains_key(&id) {
                    continue;
                }
                let real = arena.offsets[&id];
                let len = arena.len_of(id);
                let staged = match placed.iter().find(|(r, _)| *r == real) {
                    Some(&(_, st)) => st,
                    None => {
                        let st = cursor;
                        cursor += len.max(1).div_ceil(256) * 256;
                        placed.push((real, st));
                        // Inputs are copied in; the output (the last id) is not.
                        if k + 1 < ids.len() && len > 0 {
                            schedule.push(Step::BufferCopy {
                                src_byte_off: real as u64,
                                dst_byte_off: st as u64,
                                bytes: len as u32,
                            });
                        }
                        st
                    }
                };
                saved.push((id, real));
                arena.offsets.insert(id, staged);
            }
            let out = arena.offsets.contains_key(&node.id).then(|| {
                let real = saved
                    .iter()
                    .rev()
                    .find(|(id, _)| *id == node.id)
                    .map(|x| x.1)
                    .unwrap();
                (arena.offsets[&node.id], real, arena.len_of(node.id))
            });
            pending_stage = Some((saved, out));
        }

        // Helpers — capture device + arena into closures isn't
        // ergonomic in the loop, so inline the bind-group build
        // when each step is emitted below.
        let elems = node.shape.num_elements().unwrap_or(0) as u32;
        // Kernels in `lowers_with_absolute_offsets` bind the output's window
        // but address every operand by its absolute arena offset, which is
        // right only when that window starts at 0 and holds every operand.
        // These ops lower to host steps that keep absolute byte offsets as
        // `u32`. A parked param's offset carries `WEIGHT_BUF_TAG` (bit 62), and
        // past 4 GiB an activation's offset does not fit either; the cast drops
        // the high bits and the step reads whatever sits at the remainder. Run
        // them as a generic `HostOp` instead: it stages each operand on its own
        // and resolves both cases.
        let absolute_offsets_wrong = lowers_with_absolute_offsets(&node.op)
            && !absolute_offsets_ok(&dev.device, &arena, node);
        if (absolute_offsets_wrong
            || (lowers_to_u32_offset_host_step(&node.op) && !whole_arena_host_ok(&arena, node)))
            && !two_window_ok(&arena, node, &graph)
            // a folded group norm in one stripe: the GPU kernel's one window
            && !(crate::unfuse::group_norm_act(&node.op).is_some() && same_stripe_ok(&arena, node))
        {
            schedule.push(host_op_step(&graph, node, &arena));
            continue;
        }
        match &node.op {
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. } => continue,
            // Virtually-sharded arenas: SPIR-V windowed elementwise / matmul /
            // norm paths collapse NSF (peak ~0.05). Host those ops with packed
            // per-tensor staging. Dedicated paths below still own Expand / Conv /
            // DequantMatMul / Custom / indexing / ConvTranspose.
            // Unsharded discrete: Binary/Activation stay on GPU; Expand/Conv/…
            // still host via wgpu_prefer_structure_host / wgpu_prefer_conv_host.
            op if should_pack_host_op(&arena, op, node, &graph) => {
                schedule.push(host_op_step(&graph, node, &arena));
                continue;
            }
            Op::MatMul => {
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let a_shape = graph.node(a_id).shape.dims();
                let b_shape = graph.node(b_id).shape.dims();
                let out_shape = node.shape.dims();
                // Three patterns:
                //   • 2D×2D                              → batch=1
                //   • [..,M,K] × [K,N]  (broadcast rhs)  → batch=1, flatten leading into M
                //   • [..,M,K] × [..,K,N] (matched batch)→ batch=prod(leading), per-batch strides
                let (m, k, n, batch, a_bs, b_bs, c_bs) = if a_shape.len() == 2
                    && b_shape.len() == 2
                    && out_shape.len() == 2
                {
                    (
                        a_shape[0].unwrap_static() as u32,
                        a_shape[1].unwrap_static() as u32,
                        b_shape[1].unwrap_static() as u32,
                        1u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                } else if a_shape.len() >= 2
                    && b_shape.len() == 2
                    && out_shape.len() == a_shape.len()
                {
                    let leading: usize = a_shape[..a_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
                    let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
                    let n_inner = b_shape[1].unwrap_static();
                    (
                        (leading * m_inner) as u32,
                        k_inner as u32,
                        n_inner as u32,
                        1u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                } else if (a_shape.len() >= 3 || b_shape.len() >= 3)
                    && a_shape.len() >= 2
                    && b_shape.len() >= 2
                    && out_shape.len() == a_shape.len().max(b_shape.len())
                {
                    // Batched: leading PRODUCTS match the output, OR are 1 and
                    // BROADCAST across the batch (per-matrix stride 0 — reuse
                    // matrix 0). Covers a=[1,H,M,K]×b=[H,K,N] (rank mismatch)
                    // AND a=[1,M,K]×b=[B,K,N] (same-rank batch-1 broadcast).
                    let lead_a: usize = a_shape[..a_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let lead_b: usize = b_shape[..b_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let lead_out: usize = out_shape[..out_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let ok = (lead_a == lead_out || lead_a == 1)
                        && (lead_b == lead_out || lead_b == 1)
                        && lead_out == lead_a.max(lead_b);
                    if !ok {
                        panic!(
                            "rlx-wgpu MatMul: batched leading-product mismatch \
                                a={a_shape:?} b={b_shape:?} out={out_shape:?}"
                        );
                    }
                    let b_count: usize = lead_out;
                    let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
                    let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
                    let n_inner = b_shape[b_shape.len() - 1].unwrap_static();
                    let a_str = if lead_a == 1 && lead_out > 1 {
                        0
                    } else {
                        m_inner * k_inner
                    };
                    let b_str = if lead_b == 1 && lead_out > 1 {
                        0
                    } else {
                        k_inner * n_inner
                    };
                    (
                        m_inner as u32,
                        k_inner as u32,
                        n_inner as u32,
                        b_count as u32,
                        a_str as u32,
                        b_str as u32,
                        (m_inner * n_inner) as u32,
                    )
                } else if a_shape.len() == 2
                    && b_shape.len() == 1
                    && out_shape.len() == 2
                    && b_shape[0].unwrap_static()
                        == a_shape[1].unwrap_static() * out_shape[1].unwrap_static()
                {
                    // `b` is a FLATTENED `[K,N]` weight (shape `[K*N]`, row-major) —
                    // the conv2d-backward decomposition emits its GEMMs this way, and
                    // CPU/Metal/CUDA all accept it. The buffer layout is identical to a
                    // 2D `[K,N]`, so treat it exactly as the `[M,K]×[K,N]` case.
                    (
                        a_shape[0].unwrap_static() as u32,   // M
                        a_shape[1].unwrap_static() as u32,   // K
                        out_shape[1].unwrap_static() as u32, // N
                        1u32,
                        0u32,
                        0u32,
                        0u32,
                    )
                } else {
                    panic!(
                        "rlx-wgpu MatMul: unsupported shapes a={a_shape:?} b={b_shape:?} \
                            out={out_shape:?} (supported: 2D×2D, [..,M,K]×[K,N], [..,M,K]×[..,K,N], [M,K]×[K*N])"
                    );
                };
                let b_is_param = tensor_is_graph_param(&graph, &param_offsets, b_id);
                let b_bytes = arena.len_of(b_id) as u64;
                let mut compute_precision = no_coop_f16_vk_without_shadow(derive_matmul_compute(
                    &dev.device,
                    &graph,
                    &coop_f16_vk_mirror_acts,
                    a_id,
                    b_id,
                    m,
                    k,
                    n,
                ));
                if b_is_param
                    && b_bytes > arena_stage_cap()
                    && arena.param_fits_f16_mirror(b_id)
                    && !rlx_ir::env::flag("RLX_WGPU_NO_F16_MIRROR")
                    && f16_mirror_needed(&dev.device, &arena, &[node.id, a_id, b_id])
                    // A genuine BF16 weight is stored f32 in the arena and must
                    // stay bit-exact — reading it from the f16 shadow would drop
                    // bf16's exponent range. Keep it on the F32 path.
                    && !matches!(graph.node(b_id).shape.dtype(), rlx_ir::DType::BF16)
                {
                    compute_precision = MatmulCompute::F16;
                }
                // PACKED-BF16 weight path (plain tiled matmul only): a BF16
                // Param rhs stays PACKED (2 B/elem) in the bf16 side buffer and
                // is unpacked in-shader (matmul_bf16w) — reading HALF the B
                // bytes with no host bf16→f32 widen and no ne*4 arena upload,
                // bit-exact to a bf16-rounded f32 matmul. Only overrides the
                // plain F32 case (leaves any forced CoopF32 alone); the fused
                // bias/act matmul sites keep the widened-f32 path.
                if b_is_param
                    && compute_precision == MatmulCompute::F32
                    && matches!(graph.node(b_id).shape.dtype(), rlx_ir::DType::BF16)
                    && arena.bf16_packed_eligible(&dev.device, b_id)
                {
                    arena.register_bf16_packed(&dev.device, b_id);
                    compute_precision = MatmulCompute::Bf16Packed;
                }
                let b_in_arena = !matmul_b_from_f16(compute_precision, b_is_param)
                    && !matmul_b_from_packed_bf16(compute_precision, b_is_param);
                let (mut base, mut size, param_anchor) = arena_matmul_bind_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    node.id,
                    a_id,
                    b_id,
                    b_in_arena,
                );
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                // Only grow to cover B when B is actually bound through the arena.
                let expand_ids: &[NodeId] = if b_in_arena {
                    &[node.id, a_id, b_id]
                } else {
                    &[node.id, a_id]
                };
                arena_expand_bind_window(&arena, expand_ids, &mut base, &mut size, max_binding);
                let mut scratch = arena.scratch_off as u64;
                if param_anchor {
                    arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                }
                if b_is_param && b_bytes > arena_stage_cap() && b_in_arena {
                    // Large act-arena params stage into the bind window via
                    // `arena_off_in_bind_window` below. Weight-buffer params
                    // are tagged and skipped here. Do not assert in-window —
                    // VirtIO/DX12 ~2 GiB caps often leave lm_head outside the
                    // initial window; staging handles that.
                    let _b_off = arena.offset(b_id);
                    let _ = _b_off;
                }
                let a_off_f32 = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    a_id,
                    &mut base,
                    &mut size,
                );
                let b_off_f32 = if !b_in_arena {
                    // B is read from the f16 shadow buffer (separate binding);
                    // never bind/stage it through the arena window. Use the
                    // global arena word index — build_matmul_bind_group rebases
                    // it into the f16 weight window.
                    (arena.offset(b_id) / 4) as u32
                } else if b_is_param
                    && b_bytes > arena_stage_cap()
                    && arena_tensor_in_window(&arena, b_id, base, size)
                {
                    arena_local_off_f32(&arena, b_id, base)
                } else {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        b_id,
                        &mut base,
                        &mut size,
                    )
                };
                // Staging B can widen `base` after A was recorded.
                let a_off_f32 = if arena_tensor_in_window(&arena, a_id, base, size) {
                    arena_local_off_f32(&arena, a_id, base)
                } else {
                    a_off_f32
                };
                let b_off_f32 = if b_in_arena && arena_tensor_in_window(&arena, b_id, base, size) {
                    arena_local_off_f32(&arena, b_id, base)
                } else {
                    b_off_f32
                };
                maybe_push_coop_f16_vk_casts(
                    &graph,
                    a_id,
                    b_id,
                    &coop_f16_vk_mirror_acts,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut uniforms,
                    &mut bind_groups,
                    &mm_cast,
                    compute_precision,
                    m,
                    k,
                    batch,
                    n,
                );
                schedule.push(Step::Matmul {
                    m,
                    k,
                    n,
                    batch,
                    a_batch_stride: a_bs,
                    b_batch_stride: b_bs,
                    c_batch_stride: c_bs,
                    a_off_f32,
                    b_off_f32,
                    c_off_f32: arena_local_off_f32(&arena, node.id, base),
                    has_bias: 0,
                    bias_off_f32: 0,
                    act_id: 0xFFFF,
                    b_is_param,
                    compute_precision,
                });
                let b_off_global = (arena.offset(b_id) / 4) as u32;
                let b_off_bind = if b_is_param && compute_precision == MatmulCompute::Bf16Packed {
                    // bf16 elements into the packed side buffer, whose bytes
                    // mirror the arena's (see `Arena::bf16_weight_buffer`).
                    (arena.offset(b_id) / 2) as u32
                } else if b_is_param
                    && matches!(
                        compute_precision,
                        MatmulCompute::Coop16 | MatmulCompute::CoopF16Vk | MatmulCompute::F16
                    )
                {
                    b_off_global
                } else {
                    b_off_f32
                };
                register_coop_f16_vk_b_param(
                    &mut coop_f16_b_param,
                    &param_offsets,
                    b_id,
                    b_off_bind,
                    compute_precision,
                );
                let u = emit_uniform(std::mem::size_of::<MatmulParams>());
                let a_f16 = (
                    arena.offset(a_id) as u64 / 4,
                    (batch.max(1) as u64 - 1) * a_bs as u64 + m as u64 * k as u64,
                );
                let mut a_off_f16 = 0u32;
                let (bg, b_off_adj) = build_matmul_bind_group(
                    &dev.device,
                    mm_k,
                    mm_w,
                    &mm_f16w,
                    mm_bf16w,
                    &mm_f16c,
                    &mm_coop,
                    &mm_coop_f32,
                    &arena,
                    base,
                    size,
                    &u,
                    b_is_param,
                    compute_precision,
                    k,
                    n,
                    batch,
                    b_off_bind,
                    b_bs,
                    a_f16,
                    &mut a_off_f16,
                );
                if let Some(Step::Matmul { b_off_f32, .. }) = schedule.last_mut() {
                    *b_off_f32 = b_off_adj;
                }
                uniforms.push(u);
                bind_groups.push(bg);
                if compute_precision == MatmulCompute::CoopF16Vk {
                    coop_f16_vk_a_off.insert(schedule.len() - 1, a_off_f16);
                    coop_f16_vk_wide_bind_groups.insert(
                        schedule.len() - 1,
                        bind_arena_window(
                            &dev.device,
                            mm_w_active_compile,
                            &arena,
                            base,
                            size,
                            &uniforms[uniforms.len() - 1],
                        ),
                    );
                }
            }
            Op::Binary(bop) => {
                // Skip emit when this Add is consumed by a downstream
                // FRLTee — the tee step writes the sum to this node's
                // arena slot directly. Subsequent consumers read the
                // same slot and find correct data.
                if skip_adds.contains(&node.id) {
                    continue;
                }
                // Complex binary: C64 add/sub/mul/div reads BOTH `[re, im]`
                // lanes per element, so it cannot ride the fused scalar-per-
                // thread path — lower to a standalone `binary_c64` dispatch
                // (excluded from region fusion). C128 arithmetic is out of
                // scope (CPU has none either) → reject. Broadcast is carried
                // by per-operand element counts (`k % n_x`), matching CPU.
                let out_dt = node.shape.dtype();
                if out_dt.is_complex() {
                    if out_dt == rlx_ir::DType::C128 {
                        panic!(
                            "rlx-wgpu Binary on C128: complex-f64 arithmetic is \
                             unsupported (rlx-cpu has none either) — only C64 \
                             add/sub/mul/div are wired"
                        );
                    }
                    let op_code = binary_op_id(*bop);
                    if op_code > 3 {
                        panic!(
                            "rlx-wgpu C64 Binary: {bop:?} is undefined for complex \
                             (only Add/Sub/Mul/Div); matches rlx-cpu rejection"
                        );
                    }
                    let a_id = node.inputs[0];
                    let b_id = node.inputs[1];
                    let win_ids = [node.id, a_id, b_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let a_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        a_id,
                        &mut base,
                        &mut size,
                    );
                    let b_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        b_id,
                        &mut base,
                        &mut size,
                    );
                    let c_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.id,
                        &mut base,
                        &mut size,
                    );
                    let a_off = if arena_tensor_in_window(&arena, a_id, base, size) {
                        arena_local_off_f32(&arena, a_id, base)
                    } else {
                        a_off
                    };
                    let b_off = if arena_tensor_in_window(&arena, b_id, base, size) {
                        arena_local_off_f32(&arena, b_id, base)
                    } else {
                        b_off
                    };
                    let c_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                        arena_local_off_f32(&arena, node.id, base)
                    } else {
                        c_off
                    };
                    let n_a = graph.node(a_id).shape.num_elements().unwrap_or(0) as u32;
                    let n_b = graph.node(b_id).shape.num_elements().unwrap_or(0) as u32;
                    let p = BinaryC64Params {
                        n: elems,
                        a_off,
                        b_off,
                        c_off,
                        op: op_code,
                        n_a: n_a.max(1),
                        n_b: n_b.max(1),
                        _p0: 0,
                    };
                    schedule.push(Step::BinaryC64 { params: p });
                    // If the output was staged into scratch, copy it back.
                    let out_src = arena.offset(node.id) as u64;
                    if !arena_tensor_in_window(&arena, node.id, base, size) {
                        let staged_dst = base + (c_off as u64) * 4;
                        schedule.push(Step::BufferCopy {
                            src_byte_off: staged_dst,
                            dst_byte_off: out_src,
                            bytes: arena.len_of(node.id) as u32,
                        });
                    }
                    let u = emit_uniform(std::mem::size_of::<BinaryC64Params>());
                    let bg = bind_arena_window(
                        &dev.device,
                        binary_c64_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                // Binary now broadcasts in-kernel; anything `simple_broadcast`
                // cannot describe still arrives with an Expand prologue, so the
                // only shapes left to reject are the ones neither path handles.
                for &id in &node.inputs {
                    let src = &graph.node(id).shape;
                    assert!(
                        src.num_elements() == node.shape.num_elements()
                            || rlx_unfuse::simple_broadcast(&node.shape, src).is_some(),
                        "rlx-wgpu Binary: operand {:?} broadcasts to {:?} in a way \
                         `(i/rep)%len` cannot express and no Expand prologue was \
                         inserted",
                        src.dims(),
                        node.shape.dims(),
                    );
                }
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let win_ids = [node.id, a_id, b_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let a_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    a_id,
                    &mut base,
                    &mut size,
                );
                let b_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    b_id,
                    &mut base,
                    &mut size,
                );
                let c_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                // Staging B/C can widen `base` after A was recorded.
                let a_off = if arena_tensor_in_window(&arena, a_id, base, size) {
                    arena_local_off_f32(&arena, a_id, base)
                } else {
                    a_off
                };
                let b_off = if arena_tensor_in_window(&arena, b_id, base, size) {
                    arena_local_off_f32(&arena, b_id, base)
                } else {
                    b_off
                };
                let c_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    c_off
                };
                // A broadcast operand is read through `(i / rep) % len`
                // instead of being materialised. `rlx_unfuse` only leaves the
                // mismatch in place when `simple_broadcast` can describe it,
                // so anything it could not is already an Expand and lands here
                // dense.
                let bcast = |id: rlx_ir::NodeId| -> (u32, u32) {
                    let src = &graph.node(id).shape;
                    if src.num_elements() == node.shape.num_elements() {
                        return (1, 0); // dense
                    }
                    rlx_unfuse::simple_broadcast(&node.shape, src).unwrap_or((1, 0))
                };
                let (a_rep, a_len) = bcast(a_id);
                let (b_rep, b_len) = bcast(b_id);
                let p = BinaryParams {
                    n: elems,
                    a_off,
                    b_off,
                    c_off,
                    op: binary_op_id(*bop),
                    a_rep,
                    a_len,
                    b_rep,
                    b_len,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Binary { params: p });
                // If the output was staged into scratch, copy it back.
                let out_src = arena.offset(node.id) as u64;
                if !arena_tensor_in_window(&arena, node.id, base, size) {
                    // c_off is scratch-relative; recover absolute scratch byte off.
                    let staged_dst = base + (c_off as u64) * 4;
                    schedule.push(Step::BufferCopy {
                        src_byte_off: staged_dst,
                        dst_byte_off: out_src,
                        bytes: arena.len_of(node.id) as u32,
                    });
                }
                let u = emit_uniform(std::mem::size_of::<BinaryParams>());
                let bg = bind_arena_window(&dev.device, bk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Compare(cop) => {
                require_equal_shapes(&graph, &node.inputs, "Compare");
                let (mut base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let a_src = arena.offset(a_id) as u64;
                let b_src = arena.offset(b_id) as u64;
                let a_len = arena.len_of(a_id) as u64;
                let b_len = arena.len_of(b_id) as u64;
                let a_in = a_src >= base && a_src + a_len <= base + size;
                let b_in = b_src >= base && b_src + b_len <= base + size;
                let a_dst = elementwise_stage_slot(&arena, base);
                let a_aligned = a_len.div_ceil(256) * 256;
                let b_dst = a_dst + a_aligned;
                if (!a_in || !b_in)
                    && !arena.is_sharded()
                    && (a_dst < base || b_dst + b_len > base + size)
                {
                    base = (arena.size as u64).saturating_sub(size);
                    base = (base / 256) * 256;
                }
                if (!a_in || !b_in) && arena.is_sharded() {
                    assert!(
                        b_dst + b_len <= arena.shard_stage_end(base as usize) as u64,
                        "rlx-wgpu: Compare staging overruns the stripe's stage reserve"
                    );
                }
                let a_off = if a_in {
                    arena_local_off_f32(&arena, a_id, base)
                } else {
                    if a_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Compare staging operand A too large ({a_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: a_src,
                        dst_byte_off: a_dst,
                        bytes: a_len as u32,
                    });
                    ((a_dst.saturating_sub(base)) / 4) as u32
                };
                let b_off = if b_in {
                    arena_local_off_f32(&arena, b_id, base)
                } else {
                    if b_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Compare staging operand B too large ({b_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: b_src,
                        dst_byte_off: b_dst,
                        bytes: b_len as u32,
                    });
                    ((b_dst.saturating_sub(base)) / 4) as u32
                };
                let p = BinaryParams {
                    n: elems,
                    a_off,
                    b_off,
                    c_off: arena_local_off_f32(&arena, node.id, base),
                    op: compare_op_id(*cop),
                    // Compare keeps the Expand prologue — the opt-out in
                    // `needs_broadcast_prologue` is scoped to `Op::Binary`.
                    a_rep: 1,
                    a_len: 0,
                    b_rep: 1,
                    b_len: 0,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Compare { params: p });
                let u = emit_uniform(std::mem::size_of::<BinaryParams>());
                let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Activation(act) => {
                if coop_f16_vk_mirror_acts.contains(&node.id) {
                    let src_name = tensor_host_name(&input_offsets, &param_offsets, node.inputs[0]);
                    coop_f16_host_activations.push((node.id, *act, src_name));
                    continue;
                }
                let in_id = node.inputs[0];
                let win_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let p = UnaryParams {
                    n: elems,
                    in_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    op: activation_op_id(*act),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::Unary {
                    params: p,
                    f16_mirror: false,
                });
                let u = emit_uniform(std::mem::size_of::<UnaryParams>());
                let bg = bind_arena_window(&dev.device, uk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            // `PRELU`: one pass, the unary kernel with the slope in `_p0`
            // (`PRELU_TENSOR_OP`: the slope a tensor, its offset in `_p0`)
            Op::Custom { name, attrs, .. } if name == crate::unfuse::PRELU => {
                let word = |k: usize| {
                    u32::from_le_bytes(attrs[4 * k..4 * k + 4].try_into().expect("PRELU attrs"))
                };
                let slope = node.inputs.get(1).copied();
                let in_id = node.inputs[0];
                let win_ids: Vec<NodeId> = [node.id, in_id].into_iter().chain(slope).collect();
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                // the slope first: staging it may move the window
                let slope_off = slope.map(|sl| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        sl,
                        &mut base,
                        &mut size,
                    )
                });
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let p = match slope_off {
                    None => UnaryParams {
                        n: elems,
                        in_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        op: crate::unfuse::PRELU_OP,
                        _p0: word(0),
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    },
                    Some(slope_off) => UnaryParams {
                        n: elems,
                        in_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        op: crate::unfuse::PRELU_TENSOR_OP,
                        _p0: slope_off,
                        _p1: word(0),
                        _p2: word(1),
                        _p3: 0,
                    },
                };
                schedule.push(Step::Unary {
                    params: p,
                    f16_mirror: false,
                });
                let u = emit_uniform(std::mem::size_of::<UnaryParams>());
                let bg = bind_arena_window(&dev.device, uk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Where => {
                let (mut base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                let cond_id = node.inputs[0];
                let x_id = node.inputs[1];
                let y_id = node.inputs[2];
                let cond_src = arena.offset(cond_id) as u64;
                let x_src = arena.offset(x_id) as u64;
                let y_src = arena.offset(y_id) as u64;
                let cond_len = arena.len_of(cond_id) as u64;
                let x_len = arena.len_of(x_id) as u64;
                let y_len = arena.len_of(y_id) as u64;
                let cond_in = cond_src >= base && cond_src + cond_len <= base + size;
                let x_in = x_src >= base && x_src + x_len <= base + size;
                let y_in = y_src >= base && y_src + y_len <= base + size;
                let cond_dst = elementwise_stage_slot(&arena, base);
                let cond_aligned = cond_len.div_ceil(256) * 256;
                let x_dst = cond_dst + cond_aligned;
                let x_aligned = x_len.div_ceil(256) * 256;
                let y_dst = x_dst + x_aligned;
                if (!cond_in || !x_in || !y_in)
                    && !arena.is_sharded()
                    && (cond_dst < base || y_dst + y_len > base + size)
                {
                    base = (arena.size as u64).saturating_sub(size);
                    base = (base / 256) * 256;
                }
                if (!cond_in || !x_in || !y_in) && arena.is_sharded() {
                    assert!(
                        y_dst + y_len <= arena.shard_stage_end(base as usize) as u64,
                        "rlx-wgpu: Where staging overruns the stripe's stage reserve"
                    );
                }
                let cond_off = if cond_in {
                    arena_local_off_f32(&arena, cond_id, base)
                } else {
                    if cond_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Where staging cond too large ({cond_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: cond_src,
                        dst_byte_off: cond_dst,
                        bytes: cond_len as u32,
                    });
                    ((cond_dst.saturating_sub(base)) / 4) as u32
                };
                let x_off = if x_in {
                    arena_local_off_f32(&arena, x_id, base)
                } else {
                    if x_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Where staging x too large ({x_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: x_src,
                        dst_byte_off: x_dst,
                        bytes: x_len as u32,
                    });
                    ((x_dst.saturating_sub(base)) / 4) as u32
                };
                let y_off = if y_in {
                    arena_local_off_f32(&arena, y_id, base)
                } else {
                    if y_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Where staging y too large ({y_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: y_src,
                        dst_byte_off: y_dst,
                        bytes: y_len as u32,
                    });
                    ((y_dst.saturating_sub(base)) / 4) as u32
                };
                let p = WhereParams {
                    n: elems,
                    cond_off,
                    x_off,
                    y_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Where { params: p });
                let u = emit_uniform(std::mem::size_of::<WhereParams>());
                let bg = bind_arena_window(&dev.device, wk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Fma => {
                let (mut base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let c_id = node.inputs[2];
                let a_src = arena.offset(a_id) as u64;
                let b_src = arena.offset(b_id) as u64;
                let c_src = arena.offset(c_id) as u64;
                let a_len = arena.len_of(a_id) as u64;
                let b_len = arena.len_of(b_id) as u64;
                let c_len = arena.len_of(c_id) as u64;
                let a_in = a_src >= base && a_src + a_len <= base + size;
                let b_in = b_src >= base && b_src + b_len <= base + size;
                let c_in = c_src >= base && c_src + c_len <= base + size;
                let a_dst = elementwise_stage_slot(&arena, base);
                let a_aligned = a_len.div_ceil(256) * 256;
                let b_dst = a_dst + a_aligned;
                let b_aligned = b_len.div_ceil(256) * 256;
                let c_dst = b_dst + b_aligned;
                if (!a_in || !b_in || !c_in)
                    && !arena.is_sharded()
                    && (a_dst < base || c_dst + c_len > base + size)
                {
                    base = (arena.size as u64).saturating_sub(size);
                    base = (base / 256) * 256;
                }
                if (!a_in || !b_in || !c_in) && arena.is_sharded() {
                    assert!(
                        c_dst + c_len <= arena.shard_stage_end(base as usize) as u64,
                        "rlx-wgpu: Fma staging overruns the stripe's stage reserve"
                    );
                }
                let a_off = if a_in {
                    arena_local_off_f32(&arena, a_id, base)
                } else {
                    if a_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Fma staging a too large ({a_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: a_src,
                        dst_byte_off: a_dst,
                        bytes: a_len as u32,
                    });
                    ((a_dst.saturating_sub(base)) / 4) as u32
                };
                let b_off = if b_in {
                    arena_local_off_f32(&arena, b_id, base)
                } else {
                    if b_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Fma staging b too large ({b_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: b_src,
                        dst_byte_off: b_dst,
                        bytes: b_len as u32,
                    });
                    ((b_dst.saturating_sub(base)) / 4) as u32
                };
                let c_off = if c_in {
                    arena_local_off_f32(&arena, c_id, base)
                } else {
                    if c_len > 64 * 1024 * 1024 {
                        panic!("rlx-wgpu: Fma staging c too large ({c_len} bytes)");
                    }
                    schedule.push(Step::BufferCopy {
                        src_byte_off: c_src,
                        dst_byte_off: c_dst,
                        bytes: c_len as u32,
                    });
                    ((c_dst.saturating_sub(base)) / 4) as u32
                };
                let p = FmaParams {
                    n: elems,
                    a_off,
                    b_off,
                    c_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Fma { params: p });
                let u = emit_uniform(std::mem::size_of::<FmaParams>());
                let bg = bind_arena_window(&dev.device, fk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::ReluBackward => {
                let x_id = node.inputs[0];
                let dy_id = node.inputs[1];
                let win_ids = [node.id, x_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let p = ActivationBackwardParams {
                    n: elems,
                    x_off,
                    dy_off,
                    dx_off: arena_local_off_f32(&arena, node.id, base),
                    op: 0, // relu
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::ReluBackward { params: p });
                let u = emit_uniform(std::mem::size_of::<ActivationBackwardParams>());
                let bg = bind_arena_window(&dev.device, abk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::ActivationBackward { kind } => {
                let x_id = node.inputs[0];
                let dy_id = node.inputs[1];
                let win_ids = [node.id, x_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let p = ActivationBackwardParams {
                    n: elems,
                    x_off,
                    dy_off,
                    dx_off: arena_local_off_f32(&arena, node.id, base),
                    op: activation_op_id(*kind),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::ActivationBackward { params: p });
                let u = emit_uniform(std::mem::size_of::<ActivationBackwardParams>());
                let bg = bind_arena_window(&dev.device, abk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::BatchElementwiseRegion {
                chain,
                num_batch_inputs,
                scalar_input_mask,
                input_modulus,
                prologue,
                prologue_input,
            } => {
                let n = *num_batch_inputs as usize;
                if n == 0 || chain.len() > 32 {
                    panic!(
                        "rlx-wgpu BatchElementwiseRegion: num_batch_inputs={n} steps={}",
                        chain.len()
                    );
                }
                let slice_shape = rlx_ir::batch_region_slice_shape(&node.shape);
                let slice_elems = rlx_ir::batch_region_slice_elems(&node.shape, n)
                    .expect("batch region static shape");
                let mut win_ids: Vec<NodeId> = vec![node.id];
                win_ids.extend(node.inputs.iter().copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut chain_enc = rlx_ir::encode_chain_steps(chain);
                patch_region_cast_subs(chain, &mut chain_enc);
                let tail = rlx_ir::encode_prologue_tail(*prologue, &slice_shape, *prologue_input);
                let base_dst = arena_local_off_f32(&arena, node.id, base);
                let use_single = rlx_ir::fk_batch_use_single_launch(n, *prologue);
                if use_single {
                    let mut batch_input_offs = [0u32; 64];
                    for i in 0..n {
                        batch_input_offs[i] = arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            node.inputs[i],
                            &mut base,
                            &mut size,
                        );
                    }
                    let p = BatchElementwiseRegionParams {
                        slice_len: slice_elems,
                        num_batch: n as u32,
                        num_steps: chain.len() as u32,
                        base_dst_off: base_dst,
                        slice_elems,
                        batch_input_offs,
                        chain: chain_enc,
                        scalar_input_mask: *scalar_input_mask,
                        input_modulus: *input_modulus,
                    };
                    schedule.push(Step::BatchElementwiseRegion { params: p });
                    let ek = batch_elementwise_region_kernel(&dev.device);
                    let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("rlx-wgpu batch region params"),
                        size: std::mem::size_of::<BatchElementwiseRegionParams>() as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bg = bind_arena_window(&dev.device, ek, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    let spatial = tail[0] == rlx_ir::REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW;
                    let ek = if spatial {
                        elementwise_region_spatial_kernel(&dev.device)
                    } else {
                        elementwise_region_kernel(&dev.device)
                    };
                    for i in 0..n {
                        let mut input_offs = [0u32; 16];
                        input_offs[0] = arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            node.inputs[i],
                            &mut base,
                            &mut size,
                        );
                        let p = ElementwiseRegionParams {
                            len: slice_elems,
                            num_inputs: 1,
                            num_steps: chain.len() as u32,
                            dst_off: rlx_ir::batch_region_slice_dst_off_f32(
                                base_dst,
                                slice_elems,
                                i,
                            ),
                            input_offs,
                            chain: chain_enc,
                            scalar_input_mask: *scalar_input_mask,
                            prologue: tail[0],
                            out_n: tail[1],
                            out_c: tail[2],
                            out_h: tail[3],
                            out_w: tail[4],
                            prologue_input: tail[5],
                            input_modulus: *input_modulus,
                        };
                        schedule.push(Step::ElementwiseRegion { params: p });
                        let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some("rlx-wgpu batch region params"),
                            size: std::mem::size_of::<ElementwiseRegionParams>() as u64,
                            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        });
                        let bg = bind_arena_window(&dev.device, ek, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                }
            }
            Op::ElementwiseRegion {
                chain,
                num_inputs,
                scalar_input_mask,
                input_modulus,
                prologue,
                prologue_input,
            } => {
                // PLAN L2 native lowering. Encode the chain into a
                // fixed-size u32 buffer; one uniform per region.
                let n = *num_inputs as usize;
                if n > 16 || chain.len() > 32 {
                    panic!(
                        "rlx-wgpu ElementwiseRegion: chain too large \
                            (inputs={n}, steps={}). Caps: 16 / 32. \
                            Use UnfuseElementwiseRegions to fall back.",
                        chain.len()
                    );
                }
                let mut win_ids: Vec<NodeId> = vec![node.id];
                win_ids.extend(node.inputs.iter().copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut input_offs = [0u32; 16];
                for (i, &id) in node.inputs.iter().enumerate() {
                    input_offs[i] = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        &mut base,
                        &mut size,
                    );
                }
                let mut chain_enc = rlx_ir::encode_chain_steps(chain);
                patch_region_cast_subs(chain, &mut chain_enc);
                let tail = rlx_ir::encode_prologue_tail(*prologue, &node.shape, *prologue_input);
                let p = ElementwiseRegionParams {
                    len: elems,
                    num_inputs: *num_inputs,
                    num_steps: chain.len() as u32,
                    dst_off: arena_local_off_f32(&arena, node.id, base),
                    input_offs,
                    chain: chain_enc,
                    scalar_input_mask: *scalar_input_mask,
                    prologue: tail[0],
                    out_n: tail[1],
                    out_c: tail[2],
                    out_h: tail[3],
                    out_w: tail[4],
                    prologue_input: tail[5],
                    input_modulus: *input_modulus,
                };
                schedule.push(Step::ElementwiseRegion { params: p });
                let ek = if p.prologue == rlx_ir::REGION_PROLOGUE_RESIZE_NEAREST_2X_NCHW {
                    elementwise_region_spatial_kernel(&dev.device)
                } else {
                    elementwise_region_kernel(&dev.device)
                };
                // STORAGE (not UNIFORM) — the WGSL params struct
                // contains `array<u32, N>` arrays whose 4-byte
                // stride violates uniform's 16-byte stride rule.
                let u = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rlx-wgpu region params"),
                    size: std::mem::size_of::<ElementwiseRegionParams>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bg = bind_arena_window(&dev.device, ek, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Reduce {
                op: rop,
                axes,
                keep_dim: _,
            } => {
                // Single-axis reduce OR contiguous multi-axis reduce.
                // The kernel walks the input as `[outer, reduce_dim,
                // inner]` — for contiguous axes [k..k+m], we set
                // `reduce_dim = product(dims[k..k+m])`.
                // Non-contiguous reductions are not yet wired (no
                // model has hit them); transposing into contiguous
                // form first is the future fix.
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let mut sorted = axes.clone();
                sorted.sort_unstable();
                let contiguous = sorted.windows(2).all(|w| w[1] == w[0] + 1);
                if !contiguous {
                    // Non-contiguous axes: packed HostOp (CPU thunk).
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let ax_first = sorted[0];
                let ax_last = *sorted.last().unwrap();
                let dims_u32: Vec<u32> =
                    in_shape.iter().map(|d| d.unwrap_static() as u32).collect();
                let outer: u32 = dims_u32[..ax_first].iter().product();
                let reduce_dim: u32 = dims_u32[ax_first..=ax_last].iter().product();
                let inner: u32 = dims_u32[ax_last + 1..].iter().product();
                let red_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let red_fits = arena_span_bytes(&arena, &red_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &red_ids,
                );
                if !red_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let p = ReduceParams {
                    outer,
                    reduce_dim,
                    inner,
                    in_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    op: reduce_op_id(*rop),
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::Reduce { params: p });
                let rk = reduce_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ReduceParams>());
                let bg = bind_arena_window(&dev.device, rk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Softmax { axis } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let last = (in_shape.len() - 1) as i32;
                if *axis != -1 && *axis != last {
                    // Non-last-axis Softmax: packed HostOp (CPU thunk).
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let sm_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sm_fits = arena_span_bytes(&arena, &sm_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sm_ids,
                );
                if !sm_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                // Staging either side can widen `base`; recompute locals.
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    out_off
                };
                let p = SoftmaxParams {
                    outer,
                    inner,
                    in_off,
                    out_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::Softmax { params: p });
                let sk = softmax_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SoftmaxParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::SoftmaxCrossEntropy => {
                // Dense / soft-label cross-entropy: logits [N,C], targets
                // [N,C] → loss [N]. One thread per row (outer=N, inner=C).
                // Window must cover both inputs + the [N] output slot;
                // mirrors the LayerNorm multi-input arena-window dance.
                let logits_id = node.inputs[0];
                let targets_id = node.inputs[1];
                let logits_shape = graph.node(logits_id).shape.dims();
                let inner = logits_shape[logits_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = logits_shape
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product();
                let outer = total / inner.max(1);

                let sce_win = vec![node.id, logits_id, targets_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sce_fits = arena_span_bytes(&arena, &sce_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sce_win,
                );
                if !sce_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let logits_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    logits_id,
                    &mut base,
                    &mut size,
                );
                let targets_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    targets_id,
                    &mut base,
                    &mut size,
                );
                let p = SceParams {
                    outer,
                    inner,
                    logits_off,
                    targets_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::SoftmaxCrossEntropy { params: p });
                let sk = softmax_cross_entropy_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SceParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::SoftmaxCrossEntropyWithLogits => {
                // Integer-label CE: logits [N,C], labels [N] → loss [N].
                let logits_id = node.inputs[0];
                let labels_id = node.inputs[1];
                let logits_shape = graph.node(logits_id).shape.dims();
                let inner = logits_shape[logits_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = logits_shape
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product();
                let outer = total / inner.max(1);

                let sce_win = vec![node.id, logits_id, labels_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sce_fits = arena_span_bytes(&arena, &sce_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sce_win,
                );
                if !sce_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let logits_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    logits_id,
                    &mut base,
                    &mut size,
                );
                let labels_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    labels_id,
                    &mut base,
                    &mut size,
                );
                let p = SceParams {
                    outer,
                    inner,
                    logits_off,
                    targets_off: labels_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::SoftmaxCrossEntropyWithLogits { params: p });
                let sk = softmax_cross_entropy_with_logits_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SceParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::SoftmaxCrossEntropyBackward => {
                // Integer-label CE bwd: [logits, labels, d_loss] → dlogits.
                let logits_id = node.inputs[0];
                let labels_id = node.inputs[1];
                let d_loss_id = node.inputs[2];
                let logits_shape = graph.node(logits_id).shape.dims();
                let inner = logits_shape[logits_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = logits_shape
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product();
                let outer = total / inner.max(1);

                let sce_win = vec![node.id, logits_id, labels_id, d_loss_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sce_fits = arena_span_bytes(&arena, &sce_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sce_win,
                );
                if !sce_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let logits_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    logits_id,
                    &mut base,
                    &mut size,
                );
                let labels_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    labels_id,
                    &mut base,
                    &mut size,
                );
                let d_loss_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    d_loss_id,
                    &mut base,
                    &mut size,
                );
                let p = SceBwdParams {
                    outer,
                    inner,
                    logits_off,
                    labels_off,
                    d_loss_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::SoftmaxCrossEntropyBackward { params: p });
                let sk = softmax_cross_entropy_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SceBwdParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::LayerNorm { axis: _, eps } | Op::RmsNorm { axis: _, eps } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let is_layer_norm = matches!(&node.op, Op::LayerNorm { .. });

                // FRLTee fast path: if this LN is the head of a
                // (multi-consumer Add → LN) pattern, emit one
                // `Step::FusedResidualLnTee` that writes the sum to
                // the eliminated Add's arena slot AND the LN result
                // to this LN's slot. The Add itself is skipped
                // upstream (`skip_adds`).
                if let Some(&(h_id, delta_id, gamma_id, beta_id, sum_id)) = ln_to_tee.get(&node.id)
                {
                    let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                    let gamma_bytes = arena.len_of(gamma_id) as u64;
                    let frlt_win: Vec<NodeId> = if gamma_is_param && gamma_bytes > arena_stage_cap()
                    {
                        vec![gamma_id, node.id, h_id, delta_id, beta_id, sum_id]
                    } else {
                        vec![node.id, h_id, delta_id, gamma_id, beta_id, sum_id]
                    };
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &frlt_win,
                    );
                    if !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        h_id,
                        &mut base,
                        &mut size,
                    );
                    let residual_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        delta_id,
                        &mut base,
                        &mut size,
                    );
                    let sum_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        sum_id,
                        &mut base,
                        &mut size,
                    );
                    let gamma_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        gamma_id,
                        &mut base,
                        &mut size,
                    );
                    let beta_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        beta_id,
                        &mut base,
                        &mut size,
                    );
                    // Same stale-offset trap as FusedResidualLN: staging
                    // gamma/beta can widen `base`, leaving earlier locals
                    // pointing at the wrong stripe (zeros / wrong tensors).
                    let in_off = if arena_tensor_in_window(&arena, h_id, base, size) {
                        arena_local_off_f32(&arena, h_id, base)
                    } else {
                        in_off
                    };
                    let residual_off = if arena_tensor_in_window(&arena, delta_id, base, size) {
                        arena_local_off_f32(&arena, delta_id, base)
                    } else {
                        residual_off
                    };
                    let sum_off = if arena_tensor_in_window(&arena, sum_id, base, size) {
                        arena_local_off_f32(&arena, sum_id, base)
                    } else {
                        sum_off
                    };
                    let gamma_off = if arena_tensor_in_window(&arena, gamma_id, base, size) {
                        arena_local_off_f32(&arena, gamma_id, base)
                    } else {
                        gamma_off
                    };
                    let beta_off = if arena_tensor_in_window(&arena, beta_id, base, size) {
                        arena_local_off_f32(&arena, beta_id, base)
                    } else {
                        beta_off
                    };
                    let p = FusedResidualLnTeeParams {
                        outer,
                        inner,
                        in_off,
                        residual_off,
                        bias_off: 0, // FRLTee currently no-bias only
                        gamma_off,
                        beta_off,
                        sum_off,
                        ln_out_off: arena_local_off_f32(&arena, node.id, base),
                        eps_bits: eps.to_bits(),
                        has_bias: 0,
                        // The detector accepts both norms; the kernel picks the
                        // scaling. RmsNorm is the Llama-class case and was the
                        // whole point of widening this path.
                        is_rms: u32::from(!is_layer_norm),
                    };
                    schedule.push(Step::FusedResidualLnTee { params: p });
                    let frtk = fused_residual_ln_tee_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<FusedResidualLnTeeParams>());
                    let bg = bind_arena_window(&dev.device, frtk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }

                let gamma_id = node.inputs[1];
                // beta is the third input for BOTH LayerNorm and RmsNorm — the
                // RmsNorm kernel branch now adds it, matching the CPU oracle.
                let beta_id = if node.inputs.len() >= 3 {
                    node.inputs[2]
                } else {
                    // No beta input (shouldn't happen for RmsNorm/LayerNorm);
                    // gamma's offset is a benign placeholder.
                    gamma_id
                };
                let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                let gamma_bytes = arena.len_of(gamma_id) as u64;
                let ln_win: Vec<NodeId> = if gamma_is_param && gamma_bytes > arena_stage_cap() {
                    vec![gamma_id, node.id, in_id]
                } else {
                    let mut v = vec![node.id, in_id];
                    if gamma_is_param {
                        v.push(gamma_id);
                    }
                    if is_layer_norm {
                        v.push(beta_id);
                    }
                    v
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let ln_fits = arena_span_bytes(&arena, &ln_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &ln_win,
                );
                if !ln_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gamma_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    beta_id,
                    &mut base,
                    &mut size,
                );
                // Same stale-offset trap as FusedResidualLN/FusedResidualLnTee:
                // staging gamma/beta after `in_off` was resolved can widen or
                // relocate `base`, leaving `in_off` pointing at the wrong
                // stripe (reads zeros/garbage — this is the plain, non-tee
                // LayerNorm/RmsNorm path used by every DiT block).
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let gamma_off = if arena_tensor_in_window(&arena, gamma_id, base, size) {
                    arena_local_off_f32(&arena, gamma_id, base)
                } else {
                    gamma_off
                };
                let beta_off = if arena_tensor_in_window(&arena, beta_id, base, size) {
                    arena_local_off_f32(&arena, beta_id, base)
                } else {
                    beta_off
                };
                let p = LayerNormParams {
                    outer,
                    inner,
                    in_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    gamma_off,
                    beta_off,
                    eps_bits: eps.to_bits(),
                    op: if is_layer_norm { 0 } else { 1 },
                };
                schedule.push(Step::LayerNorm { params: p });
                let lk = layernorm_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<LayerNormParams>());
                let bg = bind_arena_window(&dev.device, lk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::FusedSwiGLU { gate_first, .. } => {
                // Native SwiGLU: one kernel over the [.., 2*n_half] input instead
                // of the Narrow+Silu+Mul decompose (3 arena intermediates/FFN).
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let n2 = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let n_half = n2 / 2;
                let out_total: u32 = node
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product();
                let outer = out_total / n_half.max(1);
                // Bind a window covering both the input and output (both
                // activations); resolve each offset relative to that window.
                let sg_win = vec![node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let sg_fits = arena_span_bytes(&arena, &sg_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &sg_win,
                );
                if !sg_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                // Re-resolve if staging relocated `base` (stale-offset trap).
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    out_off
                };
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let p = FusedSwiGLUParams {
                    n_half,
                    outer,
                    gate_first: *gate_first as u32,
                    in_off,
                    out_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::FusedSwiGLU { params: p });
                let k = fused_swiglu_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedSwiGLUParams>());
                let bg = bind_arena_window(&dev.device, k, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // `StopGradient` is the identity in the forward pass (the AD pass
            // handles the gradient cut upstream, as in rlx-metal's lowering).
            // `supported_ops` already advertised it, so a graph containing one
            // was accepted and then panicked here.
            Op::Reshape { .. } | Op::StopGradient => {
                // Normally a view-alias (planner / from_plan_split). If the
                // output lands on a distinct slot, copy like Cast — otherwise
                // the slot stays zero and Expand/Add of Param biases die.
                let in_id = node.inputs[0];
                let src = arena.offset(in_id);
                let dst = arena.offset(node.id);
                if src != dst {
                    let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                    schedule.push(Step::BufferCopy {
                        src_byte_off: src as u64,
                        dst_byte_off: dst as u64,
                        bytes: bytes as u32,
                    });
                }
            }

            Op::Cast { to } => {
                // The wgpu arena is f32-uniform (every value stored as f32), so
                // a Cast is a per-element re-encode of the already-f32 value.
                // Three regimes, matching rlx-cpu:
                //   * identity (mode 0): int→float / float→float / same-kind /
                //     Bool→num — the stored f32 already holds the right value, so
                //     the proven `BufferCopy` value-move suffices.
                //   * float→int (mode 1): must truncate toward zero and SATURATE
                //     to the destination int range (Rust `x as iN` semantics);
                //     a plain copy WRONGLY kept 3.7 as 3.7. Needs a compute pass.
                //   * →Bool (mode 2): store `value != 0` (1.0/0.0); a plain copy
                //     WRONGLY kept the source magnitude.
                let in_id = node.inputs[0];
                let src_dt = graph.node(in_id).shape.dtype();
                let dst_dt = *to;
                // F64 has no f32-arena storage AND this backend performs no
                // upstream f64→f32 demotion (unlike rlx-vulkan/rlx-oneapi) —
                // reject rather than silently corrupt. (df64 C128 IS carried,
                // 4 f32 lanes, so complex casts fall through to the pass below.)
                if matches!(src_dt, rlx_ir::DType::F64) || matches!(dst_dt, rlx_ir::DType::F64) {
                    panic!(
                        "rlx-wgpu Op::Cast {src_dt:?}->{dst_dt:?}: the f32-uniform \
                         arena has no F64 storage and this backend does not \
                         demote it to f32 — run this cast on CPU/Metal"
                    );
                }
                // Complex casts route to the standalone `complex_cast` pass
                // (real↔C64, real↔C128, C64↔C128 — pure lane moves, no df64
                // compensated math since f32 real sources have lo=0). Excluded
                // from region fusion (the f32-scalar region kernel can't re-pair
                // complex lanes). Same-dtype complex is Identity (BufferCopy —
                // lane-correct now the slot spans every lane).
                if src_dt.is_complex() || dst_dt.is_complex() {
                    if src_dt == dst_dt {
                        let src = arena.offset(in_id);
                        let dst = arena.offset(node.id);
                        if src != dst {
                            let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                            schedule.push(Step::BufferCopy {
                                src_byte_off: src as u64,
                                dst_byte_off: dst as u64,
                                bytes: bytes as u32,
                            });
                        }
                        continue;
                    }
                    let mode: u32 = match (src_dt, dst_dt) {
                        (s, rlx_ir::DType::C64) if !s.is_complex() => 0, // real → C64
                        (rlx_ir::DType::C64, d) if !d.is_complex() => 1, // C64 → real
                        (s, rlx_ir::DType::C128) if !s.is_complex() => 2, // real → C128
                        (rlx_ir::DType::C128, d) if !d.is_complex() => 3, // C128 → real
                        (rlx_ir::DType::C64, rlx_ir::DType::C128) => 4,
                        (rlx_ir::DType::C128, rlx_ir::DType::C64) => 5,
                        _ => unreachable!("complex cast {src_dt:?}->{dst_dt:?} unclassified"),
                    };
                    // Bind a window covering both operands (staged into scratch
                    // when they don't fit), mirroring the numeric cast path.
                    let win_ids = [node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = ComplexCastParams {
                        n: elems,
                        in_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        mode,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    };
                    schedule.push(Step::ComplexCast { params: p });
                    let u = emit_uniform(std::mem::size_of::<ComplexCastParams>());
                    let bg = bind_arena_window(
                        &dev.device,
                        complex_cast_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                // An I8 / U8 param sits in the arena as raw bytes (packed for the
                // quantized kernels, see `set_param_bytes`), not one f32 per
                // element: unpack it. Reading it as f32s gave garbage.
                let packed_bytes = matches!(graph.node(in_id).op, Op::Param { .. })
                    && matches!(src_dt, rlx_ir::DType::I8 | rlx_ir::DType::U8)
                    && dst_dt.is_float()
                    && !dst_dt.is_complex();
                let (mode, lo, hi) = if packed_bytes {
                    let m = if src_dt == rlx_ir::DType::I8 {
                        3u32
                    } else {
                        4u32
                    };
                    (m, 0.0f32, 0.0f32)
                } else if dst_dt == rlx_ir::DType::Bool {
                    (2u32, 0.0f32, 0.0f32)
                } else if dst_dt.is_int() && src_dt.is_float() {
                    let (lo, hi) = int_range_f32(dst_dt);
                    (1u32, lo, hi)
                } else {
                    // int→float / float→float(incl. F16/BF16, kept full f32 in
                    // this arena) / int→int (widening; narrowing-wrap isn't
                    // representable here) / Bool→num — all value-preserving.
                    (0u32, 0.0f32, 0.0f32)
                };
                let src = arena.offset(in_id);
                let dst = arena.offset(node.id);
                if mode == 0 {
                    // Value-preserving: same-slot alias is a no-op; distinct
                    // slots copy (handles arbitrary offsets / >4 GiB tensors).
                    if src != dst {
                        let bytes = arena.len_of(in_id).min(arena.len_of(node.id));
                        schedule.push(Step::BufferCopy {
                            src_byte_off: src as u64,
                            dst_byte_off: dst as u64,
                            bytes: bytes as u32,
                        });
                    }
                } else {
                    // Numeric conversion → compute pass. Bind a window covering
                    // both operands (staged into scratch if they don't fit),
                    // mirroring Op::Activation. In-place (src==dst) is fine: each
                    // thread reads then writes only its own element.
                    let win_ids = [node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win_ids,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = CastParams {
                        n: elems,
                        in_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        mode,
                        lo_bits: lo.to_bits(),
                        hi_bits: hi.to_bits(),
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::Cast { params: p });
                    let u = emit_uniform(std::mem::size_of::<CastParams>());
                    let bg = bind_arena_window(
                        &dev.device,
                        cast_kernel(&dev.device),
                        &arena,
                        base,
                        size,
                        &u,
                    );
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }

            Op::Transpose { perm } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let out_shape = node.shape.dims();
                let base_rank = perm.len();
                if base_rank != in_shape.len() || base_rank != out_shape.len() {
                    panic!("rlx-wgpu Transpose: rank mismatch");
                }
                let mut in_dims: Vec<u32> =
                    in_shape.iter().map(|d| d.unwrap_static() as u32).collect();
                let mut out_dims: Vec<u32> =
                    out_shape.iter().map(|d| d.unwrap_static() as u32).collect();
                // Complex tensors pack `lanes` contiguous f32 per element (C64=2
                // [re,im], C128=4 df64). The permute kernel copies one f32 per
                // "element" via the perm-indexed strides, so append an INNERMOST
                // lane axis that maps to ITSELF (never permuted): each thread
                // then copies a whole complex element's lanes as a contiguous
                // group instead of shattering the [re,im] pairing. lanes=1 for
                // real/int ⇒ strict no-op (axis is elided).
                let lanes: u32 = match node.shape.dtype() {
                    rlx_ir::DType::C64 => 2,
                    rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let mut perm = perm.clone();
                let rank = if lanes > 1 {
                    in_dims.push(lanes);
                    out_dims.push(lanes);
                    perm.push(base_rank); // lane axis maps to itself (innermost)
                    base_rank + 1
                } else {
                    base_rank
                };
                // Input cumulative strides (row-major) over the extended rank.
                let mut in_strides = vec![1u32; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides[i] = in_strides[i + 1] * in_dims[i + 1];
                }
                // For each *output* axis i, the corresponding input
                // axis is perm[i] — its stride is in_strides[perm[i]].
                let strides_for_out: Vec<u32> = (0..rank).map(|i| in_strides[perm[i]]).collect();
                if wgpu_prefer_structure_host(&arena)
                    || rlx_ir::env::flag("RLX_WGPU_TRANSPOSE_HOST")
                {
                    schedule.push(Step::TransposeHost {
                        in_byte_off: arena.offset(in_id),
                        out_byte_off: arena.offset(node.id),
                        in_dims,
                        out_dims,
                        in_strides: strides_for_out
                            .into_iter()
                            .map(|stride| stride as usize)
                            .collect(),
                    });
                    continue;
                }

                // Build meta buffer: dims (rank u32s) + strides (rank u32s).
                let mut meta_data: Vec<u32> = Vec::with_capacity(rank * 2);
                meta_data.extend_from_slice(&out_dims);
                meta_data.extend_from_slice(&strides_for_out);
                let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rlx-wgpu transpose meta"),
                    size: (meta_data.len() * 4).max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                dev.queue
                    .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_data));
                let meta_idx = meta_buffers.len();
                meta_buffers.push(meta_buf);

                // PLAN L1: precompute "bucket axis stays at out
                // axis 0" flag from perm. When `perm[0] == 0`,
                // active-extent scaling of `out_total` is safe.
                let bucket_outermost = if perm[0] == 0 { 1u32 } else { 0u32 };
                let tr_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                // Prefer a window that covers the *output*. Anchoring on a
                // Param (weight buffer / far stripe) and then "staging" the
                // act output only copies zeros *into* scratch — the kernel
                // writes the transpose there and never writebacks to the
                // real act slot. F5 AdaLN `Transpose(linear.weight)` then
                // leaves MatMul B all-zero → Gemm == bias.
                //
                // On sharded arenas always prefer the output stripe and stage
                // the weight in. Unsharded: cover both when the span fits.
                let (mut base, mut size) = if arena.is_sharded() {
                    if arena_span_bytes(&arena, &tr_ids) <= max_binding
                        && !arena_span_crosses_shard(&arena, &tr_ids)
                    {
                        arena_window_for_nodes(&dev.device, &arena, &tr_ids)
                    } else {
                        arena_window_for_nodes(&dev.device, &arena, &[node.id])
                    }
                } else if arena_span_bytes(&arena, &tr_ids) <= max_binding {
                    arena_window_for_nodes(&dev.device, &arena, &tr_ids)
                } else {
                    arena_window_for_nodes(&dev.device, &arena, &[node.id])
                };
                arena_expand_bind_window(&arena, &tr_ids, &mut base, &mut size, max_binding);
                let mut scratch = arena.scratch_off as u64;
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let p = TransposeParams {
                    rank: rank as u32,
                    out_total: elems * lanes,
                    in_off,
                    out_off,
                    bucket_outermost,
                    out_dim_0: out_dims[0],
                    _p2: 0,
                    _p3: 0,
                };
                if rlx_ir::env::flag("RLX_WGPU_DBG_TRANSPOSE") {
                    eprintln!(
                        "[wgpu-transpose] node {} perm {:?} in_dims {:?} out_dims {:?} \
                         slot_in {} slot_out {} | base {base} size {size} in_off {in_off} \
                         out_off {out_off} out_total {} scratch {scratch}",
                        node.id.0,
                        perm,
                        in_dims,
                        out_dims,
                        arena.offset(in_id),
                        arena.offset(node.id),
                        elems * lanes,
                    );
                    let (bb, bo) = arena_bind_buf(&arena, base);
                    eprintln!(
                        "                 sharded={} max_bind={} bind_buf_size={} bind_buf_off={} \
                         out_abs_byte={}",
                        arena.is_sharded(),
                        dev.device.limits().max_storage_buffer_binding_size,
                        bb.size(),
                        bo,
                        (out_off as u64) * 4 + bo,
                    );
                }
                schedule.push(Step::Transpose {
                    params: p,
                    meta_idx,
                });
                let tk = transpose_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<TransposeParams>());
                let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rlx-wgpu transpose bg"),
                    layout: &tk.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: arena_bind_buf(&arena, base).0,
                                offset: arena_bind_buf(&arena, base).1,
                                size: {
                                    let (b, l) = arena_bind_buf(&arena, base);
                                    aligned_bind_size(size, l, b.size())
                                },
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: meta_buffers[meta_idx].as_entire_binding(),
                        },
                    ],
                });
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Narrow { axis, start, len } => {
                // Part of a split-QKV pattern: the parent FMB has been
                // (or will be) replaced by Step::MatmulQkv that writes
                // directly into this narrow's arena slot. Skip the
                // narrow's own dispatch.
                if qkv_skip_narrows.contains(&node.id)
                    || packed_bshd_skip_narrows.contains(&node.id)
                {
                    continue;
                }
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let outer: u32 = in_shape[..*axis]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let inner: u32 = in_shape[*axis + 1..]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let axis_in = in_shape[*axis].unwrap_static() as u32;
                // The planner aliases a contiguous narrow (only size-1 dims
                // before `axis`) into its parent's slot, so the copy below would
                // write the slice onto itself. Skip it — but only when the arena
                // really placed it there (f32-uniform lanes; complex excluded).
                if outer == 1
                    && !node.shape.dtype().is_complex()
                    && rlx_compile::memory::is_pure_view(&graph, node)
                    && arena.has(node.id)
                    && arena.has(in_id)
                    && arena.offset(node.id) == arena.offset(in_id) + *start * inner as usize * 4
                {
                    continue;
                }
                if wgpu_prefer_structure_host(&arena) {
                    let lanes = match node.shape.dtype() {
                        rlx_ir::DType::C64 => 2,
                        rlx_ir::DType::C128 => 4,
                        _ => 1,
                    };
                    schedule.push(Step::NarrowHost {
                        in_byte_off: arena.offset(in_id),
                        out_byte_off: arena.offset(node.id),
                        outer,
                        inner: inner * lanes,
                        axis_in_size: axis_in,
                        start: *start as u32,
                        axis_out_size: *len as u32,
                    });
                    continue;
                }
                let win_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    out_off
                };
                // Complex packs `lanes` contiguous f32 per element (C64=2,
                // C128=4). Narrow copies one f32 per "element"; the narrow axis
                // is an ELEMENT axis and the lane axis is innermost, so only the
                // per-copy inner-count and the output total scale by lanes —
                // axis/start/len stay in element units. lanes=1 ⇒ strict no-op.
                let lanes: u32 = match node.shape.dtype() {
                    rlx_ir::DType::C64 => 2,
                    rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let p = NarrowConcatParams {
                    total: elems * lanes,
                    outer,
                    inner: inner * lanes,
                    axis_in_size: axis_in,
                    axis_out_size: *len as u32,
                    start: *start as u32,
                    in_off,
                    out_off,
                };
                schedule.push(Step::Narrow { params: p });
                let nk = narrow_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<NarrowConcatParams>());
                let bg = bind_arena_window(&dev.device, nk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // In-place KV append. The output aliases the cache (the planner
            // gives it input 0's slot via `pure_view_offset`), so the whole op
            // is one contiguous copy of the new row to `pos` along `axis`.
            //
            // `outer == 1` is guaranteed here, not assumed:
            // `rewrite_for_backend` lowers any `KvAppend` whose `[..pos+1]`
            // prefix is not contiguous — anything with a dim > 1 before `axis`
            // — back to narrow + concat on every backend. That is what makes a
            // single `BufferCopy` sufficient instead of a strided kernel.
            Op::KvAppend { axis, pos } => {
                let cache = graph.node(node.inputs[0]);
                let inner_elems: usize = (*axis + 1..cache.shape.rank())
                    .map(|i| cache.shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                // The arena is f32-UNIFORM: every real/int/bool tensor occupies
                // one f32 lane per element whatever its dtype says, and only
                // complex genuinely spans several (C64 = 2 lanes, C128 = 4).
                // `dtype().size_bytes()` is therefore the wrong stride here —
                // it strides an F16 cache by 2 bytes through a buffer laid out
                // 4 bytes per element, so the write covers half the row and
                // leaves the rest of the token stale. `Step::BufferCopy` also
                // moves whole f32 words on every one of its paths, so a lane
                // count is the only unit that works end to end.
                let elem_bytes = if cache.shape.dtype().is_complex() {
                    cache.shape.dtype().size_bytes()
                } else {
                    4
                };
                let inner_bytes = inner_elems * elem_bytes;
                schedule.push(Step::BufferCopy {
                    src_byte_off: arena.offset(node.inputs[1]) as u64,
                    dst_byte_off: (arena.offset(node.id) + pos * inner_bytes) as u64,
                    bytes: inner_bytes as u32,
                });
            }
            Op::Concat { axis } => {
                let out_shape = node.shape.dims();
                let outer: u32 = out_shape[..*axis]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let inner: u32 = out_shape[*axis + 1..]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let axis_out = out_shape[*axis].unwrap_static() as u32;
                // Complex packs `lanes` contiguous f32 per element (C64=2,
                // C128=4). Concat copies one f32 per "element"; the concat axis
                // is an ELEMENT axis (lane axis innermost), so only the per-slice
                // inner-count and the input-element total scale by lanes —
                // axis_out/start stay element units. lanes=1 ⇒ strict no-op. The
                // host fallbacks (ConcatHost/Pieces) keep the element-unit `inner`.
                let lanes: u32 = match node.shape.dtype() {
                    rlx_ir::DType::C64 => 2,
                    rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let inner_lanes = inner * lanes;
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let once = is_static_weight_tensor(&graph, node.id, &mut static_weight_memo);
                let sched_before = schedule.len();

                // Prefer GPU Concat. Cross-shard tiles are staged into the
                // output stripe's reserve (one piece at a time) — F5 packs
                // ~22 weight tiles on shard 0 + one stray on another shard;
                // a full ConcatHost of the 0.5 GiB result every NFE was both
                // slow and host-heavy vs ORT I/O binding.
                let pair_ok = |in_id: NodeId| {
                    // Discrete Vulkan/DX12 + virtually-sharded: GPU Concat
                    // collapses Kitten NSF — host every piece.
                    if wgpu_prefer_structure_host(&arena)
                        || rlx_ir::env::flag("RLX_WGPU_CONCAT_HOST")
                    {
                        return false;
                    }
                    // Weight-buffer inputs cannot share an act bind window —
                    // force the stage/host path instead of a bogus local off.
                    if crate::buffer::is_weight_off(arena.offset(in_id)) {
                        return false;
                    }
                    let pair = [node.id, in_id];
                    arena_span_bytes(&arena, &pair) <= max_binding
                        && !arena_span_crosses_shard(&arena, &pair)
                };
                let out_byte = arena.offset(node.id) as u64;
                let mut scratch = if arena.is_sharded() {
                    arena.shard_stage_off(out_byte as usize) as u64
                } else {
                    arena.scratch_off as u64
                };
                let stage_end = if arena.is_sharded() {
                    scratch + crate::buffer::shard_stage_reserve() as u64
                } else {
                    (arena.size as u64).saturating_add(1)
                };
                let mut start_pos: u32 = 0;
                let mut host_inputs: Vec<(usize, u32, u32)> = Vec::new();
                let mut host_starts: Vec<u32> = Vec::new();
                for &in_id in &node.inputs {
                    let in_shape = graph.node(in_id).shape.dims();
                    let axis_in = in_shape[*axis].unwrap_static() as u32;
                    let in_total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let numel = graph.node(in_id).shape.num_elements().unwrap_or(0) as u32;
                    let in_bytes = arena.len_of(in_id) as u64;
                    if pair_ok(in_id) {
                        let (base, size) =
                            arena_window_for_nodes(&dev.device, &arena, &[node.id, in_id]);
                        let in_off = arena_local_off_f32(&arena, in_id, base);
                        let out_off = arena_local_off_f32(&arena, node.id, base);
                        let p = NarrowConcatParams {
                            total: in_total * lanes,
                            outer,
                            inner: inner_lanes,
                            axis_in_size: axis_in,
                            axis_out_size: axis_out,
                            start: start_pos,
                            in_off,
                            out_off,
                        };
                        schedule.push(Step::Concat { params: p });
                        let cck = concat_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<NarrowConcatParams>());
                        let bg = bind_arena_window(&dev.device, cck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    } else if !wgpu_prefer_structure_host(&arena)
                        && in_bytes > 0
                        && in_bytes <= crate::buffer::shard_stage_reserve() as u64
                        && scratch.saturating_add(in_bytes.div_ceil(256) * 256) <= stage_end
                    {
                        // GPU Concat with scratch staging — skipped when
                        // discrete / sharded structure host is preferred.
                        let aligned = in_bytes.div_ceil(256) * 256;
                        let dst = scratch;
                        scratch = scratch.saturating_add(aligned);
                        schedule.push(Step::BufferCopy {
                            src_byte_off: arena.offset(in_id) as u64,
                            dst_byte_off: dst,
                            bytes: in_bytes as u32,
                        });
                        let (base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                        let in_off = ((dst.saturating_sub(base)) / 4) as u32;
                        let out_off = arena_local_off_f32(&arena, node.id, base);
                        let p = NarrowConcatParams {
                            total: in_total * lanes,
                            outer,
                            inner: inner_lanes,
                            axis_in_size: axis_in,
                            axis_out_size: axis_out,
                            start: start_pos,
                            in_off,
                            out_off,
                        };
                        schedule.push(Step::Concat { params: p });
                        let cck = concat_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<NarrowConcatParams>());
                        let bg = bind_arena_window(&dev.device, cck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    } else {
                        // Complex: the sharded host fallback copies f32 LANES, so
                        // each input's element count scales by `lanes` (C64=2/
                        // C128=4). The per-row `inner` span uses `inner_lanes`
                        // below; axis positions (`axis_in`/`start_pos`) stay
                        // element units (the lane axis is innermost).
                        host_inputs.push((arena.offset(in_id), axis_in, numel * lanes));
                        host_starts.push(start_pos);
                    }
                    start_pos += axis_in;
                }
                if !host_inputs.is_empty() {
                    if host_inputs.len() == node.inputs.len() {
                        schedule.push(Step::ConcatHost {
                            dst_byte_off: arena.offset(node.id),
                            outer,
                            inner: inner_lanes,
                            total_axis: axis_out,
                            inputs: host_inputs,
                        });
                    } else {
                        schedule.push(Step::ConcatHostPieces {
                            dst_byte_off: arena.offset(node.id),
                            outer,
                            inner: inner_lanes,
                            total_axis: axis_out,
                            inputs: host_inputs,
                            starts: host_starts,
                        });
                    }
                }
                if once && slot_is_exclusive(&arena, node.id) {
                    for i in sched_before..schedule.len() {
                        static_once_steps.insert(i);
                    }
                }
            }

            Op::Attention {
                num_heads,
                head_dim,
                v_head_dim,
                mask_kind,
                score_scale,
                attn_logit_softcap,
            } => {
                // Asymmetric SDPA (DeepSeek/Kimi MLA): V rows + output are
                // `v_head_dim` wide while Q·K scores still contract over
                // `head_dim`. `None` ⇒ symmetric (V width == head_dim).
                let hd_v = v_head_dim.unwrap_or(*head_dim) as u32;
                // v5: rank-4 [B, H, S, D] inputs only. SlidingWindow
                // synthesizes a Custom mask host-side.
                let q_id = node.inputs[0];
                let k_id = node.inputs[1];
                let v_id = node.inputs[2];
                let q_shape = graph.node(q_id).shape.dims();
                let k_shape = graph.node(k_id).shape.dims();
                // Accept either rank-4 [B, H, S, D] or rank-3 [B*H, S, D]
                // (the latter is what BERT-flavored builders emit). For
                // rank-3 we treat the leading dim as `batch * heads`,
                // setting heads = num_heads from the Op so the kernel's
                // (b, h) indexing folds back to the right offset.
                let h = *num_heads as u32;
                let hd = *head_dim as u32;
                let q_ir = graph.node(q_id).shape.clone();
                let k_ir = graph.node(k_id).shape.clone();
                let geom = rlx_ir::attention_geom(&q_ir, &k_ir, *num_heads, *head_dim);
                let bhsd = geom.bhsd;
                let (batch, heads, seq_q, seq_k) = match q_shape.len() {
                    4 => (
                        geom.batch as u32,
                        geom.heads as u32,
                        geom.seq_q as u32,
                        geom.seq_k as u32,
                    ),
                    3 => {
                        // Two rank-3 layouts coexist:
                        //   [B, S, H·D] — transpose-elided layout
                        //   [B·H, S, D] — canonical compacted layout
                        // Distinguish by last-dim: if it equals H·D
                        // (the per-token feature width) it's [B, S, H·D];
                        // otherwise it's [B·H, S, D].
                        let last = q_shape[2].unwrap_static() as u32;
                        if last == h * hd {
                            // [B, S, H·D]: leading = B, seq = S
                            (
                                q_shape[0].unwrap_static() as u32,
                                h,
                                q_shape[1].unwrap_static() as u32,
                                k_shape[1].unwrap_static() as u32,
                            )
                        } else {
                            // [B·H, S, D]: leading must be divisible by H
                            let leading = q_shape[0].unwrap_static() as u32;
                            if !leading.is_multiple_of(h) {
                                panic!(
                                    "rlx-wgpu Attention: rank-3 leading dim {leading} \
                                        not divisible by num_heads {h} (and last dim \
                                        {last} ≠ H·D = {})",
                                    h * hd
                                );
                            }
                            (
                                leading / h,
                                h,
                                q_shape[1].unwrap_static() as u32,
                                k_shape[1].unwrap_static() as u32,
                            )
                        }
                    }
                    other => panic!(
                        "rlx-wgpu Attention: only rank-3 / rank-4 Q,K,V \
                                     inputs supported (got rank {other})"
                    ),
                };
                let scale = score_scale.unwrap_or(1.0_f32 / (hd as f32).sqrt());

                let (mask_kind_id, mask_buf, window) = match mask_kind {
                    MaskKind::None => (0u32, None, 0u32),
                    MaskKind::Causal => (1u32, None, 0u32),
                    // 2 = binary key-padding mask (Custom: <0.5 → -inf);
                    // 4 = additive bias mask (Bias: score += mask). These
                    // are NOT interchangeable — the encoder's block-diagonal
                    // winmask is additive, so folding it into the binary
                    // path silently corrupts attention.
                    MaskKind::Custom => (2u32, None, 0u32),
                    MaskKind::Bias => (4u32, None, 0u32),
                    MaskKind::SlidingWindow(w) => (3u32, None, *w as u32),
                };
                if rlx_ir::env::flag("RLX_WGPU_DEBUG_ATTN_MASK") {
                    eprintln!(
                        "rlx-wgpu Attention node={:?} mask_kind_id={mask_kind_id} \
                         q={:?}@{} k={:?}@{} v={:?}@{}",
                        node.id,
                        q_id,
                        arena.offset(q_id),
                        k_id,
                        arena.offset(k_id),
                        v_id,
                        arena.offset(v_id),
                    );
                }

                // Mask address strides. For Custom masks, derive from
                // the mask's IR shape so the kernel can broadcast a
                // [B, S] padding mask without materializing the full
                // [B, H, S_q, S_k] expansion. Other mask kinds use
                // canonical [B, H, S_q, S_k] strides (the kernel's
                // mask_partial computation is harmless when not read).
                struct MStrides {
                    b: u32,
                    h: u32,
                    q: u32,
                    k: u32,
                }
                // `rlx_ir::mask_strides_for_shape` is the shared derivation
                // CUDA and ROCm already call. This was a byte-for-byte private
                // copy of it, which is how both ended up missing the same
                // broadcast-stride case — see the note on that function.
                let mask_strides = if mask_kind_id == 2u32 || mask_kind_id == 4u32 {
                    let m_dims = graph.node(node.inputs[3]).shape.dims();
                    let (b, h, q, k) = rlx_ir::mask_strides_for_shape(m_dims, heads, seq_q, seq_k);
                    MStrides { b, h, q, k }
                } else {
                    let (b, h, q, k) = rlx_ir::mask_strides_bhsd(heads, seq_q, seq_k);
                    MStrides { b, h, q, k }
                };

                let stride = |shape: &[rlx_ir::shape::Dim], seq_extent: u32| {
                    rlx_ir::strides_for_shape(shape, heads, hd, seq_extent, bhsd)
                };
                let packed_parent = packed_bshd_attn.get(&node.id).copied();
                // GQA/MQA: the KV-head count is layout-independent — K's
                // element count over B·S_k·D. Packed QKV shares Q's head
                // count (uniform strides), so treat it as MHA.
                let nkv: u32 = if packed_parent.is_some() {
                    heads
                } else {
                    let k_numel: u32 = k_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    (k_numel / (batch.max(1) * seq_k.max(1) * hd.max(1))).max(1)
                };
                let (q_b, q_h, q_s, k_b, k_h, k_s, v_b, v_h, v_s) =
                    if let Some((_parent, head_width)) = packed_parent {
                        let (batch_stride, head_stride, pack_seq) =
                            rlx_ir::packed_bshd_qkv_strides(head_width as usize, hd, seq_q);
                        (
                            batch_stride,
                            head_stride,
                            pack_seq,
                            batch_stride,
                            head_stride,
                            pack_seq,
                            batch_stride,
                            head_stride,
                            pack_seq,
                        )
                    } else {
                        let (qb, qh, qs) = stride(q_shape, seq_q);
                        // K/V carry nkv heads (GQA); strides_for_shape
                        // detects their BSHD/BHSD layout from nkv·D.
                        let (kb, kh, ks) = rlx_ir::strides_for_shape(k_shape, nkv, hd, seq_k, bhsd);
                        let v_shape = graph.node(v_id).shape.dims();
                        // V rows are `hd_v` wide (MLA-asymmetric); use hd_v so the
                        // batch/head/seq strides step by the V-width, not head_dim.
                        let (vb, vh, vs) =
                            rlx_ir::strides_for_shape(v_shape, nkv, hd_v, seq_k, bhsd);
                        (qb, qh, qs, kb, kh, ks, vb, vh, vs)
                    };
                let out_shape = node.shape.dims();
                // Output rows are `hd_v` wide (MLA-asymmetric == V-width).
                let (o_b, o_h, o_s) =
                    rlx_ir::strides_for_shape(out_shape, heads, hd_v, seq_q, bhsd);
                let mut attn_ids = if let Some((parent, _)) = packed_parent {
                    vec![node.id, parent]
                } else {
                    vec![node.id, q_id, k_id, v_id]
                };
                if mask_kind_id == 2 || mask_kind_id == 4 {
                    attn_ids.push(node.inputs[3]);
                }
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &attn_ids,
                );
                if !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let (q_off, k_off, v_off) = if let Some((parent, head_width)) = packed_parent {
                    let parent_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        parent,
                        &mut base,
                        &mut size,
                    );
                    (
                        parent_off,
                        parent_off.saturating_add(head_width),
                        parent_off.saturating_add(head_width * 2),
                    )
                } else {
                    let q_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        q_id,
                        &mut base,
                        &mut size,
                    );
                    let k_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        k_id,
                        &mut base,
                        &mut size,
                    );
                    let v_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        v_id,
                        &mut base,
                        &mut size,
                    );
                    (q_off, k_off, v_off)
                };
                let out_byte = arena.offset(node.id) as u64;
                let out_len = arena.len_of(node.id) as u64;
                let out_aliases_qkv = arena_tensors_overlap(&arena, node.id, q_id)
                    || arena_tensors_overlap(&arena, node.id, k_id)
                    || arena_tensors_overlap(&arena, node.id, v_id)
                    || packed_parent
                        .is_some_and(|(parent, _)| arena_tensors_overlap(&arena, node.id, parent));
                let mut kernel_out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let mut attn_scratch_copy: Option<(u64, u32)> = None;
                if out_aliases_qkv && rlx_ir::env::flag("RLX_WGPU_DEBUG_ATTN_ALIAS") {
                    eprintln!(
                        "rlx-wgpu Attention alias: out={:?}@{}+{} q={:?}@{} k={:?}@{} v={:?}@{}",
                        node.id,
                        out_byte,
                        out_len,
                        q_id,
                        arena.offset(q_id),
                        k_id,
                        arena.offset(k_id),
                        v_id,
                        arena.offset(v_id),
                    );
                }
                if out_aliases_qkv {
                    // In-place QKV/out: write to scratch then copy back.
                    // On sharded arenas continue past any Q/K/V already
                    // staged into this stripe's reserve — rewinding to
                    // `shard_stage_off` would overlap those copies and
                    // corrupt the attention inputs (seen at max_seq=272).
                    if arena.is_sharded() {
                        let stage = arena.shard_stage_off(base as usize) as u64;
                        if scratch < stage {
                            scratch = stage;
                        }
                    }
                    let tmp_byte = scratch;
                    let tmp_aligned = out_len.div_ceil(256) * 256;
                    scratch = scratch.saturating_add(tmp_aligned);
                    if arena.is_sharded() {
                        let stage_end = arena.shard_stage_off(base as usize) as u64
                            + crate::buffer::shard_stage_reserve() as u64;
                        assert!(
                            tmp_byte >= base
                                && scratch <= stage_end
                                && tmp_byte.saturating_add(out_len) <= base.saturating_add(size),
                            "rlx-wgpu Attention: alias scratch overflow \
                             tmp={tmp_byte} scratch={scratch} stage_end={stage_end} \
                             base={base} size={size}"
                        );
                    } else if param_anchor {
                        arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                    } else {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    kernel_out_off = ((tmp_byte.saturating_sub(base)) / 4) as u32;
                    attn_scratch_copy = Some((tmp_byte, out_len as u32));
                }
                let mask_id = if mask_kind_id == 2 || mask_kind_id == 4 {
                    Some(node.inputs[3])
                } else {
                    None
                };
                let mask_off = if let Some(mid) = mask_id {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        mid,
                        &mut base,
                        &mut size,
                    )
                } else {
                    0
                };
                // Alias scratch / mask staging can widen `base` after Q/K/V
                // were recorded — same stale-offset trap as FusedResidualLN.
                let (q_off, k_off, v_off) = if let Some((parent, head_width)) = packed_parent {
                    let parent_off = if arena_tensor_in_window(&arena, parent, base, size) {
                        arena_local_off_f32(&arena, parent, base)
                    } else {
                        q_off
                    };
                    (
                        parent_off,
                        parent_off.saturating_add(head_width),
                        parent_off.saturating_add(head_width * 2),
                    )
                } else {
                    (
                        if arena_tensor_in_window(&arena, q_id, base, size) {
                            arena_local_off_f32(&arena, q_id, base)
                        } else {
                            q_off
                        },
                        if arena_tensor_in_window(&arena, k_id, base, size) {
                            arena_local_off_f32(&arena, k_id, base)
                        } else {
                            k_off
                        },
                        if arena_tensor_in_window(&arena, v_id, base, size) {
                            arena_local_off_f32(&arena, v_id, base)
                        } else {
                            v_off
                        },
                    )
                };
                let kernel_out_off = if let Some((tmp_byte, _)) = attn_scratch_copy {
                    ((tmp_byte.saturating_sub(base)) / 4) as u32
                } else if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    kernel_out_off
                };
                let mask_off = if let Some(mid) = mask_id {
                    if arena_tensor_in_window(&arena, mid, base, size) {
                        arena_local_off_f32(&arena, mid, base)
                    } else {
                        mask_off
                    }
                } else {
                    0
                };
                let p = AttentionParams {
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim: hd,
                    q_off,
                    k_off,
                    v_off,
                    out_off: kernel_out_off,
                    mask_off,
                    mask_kind: mask_kind_id,
                    scale_bits: scale.to_bits(),
                    window,
                    // Mask strides — derive from the mask's IR shape:
                    //   [B, S]:           (mb=S,        mh=0,    mq=0,   mk=1)
                    //   [B, S_q, S_k]:    (mb=S_q·S_k,  mh=0,    mq=S_k, mk=1)
                    //   [B, H, S_q, S_k]: (mb=H·S_q·S_k mh=S_q·S_k mq=S_k mk=1)
                    // Stride 0 means the kernel broadcasts across that
                    // axis (reads the same element for every value of
                    // the index). Lets us skip the Expand pre-pass that
                    // unfuse used to emit per attention block.
                    seq_q_stride: mask_strides.q,
                    seq_k_stride: mask_strides.k,
                    mask_batch_stride: mask_strides.b,
                    mask_head_stride: mask_strides.h,
                    kv_heads: nkv,
                    v_head_dim: hd_v,
                    softcap_bits: attn_logit_softcap
                        .filter(|c| *c > 0.0)
                        .unwrap_or(0.0)
                        .to_bits(),
                    q_batch_stride: q_b,
                    q_head_stride: q_h,
                    q_seq_stride: q_s,
                    _pad_q: 0,
                    k_batch_stride: k_b,
                    k_head_stride: k_h,
                    k_seq_stride: k_s,
                    _pad_k: 0,
                    v_batch_stride: v_b,
                    v_head_stride: v_h,
                    v_seq_stride: v_s,
                    _pad_v: 0,
                    o_batch_stride: o_b,
                    o_head_stride: o_h,
                    o_seq_stride: o_s,
                    _pad_o: 0,
                };
                let _ = num_heads;
                schedule.push(Step::Attention {
                    params: p,
                    mask_buf,
                });
                if let Some((tmp_byte, bytes)) = attn_scratch_copy {
                    schedule.push(Step::BufferCopy {
                        src_byte_off: tmp_byte,
                        dst_byte_off: out_byte,
                        bytes,
                    });
                }
                let ak = attention_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<AttentionParams>());
                let bg = bind_arena_window(&dev.device, ak, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::AttentionBackward {
                num_heads,
                head_dim,
                mask_kind,
                wrt,
            } => {
                use rlx_ir::op::AttentionBwdWrt;
                let q_id = node.inputs[0];
                let k_id = node.inputs[1];
                let v_id = node.inputs[2];
                let dy_id = node.inputs[3];
                let q_shape = graph.node(q_id).shape.dims();
                let k_shape = graph.node(k_id).shape.dims();
                let hd = *head_dim as u32;
                let q_ir = graph.node(q_id).shape.clone();
                let k_ir = graph.node(k_id).shape.clone();
                let geom = rlx_ir::attention_geom(&q_ir, &k_ir, *num_heads, *head_dim);
                let bhsd = geom.bhsd;
                let (batch, heads, seq_q, seq_k) = match q_shape.len() {
                    4 => (
                        geom.batch as u32,
                        geom.heads as u32,
                        geom.seq_q as u32,
                        geom.seq_k as u32,
                    ),
                    3 => {
                        // The same two rank-3 layouts as the forward
                        // `Attention` lowering, told apart the same way:
                        //   [B, S, H·D] (last dim = H·D) — what `attention_`
                        //     builders emit; leading = B
                        //   [B·H, S, D] — heads folded into the leading dim
                        // Deriving H from the last dim alone read
                        // [B, S, H·D] as batch = B / H — 0 for B = 1, H > 1 —
                        // so every multi-head gradient came back wrong while
                        // one-head attention happened to be right.
                        let h = *num_heads as u32;
                        let last = q_shape[2].unwrap_static() as u32;
                        let leading = q_shape[0].unwrap_static() as u32;
                        let batch = if last == h * hd {
                            leading
                        } else {
                            assert!(
                                leading.is_multiple_of(h),
                                "rlx-wgpu AttentionBackward: rank-3 leading dim {leading} \
                                 not divisible by num_heads {h} (and last dim {last} ≠ H·D = {})",
                                h * hd
                            );
                            leading / h
                        };
                        (
                            batch,
                            h,
                            q_shape[1].unwrap_static() as u32,
                            k_shape[1].unwrap_static() as u32,
                        )
                    }
                    other => {
                        panic!("rlx-wgpu AttentionBackward: only rank-3/4 Q,K,V (got rank {other})")
                    }
                };
                let scale = 1.0_f32 / (hd as f32).sqrt();
                let (mask_kind_id, mask_off, mask_buf, window) = match mask_kind {
                    MaskKind::None => (0u32, 0u32, None, 0u32),
                    MaskKind::Causal => (1u32, 0u32, None, 0u32),
                    MaskKind::Custom => {
                        (2u32, (arena.offset(node.inputs[4]) / 4) as u32, None, 0u32)
                    }
                    MaskKind::Bias => (4u32, (arena.offset(node.inputs[4]) / 4) as u32, None, 0u32),
                    MaskKind::SlidingWindow(w) => (3u32, 0u32, None, *w as u32),
                };
                struct MStrides {
                    b: u32,
                    h: u32,
                    q: u32,
                    k: u32,
                }
                let mask_strides = if mask_kind_id == 2 || mask_kind_id == 4 {
                    let m_dims = graph.node(node.inputs[4]).shape.dims();
                    let dim = |i: usize| m_dims[i].unwrap_static() as u32;
                    match m_dims.len() {
                        2 => MStrides {
                            b: dim(1),
                            h: 0,
                            q: 0,
                            k: 1,
                        },
                        3 => MStrides {
                            b: dim(1) * dim(2),
                            h: 0,
                            q: dim(2),
                            k: 1,
                        },
                        4 => MStrides {
                            b: dim(1) * dim(2) * dim(3),
                            h: dim(2) * dim(3),
                            q: dim(3),
                            k: 1,
                        },
                        _ => MStrides {
                            b: heads * seq_q * seq_k,
                            h: seq_q * seq_k,
                            q: seq_k,
                            k: 1,
                        },
                    }
                } else {
                    MStrides {
                        b: heads * seq_q * seq_k,
                        h: seq_q * seq_k,
                        q: seq_k,
                        k: 1,
                    }
                };
                let stride = |shape: &[rlx_ir::shape::Dim], seq_extent: u32| {
                    rlx_ir::strides_for_shape(shape, heads, hd, seq_extent, bhsd)
                };
                let (q_b, q_h, q_s) = stride(q_shape, seq_q);
                let (k_b, k_h, k_s) = stride(k_shape, seq_k);
                let v_shape = graph.node(v_id).shape.dims();
                let (v_b, v_h, v_s) = stride(v_shape, seq_k);
                let out_shape = node.shape.dims();
                let out_seq = match wrt {
                    AttentionBwdWrt::Query => seq_q,
                    AttentionBwdWrt::Key | AttentionBwdWrt::Value => seq_k,
                };
                let (o_b, o_h, o_s) = stride(out_shape, out_seq);
                let wrt_id = match wrt {
                    AttentionBwdWrt::Query => 0u32,
                    AttentionBwdWrt::Key => 1u32,
                    AttentionBwdWrt::Value => 2u32,
                };
                let p = AttentionBwdParams {
                    batch,
                    heads,
                    seq_q,
                    seq_k,
                    head_dim: hd,
                    q_off: (arena.offset(q_id) / 4) as u32,
                    k_off: (arena.offset(k_id) / 4) as u32,
                    v_off: (arena.offset(v_id) / 4) as u32,
                    dy_off: (arena.offset(dy_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    mask_off,
                    mask_kind: mask_kind_id,
                    scale_bits: scale.to_bits(),
                    window,
                    wrt: wrt_id,
                    seq_q_stride: mask_strides.q,
                    seq_k_stride: mask_strides.k,
                    mask_batch_stride: mask_strides.b,
                    mask_head_stride: mask_strides.h,
                    _pad_mask_0: 0,
                    _pad_mask_1: 0,
                    _pad_mask_2: 0,
                    q_batch_stride: q_b,
                    q_head_stride: q_h,
                    q_seq_stride: q_s,
                    _pad_q: 0,
                    k_batch_stride: k_b,
                    k_head_stride: k_h,
                    k_seq_stride: k_s,
                    _pad_k: 0,
                    v_batch_stride: v_b,
                    v_head_stride: v_h,
                    v_seq_stride: v_s,
                    _pad_v: 0,
                    o_batch_stride: o_b,
                    o_head_stride: o_h,
                    o_seq_stride: o_s,
                    _pad_o: 0,
                };
                schedule.push(Step::AttentionBackward {
                    params: p,
                    mask_buf,
                });
                let ak = attention_bwd_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<AttentionBwdParams>());
                let bg = bind_op_output_window(&dev.device, ak, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Rope {
                head_dim,
                n_rot,
                style,
            } => {
                let x_id = node.inputs[0];
                let cos_id = node.inputs[1];
                let sin_id = node.inputs[2];
                let x_shape = graph.node(x_id).shape.dims();
                let last = x_shape.last().map(|d| d.unwrap_static()).unwrap_or(0);
                if !last.is_multiple_of(*head_dim) {
                    panic!(
                        "rlx-wgpu Rope: last_dim ({last}) must be a multiple \
                            of head_dim ({head_dim})"
                    );
                }
                if head_dim % 2 != 0 {
                    panic!("rlx-wgpu Rope: head_dim must be even");
                }
                let total: u32 = x_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let seq = x_shape[x_shape.len() - 2].unwrap_static() as u32;
                // PLAN L1: derive batch from total / seq / last_dim
                // (= product of leading dims). `seq_stride` stays at
                // full seq for buffer offset math; `seq` becomes the
                // runtime-scaled loop bound.
                let batch = total / (seq * last as u32).max(1);
                let cos_is_param = tensor_is_graph_param(&graph, &param_offsets, cos_id);
                let cos_bytes = arena.len_of(cos_id) as u64;
                let rope_win: Vec<NodeId> = if cos_is_param && cos_bytes > arena_stage_cap() {
                    vec![cos_id, sin_id, node.id, x_id]
                } else {
                    vec![node.id, x_id, cos_id, sin_id]
                };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &rope_win,
                );
                if !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let cos_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    cos_id,
                    &mut base,
                    &mut size,
                );
                let sin_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    sin_id,
                    &mut base,
                    &mut size,
                );
                let p = RopeParams {
                    n_total: total,
                    seq,
                    head_dim: *head_dim as u32,
                    half: (*head_dim / 2) as u32,
                    in_off,
                    cos_off,
                    sin_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    last_dim: last as u32,
                    batch,
                    seq_stride: seq,
                    style: match style {
                        rlx_ir::op::RopeStyle::NeoX => 0,
                        rlx_ir::op::RopeStyle::GptJ => 1,
                    },
                    // Partial rotary: rotate only n_rot dims (Gemma 4 global
                    // layers use n_rot < head_dim). Equals half for full rope.
                    rot_half: (*n_rot / 2) as u32,
                    // The table's own row width, which is `head_dim / 2` for a
                    // table allocated at full width and only partly rotated.
                    cos_row_stride: rlx_ir::shape::rope_table_stride(
                        &graph.node(cos_id).shape,
                        *n_rot,
                    ) as u32,
                };
                schedule.push(Step::Rope { params: p });
                let rk = rope_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<RopeParams>());
                let bg = bind_arena_window(&dev.device, rk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Expand { target_shape } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let in_rank = in_shape.len();
                let rank = target_shape.len();
                if in_rank > rank {
                    panic!(
                        "rlx-wgpu Expand: rank mismatch \
                            (in_rank={in_rank}, target_rank={rank})"
                    );
                }
                // Implicit leading 1s when input rank < target rank (e.g.
                // scalar → vector from `LegalizeBroadcast`).
                let pad = rank.saturating_sub(in_rank);
                let out_dims: Vec<u32> = target_shape.iter().map(|&d| d as u32).collect();
                let in_dims: Vec<u32> = (0..rank)
                    .map(|i| {
                        if i < pad {
                            1
                        } else {
                            in_shape[i - pad].unwrap_static() as u32
                        }
                    })
                    .collect();
                // Prefer GPU Expand with shard-local staging over ExpandHost on
                // Metal (unsharded): F5 DiT matched CPU at cos=1.0 that way,
                // while ExpandHost left a ~5% teacher-forced peak under-shoot.
                //
                // Discrete Vulkan/DX12 and virtually-sharded arenas: GPU Expand
                // collapses Kitten NSF (peak ~0.05). Host there — and whenever
                // `RLX_WGPU_EXPAND_HOST=1`.
                //
                // ...but COMPLEX NEVER HOSTS, here too. `ExpandHost` sits in
                // front of the complex-lanes handling below and is equally
                // lane-blind: it repeats one complex element and zeroes the
                // tail. Same defect as the `should_pack_host_op` routing above,
                // in the one op that has its own shortcut past it — so the guard
                // has to be repeated rather than inherited.
                let complex_expand =
                    node.shape.dtype().is_complex() || graph.node(in_id).shape.dtype().is_complex();
                let force_expand_host = !complex_expand
                    && (wgpu_prefer_structure_host(&arena)
                        || rlx_ir::env::flag("RLX_WGPU_EXPAND_HOST"));
                if force_expand_host {
                    schedule.push(Step::ExpandHost {
                        in_byte_off: arena.offset(in_id),
                        out_byte_off: arena.offset(node.id),
                        in_dims,
                        out_dims,
                    });
                    continue;
                }
                // Complex tensors pack `lanes` contiguous f32 per element (C64=2
                // [re,im], C128=4 df64). The expand kernel copies one f32 per
                // "element", so append an innermost lane axis (in==out, never a
                // broadcast) — each thread then copies a whole complex element's
                // lanes as a contiguous group instead of shattering the [re,im]
                // pairing. lanes=1 for real/int ⇒ strict no-op (axis is elided).
                let lanes: u32 = match node.shape.dtype() {
                    rlx_ir::DType::C64 => 2,
                    rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let (rank, out_dims, in_dims) = if lanes > 1 {
                    let mut od = out_dims;
                    let mut idm = in_dims;
                    od.push(lanes);
                    idm.push(lanes);
                    (rank + 1, od, idm)
                } else {
                    (rank, out_dims, in_dims)
                };
                // Cumulative input strides (row-major). When the
                // input dim is 1 but target dim > 1, that axis
                // broadcasts → stride = 0.
                let mut in_strides_row = vec![1u32; rank];
                for i in (0..rank.saturating_sub(1)).rev() {
                    in_strides_row[i] = in_strides_row[i + 1] * in_dims[i + 1];
                }
                let strides_for_out: Vec<u32> = (0..rank)
                    .map(|i| {
                        if in_dims[i] == 1 && out_dims[i] != 1 {
                            0
                        } else {
                            in_strides_row[i]
                        }
                    })
                    .collect();
                let mut meta_data: Vec<u32> = Vec::with_capacity(rank * 2);
                meta_data.extend_from_slice(&out_dims);
                meta_data.extend_from_slice(&strides_for_out);
                let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rlx-wgpu expand meta"),
                    size: (meta_data.len() * 4).max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                dev.queue
                    .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_data));
                let meta_idx = meta_buffers.len();
                meta_buffers.push(meta_buf);

                // PLAN L1: bucket axis stays at out axis 0 iff the
                // expand at axis 0 isn't a broadcast (in_dims[0]
                // matches out_dims[0]). When broadcast at axis 0
                // (in_dims[0]==1, out_dims[0]>1), the bucket-axis
                // contract doesn't apply — fall back to full extent.
                let bucket_outermost = if in_dims[0] == out_dims[0] {
                    1u32
                } else {
                    0u32
                };
                let exp_ids = [node.id, in_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let exp_fits = arena_span_bytes(&arena, &exp_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &exp_ids,
                );
                if !exp_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                // Staging `in` across shards can widen `base` to the whole
                // stripe; recompute locals against the final window.
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    out_off
                };
                let p = ExpandParams {
                    rank: rank as u32,
                    out_total: elems * lanes,
                    in_off,
                    out_off,
                    bucket_outermost,
                    out_dim_0: out_dims[0],
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::Expand {
                    params: p,
                    meta_idx,
                });
                // Do NOT mark Expand as run-once: planner lifetimes often
                // reuse Expand outputs as activation scratch. Skipping on
                // later NFE steps left stale/corrupt biases → inf by step 4.
                let ek = expand_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ExpandParams>());
                let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("rlx-wgpu expand bg"),
                    layout: &ek.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: arena_bind_buf(&arena, base).0,
                                offset: arena_bind_buf(&arena, base).1,
                                size: {
                                    let (b, l) = arena_bind_buf(&arena, base);
                                    aligned_bind_size(size, l, b.size())
                                },
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: meta_buffers[meta_idx].as_entire_binding(),
                        },
                    ],
                });
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Gather { axis } => {
                let table_id = node.inputs[0];
                let idx_id = node.inputs[1];
                let table_is_param = tensor_is_graph_param(&graph, &param_offsets, table_id);
                let table_bytes = arena.len_of(table_id) as u64;
                // Split-binding path: on >4 GiB arenas the embedding output and
                // its index can lie more than one ≤4 GiB binding window away
                // from the (multi-GiB) table. A single arena binding then can't
                // cover both — the kernel writes the output OUTSIDE the bound
                // window (the write is dropped/clamped) and idx-staging would
                // even overwrite part of the table. Route axis-0 embedding
                // gathers through a host segment with separate table / idx
                // windows and a dedicated output buffer (copied back).
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                // `RLX_WGPU_GATHER_SPLIT` forces the >4 GiB split-binding path on a
                // small table so it's testable (mirrors `RLX_WGPU_CONCAT_HOST`).
                // Also force on virtually-sharded arenas (NVIDIA 2 GiB bind).
                let gather_needs_split = *axis == 0
                    && (arena.is_sharded()
                        || rlx_ir::env::flag("RLX_WGPU_GATHER_SPLIT")
                        || (arena_whole_arena_bind(&arena, max_binding).is_none()
                            && arena_span_bytes(&arena, &[table_id, idx_id, node.id])
                                > max_binding));
                if gather_needs_split {
                    let table_shape = graph.node(table_id).shape.dims();
                    let idx_shape = graph.node(idx_id).shape.dims();
                    let vocab = table_shape[0].unwrap_static() as u32;
                    let dim: u32 = table_shape[1..]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let n_idx: u32 = idx_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let table_w = arena.len_of(table_id) as u64;
                    assert!(
                        table_w <= max_binding,
                        "rlx-wgpu gather_split: embedding table {table_w} bytes exceeds \
                         max_storage_buffer_binding_size {max_binding}"
                    );
                    // Complex: each embedding element is `lanes` contiguous f32
                    // (C64=2/C128=4), so the per-row copy width `dim` and the
                    // output total scale by lanes; `vocab`/`n_idx`/indices stay
                    // element-indexed (1 f32 lane per I64 index).
                    let lanes: u32 = match node.shape.dtype() {
                        rlx_ir::DType::C64 => 2,
                        rlx_ir::DType::C128 => 4,
                        _ => 1,
                    };
                    schedule.push(Step::GatherSplit {
                        n_out: elems * lanes,
                        n_idx,
                        dim: dim * lanes,
                        vocab,
                        table_byte_off: arena.offset(table_id) as u64,
                        idx_byte_off: arena.offset(idx_id) as u64,
                        out_byte_off: arena.offset(node.id) as u64,
                    });
                    // Host segment: like DequantMatmulGguf, it builds its own
                    // bind group at exec time, so do NOT push a uniform/bind
                    // group lane (those are indexed by GPU-step count).
                    continue;
                }
                // Complex packs `lanes` contiguous f32 per element (C64=2,
                // C128=4). Gather copies one f32 per "element"; each gathered
                // element is `lanes` contiguous f32, so scale the inner per-row
                // copy width (`dim`/`trailing`) and the output total by lanes.
                // Indices select ELEMENTS (leading axis / `vocab`), so they stay
                // in element units. lanes=1 (real/int) ⇒ strict no-op.
                let lanes: u32 = match node.shape.dtype() {
                    rlx_ir::DType::C64 => 2,
                    rlx_ir::DType::C128 => 4,
                    _ => 1,
                };
                let gather_win: Vec<NodeId> = if table_is_param && table_bytes > arena_stage_cap() {
                    vec![table_id, node.id, idx_id]
                } else {
                    vec![node.id, idx_id, table_id]
                };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, table_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &gather_win,
                );
                if !table_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = if table_anchor && arena_tensor_in_window(&arena, table_id, base, size)
                {
                    arena_local_off_f32(&arena, table_id, base)
                } else {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        table_id,
                        &mut base,
                        &mut size,
                    )
                };
                let idx_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    idx_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_f32(&arena, node.id, base);
                if *axis == 0 {
                    let table_shape = graph.node(table_id).shape.dims();
                    let idx_shape = graph.node(idx_id).shape.dims();
                    let vocab = table_shape[0].unwrap_static() as u32;
                    let dim: u32 = table_shape[1..]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let n_idx: u32 = idx_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let p = GatherParams {
                        n_out: elems * lanes,
                        n_idx,
                        dim: dim * lanes,
                        vocab,
                        in_off,
                        idx_off,
                        out_off,
                        _p0: 0,
                    };
                    schedule.push(Step::Gather { params: p });
                    let gk = gather_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatherParams>());
                    let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    let table_shape = graph.node(table_id).shape.dims();
                    let idx_shape = graph.node(idx_id).shape.dims();
                    let outer: u32 = table_shape[..*axis]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let trailing: u32 = table_shape[*axis + 1..]
                        .iter()
                        .map(|d| d.unwrap_static() as u32)
                        .product::<u32>()
                        .max(1);
                    let axis_dim = table_shape[*axis].unwrap_static() as u32;
                    let num_idx: u32 = idx_shape.iter().map(|d| d.unwrap_static() as u32).product();
                    let total = outer * num_idx * trailing;
                    let p = GatherAxisParams {
                        total: total * lanes,
                        outer,
                        axis_dim,
                        num_idx,
                        trailing: trailing * lanes,
                        table_off: in_off,
                        idx_off,
                        out_off,
                    };
                    schedule.push(Step::GatherAxis { params: p });
                    let gk = gather_axis_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatherAxisParams>());
                    let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }

            Op::FusedMatMulBiasAct { activation } => {
                // Inputs: [x, w, bias]. We require 2D × 2D or
                // [..,M,K] × [K,N] (broadcast bias). Bias is shape [N].
                let a_id = node.inputs[0];
                let b_id = node.inputs[1];
                let bias_id = node.inputs[2];
                // An arena past the binding limit parks every param in the
                // weight buffer; when the staged W/bias cannot share a window
                // with x and the output, host the op (KittenTTS on a 2 GiB-
                // binding RTX read W from outside the binding: silent audio).
                if !super::super::parked_operands_reachable(
                    &dev.device,
                    &arena,
                    &[node.id, a_id],
                    &[b_id, bias_id],
                ) {
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let a_shape = graph.node(a_id).shape.dims();
                let b_shape = graph.node(b_id).shape.dims();
                let out_shape = node.shape.dims();
                let (m, k, n) = if a_shape.len() == 2 && b_shape.len() == 2 && out_shape.len() == 2
                {
                    (
                        a_shape[0].unwrap_static() as u32,
                        a_shape[1].unwrap_static() as u32,
                        b_shape[1].unwrap_static() as u32,
                    )
                } else if a_shape.len() >= 2
                    && b_shape.len() == 2
                    && out_shape.len() == a_shape.len()
                {
                    let leading: usize = a_shape[..a_shape.len() - 2]
                        .iter()
                        .map(|d| d.unwrap_static())
                        .product();
                    let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
                    let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
                    let n_inner = b_shape[1].unwrap_static();
                    ((leading * m_inner) as u32, k_inner as u32, n_inner as u32)
                } else {
                    panic!(
                        "rlx-wgpu FusedMatMulBiasAct: unsupported shapes \
                            a={a_shape:?} b={b_shape:?}"
                    );
                };
                let act_id = match activation {
                    None => 0xFFFFu32,
                    Some(a) => activation_op_id(*a),
                };
                let b_is_param = tensor_is_graph_param(&graph, &param_offsets, b_id);
                let b_bytes = arena.len_of(b_id) as u64;
                let mut compute_precision = no_coop_f16_vk_without_shadow(derive_matmul_compute(
                    &dev.device,
                    &graph,
                    &coop_f16_vk_mirror_acts,
                    a_id,
                    b_id,
                    m,
                    k,
                    n,
                ));
                if b_is_param
                    && b_bytes > arena_stage_cap()
                    && arena.param_fits_f16_mirror(b_id)
                    && !rlx_ir::env::flag("RLX_WGPU_NO_F16_MIRROR")
                    && f16_mirror_needed(&dev.device, &arena, &[node.id, a_id, b_id])
                    // A genuine BF16 weight is stored f32 in the arena and must
                    // stay bit-exact — reading it from the f16 shadow would drop
                    // bf16's exponent range. Keep it on the F32 path.
                    && !matches!(graph.node(b_id).shape.dtype(), rlx_ir::DType::BF16)
                {
                    compute_precision = MatmulCompute::F16;
                }

                // Split-QKV pattern: matmul writes Q/K/V directly into
                // 3 separate output buffers, eliminating the 3 Narrow
                // dispatches that would otherwise follow.
                let mqk_eligible = act_id == 0xFFFFu32
                    && matches!(
                        compute_precision,
                        MatmulCompute::F32 | MatmulCompute::CoopF32 | MatmulCompute::CoopF16Vk
                    );
                if mqk_eligible && let Some(&(q_id, k_id_n, v_id)) = qkv_split.get(&node.id) {
                    let head_width = n / 3;
                    // `matmul_qkv_coop_f32` keeps the original CoopF32 contract
                    // (Param B, k%8, n%32 on Metal). CoopF32 now also covers
                    // unaligned / activation-B matmuls via the edge kernel, which
                    // has no split-QKV twin — those take the F32 split kernel.
                    let qkv_coop_f32_ok = b_is_param
                        && (!matches!(
                            crate::device::wgpu_device().map(|d| d.backend),
                            Some(wgpu::Backend::Metal)
                        ) || crate::kernels::coop_f32_metal_aligned(k, n));
                    let qkv_kind = match compute_precision {
                        MatmulCompute::CoopF16Vk => MatmulQkvKind::CoopF16Vk,
                        MatmulCompute::CoopF32 if qkv_coop_f32_ok => MatmulQkvKind::CoopF32,
                        _ => MatmulQkvKind::F32,
                    };
                    let b_in_arena = !matmul_b_from_f16(compute_precision, b_is_param);
                    let (mut base, mut size, param_anchor) = arena_matmul_bind_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        q_id,
                        a_id,
                        b_id,
                        b_in_arena,
                    );
                    let mut scratch = arena.scratch_off as u64;
                    if param_anchor {
                        arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                    }
                    if b_is_param && b_bytes > arena_stage_cap() && b_in_arena {
                        // Staging via arena_off_in_bind_window — no in-window assert
                        // (VirtIO/DX12 ~2 GiB caps leave large F32 params outside).
                        let _ = arena.offset(b_id);
                    }
                    let a_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        a_id,
                        &mut base,
                        &mut size,
                    );
                    let q_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        q_id,
                        &mut base,
                        &mut size,
                    );
                    let k_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        k_id_n,
                        &mut base,
                        &mut size,
                    );
                    let v_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        v_id,
                        &mut base,
                        &mut size,
                    );
                    let bias_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        bias_id,
                        &mut base,
                        &mut size,
                    );
                    let b_off_f32 = if !b_in_arena {
                        (arena.offset(b_id) / 4) as u32
                    } else if b_is_param
                        && b_bytes > arena_stage_cap()
                        && arena_tensor_in_window(&arena, b_id, base, size)
                    {
                        arena_local_off_f32(&arena, b_id, base)
                    } else {
                        arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            b_id,
                            &mut base,
                            &mut size,
                        )
                    };
                    let b_off_global = (arena.offset(b_id) / 4) as u32;
                    maybe_push_coop_f16_vk_casts(
                        &graph,
                        a_id,
                        b_id,
                        &coop_f16_vk_mirror_acts,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &mm_cast,
                        compute_precision,
                        m,
                        k,
                        1,
                        n,
                    );
                    let p = MatmulQkvParams {
                        m,
                        k,
                        n,
                        a_off,
                        b_off: if qkv_kind == MatmulQkvKind::CoopF16Vk {
                            b_off_global
                        } else {
                            b_off_f32
                        },
                        q_off,
                        k_off,
                        v_off,
                        head_width,
                        has_bias: 1,
                        bias_off,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                        _p4: 0,
                    };
                    schedule.push(Step::MatmulQkv {
                        params: p,
                        kind: qkv_kind,
                    });
                    register_coop_f16_vk_b_param(
                        &mut coop_f16_b_param,
                        &param_offsets,
                        b_id,
                        p.b_off,
                        match qkv_kind {
                            MatmulQkvKind::CoopF16Vk => MatmulCompute::CoopF16Vk,
                            MatmulQkvKind::CoopF32 => MatmulCompute::CoopF32,
                            MatmulQkvKind::F32 => MatmulCompute::F32,
                        },
                    );
                    let u = emit_uniform(std::mem::size_of::<MatmulQkvParams>());
                    let bg = match qkv_kind {
                        MatmulQkvKind::CoopF16Vk => {
                            let mqk = matmul_qkv_coop_f16_vk_kernel(&dev.device).expect(
                                "coop f16 matmul_qkv kernel: feature was checked but missing",
                            );
                            let (bg, b_off_adj, a_off_f16) = build_matmul_qkv_coop_f16_vk_bind_group(
                                &dev.device,
                                mqk,
                                &arena,
                                base,
                                size,
                                &u,
                                k,
                                n,
                                p.b_off,
                                (arena.offset(a_id) as u64 / 4, m as u64 * k as u64),
                            );
                            if let Some(Step::MatmulQkv { params, .. }) = schedule.last_mut() {
                                params.b_off = b_off_adj;
                                // A's offset in the f16 window (`a_off` stays the
                                // f32 window's, for the wide f32 fallback).
                                params._p0 = a_off_f16;
                            }
                            bg
                        }
                        MatmulQkvKind::CoopF32 => bind_arena_window(
                            &dev.device,
                            matmul_qkv_coop_f32_kernel(&dev.device).expect(
                                "coop matmul_qkv kernel: hardware feature was checked but kernel missing",
                            ),
                            &arena,
                            base,
                            size,
                            &u,
                        ),
                        MatmulQkvKind::F32 => bind_arena_window(
                            &dev.device,
                            matmul_qkv_kernel(&dev.device),
                            &arena,
                            base,
                            size,
                            &u,
                        ),
                    };
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if qkv_kind == MatmulQkvKind::CoopF16Vk {
                        coop_f16_vk_wide_bind_groups.insert(
                            schedule.len() - 1,
                            bind_arena_window(
                                &dev.device,
                                matmul_qkv_kernel(&dev.device),
                                &arena,
                                base,
                                size,
                                &uniforms[uniforms.len() - 1],
                            ),
                        );
                    }
                } else {
                    let b_in_arena = !matmul_b_from_f16(compute_precision, b_is_param);
                    let (mut base, mut size, param_anchor) = arena_matmul_bind_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        node.id,
                        a_id,
                        b_id,
                        b_in_arena,
                    );
                    let mut scratch = arena.scratch_off as u64;
                    if param_anchor {
                        arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                    }
                    if b_is_param && b_bytes > arena_stage_cap() && b_in_arena {
                        // Staging via arena_off_in_bind_window — no in-window assert
                        // (VirtIO/DX12 ~2 GiB caps leave large F32 params outside).
                        let _ = arena.offset(b_id);
                    }
                    let a_off_f32 = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        a_id,
                        &mut base,
                        &mut size,
                    );
                    let a_at = base;
                    let b_off_f32 = if !b_in_arena {
                        (arena.offset(b_id) / 4) as u32
                    } else if b_is_param
                        && b_bytes > arena_stage_cap()
                        && arena_tensor_in_window(&arena, b_id, base, size)
                    {
                        arena_local_off_f32(&arena, b_id, base)
                    } else {
                        arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            b_id,
                            &mut base,
                            &mut size,
                        )
                    };
                    let b_at = base;
                    let bias_off_f32 = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        bias_id,
                        &mut base,
                        &mut size,
                    );
                    // Placing B or the bias may have moved the window.
                    let a_off_f32 = rebase_window_off_f32(a_off_f32, a_at, base);
                    let b_off_f32 = if b_in_arena {
                        rebase_window_off_f32(b_off_f32, b_at, base)
                    } else {
                        b_off_f32
                    };
                    let b_off_global = (arena.offset(b_id) / 4) as u32;
                    let b_off_bind = if b_is_param
                        && matches!(
                            compute_precision,
                            MatmulCompute::Coop16 | MatmulCompute::CoopF16Vk | MatmulCompute::F16
                        ) {
                        b_off_global
                    } else {
                        b_off_f32
                    };
                    maybe_push_coop_f16_vk_casts(
                        &graph,
                        a_id,
                        b_id,
                        &coop_f16_vk_mirror_acts,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                        &mm_cast,
                        compute_precision,
                        m,
                        k,
                        1,
                        n,
                    );
                    schedule.push(Step::Matmul {
                        m,
                        k,
                        n,
                        batch: 1,
                        a_batch_stride: 0,
                        b_batch_stride: 0,
                        c_batch_stride: 0,
                        a_off_f32,
                        b_off_f32,
                        c_off_f32: arena_local_off_f32(&arena, node.id, base),
                        has_bias: 1,
                        bias_off_f32,
                        act_id,
                        b_is_param,
                        compute_precision,
                    });
                    register_coop_f16_vk_b_param(
                        &mut coop_f16_b_param,
                        &param_offsets,
                        b_id,
                        b_off_bind,
                        compute_precision,
                    );
                    let u = emit_uniform(std::mem::size_of::<MatmulParams>());
                    let a_f16 = (arena.offset(a_id) as u64 / 4, m as u64 * k as u64);
                    let mut a_off_f16 = 0u32;
                    let (bg, b_off_adj) = build_matmul_bind_group(
                        &dev.device,
                        mm_k,
                        mm_w,
                        &mm_f16w,
                        mm_bf16w,
                        &mm_f16c,
                        &mm_coop,
                        &mm_coop_f32,
                        &arena,
                        base,
                        size,
                        &u,
                        b_is_param,
                        compute_precision,
                        k,
                        n,
                        1,
                        b_off_bind,
                        0,
                        a_f16,
                        &mut a_off_f16,
                    );
                    if let Some(Step::Matmul { b_off_f32, .. }) = schedule.last_mut() {
                        *b_off_f32 = b_off_adj;
                    }
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if compute_precision == MatmulCompute::CoopF16Vk {
                        coop_f16_vk_a_off.insert(schedule.len() - 1, a_off_f16);
                        coop_f16_vk_wide_bind_groups.insert(
                            schedule.len() - 1,
                            bind_arena_window(
                                &dev.device,
                                mm_w_active_compile,
                                &arena,
                                base,
                                size,
                                &uniforms[uniforms.len() - 1],
                            ),
                        );
                    }
                }
            }

            Op::DotGeneral { .. } => {
                // Should be unreachable: DotGeneral is decomposed into
                // MatMul + Transpose + Reshape by the unfusion pass
                // before memory planning. If we hit this arm, the
                // unfusion pass has a gap.
                panic!(
                    "rlx-wgpu DotGeneral: leaked past unfusion pass — \
                        check unfuse.rs::expand_dot_general for missing patterns"
                );
            }

            Op::Sample {
                top_k,
                top_p,
                temperature,
                seed,
            } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                // Greedy fast-path: temperature == 1.0 with no top_k/top_p
                // is an argmax — same numeric result, much cheaper kernel.
                let is_greedy =
                    *top_k == 0 && (*top_p - 1.0).abs() < 1e-6 && (*temperature - 1.0).abs() < 1e-6;
                if is_greedy {
                    let p = ArgmaxParams {
                        outer,
                        inner,
                        in_off: (arena.offset(in_id) / 4) as u32,
                        out_off: (arena.offset(node.id) / 4) as u32,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                        _p3: 0,
                    };
                    schedule.push(Step::Argmax { params: p });
                    let amk = argmax_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<ArgmaxParams>());
                    let bg = bind_op_output_window(&dev.device, amk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    let p = SampleParams {
                        outer,
                        inner,
                        in_off: (arena.offset(in_id) / 4) as u32,
                        out_off: (arena.offset(node.id) / 4) as u32,
                        top_k: *top_k as u32,
                        top_p_bits: top_p.to_bits(),
                        temp_bits: temperature.to_bits(),
                        seed_lo: *seed as u32,
                        seed_hi: (*seed >> 32) as u32,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    schedule.push(Step::Sample { params: p });
                    let sk = crate::kernels::sample_kernel_for(&dev.device, outer);
                    let u = emit_uniform(std::mem::size_of::<SampleParams>());
                    let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }

            Op::Pool {
                kind,
                kernel_size,
                stride,
                padding,
            } => {
                let in_shape = graph.node(node.inputs[0]).shape.dims();
                let out_shape = node.shape.dims();
                let op_id: u32 = match kind {
                    ReduceOp::Sum => 0,
                    ReduceOp::Mean => 1,
                    ReduceOp::Max => 2,
                    ReduceOp::Min => 3,
                    ReduceOp::Prod => 4,
                };
                match (kernel_size.len(), in_shape.len(), out_shape.len()) {
                    (1, 3, 3) => {
                        let p = Pool1dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c: in_shape[1].unwrap_static() as u32,
                            l: in_shape[2].unwrap_static() as u32,
                            l_out: out_shape[2].unwrap_static() as u32,
                            kl: kernel_size[0] as u32,
                            sl: stride.first().copied().unwrap_or(1) as u32,
                            pl: padding.first().copied().unwrap_or(0) as u32,
                            op: op_id,
                            in_off: (arena.offset(node.inputs[0]) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                            _p4: 0,
                            _p5: 0,
                        };
                        schedule.push(Step::Pool1d { params: p });
                        let pk = pool1d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Pool1dParams>());
                        let bg = bind_op_output_window(&dev.device, pk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (2, 4, 4) => {
                        let p = Pool2dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c: in_shape[1].unwrap_static() as u32,
                            h: in_shape[2].unwrap_static() as u32,
                            w: in_shape[3].unwrap_static() as u32,
                            h_out: out_shape[2].unwrap_static() as u32,
                            w_out: out_shape[3].unwrap_static() as u32,
                            kh: kernel_size[0] as u32,
                            kw: kernel_size[1] as u32,
                            sh: stride.first().copied().unwrap_or(1) as u32,
                            sw: stride.get(1).copied().unwrap_or(1) as u32,
                            ph: padding.first().copied().unwrap_or(0) as u32,
                            pw: padding.get(1).copied().unwrap_or(0) as u32,
                            op: op_id,
                            in_off: (arena.offset(node.inputs[0]) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        schedule.push(Step::Pool2d { params: p });
                        let pk = pool2d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Pool2dParams>());
                        let bg = bind_op_output_window(&dev.device, pk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (3, 5, 5) => {
                        let p = Pool3dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c: in_shape[1].unwrap_static() as u32,
                            d: in_shape[2].unwrap_static() as u32,
                            h: in_shape[3].unwrap_static() as u32,
                            w: in_shape[4].unwrap_static() as u32,
                            d_out: out_shape[2].unwrap_static() as u32,
                            h_out: out_shape[3].unwrap_static() as u32,
                            w_out: out_shape[4].unwrap_static() as u32,
                            kd: kernel_size[0] as u32,
                            kh: kernel_size[1] as u32,
                            kw: kernel_size[2] as u32,
                            sd: stride.first().copied().unwrap_or(1) as u32,
                            sh: stride.get(1).copied().unwrap_or(1) as u32,
                            sw: stride.get(2).copied().unwrap_or(1) as u32,
                            pd: padding.first().copied().unwrap_or(0) as u32,
                            ph: padding.get(1).copied().unwrap_or(0) as u32,
                            pw: padding.get(2).copied().unwrap_or(0) as u32,
                            op: op_id,
                            in_off: (arena.offset(node.inputs[0]) / 4) as u32,
                            out_off: (arena.offset(node.id) / 4) as u32,
                            _p0: 0,
                            _p1: 0,
                        };
                        schedule.push(Step::Pool3d { params: p });
                        let pk = pool3d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Pool3dParams>());
                        let bg = bind_op_output_window(&dev.device, pk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (k, n, m) => panic!(
                        "rlx-wgpu Pool: kernel-rank {k} with input rank {n} / \
                         output rank {m} not supported (use 1D/2D/3D NCHW)"
                    ),
                }
            }

            Op::Conv {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let win_ids = [node.id, in_id, w_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                arena_expand_bind_window(&arena, &win_ids, &mut base, &mut size, max_binding);
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let w_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    w_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let in_shape = graph.node(in_id).shape.dims();
                let w_shape = graph.node(w_id).shape.dims();
                let out_shape = node.shape.dims();
                let s = |i: usize| stride.get(i).copied().unwrap_or(1) as u32;
                let p = |i: usize| padding.get(i).copied().unwrap_or(0) as u32;
                let d = |i: usize| dilation.get(i).copied().unwrap_or(1) as u32;
                match (
                    kernel_size.len(),
                    in_shape.len(),
                    w_shape.len(),
                    out_shape.len(),
                ) {
                    (1, 3, 3, 3) => {
                        let p1 = Conv1dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c_in: in_shape[1].unwrap_static() as u32,
                            c_out: out_shape[1].unwrap_static() as u32,
                            l: in_shape[2].unwrap_static() as u32,
                            l_out: out_shape[2].unwrap_static() as u32,
                            kl: kernel_size[0] as u32,
                            sl: s(0),
                            pl: p(0),
                            dl: d(0),
                            groups: *groups as u32,
                            in_off,
                            w_off,
                            out_off,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        schedule.push(Step::Conv1d { params: p1 });
                        let ck = conv1d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Conv1dParams>());
                        let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (2, 4, 4, 4) => {
                        let h_in = in_shape[2].unwrap_static() as u32;
                        let w_in = in_shape[3].unwrap_static() as u32;
                        // A 1-D conv along W (`[N,C,1,L]`, kernel `[1,k]`, no H
                        // padding) is the same arithmetic as `[k,1]` along H over
                        // `[N,C,L,1]` — same input and weight bytes — so relabel the
                        // length onto H for the 1-D kernels below. (`Op::Conv` is a
                        // plain NCHW conv: a `[k,1]` kernel over a one-row input
                        // convolves H. The legacy layout that once meant otherwise
                        // is migrated on load; see `rlx_ir::conv_layout`.)
                        let one_d = h_in == 1
                            && w_in > 1
                            && kernel_size[0] == 1
                            && kernel_size.get(1).copied().unwrap_or(1) > 1
                            && p(0) == 0;
                        let (h, w, h_out, w_out, kh, kw, sh, sw, ph, pw, dh, dw) = if one_d {
                            (
                                w_in,
                                1,
                                out_shape[3].unwrap_static() as u32,
                                1,
                                kernel_size[1] as u32,
                                1,
                                s(1),
                                1,
                                p(1),
                                0,
                                d(1),
                                1,
                            )
                        } else {
                            (
                                h_in,
                                w_in,
                                out_shape[2].unwrap_static() as u32,
                                out_shape[3].unwrap_static() as u32,
                                kernel_size[0] as u32,
                                kernel_size[1] as u32,
                                s(0),
                                s(1),
                                p(0),
                                p(1),
                                d(0),
                                d(1),
                            )
                        };
                        let p2 = Conv2dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c_in: in_shape[1].unwrap_static() as u32,
                            c_out: out_shape[1].unwrap_static() as u32,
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
                            groups: *groups as u32,
                            in_off,
                            w_off,
                            out_off,
                        };
                        // Host NCHW conv on discrete Vulkan/DX12 (NVIDIA SPIR-V
                        // conv mush even unsharded) and on virtually-sharded
                        // arenas. Opt-in anywhere with `RLX_WGPU_CONV_HOST=1`.
                        if wgpu_prefer_conv_host(&arena) {
                            schedule.push(Step::Conv2dHost {
                                n: p2.n,
                                c_in: p2.c_in,
                                c_out: p2.c_out,
                                h: p2.h,
                                w: p2.w,
                                h_out: p2.h_out,
                                w_out: p2.w_out,
                                kh: p2.kh,
                                kw: p2.kw,
                                sh: p2.sh,
                                sw: p2.sw,
                                ph: p2.ph,
                                pw: p2.pw,
                                dh: p2.dh,
                                dw: p2.dw,
                                groups: p2.groups,
                                in_byte_off: arena.offset(in_id) as u64,
                                w_byte_off: arena.offset(w_id) as u64,
                                out_byte_off: arena.offset(node.id) as u64,
                            });
                        } else {
                            // Two accelerated conv paths for the `one_d`
                            // (kw==1) vocoder convs:
                            //   • conv1d_tiled (default): 2D register-blocked
                            //     direct conv — reuses input across the output-
                            //     channel tile. Drop-in for the direct conv
                            //     (same params + bind window); no scratch.
                            //   • im2col + GEMM (opt-in, RLX_WGPU_CONV_IM2COL):
                            //     materialize `col` in scratch, run the tiled
                            //     f32 GEMM. Wins only for GEMM-friendly shapes;
                            //     needs whole-arena bind + reserved scratch.
                            // Everything else falls back to the direct conv.
                            let spatial = (p2.h_out as u64) * (p2.w_out as u64);
                            let k_total = (p2.c_in as u64) * (p2.kh as u64) * (p2.kw as u64);
                            let col_bytes = k_total.saturating_mul(spatial).saturating_mul(4);
                            let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                            let whole = arena_whole_arena_bind(&arena, max_binding);
                            let im2col_opt_in = rlx_ir::env::flag("RLX_WGPU_CONV_IM2COL");
                            let use_im2col = im2col_opt_in
                                && p2.groups == 1
                                && p2.n == 1
                                && (p2.kh as u64) * (p2.kw as u64) >= 2
                                && spatial >= im2col_min_spatial()
                                && k_total >= im2col_min_k()
                                && (p2.c_out as u64) >= im2col_min_cout()
                                && col_bytes <= CONV_IM2COL_MAX_COL_BYTES
                                && col_bytes <= arena.scratch_bytes as u64
                                && whole.is_some();
                            let use_tiled = !use_im2col
                                && one_d
                                && p2.kw == 1
                                && p2.w == 1
                                && p2.w_out == 1
                                && p2.groups == 1
                                && p2.n == 1
                                && spatial >= conv_tiled_min_spatial()
                                && !rlx_ir::env::flag("RLX_WGPU_NO_TILED_CONV");
                            if use_im2col {
                                let (base_w, size_w) = whole.expect("whole-arena bind");
                                // col lives at the reserved scratch tail (free of
                                // live data); consumed immediately by the GEMM.
                                let col_word_off = (arena.scratch_off / 4) as u32;
                                let im_params = Im2Col2dParams {
                                    c_in: p2.c_in,
                                    h: p2.h,
                                    w: p2.w,
                                    h_out: p2.h_out,
                                    w_out: p2.w_out,
                                    kh: p2.kh,
                                    kw: p2.kw,
                                    sh: p2.sh,
                                    sw: p2.sw,
                                    ph: p2.ph,
                                    pw: p2.pw,
                                    dh: p2.dh,
                                    dw: p2.dw,
                                    in_off: (arena.offset(in_id) / 4) as u32,
                                    col_off: col_word_off,
                                    k_total: k_total as u32,
                                    spatial: spatial as u32,
                                    _p0: 0,
                                    _p1: 0,
                                    _p2: 0,
                                };
                                schedule.push(Step::Im2ColGpu { params: im_params });
                                let imk = im2col2d_kernel(&dev.device);
                                let u_im = emit_uniform(std::mem::size_of::<Im2Col2dParams>());
                                // Static params — write once at compile (the
                                // active-extent rewrite pass is a no-op here).
                                dev.queue
                                    .write_buffer(&u_im, 0, bytemuck::bytes_of(&im_params));
                                let bg_im = bind_arena_window(
                                    &dev.device,
                                    imk,
                                    &arena,
                                    base_w,
                                    size_w,
                                    &u_im,
                                );
                                uniforms.push(u_im);
                                bind_groups.push(bg_im);
                                // GEMM: weight[c_out, K] @ col[K, spatial]
                                //   → out[c_out, spatial]  (NCHW, N==1).
                                let m = p2.c_out;
                                let kk = k_total as u32;
                                let nn2 = spatial as u32;
                                schedule.push(Step::Matmul {
                                    m,
                                    k: kk,
                                    n: nn2,
                                    batch: 1,
                                    a_batch_stride: m.saturating_mul(kk),
                                    b_batch_stride: kk.saturating_mul(nn2),
                                    c_batch_stride: m.saturating_mul(nn2),
                                    a_off_f32: (arena.offset(w_id) / 4) as u32,
                                    b_off_f32: col_word_off,
                                    c_off_f32: (arena.offset(node.id) / 4) as u32,
                                    has_bias: 0,
                                    bias_off_f32: 0,
                                    act_id: 0xFFFF,
                                    b_is_param: false,
                                    compute_precision: MatmulCompute::F32,
                                });
                                let u_mm = emit_uniform(std::mem::size_of::<MatmulParams>());
                                let bg_mm = bind_arena_window(
                                    &dev.device,
                                    mm_k,
                                    &arena,
                                    base_w,
                                    size_w,
                                    &u_mm,
                                );
                                uniforms.push(u_mm);
                                bind_groups.push(bg_mm);
                            } else {
                                schedule.push(if use_tiled {
                                    Step::Conv2dTiled { params: p2 }
                                } else {
                                    Step::Conv2d { params: p2 }
                                });
                                let ck = if use_tiled {
                                    conv1d_tiled_kernel(&dev.device)
                                } else {
                                    conv2d_kernel(&dev.device)
                                };
                                let u = emit_uniform(std::mem::size_of::<Conv2dParams>());
                                let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                                uniforms.push(u);
                                bind_groups.push(bg);
                            }
                        }
                    }
                    (3, 5, 5, 5) => {
                        // A third input would be the per-output-channel bias,
                        // folded into the conv's store. `Op::Conv` is 2-input by
                        // contract, so this is defensive, not a live path — see
                        // the note on `bias_off` below.
                        let (bias_off, has_bias) = match node.inputs.get(2) {
                            Some(&b) => (
                                arena_off_in_bind_window(
                                    &graph,
                                    &param_offsets,
                                    &dev.device,
                                    &arena,
                                    &mut schedule,
                                    &mut scratch,
                                    b,
                                    &mut base,
                                    &mut size,
                                ),
                                1u32,
                            ),
                            None => (0u32, 0u32),
                        };
                        let p3 = Conv3dParams {
                            n: in_shape[0].unwrap_static() as u32,
                            c_in: in_shape[1].unwrap_static() as u32,
                            c_out: out_shape[1].unwrap_static() as u32,
                            d: in_shape[2].unwrap_static() as u32,
                            h: in_shape[3].unwrap_static() as u32,
                            w: in_shape[4].unwrap_static() as u32,
                            d_out: out_shape[2].unwrap_static() as u32,
                            h_out: out_shape[3].unwrap_static() as u32,
                            w_out: out_shape[4].unwrap_static() as u32,
                            kd: kernel_size[0] as u32,
                            kh: kernel_size[1] as u32,
                            kw: kernel_size[2] as u32,
                            sd: s(0),
                            sh: s(1),
                            sw: s(2),
                            pd: p(0),
                            ph: p(1),
                            pw: p(2),
                            dd: d(0),
                            dh: d(1),
                            dw: d(2),
                            groups: *groups as u32,
                            in_off,
                            w_off,
                            out_off,
                            // These were hard-coded to 0 while `bias_off` /
                            // `has_bias` were computed just above and dropped,
                            // so the shader would have skipped its
                            // `acc + arena[bias_off + co]` store. Unreachable
                            // today — `Op::Conv` is 2-input by contract
                            // (`Op::num_inputs`, enforced by `verify`), so
                            // `inputs.get(2)` is always `None` and a 3-D conv
                            // with a bias arrives as `Op::Conv3d` via
                            // `fold_conv_bias_into_conv3d` instead. Kept
                            // correct rather than deleted so the branch cannot
                            // silently drop a bias if that contract changes.
                            bias_off,
                            has_bias,
                            act: 0,
                            alpha: 0,
                            split: 0,
                            half: 0,
                            in_prelu: 0,
                            in_alpha: 0,
                            res_max: 0,
                            res_off: 0,
                        };
                        schedule.push(Step::Conv3d { params: p3 });
                        let ck = conv3d_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                        let bg = bind_arena_window(&dev.device, ck, &arena, base, size, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                    (k, ni, wi, mi) => panic!(
                        "rlx-wgpu Conv: rank kernel={k} in={ni} weight={wi} out={mi} \
                         not supported (use 1D/2D/3D NCHW)"
                    ),
                }
            }

            Op::FusedConvBiasAct {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                activation,
                has_residual,
            } if kernel_size.len() != 3 => {
                // Native 2D conv fused with the bias + optional-residual + act
                // epilogue: y = act(conv(x,w) + bias[c] + residual). Replaces the
                // CPU host round-trip; conv body matches conv2d.wgsl bit-for-bit.
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let bias_id = node.inputs[2];
                let res_id = if *has_residual {
                    Some(node.inputs[3])
                } else {
                    None
                };
                assert_eq!(
                    kernel_size.len(),
                    2,
                    "rlx-wgpu FusedConvBiasAct: only 2D NCHW convs are fused"
                );

                let mut win_ids = vec![node.id, in_id, w_id, bias_id];
                if let Some(r) = res_id {
                    win_ids.push(r);
                }
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                arena_expand_bind_window(&arena, &win_ids, &mut base, &mut size, max_binding);
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let off = |id: rlx_ir::NodeId,
                           base: &mut u64,
                           size: &mut u64,
                           schedule: &mut Vec<Step>,
                           scratch: &mut u64| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        schedule,
                        scratch,
                        id,
                        base,
                        size,
                    )
                };
                let in_off = off(in_id, &mut base, &mut size, &mut schedule, &mut scratch);
                let w_off = off(w_id, &mut base, &mut size, &mut schedule, &mut scratch);
                let bias_off = off(bias_id, &mut base, &mut size, &mut schedule, &mut scratch);
                let residual_off = match res_id {
                    Some(r) => off(r, &mut base, &mut size, &mut schedule, &mut scratch),
                    None => 0,
                };
                let out_off = off(node.id, &mut base, &mut size, &mut schedule, &mut scratch);

                let in_shape = graph.node(in_id).shape.dims();
                let out_shape = node.shape.dims();
                let s = |i: usize| stride.get(i).copied().unwrap_or(1) as u32;
                let p = |i: usize| padding.get(i).copied().unwrap_or(0) as u32;
                let d = |i: usize| dilation.get(i).copied().unwrap_or(1) as u32;
                let act_id = match activation {
                    Some(a) => activation_op_id(*a),
                    None => 0xFFFF,
                };
                let params = FusedConvBiasActParams {
                    n: in_shape[0].unwrap_static() as u32,
                    c_in: in_shape[1].unwrap_static() as u32,
                    c_out: out_shape[1].unwrap_static() as u32,
                    h: in_shape[2].unwrap_static() as u32,
                    w: in_shape[3].unwrap_static() as u32,
                    h_out: out_shape[2].unwrap_static() as u32,
                    w_out: out_shape[3].unwrap_static() as u32,
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sh: s(0),
                    sw: s(1),
                    ph: p(0),
                    pw: p(1),
                    dh: d(0),
                    dw: d(1),
                    groups: *groups as u32,
                    in_off,
                    w_off,
                    out_off,
                    has_bias: 1,
                    bias_off,
                    act_id,
                    has_residual: *has_residual as u32,
                    residual_off,
                };
                schedule.push(Step::FusedConvBiasAct { params });
                let k = fused_conv_bias_act_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedConvBiasActParams>());
                let bg = bind_arena_window(&dev.device, k, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Im2Col {
                kernel_size,
                stride,
                padding,
                dilation,
            } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                if kernel_size.len() != 2 || x_shape.rank() != 4 {
                    panic!("rlx-wgpu Im2Col: 2D NCHW only");
                }
                let n = match x_shape.dim(0) {
                    rlx_ir::shape::Dim::Static(v) => v as u32,
                    _ => 0,
                };
                let c_in = x_shape.dim(1).unwrap_static() as u32;
                let h = x_shape.dim(2).unwrap_static() as u32;
                let w = x_shape.dim(3).unwrap_static() as u32;
                let kh = kernel_size[0] as u32;
                let kw = kernel_size[1] as u32;
                let sh = stride.first().copied().unwrap_or(1) as u32;
                let sw = stride.get(1).copied().unwrap_or(1) as u32;
                let ph = padding.first().copied().unwrap_or(0) as u32;
                let pw = padding.get(1).copied().unwrap_or(0) as u32;
                let dh = dilation.first().copied().unwrap_or(1) as u32;
                let dw_dil = dilation.get(1).copied().unwrap_or(1) as u32;
                let h_out = rlx_ir::shape::conv2d_spatial_output(
                    h as usize,
                    kh as usize,
                    sh as usize,
                    ph as usize,
                    dh as usize,
                ) as u32;
                let w_out = rlx_ir::shape::conv2d_spatial_output(
                    w as usize,
                    kw as usize,
                    sw as usize,
                    pw as usize,
                    dw_dil as usize,
                ) as u32;
                schedule.push(Step::Im2ColHost {
                    x_byte_off: arena.offset(node.inputs[0]) as u32,
                    col_byte_off: arena.offset(node.id) as u32,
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
                });
            }

            // Conv2d backward runs on the GPU as the native Conv3d backward
            // kernels with a depth of 1 (d = kd = sd = dd = 1, pd = 0) — no
            // D2H → CPU → H2D round trip per training step.
            Op::Conv2dBackwardWeight {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let x_id = node.inputs[0];
                let dy_id = node.inputs[1];
                let x_shape = &graph.node(x_id).shape;
                let dy_shape = &graph.node(dy_id).shape;
                let win = vec![node.id, x_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let p = Conv3dBwdWeightParams {
                    n: x_shape.dim(0).unwrap_static() as u32,
                    c_in: x_shape.dim(1).unwrap_static() as u32,
                    d: 1,
                    h: x_shape.dim(2).unwrap_static() as u32,
                    w: x_shape.dim(3).unwrap_static() as u32,
                    c_out: dy_shape.dim(1).unwrap_static() as u32,
                    d_out: 1,
                    h_out: dy_shape.dim(2).unwrap_static() as u32,
                    w_out: dy_shape.dim(3).unwrap_static() as u32,
                    kd: 1,
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sd: 1,
                    sh: stride.first().copied().unwrap_or(1) as u32,
                    sw: stride.get(1).copied().unwrap_or(1) as u32,
                    pd: 0,
                    ph: padding.first().copied().unwrap_or(0) as u32,
                    pw: padding.get(1).copied().unwrap_or(0) as u32,
                    dd: 1,
                    dh: dilation.first().copied().unwrap_or(1) as u32,
                    dw: dilation.get(1).copied().unwrap_or(1) as u32,
                    groups: (*groups).max(1) as u32,
                    x_off,
                    dy_off,
                    dw_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Conv3dBackwardWeight { params: p });
                let sk = conv3d_backward_weight_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<Conv3dBwdWeightParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Conv2dBackwardInput {
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
            } => {
                // inputs [dy, w]; output dx [n, c_in, h, w_in].
                let dy_id = node.inputs[0];
                let w_id = node.inputs[1];
                let dy_shape = &graph.node(dy_id).shape;
                let dx_shape = &node.shape;
                let win = vec![node.id, dy_id, w_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let w_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    w_id,
                    &mut base,
                    &mut size,
                );
                let p = Conv3dBwdInputParams {
                    n: dx_shape.dim(0).unwrap_static() as u32,
                    c_in: dx_shape.dim(1).unwrap_static() as u32,
                    d: 1,
                    h: dx_shape.dim(2).unwrap_static() as u32,
                    w: dx_shape.dim(3).unwrap_static() as u32,
                    c_out: dy_shape.dim(1).unwrap_static() as u32,
                    d_out: 1,
                    h_out: dy_shape.dim(2).unwrap_static() as u32,
                    w_out: dy_shape.dim(3).unwrap_static() as u32,
                    kd: 1,
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sd: 1,
                    sh: stride.first().copied().unwrap_or(1) as u32,
                    sw: stride.get(1).copied().unwrap_or(1) as u32,
                    pd: 0,
                    ph: padding.first().copied().unwrap_or(0) as u32,
                    pw: padding.get(1).copied().unwrap_or(0) as u32,
                    dd: 1,
                    dh: dilation.first().copied().unwrap_or(1) as u32,
                    dw: dilation.get(1).copied().unwrap_or(1) as u32,
                    groups: (*groups).max(1) as u32,
                    dy_off,
                    w_off,
                    dx_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Conv3dBackwardInput { params: p });
                let sk = conv3d_backward_input_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<Conv3dBwdInputParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            Op::Interpolate3d { .. } => {
                schedule.push(Step::HostOp {
                    desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                });
            }

            Op::Cumsum { axis, exclusive } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let last = (in_shape.len() - 1) as i32;
                if *axis != -1 && *axis != last {
                    // Non-last-axis Cumsum: packed HostOp (CPU thunk).
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let p = CumsumParams {
                    outer,
                    inner,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    exclusive: if *exclusive { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Cumsum { params: p });
                let ck2 = cumsum_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<CumsumParams>());
                let bg = bind_op_output_window(&dev.device, ck2, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::CumProd { axis, exclusive } | Op::CumMax { axis, exclusive } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.dims();
                let last = (in_shape.len() - 1) as i32;
                if *axis != -1 && *axis != last {
                    // Non-last-axis: packed HostOp (CPU thunk).
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let inner = in_shape[in_shape.len() - 1].unwrap_static() as u32;
                let total: u32 = in_shape.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let p = CumScanParams {
                    outer,
                    inner,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    exclusive: if *exclusive { 1 } else { 0 },
                    is_max: matches!(node.op, Op::CumMax { .. }) as u32,
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::CumScan { params: p });
                let ck2 = cum_scan_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<CumScanParams>());
                let bg = bind_op_output_window(&dev.device, ck2, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Fft { inverse, norm, .. } => {
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.clone();
                let meta = rlx_ir::fft::fft_meta(&in_shape);
                let dtype = in_shape.dtype();
                // The wgpu arena is f32-uniform (4 bytes/elem — see the Constant
                // upload path). f64/c64 tensors get half-sized slots and are
                // silently truncated to garbage; the FFT-host fallback can't
                // read them back either. Reject cleanly instead (like MLX/ANE,
                // which don't do f64 on the GPU). Use f32 for GPU FFT.
                assert!(
                    matches!(dtype, rlx_ir::DType::F32),
                    "rlx-wgpu Op::Fft: only f32 is supported on the wgpu backend \
                     (the arena is f32-uniform); got {dtype:?}. Run f64/c64 FFT on CPU."
                );
                let use_gpu = rlx_ir::fft::gpu_fft_native_eligible(dtype, meta.n_complex)
                    && meta.n_complex >= 2
                    && !arena.is_sharded();
                let scale = norm.output_scale(meta.n_complex, *inverse) as f32;
                if use_gpu {
                    schedule.push(Step::FftGpu {
                        src_off: (arena.offset(in_id) / 4) as u32,
                        dst_off: (arena.offset(node.id) / 4) as u32,
                        outer: meta.outer as u32,
                        n: meta.n_complex as u32,
                        inverse: if *inverse { 1 } else { 0 },
                        norm_scale: scale,
                    });
                    fft_gpu_steps.push(crate::fft_dispatch::FftGpuResources::new(
                        &dev.device,
                        &arena.buffer,
                    ));
                } else {
                    schedule.push(Step::FftHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        outer: meta.outer as u32,
                        n_complex: meta.n_complex as u32,
                        inverse: *inverse,
                        norm_tag: norm.tag(),
                        dtype_tag: fft_dtype_tag(dtype),
                    });
                }
            }
            Op::FftQ {
                inverse,
                norm,
                scale,
            } => {
                // Host fallback. The arena is f32-*valued*, so the adapter
                // converts rather than reinterpreting; reading these slots as
                // raw i32 yields float bit patterns. The conversion is exact
                // to 2^24 and panics past it rather than dropping low bits.
                let in_id = node.inputs[0];
                let in_shape = graph.node(in_id).shape.clone();
                let meta = rlx_ir::fft::fft_meta(&in_shape);
                schedule.push(Step::FftQHost {
                    src_byte_off: arena.offset(in_id) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: meta.outer as u32,
                    n_complex: meta.n_complex as u32,
                    inverse: *inverse,
                    norm_tag: norm.tag(),
                    scale_tag: scale.tag(),
                });
            }
            Op::WelchPeaks { k, n_segments } => {
                let spec_shape = graph.node(node.inputs[0]).shape.clone();
                let meta = rlx_ir::audio::welch_peaks_meta(&spec_shape, *k, *n_segments)
                    .unwrap_or_else(|e| panic!("Op::WelchPeaks: {e}"));
                let use_gpu =
                    rlx_ir::audio::welch_peaks_gpu_native_eligible(&spec_shape, *k, *n_segments)
                        .unwrap_or(false);
                if use_gpu {
                    let p = WelchPeaksGpuParams {
                        spec_off: (arena.offset(node.inputs[0]) / 4) as u32,
                        dst_off: (arena.offset(node.id) / 4) as u32,
                        welch_batch: meta.welch_batch as u32,
                        n_fft: meta.n_fft as u32,
                        n_segments: meta.n_segments as u32,
                        k: meta.k as u32,
                        n_bins: meta.n_bins as u32,
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::WelchPeaksGpu { params: p });
                    let wk = welch_peaks_gpu_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<WelchPeaksGpuParams>());
                    let bg = bind_op_output_window(&dev.device, wk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                } else {
                    schedule.push(Step::WelchPeaksHost {
                        spec_byte_off: arena.offset(node.inputs[0]) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        welch_batch: meta.welch_batch as u32,
                        n_fft: meta.n_fft as u32,
                        n_segments: meta.n_segments as u32,
                        k: meta.k as u32,
                    });
                }
            }
            Op::LogMel => {
                let spec_shape = graph.node(node.inputs[0]).shape.clone();
                let filt_shape = graph.node(node.inputs[1]).shape.clone();
                let meta = rlx_ir::audio::log_mel_meta(&spec_shape, &filt_shape)
                    .unwrap_or_else(|e| panic!("Op::LogMel: {e}"));
                schedule.push(Step::LogMelHost {
                    spec_byte_off: arena.offset(node.inputs[0]) as u32,
                    filt_byte_off: arena.offset(node.inputs[1]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: meta.outer as u32,
                    n_fft: meta.n_fft as u32,
                    n_bins: meta.n_bins as u32,
                    n_mels: meta.n_mels as u32,
                });
            }
            Op::LogMelBackward => {
                let spec_shape = graph.node(node.inputs[0]).shape.clone();
                let filt_shape = graph.node(node.inputs[1]).shape.clone();
                let meta = rlx_ir::audio::log_mel_meta(&spec_shape, &filt_shape)
                    .unwrap_or_else(|e| panic!("Op::LogMelBackward: {e}"));
                schedule.push(Step::LogMelBackwardHost {
                    spec_byte_off: arena.offset(node.inputs[0]) as u32,
                    filt_byte_off: arena.offset(node.inputs[1]) as u32,
                    dy_byte_off: arena.offset(node.inputs[2]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: meta.outer as u32,
                    n_fft: meta.n_fft as u32,
                    n_bins: meta.n_bins as u32,
                    n_mels: meta.n_mels as u32,
                });
            }
            Op::SelectiveScan { state_size } => {
                if *state_size > 256 {
                    panic!(
                        "rlx-wgpu SelectiveScan: state_size {} exceeds compile-time \
                            cap of 256 (kernel uses fixed-size private array)",
                        state_size
                    );
                }
                let x_id = node.inputs[0];
                let dt_id = node.inputs[1];
                let a_id = node.inputs[2];
                let b_id = node.inputs[3];
                let c_id = node.inputs[4];
                let in_dims = graph.node(x_id).shape.dims();
                let seq = in_dims[1].unwrap_static() as u32;
                let p = SelectiveScanParams {
                    batch: in_dims[0].unwrap_static() as u32,
                    seq,
                    hidden: in_dims[2].unwrap_static() as u32,
                    state_size: *state_size as u32,
                    x_off: (arena.offset(x_id) / 4) as u32,
                    delta_off: (arena.offset(dt_id) / 4) as u32,
                    a_off: (arena.offset(a_id) / 4) as u32,
                    b_off: (arena.offset(b_id) / 4) as u32,
                    c_off: (arena.offset(c_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    // PLAN L1: full-extent stride; safe under
                    // active-extent scaling of params.seq.
                    seq_stride: seq,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                    _p5: 0,
                };
                schedule.push(Step::SelectiveScan { params: p });
                let ssk = selective_scan_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<SelectiveScanParams>());
                let bg = bind_op_output_window(&dev.device, ssk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Mamba2 {
                head_dim,
                state_size,
            } => {
                if *state_size > 256 {
                    panic!(
                        "rlx-wgpu Mamba2: state_size {} exceeds compile-time cap of 256",
                        state_size
                    );
                }
                let x_id = node.inputs[0];
                let in_dims = graph.node(x_id).shape.dims(); // [B,S,H,P]
                let seq = in_dims[1].unwrap_static() as u32;
                let p = Mamba2Params {
                    batch: in_dims[0].unwrap_static() as u32,
                    seq,
                    heads: in_dims[2].unwrap_static() as u32,
                    head_dim: *head_dim as u32,
                    state_size: *state_size as u32,
                    x_off: (arena.offset(x_id) / 4) as u32,
                    dt_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    a_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    b_off: (arena.offset(node.inputs[3]) / 4) as u32,
                    c_off: (arena.offset(node.inputs[4]) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    seq_stride: seq,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                    _p4: 0,
                };
                schedule.push(Step::Mamba2 { params: p });
                let mk = mamba2_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<Mamba2Params>());
                let bg = bind_op_output_window(&dev.device, mk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let x_id = node.inputs[0];
                let in_dims = graph.node(x_id).shape.dims(); // [B,S,In]
                let batch = in_dims[0].unwrap_static() as u32;
                let seq = in_dims[1].unwrap_static() as u32;
                let input_size = in_dims[2].unwrap_static() as u32;
                let hidden = *hidden_size as u32;
                if hidden <= 256 {
                    // One dispatch per (layer, direction); intermediate layer
                    // outputs ping-pong through the in-arena scratch pair. Bit-
                    // for-bit mirror of `execute_gru_f32` (weight packing).
                    let dirs = if *bidirectional { 2u32 } else { 1u32 };
                    let three_h = 3 * hidden;
                    let out_width = dirs * hidden;
                    let layer_elems = batch * seq * out_width;
                    let scratch_w = (rnn_gru_scratch_off / 4) as u32;
                    let dst_w = (arena.offset(node.id) / 4) as u32;
                    let wih_w = (arena.offset(node.inputs[1]) / 4) as u32;
                    let whh_w = (arena.offset(node.inputs[2]) / 4) as u32;
                    let bih_w = (arena.offset(node.inputs[3]) / 4) as u32;
                    let bhh_w = (arena.offset(node.inputs[4]) / 4) as u32;
                    let h0_w = if *carry {
                        (arena.offset(node.inputs[5]) / 4) as u32
                    } else {
                        0
                    };

                    let mut in_l = input_size;
                    let mut wih_cursor = 0u32;
                    let mut in_off = (arena.offset(x_id) / 4) as u32;
                    for l in 0..*num_layers as u32 {
                        let last = l + 1 == *num_layers as u32;
                        let out_off = if last {
                            dst_w
                        } else {
                            scratch_w + (l % 2) * layer_elems
                        };
                        let wih_block = three_h * in_l;
                        for dir in 0..dirs {
                            let ld = l * dirs + dir;
                            let p = GruParams {
                                batch,
                                seq,
                                input_size: in_l,
                                hidden,
                                x_off: in_off,
                                wih_off: wih_w + wih_cursor + dir * wih_block,
                                whh_off: whh_w + ld * three_h * hidden,
                                bih_off: bih_w + ld * three_h,
                                bhh_off: bhh_w + ld * three_h,
                                out_off,
                                seq_stride: seq,
                                h0_off: if *carry {
                                    h0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                out_width,
                                dir_off: dir * hidden,
                                reverse: u32::from(dir == 1),
                                _p5: 0,
                            };
                            schedule.push(Step::Gru { params: p });
                            let gk = gru_kernel(&dev.device);
                            let u = emit_uniform(std::mem::size_of::<GruParams>());
                            let bg = bind_op_output_window(&dev.device, gk, &arena, node.id, &u);
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        wih_cursor += dirs * wih_block;
                        in_l = out_width;
                        in_off = scratch_w + (l % 2) * layer_elems;
                    }
                } else {
                    let h0 = if *carry {
                        arena.offset(node.inputs[5]) as u32
                    } else {
                        0
                    };
                    schedule.push(Step::GruHost {
                        x: arena.offset(x_id) as u32,
                        w_ih: arena.offset(node.inputs[1]) as u32,
                        w_hh: arena.offset(node.inputs[2]) as u32,
                        b_ih: arena.offset(node.inputs[3]) as u32,
                        b_hh: arena.offset(node.inputs[4]) as u32,
                        h0,
                        dst: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        input_size,
                        hidden,
                        num_layers: *num_layers as u32,
                        bidirectional: *bidirectional,
                        carry: *carry,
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
                let x_id = node.inputs[0];
                let in_dims = graph.node(x_id).shape.dims();
                let batch = in_dims[0].unwrap_static() as u32;
                let seq = in_dims[1].unwrap_static() as u32;
                let input_size = in_dims[2].unwrap_static() as u32;
                let hidden = *hidden_size as u32;
                if hidden <= 256 {
                    // One dispatch per (layer, direction); intermediate layer
                    // outputs ping-pong through the in-arena scratch pair. Bit-
                    // for-bit mirror of `execute_rnn_f32` (single merged bias).
                    let dirs = if *bidirectional { 2u32 } else { 1u32 };
                    let out_width = dirs * hidden;
                    let layer_elems = batch * seq * out_width;
                    let scratch_w = (rnn_gru_scratch_off / 4) as u32;
                    let dst_w = (arena.offset(node.id) / 4) as u32;
                    let wih_w = (arena.offset(node.inputs[1]) / 4) as u32;
                    let whh_w = (arena.offset(node.inputs[2]) / 4) as u32;
                    let bias_w = (arena.offset(node.inputs[3]) / 4) as u32;
                    let h0_w = if *carry {
                        (arena.offset(node.inputs[4]) / 4) as u32
                    } else {
                        0
                    };

                    let mut in_l = input_size;
                    let mut wih_cursor = 0u32;
                    let mut in_off = (arena.offset(x_id) / 4) as u32;
                    for l in 0..*num_layers as u32 {
                        let last = l + 1 == *num_layers as u32;
                        let out_off = if last {
                            dst_w
                        } else {
                            scratch_w + (l % 2) * layer_elems
                        };
                        let wih_block = hidden * in_l;
                        for dir in 0..dirs {
                            let ld = l * dirs + dir;
                            let p = RnnParams {
                                batch,
                                seq,
                                input_size: in_l,
                                hidden,
                                x_off: in_off,
                                wih_off: wih_w + wih_cursor + dir * wih_block,
                                whh_off: whh_w + ld * hidden * hidden,
                                bias_off: bias_w + ld * hidden,
                                out_off,
                                seq_stride: seq,
                                relu: u32::from(*relu),
                                h0_off: if *carry {
                                    h0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                out_width,
                                dir_off: dir * hidden,
                                reverse: u32::from(dir == 1),
                            };
                            schedule.push(Step::Rnn { params: p });
                            let rk = rnn_kernel(&dev.device);
                            let u = emit_uniform(std::mem::size_of::<RnnParams>());
                            let bg = bind_op_output_window(&dev.device, rk, &arena, node.id, &u);
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        wih_cursor += dirs * wih_block;
                        in_l = out_width;
                        in_off = scratch_w + (l % 2) * layer_elems;
                    }
                } else {
                    let h0 = if *carry {
                        arena.offset(node.inputs[4]) as u32
                    } else {
                        0
                    };
                    schedule.push(Step::RnnHost {
                        x: arena.offset(x_id) as u32,
                        w_ih: arena.offset(node.inputs[1]) as u32,
                        w_hh: arena.offset(node.inputs[2]) as u32,
                        bias: arena.offset(node.inputs[3]) as u32,
                        h0,
                        dst: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        input_size,
                        hidden,
                        num_layers: *num_layers as u32,
                        bidirectional: *bidirectional,
                        carry: *carry,
                        relu: *relu,
                    });
                }
            }
            Op::GatedDeltaNet {
                state_size,
                carry_state,
                gate_per_channel,
            } => {
                if *state_size > rlx_cpu::gdn::GDN_MAX_STATE {
                    panic!(
                        "rlx-wgpu GatedDeltaNet: state_size {state_size} > {}",
                        rlx_cpu::gdn::GDN_MAX_STATE
                    );
                }
                let q_id = node.inputs[0];
                let k_id = node.inputs[1];
                let v_id = node.inputs[2];
                let g_id = node.inputs[3];
                let beta_id = node.inputs[4];
                let q_shape = &graph.node(q_id).shape;
                let batch = q_shape.dim(0).unwrap_static() as u32;
                let seq = q_shape.dim(1).unwrap_static() as u32;
                let heads = q_shape.dim(2).unwrap_static() as u32;
                let n = *state_size as u32;
                let q_byte = arena.offset(q_id) as u64;
                let k_byte = arena.offset(k_id) as u64;
                let v_byte = arena.offset(v_id) as u64;
                let g_byte = arena.offset(g_id) as u64;
                let beta_byte = arena.offset(beta_id) as u64;
                let dst_byte = arena.offset(node.id) as u64;
                let q_len = arena.len_of(q_id) as u64;
                let k_len = arena.len_of(k_id) as u64;
                let v_len = arena.len_of(v_id) as u64;
                let g_len = arena.len_of(g_id) as u64;
                let beta_len = arena.len_of(beta_id) as u64;
                let dst_len = arena.len_of(node.id) as u64;
                let state_len = (batch as u64) * (heads as u64) * (n as u64) * (n as u64) * 4;
                let mut gdn_ids = vec![q_id, k_id, v_id, g_id, beta_id, node.id];
                let carry_id = if *carry_state {
                    gdn_ids.push(node.inputs[5]);
                    Some(node.inputs[5])
                } else {
                    None
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let colocated = arena_span_bytes(&arena, &gdn_ids) <= max_binding
                    && !arena_span_crosses_shard(&arena, &gdn_ids);
                // Pack working set into the output stripe's stage reserve when
                // Q/K/V/… are split across shards (common on >4 GiB arenas).
                let pack_bytes = q_len
                    + k_len
                    + v_len
                    + g_len
                    + beta_len
                    + dst_len
                    + if *carry_state {
                        arena.len_of(node.inputs[5]) as u64
                    } else {
                        state_len
                    };
                let can_pack = arena.is_sharded()
                    && !colocated
                    && pack_bytes <= crate::buffer::shard_stage_reserve() as u64;
                let use_gpu = !rlx_ir::env::flag("RLX_WGPU_GDN_HOST")
                    && (colocated || can_pack)
                    && (*carry_state || gdn_scratch_off > 0 || arena.is_sharded() || can_pack);

                let (
                    bind_base,
                    bind_size,
                    q_off_w,
                    k_off_w,
                    v_off_w,
                    g_off_w,
                    beta_off_w,
                    state_off_w,
                    out_off_w,
                    packed_out_byte,
                    packed_state_byte,
                ) = if use_gpu && colocated {
                    let (base, size) = arena_window_for_nodes(&dev.device, &arena, &gdn_ids);
                    let reb = base / 4;
                    let state_byte = if let Some(sid) = carry_id {
                        arena.offset(sid) as u64
                    } else if arena.is_sharded() {
                        arena.shard_stage_off(arena.offset(q_id)) as u64
                    } else {
                        gdn_scratch_off as u64
                    };
                    (
                        base,
                        size,
                        (q_byte / 4) - reb,
                        (k_byte / 4) - reb,
                        (v_byte / 4) - reb,
                        (g_byte / 4) - reb,
                        (beta_byte / 4) - reb,
                        (state_byte / 4) - reb,
                        (dst_byte / 4) - reb,
                        None,
                        None,
                    )
                } else if use_gpu && can_pack {
                    // Contiguous pack in the output shard's stage reserve.
                    let stage = arena.shard_stage_off(arena.offset(node.id)) as u64;
                    let shard_base = (arena.offset(node.id) as u64 / arena.shard_size as u64)
                        * arena.shard_size as u64;
                    let (bind_base, bind_size) =
                        arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                    let mut cur = stage;
                    let align = |c: u64| c.div_ceil(256) * 256;
                    let mut place = |cur: &mut u64, src: u64, len: u64| {
                        *cur = align(*cur);
                        let dst = *cur;
                        schedule.push(Step::BufferCopy {
                            src_byte_off: src,
                            dst_byte_off: dst,
                            bytes: len as u32,
                        });
                        *cur = dst + len;
                        dst
                    };
                    let q_s = place(&mut cur, q_byte, q_len);
                    let k_s = place(&mut cur, k_byte, k_len);
                    let v_s = place(&mut cur, v_byte, v_len);
                    let g_s = place(&mut cur, g_byte, g_len);
                    let beta_s = place(&mut cur, beta_byte, beta_len);
                    let out_s = {
                        cur = align(cur);
                        let d = cur;
                        cur = d + dst_len;
                        d
                    };
                    let (state_s, packed_state) = if let Some(sid) = carry_id {
                        let s = place(&mut cur, arena.offset(sid) as u64, arena.len_of(sid) as u64);
                        (s, Some(s))
                    } else {
                        cur = align(cur);
                        let d = cur;
                        cur = d + state_len;
                        (d, None)
                    };
                    assert!(
                        cur <= stage + crate::buffer::shard_stage_reserve() as u64,
                        "rlx-wgpu GDN pack overflowed shard stage reserve"
                    );
                    let _ = shard_base;
                    let reb = bind_base / 4;
                    (
                        bind_base,
                        bind_size,
                        (q_s / 4) - reb,
                        (k_s / 4) - reb,
                        (v_s / 4) - reb,
                        (g_s / 4) - reb,
                        (beta_s / 4) - reb,
                        (state_s / 4) - reb,
                        (out_s / 4) - reb,
                        Some(out_s),
                        packed_state,
                    )
                } else {
                    (0u64, 0u64, 0, 0, 0, 0, 0, 0, 0, None, None)
                };

                let p = GatedDeltaNetParams {
                    batch,
                    seq,
                    heads,
                    state_size: n,
                    q_off: q_off_w as u32,
                    k_off: k_off_w as u32,
                    v_off: v_off_w as u32,
                    g_off: g_off_w as u32,
                    beta_off: beta_off_w as u32,
                    state_off: state_off_w as u32,
                    out_off: out_off_w as u32,
                    use_carry: if *carry_state { 1 } else { 0 },
                    seq_stride: seq,
                    gate_per_channel: if *gate_per_channel { 1 } else { 0 },
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::GatedDeltaNet {
                    params: p,
                    q_byte_off: q_byte,
                    k_byte_off: k_byte,
                    v_byte_off: v_byte,
                    g_byte_off: g_byte,
                    beta_byte_off: beta_byte,
                    state_byte_off: if *carry_state {
                        arena.offset(node.inputs[5]) as u64
                    } else {
                        0
                    },
                    dst_byte_off: dst_byte,
                    use_gpu,
                });
                if use_gpu {
                    let gk = gated_delta_net_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<GatedDeltaNetParams>());
                    let bg = bind_arena_window(&dev.device, gk, &arena, bind_base, bind_size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    if let Some(packed_out) = packed_out_byte {
                        schedule.push(Step::BufferCopy {
                            src_byte_off: packed_out,
                            dst_byte_off: dst_byte,
                            bytes: dst_len as u32,
                        });
                    }
                    // Pack path updates recurrent state in the stage
                    // reserve; write it back to the persistent carry slot
                    // (decode graphs export this across steps).
                    if let (Some(sid), Some(state_src)) = (carry_id, packed_state_byte) {
                        schedule.push(Step::BufferCopy {
                            src_byte_off: state_src,
                            dst_byte_off: arena.offset(sid) as u64,
                            bytes: arena.len_of(sid) as u32,
                        });
                    }
                }
                // Host path: schedule-only (no uniform/bind_group), same as
                // LSTM — otherwise gpu_ui/gpu_bi drift and later steps land
                // on wrong-sized uniforms ("Copy 76 bytes into a 32-byte
                // buffer" on Bonsai-27B hybrid).
            }
            Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                carry,
            } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let batch = x_shape.dim(0).unwrap_static() as u32;
                let seq = x_shape.dim(1).unwrap_static() as u32;
                let input_size = x_shape.dim(2).unwrap_static() as u32;
                let hidden = *hidden_size as u32;
                // `hidden <= 256` is the workgroup-size bound; wider goes to the
                // host `Step::Lstm` below.
                //
                // This was briefly clamped to 32 on Apple adapters: Metal's fast
                // `exp`/`tanh` are not accurate enough for this recurrence, and
                // past hidden 32 the error compounded through the cell state
                // until units collapsed to exactly 0.0. The kernel now uses its
                // own range-reduced `rlx_exp_precise` (see `lstm.wgsl`) instead
                // of relying on the backend's fast transcendentals, so the bound
                // is back to the real limit on every adapter. Checked against an
                // independent f64 reference in
                // `rlx-runtime/tests/lstm_three_way.rs`.
                if hidden <= 256 {
                    // One dispatch per (layer, direction); intermediate layer
                    // outputs ping-pong through the in-arena scratch pair. Bit-
                    // for-bit mirror of `execute_lstm_f32` (gate order i,f,g,o;
                    // single merged bias).
                    let dirs = if *bidirectional { 2u32 } else { 1u32 };
                    let four_h = 4 * hidden;
                    let out_width = dirs * hidden;
                    let layer_elems = batch * seq * out_width;
                    let scratch_w = (rnn_gru_scratch_off / 4) as u32;
                    let dst_w = (arena.offset(node.id) / 4) as u32;
                    let wih_w = (arena.offset(node.inputs[1]) / 4) as u32;
                    let whh_w = (arena.offset(node.inputs[2]) / 4) as u32;
                    let bias_w = (arena.offset(node.inputs[3]) / 4) as u32;
                    let (h0_w, c0_w) = if *carry {
                        (
                            (arena.offset(node.inputs[4]) / 4) as u32,
                            (arena.offset(node.inputs[5]) / 4) as u32,
                        )
                    } else {
                        (0, 0)
                    };

                    let mut in_l = input_size;
                    let mut wih_cursor = 0u32;
                    let mut in_off = (arena.offset(node.inputs[0]) / 4) as u32;
                    for l in 0..*num_layers as u32 {
                        let last = l + 1 == *num_layers as u32;
                        let out_off = if last {
                            dst_w
                        } else {
                            scratch_w + (l % 2) * layer_elems
                        };
                        let wih_block = four_h * in_l;
                        for dir in 0..dirs {
                            let ld = l * dirs + dir;
                            let p = LstmParams {
                                batch,
                                seq,
                                input_size: in_l,
                                hidden,
                                x_off: in_off,
                                wih_off: wih_w + wih_cursor + dir * wih_block,
                                whh_off: whh_w + ld * four_h * hidden,
                                bias_off: bias_w + ld * four_h,
                                out_off,
                                seq_stride: seq,
                                h0_off: if *carry {
                                    h0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                c0_off: if *carry {
                                    c0_w + ld * batch * hidden
                                } else {
                                    0
                                },
                                out_width,
                                dir_off: dir * hidden,
                                reverse: u32::from(dir == 1),
                                carry: u32::from(*carry),
                            };
                            schedule.push(Step::LstmGpu { params: p });
                            let lk = lstm_kernel(&dev.device);
                            let u = emit_uniform(std::mem::size_of::<LstmParams>());
                            let bg = bind_op_output_window(&dev.device, lk, &arena, node.id, &u);
                            uniforms.push(u);
                            bind_groups.push(bg);
                        }
                        wih_cursor += dirs * wih_block;
                        in_l = out_width;
                        in_off = scratch_w + (l % 2) * layer_elems;
                    }
                } else {
                    let (h0, c0) = if *carry {
                        (
                            arena.offset(node.inputs[4]) as u32,
                            arena.offset(node.inputs[5]) as u32,
                        )
                    } else {
                        (0u32, 0u32)
                    };
                    schedule.push(Step::Lstm {
                        x_byte_off: arena.offset(node.inputs[0]) as u32,
                        w_ih_byte_off: arena.offset(node.inputs[1]) as u32,
                        w_hh_byte_off: arena.offset(node.inputs[2]) as u32,
                        bias_byte_off: arena.offset(node.inputs[3]) as u32,
                        h0_byte_off: h0,
                        c0_byte_off: c0,
                        dst_byte_off: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        input_size,
                        hidden,
                        num_layers: *num_layers as u32,
                        bidirectional: *bidirectional,
                        carry: *carry,
                    });
                    // `Step::Lstm` is a host step: BOTH run loops skip it (the
                    // uniform pre-pass `continue`s, the compute pass `break`s), so
                    // it must push NEITHER a uniform NOR a bind_group — otherwise
                    // every later GPU step's `gpu_ui`/`gpu_bi` index is off by one
                    // and a downstream matmul reads a wrong-sized uniform.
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
                let host =
                    wgpu_prefer_structure_host(&arena) || rlx_ir::env::flag("RLX_WGPU_CONV_HOST");
                if !host {
                    // Native: the `conv_transpose3d` gather kernel at depth 1.
                    // A host step mirrors the whole arena both ways per layer
                    // (Kokoro's decoder: ~6 s a run in host transposed convs
                    // and the copies around them, against ~10 ms of GPU work).
                    let in_id = node.inputs[0];
                    let w_id = node.inputs[1];
                    let in_shape = &graph.node(in_id).shape;
                    let out_shape = &node.shape;
                    let ct_win = vec![node.id, in_id, w_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let ct_fits = arena_span_bytes(&arena, &ct_win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &ct_win,
                    );
                    if !ct_fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let w_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        w_id,
                        &mut base,
                        &mut size,
                    );
                    let p3 = Conv3dParams {
                        n: in_shape.dim(0).unwrap_static() as u32,
                        c_in: in_shape.dim(1).unwrap_static() as u32,
                        c_out: out_shape.dim(1).unwrap_static() as u32,
                        d: 1,
                        h: in_shape.dim(2).unwrap_static() as u32,
                        w: in_shape.dim(3).unwrap_static() as u32,
                        d_out: 1,
                        h_out: out_shape.dim(2).unwrap_static() as u32,
                        w_out: out_shape.dim(3).unwrap_static() as u32,
                        kd: 1,
                        kh: kernel_size[0] as u32,
                        kw: kernel_size[1] as u32,
                        sd: 1,
                        sh: stride[0] as u32,
                        sw: stride[1] as u32,
                        pd: 0,
                        ph: padding[0] as u32,
                        pw: padding[1] as u32,
                        dd: 1,
                        dh: dilation[0] as u32,
                        dw: dilation[1] as u32,
                        groups: (*groups).max(1) as u32,
                        in_off,
                        w_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        bias_off: 0,
                        has_bias: 0,
                        act: 0,
                        alpha: 0,
                        split: 0,
                        half: 0,
                        in_prelu: 0,
                        in_alpha: 0,
                        res_max: 0,
                        res_off: 0,
                    };
                    schedule.push(Step::ConvTranspose3d { params: p3 });
                    let sk = conv_transpose3d_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                    continue;
                }
                if !whole_arena_host_ok(&arena, node) {
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let in_shape = &graph.node(node.inputs[0]).shape;
                let out_shape = &node.shape;
                schedule.push(Step::ConvTranspose2d {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    weight_byte_off: arena.offset(node.inputs[1]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    n: in_shape.dim(0).unwrap_static() as u32,
                    c_in: in_shape.dim(1).unwrap_static() as u32,
                    h: in_shape.dim(2).unwrap_static() as u32,
                    w_in: in_shape.dim(3).unwrap_static() as u32,
                    c_out: out_shape.dim(1).unwrap_static() as u32,
                    h_out: out_shape.dim(2).unwrap_static() as u32,
                    w_out: out_shape.dim(3).unwrap_static() as u32,
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sh: stride[0] as u32,
                    sw: stride[1] as u32,
                    ph: padding[0] as u32,
                    pw: padding[1] as u32,
                    dh: dilation[0] as u32,
                    dw: dilation[1] as u32,
                    groups: *groups as u32,
                });
                // Host step: schedule-only, like `MsDeformAttnHost`/`UmapKnnHost`.
                // The uniform/bind_group lanes are indexed by GPU-step count
                // (`gpu_ui`), so host steps must NOT push to them.
            }
            // A rank-5 `FusedConvBiasAct` or `CONV3D_LEAKY` here carries the
            // activation `fold_conv_activation` folded into it; the conv3d
            // shaders apply it in their store.
            op @ (Op::Conv3d { .. } | Op::FusedConvBiasAct { .. } | Op::Custom { .. })
                if crate::unfuse::conv3d_geometry(op).is_some() =>
            {
                let (stride, padding, dilation, groups, act, alpha) =
                    crate::unfuse::conv3d_geometry(op).unwrap();
                let in_prelu = crate::unfuse::conv3d_in_prelu(op);
                // a fourth input: the `max` taken in the store
                let res_id = crate::unfuse::conv3d_max_residual(op).then(|| node.inputs[3]);
                let (stride, padding, dilation, groups) = (&stride, &padding, &dilation, &groups);
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let span: Vec<NodeId> = [node.id, in_id, w_id].into_iter().chain(res_id).collect();
                let acts: Vec<NodeId> = [node.id, in_id].into_iter().chain(res_id).collect();
                let fits = arena_span_bytes(&arena, &span) <= max_binding
                    && !arena_span_crosses_shard(&arena, &acts);
                // a folded `max` reads a third activation in the output's
                // window: past one binding, compile again without the folds
                // (this compile is dropped: nothing of the node is emitted)
                if res_id.is_some() && !fits {
                    FOLDED_HOSTED.with(|f| f.set(true));
                    continue;
                }
                // input and output in different stripes: each its own window
                // (`two_window_kernel`), the weights staged beside the input
                let two = !fits && res_id.is_none() && two_window_ok(&arena, node, &graph);
                if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
                    eprintln!(
                        "[rlx-wgpu] conv3d node {}: fits {fits} two {two} in@{} out@{} sharded {}",
                        node.id.0,
                        arena.offset(in_id),
                        arena.offset(node.id),
                        arena.is_sharded()
                    );
                }
                let win_ids: Vec<NodeId> = if two { vec![in_id, w_id] } else { span.clone() };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if two {
                    // the input's own stripe (the helper above can anchor on
                    // another), its stage reserve taking the weights
                    (base, size) = arena_window_for_nodes(&dev.device, &arena, &[in_id]);
                    arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                } else {
                    arena_expand_bind_window(&arena, &win_ids, &mut base, &mut size, max_binding);
                }
                if !fits && !param_anchor && !two {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let w_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    w_id,
                    &mut base,
                    &mut size,
                );
                let out_win = two.then(|| arena_window_for_nodes(&dev.device, &arena, &[node.id]));
                let in_shape = graph.node(in_id).shape.dims();
                let w_shape = graph.node(w_id).shape.dims();
                // a `CONV3D_ARGMAX` writes `[n, d, h, w]`: its channels are the
                // weight's, its spatial dims the output's last three
                let out_shape = node.shape.dims();
                let argmax = act == crate::unfuse::ARGMAX_ACT;
                // a `CONV3D_TOPK` writes `[n, 2k + 1, d, h, w]`: channels the
                // weight's too
                let topk = act == crate::unfuse::TOPK_ACT;
                let (c_out, out_sp) = if argmax {
                    (w_shape[0], &out_shape[1..4])
                } else if topk {
                    (w_shape[0], &out_shape[2..5])
                } else {
                    (out_shape[1], &out_shape[2..5])
                };
                // A third input is the per-output-channel bias, folded into
                // the conv's store — see `fold_conv_bias_into_conv3d`.
                let (bias_off, has_bias) = match node.inputs.get(2) {
                    Some(&b) => (
                        arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            b,
                            &mut base,
                            &mut size,
                        ),
                        1u32,
                    ),
                    None => (0u32, 0u32),
                };
                // staging the bias may have moved the input's window
                let in_off = if two && arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let res_off = res_id.map(|r| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        r,
                        &mut base,
                        &mut size,
                    )
                });
                let out_off = match out_win {
                    Some((b1, _)) => arena_local_off_f32(&arena, node.id, b1),
                    None => arena_local_off_f32(&arena, node.id, base),
                };
                let p3 = Conv3dParams {
                    n: in_shape[0].unwrap_static() as u32,
                    c_in: in_shape[1].unwrap_static() as u32,
                    c_out: c_out.unwrap_static() as u32,
                    d: in_shape[2].unwrap_static() as u32,
                    h: in_shape[3].unwrap_static() as u32,
                    w: in_shape[4].unwrap_static() as u32,
                    d_out: out_sp[0].unwrap_static() as u32,
                    h_out: out_sp[1].unwrap_static() as u32,
                    w_out: out_sp[2].unwrap_static() as u32,
                    kd: w_shape[2].unwrap_static() as u32,
                    kh: w_shape[3].unwrap_static() as u32,
                    kw: w_shape[4].unwrap_static() as u32,
                    sd: stride[0] as u32,
                    sh: stride[1] as u32,
                    sw: stride[2] as u32,
                    pd: padding[0] as u32,
                    ph: padding[1] as u32,
                    pw: padding[2] as u32,
                    dd: dilation[0] as u32,
                    dh: dilation[1] as u32,
                    dw: dilation[2] as u32,
                    groups: (*groups).max(1) as u32,
                    in_off,
                    w_off,
                    out_off,
                    bias_off,
                    has_bias,
                    act,
                    alpha: alpha.to_bits(),
                    split: two as u32,
                    half: crate::unfuse::is_half(graph.node(in_id)) as u32
                        | (crate::unfuse::is_half(node) as u32) << 1,
                    in_prelu: in_prelu.is_some() as u32,
                    in_alpha: in_prelu.unwrap_or(0.0).to_bits(),
                    res_max: res_off.is_some() as u32,
                    res_off: res_off.unwrap_or(0),
                };
                schedule.push(Step::Conv3d { params: p3 });
                let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                let bg = match out_win {
                    Some((b1, s1)) => {
                        let k = crate::kernels::two_window_kernel(&dev.device, "conv3d_ctile_w4");
                        bind_two_windows(&dev.device, k, &arena, (base, size), (b1, s1), &u)
                    }
                    None => {
                        let ck = conv3d_kernel(&dev.device);
                        bind_arena_window(&dev.device, ck, &arena, base, size, &u)
                    }
                };
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ConvTranspose3d {
                stride,
                padding,
                dilation,
                output_padding: _,
                groups,
            } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let in_shape = &graph.node(in_id).shape;
                let w_shape = &graph.node(w_id).shape;
                let out_shape = &node.shape;
                let n = in_shape.dim(0).unwrap_static() as u32;
                let c_in = in_shape.dim(1).unwrap_static() as u32;
                let d = in_shape.dim(2).unwrap_static() as u32;
                let h = in_shape.dim(3).unwrap_static() as u32;
                let w_in = in_shape.dim(4).unwrap_static() as u32;
                let c_out = out_shape.dim(1).unwrap_static() as u32;
                let d_out = out_shape.dim(2).unwrap_static() as u32;
                let h_out = out_shape.dim(3).unwrap_static() as u32;
                let w_out = out_shape.dim(4).unwrap_static() as u32;
                let kd = w_shape.dim(2).unwrap_static() as u32;
                let kh = w_shape.dim(3).unwrap_static() as u32;
                let kw = w_shape.dim(4).unwrap_static() as u32;
                let sd = stride[0] as u32;
                let sh = stride[1] as u32;
                let sw = stride[2] as u32;
                let pd = padding[0] as u32;
                let ph = padding[1] as u32;
                let pw = padding[2] as u32;
                let dd = dilation[0] as u32;
                let dh = dilation[1] as u32;
                let dw = dilation[2] as u32;
                let groups_u = (*groups).max(1) as u32;

                if (wgpu_prefer_structure_host(&arena) || rlx_ir::env::flag("RLX_WGPU_CONV_HOST"))
                    && !whole_arena_host_ok(&arena, node)
                {
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                } else if wgpu_prefer_structure_host(&arena)
                    || rlx_ir::env::flag("RLX_WGPU_CONV_HOST")
                {
                    schedule.push(Step::ConvTranspose3dHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        weight_byte_off: arena.offset(w_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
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
                        groups: groups_u,
                    });
                } else {
                    let ct_win = vec![node.id, in_id, w_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let ct_fits = arena_span_bytes(&arena, &ct_win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &ct_win,
                    );
                    if !ct_fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let w_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        w_id,
                        &mut base,
                        &mut size,
                    );
                    let p3 = Conv3dParams {
                        n,
                        c_in,
                        c_out,
                        d,
                        h,
                        w: w_in,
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
                        groups: groups_u,
                        in_off,
                        w_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        bias_off: 0,
                        has_bias: 0,
                        act: 0,
                        alpha: 0,
                        split: 0,
                        half: 0,
                        in_prelu: 0,
                        in_alpha: 0,
                        res_max: 0,
                        res_off: 0,
                    };
                    schedule.push(Step::ConvTranspose3d { params: p3 });
                    let sk = conv_transpose3d_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<Conv3dParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            // `GROUP_NORM_ACT` is a group norm carrying the activation that
            // read it (`fold_norm_activation`), applied in its write-back.
            op @ (Op::GroupNorm { .. } | Op::Custom { .. })
                if crate::unfuse::group_norm_act(op).is_some()
                    && (!wgpu_prefer_host_norm(&arena)
                        || two_window_ok(&arena, node, &graph)
                        || same_stripe_ok(&arena, node)) =>
            {
                let (num_groups, eps, act) = crate::unfuse::group_norm_act(op).unwrap();
                let (num_groups, eps) = (&num_groups, &eps);
                // Native WGSL kernel: one workgroup per (batch, group). The
                // host step below mirrors the WHOLE arena per norm, which is
                // ruinous on any graph with more than a couple of them.
                let in_id = node.inputs[0];
                let gamma_id = node.inputs[1];
                let beta_id = node.inputs[2];
                // `[N, C, ...]` of any rank: the kernel only uses `h * w`, so
                // everything after the channel folds into `w`. Reading just
                // dims 2 and 3 normalized a rank-5 volume over its first two
                // spatial axes — wrong values, no error.
                let (n, c, h, w) = group_norm_nchw_dims(&graph.node(in_id).shape);
                let g = (*num_groups).max(1) as u32;

                let gamma_is_param = tensor_is_graph_param(&graph, &param_offsets, gamma_id);
                let gamma_bytes = arena.len_of(gamma_id) as u64;
                let gn_win: Vec<NodeId> = if gamma_is_param && gamma_bytes > arena_stage_cap() {
                    vec![gamma_id, node.id, in_id]
                } else {
                    let mut v = vec![node.id, in_id];
                    if gamma_is_param {
                        v.push(gamma_id);
                        v.push(beta_id);
                    }
                    v
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let gn_fits = arena_span_bytes(&arena, &gn_win) <= max_binding
                    && !arena_span_crosses_shard(&arena, &[node.id, in_id]);
                // input and output in different stripes: the output its own
                // window (`two_window_kernel`)
                let two = !gn_fits && two_window_ok(&arena, node, &graph);
                let gn_win: Vec<NodeId> = if two {
                    gn_win.into_iter().filter(|&i| i != node.id).collect()
                } else {
                    gn_win
                };
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &gn_win,
                );
                if two {
                    (base, size) = arena_window_for_nodes(&dev.device, &arena, &[in_id]);
                    arena_ensure_scratch_for_window(&arena, &mut scratch, base, size);
                }
                if !gn_fits && !param_anchor && !two {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gamma_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    beta_id,
                    &mut base,
                    &mut size,
                );
                // Same stale-offset trap as LayerNorm: staging gamma/beta can
                // relocate or widen `base` after `in_off` was resolved, leaving
                // it pointing into the wrong stripe.
                let in_off = if arena_tensor_in_window(&arena, in_id, base, size) {
                    arena_local_off_f32(&arena, in_id, base)
                } else {
                    in_off
                };
                let gamma_off = if arena_tensor_in_window(&arena, gamma_id, base, size) {
                    arena_local_off_f32(&arena, gamma_id, base)
                } else {
                    gamma_off
                };
                let beta_off = if arena_tensor_in_window(&arena, beta_id, base, size) {
                    arena_local_off_f32(&arena, beta_id, base)
                } else {
                    beta_off
                };
                let out_win = two.then(|| arena_window_for_nodes(&dev.device, &arena, &[node.id]));
                let p = GroupNormParams {
                    groups_total: n * g,
                    group_elems: (c / g) * h * w,
                    in_off,
                    out_off: arena_local_off_f32(&arena, node.id, out_win.map_or(base, |w| w.0)),
                    gamma_off,
                    beta_off,
                    eps_bits: eps.to_bits(),
                    num_groups: g,
                    c,
                    hw: h * w,
                    act: act.map_or(0, |a| activation_op_id(a) + 1),
                    chunks: group_norm_chunks(
                        (c / g) * h * w,
                        arena.offset(in_id),
                        arena.offset(node.id),
                        arena.len_of(node.id),
                    ),
                    split: two as u32,
                    half: crate::unfuse::is_half(graph.node(in_id)) as u32
                        | (crate::unfuse::is_half(node) as u32) << 1,
                };
                schedule.push(Step::GroupNorm { params: p });
                let u = emit_uniform(std::mem::size_of::<GroupNormParams>());
                let bg = match out_win {
                    Some(w1) => {
                        let k = crate::kernels::two_window_kernel(&dev.device, "group_norm");
                        bind_two_windows(&dev.device, k, &arena, (base, size), w1, &u)
                    }
                    None => {
                        let gk = group_norm_kernel(&dev.device);
                        bind_arena_window(&dev.device, gk, &arena, base, size, &u)
                    }
                };
                uniforms.push(u);
                bind_groups.push(bg);
            }
            op @ (Op::GroupNorm { .. } | Op::Custom { .. })
                if crate::unfuse::group_norm_act(op).is_some() =>
            {
                let (num_groups, eps, act) = crate::unfuse::group_norm_act(op).unwrap();
                let (num_groups, eps) = (&num_groups, &eps);
                if rlx_ir::env::flag("RLX_WGPU_STRIPE_VERBOSE") {
                    let at = |id: NodeId| (arena.offset(id), arena.len_of(id));
                    eprintln!(
                        "[rlx-wgpu] host group norm node {}: in {:?} out {:?} gamma {:?} stripe {} reserve {}",
                        node.id.0,
                        at(node.inputs[0]),
                        at(node.id),
                        at(node.inputs[1]),
                        arena.shard_size,
                        crate::buffer::shard_stage_reserve()
                    );
                }
                note_host_reads(&graph, node);
                // `[N, C, ...]`, gamma/beta [c]. Host step (schedule-only).
                let (n, c, h, w) = group_norm_nchw_dims(&graph.node(node.inputs[0]).shape);
                schedule.push(Step::GroupNormHost {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    gamma_byte_off: arena.offset(node.inputs[1]) as u32,
                    beta_byte_off: arena.offset(node.inputs[2]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    n,
                    c,
                    h,
                    w,
                    num_groups: *num_groups as u32,
                    eps: *eps,
                });
                // ... and a folded activation in place on the GPU
                if let Some(a) = act {
                    let (base, size) = arena_window_for_nodes(&dev.device, &arena, &[node.id]);
                    let off = arena_local_off_f32(&arena, node.id, base);
                    schedule.push(Step::Unary {
                        params: UnaryParams {
                            n: elems,
                            in_off: off,
                            out_off: off,
                            op: activation_op_id(a),
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                        },
                        f16_mirror: false,
                    });
                    let u = emit_uniform(std::mem::size_of::<UnaryParams>());
                    let bg = bind_arena_window(&dev.device, uk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::LayerNorm2d { eps } => {
                // NCHW: x [n,c,h,w], gamma/beta [c]. Host step (schedule-only).
                let in_shape = &graph.node(node.inputs[0]).shape;
                schedule.push(Step::LayerNorm2dHost {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    gamma_byte_off: arena.offset(node.inputs[1]) as u32,
                    beta_byte_off: arena.offset(node.inputs[2]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    n: in_shape.dim(0).unwrap_static() as u32,
                    c: in_shape.dim(1).unwrap_static() as u32,
                    h: in_shape.dim(2).unwrap_static() as u32,
                    w: in_shape.dim(3).unwrap_static() as u32,
                    eps: *eps,
                });
            }
            // NCHW nearest 2× upsample, bare or as the single-step
            // TransformRegion the region-marking pass wraps it into.
            Op::ResizeNearest2x | Op::TransformRegion { .. } if is_resize_nearest2x(&node.op) => {
                let in_id = node.inputs[0];
                let in_shape = &graph.node(in_id).shape;
                let n = in_shape.dim(0).unwrap_static() as u32;
                let c = in_shape.dim(1).unwrap_static() as u32;
                let h = in_shape.dim(2).unwrap_static() as u32;
                let w = in_shape.dim(3).unwrap_static() as u32;
                if wgpu_prefer_structure_host(&arena) {
                    schedule.push(Step::ResizeNearest2xHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        n,
                        c,
                        h,
                        w,
                    });
                } else {
                    let win = vec![node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = ResizeNearest2xParams {
                        n_total: n * c * 4 * h * w,
                        planes: n * c,
                        h,
                        w,
                        in_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::ResizeNearest2x { params: p });
                    let sk = resize_nearest2x_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<ResizeNearest2xParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::Reverse { axes } => {
                // Batch-general flip: the GPU kernel for 4-byte elements in one
                // window (see `builtin_gpu_kernels`), else a host step.
                let in_shape = &graph.node(node.inputs[0]).shape;
                let rank = in_shape.rank();
                let dims: Vec<u32> = (0..rank)
                    .map(|i| in_shape.dim(i).unwrap_static() as u32)
                    .collect();
                let mut rev_mask = vec![false; rank];
                for &a in axes {
                    if a < rank {
                        rev_mask[a] = true;
                    }
                }
                if in_shape.dtype().size_bytes() == 4
                    && rank <= crate::builtin_gpu_kernels::REVERSE_MAX_RANK
                    && let Some((base, size)) =
                        builtin_gpu_window(&dev.device, &arena, &[node.id, node.inputs[0]])
                {
                    let rel = |id: NodeId| ((arena.offset(id) as u64 - base) / 4) as u32;
                    let n = node.shape.num_elements().unwrap() as u32;
                    let mask = rev_mask
                        .iter()
                        .enumerate()
                        .fold(0u32, |m, (i, &f)| m | ((f as u32) << i));
                    let mut params = vec![
                        rel(node.id),
                        n,
                        1,
                        0,
                        rel(node.inputs[0]),
                        n,
                        rank as u32,
                        mask,
                    ];
                    params.extend(dims.iter().copied());
                    params.resize(8 + crate::builtin_gpu_kernels::REVERSE_MAX_RANK, 1);
                    push_builtin_gpu_kernel(
                        &dev.device,
                        &arena,
                        crate::builtin_gpu_kernels::REVERSE,
                        &params,
                        n,
                        base,
                        size,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                    );
                    continue;
                }
                schedule.push(Step::ReverseHost {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    dims,
                    rev_mask,
                    elem_bytes: in_shape.dtype().size_bytes() as u32,
                });
            }
            Op::ArgMax { axis, keep_dim: _ } | Op::ArgMin { axis, keep_dim: _ } => {
                // ArgMax/ArgMin. Host step (schedule-only).
                let in_shape = &graph.node(node.inputs[0]).shape;
                let rank = in_shape.rank();
                let outer: usize = (0..*axis)
                    .map(|i| in_shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                let reduced = in_shape.dim(*axis).unwrap_static();
                let inner: usize = (*axis + 1..rank)
                    .map(|i| in_shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                // The GPU kernel when input and output share a window (see
                // `builtin_gpu_kernels`), else a host step.
                if let Some((base, size)) =
                    builtin_gpu_window(&dev.device, &arena, &[node.id, node.inputs[0]])
                {
                    let rel = |id: NodeId| ((arena.offset(id) as u64 - base) / 4) as u32;
                    let n = (outer * inner) as u32;
                    let is_max = matches!(node.op, Op::ArgMax { .. }) as u32;
                    let params = [
                        rel(node.id),
                        n,
                        1,
                        0,
                        rel(node.inputs[0]),
                        (outer * reduced * inner) as u32,
                        outer as u32,
                        reduced as u32,
                        inner as u32,
                        is_max,
                    ];
                    push_builtin_gpu_kernel(
                        &dev.device,
                        &arena,
                        crate::builtin_gpu_kernels::ARGREDUCE,
                        &params,
                        n,
                        base,
                        size,
                        &mut schedule,
                        &mut uniforms,
                        &mut bind_groups,
                    );
                    continue;
                }
                schedule.push(Step::ArgReduceHost {
                    src_byte_off: arena.offset(node.inputs[0]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    outer: outer as u32,
                    reduced: reduced as u32,
                    inner: inner as u32,
                    is_max: matches!(node.op, Op::ArgMax { .. }),
                });
            }
            Op::AxialRope2d {
                end_x,
                end_y,
                head_dim,
                num_heads,
                theta,
                repeat_factor,
            } => {
                let in_id = node.inputs[0];
                let in_shape = &graph.node(in_id).shape;
                let batch = in_shape.dim(0).unwrap_static() as u32;
                let seq = in_shape.dim(1).unwrap_static() as u32;
                let hidden = in_shape.dim(2).unwrap_static() as u32;
                if wgpu_prefer_structure_host(&arena) {
                    schedule.push(Step::AxialRope2dHost {
                        src_byte_off: arena.offset(in_id) as u32,
                        dst_byte_off: arena.offset(node.id) as u32,
                        batch,
                        seq,
                        hidden,
                        end_x: *end_x as u32,
                        end_y: *end_y as u32,
                        head_dim: *head_dim as u32,
                        num_heads: *num_heads as u32,
                        theta: *theta,
                        repeat_factor: *repeat_factor as u32,
                    });
                } else {
                    let win = vec![node.id, in_id];
                    let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                    let fits = arena_span_bytes(&arena, &win) <= max_binding;
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, param_anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &win,
                    );
                    if !fits && !param_anchor {
                        base = arena_bind_window_covering_scratch_if_needed(
                            &arena, base, size, scratch,
                        );
                    }
                    let in_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        in_id,
                        &mut base,
                        &mut size,
                    );
                    let p = AxialRope2dParams {
                        batch,
                        seq,
                        hidden,
                        end_x: *end_x as u32,
                        end_y: *end_y as u32,
                        head_dim: *head_dim as u32,
                        num_heads: *num_heads as u32,
                        repeat_factor: *repeat_factor as u32,
                        theta: *theta,
                        in_off,
                        out_off: arena_local_off_f32(&arena, node.id, base),
                        n_total: batch * seq * hidden,
                    };
                    schedule.push(Step::AxialRope2d { params: p });
                    let sk = axial_rope2d_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<AxialRope2dParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::MaxPool2dBackward {
                kernel_size,
                stride,
                padding,
            } => {
                let x_id = node.inputs[0];
                let dy_id = node.inputs[1];
                let x_shape = &graph.node(x_id).shape;
                let dy_shape = &graph.node(dy_id).shape;
                let mp_win = vec![node.id, x_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let mp_fits = arena_span_bytes(&arena, &mp_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &mp_win,
                );
                if !mp_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let p = MaxPool2dBwdParams {
                    n: x_shape.dim(0).unwrap_static() as u32,
                    c: x_shape.dim(1).unwrap_static() as u32,
                    h: x_shape.dim(2).unwrap_static() as u32,
                    w: x_shape.dim(3).unwrap_static() as u32,
                    h_out: dy_shape.dim(2).unwrap_static() as u32,
                    w_out: dy_shape.dim(3).unwrap_static() as u32,
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sh: stride.first().copied().unwrap_or(1) as u32,
                    sw: stride.get(1).copied().unwrap_or(1) as u32,
                    ph: padding.first().copied().unwrap_or(0) as u32,
                    pw: padding.get(1).copied().unwrap_or(0) as u32,
                    x_off,
                    dy_off,
                    dx_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                };
                schedule.push(Step::MaxPool2dBackward { params: p });
                let sk = maxpool2d_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<MaxPool2dBwdParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            // (and an `UNPOOL_MAX`: the same, maxed with `x` in the store)
            op @ (Op::MaxPool3dBackward { .. } | Op::Custom { .. })
                if crate::unfuse::maxpool3d_backward_geometry(op).is_some() =>
            {
                let (kernel_size, stride, padding, with_max) =
                    crate::unfuse::maxpool3d_backward_geometry(op).unwrap();
                let x_id = node.inputs[0];
                let dy_id = node.inputs[1];
                let x_shape = &graph.node(x_id).shape;
                let dy_shape = &graph.node(dy_id).shape;
                let mp_win = vec![node.id, x_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let mp_fits = arena_span_bytes(&arena, &mp_win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &mp_win,
                );
                if !mp_fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let p = MaxPool3dBwdParams {
                    n: x_shape.dim(0).unwrap_static() as u32,
                    c: x_shape.dim(1).unwrap_static() as u32,
                    d: x_shape.dim(2).unwrap_static() as u32,
                    h: x_shape.dim(3).unwrap_static() as u32,
                    w: x_shape.dim(4).unwrap_static() as u32,
                    d_out: dy_shape.dim(2).unwrap_static() as u32,
                    h_out: dy_shape.dim(3).unwrap_static() as u32,
                    w_out: dy_shape.dim(4).unwrap_static() as u32,
                    kd: kernel_size[0] as u32,
                    kh: kernel_size[1] as u32,
                    kw: kernel_size[2] as u32,
                    sd: stride[0] as u32,
                    sh: stride[1] as u32,
                    sw: stride[2] as u32,
                    pd: padding[0] as u32,
                    ph: padding[1] as u32,
                    pw: padding[2] as u32,
                    x_off,
                    dy_off,
                    dx_off: arena_local_off_f32(&arena, node.id, base),
                    with_max: with_max as u32,
                    _pad1: 0,
                    _pad2: 0,
                    _pad3: 0,
                };
                schedule.push(Step::MaxPool3dBackward { params: p });
                let sk = maxpool3d_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<MaxPool3dBwdParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Conv3dBackwardInput {
                kernel_size: _,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let dy_id = node.inputs[0];
                let w_id = node.inputs[1];
                let dy_shape = &graph.node(dy_id).shape;
                let w_shape = &graph.node(w_id).shape;
                let dx_shape = &node.shape;
                let win = vec![node.id, dy_id, w_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let w_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    w_id,
                    &mut base,
                    &mut size,
                );
                let p = Conv3dBwdInputParams {
                    n: dx_shape.dim(0).unwrap_static() as u32,
                    c_in: dx_shape.dim(1).unwrap_static() as u32,
                    d: dx_shape.dim(2).unwrap_static() as u32,
                    h: dx_shape.dim(3).unwrap_static() as u32,
                    w: dx_shape.dim(4).unwrap_static() as u32,
                    c_out: dy_shape.dim(1).unwrap_static() as u32,
                    d_out: dy_shape.dim(2).unwrap_static() as u32,
                    h_out: dy_shape.dim(3).unwrap_static() as u32,
                    w_out: dy_shape.dim(4).unwrap_static() as u32,
                    kd: w_shape.dim(2).unwrap_static() as u32,
                    kh: w_shape.dim(3).unwrap_static() as u32,
                    kw: w_shape.dim(4).unwrap_static() as u32,
                    sd: stride[0] as u32,
                    sh: stride[1] as u32,
                    sw: stride[2] as u32,
                    pd: padding[0] as u32,
                    ph: padding[1] as u32,
                    pw: padding[2] as u32,
                    dd: dilation[0] as u32,
                    dh: dilation[1] as u32,
                    dw: dilation[2] as u32,
                    groups: (*groups).max(1) as u32,
                    dy_off,
                    w_off,
                    dx_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Conv3dBackwardInput { params: p });
                let sk = conv3d_backward_input_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<Conv3dBwdInputParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Conv3dBackwardWeight {
                kernel_size: _,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let x_id = node.inputs[0];
                let dy_id = node.inputs[1];
                let x_shape = &graph.node(x_id).shape;
                let dy_shape = &graph.node(dy_id).shape;
                let dw_shape = &node.shape;
                let win = vec![node.id, x_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let p = Conv3dBwdWeightParams {
                    n: x_shape.dim(0).unwrap_static() as u32,
                    c_in: x_shape.dim(1).unwrap_static() as u32,
                    d: x_shape.dim(2).unwrap_static() as u32,
                    h: x_shape.dim(3).unwrap_static() as u32,
                    w: x_shape.dim(4).unwrap_static() as u32,
                    c_out: dy_shape.dim(1).unwrap_static() as u32,
                    d_out: dy_shape.dim(2).unwrap_static() as u32,
                    h_out: dy_shape.dim(3).unwrap_static() as u32,
                    w_out: dy_shape.dim(4).unwrap_static() as u32,
                    kd: dw_shape.dim(2).unwrap_static() as u32,
                    kh: dw_shape.dim(3).unwrap_static() as u32,
                    kw: dw_shape.dim(4).unwrap_static() as u32,
                    sd: stride[0] as u32,
                    sh: stride[1] as u32,
                    sw: stride[2] as u32,
                    pd: padding[0] as u32,
                    ph: padding[1] as u32,
                    pw: padding[2] as u32,
                    dd: dilation[0] as u32,
                    dh: dilation[1] as u32,
                    dw: dilation[2] as u32,
                    groups: (*groups).max(1) as u32,
                    x_off,
                    dy_off,
                    dw_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::Conv3dBackwardWeight { params: p });
                let sk = conv3d_backward_weight_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<Conv3dBwdWeightParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::GroupNormBackwardInput { num_groups, eps }
            | Op::GroupNormBackwardGamma { num_groups, eps }
            | Op::GroupNormBackwardBeta { num_groups, eps } => {
                let x_id = node.inputs[0];
                let x_shape = &graph.node(x_id).shape;
                let n = x_shape.dim(0).unwrap_static() as u32;
                let c = x_shape.dim(1).unwrap_static() as u32;
                let h = x_shape.dim(2).unwrap_static() as u32;
                let w = x_shape.dim(3).unwrap_static() as u32;
                let is_input = matches!(node.op, Op::GroupNormBackwardInput { .. });
                let is_gamma = matches!(node.op, Op::GroupNormBackwardGamma { .. });
                let win: Vec<NodeId> = if is_input {
                    vec![
                        node.id,
                        x_id,
                        node.inputs[1],
                        node.inputs[2],
                        node.inputs[3],
                    ]
                } else {
                    // gamma/beta: [x, dy]
                    vec![node.id, x_id, node.inputs[1]]
                };
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let (gamma_off, dy_off) = if is_input {
                    let g_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.inputs[1],
                        &mut base,
                        &mut size,
                    );
                    let _beta_off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.inputs[2],
                        &mut base,
                        &mut size,
                    );
                    let dy = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.inputs[3],
                        &mut base,
                        &mut size,
                    );
                    (g_off, dy)
                } else {
                    let dy = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.inputs[1],
                        &mut base,
                        &mut size,
                    );
                    (0u32, dy)
                };
                let p = GroupNormBwdParams {
                    n,
                    c,
                    h,
                    w,
                    num_groups: (*num_groups).max(1) as u32,
                    eps_bits: eps.to_bits(),
                    x_off,
                    gamma_off,
                    dy_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _p0: 0,
                    _p1: 0,
                };
                let (sk, step) = if is_input {
                    (
                        group_norm_backward_input_kernel(&dev.device),
                        Step::GroupNormBackwardInput { params: p },
                    )
                } else if is_gamma {
                    (
                        group_norm_backward_gamma_kernel(&dev.device),
                        Step::GroupNormBackwardGamma { params: p },
                    )
                } else {
                    (
                        group_norm_backward_beta_kernel(&dev.device),
                        Step::GroupNormBackwardBeta { params: p },
                    )
                };
                schedule.push(step);
                let u = emit_uniform(std::mem::size_of::<GroupNormBwdParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            // ── Native BatchNormInference (`batch_norm_inference.wgsl`) ──
            //
            // wgpu was the only f32-uniform arena backend host-routing these,
            // which costs a readback per BN layer. Operand orders match the
            // Vulkan lowering; the arithmetic matches rlx-cpu (correctly-rounded
            // `1/sqrt`, not `inverseSqrt`).
            Op::BatchNormInference { eps } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x = node.inputs[0];
                let xd = node.shape.dims();
                let channels = xd.last().map_or(1, |d| d.unwrap_static() as u32);
                let n: u32 = xd.iter().map(|d| d.unwrap_static() as u32).product();
                let p = BatchNormInferenceParams {
                    n,
                    count: n / channels.max(1),
                    channels,
                    eps: *eps,
                    src_off: (arena.offset(x) / 4) as u32,
                    gamma_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    beta_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    mean_off: (arena.offset(node.inputs[3]) / 4) as u32,
                    var_off: (arena.offset(node.inputs[4]) / 4) as u32,
                    dy_off: 0,
                    dst_off: (arena.offset(node.id) / 4) as u32,
                    _pad0: 0,
                };
                schedule.push(Step::BatchNormInference {
                    params: p,
                    kernel: BatchNormKernel::Forward,
                    threads: n,
                });
                let sk = batch_norm_inference_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<BatchNormInferenceParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::BatchNormInferenceBackwardInput { eps }
                if arena_binds_whole_at_zero(&dev.device, &arena) =>
            {
                let dy = node.inputs[4];
                let xd = graph.node(dy).shape.dims();
                let channels = xd.last().map_or(1, |d| d.unwrap_static() as u32);
                let n: u32 = xd.iter().map(|d| d.unwrap_static() as u32).product();
                let p = BatchNormInferenceParams {
                    n,
                    count: n / channels.max(1),
                    channels,
                    eps: *eps,
                    src_off: 0,
                    gamma_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    beta_off: 0,
                    mean_off: 0,
                    var_off: (arena.offset(node.inputs[3]) / 4) as u32,
                    dy_off: (arena.offset(dy) / 4) as u32,
                    dst_off: (arena.offset(node.id) / 4) as u32,
                    _pad0: 0,
                };
                schedule.push(Step::BatchNormInference {
                    params: p,
                    kernel: BatchNormKernel::BwdInput,
                    threads: n,
                });
                let sk = batch_norm_inference_bwd_input_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<BatchNormInferenceParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::BatchNormInferenceBackwardGamma { eps }
                if arena_binds_whole_at_zero(&dev.device, &arena) =>
            {
                let x = node.inputs[0];
                let xd = graph.node(x).shape.dims();
                let channels = xd.last().map_or(1, |d| d.unwrap_static() as u32);
                let n: u32 = xd.iter().map(|d| d.unwrap_static() as u32).product();
                let p = BatchNormInferenceParams {
                    n,
                    count: n / channels.max(1),
                    channels,
                    eps: *eps,
                    src_off: (arena.offset(x) / 4) as u32,
                    gamma_off: 0,
                    beta_off: 0,
                    mean_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    var_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    dy_off: (arena.offset(node.inputs[3]) / 4) as u32,
                    dst_off: (arena.offset(node.id) / 4) as u32,
                    _pad0: 0,
                };
                schedule.push(Step::BatchNormInference {
                    params: p,
                    kernel: BatchNormKernel::BwdGamma,
                    threads: channels,
                });
                let sk = batch_norm_inference_bwd_gamma_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<BatchNormInferenceParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::BatchNormInferenceBackwardBeta
                if arena_binds_whole_at_zero(&dev.device, &arena) =>
            {
                let dy = node.inputs[0];
                let xd = graph.node(dy).shape.dims();
                let channels = xd.last().map_or(1, |d| d.unwrap_static() as u32);
                let n: u32 = xd.iter().map(|d| d.unwrap_static() as u32).product();
                let p = BatchNormInferenceParams {
                    n,
                    count: n / channels.max(1),
                    channels,
                    eps: 0.0,
                    src_off: 0,
                    gamma_off: 0,
                    beta_off: 0,
                    mean_off: 0,
                    var_off: 0,
                    dy_off: (arena.offset(dy) / 4) as u32,
                    dst_off: (arena.offset(node.id) / 4) as u32,
                    _pad0: 0,
                };
                schedule.push(Step::BatchNormInference {
                    params: p,
                    kernel: BatchNormKernel::BwdBeta,
                    threads: channels,
                });
                let sk = batch_norm_inference_bwd_beta_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<BatchNormInferenceParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // ── Native INT8 QAT path (`quant_i8.wgsl` / `q_matmul.wgsl`) ──
            //
            // Ported from the Vulkan kernels, with their two bugs already fixed:
            // the affine table is `vec4`-strided (a scalar array in a WGSL
            // uniform has a 16-byte stride) and the packed-i8 writers own a
            // whole word (WGSL has no byte store).
            Op::Quantize {
                axis,
                scales,
                zero_points,
            }
            | Op::Dequantize {
                axis,
                scales,
                zero_points,
            } => {
                let is_quant = matches!(node.op, Op::Quantize { .. });
                let xd = node.shape.dims();
                let dims_usize: Vec<usize> = xd.iter().map(|d| d.unwrap_static()).collect();
                let n = dims_usize.iter().product::<usize>();
                let (chan_dim, inner) = match axis {
                    None => (1usize, n.max(1)),
                    Some(d) => (
                        dims_usize[*d],
                        dims_usize[*d + 1..].iter().product::<usize>().max(1),
                    ),
                };
                // Two reasons to keep the host route: an affine table too wide
                // for the uniform, and an arena that cannot be bound whole at
                // base 0 (these kernels carry ABSOLUTE offsets, which a rebased
                // window would silently misdirect).
                if chan_dim > QUANT_I8_MAX_CHAN || !arena_binds_whole_at_zero(&dev.device, &arena) {
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                } else {
                    let x_id = node.inputs[0];
                    let mut affine = [0u32; 24];
                    for c in 0..chan_dim.min(QUANT_I8_MAX_CHAN) {
                        affine[2 * c] = scales[c].to_bits();
                        affine[2 * c + 1] = zero_points[c] as u32;
                    }
                    // Codes are byte offsets; f32 tensors are element offsets.
                    let (a_off, out_off) = if is_quant {
                        (
                            (arena.offset(x_id) / 4) as u32,
                            arena.offset(node.id) as u32,
                        )
                    } else {
                        (
                            arena.offset(x_id) as u32,
                            (arena.offset(node.id) / 4) as u32,
                        )
                    };
                    let p = QuantI8Params {
                        n: n as u32,
                        chan_dim: chan_dim as u32,
                        inner: inner as u32,
                        a_off,
                        out_off,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                        affine,
                    };
                    // Quantize writes packed bytes: one thread per output WORD.
                    let (kernel, threads) = if is_quant {
                        (QuantI8Kernel::Quantize, (n as u32).div_ceil(4))
                    } else {
                        (QuantI8Kernel::Dequantize, n as u32)
                    };
                    schedule.push(Step::QuantI8 {
                        params: p,
                        kernel,
                        threads,
                    });
                    let sk = if is_quant {
                        quantize_i8_kernel(&dev.device)
                    } else {
                        dequantize_i8_kernel(&dev.device)
                    };
                    let u = emit_uniform(std::mem::size_of::<QuantI8Params>());
                    let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::QMatMul {
                x_zp,
                w_zp,
                out_zp,
                mult,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x_id = node.inputs[0];
                let w_id = node.inputs[1];
                let bias_id = node.inputs[2];
                let xd = graph.node(x_id).shape.dims();
                let od = node.shape.dims();
                let m = xd[0].unwrap_static() as u32;
                let k = xd[1].unwrap_static() as u32;
                let n = od[od.len() - 1].unwrap_static() as u32;
                let p = QMatMulParams {
                    m,
                    k,
                    n,
                    x_off: arena.offset(x_id) as u32,
                    w_off: arena.offset(w_id) as u32,
                    out_off: arena.offset(node.id) as u32,
                    // I32 keeps a full f32-sized slot on this arena and holds
                    // the integer as an f32 value, so this is an element offset.
                    bias_off: (arena.offset(bias_id) / 4) as u32,
                    x_zp: *x_zp,
                    w_zp: *w_zp,
                    out_zp: *out_zp,
                    mult: *mult,
                    _pad0: 0,
                };
                schedule.push(Step::QMatMul {
                    params: p,
                    // One thread per output WORD (four packed i8 results).
                    threads: (m * n).div_ceil(4),
                });
                let sk = q_matmul_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<QMatMulParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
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
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x_id = node.inputs[0];
                let w_id = node.inputs[1];
                let bias_id = node.inputs[2];
                let ind = graph.node(x_id).shape.dims();
                let outd = node.shape.dims();
                let d = |s: &[rlx_ir::Dim], i: usize| s[i].unwrap_static() as u32;
                let total = d(outd, 0) * d(outd, 1) * d(outd, 2) * d(outd, 3);
                let p = QConv2dParams {
                    batch: d(ind, 0),
                    c_in: d(ind, 1),
                    c_out: d(outd, 1),
                    h: d(ind, 2),
                    w: d(ind, 3),
                    h_out: d(outd, 2),
                    w_out: d(outd, 3),
                    kh: kernel_size[0] as u32,
                    kw: kernel_size[1] as u32,
                    sh: stride.first().copied().unwrap_or(1) as u32,
                    sw: stride.get(1).copied().unwrap_or(1) as u32,
                    ph: padding.first().copied().unwrap_or(0) as u32,
                    pw: padding.get(1).copied().unwrap_or(0) as u32,
                    dh: dilation.first().copied().unwrap_or(1) as u32,
                    dw: dilation.get(1).copied().unwrap_or(1) as u32,
                    groups: *groups as u32,
                    x_off: arena.offset(x_id) as u32,
                    w_off: arena.offset(w_id) as u32,
                    out_off: arena.offset(node.id) as u32,
                    bias_off: (arena.offset(bias_id) / 4) as u32,
                    x_zp: *x_zp,
                    w_zp: *w_zp,
                    out_zp: *out_zp,
                    mult: *mult,
                };
                schedule.push(Step::QConv2d {
                    params: p,
                    // One thread per output WORD (four packed i8 results).
                    threads: total.div_ceil(4),
                });
                let sk = q_conv2d_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<QConv2dParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // ── Native general low-precision path (`scaled_lowp.wgsl`) ──
            //
            // These four used to fall through to the generic host route below,
            // even though the *harder* grouped (MoE) variant already had a
            // native decode kernel. That variant is MXFP4-only so none of it was
            // reusable — the dense ops span every `ScaledFormat`, which is why
            // this is a full codec port rather than a rewire.
            //
            // Absolute arena offsets + `bind_op_output_window`, matching the
            // ScaledGroupedMatMul arm below rather than the multi-operand
            // windowing the elementwise ops use.
            Op::ScaledQuantScale {
                format,
                scale_layout,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x_id = node.inputs[0];
                let xs = graph.node(x_id).shape.dims();
                let cols = xs[xs.len() - 1].unwrap_static() as u32;
                let rows = graph.node(x_id).shape.num_elements().unwrap() as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let nblk = if scale_mode == 0 {
                    1
                } else {
                    cols.div_ceil(block.max(1))
                };
                // Per-tensor writes one f32 from thread 0; block modes write one
                // scale BYTE per block, four to a thread (WGSL has no byte store).
                let threads = if scale_mode == 0 {
                    1
                } else {
                    (rows * nblk).div_ceil(4)
                };
                let p = ScaledLowpParams {
                    a_byte_off: (arena.offset(x_id) / 4) as u32,
                    b_byte_off: 0,
                    a_scale_byte_off: arena.offset(node.id) as u32,
                    b_scale_byte_off: 0,
                    out_off: 0,
                    bias_off: 0,
                    m: 0,
                    k: 0,
                    n: 0,
                    rows,
                    cols,
                    a_fmt: format.kernel_id(),
                    b_fmt: 0,
                    scale_mode,
                    block,
                    has_bias: 0,
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::QuantScale,
                    threads,
                });
                let sk = scaled_quant_scale_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScaledQuantize {
                format,
                scale_layout,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let x_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let xs = graph.node(x_id).shape.dims();
                let cols = xs[xs.len() - 1].unwrap_static() as u32;
                let rows = graph.node(x_id).shape.num_elements().unwrap() as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let p = ScaledLowpParams {
                    a_byte_off: (arena.offset(x_id) / 4) as u32,
                    b_byte_off: 0,
                    a_scale_byte_off: arena.offset(scale_id) as u32,
                    b_scale_byte_off: 0,
                    out_off: arena.offset(node.id) as u32,
                    bias_off: 0,
                    m: 0,
                    k: 0,
                    n: 0,
                    rows,
                    cols,
                    a_fmt: format.kernel_id(),
                    b_fmt: 0,
                    scale_mode,
                    block,
                    has_bias: 0,
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::Quantize,
                    // One thread per output WORD (four codes).
                    threads: (rows * cols).div_ceil(4),
                });
                let sk = scaled_quantize_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScaledDequantize {
                format,
                scale_layout,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                let codes_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let cs = graph.node(codes_id).shape.dims();
                let cols = cs[cs.len() - 1].unwrap_static() as u32;
                let rows = graph.node(codes_id).shape.num_elements().unwrap() as u32 / cols.max(1);
                let (scale_mode, block) = scale_layout.mode_block();
                let p = ScaledLowpParams {
                    a_byte_off: arena.offset(codes_id) as u32,
                    b_byte_off: 0,
                    a_scale_byte_off: arena.offset(scale_id) as u32,
                    b_scale_byte_off: 0,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    bias_off: 0,
                    m: 0,
                    k: 0,
                    n: 0,
                    rows,
                    cols,
                    a_fmt: format.kernel_id(),
                    b_fmt: 0,
                    scale_mode,
                    block,
                    has_bias: 0,
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::Dequantize,
                    threads: rows * cols,
                });
                let sk = scaled_dequantize_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScaledMatMul {
                lhs_format,
                rhs_format,
                scale_layout,
                has_bias,
            } if arena_binds_whole_at_zero(&dev.device, &arena) => {
                // TN: lhs [m,k], rhs [n,k] (K-last on both), out [m,n].
                let lhs_id = node.inputs[0];
                let rhs_id = node.inputs[1];
                let ls_id = node.inputs[2];
                let rs_id = node.inputs[3];
                let ld = graph.node(lhs_id).shape.dims();
                let rd = graph.node(rhs_id).shape.dims();
                let m = ld[ld.len() - 2].unwrap_static() as u32;
                let k = ld[ld.len() - 1].unwrap_static() as u32;
                let n = rd[rd.len() - 2].unwrap_static() as u32;
                let (scale_mode, block) = scale_layout.mode_block();
                let bias_off = if *has_bias {
                    (arena.offset(node.inputs[4]) / 4) as u32
                } else {
                    0
                };
                let p = ScaledLowpParams {
                    a_byte_off: arena.offset(lhs_id) as u32,
                    b_byte_off: arena.offset(rhs_id) as u32,
                    a_scale_byte_off: arena.offset(ls_id) as u32,
                    b_scale_byte_off: arena.offset(rs_id) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    bias_off,
                    m,
                    k,
                    n,
                    rows: 0,
                    cols: 0,
                    a_fmt: lhs_format.kernel_id(),
                    b_fmt: rhs_format.kernel_id(),
                    scale_mode,
                    block,
                    has_bias: u32::from(*has_bias),
                };
                schedule.push(Step::ScaledLowp {
                    params: p,
                    kernel: ScaledLowpKernel::MatmulDecode,
                    // 2-D 16x16 tiles; `threads` is unused for this variant.
                    threads: 0,
                });
                let sk = scaled_matmul_decode_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledLowpParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }

            // The op list lives in `crate::supported_ops::routes_to_cpu_host`
            // so the claim and the route can be compared from outside this
            // crate without a GPU — see that function, and
            // `rlx-runtime/tests/host_fallback_never_nops.rs`.
            other if crate::supported_ops::routes_to_cpu_host(other) => {
                schedule.push(Step::HostOp {
                    desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                });
            }
            Op::FftButterflyStage { stage, n_fft } => {
                let state = node.inputs[0];
                let state_shape = &graph.node(state).shape;
                assert_eq!(
                    state_shape.dtype(),
                    rlx_ir::DType::F32,
                    "rlx-wgpu Op::FftButterflyStage requires F32 state"
                );
                let gate = node.inputs[1];
                let rev = node.inputs[2];
                let tw_re = node.inputs[3];
                let tw_im = node.inputs[4];
                let win_ids = [node.id, state, gate, rev, tw_re, tw_im];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let state_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    state,
                    &mut base,
                    &mut size,
                );
                let gate_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gate,
                    &mut base,
                    &mut size,
                );
                let rev_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    rev,
                    &mut base,
                    &mut size,
                );
                let tw_re_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    tw_re,
                    &mut base,
                    &mut size,
                );
                let tw_im_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    tw_im,
                    &mut base,
                    &mut size,
                );
                let out_raw = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let state_off = if arena_tensor_in_window(&arena, state, base, size) {
                    arena_local_off_f32(&arena, state, base)
                } else {
                    state_raw
                };
                let gate_off = if arena_tensor_in_window(&arena, gate, base, size) {
                    arena_local_off_f32(&arena, gate, base)
                } else {
                    gate_raw
                };
                let rev_off = if arena_tensor_in_window(&arena, rev, base, size) {
                    arena_local_off_f32(&arena, rev, base)
                } else {
                    rev_raw
                };
                let tw_re_off = if arena_tensor_in_window(&arena, tw_re, base, size) {
                    arena_local_off_f32(&arena, tw_re, base)
                } else {
                    tw_re_raw
                };
                let tw_im_off = if arena_tensor_in_window(&arena, tw_im, base, size) {
                    arena_local_off_f32(&arena, tw_im, base)
                } else {
                    tw_im_raw
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    out_raw
                };
                let batch = state_shape.dim(0).unwrap_static() as u32;
                let half = *n_fft / 2;
                let p = FftButterflyStageParams {
                    batch,
                    n_fft: *n_fft,
                    stage: *stage,
                    half,
                    state_off,
                    out_off,
                    gate_off,
                    rev_off,
                    tw_re_off,
                    tw_im_off,
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::FftButterflyStage { params: p });
                let u = emit_uniform(std::mem::size_of::<FftButterflyStageParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    fft_butterfly_stage_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            // C64 Wirtinger surface — native WGSL (mirrors CUDA
            // `complex_wirtinger.cu`). Interleaved [re, im] pairs; `n` is the
            // complex-element count (ComplexNormSq output is real F32).
            Op::ComplexNormSq => {
                let src = node.inputs[0];
                if graph.node(src).shape.dtype() != rlx_ir::DType::C64 {
                    panic!(
                        "rlx-wgpu ComplexNormSq: expected C64 input, got {:?}",
                        graph.node(src).shape.dtype()
                    );
                }
                let win_ids = [node.id, src];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let src_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    src,
                    &mut base,
                    &mut size,
                );
                let dst_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let src_off = if arena_tensor_in_window(&arena, src, base, size) {
                    arena_local_off_f32(&arena, src, base)
                } else {
                    src_off
                };
                let dst_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    dst_off
                };
                let p = ComplexWirtingerParams {
                    n: elems,
                    a_off: src_off,
                    b_off: 0,
                    c_off: dst_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::ComplexNormSq { params: p });
                let u = emit_uniform(std::mem::size_of::<ComplexWirtingerParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    complex_norm_sq_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ComplexNormSqBackward => {
                let z = node.inputs[0];
                let g = node.inputs[1];
                if graph.node(z).shape.dtype() != rlx_ir::DType::C64 {
                    panic!(
                        "rlx-wgpu ComplexNormSqBackward: expected C64 z, got {:?}",
                        graph.node(z).shape.dtype()
                    );
                }
                let win_ids = [node.id, z, g];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let z_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    z,
                    &mut base,
                    &mut size,
                );
                let g_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    g,
                    &mut base,
                    &mut size,
                );
                let dz_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let z_off = if arena_tensor_in_window(&arena, z, base, size) {
                    arena_local_off_f32(&arena, z, base)
                } else {
                    z_off
                };
                let g_off = if arena_tensor_in_window(&arena, g, base, size) {
                    arena_local_off_f32(&arena, g, base)
                } else {
                    g_off
                };
                let dz_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    dz_off
                };
                let p = ComplexWirtingerParams {
                    n: elems,
                    a_off: z_off,
                    b_off: g_off,
                    c_off: dz_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::ComplexNormSqBackward { params: p });
                let u = emit_uniform(std::mem::size_of::<ComplexWirtingerParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    complex_norm_sq_backward_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::Conjugate => {
                let src = node.inputs[0];
                if graph.node(src).shape.dtype() != rlx_ir::DType::C64 {
                    panic!(
                        "rlx-wgpu Conjugate: expected C64 input, got {:?}",
                        graph.node(src).shape.dtype()
                    );
                }
                let win_ids = [node.id, src];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let src_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    src,
                    &mut base,
                    &mut size,
                );
                let dst_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    node.id,
                    &mut base,
                    &mut size,
                );
                let src_off = if arena_tensor_in_window(&arena, src, base, size) {
                    arena_local_off_f32(&arena, src, base)
                } else {
                    src_off
                };
                let dst_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    dst_off
                };
                let p = ComplexWirtingerParams {
                    n: elems,
                    a_off: src_off,
                    b_off: 0,
                    c_off: dst_off,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                schedule.push(Step::ConjugateC64 { params: p });
                let u = emit_uniform(std::mem::size_of::<ComplexWirtingerParams>());
                let bg = bind_arena_window(
                    &dev.device,
                    conjugate_c64_kernel(&dev.device),
                    &arena,
                    base,
                    size,
                    &u,
                );
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::DoubleSingle(op) => {
                let dims = |id: NodeId| -> Vec<usize> {
                    graph
                        .node(id)
                        .shape
                        .dims()
                        .iter()
                        .map(|d| d.unwrap_static())
                        .collect()
                };
                let ins: Vec<Vec<usize>> = node.inputs.iter().map(|&i| dims(i)).collect();
                let refs: Vec<&[usize]> = ins.iter().map(|v| v.as_slice()).collect();
                let plan =
                    rlx_ir::double_single::DfPlan::from_pair_shapes(op, &refs, &dims(node.id))
                        .unwrap_or_else(|e| panic!("rlx-wgpu: {e}"));
                let mut win = vec![node.id];
                win.extend(node.inputs.iter().copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut window_off = |id| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        &mut base,
                        &mut size,
                    )
                };
                let a_off = window_off(node.inputs[0]);
                let b_off = node.inputs.get(1).map_or(a_off, |&b| window_off(b));
                let mut p = crate::kernels::DoubleSingleParams::from_plan(op, &plan);
                p.a_off = a_off;
                p.b_off = b_off;
                p.out_off = arena_local_off_f32(&arena, node.id, base);
                schedule.push(Step::DoubleSingle { params: p });
                let sk = crate::kernels::double_single_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<crate::kernels::DoubleSingleParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::RoundToFormat { format, scaling } => {
                use rlx_ir::FormatScaling;
                let in_id = node.inputs[0];
                let (mode, block) = match scaling {
                    FormatScaling::None => (0u32, 1u32),
                    FormatScaling::PerTensor => (1, 1),
                    FormatScaling::Block(b) => (2, *b),
                    FormatScaling::FineBlock(b) => (3, *b),
                };
                let mut win = vec![node.id, in_id];
                win.extend(node.inputs.get(1).copied());
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut window_off = |id| {
                    arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        &mut base,
                        &mut size,
                    )
                };
                let in_off = window_off(in_id);
                let amax_off = node.inputs.get(1).map_or(0, |&a| window_off(a));
                let p = RoundToFormatParams {
                    n: node.shape.num_elements().unwrap() as u32,
                    last_dim: node
                        .shape
                        .dims()
                        .last()
                        .map_or(1, |d| d.unwrap_static())
                        .max(1) as u32,
                    block,
                    mode,
                    man_bits: format.man_bits as i32,
                    emin: format.emin(),
                    emax: format.emax(),
                    max_normal: format.max_normal,
                    in_off,
                    amax_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _pad: 0,
                };
                schedule.push(Step::RoundToFormat { params: p });
                let sk = round_to_format_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<RoundToFormatParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::FakeQuantize {
                bits,
                axis,
                ste: _,
                scale_mode,
            } => {
                use rlx_ir::op::ScaleMode;
                let q_max = match *bits {
                    8 => 127.0f32,
                    4 => 7.0,
                    2 => 1.0,
                    n => panic!("rlx-wgpu FakeQuantize: unsupported bits {n}"),
                };
                // EMA needs mutable running-scale state — keep HostOp.
                if matches!(scale_mode, ScaleMode::EMA { .. }) {
                    schedule.push(Step::HostOp {
                        desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                    });
                    continue;
                }
                let in_id = node.inputs[0];
                // Mirror `rlx_cpu::thunk::ops::quant::quant_layout`.
                let (chan_dim, inner) = match *axis {
                    None => (1usize, node.shape.num_elements().unwrap_or(0).max(1)),
                    Some(d) => {
                        let chan_dim = node.shape.dim(d).unwrap_static();
                        let inner: usize = (d + 1..node.shape.rank())
                            .map(|i| node.shape.dim(i).unwrap_static())
                            .product::<usize>()
                            .max(1);
                        (chan_dim, inner)
                    }
                };
                let n = node.shape.num_elements().unwrap() as u32;
                let chan_dim = chan_dim as u32;
                let inner = inner as u32;

                let mut win = vec![node.id, in_id];
                if matches!(scale_mode, ScaleMode::Fixed) {
                    win.push(node.inputs[1]);
                }
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    in_id,
                    &mut base,
                    &mut size,
                );
                let scale_off = match scale_mode {
                    ScaleMode::Fixed => arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        node.inputs[1],
                        &mut base,
                        &mut size,
                    ),
                    ScaleMode::PerBatch | ScaleMode::EMA { .. } => 0,
                };
                let p = FakeQuantizeParams {
                    n,
                    chan_dim,
                    inner,
                    q_max,
                    in_off,
                    scale_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    _pad: 0,
                };
                let (sk, step) = match scale_mode {
                    ScaleMode::Fixed => (
                        fake_quantize_fixed_kernel(&dev.device),
                        Step::FakeQuantizeFixed { params: p },
                    ),
                    ScaleMode::PerBatch => (
                        fake_quantize_perbatch_kernel(&dev.device),
                        Step::FakeQuantizePerBatch { params: p },
                    ),
                    ScaleMode::EMA { .. } => unreachable!(),
                };
                schedule.push(step);
                let u = emit_uniform(std::mem::size_of::<FakeQuantizeParams>());
                let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            // Core Riemannian / SPD-manifold ops — no WGSL eigen kernel, so
            // they host-fallback to `rlx_cpu::spd` (F64) via a readback of
            // each operand's arena span. See `crate::spd_host`.
            _ if crate::spd_host::is_spd_host(&node.op) => {
                let inputs: Vec<crate::spd_host::SpdInput> = node
                    .inputs
                    .iter()
                    .map(|&id| crate::spd_host::SpdInput {
                        shape: graph.node(id).shape.clone(),
                        byte_off: arena.offset(id),
                    })
                    .collect();
                schedule.push(Step::SpdHost {
                    op: node.op.clone(),
                    inputs,
                    out_shape: node.shape.clone(),
                    out_byte_off: arena.offset(node.id),
                });
            }
            Op::Scan { .. } => {
                // Host fallback (no unified memory): compile the body once,
                // loop it on the CPU against a readback of the arena span.
                schedule.push(Step::ScanHost {
                    desc: rlx_cpu::rlx_scan_host_desc!(graph, node, |id| arena.offset(id)),
                });
            }
            // `Op::While` too: a loop at run time on the host (rlx-cpu's
            // `Thunk::While`), unbounded or not.
            Op::ScanBackward { .. } | Op::ScanBackwardXs { .. } | Op::While { .. } => {
                schedule.push(Step::HostOp {
                    desc: rlx_cpu::rlx_host_op_desc!(graph, node, |id| arena.offset(id)),
                });
            }
            Op::ScatterNd { .. }
            | Op::ScatterElements { .. }
            | Op::GatherNd { .. }
            | Op::GatherElements { .. } => {
                // wgpu arena is f32-uniform: I64 index constants are widened
                // to f32 on upload. Force the f32 index reader — `indices_i64=1`
                // would re-read float bits as i64 (same class of bug as the
                // pre-fix MLX host ScatterNd path that drifted F5 DiT).
                let thunk = rlx_cpu::rlx_indexing_thunk!(graph, node, |id| arena.offset(id))
                    .force_indices_f32();

                let is_scatter =
                    matches!(node.op, Op::ScatterNd { .. } | Op::ScatterElements { .. });
                let data_id = node.inputs[0];
                let idx_id = node.inputs[1];
                // Gathers have no `updates`; reuse `data` so the bind window
                // and the unused offset both stay in range.
                let upd_id = if is_scatter { node.inputs[2] } else { data_id };

                let planned = if rlx_ir::env::flag("RLX_WGPU_INDEXING_HOST") {
                    None
                } else {
                    rlx_gpu_host::indexing_plan::plan_indexing(&thunk)
                };
                // Core WGSL has no f32 atomics, so the WGSL scatters are
                // overwrite-only; an accumulating scatter keeps the host route.
                // CUDA and ROCm take it on-device with `atomicAdd`.
                let planned = planned.filter(|l| {
                    !matches!(
                        l.kind,
                        IndexKind::ScatterElements {
                            reduction: IndexReduction::Add,
                            ..
                        } | IndexKind::ScatterNd {
                            reduction: IndexReduction::Add,
                            ..
                        }
                    )
                });

                let Some(l) = planned else {
                    schedule.push(Step::CpuIndexing { thunk });
                    continue;
                };

                // Bind window over every operand: an absolute offset with an
                // output-only binding is how FusedResidualLN wrote all zeros on
                // F5-scale arenas. All four must land inside one window.
                let win_ids = [node.id, data_id, idx_id, upd_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let mut local_off = |id, base: &mut u64, size: &mut u64| -> u32 {
                    let off = arena_off_in_bind_window(
                        &graph,
                        &param_offsets,
                        &dev.device,
                        &arena,
                        &mut schedule,
                        &mut scratch,
                        id,
                        base,
                        size,
                    );
                    // Staging an operand can widen `base` to the whole stripe;
                    // recompute against the final window (as Expand does).
                    if arena_tensor_in_window(&arena, id, *base, *size) {
                        arena_local_off_f32(&arena, id, *base)
                    } else {
                        off
                    }
                };
                let data_off = local_off(data_id, &mut base, &mut size);
                let idx_off = local_off(idx_id, &mut base, &mut size);
                let upd_off = local_off(upd_id, &mut base, &mut size);
                let dst_off = local_off(node.id, &mut base, &mut size);
                // The window can move under a later operand's staging, so the
                // earlier locals are only final once every operand is placed.
                let data_off = if arena_tensor_in_window(&arena, data_id, base, size) {
                    arena_local_off_f32(&arena, data_id, base)
                } else {
                    data_off
                };
                let idx_off = if arena_tensor_in_window(&arena, idx_id, base, size) {
                    arena_local_off_f32(&arena, idx_id, base)
                } else {
                    idx_off
                };
                let upd_off = if arena_tensor_in_window(&arena, upd_id, base, size) {
                    arena_local_off_f32(&arena, upd_id, base)
                } else {
                    upd_off
                };

                let meta_buf = dev.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rlx-wgpu indexing_nd meta"),
                    size: (l.meta.len() * 4).max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                dev.queue
                    .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&l.meta));
                let meta_idx = meta_buffers.len();
                meta_buffers.push(meta_buf);

                let base_params = IndexingNdParams {
                    n: l.n,
                    data_off,
                    idx_off,
                    upd_off,
                    dst_off,
                    dst_len: l.dst_len,
                    rank: 0,
                    axis: 0,
                    axis_dim: 0,
                    k: 0,
                    slice: 0,
                    tuples_per_batch: 0,
                    batch_stride: 0,
                    reduction: 0,
                    src_len: 0,
                    flags: 0,
                };

                // One dispatch per step, so a scatter emits the prologue first.
                let mut emit = |params: IndexingNdParams, which: IndexingNdKernel| {
                    let k = match which {
                        IndexingNdKernel::GatherNd => gather_nd_kernel(&dev.device),
                        IndexingNdKernel::GatherElements => gather_elements_kernel(&dev.device),
                        IndexingNdKernel::ScatterElements => scatter_elements_kernel(&dev.device),
                        IndexingNdKernel::ScatterNd => scatter_nd_reduce_kernel(&dev.device),
                        IndexingNdKernel::CopySanitize => copy_sanitize_kernel(&dev.device),
                    };
                    let u = emit_uniform(std::mem::size_of::<IndexingNdParams>());
                    let bg = dev.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("rlx-wgpu indexing_nd bg"),
                        layout: &k.bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: arena_bind_buf(&arena, base).0,
                                    offset: arena_bind_buf(&arena, base).1,
                                    size: {
                                        let (b, lg) = arena_bind_buf(&arena, base);
                                        aligned_bind_size(size, lg, b.size())
                                    },
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: u.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: meta_buffers[meta_idx].as_entire_binding(),
                            },
                        ],
                    });
                    schedule.push(Step::IndexingNd {
                        params,
                        kernel: which,
                        meta_idx,
                    });
                    uniforms.push(u);
                    bind_groups.push(bg);
                };

                if let Some(pro) = l.prologue
                    && l.dst_len > 0
                {
                    let mut p = base_params;
                    p.n = l.dst_len;
                    p.src_len = pro.src_len;
                    p.flags = (pro.do_copy & 1) | ((pro.do_sanitize & 1) << 1);
                    emit(p, IndexingNdKernel::CopySanitize);
                }

                let mut p = base_params;
                let which = match l.kind {
                    IndexKind::GatherNd {
                        k,
                        slice,
                        tuples_per_batch,
                        batch_stride,
                    } => {
                        p.k = k;
                        p.slice = slice;
                        p.tuples_per_batch = tuples_per_batch;
                        p.batch_stride = batch_stride;
                        IndexingNdKernel::GatherNd
                    }
                    IndexKind::GatherElements {
                        rank,
                        axis,
                        axis_dim,
                        data_len,
                    } => {
                        p.rank = rank;
                        p.axis = axis;
                        p.axis_dim = axis_dim;
                        // This kernel's bounds guard is against `data`, not `dst`.
                        p.dst_len = data_len;
                        IndexingNdKernel::GatherElements
                    }
                    IndexKind::ScatterElements { rank, axis, .. } => {
                        p.rank = rank;
                        p.axis = axis;
                        IndexingNdKernel::ScatterElements
                    }
                    IndexKind::ScatterNd { k, slice, .. } => {
                        p.k = k;
                        p.slice = slice;
                        IndexingNdKernel::ScatterNd
                    }
                };
                emit(p, which);
            }
            Op::Custom { name, attrs, .. } => match name.as_str() {
                crate::unfuse::STRIDED_BMM => {
                    // Batched matmul reading A / B straight from their base
                    // tensors through strided views (`fold_strided_bmm`).
                    let v = crate::unfuse::StridedBmm::decode(attrs);
                    let (a_id, b_id) = (node.inputs[0], node.inputs[1]);
                    // The node's shape may be the folded output layout; the
                    // matmul dims travel in the attrs.
                    let (batch, m, n) = (v.batch, v.m, v.n);
                    let ids = [node.id, a_id, b_id];
                    let mut scratch = arena.scratch_off as u64;
                    let (mut base, mut size, _anchor) = arena_multi_op_window(
                        &dev.device,
                        &arena,
                        &graph,
                        &param_offsets,
                        &mut schedule,
                        &mut scratch,
                        &ids,
                    );
                    for id in ids {
                        let _ = arena_off_in_bind_window(
                            &graph,
                            &param_offsets,
                            &dev.device,
                            &arena,
                            &mut schedule,
                            &mut scratch,
                            id,
                            &mut base,
                            &mut size,
                        );
                    }
                    for id in ids {
                        assert!(
                            arena_tensor_in_window(&arena, id, base, size),
                            "rlx-wgpu strided_bmm: operand {id:?} outside the bind window"
                        );
                    }
                    let local = |id| arena_local_off_f32(&arena, id, base);
                    let p = MatmulStridedParams {
                        m,
                        k: v.k,
                        n,
                        batch,
                        b2: v.b2,
                        c_off: local(node.id) + v.c[0],
                        c_s0: v.c[1],
                        c_s1: v.c[2],
                        a_off: local(a_id) + v.a[0],
                        a_s0: v.a[1],
                        a_s1: v.a[2],
                        a_sr: v.a[3],
                        a_sc: v.a[4],
                        b_off: local(b_id) + v.b[0],
                        b_s0: v.b[1],
                        b_s1: v.b[2],
                        b_sr: v.b[3],
                        b_sc: v.b[4],
                        c_sr: v.c[3],
                        c_sc: v.c[4],
                    };
                    schedule.push(Step::MatmulStrided { params: p });
                    let sk = crate::kernels::matmul_coop_f32_strided_kernel(&dev.device)
                        .expect("fold_strided_bmm runs only with cooperative matrix");
                    let u = emit_uniform(std::mem::size_of::<MatmulStridedParams>());
                    let bg = bind_arena_window(&dev.device, sk, &arena, base, size, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
                "llada2.group_limited_gate" => {
                    let sig_id = node.inputs[0];
                    let route_id = node.inputs[1];
                    let n_elems = graph.node(sig_id).shape.num_elements().unwrap() as u32;
                    let mut attr_buf = [0u8; 20];
                    let n = attrs.len().min(20);
                    attr_buf[..n].copy_from_slice(&attrs[..n]);
                    // Its step keeps `u32` byte offsets: refuse a parked or >4 GiB operand
                    // rather than read the truncated address.
                    assert!(
                        whole_arena_host_ok(&arena, node),
                        "rlx-wgpu: Llada2GroupLimitedGate cannot address a parked or >4 GiB operand (node {:?})",
                        node.id
                    );
                    schedule.push(Step::Llada2GroupLimitedGate {
                        sig_byte_off: arena.offset(sig_id) as u32,
                        route_byte_off: arena.offset(route_id) as u32,
                        out_byte_off: arena.offset(node.id) as u32,
                        n_elems,
                        attrs: attr_buf,
                    });
                }
                "umap.knn" => {
                    let pw_id = node.inputs[0];
                    let pw_shape = graph.node(pw_id).shape.dims();
                    let n = pw_shape[0].unwrap_static() as u32;
                    let k = if attrs.len() >= 4 {
                        u32::from_le_bytes(attrs[..4].try_into().unwrap())
                    } else {
                        panic!("rlx-wgpu: umap.knn attrs missing k");
                    };
                    let pw_off = arena.offset(pw_id) as u32;
                    let out_off = arena.offset(node.id) as u32;
                    if n as usize >= crate::umap_knn_host::UMAP_KNN_GPU_MIN_N {
                        let p = UmapKnnParams {
                            n,
                            k,
                            pw_off: pw_off / 4,
                            out_off: out_off / 4,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        schedule.push(Step::UmapKnn { params: p });
                        let uk = umap_knn_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<UmapKnnParams>());
                        let bg = bind_op_output_window(&dev.device, uk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    } else {
                        // Its step keeps `u32` byte offsets: refuse a parked or >4 GiB operand
                        // rather than read the truncated address.
                        assert!(
                            whole_arena_host_ok(&arena, node),
                            "rlx-wgpu: UmapKnnHost cannot address a parked or >4 GiB operand (node {:?})",
                            node.id
                        );
                        schedule.push(Step::UmapKnnHost {
                            pairwise_byte_off: pw_off,
                            out_byte_off: out_off,
                            n,
                            k,
                        });
                    }
                }
                "gdino.ms_deform_attn" => {
                    let in_offs: Vec<(u32, u32)> = node
                        .inputs
                        .iter()
                        .map(|&id| {
                            let bytes = graph.node(id).shape.num_elements().unwrap() * 4;
                            (arena.offset(id) as u32, bytes as u32)
                        })
                        .collect();
                    let out_bytes = (node.shape.num_elements().unwrap() * 4) as u32;
                    // Its step keeps `u32` byte offsets: refuse a parked or >4 GiB operand
                    // rather than read the truncated address.
                    assert!(
                        whole_arena_host_ok(&arena, node),
                        "rlx-wgpu: MsDeformAttnHost cannot address a parked or >4 GiB operand (node {:?})",
                        node.id
                    );
                    schedule.push(Step::MsDeformAttnHost {
                        in_offs,
                        out_byte_off: arena.offset(node.id) as u32,
                        out_bytes,
                        attrs: attrs.clone(),
                    });
                }
                n if crate::collective_host::COLLECTIVE_OPS.contains(&n) => {
                    // Host-delegate collective (all_reduce / all_gather /
                    // reduce_scatter / f / g): stage off-GPU and run the
                    // registered rlx-cpu collective kernel.
                    let in_id = node.inputs[0];
                    let in_bytes = (graph.node(in_id).shape.num_elements().unwrap() * 4) as u32;
                    let out_bytes = (node.shape.num_elements().unwrap() * 4) as u32;
                    // Its step keeps `u32` byte offsets: refuse a parked or >4 GiB operand
                    // rather than read the truncated address.
                    assert!(
                        whole_arena_host_ok(&arena, node),
                        "rlx-wgpu: CollectiveHost cannot address a parked or >4 GiB operand (node {:?})",
                        node.id
                    );
                    schedule.push(Step::CollectiveHost {
                        name: n.to_string(),
                        in_byte_off: arena.offset(in_id) as u32,
                        in_bytes,
                        out_byte_off: arena.offset(node.id) as u32,
                        out_bytes,
                        attrs: attrs.clone(),
                    });
                }
                other
                    if crate::wgpu_gpu_custom::has_gpu_kernel(other)
                        && node.inputs.len() <= 8
                        && !std::iter::once(node.id)
                            .chain(node.inputs.iter().copied())
                            .any(|id| crate::buffer::is_weight_off(arena.offset(id))) =>
                {
                    // Raw-GPU custom op: dispatch a real WGSL kernel straight
                    // against the arena buffer (no host roundtrip). Bind a window
                    // covering all operands + a storage params buffer of
                    // window-relative element offsets, mirroring the umap.knn
                    // GPU precedent. Guarded to activation operands / ≤8 inputs;
                    // anything else falls through to the host arm below.
                    let gk = crate::wgpu_gpu_custom::lookup(other).unwrap();
                    let mut ids = vec![node.id];
                    ids.extend(node.inputs.iter().copied());
                    let (base, size) = arena_window_for_nodes(&dev.device, &arena, &ids);
                    let rel = |id: NodeId| ((arena.offset(id) as u64 - base) / 4) as u32;
                    let out_elems = node.shape.num_elements().unwrap() as u32;
                    // params = [out_off, out_len, n_inputs, _pad, (in_off,in_len)*]
                    let mut params: Vec<u32> =
                        vec![rel(node.id), out_elems, node.inputs.len() as u32, 0];
                    for &in_id in &node.inputs {
                        params.push(rel(in_id));
                        params.push(graph.node(in_id).shape.num_elements().unwrap() as u32);
                    }
                    let kernel = crate::wgpu_gpu_custom::get_or_build_pipeline(&dev.device, &*gk);
                    let pbuf = crate::wgpu_gpu_custom::make_params_buffer(&dev.device, &params);
                    let bg =
                        bind_arena_window(&dev.device, kernel.as_ref(), &arena, base, size, &pbuf);
                    let workgroups = gk.workgroups(out_elems);
                    schedule.push(Step::WgpuGpuKernel {
                        name: other.to_string(),
                        workgroups,
                    });
                    uniforms.push(pbuf);
                    bind_groups.push(bg);
                }
                other if crate::custom_host::has_host_kernel(other) => {
                    // Generic host-delegate: any onnx.* op with a registered
                    // rlx-cpu reference kernel but no wgpu shader. Stage the
                    // operands off-GPU (dtype-aware) and run the CPU reference.
                    let in_specs: Vec<(usize, rlx_ir::Shape)> = node
                        .inputs
                        .iter()
                        .map(|&id| (arena.offset(id), graph.node(id).shape.clone()))
                        .collect();
                    schedule.push(Step::CustomHost {
                        name: other.to_string(),
                        in_specs,
                        out_byte_off: arena.offset(node.id),
                        out_shape: node.shape.clone(),
                        attrs: attrs.clone(),
                    });
                }
                other => panic!("rlx-wgpu: unsupported Op::Custom('{other}')"),
            },
            Op::GroupedMatMul => {
                // Inputs: input [M, K], weight [E, K, N], expert_idx [M]
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let idx_id = node.inputs[2];
                // Checked, not trusted: `n` comes off the expert bank while the
                // output slot is sized from `node.shape`, so a bank still in
                // `[E, N, K]` order silently under- or over-writes it.
                let gd = rlx_ir::shape::grouped_matmul_dims(
                    &graph.node(in_id).shape,
                    &graph.node(w_id).shape,
                    Some(&node.shape),
                )
                .unwrap_or_else(|e| panic!("rlx-wgpu: node {:?}: {e}", node.id));
                let (m, k, n, ne) = (gd.m as u32, gd.k as u32, gd.n as u32, gd.num_experts as u32);
                let p = GroupedMatmulParams {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    w_off: (arena.offset(w_id) / 4) as u32,
                    idx_off: (arena.offset(idx_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                };
                schedule.push(Step::GroupedMatmul { params: p });
                let gk = grouped_matmul_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<GroupedMatmulParams>());
                let bg = bind_op_output_window(&dev.device, gk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScaledGroupedMatMul {
                lhs_format,
                rhs_format,
                scale_layout,
                has_bias,
            } => {
                // Native MXFP4 (E2M1) grouped decode-GEMM. The WGSL kernel
                // specializes the FP4 E2M1 codec (the MX default); other
                // ScaledFormats aren't lowered natively on wgpu.
                assert!(
                    *lhs_format == rlx_ir::ScaledFormat::F4E2M1
                        && *rhs_format == rlx_ir::ScaledFormat::F4E2M1,
                    "rlx-wgpu: ScaledGroupedMatMul native path is MXFP4 (F4E2M1) only, got \
                     {lhs_format:?}×{rhs_format:?}"
                );
                // input codes [M,K], weight codes [E,N,K], input_s, weight_s,
                // expert_idx [M], (bias [E,N]).
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let is_id = node.inputs[2];
                let ws_id = node.inputs[3];
                let idx_id = node.inputs[4];
                let in_dims = graph.node(in_id).shape.dims();
                let w_dims = graph.node(w_id).shape.dims();
                let m = in_dims[0].unwrap_static() as u32;
                let k = in_dims[1].unwrap_static() as u32;
                let ne = w_dims[0].unwrap_static() as u32;
                let n = w_dims[w_dims.len() - 2].unwrap_static() as u32;
                let (scale_mode, block) = scale_layout.mode_block();
                let bias_off = if *has_bias {
                    (arena.offset(node.inputs[5]) / 4) as u32
                } else {
                    0
                };
                let p = ScaledGroupedMatmulParams {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    input_byte_off: arena.offset(in_id) as u32,
                    weight_byte_off: arena.offset(w_id) as u32,
                    input_scale_byte_off: arena.offset(is_id) as u32,
                    weight_scale_byte_off: arena.offset(ws_id) as u32,
                    idx_off: (arena.offset(idx_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    bias_off,
                    scale_mode,
                    block,
                    has_bias: u32::from(*has_bias),
                    _pad0: 0,
                    _pad1: 0,
                };
                schedule.push(Step::ScaledGroupedMatmul { params: p });
                let sk = scaled_grouped_matmul_decode_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<ScaledGroupedMatmulParams>());
                let bg = bind_op_output_window(&dev.device, sk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::DequantGroupedMatMul { scheme } => {
                let in_id = node.inputs[0];
                let w_id = node.inputs[1];
                let idx_id = node.inputs[2];
                let in_dims = graph.node(in_id).shape.dims();
                let out_dims = node.shape.dims();
                let m = in_dims[0].unwrap_static() as u32;
                let k = in_dims[1].unwrap_static() as u32;
                let n = out_dims[out_dims.len() - 1].unwrap_static() as u32;
                let block_elems = scheme.gguf_block_size() as usize;
                let block_bytes = scheme.gguf_block_bytes() as usize;
                let slab_bytes = (k as usize * n as usize) / block_elems * block_bytes;
                let total_bytes = graph.node(w_id).shape.num_elements().unwrap();
                let ne = (total_bytes / slab_bytes.max(1)) as u32;
                schedule.push(Step::DequantGroupedMatmulGguf {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    scheme_id: crate::gguf_host::gguf_scheme_id(*scheme),
                    x_byte_off: arena.offset(in_id) as u64,
                    w_byte_off: arena.offset(w_id) as u64,
                    idx_byte_off: arena.offset(idx_id) as u64,
                    out_byte_off: arena.offset(node.id) as u64,
                });
                // Host step (builds its own bind groups): schedule-only, like
                // `GroupNorm`. The uniform/bind_group lanes are indexed by
                // GPU-step count (host steps skipped), so pushing here would
                // shift every later GPU op's lane. Do NOT push.
            }
            Op::DequantGroupedMatMulMlx { scheme } => {
                // 5 inputs: input, w_q, scales, biases, expert_idx.
                let in_id = node.inputs[0];
                let in_dims = graph.node(in_id).shape.dims();
                let out_dims = node.shape.dims();
                let m = in_dims[in_dims.len() - 2].unwrap_static() as u32;
                let k = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let n = out_dims[out_dims.len() - 1].unwrap_static() as u32;
                let ne = graph.node(node.inputs[2]).shape.dims()[0].unwrap_static() as u32;
                schedule.push(Step::DequantGroupedMatmulMlxHost {
                    m,
                    k,
                    n,
                    num_experts: ne,
                    scheme: *scheme,
                    x_byte_off: arena.offset(in_id) as u64,
                    w_byte_off: arena.offset(node.inputs[1]) as u64,
                    scale_byte_off: arena.offset(node.inputs[2]) as u64,
                    zp_byte_off: arena.offset(node.inputs[3]) as u64,
                    idx_byte_off: arena.offset(node.inputs[4]) as u64,
                    out_byte_off: arena.offset(node.id) as u64,
                    scale_bf16: graph.node(node.inputs[2]).shape.dtype() == rlx_ir::DType::BF16,
                });
                // Host step: schedule-only (see the GGUF grouped note above).
            }
            Op::TopK { k } => {
                let in_id = node.inputs[0];
                let in_dims = graph.node(in_id).shape.dims();
                let inner = in_dims.last().unwrap().unwrap_static() as u32;
                let outer: u32 = in_dims[..in_dims.len() - 1]
                    .iter()
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let p = TopKParams {
                    outer,
                    inner,
                    k: *k as u32,
                    in_off: (arena.offset(in_id) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::TopK { params: p });
                let tk = topk_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<TopKParams>());
                let bg = bind_op_output_window(&dev.device, tk, &arena, node.id, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::ScatterAdd { axis } => {
                // Every backend kernel implements the axis-0 form only;
                // `rlx_fusion::LowerScatterAddAxis` rewrites any other axis to
                // transpose/scatter/transpose before lowering. Reaching here with
                // axis != 0 means that pass did not run, and scattering along axis
                // 0 anyway would silently produce the wrong tensor.
                assert_eq!(
                    *axis, 0,
                    "rlx-wgpu: ScatterAdd axis {{axis}} reached the backend; \
                 LowerScatterAddAxis must run first"
                );
                // Inputs: updates [num_updates, trailing], indices [num_updates].
                // Output: [out_dim, trailing]. Implemented as two phases:
                //   1. Zero `out_dim * trailing` slots.
                //   2. CAS-loop atomic-accumulate `num_updates * trailing` updates.
                let upd_id = node.inputs[0];
                let idx_id = node.inputs[1];
                let upd_dims = graph.node(upd_id).shape.dims();
                let out_dims = node.shape.dims();
                let num_updates = upd_dims[0].unwrap_static() as u32;
                let trailing: u32 = upd_dims
                    .iter()
                    .skip(1)
                    .map(|d| d.unwrap_static() as u32)
                    .product::<u32>()
                    .max(1);
                let out_dim = out_dims[0].unwrap_static() as u32;
                let out_total = out_dim * trailing;

                let common = ScatterAddParams {
                    op: 0,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    upd_off: (arena.offset(upd_id) / 4) as u32,
                    idx_off: (arena.offset(idx_id) / 4) as u32,
                    out_total,
                    num_updates,
                    trailing,
                    out_dim,
                };
                let sk = scatter_add_kernel(&dev.device);

                // Phase 0: zero.
                schedule.push(Step::ScatterAdd { params: common });
                let u0 = emit_uniform(std::mem::size_of::<ScatterAddParams>());
                let bg0 = bind_op_output_window(&dev.device, sk, &arena, node.id, &u0);
                uniforms.push(u0);
                bind_groups.push(bg0);

                // Phase 1: accumulate.
                let mut acc = common;
                acc.op = 1;
                schedule.push(Step::ScatterAdd { params: acc });
                let u1 = emit_uniform(std::mem::size_of::<ScatterAddParams>());
                let bg1 = bind_op_output_window(&dev.device, sk, &arena, node.id, &u1);
                uniforms.push(u1);
                bind_groups.push(bg1);
            }
            Op::FusedResidualLN { has_bias, eps } => {
                // Inputs: [x, residual, [bias], gamma, beta].
                let x_id = node.inputs[0];
                let r_id = node.inputs[1];
                let (bias_id, g_id, b_id) = if *has_bias {
                    (node.inputs[2], node.inputs[3], node.inputs[4])
                } else {
                    (x_id, node.inputs[2], node.inputs[3]) // bias unused
                };
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                // Same windowing as FusedResidualRmsNorm: absolute offsets +
                // output-only bind left x/residual/gamma/beta outside the
                // bound shard on F5-scale arenas → LN wrote all zeros and
                // the DiT residual collapsed to near-identity.
                let win_ids = [node.id, x_id, r_id, bias_id, g_id, b_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let residual_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    r_id,
                    &mut base,
                    &mut size,
                );
                let bias_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    bias_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    g_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    b_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_f32(&arena, node.id, base);
                // Recompute locals against the final bind window — staging a
                // cross-shard gamma/beta can widen `base` to the whole stripe
                // and leave earlier offs stale (LN then reads/writes zeros).
                let in_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_f32(&arena, x_id, base)
                } else {
                    in_off
                };
                let residual_off = if arena_tensor_in_window(&arena, r_id, base, size) {
                    arena_local_off_f32(&arena, r_id, base)
                } else {
                    residual_off
                };
                let bias_off = if arena_tensor_in_window(&arena, bias_id, base, size) {
                    arena_local_off_f32(&arena, bias_id, base)
                } else {
                    bias_off
                };
                let gamma_off = if arena_tensor_in_window(&arena, g_id, base, size) {
                    arena_local_off_f32(&arena, g_id, base)
                } else {
                    gamma_off
                };
                let beta_off = if arena_tensor_in_window(&arena, b_id, base, size) {
                    arena_local_off_f32(&arena, b_id, base)
                } else {
                    beta_off
                };
                let out_off = if arena_tensor_in_window(&arena, node.id, base, size) {
                    arena_local_off_f32(&arena, node.id, base)
                } else {
                    out_off
                };
                let p = FusedResidualLnParams {
                    outer,
                    inner,
                    in_off,
                    residual_off,
                    bias_off,
                    gamma_off,
                    beta_off,
                    out_off,
                    eps_bits: eps.to_bits(),
                    has_bias: if *has_bias { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::FusedResidualLn { params: p });
                let frk = fused_residual_ln_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedResidualLnParams>());
                let bg = bind_arena_window(&dev.device, frk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::FusedResidualRmsNorm { has_bias, eps } => {
                let x_id = node.inputs[0];
                let r_id = node.inputs[1];
                let (bias_id, g_id, b_id) = if *has_bias {
                    (node.inputs[2], node.inputs[3], node.inputs[4])
                } else {
                    (x_id, node.inputs[2], node.inputs[3])
                };
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                // This op reads 5 scattered arena slots (input, residual, bias,
                // gamma, beta) and writes the output. Under arena windowing
                // (arena > max_storage_buffer_binding_size) an output-only
                // window with absolute offsets leaves the inputs — and the
                // param gamma/beta near the arena tail — gigabytes outside the
                // bound window, so the shader reads zeros and the norm collapses
                // to a constant. Window over ALL operands with window-local
                // offsets (staging far/param operands into scratch), exactly
                // like the Binary/Fma paths.
                let win_ids = [node.id, x_id, r_id, bias_id, g_id, b_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let residual_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    r_id,
                    &mut base,
                    &mut size,
                );
                let bias_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    bias_id,
                    &mut base,
                    &mut size,
                );
                let gamma_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    g_id,
                    &mut base,
                    &mut size,
                );
                let beta_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    b_id,
                    &mut base,
                    &mut size,
                );
                let p = FusedResidualRmsNormParams {
                    outer,
                    inner,
                    in_off,
                    residual_off,
                    bias_off,
                    gamma_off,
                    beta_off,
                    out_off: arena_local_off_f32(&arena, node.id, base),
                    eps_bits: eps.to_bits(),
                    has_bias: if *has_bias { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                };
                schedule.push(Step::FusedResidualRmsNorm { params: p });
                let frk = fused_residual_rms_norm_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<FusedResidualRmsNormParams>());
                let bg = bind_arena_window(&dev.device, frk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::AdaLayerNorm { norm, eps } => {
                let x_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let shift_id = node.inputs[2];
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let x_dims: Vec<usize> = in_dims.iter().map(|d| d.unwrap_static()).collect();
                let mod_dims: Vec<usize> = graph
                    .node(scale_id)
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .collect();
                let lead_pack = ada_modulation_lead_pack(&x_dims, &mod_dims);
                let win_ids = [node.id, x_id, scale_id, shift_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let in_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let scale_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    scale_id,
                    &mut base,
                    &mut size,
                );
                let shift_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    shift_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_f32(&arena, node.id, base);
                let in_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_f32(&arena, x_id, base)
                } else {
                    in_off
                };
                let scale_off = if arena_tensor_in_window(&arena, scale_id, base, size) {
                    arena_local_off_f32(&arena, scale_id, base)
                } else {
                    scale_off
                };
                let shift_off = if arena_tensor_in_window(&arena, shift_id, base, size) {
                    arena_local_off_f32(&arena, shift_id, base)
                } else {
                    shift_off
                };
                let p = AdaLayerNormParams {
                    outer,
                    inner,
                    in_off,
                    scale_off,
                    shift_off,
                    out_off,
                    eps_bits: eps.to_bits(),
                    layer_norm: u32::from(matches!(norm, AdaNormKind::LayerNorm)),
                    lead_pack: lead_pack_uniform(lead_pack),
                };
                schedule.push(Step::AdaLayerNorm { params: p });
                let ak = ada_layer_norm_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<AdaLayerNormParams>());
                let bg = bind_arena_window(&dev.device, ak, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::GatedResidual => {
                let x_id = node.inputs[0];
                let y_id = node.inputs[1];
                let gate_id = node.inputs[2];
                let in_dims = node.shape.dims();
                let inner = in_dims[in_dims.len() - 1].unwrap_static() as u32;
                let total: u32 = in_dims.iter().map(|d| d.unwrap_static() as u32).product();
                let outer = total / inner.max(1);
                let x_dims: Vec<usize> = in_dims.iter().map(|d| d.unwrap_static()).collect();
                let gate_dims: Vec<usize> = graph
                    .node(gate_id)
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .collect();
                let lead_pack = ada_modulation_lead_pack(&x_dims, &gate_dims);
                let win_ids = [node.id, x_id, y_id, gate_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let y_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    y_id,
                    &mut base,
                    &mut size,
                );
                let gate_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gate_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_f32(&arena, node.id, base);
                let x_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_f32(&arena, x_id, base)
                } else {
                    x_off
                };
                let y_off = if arena_tensor_in_window(&arena, y_id, base, size) {
                    arena_local_off_f32(&arena, y_id, base)
                } else {
                    y_off
                };
                let gate_off = if arena_tensor_in_window(&arena, gate_id, base, size) {
                    arena_local_off_f32(&arena, gate_id, base)
                } else {
                    gate_off
                };
                let p = GatedResidualParams {
                    outer,
                    inner,
                    x_off,
                    y_off,
                    gate_off,
                    out_off,
                    _pre0: 0,
                    _pre1: 0,
                    lead_pack: lead_pack_uniform(lead_pack),
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                    _pad3: 0,
                };
                schedule.push(Step::GatedResidual { params: p });
                let gk = gated_residual_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<GatedResidualParams>());
                let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::AdaLayerNormBackward { norm, eps } => {
                let x_id = node.inputs[0];
                let scale_id = node.inputs[1];
                let shift_id = node.inputs[2];
                let dy_id = node.inputs[3];
                let in_dims = graph.node(x_id).shape.dims();
                let inner = in_dims.last().unwrap().unwrap_static() as u32;
                let x_dims: Vec<usize> = in_dims.iter().map(|d| d.unwrap_static()).collect();
                let mod_dims: Vec<usize> = graph
                    .node(scale_id)
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .collect();
                let (mod_rows, seq_per_mod) = ada_modulation_launch(&x_dims, &mod_dims);
                let win_ids = [node.id, x_id, scale_id, shift_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let x_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    x_id,
                    &mut base,
                    &mut size,
                );
                let scale_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    scale_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_f32(&arena, node.id, base);
                let x_off = if arena_tensor_in_window(&arena, x_id, base, size) {
                    arena_local_off_f32(&arena, x_id, base)
                } else {
                    x_off
                };
                let scale_off = if arena_tensor_in_window(&arena, scale_id, base, size) {
                    arena_local_off_f32(&arena, scale_id, base)
                } else {
                    scale_off
                };
                let dy_off = if arena_tensor_in_window(&arena, dy_id, base, size) {
                    arena_local_off_f32(&arena, dy_id, base)
                } else {
                    dy_off
                };
                let p = AdaLayerNormBackwardParams {
                    mod_rows,
                    seq_per_mod,
                    inner,
                    x_off,
                    scale_off,
                    dy_off,
                    out_off,
                    eps_bits: eps.to_bits(),
                    layer_norm: u32::from(matches!(norm, AdaNormKind::LayerNorm)),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                schedule.push(Step::AdaLayerNormBackward { params: p });
                let ak = ada_layer_norm_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<AdaLayerNormBackwardParams>());
                let bg = bind_arena_window(&dev.device, ak, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::GatedResidualBackward => {
                let x_id = node.inputs[0];
                let y_id = node.inputs[1];
                let gate_id = node.inputs[2];
                let dy_id = node.inputs[3];
                let in_dims = graph.node(x_id).shape.dims();
                let inner = in_dims.last().unwrap().unwrap_static() as u32;
                let x_dims: Vec<usize> = in_dims.iter().map(|d| d.unwrap_static()).collect();
                let gate_dims: Vec<usize> = graph
                    .node(gate_id)
                    .shape
                    .dims()
                    .iter()
                    .map(|d| d.unwrap_static())
                    .collect();
                let (mod_rows, seq_per_mod) = ada_modulation_launch(&x_dims, &gate_dims);
                let win_ids = [node.id, x_id, y_id, gate_id, dy_id];
                let max_binding = dev.device.limits().max_storage_buffer_binding_size;
                let fits = arena_span_bytes(&arena, &win_ids) <= max_binding;
                let mut scratch = arena.scratch_off as u64;
                let (mut base, mut size, param_anchor) = arena_multi_op_window(
                    &dev.device,
                    &arena,
                    &graph,
                    &param_offsets,
                    &mut schedule,
                    &mut scratch,
                    &win_ids,
                );
                if !fits && !param_anchor {
                    base =
                        arena_bind_window_covering_scratch_if_needed(&arena, base, size, scratch);
                }
                let y_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    y_id,
                    &mut base,
                    &mut size,
                );
                let gate_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    gate_id,
                    &mut base,
                    &mut size,
                );
                let dy_off = arena_off_in_bind_window(
                    &graph,
                    &param_offsets,
                    &dev.device,
                    &arena,
                    &mut schedule,
                    &mut scratch,
                    dy_id,
                    &mut base,
                    &mut size,
                );
                let out_off = arena_local_off_f32(&arena, node.id, base);
                let y_off = if arena_tensor_in_window(&arena, y_id, base, size) {
                    arena_local_off_f32(&arena, y_id, base)
                } else {
                    y_off
                };
                let gate_off = if arena_tensor_in_window(&arena, gate_id, base, size) {
                    arena_local_off_f32(&arena, gate_id, base)
                } else {
                    gate_off
                };
                let dy_off = if arena_tensor_in_window(&arena, dy_id, base, size) {
                    arena_local_off_f32(&arena, dy_id, base)
                } else {
                    dy_off
                };
                let p = GatedResidualBackwardParams {
                    mod_rows,
                    seq_per_mod,
                    inner,
                    y_off,
                    gate_off,
                    dy_off,
                    out_off,
                    _p0: 0,
                };
                schedule.push(Step::GatedResidualBackward { params: p });
                let gk = gated_residual_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<GatedResidualBackwardParams>());
                let bg = bind_arena_window(&dev.device, gk, &arena, base, size, &u);
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::DequantMatMul { scheme } => {
                use rlx_ir::QuantScheme;
                let x_id = node.inputs[0];
                let w_id = node.inputs[1];
                // Rank-agnostic GEMM dims: `n` = last output dim, `m` = the
                // product of the leading output dims (e.g. batch·seq), `k` =
                // last input dim. A 2D-only `out_dims[1]` read collapses a 3D
                // decode output `[1, 1, hidden]` to `n = 1` (the seq axis),
                // which then mis-sizes the weight window. Mirrors
                // `gguf_gpu::dequant_gguf_scratch_bytes`.
                let out_total = node.shape.num_elements().unwrap_or(0) as u32;
                let n = node.shape.dim(node.shape.rank() - 1).unwrap_static() as u32;
                let m = out_total / n.max(1);
                let x_total = graph.node(x_id).shape.num_elements().unwrap_or(0) as u32;
                let k = x_total / m.max(1);
                if scheme.is_gguf() {
                    schedule.push(Step::DequantMatmulGguf {
                        m,
                        k,
                        n,
                        scheme_id: crate::gguf_host::gguf_scheme_id(*scheme),
                        x_byte_off: arena.offset(x_id) as u64,
                        w_byte_off: arena.offset(w_id) as u64,
                        out_byte_off: arena.offset(node.id) as u64,
                    });
                    // Host step (`run_dequant_matmul_gguf_gpu` builds its own
                    // bind groups): schedule-only, like `GroupNorm`. The
                    // uniform/bind_group lanes are indexed by GPU-step count
                    // (`gpu_ui`/`gpu_bi`, host steps skipped), so pushing here
                    // would shift every later GPU op's lane — fatal in the
                    // packed decode graph where GGUF ops interleave with
                    // RmsNorm/RoPE/Attention/SwiGLU. Do NOT push.
                } else if matches!(
                    scheme,
                    QuantScheme::Int8Block { .. } | QuantScheme::Int8BlockAsym { .. }
                ) && (crate::device::coop_discrete_backend()
                    // The GPU kernel below takes `u32` f32-word offsets; a
                    // parked weight's tagged offset (or one past 16 GiB)
                    // truncated to an unrelated arena address and the matmul
                    // read garbage — zeros for KittenTTS's predictor once its
                    // arena outgrew the binding limit. The host step takes u64
                    // offsets and resolves the weight buffer.
                    || node.inputs.iter().chain(std::iter::once(&node.id)).any(|&id| {
                        let off = arena.offset(id);
                        crate::buffer::is_weight_off(off) || off / 4 > u32::MAX as usize
                    }))
                {
                    // Discrete Vulkan/DX12: SPIR-V Int8 dequant is wrong on
                    // NVIDIA (Kitten NSF mush). Host like rlx-vulkan non-GGUF.
                    // Metal wgpu keeps the GPU kernel below.
                    let (block_size, is_asymmetric) = match scheme {
                        QuantScheme::Int8Block { block_size } => (*block_size, false),
                        QuantScheme::Int8BlockAsym { block_size } => (*block_size, true),
                        _ => unreachable!(),
                    };
                    let scale_id = node.inputs[2];
                    let zp_id = node.inputs[3];
                    schedule.push(Step::DequantMatmulInt8Host {
                        m,
                        k,
                        n,
                        block_size,
                        is_asymmetric,
                        x_byte_off: arena.offset(x_id) as u64,
                        w_byte_off: arena.offset(w_id) as u64,
                        scale_byte_off: arena.offset(scale_id) as u64,
                        zp_byte_off: arena.offset(zp_id) as u64,
                        out_byte_off: arena.offset(node.id) as u64,
                    });
                } else if let Some((kind, bits, group_size)) = scheme.mlx_gpu_launch() {
                    let scale_id = node.inputs[2];
                    let zp_id = node.inputs[3];
                    // The GPU WGSL kernel binds the packed weight as a storage
                    // buffer. A weight parked in the separate `weight_buffer`
                    // (only large models — >~1 GiB — spill there) is read wrong
                    // at large offsets: a driver-level defect (zeros past a
                    // fuzzy ~2-3 GiB cliff, exhaustively ruled non-binding in the
                    // llama-lm-head investigation). Host those — correct and
                    // proven — while small models keep their in-arena GPU path.
                    // Also host anything genuinely past the binding limit
                    // (discrete Vulkan/DX12, where max_bind is 2 GiB).
                    let max_bind = dev.device.limits().max_storage_buffer_binding_size as usize;
                    let w_off_tagged = arena.offset(w_id);
                    let weight_host = crate::buffer::is_weight_off(w_off_tagged)
                        || crate::buffer::raw_weight_off(w_off_tagged) >= max_bind;
                    if rlx_gpu_host::mlx_dequant_gpu_disabled() || weight_host {
                        schedule.push(Step::DequantMatmulMlxHost {
                            m,
                            k,
                            n,
                            scheme: *scheme,
                            x_byte_off: arena.offset(x_id) as u64,
                            w_byte_off: arena.offset(w_id) as u64,
                            scale_byte_off: arena.offset(scale_id) as u64,
                            zp_byte_off: arena.offset(zp_id) as u64,
                            out_byte_off: arena.offset(node.id) as u64,
                        });
                    } else {
                        let p = DequantMatmulMlxParams {
                            m,
                            k,
                            n,
                            kind,
                            bits,
                            group_size,
                            x_byte_off: arena.offset(x_id) as u32,
                            w_byte_off: arena.offset(w_id) as u32,
                            scale_byte_off: arena.offset(scale_id) as u32,
                            zp_byte_off: arena.offset(zp_id) as u32,
                            out_byte_off: arena.offset(node.id) as u32,
                            _pad: 0,
                        };
                        schedule.push(Step::DequantMatmulMlx { params: p });
                        let dk = dequant_matmul_mlx_kernel(&dev.device);
                        let u = emit_uniform(std::mem::size_of::<DequantMatmulMlxParams>());
                        let bg = bind_op_output_window(&dev.device, dk, &arena, node.id, &u);
                        uniforms.push(u);
                        bind_groups.push(bg);
                    }
                } else {
                    let (block_size, scheme_id) = match scheme {
                        QuantScheme::Int8Block { block_size } => (*block_size, 0u32),
                        QuantScheme::Int8BlockAsym { block_size } => (*block_size, 1u32),
                        QuantScheme::Int4Block { block_size } => (*block_size, 2u32),
                        QuantScheme::Fp8E4m3 => (1, 3u32),
                        QuantScheme::Fp8E5m2 => (1, 4u32),
                        QuantScheme::Nvfp4Block => (rlx_ir::NVFP4_GROUP_SIZE as u32, 5u32),
                        other => panic!("rlx-wgpu DequantMatMul: unsupported scheme {other:?}"),
                    };
                    let scale_id = node.inputs[2];
                    let zp_id = node.inputs[3];
                    let p = DequantMatmulParams {
                        m,
                        k,
                        n,
                        block_size,
                        scheme_id,
                        x_off: (arena.offset(x_id) / 4) as u32,
                        w_off: (arena.offset(w_id) / 4) as u32,
                        scale_off: (arena.offset(scale_id) / 4) as u32,
                        zp_off: (arena.offset(zp_id) / 4) as u32,
                        out_off: (arena.offset(node.id) / 4) as u32,
                        _p0: 0,
                        _p1: 0,
                    };
                    schedule.push(Step::DequantMatmul { params: p });
                    let dk = dequant_matmul_kernel(&dev.device);
                    let u = emit_uniform(std::mem::size_of::<DequantMatmulParams>());
                    let bg = bind_op_output_window(&dev.device, dk, &arena, node.id, &u);
                    uniforms.push(u);
                    bind_groups.push(bg);
                }
            }
            Op::RmsNormBackwardInput { eps, .. }
            | Op::RmsNormBackwardGamma { eps, .. }
            | Op::RmsNormBackwardBeta { eps, .. } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static() as u32;
                let rows = (x_shape.num_elements().unwrap() / h.max(1) as usize) as u32;
                let foff = |i: usize| (arena.offset(node.inputs[i]) / 4) as u32;
                let wrt = match &node.op {
                    Op::RmsNormBackwardInput { .. } => 0u32,
                    Op::RmsNormBackwardGamma { .. } => 1u32,
                    Op::RmsNormBackwardBeta { .. } => 2u32,
                    _ => unreachable!(),
                };
                let p = RmsNormBwdParams {
                    outer: rows,
                    inner: h,
                    x_off: foff(0),
                    gamma_off: foff(1),
                    beta_off: foff(2),
                    dy_off: foff(3),
                    out_off: (arena.offset(node.id) / 4) as u32,
                    eps_bits: eps.to_bits(),
                    wrt,
                };
                let rk = if wrt == 0 {
                    rms_norm_backward_kernel(&dev.device)
                } else {
                    rms_norm_backward_param_kernel(&dev.device)
                };
                let u = emit_uniform(std::mem::size_of::<RmsNormBwdParams>());
                let bg = bind_op_output_window(&dev.device, rk, &arena, node.id, &u);
                match &node.op {
                    Op::RmsNormBackwardInput { .. } => {
                        schedule.push(Step::RmsNormBackwardInput { params: p });
                    }
                    Op::RmsNormBackwardGamma { .. } => {
                        schedule.push(Step::RmsNormBackwardGamma { params: p });
                    }
                    Op::RmsNormBackwardBeta { .. } => {
                        schedule.push(Step::RmsNormBackwardBeta { params: p });
                    }
                    _ => unreachable!(),
                }
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::LayerNormBackwardInput { eps, .. } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static() as u32;
                let rows = (x_shape.num_elements().unwrap() / h.max(1) as usize) as u32;
                let p = LayerNormBwdParams {
                    outer: rows,
                    inner: h,
                    x_off: (arena.offset(node.inputs[0]) / 4) as u32,
                    gamma_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    dy_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    eps_bits: eps.to_bits(),
                    scratch_off: 0,
                };
                let rk = layer_norm_backward_input_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<LayerNormBwdParams>());
                let bg = bind_op_output_window(&dev.device, rk, &arena, node.id, &u);
                schedule.push(Step::LayerNormBackwardInput { params: p });
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::LayerNormBackwardGamma { eps, .. } => {
                // Inputs: [x, dy] — gamma_off is unused for this op.
                // Emit two steps: a multi-workgroup partial that
                // writes per-chunk dgamma to the tail scratch zone,
                // and a single-workgroup reduce that sums chunks
                // into the final dgamma slot.
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static() as u32;
                let rows = (x_shape.num_elements().unwrap() / h.max(1) as usize) as u32;
                const ROWS_PER_WG: u32 = 16;
                let num_workgroups = rows.div_ceil(ROWS_PER_WG.max(1));
                let scratch_off_words = (arena.scratch_off / 4) as u32;
                let partial_params = LayerNormBwdParams {
                    outer: rows,
                    inner: h,
                    x_off: (arena.offset(node.inputs[0]) / 4) as u32,
                    gamma_off: 0,
                    dy_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    out_off: 0, // unused by the partial kernel
                    eps_bits: eps.to_bits(),
                    scratch_off: scratch_off_words,
                };
                let reduce_params = LayerNormBwdParams {
                    // `outer` for the reduce kernel carries the
                    // number of partial chunks we just emitted.
                    outer: num_workgroups,
                    inner: h,
                    x_off: 0,
                    gamma_off: 0,
                    dy_off: 0,
                    out_off: (arena.offset(node.id) / 4) as u32,
                    eps_bits: eps.to_bits(),
                    scratch_off: scratch_off_words,
                };
                let p_k = layer_norm_backward_gamma_partial_kernel(&dev.device);
                let r_k = layer_norm_backward_gamma_reduce_kernel(&dev.device);
                let p_u = emit_uniform(std::mem::size_of::<LayerNormBwdParams>());
                let r_u = emit_uniform(std::mem::size_of::<LayerNormBwdParams>());
                let p_bg = bind_op_output_window(&dev.device, p_k, &arena, node.id, &p_u);
                let r_bg = bind_op_output_window(&dev.device, r_k, &arena, node.id, &r_u);
                schedule.push(Step::LayerNormBackwardGammaPartial {
                    params: partial_params,
                    num_workgroups,
                });
                schedule.push(Step::LayerNormBackwardGammaReduce {
                    params: reduce_params,
                });
                uniforms.push(p_u);
                uniforms.push(r_u);
                bind_groups.push(p_bg);
                bind_groups.push(r_bg);
            }
            Op::RopeBackward {
                head_dim,
                n_rot,
                style,
            } => {
                let dy_shape = &graph.node(node.inputs[0]).shape;
                let (batch, seq, hidden) = if dy_shape.rank() >= 3 {
                    // Fold leading axes into `batch` — same defect as the
                    // forward path, on the gradient. See `Op::Rope` above.
                    let rank = dy_shape.rank();
                    (
                        (0..rank - 2)
                            .map(|i| dy_shape.dim(i).unwrap_static())
                            .product::<usize>() as u32,
                        dy_shape.dim(rank - 2).unwrap_static() as u32,
                        dy_shape.dim(rank - 1).unwrap_static() as u32,
                    )
                } else {
                    (
                        1,
                        dy_shape.dim(0).unwrap_static() as u32,
                        dy_shape.dim(1).unwrap_static() as u32,
                    )
                };
                let cos_shape = &graph.node(node.inputs[1]).shape;
                let cos_len = cos_shape.num_elements().unwrap() as u32;
                // Row width off the table — see the CUDA site.
                // Shared with every other backend so the rule cannot drift
                // again; a rank-1 table's rows are `n_rot/2`, not its length.
                let cos_row_stride = rlx_ir::shape::rope_table_stride(cos_shape, *n_rot) as u32;
                let p = RopeBwdParams {
                    batch,
                    seq,
                    hidden,
                    head_dim: *head_dim as u32,
                    n_rot: *n_rot as u32,
                    dy_off: (arena.offset(node.inputs[0]) / 4) as u32,
                    cos_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    sin_off: (arena.offset(node.inputs[2]) / 4) as u32,
                    dx_off: (arena.offset(node.id) / 4) as u32,
                    cos_len,
                    cos_row_stride,
                    // Must match the forward `Rope` this is the adjoint of;
                    // same mapping as the `Op::Rope` arm above.
                    interleaved: match style {
                        rlx_ir::op::RopeStyle::NeoX => 0,
                        rlx_ir::op::RopeStyle::GptJ => 1,
                    },
                };
                let rk = rope_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<RopeBwdParams>());
                let bg = bind_op_output_window(&dev.device, rk, &arena, node.id, &u);
                schedule.push(Step::RopeBackward { params: p });
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::CumsumBackward { exclusive, .. } => {
                let dy_shape = &graph.node(node.inputs[0]).shape;
                let cols = dy_shape.dim(dy_shape.rank() - 1).unwrap_static() as u32;
                let rows = (dy_shape.num_elements().unwrap() / cols.max(1) as usize) as u32;
                let p = CumsumBwdParams {
                    outer: rows,
                    inner: cols,
                    dy_off: (arena.offset(node.inputs[0]) / 4) as u32,
                    dx_off: (arena.offset(node.id) / 4) as u32,
                    exclusive: if *exclusive { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                let ck = cumsum_backward_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<CumsumBwdParams>());
                let bg = bind_op_output_window(&dev.device, ck, &arena, node.id, &u);
                schedule.push(Step::CumsumBackward { params: p });
                uniforms.push(u);
                bind_groups.push(bg);
            }
            Op::GatherBackward { .. } => {
                let dy_shape = &graph.node(node.inputs[0]).shape;
                let idx_shape = &graph.node(node.inputs[1]).shape;
                let out_shape = &node.shape;
                let rank = out_shape.rank();
                let axis = match &node.op {
                    Op::GatherBackward { axis } => *axis,
                    _ => 0,
                };
                let axis_u = if axis < 0 {
                    (rank as i32 + axis) as usize
                } else {
                    axis as usize
                };
                let outer: usize = (0..axis_u)
                    .map(|i| dy_shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                let num_idx = idx_shape.gather_index_count(axis_u);
                let trailing: usize = (axis_u + 1..dy_shape.rank())
                    .map(|i| dy_shape.dim(i).unwrap_static())
                    .product::<usize>()
                    .max(1);
                let axis_dim = out_shape.dim(axis_u).unwrap_static();
                let p = GatherBwdParams {
                    outer: outer as u32,
                    axis_dim: axis_dim as u32,
                    num_idx: num_idx as u32,
                    trailing: trailing as u32,
                    dy_off: (arena.offset(node.inputs[0]) / 4) as u32,
                    idx_off: (arena.offset(node.inputs[1]) / 4) as u32,
                    dst_off: (arena.offset(node.id) / 4) as u32,
                    _p0: 0,
                };
                let zk = gather_backward_zero_kernel(&dev.device);
                let u = emit_uniform(std::mem::size_of::<GatherBwdParams>());
                let bg = bind_op_output_window(&dev.device, zk, &arena, node.id, &u);
                schedule.push(Step::GatherBackward { params: p });
                uniforms.push(u);
                bind_groups.push(bg);
            }
            #[cfg(feature = "splat")]
            Op::GaussianSplatRender {
                width,
                height,
                tile_size,
                radius_scale,
                alpha_cutoff,
                max_splat_steps,
                transmittance_threshold,
                max_list_entries,
            } => {
                let elem_len =
                    |id: NodeId| -> u32 { graph.node(id).shape.num_elements().unwrap_or(0) as u32 };
                schedule.push(Step::GaussianSplatRender {
                    positions_byte_off: arena.offset(node.inputs[0]) as u32,
                    positions_len: elem_len(node.inputs[0]),
                    scales_byte_off: arena.offset(node.inputs[1]) as u32,
                    scales_len: elem_len(node.inputs[1]),
                    rotations_byte_off: arena.offset(node.inputs[2]) as u32,
                    rotations_len: elem_len(node.inputs[2]),
                    opacities_byte_off: arena.offset(node.inputs[3]) as u32,
                    opacities_len: elem_len(node.inputs[3]),
                    colors_byte_off: arena.offset(node.inputs[4]) as u32,
                    colors_len: elem_len(node.inputs[4]),
                    sh_coeffs_byte_off: arena.offset(node.inputs[5]) as u32,
                    sh_coeffs_len: elem_len(node.inputs[5]),
                    meta_byte_off: arena.offset(node.inputs[6]) as u32,
                    dst_byte_off: arena.offset(node.id) as u32,
                    dst_len: node.shape.num_elements().unwrap_or(0) as u32,
                    width: *width,
                    height: *height,
                    tile_size: *tile_size,
                    radius_scale: *radius_scale,
                    alpha_cutoff: *alpha_cutoff,
                    max_splat_steps: *max_splat_steps,
                    transmittance_threshold: *transmittance_threshold,
                    max_list_entries: *max_list_entries,
                });
            }

            #[cfg(feature = "splat")]
            Op::GaussianSplatRenderBackward {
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
                let elem_len =
                    |id: NodeId| -> u32 { graph.node(id).shape.num_elements().unwrap_or(0) as u32 };
                schedule.push(Step::GaussianSplatRenderBackward {
                    positions_byte_off: arena.offset(node.inputs[0]) as u32,
                    positions_len: elem_len(node.inputs[0]),
                    scales_byte_off: arena.offset(node.inputs[1]) as u32,
                    scales_len: elem_len(node.inputs[1]),
                    rotations_byte_off: arena.offset(node.inputs[2]) as u32,
                    rotations_len: elem_len(node.inputs[2]),
                    opacities_byte_off: arena.offset(node.inputs[3]) as u32,
                    opacities_len: elem_len(node.inputs[3]),
                    colors_byte_off: arena.offset(node.inputs[4]) as u32,
                    colors_len: elem_len(node.inputs[4]),
                    sh_coeffs_byte_off: arena.offset(node.inputs[5]) as u32,
                    sh_coeffs_len: elem_len(node.inputs[5]),
                    meta_byte_off: arena.offset(node.inputs[6]) as u32,
                    d_loss_byte_off: arena.offset(node.inputs[7]) as u32,
                    d_loss_len: elem_len(node.inputs[7]),
                    packed_byte_off: arena.offset(node.id) as u32,
                    packed_len: node.shape.num_elements().unwrap_or(0) as u32,
                    width: *width,
                    height: *height,
                    tile_size: *tile_size,
                    radius_scale: *radius_scale,
                    alpha_cutoff: *alpha_cutoff,
                    max_splat_steps: *max_splat_steps,
                    transmittance_threshold: *transmittance_threshold,
                    max_list_entries: *max_list_entries,
                    loss_grad_clip: *loss_grad_clip,
                    sh_band: *sh_band,
                    max_anisotropy: *max_anisotropy,
                });
            }

            #[cfg(feature = "splat")]
            Op::GaussianSplatPrepare {
                width,
                height,
                tile_size,
                radius_scale,
                alpha_cutoff,
                max_splat_steps,
                transmittance_threshold,
                max_list_entries,
            } => {
                let elem_len =
                    |id: NodeId| -> u32 { graph.node(id).shape.num_elements().unwrap_or(0) as u32 };
                schedule.push(Step::GaussianSplatPrepare {
                    positions_byte_off: arena.offset(node.inputs[0]) as u32,
                    positions_len: elem_len(node.inputs[0]),
                    scales_byte_off: arena.offset(node.inputs[1]) as u32,
                    scales_len: elem_len(node.inputs[1]),
                    rotations_byte_off: arena.offset(node.inputs[2]) as u32,
                    rotations_len: elem_len(node.inputs[2]),
                    opacities_byte_off: arena.offset(node.inputs[3]) as u32,
                    opacities_len: elem_len(node.inputs[3]),
                    colors_byte_off: arena.offset(node.inputs[4]) as u32,
                    colors_len: elem_len(node.inputs[4]),
                    sh_coeffs_byte_off: arena.offset(node.inputs[5]) as u32,
                    sh_coeffs_len: elem_len(node.inputs[5]),
                    meta_byte_off: arena.offset(node.inputs[6]) as u32,
                    meta_len: elem_len(node.inputs[6]),
                    prep_byte_off: arena.offset(node.id) as u32,
                    prep_len: node.shape.num_elements().unwrap_or(0) as u32,
                    width: *width,
                    height: *height,
                    tile_size: *tile_size,
                    radius_scale: *radius_scale,
                    alpha_cutoff: *alpha_cutoff,
                    max_splat_steps: *max_splat_steps,
                    transmittance_threshold: *transmittance_threshold,
                    max_list_entries: *max_list_entries,
                });
            }

            #[cfg(feature = "splat")]
            Op::GaussianSplatRasterize {
                width,
                height,
                tile_size,
                alpha_cutoff,
                max_splat_steps,
                transmittance_threshold,
                max_list_entries,
            } => {
                let elem_len =
                    |id: NodeId| -> u32 { graph.node(id).shape.num_elements().unwrap_or(0) as u32 };
                let prep_id = node.inputs[0];
                let count = match &graph.node(prep_id).op {
                    rlx_ir::Op::GaussianSplatPrepare { .. } => {
                        elem_len(graph.node(prep_id).inputs[0]) / 3
                    }
                    _ => 1,
                };
                schedule.push(Step::GaussianSplatRasterize {
                    prep_byte_off: arena.offset(prep_id) as u32,
                    prep_len: elem_len(prep_id),
                    meta_byte_off: arena.offset(node.inputs[1]) as u32,
                    meta_len: elem_len(node.inputs[1]),
                    dst_byte_off: arena.offset(node.id) as u32,
                    dst_len: node.shape.num_elements().unwrap_or(0) as u32,
                    count,
                    width: *width,
                    height: *height,
                    tile_size: *tile_size,
                    alpha_cutoff: *alpha_cutoff,
                    max_splat_steps: *max_splat_steps,
                    transmittance_threshold: *transmittance_threshold,
                    max_list_entries: *max_list_entries,
                });
            }

            Op::If { .. } => {
                // Should be unreachable: `LowerIf` inlines both branches into
                // the parent graph with a `Where`. If we hit this arm, that
                // pass did not run.
                panic!("rlx-wgpu: Op::If leaked past LowerIf");
            }
            Op::RngNormal {
                mean,
                scale,
                key,
                op_seed,
            } => {
                let len = node.shape.num_elements().unwrap_or(0) as u32;
                schedule.push(Step::RngNormalHost {
                    dst_byte_off: arena.offset(node.id) as u32,
                    len,
                    mean: *mean,
                    scale: *scale,
                    key: *key,
                    op_seed: *op_seed,
                });
            }
            Op::RngUniform {
                low,
                high,
                key,
                op_seed,
            } => {
                let len = node.shape.num_elements().unwrap_or(0) as u32;
                schedule.push(Step::RngUniformHost {
                    dst_byte_off: arena.offset(node.id) as u32,
                    len,
                    low: *low,
                    high: *high,
                    key: *key,
                    op_seed: *op_seed,
                });
            }
            other => panic!(
                "rlx-wgpu: op {other:?} not yet lowered (v2 covers Matmul, \
                 Binary, Compare, Activation, Where — fall back to CPU/Metal/MLX)"
            ),
        }
    }

    if rlx_ir::env::flag("RLX_WGPU_SCHEDULE") || rlx_ir::env::flag("RLX_DISPATCH_REPORT") {
        let mut counts: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        let mut fft_gpu = 0usize;
        let mut fft_host = 0usize;
        for s in &schedule {
            *counts.entry(step_name(s)).or_insert(0) += 1;
            match s {
                Step::FftGpu { .. } => fft_gpu += 1,
                Step::FftHost { .. } => fft_host += 1,
                _ => {}
            }
        }
        let arena_mb = arena.size as f64 / (1u64 << 20) as f64;
        eprintln!(
            "[rlx-wgpu] schedule: {} steps, arena={arena_mb:.1} MiB, fft_gpu={fft_gpu}, fft_host={fft_host}",
            schedule.len()
        );
        for (n, c) in &counts {
            eprintln!("    {c:>4} × {n}");
        }
    }

    // The last staged op's output copy-back and offsets.
    if let Some((saved, out)) = pending_stage.take() {
        if let Some((staged, real, bytes)) = out {
            schedule.push(Step::BufferCopy {
                src_byte_off: staged as u64,
                dst_byte_off: real as u64,
                bytes: bytes as u32,
            });
        }
        for (id, off) in saved {
            arena.offsets.insert(id, off);
        }
    }
    if let Some(prev) = prev_node {
        while step_nodes.len() < schedule.len() {
            step_nodes.push(prev);
        }
    }
    let coop_f16_vk = schedule_uses_coop_f16_vk(&schedule);

    crate::backend::WgpuExecutable {
        graph,
        arena,
        dequant_scratch_off,
        gdn_scratch_off,
        schedule,
        step_nodes,
        in_snapshot: false,
        snapshot_stop: None,
        input_offsets,
        param_offsets,
        uniforms,
        bind_groups,
        meta_buffers,
        unresolved: None,
        last_binding: None,
        pending_params: HashMap::new(),
        pending_param_bytes: HashMap::new(),
        active_extent: None,
        uniforms_active_extent: None,
        coop_f16_vk,
        coop_f16_b_param,
        coop_f16_vk_wide_b: HashSet::new(),
        coop_f16_vk_wide_bind_groups,
        coop_f16_vk_a_off,
        coop_f16_host_activations,
        stashed_params: HashMap::new(),
        readback_staging: None,
        tiny_readback: None,
        dispatch_only: false,
        fft_gpu_steps,
        gpu_handles: HashMap::new(),
        gpu_handle_feeds: HashMap::new(),
        gemv_plans: std::sync::Mutex::new(HashMap::new()),
        saved_inputs: None,
        gpu_handle_resident: HashSet::new(),
        kv_row_feeds: HashMap::new(),
        kv_feed_staging: None,
        pending_read_indices: None,
        rng,
        static_once_steps,
        static_once_done: false,
    }
}

/// Check the write targets a fold claims against each other.
///
/// Shares `rlx_compile::memory::ByteRange` with the planner's own verifier, so
/// there is one definition of "these bytes overlap" rather than a per-pass
/// reimplementation — the seven existing guards disagree about whether to
/// compare offsets or ranges, and an offset comparison cannot see a partial
/// overlap at all.
///
/// `RLX_WGPU_HAZARD_STRICT=1` turns a finding into a panic, which is what CI
/// should run: a hazard that only prints is a hazard that ships as a plausible
/// cosine (AXON was 0.61–0.80 varying run to run; `rlx-eegdm` was 0.994).
fn report_fold_write_hazards(
    graph: &Graph,
    arena: &Arena,
    folds: &[(NodeId, Vec<NodeId>, &'static str)],
) {
    use rlx_compile::memory::{ByteRange, ScheduleHazard, StepIo, schedule_hazards};
    let span = |id: NodeId| -> Option<ByteRange> {
        let len = arena.len_of(id);
        (len != 0).then(|| ByteRange {
            off: arena.offset(id),
            len,
        })
    };
    let kind = |id: NodeId| -> String {
        graph
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .map(|n| format!("{:?}", n.op.kind()))
            .unwrap_or_else(|| format!("{id:?}"))
    };
    // The overlap search itself is `rlx_compile::memory::schedule_hazards`, not a
    // local loop. Each fold becomes a one-step schedule whose write set is the
    // slots it actually writes, and `ScheduleHazard::AliasedWrites` is the
    // finding — so this file contributes the *facts* (which fold writes which
    // slots) and contributes no second opinion about what a hazard is. That
    // separation is the whole point: the previous seven guards each embedded
    // their own, and they disagreed.
    let mut found = 0usize;
    for (parent, targets, what) in folds {
        let writes: Vec<ByteRange> = targets.iter().filter_map(|&t| span(t)).collect();
        let step = StepIo {
            label: what,
            writes,
            ..Default::default()
        };
        for hz in schedule_hazards(std::slice::from_ref(&step)) {
            let ScheduleHazard::AliasedWrites { range, .. } = hz else {
                continue;
            };
            found += 1;
            let at: Vec<String> = targets
                .iter()
                .filter(|&&t| span(t).is_some_and(|r| r.overlaps(&range)))
                .map(|&t| {
                    let r = span(t).unwrap_or_default();
                    format!("{} [{},{})", kind(t), r.off, r.end())
                })
                .collect();
            eprintln!(
                "[rlx-wgpu] FOLD-ALIAS {what} on {} ({parent:?}): {} {} share bytes \
                 [{},{}) — one dispatch writes them all",
                kind(*parent),
                at.len(),
                if at.len() == 1 { "target" } else { "targets" },
                range.off,
                range.end(),
            );
            for t in &at {
                eprintln!("[rlx-wgpu]              {t}");
            }
        }
    }
    if found > 0 && rlx_ir::env::flag("RLX_WGPU_HAZARD_STRICT") {
        panic!(
            "[rlx-wgpu] {found} fold write-target alias(es); RLX_WGPU_HAZARD_STRICT=1 is set. \
             A fold must not write two of its own targets into the same bytes."
        );
    }
}

/// Report every write-after-read hazard the *executed* schedule can hit.
///
/// The memory planner and `plan_check` both reason about liveness on the model
/// graph. wgpu plans the **lowered** graph — after fusion, unfusing and op
/// expansion — so a slot reuse that is safe upstream can be unsafe here, and
/// neither of those checks would show it. This walks the actual schedule: for
/// every consumer `C` reading input `I`, it flags any node written between `I`'s
/// production and `C`'s execution whose slot overlaps `I`'s bytes.
///
/// Views legitimately overlap their producer, so a hazard whose writer is a
/// view-family op feeding the same chain is annotated rather than hidden — the
/// caller decides. `RLX_WGPU_HAZARD_REPORT=1`.
fn report_slot_hazards(graph: &Graph, plan: &rlx_opt::memory::MemoryPlan) {
    let pos: HashMap<NodeId, usize> = plan
        .schedule
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    // One shared predicate rather than two inline interval comparisons: the
    // half-open/zero-length-empty convention now comes from
    // `rlx_ir::arena_range`, which is where every other overlap test in the tree
    // gets it. The old `(lo, hi)` tuples already behaved this way — a zero-size
    // slot gave `(off, off)` and `off < off` is false — so this is a rename, not
    // a change.
    let span = |id: NodeId| {
        plan.assignments
            .get(&id)
            .map(|s| rlx_ir::arena_range::ByteRange::new(s.offset, s.size))
    };
    let kind = |id: NodeId| {
        graph
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .map(|n| format!("{:?}", n.op.kind()))
            .unwrap_or_else(|| "?".into())
    };
    // Only a *pure* view aliases its parent and compiles to a Nop. A Transpose,
    // or a Narrow on any axis but 0, genuinely writes its own slot — matching
    // those by op kind labelled real hazards `[view]` and hid them.
    let is_view = |id: NodeId| {
        graph
            .nodes()
            .iter()
            .find(|n| n.id == id)
            .is_some_and(|n| rlx_compile::memory::is_pure_view(graph, n))
    };
    let mut found = 0usize;
    let mut real_hazards = 0usize;
    for (&consumer, &cpos) in &pos {
        let Some(node) = graph.nodes().iter().find(|n| n.id == consumer) else {
            continue;
        };
        for &input in &node.inputs {
            let (Some(ir), Some(&ipos)) = (span(input), pos.get(&input)) else {
                continue;
            };
            let (lo, hi) = (ir.off, ir.end());
            for (&writer, &wpos) in &pos {
                if writer == input || writer == consumer || wpos <= ipos || wpos >= cpos {
                    continue;
                }
                let Some(wr) = span(writer) else {
                    continue;
                };
                let (wlo, whi) = (wr.off, wr.end());
                if wr.overlaps(&ir) {
                    found += 1;
                    if !is_view(writer) && !is_view(input) {
                        real_hazards += 1;
                    }
                    if found <= 20 {
                        eprintln!(
                            "[rlx-wgpu] HAZARD step {cpos} {} reads {} (step {ipos}, bytes \
                             [{lo},{hi})) but step {wpos} {} writes [{wlo},{whi}){}",
                            kind(consumer),
                            kind(input),
                            kind(writer),
                            if is_view(writer) || is_view(input) {
                                "  [view]"
                            } else {
                                ""
                            }
                        );
                    }
                }
            }
        }
    }
    // Second class: a node whose OUTPUT slot overlaps one of its own INPUTS.
    // The loop above only looks for a *third-party* writer landing between the
    // producer and the consumer, so it is blind to in-place aliasing — and an
    // in-place kernel that does not read its whole input before writing (or
    // whose lanes are not row-private) corrupts silently. Views are excluded:
    // aliasing a parent is what a view IS.
    let mut inplace = 0usize;
    for (&consumer, &cpos) in &pos {
        let Some(node) = graph.nodes().iter().find(|n| n.id == consumer) else {
            continue;
        };
        if is_view(consumer) {
            continue;
        }
        let Some(or) = span(consumer) else {
            continue;
        };
        let (olo, ohi) = (or.off, or.end());
        for &input in &node.inputs {
            if input == consumer {
                continue;
            }
            let Some(ir2) = span(input) else {
                continue;
            };
            let (ilo, ihi) = (ir2.off, ir2.end());
            if or.overlaps(&ir2) {
                inplace += 1;
                if inplace <= 20 {
                    eprintln!(
                        "[rlx-wgpu] INPLACE step {cpos} {} output [{olo},{ohi}) overlaps its                          input {} [{ilo},{ihi}){}",
                        kind(consumer),
                        kind(input),
                        if (olo, ohi) == (ilo, ihi) {
                            "  [exact]"
                        } else {
                            "  [partial]"
                        }
                    );
                }
            }
        }
    }
    eprintln!(
        "[rlx-wgpu] hazard scan: {found} write-after-read hazard(s) ({real_hazards} not view-explained), {inplace} in-place          output/input overlap(s) over {} scheduled nodes",
        plan.schedule.len()
    );
}

/// Whether a large f32 weight has to be read from its f16 shadow.
///
/// The shadow exists for adapters whose storage binding cannot hold the
/// weight together with the activations it multiplies (VirtIO / DX12 cap
/// bindings near 2 GiB). It halves the weight's precision, so taking it
/// whenever a weight passed `arena_stage_cap()` cost every big matmul ~1e-3
/// relative error even where one f32 window covers everything — a 2048 ×
/// 158 241 LM head on wgpu-Metal (4 GiB bindings) moved its logits by 5e-3.
/// Now only when the span of `ids` exceeds the binding limit, or when
/// `RLX_WGPU_F16_MIRROR=1` asks for the bandwidth saving anyway.
fn f16_mirror_needed(device: &wgpu::Device, arena: &crate::buffer::Arena, ids: &[NodeId]) -> bool {
    if rlx_ir::env::flag("RLX_WGPU_F16_MIRROR") {
        return true;
    }
    let lo = ids
        .iter()
        .map(|&id| arena.offset(id) as u64)
        .min()
        .unwrap_or(0);
    let hi = ids
        .iter()
        .map(|&id| arena.offset(id) as u64 + arena.len_of(id) as u64)
        .max()
        .unwrap_or(0);
    hi.saturating_sub(lo / 256 * 256) > device.limits().max_storage_buffer_binding_size
}

/// Bind group of a fold kernel (`build_kernel_3` layout): the arena window,
/// the step's uniform, its read-only offset maps.
fn bind_arena_window_and_maps(
    device: &wgpu::Device,
    kernel: &crate::kernels::Kernel,
    arena: &crate::buffer::Arena,
    base: u64,
    size: u64,
    uniform: &wgpu::Buffer,
    maps: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let (buf, local) = arena_bind_buf(arena, base);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("rlx-wgpu fold bg"),
        layout: &kernel.bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: buf,
                    offset: local,
                    size: wgpu::BufferSize::new(size),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: maps.as_entire_binding(),
            },
        ],
    })
}
