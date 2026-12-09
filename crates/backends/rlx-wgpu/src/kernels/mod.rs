// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! WGSL kernel sources + per-kernel pipeline cache.
//!
//! Pipelines are content-addressed: same WGSL source + same entry
//! point yields the same pipeline. We hold them in `OnceLock`s so a
//! single device dispatches every (graph, op) pair against a cached
//! compilation.

use std::sync::OnceLock;

use bytemuck::{Pod, Zeroable};

pub const MATMUL_WGSL: &str = include_str!("matmul.wgsl");
pub const MATMUL_BF16W_WGSL: &str = include_str!("matmul_bf16w.wgsl");
pub const MATMUL_GEMV_BF16W_WGSL: &str = include_str!("matmul_gemv_bf16w.wgsl");
pub const MATMUL_GEMV_WGSL: &str = include_str!("matmul_gemv.wgsl");
pub const MATMUL_WIDE_WGSL: &str = include_str!("matmul_wide.wgsl");
pub const MATMUL_WIDE_NV_WGSL: &str = include_str!("matmul_wide_nv.wgsl");
pub const MATMUL_WIDE_VEC4_WGSL: &str = include_str!("matmul_wide_vec4.wgsl");
pub const MATMUL_F16W_WGSL: &str = include_str!("matmul_f16w.wgsl");
pub const MATMUL_F16_COMPUTE_WGSL: &str = include_str!("matmul_f16_compute.wgsl");
pub const MATMUL_COOP16_WGSL: &str = include_str!("matmul_coop16.wgsl");
pub const MATMUL_COOP_F32_WGSL: &str = include_str!("matmul_coop_f32.wgsl");
pub const MATMUL_COOP_F32_EDGE_WGSL: &str = include_str!("matmul_coop_f32_edge.wgsl");
pub const MATMUL_COOP_F32_STRIDED_WGSL: &str = include_str!("matmul_coop_f32_strided.wgsl");
pub const MATMUL_COOP_F32_PORTABLE_WGSL: &str = include_str!("matmul_coop_f32_portable.wgsl");
pub const MATMUL_COOP_F16_VULKAN_WGSL: &str = include_str!("matmul_coop_f16_vulkan.wgsl");
pub const MATMUL_COOP_F16_VULKAN_WIDEN_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_widen.wgsl");
pub const MATMUL_COOP_F16_VULKAN_F32ACC_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_f32acc.wgsl");
/// 32×32-block, 2×2 register-blocked variant of the f32-accumulator kernel.
pub const MATMUL_COOP_F16_VULKAN_F32ACC_32_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_f32acc_32.wgsl");
pub const MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC_WGSL: &str =
    include_str!("matmul_coop_f16_vulkan_widen_f32acc.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_WGSL: &str = include_str!("matmul_qkv_coop_f16_vk.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_WIDEN_WGSL: &str =
    include_str!("matmul_qkv_coop_f16_vk_widen.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_F32ACC_WGSL: &str =
    include_str!("matmul_qkv_coop_f16_vk_f32acc.wgsl");
pub const MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC_WGSL: &str =
    include_str!("matmul_qkv_coop_f16_vk_widen_f32acc.wgsl");
pub const CAST_F32_TO_F16_WGSL: &str = include_str!("cast_f32_to_f16.wgsl");
pub const RNG_PHILOX_WGSL: &str = include_str!("rng_philox.wgsl");
pub const FUSED_SWIGLU_WGSL: &str = include_str!("fused_swiglu.wgsl");
pub const FUSED_CONV_BIAS_ACT_WGSL: &str = include_str!("fused_conv_bias_act.wgsl");
pub const BINARY_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/binary.wgsl"));
// Assembled at build time: `rlx_activation_apply` (generated from the shared
// rlxsl manifest) prepended to `unary_main.wgsl`. See build.rs.
pub const UNARY_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/unary.wgsl"));
pub const UNARY_F16_MIRROR_WGSL: &str = include_str!("unary_f16_mirror.wgsl");
pub const COMPARE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/compare.wgsl"));
pub const WHERE_WGSL: &str = include_str!("where.wgsl");
pub const FMA_WGSL: &str = include_str!("fma.wgsl");
// Assembled at build time: `rlx_activation_backward` (auto-differentiated from
// the forward manifest via rlxsl) prepended to `activation_backward_main.wgsl`.
pub const ACTIVATION_BACKWARD_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/activation_backward.wgsl"));
pub const REDUCE_WGSL: &str = include_str!("reduce.wgsl");
pub const SOFTMAX_WGSL: &str = include_str!("softmax.wgsl");
pub const SOFTMAX_CROSS_ENTROPY_WGSL: &str = include_str!("softmax_cross_entropy.wgsl");
pub const SOFTMAX_CROSS_ENTROPY_BWD_WGSL: &str = include_str!("softmax_cross_entropy_bwd.wgsl");
pub const MAXPOOL2D_BWD_WGSL: &str = include_str!("maxpool2d_backward.wgsl");
pub const MAXPOOL3D_BWD_WGSL: &str = include_str!("maxpool3d_backward.wgsl");
pub const CONV3D_BWD_INPUT_WGSL: &str = include_str!("conv3d_backward_input.wgsl");
pub const CONV3D_BWD_WEIGHT_WGSL: &str = include_str!("conv3d_backward_weight.wgsl");
pub const LAYERNORM_WGSL: &str = include_str!("layernorm.wgsl");
pub const GROUP_NORM_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/group_norm.wgsl"));
pub const RMS_NORM_BWD_WGSL: &str = include_str!("rms_norm_backward.wgsl");
pub const LAYER_NORM_BWD_WGSL: &str = include_str!("layer_norm_backward.wgsl");
pub const CUMSUM_BWD_WGSL: &str = include_str!("cumsum_backward.wgsl");
pub const ROPE_BWD_WGSL: &str = include_str!("rope_backward.wgsl");
pub const GATHER_BWD_WGSL: &str = include_str!("gather_backward.wgsl");
pub const CUMSUM_WGSL: &str = include_str!("cumsum.wgsl");
pub const CUM_SCAN_WGSL: &str = include_str!("cum_scan.wgsl");
pub const FFT_GPU_WGSL: &str = include_str!("fft_gpu.wgsl");
/// native-gpu-fft: 32 KB on-chip radix-2/4/8 kernels (n<=4096) in a separate
/// module — only instantiated on devices with >=32 KB workgroup storage.
#[cfg(feature = "native-gpu-fft")]
pub const FFT_GPU_BIG_WGSL: &str = include_str!("fft_gpu_big.wgsl");
/// native-gpu-fft: portable 16 KB radix-4 kernel for n<=2048 (the default
/// on-chip path on wgpu — higher occupancy than the 32 KB module).
#[cfg(feature = "native-gpu-fft")]
pub const FFT_GPU_R4_16K_WGSL: &str = include_str!("fft_gpu_r4_16k.wgsl");
/// native-gpu-fft: multi-row on-chip FFT for small n (packs rows/workgroup).
#[cfg(feature = "native-gpu-fft")]
pub const FFT_GPU_MULTIROW_WGSL: &str = include_str!("fft_gpu_multirow.wgsl");
pub const COPY_WGSL: &str = include_str!("copy.wgsl");
pub const CAST_WGSL: &str = include_str!("cast.wgsl");
pub const COMPLEX_CAST_WGSL: &str = include_str!("complex_cast.wgsl");
pub const BINARY_C64_WGSL: &str = include_str!("binary_c64.wgsl");
pub const COMPLEX_WIRINGER_WGSL: &str = include_str!("complex_wirtinger.wgsl");
pub const FFT_BUTTERFLY_STAGE_WGSL: &str = include_str!("fft_butterfly_stage.wgsl");
pub const ELEMENTWISE_REGION_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/elementwise_region.wgsl"));
pub const TRANSPOSE_WGSL: &str = include_str!("transpose.wgsl");
pub const NARROW_WGSL: &str = include_str!("narrow.wgsl");
pub const CONCAT_WGSL: &str = include_str!("concat.wgsl");
pub const GATHER_WGSL: &str = include_str!("gather.wgsl");
pub const GATHER_FUSED_WGSL: &str = include_str!("gather_fused.wgsl");
pub const FFT_MAPPED_WGSL: &str = include_str!("fft_mapped.wgsl");
pub const GATHER_SPLIT_WGSL: &str = include_str!("gather_split.wgsl");
pub const GATHER_AXIS_WGSL: &str = include_str!("gather_axis.wgsl");
pub const ATTENTION_WGSL: &str = include_str!("attention.wgsl");
/// Tiled many-row SDPA; `{{HD}}` / `{{BK}}` are substituted per head width
/// ([`attention_tiled_kernel`]).
pub const ATTENTION_TILED_WGSL: &str = include_str!("attention_tiled.wgsl");
pub const ATTENTION_BWD_WGSL: &str = include_str!("attention_bwd.wgsl");
pub const ROPE_WGSL: &str = include_str!("rope.wgsl");
pub const EXPAND_WGSL: &str = include_str!("expand.wgsl");
/// On-device ONNX ND indexing (GatherND / GatherElements / ScatterElements /
/// ScatterND + the scatter prologue). Five entry points over one 3-binding
/// layout: arena, `Params`, and the `meta` shape/stride buffer.
pub const INDEXING_ND_WGSL: &str = include_str!("indexing_nd.wgsl");
/// General (all-format) low-precision quantize / dequantize / decode-GEMM for
/// `Op::ScaledMatMul` and friends. Four entry points over the standard
/// arena + `Params` layout.
pub const SCALED_LOWP_WGSL: &str = include_str!("scaled_lowp.wgsl");
/// INT8 `Op::Quantize` / `Op::Dequantize` with an affine table.
pub const QUANT_I8_WGSL: &str = include_str!("quant_i8.wgsl");
/// Real INT8 `Op::QMatMul` (i32 accumulate + float requantize).
pub const Q_MATMUL_WGSL: &str = include_str!("q_matmul.wgsl");
/// Real INT8 `Op::QConv2d` (i32 accumulate + float requantize).
pub const Q_CONV2D_WGSL: &str = include_str!("q_conv2d.wgsl");
/// `Op::BatchNormInference` and its three backwards (channels-last).
pub const BATCH_NORM_INFERENCE_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/batch_norm_inference.wgsl"));
pub const ARGMAX_WGSL: &str = include_str!("argmax.wgsl");
pub const POOL2D_WGSL: &str = include_str!("pool2d.wgsl");
pub const CONV2D_WGSL: &str = include_str!("conv2d.wgsl");
pub const CONV1D_TILED_WGSL: &str = include_str!("conv1d_tiled.wgsl");
pub const IM2COL2D_WGSL: &str = include_str!("im2col2d.wgsl");
pub const POOL1D_WGSL: &str = include_str!("pool1d.wgsl");
pub const POOL3D_WGSL: &str = include_str!("pool3d.wgsl");
pub const CONV1D_WGSL: &str = include_str!("conv1d.wgsl");
pub const CONV3D_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/conv3d.wgsl"));
pub const CONV3D_CTILE_WGSL: &str = include_str!(concat!(env!("OUT_DIR"), "/conv3d_ctile.wgsl"));
/// `conv3d_ctile.wgsl` writing its output to binding 2 (see [`two_window_kernel`]).
pub const CONV3D_CTILE_SPLIT_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/conv3d_ctile_split.wgsl"));
/// `copy.wgsl` from binding 0 into binding 2: a copy between stripes.
pub const COPY_TWO_WINDOW_WGSL: &str = r#"
struct Params { n: u32, in_off: u32, out_off: u32, _p0: u32, _p1: u32, _p2: u32, _p3: u32, _p4: u32, };
@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ngs: vec3<u32>) {
    let i = gid.x + gid.y * ngs.x * 64u;
    if (i >= params.n) { return; }
    dst[params.out_off + i] = arena[params.in_off + i];
}
"#;
/// `group_norm.wgsl` writing (and reading back) its output in binding 2.
pub const GROUP_NORM_SPLIT_WGSL: &str =
    include_str!(concat!(env!("OUT_DIR"), "/group_norm_split.wgsl"));
pub const CONV_TRANSPOSE3D_WGSL: &str = include_str!("conv_transpose3d.wgsl");
pub const GROUP_NORM_BWD_WGSL: &str = include_str!("group_norm_backward.wgsl");
pub const AXIAL_ROPE2D_WGSL: &str = include_str!("axial_rope2d.wgsl");
pub const RESIZE_NEAREST2X_WGSL: &str = include_str!("resize_nearest2x.wgsl");
pub const FAKE_QUANTIZE_WGSL: &str = include_str!("fake_quantize.wgsl");
pub const ROUND_TO_FORMAT_WGSL: &str = include_str!("round_to_format.wgsl");
pub const DOUBLE_SINGLE_WGSL: &str = include_str!("double_single.wgsl");
pub const SCATTER_ADD_WGSL: &str = include_str!("scatter_add.wgsl");
pub const TOPK_WGSL: &str = include_str!("topk.wgsl");
pub const WELCH_PEAKS_GPU_WGSL: &str = include_str!("welch_peaks_gpu.wgsl");
pub const UMAP_KNN_WGSL: &str = include_str!("umap_knn.wgsl");
pub const GROUPED_MATMUL_WGSL: &str = include_str!("grouped_matmul.wgsl");
pub const SCALED_GROUPED_MATMUL_DECODE_WGSL: &str =
    include_str!("scaled_grouped_matmul_decode.wgsl");
pub const SAMPLE_WGSL: &str = include_str!("sample.wgsl");
pub const SELECTIVE_SCAN_WGSL: &str = include_str!("selective_scan.wgsl");
pub const GATED_DELTA_NET_WGSL: &str = include_str!("gated_delta_net.wgsl");
pub const MAMBA2_WGSL: &str = include_str!("mamba2.wgsl");
pub const GRU_WGSL: &str = include_str!("gru.wgsl");
pub const RNN_WGSL: &str = include_str!("rnn.wgsl");
pub const LSTM_WGSL: &str = include_str!("lstm.wgsl");
pub const DEQUANT_MATMUL_WGSL: &str = include_str!("dequant_matmul.wgsl");
pub const DEQUANT_MATMUL_MLX_WGSL: &str = include_str!("dequant_matmul_mlx.wgsl");
pub const DEQUANT_GGUF_WGSL: &str = include_str!("dequant_gguf.wgsl");
pub const DEQUANT_GEMV_GGUF_WGSL: &str = include_str!("dequant_gemv_gguf.wgsl");
pub const DEQUANT_GEMM_Q1_0_WGSL: &str = include_str!("dequant_gemm_q1_0.wgsl");
pub const DEQUANT_GEMM_Q8_0_WGSL: &str = include_str!("dequant_gemm_q8_0.wgsl");
pub const FUSED_RESIDUAL_LN_WGSL: &str = include_str!("fused_residual_ln.wgsl");
pub const FUSED_RESIDUAL_LN_TEE_WGSL: &str = include_str!("fused_residual_ln_tee.wgsl");
pub const FUSED_RESIDUAL_RMS_NORM_WGSL: &str = include_str!("fused_residual_rms_norm.wgsl");
pub const ADA_LAYER_NORM_WGSL: &str = include_str!("ada_layer_norm.wgsl");
pub const GATED_RESIDUAL_WGSL: &str = include_str!("gated_residual.wgsl");
pub const ADA_LAYER_NORM_BACKWARD_WGSL: &str = include_str!("ada_layer_norm_backward.wgsl");
pub const GATED_RESIDUAL_BACKWARD_WGSL: &str = include_str!("gated_residual_backward.wgsl");
pub const MATMUL_QKV_WGSL: &str = include_str!("matmul_qkv.wgsl");
pub const MATMUL_QKV_COOP_F32_WGSL: &str = include_str!("matmul_qkv_coop_f32.wgsl");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub batch: u32,
    pub a_batch_stride: u32,
    pub b_batch_stride: u32,
    pub c_batch_stride: u32,
    pub has_bias: u32,
    pub bias_off: u32,
    pub act_id: u32, // 0xFFFF = no activation
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Shared layout for binary, compare. 32 bytes (8 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BinaryParams {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub op: u32,
    /// Per-operand broadcast — output element `i` reads `(i / rep) % len`.
    /// `len == 0` is dense. See `binary_main.wgsl`.
    pub a_rep: u32,
    pub a_len: u32,
    pub b_rep: u32,
    pub b_len: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for unary kernel. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct UnaryParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub op: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for where (3-input select). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WhereParams {
    pub n: u32,
    pub cond_off: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for fma (3-input fused multiply-add). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FmaParams {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for ReluBackward / ActivationBackward. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ActivationBackwardParams {
    pub n: u32,
    pub x_off: u32,
    pub dy_off: u32,
    pub dx_off: u32,
    pub op: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for reductions. 32 bytes.
///
/// Supports arbitrary-axis reductions. The reduce kernel walks the
/// input as a 3D tensor `[outer, reduce_dim, inner]` where:
///   * `outer` = product of dims BEFORE the reduce axis
///   * `reduce_dim` = the reduce axis itself
///   * `inner` = product of dims AFTER the reduce axis (=1 for the
///     last-axis case, which is what the v3 dispatcher emitted).
/// Output shape is `[outer, inner]` (or with the reduce axis kept as 1
/// when `keep_dim`; the dispatcher handles the shape arithmetic).
#[repr(C)]
pub struct ReduceParams {
    pub outer: u32,
    pub reduce_dim: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub op: u32,
    pub _p0: u32,
    pub _p1: u32,
}

// Manual impls to avoid issues with structural derives if any field
// arrangement subtly trips bytemuck.
unsafe impl Pod for ReduceParams {}
unsafe impl Zeroable for ReduceParams {}
impl Copy for ReduceParams {}
impl Clone for ReduceParams {
    fn clone(&self) -> Self {
        *self
    }
}
impl std::fmt::Debug for ReduceParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ReduceParams {{ outer: {}, reduce_dim: {}, inner: {}, op: {} }}",
            self.outer, self.reduce_dim, self.inner, self.op
        )
    }
}

/// Layout for softmax. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SoftmaxParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for the fused dense softmax cross-entropy. 32 bytes.
/// Also used by integer-label `SoftmaxCrossEntropyWithLogits` (labels in
/// `targets_off`, one f32 per row).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SceParams {
    pub outer: u32,
    pub inner: u32,
    pub logits_off: u32,
    pub targets_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for integer-label softmax cross-entropy backward. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SceBwdParams {
    pub outer: u32,
    pub inner: u32,
    pub logits_off: u32,
    pub labels_off: u32,
    pub d_loss_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for MaxPool2d backward. 64 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaxPool2dBwdParams {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub x_off: u32,
    pub dy_off: u32,
    pub dx_off: u32,
    pub _p0: u32,
}

/// Layout for MaxPool3d backward. 96 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MaxPool3dBwdParams {
    pub n: u32,
    pub c: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub x_off: u32,
    pub dy_off: u32,
    pub dx_off: u32,
    /// Nonzero: the store is `max(dx, x)` (`unfuse::UNPOOL_MAX`).
    pub with_max: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

/// Layout for Conv3d BackwardInput. 112 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv3dBwdInputParams {
    pub n: u32,
    pub c_in: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub c_out: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub dd: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub dy_off: u32,
    pub w_off: u32,
    pub dx_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for Conv3d BackwardWeight. 112 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv3dBwdWeightParams {
    pub n: u32,
    pub c_in: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub c_out: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub dd: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub x_off: u32,
    pub dy_off: u32,
    pub dw_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for GroupNorm (NCHW) backward. 48 bytes. Shared by dx/dgamma/dbeta
/// entry points (`group_norm_bwd_{input,gamma,beta}`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GroupNormBwdParams {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub num_groups: u32,
    pub eps_bits: u32,
    pub x_off: u32,
    pub gamma_off: u32,
    pub dy_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for `resize_nearest2x.wgsl` (NCHW nearest 2× upsample). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ResizeNearest2xParams {
    /// Output elements: `planes * 4 * h * w`.
    pub n_total: u32,
    /// `n * c`.
    pub planes: u32,
    pub h: u32,
    pub w: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for AxialRope2d. 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AxialRope2dParams {
    pub batch: u32,
    pub seq: u32,
    pub hidden: u32,
    pub end_x: u32,
    pub end_y: u32,
    pub head_dim: u32,
    pub num_heads: u32,
    pub repeat_factor: u32,
    pub theta: f32,
    pub in_off: u32,
    pub out_off: u32,
    pub n_total: u32,
}

/// Layout for `Op::DoubleSingle` (`double_single.wgsl`); offsets are f32
/// indices into the bound arena window.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct DoubleSingleParams {
    pub len: u32,
    pub rank: u32,
    pub op: u32,
    pub k: u32,
    pub m: u32,
    pub n: u32,
    pub a_batch: u32,
    pub b_batch: u32,
    pub red_len: u32,
    pub kept_rank: u32,
    pub red_rank: u32,
    pub kind: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub out_off: u32,
    pub _pad: u32,
    pub d0: [u32; 8],
    pub s0: [u32; 8],
    pub s1: [u32; 8],
    pub d1: [u32; 8],
    pub s2: [u32; 8],
}

impl DoubleSingleParams {
    /// Kernel parameters for `plan` (offsets filled in by the caller).
    pub fn from_plan(
        op: &rlx_ir::double_single::DfOp,
        plan: &rlx_ir::double_single::DfPlan,
    ) -> Self {
        use rlx_ir::double_single::DfPlan;
        let mut p = Self::default();
        match plan {
            DfPlan::Elementwise {
                len,
                rank,
                out_dims,
                a_strides,
                b_strides,
            } => {
                p.kind = 0;
                p.len = *len as u32;
                p.rank = *rank as u32;
                p.op = op.code();
                p.d0 = *out_dims;
                p.s0 = *a_strides;
                p.s1 = *b_strides;
            }
            DfPlan::MatMul {
                batch,
                m,
                k,
                n,
                a_batch,
                b_batch,
            } => {
                p.kind = 1;
                p.len = (batch * m * n) as u32;
                p.m = *m as u32;
                p.k = *k as u32;
                p.n = *n as u32;
                p.a_batch = *a_batch as u32;
                p.b_batch = *b_batch as u32;
            }
            DfPlan::Sum {
                out_len,
                red_len,
                kept_rank,
                kept_dims,
                kept_strides,
                red_rank,
                red_dims,
                red_strides,
            } => {
                p.kind = 2;
                p.op = op.code();
                p.len = *out_len as u32;
                p.red_len = *red_len as u32;
                p.kept_rank = *kept_rank as u32;
                p.red_rank = *red_rank as u32;
                p.d0 = *kept_dims;
                p.s0 = *kept_strides;
                p.d1 = *red_dims;
                p.s2 = *red_strides;
            }
        }
        p
    }
}

/// Layout for `Op::RoundToFormat`. 48 bytes; `mode`: 0 none, 1 per-tensor, 2 block.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RoundToFormatParams {
    pub n: u32,
    pub last_dim: u32,
    pub block: u32,
    pub mode: u32,
    pub man_bits: i32,
    pub emin: i32,
    pub emax: i32,
    pub max_normal: f32,
    pub in_off: u32,
    pub amax_off: u32,
    pub out_off: u32,
    pub _pad: u32,
}

impl RoundToFormatParams {
    /// Threads to launch: one per element, or one per block in mode 2.
    pub fn threads(&self, n: u32) -> u32 {
        if self.mode >= 2 {
            let ld = self.last_dim.max(1);
            (n / ld) * ld.div_ceil(self.block.max(1))
        } else {
            n
        }
    }
}

/// Layout for FakeQuantize (Fixed / PerBatch). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FakeQuantizeParams {
    pub n: u32,
    pub chan_dim: u32,
    pub inner: u32,
    pub q_max: f32,
    pub in_off: u32,
    pub scale_off: u32,
    pub out_off: u32,
    pub _pad: u32,
}

/// Layout for the native NCHW `GroupNorm` kernel. 48 bytes.
///
/// One workgroup per `(batch, group)`; `gamma`/`beta` are indexed per channel,
/// so the kernel needs `c` and `hw` to recover the channel from a flat index.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GroupNormParams {
    pub groups_total: u32,
    pub group_elems: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub eps_bits: u32,
    pub num_groups: u32,
    pub c: u32,
    pub hw: u32,
    /// Activation applied in the write-back: `0` none, else
    /// `opcode_relu_first + 1` — see `fold_norm_activation`.
    pub act: u32,
    /// Workgroups per group; above 1 the split kernels run
    /// ([`group_norm_split_kernels`]).
    pub chunks: u32,
    /// Nonzero: the output is its own binding ([`two_window_kernel`]),
    /// `out_off` relative to it. Not read by the shaders.
    pub split: u32,
    /// Bit 0: the input is half-packed, bit 1: the output
    /// (`unfuse::pack_half_activations`). Selects the pipeline's `IN_HALF` /
    /// `OUT_HALF` overrides; not read by the shaders.
    pub half: u32,
}

/// Layout for LayerNorm / RmsNorm.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LayerNormParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub eps_bits: u32, // bitcast::<u32>(eps)
    pub op: u32,       // 0=LayerNorm, 1=RmsNorm
}

/// LayerNorm backward kernel params (f32 element offsets). Shared by
/// the three entry points; the dispatcher picks `layer_norm_bwd_input`,
/// `layer_norm_bwd_gamma_partial`, or `layer_norm_bwd_gamma_reduce`
/// based on which Step variant fired. dbeta isn't a dedicated op — it's
/// a plain `Reduce::Sum` over the batch dim of `dy`, handled by the
/// general reduce kernel.
///
/// `scratch_off` is the f32-element offset of the tail scratch zone
/// (only used by the gamma partial/reduce kernels). For the reduce
/// kernel `outer` carries the number of partial chunks emitted by the
/// partial kernel.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LayerNormBwdParams {
    pub outer: u32,
    pub inner: u32,
    pub x_off: u32,
    pub gamma_off: u32,
    pub dy_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub scratch_off: u32,
}

/// RMSNorm backward kernel params (f32 element offsets). `wrt`: 0=dx, 1=dgamma, 2=dbeta.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RmsNormBwdParams {
    pub outer: u32,
    pub inner: u32,
    pub x_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub dy_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub wrt: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CumsumBwdParams {
    pub outer: u32,
    pub inner: u32,
    pub dy_off: u32,
    pub dx_off: u32,
    pub exclusive: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RopeBwdParams {
    pub batch: u32,
    pub seq: u32,
    pub hidden: u32,
    pub head_dim: u32,
    pub n_rot: u32,
    pub dy_off: u32,
    pub cos_off: u32,
    pub sin_off: u32,
    pub dx_off: u32,
    pub cos_len: u32,
    /// The cos/sin table's own last dimension — see the WGSL `tab_off` note.
    pub cos_row_stride: u32,
    /// GptJ pairing (adjacent lanes) rather than NeoX rotate-half; 0 or 1.
    /// Must match the forward `Rope` this is the adjoint of.
    pub interleaved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherBwdParams {
    pub outer: u32,
    pub axis_dim: u32,
    pub num_idx: u32,
    pub trailing: u32,
    pub dy_off: u32,
    pub idx_off: u32,
    pub dst_off: u32,
    pub _p0: u32,
}

/// Layout for cumsum. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CumsumParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub exclusive: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for cum_scan (cumprod / cummax). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CumScanParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub exclusive: u32,
    pub is_max: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for FFT. 32 bytes. Matches `fft.wgsl::Params`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FftParams {
    pub src_off: u32,
    pub dst_off: u32,
    pub n: u32,
    pub log2n: u32,
    pub inverse: u32,
    pub norm_scale: f32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Uniform block for multi-kernel FFT (`fft_gpu.wgsl::Params`). 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FftGpuParams {
    pub off: u32,
    pub dst_off: u32,
    pub n: u32,
    pub log2n: u32,
    pub inverse: u32,
    pub norm_scale: f32,
    pub outer: u32,
    pub tile: u32,
    pub inner_stages: u32,
    pub q_or_hs: u32,
}

/// PLAN L2 — interpreted N-ary element-wise region. Chain encoded
/// as 4 u32s per step (op_kind, op_sub, lhs_enc, rhs_enc). Operand
/// encoding: bit 31 = src kind (0=Input, 1=Step), bits 0..30 = index.
/// `scalar_input_mask` is the per-input scalar fast-path bitfield;
/// `input_modulus[i]` is the per-input element count for trailing-
/// shape broadcast (`0` ⇒ no broadcast, kernel reads gid; `>0` ⇒
/// kernel reads `gid % input_modulus[i]`). Fixed cap at 32 steps +
/// 16 inputs (ample for chains rlx produces). 12 padding bytes
/// after `scalar_input_mask` align the next array on WGSL's
/// 16-byte uniform alignment boundary.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ElementwiseRegionParams {
    pub len: u32,
    pub num_inputs: u32,
    pub num_steps: u32,
    pub dst_off: u32,
    pub input_offs: [u32; 16],
    pub chain: [u32; 128], // 32 steps * 4 u32s
    pub scalar_input_mask: u32,
    pub prologue: u32,
    pub out_n: u32,
    pub out_c: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub prologue_input: u32,
    pub input_modulus: [u32; 16],
}

/// FKL batch region: `batch_input_offs[slice]` + shared chain (no prologue).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BatchElementwiseRegionParams {
    pub slice_len: u32,
    pub num_batch: u32,
    pub num_steps: u32,
    pub base_dst_off: u32,
    pub slice_elems: u32,
    pub batch_input_offs: [u32; 64],
    pub chain: [u32; 128],
    pub scalar_input_mask: u32,
    pub input_modulus: [u32; 16],
}

/// Layout for a numeric `Op::Cast` (`cast.wgsl`). 32 bytes. `mode`:
/// 0 identity, 1 float→int (trunc + saturate to `[lo_bits, hi_bits]`, NaN→0),
/// 2 →Bool (`value != 0`), 3 / 4 packed i8 / u8 param bytes → f32 (sign- / zero-extended).
/// `lo_bits`/`hi_bits` are f32-as-u32 clamp bounds.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CastParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub mode: u32,
    pub lo_bits: u32,
    pub hi_bits: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Standalone complex `Op::Cast` (`complex_cast.wgsl`). 32 bytes.
/// `mode` selects one of the six lane-move directions (real↔C64, real↔C128,
/// C64↔C128); `n` is the complex-element count; offsets are f32-element.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ComplexCastParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub mode: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// C64 element-wise binary (`binary_c64.wgsl`). 32 bytes. `n` is the output
/// complex-element count; `n_a`/`n_b` are the operands' complex-element counts
/// (broadcast via `k % n_x`); offsets are f32-element (lane `2*m + j`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BinaryC64Params {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub op: u32,
    pub n_a: u32,
    pub n_b: u32,
    pub _p0: u32,
}

/// C64 Wirtinger surface (`complex_wirtinger.wgsl`). 32 bytes.
/// Shared by ComplexNormSq / ComplexNormSqBackward / Conjugate:
/// - NormSq / Conjugate: `a_off`=src, `c_off`=dst (`b_off` unused)
/// - NormSqBackward: `a_off`=z, `b_off`=g, `c_off`=dz
/// `n` is the complex-element count; offsets are f32-element.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ComplexWirtingerParams {
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Ternary-pruned radix-2 butterfly (`fft_butterfly_stage.wgsl`). 48 bytes.
/// Offsets are f32-element; `half = n_fft / 2`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FftButterflyStageParams {
    pub batch: u32,
    pub n_fft: u32,
    pub stage: u32,
    pub half: u32,
    pub state_off: u32,
    pub out_off: u32,
    pub gate_off: u32,
    pub rev_off: u32,
    pub tw_re_off: u32,
    pub tw_im_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout shared by Reshape / same-dtype Cast / generic full copy. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CopyParams {
    pub n: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
}

/// Uniform layout for the on-device Philox RNG kernels (`rng_philox.wgsl`).
/// `a`/`b` are `mean`/`scale` (normal) or `low`/`high` (uniform); unused by
/// `rng_fill_zero`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RngParams {
    pub n: u32,
    pub out_off: u32,
    pub a: f32,
    pub b: f32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Uniform layout for the native `fused_swiglu.wgsl` kernel. `out = up *
/// silu(gate)` from a `[.., 2*n_half]` input; `outer` = rows (total output
/// = `outer*n_half`). Offsets are relative to the bound arena window.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedSwiGLUParams {
    pub n_half: u32,
    pub outer: u32,
    pub gate_first: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Uniform layout for `fused_conv_bias_act.wgsl` — the Conv2d params plus the
/// fused bias/activation/residual epilogue. Offsets are window-relative.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedConvBiasActParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    pub has_bias: u32,
    pub bias_off: u32,
    pub act_id: u32,
    pub has_residual: u32,
    pub residual_off: u32,
}

/// Layout for transpose (uses the 3-binding bind layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TransposeParams {
    pub rank: u32,
    pub out_total: u32,
    pub in_off: u32,
    pub out_off: u32,
    /// PLAN L1 — precomputed at compile time. `1` when `perm[0] == 0`
    /// (= bucket axis stays at output axis 0). Active-extent path
    /// scales `out_total` proportionally only when this is `1`.
    pub bucket_outermost: u32,
    /// PLAN L1 — `out_dims[0]` for active-extent scaling math.
    pub out_dim_0: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for narrow / concat (the same struct serves both).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct NarrowConcatParams {
    pub total: u32, // total elements (output for narrow, input for concat)
    pub outer: u32,
    pub inner: u32,
    pub axis_in_size: u32,
    pub axis_out_size: u32,
    pub start: u32,
    pub in_off: u32,
    pub out_off: u32,
}

/// Layout for gather.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherParams {
    pub n_out: u32,
    pub n_idx: u32,
    pub dim: u32,
    pub vocab: u32,
    pub in_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
    pub _p0: u32,
}

/// Layout for fft_mapped (see `fft_mapped.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FftMappedParams {
    pub src: u32,
    pub dst: u32,
    pub n: u32,
    pub log2n: u32,
    pub inverse: u32,
    pub norm_scale: f32,
    pub outer: u32,
    pub in_map: u32,
    pub out_map: u32,
    pub _pad: [u32; 3],
}

/// Layout for gather_fused: `rlx_opt::gather_fold::FOLD_WORDS` parameter words.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherFusedParams {
    pub w: [u32; rlx_opt::gather_fold::FOLD_WORDS],
}

/// Layout for gather along a non-zero axis.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatherAxisParams {
    pub total: u32,
    pub outer: u32,
    pub axis_dim: u32,
    pub num_idx: u32,
    pub trailing: u32,
    pub table_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
}

/// Layout for fused SDPA.
///
/// Per-tensor (Q, K, V, output) strides are passed explicitly so the
/// kernel can read either canonical [B, H, S, D] or transposed
/// [B, S, H, D] without inserting upstream Transpose dispatches. The
/// layout-elimination saves ~24 transpose dispatches per BERT-L6
/// forward (one per Q/K/V/output × layers), each ~50µs at small batch.
///
/// The `seq_q_stride` / `seq_k_stride` fields are retained because
/// they describe the MASK layout `[B, H, S_q, S_k]` (separate from
/// Q/K/V layout), used by `MaskKind::Custom`.
///
/// 144 bytes (36 u32s); WebGPU uniform-buffer 16-byte alignment OK.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AttentionParams {
    pub batch: u32,
    pub heads: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub out_off: u32,
    pub mask_off: u32,
    pub mask_kind: u32,
    pub scale_bits: u32,
    pub window: u32,
    /// MASK address strides. Mask address math (per-element):
    ///   addr = mask_off
    ///        + b  * mask_batch_stride
    ///        + h  * mask_head_stride
    ///        + qi * seq_q_stride         (per-query stride)
    ///        + s  * seq_k_stride         (per-key   stride)
    /// Setting some strides to 0 lets the kernel read a *broadcast*
    /// mask without materializing the broadcast. e.g. BERT padding mask
    /// `[B, S]`: mask_batch_stride=S, mask_head_stride=0, seq_q_stride=0,
    /// seq_k_stride=1. Saves the Expand pre-pass that unfuse used to
    /// emit per attention block.
    pub seq_q_stride: u32,
    pub seq_k_stride: u32,
    pub mask_batch_stride: u32,
    pub mask_head_stride: u32,
    /// GQA/MQA: number of key/value heads that the query heads share. Equals
    /// `heads` for plain MHA; 0 means unset and the shader falls back to MHA.
    pub kv_heads: u32,
    /// Asymmetric SDPA (DeepSeek/Kimi MLA): V rows + output are `v_head_dim`
    /// wide while the Q·K score contracts over `head_dim`. Equals `head_dim`
    /// for ordinary attention; 0 makes the shader fall back to `head_dim`.
    pub v_head_dim: u32,
    /// Logit soft-cap `c` as `f32` bits: scores become `c · tanh(s / c)` before
    /// masking. 0 means no cap.
    pub softcap_bits: u32,

    // Q stride triple (in f32 elements). For [B, H, S, D]:
    //   q_batch_stride = H·S·D, q_head_stride = S·D, q_seq_stride = D
    // For [B, S, H, D]:
    //   q_batch_stride = S·H·D, q_head_stride = D,   q_seq_stride = H·D
    pub q_batch_stride: u32,
    pub q_head_stride: u32,
    pub q_seq_stride: u32,
    pub _pad_q: u32,

    pub k_batch_stride: u32,
    pub k_head_stride: u32,
    pub k_seq_stride: u32,
    pub _pad_k: u32,

    pub v_batch_stride: u32,
    pub v_head_stride: u32,
    pub v_seq_stride: u32,
    pub _pad_v: u32,

    pub o_batch_stride: u32,
    pub o_head_stride: u32,
    pub o_seq_stride: u32,
    pub _pad_o: u32,
}

/// Layout for `attention_bwd.wgsl` — forward strides + `dy_off` + `wrt`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AttentionBwdParams {
    pub batch: u32,
    pub heads: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub dy_off: u32,
    pub out_off: u32,
    pub mask_off: u32,
    pub mask_kind: u32,
    pub scale_bits: u32,
    pub window: u32,
    pub wrt: u32,
    pub seq_q_stride: u32,
    pub seq_k_stride: u32,
    pub mask_batch_stride: u32,
    pub mask_head_stride: u32,
    pub _pad_mask_0: u32,
    pub _pad_mask_1: u32,
    pub _pad_mask_2: u32,
    pub q_batch_stride: u32,
    pub q_head_stride: u32,
    pub q_seq_stride: u32,
    pub _pad_q: u32,
    pub k_batch_stride: u32,
    pub k_head_stride: u32,
    pub k_seq_stride: u32,
    pub _pad_k: u32,
    pub v_batch_stride: u32,
    pub v_head_stride: u32,
    pub v_seq_stride: u32,
    pub _pad_v: u32,
    pub o_batch_stride: u32,
    pub o_head_stride: u32,
    pub o_seq_stride: u32,
    pub _pad_o: u32,
}

/// Layout for Rope.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RopeParams {
    pub n_total: u32,
    pub seq: u32,
    pub head_dim: u32,
    pub half: u32,
    pub in_off: u32,
    pub cos_off: u32,
    pub sin_off: u32,
    pub out_off: u32,
    pub last_dim: u32,
    /// PLAN L1 — set at compile time. Together with `seq_stride`,
    /// lets the WGSL kernel decompose iteration index into
    /// `(bi, si, d)` while indexing into the underlying full-extent
    /// buffer. `n_total` is the runtime-scaled iteration bound;
    /// `seq_stride` is the compile-time-fixed full seq for stride.
    pub batch: u32,
    pub seq_stride: u32,
    /// RoPE pairing flavor: `0` = NeoX rotate-half `(i, i+half)`, `1` = GPT-J /
    /// llama.cpp-NORM interleaved adjacent pairs `(2i, 2i+1)`. GGUF Llama weights
    /// are permuted for the GPT-J layout, so GGUF-backed decode needs `style=1`.
    pub style: u32,
    /// Partial rotary: half of `n_rot` (the rotated width). Dims `[n_rot,
    /// head_dim)` are copied through unchanged. Equals `half` for full rotation
    /// (n_rot == head_dim); smaller for p-RoPE (Gemma 4 global layers).
    pub rot_half: u32,
    /// Elements per row of the cos/sin tables — the table's OWN last dimension
    /// (`rlx_ir::shape::rope_table_stride`), which is not `rot_half`.
    ///
    /// A table allocated at `head_dim / 2` and only partly used under partial
    /// rotation has a wider row than `n_rot / 2`; indexing it by `rot_half`
    /// reads the wrong row for every position past the first, while still
    /// producing a correctly-normed rotation, so it looks right. The CPU kernel
    /// carries the same field for the same reason; the shader used to assume
    /// `rot_half` and silently disagreed with CPU whenever `n_rot < head_dim`.
    pub cos_row_stride: u32,
}

/// Layout for Expand. Mirrors TransposeParams (rank, total, offsets);
/// per-axis dims/strides ride in the meta storage buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ExpandParams {
    pub rank: u32,
    pub out_total: u32,
    pub in_off: u32,
    pub out_off: u32,
    /// PLAN L1 — precomputed at compile time. `1` when the bucket
    /// axis stays at output axis 0 after the expand mapping.
    pub bucket_outermost: u32,
    /// PLAN L1 — `out_dims[0]` for active-extent scaling math.
    pub out_dim_0: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for the two `quant_i8.wgsl` entry points.
///
/// `affine` is `vec4`-strided on purpose: a scalar array in a WGSL *uniform*
/// buffer has a 16-byte stride, so a tightly packed host-side table would be
/// read from the wrong offsets. The Vulkan twin shipped exactly that bug.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QuantI8Params {
    pub n: u32,
    pub chan_dim: u32,
    pub inner: u32,
    /// `x` f32-element offset (quantize) or code byte offset (dequantize).
    pub a_off: u32,
    /// Code byte offset (quantize) or `out` f32-element offset (dequantize).
    pub out_off: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    /// `[scale_bits, zero_point]` per channel, two channels per `vec4`.
    pub affine: [u32; 24],
}

/// Channels whose affine pair fits [`QuantI8Params`]. Wider tensors keep the
/// CPU host route, matching `QUANTIZE_I8_MAX_CHAN` on Vulkan.
pub const QUANT_I8_MAX_CHAN: usize = 12;

/// Layout for `q_matmul.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QMatMulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    /// Byte offsets for the packed i8 operands.
    pub x_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    /// f32-element offset.
    pub bias_off: u32,
    pub x_zp: i32,
    pub w_zp: i32,
    pub out_zp: i32,
    pub mult: f32,
    pub _pad0: u32,
}

/// Layout for the four `batch_norm_inference.wgsl` entry points.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BatchNormInferenceParams {
    /// Total elements (forward / bwd_input) — `count * channels`.
    pub n: u32,
    /// Rows (bwd_gamma / bwd_beta).
    pub count: u32,
    pub channels: u32,
    pub eps: f32,
    pub src_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub mean_off: u32,
    pub var_off: u32,
    pub dy_off: u32,
    pub dst_off: u32,
    pub _pad0: u32,
}

/// Layout for `q_conv2d.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QConv2dParams {
    pub batch: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    /// Byte offsets for the packed i8 operands.
    pub x_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    /// f32-element offset.
    pub bias_off: u32,
    pub x_zp: i32,
    pub w_zp: i32,
    pub out_zp: i32,
    pub mult: f32,
}

/// Layout for the four `scaled_lowp.wgsl` entry points.
///
/// One struct for all of them: they share a bind-group layout, and a single
/// layout is what keeps the WGSL in step with `scaled_lowp_general.cu`'s
/// argument lists. Fields a given entry point does not use are zero.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScaledLowpParams {
    /// lhs codes (byte off) | `x` (f32 elem off) | codes (byte off).
    pub a_byte_off: u32,
    /// rhs codes (byte off).
    pub b_byte_off: u32,
    pub a_scale_byte_off: u32,
    pub b_scale_byte_off: u32,
    /// f32 element offset, or a byte offset for `scaled_quantize`.
    pub out_off: u32,
    pub bias_off: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub rows: u32,
    pub cols: u32,
    /// `ScaledFormat::kernel_id()` of the lhs / quantized tensor.
    pub a_fmt: u32,
    /// `ScaledFormat::kernel_id()` of the rhs.
    pub b_fmt: u32,
    /// 0 per-tensor f32, 1 block E8M0, 2 NVFP4 E4M3.
    pub scale_mode: u32,
    pub block: u32,
    pub has_bias: u32,
}

/// Layout for the five `indexing_nd.wgsl` entry points.
///
/// One struct for all of them rather than five: they share a bind-group layout
/// and a dispatch shape, and a single layout is also what keeps the WGSL in
/// step with `indexing_nd.cu`'s argument list. Fields not used by a given entry
/// point are zero.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct IndexingNdParams {
    /// Thread count.
    pub n: u32,
    pub data_off: u32,
    pub idx_off: u32,
    /// Scatter only.
    pub upd_off: u32,
    pub dst_off: u32,
    /// Scatter bounds guard; carries `data_len` for GatherElements.
    pub dst_len: u32,
    /// GatherElements / ScatterElements.
    pub rank: u32,
    /// GatherElements / ScatterElements.
    pub axis: u32,
    /// GatherElements wrap/clamp bound.
    pub axis_dim: i32,
    /// GatherND / ScatterND tuple width.
    pub k: u32,
    /// GatherND / ScatterND contiguous run per tuple.
    pub slice: u32,
    /// GatherND.
    pub tuples_per_batch: u32,
    /// GatherND.
    pub batch_stride: u32,
    /// Always 0 on wgpu — the WGSL scatters are overwrite-only because core
    /// WGSL has no f32 atomics. Present so this layout matches the shared
    /// launch plan (and the CUDA argument list) rather than silently diverging.
    pub reduction: u32,
    /// `copy_sanitize` only.
    pub src_len: u32,
    /// `copy_sanitize` only: bit0 = do_copy, bit1 = do_sanitize.
    pub flags: u32,
}

/// Layout for argmax (matches Reduce shape).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ArgmaxParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for Pool2D NCHW.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pool2dParams {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub op: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for Conv2D NCHW.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv2dParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
}

/// Layout for GPU im2col (NCHW, N==1, groups==1). 80 bytes (20 u32).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Im2Col2dParams {
    pub c_in: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub ph: u32,
    pub pw: u32,
    pub dh: u32,
    pub dw: u32,
    pub in_off: u32,
    pub col_off: u32,
    pub k_total: u32,
    pub spatial: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for Pool1D NCL.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pool1dParams {
    pub n: u32,
    pub c: u32,
    pub l: u32,
    pub l_out: u32,
    pub kl: u32,
    pub sl: u32,
    pub pl: u32,
    pub op: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

/// Layout for Pool3D NCDHW.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Pool3dParams {
    pub n: u32,
    pub c: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub op: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for Conv1D NCL.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv1dParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub l: u32,
    pub l_out: u32,
    pub kl: u32,
    pub sl: u32,
    pub pl: u32,
    pub dl: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for dequant_gguf. 16 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantGgufParams {
    pub w_byte_off: u32,
    pub dst_f32_off: u32,
    pub scheme_id: u32,
    pub num_blocks: u32,
}

/// Layout for the fused GGUF K-quant GEMV (`dequant_gemv_gguf.wgsl`). 32 bytes.
/// Offsets are relative to each kernel binding's windowed base.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantGemvGgufParams {
    pub k: u32,
    pub n: u32,
    pub scheme_id: u32,
    pub x_f32_off: u32,
    pub w_byte_off: u32,
    pub out_f32_off: u32,
    /// f32 stride between output rows (the full `n`, not the chunk's).
    pub out_stride: u32,
    /// Activation rows in the dispatch (the multi-row Q4_K / Q6_K kernels).
    pub m_rows: u32,
}

/// Layout for fused Q1_0 GEMM (`dequant_gemm_q1_0.wgsl`). 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantGemmQ10Params {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub x_f32_off: u32,
    pub w_byte_off: u32,
    pub out_f32_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for DequantMatMul. 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantMatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub block_size: u32,
    pub scheme_id: u32,
    pub x_off: u32,
    pub w_off: u32,
    pub scale_off: u32,
    pub zp_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for MLX DequantMatMul. 48 bytes (12 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DequantMatmulMlxParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub kind: u32,
    pub bits: u32,
    pub group_size: u32,
    pub x_byte_off: u32,
    pub w_byte_off: u32,
    pub scale_byte_off: u32,
    pub zp_byte_off: u32,
    pub out_byte_off: u32,
    pub _pad: u32,
}

/// Layout for FusedResidualLN-Tee. 48 bytes (12 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedResidualLnTeeParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub residual_off: u32,
    pub bias_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub sum_off: u32,
    pub ln_out_off: u32,
    pub eps_bits: u32,
    pub has_bias: u32,
    /// 1 = RMS norm (scale by 1/rms, no mean subtraction), 0 = layer norm.
    /// Uses what used to be pad: the two norms share this kernel because they
    /// share the (multi-consumer Add -> norm) shape, and only the final scaling
    /// differs.
    pub is_rms: u32,
}

/// Layout for matmul_qkv (split-write QKV matmul).
/// 64 bytes (16 u32s); WebGPU uniform-buffer 16-byte alignment OK.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MatmulQkvParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub head_width: u32,
    pub has_bias: u32,
    pub bias_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
}

/// `matmul_coop_f32_strided` uniform: `C[z] = A[z]·B[z]`, where element
/// (z, r, c) of A, B and C each lives at
/// `off + (z / b2)·s0 + (z % b2)·s1 + r·sr + c·sc`. All offsets / strides are
/// f32 elements, offsets relative to the bind window. 80 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct MatmulStridedParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub batch: u32,
    pub b2: u32,
    pub c_off: u32,
    pub c_s0: u32,
    pub c_s1: u32,
    pub a_off: u32,
    pub a_s0: u32,
    pub a_s1: u32,
    pub a_sr: u32,
    pub a_sc: u32,
    pub b_off: u32,
    pub b_s0: u32,
    pub b_s1: u32,
    pub b_sr: u32,
    pub b_sc: u32,
    pub c_sr: u32,
    pub c_sc: u32,
}

/// Layout for FusedResidualRmsNorm (same bind layout as FusedResidualLN).
pub type FusedResidualRmsNormParams = FusedResidualLnParams;

/// Layout for AdaLayerNorm. 112 bytes (28 u32s).
/// `lead_pack` is 20 u32s (5×vec4 in WGSL); first 17 from IR are used.
/// Prefixed by 8 scalar u32s (32 bytes) so the vec4 array is naturally
/// 16-byte aligned — no implicit WGSL padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AdaLayerNormParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub scale_off: u32,
    pub shift_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub layer_norm: u32,
    pub lead_pack: [u32; 20],
}

/// Layout for GatedResidual. 128 bytes (32 u32s).
/// Six scalar fields (24 B) + 8 B explicit pad so `lead_pack` (vec4 array)
/// starts at offset 32, matching WGSL uniform layout; trailing pad to 128.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatedResidualParams {
    pub outer: u32,
    pub inner: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub gate_off: u32,
    pub out_off: u32,
    pub _pre0: u32,
    pub _pre1: u32,
    pub lead_pack: [u32; 20],
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

/// Expand the 17-u32 IR lead pack into the 20-u32 WGSL uniform slot.
#[inline]
pub fn lead_pack_uniform(src: [u32; 17]) -> [u32; 20] {
    let mut out = [0u32; 20];
    out[..17].copy_from_slice(&src);
    out
}

/// Layout for AdaLayerNormBackward. 48 bytes (12 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AdaLayerNormBackwardParams {
    pub mod_rows: u32,
    pub seq_per_mod: u32,
    pub inner: u32,
    pub x_off: u32,
    pub scale_off: u32,
    pub dy_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub layer_norm: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for GatedResidualBackward. 32 bytes (8 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatedResidualBackwardParams {
    pub mod_rows: u32,
    pub seq_per_mod: u32,
    pub inner: u32,
    pub y_off: u32,
    pub gate_off: u32,
    pub dy_off: u32,
    pub out_off: u32,
    pub _p0: u32,
}

/// Layout for FusedResidualLN. 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FusedResidualLnParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub residual_off: u32,
    pub bias_off: u32,
    pub gamma_off: u32,
    pub beta_off: u32,
    pub out_off: u32,
    pub eps_bits: u32,
    pub has_bias: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for Mamba2 (SSD scan). 68→72 bytes padded to 16.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Mamba2Params {
    pub batch: u32,
    pub seq: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub state_size: u32,
    pub x_off: u32,
    pub dt_off: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
}

/// Layout for GRU (native WGSL). 64 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GruParams {
    pub batch: u32,
    pub seq: u32,
    pub input_size: u32,
    pub hidden: u32,
    pub x_off: u32,
    pub wih_off: u32,
    pub whh_off: u32,
    pub bih_off: u32,
    pub bhh_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    /// h0 (carry) word offset; 0 = no carry (h0 = 0).
    pub h0_off: u32,
    /// dirs·hidden — width of an output row (this dir owns `[dir_off, dir_off+h)`).
    pub out_width: u32,
    pub dir_off: u32,
    /// 1 → walk the sequence backwards (reverse direction of a bidir layer).
    pub reverse: u32,
    pub _p5: u32,
}

/// Layout for Elman RNN (native WGSL). 68→padded. `relu` selects activation.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RnnParams {
    pub batch: u32,
    pub seq: u32,
    pub input_size: u32,
    pub hidden: u32,
    pub x_off: u32,
    pub wih_off: u32,
    pub whh_off: u32,
    pub bias_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    pub relu: u32,
    /// h0 (carry) word offset; 0 = no carry (h0 = 0).
    pub h0_off: u32,
    /// dirs·hidden — width of an output row (this dir owns `[dir_off, dir_off+h)`).
    pub out_width: u32,
    pub dir_off: u32,
    /// 1 → walk the sequence backwards (reverse direction of a bidir layer).
    pub reverse: u32,
}

/// Layout for LSTM (native WGSL). 64 bytes. Gate order i, f, g, o; single
/// merged bias. One dispatch per (layer, direction).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct LstmParams {
    pub batch: u32,
    pub seq: u32,
    pub input_size: u32,
    pub hidden: u32,
    pub x_off: u32,
    pub wih_off: u32,
    pub whh_off: u32,
    pub bias_off: u32,
    pub out_off: u32,
    pub seq_stride: u32,
    /// h0 (carry) word offset; 0 = no carry (h0 = 0).
    pub h0_off: u32,
    /// c0 (carry) word offset; 0 = no carry (c0 = 0).
    pub c0_off: u32,
    /// dirs·hidden — width of an output row (this dir owns `[dir_off, dir_off+h)`).
    pub out_width: u32,
    pub dir_off: u32,
    /// 1 → walk the sequence backwards (reverse direction of a bidir layer).
    pub reverse: u32,
    /// 1 → write the final `hn`/`cn` back into `h0_off`/`c0_off` in place.
    /// Explicit rather than inferred from `h0_off != 0`, because arena offset 0
    /// is a legal placement for the state tensor.
    pub carry: u32,
}

/// Layout for SelectiveScan. 64 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SelectiveScanParams {
    pub batch: u32,
    pub seq: u32,
    pub hidden: u32,
    pub state_size: u32,
    pub x_off: u32,
    pub delta_off: u32,
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub out_off: u32,
    /// PLAN L1 — full-extent seq stride for per-batch offset math.
    /// Stays at compile-time `seq` even when runtime `seq` is scaled,
    /// so per-batch arena offsets stay correct under active-extent.
    pub seq_stride: u32,
    pub _p1: u32,
    pub _p2: u32,
    pub _p3: u32,
    pub _p4: u32,
    pub _p5: u32,
}

/// Layout for GatedDeltaNet. 64 bytes (16 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GatedDeltaNetParams {
    pub batch: u32,
    pub seq: u32,
    pub heads: u32,
    pub state_size: u32,
    pub q_off: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub g_off: u32,
    pub beta_off: u32,
    pub state_off: u32,
    pub out_off: u32,
    pub use_carry: u32,
    /// PLAN L1 — full-extent seq stride for per-batch offset math.
    pub seq_stride: u32,
    /// 1 = per-channel gate (`g` is `[b,s,h,n]`, Kimi-K3 KDA); 0 = per-head scalar.
    pub gate_per_channel: u32,
    pub _p2: u32,
    pub _p3: u32,
}

/// Layout for Sample. 48 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SampleParams {
    pub outer: u32,
    pub inner: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub top_k: u32,
    pub top_p_bits: u32,
    pub temp_bits: u32,
    pub seed_lo: u32,
    pub seed_hi: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for GroupedMatMul. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GroupedMatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub num_experts: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
}

/// Layout for ScaledGroupedMatMul (native MXFP4 grouped decode-GEMM). 64 bytes.
/// Code/scale offsets are BYTE offsets (packed U8); idx/out/bias are f32
/// element offsets.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScaledGroupedMatmulParams {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub num_experts: u32,
    pub input_byte_off: u32,
    pub weight_byte_off: u32,
    pub input_scale_byte_off: u32,
    pub weight_scale_byte_off: u32,
    pub idx_off: u32,
    pub out_off: u32,
    pub bias_off: u32,
    pub scale_mode: u32,
    pub block: u32,
    pub has_bias: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Layout for TopK. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct TopKParams {
    pub outer: u32,
    pub inner: u32,
    pub k: u32,
    pub in_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Native GPU WelchPeaks dispatch parameters.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct WelchPeaksGpuParams {
    pub spec_off: u32,
    pub dst_off: u32,
    pub welch_batch: u32,
    pub n_fft: u32,
    pub n_segments: u32,
    pub k: u32,
    pub n_bins: u32,
    pub _p0: u32,
    pub _p1: u32,
}

/// Layout for UMAP k-NN on a pairwise `[n, n]` matrix. 32 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct UmapKnnParams {
    pub n: u32,
    pub k: u32,
    pub pw_off: u32,
    pub out_off: u32,
    pub _p0: u32,
    pub _p1: u32,
    pub _p2: u32,
}

/// Layout for ScatterAdd. 32 bytes (8 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScatterAddParams {
    pub op: u32, // 0 = zero phase, 1 = accumulate phase
    pub out_off: u32,
    pub upd_off: u32,
    pub idx_off: u32,
    pub out_total: u32,
    pub num_updates: u32,
    pub trailing: u32,
    pub out_dim: u32,
}

/// Layout for Conv3D NCDHW.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Conv3dParams {
    pub n: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub d: u32,
    pub h: u32,
    pub w: u32,
    pub d_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kd: u32,
    pub kh: u32,
    pub kw: u32,
    pub sd: u32,
    pub sh: u32,
    pub sw: u32,
    pub pd: u32,
    pub ph: u32,
    pub pw: u32,
    pub dd: u32,
    pub dh: u32,
    pub dw: u32,
    pub groups: u32,
    pub in_off: u32,
    pub w_off: u32,
    pub out_off: u32,
    /// Per-output-channel bias offset, valid when `has_bias != 0`. Folding it
    /// into the conv's store removes both the full-size `Expand` of the bias
    /// and the full-size `Add` that consumed it.
    pub bias_off: u32,
    pub has_bias: u32,
    /// Activation applied in the store: `0` none, else
    /// `opcode_relu_first + 1` — see `fold_conv_activation`.
    pub act: u32,
    /// LeakyReLU's slope (f32 bits) when `act == unfuse::LEAKY_ACT`.
    pub alpha: u32,
    /// Nonzero: the output is its own binding ([`two_window_kernel`]),
    /// `out_off` relative to it. Not read by the shaders.
    pub split: u32,
    /// Bit 0: the input is half-packed, bit 1: the output
    /// (`unfuse::pack_half_activations`). Selects the pipeline's `IN_HALF` /
    /// `OUT_HALF` overrides; not read by the shaders.
    pub half: u32,
    /// Nonzero: each input value goes through a PReLU of slope `in_alpha`
    /// (f32 bits) as it is loaded — `conv3d_k3_c8` only (`unfuse::CONV3D_K3`).
    pub in_prelu: u32,
    pub in_alpha: u32,
    /// Nonzero: the store takes the `max` with the tensor at `res_off`, of the
    /// output's shape (before the activation) — `conv3d_k3_c8` only. With
    /// the two above, 144 bytes: the WGSL struct's size (a multiple of 16).
    pub res_max: u32,
    pub res_off: u32,
}

impl Conv3dParams {
    /// A 2-D 3×3 conv over each slice of the depth — kernel `[1, 3, 3]`,
    /// stride 1, padding `[0, 1, 1]`, no dilation, ungrouped, past four
    /// output channels: `conv3d_k3_c8`'s shape.
    pub fn is_k3(&self) -> bool {
        (self.kd, self.kh, self.kw) == (1, 3, 3)
            && (self.sd, self.sh, self.sw) == (1, 1, 1)
            && (self.dd, self.dh, self.dw) == (1, 1, 1)
            && (self.pd, self.ph, self.pw) == (0, 1, 1)
            && self.groups <= 1
            && self.c_out > 4
    }

    /// A 3×3×3 conv — stride 1, padding 1, no dilation, ungrouped, past
    /// four output channels: `conv3d_k333_c8`'s shape.
    pub fn is_k333(&self) -> bool {
        (self.kd, self.kh, self.kw) == (3, 3, 3)
            && (self.sd, self.sh, self.sw) == (1, 1, 1)
            && (self.dd, self.dh, self.dw) == (1, 1, 1)
            && (self.pd, self.ph, self.pw) == (1, 1, 1)
            && self.groups <= 1
            && self.c_out > 4
    }
}

/// Lazy-init container for a compute pipeline + its bind-group layout.
pub struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub bgl: wgpu::BindGroupLayout,
}

// SAFETY: in a shared-memory (atomics) wasm build a WebGPU object is a JS
// value that exists only in the worker that made it, so wgpu's types are not
// `Send`/`Sync` there. rlx-wgpu pins the device to the one thread that
// initialised it (`device::wgpu_device` is `None` on every other thread), and a
// pipeline can only be built from that device, so every `Kernel` is created
// and used on that thread: the statics are never read from another one.
#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
unsafe impl Send for Kernel {}
#[cfg(all(target_family = "wasm", target_feature = "atomics"))]
unsafe impl Sync for Kernel {}

impl Kernel {
    pub fn bind_two(
        &self,
        device: &wgpu::Device,
        arena: &wgpu::Buffer,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rlx-wgpu fft gpu bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: arena.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }
}

/// Compile one of this crate's own kernels.
///
/// Bounds checks stay on; only naga's forced loop bounding is off. That guard
/// wraps every loop in an iteration counter so an infinite loop in an
/// *untrusted* shader cannot be assumed away by the backend compiler — and on
/// Metal it also kept the tiled matmul's fixed 4×4 accumulator loops from
/// unrolling: `matmul` at 32×128×2 took 440 µs with it, 37 µs without
/// (bounds checks alone made no difference). Every loop in these kernels is
/// bounded by its params, so the guard protects nothing here. User shaders
/// (`wgpu_gpu_custom`) still go through the fully checked path. The browser's
/// WebGPU backend ignores these flags and applies its own.
/// With `RLX_WGPU_DUMP_WGSL=<dir>` (native only), write every shader module
/// this crate creates to `<dir>/<hash>.wgsl`, its label on the first line —
/// so the exact sources can be put through another compiler (the browser's
/// Tint rejects some WGSL that naga accepts; see `fft_gpu.wgsl`'s `fft_inner`).
pub(crate) fn dump_wgsl(label: &str, wgsl: &str) {
    #[cfg(not(target_family = "wasm"))]
    if let Some(dir) = rlx_ir::env::var_os("RLX_WGPU_DUMP_WGSL") {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        wgsl.hash(&mut h);
        let path = std::path::Path::new(&dir).join(format!("{:016x}.wgsl", h.finish()));
        if !path.exists() {
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(&path, format!("// {label}\n{wgsl}"));
        }
    }
    #[cfg(target_family = "wasm")]
    let _ = (label, wgsl);
}

/// `wgsl` with rlxsl's numeric helpers (`rlx_div_rn`, `rlx_sqrt_rn`,
/// `rlx_rsqrt_rn`, `rlx_exp`, `rlx_log`) defined once: appended when it calls
/// them without defining them — module-scope declarations are order-free in
/// WGSL, and the end is past any `enable` directive — or, for the shaders
/// build.rs assembles with the exact block already in, kept. Fast math
/// ([`crate::device::set_fast_math`]) takes the native-operator block instead,
/// either way, so it reaches every kernel.
pub(crate) fn with_numeric_helpers(wgsl: &str) -> std::borrow::Cow<'_, str> {
    with_numeric_helpers_as(wgsl, crate::device::fast_math())
}

fn with_numeric_helpers_as(wgsl: &str, fast_math: bool) -> std::borrow::Cow<'_, str> {
    let (exact, fast) = (
        rlxsl::exact::wgsl_numeric_helpers(),
        rlxsl::exact::wgsl_fast_numeric_helpers(),
    );
    if wgsl.contains("fn rlx_div_rn(") {
        return if fast_math {
            wgsl.replace(exact, fast).into()
        } else {
            wgsl.into()
        };
    }
    let calls = rlxsl::exact::WGSL_HELPER_NAMES
        .iter()
        .any(|h| wgsl.contains(&format!("{h}(")));
    if calls {
        format!("{wgsl}\n{}", if fast_math { fast } else { exact }).into()
    } else {
        wgsl.into()
    }
}

pub(crate) fn kernel_module(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ShaderModule {
    let wgsl = with_numeric_helpers(wgsl);
    let wgsl = wgsl.as_ref();
    dump_wgsl(label, wgsl);
    let checks = wgpu::ShaderRuntimeChecks {
        force_loop_bounding: false,
        ..wgpu::ShaderRuntimeChecks::checked()
    };
    // SAFETY: the only relaxed check is loop bounding, and every loop in this
    // crate's WGSL terminates on a bound read from its params or a constant.
    unsafe {
        device.create_shader_module_trusted(
            wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            },
            checks,
        )
    }
}

/// Build a 4-binding compute kernel: storage(rw) / uniform / storage(ro)
/// / storage(ro). Currently unused — `matmul_coop16` switched to a
/// 3-binding layout (A is staged from arena through workgroup memory
/// instead of from a separate f16 binding). Kept for future kernels
/// that genuinely need a 4th binding.
#[allow(dead_code)]
/// Used by the cooperative-matrix matmul which needs a
/// fourth binding for the f16 activation shadow buffer.
fn build_kernel_4(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

fn build_kernel_3(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// 4-binding layout: storage(ro) + uniform + storage(ro) + storage(rw).
/// For the GGUF GEMV: x (ro arena window) + params + weight (ro arena window) +
/// out (rw separate buffer). The arena is bound read-only twice (allowed), and
/// the single read-write binding is a distinct buffer — sidestepping wgpu's
/// "STORAGE_READ_WRITE is exclusive" rule for same-buffer aliasing.
fn build_kernel_ro_u_ro_rw(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let storage = |read_only: bool| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: storage(true),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: storage(true),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: storage(false),
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// f16 shadow (rw) + uniform + f32 arena (rw) — `cast_f32_to_f16` only.
/// Separate from `build_kernel_3`: cast reads f32 written by a prior unary in
/// the same arena; other 3-binding kernels keep binding 2 read-only.
fn build_kernel_cast_f32_to_f16(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// f32 arena (rw) + uniform + f16 shadow (rw) — unary with CoopF16Vk mirror.
fn build_kernel_f32_rw_uniform_f16_rw(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

/// f16 shadow (read) + f32 arena (rw) + uniform — Vulkan/DX12 coop f16 matmul.
fn build_kernel_coop_f16_vk(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

fn try_build_kernel_coop_f16_vk(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Option<Kernel> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        build_kernel_coop_f16_vk(device, label, wgsl, entry_point)
    }))
    .ok()
}

fn build_kernel(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}

static MATMUL: OnceLock<Kernel> = OnceLock::new();
static MATMUL_WIDE: OnceLock<Kernel> = OnceLock::new();
static MATMUL_WIDE_NV: OnceLock<Kernel> = OnceLock::new();
static MATMUL_F16W: OnceLock<Kernel> = OnceLock::new();
static MATMUL_BF16W: OnceLock<Kernel> = OnceLock::new();
static MATMUL_F16_COMPUTE: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP16: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F32: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F32_EDGE: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F32_STRIDED: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F32_PORTABLE: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_WIDEN: OnceLock<Kernel> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_F32ACC_32: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static CAST_F32_TO_F16: OnceLock<Kernel> = OnceLock::new();
static BINARY: OnceLock<Kernel> = OnceLock::new();
static BINARY_C64: OnceLock<Kernel> = OnceLock::new();
static COMPLEX_CAST: OnceLock<Kernel> = OnceLock::new();
static COMPLEX_NORM_SQ: OnceLock<Kernel> = OnceLock::new();
static COMPLEX_NORM_SQ_BACKWARD: OnceLock<Kernel> = OnceLock::new();
static CONJUGATE_C64: OnceLock<Kernel> = OnceLock::new();
static FFT_BUTTERFLY_STAGE: OnceLock<Kernel> = OnceLock::new();
static UNARY: OnceLock<Kernel> = OnceLock::new();
static UNARY_F16_MIRROR: OnceLock<Kernel> = OnceLock::new();
static COMPARE: OnceLock<Kernel> = OnceLock::new();
static WHEREK: OnceLock<Kernel> = OnceLock::new();
static FMAK: OnceLock<Kernel> = OnceLock::new();
static ACTIVATION_BACKWARD: OnceLock<Kernel> = OnceLock::new();
static REDUCE: OnceLock<Kernel> = OnceLock::new();
static SOFTMAX: OnceLock<Kernel> = OnceLock::new();
static SOFTMAX_CROSS_ENTROPY: OnceLock<Kernel> = OnceLock::new();
static SOFTMAX_CROSS_ENTROPY_WITH_LOGITS: OnceLock<Kernel> = OnceLock::new();
static SOFTMAX_CROSS_ENTROPY_BWD: OnceLock<Kernel> = OnceLock::new();
static MAXPOOL2D_BWD: OnceLock<Kernel> = OnceLock::new();
static MAXPOOL3D_BWD: OnceLock<Kernel> = OnceLock::new();
static CONV3D_BWD_INPUT: OnceLock<Kernel> = OnceLock::new();
static CONV3D_BWD_WEIGHT: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM_BWD_INPUT: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM_BWD_GAMMA: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM_BWD_BETA: OnceLock<Kernel> = OnceLock::new();
static AXIAL_ROPE2D: OnceLock<Kernel> = OnceLock::new();
static RESIZE_NEAREST2X: OnceLock<Kernel> = OnceLock::new();
static FAKE_QUANTIZE_FIXED: OnceLock<Kernel> = OnceLock::new();
static FAKE_QUANTIZE_PERBATCH: OnceLock<Kernel> = OnceLock::new();
static ROUND_TO_FORMAT: OnceLock<Kernel> = OnceLock::new();
static DOUBLE_SINGLE: OnceLock<Kernel> = OnceLock::new();
static LAYERNORM: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM: OnceLock<Kernel> = OnceLock::new();
static GROUP_NORM_SPLIT: OnceLock<[Kernel; 3]> = OnceLock::new();
static RMS_NORM_BWD: OnceLock<Kernel> = OnceLock::new();
static RMS_NORM_BWD_PARAM: OnceLock<Kernel> = OnceLock::new();
static LAYER_NORM_BWD_INPUT: OnceLock<Kernel> = OnceLock::new();
static LAYER_NORM_BWD_GAMMA: OnceLock<Kernel> = OnceLock::new();
static LAYER_NORM_BWD_GAMMA_REDUCE: OnceLock<Kernel> = OnceLock::new();
static CUMSUM_BWD: OnceLock<Kernel> = OnceLock::new();
static ROPE_BWD: OnceLock<Kernel> = OnceLock::new();
static GATHER_BWD_ZERO: OnceLock<Kernel> = OnceLock::new();
static GATHER_BWD_ACC: OnceLock<Kernel> = OnceLock::new();
static CUMSUM: OnceLock<Kernel> = OnceLock::new();
static CUM_SCAN: OnceLock<Kernel> = OnceLock::new();
static FFT_GPU_RADIX2: OnceLock<Kernel> = OnceLock::new();
#[cfg(feature = "native-gpu-fft")]
static FFT_GPU_RADIX2_BIG: OnceLock<Kernel> = OnceLock::new();
#[cfg(feature = "native-gpu-fft")]
static FFT_GPU_BIG_R2: OnceLock<Kernel> = OnceLock::new();
#[cfg(feature = "native-gpu-fft")]
static FFT_GPU_BIG_R4: OnceLock<Kernel> = OnceLock::new();
#[cfg(feature = "native-gpu-fft")]
static FFT_GPU_BIG_R8: OnceLock<Kernel> = OnceLock::new();
#[cfg(feature = "native-gpu-fft")]
static FFT_GPU_R4_16K: OnceLock<Kernel> = OnceLock::new();
#[cfg(feature = "native-gpu-fft")]
static FFT_GPU_MULTIROW: OnceLock<Kernel> = OnceLock::new();
static FFT_GPU_BITREV: OnceLock<Kernel> = OnceLock::new();
static FFT_GPU_INNER: OnceLock<Kernel> = OnceLock::new();
static FFT_GPU_OUTER_R4: OnceLock<Kernel> = OnceLock::new();
static FFT_GPU_OUTER_R2: OnceLock<Kernel> = OnceLock::new();
static COPY: OnceLock<Kernel> = OnceLock::new();
static CAST: OnceLock<Kernel> = OnceLock::new();
static ELEMENTWISE_REGION: OnceLock<Kernel> = OnceLock::new();
static ELEMENTWISE_REGION_SPATIAL: OnceLock<Kernel> = OnceLock::new();
static TRANSPOSE: OnceLock<Kernel> = OnceLock::new();
static NARROW: OnceLock<Kernel> = OnceLock::new();
static CONCAT: OnceLock<Kernel> = OnceLock::new();
static GATHER: OnceLock<Kernel> = OnceLock::new();
static GATHER_FUSED: OnceLock<Kernel> = OnceLock::new();
static FFT_MAPPED: OnceLock<Kernel> = OnceLock::new();
static GATHER_SPLIT: OnceLock<Kernel> = OnceLock::new();
static GATHER_AXIS: OnceLock<Kernel> = OnceLock::new();
static ATTENTION: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_COOP: OnceLock<Kernel> = OnceLock::new();
static ATTENTION_BWD: OnceLock<Kernel> = OnceLock::new();
static ROPE: OnceLock<Kernel> = OnceLock::new();
static EXPAND: OnceLock<Kernel> = OnceLock::new();
static QUANTIZE_I8: OnceLock<Kernel> = OnceLock::new();
static DEQUANTIZE_I8: OnceLock<Kernel> = OnceLock::new();
static Q_MATMUL: OnceLock<Kernel> = OnceLock::new();
static Q_CONV2D: OnceLock<Kernel> = OnceLock::new();
static BN_INFER: OnceLock<Kernel> = OnceLock::new();
static BN_INFER_BWD_INPUT: OnceLock<Kernel> = OnceLock::new();
static BN_INFER_BWD_GAMMA: OnceLock<Kernel> = OnceLock::new();
static BN_INFER_BWD_BETA: OnceLock<Kernel> = OnceLock::new();
static SCALED_QUANT_SCALE: OnceLock<Kernel> = OnceLock::new();
static SCALED_QUANTIZE: OnceLock<Kernel> = OnceLock::new();
static SCALED_DEQUANTIZE: OnceLock<Kernel> = OnceLock::new();
static SCALED_MATMUL_DECODE: OnceLock<Kernel> = OnceLock::new();
static GATHER_ND: OnceLock<Kernel> = OnceLock::new();
static GATHER_ELEMENTS: OnceLock<Kernel> = OnceLock::new();
static SCATTER_ELEMENTS: OnceLock<Kernel> = OnceLock::new();
static SCATTER_ND_REDUCE: OnceLock<Kernel> = OnceLock::new();
static COPY_SANITIZE: OnceLock<Kernel> = OnceLock::new();
static ARGMAX: OnceLock<Kernel> = OnceLock::new();
static POOL2D: OnceLock<Kernel> = OnceLock::new();
static CONV2D: OnceLock<Kernel> = OnceLock::new();
static CONV1D_TILED: OnceLock<Kernel> = OnceLock::new();
static IM2COL2D: OnceLock<Kernel> = OnceLock::new();
static POOL1D: OnceLock<Kernel> = OnceLock::new();
static POOL3D: OnceLock<Kernel> = OnceLock::new();
static CONV1D: OnceLock<Kernel> = OnceLock::new();
static CONV3D: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE_W2: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE_W4: OnceLock<Kernel> = OnceLock::new();
static CONV3D_CTILE_W4C8: OnceLock<Kernel> = OnceLock::new();
static CONV3D_K3_C8: OnceLock<Kernel> = OnceLock::new();
static CONV3D_K333_C8: OnceLock<Kernel> = OnceLock::new();
static CONV3D_ARGMAX: OnceLock<Kernel> = OnceLock::new();
static CONV3D_TOPK: OnceLock<Kernel> = OnceLock::new();
static CONV_TRANSPOSE3D: OnceLock<Kernel> = OnceLock::new();
static SCATTER_ADD: OnceLock<Kernel> = OnceLock::new();
static TOPK: OnceLock<Kernel> = OnceLock::new();
static WELCH_PEAKS_GPU: OnceLock<Kernel> = OnceLock::new();
static UMAP_KNN: OnceLock<Kernel> = OnceLock::new();
static GROUPED_MATMUL: OnceLock<Kernel> = OnceLock::new();
static SCALED_GROUPED_MATMUL_DECODE: OnceLock<Kernel> = OnceLock::new();
static SAMPLE: OnceLock<Kernel> = OnceLock::new();
static SAMPLE_ROW: OnceLock<Kernel> = OnceLock::new();
static SELECTIVE_SCAN: OnceLock<Kernel> = OnceLock::new();
static GATED_DELTA_NET: OnceLock<Kernel> = OnceLock::new();
static MAMBA2: OnceLock<Kernel> = OnceLock::new();
static GRU: OnceLock<Kernel> = OnceLock::new();
static RNN: OnceLock<Kernel> = OnceLock::new();
static LSTM: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_MATMUL: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_MATMUL_MLX: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GGUF: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_ROWS8: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_Q4K16: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_Q6K16: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_Q5K16: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMV_GGUF_B32X16: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q1_0: OnceLock<Kernel> = OnceLock::new();
static DEQUANT_GEMM_Q8_0: OnceLock<Kernel> = OnceLock::new();
static MATMUL_BT: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_LN: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_LN_TEE: OnceLock<Kernel> = OnceLock::new();
static FUSED_RESIDUAL_RMS_NORM: OnceLock<Kernel> = OnceLock::new();
static ADA_LAYER_NORM: OnceLock<Kernel> = OnceLock::new();
static GATED_RESIDUAL: OnceLock<Kernel> = OnceLock::new();
static ADA_LAYER_NORM_BACKWARD: OnceLock<Kernel> = OnceLock::new();
static GATED_RESIDUAL_BACKWARD: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV_COOP_F32: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK_WIDEN: OnceLock<Kernel> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();
static MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC: OnceLock<Option<Kernel>> = OnceLock::new();

pub fn matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL.get_or_init(|| build_kernel(device, "rlx-wgpu matmul", MATMUL_WGSL, "matmul"))
}
/// `matmul_gemv` with `cols` columns per 256-thread workgroup and K split
/// `256 / cols` ways inside it. The shipped shader is the `cols = 32` case.
///
/// `cols = 64` is the exact form: a 64-thread workgroup, one thread per
/// column, K summed in order (`KSPLIT = 1`), so it rounds like `matmul.wgsl`
/// and CoopF32. The split forms (32 / 16 / 8) add K in a different order.
///
/// Fewer columns per workgroup means `n / cols` more workgroups: at a narrow
/// output (`n = 1024`, decode down/o projections) the 32-column form launches
/// 32 workgroups — ~1.6 per M4 Pro core — and runs at ~60 GB/s while the wide
/// `n = 6144` projection reaches ~150. Same single-pass reduction, no scratch.
pub fn matmul_gemv_kernel_cols(device: &wgpu::Device, cols: u32) -> &'static Kernel {
    static V64: OnceLock<Kernel> = OnceLock::new();
    static V16: OnceLock<Kernel> = OnceLock::new();
    static V8: OnceLock<Kernel> = OnceLock::new();
    let (cell, label) = match cols {
        64 => (&V64, "rlx-wgpu matmul_gemv exact"),
        16 => (&V16, "rlx-wgpu matmul_gemv c16"),
        8 => (&V8, "rlx-wgpu matmul_gemv c8"),
        _ => return matmul_gemv_kernel(device),
    };
    cell.get_or_init(|| {
        let ksplit = if cols == 64 { 1 } else { 256 / cols };
        let src = MATMUL_GEMV_WGSL
            .replace(
                "const COLS: u32 = 32u;",
                &format!("const COLS: u32 = {cols}u;"),
            )
            .replace(
                "const KSPLIT: u32 = 8u;",
                &format!("const KSPLIT: u32 = {ksplit}u;"),
            )
            .replace(
                "var<workgroup> partial: array<array<f32, 32>, 32>;",
                &format!(
                    "var<workgroup> partial: array<array<f32, {cols}>, {}>;",
                    ksplit * 4
                ),
            )
            .replace(
                "@compute @workgroup_size(32, 8)",
                &format!("@compute @workgroup_size({cols}, {ksplit})"),
            );
        build_kernel(device, label, &src, "matmul_gemv")
    })
}

/// Columns per workgroup for a decode GEMV of output width `n`.
///
/// 64, the in-order form, unless fast math is on
/// ([`crate::device::set_fast_math`]), which takes the faster 32-column
/// split-K form. `RLX_WGPU_GEMV_COLS` (64 / 32 / 16 / 8) pins it.
pub fn gemv_cols_for(n: u32) -> u32 {
    if let Some(c) = rlx_ir::env::var("RLX_WGPU_GEMV_COLS").and_then(|v| v.parse::<u32>().ok())
        && matches!(c, 8 | 16 | 32 | 64)
    {
        return c;
    }
    let _ = n;
    if crate::device::fast_math() { 32 } else { 64 }
}

/// `m ≤ 4` matrix-vector product (decode) — see `matmul_gemv.wgsl`.
pub fn matmul_gemv_kernel(device: &wgpu::Device) -> &'static Kernel {
    static MATMUL_GEMV: OnceLock<Kernel> = OnceLock::new();
    MATMUL_GEMV.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_gemv",
            MATMUL_GEMV_WGSL,
            "matmul_gemv",
        )
    })
}
pub fn matmul_wide_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_WIDE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_wide",
            MATMUL_WIDE_WGSL,
            "matmul_wide",
        )
    })
}
/// 64×64 / 256-thread variant for discrete GPUs (Vulkan path).
/// Vectorised 64×64 wide tile — see `matmul_wide_vec4.wgsl`. Measured 2.8×
/// `matmul_wide` on an M4 Pro and bit-identical to it.
pub fn matmul_wide_vec4_kernel(device: &wgpu::Device) -> &'static Kernel {
    static MATMUL_WIDE_VEC4: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();
    MATMUL_WIDE_VEC4.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_wide_vec4",
            MATMUL_WIDE_VEC4_WGSL,
            "matmul_wide_vec4",
        )
    })
}

pub fn matmul_wide_nv_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_WIDE_NV.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_wide_nv",
            MATMUL_WIDE_NV_WGSL,
            "matmul_wide_nv",
        )
    })
}
/// f16-weight matmul (f32 compute). Returns Some only when the device
/// exposes the `SHADER_F16` feature. EXPERIMENTAL: currently slower
/// than the f32 baseline on Apple Silicon — kept as foundation; see
/// `matmul_f16w.wgsl` for the empirical analysis.
pub fn matmul_f16w_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(MATMUL_F16W.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu matmul_f16w",
            MATMUL_F16W_WGSL,
            "matmul_f16w",
        )
    }))
}
/// Packed-BF16-weight matmul (f32 compute). Reads B as `array<u32>`
/// (two bf16 per word) and unpacks `bitcast<f32>(bits << 16)` in-shader,
/// so it reads HALF the B bytes vs the widened-f32 arena path and stays
/// bit-exact to a bf16-rounded f32 matmul. Pure WGSL u32 ops — available
/// on every device (no `SHADER_F16` needed).
pub fn matmul_bf16w_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_BF16W.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu matmul_bf16w",
            MATMUL_BF16W_WGSL,
            "matmul_bf16w",
        )
    })
}
/// `m ≤ 4` (decode) form of [`matmul_bf16w_kernel`]: one thread per output
/// column, K in order, so bit-identical to it; same bindings — see
/// `matmul_gemv_bf16w.wgsl`.
pub fn matmul_gemv_bf16w_kernel(device: &wgpu::Device) -> &'static Kernel {
    static MATMUL_GEMV_BF16W: OnceLock<Kernel> = OnceLock::new();
    MATMUL_GEMV_BF16W.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu matmul_gemv_bf16w",
            MATMUL_GEMV_BF16W_WGSL,
            "matmul_gemv_bf16w",
        )
    })
}
/// f16-compute matmul: f16 operands, f16 multiply, f32 accumulator.
/// Targets the 2× f16 ALU throughput on Apple Silicon. Returns Some
/// only when the device exposes `SHADER_F16`.
pub fn matmul_f16_compute_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(MATMUL_F16_COMPUTE.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu matmul_f16_compute",
            MATMUL_F16_COMPUTE_WGSL,
            "matmul_f16_compute",
        )
    }))
}
/// Cooperative-matrix matmul (8×8 tiles, hardware GEMM units).
/// Lowers to MSL `simdgroup_matrix` on Metal and SPIR-V's
/// `OpCooperativeMatrixMulAddKHR` on Vulkan. Returns Some only when
/// the device exposes both `SHADER_F16` and
/// `EXPERIMENTAL_COOPERATIVE_MATRIX`.
pub fn matmul_coop16_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::SHADER_F16)
        || !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || !crate::device::coop_f16_8x8_supported()
    {
        return None;
    }
    Some(MATMUL_COOP16.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu matmul_coop16",
            MATMUL_COOP16_WGSL,
            "matmul_coop16",
        )
    }))
}
/// Pure-f32 cooperative-matrix matmul. No SHADER_F16 needed — uses
/// `coop_mat8x8<f32>` throughout (lowers to `simdgroup_float8x8` on
/// Apple). Returns None if the cooperative-matrix feature is missing
/// OR if the device's WGSL→backend lowering can't compile it (some
/// implementations only expose half-precision coop matrices).
pub fn matmul_coop_f32_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        return None;
    }
    Some(MATMUL_COOP_F32.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_coop_f32",
            MATMUL_COOP_F32_WGSL,
            "matmul_coop_f32",
        )
    }))
}
/// Edge-tolerant Metal CoopF32 (`matmul_coop_f32_edge.wgsl`): any K / N, B may
/// be an activation. Same bind layout and grid as [`matmul_coop_f32_kernel`].
pub fn matmul_coop_f32_edge_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    Some(MATMUL_COOP_F32_EDGE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_coop_f32_edge",
            MATMUL_COOP_F32_EDGE_WGSL,
            "matmul_coop_f32_edge",
        )
    }))
}
/// `matmul_coop_f32_strided.wgsl` — batched matmul reading A and B through
/// strided views (see [`MatmulStridedParams`]). Metal + cooperative matrix only.
pub fn matmul_coop_f32_strided_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    Some(MATMUL_COOP_F32_STRIDED.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_coop_f32_strided",
            MATMUL_COOP_F32_STRIDED_WGSL,
            "matmul_coop_f32_strided",
        )
    }))
}
/// True when the aligned Metal CoopF32 kernel can take this shape directly.
pub fn coop_f32_metal_aligned(k: u32, n: u32) -> bool {
    k.is_multiple_of(8) && n.is_multiple_of(32)
}
/// The CoopF32 kernel for one matmul. The bind group (built at compile time)
/// and the pipeline (set at dispatch) must both come from here so they agree.
pub fn matmul_coop_f32_kernel_for(
    device: &wgpu::Device,
    k: u32,
    n: u32,
) -> Option<&'static Kernel> {
    if matches!(
        crate::device::wgpu_device().map(|d| d.backend),
        Some(wgpu::Backend::Metal)
    ) && !coop_f32_metal_aligned(k, n)
    {
        return matmul_coop_f32_edge_kernel(device);
    }
    matmul_coop_f32_active_kernel(device)
}
/// Vulkan/DX12-oriented coop f32 matmul (`coopLoad`, 8×8 workgroups).
pub fn matmul_coop_f32_portable_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    let feats = device.features();
    if !feats.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        || !crate::device::coop_f32_8x8_supported()
    {
        return None;
    }
    Some(MATMUL_COOP_F32_PORTABLE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_coop_f32_portable",
            MATMUL_COOP_F32_PORTABLE_WGSL,
            "matmul_coop_f32_portable",
        )
    }))
}
fn coop_f16_vk_device_ready(device: &wgpu::Device) -> bool {
    // Cooperative-matrix Vulkan/DX12 matmul is OFF by default — see
    // `coop_f16_vk_eligible` in `backend.rs` for the rationale. Opt in
    // with `RLX_WGPU_COOP_F16_VK_ENABLE=1`. Legacy
    // `RLX_WGPU_COOP_F16_VK_DISABLE=1` also fully disables.
    if rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_DISABLE")
        || !rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_ENABLE")
    {
        return false;
    }
    device.features().contains(wgpu::Features::SHADER_F16)
        && device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        && crate::device::coop_f16_16x16_supported()
        && crate::device::coop_discrete_backend()
}

fn coop_f16_vk_f32acc_device_ready(device: &wgpu::Device) -> bool {
    coop_f16_vk_device_ready(device) && crate::device::coop_f16_16x16_f32_acc_supported()
}

/// The 32×32-block f32-accumulator coop kernel (one subgroup, 2×2 tiles). Same
/// bind layout and params as [`matmul_coop_f16_vulkan_f32acc_kernel`]; dispatch
/// `(m / 32, n / 32, batch)`, so M and N must be multiples of 32.
pub fn matmul_coop_f16_vulkan_f32acc_32_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_F32ACC_32
        .get_or_init(|| {
            try_build_kernel_coop_f16_vk(
                device,
                "rlx-wgpu matmul_coop_f16_vulkan_f32acc_32",
                MATMUL_COOP_F16_VULKAN_F32ACC_32_WGSL,
                "matmul_coop_f16_vulkan_f32acc_32",
            )
        })
        .as_ref()
}

pub fn matmul_coop_f16_vulkan_f32acc_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_F32ACC
        .get_or_init(|| {
            try_build_kernel_coop_f16_vk(
                device,
                "rlx-wgpu matmul_coop_f16_vulkan_f32acc",
                MATMUL_COOP_F16_VULKAN_F32ACC_WGSL,
                "matmul_coop_f16_vulkan_f32acc",
            )
        })
        .as_ref()
}

pub fn matmul_coop_f16_vulkan_widen_f32acc_kernel(
    device: &wgpu::Device,
) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC
        .get_or_init(|| {
            try_build_kernel_coop_f16_vk(
                device,
                "rlx-wgpu matmul_coop_f16_vulkan_widen_f32acc",
                MATMUL_COOP_F16_VULKAN_WIDEN_F32ACC_WGSL,
                "matmul_coop_f16_vulkan_widen_f32acc",
            )
        })
        .as_ref()
}

pub(crate) fn coop_f16_vk_use_f32acc(device: &wgpu::Device) -> bool {
    !rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_NO_F32ACC")
        && matmul_coop_f16_vulkan_f32acc_kernel(device).is_some()
}

fn pick_coop_f16_vk_matmul(
    device: &wgpu::Device,
    n: u32,
    loadt: fn(&wgpu::Device) -> Option<&'static Kernel>,
    loadt_f32acc: fn(&wgpu::Device) -> Option<&'static Kernel>,
    widen: fn(&wgpu::Device) -> Option<&'static Kernel>,
    widen_f32acc: fn(&wgpu::Device) -> Option<&'static Kernel>,
) -> Option<&'static Kernel> {
    let f32acc = coop_f16_vk_use_f32acc(device);
    // WHICH B-LOAD IS CORRECT IS MEASURED, NOT GUESSED.
    //
    // `matmul_coop_f16_vulkan.wgsl` and `..._widen.wgsl` differ by exactly one
    // token — `coopLoadT` vs `coopLoad` on B — against the same `b_ptr` and the
    // same `params.n` stride. This used to pick between them on `n > 768`. A
    // memory layout is a property of the bytes, not of N: the same buffer cannot
    // be row-major at n=768 and column-major at n=769, so at most one of the two
    // is right and the threshold was serving a transposed product to one half of
    // the N range. `f16_vk_widen_choice` runs a non-commuting probe on the actual
    // device (memoized) and returns the variant that computes `a·b`, keeping the
    // old size-based preference only as a tie-break between two correct kernels.
    //
    // `None` means neither variant is correct here. `derive_matmul_compute`
    // gates on the same probe so this path should already be ineligible, but
    // refuse anyway rather than hand back a kernel known to produce wrong
    // numbers.
    let widen_b = crate::coop_probe::f16_vk_widen_choice(n, f32acc)?;
    if f32acc {
        if widen_b {
            return widen_f32acc(device).or_else(|| loadt_f32acc(device));
        }
        return loadt_f32acc(device);
    }
    if widen_b {
        widen(device).or_else(|| loadt(device))
    } else {
        loadt(device)
    }
}

/// Matmul CoopF16Vk kernel for column count `n`.
pub fn matmul_coop_f16_vulkan_active_kernel(
    device: &wgpu::Device,
    n: u32,
) -> Option<&'static Kernel> {
    pick_coop_f16_vk_matmul(
        device,
        n,
        matmul_coop_f16_vulkan_kernel,
        matmul_coop_f16_vulkan_f32acc_kernel,
        matmul_coop_f16_vulkan_widen_kernel,
        matmul_coop_f16_vulkan_widen_f32acc_kernel,
    )
}

pub fn matmul_coop_f16_vulkan_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    Some(MATMUL_COOP_F16_VULKAN.get_or_init(|| {
        build_kernel_coop_f16_vk(
            device,
            "rlx-wgpu matmul_coop_f16_vulkan",
            MATMUL_COOP_F16_VULKAN_WGSL,
            "matmul_coop_f16_vulkan",
        )
    }))
}
/// N above which coop may use the row-major B-load variant (`RLX_WGPU_COOP_F16_VK_LARGE_N`).
pub const COOP_F16_VK_WIDEN_N: u32 = 768;

/// Use `coopLoad` on B instead of `coopLoadT` when N > 768 and `RLX_WGPU_COOP_F16_VK_LOAD_T` is unset.
pub fn coop_f16_vk_widen_b_load(n: u32) -> bool {
    n > COOP_F16_VK_WIDEN_N && !rlx_ir::env::flag("RLX_WGPU_COOP_F16_VK_LOAD_T")
}

pub fn matmul_coop_f16_vulkan_widen_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    Some(MATMUL_COOP_F16_VULKAN_WIDEN.get_or_init(|| {
        build_kernel_coop_f16_vk(
            device,
            "rlx-wgpu matmul_coop_f16_vulkan_widen",
            MATMUL_COOP_F16_VULKAN_WIDEN_WGSL,
            "matmul_coop_f16_vulkan_widen",
        )
    }))
}
pub fn coop_f16_vk_f32acc_available(device: &wgpu::Device) -> bool {
    matmul_coop_f16_vulkan_f32acc_kernel(device).is_some()
}
/// CoopF32 kernel for the active wgpu backend (Metal simdgroup vs Vulkan/DX12 portable).
pub fn matmul_coop_f32_active_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    match crate::device::wgpu_device().map(|d| d.backend) {
        Some(wgpu::Backend::Metal) => matmul_coop_f32_kernel(device),
        Some(wgpu::Backend::Vulkan) | Some(wgpu::Backend::Dx12) => {
            matmul_coop_f32_portable_kernel(device)
        }
        _ => None,
    }
}
/// Wide f32 matmul kernel for the active backend.
/// Which wide-tile matmul kernel this adapter uses, and its output tile height.
///
/// The kernel and the dispatch grid MUST be derived from this one function.
/// They were previously chosen by two separate `matches!(backend, ...)`
/// expressions, which is the same shape of bug as the cooperative-matrix
/// base/widen split: two places deciding the same thing, free to disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideVariant {
    /// `matmul_wide` — 32×64 tile, 64 threads. Scalar; ~2.5% of peak.
    Std,
    /// `matmul_wide_nv` — 64×64 tile, 256 threads. Scalar.
    Nv,
    /// `matmul_wide_vec4` — 64×64 tile, 256 threads, `vec4` tiles. Default:
    /// measured 3.0–4.4× `Std` on an M4 Pro and bit-identical to it
    /// (`tests/matmul_vec4_parity.rs`).
    Vec4,
}

impl WideVariant {
    /// Output rows per workgroup — the `m` divisor for the dispatch grid. All
    /// three variants are 64 columns wide.
    pub fn tile_m(self) -> u32 {
        match self {
            WideVariant::Std => 32,
            WideVariant::Nv | WideVariant::Vec4 => 64,
        }
    }
}

/// Escape hatches: `RLX_WGPU_WIDE_STD` / `RLX_WGPU_WIDE_NV` pin the older
/// scalar kernels, for A/B measurement or if a driver mishandles the vectorised
/// one.
pub fn wide_variant() -> WideVariant {
    if rlx_ir::env::flag("RLX_WGPU_WIDE_STD") {
        return WideVariant::Std;
    }
    if rlx_ir::env::flag("RLX_WGPU_WIDE_NV") {
        return WideVariant::Nv;
    }
    WideVariant::Vec4
}

pub fn matmul_wide_active_kernel(device: &wgpu::Device) -> &'static Kernel {
    match wide_variant() {
        WideVariant::Std => matmul_wide_kernel(device),
        WideVariant::Nv => matmul_wide_nv_kernel(device),
        WideVariant::Vec4 => matmul_wide_vec4_kernel(device),
    }
}

/// Mirrors a region of the f32 arena into the f16 shadow buffer.
/// Used before `matmul_coop16` for the matmul's activation operand
/// (intermediate activations don't go through `set_param` /
/// `write_f32`, so they aren't in the f16 buffer otherwise).
pub fn cast_f32_to_f16_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(CAST_F32_TO_F16.get_or_init(|| {
        build_kernel_cast_f32_to_f16(
            device,
            "rlx-wgpu cast_f32_to_f16",
            CAST_F32_TO_F16_WGSL,
            "cast_f32_to_f16",
        )
    }))
}
pub fn binary_kernel(device: &wgpu::Device) -> &'static Kernel {
    BINARY.get_or_init(|| build_kernel(device, "rlx-wgpu binary", BINARY_WGSL, "binary"))
}
pub fn binary_c64_kernel(device: &wgpu::Device) -> &'static Kernel {
    BINARY_C64.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu binary_c64",
            BINARY_C64_WGSL,
            "binary_c64_main",
        )
    })
}
pub fn complex_cast_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPLEX_CAST.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu complex_cast",
            COMPLEX_CAST_WGSL,
            "complex_cast_main",
        )
    })
}
pub fn complex_norm_sq_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPLEX_NORM_SQ.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu complex_norm_sq",
            COMPLEX_WIRINGER_WGSL,
            "complex_norm_sq",
        )
    })
}
pub fn complex_norm_sq_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPLEX_NORM_SQ_BACKWARD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu complex_norm_sq_backward",
            COMPLEX_WIRINGER_WGSL,
            "complex_norm_sq_backward",
        )
    })
}
pub fn conjugate_c64_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONJUGATE_C64.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conjugate_c64",
            COMPLEX_WIRINGER_WGSL,
            "conjugate_c64",
        )
    })
}
pub fn fft_butterfly_stage_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_BUTTERFLY_STAGE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_butterfly_stage",
            FFT_BUTTERFLY_STAGE_WGSL,
            "fft_butterfly_stage",
        )
    })
}
pub fn unary_kernel(device: &wgpu::Device) -> &'static Kernel {
    UNARY.get_or_init(|| build_kernel(device, "rlx-wgpu unary", UNARY_WGSL, "unary"))
}
pub fn unary_f16_mirror_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device.features().contains(wgpu::Features::SHADER_F16) {
        return None;
    }
    Some(UNARY_F16_MIRROR.get_or_init(|| {
        build_kernel_f32_rw_uniform_f16_rw(
            device,
            "rlx-wgpu unary_f16_mirror",
            UNARY_F16_MIRROR_WGSL,
            "unary_f16_mirror",
        )
    }))
}
pub fn compare_kernel(device: &wgpu::Device) -> &'static Kernel {
    COMPARE.get_or_init(|| build_kernel(device, "rlx-wgpu compare", COMPARE_WGSL, "compare"))
}
pub fn where_kernel(device: &wgpu::Device) -> &'static Kernel {
    WHEREK.get_or_init(|| build_kernel(device, "rlx-wgpu where", WHERE_WGSL, "where_select"))
}
pub fn fma_kernel(device: &wgpu::Device) -> &'static Kernel {
    FMAK.get_or_init(|| build_kernel(device, "rlx-wgpu fma", FMA_WGSL, "fma_main"))
}
pub fn activation_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    ACTIVATION_BACKWARD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu activation_backward",
            ACTIVATION_BACKWARD_WGSL,
            "activation_backward",
        )
    })
}
pub fn reduce_kernel(device: &wgpu::Device) -> &'static Kernel {
    REDUCE.get_or_init(|| build_kernel(device, "rlx-wgpu reduce", REDUCE_WGSL, "reduce"))
}
pub fn softmax_kernel(device: &wgpu::Device) -> &'static Kernel {
    SOFTMAX.get_or_init(|| build_kernel(device, "rlx-wgpu softmax", SOFTMAX_WGSL, "softmax"))
}
pub fn softmax_cross_entropy_kernel(device: &wgpu::Device) -> &'static Kernel {
    SOFTMAX_CROSS_ENTROPY.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu softmax_cross_entropy",
            SOFTMAX_CROSS_ENTROPY_WGSL,
            "softmax_cross_entropy",
        )
    })
}
pub fn softmax_cross_entropy_with_logits_kernel(device: &wgpu::Device) -> &'static Kernel {
    SOFTMAX_CROSS_ENTROPY_WITH_LOGITS.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu softmax_cross_entropy_with_logits",
            SOFTMAX_CROSS_ENTROPY_WGSL,
            "softmax_cross_entropy_with_logits",
        )
    })
}
pub fn softmax_cross_entropy_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    SOFTMAX_CROSS_ENTROPY_BWD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu softmax_cross_entropy_backward",
            SOFTMAX_CROSS_ENTROPY_BWD_WGSL,
            "softmax_cross_entropy_backward",
        )
    })
}
pub fn maxpool2d_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    MAXPOOL2D_BWD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu maxpool2d_backward",
            MAXPOOL2D_BWD_WGSL,
            "maxpool2d_backward",
        )
    })
}
pub fn maxpool3d_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    MAXPOOL3D_BWD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu maxpool3d_backward",
            MAXPOOL3D_BWD_WGSL,
            "maxpool3d_backward",
        )
    })
}
pub fn conv3d_backward_input_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_BWD_INPUT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_backward_input",
            CONV3D_BWD_INPUT_WGSL,
            "conv3d_backward_input",
        )
    })
}
pub fn conv3d_backward_weight_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_BWD_WEIGHT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_backward_weight",
            CONV3D_BWD_WEIGHT_WGSL,
            "conv3d_backward_weight",
        )
    })
}
pub fn group_norm_backward_input_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUP_NORM_BWD_INPUT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu group_norm_bwd_input",
            GROUP_NORM_BWD_WGSL,
            "group_norm_bwd_input",
        )
    })
}
pub fn group_norm_backward_gamma_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUP_NORM_BWD_GAMMA.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu group_norm_bwd_gamma",
            GROUP_NORM_BWD_WGSL,
            "group_norm_bwd_gamma",
        )
    })
}
pub fn group_norm_backward_beta_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUP_NORM_BWD_BETA.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu group_norm_bwd_beta",
            GROUP_NORM_BWD_WGSL,
            "group_norm_bwd_beta",
        )
    })
}
pub fn resize_nearest2x_kernel(device: &wgpu::Device) -> &'static Kernel {
    RESIZE_NEAREST2X.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu resize_nearest2x",
            RESIZE_NEAREST2X_WGSL,
            "resize_nearest2x",
        )
    })
}
pub fn axial_rope2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    AXIAL_ROPE2D.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu axial_rope2d",
            AXIAL_ROPE2D_WGSL,
            "axial_rope2d",
        )
    })
}
pub fn fake_quantize_fixed_kernel(device: &wgpu::Device) -> &'static Kernel {
    FAKE_QUANTIZE_FIXED.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fake_quantize_fixed",
            FAKE_QUANTIZE_WGSL,
            "fake_quantize_fixed",
        )
    })
}
pub fn fake_quantize_perbatch_kernel(device: &wgpu::Device) -> &'static Kernel {
    FAKE_QUANTIZE_PERBATCH.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fake_quantize_perbatch",
            FAKE_QUANTIZE_WGSL,
            "fake_quantize_perbatch",
        )
    })
}
pub fn double_single_kernel(device: &wgpu::Device) -> &'static Kernel {
    DOUBLE_SINGLE.get_or_init(|| {
        // Guarded prelude: wgpu compiles Metal shaders with fast math on.
        let src = format!(
            "{}\n{DOUBLE_SINGLE_WGSL}",
            rlxsl::dw::wgsl_fast_math_guarded()
        );
        build_kernel(device, "rlx-wgpu double_single", &src, "double_single")
    })
}
pub fn round_to_format_kernel(device: &wgpu::Device) -> &'static Kernel {
    ROUND_TO_FORMAT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu round_to_format",
            ROUND_TO_FORMAT_WGSL,
            "round_to_format",
        )
    })
}
pub fn layernorm_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYERNORM.get_or_init(|| build_kernel(device, "rlx-wgpu layernorm", LAYERNORM_WGSL, "norm"))
}
/// A conv3d (`conv3d_ctile*`, `conv3d_argmax`), group-norm or `copy` entry point
/// whose output is its own binding: binding 0 the window holding the input
/// (and the staged weights), 1 the parameters, 2 the output's window. For an
/// arena striped past one storage binding, where an op's input and output lie
/// in different stripes and no single window holds both. The two windows are
/// disjoint ranges of the arena, so both may be writable storage.
pub fn two_window_kernel(device: &wgpu::Device, entry: &'static str) -> &'static Kernel {
    static KERNELS: OnceLock<
        std::sync::Mutex<std::collections::HashMap<&'static str, &'static Kernel>>,
    > = OnceLock::new();
    let map = KERNELS.get_or_init(Default::default);
    let mut map = map.lock().unwrap();
    map.entry(entry).or_insert_with(|| {
        let src = if entry == "copy" {
            COPY_TWO_WINDOW_WGSL
        } else if entry.starts_with("group_norm") {
            GROUP_NORM_SPLIT_WGSL
        } else {
            CONV3D_CTILE_SPLIT_WGSL
        };
        let module = kernel_module(device, "rlx-wgpu two-window", src);
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entry_of = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rlx-wgpu two-window"),
            entries: &[
                entry_of(0, storage),
                entry_of(
                    1,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry_of(2, storage),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rlx-wgpu two-window"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Box::leak(Box::new(Kernel { pipeline, bgl }))
    })
}

/// A conv3d or group-norm entry point for half-packed activations
/// (`unfuse::pack_half_activations`): the pipeline's `IN_HALF` / `OUT_HALF`
/// overrides from `half` (bit 0 / bit 1), on one binding (`arena` + uniform)
/// or two windows (`two`, [`two_window_kernel`]'s layout). The same shader
/// source; the compiler folds the branches away.
pub fn half_kernel(
    device: &wgpu::Device,
    entry: &'static str,
    two: bool,
    half: u32,
) -> &'static Kernel {
    type Key = (&'static str, bool, u32);
    static KERNELS: OnceLock<std::sync::Mutex<std::collections::HashMap<Key, &'static Kernel>>> =
        OnceLock::new();
    let map = KERNELS.get_or_init(Default::default);
    let mut map = map.lock().unwrap();
    map.entry((entry, two, half)).or_insert_with(|| {
        let norm = entry.starts_with("group_norm");
        let src = match (norm, two) {
            (true, true) => GROUP_NORM_SPLIT_WGSL,
            (true, false) => GROUP_NORM_WGSL,
            (false, true) => CONV3D_CTILE_SPLIT_WGSL,
            (false, false) => CONV3D_CTILE_WGSL,
        };
        let module = kernel_module(device, "rlx-wgpu half", src);
        let storage = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entry_of = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let uniform = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let entries = [
            entry_of(0, storage),
            entry_of(1, uniform),
            entry_of(2, storage),
        ];
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rlx-wgpu half"),
            entries: if two { &entries[..] } else { &entries[..2] },
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rlx-wgpu half"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let constants = [
            ("IN_HALF", f64::from(half & 1)),
            ("OUT_HALF", f64::from((half >> 1) & 1)),
        ];
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            cache: None,
        });
        Box::leak(Box::new(Kernel { pipeline, bgl }))
    })
}

pub fn group_norm_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUP_NORM
        .get_or_init(|| build_kernel(device, "rlx-wgpu group_norm", GROUP_NORM_WGSL, "group_norm"))
}
/// `group_norm.wgsl`'s split form — partial, apply, head — for a norm whose
/// `GroupNormParams::chunks > 1`; same bind-group layout as [`group_norm_kernel`].
pub fn group_norm_split_kernels(device: &wgpu::Device) -> &'static [Kernel; 3] {
    GROUP_NORM_SPLIT.get_or_init(|| {
        [
            build_kernel(
                device,
                "rlx-wgpu group_norm_partial",
                GROUP_NORM_WGSL,
                "group_norm_partial",
            ),
            build_kernel(
                device,
                "rlx-wgpu group_norm_apply",
                GROUP_NORM_WGSL,
                "group_norm_apply",
            ),
            build_kernel(
                device,
                "rlx-wgpu group_norm_head",
                GROUP_NORM_WGSL,
                "group_norm_head",
            ),
        ]
    })
}
pub fn rms_norm_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    RMS_NORM_BWD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu rms_norm_bwd",
            RMS_NORM_BWD_WGSL,
            "rms_norm_bwd",
        )
    })
}
pub fn rms_norm_backward_param_kernel(device: &wgpu::Device) -> &'static Kernel {
    RMS_NORM_BWD_PARAM.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu rms_norm_bwd_param",
            RMS_NORM_BWD_WGSL,
            "rms_norm_bwd_param",
        )
    })
}
pub fn layer_norm_backward_input_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYER_NORM_BWD_INPUT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu layer_norm_bwd_input",
            LAYER_NORM_BWD_WGSL,
            "layer_norm_bwd_input",
        )
    })
}
pub fn layer_norm_backward_gamma_partial_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYER_NORM_BWD_GAMMA.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu layer_norm_bwd_gamma_partial",
            LAYER_NORM_BWD_WGSL,
            "layer_norm_bwd_gamma_partial",
        )
    })
}

pub fn layer_norm_backward_gamma_reduce_kernel(device: &wgpu::Device) -> &'static Kernel {
    LAYER_NORM_BWD_GAMMA_REDUCE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu layer_norm_bwd_gamma_reduce",
            LAYER_NORM_BWD_WGSL,
            "layer_norm_bwd_gamma_reduce",
        )
    })
}
pub fn cumsum_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    CUMSUM_BWD
        .get_or_init(|| build_kernel(device, "rlx-wgpu cumsum_bwd", CUMSUM_BWD_WGSL, "cumsum_bwd"))
}
pub fn rope_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    ROPE_BWD.get_or_init(|| build_kernel(device, "rlx-wgpu rope_bwd", ROPE_BWD_WGSL, "rope_bwd"))
}
pub fn gather_backward_zero_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_BWD_ZERO.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu gather_bwd_zero",
            GATHER_BWD_WGSL,
            "gather_bwd_zero",
        )
    })
}
pub fn gather_backward_acc_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_BWD_ACC.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu gather_bwd_acc",
            GATHER_BWD_WGSL,
            "gather_bwd_acc",
        )
    })
}
pub fn cumsum_kernel(device: &wgpu::Device) -> &'static Kernel {
    CUMSUM.get_or_init(|| build_kernel(device, "rlx-wgpu cumsum", CUMSUM_WGSL, "cumsum"))
}
pub fn cum_scan_kernel(device: &wgpu::Device) -> &'static Kernel {
    CUM_SCAN.get_or_init(|| build_kernel(device, "rlx-wgpu cum_scan", CUM_SCAN_WGSL, "cum_scan"))
}
pub fn fft_gpu_radix2_full_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_RADIX2.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_radix2_full",
            FFT_GPU_WGSL,
            "fft_radix2_full",
        )
    })
}
/// native-gpu-fft: single-kernel on-chip FFT for n in (1024, 2048] (16 KB).
#[cfg(feature = "native-gpu-fft")]
pub fn fft_gpu_radix2_full_big_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_RADIX2_BIG.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_radix2_full_big",
            FFT_GPU_WGSL,
            "fft_radix2_full_big",
        )
    })
}
/// native-gpu-fft: 32 KB on-chip kernels (n<=4096). Only call when the device
/// reports >=32 KB workgroup storage — pipeline creation otherwise exceeds the
/// limit.
#[cfg(feature = "native-gpu-fft")]
pub fn fft_gpu_big_r2_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_BIG_R2.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_radix2_big",
            FFT_GPU_BIG_WGSL,
            "fft_radix2_big",
        )
    })
}
#[cfg(feature = "native-gpu-fft")]
pub fn fft_gpu_big_r4_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_BIG_R4.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_radix4_big",
            FFT_GPU_BIG_WGSL,
            "fft_radix4_big",
        )
    })
}
#[cfg(feature = "native-gpu-fft")]
pub fn fft_gpu_big_r8_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_BIG_R8.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_radix8_big",
            FFT_GPU_BIG_WGSL,
            "fft_radix8_big",
        )
    })
}
/// native-gpu-fft: portable 16 KB radix-4 (n<=2048); no device-limit gate.
#[cfg(feature = "native-gpu-fft")]
pub fn fft_gpu_r4_16k_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_R4_16K.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_radix4_16k",
            FFT_GPU_R4_16K_WGSL,
            "fft_radix4_16k",
        )
    })
}
/// native-gpu-fft: multi-row small-n FFT (16 KB); no device-limit gate.
#[cfg(feature = "native-gpu-fft")]
pub fn fft_gpu_multirow_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_MULTIROW.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_multirow",
            FFT_GPU_MULTIROW_WGSL,
            "fft_multirow",
        )
    })
}
pub fn fft_gpu_bit_reverse_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_BITREV.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_bit_reverse",
            FFT_GPU_WGSL,
            "fft_bit_reverse",
        )
    })
}
pub fn fft_gpu_inner_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_INNER
        .get_or_init(|| build_kernel(device, "rlx-wgpu fft_inner", FFT_GPU_WGSL, "fft_inner"))
}
pub fn fft_gpu_outer_r4_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_OUTER_R4.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_outer_r4",
            FFT_GPU_WGSL,
            "fft_outer_r4",
        )
    })
}
pub fn fft_gpu_outer_r2_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_GPU_OUTER_R2.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fft_outer_r2",
            FFT_GPU_WGSL,
            "fft_outer_r2",
        )
    })
}
pub fn copy_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY.get_or_init(|| build_kernel(device, "rlx-wgpu copy", COPY_WGSL, "copy"))
}

static RNG_NORMAL_PHILOX: OnceLock<Kernel> = OnceLock::new();
static RNG_UNIFORM_PHILOX: OnceLock<Kernel> = OnceLock::new();
static RNG_FILL_ZERO: OnceLock<Kernel> = OnceLock::new();
pub fn rng_normal_philox_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNG_NORMAL_PHILOX.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu rng_normal_philox",
            RNG_PHILOX_WGSL,
            "rng_normal_philox",
        )
    })
}
pub fn rng_uniform_philox_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNG_UNIFORM_PHILOX.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu rng_uniform_philox",
            RNG_PHILOX_WGSL,
            "rng_uniform_philox",
        )
    })
}
pub fn rng_fill_zero_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNG_FILL_ZERO.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu rng_fill_zero",
            RNG_PHILOX_WGSL,
            "rng_fill_zero",
        )
    })
}

static FUSED_SWIGLU: OnceLock<Kernel> = OnceLock::new();
pub fn fused_swiglu_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_SWIGLU.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fused_swiglu",
            FUSED_SWIGLU_WGSL,
            "fused_swiglu",
        )
    })
}

static FUSED_CONV_BIAS_ACT: OnceLock<Kernel> = OnceLock::new();
pub fn fused_conv_bias_act_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_CONV_BIAS_ACT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fused_conv_bias_act",
            FUSED_CONV_BIAS_ACT_WGSL,
            "fused_conv_bias_act",
        )
    })
}
pub fn cast_kernel(device: &wgpu::Device) -> &'static Kernel {
    CAST.get_or_init(|| build_kernel(device, "rlx-wgpu cast", CAST_WGSL, "cast_main"))
}
pub fn elementwise_region_kernel(device: &wgpu::Device) -> &'static Kernel {
    // Region params bind as a STORAGE buffer (not uniform) — WGSL's
    // uniform-storage spec requires 16-byte stride for `array<T, N>`,
    // which our packed `array<u32, N>` chain layout doesn't satisfy.
    // Storage allows arbitrary stride.
    ELEMENTWISE_REGION.get_or_init(|| {
        build_kernel_region(
            device,
            "rlx-wgpu elementwise_region",
            ELEMENTWISE_REGION_WGSL,
            "elementwise_region",
        )
    })
}

pub fn elementwise_region_spatial_kernel(device: &wgpu::Device) -> &'static Kernel {
    ELEMENTWISE_REGION_SPATIAL.get_or_init(|| {
        build_kernel_region(
            device,
            "rlx-wgpu elementwise_region_spatial",
            ELEMENTWISE_REGION_WGSL,
            "elementwise_region_spatial",
        )
    })
}

static BATCH_ELEMENTWISE_REGION: std::sync::OnceLock<Kernel> = std::sync::OnceLock::new();

pub fn batch_elementwise_region_kernel(device: &wgpu::Device) -> &'static Kernel {
    BATCH_ELEMENTWISE_REGION.get_or_init(|| {
        build_kernel_region(
            device,
            "rlx-wgpu batch_elementwise_region",
            ELEMENTWISE_REGION_WGSL,
            "batch_elementwise_region",
        )
    })
}

fn build_kernel_region(
    device: &wgpu::Device,
    label: &'static str,
    wgsl: &str,
    entry_point: &'static str,
) -> Kernel {
    let module = kernel_module(device, label, wgsl);
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    // Region params: read-only storage (vs uniform).
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    Kernel { pipeline, bgl }
}
pub fn transpose_kernel(device: &wgpu::Device) -> &'static Kernel {
    TRANSPOSE
        .get_or_init(|| build_kernel_3(device, "rlx-wgpu transpose", TRANSPOSE_WGSL, "transpose"))
}
pub fn narrow_kernel(device: &wgpu::Device) -> &'static Kernel {
    NARROW.get_or_init(|| build_kernel(device, "rlx-wgpu narrow", NARROW_WGSL, "narrow"))
}
pub fn concat_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONCAT.get_or_init(|| build_kernel(device, "rlx-wgpu concat", CONCAT_WGSL, "concat"))
}
pub fn gather_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER.get_or_init(|| build_kernel(device, "rlx-wgpu gather", GATHER_WGSL, "gather"))
}
/// An FFT reading and writing through the Transposes around it
/// (`rlx_opt::fft_fold`): arena, uniform, read-only offset maps.
pub fn fft_mapped_kernel(device: &wgpu::Device) -> &'static Kernel {
    FFT_MAPPED.get_or_init(|| {
        build_kernel_3(device, "rlx-wgpu fft_mapped", FFT_MAPPED_WGSL, "fft_mapped")
    })
}
/// Leading-axis Gathers fused with what reads them (`rlx_opt::gather_fold`):
/// arena, uniform, read-only output offset map.
pub fn gather_fused_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_FUSED.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu gather_fused",
            GATHER_FUSED_WGSL,
            "gather_fused",
        )
    })
}
/// Split-binding gather: table (ro) + uniform + idx (ro) + out (rw, separate
/// buffer). For >4 GiB arenas where the embedding output lies outside the
/// table's bind window. See `build_kernel_ro_u_ro_rw`.
pub fn gather_split_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_SPLIT.get_or_init(|| {
        build_kernel_ro_u_ro_rw(device, "rlx-wgpu gather_split", GATHER_SPLIT_WGSL, "gather")
    })
}
pub fn gather_axis_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_AXIS.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu gather_axis",
            GATHER_AXIS_WGSL,
            "gather_axis",
        )
    })
}
pub fn attention_kernel(device: &wgpu::Device) -> &'static Kernel {
    ATTENTION
        .get_or_init(|| build_kernel(device, "rlx-wgpu attention", ATTENTION_WGSL, "attention"))
}
/// [`attention_kernel`]'s cooperative entry point: a 64-thread workgroup per
/// (batch, head, query) row — what keeps a decode step (a handful of rows)
/// from running on a handful of threads.
pub fn attention_coop_kernel(device: &wgpu::Device) -> &'static Kernel {
    ATTENTION_COOP.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu attention_coop",
            ATTENTION_WGSL,
            "attention_coop",
        )
    })
}
/// [`attention_kernel`] for many query rows: a 64-thread workgroup per 64
/// rows of one (batch, head), K/V tiles staged in workgroup memory and `q` /
/// `O` in registers of exactly `head_dim`. Built once per head width; `None`
/// for widths it does not cover (not 16–128 or not dividing 1024, or a V
/// width different from `head_dim`), which keep the other kernels.
pub fn attention_tiled_kernel(
    device: &wgpu::Device,
    head_dim: u32,
    v_head_dim: u32,
) -> Option<&'static Kernel> {
    if v_head_dim != head_dim || !(16..=128).contains(&head_dim) || 1024 % head_dim != 0 {
        return None;
    }
    static TILED: OnceLock<std::sync::Mutex<std::collections::HashMap<u32, &'static Kernel>>> =
        OnceLock::new();
    let cache = TILED.get_or_init(Default::default);
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let k = *cache.entry(head_dim).or_insert_with(|| {
        let wgsl = ATTENTION_TILED_WGSL
            .replace("{{HD}}", &head_dim.to_string())
            .replace("{{BK}}", &(1024 / head_dim).to_string());
        let label: &'static str =
            Box::leak(format!("rlx-wgpu attention_tiled hd{head_dim}").into_boxed_str());
        Box::leak(Box::new(build_kernel(
            device,
            label,
            &wgsl,
            "attention_tiled",
        )))
    });
    Some(k)
}
pub fn attention_bwd_kernel(device: &wgpu::Device) -> &'static Kernel {
    ATTENTION_BWD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu attention_bwd",
            ATTENTION_BWD_WGSL,
            "attention_bwd",
        )
    })
}
pub fn rope_kernel(device: &wgpu::Device) -> &'static Kernel {
    ROPE.get_or_init(|| build_kernel(device, "rlx-wgpu rope", ROPE_WGSL, "rope"))
}
pub fn expand_kernel(device: &wgpu::Device) -> &'static Kernel {
    EXPAND.get_or_init(|| build_kernel_3(device, "rlx-wgpu expand", EXPAND_WGSL, "expand"))
}
pub fn quantize_i8_kernel(device: &wgpu::Device) -> &'static Kernel {
    QUANTIZE_I8
        .get_or_init(|| build_kernel(device, "rlx-wgpu quantize_i8", QUANT_I8_WGSL, "quantize_i8"))
}
pub fn dequantize_i8_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANTIZE_I8.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu dequantize_i8",
            QUANT_I8_WGSL,
            "dequantize_i8",
        )
    })
}
pub fn q_matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    Q_MATMUL.get_or_init(|| build_kernel(device, "rlx-wgpu q_matmul", Q_MATMUL_WGSL, "q_matmul"))
}
pub fn q_conv2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    Q_CONV2D.get_or_init(|| build_kernel(device, "rlx-wgpu q_conv2d", Q_CONV2D_WGSL, "q_conv2d"))
}
pub fn batch_norm_inference_kernel(device: &wgpu::Device) -> &'static Kernel {
    BN_INFER.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu batch_norm_inference",
            BATCH_NORM_INFERENCE_WGSL,
            "batch_norm_inference",
        )
    })
}
pub fn batch_norm_inference_bwd_input_kernel(device: &wgpu::Device) -> &'static Kernel {
    BN_INFER_BWD_INPUT.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu batch_norm_inference_bwd_input",
            BATCH_NORM_INFERENCE_WGSL,
            "batch_norm_inference_bwd_input",
        )
    })
}
pub fn batch_norm_inference_bwd_gamma_kernel(device: &wgpu::Device) -> &'static Kernel {
    BN_INFER_BWD_GAMMA.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu batch_norm_inference_bwd_gamma",
            BATCH_NORM_INFERENCE_WGSL,
            "batch_norm_inference_bwd_gamma",
        )
    })
}
pub fn batch_norm_inference_bwd_beta_kernel(device: &wgpu::Device) -> &'static Kernel {
    BN_INFER_BWD_BETA.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu batch_norm_inference_bwd_beta",
            BATCH_NORM_INFERENCE_WGSL,
            "batch_norm_inference_bwd_beta",
        )
    })
}
pub fn scaled_quant_scale_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_QUANT_SCALE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu scaled_quant_scale",
            SCALED_LOWP_WGSL,
            "scaled_quant_scale",
        )
    })
}
pub fn scaled_quantize_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_QUANTIZE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu scaled_quantize",
            SCALED_LOWP_WGSL,
            "scaled_quantize",
        )
    })
}
pub fn scaled_dequantize_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_DEQUANTIZE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu scaled_dequantize",
            SCALED_LOWP_WGSL,
            "scaled_dequantize",
        )
    })
}
pub fn scaled_matmul_decode_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_MATMUL_DECODE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu scaled_matmul_decode",
            SCALED_LOWP_WGSL,
            "scaled_matmul_decode",
        )
    })
}
pub fn gather_nd_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_ND
        .get_or_init(|| build_kernel_3(device, "rlx-wgpu gather_nd", INDEXING_ND_WGSL, "gather_nd"))
}
pub fn gather_elements_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATHER_ELEMENTS.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu gather_elements",
            INDEXING_ND_WGSL,
            "gather_elements",
        )
    })
}
pub fn scatter_elements_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCATTER_ELEMENTS.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu scatter_elements",
            INDEXING_ND_WGSL,
            "scatter_elements",
        )
    })
}
pub fn scatter_nd_reduce_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCATTER_ND_REDUCE.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu scatter_nd_reduce",
            INDEXING_ND_WGSL,
            "scatter_nd_reduce",
        )
    })
}
pub fn copy_sanitize_kernel(device: &wgpu::Device) -> &'static Kernel {
    COPY_SANITIZE.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu copy_sanitize",
            INDEXING_ND_WGSL,
            "copy_sanitize",
        )
    })
}
pub fn argmax_kernel(device: &wgpu::Device) -> &'static Kernel {
    ARGMAX.get_or_init(|| build_kernel(device, "rlx-wgpu argmax", ARGMAX_WGSL, "argmax"))
}
pub fn pool2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    POOL2D.get_or_init(|| build_kernel(device, "rlx-wgpu pool2d", POOL2D_WGSL, "pool2d"))
}
pub fn conv2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV2D.get_or_init(|| build_kernel(device, "rlx-wgpu conv2d", CONV2D_WGSL, "conv2d"))
}
pub fn im2col2d_kernel(device: &wgpu::Device) -> &'static Kernel {
    IM2COL2D.get_or_init(|| build_kernel(device, "rlx-wgpu im2col2d", IM2COL2D_WGSL, "im2col2d"))
}
pub fn conv1d_tiled_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV1D_TILED.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv1d_tiled",
            CONV1D_TILED_WGSL,
            "conv1d_tiled",
        )
    })
}
pub fn pool1d_kernel(device: &wgpu::Device) -> &'static Kernel {
    POOL1D.get_or_init(|| build_kernel(device, "rlx-wgpu pool1d", POOL1D_WGSL, "pool1d"))
}
pub fn pool3d_kernel(device: &wgpu::Device) -> &'static Kernel {
    POOL3D.get_or_init(|| build_kernel(device, "rlx-wgpu pool3d", POOL3D_WGSL, "pool3d"))
}
pub fn conv1d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV1D.get_or_init(|| build_kernel(device, "rlx-wgpu conv1d", CONV1D_WGSL, "conv1d"))
}
pub fn conv3d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D.get_or_init(|| build_kernel(device, "rlx-wgpu conv3d", CONV3D_WGSL, "conv3d"))
}
/// Four-output-channel register tiling; ungrouped convolution only.
pub fn conv3d_ctile_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_ctile",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile",
        )
    })
}
pub fn conv3d_ctile_w2_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE_W2.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_ctile_w2",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile_w2",
        )
    })
}
pub fn conv3d_ctile_w4_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE_W4.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_ctile_w4",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile_w4",
        )
    })
}
pub fn conv3d_ctile_w4c8_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_CTILE_W4C8.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_ctile_w4c8",
            CONV3D_CTILE_WGSL,
            "conv3d_ctile_w4c8",
        )
    })
}
/// A 2-D 3×3 conv (kernel `[1, 3, 3]`, stride 1, padding `[0, 1, 1]`), its
/// weights in workgroup memory; see [`Conv3dParams::is_k3`].
pub fn conv3d_k3_c8_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_K3_C8.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_k3_c8",
            CONV3D_CTILE_WGSL,
            "conv3d_k3_c8",
        )
    })
}
/// A 3×3×3 conv (stride 1, padding 1), its weights in workgroup memory;
/// see [`Conv3dParams::is_k333`].
pub fn conv3d_k333_c8_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_K333_C8.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_k333_c8",
            CONV3D_CTILE_WGSL,
            "conv3d_k333_c8",
        )
    })
}
/// A 1×1×1 conv3d keeping each voxel's `k` best output channels
/// (`Conv3dParams::act == TOPK_ACT`; see `unfuse::CONV3D_TOPK`).
pub fn conv3d_topk_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_TOPK.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_topk",
            CONV3D_CTILE_WGSL,
            "conv3d_topk",
        )
    })
}
/// A 1×1×1 conv3d and the argmax over its output channels in one pass
/// (`Conv3dParams::act == ARGMAX_ACT`; see `unfuse::fold_conv_argmax`).
pub fn conv3d_argmax_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV3D_ARGMAX.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv3d_argmax",
            CONV3D_CTILE_WGSL,
            "conv3d_argmax",
        )
    })
}
pub fn conv_transpose3d_kernel(device: &wgpu::Device) -> &'static Kernel {
    CONV_TRANSPOSE3D.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu conv_transpose3d",
            CONV_TRANSPOSE3D_WGSL,
            "conv_transpose3d",
        )
    })
}
pub fn scatter_add_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCATTER_ADD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu scatter_add",
            SCATTER_ADD_WGSL,
            "scatter_add",
        )
    })
}
pub fn topk_kernel(device: &wgpu::Device) -> &'static Kernel {
    TOPK.get_or_init(|| build_kernel(device, "rlx-wgpu topk", TOPK_WGSL, "topk"))
}
pub fn welch_peaks_gpu_kernel(device: &wgpu::Device) -> &'static Kernel {
    WELCH_PEAKS_GPU.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu welch_peaks_gpu",
            WELCH_PEAKS_GPU_WGSL,
            "welch_peaks_gpu",
        )
    })
}
pub fn umap_knn_kernel(device: &wgpu::Device) -> &'static Kernel {
    UMAP_KNN.get_or_init(|| build_kernel(device, "rlx-wgpu umap_knn", UMAP_KNN_WGSL, "umap_knn"))
}
pub fn grouped_matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    GROUPED_MATMUL.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu grouped_matmul",
            GROUPED_MATMUL_WGSL,
            "grouped_matmul",
        )
    })
}
pub fn scaled_grouped_matmul_decode_kernel(device: &wgpu::Device) -> &'static Kernel {
    SCALED_GROUPED_MATMUL_DECODE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu scaled_grouped_matmul_decode",
            SCALED_GROUPED_MATMUL_DECODE_WGSL,
            "scaled_grouped_matmul_decode",
        )
    })
}
pub fn sample_kernel(device: &wgpu::Device) -> &'static Kernel {
    SAMPLE.get_or_init(|| build_kernel(device, "rlx-wgpu sample", SAMPLE_WGSL, "sample"))
}
/// Whether `Op::Sample` over `rows` rows runs `sample_row` (see
/// [`sample_kernel_for`]); `RLX_WGPU_SAMPLE_SERIAL=1` keeps `sample`.
pub fn sample_by_row(rows: u32) -> bool {
    rows <= 65535 && !rlx_ir::env::flag("RLX_WGPU_SAMPLE_SERIAL")
}

/// The `Op::Sample` kernel for `rows` rows: a workgroup per row
/// (`sample_row`) within the 65 535-workgroup dispatch limit, else one
/// thread per row (`sample`, which rescans the row once per kept token).
pub fn sample_kernel_for(device: &wgpu::Device, rows: u32) -> &'static Kernel {
    if sample_by_row(rows) {
        SAMPLE_ROW
            .get_or_init(|| build_kernel(device, "rlx-wgpu sample_row", SAMPLE_WGSL, "sample_row"))
    } else {
        sample_kernel(device)
    }
}
pub fn selective_scan_kernel(device: &wgpu::Device) -> &'static Kernel {
    SELECTIVE_SCAN.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu selective_scan",
            SELECTIVE_SCAN_WGSL,
            "selective_scan",
        )
    })
}
pub fn gated_delta_net_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATED_DELTA_NET.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu gated_delta_net",
            GATED_DELTA_NET_WGSL,
            "gated_delta_net",
        )
    })
}
pub fn mamba2_kernel(device: &wgpu::Device) -> &'static Kernel {
    MAMBA2.get_or_init(|| build_kernel(device, "rlx-wgpu mamba2", MAMBA2_WGSL, "mamba2"))
}
pub fn gru_kernel(device: &wgpu::Device) -> &'static Kernel {
    GRU.get_or_init(|| build_kernel(device, "rlx-wgpu gru", GRU_WGSL, "gru"))
}
pub fn rnn_kernel(device: &wgpu::Device) -> &'static Kernel {
    RNN.get_or_init(|| build_kernel(device, "rlx-wgpu rnn", RNN_WGSL, "rnn"))
}
pub fn lstm_kernel(device: &wgpu::Device) -> &'static Kernel {
    LSTM.get_or_init(|| build_kernel(device, "rlx-wgpu lstm", LSTM_WGSL, "lstm"))
}
pub fn dequant_matmul_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_MATMUL.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu dequant_matmul",
            DEQUANT_MATMUL_WGSL,
            "dequant_matmul",
        )
    })
}
pub fn dequant_matmul_mlx_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_MATMUL_MLX.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu dequant_matmul_mlx",
            DEQUANT_MATMUL_MLX_WGSL,
            "dequant_matmul_mlx",
        )
    })
}
pub fn dequant_gguf_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GGUF.get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu dequant_gguf",
            DEQUANT_GGUF_WGSL,
            "dequant_gguf",
        )
    })
}
pub fn matmul_bt_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_BT.get_or_init(|| build_kernel(device, "rlx-wgpu matmul_bt", MATMUL_WGSL, "matmul_bt"))
}
pub fn dequant_gemv_gguf_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemv_gguf",
            DEQUANT_GEMV_GGUF_WGSL,
            "dequant_gemv",
        )
    })
}
/// [`dequant_gemv_gguf_kernel`]'s row-group entry point: 8 output columns per
/// 256-thread workgroup, 32 lanes each (Q4_K, Q6_K, Q8_0, bf16).
pub fn dequant_gemv_gguf_rows8_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_ROWS8.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemv_gguf_rows8",
            DEQUANT_GEMV_GGUF_WGSL,
            "dequant_gemv_rows8",
        )
    })
}
/// [`dequant_gemv_gguf_kernel`]'s Q4_K entry point: 16 output columns per
/// 256-thread workgroup, 16 lanes each, scales factored out of the dot.
pub fn dequant_gemv_gguf_q4k16_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_Q4K16.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemv_gguf_q4k16",
            DEQUANT_GEMV_GGUF_WGSL,
            "dequant_gemv_q4k16",
        )
    })
}
/// [`dequant_gemv_gguf_kernel`]'s Q6_K entry point: 16 output columns per
/// 256-thread workgroup, word reads, scales factored out of the dot.
pub fn dequant_gemv_gguf_q6k16_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_Q6K16.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemv_gguf_q6k16",
            DEQUANT_GEMV_GGUF_WGSL,
            "dequant_gemv_q6k16",
        )
    })
}
/// [`dequant_gemv_gguf_kernel`]'s Q5_K entry point, shaped like the Q4_K one.
pub fn dequant_gemv_gguf_q5k16_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_Q5K16.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemv_gguf_q5k16",
            DEQUANT_GEMV_GGUF_WGSL,
            "dequant_gemv_q5k16",
        )
    })
}
/// [`dequant_gemv_gguf_kernel`]'s entry point for the 32-weight block formats
/// (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS): 16 columns × 8 rows.
pub fn dequant_gemv_gguf_b32x16_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMV_GGUF_B32X16.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemv_gguf_b32x16",
            DEQUANT_GEMV_GGUF_WGSL,
            "dequant_gemv_b32x16",
        )
    })
}
/// Entry points of `dequant_gemv_gguf.wgsl`, for [`dequant_gemv_gguf_in_arena_kernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvEntry {
    Serial,
    Rows8,
    Q4k16,
    Q5k16,
    Q6k16,
    B32x16,
}

impl GemvEntry {
    fn name(self) -> &'static str {
        match self {
            Self::Serial => "dequant_gemv",
            Self::Rows8 => "dequant_gemv_rows8",
            Self::Q4k16 => "dequant_gemv_q4k16",
            Self::Q5k16 => "dequant_gemv_q5k16",
            Self::Q6k16 => "dequant_gemv_q6k16",
            Self::B32x16 => "dequant_gemv_b32x16",
        }
    }
}

/// The GGUF GEMV with activations and output in ONE read-write arena window
/// (binding 0) and the packed weight in its own buffer (binding 2): for a
/// weight held outside the arena, where the output needs no separate buffer
/// and no copy back.
pub fn dequant_gemv_gguf_in_arena_kernel(
    device: &wgpu::Device,
    entry: GemvEntry,
) -> &'static Kernel {
    static KERNELS: [OnceLock<Kernel>; 6] = [const { OnceLock::new() }; 6];
    static SOURCE: OnceLock<String> = OnceLock::new();
    let src = SOURCE.get_or_init(|| {
        let s = DEQUANT_GEMV_GGUF_WGSL
            .replace(
                "@group(0) @binding(0) var<storage, read>        xarr: array<f32>;",
                "@group(0) @binding(0) var<storage, read_write>  xarr: array<f32>;",
            )
            .replace(
                "@group(0) @binding(3) var<storage, read_write>  outarr: array<f32>;",
                "",
            )
            .replace("outarr[", "xarr[");
        assert!(
            !s.contains("outarr"),
            "dequant_gemv_gguf.wgsl: binding declarations changed"
        );
        s
    });
    KERNELS[entry as usize].get_or_init(|| {
        build_kernel_3(
            device,
            "rlx-wgpu dequant_gemv_gguf in-arena",
            src,
            entry.name(),
        )
    })
}

pub fn dequant_gemm_q1_0_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMM_Q1_0.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemm_q1_0",
            DEQUANT_GEMM_Q1_0_WGSL,
            "dequant_gemm_q1_0",
        )
    })
}
pub fn dequant_gemm_q8_0_kernel(device: &wgpu::Device) -> &'static Kernel {
    DEQUANT_GEMM_Q8_0.get_or_init(|| {
        build_kernel_ro_u_ro_rw(
            device,
            "rlx-wgpu dequant_gemm_q8_0",
            DEQUANT_GEMM_Q8_0_WGSL,
            "dequant_gemm_q8_0",
        )
    })
}
pub fn fused_residual_ln_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_LN.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fused_residual_ln",
            FUSED_RESIDUAL_LN_WGSL,
            "fused_residual_ln",
        )
    })
}
pub fn fused_residual_ln_tee_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_LN_TEE.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fused_residual_ln_tee",
            FUSED_RESIDUAL_LN_TEE_WGSL,
            "fused_residual_ln_tee",
        )
    })
}
pub fn fused_residual_rms_norm_kernel(device: &wgpu::Device) -> &'static Kernel {
    FUSED_RESIDUAL_RMS_NORM.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu fused_residual_rms_norm",
            FUSED_RESIDUAL_RMS_NORM_WGSL,
            "fused_residual_rms_norm",
        )
    })
}
pub fn ada_layer_norm_kernel(device: &wgpu::Device) -> &'static Kernel {
    ADA_LAYER_NORM.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu ada_layer_norm",
            ADA_LAYER_NORM_WGSL,
            "ada_layer_norm",
        )
    })
}
pub fn gated_residual_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATED_RESIDUAL.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu gated_residual",
            GATED_RESIDUAL_WGSL,
            "gated_residual",
        )
    })
}
pub fn ada_layer_norm_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    ADA_LAYER_NORM_BACKWARD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu ada_layer_norm_backward",
            ADA_LAYER_NORM_BACKWARD_WGSL,
            "ada_layer_norm_backward",
        )
    })
}
pub fn gated_residual_backward_kernel(device: &wgpu::Device) -> &'static Kernel {
    GATED_RESIDUAL_BACKWARD.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu gated_residual_backward",
            GATED_RESIDUAL_BACKWARD_WGSL,
            "gated_residual_backward",
        )
    })
}
pub fn matmul_qkv_kernel(device: &wgpu::Device) -> &'static Kernel {
    MATMUL_QKV
        .get_or_init(|| build_kernel(device, "rlx-wgpu matmul_qkv", MATMUL_QKV_WGSL, "matmul_qkv"))
}
pub fn matmul_qkv_coop_f32_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !device
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return None;
    }
    Some(MATMUL_QKV_COOP_F32.get_or_init(|| {
        build_kernel(
            device,
            "rlx-wgpu matmul_qkv_coop_f32",
            MATMUL_QKV_COOP_F32_WGSL,
            "matmul_qkv_coop_f32",
        )
    }))
}
pub fn matmul_qkv_coop_f16_vk_f32acc_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_QKV_COOP_F16_VK_F32ACC
        .get_or_init(|| {
            try_build_kernel_coop_f16_vk(
                device,
                "rlx-wgpu matmul_qkv_coop_f16_vk_f32acc",
                MATMUL_QKV_COOP_F16_VK_F32ACC_WGSL,
                "matmul_qkv_coop_f16_vk_f32acc",
            )
        })
        .as_ref()
}

pub fn matmul_qkv_coop_f16_vk_widen_f32acc_kernel(
    device: &wgpu::Device,
) -> Option<&'static Kernel> {
    if !coop_f16_vk_f32acc_device_ready(device) {
        return None;
    }
    MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC
        .get_or_init(|| {
            try_build_kernel_coop_f16_vk(
                device,
                "rlx-wgpu matmul_qkv_coop_f16_vk_widen_f32acc",
                MATMUL_QKV_COOP_F16_VK_WIDEN_F32ACC_WGSL,
                "matmul_qkv_coop_f16_vk_widen_f32acc",
            )
        })
        .as_ref()
}

pub fn matmul_qkv_coop_f16_vk_active_kernel(
    device: &wgpu::Device,
    n: u32,
) -> Option<&'static Kernel> {
    pick_coop_f16_vk_matmul(
        device,
        n,
        matmul_qkv_coop_f16_vk_kernel,
        matmul_qkv_coop_f16_vk_f32acc_kernel,
        matmul_qkv_coop_f16_vk_widen_kernel,
        matmul_qkv_coop_f16_vk_widen_f32acc_kernel,
    )
}

pub fn matmul_qkv_coop_f16_vk_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    Some(MATMUL_QKV_COOP_F16_VK.get_or_init(|| {
        build_kernel_coop_f16_vk(
            device,
            "rlx-wgpu matmul_qkv_coop_f16_vk",
            MATMUL_QKV_COOP_F16_VK_WGSL,
            "matmul_qkv_coop_f16_vk",
        )
    }))
}
pub fn matmul_qkv_coop_f16_vk_widen_kernel(device: &wgpu::Device) -> Option<&'static Kernel> {
    if !coop_f16_vk_device_ready(device) {
        return None;
    }
    Some(MATMUL_QKV_COOP_F16_VK_WIDEN.get_or_init(|| {
        build_kernel_coop_f16_vk(
            device,
            "rlx-wgpu matmul_qkv_coop_f16_vk_widen",
            MATMUL_QKV_COOP_F16_VK_WIDEN_WGSL,
            "matmul_qkv_coop_f16_vk_widen",
        )
    }))
}

#[cfg(test)]
mod fast_math_tests {
    use super::*;

    /// `set_fast_math` works by replacing the exact helper block with the fast
    /// one in `kernel_module`. That is a string match: if a shader stopped
    /// embedding the helpers verbatim, fast math would silently be a no-op for
    /// it. Every shader that calls them must carry the exact block once.
    #[test]
    fn every_helper_shader_carries_the_exact_block_once() {
        let exact = rlxsl::exact::wgsl_numeric_helpers();
        for (name, src) in [
            ("unary", UNARY_WGSL),
            ("binary", BINARY_WGSL),
            ("activation_backward", ACTIVATION_BACKWARD_WGSL),
            ("elementwise_region", ELEMENTWISE_REGION_WGSL),
            ("batch_norm_inference", BATCH_NORM_INFERENCE_WGSL),
        ] {
            assert_eq!(
                src.matches(exact).count(),
                1,
                "{name} must embed the exact helpers once"
            );
            let fast = with_numeric_helpers_as(src, true);
            assert!(!fast.contains("rlxsl::exact — correctly-rounded"), "{name}");
            assert_eq!(fast.matches("fn rlx_div_rn").count(), 1, "{name}");
        }
    }

    /// The hand-written kernels call the helpers without defining them;
    /// `kernel_module` appends one block — exact, or the fast one under
    /// `set_fast_math` — and leaves a shader that calls none alone.
    #[test]
    fn hand_written_kernels_get_the_helpers_appended_once() {
        let exact = rlxsl::exact::wgsl_numeric_helpers();
        let fast = rlxsl::exact::wgsl_fast_numeric_helpers();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels");
        let mut calling = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_none_or(|x| x != "wgsl") {
                continue;
            }
            let src = std::fs::read_to_string(&p).unwrap();
            let name = p.file_name().unwrap().to_string_lossy();
            for h in rlxsl::exact::WGSL_HELPER_NAMES {
                assert!(
                    !src.contains(&format!("fn {h}(")),
                    "{name} defines its own {h}"
                );
            }
            let calls = rlxsl::exact::WGSL_HELPER_NAMES
                .iter()
                .any(|h| src.contains(&format!("{h}(")));
            let (e, f) = (
                with_numeric_helpers_as(&src, false),
                with_numeric_helpers_as(&src, true),
            );
            if calls {
                calling += 1;
                assert_eq!(e.matches(exact).count(), 1, "{name}");
                assert_eq!(f.matches(fast).count(), 1, "{name}");
            } else {
                assert_eq!(e, src.as_str(), "{name}");
                assert_eq!(f, src.as_str(), "{name}");
            }
        }
        assert!(calling >= 32, "only {calling} kernels call the helpers");
    }
}

#[cfg(test)]
mod literal_range_tests {
    use super::*;

    /// Decimal float literals in `src`, as written.
    fn decimal_literals(src: &str) -> Vec<String> {
        let b = src.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            let starts = b[i].is_ascii_digit()
                && (i == 0
                    || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.'));
            if !starts
                || (b[i] == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X'))
            {
                i += 1;
                continue;
            }
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.push(src[s..i].to_string());
        }
        out
    }

    /// WGSL makes a float literal outside f32's finite range a shader-creation
    /// error. Chrome's compiler (Tint) enforces it; naga, which wgpu uses
    /// natively, rounds such a literal to `f32::MAX` and accepts it. So
    /// `3.4028235e38` — a hair ABOVE `f32::MAX` — passed every native test while
    /// the browser refused the binary/unary shaders and ran nothing. Spell the
    /// maximum as `0x1.fffffep+127f`, and build a NaN or inf from a runtime
    /// value (`(bits & 0u) | 0x7fc00000u`).
    #[test]
    fn no_wgsl_float_constant_is_outside_the_f32_range() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels");
        let mut sources: Vec<(String, String)> = std::fs::read_dir(&dir)
            .expect("kernels dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "wgsl"))
            .map(|p| {
                (
                    p.display().to_string(),
                    std::fs::read_to_string(&p).unwrap(),
                )
            })
            .collect();
        assert!(
            sources.len() > 50,
            "found only {} kernel files",
            sources.len()
        );
        for (name, src) in [
            ("unary (generated)", UNARY_WGSL),
            ("binary (generated)", BINARY_WGSL),
            ("activation_backward (generated)", ACTIVATION_BACKWARD_WGSL),
            ("elementwise_region (generated)", ELEMENTWISE_REGION_WGSL),
            (
                "batch_norm_inference (generated)",
                BATCH_NORM_INFERENCE_WGSL,
            ),
            ("fast helpers", rlxsl::exact::wgsl_fast_numeric_helpers()),
        ] {
            sources.push((name.to_string(), src.to_string()));
        }
        let mut bad = Vec::new();
        for (name, src) in &sources {
            // A constant `bitcast<f32>` of an inf/NaN pattern is just as fatal:
            // Tint const-evaluates it and refuses the non-finite result.
            for (at, _) in src.match_indices("bitcast<f32>(0x") {
                let hex: String = src[at + 15..]
                    .chars()
                    .take_while(|c| c.is_ascii_hexdigit())
                    .collect();
                let closes = src[at + 15 + hex.len()..].starts_with("u)");
                if let Ok(bits) = u32::from_str_radix(&hex, 16) {
                    if closes && (bits >> 23) & 0xff == 0xff {
                        bad.push(format!("{name}: bitcast<f32>(0x{hex}u)"));
                    }
                }
            }
            for lit in decimal_literals(src) {
                let v: f64 = lit.parse().unwrap_or(0.0);
                if v.abs() > f32::MAX as f64 {
                    bad.push(format!("{name}: {lit}"));
                }
            }
        }
        assert!(
            bad.is_empty(),
            "f32 literals out of range (Tint rejects them):\n{}",
            bad.join("\n")
        );
    }

    /// Every WGSL kernel source: the `.wgsl` files plus the generated modules.
    fn all_sources() -> Vec<(String, String)> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/kernels");
        let mut sources: Vec<(String, String)> = std::fs::read_dir(&dir)
            .expect("kernels dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "wgsl"))
            .map(|p| {
                (
                    p.display().to_string(),
                    std::fs::read_to_string(&p).unwrap(),
                )
            })
            .collect();
        for (name, src) in [
            ("unary (generated)", UNARY_WGSL),
            ("binary (generated)", BINARY_WGSL),
            ("activation_backward (generated)", ACTIVATION_BACKWARD_WGSL),
            ("elementwise_region (generated)", ELEMENTWISE_REGION_WGSL),
            (
                "batch_norm_inference (generated)",
                BATCH_NORM_INFERENCE_WGSL,
            ),
            ("fast helpers", rlxsl::exact::wgsl_fast_numeric_helpers()),
        ] {
            sources.push((name.to_string(), src.to_string()));
        }
        sources
    }

    /// WGSL reserves a long list of words (`active`, `filter`, `self`, …) that
    /// no declaration may use. Tint enforces it; naga accepts most of them, so
    /// `let active = …` in `fft_gpu.wgsl` passed every native test and made
    /// Chrome reject the whole FFT module. (Subset of the spec's list: the ones
    /// plausible as variable names.)
    #[test]
    fn no_wgsl_declaration_uses_a_reserved_word() {
        const RESERVED: &[&str] = &[
            "active",
            "attribute",
            "auto",
            "cast",
            "class",
            "common",
            "demote",
            "do",
            "enum",
            "export",
            "filter",
            "final",
            "from",
            "get",
            "impl",
            "import",
            "inline",
            "interface",
            "layout",
            "macro",
            "match",
            "meta",
            "mod",
            "module",
            "move",
            "mut",
            "namespace",
            "new",
            "nil",
            "null",
            "of",
            "package",
            "partition",
            "pass",
            "patch",
            "precision",
            "priv",
            "pub",
            "public",
            "readonly",
            "ref",
            "regardless",
            "register",
            "require",
            "resource",
            "self",
            "set",
            "shared",
            "sizeof",
            "smooth",
            "static",
            "std",
            "target",
            "template",
            "this",
            "type",
            "typedef",
            "typename",
            "union",
            "unless",
            "unsized",
            "use",
            "using",
            "varying",
            "virtual",
            "volatile",
            "wgsl",
            "where",
            "with",
            "writeonly",
            "yield",
        ];
        let sources = all_sources();
        assert!(
            sources.len() > 50,
            "found only {} kernel files",
            sources.len()
        );
        let mut bad = Vec::new();
        for (name, src) in &sources {
            let words: Vec<&str> = src
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .filter(|w| !w.is_empty())
                .collect();
            for w in words.windows(2) {
                if matches!(
                    w[0],
                    "let" | "var" | "const" | "fn" | "struct" | "alias" | "override"
                ) && RESERVED.contains(&w[1])
                {
                    bad.push(format!("{name}: {} {}", w[0], w[1]));
                }
            }
        }
        assert!(
            bad.is_empty(),
            "WGSL reserved words declared (Tint rejects them):\n{}",
            bad.join("\n")
        );
    }
}
