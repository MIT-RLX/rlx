// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Every HIP kernel source compiles for each AMD arch rlx is used on, with the
//! installed hipRTC. Needs the ROCm libraries but **no GPU**, so a container
//! can check it: a source that only builds against some ROCm releases (a
//! missing `_sync` shuffle, a header from the development package) otherwise
//! panics on the first graph that needs it. Skips where ROCm is not installed.
//!
//! `matmul_mfma` is left out: opt-in, and it needs the rocWMMA headers.

use rlx_rocm::kernels::*;

#[test]
fn every_kernel_source_compiles_for_each_arch() {
    let Some(rt) = rlx_rocm::hip::HipRuntime::load() else {
        eprintln!("SKIP: no HIP runtime");
        return;
    };
    // A source compiles whole, so one entry stands for all of its kernels.
    let sources: Vec<(&str, String)> = vec![
        ("binary", BINARY_CU.to_string()),
        ("binary_broadcast", BINARY_BROADCAST_CU.to_string()),
        ("gru", GRU_CU.to_string()),
        ("rnn", RNN_CU.to_string()),
        ("mamba2", MAMBA2_CU.to_string()),
        ("complex_cast", COMPLEX_CAST_CU.to_string()),
        ("binary_c64", BINARY_C64_CU.to_string()),
        ("complex_norm_sq", COMPLEX_WIRINGER_CU.to_string()),
        (
            "fused_binary_unary",
            rlx_gpu_kernels::fused_binary_unary_cuda_src().to_string(),
        ),
        ("cast_f32_to_half", CAST_F32_TO_HALF_CU.to_string()),
        ("scaled_quant_scale_per_tensor", SCALED_LOWP_CU.to_string()),
        (
            "scaled_quant_scale_general",
            SCALED_LOWP_GENERAL_CU.to_string(),
        ),
        ("unary", rlx_gpu_kernels::unary_cuda_src().to_string()),
        ("copy", COPY_CU.to_string()),
        ("matmul", rlx_gpu_kernels::matmul_cuda_src().to_string()),
        (
            "matmul_epilogue",
            rlx_gpu_kernels::matmul_epilogue_cuda_src().to_string(),
        ),
        ("gemv_splitk", GEMV_SPLITK_CU.to_string()),
        ("compare", COMPARE_CU.to_string()),
        ("where_select", WHERE_CU.to_string()),
        ("fma_elem", FMA_CU.to_string()),
        ("reduce", REDUCE_CU.to_string()),
        ("softmax", SOFTMAX_CU.to_string()),
        ("relu_backward", ACTIVATION_BACKWARD_CU.to_string()),
        (
            "softmax_cross_entropy",
            SOFTMAX_CROSS_ENTROPY_CU.to_string(),
        ),
        ("rlx_norm", LAYERNORM_CU.to_string()),
        ("gated_delta_net", GATED_DELTA_NET_CU.to_string()),
        ("layer_norm_bwd_input", LAYER_NORM_BWD_CU.to_string()),
        ("fake_quantize_fixed", FAKE_QUANTIZE_CU.to_string()),
        ("round_to_format", ROUND_TO_FORMAT_CU.to_string()),
        ("double_single", DOUBLE_SINGLE_CU.to_string()),
        ("quantize_i8", QUANTIZE_CU.to_string()),
        ("q_matmul", Q_MATMUL_CU.to_string()),
        ("q_conv2d", Q_CONV2D_CU.to_string()),
        ("rlx_rms_norm_bwd", RMS_NORM_BWD_CU.to_string()),
        ("rlx_cumsum_bwd", CUMSUM_BWD_CU.to_string()),
        ("rlx_rope_bwd", ROPE_BWD_CU.to_string()),
        ("rlx_gather_axis_bwd", GATHER_BWD_CU.to_string()),
        ("fused_residual_ln", FUSED_RESIDUAL_LN_CU.to_string()),
        (
            "fused_residual_rms_norm",
            FUSED_RESIDUAL_RMS_NORM_CU.to_string(),
        ),
        ("ada_layer_norm", ADA_LAYER_NORM_CU.to_string()),
        ("gated_residual", GATED_RESIDUAL_CU.to_string()),
        (
            "ada_layer_norm_backward",
            ADA_LAYER_NORM_BACKWARD_CU.to_string(),
        ),
        (
            "gated_residual_backward",
            GATED_RESIDUAL_BACKWARD_CU.to_string(),
        ),
        ("gather", GATHER_CU.to_string()),
        ("gather_axis", GATHER_AXIS_CU.to_string()),
        ("narrow", NARROW_CU.to_string()),
        ("kv_append", KV_APPEND_CU.to_string()),
        ("concat", CONCAT_CU.to_string()),
        ("transpose", TRANSPOSE_CU.to_string()),
        ("expand", EXPAND_CU.to_string()),
        ("attention", ATTENTION_CU.to_string()),
        ("attention_row", ATTENTION_ROW_CU.to_string()),
        ("attention_warp", ATTENTION_WARP_CU.to_string()),
        ("attention_bwd", ATTENTION_BWD_CU.to_string()),
        ("argmax", ARGMAX_CU.to_string()),
        ("umap_knn_topk", UMAP_KNN_TOPK_CU.to_string()),
        ("rope", ROPE_CU.to_string()),
        ("cumsum", CUMSUM_CU.to_string()),
        ("cum_scan", CUM_SCAN_CU.to_string()),
        ("topk", TOPK_CU.to_string()),
        ("grouped_matmul", GROUPED_MATMUL_CU.to_string()),
        ("scatter_add_zero", SCATTER_ADD_CU.to_string()),
        ("gather_nd_f32", INDEXING_ND_CU.to_string()),
        ("dequant_matmul", DEQUANT_MATMUL_CU.to_string()),
        ("dequant_matmul_mlx", DEQUANT_MATMUL_MLX_CU.to_string()),
        ("dequant_gguf", DEQUANT_GGUF_CU.to_string()),
        (
            "dequant_matmul_gguf_q4k_gemv",
            DEQUANT_MATMUL_GGUF_CU.to_string(),
        ),
        ("sample", SAMPLE_CU.to_string()),
        ("rng_normal_philox", RNG_PHILOX_CU.to_string()),
        ("selective_scan", SELECTIVE_SCAN_CU.to_string()),
        ("pool1d", POOL1D_CU.to_string()),
        ("pool2d", POOL2D_CU.to_string()),
        ("maxpool2d_backward", MAXPOOL2D_BACKWARD_CU.to_string()),
        ("maxpool3d_backward", MAXPOOL3D_BACKWARD_CU.to_string()),
        ("pool3d", POOL3D_CU.to_string()),
        ("conv1d", CONV1D_CU.to_string()),
        ("conv2d", CONV2D_CU.to_string()),
        (
            "conv2d_backward_input",
            CONV2D_BACKWARD_INPUT_CU.to_string(),
        ),
        (
            "conv2d_backward_weight",
            CONV2D_BACKWARD_WEIGHT_CU.to_string(),
        ),
        (
            "conv_bias_act_epilogue",
            rlx_gpu_kernels::conv_bias_act_epilogue_cuda_src().to_string(),
        ),
        ("im2col", IM2COL_CU.to_string()),
        ("conv3d", CONV3D_CU.to_string()),
        ("conv3d_wmma", rlx_gpu_kernels::CONV3D_WMMA_HIP.to_string()),
        (
            "conv3d_backward_input",
            CONV3D_BACKWARD_INPUT_CU.to_string(),
        ),
        (
            "conv3d_backward_weight",
            CONV3D_BACKWARD_WEIGHT_CU.to_string(),
        ),
        ("conv_transpose3d", CONV_TRANSPOSE3D_CU.to_string()),
        ("layer_norm2d", LAYER_NORM2D_CU.to_string()),
        ("conv_transpose2d", CONV_TRANSPOSE2D_CU.to_string()),
        ("fused_swiglu", FUSED_SWIGLU_CU.to_string()),
        ("axial_rope2d", AXIAL_ROPE2D_CU.to_string()),
        ("group_norm", GROUP_NORM_CU.to_string()),
        ("group_norm_bwd_input", GROUP_NORM_BWD_CU.to_string()),
        ("batch_norm_inference", BATCH_NORM_INFERENCE_CU.to_string()),
        ("resize_nearest_2x", RESIZE_NEAREST_2X_CU.to_string()),
        ("interpolate3d", INTERPOLATE3D_CU.to_string()),
        (
            "elementwise_region",
            rlx_gpu_kernels::elementwise_region_cuda_src().to_string(),
        ),
        (
            "batch_elementwise_region",
            rlx_gpu_kernels::batch_elementwise_region_cuda_src().to_string(),
        ),
        ("fft_radix2_full", FFT_CU.to_string()),
        (
            "gaussian_splat_rasterize",
            GAUSSIAN_SPLAT_RASTERIZE_CU.to_string(),
        ),
        ("welch_peaks_gpu", WELCH_PEAKS_CU.to_string()),
        ("fft_butterfly_stage", FFT_BUTTERFLY_STAGE_CU.to_string()),
    ];
    let failed: Vec<String> = std::thread::scope(|scope| {
        let runs: Vec<_> = ["gfx900", "gfx908", "gfx1103"]
            .into_iter()
            .map(|arch| {
                let (rt, sources) = (&rt, &sources);
                scope.spawn(move || {
                    sources
                        .iter()
                        .filter_map(|(entry, src)| {
                            rt.hiprtc_compile_to_hsaco_for(src, entry, Some(arch))
                                .err()
                                .map(|e| format!("{entry} for {arch}: {e}"))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        runs.into_iter().flat_map(|r| r.join().unwrap()).collect()
    });
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
