// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX CPU backend — executes optimized IR graphs on CPU.
//!
//! Takes a fused + memory-planned IR graph and executes it using:
//! - BLAS (Accelerate/MKL/OpenBLAS) for matmul
//! - NEON/AVX SIMD kernels for element-wise ops
//! - Persistent Rayon thread pool for parallelism
//! - Arena allocator for zero per-call allocation

/// `neon_or!({ native }, { portable })`: the NEON block on aarch64 unless
/// `config::portable()`, the portable block otherwise (and on every other
/// target, where the NEON block is not compiled at all).
macro_rules! neon_or {
    ($native:block, $portable:block) => {{
        #[cfg(rlx_cpu_neon)]
        {
            if !$crate::config::portable() $native else $portable
        }
        #[cfg(not(rlx_cpu_neon))]
        $portable
    }};
}

pub mod arena;
pub mod asm_check;
pub mod attention_bwd;
pub mod autotune;
mod avx2_mirror;
pub mod blas;
pub mod gemv;
pub mod shared_params;
/// Accurate vectorized f32 exp / log / tanh (the `rlx-fastmath` crate).
pub use rlx_fastmath as fastmath;
pub mod calibrate;
pub mod config;
pub mod conv3d_bwd;
pub mod conv_bwd;
pub mod conv_fwd;
pub mod cost;
pub mod dequant_cache;
pub mod dispatch;
pub mod executor;
pub mod expand;
// F64 RmsNorm/LayerNorm/Softmax/Rope/Attention for graphs promoted to F64
pub mod f64_kernels;
pub mod geev;
// the exact Accelerate symbols NumPy / SciPy call ($NEWLAPACK$ILP64 / $NEWLAPACK)
pub mod numpy_blas;
pub mod scipy_blas;
// the OpenBLAS (Haswell) kernels and LAPACK NumPy/SciPy run on the Linux reference
pub use expand::{NO_THUNK_ARM, expand_cpu_nop_fused, prepare_graph_for_thunks};
pub use rlx_linux_ref::lapack as numpy_lapack;
pub use rlx_linux_ref::openblas as numpy_openblas;
/// Which numpy OpenBLAS release [`numpy_openblas`] reproduces (process-wide).
pub use rlx_linux_ref::{OpenBlas, use_numpy_openblas};
pub mod gdn;
pub mod gguf_matmul;
pub(crate) mod gguf_route;
pub mod gguf_scheme;
pub mod iir; // IIR biquad zero-phase Butterworth filtering (filter-bank front-end)
pub mod spd; // SPD-manifold Riemannian kernels (logm/expm/sqrtm, AIRM distance, Karcher mean, batched eigh)
pub mod spd_batched; // batched, differentiable ReEig/LogEig custom ops (f64 LAPACK per matrix, rayon over the batch)
pub mod spd_kernels; // CpuKernel impls for the core SPDNet ops (BiMap/ReEig/LogEig/SpdBatchNorm)
pub use gguf_scheme::quant_scheme_for_ggml;
pub mod im2col;
#[cfg(all(feature = "int8-gemv", rlx_cpu_x86))]
mod int8_gemv;
pub mod int_storage;
pub mod intrinsics;
pub mod kernel_config;
pub mod kernels;
pub mod llada2_gate;
pub mod lm_head;
pub mod moe_residency;
pub mod moe_split;
pub mod moe_topk_capture;
pub mod ms_deform_attn;
pub mod naive;
pub mod onnx_control_flow;
pub mod onnx_indexing;
pub mod onnx_ref;
pub mod op_registry;
pub mod supported_ops;
pub use supported_ops::SUPPORTED_OPS;
#[cfg(all(not(rlx_cpu_blas), rlx_cpu_blocked_gemm))]
mod dot_gemm;
#[cfg(all(target_arch = "x86_64", not(rlx_cpu_blas), rlx_cpu_blocked_gemm))]
mod panel_gemm;
pub mod pool;
#[cfg(all(target_arch = "x86_64", not(rlx_cpu_blas), rlx_cpu_blocked_gemm))]
mod prompt_attention;
pub(crate) mod q4k_simd;
#[cfg(rlx_cpu_sparse_lu)]
pub mod sparse_lu;
#[cfg(all(feature = "spin-pool", not(target_family = "wasm")))]
pub mod spin_pool;
pub mod splat;
pub mod thunk;
pub mod tile;
pub mod training_bwd;
pub mod umap_knn;
pub mod vmath;
#[cfg(not(target_family = "wasm"))]
mod warm;
/// The wasm SIMD intrinsics: `core::arch::wasm32`, or on Memory64 the same
/// set under `core::arch::wasm64` (nightly `simd_wasm64`, which `build.py
/// --mem64` turns on for every crate).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use core::arch::wasm32 as wasm_arch;
#[cfg(all(target_arch = "wasm64", target_feature = "simd128"))]
pub(crate) use core::arch::wasm64 as wasm_arch;
#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
mod wasm_gemm;
