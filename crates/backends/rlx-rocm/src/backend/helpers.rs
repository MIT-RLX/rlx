// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex, OnceLock};

use rlx_ir::op::{Activation, BinaryOp, CmpOp, ReduceOp};
use rlx_ir::{Graph, NodeId};

use crate::arena::{Arena, HalfDtype};
use crate::device::RocmContext;
use crate::hip::{HipBuffer, HipDeviceptr};
use crate::hipblas::{
    HipblasComputeType, HipblasContext, HipblasDatatype, HipblasOperation, hipblas_gemm_default,
};

use super::ExecMode;

// ── log_fallback (port from rlx-cuda) ────────────────────────────────

pub(crate) fn log_fallback(tier: &str, err: impl std::fmt::Debug) {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        rlx_ir::env::var("RLX_ROCM_LOG_FALLBACK")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    });
    if enabled {
        eprintln!("rlx-rocm: tier '{tier}' fell back: {err:?}");
    }
}

// ── step_name (port from rlx-cuda) ────────────────────────────────────

pub(crate) fn rocm_fft_dtype_tag(dtype: rlx_ir::DType) -> u32 {
    match dtype {
        rlx_ir::DType::F32 => 0,
        rlx_ir::DType::F64 => 1,
        rlx_ir::DType::C64 => 2,
        other => panic!("rlx-rocm Op::Fft: unsupported dtype {other:?}"),
    }
}

pub(crate) fn rocm_fft_dtype_from_tag(tag: u32) -> rlx_ir::DType {
    match tag {
        0 => rlx_ir::DType::F32,
        1 => rlx_ir::DType::F64,
        2 => rlx_ir::DType::C64,
        other => panic!("rlx-rocm Op::Fft: bad dtype tag {other}"),
    }
}

// ── Op-id encoders + matmul shape (port from rlx-cuda) ───────────────

pub(crate) fn matmul_shape(
    graph: &Graph,
    node: &rlx_ir::Node,
    op_label: &str,
) -> (u32, u32, u32, u32, u32, u32, u32, NodeId, NodeId) {
    let a_id = node.inputs[0];
    let b_id = node.inputs[1];
    let a_shape = graph.node(a_id).shape.dims();
    let b_shape = graph.node(b_id).shape.dims();
    let out_shape = node.shape.dims();
    if a_shape.len() == 2 && b_shape.len() == 2 && out_shape.len() == 2 {
        let m = a_shape[0].unwrap_static() as u32;
        let k = a_shape[1].unwrap_static() as u32;
        let n = b_shape[1].unwrap_static() as u32;
        (m, k, n, 1, 0, 0, 0, a_id, b_id)
    } else if a_shape.len() >= 2 && b_shape.len() == 2 && out_shape.len() == a_shape.len() {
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
            1,
            0,
            0,
            0,
            a_id,
            b_id,
        )
    } else if a_shape.len() == b_shape.len() && a_shape.len() >= 3 {
        let leading_a: Vec<usize> = a_shape[..a_shape.len() - 2]
            .iter()
            .map(|d| d.unwrap_static())
            .collect();
        let leading_b: Vec<usize> = b_shape[..b_shape.len() - 2]
            .iter()
            .map(|d| d.unwrap_static())
            .collect();
        let count_a: usize = leading_a.iter().product();
        let count_b: usize = leading_b.iter().product();
        let m_inner = a_shape[a_shape.len() - 2].unwrap_static();
        let k_inner = a_shape[a_shape.len() - 1].unwrap_static();
        let n_inner = b_shape[b_shape.len() - 1].unwrap_static();
        let sa = (m_inner * k_inner) as u32;
        let sb = (k_inner * n_inner) as u32;
        // Broadcast a batch-1 operand across the batch (stride 0), matching the
        // other backends' batched-matmul broadcast; only reject genuine mismatches.
        let (b_count, stride_a, stride_b) = if leading_a == leading_b {
            (count_a, sa, sb)
        } else if count_a == 1 {
            (count_b, 0, sb)
        } else if count_b == 1 {
            (count_a, sa, 0)
        } else {
            panic!(
                "rlx-rocm {op_label}: batched shape mismatch \
                    a_leading={leading_a:?} b_leading={leading_b:?}"
            );
        };
        (
            m_inner as u32,
            k_inner as u32,
            n_inner as u32,
            b_count as u32,
            stride_a,
            stride_b,
            (m_inner * n_inner) as u32,
            a_id,
            b_id,
        )
    } else {
        panic!(
            "rlx-rocm {op_label}: unsupported shapes a={a_shape:?} b={b_shape:?} out={out_shape:?}"
        );
    }
}

pub(crate) fn binary_op_id(op: BinaryOp) -> u32 {
    op.opcode()
}

pub(crate) fn compare_op_id(op: CmpOp) -> u32 {
    op.opcode()
}

pub(crate) fn reduce_op_id(op: ReduceOp) -> u32 {
    op.opcode()
}

/// Op code for the `pool{1,2,3}d` kernels, whose legend is `0=max, 1=mean,
/// 2=sum, 3=min, 4=prod` — this differs from [`reduce_op_id`], which swaps Max
/// and Sum.
///
/// The two encodings feed the *same* shared kernel source, so using the wrong
/// one does not fail: it computes a different reduction and returns a plausible
/// tensor. Measured here, a max-pool came back exactly equal to a mean-pool
/// (correlation 1.000000000 against the wrong answer, 0.556 against the right
/// one) on a 3-D convolution the same backend computes exactly. CUDA carries
/// the same note, having hit this first.
pub(crate) fn pool_op_id(op: ReduceOp) -> u32 {
    op.pool_opcode()
}

pub(crate) fn activation_op_id(act: Activation) -> u32 {
    act.opcode_relu_first()
}

/// Upload a `&[u32]` to a freshly-allocated device buffer (analogue of
/// cudarc's `stream.clone_htod`). Used for transpose / expand meta
/// buffers.
/// Strides (in elements) for reading a row-major tensor of `in_dims` at
/// each coordinate of `out_dims`: right-aligned, 0 on broadcast axes.
pub(crate) fn broadcast_strides_for_out(in_dims: &[usize], out_dims: &[u32]) -> Vec<u32> {
    let rank = out_dims.len();
    let mut idims: Vec<u32> = vec![1; rank - in_dims.len()];
    idims.extend(in_dims.iter().map(|&d| d as u32));
    let mut cstr = vec![1u32; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        cstr[i] = cstr[i + 1] * idims[i + 1];
    }
    (0..rank)
        .map(|i| {
            if idims[i] == 1 && out_dims[i] != 1 {
                0
            } else {
                cstr[i]
            }
        })
        .collect()
}

pub(crate) fn upload_meta(ctx: &Arc<RocmContext>, data: &[u32]) -> HipBuffer<u32> {
    let mut buf = HipBuffer::<u32>::alloc_zeros(&ctx.runtime, data.len().max(1))
        .expect("rlx-rocm: meta upload alloc failed");
    buf.copy_from_host(data)
        .expect("rlx-rocm: meta upload htod failed");
    buf
}

/// Upload an arbitrary `&[f32]` slice to a specific arena offset
/// (used for Constant nodes during compile).
pub(crate) fn upload_to_arena(
    ctx: &Arc<RocmContext>,
    arena_ptr: HipDeviceptr,
    off_f32: usize,
    data: &[f32],
) {
    let dst = arena_ptr + (off_f32 as u64) * 4;
    let bytes = std::mem::size_of_val(data);
    unsafe {
        let _ = (ctx.runtime.hip_memcpy_htod)(dst, data.as_ptr() as *const _, bytes);
    }
}

/// Opt-in MFMA / WMMA matrix-core kernel via rocWMMA. Reads
/// `RLX_ROCM_MFMA=1` once at process start. When true and the higher
/// tiers (mixed-precision, hipBLASLt, hipBLAS) all decline, the
/// matmul dispatch picks the matrix-core kernel instead of the
/// scalar fallback. The kernel will fail to compile under hipRTC on
/// archs without rocWMMA support; the cache miss surfaces as a
/// clean fallback through the normal panic path here, so we keep
/// this opt-in.
pub(crate) fn use_mfma() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        rlx_ir::env::var("RLX_ROCM_MFMA")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// Whether a half weight would ever be read: not where hipBLAS has no GEMM of its
/// type (3.1 on a Radeon 780M has neither), which it says whatever the shape.
pub(crate) fn half_gemm_supported(
    ctx: &Arc<RocmContext>,
    blas: Option<&Arc<Mutex<HipblasContext>>>,
    dtype: HalfDtype,
) -> bool {
    static F16: OnceLock<bool> = OnceLock::new();
    static BF16: OnceLock<bool> = OnceLock::new();
    // Set where a vendor GEMM is not safe to call at all.
    if rlx_ir::env::flag("RLX_ROCM_NO_VENDOR_GEMM") {
        return false;
    }
    let Some(blas) = blas else { return false };
    let known = match dtype {
        HalfDtype::F16 => &F16,
        HalfDtype::Bf16 => &BF16,
    };
    *known.get_or_init(|| {
        let Ok(buf) = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, 16) else {
            return true;
        };
        let at = |elems: u64| buf.ptr + elems * 4;
        let blas = blas.lock().unwrap();
        let status = half_gemm(&blas, dtype, 2, 2, 2, at(0), at(4), at(8));
        unsafe {
            let _ = (ctx.runtime.hip_stream_sync)(ctx.default_stream);
        }
        if let Err(e) = status {
            log_fallback("matmul.hipblasGemmEx (probe)", e);
            // HIPBLAS_STATUS_NOT_SUPPORTED
            return e.0 != 7;
        }
        true
    })
}

/// `c = act @ weight`, `[m, k] @ [k, n]`, the inputs half and the output f32.
#[allow(clippy::too_many_arguments)]
fn half_gemm(
    blas: &HipblasContext,
    dtype: HalfDtype,
    m: u32,
    k: u32,
    n: u32,
    weight: HipDeviceptr,
    act: HipDeviceptr,
    c: HipDeviceptr,
) -> Result<(), crate::hipblas::HipblasError> {
    let alpha: f32 = 1.0;
    let beta: f32 = 0.0;
    let (half, compute) = match dtype {
        HalfDtype::F16 => (HipblasDatatype::R16F, HipblasComputeType::F32Fast16F),
        HalfDtype::Bf16 => (HipblasDatatype::R16BF, HipblasComputeType::F32Fast16BF),
    };
    unsafe {
        (blas.runtime.gemm_ex)(
            blas.handle,
            HipblasOperation::N,
            HipblasOperation::N,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32 as *const _,
            weight as *const _,
            half,
            n as i32,
            act as *const _,
            half,
            k as i32,
            &beta as *const f32 as *const _,
            c as *mut _,
            HipblasDatatype::R32F,
            n as i32,
            compute,
            hipblas_gemm_default(),
        )
    }
    .ok()
}

/// Mixed-precision matmul tier: when the weight (B input) is stored
/// in the half-arena, cast f32 activations to f16/bf16 in the scratch
/// buffer and run `hipblasGemmEx` with both inputs half + f32
/// accumulator. Returns `true` on success. Same shape as
/// `rlx-cuda::backend::try_mixed_precision_gemm` (free function so the
/// caller can hold `&self.schedule` across the call without violating
/// disjoint-field borrow checks).
pub(crate) fn try_mixed_precision_gemm_rocm(
    ctx: &Arc<RocmContext>,
    arena: &mut Arena,
    half_act_scratch: &mut Option<HipBuffer<u16>>,
    blas: Option<&Arc<Mutex<HipblasContext>>>,
    m: u32,
    k: u32,
    n: u32,
    batch: u32,
    a_off_f32: u32,
    b_off_f32: u32,
    c_off_f32: u32,
) -> bool {
    // The GEMM below is one matrix: it would leave the other batches unwritten.
    if batch > 1 {
        return false;
    }
    let (half_off, half_dtype) = match arena.half_by_f32_off.get(&b_off_f32).copied() {
        Some(v) => v,
        None => return false,
    };
    let blas = match blas {
        Some(b) => b,
        None => return false,
    };

    let act_elems = (m * k * batch.max(1)) as usize;
    let need_resize = half_act_scratch.as_ref().is_none_or(|s| s.len < act_elems);
    if need_resize {
        *half_act_scratch = HipBuffer::<u16>::alloc_zeros(&ctx.runtime, act_elems.max(4)).ok();
    }
    if half_act_scratch.is_none() {
        return false;
    }

    // Phase 1: cast activations f32 → f16/bf16 into the scratch.
    let n_total = m * k * batch.max(1);
    let dtype_id: u32 = match half_dtype {
        HalfDtype::F16 => 0,
        HalfDtype::Bf16 => 1,
    };
    let stream = ctx.default_stream;
    let kernel = crate::kernels::cast_f32_to_half_kernel(ctx);
    let arena_base = arena.buffer.ptr;
    let scratch_ptr = half_act_scratch.as_ref().unwrap().ptr;
    // The cast kernel takes a `float*` source pointer (already at the
    // input offset) and a `unsigned short*` dest. We use raw pointer
    // values so the kernel reads from a_off + i.
    let src_dev = arena_base + (a_off_f32 as u64) * 4;
    let mut src_pp = src_dev;
    let mut dst_pp = scratch_ptr;
    crate::launch_kernel!(
        kernel,
        stream,
        (n_total.div_ceil(256), 1, 1),
        (256, 1, 1),
        [&mut src_pp, &mut dst_pp, &n_total, &dtype_id]
    );

    // Phase 2: hipblasGemmEx with both inputs half + f32 output.
    let blas = blas.lock().unwrap();
    let half_buf_ptr = match arena.half_buffer.as_ref() {
        Some(b) => b.ptr,
        None => return false,
    };
    let weight_dev = half_buf_ptr + (half_off as u64) * 2; // u16 = 2 bytes
    let c_dev = arena_base + (c_off_f32 as u64) * 4;
    if let Err(e) = half_gemm(&blas, half_dtype, m, k, n, weight_dev, scratch_ptr, c_dev) {
        log_fallback("matmul.hipblasGemmEx (mixed)", e);
        return false;
    }
    true
}

pub(crate) fn im2col_use_gpu(n: u32, exec_mode: ExecMode) -> bool {
    if rlx_ir::env::var("RLX_ROCM_IM2COL_HOST").is_some() {
        return false;
    }
    if matches!(exec_mode, ExecMode::Graph) {
        return n > 0;
    }
    n > 0
}

pub(crate) fn pinned_io_enabled(exec_mode: ExecMode) -> bool {
    if matches!(exec_mode, ExecMode::Graph) {
        return true;
    }
    rlx_ir::env::var("RLX_ROCM_PINNED_IO").is_some_and(|v| !v.eq_ignore_ascii_case("0"))
}
