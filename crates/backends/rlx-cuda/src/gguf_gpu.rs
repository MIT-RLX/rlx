// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! GPU GGUF dequant + cuBLAS matmul for `Op::DequantMatMul` and grouped MoE
//! `Op::DequantGroupedMatMul`.
//!
//! Flow: launch `dequant_gguf` into arena scratch, then `C = X @ W^T` via
//! the shared `matmul_bt` kernel (GGUF row-major `[n,k]` weights).
//!
//! See [docs/gguf-backend-paths.md](../../../docs/gguf-backend-paths.md).

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use rlx_ir::{Graph, Op};
use std::sync::Arc;

use crate::gguf_host::scheme_from_id;
use crate::kernels::{
    dequant_gguf_kernel, dequant_matmul_gguf_g8_gemv_kernel,
    dequant_matmul_gguf_gemv_rows_id_kernel, dequant_matmul_gguf_kernel,
    dequant_matmul_gguf_q1_gemv_kernel, dequant_matmul_gguf_q2_gemv_kernel,
    dequant_matmul_gguf_q4k_gemv_kernel, dequant_matmul_gguf_q4k_gemv_warp_kernel,
    matmul_bt_kernel, matmul_bt_tma_kernel,
};

fn slab_bytes_for(scheme: rlx_ir::quant::QuantScheme, k: usize, n: usize) -> usize {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    (k * n) / block_elems * block_bytes
}

pub fn gguf_fused_m1_env_disabled() -> bool {
    matches!(
        rlx_ir::env::var("RLX_CUDA_GGUF_FUSED_M1")
            .or_else(|| std::env::var("ORPHEUS_CUDA_GGUF_FUSED_M1").ok())
            .as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Most bytes of dequantized weight a GGUF matmul holds at once.
const GGUF_SLICE_BYTES: usize = 64 << 20;

/// Rows of the `[n, k]` weight [`run_dequant_matmul_gguf_gpu`] dequantizes at a
/// time: all of them while the matrix fits [`GGUF_SLICE_BYTES`], otherwise a
/// multiple of `matmul_bt`'s 32-column tile, so each output is computed as it
/// would be unsliced. A 6656 × 19968 feed-forward matrix is 507 MiB as f32 and
/// a 202048-row LM head 5 GiB, reserved in every executable that has one.
pub fn gguf_slice_rows(scheme_id: u32, k: usize, n: usize) -> usize {
    let whole = k * n * 4 <= GGUF_SLICE_BYTES
        // Rows that share a block cannot be decoded apart.
        || !k.is_multiple_of((scheme_from_id(scheme_id).gguf_block_size() as usize).max(1))
        // The Hopper kernel has no output stride.
        || crate::runtime_config().tma;
    if whole {
        return n;
    }
    (GGUF_SLICE_BYTES / (k * 4) / 32 * 32).max(32).min(n)
}

/// Max f32 scratch for dequantized weights across all GGUF ops.
pub fn dequant_gguf_scratch_bytes(graph: &Graph) -> usize {
    let fused_disabled = gguf_fused_m1_env_disabled();
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.is_gguf()
        {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            // Decode GEMV (m==1, fused, scratch-free — see backend.rs) needs no
            // f32 dequant slab. Skipping it avoids reserving the multi-GiB
            // tied-embed dequant scratch (Gemma 4 12B lm_head: 3840*262144*4 =
            // 4 GiB) that would push the arena past 16 GiB VRAM and OOM.
            // When `RLX_CUDA_GGUF_FUSED_M1=0`, keep planning scratch so the
            // dequant+matmul fallback stays on-device (or host if scratch is 0).
            let scheme_id = crate::gguf_host::gguf_scheme_id(*scheme);
            if !fused_disabled
                && (gguf_fused_gemv_m1_supported(scheme_id, m, k)
                    || gguf_gemv_rows_supported(scheme_id, m, k))
            {
                continue;
            }
            max = max.max(k * gguf_slice_rows(scheme_id, k, n) * std::mem::size_of::<f32>());
        }
        // MxFp4x2 decodes into the same f32 [n,k] scratch before matmul_bt.
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.mxfp4x2_config().is_some()
        {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            max = max.max(k * n * std::mem::size_of::<f32>());
        }
        if let Op::DequantGroupedMatMul { scheme } = &node.op {
            let in_shape = &graph.node(node.inputs[0]).shape;
            let m = in_shape.dim(in_shape.rank() - 2).unwrap_static();
            let k = in_shape.dim(in_shape.rank() - 1).unwrap_static();
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let scheme_id = crate::gguf_host::gguf_scheme_id(*scheme);
            if gguf_grouped_small_m_supported(scheme_id, m, k) {
                continue;
            }
            // dequant slab + packed input + packed output (bytes).
            max = max.max(k * n * 4 + m * k * 4 + m * n * 4);
        }
    }
    max
}

/// Fused on-device GEMV for decode (`m == 1`) on Q4_K / Q6_K / Q1_0 / Q2_0 /
/// G8_0 — matches rlx-vulkan `dequant_matmul` and rlx-cpu `gguf_matmul_bt`.
///
/// Membership here is load-bearing twice over: it selects the scratch-free
/// kernel *and* tells [`dequant_gguf_scratch_bytes`] not to reserve an
/// `[n, k]` f32 slab for the op.
pub fn gguf_fused_gemv_m1_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    if m != 1 {
        return false;
    }
    match scheme_id {
        // Q4_K / Q6_K: 256-elem super-blocks
        0 | 2 => k.is_multiple_of(256),
        // Q1_0 (Bonsai): 128-elem blocks
        24 => k.is_multiple_of(128),
        // Q2_0 (Ternary-Bonsai / Pestle factors): 128-elem blocks
        25 => k.is_multiple_of(128),
        // G8_0 (Pestle token_embd / lm_head): 32-elem blocks
        28 => k.is_multiple_of(32),
        // Q8_0: 32-elem blocks; Q5_K: 256; FP8-B128: 128 (`gguf_gemv_elem` only)
        20 => k.is_multiple_of(32),
        30 | 31 => k.is_multiple_of(128),
        1 => gguf_gemv_elem_enabled() && k.is_multiple_of(256),
        _ => false,
    }
}

/// Rows **one launch** of the grouped small-m GEMV decodes (`GGUF_GEMV_ID_ROWS`).
pub const GGUF_GROUPED_GEMV_ROWS_MAX: usize = 16;

/// Most activation rows covered by the chunked grouped small-m GEMV.
pub const ADA_MOE_MAX_ROWS: usize = 128;

/// Whether the grouped small-m GEMV covers `m` rows of this scheme without a
/// host counting-sort readback or `[k, n]` dequant slab.
pub fn gguf_grouped_small_m_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    (1..=ADA_MOE_MAX_ROWS).contains(&m)
        && match scheme_id {
            20 => k.is_multiple_of(32),
            11 => k.is_multiple_of(64),
            30 | 31 => k.is_multiple_of(128),
            0..=2 => k.is_multiple_of(256),
            _ => false,
        }
}

/// The launches one grouped small-m GEMV issues, in order, without allocating:
/// `(rows, x_byte_off, idx_byte_off, out_byte_off)` per launch.
#[inline]
pub fn grouped_small_m_launches(
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    idx_byte_off: usize,
    out_byte_off: usize,
) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let mut start = 0usize;
    std::iter::from_fn(move || {
        if start >= m {
            return None;
        }
        let rows = (m - start).min(GGUF_GROUPED_GEMV_ROWS_MAX);
        let launch = (
            rows,
            x_byte_off + start * k * 4,
            idx_byte_off + start * 4,
            out_byte_off + start * n * 4,
        );
        start += rows;
        Some(launch)
    })
}

/// Capture-safe grouped MoE GEMV for `m <= ADA_MOE_MAX_ROWS` rows: zero D2H,
/// zero H2D, no host counting-sort plan.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_grouped_matmul_gguf_small_m(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    out_byte_off: usize,
) {
    debug_assert!(gguf_grouped_small_m_supported(scheme_id, m, k));
    let scheme = scheme_from_id(scheme_id);
    let slab_bytes = slab_bytes_for(scheme, k, n);
    let kernel = dequant_matmul_gguf_gemv_rows_id_kernel(ctx);
    let (n_u, k_u) = (n as u64, k as u64);
    let w_u = w_byte_off as u64;
    let slab_u = slab_bytes as u64;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(8), num_experts as u32, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    for (rows, x_off, idx_off, out_off) in
        grouped_small_m_launches(m, k, n, x_byte_off, idx_byte_off, out_byte_off)
    {
        let m_u = rows as u64;
        let x_u = (x_off / 4) as u64;
        let out_u = (out_off / 4) as u64;
        let ids_u = (idx_off / 4) as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&m_u)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u)
            .arg(&scheme_id)
            .arg(&ids_u)
            .arg(&slab_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: grouped gguf small-m gemv launch failed");
        }
    }
}

/// Most activation rows [`run_dequant_matmul_gguf_gemv_rows`] takes.
pub const GGUF_GEMV_MAX_ROWS: usize = 4;

/// Whether the few-row GEMV covers `m` rows of this scheme (a speculative
/// verify step's 2–4 tokens): the element-strided kernel's schemes.
pub fn gguf_gemv_rows_supported(scheme_id: u32, m: usize, k: usize) -> bool {
    (2..=GGUF_GEMV_MAX_ROWS).contains(&m)
        && match scheme_id {
            20 => k.is_multiple_of(32),
            30 | 31 => k.is_multiple_of(128),
            1 => k.is_multiple_of(256),
            0 | 2 => gguf_gemv_elem_enabled() && k.is_multiple_of(256),
            _ => false,
        }
}

/// The element-strided GEMV for `m` (2–4) rows: each weight chunk decoded
/// once for every row, each row's output the `m == 1` kernel's.
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_gguf_gemv_rows(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    n: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    debug_assert!(gguf_gemv_rows_supported(scheme_id, m, k));
    if scheme_id == 0
        && run_q4k_fused(
            ctx,
            stream,
            buffer,
            (m, n, k),
            x_byte_off,
            w_byte_off,
            out_byte_off,
        )
    {
        return;
    }
    let kernel = crate::kernels::dequant_matmul_gguf_gemv_rows_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(8), 1, 1),
        block_dim: (256u32, 1, 1),
        shared_mem_bytes: 0,
    };
    let (m_u, n_u, k_u) = (m as u64, n as u64, k as u64);
    let x_u = (x_byte_off / 4) as u64;
    let w_u = w_byte_off as u64;
    let out_u = (out_byte_off / 4) as u64;
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&x_u)
        .arg(&w_u)
        .arg(&out_u)
        .arg(&scheme_id);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_matmul_gguf_gemv_rows launch failed");
    }
}

/// The element-strided decode GEMV for Q4_K / Q6_K (Q8_0 always uses it):
/// on unless `RLX_GGUF_GEMV_ELEM=0`.
pub fn gguf_gemv_elem_enabled() -> bool {
    rlx_ir::env::var("RLX_GGUF_GEMV_ELEM").as_deref() != Some("0")
}

/// Launch fused GGUF GEMV (`m == 1`) — one thread per output column for
/// Q4_K/Q6_K; cooperative block-per-row for Q1_0 / Q2_0 / G8_0.
pub fn run_dequant_matmul_gguf_gemv_m1(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    n: usize,
    k: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) {
    debug_assert!(gguf_fused_gemv_m1_supported(scheme_id, 1, k));
    let x_off = x_byte_off / 4;
    let out_off = out_byte_off / 4;

    // Q1_0: one CTA per output row — threads split the k/128 weight blocks.
    // Cuts the serial-per-row decode that dominated Bonsai-27B tok/s.
    if scheme_id == 24 {
        let kernel = dequant_matmul_gguf_q1_gemv_kernel(ctx);
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_q1_gemv launch failed");
        }
        return;
    }

    // Q2_0 / G8_0: same cooperative block-per-row shape as Q1_0. Being
    // scratch-free is the point as much as the speed — the alternative path
    // materializes the whole [n, k] weight as f32, and Pestle's 248320-row
    // lm_head is a 5.1 GiB slab that does not fit beside the packed weights
    // on a 16 GiB card.
    if scheme_id == 25 || scheme_id == 28 {
        let kernel = if scheme_id == 25 {
            dequant_matmul_gguf_q2_gemv_kernel(ctx)
        } else {
            dequant_matmul_gguf_g8_gemv_kernel(ctx)
        };
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: fused Q2_0/G8_0 GEMV launch failed");
        }
        return;
    }

    // Q4_K: OPT-IN warp-per-row GEMV (`RLX_CUDA_Q4K_GEMV_WARP=1`). One warp (32
    // lanes) per output row, lanes split each super-block's 256 elements — full
    // occupancy at small k (unlike the block-per-row `..._q4k_gemv` coop kernel,
    // which idles all but `k/256` lanes). 8 warps/block → block holds 8 rows.
    if scheme_id == 0 && rlx_ir::env::flag("RLX_CUDA_Q4K_GEMV_WARP") {
        let kernel = dequant_matmul_gguf_q4k_gemv_warp_kernel(ctx);
        let warps_per_block = 8u32;
        let block = warps_per_block * 32u32;
        let grid = (n as u32).div_ceil(warps_per_block);
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_q4k_gemv_warp launch failed");
        }
        return;
    }

    // Q4_K: OPT-IN cooperative block-per-row GEMV (`RLX_CUDA_Q4K_GEMV_COOP=1`).
    // Coalesced weight loads (contiguous super-blocks per row) + fused dequant
    // (no local slab) + Neumaier reduce — vs the default one-thread-per-row
    // scalar path whose 32 lanes each stride a whole row. Left opt-in because
    // (a) it's Neumaier-compensated so NOT bit-identical to the scalar path
    // (validated coherent only on LFM2.5-Q4_K so far — this kernel is shared by
    // every CUDA GGUF model), and (b) at small k (few super-blocks/row) the
    // coalescing win is modest. Enable once validated across more models.
    if scheme_id == 0 && rlx_ir::env::flag("RLX_CUDA_Q4K_GEMV_COOP") {
        let kernel = dequant_matmul_gguf_q4k_gemv_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (128u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_q4k_gemv launch failed");
        }
        return;
    }

    // Q4_K by default: the plain f32 kernel.
    if scheme_id == 0
        && gguf_gemv_elem_enabled()
        && run_q4k_fused(
            ctx,
            stream,
            buffer,
            (1, n, k),
            x_byte_off,
            w_byte_off,
            out_byte_off,
        )
    {
        return;
    }

    // Q8_0 / Q4_K / Q5_K / Q6_K: one block per row, threads striding its elements
    // (all busy at any k). `RLX_GGUF_GEMV_ELEM=0` keeps the one-thread-per-row
    // scalar kernel for Q4_K / Q6_K.
    if matches!(scheme_id, 1 | 20 | 30 | 31) || gguf_gemv_elem_enabled() {
        let kernel = crate::kernels::dequant_matmul_gguf_gemv_elem_kernel(ctx);
        // 8 rows of 32 threads per block.
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(8), 1, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_u = n as u64;
        let k_u = k as u64;
        let x_u = x_off as u64;
        let w_u = w_byte_off as u64;
        let out_u = out_off as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&n_u)
            .arg(&k_u)
            .arg(&x_u)
            .arg(&w_u)
            .arg(&out_u)
            .arg(&scheme_id);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_matmul_gguf_gemv_elem launch failed");
        }
        return;
    }

    let kernel = dequant_matmul_gguf_kernel(ctx);
    let (grid, block) = crate::kernels::dispatch_grid_1d(n as u32, 64);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    };
    let x_off_u = x_off as u32;
    let out_off_u = out_off as u32;
    let w_off = w_byte_off as u32;
    let n_u = n as u32;
    let k_u = k as u32;
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&n_u)
        .arg(&k_u)
        .arg(&x_off_u)
        .arg(&w_off)
        .arg(&out_off_u)
        .arg(&scheme_id);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_matmul_gguf launch failed");
    }
}

/// Double-single (compensated) dot-product accumulation — see matmul_bt.cu.
/// Always on for Q1_0 (`default`) unless `RLX_CUDA_MATMUL_PRECISE=0`; also via
/// `RLX_CUDA_PARITY` / `RLX_CUDA_NO_TF32`. Improves near-tie argmaxes for 1-bit.
fn matmul_bt_precise(default: bool) -> bool {
    let off = matches!(
        rlx_ir::env::var("RLX_CUDA_MATMUL_PRECISE").as_deref(),
        Some("0") | Some("false") | Some("off")
    );
    !off && (default
        || rlx_ir::env::flag("RLX_CUDA_PARITY")
        || rlx_ir::env::flag("RLX_CUDA_NO_TF32")
        || rlx_ir::env::flag("RLX_CUDA_MATMUL_PRECISE"))
}

/// `X[m,k] @ W[n,k]^T` with `W` in Q4_K, decoded inside the multiply, in plain
/// f32 sums: one warp per output row up to 4 rows, shared-memory tiles above.
/// False when the kernels do not cover it, or where the compensated ones were
/// asked for ([`matmul_bt_precise`]). `RLX_CUDA_Q4K_FUSED=0` turns them off.
fn run_q4k_fused(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    (m, n, k): (usize, usize, usize),
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
) -> bool {
    use crate::kernels as ker;
    let covered = k.is_multiple_of(256)
        && x_byte_off.is_multiple_of(16)
        && w_byte_off.is_multiple_of(16)
        && !matmul_bt_precise(false)
        && rlx_ir::env::var("RLX_CUDA_Q4K_FUSED").as_deref() != Some("0");
    if !covered {
        return false;
    }
    // Rows of X in a tile, and the threads that hold them.
    let (kernel, tile, lanes) = match m {
        1 => (ker::dequant_matmul_gguf_q4k_gemv1_kernel(ctx), 0, 0),
        2..=4 => (ker::dequant_matmul_gguf_q4k_gemv4_kernel(ctx), 0, 0),
        5..=16 => (ker::dequant_matmul_gguf_q4k_gemm16_kernel(ctx), 16, 4),
        17..=64 => (ker::dequant_matmul_gguf_q4k_gemm32_kernel(ctx), 32, 4),
        _ => (ker::dequant_matmul_gguf_q4k_gemm128_kernel(ctx), 128, 16),
    };
    let few = tile == 0;
    let cfg = if few {
        LaunchConfig {
            grid_dim: (n.div_ceil(8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    } else {
        LaunchConfig {
            grid_dim: (n.div_ceil(128) as u32, m.div_ceil(tile) as u32, 1),
            block_dim: (16, lanes, 1),
            shared_mem_bytes: 0,
        }
    };
    let (m, n, k) = (m as u64, n as u64, k as u64);
    let (n_k, k_n) = if few { (n, k) } else { (k, n) };
    let (x, w) = (x_byte_off as u64 / 4, w_byte_off as u64);
    let out = out_byte_off as u64 / 4;
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m)
        .arg(&n_k)
        .arg(&k_n)
        .arg(&x)
        .arg(&w)
        .arg(&out);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: fused Q4_K matmul launch failed");
    }
    true
}

/// Launch `matmul_bt`: `C[m,n] = A[m,k] @ W[n,k]^T` with row-major arena offsets;
/// rows of `C` are `ldc` apart.
fn run_matmul_bt(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    out_byte_off: usize,
    ldc: usize,
    precise_default: bool,
) {
    let kernel = matmul_bt_kernel(ctx);
    let cfg = LaunchConfig {
        grid_dim: (n.div_ceil(32) as u32, m.div_ceil(32) as u32, 1),
        block_dim: (8, 8, 1),
        shared_mem_bytes: 0,
    };
    let m_u = m as u32;
    let k_u = k as u32;
    let n_u = n as u32;
    let ldc_u = ldc as u32;
    // 64-bit element offsets: the packed 27B arena is >4 GB, so a u32 offset
    // truncates and the sgemm reads/writes the wrong rows (garbage logits).
    // Kernel params are `unsigned long long` (see matmul_bt.cu).
    let a_off = (x_byte_off / 4) as u64;
    let b_off = (w_byte_off / 4) as u64;
    let c_off = (out_byte_off / 4) as u64;
    let precise = matmul_bt_precise(precise_default) as u32;

    // Opt-in Hopper TMA NT GEMM (`RLX_CUDA_TMA` on sm_90). Only when compensated
    // accumulation isn't requested (the TMA kernel does plain FMA) and the tile
    // is eligible; otherwise fall through to `matmul_bt`. Inert off sm_90.
    if precise == 0 && ldc == n && crate::backend::tma_arch(ctx).is_some() {
        let base = {
            let (p, _guard) = buffer.device_ptr(stream);
            p
        };
        if let Some((a_map, w_map)) = crate::backend::build_tma_nt_maps(
            base,
            m as u32,
            k as u32,
            n as u32,
            x_byte_off as u64,
            w_byte_off as u64,
        ) {
            let tma = matmul_bt_tma_kernel(ctx);
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let c_off_u = (out_byte_off / 4) as u64;
            // matmul_bt_tma(a_map, w_map, arena, M, K, N, c_off): the two
            // tensor-maps are the leading grid-constant args.
            let mut launcher = stream.launch_builder(&tma.function);
            launcher
                .arg(&a_map)
                .arg(&w_map)
                .arg(&mut *buffer)
                .arg(&m_u)
                .arg(&k_u)
                .arg(&n_u)
                .arg(&c_off_u);
            unsafe {
                launcher
                    .launch(cfg)
                    .expect("rlx-cuda: matmul_bt_tma launch failed");
            }
            return;
        }
    }

    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&m_u)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&a_off)
        .arg(&b_off)
        .arg(&c_off)
        .arg(&precise)
        .arg(&ldc_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: matmul_bt launch failed");
    }
}

/// MxFp4x2 two-level residual E2M1 `DequantMatMul` on CUDA: decode the packed
/// `[plane0|plane1]` weight + `[s0|s1]` scales into f32 `[n,k]` scratch (the
/// `matmul_bt` row-major convention, via `mxfp4x2_dequant_nk`), then
/// `C = X @ Wᵀ`. Twin of `rlx_rocm::gguf_gpu::run_dequant_matmul_mxfp4x2_gpu`
/// (which uses hipBLAS sgemm(N,N) + the `[k,n]` `mxfp4x2_dequant` kernel).
#[allow(clippy::too_many_arguments)]
pub fn run_dequant_matmul_mxfp4x2_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    group: usize,
    x_byte_off: usize,
    w_byte_off: usize,
    scale_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    let total = (k * n) as u32;
    let threads = 256u32.min(total).max(1);
    let grid = total.div_ceil(threads);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let kernel = crate::kernels::mxfp4x2_dequant_nk_kernel(ctx);
    let w_off_u64 = w_byte_off as u64;
    let s_f32_off = (scale_byte_off / 4) as u64;
    let dst_f32_off = (scratch_byte_off / 4) as u64;
    let (k_u, n_u, g_u) = (k as u32, n as u32, group as u32);
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&w_off_u64)
        .arg(&s_f32_off)
        .arg(&dst_f32_off)
        .arg(&k_u)
        .arg(&n_u)
        .arg(&g_u);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: mxfp4x2_dequant_nk launch failed");
    }

    run_matmul_bt(
        ctx,
        stream,
        buffer,
        m,
        k,
        n,
        x_byte_off,
        scratch_byte_off,
        out_byte_off,
        n,
        false,
    );
}

/// Dequantize `total` weights at `w_byte_off` to f32 at `dst_byte_off`.
fn run_dequant_gguf(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    total: usize,
    scheme_id: u32,
    w_byte_off: usize,
    dst_byte_off: usize,
) {
    // 64-bit arena offsets — see dequant_gguf.cu. The >4 GB packed-27B arena
    // overflows u32 → wrong weight slot → garbage.
    let w_off = w_byte_off as u64;
    let dst_off = (dst_byte_off / 4) as u64;
    // Q4_K / Q5_K / Q6_K, NVFP4, Q8_0, FP8-B128.
    if matches!(scheme_id, 0..=2 | 11 | 20 | 30 | 31) && dst_byte_off.is_multiple_of(16) {
        let kernel = crate::kernels::dequant_gguf_elem_kernel(ctx);
        let cfg = LaunchConfig {
            grid_dim: ((total / 8).div_ceil(256) as u32, 1, 1),
            block_dim: (256u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let total_u = total as u64;
        let mut launcher = stream.launch_builder(&kernel.function);
        launcher
            .arg(&mut *buffer)
            .arg(&w_off)
            .arg(&dst_off)
            .arg(&total_u)
            .arg(&scheme_id);
        unsafe {
            launcher
                .launch(cfg)
                .expect("rlx-cuda: dequant_gguf_elem launch failed");
        }
        return;
    }
    let num_blocks = total / scheme_from_id(scheme_id).gguf_block_size() as usize;
    let threads = 256u32.min(num_blocks as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (num_blocks.div_ceil(threads as usize) as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    };
    let nb_u32 = num_blocks as u32;
    let kernel = dequant_gguf_kernel(ctx);
    // Materialise the IQ grid LUT on this context once (cached). Bound
    // as a kernel arg unconditionally — non-IQ schemes ignore the pointer.
    let lut = crate::iq_grid::cuda_iq_grid_buffer(ctx, stream);
    use cudarc::driver::DevicePtr;
    let (lut_ptr, _lut_rec) = lut.device_ptr(stream);
    let mut launcher = stream.launch_builder(&kernel.function);
    launcher
        .arg(&mut *buffer)
        .arg(&w_off)
        .arg(&dst_off)
        .arg(&scheme_id)
        .arg(&nb_u32)
        .arg(&lut_ptr);
    unsafe {
        launcher
            .launch(cfg)
            .expect("rlx-cuda: dequant_gguf launch failed");
    }
}

/// Dequantize into arena scratch, then `C = X @ W^T` via `matmul_bt`,
/// [`gguf_slice_rows`] rows of `W` at a time.
pub fn run_dequant_matmul_gguf_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    let scheme = scheme_from_id(scheme_id);
    let block_elems = scheme.gguf_block_size() as usize;
    let slice = gguf_slice_rows(scheme_id, k, n);
    if k * n / block_elems.max(1) == 0 {
        panic!(
            "rlx-cuda: dequant_gguf num_blocks=0 (m={m}, k={k}, n={n}, scheme_id={scheme_id}, block_elems={block_elems})"
        );
    }

    // Scheme 24 = GgufQ1_0 — auto-enable compensated matmul by default.
    // Also auto-enable for large K, where the naive f32 k-reduction loses
    // several mantissa bits that the dequant just produced: opt in by setting
    // RLX_CUDA_MATMUL_PRECISE_MIN_K to the K above which compensation kicks in
    // for every GGUF scheme. Default unset ⇒ no perf change (compensation
    // stays opt-in for non-Q1_0 via RLX_CUDA_MATMUL_PRECISE / PARITY / NO_TF32,
    // which run_matmul_bt already honors regardless of `precise_default`).
    let precise_min_k =
        rlx_ir::env::var("RLX_CUDA_MATMUL_PRECISE_MIN_K").and_then(|v| v.parse::<usize>().ok());
    let precise_default = scheme_id == 24 || precise_min_k.is_some_and(|t| k >= t);
    let precise = matmul_bt_precise(precise_default);
    if scheme_id == 0
        && !precise
        && run_q4k_fused(
            ctx,
            stream,
            buffer,
            (m, n, k),
            x_byte_off,
            w_byte_off,
            out_byte_off,
        )
    {
        return;
    }
    for at in (0..n).step_by(slice) {
        let rows = slice.min(n - at);
        run_dequant_gguf(
            ctx,
            stream,
            buffer,
            k * rows,
            scheme_id,
            w_byte_off + slab_bytes_for(scheme, k, at),
            scratch_byte_off,
        );
        run_matmul_bt(
            ctx,
            stream,
            buffer,
            m,
            k,
            rows,
            x_byte_off,
            scratch_byte_off,
            out_byte_off + at * 4,
            n,
            precise,
        );
    }
}

/// GPU dequant + grouped matmul for MoE packed expert stacks.
///
/// Scratch layout at `scratch_byte_off` (f32 bytes):
///   `[0 .. k*n)`: dequantized expert slab
///   `[k*n .. k*n+m*k)`: sorted token inputs
///   `[k*n+m*k .. k*n+m*k+m*n)`: sorted outputs before unpermute
pub fn run_dequant_grouped_matmul_gguf_gpu(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    buffer: &mut CudaSlice<f32>,
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme_id: u32,
    x_byte_off: usize,
    w_byte_off: usize,
    idx_byte_off: usize,
    scratch_byte_off: usize,
    out_byte_off: usize,
) {
    let scheme = scheme_from_id(scheme_id);
    let slab_bytes = slab_bytes_for(scheme, k, n);

    stream
        .synchronize()
        .expect("rlx-cuda: grouped gguf pre-sync failed");

    let x_f32_off = x_byte_off / 4;
    let mut x_host = vec![0f32; m * k];
    stream
        .memcpy_dtoh(&buffer.slice(x_f32_off..x_f32_off + m * k), &mut x_host)
        .expect("rlx-cuda: grouped gguf x dtoh failed");

    let idx_f32_off = idx_byte_off / 4;
    let mut idx_host = vec![0f32; m];
    stream
        .memcpy_dtoh(&buffer.slice(idx_f32_off..idx_f32_off + m), &mut idx_host)
        .expect("rlx-cuda: grouped gguf idx dtoh failed");

    let (packed_in, original_pos, offsets) =
        rlx_cpu::gguf_matmul::grouped_moe_sort_plan(&x_host, &idx_host, m, k, num_experts);

    let dequant_off = scratch_byte_off;
    let pack_in_off = scratch_byte_off + k * n * 4;
    let pack_out_off = scratch_byte_off + (k * n + m * k) * 4;

    stream
        .memcpy_htod(
            &packed_in,
            &mut buffer.slice_mut(pack_in_off / 4..pack_in_off / 4 + m * k),
        )
        .expect("rlx-cuda: grouped gguf pack_in htod failed");

    for e in 0..num_experts {
        let count = offsets[e + 1] - offsets[e];
        if count == 0 {
            continue;
        }
        let w_off = w_byte_off + e * slab_bytes;
        run_dequant_gguf(ctx, stream, buffer, k * n, scheme_id, w_off, dequant_off);

        let in_start = offsets[e];
        run_matmul_bt(
            ctx,
            stream,
            buffer,
            count,
            k,
            n,
            pack_in_off + in_start * k * 4,
            dequant_off,
            pack_out_off + in_start * n * 4,
            n,
            scheme_id == 24,
        );
    }

    let mut packed_out = vec![0f32; m * n];
    stream
        .memcpy_dtoh(
            &buffer.slice(pack_out_off / 4..pack_out_off / 4 + m * n),
            &mut packed_out,
        )
        .expect("rlx-cuda: grouped gguf pack_out dtoh failed");

    let mut out_host = vec![0f32; m * n];
    rlx_cpu::gguf_matmul::grouped_moe_unpermute_out(
        &packed_out,
        &original_pos,
        &mut out_host,
        m,
        n,
    );

    let out_f32_off = out_byte_off / 4;
    stream
        .memcpy_htod(
            &out_host,
            &mut buffer.slice_mut(out_f32_off..out_f32_off + m * n),
        )
        .expect("rlx-cuda: grouped gguf out htod failed");
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::quant::QuantScheme;
    use rlx_ir::{DType, Shape};

    fn grouped_moe(m: usize, scheme: QuantScheme, n: usize, k: usize, e: usize) -> Graph {
        let mut g = Graph::new("moe");
        let x = g.add_node(
            Op::Input { name: "x".into() },
            vec![],
            Shape::new(&[1, m, k], DType::F32),
        );
        let block_bytes = scheme.gguf_block_bytes() as usize;
        let block_elems = scheme.gguf_block_size() as usize;
        let wbytes = (k * n / block_elems) * block_bytes * e;
        let w = g.add_node(
            Op::Param {
                name: "blk.0.ffn_gate_exps.weight".into(),
            },
            vec![],
            Shape::new(&[wbytes], DType::U8),
        );
        let idx = g.add_node(
            Op::Input { name: "idx".into() },
            vec![],
            Shape::new(&[1, m], DType::F32),
        );
        let out = g.add_node(
            Op::DequantGroupedMatMul { scheme },
            vec![x, w, idx],
            Shape::new(&[1, m, n], DType::F32),
        );
        g.set_outputs(vec![out]);
        g
    }

    #[test]
    fn grouped_small_m_chunks_a_wide_block_into_16_row_launches() {
        let (k, n) = (2304usize, 1152usize);
        let launches: Vec<(usize, usize, usize, usize)> =
            grouped_small_m_launches(64, k, n, 0, 0, 0).collect();
        assert_eq!(launches.len(), 4);
        for (i, &(rows, x, idx, out)) in launches.iter().enumerate() {
            assert_eq!(rows, GGUF_GROUPED_GEMV_ROWS_MAX);
            assert_eq!(x, i * k * GGUF_GROUPED_GEMV_ROWS_MAX * 4);
            assert_eq!(idx, i * GGUF_GROUPED_GEMV_ROWS_MAX * 4);
            assert_eq!(out, i * n * GGUF_GROUPED_GEMV_ROWS_MAX * 4);
        }
        let ragged: Vec<(usize, usize, usize, usize)> =
            grouped_small_m_launches(24, k, n, 0, 0, 0).collect();
        assert_eq!(ragged.iter().map(|l| l.0).collect::<Vec<_>>(), vec![16, 8]);
        assert_eq!(grouped_small_m_launches(0, k, n, 0, 0, 0).count(), 0);
    }

    #[test]
    fn wide_grouped_blocks_plan_no_slab_and_cover_mixed_schemes() {
        let (k, n, e) = (2304usize, 1152usize, 4usize);
        for (scheme, id) in [
            (QuantScheme::GgufQ4K, 0u32),
            (QuantScheme::GgufQ6K, 2),
            (QuantScheme::GgufQ8_0, 20),
            (QuantScheme::GgufNVFP4, 11),
        ] {
            assert_eq!(crate::gguf_host::gguf_scheme_id(scheme), id);
            assert!(gguf_grouped_small_m_supported(id, 64, k));
            assert_eq!(
                dequant_gguf_scratch_bytes(&grouped_moe(64, scheme, n, k, e)),
                0
            );
        }
        assert!(!gguf_grouped_small_m_supported(0, ADA_MOE_MAX_ROWS + 1, k));
    }

    #[test]
    fn wide_matrices_are_dequantized_in_slices() {
        // Small enough: whole. k = 128 splits Q4_K's 256-value blocks: whole.
        assert_eq!(gguf_slice_rows(0, 2048, 2048), 2048);
        assert_eq!(gguf_slice_rows(0, 128, 1 << 20), 1 << 20);
        for (k, n) in [(6656, 19968), (19968, 6656), (6656, 202048)] {
            let r = gguf_slice_rows(0, k, n);
            assert!(r.is_multiple_of(32) && r < n && r * k * 4 <= GGUF_SLICE_BYTES);
        }
    }
}
