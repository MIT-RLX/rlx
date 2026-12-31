// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fused GGUF K-quant dequant + matmul without materializing full F32
//! weights (Tier C.11).
//!
//! Computes `C[m,n] = A[m,k] @ B^T` where `B` is `[n,k]` row-major in
//! packed GGUF layout. Activations stay f32: each super-block is dequantized
//! into stack storage and dotted against them. The one exception is the
//! opt-in `RLX_Q4K_FUSED_MIN_N` crossover, where Q4_K decode GEMVs quantize
//! the activation to Q8_K and use int8 NEON kernels (llama.cpp-style).

use rlx_gguf::QK_K;
use rlx_gguf::q2_dequant::{Q2_0_BLOCK_BYTES, Q8_0_G128_BYTES, QK2_0};
use rlx_ir::quant::QuantScheme;

use crate::gguf_route::{Activations, Path, RouteInputs};

pub(crate) fn dequant_block(scheme: QuantScheme, block: &[u8], out: &mut [f32; QK_K]) {
    match scheme {
        QuantScheme::GgufQ4K => rlx_gguf::dequant_q4_k_block(block, out),
        QuantScheme::GgufQ5K => rlx_gguf::dequant_q5_k_block(block, out),
        QuantScheme::GgufQ6K => rlx_gguf::dequant_q6_k_block(block, out),
        QuantScheme::GgufQ8K => rlx_gguf::dequant_q8_k_block(block, out),
        QuantScheme::GgufQ2K => rlx_gguf::dequant_q2_k_block(block, out),
        QuantScheme::GgufQ3K => rlx_gguf::dequant_q3_k_block(block, out),
        QuantScheme::GgufQ4_0 => rlx_gguf::dequant_q4_0_block(block, &mut out[..rlx_gguf::QK4_0]),
        QuantScheme::GgufQ4_1 => {
            rlx_gguf::dequant_q4_1_block(block, &mut out[..32]);
        }
        QuantScheme::GgufQ5_0 => {
            rlx_gguf::dequant_q5_0_block(block, &mut out[..32]);
        }
        QuantScheme::GgufQ5_1 => {
            rlx_gguf::dequant_q5_1_block(block, &mut out[..32]);
        }
        QuantScheme::GgufQ8_0 => rlx_gguf::dequant_q8_0_block(block, &mut out[..rlx_gguf::QK8_0]),
        // Block-level fast paths for the new schemes that share QK_K.
        QuantScheme::GgufTQ1_0 => rlx_gguf::tq_dequant::dequant_tq1_0_block(block, out),
        QuantScheme::GgufTQ2_0 => rlx_gguf::tq_dequant::dequant_tq2_0_block(block, out),
        // 128-element 1-bit block (PrismML Bonsai-27B); caller slices `out`.
        QuantScheme::GgufQ1_0 => rlx_gguf::q1_dequant::dequant_q1_0_block(
            block,
            (&mut out[..rlx_gguf::q1_dequant::QK1_0])
                .try_into()
                .unwrap(),
        ),
        QuantScheme::GgufQ2_0 => rlx_gguf::q2_dequant::dequant_q2_0_block(
            block,
            (&mut out[..rlx_gguf::q2_dequant::QK2_0])
                .try_into()
                .unwrap(),
        ),
        QuantScheme::GgufQ2_0G64 => rlx_gguf::q2_dequant::dequant_q2_0_g64_block(
            block,
            (&mut out[..rlx_gguf::q2_dequant::QK2_0_G64])
                .try_into()
                .unwrap(),
        ),
        // Fermion five-value ternary (Neutrino): 256-element blocks == QK_K,
        // so `out` maps 1:1. FV5 = transformer linears, FV5B = int8 embed/lm_head.
        QuantScheme::GgufFV5 => rlx_gguf::fv5_dequant::dequant_fv5_block(block, out),
        QuantScheme::GgufFV5B => rlx_gguf::fv5_dequant::dequant_fv5b_block(block, out),
        // 32-element exact-ternary block (Doses AI Pestle embed / lm_head).
        QuantScheme::GgufG8_0 => rlx_gguf::g8_dequant::dequant_g8_0_block(
            block,
            (&mut out[..rlx_gguf::g8_dequant::QKG8_0])
                .try_into()
                .unwrap(),
        ),
        // 128-element base-3 ternary block (PrismML Ternary Bonsai 2).
        QuantScheme::GgufPtq1_0 => rlx_gguf::ptq1_dequant::dequant_ptq1_0_block(
            block,
            (&mut out[..rlx_gguf::ptq1_dequant::QK_PTQ1_0])
                .try_into()
                .unwrap(),
        ),
        // 32-element blocks: caller slices `out` to the correct length.
        QuantScheme::GgufMXFP4 => rlx_gguf::mx_dequant::dequant_mxfp4_block(
            block,
            (&mut out[..rlx_gguf::mx_dequant::QK_MXFP4])
                .try_into()
                .unwrap(),
        ),
        QuantScheme::GgufNVFP4 => rlx_gguf::mx_dequant::dequant_nvfp4_block(
            block,
            (&mut out[..rlx_gguf::mx_dequant::QK_NVFP4])
                .try_into()
                .unwrap(),
        ),
        QuantScheme::GgufIQ4XS => rlx_gguf::iq_dequant::dequant_iq4_xs_block(block, out),
        QuantScheme::GgufIQ2XXS => rlx_gguf::iq_dequant::dequant_iq2_xxs_block(block, out),
        QuantScheme::GgufIQ2XS => rlx_gguf::iq_dequant::dequant_iq2_xs_block(block, out),
        QuantScheme::GgufIQ2S => rlx_gguf::iq_dequant::dequant_iq2_s_block(block, out),
        QuantScheme::GgufIQ3XXS => rlx_gguf::iq_dequant::dequant_iq3_xxs_block(block, out),
        QuantScheme::GgufIQ3S => rlx_gguf::iq_dequant::dequant_iq3_s_block(block, out),
        QuantScheme::GgufIQ1S => rlx_gguf::iq_dequant::dequant_iq1_s_block(block, out),
        QuantScheme::GgufIQ1M => rlx_gguf::iq_dequant::dequant_iq1_m_block(block, out),
        // 32-element block: caller slices `out`.
        QuantScheme::GgufIQ4NL => rlx_gguf::iq_dequant::dequant_iq4_nl_block(
            block,
            (&mut out[..rlx_gguf::iq_dequant::QK4_NL])
                .try_into()
                .unwrap(),
        ),
        // One bf16 per "block": the upper 16 bits of the f32.
        QuantScheme::GgufBF16 => {
            out[0] = f32::from_bits(u32::from(u16::from_le_bytes([block[0], block[1]])) << 16);
        }
        // 128-element FP8 block: f32 scale + 128 codes; caller slices `out`.
        QuantScheme::Fp8E4m3B128 | QuantScheme::Fp8E5m2B128 => {
            let fmt = rlx_ir::lowp_codec::fp8_b128::format(scheme).unwrap();
            rlx_ir::lowp_codec::fp8_b128::dequant_block(fmt, block, out)
        }
        other => panic!(
            "gguf_matmul: scheme {other:?} has no block-level dequant — use load-time dequant_cache"
        ),
    }
}

/// Fused dequant + `sgemm_bt` — `out` is zeroed then accumulated.
///
/// Block-fused reference kernel (no full-weight materialization). Opt in via
/// `RLX_GGUF_MATMUL_LEGACY=1`; default dispatch uses [`gguf_matmul_bt_dispatch`].
pub fn gguf_matmul_bt(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    let acts = crate::gguf_route::packed_activations(m, scheme, &RouteInputs::current());
    gguf_matmul_bt_ex(
        x, w_bytes, out, m, k, n, scheme, /*allow_parallel=*/ true, acts,
    );
}

/// Like [`gguf_matmul_bt`] but never spawns Rayon inside the `m==1` kernel.
///
/// Use this from an outer Rayon parallel region (e.g. MoE experts) so block-level
/// parallelism does not nest and oversubscribe the pool.
pub fn gguf_matmul_bt_serial(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    let acts = crate::gguf_route::packed_activations(m, scheme, &RouteInputs::current());
    gguf_matmul_bt_ex(
        x, w_bytes, out, m, k, n, scheme, /*allow_parallel=*/ false, acts,
    );
}

/// The packed kernel. `acts` comes from [`crate::gguf_route`] — the only
/// place an int8-activation arm can be granted.
fn gguf_matmul_bt_ex(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    allow_parallel: bool,
    acts: Activations,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * n);
    out.fill(0.0);

    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let total_elems = k * n;
    debug_assert!(
        total_elems.is_multiple_of(block_elems),
        "k*n={total_elems} not aligned to GGUF block {block_elems}"
    );
    // Some backends (notably rlx-mlx, see lower.rs:1554) recover (m, k, n)
    // from inferred MLX shapes that can round one dim up by a single block
    // when an intermediate node carries padding; the caller's k*n then
    // implies one more Q4K block than the GGUF actually stored. Clamp to
    // the bytes we actually have rather than panic in release mode.
    let blocks_in_bytes = w_bytes.len() / block_bytes;
    let num_blocks_computed = total_elems / block_elems;
    if num_blocks_computed != blocks_in_bytes {
        debug_assert_eq!(
            w_bytes.len(),
            num_blocks_computed * block_bytes,
            "Q4K matmul: caller (k={k}, n={n}) implies {num_blocks_computed} blocks but w_bytes holds {blocks_in_bytes}"
        );
    }
    let num_blocks = num_blocks_computed.min(blocks_in_bytes);

    let mut block_f32 = [0f32; QK_K];

    if m == 1 {
        let x_row = x;
        // Q2_0's int8 GEMV covers any thread count; it was granted by the plan.
        if acts.is_int8() && scheme == QuantScheme::GgufQ2_0 && k.is_multiple_of(QK2_0) {
            q2_0_gemv_parallel(x, w_bytes, out, k);
            return;
        }
        if allow_parallel && num_blocks >= 32 && crate::pool::num_threads() > 1 {
            gguf_matmul_bt_m1_parallel(
                x_row,
                w_bytes,
                out,
                k,
                n,
                scheme,
                num_blocks,
                block_bytes,
                block_elems,
                acts,
            );
        } else {
            gguf_matmul_bt_m1_sequential(
                x_row,
                w_bytes,
                out,
                scheme,
                num_blocks,
                block_bytes,
                block_elems,
                k,
                acts,
            );
        }
        return;
    }

    if scheme == QuantScheme::GgufQ4K && num_blocks * QK_K == k * n {
        let parallel = allow_parallel && crate::pool::num_threads() > 1;
        if crate::q4k_simd::gemm(x, w_bytes, out, k, n, parallel) {
            return;
        }
    }

    #[cfg(not(target_family = "wasm"))]
    if allow_parallel
        && k.is_multiple_of(block_elems)
        && block_elems <= QK_K
        && crate::pool::num_threads() > 1
    {
        gguf_matmul_bt_rows_generic_gemm(
            x,
            w_bytes,
            out,
            m,
            k,
            n,
            scheme,
            block_bytes,
            block_elems,
        );
        return;
    }
    // Rows of whole blocks (every GGUF projection): widen each weight row once,
    // then one contiguous dot per activation row. The element loop below costs
    // a division and a strided store per weight per row — 5-10x slower where
    // nothing else runs (wasm32, single-threaded).
    if k.is_multiple_of(block_elems) && num_blocks == k / block_elems * n {
        gguf_matmul_bt_rows_dot(x, w_bytes, out, m, k, n, scheme, block_bytes, block_elems);
        return;
    }
    for bi in 0..num_blocks {
        let off = bi * block_bytes;
        dequant_block(scheme, &w_bytes[off..off + block_bytes], &mut block_f32);
        let idx0 = bi * block_elems;
        for t in 0..block_elems {
            let idx = idx0 + t;
            let j = idx / k;
            let p = idx % k;
            let w_val = block_f32[t];
            for mi in 0..m {
                out[mi * n + j] += x[mi * k + p] * w_val;
            }
        }
    }
}

/// `out[mi, j] = x[mi, :] · W[j, :]` with `W` `[n, k]` in GGUF blocks: each
/// weight row widened once into a buffer, then dotted with every activation
/// row. Single-threaded; the dot is written so it vectorizes (wasm simd128,
/// NEON, SSE) without fast-math.
#[allow(clippy::too_many_arguments)]
fn gguf_matmul_bt_rows_dot(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    block_bytes: usize,
    block_elems: usize,
) {
    let row_bytes = k / block_elems * block_bytes;
    let mut blk = [0f32; QK_K];
    let mut widen = |j: usize, dst: &mut [f32]| {
        let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
        let blocks = row.chunks_exact(block_bytes);
        for (block, dst) in blocks.zip(dst.chunks_exact_mut(block_elems)) {
            dequant_block(scheme, block, &mut blk);
            dst.copy_from_slice(&blk[..block_elems]);
        }
    };
    // More rows are worth the tiled product: a strip of W widened, multiplied, and
    // its buffer used again. Not under `portable`, whose sums are those below.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if m >= 4 && !crate::config::portable() {
        const STRIP: usize = 64;
        let mut w = vec![0f32; STRIP.min(n) * k];
        let mut c = vec![0f32; m * STRIP.min(n)];
        for j0 in (0..n).step_by(STRIP) {
            let cols = STRIP.min(n - j0);
            for (j, dst) in w.chunks_exact_mut(k).take(cols).enumerate() {
                widen(j0 + j, dst);
            }
            crate::blas::sgemm_bt(x, &w[..cols * k], &mut c[..m * cols], m, k, cols, 1.0);
            for (row, c) in out.chunks_exact_mut(n).zip(c.chunks_exact(cols)) {
                row[j0..j0 + cols].copy_from_slice(c);
            }
        }
        return;
    }
    let mut wrow = vec![0f32; k];
    for j in 0..n {
        widen(j, &mut wrow);
        for mi in 0..m {
            out[mi * n + j] = dot_f32(&x[mi * k..(mi + 1) * k], &wrow);
        }
    }
}

/// A dot product in sixteen independent lanes: it vectorizes without reassociating
/// a single sum, and four vectors at a time do not wait for each other.
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return dot_f32_simd128(a, b);
    #[allow(unreachable_code)]
    dot_f32_lanes(a, b)
}

/// [`dot_f32_lanes`] with the sums kept in registers, where LLVM leaves them in
/// memory and each step waits for the last one's store. Same bits.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn dot_f32_simd128(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::wasm32::*;
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut s = [f32x4_splat(0.0); 4];
    for (x, y) in ca.iter().zip(cb) {
        // SAFETY: `at + 4 <= 16` floats of each chunk, read unaligned.
        let term = |s: v128, at: usize| unsafe {
            let (x, y) = (x.as_ptr().add(at), y.as_ptr().add(at));
            f32x4_add(s, f32x4_mul(v128_load(x.cast()), v128_load(y.cast())))
        };
        s = [term(s[0], 0), term(s[1], 4), term(s[2], 8), term(s[3], 12)];
    }
    let mut acc = [0f32; 16];
    for (dst, v) in acc.as_chunks_mut::<4>().0.iter_mut().zip(s) {
        // SAFETY: four floats, written unaligned.
        unsafe { v128_store(dst.as_mut_ptr().cast(), v) };
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn dot_f32_lanes(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// `true` when `RLX_GGUF_MATMUL_LEGACY=1` — force block-fused [`gguf_matmul_bt`].
#[inline]
pub fn gguf_matmul_use_legacy() -> bool {
    matches!(
        rlx_ir::env::var("RLX_GGUF_MATMUL_LEGACY").as_deref(),
        Some("1") | Some("true") | Some("TRUE")
    )
}

/// Dequant once (cached by weight bytes) + Accelerate/OpenBLAS `sgemm_bt`.
///
/// `C[m,n] = A[m,k] @ B^T` with GGUF `B` stored `[n,k]` row-major. Mirrors the MLX
/// dequant-cache path; repeated decode matmuls on the same static param reuse f32 weights.
#[cfg(rlx_cpu_blas)]
pub fn gguf_matmul_bt_cached(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    w_off: usize,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(out.len(), m * n);
    // Portable runs take the BLAS-less build's path, the fused blocks.
    if crate::config::portable() {
        return gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
    }
    let w_f32 = crate::dequant_cache::gguf_weight_f32(w_off, w_bytes, k, n, scheme);
    if m == 1 {
        out.fill(0.0);
        crate::blas::sgemv_nn(w_f32.as_ref(), x, out, n, k, 1.0, 0.0);
    } else {
        crate::blas::sgemm_bt(x, w_f32.as_ref(), out, m, k, n, 1.0);
    }
}

#[cfg(not(rlx_cpu_blas))]
pub fn gguf_matmul_bt_cached(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    _w_off: usize,
) {
    #[cfg(not(target_family = "wasm"))]
    if gguf_matmul_bt_few_rows(x, w_bytes, out, m, k, n, scheme) {
        return;
    }
    #[cfg(rlx_cpu_blocked_gemm)]
    if gguf_matmul_bt_strips(x, w_bytes, out, m, k, n, scheme) {
        return;
    }
    gguf_matmul_bt(x, w_bytes, out, m, k, n, scheme);
}

/// Whether a packed GGUF product, and attention, over a few activation rows
/// gives each row the bits a run of its own gives: both take the in-place row
/// kernels here. A decoder may then check several tokens in one step and get
/// what one step each gets.
pub fn few_rows_match_one() -> bool {
    #[cfg(all(rlx_cpu_x86, not(rlx_cpu_blas), not(target_family = "wasm")))]
    {
        let route = RouteInputs::current();
        return std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("f16c")
            && std::is_x86_feature_detected!("fma")
            && !crate::config::portable()
            && !route.reproducible
            && !route.legacy
            && !route.int8_gemv
            && route.q4k_fused_min_n == usize::MAX;
    }
    #[allow(unreachable_code)]
    false
}

/// A few activation rows (a small batch, a short run of tokens) without a BLAS:
/// each packed weight row dotted with all of them while it is in cache. W is
/// read once, and every row comes out as it would alone, to the bit.
/// `false`: too many rows, or no in-place kernel for `scheme` here.
#[cfg(all(not(rlx_cpu_blas), not(target_family = "wasm")))]
fn gguf_matmul_bt_few_rows(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) -> bool {
    // From here on unpacking W for the blocked kernels pays for itself.
    const FEW: usize = 16;
    let elems = scheme.gguf_block_size() as usize;
    if !(2..=FEW).contains(&m) || k == 0 || !k.is_multiple_of(elems) {
        return false;
    }
    let ty = match scheme {
        QuantScheme::GgufQ4K => Some(rlx_gguf::GgmlType::Q4K),
        QuantScheme::GgufQ6K => Some(rlx_gguf::GgmlType::Q6K),
        QuantScheme::GgufQ8_0 if k.is_multiple_of(64) => Some(rlx_gguf::GgmlType::Q8_0),
        _ => None,
    };
    let rows = ty.and_then(rlx_gguf::rows_dot_f32);
    let one: rlx_gguf::RowDot = match scheme {
        _ if crate::config::portable() => return false,
        _ if rows.is_some() => |_, _| unreachable!(),
        // Unpacking for each row again is worth it for fewer of them.
        _ if m >= FEW / 2 => return false,
        QuantScheme::GgufQ4K => q4k_dot_row_f32,
        _ => match packed_row_dot(scheme) {
            Some(dot) => dot,
            None => return false,
        },
    };
    let row_bytes = k / elems * scheme.gguf_block_bytes() as usize;
    assert!(x.len() >= m * k && out.len() >= m * n && w_bytes.len() >= n * row_bytes);
    let base = out.as_mut_ptr() as usize;
    crate::pool::par_for(n, crate::pool::grain_for(m * k), &|off, cnt| {
        for j in off..off + cnt {
            let row = &w_bytes[j * row_bytes..][..row_bytes];
            let mut sums = [0f32; FEW];
            match rows {
                Some(dot) => dot(row, &x[..m * k], &mut sums[..m]),
                None => {
                    for (s, x) in sums[..m].iter_mut().zip(x.chunks_exact(k)) {
                        *s = one(row, x);
                    }
                }
            }
            for (r, s) in sums[..m].iter().enumerate() {
                // SAFETY: column `j` of `out` is this task's alone, and in bounds.
                unsafe { *(base as *mut f32).add(r * n + j) = *s };
            }
        }
    });
    true
}

/// Prefill without a BLAS: dequantize a strip of output rows of W, run the
/// blocked GEMM on it, reuse the buffer. No f32 copy of the weight is kept, and
/// each block is dequantized once per call. `false`: not a shape for it.
#[cfg(all(not(rlx_cpu_blas), rlx_cpu_blocked_gemm))]
fn gguf_matmul_bt_strips(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) -> bool {
    // Independent of the thread count, so the result is too.
    const ROWS: usize = 64;
    // Rows of `x` up to which packing W for the blocked GEMM costs more than
    // its faster kernel saves.
    const DOT_ROWS: usize = 64;
    // Rows of `x` a `panel_gemm` task takes, at most: past this they spill from
    // its core's cache, which costs more than unpacking W again.
    #[cfg(target_arch = "x86_64")]
    const PANEL_ROWS: usize = 256;
    let (elems, bytes) = (
        scheme.gguf_block_size() as usize,
        scheme.gguf_block_bytes() as usize,
    );
    let row_bytes = k / elems.max(1) * bytes;
    if crate::config::portable()
        || elems == 0
        || elems > QK_K
        || !k.is_multiple_of(elems)
        || w_bytes.len() < n * row_bytes
        || !crate::blas::gemm_is_blocked(m, k, n.min(ROWS))
    {
        return false;
    }
    assert!(x.len() >= m * k && out.len() >= m * n);
    let c = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    if elems.is_multiple_of(16)
        && crate::panel_gemm::DEPTH.is_multiple_of(elems)
        && crate::panel_gemm::available()
    {
        use crate::panel_gemm::{PANEL, panel_gemm};
        let per = m.div_ceil(m.div_ceil(PANEL_ROWS)).next_multiple_of(8);
        let panels = n.div_ceil(PANEL);
        crate::pool::par_claim(m.div_ceil(per) * panels, &|t| {
            let (m0, n0) = (t / panels * per, t % panels * PANEL);
            let fill = |j: usize, p: usize, row: &mut [f32]| {
                let packed = &w_bytes[(n0 + j) * row_bytes + p / elems * bytes..];
                let mut block = [0f32; QK_K];
                for (row, packed) in row.chunks_exact_mut(elems).zip(packed.chunks_exact(bytes)) {
                    dequant_block(scheme, packed, &mut block);
                    row.copy_from_slice(&block[..elems]);
                }
            };
            // SAFETY: AVX-512 is there; columns n0.. of `out` are this task's
            // alone, and the extents were checked above.
            unsafe {
                let c = (c as *mut f32).add(m0 * n + n0);
                panel_gemm(
                    &x[m0 * k..],
                    per.min(m - m0),
                    PANEL.min(n - n0),
                    k,
                    c,
                    n,
                    fill,
                );
            }
        });
        return true;
    }
    crate::pool::par_claim(n.div_ceil(ROWS), &|t| {
        let n0 = t * ROWS;
        let rows = ROWS.min(n - n0);
        let mut w = vec![0f32; rows * k];
        let mut block = [0f32; QK_K];
        let packed = w_bytes[n0 * row_bytes..].chunks_exact(bytes);
        for (w, packed) in w.chunks_exact_mut(elems).zip(packed) {
            dequant_block(scheme, packed, &mut block);
            w.copy_from_slice(&block[..elems]);
        }
        // SAFETY: columns n0..n0 + rows of `out` are this task's alone, and
        // the extents were checked above.
        unsafe {
            if m <= DOT_ROWS && crate::dot_gemm::dot_gemm(x, &w, m, k, (c as *mut f32).add(n0), n) {
                return;
            }
            crate::blas::fb_cblas_sgemm(
                101,
                111,
                112,
                m as i32,
                rows as i32,
                k as i32,
                1.0,
                x.as_ptr(),
                k as i32,
                w.as_ptr(),
                k as i32,
                0.0,
                (c as *mut f32).add(n0),
                n as i32,
            );
        }
    });
    true
}

/// Default GGUF matmul entry: cached BLAS when available, else legacy fused blocks.
pub fn gguf_matmul_bt_dispatch(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    gguf_matmul_bt_dispatch_at(x, w_bytes, out, m, k, n, scheme, 0);
}

/// Like [`gguf_matmul_bt_dispatch`] but keys the dequant cache by arena `w_off`.
pub fn gguf_matmul_bt_dispatch_at(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    w_off: usize,
) {
    let plan = crate::gguf_route::plan(m, k, n, scheme, &RouteInputs::current());
    match plan.path {
        Path::CachedBlas => gguf_matmul_bt_cached(x, w_bytes, out, m, k, n, scheme, w_off),
        Path::Packed => gguf_matmul_bt_ex(
            x,
            w_bytes,
            out,
            m,
            k,
            n,
            scheme,
            /*allow_parallel=*/ true,
            plan.activations,
        ),
    }
}

/// Fused GGUF dequant + grouped matmul for MoE expert stacks.
///
/// `w_bytes` holds `num_experts` contiguous packed slabs; expert `e` occupies
/// `[e * slab_bytes .. (e+1) * slab_bytes)` with the same GGML layout as a
/// standalone 2-D K-quant matrix of shape `[n, k]`.
pub fn gguf_grouped_matmul_bt(
    x: &[f32],
    w_bytes: &[u8],
    expert_idx: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme: QuantScheme,
) {
    // With a BLAS each expert goes through the f32 cache on its own, so none
    // looks too large; the stack may be. One that the cache cannot hold would
    // be dequantized again every step. Reproducible runs keep one path
    // whatever the budget is.
    let cache = !cfg!(rlx_cpu_blas)
        || rlx_ir::reproducible::reproducible()
        || crate::dequant_cache::can_hold(num_experts * k * n * size_of::<f32>());
    gguf_grouped_matmul_bt_ex(
        x,
        w_bytes,
        expert_idx,
        out,
        m,
        k,
        n,
        num_experts,
        scheme,
        cache,
    );
}

/// Like [`gguf_grouped_matmul_bt`] but never materializes expert slabs into the
/// process-wide F32 dequant cache (required for large MoE packs).
///
/// Unique expert groups run in parallel; each group uses the serial fused
/// kernel so Rayon is not nested. Tokens that share an expert are batched
/// (`m = count`) inside that group.
pub fn gguf_grouped_matmul_bt_fused(
    x: &[f32],
    w_bytes: &[u8],
    expert_idx: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme: QuantScheme,
) {
    gguf_grouped_matmul_bt_ex(
        x,
        w_bytes,
        expert_idx,
        out,
        m,
        k,
        n,
        num_experts,
        scheme,
        /*cache=*/ false,
    );
}

fn gguf_grouped_matmul_bt_ex(
    x: &[f32],
    w_bytes: &[u8],
    expert_idx: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    num_experts: usize,
    scheme: QuantScheme,
    cache: bool,
) {
    assert_eq!(x.len(), m * k);
    assert_eq!(expert_idx.len(), m);
    assert_eq!(out.len(), m * n);

    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k * n) / block_elems * block_bytes;
    assert_eq!(w_bytes.len(), num_experts * slab_bytes);

    let (packed_in, original_pos, offsets) =
        grouped_moe_sort_plan(x, expert_idx, m, k, num_experts);

    let jobs: Vec<(usize, usize, usize)> = (0..num_experts)
        .filter_map(|e| {
            let count = offsets[e + 1] - offsets[e];
            (count > 0).then_some((e, offsets[e], count))
        })
        .collect();

    let mut packed_out = vec![0f32; m * n];

    if cache {
        for &(e, start, count) in &jobs {
            let in_slice = &packed_in[start * k..(start + count) * k];
            let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
            let out_slice = &mut packed_out[start * n..(start + count) * n];
            gguf_matmul_bt_dispatch(in_slice, w_slice, out_slice, count, k, n, scheme);
        }
    } else if jobs.len() > 1 {
        // Parallelize over unique experts; serial fused GEMM per group so Rayon
        // is not nested. Batches tokens that share an expert (`count > 1`).
        #[cfg(not(target_family = "wasm"))]
        {
            use rayon::prelude::*;
            let chunks: Vec<(usize, Vec<f32>)> = jobs
                .par_iter()
                .map(|&(e, start, count)| {
                    let in_slice = &packed_in[start * k..(start + count) * k];
                    let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
                    let mut local = vec![0f32; count * n];
                    gguf_matmul_bt_serial(in_slice, w_slice, &mut local, count, k, n, scheme);
                    (start, local)
                })
                .collect();
            for (start, local) in chunks {
                let count = local.len() / n;
                packed_out[start * n..(start + count) * n].copy_from_slice(&local);
            }
        }
        #[cfg(target_family = "wasm")]
        {
            for &(e, start, count) in &jobs {
                let in_slice = &packed_in[start * k..(start + count) * k];
                let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
                let out_slice = &mut packed_out[start * n..(start + count) * n];
                gguf_matmul_bt_serial(in_slice, w_slice, out_slice, count, k, n, scheme);
            }
        }
    } else {
        // Single expert group: full-width parallel fused GEMM.
        for &(e, start, count) in &jobs {
            let in_slice = &packed_in[start * k..(start + count) * k];
            let w_slice = &w_bytes[e * slab_bytes..(e + 1) * slab_bytes];
            let out_slice = &mut packed_out[start * n..(start + count) * n];
            gguf_matmul_bt(in_slice, w_slice, out_slice, count, k, n, scheme);
        }
    }

    grouped_moe_unpermute_out(&packed_out, &original_pos, out, m, n);
}

/// Dequant an MoE expert stack `[E, K, N]` into GroupedMatMul layout (row-major
/// `[k, n]` slabs per expert). Used by `Op::DequantMoEWeights` and autodiff.
pub fn dequant_moe_weights_to_grouped_f32(
    packed: &[u8],
    out: &mut [f32],
    num_experts: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k * n) / block_elems * block_bytes;
    assert_eq!(packed.len(), num_experts * slab_bytes);
    assert_eq!(out.len(), num_experts * k * n);
    for e in 0..num_experts {
        let slab = &packed[e * slab_bytes..(e + 1) * slab_bytes];
        let deq = match scheme {
            QuantScheme::GgufQ4K => rlx_gguf::dequant_q4_k(slab, k * n),
            QuantScheme::GgufQ5K => rlx_gguf::dequant_q5_k(slab, k * n),
            QuantScheme::GgufQ6K => rlx_gguf::dequant_q6_k(slab, k * n),
            QuantScheme::GgufQ8K => rlx_gguf::dequant_q8_k(slab, k * n),
            QuantScheme::GgufQ2K => rlx_gguf::dequant_q2_k(slab, k * n),
            QuantScheme::GgufQ3K => rlx_gguf::dequant_q3_k(slab, k * n),
            QuantScheme::GgufQ4_0 => rlx_gguf::dequant_q4_0(slab, k * n),
            QuantScheme::GgufQ4_1 => rlx_gguf::dequant_q4_1(slab, k * n),
            QuantScheme::GgufQ5_0 => rlx_gguf::dequant_q5_0(slab, k * n),
            QuantScheme::GgufQ5_1 => rlx_gguf::dequant_q5_1(slab, k * n),
            QuantScheme::GgufQ8_0 => rlx_gguf::dequant_q8_0(slab, k * n),
            QuantScheme::GgufIQ4NL => rlx_gguf::iq_dequant::dequant_iq4_nl(slab, k * n),
            QuantScheme::GgufIQ4XS => rlx_gguf::iq_dequant::dequant_iq4_xs(slab, k * n),
            QuantScheme::GgufIQ2XXS => rlx_gguf::iq_dequant::dequant_iq2_xxs(slab, k * n),
            QuantScheme::GgufIQ2XS => rlx_gguf::iq_dequant::dequant_iq2_xs(slab, k * n),
            QuantScheme::GgufIQ2S => rlx_gguf::iq_dequant::dequant_iq2_s(slab, k * n),
            QuantScheme::GgufIQ3XXS => rlx_gguf::iq_dequant::dequant_iq3_xxs(slab, k * n),
            QuantScheme::GgufIQ3S => rlx_gguf::iq_dequant::dequant_iq3_s(slab, k * n),
            QuantScheme::GgufIQ1S => rlx_gguf::iq_dequant::dequant_iq1_s(slab, k * n),
            QuantScheme::GgufIQ1M => rlx_gguf::iq_dequant::dequant_iq1_m(slab, k * n),
            QuantScheme::GgufTQ1_0 => rlx_gguf::tq_dequant::dequant_tq1_0(slab, k * n),
            QuantScheme::GgufTQ2_0 => rlx_gguf::tq_dequant::dequant_tq2_0(slab, k * n),
            QuantScheme::GgufMXFP4 => rlx_gguf::mx_dequant::dequant_mxfp4(slab, k * n),
            QuantScheme::GgufNVFP4 => rlx_gguf::mx_dequant::dequant_nvfp4(slab, k * n),
            QuantScheme::GgufQ1_0 => rlx_gguf::q1_dequant::dequant_q1_0(slab, k * n),
            QuantScheme::GgufQ2_0 => rlx_gguf::q2_dequant::dequant_q2_0(slab, k * n),
            QuantScheme::GgufQ2_0G64 => rlx_gguf::q2_dequant::dequant_q2_0_g64(slab, k * n),
            QuantScheme::GgufG8_0 => rlx_gguf::g8_dequant::dequant_g8_0(slab, k * n),
            QuantScheme::GgufPtq1_0 => rlx_gguf::ptq1_dequant::dequant_ptq1_0(slab, k * n),
            QuantScheme::Fp8E4m3B128 | QuantScheme::Fp8E5m2B128 => Ok(
                rlx_ir::lowp_codec::fp8_b128::dequant_scheme(scheme, slab, k * n)
                    .expect("dequant_moe_weights: slab dequant failed"),
            ),
            other => panic!("dequant_moe_weights: unsupported scheme {other:?}"),
        }
        .expect("dequant_moe_weights: slab dequant failed");
        let base = e * k * n;
        for i in 0..k {
            for j in 0..n {
                out[base + i * n + j] = deq[j * k + i];
            }
        }
    }
}

/// Counting-sort tokens by expert (shared by host and GPU prep paths).
pub fn grouped_moe_sort_plan(
    x: &[f32],
    expert_idx: &[f32],
    m: usize,
    k: usize,
    num_experts: usize,
) -> (Vec<f32>, Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; num_experts];
    for i in 0..m {
        let e = expert_idx[i] as usize;
        debug_assert!(e < num_experts);
        counts[e] += 1;
    }
    let mut offsets = vec![0usize; num_experts + 1];
    for e in 0..num_experts {
        offsets[e + 1] = offsets[e] + counts[e];
    }
    let mut packed_in = vec![0f32; m * k];
    let mut original_pos = vec![0usize; m];
    let mut write_idx = vec![0usize; num_experts];
    for i in 0..m {
        let e = expert_idx[i] as usize;
        let dst_row = offsets[e] + write_idx[e];
        packed_in[dst_row * k..(dst_row + 1) * k].copy_from_slice(&x[i * k..(i + 1) * k]);
        original_pos[dst_row] = i;
        write_idx[e] += 1;
    }
    (packed_in, original_pos, offsets)
}

pub fn grouped_moe_unpermute_out(
    packed_out: &[f32],
    original_pos: &[usize],
    out: &mut [f32],
    m: usize,
    n: usize,
) {
    for packed_idx in 0..m {
        let i = original_pos[packed_idx];
        out[i * n..(i + 1) * n].copy_from_slice(&packed_out[packed_idx * n..(packed_idx + 1) * n]);
    }
}

/// Parallel fused matmul — delegates to [`gguf_matmul_bt_dispatch`].
pub fn gguf_matmul_bt_parallel(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
) {
    gguf_matmul_bt_dispatch(x, w_bytes, out, m, k, n, scheme);
}

/// Decode GEMV (`m == 1`): single-threaded block fold.
fn gguf_matmul_bt_m1_sequential(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    scheme: QuantScheme,
    num_blocks: usize,
    block_bytes: usize,
    block_elems: usize,
    k: usize,
    acts: Activations,
) {
    if scheme == QuantScheme::GgufQ4K && k.is_multiple_of(QK_K) && block_elems == QK_K {
        if acts.is_int8() {
            q4k_gemv_rowmajor(x_row, w_bytes, out, k);
        } else if !crate::q4k_simd::gemv(&x_row[..k], w_bytes, out, false) {
            q4k_gemv_rowmajor_f32(x_row, w_bytes, out, k);
        }
        return;
    }
    if k.is_multiple_of(block_elems)
        && num_blocks == k / block_elems * out.len()
        && let Some(dot) = packed_row_dot(scheme)
    {
        let rows = w_bytes.chunks_exact(k / block_elems * block_bytes);
        for (slot, row) in out.iter_mut().zip(rows) {
            *slot = dot(row, &x_row[..k]);
        }
        return;
    }
    // Nothing else runs here on wasm; elsewhere one thread is the rare case and
    // keeps its sums.
    #[cfg(target_family = "wasm")]
    if k.is_multiple_of(block_elems)
        && num_blocks == k / block_elems * out.len()
        && !crate::config::portable()
    {
        let n = out.len();
        gguf_matmul_bt_rows_dot(
            x_row,
            w_bytes,
            out,
            1,
            k,
            n,
            scheme,
            block_bytes,
            block_elems,
        );
        return;
    }
    let mut block_f32 = [0f32; QK_K];
    for bi in 0..num_blocks {
        let off = bi * block_bytes;
        dequant_block(scheme, &w_bytes[off..off + block_bytes], &mut block_f32);
        let idx0 = bi * block_elems;
        for t in 0..block_elems {
            let idx = idx0 + t;
            let j = idx / k;
            let p = idx % k;
            out[j] += x_row[p] * block_f32[t];
        }
    }
}

// ---------------------------------------------------------------------------
// Per-precision GEMV / GEMM kernels, generated.
//
// The dynamic form calls `dequant_block(scheme, ..)` once per 256-element block,
// which is a runtime `match` on the scheme in the innermost loop: the compiler
// cannot inline the actual dequant, so it cannot fuse or vectorize across the
// dequant→dot boundary. Generating one monomorphic kernel per precision makes
// the dequant a direct call, and lets the dot use four independent accumulators
// (a single `acc` serializes on FP latency, ~4 cycles per element).
//
// Adding a precision is one line in `gguf_qk_kernels!`. Every scheme here uses
// the 256-element super-block layout and the `(&[u8], &mut [f32; QK_K])` block
// signature, so the macro body is genuinely shared rather than copy-pasted.
// ---------------------------------------------------------------------------

/// 256-element dot with 4 independent accumulators.
///
/// Both callers are the rayon-parallel `gguf_qk_kernels!` GEMV/GEMM, which are
/// themselves `cfg(not(wasm32))` — so on wasm this is dead code. Gate it the
/// same way rather than let it warn there.
#[cfg(not(target_family = "wasm"))]
#[inline(always)]
fn dot256(xs: &[f32], blk: &[f32; QK_K]) -> f32 {
    if let Some(s) = xs
        .first_chunk()
        .and_then(|xs| crate::q4k_simd::dot_block(xs, blk))
    {
        return s;
    }
    let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
    let mut t = 0;
    while t < QK_K {
        a0 += xs[t] * blk[t];
        a1 += xs[t + 1] * blk[t + 1];
        a2 += xs[t + 2] * blk[t + 2];
        a3 += xs[t + 3] * blk[t + 3];
        t += 4;
    }
    (a0 + a1) + (a2 + a3)
}

macro_rules! gguf_qk_kernels {
    ($( $scheme:path => ($gemv:ident, $gemm:ident, $dq:path) ),+ $(,)?) => {
        $(
            /// Row-parallel GEMV (`m == 1`) specialized to one precision.
            #[cfg(not(target_family = "wasm"))]
            fn $gemv(x_row: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize, block_bytes: usize) {
                let blocks_per_row = k / QK_K;
                let row_bytes = blocks_per_row * block_bytes;
                par_rows(out, k, |j, slot| {
                    let start = j * row_bytes;
                    let Some(row) = w_bytes.get(start..start + row_bytes) else {
                        *slot = 0.0;
                        return;
                    };
                    let mut blk = [0f32; QK_K];
                    let mut acc = 0f32;
                    for b in 0..blocks_per_row {
                        $dq(&row[b * block_bytes..(b + 1) * block_bytes], &mut blk);
                        let xs = &x_row[b * QK_K..(b + 1) * QK_K];
                        acc += block_dot(xs, &blk, || dot256(xs, &blk));
                    }
                    *slot = acc;
                });
            }

            /// Row-parallel GEMM (`m > 1`) specialized to one precision. Each block
            /// is dequantized ONCE and reused across all `m` rows.
            #[cfg(not(target_family = "wasm"))]
            #[allow(clippy::too_many_arguments)]
            fn $gemm(
                x: &[f32], w_bytes: &[u8], out: &mut [f32],
                m: usize, k: usize, n: usize, block_bytes: usize,
            ) {
                use rayon::prelude::*;
                let blocks_per_row = k / QK_K;
                let row_bytes = blocks_per_row * block_bytes;
                let cols: Vec<Vec<f32>> = (0..n).into_par_iter().map(|j| {
                    let mut acc = vec![0f32; m];
                    let start = j * row_bytes;
                    let Some(row) = w_bytes.get(start..start + row_bytes) else { return acc };
                    let mut blk = [0f32; QK_K];
                    for b in 0..blocks_per_row {
                        $dq(&row[b * block_bytes..(b + 1) * block_bytes], &mut blk);
                        let off = b * QK_K;
                        for (mi, a) in acc.iter_mut().enumerate() {
                            let xs = &x[mi * k + off..mi * k + off + QK_K];
                            *a += block_dot(xs, &blk, || dot256(xs, &blk));
                        }
                    }
                    acc
                }).collect();
                for (j, acc) in cols.iter().enumerate() {
                    for (mi, a) in acc.iter().enumerate() {
                        out[mi * n + j] = *a;
                    }
                }
            }
        )+

        /// Route to a specialized GEMV when one exists. `false` ⇒ caller falls back.
        #[cfg(not(target_family = "wasm"))]
        fn gguf_gemv_specialized(
            scheme: QuantScheme, x_row: &[f32], w_bytes: &[u8], out: &mut [f32],
            k: usize, block_bytes: usize,
        ) -> bool {
            match scheme {
                $( $scheme => { $gemv(x_row, w_bytes, out, k, block_bytes); true } )+
                _ => false,
            }
        }

        /// Route to a specialized GEMM when one exists. `false` ⇒ caller falls back.
        #[cfg(not(target_family = "wasm"))]
        #[allow(clippy::too_many_arguments)]
        fn gguf_gemm_specialized(
            scheme: QuantScheme, x: &[f32], w_bytes: &[u8], out: &mut [f32],
            m: usize, k: usize, n: usize, block_bytes: usize,
        ) -> bool {
            match scheme {
                $( $scheme => { $gemm(x, w_bytes, out, m, k, n, block_bytes); true } )+
                _ => false,
            }
        }
    };
}

// NOTE: `GgufQ8K` is deliberately absent — it is the ACTIVATION quantization
// format, never a weight dtype in these checkpoints, so a weight-GEMV
// specialization for it would add reassociation risk for no gain.
gguf_qk_kernels! {
    QuantScheme::GgufQ2K => (gemv_q2k, gemm_q2k, rlx_gguf::dequant_q2_k_block),
    QuantScheme::GgufQ3K => (gemv_q3k, gemm_q3k, rlx_gguf::dequant_q3_k_block),
    QuantScheme::GgufQ4K => (gemv_q4k, gemm_q4k, rlx_gguf::dequant_q4_k_block),
    QuantScheme::GgufQ5K => (gemv_q5k, gemm_q5k, rlx_gguf::dequant_q5_k_block),
    QuantScheme::GgufQ6K => (gemv_q6k, gemm_q6k, rlx_gguf::dequant_q6_k_block),
    QuantScheme::GgufIQ4XS => (gemv_iq4_xs, gemm_iq4_xs, rlx_gguf::iq_dequant::dequant_iq4_xs_block),
    QuantScheme::GgufIQ2XXS => (gemv_iq2_xxs, gemm_iq2_xxs, rlx_gguf::iq_dequant::dequant_iq2_xxs_block),
    QuantScheme::GgufIQ2XS => (gemv_iq2_xs, gemm_iq2_xs, rlx_gguf::iq_dequant::dequant_iq2_xs_block),
    QuantScheme::GgufIQ2S => (gemv_iq2_s, gemm_iq2_s, rlx_gguf::iq_dequant::dequant_iq2_s_block),
    QuantScheme::GgufIQ3XXS => (gemv_iq3_xxs, gemm_iq3_xxs, rlx_gguf::iq_dequant::dequant_iq3_xxs_block),
    QuantScheme::GgufIQ3S => (gemv_iq3_s, gemm_iq3_s, rlx_gguf::iq_dequant::dequant_iq3_s_block),
    QuantScheme::GgufIQ1S => (gemv_iq1_s, gemm_iq1_s, rlx_gguf::iq_dequant::dequant_iq1_s_block),
    QuantScheme::GgufIQ1M => (gemv_iq1_m, gemm_iq1_m, rlx_gguf::iq_dequant::dequant_iq1_m_block),
}

/// Generic decode GEMV (`m == 1`) for ANY GGUF scheme with a row-aligned `k`.
///
/// The old generic path was doubly pathological: it walked `k*n` elements
/// SERIALLY and recovered the output row / input position with `idx / k` and
/// `idx % k` — two integer divisions PER ELEMENT. Only `Q4_K` (and `Q2_0`) had a
/// fast row-dot, so every other scheme took it, including `Q5_K`, which is what
/// unsloth ships the Muse-Glimmer LM head as: `[6656, 202048]` = 1.345B params
/// on a serial scalar loop.
///
/// When `k` is a whole number of blocks, block `b` of row `j` covers input
/// positions `[b*block_elems, (b+1)*block_elems)` — the row index is structural,
/// so no division is needed at all. Rows are independent, so this parallelizes
/// over `n` exactly like the Q4_K path, and the inner loop is a contiguous
/// f32 dot the autovectorizer can handle.
#[cfg(not(target_family = "wasm"))]
fn gguf_matmul_bt_m1_rows_generic(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    k: usize,
    scheme: QuantScheme,
    block_bytes: usize,
    block_elems: usize,
) {
    if let Some(dot) = packed_row_dot(scheme) {
        let row_bytes = k / block_elems * block_bytes;
        par_rows(out, k, |j, slot| {
            let row = w_bytes.get(j * row_bytes..(j + 1) * row_bytes);
            *slot = row.map_or(0.0, |row| dot(row, &x_row[..k]));
        });
        return;
    }
    if block_elems == QK_K && gguf_gemv_specialized(scheme, x_row, w_bytes, out, k, block_bytes) {
        return;
    }
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row * block_bytes;
    par_rows(out, k, |j, slot| {
        let start = j * row_bytes;
        let Some(row) = w_bytes.get(start..start + row_bytes) else {
            *slot = 0.0;
            return;
        };
        let mut blk = [0f32; QK_K];
        let mut acc = 0f32;
        for b in 0..blocks_per_row {
            dequant_block(
                scheme,
                &row[b * block_bytes..(b + 1) * block_bytes],
                &mut blk,
            );
            let xs = &x_row[b * block_elems..(b + 1) * block_elems];
            if block_elems.is_multiple_of(32) {
                let w = &blk[..block_elems];
                acc += block_dot(xs, w, || xs.iter().zip(w).map(|(x, w)| x * w).sum());
            } else {
                for t in 0..block_elems {
                    acc += xs[t] * blk[t];
                }
            }
        }
        *slot = acc;
    });
}

/// Generic GEMM (`m > 1`) for any GGUF scheme with a row-aligned `k`.
///
/// The stock `m > 1` fallback walks `k*n` elements serially and recovers indices
/// with `idx / k` + `idx % k` — two integer divisions per element — which is why
/// fully-fused prefill measured 111 s against 61 s for dequant+BLAS. This does
/// the same arithmetic without either problem: parallel over output columns,
/// each block dequantized ONCE and reused across all `m` rows (so total dequant
/// work matches the cached path), and contiguous inner dots.
///
/// The point is to beat cached BLAS *when the dequant cache is thrashing*, where
/// "cached" degenerates into re-dequantizing the whole model per call plus
/// allocator churn. With a healthy cache, BLAS still wins and callers keep it.
#[cfg(not(target_family = "wasm"))]
fn gguf_matmul_bt_rows_generic_gemm(
    x: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    scheme: QuantScheme,
    block_bytes: usize,
    block_elems: usize,
) {
    use rayon::prelude::*;
    if block_elems == QK_K && gguf_gemm_specialized(scheme, x, w_bytes, out, m, k, n, block_bytes) {
        return;
    }
    let blocks_per_row = k / block_elems;
    let row_bytes = blocks_per_row * block_bytes;
    // One task per output column; each writes `out[mi * n + j]` for every mi, so
    // scatter into a per-column buffer then transpose in.
    let cols: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|j| {
            let mut acc = vec![0f32; m];
            let start = j * row_bytes;
            let Some(row) = w_bytes.get(start..start + row_bytes) else {
                return acc;
            };
            let mut blk = [0f32; QK_K];
            for b in 0..blocks_per_row {
                dequant_block(
                    scheme,
                    &row[b * block_bytes..(b + 1) * block_bytes],
                    &mut blk,
                );
                let off = b * block_elems;
                for (mi, a) in acc.iter_mut().enumerate() {
                    let xs = &x[mi * k + off..mi * k + off + block_elems];
                    let mut s = 0f32;
                    for t in 0..block_elems {
                        s += xs[t] * blk[t];
                    }
                    *a += s;
                }
            }
            acc
        })
        .collect();
    for (j, acc) in cols.iter().enumerate() {
        for (mi, a) in acc.iter().enumerate() {
            out[mi * n + j] = *a;
        }
    }
}

/// Decode GEMV (`m == 1`): fold/reduce over GGUF super-blocks across Rayon workers.
fn gguf_matmul_bt_m1_parallel(
    x_row: &[f32],
    w_bytes: &[u8],
    out: &mut [f32],
    k: usize,
    n: usize,
    scheme: QuantScheme,
    num_blocks: usize,
    block_bytes: usize,
    block_elems: usize,
    acts: Activations,
) {
    // `int8-gemv` (x86): the plan grants it per scheme.
    #[cfg(all(feature = "int8-gemv", target_arch = "x86_64"))]
    if out.len() == n && acts.is_int8() && crate::int8_gemv::gemv(scheme, x_row, w_bytes, out, k) {
        return;
    }
    if scheme == QuantScheme::GgufQ4K && k.is_multiple_of(QK_K) && block_elems == QK_K {
        // Independent output rows — no n-wide partial reduction.
        #[cfg(not(target_family = "wasm"))]
        {
            let blocks_per_row = k / QK_K;
            let row_bytes = blocks_per_row * rlx_gguf::Q4K_BLOCK_BYTES;
            debug_assert_eq!(n * row_bytes, w_bytes.len().min(n * row_bytes));
            // Exact arm: dequantize each super-block to f32 on the fly and dot
            // against the *unquantized* activation. Fills the gap between the
            // two pre-existing options — cached-f32-BLAS is exact but
            // materializes the whole matrix as f32 (8.6x the checkpoint on
            // LFM2.5-2.6B), while the Q8_K path reads packed bytes in place but
            // perturbs the activation. This one reads packed bytes in place and
            // keeps the activation in f32, trading ALU for both.
            //
            // It matters most where the f32 cache does *not* fit:
            // `gguf_route::plan` sends `m == 1` here as soon as
            // `cache_thrashing()` trips. This arm used to be opt-in, so memory
            // pressure silently switched decode to Q8_K activations — on
            // Qwen4-35B-A3B (CPU, 64 GB) the logits drifted from 1e-6 to 3e-2
            // of the transformers reference within a few dozen tokens, starting
            // at a step that depended on how many layers were loaded. It is
            // the default now; Q8_K activations need the explicit crossover.
            //
            // Measured on LFM2 (arms alternated in one process, min-of-4),
            // against the two exact options that already existed:
            //
            // | exact path | 350M | 2.6B |
            // |---|---|---|
            // | cached-f32-BLAS      | 36.0 tok/s | 9.0 tok/s |
            // | `RLX_DEQUANT_CACHE=0`|  12.0      | 1.8       |
            // | this kernel          |  23.8      | 5.1       |
            //
            // So it does not beat the f32 cache when the cache fits — it is
            // 2.8x the throughput of the only other exact option when it does
            // not. `decode_parity_live` passes on 350M and 2.6B with this arm
            // enabled, and fails with the Q8_K arm.
            //
            // NOT established: its effect on RSS. Routing is adaptive
            // (`cache_thrashing()` is accumulated runtime state), so per-arm
            // peak-RSS measurements are path-dependent and did not hold still
            // across flag combinations — including one standing oddity that
            // reproduces without this kernel, where lowering
            // `RLX_Q4K_FUSED_MIN_N` from 2048 to 1 *raised* 2.6B RSS from
            // 5.17 GB to 14.46 GB when it should have lowered it.
            if !acts.is_int8() {
                if crate::q4k_simd::gemv(&x_row[..k], w_bytes, out, true) {
                    return;
                }
                par_rows(out, k, |j, slot| {
                    *slot =
                        q4k_dot_row_f32(&w_bytes[j * row_bytes..(j + 1) * row_bytes], &x_row[..k]);
                });
                return;
            }
            let mut x_q8 = vec![0u8; blocks_per_row * rlx_gguf::Q8K_BLOCK_BYTES];
            rlx_gguf::quantize_q8_k_row(&x_row[..k], &mut x_q8);
            par_rows(out, k, |j, slot| {
                let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
                *slot = q4k_dot_row_q8(row, &x_q8, blocks_per_row);
            });
            return;
        }
        #[cfg(target_family = "wasm")]
        {
            if acts.is_int8() {
                q4k_gemv_rowmajor(x_row, w_bytes, out, k);
            } else {
                q4k_gemv_rowmajor_f32(x_row, w_bytes, out, k);
            }
            return;
        }
    }
    // Every other scheme (Q5_K / Q6_K / Q2_K / Q3_K / Q8_0 / IQ*): row-parallel,
    // division-free generic GEMV whenever `k` is a whole number of blocks.
    #[cfg(not(target_family = "wasm"))]
    if k.is_multiple_of(block_elems) && block_elems <= QK_K && out.len() == n {
        gguf_matmul_bt_m1_rows_generic(x_row, w_bytes, out, k, scheme, block_bytes, block_elems);
        return;
    }
    // wasm: single-threaded serial accumulate (no Rayon thread pool).
    #[cfg(target_family = "wasm")]
    {
        let _ = n;
        for v in out.iter_mut() {
            *v = 0.0;
        }
        let mut block_f32 = [0f32; QK_K];
        for bi in 0..num_blocks {
            let off = bi * block_bytes;
            dequant_block(scheme, &w_bytes[off..off + block_bytes], &mut block_f32);
            let idx0 = bi * block_elems;
            for t in 0..block_elems {
                let idx = idx0 + t;
                let j = idx / k;
                let p = idx % k;
                out[j] += x_row[p] * block_f32[t];
            }
        }
    }
    #[cfg(not(target_family = "wasm"))]
    {
        use rayon::prelude::*;

        let partial = (0..num_blocks)
            .into_par_iter()
            .fold(
                || vec![0f32; n],
                |mut local, bi| {
                    let off = bi * block_bytes;
                    let mut block_f32 = [0f32; QK_K];
                    dequant_block(scheme, &w_bytes[off..off + block_bytes], &mut block_f32);
                    let idx0 = bi * block_elems;
                    for t in 0..block_elems {
                        let idx = idx0 + t;
                        let j = idx / k;
                        let p = idx % k;
                        local[j] += x_row[p] * block_f32[t];
                    }
                    local
                },
            )
            .reduce(
                || vec![0f32; n],
                |mut acc, chunk| {
                    for (a, b) in acc.iter_mut().zip(chunk) {
                        *a += b;
                    }
                    acc
                },
            );
        out.copy_from_slice(&partial);
    }
}

/// `C[n] = x[k] @ W[n,k]^T` for Q4_K with `k` a multiple of [`QK_K`].
///
/// Activations are quantized once to Q8_K; each output row then uses the
/// int8 Q4_K×Q8_K vec-dot (llama.cpp-style). This is the hot path for MoE
/// expert GEMVs.
fn q4k_gemv_rowmajor(x: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize) {
    let n = out.len();
    let blocks_per_row = k / QK_K;
    let row_bytes = blocks_per_row * rlx_gguf::Q4K_BLOCK_BYTES;
    debug_assert!(x.len() >= k);
    debug_assert!(w_bytes.len() >= n * row_bytes);

    let mut x_q8 = vec![0u8; blocks_per_row * rlx_gguf::Q8K_BLOCK_BYTES];
    rlx_gguf::quantize_q8_k_row(&x[..k], &mut x_q8);

    for j in 0..n {
        let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
        out[j] = q4k_dot_row_q8(row, &x_q8, blocks_per_row);
    }
}

/// [`q4k_gemv_rowmajor`] with the activation kept in f32: each super-block is
/// dequantized on the fly and dotted against the unquantized `x`.
fn q4k_gemv_rowmajor_f32(x: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize) {
    let row_bytes = k / QK_K * rlx_gguf::Q4K_BLOCK_BYTES;
    debug_assert!(x.len() >= k);
    debug_assert!(w_bytes.len() >= out.len() * row_bytes);
    for (slot, row) in out.iter_mut().zip(w_bytes.chunks_exact(row_bytes)) {
        *slot = q4k_dot_row_f32(row, &x[..k]);
    }
}

/// One Q4_K row against an f32 activation. `portable` keeps the scalar sum,
/// the same on every host.
#[inline]
fn q4k_dot_row_f32(row: &[u8], x: &[f32]) -> f32 {
    if !crate::config::portable() {
        return rlx_gguf::q4_k_row_dot_f32(row, x);
    }
    row.as_chunks::<{ rlx_gguf::Q4K_BLOCK_BYTES }>()
        .0
        .iter()
        .zip(x.as_chunks::<QK_K>().0)
        .map(|(block, x)| rlx_gguf::q4_k_dot_f32(block, x))
        .sum()
}

/// The kernel that dots a packed row of `scheme` in place, where the CPU has
/// one. `portable` keeps the plain sums, the same on every host.
fn packed_row_dot(scheme: QuantScheme) -> Option<rlx_gguf::RowDot> {
    let ty = match scheme {
        QuantScheme::GgufQ5K => rlx_gguf::GgmlType::Q5K,
        QuantScheme::GgufQ6K => rlx_gguf::GgmlType::Q6K,
        QuantScheme::GgufQ8_0 => rlx_gguf::GgmlType::Q8_0,
        QuantScheme::GgufQ4_0 => rlx_gguf::GgmlType::Q4_0,
        _ => return None,
    };
    rlx_gguf::row_dot_f32(ty).filter(|_| !crate::config::portable())
}

/// `f(j, &mut out[j])` for every output row of a `[n, k]` GEMV, over the pool.
#[cfg(not(target_family = "wasm"))]
fn par_rows(out: &mut [f32], k: usize, f: impl Fn(usize, &mut f32) + Sync) {
    let base = out.as_mut_ptr() as usize;
    crate::pool::par_for(out.len(), crate::pool::grain_for(k), &|off, cnt| {
        for j in off..off + cnt {
            // SAFETY: `par_for` hands out disjoint ranges of `0..out.len()`.
            f(j, unsafe { &mut *(base as *mut f32).add(j) });
        }
    });
}

/// `Σ x·w` over one dequantized block: FMA lanes where the CPU has them,
/// `plain` elsewhere and under `portable`.
#[cfg(not(target_family = "wasm"))]
#[inline]
fn block_dot(x: &[f32], w: &[f32], plain: impl Fn() -> f32) -> f32 {
    #[cfg(rlx_cpu_x86)]
    if !crate::config::portable()
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: the features were just detected.
        return unsafe { block_dot_fma(x, w) };
    }
    let _ = (x, w);
    plain()
}

#[cfg(rlx_cpu_x86)]
#[target_feature(enable = "avx2,fma")]
fn block_dot_fma(x: &[f32], w: &[f32]) -> f32 {
    let mut acc = [0f32; 32];
    for (x, w) in x.as_chunks::<32>().0.iter().zip(w.as_chunks::<32>().0) {
        for i in 0..32 {
            acc[i] = x[i].mul_add(w[i], acc[i]);
        }
    }
    let mut half = [0f32; 8];
    for i in 0..8 {
        half[i] = (acc[i] + acc[i + 8]) + (acc[i + 16] + acc[i + 24]);
    }
    half.iter().sum()
}

/// Like [`q4k_gemv_rowmajor`] but `x` is already packed Q8_K (for parallel rows).
#[allow(dead_code)] // kept for callers that pre-quantize activations
fn q4k_gemv_rowmajor_q8(x_q8: &[u8], w_bytes: &[u8], out: &mut [f32], k: usize) {
    let n = out.len();
    let blocks_per_row = k / QK_K;
    let row_bytes = blocks_per_row * rlx_gguf::Q4K_BLOCK_BYTES;
    debug_assert_eq!(x_q8.len(), blocks_per_row * rlx_gguf::Q8K_BLOCK_BYTES);
    for j in 0..n {
        let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
        out[j] = q4k_dot_row_q8(row, x_q8, blocks_per_row);
    }
}

#[inline]
fn q4k_dot_row_q8(row_bytes: &[u8], x_q8: &[u8], blocks_per_row: usize) -> f32 {
    let bb = rlx_gguf::Q4K_BLOCK_BYTES;
    let qb = rlx_gguf::Q8K_BLOCK_BYTES;
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let q4 = &row_bytes[b * bb..(b + 1) * bb];
        let q8 = &x_q8[b * qb..(b + 1) * qb];
        acc += q4k_dot_q8_block(q4, q8);
    }
    acc
}

#[inline]
fn q4k_dot_q8_block(q4: &[u8], q8: &[u8]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        q4k_dot_q8_block_neon(q4, q8)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            // SAFETY: gated on runtime AVX2 detection; slabs are full blocks.
            return unsafe { q4k_dot_q8_block_avx2(q4, q8) };
        }
        rlx_gguf::q4_k_dot_q8_k(q4, q8)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        rlx_gguf::q4_k_dot_q8_k(q4, q8)
    }
}

// ---------------------------------------------------------------------------
// Q4_K x Q8_K block dot, AVX2 (x86-64).
//
// aarch64 had a hand-written NEON dot while x86 fell through to the pure-scalar
// `rlx_gguf::q4_k_dot_q8_k` — a nibble-at-a-time loop over every weight. Since
// Q4_K is ~95% of a K-quant checkpoint's parameters, that scalar loop WAS the
// x86 decode cost. This mirrors the NEON structure exactly (same scale/min
// bookkeeping, same group order), so results are bit-comparable.
//
// The inner shape maps cleanly onto AVX2: Q4 nibbles are unsigned 0..15 and Q8
// activations are signed i8, which is precisely `_mm256_maddubs_epi16`
// (u8 x i8 -> i16 pairwise sums), then `_mm256_madd_epi16` against ones widens
// to i32 without overflow (max |sum| per pair = 15*127*2 << i16::MAX).
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn q4k_scale_min_x86(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Horizontal sum of 8 x i32 in a `__m256i`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    // No `unsafe` block: every intrinsic here is register-only, and those are
    // safe fns once the enabling `#[target_feature]` is on the signature. The
    // block was this crate's only warning.
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let sh = _mm_shuffle_epi32(s, 0b01_00_11_10);
    let s = _mm_add_epi32(s, sh);
    let sh2 = _mm_shuffle_epi32(s, 0b10_11_00_01);
    _mm_cvtsi128_si32(_mm_add_epi32(s, sh2))
}

/// BOTH nibble halves of one 32-byte Q4 group, from a SINGLE load.
///
/// Q4_K stores the low nibbles of group `j` and the high nibbles of group
/// `j+1` in the same bytes, and their two Q8 segments are adjacent, so one load
/// feeds both. Returns the `maddubs` i16 pair sums `(lo, hi)` (max 15·127·2, so
/// the caller's `madd` by a 6-bit scale cannot overflow).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q4k_group32_q8_maddubs_avx2(
    qs: *const u8,
    q8_lo: *const i8,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use rlx_ir::bytes::AlignedCast;
    use std::arch::x86_64::*;
    unsafe {
        let qbytes = _mm256_loadu_si256(qs.unaligned_cast::<__m256i>());
        let mask = _mm256_set1_epi8(0x0F);
        let nib_lo = _mm256_and_si256(qbytes, mask);
        let nib_hi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), mask);
        let y_lo = _mm256_loadu_si256(q8_lo.unaligned_cast::<__m256i>());
        let y_hi = _mm256_loadu_si256(q8_lo.add(32).unaligned_cast::<__m256i>());
        (
            _mm256_maddubs_epi16(nib_lo, y_lo),
            _mm256_maddubs_epi16(nib_hi, y_hi),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4k_dot_q8_block_avx2(q4: &[u8], q8: &[u8]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let d = half::f16::from_le_bytes([q4[0], q4[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([q4[2], q4[3]]).to_f32();
        let scales = &q4[4..16];
        let qs = q4.as_ptr().add(16);
        let yd = f32::from_le_bytes([q8[0], q8[1], q8[2], q8[3]]);
        let q8s = q8.as_ptr().add(4) as *const i8;
        let bsums = q8.as_ptr().add(4 + QK_K);

        let mut sumi_min = 0i32;
        for j in 0..16 {
            let (_, m) = q4k_scale_min_x86(j / 2, scales);
            let bs = i16::from_le_bytes([*bsums.add(j * 2), *bsums.add(j * 2 + 1)]) as i32;
            sumi_min += m as i32 * bs;
        }

        // Scale each group in-register (`madd` against the broadcast 6-bit
        // scale) and reduce once per block. Integer sums are exact, so this is
        // bit-identical to scaling per-group hsums — it just drops 7 of the 8
        // horizontal reductions.
        let mut acc = _mm256_setzero_si256();
        let mut is = 0usize;
        let mut yi = 0usize;
        for j in (0..8).step_by(2) {
            let (sc0, _) = q4k_scale_min_x86(j, scales);
            let (sc1, _) = q4k_scale_min_x86(j + 1, scales);
            let (p0, p1) = q4k_group32_q8_maddubs_avx2(qs.add(is), q8s.add(yi));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p0, _mm256_set1_epi16(sc0 as i16)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p1, _mm256_set1_epi16(sc1 as i16)));
            yi += 64;
            is += 32;
        }
        let sumi = hsum_i32_avx2(acc);
        d * yd * sumi as f32 - dmin * yd * sumi_min as f32
    }
}

#[cfg(target_arch = "x86_64")]
fn avx2_available() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| std::is_x86_feature_detected!("avx2"))
}

/// NEON-friendly Q4_K × Q8_K block dot (aarch64).
///
/// Uses int16/int32 accumulators (no `dotprod` requirement). Falls back to the
/// scalar reference for the scale/min bookkeeping structure.
#[cfg(target_arch = "aarch64")]
#[inline]
fn q4k_dot_q8_block_neon(q4: &[u8], q8: &[u8]) -> f32 {
    // SAFETY: full Q4_K / Q8_K slabs; NEON baseline on our aarch64 targets.
    unsafe {
        let d = half::f16::from_le_bytes([q4[0], q4[1]]).to_f32();
        let dmin = half::f16::from_le_bytes([q4[2], q4[3]]).to_f32();
        let scales = &q4[4..16];
        let qs = q4.as_ptr().add(16);
        let yd = f32::from_le_bytes([q8[0], q8[1], q8[2], q8[3]]);
        let q8s = q8.as_ptr().add(4) as *const i8;
        let bsums = q8.as_ptr().add(4 + QK_K);

        let mut sumi_min = 0i32;
        for j in 0..16 {
            let (_, m) = q4k_scale_min(j / 2, scales);
            let bs = i16::from_le_bytes([*bsums.add(j * 2), *bsums.add(j * 2 + 1)]) as i32;
            sumi_min += m as i32 * bs;
        }

        let mut sumi = 0i32;
        let mut is = 0usize;
        let mut yi = 0usize;
        for j in (0..8).step_by(2) {
            let (sc0, _) = q4k_scale_min(j, scales);
            let (sc1, _) = q4k_scale_min(j + 1, scales);
            sumi += sc0 as i32 * q4k_group32_q8_dot_neon(qs.add(is), q8s.add(yi), false);
            yi += 32;
            sumi += sc1 as i32 * q4k_group32_q8_dot_neon(qs.add(is), q8s.add(yi), true);
            yi += 32;
            is += 32;
        }
        d * yd * sumi as f32 - dmin * yd * sumi_min as f32
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn q4k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Dot 32 Q4 nibbles (lo or hi) with 32 Q8 activations → i32 sum of products.
/// Cached `dotprod` (ARMv8.2-A) availability — Cortex-A76 (Raspberry Pi 5) /
/// Apple Silicon / Graviton2+ / most ARM servers have it; Cortex-A72 (Pi 4)
/// does not. Detected once; the result is a hot-loop branch predictor's dream.
#[cfg(target_arch = "aarch64")]
#[inline]
fn aarch64_has_dotprod() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    // `RLX_Q4K_NO_DOTPROD=1` forces the baseline path (A/B benchmarking, or a
    // hedge against a mis-detected feature on an exotic core).
    *OK.get_or_init(|| {
        rlx_ir::env::var_os("RLX_Q4K_NO_DOTPROD").is_none()
            && std::arch::is_aarch64_feature_detected!("dotprod")
    })
}

/// Q4_K 32-nibble × int8 dot. Dispatches to the `vdotq_s32` path on ARMv8.2-A
/// (one dot instruction per 16 lanes vs a widen-multiply + pairwise-accumulate
/// chain) or the universal baseline. Both compute the identical *integer* dot
/// (no rounding), so the choice is purely a throughput detail.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn q4k_group32_q8_dot_neon(qs: *const u8, q8: *const i8, high_nibble: bool) -> i32 {
    if aarch64_has_dotprod() {
        // SAFETY: guarded by the runtime `dotprod` detection above.
        unsafe { q4k_group32_q8_dot_dotprod(qs, q8, high_nibble) }
    } else {
        // SAFETY: baseline NEON, present on every aarch64 target.
        unsafe { q4k_group32_q8_dot_vmull(qs, q8, high_nibble) }
    }
}

/// Baseline-NEON (ARMv8.0) Q4_K group dot: `vmull_s8` widen-multiply →
/// `vpadalq_s16` pairwise-accumulate.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q4k_group32_q8_dot_vmull(qs: *const u8, q8: *const i8, high_nibble: bool) -> i32 {
    use std::arch::aarch64::*;
    unsafe {
        let mut acc = vdupq_n_s32(0);
        for i in (0..32).step_by(16) {
            let qbytes = vld1q_u8(qs.add(i));
            let nibble = if high_nibble {
                vshrq_n_u8(qbytes, 4)
            } else {
                vandq_u8(qbytes, vdupq_n_u8(0x0F))
            };
            // u8 nibbles 0..15 → i8 (still non-negative)
            let q4 = vreinterpretq_s8_u8(nibble);
            let y = vld1q_s8(q8.add(i));
            // 8×8 → 16 in low/high halves, then widen-add into i32.
            let lo = vmull_s8(vget_low_s8(q4), vget_low_s8(y));
            let hi = vmull_s8(vget_high_s8(q4), vget_high_s8(y));
            acc = vpadalq_s16(acc, lo);
            acc = vpadalq_s16(acc, hi);
        }
        vaddvq_s32(acc)
    }
}

/// `dotprod`-accelerated Q4_K group dot: one `SDOT` accumulates 16 int8
/// products per 128-bit register, collapsing the widen-multiply chain above.
/// The `vdotq_s32` intrinsic is still unstable (`stdarch_neon_dotprod`) on the
/// pinned stable toolchain, so we emit `SDOT` directly — gated by the
/// `dotprod` target feature (verified at runtime by [`aarch64_has_dotprod`]).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn q4k_group32_q8_dot_dotprod(qs: *const u8, q8: *const i8, high_nibble: bool) -> i32 {
    use std::arch::aarch64::*;
    unsafe {
        let mut acc = vdupq_n_s32(0);
        let mask = vdupq_n_u8(0x0F);
        for i in (0..32).step_by(16) {
            let qbytes = vld1q_u8(qs.add(i));
            let nibble = if high_nibble {
                vshrq_n_u8(qbytes, 4)
            } else {
                vandq_u8(qbytes, mask)
            };
            // u8 nibbles 0..15 → i8 (still non-negative)
            let q4 = vreinterpretq_s8_u8(nibble);
            let y = vld1q_s8(q8.add(i));
            // acc.4s += dot4(q4.16b, y.16b)
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) q4,
                b = in(vreg) y,
                options(nomem, nostack, preserves_flags),
            );
        }
        vaddvq_s32(acc)
    }
}

// ---------------------------------------------------------------------------
// Q2_0 int8 dot GEMV (llama.cpp-style): activations quantized once to int8 per
// 128-group, then dotted directly against the packed 2-bit codes — VNNI on
// x86-64, NEON on aarch64, scalar elsewhere. See `intrinsics::vnni` and
// `rlx_gguf::q2_dequant`.
// ---------------------------------------------------------------------------

/// One `Q2_0` weight block (34 B) dotted with one packed int8 activation block.
#[cfg(target_arch = "x86_64")]
#[inline]
fn q2_0_dot_q8_block(w: &[u8], a: &[u8]) -> f32 {
    crate::intrinsics::vnni::q2_0_dot_q8_g128(w, a)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn q2_0_dot_q8_block(w: &[u8], a: &[u8]) -> f32 {
    q2_0_dot_q8_block_neon(w, a)
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
fn q2_0_dot_q8_block(w: &[u8], a: &[u8]) -> f32 {
    rlx_gguf::q2_dequant::q2_0_dot_q8_g128(w, a)
}

#[inline]
fn q2_0_dot_row_q8(row: &[u8], x_q8: &[u8], blocks_per_row: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks_per_row {
        let w = &row[b * Q2_0_BLOCK_BYTES..(b + 1) * Q2_0_BLOCK_BYTES];
        let a = &x_q8[b * Q8_0_G128_BYTES..(b + 1) * Q8_0_G128_BYTES];
        acc += q2_0_dot_q8_block(w, a);
    }
    acc
}

/// `C[n] = x[k] @ W[n,k]^T` for `Q2_0` with `k` a multiple of [`QK2_0`].
///
/// Activations are quantized once to int8 per 128-group; each output row then
/// uses the int8 dot (VNNI/NEON/scalar). Rows are independent — no n-wide
/// partial reduction.
fn q2_0_gemv_parallel(x: &[f32], w_bytes: &[u8], out: &mut [f32], k: usize) {
    let n = out.len();
    let blocks_per_row = k / QK2_0;
    let row_bytes = blocks_per_row * Q2_0_BLOCK_BYTES;
    debug_assert!(x.len() >= k);
    debug_assert!(w_bytes.len() >= n * row_bytes);

    let mut x_q8 = vec![0u8; blocks_per_row * Q8_0_G128_BYTES];
    rlx_gguf::q2_dequant::quantize_q8_0_g128_row(&x[..k], &mut x_q8);

    #[cfg(not(target_family = "wasm"))]
    {
        par_rows(out, k, |j, slot| {
            let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
            *slot = q2_0_dot_row_q8(row, &x_q8, blocks_per_row);
        });
    }
    #[cfg(target_family = "wasm")]
    {
        for (j, slot) in out.iter_mut().enumerate() {
            let row = &w_bytes[j * row_bytes..(j + 1) * row_bytes];
            *slot = q2_0_dot_row_q8(row, &x_q8, blocks_per_row);
        }
    }
}

/// NEON `Q2_0 × int8` block dot (aarch64). Uses signed weights `(q−1)` so no
/// `xsum` term; widening `vmull`/`vpadal` (no `dotprod` requirement).
#[cfg(target_arch = "aarch64")]
#[inline]
fn q2_0_dot_q8_block_neon(w: &[u8], a: &[u8]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: fixed-size Q2_0 (34 B) / Q8_0_G128 blocks; NEON baseline on aarch64.
    unsafe {
        let d = half::f16::from_le_bytes([w[0], w[1]]).to_f32();
        let dx = f32::from_le_bytes([a[0], a[1], a[2], a[3]]);
        let qs = w.as_ptr().add(2);
        let acts = a.as_ptr().add(4) as *const i8;
        let mask = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut acc = vdupq_n_s32(0);
        // 128 codes = 32 packed bytes; 16 packed bytes (64 codes) per iter.
        for blk in 0..2 {
            let pk = vld1q_u8(qs.add(blk * 16)); // 16 bytes → 64 codes
            // Code (q−1) at natural position 4i+r for r = 0..3.
            let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(pk, mask)), one);
            let w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pk, 2), mask)), one);
            let w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pk, 4), mask)), one);
            let w3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pk, 6), mask)), one);
            // vld4 deinterleaves: av.i[j] = acts[4j+i] — matches wi ordering.
            let av = vld4q_s8(acts.add(blk * 64));
            for (wr, ar) in [(w0, av.0), (w1, av.1), (w2, av.2), (w3, av.3)] {
                let lo = vmull_s8(vget_low_s8(wr), vget_low_s8(ar));
                let hi = vmull_s8(vget_high_s8(wr), vget_high_s8(ar));
                acc = vpadalq_s16(acc, lo);
                acc = vpadalq_s16(acc, hi);
            }
        }
        d * dx * vaddvq_s32(acc) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q2_0_gemv_matches_f32_reference() {
        let k = 256; // 2 groups of 128
        let n = 48;
        let w: Vec<f32> = (0..k * n)
            .map(|i| (((i * 3) % 3) as i32 - 1) as f32 * ((i % 5) as f32 * 0.1 + 0.1))
            .collect();
        let packed = rlx_gguf::q2_dequant::quantize_q2_0(&w).unwrap();
        let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.017).sin() * 2.0).collect();

        // int8 dot GEMV (dispatch entry).
        let mut got = vec![0f32; n];
        gguf_matmul_bt_dispatch(&x, &packed, &mut got, 1, k, n, QuantScheme::GgufQ2_0);

        // Reference: dequant weight to f32, plain dot.
        let wd = rlx_gguf::q2_dequant::dequant_q2_0(&packed, k * n).unwrap();
        for j in 0..n {
            let mut acc = 0f32;
            for p in 0..k {
                acc += x[p] * wd[j * k + p];
            }
            // int8 activation quant → small relative tolerance.
            assert!(
                (got[j] - acc).abs() < 2e-2 * (1.0 + acc.abs()),
                "row {j}: {} vs {acc}",
                got[j]
            );
        }
    }

    /// The exact arm (`RLX_Q4K_EXACT_GEMV`) must land far closer to full-f32
    /// cached BLAS than the Q8_K arm does — that is its whole reason to exist.
    /// Asserting it is *tighter than* the Q8_K arm, rather than a fixed epsilon,
    /// keeps the test meaningful if either kernel is retuned.
    #[test]
    fn exact_q4k_decode_gemv_beats_the_q8k_arm_on_accuracy() {
        use crate::dequant_cache::clear_dequant_cache;
        let k = 512;
        let n = 96;
        // Heavy-tailed weights and activations: Q8_K's per-256-block absmax
        // scale is set by the outlier, so this is where quantizing the
        // activation actually costs something.
        let w: Vec<f32> = (0..k * n)
            .map(|i| {
                let t = (i as f32 * 0.017).sin();
                if i % 137 == 0 { 9.0 * t } else { t }
            })
            .collect();
        let packed = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k)
            .map(|i| {
                let t = (i as f32 * 0.031).cos();
                if i % 61 == 0 { 12.0 * t } else { t }
            })
            .collect();

        // The packed kernel's own default (what BLAS-less builds and a
        // thrashing cache reach) against the opt-in Q8_K arm.
        let run = |int8: bool| {
            clear_dequant_cache();
            let mut out = vec![0f32; n];
            gguf_matmul_bt_ex(
                &x,
                &packed,
                &mut out,
                1,
                k,
                n,
                QuantScheme::GgufQ4K,
                true,
                if int8 {
                    crate::gguf_route::int8_for_tests()
                } else {
                    Activations::F32
                },
            );
            out
        };
        let q8 = run(true);
        let exact = run(false);
        let mut default = vec![0f32; n];
        gguf_matmul_bt(&x, &packed, &mut default, 1, k, n, QuantScheme::GgufQ4K);
        assert_eq!(
            default, exact,
            "the packed Q4_K GEMV must default to f32 activations"
        );

        // Reference: dequantize the packed weights to f32 and dot them in f64.
        // Deliberately NOT `gguf_matmul_bt_cached` — that is only a dequant+BLAS
        // reference when a BLAS is linked; under `not(rlx_cpu_blas)` it forwards
        // straight to `gguf_matmul_bt`, i.e. to the q8 arm being measured, so
        // `e_q8` came out exactly 0 and the comparison could never hold. An
        // independent f64 oracle is the right reference in either build, and it
        // is a stricter one even where BLAS exists.
        clear_dequant_cache();
        let w_f32 = crate::dequant_cache::gguf_weight_f32(0, &packed, k, n, QuantScheme::GgufQ4K);
        let reference: Vec<f32> = (0..n)
            .map(|j| {
                let row = &w_f32[j * k..(j + 1) * k];
                row.iter()
                    .zip(&x)
                    .map(|(w, a)| f64::from(*w) * f64::from(*a))
                    .sum::<f64>() as f32
            })
            .collect();

        let err = |v: &[f32]| -> f32 {
            v.iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        };
        let (e_exact, e_q8) = (err(&exact), err(&q8));
        assert!(
            e_exact < e_q8,
            "exact arm should be closer to the f64 oracle: exact={e_exact} q8={e_q8}"
        );
        // It shares the weight dequant with the oracle and differs only in
        // summation order, so it should agree to near f32 round-off on the
        // row scale.
        let scale = reference.iter().fold(0f32, |a, b| a.max(b.abs())).max(1.0);
        assert!(
            e_exact < 1e-4 * scale,
            "exact arm drifted from the f64 oracle: {e_exact} (scale {scale})"
        );
    }

    /// Prefill and decode of each format against its dequantized weights, for
    /// a row count the strips divide and one they do not.
    #[test]
    fn dispatch_matches_the_dequantized_product() {
        use rlx_gguf::GgmlType as G;
        let k = 512;
        for (ty, scheme) in [
            (G::Q4K, QuantScheme::GgufQ4K),
            (G::Q5K, QuantScheme::GgufQ5K),
            (G::Q6K, QuantScheme::GgufQ6K),
            (G::Q8_0, QuantScheme::GgufQ8_0),
            (G::Q4_0, QuantScheme::GgufQ4_0),
        ] {
            for (m, n) in [(1, 70), (5, 70), (8, 128), (33, 201), (270, 50)] {
                let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.37).sin()).collect();
                let packed = rlx_gguf::quantize(&w, ty).unwrap();
                let w = rlx_gguf::dequant_typed(ty, &packed, k * n, "w").unwrap();
                let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.11).cos()).collect();
                let mut out = vec![f32::NAN; m * n];
                gguf_matmul_bt_dispatch(&x, &packed, &mut out, m, k, n, scheme);
                // Decode rounds the activation to int8 where that is opted in.
                let int8 = cfg!(feature = "int8-gemv")
                    || rlx_ir::env::var_os("RLX_Q4K_FUSED_MIN_N").is_some();
                let tol = if int8 && m == 1 { 5e-2 } else { 2e-3 };
                for (i, got) in out.iter().enumerate() {
                    let (x, w) = (&x[i / n * k..][..k], &w[i % n * k..][..k]);
                    let want: f64 = x.iter().zip(w).map(|(a, b)| *a as f64 * *b as f64).sum();
                    assert!(
                        (*got as f64 - want).abs() < tol,
                        "{scheme:?} m={m} n={n} at {i}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_few_rows_match_one_at_a_time_to_the_bit() {
        use rlx_gguf::GgmlType as G;
        if !few_rows_match_one() {
            return;
        }
        let (k, n) = (768, 70);
        for (ty, scheme) in [
            (G::Q4K, QuantScheme::GgufQ4K),
            (G::Q5K, QuantScheme::GgufQ5K),
            (G::Q6K, QuantScheme::GgufQ6K),
            (G::Q8_0, QuantScheme::GgufQ8_0),
        ] {
            let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.37).sin()).collect();
            let packed = rlx_gguf::quantize(&w, ty).unwrap();
            for m in 2..=16 {
                if ty == G::Q5K && m >= 8 {
                    continue; // unpacked once for the blocked kernels
                }
                let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.11).cos()).collect();
                let mut all = vec![f32::NAN; m * n];
                gguf_matmul_bt_dispatch(&x, &packed, &mut all, m, k, n, scheme);
                for (x, all) in x.chunks_exact(k).zip(all.chunks_exact(n)) {
                    let mut one = vec![f32::NAN; n];
                    gguf_matmul_bt_dispatch(x, &packed, &mut one, 1, k, n, scheme);
                    assert_eq!(all, one, "{scheme:?} m={m}");
                }
            }
        }
    }

    #[test]
    fn cached_blas_matches_fused_q4k_decode() {
        use crate::dequant_cache::clear_dequant_cache;
        clear_dequant_cache();
        let k = 256;
        let n = 64;
        let m = 1;
        let w: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.001).sin()).collect();
        let packed = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k).map(|i| 0.02 * i as f32).collect();
        let mut legacy = vec![0f32; m * n];
        let mut cached = vec![0f32; m * n];
        gguf_matmul_bt(&x, &packed, &mut legacy, m, k, n, QuantScheme::GgufQ4K);
        gguf_matmul_bt_cached(&x, &packed, &mut cached, m, k, n, QuantScheme::GgufQ4K, 0);
        for i in 0..legacy.len() {
            // Both keep the activation in f32; only the summation order differs.
            let scale = cached[i].abs().max(1.0);
            assert!(
                (legacy[i] - cached[i]).abs() < 1e-4 * scale,
                "i={i}: legacy={} cached={}",
                legacy[i],
                cached[i]
            );
        }
    }

    #[test]
    fn q4k_rowmajor_serial_matches_generic_laguna_shape() {
        // Laguna-XS expert gate/up: n=512, k=2048 (both Q4_K aligned).
        let k = 2048;
        let n = 512;
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let packed = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k).map(|i| 0.001 * i as f32 - 0.5).collect();
        let mut fast = vec![0f32; n];
        let mut slow = vec![0f32; n];
        // The serial int8 kernel, as the opt-in Q8_K crossover would run it.
        gguf_matmul_bt_ex(
            &x,
            &packed,
            &mut fast,
            1,
            k,
            n,
            QuantScheme::GgufQ4K,
            false,
            crate::gguf_route::int8_for_tests(),
        );
        // Reference: same Q8_K activations + scalar Q4×Q8 block dots.
        let bpr = k / QK_K;
        let mut x_q8 = vec![0u8; bpr * rlx_gguf::Q8K_BLOCK_BYTES];
        rlx_gguf::quantize_q8_k_row(&x, &mut x_q8);
        let bb = rlx_gguf::Q4K_BLOCK_BYTES;
        let qb = rlx_gguf::Q8K_BLOCK_BYTES;
        for j in 0..n {
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let q4 = &packed[(j * bpr + b) * bb..(j * bpr + b + 1) * bb];
                let q8 = &x_q8[b * qb..(b + 1) * qb];
                acc += rlx_gguf::q4_k_dot_q8_k(q4, q8);
            }
            slow[j] = acc;
        }
        let mut max_err = 0.0f32;
        for i in 0..n {
            max_err = max_err.max((fast[i] - slow[i]).abs());
        }
        assert!(max_err < 1e-3, "max_err={max_err}");
    }

    /// The AVX2 Q4_K × Q8_K block dot is all-integer up to the final scaling,
    /// so it must equal the scalar reference EXACTLY, whatever order it
    /// reduces in. Raw random bytes (not quantizer output) reach every 6-bit
    /// scale/min pattern.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q4k_avx2_block_dot_is_bit_exact() {
        if !avx2_available() {
            return;
        }
        let mut seed = 11u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 33) as u8
        };
        for _ in 0..200 {
            let mut q4: Vec<u8> = (0..rlx_gguf::Q4K_BLOCK_BYTES).map(|_| byte()).collect();
            q4[..2].copy_from_slice(&half::f16::from_f32(0.0123).to_le_bytes());
            q4[2..4].copy_from_slice(&half::f16::from_f32(0.0045).to_le_bytes());
            let x: Vec<f32> = (0..QK_K).map(|_| byte() as f32 / 128.0 - 1.0).collect();
            let mut q8 = vec![0u8; rlx_gguf::Q8K_BLOCK_BYTES];
            rlx_gguf::quantize_q8_k_row(&x, &mut q8);
            // SAFETY: AVX2 checked above; full blocks.
            let fast = unsafe { q4k_dot_q8_block_avx2(&q4, &q8) };
            let slow = rlx_gguf::q4_k_dot_q8_k(&q4, &q8);
            assert_eq!(fast.to_bits(), slow.to_bits(), "{fast} vs {slow}");
        }
    }

    #[test]
    #[ignore = "manual kernel timing"]
    fn q4k_gemv_microbench() {
        let k = 2048usize;
        let n = 512usize;
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
            .collect();
        let packed = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..k).map(|i| 0.001 * i as f32 - 0.5).collect();
        let mut out = vec![0f32; n];
        for _ in 0..5 {
            gguf_matmul_bt_serial(&x, &packed, &mut out, 1, k, n, QuantScheme::GgufQ4K);
        }
        let iters = 40;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            gguf_matmul_bt_serial(&x, &packed, &mut out, 1, k, n, QuantScheme::GgufQ4K);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            gguf_matmul_bt(&x, &packed, &mut out, 1, k, n, QuantScheme::GgufQ4K);
        }
        let ms_par = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
        eprintln!("q4k gemv n={n} k={k}: serial={ms:.3}ms  parallel={ms_par:.3}ms");
        assert!(ms < 50.0, "serial unexpectedly slow: {ms}ms");
    }

    /// The decisive decode question: does the int8 Q4_K GEMV (the SDOT-
    /// optimizable path) actually BEAT cached-f32-BLAS (Accelerate = AMX), which
    /// is what `gguf_route::plan` routes real LLM Q4_K matmuls to? If int8
    /// already wins, an SDOT speedup is a real decode lever; if Accelerate wins,
    /// the framework's routing is already optimal and SDOT is moot.
    ///   cargo test -p rlx-cpu q4k_int8_vs_cached_blas -- --ignored --nocapture
    #[test]
    #[ignore = "manual kernel timing"]
    fn q4k_int8_vs_cached_blas() {
        use crate::dequant_cache::clear_dequant_cache;
        use std::time::Instant;
        let time = |label: &str, f: &mut dyn FnMut()| {
            for _ in 0..3 {
                f();
            }
            let it = 30;
            let t = Instant::now();
            for _ in 0..it {
                f();
            }
            eprintln!(
                "    {label}: {:.3} ms",
                t.elapsed().as_secs_f64() * 1e3 / it as f64
            );
        };
        for (k, n) in [(1024usize, 1024usize), (1024, 3072), (1024, 151936)] {
            let w: Vec<f32> = (0..k * n)
                .map(|i| ((i % 97) as f32 - 48.0) * 0.01)
                .collect();
            let packed = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::Q4K).unwrap();
            let x: Vec<f32> = (0..k).map(|i| 0.001 * i as f32 - 0.5).collect();
            let mut out = vec![0f32; n];
            eprintln!("decode GEMV k={k} n={n}:");
            // int8 Q4_K GEMV (serial int8 Q8_K dots — the path SDOT would speed up).
            time("int8 q4k gemv (serial)", &mut || {
                super::q4k_gemv_rowmajor(&x, &packed, &mut out, k)
            });
            // int8 Q4_K GEMV (parallel, rayon over rows) — the actual decode path
            // when routed to the fused kernel; the real competitor to single-AMX.
            time("int8 q4k gemv (parallel)", &mut || {
                gguf_matmul_bt(&x, &packed, &mut out, 1, k, n, QuantScheme::GgufQ4K)
            });
            // cached-f32-BLAS = what the model actually runs (Accelerate/AMX).
            clear_dequant_cache();
            time("cached f32 BLAS (Accel)", &mut || {
                gguf_matmul_bt_cached(&x, &packed, &mut out, 1, k, n, QuantScheme::GgufQ4K, 0)
            });
        }
    }

    #[test]
    fn dispatch_matches_legacy_q8k_prefill() {
        use crate::dequant_cache::clear_dequant_cache;
        clear_dequant_cache();
        let k = 256;
        let n = 4;
        let m = 2;
        let scale = 0.5f32;
        let mut packed = Vec::new();
        for _ in 0..n {
            packed.extend_from_slice(&scale.to_le_bytes());
            for i in 0..QK_K {
                let q = (i as i32 - 128).clamp(-128, 127) as i8;
                packed.push(q as u8);
            }
            for _ in 0..(QK_K / 16) {
                packed.extend_from_slice(&0i16.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32).collect();
        let mut legacy = vec![0f32; m * n];
        let mut dispatched = vec![0f32; m * n];
        gguf_matmul_bt(&x, &packed, &mut legacy, m, k, n, QuantScheme::GgufQ8K);
        gguf_matmul_bt_dispatch(&x, &packed, &mut dispatched, m, k, n, QuantScheme::GgufQ8K);
        for i in 0..legacy.len() {
            assert!(
                (legacy[i] - dispatched[i]).abs() < 0.05,
                "i={i}: {} vs {}",
                legacy[i],
                dispatched[i]
            );
        }
    }

    #[test]
    fn fused_q1_0_matches_full_dequant() {
        // Custom 1-bit Q1_0 (PrismML Bonsai-27B): 128-element blocks,
        // f16 group scale + 128 sign bits. Exercises both the m=1 and
        // the m>1 accumulation paths of gguf_matmul_bt.
        use rlx_gguf::q1_dequant::QK1_0;
        let k = 256usize; // 2 blocks per row
        let n = 8usize;
        let blocks_per_row = k / QK1_0;

        let mut packed = Vec::new();
        let mut w_ref = vec![0f32; n * k]; // row-major [n, k]
        for row in 0..n {
            for b in 0..blocks_per_row {
                // f16-roundtrip the scale so w_ref == packed-dequant exactly.
                let d =
                    half::f16::from_f32(0.1 + 0.05 * (row * blocks_per_row + b) as f32).to_f32();
                packed.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                let mut bits = [0u8; QK1_0 / 8];
                for j in 0..QK1_0 {
                    let elem = b * QK1_0 + j;
                    let positive = !(row + elem).is_multiple_of(3);
                    if positive {
                        bits[j / 8] |= 1 << (j % 8);
                    }
                    w_ref[row * k + elem] = if positive { d } else { -d };
                }
                packed.extend_from_slice(&bits);
            }
        }
        // Whole-tensor dequant agrees with the hand-built reference.
        let deq = rlx_gguf::q1_dequant::dequant_q1_0(&packed, n * k).unwrap();
        assert_eq!(deq, w_ref);

        for m in [1usize, 3] {
            let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32 - 0.3).collect();
            let mut reference = vec![0f32; m * n];
            for mi in 0..m {
                for row in 0..n {
                    let mut acc = 0f32;
                    for p in 0..k {
                        acc += x[mi * k + p] * w_ref[row * k + p];
                    }
                    reference[mi * n + row] = acc;
                }
            }
            let mut fused = vec![0f32; m * n];
            gguf_matmul_bt(&x, &packed, &mut fused, m, k, n, QuantScheme::GgufQ1_0);
            for i in 0..reference.len() {
                assert!(
                    (reference[i] - fused[i]).abs() < 1e-3,
                    "m={m} i={i}: ref={} fused={}",
                    reference[i],
                    fused[i]
                );
            }
        }
    }

    #[test]
    fn fused_ptq1_0_matches_full_dequant() {
        // PrismML Ternary Bonsai 2: base-3 ternary, 128-element blocks.
        // Same 128-wide group as Q1_0, so this also covers the "block
        // smaller than QK_K" path through gguf_matmul_bt at m=1 and m>1.
        use rlx_gguf::ptq1_dequant::QK_PTQ1_0;
        let k = 256usize; // 2 blocks per row
        let n = 8usize;

        // Ternary-at-group-128 input round-trips exactly, so the packed
        // bytes and the f32 reference agree bit-for-bit.
        let mut w_ref = vec![0f32; n * k];
        for row in 0..n {
            for b in 0..(k / QK_PTQ1_0) {
                let d = half::f16::from_f32(0.1 + 0.05 * (row * 2 + b) as f32).to_f32();
                for j in 0..QK_PTQ1_0 {
                    let elem = b * QK_PTQ1_0 + j;
                    let t = ((row + elem) % 3) as f32 - 1.0;
                    w_ref[row * k + elem] = t * d;
                }
            }
        }
        let packed = rlx_gguf::ptq1_dequant::quantize_ptq1_0(&w_ref).unwrap();
        assert_eq!(
            rlx_gguf::ptq1_dequant::dequant_ptq1_0(&packed, n * k).unwrap(),
            w_ref
        );

        for m in [1usize, 3] {
            let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32 - 0.3).collect();
            let mut reference = vec![0f32; m * n];
            for mi in 0..m {
                for row in 0..n {
                    let mut acc = 0f32;
                    for p in 0..k {
                        acc += x[mi * k + p] * w_ref[row * k + p];
                    }
                    reference[mi * n + row] = acc;
                }
            }
            let mut fused = vec![0f32; m * n];
            gguf_matmul_bt(&x, &packed, &mut fused, m, k, n, QuantScheme::GgufPtq1_0);
            for i in 0..reference.len() {
                assert!(
                    (reference[i] - fused[i]).abs() < 1e-3,
                    "m={m} i={i}: ref={} fused={}",
                    reference[i],
                    fused[i]
                );
            }
        }
    }

    #[test]
    fn fused_q8k_matches_full_dequant() {
        let k = 256;
        let n = 4;
        let m = 2;
        let scale = 0.5f32;
        let mut packed = Vec::new();
        for _ in 0..n {
            packed.extend_from_slice(&scale.to_le_bytes());
            for i in 0..QK_K {
                let q = (i as i32 - 128).clamp(-128, 127) as i8;
                packed.push(q as u8);
            }
            for _ in 0..(QK_K / 16) {
                packed.extend_from_slice(&0i16.to_le_bytes());
            }
        }
        let w_ref = rlx_gguf::dequant_q8_k(&packed, k * n).unwrap();
        let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32).collect();
        let mut fused = vec![0f32; m * n];
        gguf_matmul_bt(&x, &packed, &mut fused, m, k, n, QuantScheme::GgufQ8K);
        let mut expected = vec![0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0f64;
                for i in 0..k {
                    acc += f64::from(x[r * k + i]) * f64::from(w_ref[c * k + i]);
                }
                expected[r * n + c] = acc as f32;
            }
        }
        for i in 0..fused.len() {
            assert!(
                (fused[i] - expected[i]).abs() < 4e-6 * expected[i].abs().max(1.0),
                "i={i}: {} vs {}",
                fused[i],
                expected[i]
            );
        }
    }

    #[test]
    fn parallel_m1_matches_sequential_q8k() {
        let k = 512;
        let n = 128;
        let scale = 0.5f32;
        let mut packed = Vec::new();
        for _ in 0..n {
            for _ in 0..(k / QK_K) {
                packed.extend_from_slice(&scale.to_le_bytes());
                for i in 0..QK_K {
                    let q = (i as i32 - 128).clamp(-128, 127) as i8;
                    packed.push(q as u8);
                }
                for _ in 0..(QK_K / 16) {
                    packed.extend_from_slice(&0i16.to_le_bytes());
                }
            }
        }
        let x: Vec<f32> = (0..k).map(|i| 0.01 * i as f32).collect();
        let scheme = QuantScheme::GgufQ8K;
        let block_elems = scheme.gguf_block_size() as usize;
        let block_bytes = scheme.gguf_block_bytes() as usize;
        let num_blocks = (k * n / block_elems).min(packed.len() / block_bytes);
        let mut seq = vec![0f32; n];
        let mut par = vec![0f32; n];
        gguf_matmul_bt_m1_sequential(
            &x,
            &packed,
            &mut seq,
            scheme,
            num_blocks,
            block_bytes,
            block_elems,
            k,
            Activations::F32,
        );
        if num_blocks >= 32 && crate::pool::num_threads() > 1 {
            gguf_matmul_bt_m1_parallel(
                &x,
                &packed,
                &mut par,
                k,
                n,
                scheme,
                num_blocks,
                block_bytes,
                block_elems,
                Activations::F32,
            );
        } else {
            par.copy_from_slice(&seq);
        }
        for i in 0..n {
            let tol = seq[i].abs().max(1.0) * 1e-5 + 1e-3;
            assert!(
                (seq[i] - par[i]).abs() <= tol,
                "parallel mismatch at {i}: {} vs {} (tol {tol})",
                seq[i],
                par[i]
            );
        }
    }

    #[test]
    fn grouped_q8k_matches_per_expert_reference() {
        let k = 256;
        let n = 4;
        let m = 3;
        let num_experts = 2;
        let scale = 0.5f32;
        let mut packed = Vec::new();
        for _ in 0..(num_experts * n) {
            packed.extend_from_slice(&scale.to_le_bytes());
            for i in 0..QK_K {
                let q = (i as i32 - 128).clamp(-128, 127) as i8;
                packed.push(q as u8);
            }
            for _ in 0..(QK_K / 16) {
                packed.extend_from_slice(&0i16.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..m * k).map(|i| 0.01 * i as f32).collect();
        let expert_idx = vec![0f32, 1.0, 0.0];
        let mut grouped = vec![0f32; m * n];
        gguf_grouped_matmul_bt(
            &x,
            &packed,
            &expert_idx,
            &mut grouped,
            m,
            k,
            n,
            num_experts,
            QuantScheme::GgufQ8K,
        );
        let slab = (k * n) / QK_K * QuantScheme::GgufQ8K.gguf_block_bytes() as usize;
        let mut expected = vec![0f32; m * n];
        for row in 0..m {
            let e = expert_idx[row] as usize;
            let w_ref = rlx_gguf::dequant_q8_k(&packed[e * slab..(e + 1) * slab], k * n).unwrap();
            for col in 0..n {
                let mut acc = 0f32;
                for i in 0..k {
                    acc += x[row * k + i] * w_ref[col * k + i];
                }
                expected[row * n + col] = acc;
            }
        }
        for i in 0..grouped.len() {
            // f32 GEMM (OpenBLAS/Accelerate) block-accumulates in a different
            // order than the naive f32 reference loop, so the absolute error
            // scales with the output magnitude — in the thousands for these
            // inputs. Compare with a relative tolerance; the fixed 1e-2 was
            // too tight and only passed on backends whose accumulation order
            // happened to stay under it (SIMD, Accelerate — not OpenBLAS).
            let tol = 1e-2 + 1e-4 * expected[i].abs();
            assert!(
                (grouped[i] - expected[i]).abs() <= tol,
                "i={i}: {} vs {} (tol {tol})",
                grouped[i],
                expected[i]
            );
        }
    }

    /// The `dotprod` Q4_K group dot must be BYTE-IDENTICAL to the baseline
    /// `vmull` path — it's a pure integer dot, so there's no rounding slack.
    /// Guards the runtime dispatch used by the fused int8 decode GEMV.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4k_group32_dotprod_matches_vmull() {
        if !super::aarch64_has_dotprod() {
            return; // ARMv8.0 (e.g. Pi 4) — only the vmull path exists.
        }
        let mut s: u32 = 0x1234_5678;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for _ in 0..256 {
            let qs: Vec<u8> = (0..32).map(|_| (rng() & 0xFF) as u8).collect();
            let q8: Vec<i8> = (0..32).map(|_| rng() as i8).collect();
            for high in [false, true] {
                let a = unsafe { super::q4k_group32_q8_dot_vmull(qs.as_ptr(), q8.as_ptr(), high) };
                let b =
                    unsafe { super::q4k_group32_q8_dot_dotprod(qs.as_ptr(), q8.as_ptr(), high) };
                assert_eq!(a, b, "dotprod != vmull (high_nibble={high})");
            }
        }
    }
}

#[cfg(test)]
mod rows_dot_tests {
    use super::*;

    /// The rows-of-blocks kernel against the plain dequantize-then-multiply.
    #[test]
    fn rows_dot_matches_dequant_then_matmul_q8_0() {
        let (m, k, n) = (5, 96, 7);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 61.0)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 9.0)
            .collect();
        let wq = rlx_gguf::quantize::quantize_q8_0(&w).unwrap();
        let scheme = QuantScheme::GgufQ8_0;
        let (bb, be) = (
            scheme.gguf_block_bytes() as usize,
            scheme.gguf_block_size() as usize,
        );
        // reference: widen every block, then x · Wᵀ
        let mut wf = vec![0f32; n * k];
        let mut blk = [0f32; QK_K];
        for (bi, dst) in wf.chunks_exact_mut(be).enumerate() {
            dequant_block(scheme, &wq[bi * bb..(bi + 1) * bb], &mut blk);
            dst.copy_from_slice(&blk[..be]);
        }
        let mut want = vec![0f32; m * n];
        for mi in 0..m {
            for j in 0..n {
                want[mi * n + j] = (0..k).map(|p| x[mi * k + p] * wf[j * k + p]).sum();
            }
        }
        let mut got = vec![0f32; m * n];
        gguf_matmul_bt_rows_dot(&x, &wq, &mut got, m, k, n, scheme, bb, be);
        for (a, b) in want.iter().zip(&got) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "{a} vs {b}");
        }
    }
}
