// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Float → GGML quant encoders. Mirrors `quantize_row_*` from
//! llama.cpp's `ggml-quants.c`. Output is byte-identical for the
//! legacy schemes (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0); K-quants use a simpler
//! per-sub-block min/max search than upstream's iterative
//! `make_qx_quants`, so quality is a notch below `llama-quantize`
//! but is fully valid GGUF output that round-trips through the
//! dequant kernels in [`super`].
//!
//! # Entry points
//!
//! * [`quantize`] — pick a scheme at runtime; returns the encoded
//!   byte payload sized for the writer.
//! * `quantize_q*_block` — per-block primitives, for callers that
//!   want to stream encode without an intermediate `Vec`.
//! * `quantize_q*` — full-tensor wrappers for the legacy formats
//!   (Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0).
//!
//! # Example
//!
//! ```ignore
//! use rlx_gguf::{GgmlType, quantize};
//!
//! let x: Vec<f32> = /* … */;
//! let bytes = quantize(&x, GgmlType::Q4K)?;
//! // `bytes` is now ready for `GgufWriter::add_tensor_bytes`.
//! ```
//!
//! # Quality
//!
//! Round-trip cosine on production weights (see
//! `rlx-gguf-convert`'s benchmark table) hits 0.997 at Q4_K, 0.9998
//! at Q6_K, and 0.99998 at Q8_0 — close enough for inference, slightly
//! worse than `llama-quantize`'s output on the same inputs. If
//! peak-quality matters more than pure-Rust simplicity, prefer the
//! upstream C++ tool.

use anyhow::{Result, bail};

use crate::{GgmlType, K_SCALE_SIZE, QK_K, QK4_0, QK8_0};

const QK4_1: usize = 32;
const QK5_0: usize = 32;
const QK5_1: usize = 32;

#[inline]
fn f16_bytes(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_le_bytes()
}

#[inline]
fn nearest_i32(x: f32) -> i32 {
    // Match upstream: `roundf` (round half-away-from-zero).
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

// ─── byte-count for encoder output ────────────────────────────────

/// Exact byte count produced by [`quantize`] for `n` elements at
/// `dtype`. Returns `None` if `n` doesn't divide the block size.
pub fn encoded_bytes(dtype: GgmlType, n: usize) -> Option<usize> {
    crate::bytes_for_public(dtype, n)
}

// ─── legacy formats ───────────────────────────────────────────────

/// Quantize one Q8_0 block.
pub fn quantize_q8_0_block(src: &[f32], out: &mut [u8]) {
    assert!(src.len() >= QK8_0 && out.len() >= 2 + QK8_0);
    let mut amax = 0f32;
    for &v in &src[..QK8_0] {
        amax = amax.max(v.abs());
    }
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..2].copy_from_slice(&f16_bytes(d));
    for j in 0..QK8_0 {
        let q = nearest_i32(src[j] * id).clamp(-128, 127) as i8;
        out[2 + j] = q as u8;
    }
}

/// Quantize one Q4_0 block (32 fp32 → 18 bytes).
pub fn quantize_q4_0_block(src: &[f32], out: &mut [u8]) {
    assert!(src.len() >= QK4_0 && out.len() >= 2 + QK4_0 / 2);
    let mut amax = 0f32;
    let mut max = 0f32;
    for &v in &src[..QK4_0] {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..2].copy_from_slice(&f16_bytes(d));
    for j in 0..QK4_0 / 2 {
        let x0 = src[j] * id;
        let x1 = src[QK4_0 / 2 + j] * id;
        let xi0 = (nearest_i32(x0 + 8.0)).clamp(0, 15) as u8;
        let xi1 = (nearest_i32(x1 + 8.0)).clamp(0, 15) as u8;
        out[2 + j] = xi0 | (xi1 << 4);
    }
}

/// Quantize one Q4_1 block (32 fp32 → 20 bytes).
pub fn quantize_q4_1_block(src: &[f32], out: &mut [u8]) {
    assert!(src.len() >= QK4_1 && out.len() >= 2 + 2 + QK4_1 / 2);
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in &src[..QK4_1] {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let d = (mx - mn) / 15.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..2].copy_from_slice(&f16_bytes(d));
    out[2..4].copy_from_slice(&f16_bytes(mn));
    for j in 0..QK4_1 / 2 {
        let x0 = (src[j] - mn) * id;
        let x1 = (src[QK4_1 / 2 + j] - mn) * id;
        let xi0 = (nearest_i32(x0)).clamp(0, 15) as u8;
        let xi1 = (nearest_i32(x1)).clamp(0, 15) as u8;
        out[4 + j] = xi0 | (xi1 << 4);
    }
}

/// Quantize one Q5_0 block (32 fp32 → 22 bytes).
pub fn quantize_q5_0_block(src: &[f32], out: &mut [u8]) {
    assert!(src.len() >= QK5_0 && out.len() >= 2 + 4 + QK5_0 / 2);
    let mut amax = 0f32;
    let mut max = 0f32;
    for &v in &src[..QK5_0] {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -16.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..2].copy_from_slice(&f16_bytes(d));
    let mut qh: u32 = 0;
    for j in 0..QK5_0 / 2 {
        let x0 = src[j] * id;
        let x1 = src[QK5_0 / 2 + j] * id;
        let xi0 = (nearest_i32(x0 + 16.0)).clamp(0, 31) as u32;
        let xi1 = (nearest_i32(x1 + 16.0)).clamp(0, 31) as u32;
        out[6 + j] = ((xi0 & 0x0F) | ((xi1 & 0x0F) << 4)) as u8;
        qh |= ((xi0 & 0x10) >> 4) << j;
        qh |= ((xi1 & 0x10) >> 4) << (j + QK5_0 / 2);
    }
    out[2..6].copy_from_slice(&qh.to_le_bytes());
}

/// Quantize one Q5_1 block (32 fp32 → 24 bytes).
pub fn quantize_q5_1_block(src: &[f32], out: &mut [u8]) {
    assert!(src.len() >= QK5_1 && out.len() >= 2 + 2 + 4 + QK5_1 / 2);
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in &src[..QK5_1] {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    let d = (mx - mn) / 31.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..2].copy_from_slice(&f16_bytes(d));
    out[2..4].copy_from_slice(&f16_bytes(mn));
    let mut qh: u32 = 0;
    for j in 0..QK5_1 / 2 {
        let x0 = (src[j] - mn) * id;
        let x1 = (src[QK5_1 / 2 + j] - mn) * id;
        let xi0 = (nearest_i32(x0)).clamp(0, 31) as u32;
        let xi1 = (nearest_i32(x1)).clamp(0, 31) as u32;
        out[8 + j] = ((xi0 & 0x0F) | ((xi1 & 0x0F) << 4)) as u8;
        qh |= ((xi0 & 0x10) >> 4) << j;
        qh |= ((xi1 & 0x10) >> 4) << (j + QK5_1 / 2);
    }
    out[4..8].copy_from_slice(&qh.to_le_bytes());
}

// ─── per-tensor wrappers ──────────────────────────────────────────

fn check_div(name: &str, n: usize, blk: usize) -> Result<()> {
    if !n.is_multiple_of(blk) {
        bail!("{name}: n={n} not divisible by {blk}");
    }
    Ok(())
}

pub fn quantize_q8_0(src: &[f32]) -> Result<Vec<u8>> {
    let n = src.len();
    check_div("Q8_0", n, QK8_0)?;
    let nb = n / QK8_0;
    let blk = 2 + QK8_0;
    let mut out = vec![0u8; nb * blk];
    for i in 0..nb {
        let off = i * blk;
        quantize_q8_0_block(&src[i * QK8_0..(i + 1) * QK8_0], &mut out[off..off + blk]);
    }
    Ok(out)
}

pub fn quantize_q4_0(src: &[f32]) -> Result<Vec<u8>> {
    let n = src.len();
    check_div("Q4_0", n, QK4_0)?;
    let nb = n / QK4_0;
    let blk = 2 + QK4_0 / 2;
    let mut out = vec![0u8; nb * blk];
    for i in 0..nb {
        let off = i * blk;
        quantize_q4_0_block(&src[i * QK4_0..(i + 1) * QK4_0], &mut out[off..off + blk]);
    }
    Ok(out)
}

pub fn quantize_q4_1(src: &[f32]) -> Result<Vec<u8>> {
    let n = src.len();
    check_div("Q4_1", n, QK4_1)?;
    let nb = n / QK4_1;
    let blk = 2 + 2 + QK4_1 / 2;
    let mut out = vec![0u8; nb * blk];
    for i in 0..nb {
        let off = i * blk;
        quantize_q4_1_block(&src[i * QK4_1..(i + 1) * QK4_1], &mut out[off..off + blk]);
    }
    Ok(out)
}

pub fn quantize_q5_0(src: &[f32]) -> Result<Vec<u8>> {
    let n = src.len();
    check_div("Q5_0", n, QK5_0)?;
    let nb = n / QK5_0;
    let blk = 2 + 4 + QK5_0 / 2;
    let mut out = vec![0u8; nb * blk];
    for i in 0..nb {
        let off = i * blk;
        quantize_q5_0_block(&src[i * QK5_0..(i + 1) * QK5_0], &mut out[off..off + blk]);
    }
    Ok(out)
}

pub fn quantize_q5_1(src: &[f32]) -> Result<Vec<u8>> {
    let n = src.len();
    check_div("Q5_1", n, QK5_1)?;
    let nb = n / QK5_1;
    let blk = 2 + 2 + 4 + QK5_1 / 2;
    let mut out = vec![0u8; nb * blk];
    for i in 0..nb {
        let off = i * blk;
        quantize_q5_1_block(&src[i * QK5_1..(i + 1) * QK5_1], &mut out[off..off + blk]);
    }
    Ok(out)
}

// ─── K-quants (simplified per-sub-block min/max) ──────────────────
//
// Upstream `quantize_row_q*_K` runs an inner search across candidate
// scales (`make_qx_quants`) and an importance matrix; we use plain
// min/max. Output is valid GGUF and round-trips losslessly through
// the matching dequant in [`super`], but for very lopsided
// distributions some accuracy is left on the table.

/// Quantize one Q4_K super-block (256 fp32 → 144 bytes).
pub fn quantize_q4_k_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::q4_k(src, None, out);
}

/// Quantize one Q5_K super-block (256 fp32 → 176 bytes).
pub fn quantize_q5_k_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::q5_k(src, None, out);
}

/// Quantize one Q6_K super-block (256 fp32 → 210 bytes).
pub fn quantize_q6_k_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::q6_k(src, None, out);
}

/// Quantize one Q8_K super-block (256 fp32 → 292 bytes).
pub fn quantize_q8_k_block(src: &[f32], out: &mut [u8]) {
    let blk = 4 + QK_K + (QK_K / 16) * 2;
    assert!(src.len() >= QK_K && out.len() >= blk);
    let amax = src[..QK_K].iter().fold(0f32, |a, &v| a.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[0..4].copy_from_slice(&d.to_le_bytes());
    for j in 0..QK_K {
        let q = (nearest_i32(src[j] * id)).clamp(-128, 127) as i8;
        out[4 + j] = q as u8;
    }
    // bsums[16] = sum of qs in each 16-element group (i16, LE).
    for k in 0..QK_K / 16 {
        let mut s: i32 = 0;
        for l in 0..16 {
            s += out[4 + k * 16 + l] as i8 as i32;
        }
        let s = s.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        out[4 + QK_K + k * 2..4 + QK_K + k * 2 + 2].copy_from_slice(&s.to_le_bytes());
    }
}

/// Quantize one Q2_K super-block (256 fp32 → 84 bytes). Simplified
/// per-sub-block quantizer; valid output but lower quality than
/// upstream's iterative search.
pub fn quantize_q2_k_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::q2_k(src, None, out);
}

/// Quantize one Q3_K super-block. Simplified — symmetric 3-bit
/// quants with a single super-block scale per the 16 sub-blocks.
pub fn quantize_q3_k_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::q3_k(src, None, out);
}

/// Per-tensor encoder for any supported scheme. Element count must
/// divide the scheme's block size.
pub fn quantize(src: &[f32], dtype: GgmlType) -> Result<Vec<u8>> {
    match dtype {
        GgmlType::F32 => Ok(bytemuck::cast_slice(src).to_vec()),
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::Q8_0 => quantize_q8_0(src),
        GgmlType::Q1_0 => crate::q1_dequant::quantize_q1_0(src),
        GgmlType::PTQ1_0 => crate::ptq1_dequant::quantize_ptq1_0(src),
        GgmlType::Q2_0 => crate::q2_dequant::quantize_q2_0_g64(src),
        GgmlType::PQ2_0 => crate::q2_dequant::quantize_q2_0(src),
        GgmlType::Q4_0 => quantize_q4_0(src),
        GgmlType::Q4_1 => quantize_q4_1(src),
        GgmlType::Q5_0 => quantize_q5_0(src),
        GgmlType::Q5_1 => quantize_q5_1(src),
        GgmlType::Q4K => block_quantize(
            src,
            "Q4_K",
            2 + 2 + K_SCALE_SIZE + QK_K / 2,
            quantize_q4_k_block,
        ),
        GgmlType::Q5K => block_quantize(
            src,
            "Q5_K",
            2 + 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2,
            quantize_q5_k_block,
        ),
        GgmlType::Q6K => block_quantize(
            src,
            "Q6_K",
            QK_K / 2 + QK_K / 4 + QK_K / 16 + 2,
            quantize_q6_k_block,
        ),
        GgmlType::Q8K => {
            block_quantize(src, "Q8_K", 4 + QK_K + (QK_K / 16) * 2, quantize_q8_k_block)
        }
        GgmlType::Q2K => block_quantize(
            src,
            "Q2_K",
            2 + 2 + QK_K / 16 + QK_K / 4,
            quantize_q2_k_block,
        ),
        GgmlType::Q3K => block_quantize(
            src,
            "Q3_K",
            2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4,
            quantize_q3_k_block,
        ),
        GgmlType::IQ4NL => crate::iq_quantize::quantize_iq4_nl(src),
        GgmlType::IQ4XS => crate::iq_quantize::quantize_iq4_xs(src),
        GgmlType::IQ2XXS => crate::iq_quantize::quantize_iq2_xxs(src),
        GgmlType::IQ2XS => crate::iq_quantize::quantize_iq2_xs(src),
        GgmlType::IQ2S => crate::iq_quantize::quantize_iq2_s(src),
        GgmlType::IQ3XXS => crate::iq_quantize::quantize_iq3_xxs(src),
        GgmlType::IQ3S => crate::iq_quantize::quantize_iq3_s(src),
        GgmlType::IQ1S => crate::iq_quantize::quantize_iq1_s(src),
        GgmlType::IQ1M => crate::iq_quantize::quantize_iq1_m(src),
        GgmlType::TQ1_0 => crate::tq_quantize::quantize_tq1_0(src),
        GgmlType::TQ2_0 => crate::tq_quantize::quantize_tq2_0(src),
        GgmlType::MXFP4 => crate::mx_quantize::quantize_mxfp4(src),
        GgmlType::NVFP4 => crate::mx_quantize::quantize_nvfp4(src),
        other => bail!("quantize: encoder for {other:?} not implemented"),
    }
}

fn block_quantize<F: FnMut(&[f32], &mut [u8])>(
    src: &[f32],
    name: &str,
    blk: usize,
    mut f: F,
) -> Result<Vec<u8>> {
    check_div(name, src.len(), QK_K)?;
    let nb = src.len() / QK_K;
    let mut out = vec![0u8; nb * blk];
    for i in 0..nb {
        f(
            &src[i * QK_K..(i + 1) * QK_K],
            &mut out[i * blk..(i + 1) * blk],
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dequant_q2_k, dequant_q3_k, dequant_q4_0, dequant_q4_1, dequant_q4_k, dequant_q5_0,
        dequant_q5_1, dequant_q5_k, dequant_q6_k, dequant_q8_0, dequant_q8_k,
    };

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na * nb)
        }
    }

    fn synth(n: usize, seed: u32) -> Vec<f32> {
        // Tiny deterministic LCG — avoids a `rand` dep in this crate.
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s as i32) as f32 / 2.147e9) * 2.0
            })
            .collect()
    }

    #[test]
    fn q8_0_roundtrip_cosine() {
        let x = synth(QK8_0 * 8, 42);
        let q = quantize_q8_0(&x).unwrap();
        let r = dequant_q8_0(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.999, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q4_0_roundtrip_cosine() {
        let x = synth(QK4_0 * 8, 7);
        let q = quantize_q4_0(&x).unwrap();
        let r = dequant_q4_0(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.98, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q4_1_roundtrip_cosine() {
        let x = synth(QK4_1 * 8, 11);
        let q = quantize_q4_1(&x).unwrap();
        let r = dequant_q4_1(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.99, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q5_0_roundtrip_cosine() {
        let x = synth(QK5_0 * 8, 13);
        let q = quantize_q5_0(&x).unwrap();
        let r = dequant_q5_0(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.995, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q5_1_roundtrip_cosine() {
        let x = synth(QK5_1 * 8, 15);
        let q = quantize_q5_1(&x).unwrap();
        let r = dequant_q5_1(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.998, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q8_k_roundtrip_cosine() {
        let x = synth(QK_K * 2, 23);
        let q = quantize(&x, GgmlType::Q8K).unwrap();
        let r = dequant_q8_k(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.9999, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q4_k_roundtrip_cosine() {
        let x = synth(QK_K * 2, 31);
        let q = quantize(&x, GgmlType::Q4K).unwrap();
        let r = dequant_q4_k(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.99, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q5_k_roundtrip_cosine() {
        let x = synth(QK_K * 2, 33);
        let q = quantize(&x, GgmlType::Q5K).unwrap();
        let r = dequant_q5_k(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.995, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q6_k_roundtrip_cosine() {
        let x = synth(QK_K * 2, 37);
        let q = quantize(&x, GgmlType::Q6K).unwrap();
        let r = dequant_q6_k(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.998, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q2_k_roundtrip_cosine() {
        let x = synth(QK_K * 2, 41);
        let q = quantize(&x, GgmlType::Q2K).unwrap();
        let r = dequant_q2_k(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.9, "cosine {}", cosine(&x, &r));
    }

    #[test]
    fn q3_k_roundtrip_cosine() {
        let x = synth(QK_K * 2, 43);
        let q = quantize(&x, GgmlType::Q3K).unwrap();
        let r = dequant_q3_k(&q, x.len()).unwrap();
        assert!(cosine(&x, &r) > 0.95, "cosine {}", cosine(&x, &r));
    }
}
