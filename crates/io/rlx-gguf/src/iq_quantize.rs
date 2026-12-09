// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IQ-family GGUF encoders, byte-identical to llama.cpp's
//! (`crate::kq_encode` for IQ4_NL / IQ4_XS, `iq1_encode` / `iq2_encode` /
//! `iq3_encode` for the grid codes). Output round-trips through
//! [`crate::iq_dequant`].

use anyhow::{Result, bail};
use rayon::prelude::*;

use crate::QK_K;
use crate::iq_dequant::QK4_NL;

const IQ4_NL_BLOCK_BYTES: usize = 2 + QK4_NL / 2;
const IQ4XS_BLOCK_BYTES: usize = 2 + 2 + QK_K / 64 + QK_K / 2;
const IQ2XXS_BLOCK_BYTES: usize = 2 + (QK_K / 8) * 2;
const IQ2XS_BLOCK_BYTES: usize = 2 + (QK_K / 8) * 2 + QK_K / 32;
const IQ2S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 32;
const IQ3XXS_BLOCK_BYTES: usize = 2 + 3 * (QK_K / 8);
const IQ3S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + QK_K / 64;
const IQ1S_BLOCK_BYTES: usize = 2 + QK_K / 8 + (QK_K / 32) * 2;
const IQ1M_BLOCK_BYTES: usize = QK_K / 8 + QK_K / 16 + QK_K / 32;

pub fn quantize_iq4_nl_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::iq4(src, None, QK4_NL, out);
}

pub fn quantize_iq4_xs_block(src: &[f32], out: &mut [u8]) {
    crate::kq_encode::iq4(src, None, QK_K, out);
}

macro_rules! block_quantize_iq {
    ($name:ident, $block_fn:path, $block_bytes:expr) => {
        pub fn $name(src: &[f32]) -> Result<Vec<u8>> {
            if !src.len().is_multiple_of(QK_K) {
                bail!(
                    "{}: n={} not divisible by {QK_K}",
                    stringify!($name),
                    src.len()
                );
            }
            let nb = src.len() / QK_K;
            let blk = $block_bytes;
            let mut out = vec![0u8; nb * blk];
            out.par_chunks_mut(blk)
                .zip(src.par_chunks(QK_K))
                .for_each(|(ob, sb)| $block_fn(sb, ob));
            Ok(out)
        }
    };
}

macro_rules! block_quantize_iq4 {
    ($name:ident, $block_fn:ident, $block_size:expr, $block_bytes:expr) => {
        pub fn $name(src: &[f32]) -> Result<Vec<u8>> {
            if !src.len().is_multiple_of($block_size) {
                bail!(
                    "{}: n={} not divisible by {}",
                    stringify!($name),
                    src.len(),
                    $block_size
                );
            }
            let nb = src.len() / $block_size;
            let blk = $block_bytes;
            let mut out = vec![0u8; nb * blk];
            out.par_chunks_mut(blk)
                .zip(src.par_chunks($block_size))
                .for_each(|(ob, sb)| $block_fn(sb, ob));
            Ok(out)
        }
    };
}

block_quantize_iq4!(
    quantize_iq4_nl,
    quantize_iq4_nl_block,
    QK4_NL,
    IQ4_NL_BLOCK_BYTES
);
block_quantize_iq4!(
    quantize_iq4_xs,
    quantize_iq4_xs_block,
    QK_K,
    IQ4XS_BLOCK_BYTES
);

block_quantize_iq!(
    quantize_iq2_xxs,
    crate::iq2_encode::quantize_iq2_xxs_block,
    IQ2XXS_BLOCK_BYTES
);
block_quantize_iq!(
    quantize_iq2_xs,
    crate::iq2_encode::quantize_iq2_xs_block,
    IQ2XS_BLOCK_BYTES
);
block_quantize_iq!(
    quantize_iq2_s,
    crate::iq2_encode::quantize_iq2_s_block,
    IQ2S_BLOCK_BYTES
);
block_quantize_iq!(
    quantize_iq3_xxs,
    crate::iq3_encode::quantize_iq3_xxs_block,
    IQ3XXS_BLOCK_BYTES
);
block_quantize_iq!(
    quantize_iq3_s,
    crate::iq3_encode::quantize_iq3_s_block,
    IQ3S_BLOCK_BYTES
);
block_quantize_iq!(
    quantize_iq1_s,
    crate::iq1_encode::quantize_iq1_s_block,
    IQ1S_BLOCK_BYTES
);
block_quantize_iq!(
    quantize_iq1_m,
    crate::iq1_encode::quantize_iq1_m_block,
    IQ1M_BLOCK_BYTES
);

/// Encode `src` (rows of `n_per_row`) as `dtype` with importance weights
/// `qw` (one per column, as an imatrix row, applied to every row) — what
/// `llama-quantize --imatrix` does, byte for byte. Types whose llama.cpp
/// encoder takes no weights (Q8_0, MXFP4, NVFP4, Q2_0, TQ*, floats) are
/// encoded as [`quantize`](fn@crate::quantize::quantize) does.
pub fn quantize_weighted(
    src: &[f32],
    dtype: crate::GgmlType,
    n_per_row: usize,
    qw: &[f32],
) -> Result<Vec<u8>> {
    use crate::GgmlType as T;
    use crate::kq_encode::{self as kq, Legacy};
    if n_per_row == 0 || !src.len().is_multiple_of(n_per_row) {
        bail!(
            "quantize_weighted: rows of {n_per_row} over {} values",
            src.len()
        );
    }
    if qw.len() != n_per_row {
        bail!(
            "quantize_weighted: {} weights for rows of {n_per_row}",
            qw.len()
        );
    }
    type BlockFn = fn(&[f32], Option<&[f32]>, &mut [u8]);
    let block: Option<(BlockFn, usize, usize)> = match dtype {
        T::IQ2XXS => Some((
            crate::iq2_encode::quantize_iq2_xxs_block_weighted,
            QK_K,
            IQ2XXS_BLOCK_BYTES,
        )),
        T::IQ2XS => Some((
            crate::iq2_encode::quantize_iq2_xs_block_weighted,
            QK_K,
            IQ2XS_BLOCK_BYTES,
        )),
        T::IQ2S => Some((
            crate::iq2_encode::quantize_iq2_s_block_weighted,
            QK_K,
            IQ2S_BLOCK_BYTES,
        )),
        T::IQ3XXS => Some((
            crate::iq3_encode::quantize_iq3_xxs_block_weighted,
            QK_K,
            IQ3XXS_BLOCK_BYTES,
        )),
        T::IQ3S => Some((
            crate::iq3_encode::quantize_iq3_s_block_weighted,
            QK_K,
            IQ3S_BLOCK_BYTES,
        )),
        T::IQ1S => Some((
            crate::iq1_encode::quantize_iq1_s_block_weighted,
            QK_K,
            IQ1S_BLOCK_BYTES,
        )),
        T::IQ1M => Some((
            crate::iq1_encode::quantize_iq1_m_block_weighted,
            QK_K,
            IQ1M_BLOCK_BYTES,
        )),
        T::Q2K => Some((kq::q2_k, QK_K, 84)),
        T::Q3K => Some((kq::q3_k, QK_K, 110)),
        T::Q4K => Some((kq::q4_k, QK_K, 144)),
        T::Q5K => Some((kq::q5_k, QK_K, 176)),
        T::Q6K => Some((kq::q6_k, QK_K, 210)),
        T::IQ4XS => Some((
            (|x, w, o| kq::iq4(x, w, QK_K, o)) as BlockFn,
            QK_K,
            IQ4XS_BLOCK_BYTES,
        )),
        T::IQ4NL => Some((
            (|x, w, o| kq::iq4(x, w, QK4_NL, o)) as BlockFn,
            QK4_NL,
            IQ4_NL_BLOCK_BYTES,
        )),
        _ => None,
    };
    if let Some((f, qk, blk)) = block {
        if !n_per_row.is_multiple_of(qk) {
            bail!("quantize_weighted: {dtype} needs rows of a multiple of {qk}, got {n_per_row}");
        }
        let per_row = n_per_row / qk;
        let mut out = vec![0u8; src.len() / qk * blk];
        out.par_chunks_mut(blk)
            .zip(src.par_chunks(qk))
            .enumerate()
            .for_each(|(b, (ob, sb))| {
                let c = (b % per_row) * qk;
                f(sb, Some(&qw[c..c + qk]), ob)
            });
        return Ok(out);
    }
    let legacy = match dtype {
        T::Q4_0 => Legacy::Q4_0,
        T::Q4_1 => Legacy::Q4_1,
        T::Q5_0 => Legacy::Q5_0,
        T::Q5_1 => Legacy::Q5_1,
        _ => return crate::quantize(src, dtype),
    };
    if !n_per_row.is_multiple_of(32) {
        bail!("quantize_weighted: {dtype} needs rows of a multiple of 32, got {n_per_row}");
    }
    let row_bytes = n_per_row / 32 * legacy.block_bytes();
    let mut out = vec![0u8; src.len() / n_per_row * row_bytes];
    out.par_chunks_mut(row_bytes)
        .zip(src.par_chunks(n_per_row))
        .for_each(|(o, x)| kq::legacy_row(legacy, x, qw, o));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq_dequant::{dequant_iq2_xxs, dequant_iq4_nl, dequant_iq4_xs};

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na == 0.0 || nb == 0.0 {
            1.0
        } else {
            dot / (na * nb)
        }
    }

    #[test]
    fn iq4_nl_roundtrip() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.05).sin()).collect();
        let q = quantize_iq4_nl(&x).unwrap();
        let out = dequant_iq4_nl(&q, 64).unwrap();
        assert!(cosine(&x, &out) > 0.98, "cos={}", cosine(&x, &out));
    }

    #[test]
    fn iq4_xs_roundtrip() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.04).cos()).collect();
        let q = quantize_iq4_xs(&x).unwrap();
        let out = dequant_iq4_xs(&q, 256).unwrap();
        assert!(cosine(&x, &out) > 0.95, "cos={}", cosine(&x, &out));
    }

    #[test]
    fn iq2_xxs_roundtrip_smoke() {
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.03).sin() * 0.5).collect();
        let q = quantize_iq2_xxs(&x).unwrap();
        let out = dequant_iq2_xxs(&q, 256).unwrap();
        assert!(cosine(&x, &out) > 0.83, "cos={}", cosine(&x, &out));
    }

    #[test]
    fn iq3_xxs_roundtrip_smoke() {
        use crate::iq_dequant::dequant_iq3_xxs;
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.025).cos() * 0.4).collect();
        let q = quantize_iq3_xxs(&x).unwrap();
        let out = dequant_iq3_xxs(&q, 256).unwrap();
        assert!(cosine(&x, &out) > 0.80, "cos={}", cosine(&x, &out));
    }

    #[test]
    fn iq1_m_roundtrip_smoke() {
        use crate::iq_dequant::dequant_iq1_m;
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.02).sin() * 0.3).collect();
        let q = quantize_iq1_m(&x).unwrap();
        let out = dequant_iq1_m(&q, 256).unwrap();
        assert!(cosine(&x, &out) > 0.75, "cos={}", cosine(&x, &out));
    }

    #[test]
    fn iq1_s_roundtrip_smoke() {
        use crate::iq_dequant::dequant_iq1_s;
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.02).sin() * 0.3).collect();
        let q = quantize_iq1_s(&x).unwrap();
        let out = dequant_iq1_s(&q, 256).unwrap();
        assert!(cosine(&x, &out) > 0.80, "cos={}", cosine(&x, &out));
    }
}
