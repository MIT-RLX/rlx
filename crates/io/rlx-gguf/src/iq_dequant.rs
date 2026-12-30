// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IQ-family dequant kernels — `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`,
//! `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`.
//!
//! These formats compress sub-byte weights via grid lookup. The grid
//! tables ([`crate::iq_grids`]) are taken verbatim from llama.cpp's
//! `ggml-common.h`. The dequant routines below transliterate the
//! reference `dequantize_row_iq*` functions in `ggml-quants.c`; each
//! `u64`/`u32` grid entry is a packed 8-byte (or 4-byte) i8 vector
//! interpreted by viewing the integer in little-endian byte order.

use anyhow::{Result, bail};

use crate::iq_grids::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL,
};
use crate::{QK_K, read_f16_le};

/// IQ1S / IQ1M nudge constant — matches `IQ1S_DELTA` / `IQ1M_DELTA` in
/// llama.cpp.
const IQ1S_DELTA: f32 = 0.125;

/// 32-element block size for `IQ4_NL`.
pub const QK4_NL: usize = 32;

const IQ4_NL_BLOCK_BYTES: usize = 2 + QK4_NL / 2; // 18
const IQ4XS_BLOCK_BYTES: usize = 2 + 2 + QK_K / 64 + QK_K / 2; // 136
const IQ2XXS_BLOCK_BYTES: usize = 2 + (QK_K / 8) * 2; // 66
const IQ2XS_BLOCK_BYTES: usize = 2 + (QK_K / 8) * 2 + QK_K / 32; // 74
const IQ2S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 32; // 82
const IQ3XXS_BLOCK_BYTES: usize = 2 + 3 * (QK_K / 8); // 98
const IQ3S_N_SCALE: usize = QK_K / 64; // 4
const IQ3S_BLOCK_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + IQ3S_N_SCALE; // 110
const IQ1S_BLOCK_BYTES: usize = 2 + QK_K / 8 + (QK_K / 32) * 2; // 50
const IQ1M_BLOCK_BYTES: usize = QK_K / 8 + QK_K / 16 + QK_K / 32; // 56

// ─── byte-count helpers ─────────────────────────────────────────────

pub fn iq4_nl_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK4_NL) {
        return None;
    }
    Some((n / QK4_NL) * IQ4_NL_BLOCK_BYTES)
}

pub fn iq4_xs_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ4XS_BLOCK_BYTES)
}

pub fn iq2_xxs_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ2XXS_BLOCK_BYTES)
}

pub fn iq2_xs_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ2XS_BLOCK_BYTES)
}

pub fn iq2_s_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ2S_BLOCK_BYTES)
}

pub fn iq3_xxs_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ3XXS_BLOCK_BYTES)
}

pub fn iq3_s_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ3S_BLOCK_BYTES)
}

pub fn iq1_s_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ1S_BLOCK_BYTES)
}

pub fn iq1_m_bytes(n: usize) -> Option<usize> {
    if !n.is_multiple_of(QK_K) {
        return None;
    }
    Some((n / QK_K) * IQ1M_BLOCK_BYTES)
}

// ─── shared helpers ─────────────────────────────────────────────────

/// Eight values of a grid entry (packed i8), scaled; a set bit of `signs`
/// negates its value.
#[inline(always)]
fn signed8(dst: &mut [f32], grid: u64, signs: u8, scale: f32) {
    let grid = grid.to_le_bytes();
    for (j, (d, g)) in dst.iter_mut().zip(grid).enumerate() {
        let sign = (u32::from(signs) >> j & 1) << 31;
        *d = f32::from_bits((scale * f32::from(g as i8)).to_bits() ^ sign);
    }
}

/// Eight values of a grid entry (packed i8), shifted and scaled.
#[inline(always)]
fn shifted8(dst: &mut [f32], grid: u64, delta: f32, scale: f32) {
    for (d, g) in dst.iter_mut().zip(grid.to_le_bytes()) {
        *d = scale * (f32::from(g as i8) + delta);
    }
}

#[inline(always)]
fn u32_pair(first: u32, second: u32) -> u64 {
    u64::from(first) | u64::from(second) << 32
}

#[inline]
fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

// ─── IQ4_NL ──────────────────────────────────────────────────────────

#[inline(always)]
fn iq4_nl(block: &[u8], dst: &mut [f32; QK4_NL]) {
    let d = read_f16_le(&block[0..2]);
    let qs = &block[2..2 + QK4_NL / 2];
    for j in 0..QK4_NL / 2 {
        dst[j] = d * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
        dst[j + QK4_NL / 2] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
    }
}

// ─── IQ4_XS ──────────────────────────────────────────────────────────

#[inline(always)]
fn iq4_xs(block: &[u8], dst: &mut [f32; QK_K]) {
    let scales_l_len = QK_K / 64; // 4
    let d = read_f16_le(&block[0..2]);
    let scales_h = read_u16_le(&block[2..4]);
    let scales_l = &block[4..4 + scales_l_len];
    let qs = &block[4 + scales_l_len..IQ4XS_BLOCK_BYTES];
    let mut y = 0usize;
    let mut qs_off = 0usize;
    for ib in 0..QK_K / 32 {
        let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
        let hi = ((scales_h >> (2 * ib)) & 0x3) as u8;
        let ls = (lo as i32) | ((hi as i32) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let b = qs[qs_off + j];
            dst[y + j] = dl * KVALUES_IQ4NL[(b & 0xF) as usize] as f32;
            dst[y + j + 16] = dl * KVALUES_IQ4NL[(b >> 4) as usize] as f32;
        }
        y += 32;
        qs_off += 16;
    }
}

// ─── IQ2_XXS ─────────────────────────────────────────────────────────

#[inline(always)]
fn iq2_xxs(block: &[u8], dst: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let qs = &block[2..IQ2XXS_BLOCK_BYTES]; // 64 bytes
    let mut y = 0usize;
    for ib32 in 0..QK_K / 32 {
        let base = 8 * ib32;
        let aux32_0 = read_u32_le(&qs[base..base + 4]);
        let aux32_1 = read_u32_le(&qs[base + 4..base + 8]);
        let aux8 = aux32_0.to_le_bytes();
        let db = d * (0.5 + (aux32_1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid_idx = aux8[l] as usize;
            let grid = IQ2XXS_GRID[grid_idx];
            let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
            signed8(&mut dst[y..y + 8], grid, signs, db);
            y += 8;
        }
    }
}

// ─── IQ2_XS ──────────────────────────────────────────────────────────

#[inline(always)]
fn iq2_xs(block: &[u8], dst: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let qs_off = 2;
    let qs = &block[qs_off..qs_off + (QK_K / 8) * 2]; // 64 bytes
    let scales = &block[qs_off + (QK_K / 8) * 2..IQ2XS_BLOCK_BYTES];
    let mut y = 0usize;
    for ib32 in 0..QK_K / 32 {
        let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
        let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
        for l in 0..4 {
            let pos = (4 * ib32 + l) * 2;
            let q = read_u16_le(&qs[pos..pos + 2]);
            let grid = IQ2XS_GRID[(q & 511) as usize];
            let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
            let dl = if l / 2 == 0 { db0 } else { db1 };
            signed8(&mut dst[y..y + 8], grid, signs, dl);
            y += 8;
        }
    }
}

// ─── IQ2_S ───────────────────────────────────────────────────────────
//
// Block layout: f16 d (2) | qs[QK_K/4 = 64] | qh[QK_K/32 = 8] |
// scales[QK_K/32 = 8]. qs is split internally: the first QK_K/8 = 32
// bytes hold grid indices; the next 32 bytes hold sign masks (one byte
// per 8-element group).

#[inline(always)]
fn iq2_s(block: &[u8], dst: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let qs_off = 2;
    let qs = &block[qs_off..qs_off + QK_K / 4]; // 64
    let qh = &block[qs_off + QK_K / 4..qs_off + QK_K / 4 + QK_K / 32]; // 8
    let scales = &block[qs_off + QK_K / 4 + QK_K / 32..qs_off + QK_K / 4 + QK_K / 32 + QK_K / 32];
    let mut y = 0usize;
    let mut qs_idx = 0usize;
    let mut signs_idx = QK_K / 8; // 32, into qs
    for ib32 in 0..QK_K / 32 {
        let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
        let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
        for l in 0..4 {
            let dl = if l / 2 == 0 { db0 } else { db1 };
            let q = qs[qs_idx + l] as u16;
            let qh_b = qh[ib32] as u16;
            let idx = (q | ((qh_b << (8 - 2 * l)) & 0x300)) as usize;
            let grid = IQ2S_GRID[idx];
            let sign = qs[signs_idx + l];
            signed8(&mut dst[y..y + 8], grid, sign, dl);
            y += 8;
        }
        qs_idx += 4;
        signs_idx += 4;
    }
}

// ─── IQ3_XXS ─────────────────────────────────────────────────────────

#[inline(always)]
fn iq3_xxs(block: &[u8], dst: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let qs = &block[2..2 + QK_K / 4]; // 64
    let sas = &block[2 + QK_K / 4..IQ3XXS_BLOCK_BYTES]; // 32
    let mut y = 0usize;
    let mut qs_idx = 0usize;
    for ib32 in 0..QK_K / 32 {
        let aux32 = read_u32_le(&sas[4 * ib32..4 * ib32 + 4]);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[qs[qs_idx + 2 * l] as usize];
            let g2 = IQ3XXS_GRID[qs[qs_idx + 2 * l + 1] as usize];
            signed8(&mut dst[y..y + 8], u32_pair(g1, g2), signs, db);
            y += 8;
        }
        qs_idx += 8;
    }
}

// ─── IQ3_S ───────────────────────────────────────────────────────────

#[inline(always)]
fn iq3_s(block: &[u8], dst: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let qs_off = 2;
    let qs = &block[qs_off..qs_off + QK_K / 4]; // 64
    let qh = &block[qs_off + QK_K / 4..qs_off + QK_K / 4 + QK_K / 32]; // 8
    let signs = &block[qs_off + QK_K / 4 + QK_K / 32..qs_off + QK_K / 4 + QK_K / 32 + QK_K / 8]; // 32
    let scales = &block[qs_off + QK_K / 4 + QK_K / 32 + QK_K / 8..IQ3S_BLOCK_BYTES];
    let mut y = 0usize;
    let mut qs_walk = 0usize;
    let mut signs_walk = 0usize;
    let mut qh_walk = 0usize;
    for ib32 in (0..QK_K / 32).step_by(2) {
        let db1 = d * (1.0 + 2.0 * (scales[ib32 / 2] & 0xF) as f32);
        let db2 = d * (1.0 + 2.0 * (scales[ib32 / 2] >> 4) as f32);
        for l in 0..4 {
            let g1 = IQ3S_GRID
                [(qs[qs_walk + 2 * l] as usize) | (((qh[qh_walk] as usize) << (8 - 2 * l)) & 256)];
            let g2 = IQ3S_GRID[(qs[qs_walk + 2 * l + 1] as usize)
                | (((qh[qh_walk] as usize) << (7 - 2 * l)) & 256)];
            let sign = signs[signs_walk + l];
            signed8(&mut dst[y..y + 8], u32_pair(g1, g2), sign, db1);
            y += 8;
        }
        qs_walk += 8;
        signs_walk += 4;
        for l in 0..4 {
            let g1 = IQ3S_GRID[(qs[qs_walk + 2 * l] as usize)
                | (((qh[qh_walk + 1] as usize) << (8 - 2 * l)) & 256)];
            let g2 = IQ3S_GRID[(qs[qs_walk + 2 * l + 1] as usize)
                | (((qh[qh_walk + 1] as usize) << (7 - 2 * l)) & 256)];
            let sign = signs[signs_walk + l];
            signed8(&mut dst[y..y + 8], u32_pair(g1, g2), sign, db2);
            y += 8;
        }
        qs_walk += 8;
        signs_walk += 4;
        qh_walk += 2;
    }
}

// ─── IQ1_S ───────────────────────────────────────────────────────────

#[inline(always)]
fn iq1_s(block: &[u8], dst: &mut [f32; QK_K]) {
    let d = read_f16_le(&block[0..2]);
    let qs = &block[2..2 + QK_K / 8]; // 32
    let qh_bytes = &block[2 + QK_K / 8..IQ1S_BLOCK_BYTES]; // 16
    let mut y = 0usize;
    let mut qs_idx = 0usize;
    for ib in 0..QK_K / 32 {
        let qh = read_u16_le(&qh_bytes[2 * ib..2 * ib + 2]);
        let dl = d * (2.0 * ((qh >> 12) & 7) as f32 + 1.0);
        let delta = if qh & 0x8000 != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let idx = (qs[qs_idx + l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
            let grid = IQ1S_GRID[idx];
            shifted8(&mut dst[y..y + 8], grid, delta, dl);
            y += 8;
        }
        qs_idx += 4;
    }
}

// ─── IQ1_M ───────────────────────────────────────────────────────────

#[inline(always)]
fn iq1_m(block: &[u8], dst: &mut [f32; QK_K]) {
    let qs = &block[0..QK_K / 8]; // 32
    let qh = &block[QK_K / 8..QK_K / 8 + QK_K / 16]; // 16
    let scales_bytes = &block[QK_K / 8 + QK_K / 16..IQ1M_BLOCK_BYTES]; // 8
    let sc: [u16; 4] = [
        read_u16_le(&scales_bytes[0..2]),
        read_u16_le(&scales_bytes[2..4]),
        read_u16_le(&scales_bytes[4..6]),
        read_u16_le(&scales_bytes[6..8]),
    ];
    let scale_u16 =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    let d = half::f16::from_le_bytes(scale_u16.to_le_bytes()).to_f32();
    let mut y = 0usize;
    let mut qs_walk = 0usize;
    let mut qh_walk = 0usize;
    for ib in 0..QK_K / 32 {
        let dl1 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) as f32 + 1.0);
        let dl2 = d * (2.0 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) as f32 + 1.0);
        let idx0 = qs[qs_walk] as u16 | ((qh[qh_walk] as u16) << 8 & 0x700);
        let idx1 = qs[qs_walk + 1] as u16 | ((qh[qh_walk] as u16) << 4 & 0x700);
        let idx2 = qs[qs_walk + 2] as u16 | ((qh[qh_walk + 1] as u16) << 8 & 0x700);
        let idx3 = qs[qs_walk + 3] as u16 | ((qh[qh_walk + 1] as u16) << 4 & 0x700);
        let deltas = [
            if qh[qh_walk] & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh[qh_walk] & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh[qh_walk + 1] & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if qh[qh_walk + 1] & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
        ];
        let groups = [
            (idx0, deltas[0], dl1),
            (idx1, deltas[1], dl1),
            (idx2, deltas[2], dl2),
            (idx3, deltas[3], dl2),
        ];
        for (idx, delta, dl) in groups.iter() {
            let grid = IQ1S_GRID[*idx as usize];
            shifted8(&mut dst[y..y + 8], grid, *delta, *dl);
            y += 8;
        }
        qs_walk += 4;
        qh_walk += 2;
    }
}

macro_rules! iq_decoders {
    ($($tensor:ident, $block:ident, $body:ident, $bytes:ident, $elems:ident, $name:literal;)+) => {$(
        #[doc = concat!("One ", $name, " block into `out`, without allocating.")]
        #[inline]
        pub fn $block(block: &[u8], out: &mut [f32; $elems]) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                /// The same arithmetic, compiled for wider registers.
                #[target_feature(enable = "avx2")]
                fn avx2(block: &[u8], out: &mut [f32; $elems]) {
                    $body(block, out)
                }
                // SAFETY: the feature was just detected.
                return unsafe { avx2(block, out) };
            }
            $body(block, out)
        }

        #[doc = concat!("`n` values of ", $name, " blocks.")]
        pub fn $tensor(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
            if !n.is_multiple_of($elems) {
                bail!("{}: n={n} not divisible by {}", $name, $elems);
            }
            let want = n / $elems * $bytes;
            if bytes.len() != want {
                bail!("{}: expected {want} bytes, got {}", $name, bytes.len());
            }
            let mut out = vec![0f32; n];
            for (block, out) in bytes.chunks_exact($bytes).zip(out.as_chunks_mut().0) {
                $block(block, out);
            }
            Ok(out)
        }
    )+};
}

iq_decoders! {
    dequant_iq4_nl, dequant_iq4_nl_block, iq4_nl, IQ4_NL_BLOCK_BYTES, QK4_NL, "IQ4_NL";
    dequant_iq4_xs, dequant_iq4_xs_block, iq4_xs, IQ4XS_BLOCK_BYTES, QK_K, "IQ4_XS";
    dequant_iq2_xxs, dequant_iq2_xxs_block, iq2_xxs, IQ2XXS_BLOCK_BYTES, QK_K, "IQ2_XXS";
    dequant_iq2_xs, dequant_iq2_xs_block, iq2_xs, IQ2XS_BLOCK_BYTES, QK_K, "IQ2_XS";
    dequant_iq2_s, dequant_iq2_s_block, iq2_s, IQ2S_BLOCK_BYTES, QK_K, "IQ2_S";
    dequant_iq3_xxs, dequant_iq3_xxs_block, iq3_xxs, IQ3XXS_BLOCK_BYTES, QK_K, "IQ3_XXS";
    dequant_iq3_s, dequant_iq3_s_block, iq3_s, IQ3S_BLOCK_BYTES, QK_K, "IQ3_S";
    dequant_iq1_s, dequant_iq1_s_block, iq1_s, IQ1S_BLOCK_BYTES, QK_K, "IQ1_S";
    dequant_iq1_m, dequant_iq1_m_block, iq1_m, IQ1M_BLOCK_BYTES, QK_K, "IQ1_M";
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The version for wide registers gives the same bits as the plain one.
    #[test]
    fn blocks_are_the_same_with_wide_registers() {
        let mut state = 1u64;
        let mut byte = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        };
        macro_rules! check {
            ($($block:ident, $body:ident, $bytes:ident, $elems:ident;)+) => {$(
                for _ in 0..500 {
                    let block: Vec<u8> = (0..$bytes).map(|_| byte()).collect();
                    let (mut a, mut b) = ([0f32; $elems], [0f32; $elems]);
                    $block(&block, &mut a);
                    $body(&block, &mut b);
                    // A random scale can be infinite, and infinity times 0 has no fixed sign.
                    let same = |(a, b): (&f32, &f32)| {
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
                    };
                    assert!(a.iter().zip(&b).all(same), stringify!($block));
                }
            )+};
        }
        check! {
            dequant_iq4_nl_block, iq4_nl, IQ4_NL_BLOCK_BYTES, QK4_NL;
            dequant_iq4_xs_block, iq4_xs, IQ4XS_BLOCK_BYTES, QK_K;
            dequant_iq2_xxs_block, iq2_xxs, IQ2XXS_BLOCK_BYTES, QK_K;
            dequant_iq2_xs_block, iq2_xs, IQ2XS_BLOCK_BYTES, QK_K;
            dequant_iq2_s_block, iq2_s, IQ2S_BLOCK_BYTES, QK_K;
            dequant_iq3_xxs_block, iq3_xxs, IQ3XXS_BLOCK_BYTES, QK_K;
            dequant_iq3_s_block, iq3_s, IQ3S_BLOCK_BYTES, QK_K;
            dequant_iq1_s_block, iq1_s, IQ1S_BLOCK_BYTES, QK_K;
            dequant_iq1_m_block, iq1_m, IQ1M_BLOCK_BYTES, QK_K;
        }
    }

    #[test]
    fn iq4_nl_unity_recovers_kvalues() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        for i in 0..16u8 {
            bytes.push(i);
        }
        let out = dequant_iq4_nl(&bytes, QK4_NL).unwrap();
        // Low nibbles → first half: kvalues_iq4nl[i]. High nibble = 0 → second half: kvalues_iq4nl[0].
        for i in 0..16 {
            assert!((out[i] - KVALUES_IQ4NL[i] as f32).abs() < 1e-5);
            assert!((out[i + 16] - KVALUES_IQ4NL[0] as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn iq4_xs_zero_block_is_zero() {
        let bytes = vec![0u8; IQ4XS_BLOCK_BYTES];
        let out = dequant_iq4_xs(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq2_xxs_zero_block_is_zero() {
        let bytes = vec![0u8; IQ2XXS_BLOCK_BYTES];
        let out = dequant_iq2_xxs(&bytes, QK_K).unwrap();
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq2_xs_zero_block_is_zero() {
        let bytes = vec![0u8; IQ2XS_BLOCK_BYTES];
        let out = dequant_iq2_xs(&bytes, QK_K).unwrap();
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq2_s_zero_block_is_zero() {
        let bytes = vec![0u8; IQ2S_BLOCK_BYTES];
        let out = dequant_iq2_s(&bytes, QK_K).unwrap();
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq3_xxs_zero_block_is_zero() {
        let bytes = vec![0u8; IQ3XXS_BLOCK_BYTES];
        let out = dequant_iq3_xxs(&bytes, QK_K).unwrap();
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq3_s_zero_block_is_zero() {
        let bytes = vec![0u8; IQ3S_BLOCK_BYTES];
        let out = dequant_iq3_s(&bytes, QK_K).unwrap();
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq1_s_zero_block_is_zero() {
        let bytes = vec![0u8; IQ1S_BLOCK_BYTES];
        let out = dequant_iq1_s(&bytes, QK_K).unwrap();
        for v in out {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn iq1_m_zero_block_is_finite() {
        let bytes = vec![0u8; IQ1M_BLOCK_BYTES];
        let out = dequant_iq1_m(&bytes, QK_K).unwrap();
        for v in out {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn rejects_bad_byte_count() {
        assert!(dequant_iq4_nl(&[0u8; 10], QK4_NL).is_err());
        assert!(dequant_iq4_xs(&[0u8; 10], QK_K).is_err());
        assert!(dequant_iq2_xxs(&[0u8; 10], QK_K).is_err());
        assert!(dequant_iq1_s(&[0u8; 10], QK_K).is_err());
    }
}
