// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IQ1_S / IQ1_M encoders — llama.cpp's `quantize_row_iq1_s_impl` and
//! `quantize_row_iq1_m_impl` (ggml, MIT) ported operation for operation.
//!
//! Each 32 (IQ1_S) or 16 (IQ1_M) values solve the 3-level (−1, 0, 1)
//! weighted least squares exactly: sort, prefix sums, every pair of split
//! points, both shifts of the levels by ±delta. llama.cpp sorts with an
//! unstable `qsort` on the value alone; this sorts ties by position, so rows
//! with repeated values may split them differently (same error).
//!
//! `qw = None` is all-ones for IQ1_S (which llama.cpp only runs with an
//! imatrix) and llama.cpp's no-imatrix weighting for IQ1_M.

use std::sync::OnceLock;

use crate::QK_K;
use crate::iq_encode_common::f16_bytes;
use crate::iq_grid_tables::{GridTables, nearest_int};
use crate::iq_grids::IQ1S_GRID;

const IQ1S_DELTA: f32 = 0.125;
const IQ1M_DELTA: f32 = 0.125;
const GROUP_MAX_EPS_IQ1_S: f32 = 1e-12;
const GROUP_MAX_EPS_IQ1_M: f32 = 1e-7;
const KMAP_SIZE: usize = 43692;

fn tables() -> &'static GridTables<8> {
    static T: OnceLock<GridTables<8>> = OnceLock::new();
    T.get_or_init(|| {
        // The dequant grid stores −1 / 0 / 1; levels 0 / 1 / 2.
        let bytes: Vec<[u8; 8]> = IQ1S_GRID
            .iter()
            .map(|e| e.to_le_bytes().map(|b| (b as i8 + 1) as u8))
            .collect();
        GridTables::build(&bytes, 2, KMAP_SIZE, 3)
    })
}

/// llama.cpp's `iq1_find_best_neighbour2`: the neighbour with the least
/// weighted error, levels mapped through `xg`.
fn best_neighbour2(
    t: &GridTables<8>,
    u: usize,
    xval: &[f32],
    weight: &[f32],
    scale: f32,
    xg: &[f32; 3],
    l: &mut [i8],
) -> usize {
    let mut best = f32::MAX;
    let mut gi = usize::MAX;
    for &j in t.neighbours_of(u) {
        let p = &t.pos[j as usize];
        let mut d2 = 0f32;
        for i in 0..8 {
            let q = xg[((p[i] - 1) / 2) as usize];
            let diff = scale * q - xval[i];
            d2 += weight[i] * diff * diff;
        }
        if d2 < best {
            best = d2;
            gi = j as usize;
        }
    }
    assert!(gi != usize::MAX, "iq1: no neighbour for {u}");
    for i in 0..8 {
        l[i] = (t.pos[gi][i] - 1) / 2;
    }
    gi
}

fn pack8(l: &[i8]) -> usize {
    (0..8).fold(0usize, |u, i| u | ((l[i] as usize) << (2 * i)))
}

/// Positions of `xb` sorted by value (ties by position).
fn order<const N: usize>(xb: &[f32]) -> [usize; N] {
    let mut idx: [usize; N] = std::array::from_fn(|i| i);
    idx.sort_by(|&a, &b| xb[a].partial_cmp(&xb[b]).unwrap().then(a.cmp(&b)));
    idx
}

/// Levels from the split points of the sorted order.
fn split<const N: usize>(idx: &[usize; N], i1: usize, i2: usize, l: &mut [i8; N]) {
    for (j, &i) in idx.iter().enumerate() {
        l[i] = if j < i1 {
            0
        } else if j < i2 {
            1
        } else {
            2
        };
    }
}

pub fn quantize_iq1_s_block(src: &[f32], out: &mut [u8]) {
    quantize_iq1_s_block_weighted(src, None, out)
}

pub fn quantize_iq1_s_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    // d | qs[QK_K/8] | qh u16[QK_K/32]
    const BS: usize = 32;
    const QS: usize = 2;
    const QH: usize = QS + QK_K / 8;
    const END: usize = QH + QK_K / 16;
    assert!(src.len() >= QK_K && out.len() >= END);
    let t = tables();
    let x_p = [-1.0 + IQ1S_DELTA, IQ1S_DELTA, 1.0 + IQ1S_DELTA];
    let x_m = [-1.0 - IQ1S_DELTA, -IQ1S_DELTA, 1.0 - IQ1S_DELTA];
    let xbl = &src[..QK_K];
    let mut scales = [0f32; QK_K / BS];
    let mut shifts = [1i8; QK_K / BS];
    let mut qh = [0u16; QK_K / BS];
    let mut weight = [0f32; BS];
    let mut l = [0i8; BS];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0 * sumx2 / QK_K as f32;
    out[..END].fill(0);

    for ib in 0..QK_K / BS {
        let xb = &xbl[BS * ib..BS * ib + BS];
        for i in 0..BS {
            let w = qw.map_or(1.0, |q| q[BS * ib + i]);
            weight[i] = w * (sigma2 + xb[i] * xb[i]).sqrt();
        }
        let max = xb.iter().fold(xb[0].abs(), |m, v| m.max(v.abs()));
        if max < GROUP_MAX_EPS_IQ1_S {
            scales[ib] = 0.0;
            shifts[ib] = 1;
            continue;
        }
        let idx = order::<BS>(xb);
        let (mut sumx, mut sumw) = ([0f32; BS + 1], [0f32; BS + 1]);
        for (j, &i) in idx.iter().enumerate() {
            sumx[j + 1] = sumx[j] + weight[i] * xb[i];
            sumw[j + 1] = sumw[j] + weight[i];
        }
        let mut best_score = -f32::MAX;
        let mut scale = max;
        let (mut besti1, mut besti2, mut best_shift) = (usize::MAX, usize::MAX, 0i8);
        for i1 in 0..=BS {
            for i2 in i1..=BS {
                for (xs, shift) in [(&x_p, 1i8), (&x_m, -1i8)] {
                    let sumqx = (sumx[i1] - sumx[0]) * xs[0]
                        + (sumx[i2] - sumx[i1]) * xs[1]
                        + (sumx[BS] - sumx[i2]) * xs[2];
                    let sumq2 = (sumw[i1] - sumw[0]) * xs[0] * xs[0]
                        + (sumw[i2] - sumw[i1]) * xs[1] * xs[1]
                        + (sumw[BS] - sumw[i2]) * xs[2] * xs[2];
                    if sumq2 > 0.0 && sumqx * sumqx > best_score * sumq2 {
                        scale = sumqx / sumq2;
                        best_score = scale * sumqx;
                        besti1 = i1;
                        besti2 = i2;
                        best_shift = shift;
                    }
                }
            }
        }
        if besti1 == usize::MAX || best_shift == 0 {
            scales[ib] = 0.0;
            shifts[ib] = 1;
            continue;
        }
        split(&idx, besti1, besti2, &mut l);
        if scale < 0.0 {
            for v in &mut l {
                *v = 2 - *v;
            }
            scale = -scale;
            best_shift = -best_shift;
        }
        let xx = if best_shift == 1 { &x_p } else { &x_m };
        let mut index = [0usize; BS / 8];
        let mut all_on_grid = true;
        for k in 0..BS / 8 {
            let r = 8 * k..8 * k + 8;
            let u = pack8(&l[r.clone()]);
            index[k] = match t.map[u] {
                g if g >= 0 => g as usize,
                _ => {
                    all_on_grid = false;
                    best_neighbour2(
                        t,
                        u,
                        &xb[r.clone()],
                        &weight[r.clone()],
                        scale,
                        xx,
                        &mut l[r],
                    )
                }
            };
        }
        if !all_on_grid {
            let (mut sumqx, mut sumq2) = (0f32, 0f32);
            for k in 0..BS / 8 {
                let p = &t.pos[index[k]];
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[((p[j] - 1) / 2) as usize];
                    sumqx += w * q * xb[8 * k + j];
                    sumq2 += w * q * q;
                }
            }
            if sumqx > 0.0 && sumq2 > 0.0 {
                scale = sumqx / sumq2;
            }
        }
        let mut h = 0u16;
        for k in 0..BS / 8 {
            out[QS + (BS / 8) * ib + k] = (index[k] & 255) as u8;
            h |= ((index[k] >> 8) as u16) << (3 * k);
        }
        qh[ib] = h;
        scales[ib] = scale;
        shifts[ib] = best_shift;
        max_scale = max_scale.max(scale);
    }
    if max_scale != 0.0 {
        let d = max_scale / 15.0;
        out[0..2].copy_from_slice(&f16_bytes(d * 1.125));
        let id = 1.0 / d;
        for ib in 0..QK_K / BS {
            let mut lv = nearest_int(0.5 * (id * scales[ib] - 1.0)).clamp(0, 7) as u16;
            if shifts[ib] == -1 {
                lv |= 8;
            }
            qh[ib] |= lv << 12;
        }
    }
    for (ib, h) in qh.iter().enumerate() {
        out[QH + 2 * ib..QH + 2 * ib + 2].copy_from_slice(&h.to_le_bytes());
    }
}

pub fn quantize_iq1_m_block(src: &[f32], out: &mut [u8]) {
    quantize_iq1_m_block_weighted(src, None, out)
}

pub fn quantize_iq1_m_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    // qs[QK_K/8] | qh[QK_K/16] | scales u16[QK_K/64] (3-bit scales + f16 d nibbles)
    const BS: usize = 16;
    const QS: usize = 0;
    const QH: usize = QK_K / 8;
    const SC: usize = QH + QK_K / 16;
    const END: usize = SC + QK_K / 32;
    assert!(src.len() >= QK_K && out.len() >= END);
    let t = tables();
    let x_p = [-1.0 + IQ1M_DELTA, IQ1M_DELTA, 1.0 + IQ1M_DELTA];
    let x_m = [-1.0 - IQ1M_DELTA, -IQ1M_DELTA, 1.0 - IQ1M_DELTA];
    const MASKS: [u8; 4] = [0x00, 0x80, 0x08, 0x88];
    let xbl = &src[..QK_K];
    let mut scales = [0f32; QK_K / BS];
    let mut shifts = [0usize; QK_K / BS];
    let mut weight = [0f32; BS];
    let mut l = [0i8; BS];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0 * sumx2 / QK_K as f32;
    out[..END].fill(0);
    let weights = |ib: usize, xb: &[f32], weight: &mut [f32; BS]| match qw {
        Some(q) => {
            for i in 0..BS {
                weight[i] = q[BS * ib + i] * (sigma2 + xb[i] * xb[i]).sqrt();
            }
        }
        None => {
            for i in 0..BS {
                weight[i] = xb[i] * xb[i];
            }
        }
    };
    // Group k of sub-block with sign pattern `s` uses x_p or x_m.
    let shift_of = |s: usize, k: usize| -> &[f32; 3] {
        let plus = if k == 0 { s < 2 } else { s.is_multiple_of(2) };
        if plus { &x_p } else { &x_m }
    };

    for ib in 0..QK_K / BS {
        let xb = &xbl[BS * ib..BS * ib + BS];
        weights(ib, xb, &mut weight);
        let max = xb.iter().fold(xb[0].abs(), |m, v| m.max(v.abs()));
        if max < GROUP_MAX_EPS_IQ1_M {
            scales[ib] = 0.0;
            shifts[ib] = 0;
            continue;
        }
        let idx = order::<BS>(xb);
        let mut px = [[0f32; BS + 1]; 2];
        let mut pw = [[0f32; BS + 1]; 2];
        for (j, &i) in idx.iter().enumerate() {
            let h = if i < BS / 2 { 0 } else { 1 };
            px[h][j + 1] = px[h][j] + weight[i] * xb[i];
            px[1 - h][j + 1] = px[1 - h][j];
            pw[h][j + 1] = pw[h][j] + weight[i];
            pw[1 - h][j + 1] = pw[1 - h][j];
        }
        let txs = [px[0][BS], px[1][BS]];
        let tws = [pw[0][BS], pw[1][BS]];
        let (p2, m2) = (x_p[2], x_m[2]);
        let cp1 = x_p[0] * x_p[0] - x_p[1] * x_p[1];
        let cp2 = x_p[1] * x_p[1] - x_p[2] * x_p[2];
        let cm1 = x_m[0] * x_m[0] - x_m[1] * x_m[1];
        let cm2 = x_m[1] * x_m[1] - x_m[2] * x_m[2];
        let mut best_score = -f32::MAX;
        let mut scale = max;
        let (mut besti1, mut besti2, mut best_k) = (usize::MAX, usize::MAX, usize::MAX);
        for i1 in 0..=BS {
            for i2 in i1..=BS {
                let (mut qx_p, mut qx_m, mut q2_p, mut q2_m) =
                    ([0f32; 2], [0f32; 2], [0f32; 2], [0f32; 2]);
                for h in 0..2 {
                    let sx = px[h][i1] + px[h][i2];
                    qx_p[h] = txs[h] * p2 - sx;
                    qx_m[h] = txs[h] * m2 - sx;
                    q2_p[h] = tws[h] * p2 * p2 + pw[h][i1] * cp1 + pw[h][i2] * cp2;
                    q2_m[h] = tws[h] * m2 * m2 + pw[h][i1] * cm1 + pw[h][i2] * cm2;
                }
                let sumqx = [
                    qx_p[0] + qx_p[1],
                    qx_p[0] + qx_m[1],
                    qx_m[0] + qx_p[1],
                    qx_m[0] + qx_m[1],
                ];
                let sumq2 = [
                    q2_p[0] + q2_p[1],
                    q2_p[0] + q2_m[1],
                    q2_m[0] + q2_p[1],
                    q2_m[0] + q2_m[1],
                ];
                for k in 0..4 {
                    if sumq2[k] > 0.0 && sumqx[k] * sumqx[k] > best_score * sumq2[k] {
                        scale = sumqx[k] / sumq2[k];
                        best_score = scale * sumqx[k];
                        besti1 = i1;
                        besti2 = i2;
                        best_k = k;
                    }
                }
            }
        }
        if besti1 == usize::MAX || best_k == usize::MAX {
            scales[ib] = 0.0;
            shifts[ib] = 0;
            continue;
        }
        split(&idx, besti1, besti2, &mut l);
        if scale < 0.0 {
            for v in &mut l {
                *v = 2 - *v;
            }
            scale = -scale;
            best_k = 3 - best_k;
        }
        let mut index = [0usize; 2];
        let mut all_on_grid = true;
        for k in 0..2 {
            let r = 8 * k..8 * k + 8;
            let u = pack8(&l[r.clone()]);
            index[k] = match t.map[u] {
                g if g >= 0 => g as usize,
                _ => {
                    all_on_grid = false;
                    let xx = shift_of(best_k, k);
                    best_neighbour2(
                        t,
                        u,
                        &xb[r.clone()],
                        &weight[r.clone()],
                        scale,
                        xx,
                        &mut l[r],
                    )
                }
            };
        }
        if !all_on_grid {
            let (mut sumqx, mut sumq2) = (0f32, 0f32);
            for k in 0..2 {
                let xx = shift_of(best_k, k);
                let p = &t.pos[index[k]];
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[((p[j] - 1) / 2) as usize];
                    sumqx += w * q * xb[8 * k + j];
                    sumq2 += w * q * q;
                }
            }
            if sumqx > 0.0 && sumq2 > 0.0 {
                scale = sumqx / sumq2;
            }
        }
        out[QS + 2 * ib] = (index[0] & 255) as u8;
        out[QS + 2 * ib + 1] = (index[1] & 255) as u8;
        out[QH + ib] = ((index[0] >> 8) | ((index[1] >> 8) << 4)) as u8;
        scales[ib] = scale;
        shifts[ib] = best_k;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return;
    }
    let mut sc = [0u16; QK_K / 64];
    let mut d = max_scale / 15.0;
    let id = 1.0 / d;
    let (mut sumqx, mut sumq2) = (0f32, 0f32);
    for ib in 0..QK_K / BS {
        let lv = nearest_int(0.5 * (id * scales[ib] - 1.0)).clamp(0, 7);
        sc[ib / 4] |= (lv as u16) << (3 * (ib % 4));
        out[QH + ib] |= MASKS[shifts[ib]];
        let xb = &xbl[BS * ib..BS * ib + BS];
        weights(ib, xb, &mut weight);
        let qh = out[QH + ib] as usize;
        for k in 0..2 {
            let xx = shift_of(shifts[ib], k);
            let g = out[QS + 2 * ib + k] as usize + ((qh << (8 - 4 * k)) & 0x700);
            let p = &t.pos[g];
            for j in 0..8 {
                let w = weight[8 * k + j];
                let q = xx[((p[j] - 1) / 2) as usize] * (2 * lv + 1) as f32;
                sumqx += w * q * xb[8 * k + j];
                sumq2 += w * q * q;
            }
        }
    }
    if sumq2 > 0.0 {
        d = sumqx / sumq2;
    }
    let s = half::f16::from_f32(d * 1.1125).to_bits();
    sc[0] |= (s & 0x000f) << 12;
    sc[1] |= (s & 0x00f0) << 8;
    sc[2] |= (s & 0x0f00) << 4;
    sc[3] |= s & 0xf000;
    for (i, v) in sc.iter().enumerate() {
        out[SC + 2 * i..SC + 2 * i + 2].copy_from_slice(&v.to_le_bytes());
    }
}
