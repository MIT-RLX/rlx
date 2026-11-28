// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IQ2_XXS / IQ2_XS / IQ2_S encoders — llama.cpp's `quantize_row_iq2_*_impl`
//! (ggml, MIT) ported operation for operation, so the bytes match llama.cpp's
//! (built without FMA contraction) for the same importance weights.
//!
//! `qw` are importance weights for the block's 256 values (an imatrix row);
//! `None` = all ones for IQ2_XXS / IQ2_XS, which llama.cpp only runs with
//! weights, and llama.cpp's no-imatrix weighting for IQ2_S.

use std::sync::OnceLock;

use crate::QK_K;
use crate::iq_encode_common::f16_bytes;
use crate::iq_grid_tables::{GridTables, make_qp_quants, nearest_int};
use crate::iq_grids::{IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID};

const K_MAX_Q: i32 = 3;
const GROUP_MAX_EPS: f32 = 1e-15;
const GROUP_MAX_EPS_IQ2_S: f32 = 1e-8;
/// Packed index of 8 levels in `0..=2` (2 bits each) stays below this.
const KMAP_SIZE: usize = 43692;

fn tables(raw: &[u64], nwant: usize) -> GridTables<8> {
    let bytes: Vec<[u8; 8]> = raw.iter().map(|e| e.to_le_bytes()).collect();
    GridTables::build(&bytes, 2, KMAP_SIZE, nwant)
}

fn xxs_tables() -> &'static GridTables<8> {
    static T: OnceLock<GridTables<8>> = OnceLock::new();
    T.get_or_init(|| tables(&IQ2XXS_GRID, 2))
}

fn xs_tables() -> &'static GridTables<8> {
    static T: OnceLock<GridTables<8>> = OnceLock::new();
    T.get_or_init(|| tables(&IQ2XS_GRID, 2))
}

fn s_tables() -> &'static GridTables<8> {
    static T: OnceLock<GridTables<8>> = OnceLock::new();
    T.get_or_init(|| tables(&IQ2S_GRID, 1))
}

const ONES: [f32; QK_K] = [1.0; QK_K];

/// Signs of 8 values into `xval` (magnitudes) and a 7-bit sign byte with
/// even parity: an odd count flips the least important value.
fn signs_even(xb: &[f32], weight: &[f32], xval: &mut [f32]) -> u8 {
    let mut nflip = 0;
    let mut s = 0u8;
    for i in 0..8 {
        if xb[i] >= 0.0 {
            xval[i] = xb[i];
        } else {
            xval[i] = -xb[i];
            nflip += 1;
            s |= 1 << i;
        }
    }
    if nflip % 2 == 1 {
        let mut imin = 0;
        let mut min = weight[0] * xb[0] * xb[0];
        for i in 1..8 {
            let ax = weight[i] * xb[i] * xb[i];
            if ax < min {
                min = ax;
                imin = i;
            }
        }
        xval[imin] = -xval[imin];
        s ^= 1 << imin;
    }
    s & 127
}

/// Packed 2-bit index of 8 levels.
fn pack8(l: &[i8]) -> usize {
    (0..8).fold(0usize, |u, i| u | ((l[i] as usize) << (2 * i)))
}

/// Levels of `xval` at inverse scale `id`, clamped to `0..K_MAX_Q`.
fn levels8(id: f32, xval: &[f32], l: &mut [i8]) {
    for i in 0..8 {
        l[i] = nearest_int(0.5 * (id * xval[i] - 1.0)).clamp(0, K_MAX_Q - 1) as i8;
    }
}

fn sums(weight: &[f32], xval: &[f32], l: &[i8]) -> (f32, f32) {
    let (mut sumqx, mut sumq2) = (0f32, 0f32);
    for i in 0..weight.len() {
        let w = weight[i];
        let q = (2 * l[i] as i32 + 1) as f32;
        sumqx += w * xval[i] * q;
        sumq2 += w * q * q;
    }
    (sumqx, sumq2)
}

/// Grid index of 8 levels, or the best neighbour (written back to `l`).
fn on_grid_or_neighbour(
    t: &GridTables<8>,
    xval: &[f32],
    waux: &[f32],
    scale: f32,
    l: &mut [i8],
) -> (usize, bool) {
    let u = pack8(l);
    match t.map[u] {
        g if g >= 0 => (g as usize, true),
        _ => (t.best_neighbour(u, xval, waux, scale, l), false),
    }
}

/// The scale of each sub-block in 4 bits against the block's `d`.
fn scale_nibble(id: f32, scale: f32) -> u8 {
    nearest_int(0.5 * (id * scale - 1.0)).clamp(0, 15) as u8
}

pub fn quantize_iq2_xxs_block(src: &[f32], out: &mut [u8]) {
    quantize_iq2_xxs_block_weighted(src, None, out)
}

pub fn quantize_iq2_xxs_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    assert!(src.len() >= QK_K && out.len() >= 2 + QK_K / 4);
    let t = xxs_tables();
    let qw = qw.unwrap_or(&ONES);
    let xbl = &src[..QK_K];
    let mut q2 = [0u32; 2 * (QK_K / 32)];
    let mut scales = [0f32; QK_K / 32];
    let (mut weight, mut xval, mut waux) = ([0f32; 32], [0f32; 32], [0f32; 32]);
    let (mut l, mut laux) = ([0i8; 32], [0i8; 32]);
    let mut block_signs = [0u8; 4];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = sumx2 / QK_K as f32;

    for ib in 0..QK_K / 32 {
        let xb = &xbl[32 * ib..32 * ib + 32];
        let w = &qw[32 * ib..32 * ib + 32];
        for i in 0..32 {
            weight[i] = w[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            waux[i] = weight[i].sqrt();
        }
        for k in 0..4 {
            let r = 8 * k..8 * k + 8;
            block_signs[k] = signs_even(&xb[r.clone()], &weight[r.clone()], &mut xval[r]);
        }
        let max = xval.iter().copied().fold(xval[0], f32::max);
        if max < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            l.fill(0);
            continue;
        }
        let mut scale = make_qp_quants(K_MAX_Q + 1, &xval, &mut l, &weight);
        let eff_max = scale * K_MAX_Q as f32;
        if eff_max <= 0.0 {
            scales[ib] = 0.0;
            l.fill(0);
            continue;
        }
        let mut best = 0f32;
        for is in -6..=6 {
            let id = ((2 * K_MAX_Q - 1) as f32 + is as f32 * 0.1) / eff_max;
            let this_scale = 1.0 / id;
            for k in 0..4 {
                let r = 8 * k..8 * k + 8;
                levels8(id, &xval[r.clone()], &mut laux[r.clone()]);
                on_grid_or_neighbour(
                    t,
                    &xval[r.clone()],
                    &waux[r.clone()],
                    this_scale,
                    &mut laux[r],
                );
            }
            let (sumqx, sumq2) = sums(&weight, &xval, &laux);
            if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                scale = sumqx / sumq2;
                best = scale * sumqx;
                l = laux;
            }
        }
        if scale > 0.0 {
            let id = 1.0 / scale;
            for k in 0..4 {
                let r = 8 * k..8 * k + 8;
                levels8(id, &xval[r.clone()], &mut l[r.clone()]);
                let (g, _) = on_grid_or_neighbour(
                    t,
                    &xval[r.clone()],
                    &waux[r.clone()],
                    scale,
                    &mut l[r.clone()],
                );
                for i in 0..8 {
                    l[8 * k + i] = (t.pos[g][i] - 1) / 2;
                }
            }
            let (sumqx, sumq2) = sums(&weight, &xval, &l);
            if sumq2 > 0.0 {
                scale = sumqx / sumq2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            for s in &mut block_signs {
                *s = !*s & 127;
            }
        }
        for k in 0..4 {
            let g = t.map[pack8(&l[8 * k..8 * k + 8])];
            assert!(g >= 0, "iq2_xxs: levels off the grid");
            q2[2 * ib] |= (g as u32) << (8 * k);
            q2[2 * ib + 1] |= (block_signs[k] as u32) << (7 * k);
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }

    out[..2 + QK_K / 4].fill(0);
    if max_scale == 0.0 {
        return;
    }
    let d = max_scale / 31.0;
    out[0..2].copy_from_slice(&f16_bytes(d));
    let id = 1.0 / d;
    for ib in 0..QK_K / 32 {
        q2[2 * ib + 1] |= (scale_nibble(id, scales[ib]) as u32) << 28;
    }
    for (i, v) in q2.iter().enumerate() {
        out[2 + 4 * i..6 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
}

/// Shared search of IQ2_XS / IQ2_S over one 16-value sub-block; returns the
/// scale, levels in `l`.
fn search16(
    t: &GridTables<8>,
    xval: &[f32; 16],
    weight: &[f32; 16],
    waux: &[f32; 16],
    max: f32,
    l: &mut [i8; 16],
) -> f32 {
    let mut laux = [0i8; 16];
    let mut on_grid = [true; 2];
    let mut on_grid_aux = [true; 2];
    let mut best = 0f32;
    let mut scale = max / (2 * K_MAX_Q - 1) as f32;
    for is in -9..=9 {
        let id = ((2 * K_MAX_Q - 1) as f32 + is as f32 * 0.1) / max;
        let this_scale = 1.0 / id;
        for k in 0..2 {
            let r = 8 * k..8 * k + 8;
            levels8(id, &xval[r.clone()], &mut laux[r.clone()]);
            on_grid_aux[k] = on_grid_or_neighbour(
                t,
                &xval[r.clone()],
                &waux[r.clone()],
                this_scale,
                &mut laux[r],
            )
            .1;
        }
        let (sumqx, sumq2) = sums(weight, xval, &laux);
        if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
            scale = sumqx / sumq2;
            best = scale * sumqx;
            *l = laux;
            on_grid = on_grid_aux;
        }
    }
    if on_grid.iter().any(|&g| !g) && scale > 0.0 {
        let id = 1.0 / scale;
        for k in 0..2 {
            if on_grid[k] {
                continue;
            }
            let r = 8 * k..8 * k + 8;
            levels8(id, &xval[r.clone()], &mut l[r.clone()]);
            on_grid_or_neighbour(t, &xval[r.clone()], &waux[r.clone()], scale, &mut l[r]);
        }
        let (sumqx, sumq2) = sums(weight, xval, l);
        if sumq2 > 0.0 {
            scale = sumqx / sumq2;
        }
    }
    scale
}

pub fn quantize_iq2_xs_block(src: &[f32], out: &mut [u8]) {
    quantize_iq2_xs_block_weighted(src, None, out)
}

pub fn quantize_iq2_xs_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    const SC: usize = 2 + QK_K / 4;
    assert!(src.len() >= QK_K && out.len() >= SC + QK_K / 32);
    let t = xs_tables();
    let qw = qw.unwrap_or(&ONES);
    let xbl = &src[..QK_K];
    let mut q2 = [0u16; 2 * (QK_K / 16)];
    let mut scales = [0f32; QK_K / 16];
    let (mut weight, mut xval, mut waux) = ([0f32; 16], [0f32; 16], [0f32; 16]);
    let mut l = [0i8; 16];
    let mut block_signs = [0u8; 2];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = sumx2 / QK_K as f32;
    out[..SC + QK_K / 32].fill(0);

    for ib in 0..QK_K / 16 {
        let xb = &xbl[16 * ib..16 * ib + 16];
        let w = &qw[16 * ib..16 * ib + 16];
        for i in 0..16 {
            weight[i] = w[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            waux[i] = weight[i].sqrt();
        }
        for k in 0..2 {
            let r = 8 * k..8 * k + 8;
            block_signs[k] = signs_even(&xb[r.clone()], &weight[r.clone()], &mut xval[r]);
        }
        let max = xval.iter().copied().fold(xval[0], f32::max);
        l.fill(0);
        if max < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            continue;
        }
        let mut scale = search16(t, &xval, &weight, &waux, max, &mut l);
        if scale < 0.0 {
            scale = -scale;
            for s in &mut block_signs {
                *s = !*s & 127;
            }
        }
        for k in 0..2 {
            let g = t.map[pack8(&l[8 * k..8 * k + 8])];
            assert!(g >= 0, "iq2_xs: levels off the grid");
            q2[2 * ib + k] = g as u16 | ((block_signs[k] as u16) << 9);
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return;
    }
    let d = max_scale / 31.0;
    out[0..2].copy_from_slice(&f16_bytes(d));
    let id = 1.0 / d;
    for ib in 0..QK_K / 16 {
        let n = scale_nibble(id, scales[ib]);
        out[SC + ib / 2] |= if ib % 2 == 0 { n } else { n << 4 };
    }
    for (i, v) in q2.iter().enumerate() {
        out[2 + 2 * i..4 + 2 * i].copy_from_slice(&v.to_le_bytes());
    }
}

pub fn quantize_iq2_s_block(src: &[f32], out: &mut [u8]) {
    quantize_iq2_s_block_weighted(src, None, out)
}

pub fn quantize_iq2_s_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    // d | qs[QK_K/8] grid low bytes | qs[QK_K/8] signs | qh[QK_K/32] | scales[QK_K/32]
    const QS: usize = 2;
    const SIGNS: usize = QS + QK_K / 8;
    const QH: usize = QS + QK_K / 4;
    const SC: usize = QH + QK_K / 32;
    assert!(src.len() >= QK_K && out.len() >= SC + QK_K / 32);
    let t = s_tables();
    let xbl = &src[..QK_K];
    let mut scales = [0f32; QK_K / 16];
    let (mut weight, mut xval, mut waux) = ([0f32; 16], [0f32; 16], [0f32; 16]);
    let mut l = [0i8; 16];
    let mut block_signs = [0u8; 2];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0 * sumx2 / QK_K as f32;
    out[..SC + QK_K / 32].fill(0);

    for ib in 0..QK_K / 16 {
        let xb = &xbl[16 * ib..16 * ib + 16];
        match qw {
            Some(qw) => {
                for i in 0..16 {
                    weight[i] = qw[16 * ib + i] * (sigma2 + xb[i] * xb[i]).sqrt();
                }
            }
            None => {
                for i in 0..16 {
                    weight[i] = 0.25 * sigma2 + xb[i] * xb[i];
                }
            }
        }
        for i in 0..16 {
            waux[i] = weight[i].sqrt();
        }
        for k in 0..2 {
            let mut s = 0u8;
            for i in 0..8 {
                let v = xb[8 * k + i];
                if v >= 0.0 {
                    xval[8 * k + i] = v;
                } else {
                    xval[8 * k + i] = -v;
                    s |= 1 << i;
                }
            }
            block_signs[k] = s;
        }
        let max = xval.iter().copied().fold(xval[0], f32::max);
        l.fill(0);
        if max < GROUP_MAX_EPS_IQ2_S {
            scales[ib] = 0.0;
            continue;
        }
        let mut scale = search16(t, &xval, &weight, &waux, max, &mut l);
        if scale < 0.0 {
            scale = -scale;
            for s in &mut block_signs {
                *s = !*s;
            }
        }
        for k in 0..2 {
            let g = t.map[pack8(&l[8 * k..8 * k + 8])];
            assert!(g >= 0, "iq2_s: levels off the grid");
            let i8 = 2 * ib + k;
            out[QS + i8] = (g & 255) as u8;
            out[QH + i8 / 4] |= ((g >> 8) << (2 * (i8 % 4))) as u8;
            out[SIGNS + i8] = block_signs[k];
        }
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return;
    }
    let d = max_scale / 31.0;
    out[0..2].copy_from_slice(&f16_bytes(d * 0.9875));
    let id = 1.0 / d;
    for ib in 0..QK_K / 16 {
        let n = scale_nibble(id, scales[ib]);
        out[SC + ib / 2] |= if ib % 2 == 0 { n } else { n << 4 };
    }
}
