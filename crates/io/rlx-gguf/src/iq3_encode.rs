// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! IQ3_XXS / IQ3_S encoders — llama.cpp's `quantize_row_iq3_xxs_impl` and
//! `quantize_row_iq3_s_impl` (ggml, MIT) ported operation for operation, so
//! the bytes match llama.cpp's (built without FMA contraction) for the same
//! importance weights. `qw = None` is llama.cpp's no-imatrix weighting.

use std::sync::OnceLock;

use crate::QK_K;
use crate::iq_encode_common::f16_bytes;
use crate::iq_grid_tables::{GridTables, nearest_int};
use crate::iq_grids::{IQ3S_GRID, IQ3XXS_GRID};

const K_MAX_Q: i32 = 8;
const GROUP_MAX_EPS_IQ3_XXS: f32 = 1e-8;
/// Packed index of 4 levels in `0..=7` (3 bits each).
const KMAP_SIZE: usize = 4096;

fn tables(raw: &[u32], nwant: usize) -> GridTables<4> {
    let bytes: Vec<[u8; 4]> = raw.iter().map(|e| e.to_le_bytes()).collect();
    GridTables::build(&bytes, 3, KMAP_SIZE, nwant)
}

fn xxs_tables() -> &'static GridTables<4> {
    static T: OnceLock<GridTables<4>> = OnceLock::new();
    T.get_or_init(|| tables(&IQ3XXS_GRID, 2))
}

fn s_tables() -> &'static GridTables<4> {
    static T: OnceLock<GridTables<4>> = OnceLock::new();
    T.get_or_init(|| tables(&IQ3S_GRID, 3))
}

fn pack4(l: &[i8]) -> usize {
    (0..4).fold(0usize, |u, i| u | ((l[i] as usize) << (3 * i)))
}

fn levels4(id: f32, xval: &[f32], l: &mut [i8]) {
    for i in 0..4 {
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

fn on_grid_or_neighbour(
    t: &GridTables<4>,
    xval: &[f32],
    waux: &[f32],
    scale: f32,
    l: &mut [i8],
) -> (usize, bool) {
    let u = pack4(l);
    match t.map[u] {
        g if g >= 0 => (g as usize, true),
        _ => (t.best_neighbour(u, xval, waux, scale, l), false),
    }
}

/// One 32-value sub-block's search: `steps` (`is` in `-steps..=steps`),
/// `refine_all` = IQ3_S re-reads every group in the refinement, IQ3_XXS only
/// the off-grid ones. Returns the scale, levels in `l`.
#[allow(clippy::too_many_arguments)]
fn search32(
    t: &GridTables<4>,
    xval: &[f32; 32],
    weight: &[f32; 32],
    waux: &[f32; 32],
    max: f32,
    steps: i32,
    start_on_grid: bool,
    refine_all: bool,
    l: &mut [i8; 32],
) -> f32 {
    let mut laux = [0i8; 32];
    let mut on_grid = [start_on_grid; 8];
    let mut on_grid_aux = [true; 8];
    let mut best = 0f32;
    let mut scale = max / (2 * K_MAX_Q - 1) as f32;
    for is in -steps..=steps {
        let id = ((2 * K_MAX_Q - 1) as f32 + is as f32 * 0.2) / max;
        let this_scale = 1.0 / id;
        for k in 0..8 {
            let r = 4 * k..4 * k + 4;
            levels4(id, &xval[r.clone()], &mut laux[r.clone()]);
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
        for k in 0..8 {
            if on_grid[k] && !refine_all {
                continue;
            }
            let r = 4 * k..4 * k + 4;
            let mut lk = [0i8; 4];
            levels4(id, &xval[r.clone()], &mut lk);
            let u = pack4(&lk);
            let g = match t.map[u] {
                g if g >= 0 => g as usize,
                _ => t.best_neighbour(
                    u,
                    &xval[r.clone()],
                    &waux[r.clone()],
                    scale,
                    &mut l[r.clone()],
                ),
            };
            for i in 0..4 {
                l[4 * k + i] = (t.pos[g][i] - 1) / 2;
            }
        }
        let (sumqx, sumq2) = sums(weight, xval, l);
        if sumq2 > 0.0 {
            scale = sumqx / sumq2;
        }
    }
    scale
}

/// Weights and sign-stripped magnitudes of one 32-value sub-block.
fn prepare(
    xb: &[f32],
    qw: Option<&[f32]>,
    sigma2: f32,
    weight: &mut [f32; 32],
    waux: &mut [f32; 32],
) {
    match qw {
        Some(qw) => {
            for i in 0..32 {
                weight[i] = qw[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            }
        }
        None => {
            for i in 0..32 {
                weight[i] = xb[i] * xb[i];
            }
        }
    }
    for i in 0..32 {
        waux[i] = weight[i].sqrt();
    }
}

pub fn quantize_iq3_xxs_block(src: &[f32], out: &mut [u8]) {
    quantize_iq3_xxs_block_weighted(src, None, out)
}

pub fn quantize_iq3_xxs_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    // d | qs[QK_K/4] grid indices | QK_K/32 × u32 (4 × 7-bit signs | scale << 28)
    const QS: usize = 2;
    const SS: usize = QS + QK_K / 4;
    const END: usize = SS + QK_K / 8;
    assert!(src.len() >= QK_K && out.len() >= END);
    let t = xxs_tables();
    let xbl = &src[..QK_K];
    let mut scales = [0f32; QK_K / 32];
    let mut signs_scales = [0u32; QK_K / 32];
    let (mut weight, mut xval, mut waux) = ([0f32; 32], [0f32; 32], [0f32; 32]);
    let mut l = [0i8; 32];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0 * sumx2 / QK_K as f32;
    out[..END].fill(0);

    for ib in 0..QK_K / 32 {
        let xb = &xbl[32 * ib..32 * ib + 32];
        prepare(
            xb,
            qw.map(|w| &w[32 * ib..32 * ib + 32]),
            sigma2,
            &mut weight,
            &mut waux,
        );
        let mut block_signs = [0u8; 4];
        for k in 0..4 {
            let mut nflip = 0;
            let mut s = 0u8;
            for i in 0..8 {
                let v = xb[8 * k + i];
                if v >= 0.0 {
                    xval[8 * k + i] = v;
                } else {
                    xval[8 * k + i] = -v;
                    nflip += 1;
                    s |= 1 << i;
                }
            }
            if nflip % 2 == 1 {
                let mut imin = 0;
                let mut min = weight[8 * k] * xb[8 * k] * xb[8 * k];
                for i in 1..8 {
                    let ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                    if ax < min {
                        min = ax;
                        imin = i;
                    }
                }
                xval[8 * k + imin] = -xval[8 * k + imin];
                s ^= 1 << imin;
            }
            block_signs[k] = s & 127;
        }
        let max = xval.iter().copied().fold(xval[0], f32::max);
        l.fill(0);
        if max < GROUP_MAX_EPS_IQ3_XXS {
            scales[ib] = 0.0;
            continue;
        }
        let mut scale = search32(t, &xval, &weight, &waux, max, 15, true, false, &mut l);
        if scale < 0.0 {
            scale = -scale;
            for s in &mut block_signs {
                *s = !*s & 127;
            }
        }
        for k in 0..8 {
            let g = t.map[pack4(&l[4 * k..4 * k + 4])];
            assert!(g >= 0, "iq3_xxs: levels off the grid");
            out[QS + 8 * ib + k] = g as u8;
        }
        signs_scales[ib] = block_signs[0] as u32
            | (block_signs[1] as u32) << 7
            | (block_signs[2] as u32) << 14
            | (block_signs[3] as u32) << 21;
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        out[..END].fill(0);
        return;
    }
    let d = max_scale / 31.0;
    out[0..2].copy_from_slice(&f16_bytes(d * 1.0125));
    let id = 1.0 / d;
    for ib in 0..QK_K / 32 {
        let n = nearest_int(0.5 * (id * scales[ib] - 1.0)).clamp(0, 15) as u32;
        signs_scales[ib] |= n << 28;
        out[SS + 4 * ib..SS + 4 * ib + 4].copy_from_slice(&signs_scales[ib].to_le_bytes());
    }
}

pub fn quantize_iq3_s_block(src: &[f32], out: &mut [u8]) {
    quantize_iq3_s_block_weighted(src, None, out)
}

pub fn quantize_iq3_s_block_weighted(src: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    // d | qs[QK_K/4] | qh[QK_K/32] | signs[QK_K/8] | scales[QK_K/64]
    const QS: usize = 2;
    const QH: usize = QS + QK_K / 4;
    const SIGNS: usize = QH + QK_K / 32;
    const SC: usize = SIGNS + QK_K / 8;
    const END: usize = SC + QK_K / 64;
    assert!(src.len() >= QK_K && out.len() >= END);
    let t = s_tables();
    let xbl = &src[..QK_K];
    let mut scales = [0f32; QK_K / 32];
    let (mut weight, mut xval, mut waux) = ([0f32; 32], [0f32; 32], [0f32; 32]);
    let mut l = [0i8; 32];
    let mut max_scale = 0f32;
    let mut sumx2 = 0f32;
    for &v in xbl {
        sumx2 += v * v;
    }
    let sigma2 = 2.0 * sumx2 / QK_K as f32;
    out[..END].fill(0);

    for ib in 0..QK_K / 32 {
        let xb = &xbl[32 * ib..32 * ib + 32];
        prepare(
            xb,
            qw.map(|w| &w[32 * ib..32 * ib + 32]),
            sigma2,
            &mut weight,
            &mut waux,
        );
        let mut block_signs = [0u8; 4];
        for k in 0..4 {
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
        if max == 0.0 {
            scales[ib] = 0.0;
            continue;
        }
        let mut scale = search32(t, &xval, &weight, &waux, max, 9, false, true, &mut l);
        if scale < 0.0 {
            scale = -scale;
            for s in &mut block_signs {
                *s = !*s;
            }
        }
        for k in 0..8 {
            let g = t.map[pack4(&l[4 * k..4 * k + 4])];
            assert!(g >= 0, "iq3_s: levels off the grid");
            let g = g as usize;
            out[QS + 8 * ib + k] = (g & 255) as u8;
            out[QH + (8 * ib + k) / 8] |= ((g >> 8) << ((8 * ib + k) % 8)) as u8;
        }
        out[SIGNS + 4 * ib..SIGNS + 4 * ib + 4].copy_from_slice(&block_signs);
        scales[ib] = scale;
        max_scale = max_scale.max(scale);
    }
    if max_scale == 0.0 {
        return;
    }
    let d = max_scale / 31.0;
    out[0..2].copy_from_slice(&f16_bytes(d * 1.033));
    let id = 1.0 / d;
    for ib in (0..QK_K / 32).step_by(2) {
        let l1 = nearest_int(0.5 * (id * scales[ib] - 1.0)).clamp(0, 15) as u8;
        let l2 = nearest_int(0.5 * (id * scales[ib + 1] - 1.0)).clamp(0, 15) as u8;
        out[SC + ib / 2] = l1 | (l2 << 4);
    }
}
