// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! K-quant (Q2_K–Q6_K), legacy (Q4_0/Q4_1/Q5_0/Q5_1) and IQ4 (IQ4_NL/IQ4_XS)
//! encoders — llama.cpp's `quantize_row_*_ref` / `quantize_row_*_impl` (ggml,
//! MIT) ported operation for operation, so the bytes match llama.cpp's (built
//! without FMA contraction): `qw = None` is `quantize_<type>` without an
//! imatrix, `Some` with one (`qw` = the block's importance weights).
//!
//! The legacy codes' weighted path normalizes by the whole row
//! ([`legacy_row`]), as llama.cpp does.

use crate::QK_K;
use crate::iq_grid_tables::{make_qp_quants, nearest_int};
use crate::iq_grids::KVALUES_IQ4NL;

const GROUP_MAX_EPS: f32 = 1e-15;

fn f16_bytes(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_le_bytes()
}

/// The value a f16 field stores for `x`.
fn f16_round(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

/// ggml's `make_qx_quants`: symmetric levels `0..2·nmax` (stored offset by
/// `nmax`), scale returned.
fn make_qx_quants(nmax: i32, x: &[f32], l: &mut [i8], rmse_type: i32, qw: Option<&[f32]>) -> f32 {
    let n = x.len();
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l[..n].fill(0);
        return 0.0;
    }
    let mut iscale = -(nmax as f32) / max;
    if rmse_type == 0 {
        for i in 0..n {
            let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            l[i] = (nmax + li) as i8;
        }
        return 1.0 / iscale;
    }
    let (rmse, early) = if rmse_type < 0 {
        (-rmse_type, true)
    } else {
        (rmse_type, false)
    };
    let w_of = |i: usize| -> f32 {
        match qw {
            Some(q) => q[i],
            None => match rmse {
                1 => x[i] * x[i],
                2 => 1.0,
                3 => x[i].abs(),
                _ => x[i].abs().sqrt(),
            },
        }
    };
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for i in 0..n {
        let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (li + nmax) as i8;
        let w = w_of(i);
        sumlx += w * x[i] * li as f32;
        suml2 += w * li as f32 * li as f32;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    if early {
        return if suml2 > 0.0 {
            0.5 * (scale + 1.0 / iscale)
        } else {
            1.0 / iscale
        };
    }
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(nmax as f32 + 0.1 * is as f32) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..n {
            let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            let w = w_of(i);
            sumlx += w * x[i] * li as f32;
            suml2 += w * li as f32 * li as f32;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..n {
                let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
                l[i] = (nmax + li) as i8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

/// ggml's `make_q3_quants`.
fn make_q3_quants(nmax: i32, x: &[f32], l: &mut [i8], do_rmse: bool) -> f32 {
    let n = x.len();
    let (mut max, mut amax) = (0f32, 0f32);
    for &v in x {
        let ax = v.abs();
        if ax > amax {
            amax = ax;
            max = v;
        }
    }
    if amax < GROUP_MAX_EPS {
        l[..n].fill(0);
        return 0.0;
    }
    let iscale = -(nmax as f32) / max;
    if do_rmse {
        let (mut sumlx, mut suml2) = (0f32, 0f32);
        for i in 0..n {
            let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
            l[i] = li as i8;
            let w = x[i] * x[i];
            sumlx += w * x[i] * li as f32;
            suml2 += w * li as f32 * li as f32;
        }
        for _ in 0..5 {
            let mut changed = 0;
            for i in 0..n {
                let w = x[i] * x[i];
                let li = l[i] as i32;
                let mut slx = sumlx - w * x[i] * li as f32;
                if slx > 0.0 {
                    let mut sl2 = suml2 - w * li as f32 * li as f32;
                    let new_l = nearest_int(x[i] * sl2 / slx).clamp(-nmax, nmax - 1);
                    if new_l != li {
                        slx += w * x[i] * new_l as f32;
                        sl2 += w * new_l as f32 * new_l as f32;
                        if sl2 > 0.0 && slx * slx * suml2 > sumlx * sumlx * sl2 {
                            l[i] = new_l as i8;
                            sumlx = slx;
                            suml2 = sl2;
                            changed += 1;
                        }
                    }
                }
            }
            if changed == 0 {
                break;
            }
        }
        for v in l[..n].iter_mut() {
            *v += nmax as i8;
        }
        return if suml2 > 0.0 { sumlx / suml2 } else { 0.0 };
    }
    for i in 0..n {
        let li = nearest_int(iscale * x[i]).clamp(-nmax, nmax - 1);
        l[i] = (li + nmax) as i8;
    }
    1.0 / iscale
}

/// ggml's `make_qkx2_quants`: asymmetric levels `0..=nmax`; returns
/// `(scale, the_min)` (`the_min` positive, subtracted at decode).
#[allow(clippy::too_many_arguments)]
fn make_qkx2_quants(
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
) -> (f32, f32) {
    let n = x.len();
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l[..n].fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0f32;
    for i in 0..n {
        let li = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = li as u8;
        let mut diff = scale * l[i] as f32 + min - x[i];
        diff = if use_mad { diff.abs() } else { diff * diff };
        best_error += weights[i] * diff;
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..n {
            let li = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = li as u8;
            let w = weights[i];
            sum_l += w * li as f32;
            sum_l2 += w * li as f32 * li as f32;
            sum_xl += w * li as f32 * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0f32;
            for i in 0..n {
                let mut diff = this_scale * laux[i] as f32 + this_min - x[i];
                diff = if use_mad { diff.abs() } else { diff * diff };
                cur_error += weights[i] * diff;
            }
            if cur_error < best_error {
                l[..n].copy_from_slice(&laux[..n]);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// ggml's `make_qkx3_quants` (`weights = None` weighs by `x²`).
#[allow(clippy::too_many_arguments)]
fn make_qkx3_quants(
    nmax: i32,
    x: &[f32],
    weights: Option<&[f32]>,
    l: &mut [u8],
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
) -> (f32, f32) {
    let n = x.len();
    let w_of = |i: usize| weights.map_or(x[i] * x[i], |w| w[i]);
    let (mut min, mut max) = (x[0], x[0]);
    let mut sum_w = w_of(0);
    let mut sum_x = sum_w * x[0];
    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = w_of(i);
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max <= min {
        l[..n].fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_mad = 0f32;
    for i in 0..n {
        let li = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = li as u8;
        let mut diff = scale * l[i] as f32 + min - x[i];
        diff = if use_mad { diff.abs() } else { diff * diff };
        best_mad += w_of(i) * diff;
    }
    if nstep < 1 {
        return (scale, -min);
    }
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..n {
            let v = iscale * (x[i] - min);
            let li = if v > 0.0 {
                nearest_int(v.min(nmax as f32))
            } else {
                0
            };
            laux[i] = li as u8;
            let w = w_of(i);
            sum_l += w * li as f32;
            sum_l2 += w * li as f32 * li as f32;
            sum_xl += w * li as f32 * x[i];
        }
        let d = sum_w * sum_l2 - sum_l * sum_l;
        if d > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / d;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / d;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut mad = 0f32;
            for i in 0..n {
                let mut diff = this_scale * laux[i] as f32 + this_min - x[i];
                diff = if use_mad { diff.abs() } else { diff * diff };
                mad += w_of(i) * diff;
            }
            if mad < best_mad {
                l[..n].copy_from_slice(&laux[..n]);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Pack 2-bit levels of a 256-value block as Q2_K / Q3_K store them.
fn pack2(l: &[u8], qs: &mut [u8]) {
    for j in (0..QK_K).step_by(128) {
        for i in 0..32 {
            qs[j / 4 + i] =
                l[j + i] | (l[j + i + 32] << 2) | (l[j + i + 64] << 4) | (l[j + i + 96] << 6);
        }
    }
}

/// Q2_K: `scales[16] | qs[64] | d | dmin` (84 bytes).
pub(crate) fn q2_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    let x = &x[..QK_K];
    let mut l = [0u8; QK_K];
    let mut laux = [0u8; 16];
    let mut mins = [0f32; QK_K / 16];
    let mut scales = [0f32; QK_K / 16];
    let (sc, qs) = out[..84].split_at_mut(16);
    let (qs, dd) = qs.split_at_mut(64);
    let (d, dmin);
    match qw {
        None => {
            let q4scale = 15f32;
            let mut weights = [0f32; 16];
            let (mut max_scale, mut max_min) = (0f32, 0f32);
            for j in 0..QK_K / 16 {
                let xs = &x[16 * j..16 * j + 16];
                for k in 0..16 {
                    weights[k] = xs[k].abs();
                }
                (scales[j], mins[j]) = make_qkx2_quants(
                    3,
                    xs,
                    &weights,
                    &mut l[16 * j..16 * j + 16],
                    &mut laux,
                    -0.5,
                    0.1,
                    15,
                    true,
                );
                if scales[j] > max_scale {
                    max_scale = scales[j];
                }
                if mins[j] > max_min {
                    max_min = mins[j];
                }
            }
            if max_scale > 0.0 {
                let iscale = q4scale / max_scale;
                for j in 0..QK_K / 16 {
                    sc[j] = nearest_int(iscale * scales[j]) as u8;
                }
                dd[0..2].copy_from_slice(&f16_bytes(max_scale / q4scale));
            } else {
                sc.fill(0);
                dd[0..2].copy_from_slice(&f16_bytes(0.0));
            }
            if max_min > 0.0 {
                let iscale = q4scale / max_min;
                for j in 0..QK_K / 16 {
                    sc[j] |= (nearest_int(iscale * mins[j]) << 4) as u8;
                }
                dd[2..4].copy_from_slice(&f16_bytes(max_min / q4scale));
            } else {
                dd[2..4].copy_from_slice(&f16_bytes(0.0));
            }
            d = half::f16::from_le_bytes([dd[0], dd[1]]).to_f32();
            dmin = half::f16::from_le_bytes([dd[2], dd[3]]).to_f32();
        }
        Some(qw) => {
            let mut sw = [0f32; QK_K / 16];
            let mut weight = [0f32; 16];
            let mut sumx2 = 0f32;
            for &v in x {
                sumx2 += v * v;
            }
            let sigma2 = sumx2 / QK_K as f32;
            for j in 0..QK_K / 16 {
                let xs = &x[16 * j..16 * j + 16];
                for k in 0..16 {
                    weight[k] = qw[16 * j + k] * (sigma2 + xs[k] * xs[k]).sqrt();
                }
                for &w in &weight {
                    sw[j] += w;
                }
                (scales[j], mins[j]) = make_qkx3_quants(
                    3,
                    xs,
                    Some(&weight),
                    &mut l[16 * j..16 * j + 16],
                    &mut laux,
                    -0.9,
                    0.05,
                    36,
                    false,
                );
            }
            let (mut ls, mut lm) = ([0i8; QK_K / 16], [0i8; QK_K / 16]);
            let dm = make_qp_quants(15, &scales, &mut ls, &sw);
            let mm = make_qp_quants(15, &mins, &mut lm, &sw);
            dd[0..2].copy_from_slice(&f16_bytes(dm));
            dd[2..4].copy_from_slice(&f16_bytes(mm));
            d = f16_round(dm);
            dmin = f16_round(mm);
            for j in 0..QK_K / 16 {
                sc[j] = ls[j] as u8 | ((lm[j] as u8) << 4);
            }
        }
    }
    for j in 0..QK_K / 16 {
        let dj = d * (sc[j] & 0xF) as f32;
        if dj == 0.0 {
            continue;
        }
        let m = dmin * (sc[j] >> 4) as f32;
        for k in 0..16 {
            l[16 * j + k] = nearest_int((x[16 * j + k] + m) / dj).clamp(0, 3) as u8;
        }
    }
    pack2(&l, qs);
}

/// Q3_K: `hmask[32] | qs[64] | scales[12] | d` (110 bytes).
pub(crate) fn q3_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    let x = &x[..QK_K];
    let mut l = [0i8; QK_K];
    let mut scales = [0f32; QK_K / 16];
    let (hmask, rest) = out[..110].split_at_mut(32);
    let (qs, rest) = rest.split_at_mut(64);
    let (sc, dd) = rest.split_at_mut(12);
    sc.fill(0);
    let pack_scale = |sc: &mut [u8], j: usize, lv: i32| {
        if j < 8 {
            sc[j] = (lv & 0xF) as u8;
        } else {
            sc[j - 8] |= ((lv & 0xF) << 4) as u8;
        }
        sc[j % 4 + 8] |= ((lv >> 4) << (2 * (j / 4))) as u8;
    };
    match qw {
        None => {
            let (mut max_scale, mut amax) = (0f32, 0f32);
            for j in 0..QK_K / 16 {
                scales[j] = make_q3_quants(
                    4,
                    &x[16 * j..16 * j + 16],
                    &mut l[16 * j..16 * j + 16],
                    true,
                );
                let s = scales[j].abs();
                if s > amax {
                    amax = s;
                    max_scale = scales[j];
                }
            }
            if max_scale != 0.0 {
                let iscale = -32.0 / max_scale;
                for j in 0..QK_K / 16 {
                    let lv = (nearest_int(iscale * scales[j]) as i8).clamp(-32, 31) as i32 + 32;
                    pack_scale(sc, j, lv);
                }
                dd.copy_from_slice(&f16_bytes(1.0 / iscale));
            } else {
                dd.copy_from_slice(&f16_bytes(0.0));
            }
        }
        Some(qw) => {
            let mut weight = [0f32; 16];
            let mut sw = [0f32; QK_K / 16];
            let mut ls = [0i8; QK_K / 16];
            let mut sumx2 = 0f32;
            for &v in x {
                sumx2 += v * v;
            }
            let sigma2 = 2.0 * sumx2 / QK_K as f32;
            for j in 0..QK_K / 16 {
                let xs = &x[16 * j..16 * j + 16];
                for k in 0..16 {
                    weight[k] = qw[16 * j + k] * (sigma2 + xs[k] * xs[k]).sqrt();
                }
                let mut sumw = 0f32;
                for &w in &weight {
                    sumw += w;
                }
                sw[j] = sumw;
                scales[j] = make_qx_quants(4, xs, &mut l[16 * j..16 * j + 16], 1, Some(&weight));
            }
            let d_block = make_qx_quants(32, &scales, &mut ls, 1, Some(&sw));
            for j in 0..QK_K / 16 {
                pack_scale(sc, j, ls[j] as i32);
            }
            dd.copy_from_slice(&f16_bytes(d_block));
        }
    }
    let d_all = half::f16::from_le_bytes([dd[0], dd[1]]).to_f32();
    for j in 0..QK_K / 16 {
        let s = if j < 8 { sc[j] & 0xF } else { sc[j - 8] >> 4 } as i32;
        let s = (s | (((sc[8 + j % 4] >> (2 * (j / 4))) & 3) as i32) << 4) - 32;
        let d = d_all * s as f32;
        if d == 0.0 {
            continue;
        }
        for k in 0..16 {
            let lv = nearest_int(x[16 * j + k] / d).clamp(-4, 3);
            l[16 * j + k] = (lv + 4) as i8;
        }
    }
    hmask.fill(0);
    let (mut m, mut hm) = (0usize, 1u8);
    let mut lu = [0u8; QK_K];
    for j in 0..QK_K {
        let mut v = l[j] as u8;
        if v > 3 {
            hmask[m] |= hm;
            v -= 4;
        }
        lu[j] = v;
        m += 1;
        if m == QK_K / 8 {
            m = 0;
            hm <<= 1;
        }
    }
    pack2(&lu, qs);
}

/// Q4_K / Q5_K shared: per-32 scales and mins packed in 12 bytes.
fn pack_k4_scales(ls: &[u8; 8], lm: &[u8; 8], sc: &mut [u8]) {
    for j in 0..8 {
        if j < 4 {
            sc[j] = ls[j];
            sc[j + 4] = lm[j];
        } else {
            sc[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4);
            sc[j - 4] |= (ls[j] >> 4) << 6;
            sc[j] |= (lm[j] >> 4) << 6;
        }
    }
}

/// Q4_K (`nmax = 15`) and Q5_K (`nmax = 31`): levels per 32 values, the block's
/// `d | dmin | scales[12]` written to `head` (16 bytes).
fn qk_levels(x: &[f32], qw: Option<&[f32]>, nmax: i32, head: &mut [u8], l: &mut [u8; QK_K]) {
    let mut laux = [0u8; 32];
    let mut weights = [0f32; 32];
    let mut mins = [0f32; 8];
    let mut scales = [0f32; 8];
    let (mut ls, mut lm) = ([0u8; 8], [0u8; 8]);
    head[..16].fill(0);
    match qw {
        None => {
            let (rmin, nstep) = if nmax == 15 { (-1.0, 20) } else { (-0.5, 15) };
            let (mut max_scale, mut max_min) = (0f32, 0f32);
            for j in 0..8 {
                let xs = &x[32 * j..32 * j + 32];
                let mut sum_x2 = 0f32;
                for &v in xs {
                    sum_x2 += v * v;
                }
                let av_x = (sum_x2 / 32.0).sqrt();
                for k in 0..32 {
                    weights[k] = av_x + xs[k].abs();
                }
                (scales[j], mins[j]) = make_qkx2_quants(
                    nmax,
                    xs,
                    &weights,
                    &mut l[32 * j..32 * j + 32],
                    &mut laux,
                    rmin,
                    0.1,
                    nstep,
                    false,
                );
                if scales[j] > max_scale {
                    max_scale = scales[j];
                }
                if mins[j] > max_min {
                    max_min = mins[j];
                }
            }
            let inv_scale = if max_scale > 0.0 {
                63.0 / max_scale
            } else {
                0.0
            };
            let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
            for j in 0..8 {
                ls[j] = (nearest_int(inv_scale * scales[j]) as u8).min(63);
                lm[j] = (nearest_int(inv_min * mins[j]) as u8).min(63);
            }
            head[0..2].copy_from_slice(&f16_bytes(max_scale / 63.0));
            head[2..4].copy_from_slice(&f16_bytes(max_min / 63.0));
        }
        Some(qw) => {
            let mut sw = [0f32; 8];
            let mut sum_x2 = 0f32;
            for &v in &x[..QK_K] {
                sum_x2 += v * v;
            }
            let sigma2 = 2.0 * sum_x2 / QK_K as f32;
            for j in 0..8 {
                let xs = &x[32 * j..32 * j + 32];
                for k in 0..32 {
                    weights[k] = qw[32 * j + k] * (sigma2 + xs[k] * xs[k]).sqrt();
                }
                let mut sumw = 0f32;
                for &w in &weights {
                    sumw += w;
                }
                sw[j] = sumw;
                (scales[j], mins[j]) = make_qkx3_quants(
                    nmax,
                    xs,
                    Some(&weights),
                    &mut l[32 * j..32 * j + 32],
                    &mut laux,
                    -0.9,
                    0.05,
                    36,
                    false,
                );
            }
            let (mut lsi, mut lmi) = ([0i8; 8], [0i8; 8]);
            let d_block = make_qp_quants(63, &scales, &mut lsi, &sw);
            let m_block = make_qp_quants(63, &mins, &mut lmi, &sw);
            for j in 0..8 {
                ls[j] = (lsi[j] as u8).min(63);
                lm[j] = (lmi[j] as u8).min(63);
            }
            head[0..2].copy_from_slice(&f16_bytes(d_block));
            head[2..4].copy_from_slice(&f16_bytes(m_block));
        }
    }
    pack_k4_scales(&ls, &lm, &mut head[4..16]);
    let d_all = half::f16::from_le_bytes([head[0], head[1]]).to_f32();
    let dmin_all = half::f16::from_le_bytes([head[2], head[3]]).to_f32();
    for j in 0..8 {
        let (sc, m) = get_scale_min_k4(j, &head[4..16]);
        let d = d_all * sc as f32;
        if d == 0.0 {
            continue;
        }
        let dm = dmin_all * m as f32;
        for k in 0..32 {
            l[32 * j + k] = nearest_int((x[32 * j + k] + dm) / d).clamp(0, nmax) as u8;
        }
    }
}

/// Q4_K: `d | dmin | scales[12] | qs[128]` (144 bytes).
pub(crate) fn q4_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    let mut l = [0u8; QK_K];
    qk_levels(x, qw, 15, &mut out[..16], &mut l);
    let q = &mut out[16..144];
    for (c, j) in (0..QK_K).step_by(64).enumerate() {
        for i in 0..32 {
            q[32 * c + i] = l[j + i] | (l[j + i + 32] << 4);
        }
    }
}

/// Q5_K: `d | dmin | scales[12] | qh[32] | qs[128]` (176 bytes).
pub(crate) fn q5_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    let mut l = [0u8; QK_K];
    qk_levels(x, qw, 31, &mut out[..16], &mut l);
    let (qh, ql) = out[16..176].split_at_mut(32);
    qh.fill(0);
    let (mut m1, mut m2) = (1u8, 2u8);
    for (c, n) in (0..QK_K).step_by(64).enumerate() {
        for j in 0..32 {
            let mut l1 = l[n + j];
            if l1 > 15 {
                l1 -= 16;
                qh[j] |= m1;
            }
            let mut l2 = l[n + j + 32];
            if l2 > 15 {
                l2 -= 16;
                qh[j] |= m2;
            }
            ql[32 * c + j] = l1 | (l2 << 4);
        }
        m1 <<= 2;
        m2 <<= 2;
    }
}

/// Q6_K: `ql[128] | qh[64] | scales[16] | d` (210 bytes).
pub(crate) fn q6_k(x: &[f32], qw: Option<&[f32]>, out: &mut [u8]) {
    let x = &x[..QK_K];
    let mut l = [0i8; QK_K];
    let mut scales = [0f32; QK_K / 16];
    let out = &mut out[..210];
    let (mut max_scale, mut max_abs_scale) = (0f32, 0f32);
    for ib in 0..QK_K / 16 {
        let w = qw.map(|q| &q[16 * ib..16 * ib + 16]);
        let s = make_qx_quants(
            32,
            &x[16 * ib..16 * ib + 16],
            &mut l[16 * ib..16 * ib + 16],
            1,
            w,
        );
        scales[ib] = s;
        if s.abs() > max_abs_scale {
            max_abs_scale = s.abs();
            max_scale = s;
        }
    }
    out.fill(0);
    if max_abs_scale < GROUP_MAX_EPS {
        return;
    }
    let iscale = -128.0 / max_scale;
    out[208..210].copy_from_slice(&f16_bytes(1.0 / iscale));
    let d_all = f16_round(1.0 / iscale);
    for ib in 0..QK_K / 16 {
        out[192 + ib] = nearest_int(iscale * scales[ib]).min(127) as i8 as u8;
    }
    for j in 0..QK_K / 16 {
        let d = d_all * out[192 + j] as i8 as f32;
        if d == 0.0 {
            continue;
        }
        for k in 0..16 {
            let lv = nearest_int(x[16 * j + k] / d).clamp(-32, 31);
            l[16 * j + k] = (lv + 32) as i8;
        }
    }
    let lu: Vec<u8> = l.iter().map(|&v| v as u8).collect();
    let (ql, qh) = out[..192].split_at_mut(128);
    for (c, j) in (0..QK_K).step_by(128).enumerate() {
        let (ql, qh) = (&mut ql[64 * c..], &mut qh[32 * c..]);
        for i in 0..32 {
            let q1 = lu[j + i] & 0xF;
            let q2 = lu[j + i + 32] & 0xF;
            let q3 = lu[j + i + 64] & 0xF;
            let q4 = lu[j + i + 96] & 0xF;
            ql[i] = q1 | (q3 << 4);
            ql[i + 32] = q2 | (q4 << 4);
            qh[i] = (lu[j + i] >> 4)
                | ((lu[j + i + 32] >> 4) << 2)
                | ((lu[j + i + 64] >> 4) << 4)
                | ((lu[j + i + 96] >> 4) << 6);
        }
    }
}

/// A legacy 32-value code with importance weights: one row of `x`, row-wide
/// `sigma2` as llama.cpp's `quantize_row_q{4,5}_{0,1}_impl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Legacy {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
}

impl Legacy {
    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Legacy::Q4_0 => 18,
            Legacy::Q4_1 => 20,
            Legacy::Q5_0 => 22,
            Legacy::Q5_1 => 24,
        }
    }
}

pub(crate) fn legacy_row(kind: Legacy, x: &[f32], qw: &[f32], out: &mut [u8]) {
    let mut sum_x2 = 0f32;
    for &v in x {
        sum_x2 += v * v;
    }
    let sigma2 = sum_x2 / x.len() as f32;
    let bb = kind.block_bytes();
    let mut weight = [0f32; 32];
    for (ib, (xb, ob)) in x
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.chunks_exact_mut(bb))
        .enumerate()
    {
        let w = &qw[32 * ib..32 * ib + 32];
        for j in 0..32 {
            weight[j] = w[j] * (sigma2 + xb[j] * xb[j]).sqrt();
        }
        let mut l = [0u8; 32];
        let (head, qh_at) = match kind {
            Legacy::Q4_0 | Legacy::Q5_0 => {
                let mut li = [0i8; 32];
                let nmax = if kind == Legacy::Q4_0 { 8 } else { 16 };
                let d = make_qx_quants(nmax, xb, &mut li, 1, Some(&weight));
                for j in 0..32 {
                    l[j] = li[j] as u8;
                }
                ob[0..2].copy_from_slice(&f16_bytes(d));
                (2, 2)
            }
            Legacy::Q4_1 | Legacy::Q5_1 => {
                let mut laux = [0u8; 32];
                let nmax = if kind == Legacy::Q4_1 { 15 } else { 31 };
                let (d, min) = make_qkx3_quants(
                    nmax,
                    xb,
                    Some(&weight),
                    &mut l,
                    &mut laux,
                    -0.9,
                    0.05,
                    36,
                    false,
                );
                ob[0..2].copy_from_slice(&f16_bytes(d));
                ob[2..4].copy_from_slice(&f16_bytes(-min));
                (4, 4)
            }
        };
        match kind {
            Legacy::Q4_0 | Legacy::Q4_1 => {
                for j in 0..16 {
                    ob[head + j] = l[j] | (l[j + 16] << 4);
                }
            }
            Legacy::Q5_0 | Legacy::Q5_1 => {
                let mut qh = 0u32;
                for j in 0..16 {
                    let (x0, x1) = (l[j], l[j + 16]);
                    ob[qh_at + 4 + j] = (x0 & 0x0F) | ((x1 & 0x0F) << 4);
                    qh |= (((x0 & 0x10) >> 4) as u32) << j;
                    qh |= (((x1 & 0x10) >> 4) as u32) << (j + 16);
                }
                ob[qh_at..qh_at + 4].copy_from_slice(&qh.to_le_bytes());
            }
        }
    }
}

fn best_index_iq4nl(mid: &[f32; 15], x: f32) -> u8 {
    let mut l = 15u8;
    for &m in mid {
        l -= (x < m) as u8;
    }
    l
}

/// llama.cpp's `quantize_row_iq4_nl_impl` with `ntry = 7` (what
/// `quantize_iq4_nl` / `quantize_iq4_xs` run, with or without weights) over
/// one super-block: IQ4_NL is a 32-value super-block of one 32-value block
/// (`d | qs[16]`), IQ4_XS 256 values of eight (`d | scales_h | scales_l[4] |
/// qs[128]`).
pub(crate) fn iq4(x: &[f32], qw: Option<&[f32]>, super_block: usize, out: &mut [u8]) {
    const BLOCK: usize = 32;
    let ntry: i32 = 7;
    let x = &x[..super_block];
    let mut sigma2 = 0f32;
    for &v in x {
        sigma2 += v * v;
    }
    sigma2 *= 2.0 / super_block as f32;
    let mut mid = [0f32; 15];
    for k in 0..15 {
        mid[k] = 0.5 * (KVALUES_IQ4NL[k] as f32 + KVALUES_IQ4NL[k + 1] as f32);
    }
    let fval: [f32; 16] = std::array::from_fn(|k| KVALUES_IQ4NL[k] as f32);
    let v0 = KVALUES_IQ4NL[0] as f32;
    let nb = super_block / BLOCK;
    let mut l = vec![0u8; super_block];
    let mut scales = vec![0f32; nb];
    let mut weight = [0f32; BLOCK];
    let (mut max_scale, mut amax_scale) = (0f32, 0f32);
    for ib in 0..nb {
        let xb = &x[ib * BLOCK..(ib + 1) * BLOCK];
        match qw {
            Some(q) => {
                for j in 0..BLOCK {
                    weight[j] = q[ib * BLOCK + j] * (sigma2 + xb[j] * xb[j]).sqrt();
                }
            }
            None => {
                for j in 0..BLOCK {
                    weight[j] = xb[j] * xb[j];
                }
            }
        }
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax < GROUP_MAX_EPS {
            scales[ib] = 0.0;
            continue;
        }
        let mut d = -max / v0;
        let nt = (2 * ntry + 2) as usize;
        let mut idt = [0f32; 16];
        let (mut sqx, mut sq2) = ([0f32; 16], [0f32; 16]);
        idt[0] = 1.0 / d;
        for t in 1..nt {
            idt[t] = ((t as i32 - 1 - ntry) as f32 + v0) / max;
        }
        for j in 0..BLOCK {
            l[ib * BLOCK + j] = best_index_iq4nl(&mid, idt[0] * xb[j]);
        }
        for j in 0..BLOCK {
            let w = weight[j];
            for t in 0..nt {
                let q = fval[best_index_iq4nl(&mid, idt[t] * xb[j]) as usize];
                sqx[t] += w * q * xb[j];
                sq2[t] += w * q * q;
            }
        }
        d = if sq2[0] > 0.0 { sqx[0] / sq2[0] } else { 0.0 };
        let mut best = d * sqx[0];
        for t in 1..nt {
            if sq2[t] > 0.0 && sqx[t] * sqx[t] > best * sq2[t] {
                d = sqx[t] / sq2[t];
                best = d * sqx[t];
            }
        }
        scales[ib] = d;
        if d.abs() > amax_scale {
            amax_scale = d.abs();
            max_scale = d;
        }
    }
    let q4_at = if nb > 1 { 8 } else { 2 };
    out[..q4_at + super_block / 2].fill(0);
    if nb > 1 {
        let d = -max_scale / 32.0;
        out[0..2].copy_from_slice(&f16_bytes(d));
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut scales_h = 0u16;
        for ib in 0..nb {
            let lv = nearest_int(id * scales[ib]).clamp(-32, 31);
            let dl = d * lv as f32;
            let idl = if dl != 0.0 { 1.0 / dl } else { 0.0 };
            for j in 0..BLOCK {
                l[ib * BLOCK + j] = best_index_iq4nl(&mid, idl * x[ib * BLOCK + j]);
            }
            let lv = (lv + 32) as u8;
            let (l_l, l_h) = (lv & 0xF, lv >> 4);
            if ib % 2 == 0 {
                out[4 + ib / 2] = l_l;
            } else {
                out[4 + ib / 2] |= l_l << 4;
            }
            scales_h |= (l_h as u16) << (2 * (ib % 8));
        }
        out[2..4].copy_from_slice(&scales_h.to_le_bytes());
    } else {
        out[0..2].copy_from_slice(&f16_bytes(scales[0]));
        let id = if scales[0] != 0.0 {
            1.0 / scales[0]
        } else {
            0.0
        };
        for j in 0..super_block {
            l[j] = best_index_iq4nl(&mid, id * x[j]);
        }
    }
    for i in 0..super_block / 32 {
        for j in 0..16 {
            out[q4_at + 16 * i + j] = l[32 * i + j] | (l[32 * i + 16 + j] << 4);
        }
    }
}
