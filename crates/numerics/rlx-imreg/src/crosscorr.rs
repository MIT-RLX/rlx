// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.crosscorr` (3-D, float32) and `dipy.align.metrics.CCMetric`'s use of it.

use crate::Shape;

/// `numpy.gradient(img)` of a float32 volume: per axis, `(f[i+1] - f[i-1]) / 2` inside and
/// one-sided differences at the ends, in float32; `[.., 3]` interleaved.
pub fn np_gradient(img: &[f32], shape: Shape) -> Vec<f32> {
    let n = img.len();
    let mut out = vec![0.0f32; 3 * n];
    let strides = [shape[1] * shape[2], shape[2], 1];
    for (v, o) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        for a in 0..3 {
            let pos = (v / strides[a]) % shape[a];
            let s = strides[a];
            o[a] = if shape[a] < 2 {
                0.0
            } else if pos == 0 {
                (img[v + s] - img[v]) / 1.0
            } else if pos == shape[a] - 1 {
                (img[v] - img[v - s]) / 1.0
            } else {
                (img[v + s] - img[v - s]) / 2.0
            };
        }
    }
    out
}

/// `precompute_cc_factors_3d(static, moving, radius)` (float32): per voxel the centred
/// static and moving values and the local sums `sum(IJ)`, `sum(I²)`, `sum(J²)` over a cube
/// of `2 radius + 1`, by dipy's running two-slice integral.
pub fn precompute_factors(stat: &[f32], moving: &[f32], shape: Shape, radius: usize) -> Vec<f32> {
    let (ns, nr, nc) = (shape[0] as i64, shape[1] as i64, shape[2] as i64);
    let radius = radius as i64;
    let side = 2 * radius + 1;
    let mut temp = vec![0.0f64; 2 * (nr * nc * 5) as usize];
    let mut factors = vec![0.0f32; (ns * nr * nc * 5) as usize];
    let ti = |s: i64, r: i64, c: i64, it: usize| ((s * nr + r) * nc + c) as usize * 5 + it;
    let wrap = |x: i64, m: i64| if x < 0 { x + m } else { x };
    // _update_factors(temp, moving, static, ss, rr, cc, s, r, c, operation)
    let update = |temp: &mut [f64], ss: i64, rr: i64, cc: i64, s: i64, r: i64, c: i64, op: i32| {
        if s >= ns || r >= nr || c >= nc {
            if op == 0 {
                for it in 0..5 {
                    temp[ti(ss, rr, cc, it)] = 0.0;
                }
            }
            return;
        }
        let v = ((s * nr + r) * nc + c) as usize;
        let (sval, mval) = (f64::from(stat[v]), f64::from(moving[v]));
        let b = ti(ss, rr, cc, 0);
        match op {
            0 => {
                temp[b] = sval;
                temp[b + 1] = sval * sval;
                temp[b + 2] = mval;
                temp[b + 3] = mval * mval;
                temp[b + 4] = sval * mval;
            }
            -1 => {
                temp[b] -= sval;
                temp[b + 1] = (-sval).mul_add(sval, temp[b + 1]);
                temp[b + 2] -= mval;
                temp[b + 3] = (-mval).mul_add(mval, temp[b + 3]);
                temp[b + 4] = (-sval).mul_add(mval, temp[b + 4]);
            }
            _ => {
                temp[b] += sval;
                temp[b + 1] = sval.mul_add(sval, temp[b + 1]);
                temp[b + 2] += mval;
                temp[b + 3] = mval.mul_add(mval, temp[b + 3]);
                temp[b + 4] = sval.mul_add(mval, temp[b + 4]);
            }
        }
    };
    let mut sss = 1i64;
    for s in 0..ns + radius {
        let ss = wrap(s - radius, ns);
        sss = 1 - sss;
        let firsts = 0.max(ss - radius);
        let lasts = (ns - 1).min(ss + radius);
        let sides = lasts - firsts + 1;
        for r in 0..nr + radius {
            let rr = wrap(r - radius, nr);
            let firstr = 0.max(rr - radius);
            let lastr = (nr - 1).min(rr + radius);
            let sider = lastr - firstr + 1;
            for c in 0..nc + radius {
                let cc = wrap(c - radius, nc);
                update(&mut temp, sss, rr, cc, s, r, c, 0);
                let cur = |it| ti(sss, rr, cc, it);
                if s > 0 {
                    let prev_ss = 1 - sss;
                    for it in 0..5 {
                        temp[cur(it)] += temp[ti(prev_ss, rr, cc, it)];
                    }
                    if r > 0 {
                        let prev_rr = wrap(rr - 1, nr);
                        for it in 0..5 {
                            temp[cur(it)] -= temp[ti(prev_ss, prev_rr, cc, it)];
                        }
                        if c > 0 {
                            let prev_cc = wrap(cc - 1, nc);
                            for it in 0..5 {
                                temp[cur(it)] += temp[ti(prev_ss, prev_rr, prev_cc, it)];
                            }
                        }
                    }
                    if c > 0 {
                        let prev_cc = wrap(cc - 1, nc);
                        for it in 0..5 {
                            temp[cur(it)] -= temp[ti(prev_ss, rr, prev_cc, it)];
                        }
                    }
                }
                if r > 0 {
                    let prev_rr = wrap(rr - 1, nr);
                    for it in 0..5 {
                        temp[cur(it)] += temp[ti(sss, prev_rr, cc, it)];
                    }
                    if c > 0 {
                        let prev_cc = wrap(cc - 1, nc);
                        for it in 0..5 {
                            temp[cur(it)] -= temp[ti(sss, prev_rr, prev_cc, it)];
                        }
                    }
                }
                if c > 0 {
                    let prev_cc = wrap(cc - 1, nc);
                    for it in 0..5 {
                        temp[cur(it)] += temp[ti(sss, rr, prev_cc, it)];
                    }
                }
                if s >= side {
                    update(&mut temp, sss, rr, cc, s - side, r, c, -1);
                    if r >= side {
                        update(&mut temp, sss, rr, cc, s - side, r - side, c, 1);
                        if c >= side {
                            update(&mut temp, sss, rr, cc, s - side, r - side, c - side, -1);
                        }
                    }
                    if c >= side {
                        update(&mut temp, sss, rr, cc, s - side, r, c - side, 1);
                    }
                }
                if r >= side {
                    update(&mut temp, sss, rr, cc, s, r - side, c, -1);
                    if c >= side {
                        update(&mut temp, sss, rr, cc, s, r - side, c - side, 1);
                    }
                }
                if c >= side {
                    update(&mut temp, sss, rr, cc, s, r, c - side, -1);
                }
                if s >= radius && r >= radius && c >= radius {
                    let firstc = 0.max(cc - radius);
                    let lastc = (nc - 1).min(cc + radius);
                    let sidec = lastc - firstc + 1;
                    let cnt = (sides * sider * sidec) as f64;
                    let t = |it| temp[ti(sss, rr, cc, it)];
                    let imean = t(0) / cnt;
                    let jmean = t(2) / cnt;
                    let ij = (cnt * jmean)
                        .mul_add(imean, (-imean).mul_add(t(2), (-jmean).mul_add(t(0), t(4))));
                    let isq = (cnt * imean)
                        .mul_add(imean, (-imean).mul_add(t(0), (-imean).mul_add(t(0), t(1))));
                    let jsq = (cnt * jmean)
                        .mul_add(jmean, (-jmean).mul_add(t(2), (-jmean).mul_add(t(2), t(3))));
                    let v = ((ss * nr + rr) * nc + cc) as usize;
                    let f = &mut factors[5 * v..5 * v + 5];
                    f[0] = (f64::from(stat[v]) - imean) as f32;
                    f[1] = (f64::from(moving[v]) - jmean) as f32;
                    f[2] = ij as f32;
                    f[3] = isq as f32;
                    f[4] = jsq as f32;
                }
            }
        }
    }
    factors
}

/// `compute_cc_forward_step_3d` (`forward`) / `compute_cc_backward_step_3d`: the step
/// field `[.., 3]` from the image gradient and the factors.
pub fn cc_step(
    grad: &[f32],
    factors: &[f32],
    shape: Shape,
    radius: usize,
    forward: bool,
) -> Vec<f32> {
    cc_step_energy(grad, factors, shape, radius, forward).0
}

/// [`cc_step`] and its energy (`-Σ` local correlations below 1, summed in voxel order).
pub fn cc_step_energy(
    grad: &[f32],
    factors: &[f32],
    shape: Shape,
    radius: usize,
    forward: bool,
) -> (Vec<f32>, f64) {
    use rayon::prelude::*;
    let mut out = vec![0.0f32; grad.len()];
    let inner = |v: usize| -> bool {
        let (s, r, c) = (
            v / (shape[1] * shape[2]),
            (v / shape[2]) % shape[1],
            v % shape[2],
        );
        let lo = |x: usize, n: usize| x >= radius && x < n.saturating_sub(radius);
        lo(s, shape[0]) && lo(r, shape[1]) && lo(c, shape[2])
    };
    // each voxel's step and energy term in parallel
    let local: Vec<Option<f64>> = out
        .par_chunks_mut(3)
        .enumerate()
        .map(|(v, o)| {
            if !inner(v) {
                return None;
            }
            let f = &factors[5 * v..5 * v + 5];
            let (ii, ji, sfm, sff, smm) = (
                f64::from(f[0]),
                f64::from(f[1]),
                f64::from(f[2]),
                f64::from(f[3]),
                f64::from(f[4]),
            );
            if sff == 0.0 || smm == 0.0 {
                return None;
            }
            let mut lc = 0.0;
            if sff * smm > 1e-5 {
                lc = sfm * sfm / (sff * smm);
            }
            let temp = if forward {
                2.0 * sfm / (sff * smm) * (-(sfm / sff)).mul_add(ii, ji)
            } else {
                2.0 * sfm / (sff * smm) * (-(sfm / smm)).mul_add(ji, ii)
            };
            for t in 0..3 {
                o[t] = (-temp).mul_add(f64::from(grad[3 * v + t]), f64::from(o[t])) as f32;
            }
            (lc < 1.0).then_some(lc)
        })
        .collect();
    let mut energy = 0.0f64;
    for lc in local.into_iter().flatten() {
        energy -= lc;
    }
    (out, energy)
}
