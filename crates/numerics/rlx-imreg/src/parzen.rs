// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.parzenhist` (dense, unmasked, 3-D): the cubic-spline Parzen joint histogram,
//! its gradient with respect to the transform parameters, and `compute_parzen_mi`.

use rayon::prelude::*;

use crate::Fmadd;
use crate::Shape;
use crate::transforms::Transform;
use crate::vfields::{Affine, apply_affine};

/// `ParzenJointHistogram` after `setup`: bin scaling of each image, and the densities.
pub struct Parzen {
    pub nbins: usize,
    pub padding: i64,
    pub smin: f64,
    pub sdelta: f64,
    pub mmin: f64,
    pub mdelta: f64,
    pub joint: Vec<f64>,
    pub smarginal: Vec<f64>,
    pub mmarginal: Vec<f64>,
    /// `[nbins][nbins][n]`.
    pub joint_grad: Vec<f64>,
}

fn min_max(v: &[f64]) -> (f64, f64) {
    v.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        })
}

#[inline]
fn bin_normalize(x: f64, mval: f64, delta: f64) -> f64 {
    if delta == 0.0 { 0.0 } else { x / delta - mval }
}

#[inline]
fn bin_index(normalized: f64, nbins: i64, padding: i64) -> i64 {
    let b = normalized as i64;
    if b < padding {
        padding
    } else if b > nbins - 1 - padding {
        nbins - 1 - padding
    } else {
        b
    }
}

/// `_cubic_spline`.
#[inline]
pub fn cubic_spline(x: f64) -> f64 {
    let absx = if x < 0.0 { -x } else { x };
    let sqrx = x * x;
    if absx < 1.0 {
        (3.0 * sqrx).fmadd(absx, (-6.0f64).fmadd(sqrx, 4.0)) / 6.0
    } else if absx < 2.0 {
        (-sqrx).fmadd(absx, 6.0f64.fmadd(sqrx, (-12.0f64).fmadd(absx, 8.0))) / 6.0
    } else {
        0.0
    }
}

/// `_cubic_spline_derivative`.
#[inline]
pub fn cubic_spline_derivative(x: f64) -> f64 {
    let absx = if x < 0.0 { -x } else { x };
    if absx < 1.0 {
        if x >= 0.0 {
            (-2.0f64).fmadd(x, 1.5 * x * x)
        } else {
            (-2.0f64).fmadd(x, -(1.5 * x * x))
        }
    } else if absx < 2.0 {
        if x >= 0.0 {
            (-(0.5 * x)).fmadd(x, 2.0f64.fmadd(x, -2.0))
        } else {
            (0.5 * x).fmadd(x, 2.0f64.fmadd(x, 2.0))
        }
    } else {
        0.0
    }
}

impl Parzen {
    /// `ParzenJointHistogram(nbins).setup(static, moving)`.
    pub fn new(nbins: usize, stat: &[f64], moving: &[f64]) -> Self {
        let padding = 2i64;
        let (smin, smax) = min_max(stat);
        let (mmin, mmax) = min_max(moving);
        let denom = (nbins as i64 - 2 * padding) as f64;
        let sdelta = if denom != 0.0 {
            (smax - smin) / denom
        } else {
            0.0
        };
        let mdelta = if denom != 0.0 {
            (mmax - mmin) / denom
        } else {
            0.0
        };
        let smin = if sdelta != 0.0 { smin / sdelta } else { 0.0 } - padding as f64;
        let mmin = if mdelta != 0.0 { mmin / mdelta } else { 0.0 } - padding as f64;
        Parzen {
            nbins,
            padding,
            smin,
            sdelta,
            mmin,
            mdelta,
            joint: vec![0.0; nbins * nbins],
            smarginal: vec![0.0; nbins],
            mmarginal: vec![0.0; nbins],
            joint_grad: Vec::new(),
        }
    }

    /// `update_pdfs_dense(static, moving)` (`_compute_pdfs_dense_3d`, no masks).
    ///
    /// Each joint bin is its own chain of sums, kept in voxel order: the voxels' bins and
    /// spline weights are computed in parallel blocks, then each histogram row accumulates
    /// its voxels on its own thread. `total_sum` is one chain over all of them, in order.
    pub fn update_pdfs(&mut self, stat: &[f64], moving: &[f64]) {
        let nb = self.nbins;
        assert!(nb <= 256, "{nb} bins");
        self.joint.iter_mut().for_each(|v| *v = 0.0);
        self.smarginal.iter_mut().for_each(|v| *v = 0.0);
        let mut total_sum = 0.0;
        let valid = stat.len();
        let mut start = 0;
        while start < valid {
            let end = (start + BLOCK).min(valid);
            let w: Vec<(usize, usize, [f64; 5])> = (start..end)
                .into_par_iter()
                .map(|v| {
                    let (r, c, cn) = self.bins(stat[v], moving[v]);
                    let mut arg = (c - 2) as f64 - cn;
                    let vals = std::array::from_fn(|_| {
                        let val = cubic_spline(arg);
                        arg += 1.0;
                        val
                    });
                    (r, c, vals)
                })
                .collect();
            let rows: Vec<u8> = w.par_iter().map(|t| t.0 as u8).collect();
            let (joint, smarginal) = (&mut self.joint, &mut self.smarginal);
            // `total_sum`, one chain over the block in order, alongside the rows; `smarginal`
            // counts whole voxels, exact in any order
            total_sum = rayon::join(
                || w.iter().flat_map(|t| t.2).fold(total_sum, |a, v| a + v),
                || {
                    joint
                        .par_chunks_mut(nb)
                        .zip(smarginal.par_iter_mut())
                        .enumerate()
                        .for_each(|(r, (row, sm))| {
                            let mut count = 0usize;
                            for v in (0..rows.len()).filter(|&v| rows[v] as usize == r) {
                                let (_, c, vals) = &w[v];
                                for (off, val) in vals.iter().enumerate() {
                                    row[c + off - 2] += val;
                                }
                                count += 1;
                            }
                            *sm += count as f64;
                        })
                },
            )
            .0;
            start = end;
        }
        if total_sum > 0.0 {
            self.joint.iter_mut().for_each(|v| *v /= total_sum);
            self.smarginal.iter_mut().for_each(|v| *v /= valid as f64);
            let n = self.nbins;
            for j in 0..n {
                self.mmarginal[j] = 0.0;
                for i in 0..n {
                    self.mmarginal[j] += self.joint[i * n + j];
                }
            }
        }
    }

    /// A voxel's static row, moving column and normalised moving intensity.
    #[inline]
    fn bins(&self, s: f64, m: f64) -> (usize, usize, f64) {
        let nb = self.nbins as i64;
        let r = bin_index(bin_normalize(s, self.smin, self.sdelta), nb, self.padding);
        let cn = bin_normalize(m, self.mmin, self.mdelta);
        let c = bin_index(cn, nb, self.padding);
        (r as usize, c as usize, cn)
    }

    /// `update_gradient_dense(theta, transform, static, moving, grid2world, mgradient)`
    /// (`_joint_pdf_gradient_dense_3d`, float64 gradient, no masks).
    ///
    /// Every `joint_grad` entry is one fma chain in voxel order. The per-voxel `J^T ∇` and
    /// spline derivatives are computed in parallel blocks; then each histogram row's chains
    /// run on their own thread over that row's voxels, in order.
    #[allow(clippy::too_many_arguments)]
    pub fn update_gradient(
        &mut self,
        theta: &[f64],
        transform: Transform,
        stat: &[f64],
        moving: &[f64],
        shape: Shape,
        grid2world: &Affine,
        mgrad: &[f64],
    ) {
        let n = theta.len();
        assert!(n <= MAX_PARAMS, "{n} transform parameters");
        let nb = self.nbins;
        assert!(nb < 256, "{nb} bins"); // row 255 marks a skipped voxel
        self.joint_grad = vec![0.0; nb * nb * n];
        let total = shape.iter().product::<usize>();
        let angles = transform.angles(theta);
        // dipy stops re-evaluating a Jacobian once it reports itself constant (translation,
        // at the first voxel); whether it does depends on the transform alone
        let mut jac0 = [0.0f64; 3 * MAX_PARAMS];
        let constant = transform.jacobian_at(
            &angles,
            apply_affine(grid2world, 0.0, 0.0, 0.0, 1.0),
            &mut jac0[..3 * n],
        );
        let mut start = 0;
        while start < total {
            let end = (start + BLOCK).min(total);
            let w: Vec<(usize, usize, [f64; 5], [f64; MAX_PARAMS])> = (start..end)
                .into_par_iter()
                .map(|idx| {
                    let g = &mgrad[3 * idx..3 * idx + 3];
                    if g[0] == 0.0 && g[1] == 0.0 && g[2] == 0.0 {
                        // Jᵀ·0 is ±0 for every parameter, and fma(−val, ±0, acc) is acc:
                        // the chains start at +0 and never reach −0, so the voxel is inert
                        // (a brain's background — the row that would serialise the sums)
                        return (SKIP, 0, [0.0; 5], [0.0; MAX_PARAMS]);
                    }
                    let mut jl = [0.0f64; 3 * MAX_PARAMS];
                    let jac: &[f64] = if constant {
                        &jac0[..3 * n]
                    } else {
                        let (k, i, j) = (
                            idx / (shape[1] * shape[2]),
                            (idx / shape[2]) % shape[1],
                            idx % shape[2],
                        );
                        let x = apply_affine(grid2world, k as f64, i as f64, j as f64, 1.0);
                        transform.jacobian_at(&angles, x, &mut jl[..3 * n]);
                        &jl[..3 * n]
                    };
                    let mut prod = [0.0f64; MAX_PARAMS];
                    for l in 0..n {
                        prod[l] = jac[2 * n + l].fmadd(g[2], jac[l].fmadd(g[0], jac[n + l] * g[1]));
                    }
                    let (r, c, cn) = self.bins(stat[idx], moving[idx]);
                    let mut arg = (c - 2) as f64 - cn;
                    let vals = std::array::from_fn(|_| {
                        let val = cubic_spline_derivative(arg);
                        arg += 1.0;
                        val
                    });
                    (r, c, vals, prod)
                })
                .collect();
            // each histogram row's chains run on their own thread, over that row's voxels in
            // voxel order (parameters innermost, as in dipy's loop)
            let rows: Vec<u8> = w.par_iter().map(|t| t.0 as u8).collect();
            self.joint_grad
                .par_chunks_mut(nb * n)
                .enumerate()
                .for_each(|(r, row)| {
                    for v in (0..rows.len()).filter(|&v| rows[v] as usize == r) {
                        let (_, c, vals, prod) = &w[v];
                        for (off, val) in vals.iter().enumerate() {
                            let base = (c + off - 2) * n;
                            for (a, p) in row[base..base + n].iter_mut().zip(&prod[..n]) {
                                *a = (-val).fmadd(*p, *a);
                            }
                        }
                    }
                });
            start = end;
        }
        let norm = total as f64 * self.mdelta;
        if norm > 0.0 {
            self.joint_grad.iter_mut().for_each(|v| *v /= norm);
        }
    }
}

/// A voxel [`Parzen::update_gradient`] leaves out (its row becomes 255 in the `u8` array).
const SKIP: usize = 255;
/// Voxels per parallel block of the histogram passes.
const BLOCK: usize = 1 << 18;
/// The most parameters a transform has (affine: 12).
const MAX_PARAMS: usize = 12;

/// `compute_parzen_mi(joint, joint_gradient, smarginal, mmarginal, mi_gradient)`: the MI
/// value, and its gradient into `grad` (when given).
pub fn parzen_mi(h: &Parzen, mut grad: Option<&mut [f64]>) -> f64 {
    // dipy's `epsilon = 2.2204460492503131e-016`
    let eps = f64::EPSILON;
    let nb = h.nbins;
    let n = if nb > 0 {
        h.joint_grad.len() / (nb * nb)
    } else {
        0
    };
    if let Some(g) = grad.as_deref_mut() {
        g.iter_mut().for_each(|v| *v = 0.0);
    }
    let mut value = 0.0;
    for i in 0..nb {
        for j in 0..nb {
            let p = h.joint[i * nb + j];
            if p < eps || h.mmarginal[j] < eps {
                continue;
            }
            let factor = rlx_libm::reference::log(p / h.mmarginal[j]);
            if let Some(g) = grad.as_deref_mut() {
                for k in 0..n {
                    g[k] = h.joint_grad[(i * nb + j) * n + k].fmadd(factor, g[k]);
                }
            }
            if h.smarginal[i] > eps {
                value = p.fmadd(factor - rlx_libm::reference::log(h.smarginal[i]), value);
            }
        }
    }
    value
}
