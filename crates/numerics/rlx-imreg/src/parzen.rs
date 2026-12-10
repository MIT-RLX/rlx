// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.parzenhist` (dense, unmasked, 3-D): the cubic-spline Parzen joint histogram,
//! its gradient with respect to the transform parameters, and `compute_parzen_mi`.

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
        (3.0 * sqrx).mul_add(absx, (-6.0f64).mul_add(sqrx, 4.0)) / 6.0
    } else if absx < 2.0 {
        (-sqrx).mul_add(absx, 6.0f64.mul_add(sqrx, (-12.0f64).mul_add(absx, 8.0))) / 6.0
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
            (-2.0f64).mul_add(x, 1.5 * x * x)
        } else {
            (-2.0f64).mul_add(x, -(1.5 * x * x))
        }
    } else if absx < 2.0 {
        if x >= 0.0 {
            (-(0.5 * x)).mul_add(x, 2.0f64.mul_add(x, -2.0))
        } else {
            (0.5 * x).mul_add(x, 2.0f64.mul_add(x, 2.0))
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
    pub fn update_pdfs(&mut self, stat: &[f64], moving: &[f64]) {
        let nb = self.nbins as i64;
        self.joint.iter_mut().for_each(|v| *v = 0.0);
        self.smarginal.iter_mut().for_each(|v| *v = 0.0);
        let mut total_sum = 0.0;
        let valid = stat.len();
        for (&s, &m) in stat.iter().zip(moving) {
            let r = bin_index(bin_normalize(s, self.smin, self.sdelta), nb, self.padding);
            let cn = bin_normalize(m, self.mmin, self.mdelta);
            let c = bin_index(cn, nb, self.padding);
            let mut arg = (c - 2) as f64 - cn;
            self.smarginal[r as usize] += 1.0;
            for off in -2..=2 {
                let val = cubic_spline(arg);
                self.joint[(r * nb + c + off) as usize] += val;
                total_sum += val;
                arg += 1.0;
            }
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

    /// `update_gradient_dense(theta, transform, static, moving, grid2world, mgradient)`
    /// (`_joint_pdf_gradient_dense_3d`, float64 gradient, no masks).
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
        let nb = self.nbins as i64;
        self.joint_grad = vec![0.0; self.nbins * self.nbins * n];
        let mut jac = vec![0.0; 3 * n];
        let mut prod = vec![0.0; n];
        let mut constant = false;
        let mut idx = 0;
        for k in 0..shape[0] {
            for i in 0..shape[1] {
                for j in 0..shape[2] {
                    let x = apply_affine(grid2world, k as f64, i as f64, j as f64, 1.0);
                    if !constant {
                        constant = transform.jacobian(theta, x, &mut jac);
                    }
                    let g = &mgrad[3 * idx..3 * idx + 3];
                    for l in 0..n {
                        prod[l] =
                            jac[2 * n + l].mul_add(g[2], jac[l].mul_add(g[0], jac[n + l] * g[1]));
                    }
                    let r = bin_index(
                        bin_normalize(stat[idx], self.smin, self.sdelta),
                        nb,
                        self.padding,
                    );
                    let cn = bin_normalize(moving[idx], self.mmin, self.mdelta);
                    let c = bin_index(cn, nb, self.padding);
                    let mut arg = (c - 2) as f64 - cn;
                    for off in -2..=2 {
                        let val = cubic_spline_derivative(arg);
                        let base = ((r * nb + c + off) as usize) * n;
                        for l in 0..n {
                            self.joint_grad[base + l] =
                                (-val).mul_add(prod[l], self.joint_grad[base + l]);
                        }
                        arg += 1.0;
                    }
                    idx += 1;
                }
            }
        }
        let norm = idx as f64 * self.mdelta;
        if norm > 0.0 {
            self.joint_grad.iter_mut().for_each(|v| *v /= norm);
        }
    }
}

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
            let factor = (p / h.mmarginal[j]).ln();
            if let Some(g) = grad.as_deref_mut() {
                for k in 0..n {
                    g[k] = h.joint_grad[(i * nb + j) * n + k].mul_add(factor, g[k]);
                }
            }
            if h.smarginal[i] > eps {
                value = p.mul_add(factor - h.smarginal[i].ln(), value);
            }
        }
    }
    value
}
