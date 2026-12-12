// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.transforms`: the 3-D translation, rigid and affine parameterisations, their
//! matrices and Jacobians, as clang contracts dipy's expressions (the left product of each
//! `+` / `-` fused) and merges each adjacent `sin` / `cos` into one `sincos`.

use crate::Fmadd;
use crate::vfields::Affine;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    Translation,
    Rigid,
    Affine,
}

/// `sin(t), cos(t)` as one `__sincos_stret`.
fn sc(t: f64) -> (f64, f64) {
    rlx_libm::reference::sincos(t)
}

impl Transform {
    pub fn n_params(self) -> usize {
        match self {
            Transform::Translation => 3,
            Transform::Rigid => 6,
            Transform::Affine => 12,
        }
    }

    pub fn identity(self) -> Vec<f64> {
        match self {
            Transform::Affine => vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            t => vec![0.0; t.n_params()],
        }
    }

    /// `param_to_matrix(theta)`.
    pub fn matrix(self, th: &[f64]) -> Affine {
        match self {
            Transform::Translation => [
                [1.0, 0.0, 0.0, th[0]],
                [0.0, 1.0, 0.0, th[1]],
                [0.0, 0.0, 1.0, th[2]],
                [0.0, 0.0, 0.0, 1.0],
            ],
            Transform::Rigid => {
                let (sa, ca) = sc(th[0]);
                let (sb, cb) = sc(th[1]);
                let (s_c, c_c) = sc(th[2]);
                [
                    [
                        c_c.fmadd(cb, -(s_c * sa * sb)),
                        -s_c * ca,
                        c_c.fmadd(sb, s_c * sa * cb),
                        th[3],
                    ],
                    [
                        s_c.fmadd(cb, c_c * sa * sb),
                        c_c * ca,
                        s_c.fmadd(sb, -(c_c * sa * cb)),
                        th[4],
                    ],
                    [-ca * sb, sa, ca * cb, th[5]],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            }
            Transform::Affine => [
                [th[0], th[1], th[2], th[3]],
                [th[4], th[5], th[6], th[7]],
                [th[8], th[9], th[10], th[11]],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// `_jacobian(theta, x, J)` into `j` (`3 × n`, row-major); whether it is constant.
    pub fn jacobian(self, th: &[f64], x: [f64; 3], j: &mut [f64]) -> bool {
        self.jacobian_at(&self.angles(th), x, j)
    }

    /// The `(sin, cos)` of a rigid transform's three angles: what [`Transform::jacobian`]
    /// takes per voxel, hoisted (zeros for the other transforms).
    pub fn angles(self, th: &[f64]) -> [(f64, f64); 3] {
        match self {
            Transform::Rigid => [sc(th[0]), sc(th[1]), sc(th[2])],
            _ => [(0.0, 0.0); 3],
        }
    }

    /// [`Transform::jacobian`] given [`Transform::angles`].
    pub fn jacobian_at(self, angles: &[(f64, f64); 3], x: [f64; 3], j: &mut [f64]) -> bool {
        let n = self.n_params();
        j.iter_mut().for_each(|v| *v = 0.0);
        match self {
            Transform::Translation => {
                j[0] = 1.0;
                j[n + 1] = 1.0;
                j[2 * n + 2] = 1.0;
                true
            }
            Transform::Rigid => {
                let [(sa, ca), (sb, cb), (s_c, c_c)] = *angles;
                let (px, py, pz) = (x[0], x[1], x[2]);
                // a*px + b*py + c*pz contracts as fma(c, pz, fma(a, px, b*py))
                let three = |a: f64, b: f64, c: f64| c.fmadd(pz, a.fmadd(px, b * py));
                j[0] = three(-s_c * ca * sb, s_c * sa, s_c * ca * cb);
                j[n] = three(c_c * ca * sb, -c_c * sa, -c_c * ca * cb);
                j[2 * n] = three(sa * sb, ca, -sa * cb);
                j[1] = (-c_c)
                    .fmadd(sb, -(s_c * sa * cb))
                    .fmadd(px, c_c.fmadd(cb, -(s_c * sa * sb)) * pz);
                j[n + 1] = (-s_c)
                    .fmadd(sb, c_c * sa * cb)
                    .fmadd(px, s_c.fmadd(cb, c_c * sa * sb) * pz);
                j[2 * n + 1] = (-ca * cb).fmadd(px, -ca * sb * pz);
                j[2] = three(
                    (-s_c).fmadd(cb, -(c_c * sa * sb)),
                    -c_c * ca,
                    (-s_c).fmadd(sb, c_c * sa * cb),
                );
                j[n + 2] = three(
                    c_c.fmadd(cb, -(s_c * sa * sb)),
                    -s_c * ca,
                    c_c.fmadd(sb, s_c * sa * cb),
                );
                j[3] = 1.0;
                j[n + 4] = 1.0;
                j[2 * n + 5] = 1.0;
                false
            }
            Transform::Affine => {
                for r in 0..3 {
                    j[r * n + 4 * r..r * n + 4 * r + 3].copy_from_slice(&x);
                    j[r * n + 4 * r + 3] = 1.0;
                }
                false
            }
        }
    }
}
