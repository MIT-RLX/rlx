// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The 4×4 numpy calls dipy makes on affines.

use crate::vfields::Affine;

/// `cblas_dgemm` / `cblas_dgemv` arguments numpy passes for C-ordered operands.
const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;

fn flat(a: &Affine) -> [f64; 16] {
    std::array::from_fn(|k| a[k / 4][k % 4])
}

/// `np.dot(a, b)` of two 4×4 float64 matrices: Accelerate's `dgemm` sums each entry in two
/// fused lanes, `fma(a2, b2, a0*b0) + fma(a3, b3, a1*b1)`; on Linux OpenBLAS's Haswell
/// `dgemm`.
pub fn dot(a: &Affine, b: &Affine) -> Affine {
    if !crate::fused() {
        let mut c = [0.0f64; 16];
        rlx_cpu::numpy_openblas::dgemm(
            ROW_MAJOR,
            NO_TRANS,
            NO_TRANS,
            4,
            4,
            4,
            &flat(a),
            4,
            &flat(b),
            4,
            &mut c,
            4,
        );
        return std::array::from_fn(|i| std::array::from_fn(|j| c[4 * i + j]));
    }
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let even = a[i][2].mul_add(b[2][j], a[i][0] * b[0][j]);
            let odd = a[i][3].mul_add(b[3][j], a[i][1] * b[1][j]);
            even + odd
        })
    })
}

/// `np.linalg.inv` (numpy's `dgesv`: Accelerate's, or on Linux OpenBLAS's); `None` where
/// LAPACK reports a singular matrix.
pub fn inv(a: &Affine) -> Option<Affine> {
    if !crate::fused() {
        // OpenBLAS's `dgesv` with the identity's four columns at once (`trsm`)
        let mut col: Vec<f64> = (0..16).map(|k| a[k % 4][k / 4]).collect();
        let mut x: Vec<f64> = (0..16)
            .map(|k| f64::from(u8::from(k % 4 == k / 4)))
            .collect();
        if rlx_cpu::numpy_openblas::dgesv_nrhs(4, &mut col, &mut x, 4)? != 0 {
            return None;
        }
        return Some(std::array::from_fn(|i| {
            std::array::from_fn(|j| x[i + 4 * j])
        }));
    }
    let flat: Vec<f64> = a.iter().flatten().copied().collect();
    let v = rlx_cpu::numpy_blas::inv_numpy(&flat, 4).ok()?;
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| v[i * 4 + j])
    }))
}

/// [`inv`], an error naming `what` when singular.
pub fn inv_or(a: &Affine, what: &'static str) -> crate::Result<Affine> {
    inv(a).ok_or(crate::Error::Singular(what))
}

/// `get_direction_and_spacings(affine, 3)[1]`: the voxel sizes nibabel writes to `pixdim`
/// (`sqrt(sum(RZS * RZS, axis=0))`, stored as float32).
pub fn spacings(a: &Affine) -> [f64; 3] {
    std::array::from_fn(|c| {
        let s = a[0][c] * a[0][c] + a[1][c] * a[1][c] + a[2][c] * a[2][c];
        f64::from(s.sqrt() as f32)
    })
}

pub const EYE: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
