// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pseudo-inverse and least squares (`numpy.linalg.pinv`, `lstsq`).

use crate::{LinalgError, ZMat, svd};

/// Moore–Penrose pseudo-inverse. Singular values at most `rcond` times the
/// largest are treated as zero (`numpy.linalg.pinv` uses `rcond = 1e-15`).
pub fn pinv(a: &ZMat, rcond: f64) -> Result<ZMat, LinalgError> {
    if a.rows() == 0 || a.cols() == 0 {
        return Ok(ZMat::zeros(a.cols(), a.rows()));
    }
    let d = svd(a, false)?;
    let cutoff = rcond * d.s.iter().cloned().fold(0.0, f64::max);
    let k = d.s.len();
    // V diag(1/s) U^H
    let mut vs = d.v.clone();
    for j in 0..k {
        let inv = if d.s[j] > cutoff { 1.0 / d.s[j] } else { 0.0 };
        for i in 0..vs.rows() {
            vs[(i, j)] = vs[(i, j)] * inv;
        }
    }
    Ok(vs.matmul(&d.u.adjoint()))
}

/// Minimum-norm least squares solution of `A X = B`, as
/// `numpy.linalg.lstsq(a, b, rcond)` computes it, with the effective rank
/// and the singular values of `A`.
pub fn lstsq(a: &ZMat, b: &ZMat, rcond: f64) -> Result<(ZMat, usize, Vec<f64>), LinalgError> {
    if a.rows() != b.rows() {
        return Err(LinalgError::DimensionMismatch);
    }
    let d = svd(a, false)?;
    let smax = d.s.iter().cloned().fold(0.0, f64::max);
    let cutoff = rcond * smax;
    let rank = d.s.iter().filter(|s| **s > cutoff).count();
    let uhb = d.u.adjoint().matmul(b);
    let mut scaled = uhb;
    for i in 0..scaled.rows() {
        let inv = if d.s[i] > cutoff { 1.0 / d.s[i] } else { 0.0 };
        for j in 0..scaled.cols() {
            scaled[(i, j)] = scaled[(i, j)] * inv;
        }
    }
    Ok((d.v.matmul(&scaled), rank, d.s))
}
