// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Eigendecomposition of general complex matrices: Householder reduction
//! to Hessenberg form (`zgehrd`), shifted QR to the Schur form (`zhseqr`)
//! and eigenvectors by back substitution (`ztrevc`).

use crate::householder::reflector;
use crate::{C64, LinalgError, ZMat};

/// `A = Q T Q^H` with `T` upper triangular and `Q` unitary.
#[derive(Clone, Debug)]
pub struct Schur {
    pub t: ZMat,
    pub q: ZMat,
}

/// Eigenvalues and eigenvectors (`vectors[:, k]` belongs to `values[k]`),
/// each vector of unit 2-norm with its largest component real.
#[derive(Clone, Debug)]
pub struct Eig {
    pub values: Vec<C64>,
    pub vectors: ZMat,
}

/// `A = Q H Q^H` with `H` upper Hessenberg.
pub fn hessenberg(a: &ZMat) -> Result<(ZMat, ZMat), LinalgError> {
    if !a.is_square() {
        return Err(LinalgError::NotSquare);
    }
    let n = a.rows();
    let mut h = a.clone();
    let mut q = ZMat::identity(n);
    for k in 0..n.saturating_sub(2) {
        let x: Vec<C64> = (k + 1..n).map(|i| h[(i, k)]).collect();
        let (p, beta) = reflector(k + 1, &x);
        p.apply_left(&mut h, k + 1);
        p.apply_right(&mut h, 0);
        h[(k + 1, k)] = beta;
        for i in k + 2..n {
            h[(i, k)] = C64::ZERO;
        }
        p.apply_right(&mut q, 0);
    }
    Ok((h, q))
}

/// `(c, s)` of the unitary `[[c, s], [-conj(s), c]]` taking `(x, y)` to `(r, 0)`.
fn zgivens(x: C64, y: C64) -> (f64, C64) {
    if y.is_zero() {
        return (1.0, C64::ZERO);
    }
    if x.is_zero() {
        return (0.0, C64::ONE);
    }
    let ax = x.abs();
    let h = ax.hypot(y.abs());
    (ax / h, (x / ax) * y.conj() / h)
}

/// Applies `G` to rows `k`, `k + 1` (columns `c0..`) and `G^H` to columns
/// `k`, `k + 1` (rows `..r1`) of `h`, and `G^H` to columns of `q`.
fn similarity(h: &mut ZMat, q: &mut ZMat, k: usize, c: f64, s: C64, c0: usize, r1: usize) {
    let n = h.cols();
    for j in c0..n {
        let a = h[(k, j)];
        let b = h[(k + 1, j)];
        h[(k, j)] = a * c + s * b;
        h[(k + 1, j)] = b * c - s.conj() * a;
    }
    for i in 0..r1 {
        let a = h[(i, k)];
        let b = h[(i, k + 1)];
        h[(i, k)] = a * c + b * s.conj();
        h[(i, k + 1)] = b * c - a * s;
    }
    for i in 0..q.rows() {
        let a = q[(i, k)];
        let b = q[(i, k + 1)];
        q[(i, k)] = a * c + b * s.conj();
        q[(i, k + 1)] = b * c - a * s;
    }
}

/// The Schur decomposition.
pub fn schur(a: &ZMat) -> Result<Schur, LinalgError> {
    if !a.is_finite() {
        return Err(LinalgError::NotFinite);
    }
    let (mut h, mut q) = hessenberg(a)?;
    let n = h.rows();
    if n < 2 {
        return Ok(Schur { t: h, q });
    }
    let eps = f64::EPSILON;
    let mut hi = n - 1;
    let mut iter = 0;
    let mut total = 0;
    while hi > 0 {
        // deflate negligible subdiagonal entries
        let mut l = hi;
        while l > 0 {
            let sub = h[(l, l - 1)].abs1();
            let mut tst = h[(l - 1, l - 1)].abs1() + h[(l, l)].abs1();
            if tst == 0.0 {
                tst = h.norm_fro();
            }
            if sub <= eps * tst {
                h[(l, l - 1)] = C64::ZERO;
                break;
            }
            l -= 1;
        }
        if l == hi {
            hi -= 1;
            iter = 0;
            continue;
        }
        iter += 1;
        total += 1;
        if total > 30 * n * n.max(10) {
            return Err(LinalgError::NoConvergence);
        }
        // Wilkinson shift: the eigenvalue of the trailing 2x2 closer to its last entry
        let mu = if iter % 10 == 0 {
            h[(hi, hi)] + C64::real(h[(hi, hi - 1)].abs1())
        } else {
            let (a, b, c, d) = (
                h[(hi - 1, hi - 1)],
                h[(hi - 1, hi)],
                h[(hi, hi - 1)],
                h[(hi, hi)],
            );
            let half = (a - d) * 0.5;
            let disc = (half * half + b * c).sqrt();
            let m1 = d + half + disc;
            let m2 = d + half - disc;
            if (m1 - d).abs() <= (m2 - d).abs() {
                m1
            } else {
                m2
            }
        };
        // implicit single-shift QR sweep over l..=hi
        let mut x = h[(l, l)] - mu;
        let mut y = h[(l + 1, l)];
        for k in l..hi {
            if k > l {
                x = h[(k, k - 1)];
                y = h[(k + 1, k - 1)];
            }
            let (c, s) = zgivens(x, y);
            let c0 = if k > l { k - 1 } else { k };
            let r1 = (k + 3).min(hi + 1).max(k + 2);
            similarity(&mut h, &mut q, k, c, s, c0, r1);
            if k > l {
                h[(k + 1, k - 1)] = C64::ZERO;
            }
        }
    }
    // clean the strictly lower triangle
    for i in 1..n {
        for j in 0..i {
            h[(i, j)] = C64::ZERO;
        }
    }
    Ok(Schur { t: h, q })
}

/// Eigenvalues.
pub fn eigvals(a: &ZMat) -> Result<Vec<C64>, LinalgError> {
    let s = schur(a)?;
    Ok((0..s.t.rows()).map(|i| s.t[(i, i)]).collect())
}

/// Eigenvalues and eigenvectors.
pub fn eig(a: &ZMat) -> Result<Eig, LinalgError> {
    let Schur { t, q } = schur(a)?;
    let n = t.rows();
    let values: Vec<C64> = (0..n).map(|i| t[(i, i)]).collect();
    let tnorm = t.norm_fro();
    let smin = (f64::EPSILON * tnorm).max(f64::MIN_POSITIVE);
    let mut x = ZMat::zeros(n, n);
    for k in 0..n {
        // solve (T - λ_k I) x = 0 with x_k = 1 and x_j = 0 for j > k
        let lk = values[k];
        x[(k, k)] = C64::ONE;
        for j in (0..k).rev() {
            let mut acc = C64::ZERO;
            for i in j + 1..=k {
                acc += t[(j, i)] * x[(i, k)];
            }
            let mut den = t[(j, j)] - lk;
            if den.abs() < smin {
                den = C64::real(smin);
            }
            x[(j, k)] = -(acc / den);
        }
    }
    let mut vectors = q.matmul(&x);
    for k in 0..n {
        let mut big = 0;
        let mut norm2 = 0.0;
        for i in 0..n {
            let a = vectors[(i, k)].abs();
            norm2 += a * a;
            if a > vectors[(big, k)].abs() {
                big = i;
            }
        }
        let norm = norm2.sqrt();
        let pivot = vectors[(big, k)];
        let ph = if pivot.is_zero() {
            C64::ONE
        } else {
            pivot.conj() / pivot.abs()
        };
        for i in 0..n {
            vectors[(i, k)] = vectors[(i, k)] * ph / norm;
        }
    }
    Ok(Eig { values, vectors })
}
