// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Singular value decomposition: Householder bidiagonalization (as in
//! LAPACK `zgebrd`) followed by implicit-shift QR on the real bidiagonal
//! (Golub–Kahan, as in `zbdsqr`).

use crate::householder::{Reflector, reflector};
use crate::{C64, LinalgError, ZMat};

/// `A = U diag(s) V^H`, singular values in nonincreasing order.
#[derive(Clone, Debug)]
pub struct Svd {
    pub u: ZMat,
    pub s: Vec<f64>,
    pub v: ZMat,
}

/// The singular value decomposition. With `full_matrices`, `U` and `V` are
/// square; otherwise they have `min(rows, cols)` columns.
pub fn svd(a: &ZMat, full_matrices: bool) -> Result<Svd, LinalgError> {
    if a.rows() < a.cols() {
        let t = svd(&a.adjoint(), full_matrices)?;
        return Ok(Svd {
            u: t.v,
            s: t.s,
            v: t.u,
        });
    }
    let (s, u, v) = decompose(a, true, full_matrices)?;
    Ok(Svd {
        u: u.unwrap(),
        s,
        v: v.unwrap(),
    })
}

/// Singular values only, in nonincreasing order.
pub fn singular_values(a: &ZMat) -> Result<Vec<f64>, LinalgError> {
    let a = if a.rows() < a.cols() {
        a.adjoint()
    } else {
        a.clone()
    };
    Ok(decompose(&a, false, false)?.0)
}

/// 2-norm condition number (`numpy.linalg.cond`): infinite for singular matrices.
pub fn cond(a: &ZMat) -> Result<f64, LinalgError> {
    let s = singular_values(a)?;
    match (s.first(), s.last()) {
        (Some(&max), Some(&min)) if min > 0.0 => Ok(max / min),
        (Some(_), Some(_)) => Ok(f64::INFINITY),
        _ => Err(LinalgError::Empty),
    }
}

/// Rotates rows (columns of the transposed factors): `a <- c a + s b`,
/// `b <- -s a + c b`.
fn rot_rows(m: &mut Option<ZMat>, a: usize, b: usize, c: f64, s: f64) {
    let Some(m) = m else { return };
    let n = m.cols();
    let data = m.as_mut_slice();
    let (ra, rb) = if a < b {
        let (head, tail) = data.split_at_mut(b * n);
        (&mut head[a * n..(a + 1) * n], &mut tail[..n])
    } else {
        let (head, tail) = data.split_at_mut(a * n);
        (&mut tail[..n], &mut head[b * n..(b + 1) * n])
    };
    for (x, y) in ra.iter_mut().zip(rb) {
        let (p, q) = (*x, *y);
        *x = p * c + q * s;
        *y = q * c - p * s;
    }
}

/// `(c, s, r)` with `c y + s z = r` and `-s y + c z = 0`.
fn givens(y: f64, z: f64) -> (f64, f64, f64) {
    if z == 0.0 {
        return (1.0, 0.0, y);
    }
    let r = y.hypot(z);
    (y / r, z / r, r)
}

/// Decomposes `a` (rows >= cols): singular values and optionally `U`, `V`.
fn decompose(
    a: &ZMat,
    vectors: bool,
    full: bool,
) -> Result<(Vec<f64>, Option<ZMat>, Option<ZMat>), LinalgError> {
    let (m, n) = (a.rows(), a.cols());
    if n == 0 {
        let u = vectors.then(|| ZMat::eye(m, if full { m } else { 0 }));
        return Ok((vec![], u, vectors.then(|| ZMat::zeros(0, 0))));
    }
    if !a.is_finite() {
        return Err(LinalgError::NotFinite);
    }
    // bidiagonalization
    let mut w = a.clone();
    let mut left: Vec<Reflector> = Vec::with_capacity(n);
    let mut right: Vec<Reflector> = Vec::with_capacity(n);
    for k in 0..n {
        let x: Vec<C64> = (k..m).map(|i| w[(i, k)]).collect();
        let (p, beta) = reflector(k, &x);
        // P A in one pass over the rows and, from its row k, A Q in the same
        // pass (a row at a time, so each is read from memory once)
        let wl = (p.tau != 0.0).then(|| p.left_products(&w, k + 1));
        let left_row = |i: usize, row: &mut [C64]| {
            if let Some(wl) = &wl {
                p.left_row(&mut row[k + 1..], i - k, wl);
            }
        };
        if k + 1 < n {
            let row = w.row_mut(k);
            left_row(k, row);
            let x: Vec<C64> = row[k + 1..].iter().map(|v| v.conj()).collect();
            let (q, beta) = reflector(k + 1, &x);
            q.apply_right_after(&mut w, k + 1, left_row);
            w[(k, k + 1)] = beta.conj();
            for j in k + 2..n {
                w[(k, j)] = C64::ZERO;
            }
            right.push(q);
        }
        w[(k, k)] = beta;
        for i in k + 1..m {
            w[(i, k)] = C64::ZERO;
        }
        left.push(p);
    }
    let mut u = vectors.then(|| {
        // applied last to first, so the columns before a reflector's start
        // are still those of the identity, which it leaves as they are
        let mut y = ZMat::eye(m, if full { m } else { n });
        for p in left.iter().rev() {
            p.apply_left(&mut y, p.start);
        }
        y
    });
    let mut v = vectors.then(|| {
        let mut y = ZMat::identity(n);
        for q in right.iter().rev() {
            q.apply_left(&mut y, q.start);
        }
        y
    });
    // complex bidiagonal to real bidiagonal by diagonal unitary scaling
    let mut dc: Vec<C64> = (0..n).map(|k| w[(k, k)]).collect();
    let mut ec: Vec<C64> = (0..n.saturating_sub(1)).map(|k| w[(k, k + 1)]).collect();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n.saturating_sub(1)];
    for k in 0..n {
        let ak = dc[k].abs();
        if ak != 0.0 {
            let ph = dc[k] / ak;
            if let Some(u) = u.as_mut() {
                for i in 0..m {
                    u[(i, k)] *= ph;
                }
            }
            if k + 1 < n {
                ec[k] *= ph.conj();
            }
        }
        d[k] = ak;
        if k + 1 < n {
            let ak = ec[k].abs();
            if ak != 0.0 {
                let ph = ec[k] / ak;
                dc[k + 1] *= ph.conj();
                if let Some(v) = v.as_mut() {
                    for i in 0..n {
                        v[(i, k + 1)] *= ph.conj();
                    }
                }
            }
            e[k] = ak;
        }
    }
    // the rotations combine columns of U and V: with the factors transposed
    // they combine contiguous rows
    let mut ut = u.map(|u| u.transpose());
    let mut vt = v.map(|v| v.transpose());
    bidiagonal_qr(&mut d, &mut e, &mut ut, &mut vt)?;
    let mut u = ut.map(|u| u.transpose());
    let mut v = vt.map(|v| v.transpose());
    // nonnegative and sorted
    for k in 0..n {
        if d[k] < 0.0 {
            d[k] = -d[k];
            if let Some(v) = v.as_mut() {
                for i in 0..n {
                    v[(i, k)] = -v[(i, k)];
                }
            }
        }
    }
    for k in 0..n {
        let mut best = k;
        for j in k + 1..n {
            if d[j] > d[best] {
                best = j;
            }
        }
        if best != k {
            d.swap(k, best);
            if let Some(u) = u.as_mut() {
                u.swap_cols(k, best);
            }
            if let Some(v) = v.as_mut() {
                v.swap_cols(k, best);
            }
        }
    }
    Ok((d, u, v))
}

/// Diagonalizes a real upper bidiagonal matrix (`d` diagonal, `e`
/// superdiagonal), accumulating the rotations into `ut` and `vt`, the
/// transposes of `U` and `V`.
fn bidiagonal_qr(
    d: &mut [f64],
    e: &mut [f64],
    ut: &mut Option<ZMat>,
    vt: &mut Option<ZMat>,
) -> Result<(), LinalgError> {
    let n = d.len();
    if n < 2 {
        return Ok(());
    }
    let eps = f64::EPSILON;
    let max_iter = (75 * n * n).max(100);
    let mut iter = 0;
    loop {
        for i in 0..n - 1 {
            if e[i].abs() <= eps * (d[i].abs() + d[i + 1].abs()) {
                e[i] = 0.0;
            }
        }
        let mut hi = n - 1;
        while hi > 0 && e[hi - 1] == 0.0 {
            hi -= 1;
        }
        if hi == 0 {
            return Ok(());
        }
        let mut lo = hi - 1;
        while lo > 0 && e[lo - 1] != 0.0 {
            lo -= 1;
        }
        iter += 1;
        if iter > max_iter {
            return Err(LinalgError::NoConvergence);
        }
        if let Some(i) = (lo..hi).find(|i| d[*i] == 0.0) {
            // a zero on the diagonal: rotate the row's superdiagonal away from the left
            let mut x = e[i];
            e[i] = 0.0;
            for j in i + 1..=hi {
                let (c, s, r) = givens(d[j], x);
                d[j] = r;
                rot_rows(ut, j, i, c, s);
                if j < hi {
                    x = -s * e[j];
                    e[j] *= c;
                }
            }
            continue;
        }
        if d[hi] == 0.0 {
            // a zero at the end of the block: rotate its column away from the right
            let mut x = e[hi - 1];
            e[hi - 1] = 0.0;
            for j in (lo..hi).rev() {
                let (c, s, r) = givens(d[j], x);
                d[j] = r;
                rot_rows(vt, j, hi, c, s);
                if j > lo {
                    x = -s * e[j - 1];
                    e[j - 1] *= c;
                }
            }
            continue;
        }
        golub_kahan_step(d, e, lo, hi, ut, vt);
    }
}

/// One implicit-shift QR step on the block `lo..=hi` (Wilkinson shift).
fn golub_kahan_step(
    d: &mut [f64],
    e: &mut [f64],
    lo: usize,
    hi: usize,
    ut: &mut Option<ZMat>,
    vt: &mut Option<ZMat>,
) {
    let m = hi;
    let em2 = if m - 1 > lo { e[m - 2] } else { 0.0 };
    let t11 = d[m - 1] * d[m - 1] + em2 * em2;
    let t12 = d[m - 1] * e[m - 1];
    let t22 = d[m] * d[m] + e[m - 1] * e[m - 1];
    let delta = (t11 - t22) / 2.0;
    let mu = if t12 == 0.0 {
        t22
    } else {
        let sign = if delta >= 0.0 { 1.0 } else { -1.0 };
        t22 - t12 * t12 / (delta + sign * delta.hypot(t12))
    };
    let mut y = d[lo] * d[lo] - mu;
    let mut z = d[lo] * e[lo];
    for k in lo..m {
        let (c, s, r) = givens(y, z);
        if k > lo {
            e[k - 1] = r;
        }
        let (dk, ek) = (d[k], e[k]);
        d[k] = c * dk + s * ek;
        e[k] = -s * dk + c * ek;
        let low = s * d[k + 1];
        d[k + 1] *= c;
        rot_rows(vt, k, k + 1, c, s);
        let (c, s, r) = givens(d[k], low);
        d[k] = r;
        let (ek, dk1) = (e[k], d[k + 1]);
        e[k] = c * ek + s * dk1;
        d[k + 1] = -s * ek + c * dk1;
        let mut bulge = 0.0;
        if k + 1 < m {
            bulge = s * e[k + 1];
            e[k + 1] *= c;
        }
        rot_rows(ut, k, k + 1, c, s);
        if k + 1 < m {
            y = e[k];
            z = bulge;
        }
    }
}
