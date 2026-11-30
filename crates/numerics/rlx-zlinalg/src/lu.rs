// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LU factorization with partial pivoting (LAPACK `zgetf2` / `zgetrs`).

use crate::{C64, LinalgError, ZMat};

/// `P A = L U` with `L` unit lower triangular, stored together in `lu`.
#[derive(Clone, Debug)]
pub struct Lu {
    /// `L` below the diagonal, `U` on and above it.
    pub lu: ZMat,
    /// Row `k` was interchanged with row `piv[k]` (in order).
    pub piv: Vec<usize>,
    /// Index of the first exactly zero pivot, if any (LAPACK's `info > 0`).
    pub singular_at: Option<usize>,
}

/// Factors a square matrix. Pivots are chosen by `|re| + |im|` as LAPACK's
/// `izamax` does; a zero pivot does not stop the factorization but is
/// reported in [`Lu::singular_at`].
pub fn lu(a: &ZMat) -> Result<Lu, LinalgError> {
    if !a.is_square() {
        return Err(LinalgError::NotSquare);
    }
    let n = a.rows();
    let mut m = a.clone();
    let mut piv = Vec::with_capacity(n);
    let mut singular_at = None;
    let sfmin = f64::MIN_POSITIVE;
    for j in 0..n {
        let mut p = j;
        let mut best = m[(j, j)].abs1();
        for i in j + 1..n {
            let v = m[(i, j)].abs1();
            if v > best {
                best = v;
                p = i;
            }
        }
        piv.push(p);
        if !m[(p, j)].is_zero() {
            m.swap_rows(j, p);
            let ajj = m[(j, j)];
            if ajj.abs() >= sfmin {
                let r = ajj.recip();
                for i in j + 1..n {
                    m[(i, j)] *= r;
                }
            } else {
                for i in j + 1..n {
                    m[(i, j)] /= ajj;
                }
            }
        } else if singular_at.is_none() {
            singular_at = Some(j);
        }
        for i in j + 1..n {
            let l = m[(i, j)];
            if l.is_zero() {
                continue;
            }
            for k in j + 1..n {
                let u = m[(j, k)];
                m[(i, k)] -= l * u;
            }
        }
    }
    Ok(Lu {
        lu: m,
        piv,
        singular_at,
    })
}

impl Lu {
    /// Solves `A X = B`.
    pub fn solve(&self, b: &ZMat) -> Result<ZMat, LinalgError> {
        if self.singular_at.is_some() {
            return Err(LinalgError::Singular);
        }
        let n = self.lu.rows();
        if b.rows() != n {
            return Err(LinalgError::DimensionMismatch);
        }
        let mut x = b.clone();
        for (k, p) in self.piv.iter().enumerate() {
            x.swap_rows(k, *p);
        }
        let nrhs = x.cols();
        // forward substitution with the unit lower triangle
        for k in 0..n {
            for i in k + 1..n {
                let l = self.lu[(i, k)];
                if l.is_zero() {
                    continue;
                }
                for c in 0..nrhs {
                    let v = x[(k, c)];
                    x[(i, c)] -= l * v;
                }
            }
        }
        // back substitution with the upper triangle
        for k in (0..n).rev() {
            let d = self.lu[(k, k)];
            for c in 0..nrhs {
                x[(k, c)] /= d;
            }
            for i in 0..k {
                let u = self.lu[(i, k)];
                if u.is_zero() {
                    continue;
                }
                for c in 0..nrhs {
                    let v = x[(k, c)];
                    x[(i, c)] -= u * v;
                }
            }
        }
        Ok(x)
    }

    /// Determinant.
    pub fn det(&self) -> C64 {
        let mut d = C64::ONE;
        for (k, p) in self.piv.iter().enumerate() {
            d *= self.lu[(k, k)];
            if *p != k {
                d = -d;
            }
        }
        d
    }
}

/// Matrix inverse, computed as `numpy.linalg.inv` does: by solving `A X = I`.
pub fn inv(a: &ZMat) -> Result<ZMat, LinalgError> {
    lu(a)?.solve(&ZMat::identity(a.rows()))
}

/// Solves `A X = B`.
pub fn solve(a: &ZMat, b: &ZMat) -> Result<ZMat, LinalgError> {
    lu(a)?.solve(b)
}

/// Determinant.
pub fn det(a: &ZMat) -> Result<C64, LinalgError> {
    Ok(lu(a)?.det())
}
