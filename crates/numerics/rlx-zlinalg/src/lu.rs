// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LU factorization with partial pivoting (LAPACK `zgetf2` / `zgetrs`).

use crate::{C64, LinalgError, ZMat};

/// Columns per panel of the factorization.
const PANEL: usize = 32;
/// Right-hand sides solved together (their rows stay in the cache).
const RHS_BLOCK: usize = 32;

/// `m[i][cols] -= m[i][j] m[j][cols]` (`i > j`), nothing when `m[i][j]` is zero.
#[inline]
fn sub_row(m: &mut ZMat, i: usize, j: usize, cols: core::ops::Range<usize>) {
    let l = m[(i, j)];
    if l.is_zero() || cols.is_empty() {
        return;
    }
    let n = m.cols();
    let (head, tail) = m.as_mut_slice().split_at_mut(i * n);
    let src = &head[j * n + cols.start..j * n + cols.end];
    let dst = &mut tail[cols.start..cols.end];
    for (x, u) in dst.iter_mut().zip(src) {
        *x -= l * *u;
    }
}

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
    // in panels of columns: the updates of a panel's steps to the columns
    // after it are deferred and then applied a row at a time, each element
    // still receiving them in the order of the steps (so the factors are
    // those of the column by column elimination, with less memory traffic)
    for j0 in (0..n).step_by(PANEL) {
        let j1 = (j0 + PANEL).min(n);
        for j in j0..j1 {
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
                sub_row(&mut m, i, j, j + 1..j1);
            }
        }
        // the panel's rows of U, then the rows below
        for j in j0..j1 {
            for i in j + 1..j1 {
                sub_row(&mut m, i, j, j1..n);
            }
        }
        for i in j1..n {
            for j in j0..j1 {
                sub_row(&mut m, i, j, j1..n);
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
        self.substitute(&mut x, false);
        Ok(x)
    }

    /// `X <- U^-1 L^-1 X` (the rows already permuted), in blocks of
    /// columns, a row of the block at a time (reading the rows of `L` and
    /// `U`); each element is updated in the same order as by columns of `L`
    /// and `U`. With `zero_above`, the rows of a block's columns above the
    /// first column are zero (as for the identity) and stay so.
    fn substitute(&self, x: &mut ZMat, zero_above: bool) {
        let n = self.lu.rows();
        let w = x.cols();
        let data = x.as_mut_slice();
        for c0 in (0..w).step_by(RHS_BLOCK) {
            let c1 = (c0 + RHS_BLOCK).min(w);
            let k0 = if zero_above { c0 } else { 0 };
            // forward substitution with the unit lower triangle
            for i in k0 + 1..n {
                let (head, tail) = data.split_at_mut(i * w);
                let row = &mut tail[c0..c1];
                for (k, l) in self.lu.row(i)[k0..i].iter().enumerate() {
                    if l.is_zero() {
                        continue;
                    }
                    let k = k0 + k;
                    for (x, v) in row.iter_mut().zip(&head[k * w + c0..k * w + c1]) {
                        *x -= *l * *v;
                    }
                }
            }
            // back substitution with the upper triangle
            for i in (0..n).rev() {
                let (head, tail) = data.split_at_mut((i + 1) * w);
                let row = &mut head[i * w + c0..i * w + c1];
                let lu = self.lu.row(i);
                for k in (i + 1..n).rev() {
                    let u = lu[k];
                    if u.is_zero() {
                        continue;
                    }
                    let k = k - i - 1;
                    for (x, v) in row.iter_mut().zip(&tail[k * w + c0..k * w + c1]) {
                        *x -= u * *v;
                    }
                }
                let d = lu[i];
                for x in row.iter_mut() {
                    *x /= d;
                }
            }
        }
    }

    /// `A^-1`, as [`Lu::solve`] of the identity: the columns of the
    /// identity are solved in order (their zeros above the diagonal are
    /// skipped), then put in the order of the permuted identity.
    fn inverse(&self) -> Result<ZMat, LinalgError> {
        if self.singular_at.is_some() {
            return Err(LinalgError::Singular);
        }
        let n = self.lu.rows();
        let mut y = ZMat::identity(n);
        self.substitute(&mut y, true);
        // row k of the permuted identity is row rows[k] of the identity, so
        // its column rows[k] is the solution for the unit vector e_k
        let mut rows: Vec<usize> = (0..n).collect();
        for (k, p) in self.piv.iter().enumerate() {
            rows.swap(k, *p);
        }
        let mut col = vec![0; n];
        for (k, r) in rows.iter().enumerate() {
            col[*r] = k;
        }
        Ok(ZMat::from_fn(n, n, |i, c| y[(i, col[c])]))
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
    lu(a)?.inverse()
}

/// Solves `A X = B`.
pub fn solve(a: &ZMat, b: &ZMat) -> Result<ZMat, LinalgError> {
    lu(a)?.solve(b)
}

/// Determinant.
pub fn det(a: &ZMat) -> Result<C64, LinalgError> {
    Ok(lu(a)?.det())
}
