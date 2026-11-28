// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small dense f64 linear algebra for host-side table derivation and
//! inversion (matrices here are at most a few hundred wide). Row-major.

pub(crate) fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            if av == 0.0 {
                continue;
            }
            for j in 0..n {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
    c
}

pub(crate) fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

pub(crate) fn kron(a: &[f64], da: usize, b: &[f64], db: usize) -> Vec<f64> {
    let d = da * db;
    let mut out = vec![0.0; d * d];
    for i1 in 0..da {
        for j1 in 0..da {
            for i2 in 0..db {
                for j2 in 0..db {
                    out[(i1 * db + i2) * d + j1 * db + j2] = a[i1 * da + j1] * b[i2 * db + j2];
                }
            }
        }
    }
    out
}

pub(crate) fn eye(d: usize) -> Vec<f64> {
    (0..d * d)
        .map(|i| f64::from(u8::from(i / d == i % d)))
        .collect()
}

pub(crate) fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub(crate) fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Solve `A X = B` (`A` `[n, n]`, `B` `[n, m]`) by Gaussian elimination
/// with partial pivoting. `None` when a pivot falls below `rel_tol · max|A|`.
pub(crate) fn solve(a: &[f64], b: &[f64], n: usize, m: usize, rel_tol: f64) -> Option<Vec<f64>> {
    let mut a = a.to_vec();
    let mut x = b.to_vec();
    let scale = a.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    if scale == 0.0 {
        return None;
    }
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))?;
        if a[p * n + c].abs() <= rel_tol * scale {
            return None;
        }
        if p != c {
            for k in 0..n {
                a.swap(p * n + k, c * n + k);
            }
            for k in 0..m {
                x.swap(p * m + k, c * m + k);
            }
        }
        let piv = a[c * n + c];
        for i in c + 1..n {
            let f = a[i * n + c] / piv;
            if f == 0.0 {
                continue;
            }
            for k in c..n {
                a[i * n + k] -= f * a[c * n + k];
            }
            for k in 0..m {
                x[i * m + k] -= f * x[c * m + k];
            }
        }
    }
    for c in (0..n).rev() {
        let piv = a[c * n + c];
        for k in 0..m {
            let mut s = x[c * m + k];
            for j in c + 1..n {
                s -= a[c * n + j] * x[j * m + k];
            }
            x[c * m + k] = s / piv;
        }
    }
    Some(x)
}

/// Least squares `min ‖A x − b‖` (`A` `[m, n]`, `m ≥ n`) by Householder QR,
/// which keeps the conditioning of `A` (normal equations square it). `None`
/// when `R` has a diagonal below `rel_tol · max|R_ii|`.
pub(crate) fn lstsq(a: &[f64], b: &[f64], m: usize, n: usize, rel_tol: f64) -> Option<Vec<f64>> {
    debug_assert!(m >= n);
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    for c in 0..n {
        let alpha = (c..m)
            .map(|i| a[i * n + c] * a[i * n + c])
            .sum::<f64>()
            .sqrt();
        if alpha == 0.0 {
            continue;
        }
        let alpha = if a[c * n + c] > 0.0 { -alpha } else { alpha };
        // v = x − α e_c, stored in column c below the diagonal.
        let mut v: Vec<f64> = (c..m).map(|i| a[i * n + c]).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        if vv == 0.0 {
            continue;
        }
        for j in c..n {
            let dot: f64 = (c..m).map(|i| v[i - c] * a[i * n + j]).sum();
            let f = 2.0 * dot / vv;
            for i in c..m {
                a[i * n + j] -= f * v[i - c];
            }
        }
        let dot: f64 = (c..m).map(|i| v[i - c] * b[i]).sum();
        let f = 2.0 * dot / vv;
        for i in c..m {
            b[i] -= f * v[i - c];
        }
    }
    let rmax = (0..n).map(|i| a[i * n + i].abs()).fold(0.0, f64::max);
    if (0..n).any(|i| a[i * n + i].abs() <= rel_tol * rmax) {
        return None;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|j| a[i * n + j] * x[j]).sum();
        x[i] = (b[i] - s) / a[i * n + i];
    }
    Some(x)
}

/// Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations:
/// `(eigenvalues, eigenvectors as columns)`.
pub(crate) fn sym_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = eye(n);
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j] * a[i * n + j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// Symmetric positive semi-definite square root (negative eigenvalues,
/// from rounding, are clamped to zero).
pub(crate) fn sqrt_psd(a: &[f64], n: usize) -> Vec<f64> {
    let sym: Vec<f64> = (0..n * n)
        .map(|i| 0.5 * (a[i] + a[(i % n) * n + i / n]))
        .collect();
    let (w, v) = sym_eigen(&sym, n);
    let mut out = vec![0.0; n * n];
    for (k, &lam) in w.iter().enumerate() {
        let s = lam.max(0.0).sqrt();
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] += v[i * n + k] * s * v[j * n + k];
            }
        }
    }
    out
}

/// Minimal f64 complex arithmetic for the host-side inversions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn from_polar(r: f64, th: f64) -> Self {
        Self::new(r * th.cos(), r * th.sin())
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    pub fn div(self, o: Self) -> Self {
        let n = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / n,
            (self.im * o.re - self.re * o.im) / n,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_and_sqrt_psd() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let b = [1.0, 2.0, 3.0];
        let x = solve(&a, &b, 3, 1, 1e-14).unwrap();
        assert!(max_abs_diff(&matmul(&a, &x, 3, 3, 1), &b) < 1e-14);
        let r = sqrt_psd(&a, 3);
        assert!(max_abs_diff(&matmul(&r, &r, 3, 3, 3), &a) < 1e-13);
        assert!(solve(&[1.0, 2.0, 2.0, 4.0], &[1.0, 1.0], 2, 1, 1e-12).is_none());
        // Overdetermined consistent system: exact solution.
        let a = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let x = lstsq(&a, &[2.0, 3.0, 5.0], 3, 2, 1e-14).unwrap();
        assert!(max_abs_diff(&x, &[2.0, 3.0]) < 1e-14);
    }
}
