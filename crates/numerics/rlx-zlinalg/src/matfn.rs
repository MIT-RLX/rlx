// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Matrix powers.

use crate::{C64, LinalgError, ZMat, eig, inv, schur, singular_values};

/// Integer matrix power, multiplied in the order `numpy.linalg.matrix_power`
/// uses (negative powers invert first).
pub fn matrix_power(a: &ZMat, n: i64) -> Result<ZMat, LinalgError> {
    if !a.is_square() {
        return Err(LinalgError::NotSquare);
    }
    let a = if n < 0 { inv(a)? } else { a.clone() };
    let mut n = n.unsigned_abs();
    match n {
        0 => return Ok(ZMat::identity(a.rows())),
        1 => return Ok(a),
        2 => return Ok(a.matmul(&a)),
        3 => return Ok(a.matmul(&a).matmul(&a)),
        _ => {}
    }
    let mut z: Option<ZMat> = None;
    let mut result: Option<ZMat> = None;
    while n > 0 {
        let zz = match z.take() {
            None => a.clone(),
            Some(z) => z.matmul(&z),
        };
        let bit = n % 2;
        n /= 2;
        if bit == 1 {
            result = Some(match result.take() {
                None => zz.clone(),
                Some(r) => r.matmul(&zz),
            });
        }
        z = Some(zz);
    }
    Ok(result.unwrap())
}

/// Principal matrix power `A^p` (the power of each eigenvalue takes the
/// principal branch), computed as `scipy.linalg.fractional_matrix_power`
/// does.
///
/// Integer powers are exact products. Others split `p` into an integer part
/// and a remainder in (-1, 1), chosen from the condition number, and compute
/// the remainder by the Schur-Pade algorithm (inverse scaling and squaring
/// of the triangular Schur factor, Higham and Lin 2011), which also handles
/// defective matrices. Singular matrices fall back to the eigendecomposition
/// for non-negative powers.
pub fn fractional_matrix_power(a: &ZMat, p: f64) -> Result<ZMat, LinalgError> {
    if !a.is_square() {
        return Err(LinalgError::NotSquare);
    }
    if p == p.trunc() && p.abs() < 9.0e15 {
        return matrix_power(a, p as i64);
    }
    let s = singular_values(a)?;
    let smin = s.last().copied().unwrap_or(0.0);
    if smin != 0.0 {
        let k2 = s[0] / smin;
        let (p1, p2) = (p - p.floor(), p - p.ceil());
        let (ai, b) = if p1 * k2.powf(1.0 - p1) <= -p2 * k2 {
            (p.floor() as i64, p1)
        } else {
            (p.ceil() as i64, p2)
        };
        if let Ok(r) = remainder_matrix_power(a, b) {
            let out = matrix_power(a, ai)?.matmul(&r);
            if out.is_finite() {
                return Ok(out);
            }
        }
    }
    if p < 0.0 {
        return Err(LinalgError::Singular);
    }
    let (ai, b) = (p.floor() as i64, p - p.floor());
    let out = matrix_power(a, ai)?.matmul(&eig_power(a, b)?);
    if out.is_finite() {
        Ok(out)
    } else {
        Err(LinalgError::NotFinite)
    }
}

/// `V diag(lambda^p) V^-1` from the eigendecomposition.
fn eig_power(a: &ZMat, p: f64) -> Result<ZMat, LinalgError> {
    let e = eig(a)?;
    let vinv = inv(&e.vectors)?;
    let lp: Vec<C64> = e.values.iter().map(|l| l.powf(p)).collect();
    Ok(e.vectors.matmul(&ZMat::diag(&lp)).matmul(&vinv))
}

fn is_upper_triangular(a: &ZMat) -> bool {
    (1..a.rows()).all(|i| (0..i).all(|j| a[(i, j)].is_zero()))
}

/// `A^t` for `-1 < t < 1` through the Schur form.
fn remainder_matrix_power(a: &ZMat, t: f64) -> Result<ZMat, LinalgError> {
    let n = a.rows();
    let (tri, z) = if is_upper_triangular(a) {
        (a.clone(), None)
    } else {
        let s = schur(a)?;
        (s.t, Some(s.q))
    };
    if (0..n).any(|i| tri[(i, i)].is_zero()) {
        return Err(LinalgError::Singular);
    }
    let u = remainder_matrix_power_triu(&tri, t)?;
    Ok(match z {
        Some(z) => z.matmul(&u).matmul(&z.adjoint()),
        None => u,
    })
}

/// Pade degree thresholds on the norm of `T^(1/2^s) - I`.
const THETA: [f64; 8] = [
    0.0, 1.51e-5, 2.24e-3, 1.88e-2, 6.04e-2, 1.24e-1, 2.00e-1, 2.79e-1,
];

fn has_principal_branch(d: &[C64]) -> bool {
    d.iter().all(|x| x.re > 0.0 || x.im != 0.0)
}

fn remainder_matrix_power_triu(t0: &ZMat, t: f64) -> Result<ZMat, LinalgError> {
    let n = t0.rows();
    let d: Vec<C64> = (0..n).map(|i| t0[(i, i)]).collect();
    let is_diag = (0..n).all(|i| (0..n).all(|j| i == j || t0[(i, j)].is_zero()));
    if is_diag {
        return Ok(ZMat::diag(&d.iter().map(|x| x.powf(t)).collect::<Vec<_>>()));
    }
    let (r, s, m) = inverse_squaring_helper(t0)?;
    let neg_r = ZMat::from_fn(n, n, |i, j| -r[(i, j)]);
    let mut u = fractional_power_pade(&neg_r, t, m)?;
    let principal = has_principal_branch(&d);
    for i in (0..=s).rev() {
        if i < s {
            u = u.matmul(&u);
        } else if principal {
            let p = t * (-(i as f64)).exp2();
            for (j, x) in d.iter().enumerate() {
                u[(j, j)] = x.powf(p);
            }
            for j in 0..n.saturating_sub(1) {
                u[(j, j + 1)] = fractional_power_superdiag_entry(d[j], d[j + 1], t0[(j, j + 1)], p);
            }
        }
    }
    Ok(u)
}

/// Exact 1-norm of `(T - I)^p`, standing in for scipy's estimate.
fn onenorm_m1_power(t: &ZMat, p: usize) -> f64 {
    let n = t.rows();
    let mut x = ZMat::identity(n);
    for _ in 0..p {
        let tx = t.matmul(&x);
        x = ZMat::from_fn(n, n, |i, j| tx[(i, j)] - x[(i, j)]);
    }
    (0..n)
        .map(|j| (0..n).map(|i| x[(i, j)].abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Repeated square roots of the triangular `T0` until close to the
/// identity: returns `T0^(1/2^s) - I`, `s` and the Pade degree.
fn inverse_squaring_helper(t0: &ZMat) -> Result<(ZMat, usize, usize), LinalgError> {
    let n = t0.rows();
    let d0: Vec<C64> = (0..n).map(|i| t0[(i, i)]).collect();
    if d0.iter().any(|x| x.is_zero()) {
        return Err(LinalgError::Singular);
    }
    let mut s0 = 0;
    let mut dd = d0.clone();
    while dd.iter().map(|x| (*x - C64::ONE).abs()).fold(0.0, f64::max) > THETA[7] {
        dd = dd.iter().map(|x| x.sqrt()).collect();
        s0 += 1;
    }
    let mut t = t0.clone();
    for _ in 0..s0 {
        t = sqrtm_triu(&t)?;
    }
    let mut s = s0;
    let mut k = 0;
    let d2 = onenorm_m1_power(&t, 2).powf(0.5);
    let mut d3 = onenorm_m1_power(&t, 3).powf(1.0 / 3.0);
    let a2 = d2.max(d3);
    let mut m = (1..=2).find(|i| a2 <= THETA[*i]);
    while m.is_none() {
        if s > s0 {
            d3 = onenorm_m1_power(&t, 3).powf(1.0 / 3.0);
        }
        let d4 = onenorm_m1_power(&t, 4).powf(0.25);
        let a3 = d3.max(d4);
        if a3 <= THETA[7] {
            let j1 = (3..=7).find(|i| a3 <= THETA[*i]).unwrap();
            if j1 <= 6 {
                m = Some(j1);
                break;
            } else if a3 / 2.0 <= THETA[5] && k < 2 {
                k += 1;
                t = sqrtm_triu(&t)?;
                s += 1;
                continue;
            }
        }
        let d5 = onenorm_m1_power(&t, 5).powf(0.2);
        let a4 = d4.max(d5);
        let eta = a3.min(a4);
        m = (6..=7).find(|i| eta <= THETA[*i]);
        if m.is_some() {
            break;
        }
        t = sqrtm_triu(&t)?;
        s += 1;
    }
    let mut r = ZMat::from_fn(n, n, |i, j| {
        if i == j {
            t[(i, j)] - C64::ONE
        } else {
            t[(i, j)]
        }
    });
    // the diagonal and first superdiagonal by formulas with less cancellation
    if has_principal_branch(&d0) {
        for (j, a) in d0.iter().enumerate() {
            r[(j, j)] = briggs_helper(*a, s);
        }
        let p = (-(s as f64)).exp2();
        for j in 0..n.saturating_sub(1) {
            r[(j, j + 1)] = fractional_power_superdiag_entry(d0[j], d0[j + 1], t0[(j, j + 1)], p);
        }
    }
    Ok((r, s, m.unwrap()))
}

/// Square root of an upper triangular matrix (column by column).
fn sqrtm_triu(t: &ZMat) -> Result<ZMat, LinalgError> {
    let n = t.rows();
    let mut r = ZMat::zeros(n, n);
    for i in 0..n {
        r[(i, i)] = t[(i, i)].sqrt();
    }
    for j in 0..n {
        for i in (0..j).rev() {
            let mut acc = C64::ZERO;
            for k in i + 1..j {
                acc += r[(i, k)] * r[(k, j)];
            }
            let den = r[(i, i)] + r[(j, j)];
            let num = t[(i, j)] - acc;
            if !den.is_zero() {
                r[(i, j)] = num / den;
            } else if num.is_zero() {
                r[(i, j)] = C64::ZERO;
            } else {
                return Err(LinalgError::Singular);
            }
        }
    }
    Ok(r)
}

/// `a^(1/2^k) - 1` with less subtractive cancellation (Al-Mohy 2012).
fn briggs_helper(a: C64, k: usize) -> C64 {
    match k {
        0 => a - C64::ONE,
        1 => a.sqrt() - C64::ONE,
        _ => {
            let (mut a, mut k_hat) = (a, k);
            if a.arg() >= core::f64::consts::FRAC_PI_2 {
                a = a.sqrt();
                k_hat = k - 1;
            }
            let z0 = a - C64::ONE;
            a = a.sqrt();
            let mut r = C64::ONE + a;
            for _ in 1..k_hat {
                a = a.sqrt();
                r *= C64::ONE + a;
            }
            z0 / r
        }
    }
}

/// Unwinding number of `z`.
fn unwindk(z: C64) -> f64 {
    ((z.im - core::f64::consts::PI) / (2.0 * core::f64::consts::PI)).ceil()
}

/// `ln(1 + z)`, accurate for small `z`.
fn ln_1p(z: C64) -> C64 {
    // |1 + z|^2 - 1 = 2x + x^2 + y^2
    let (x, y) = (z.re, z.im);
    C64::new(0.5 * (2.0 * x + x * x + y * y).ln_1p(), y.atan2(1.0 + x))
}

/// Inverse hyperbolic tangent, accurate for small `z`.
fn atanh(z: C64) -> C64 {
    (ln_1p(z) - ln_1p(-z)) * 0.5
}

/// Hyperbolic sine, accurate for small `z`.
fn sinh(z: C64) -> C64 {
    C64::new(z.re.sinh() * z.im.cos(), z.re.cosh() * z.im.sin())
}

/// Superdiagonal entry of the fractional power of a 2x2 triangular block.
fn fractional_power_superdiag_entry(l1: C64, l2: C64, t12: C64, p: f64) -> C64 {
    if l1 == l2 {
        t12 * p * l1.powf(p - 1.0)
    } else if (l2 - l1).abs() > (l1 + l2).abs() / 2.0 {
        t12 * (l2.powf(p) - l1.powf(p)) / (l2 - l1)
    } else {
        let z = (l2 - l1) / (l2 + l1);
        let (log1, log2) = (l1.ln(), l2.ln());
        let tmp_a = t12 * ((log2 + log1) * (p / 2.0)).exp();
        let u = unwindk(log2 - log1);
        let tmp_b = if u != 0.0 {
            (atanh(z) + C64::new(0.0, core::f64::consts::PI * u)) * p
        } else {
            atanh(z) * p
        };
        tmp_a * (sinh(tmp_b) * 2.0 / (l2 - l1))
    }
}

fn pade_constant(i: usize, t: f64) -> f64 {
    if i == 1 {
        -t
    } else if i.is_multiple_of(2) {
        let j = (i / 2) as f64;
        (-j + t) / (2.0 * (2.0 * j - 1.0))
    } else {
        let j = ((i - 1) / 2) as f64;
        (-j - t) / (2.0 * (2.0 * j + 1.0))
    }
}

/// Pade approximant of `(I - R)^t` by its continued fraction.
fn fractional_power_pade(r: &ZMat, t: f64, m: usize) -> Result<ZMat, LinalgError> {
    let n = r.rows();
    let scaled = |c: f64| ZMat::from_fn(n, n, |i, j| r[(i, j)] * c);
    let mut y = scaled(pade_constant(2 * m, t));
    for j in (1..2 * m).rev() {
        let rhs = scaled(pade_constant(j, t));
        let lhs = ZMat::from_fn(n, n, |i, k| {
            if i == k {
                C64::ONE + y[(i, k)]
            } else {
                y[(i, k)]
            }
        });
        y = solve_upper(&lhs, &rhs)?;
    }
    Ok(ZMat::from_fn(n, n, |i, k| {
        if i == k {
            C64::ONE + y[(i, k)]
        } else {
            y[(i, k)]
        }
    }))
}

/// Solves `U X = B` for upper triangular `U` by back substitution.
fn solve_upper(u: &ZMat, b: &ZMat) -> Result<ZMat, LinalgError> {
    let (n, m) = (u.rows(), b.cols());
    let mut x = ZMat::zeros(n, m);
    for c in 0..m {
        for i in (0..n).rev() {
            let mut acc = b[(i, c)];
            for k in i + 1..n {
                acc -= u[(i, k)] * x[(k, c)];
            }
            if u[(i, i)].is_zero() {
                return Err(LinalgError::Singular);
            }
            x[(i, c)] = acc / u[(i, i)];
        }
    }
    Ok(x)
}
