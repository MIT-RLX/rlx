// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Inverse error functions (`scipy.special.erfinv`, `erfcinv`).
//!
//! Unlike the rest of the crate these are not Boost's `erf_inv` bit for bit:
//! an initial estimate (Giles, "Approximating the erfinv function", 2010) is
//! polished by Halley steps on [`erf`](crate::erf) / [`erfc`](crate::erfc),
//! which lands within a couple of ulp of SciPy.

use crate::erf::{erf, erfc};

const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// Giles' single precision estimate of `erfinv(x)`, with `w = -ln((1-x)(1+x))`.
fn giles(x: f64, w: f64) -> f64 {
    let p = if w < 5.0 {
        let w = w - 2.5;
        let mut p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w;
        p = -3.5233877e-06 + p * w;
        p = -4.39150654e-06 + p * w;
        p = 0.00021858087 + p * w;
        p = -0.00125372503 + p * w;
        p = -0.00417768164 + p * w;
        p = 0.246640727 + p * w;
        1.50140941 + p * w
    } else {
        let w = w.sqrt() - 3.0;
        let mut p = -0.000200214257;
        p = 0.000100950558 + p * w;
        p = 0.00134934322 + p * w;
        p = -0.00367342844 + p * w;
        p = 0.00573950773 + p * w;
        p = -0.0076224613 + p * w;
        p = 0.00943887047 + p * w;
        p = 1.00167406 + p * w;
        2.83297682 + p * w
    };
    p * x
}

/// Inverse of `erf` on `[-1, 1]` (`±inf` at the ends, NaN outside).
pub fn erfinv(x: f64) -> f64 {
    if x.is_nan() || !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() > 0.5 {
        // the tail is better conditioned through erfc
        let r = erfcinv(1.0 - x.abs());
        return r.copysign(x);
    }
    let w = -((1.0 - x) * (1.0 + x)).ln();
    let mut y = giles(x, w);
    for _ in 0..3 {
        let f = erf(y) - x;
        let d = TWO_OVER_SQRT_PI * (-y * y).exp();
        // Halley: f'' = -2 y f'
        let step = f / (d + y * f);
        y -= step;
        if step.abs() <= f64::EPSILON * y.abs() {
            break;
        }
    }
    y
}

/// Inverse of `erfc` on `[0, 2]` (`±inf` at the ends, NaN outside).
pub fn erfcinv(q: f64) -> f64 {
    if q.is_nan() || !(0.0..=2.0).contains(&q) {
        return f64::NAN;
    }
    if q == 0.0 {
        return f64::INFINITY;
    }
    if q == 2.0 {
        return f64::NEG_INFINITY;
    }
    if q == 1.0 {
        return 0.0;
    }
    if q > 1.0 {
        return -erfcinv(2.0 - q);
    }
    if q > 0.5 {
        return erfinv(1.0 - q);
    }
    // x = 1 - q, and (1 - x)(1 + x) = q (2 - q) without cancellation
    let w = -(q * (2.0 - q)).ln();
    let mut y = if w < 40.0 {
        giles(1.0 - q, w)
    } else {
        // asymptotically erfc(y) ~ exp(-y^2) / (y sqrt(pi))
        let sqrt_pi = std::f64::consts::PI.sqrt();
        let mut y = (-(q * sqrt_pi).ln()).sqrt();
        for _ in 0..3 {
            y = (-(q * sqrt_pi * y).ln()).sqrt();
        }
        y
    };
    // Newton on ln(erfc(y)) = ln(q): well scaled however small q is
    let lnq = q.ln();
    for _ in 0..8 {
        let e = erfc(y);
        if e == 0.0 {
            break;
        }
        let d = -TWO_OVER_SQRT_PI * (-y * y).exp() / e;
        let step = (e.ln() - lnq) / d;
        y -= step;
        if step.abs() <= f64::EPSILON * y.abs() {
            break;
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverts() {
        for &x in &[
            1e-300, 1e-200, 1e-100, 1e-30, 1e-12, 1e-6, 0.001, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.3,
            1.9, 1.999999,
        ] {
            let y = erfcinv(x);
            // erfc magnifies an ulp of y by its condition number, about 2 y^2
            let cond = (2.0 * y * y).max(1.0);
            assert!(
                (erfc(y) - x).abs() <= 4.0 * f64::EPSILON * x * cond,
                "erfcinv({x}) = {y}: erfc = {}",
                erfc(y)
            );
        }
        for &x in &[-0.999999999, -0.9, -0.2, 1e-10, 0.25, 0.5, 0.75, 0.999] {
            let y = erfinv(x);
            assert!(
                (erf(y) - x).abs() <= 4.0 * f64::EPSILON * x.abs().max(1e-300),
                "erfinv({x}) = {y}"
            );
        }
    }

    #[test]
    fn scipy_values() {
        // scipy.special.erfcinv / erfinv (SciPy 1.18)
        let cases = [
            (erfcinv(1e-6), 3.458910737279501),
            (erfcinv(0.25), 0.8134198475976184),
            (erfinv(0.5), 0.4769362762044699),
            (erfcinv(1e-300), 26.209469960516124),
        ];
        for (got, want) in cases {
            assert!(
                (got - want).abs() <= 4.0 * f64::EPSILON * want,
                "{got} vs {want}"
            );
        }
    }
}
