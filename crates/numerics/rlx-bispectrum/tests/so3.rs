// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SO(3) on S²: invariance under rotations (exact grid shifts, and
//! arbitrary rotations of band-limited signals), and generic local
//! completeness of the selective set (real Jacobian rank `(L+1)² − 3`).

mod common;

use std::f64::consts::PI;

use common::{rel_err, signal};
use rlx_bispectrum::{Bispectrum, So3OnS2};

#[test]
fn longitude_shift_invariance() {
    for (lmax, nlat, nlon, sel) in [(4, 12, 16, true), (3, 10, 12, false), (6, 8, 8, true)] {
        let bsp = So3OnS2::new(lmax, nlat, nlon, sel).unwrap();
        let f = signal(nlat * nlon, 5);
        let base = bsp.eval(&f);
        for s in [1, 3, nlon - 1] {
            let shifted: Vec<f64> = (0..nlat * nlon)
                .map(|i| f[(i / nlon) * nlon + (i % nlon + nlon - s) % nlon])
                .collect();
            let e = rel_err(&bsp.eval(&shifted), &base);
            assert!(e < 1e-12, "lmax={lmax} shift {s}: {e:.3e}");
        }
    }
}

/// Rotation matrix from Euler-like angles (z·y·z).
fn rotation(a: f64, b: f64, c: f64) -> [[f64; 3]; 3] {
    let rz = |t: f64| {
        [
            [t.cos(), -t.sin(), 0.0],
            [t.sin(), t.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]
    };
    let ry = |t: f64| {
        [
            [t.cos(), 0.0, t.sin()],
            [0.0, 1.0, 0.0],
            [-t.sin(), 0.0, t.cos()],
        ]
    };
    let mul = |p: [[f64; 3]; 3], q: [[f64; 3]; 3]| {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| p[i][k] * q[k][j]).sum();
            }
        }
        r
    };
    mul(mul(rz(a), ry(b)), rz(c))
}

#[test]
fn band_limited_rotation_invariance() {
    // nlat = 32 Clenshaw–Curtis integrates every degree-≤ 2·lmax product
    // exactly, so analysis of a sampled band-limited signal is exact and
    // the invariant must not change under any rotation.
    let (lmax, nlat, nlon) = (6, 32, 64);
    for sel in [true, false] {
        let bsp = So3OnS2::new(lmax, nlat, nlon, sel).unwrap();
        let coeffs = signal((lmax + 1) * (lmax + 1), 77);
        let sample = |r: &[[f64; 3]; 3]| -> Vec<f64> {
            let mut f = Vec::with_capacity(nlat * nlon);
            for k in 0..nlat {
                let th = PI * k as f64 / (nlat - 1) as f64;
                for j in 0..nlon {
                    let ph = 2.0 * PI * j as f64 / nlon as f64;
                    let p = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
                    // (R·f)(p) = f(Rᵀ p)
                    let q: Vec<f64> = (0..3)
                        .map(|i| (0..3).map(|k| r[k][i] * p[k]).sum())
                        .collect();
                    let (qt, qp) = (q[2].clamp(-1.0, 1.0).acos(), q[1].atan2(q[0]));
                    f.push(bsp.synthesize_at(&coeffs, qt, qp));
                }
            }
            f
        };
        let base = bsp.eval(&sample(&rotation(0.0, 0.0, 0.0)));
        // Analysis recovers the synthesized coefficients.
        let x = bsp
            .invariant()
            .fourier_eval(&sample(&rotation(0.0, 0.0, 0.0)));
        assert!(rel_err(&x, &coeffs) < 1e-12, "analysis ∘ synthesis ≠ id");
        for (a, b, c) in [(0.3, 1.1, -0.7), (2.0, 0.4, 1.3), (-1.2, 2.7, 0.05)] {
            let e = rel_err(&bsp.eval(&sample(&rotation(a, b, c))), &base);
            assert!(e < 1e-11, "selective={sel} rotation ({a},{b},{c}): {e:.3e}");
        }
    }
}

/// Real Jacobian of the outputs w.r.t. the Fourier variables at `x`.
fn jacobian(bsp: &So3OnS2, x: &[f64]) -> Vec<Vec<f64>> {
    bsp.invariant()
        .jacobian_fourier(x)
        .chunks(x.len())
        .map(<[f64]>::to_vec)
        .collect()
}

fn rank(mut a: Vec<Vec<f64>>, rel_tol: f64) -> usize {
    let cols = a.first().map_or(0, Vec::len);
    let scale = a.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut r = 0;
    for c in 0..cols {
        let Some(p) = (r..a.len()).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())) else {
            break;
        };
        if a[p][c].abs() <= rel_tol * scale {
            continue;
        }
        a.swap(r, p);
        for i in r + 1..a.len() {
            let f = a[i][c] / a[r][c];
            if f != 0.0 {
                for k in c..cols {
                    a[i][k] -= f * a[r][k];
                }
            }
        }
        r += 1;
    }
    r
}

#[test]
fn selective_set_is_generically_locally_complete() {
    for lmax in 4..=10 {
        let bsp = So3OnS2::new(lmax, 2 * lmax + 4, 4 * lmax + 4, true).unwrap();
        let d = (lmax + 1) * (lmax + 1);
        let x = signal(d, 100 + lmax as u64);
        let r = rank(jacobian(&bsp, &x), 1e-10);
        assert_eq!(
            r,
            d - 3,
            "lmax={lmax}: Jacobian rank {r}, expected {}",
            d - 3
        );
    }
}
