// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Agreement with NumPy and SciPy (references from `gen_numpy_reference.py`),
//! and the defining properties of each decomposition.

use rlx_zlinalg::*;
use std::collections::HashMap;

struct Reference {
    matrices: Vec<(String, ZMat)>,
    lines: HashMap<(String, String), Vec<String>>,
    powers: Vec<(String, f64, bool, Vec<C64>)>,
}

fn complex(v: &[String]) -> Vec<C64> {
    v.chunks(2)
        .map(|p| C64::new(p[0].parse().unwrap(), p[1].parse().unwrap()))
        .collect()
}

fn load() -> Reference {
    let text = include_str!("numpy_reference.txt");
    let mut r = Reference {
        matrices: vec![],
        lines: HashMap::new(),
        powers: vec![],
    };
    for line in text.lines() {
        let t: Vec<String> = line.split_whitespace().map(|s| s.to_string()).collect();
        let (kind, name) = (t[0].clone(), t[1].clone());
        match kind.as_str() {
            "matrix" => {
                let (m, n): (usize, usize) = (t[2].parse().unwrap(), t[3].parse().unwrap());
                r.matrices
                    .push((name, ZMat::from_row_major(m, n, complex(&t[4..]))));
            }
            "rhs" => {
                r.lines.insert((kind, name), t[2..].to_vec());
            }
            "power" | "fpower" => r.powers.push((
                name,
                t[2].parse().unwrap(),
                kind == "fpower",
                complex(&t[3..]),
            )),
            _ => {
                r.lines.insert((kind, name), t[2..].to_vec());
            }
        }
    }
    r
}

/// `||a - b|| / max(||b||, 1e-300)` over flattened values.
fn rel(a: &[C64], b: &[C64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|y| y.norm_sqr()).sum::<f64>().sqrt();
    num / den.max(1e-300)
}

fn sub(a: &ZMat, b: &ZMat) -> f64 {
    rel(a.as_slice(), b.as_slice())
}

fn cond_of(r: &Reference, name: &str) -> f64 {
    r.lines[&("cond".to_string(), name.to_string())][0]
        .parse()
        .unwrap()
}

#[test]
fn singular_values_and_condition_numbers() {
    let r = load();
    for (name, a) in &r.matrices {
        let expected: Vec<f64> = r.lines[&("svals".to_string(), name.clone())]
            .iter()
            .map(|s| s.parse().unwrap())
            .collect();
        let s = singular_values(a).unwrap();
        assert_eq!(s.len(), expected.len(), "{name}");
        let smax = expected[0];
        for (g, e) in s.iter().zip(&expected) {
            assert!(
                (g - e).abs() <= 1e-13 * smax * a.rows().max(a.cols()) as f64,
                "{name}: singular value {g} vs {e}"
            );
        }
        let c = cond(a).unwrap();
        let ce = cond_of(&r, name);
        if name == "singular" {
            assert!(c > 1e14, "{name}: cond {c}");
        } else {
            assert!(
                (c - ce).abs() / ce <= 1e-14 * ce.max(1.0) * 10.0,
                "{name}: cond {c} vs {ce}"
            );
        }
    }
}

#[test]
fn svd_reconstructs_with_unitary_factors() {
    let r = load();
    for (name, a) in &r.matrices {
        for full in [false, true] {
            let d = svd(a, full).unwrap();
            let k = d.s.len();
            let mut sm = ZMat::zeros(d.u.cols(), d.v.cols());
            for i in 0..k {
                sm[(i, i)] = C64::real(d.s[i]);
            }
            let back = d.u.matmul(&sm).matmul(&d.v.adjoint());
            assert!(
                sub(&back, a) < 1e-13,
                "{name} full={full}: reconstruction {}",
                sub(&back, a)
            );
            let uu = d.u.adjoint().matmul(&d.u);
            let vv = d.v.adjoint().matmul(&d.v);
            assert!(
                sub(&uu, &ZMat::identity(uu.rows())) < 1e-13,
                "{name} full={full}: U not unitary"
            );
            assert!(
                sub(&vv, &ZMat::identity(vv.rows())) < 1e-13,
                "{name} full={full}: V not unitary"
            );
            if full {
                assert!(
                    d.u.is_square() && d.v.is_square(),
                    "{name}: full factors not square"
                );
            }
        }
    }
}

#[test]
fn inverse_and_determinant() {
    let r = load();
    for (name, a) in r.matrices.iter().filter(|(_, a)| a.is_square()) {
        let expected = &r.lines[&("inv".to_string(), name.clone())];
        match inv(a) {
            Err(LinalgError::Singular) => assert_eq!(expected[0], "singular", "{name}"),
            Err(e) => panic!("{name}: {e}"),
            Ok(ai) => {
                assert_ne!(expected[0], "singular", "{name}: numpy found it singular");
                let tol = 1e-14 * cond_of(&r, name).max(1.0) * 10.0;
                assert!(
                    rel(ai.as_slice(), &complex(expected)) < tol,
                    "{name}: inverse differs {}",
                    rel(ai.as_slice(), &complex(expected))
                );
            }
        }
        let de = complex(&r.lines[&("det".to_string(), name.clone())]);
        let d = det(a).unwrap();
        let scale = de[0].abs().max(1e-300);
        if name != "singular" {
            // relative accuracy of a determinant is limited by the condition number
            let tol = 1e-14 * cond_of(&r, name).max(1.0) * 10.0;
            assert!(
                (d - de[0]).abs() / scale < tol.max(1e-12),
                "{name}: det {d:?} vs {:?}",
                de[0]
            );
        }
    }
}

#[test]
fn eigenvalues_and_vectors() {
    let r = load();
    for (name, a) in r.matrices.iter().filter(|(_, a)| a.is_square()) {
        let mut expected = complex(&r.lines[&("eigvals".to_string(), name.clone())]);
        let e = eig(a).unwrap();
        let anorm = a.norm_fro();
        // a repeated (defective) eigenvalue is only determined to sqrt(eps),
        // and one in a Jordan chain of length k to eps^(1/k)
        let defective = matches!(name.as_str(), "jordan" | "cluster");
        let tol = match name.as_str() {
            "singular" => 1e-7,
            _ if defective => 1e-5,
            _ => 1e-11,
        };
        for v in &e.values {
            let (k, d) = expected
                .iter()
                .enumerate()
                .map(|(k, x)| (k, (*x - *v).abs()))
                .fold((0, f64::INFINITY), |b, x| if x.1 < b.1 { x } else { b });
            assert!(
                d <= tol * anorm.max(1.0),
                "{name}: eigenvalue {v:?} not found ({d})"
            );
            expected.remove(k);
        }
        if name == "singular" || defective {
            continue;
        }
        let av = a.matmul(&e.vectors);
        let vl = e.vectors.matmul(&ZMat::diag(&e.values));
        assert!(
            sub(&av, &vl) < 1e-12,
            "{name}: A V != V L ({})",
            sub(&av, &vl)
        );
        let s = schur(a).unwrap();
        let back = s.q.matmul(&s.t).matmul(&s.q.adjoint());
        assert!(sub(&back, a) < 1e-13, "{name}: schur reconstruction");
    }
}

#[test]
fn pseudo_inverse_and_least_squares() {
    let r = load();
    for (name, a) in &r.matrices {
        let expected = complex(&r.lines[&("pinv".to_string(), name.clone())]);
        let got = pinv(a, 1e-15).unwrap();
        assert_eq!((got.rows(), got.cols()), (a.cols(), a.rows()), "{name}");
        // the pseudo-inverse of an ill-conditioned matrix is only as accurate as its condition number allows
        let tol = if name == "singular" {
            1e-8
        } else {
            1e-14 * cond_of(&r, name).max(1.0) * 10.0
        };
        assert!(
            rel(got.as_slice(), &expected) < tol,
            "{name}: pinv differs {}",
            rel(got.as_slice(), &expected)
        );
        let rhs = &r.lines[&("rhs".to_string(), name.clone())];
        let b = ZMat::from_row_major(a.rows(), rhs[0].parse().unwrap(), complex(&rhs[1..]));
        let (x, _, _) = lstsq(a, &b, 1e-3).unwrap();
        let expected = complex(&r.lines[&("lstsq".to_string(), name.clone())]);
        assert!(
            rel(x.as_slice(), &expected) < 1e-10,
            "{name}: lstsq differs {}",
            rel(x.as_slice(), &expected)
        );
    }
}

#[test]
fn matrix_powers() {
    let r = load();
    let mats: HashMap<String, ZMat> = r.matrices.iter().cloned().collect();
    for (name, p, fractional, expected) in &r.powers {
        let a = &mats[name];
        let got = if *fractional {
            fractional_matrix_power(a, *p).unwrap()
        } else {
            matrix_power(a, *p as i64).unwrap()
        };
        let tol = if *p < 0.0 {
            1e-14 * cond_of(&r, name).powi(2).max(1.0) * 10.0
        } else {
            1e-12
        };
        assert!(
            rel(got.as_slice(), expected) < tol,
            "{name}^{p}: differs {}",
            rel(got.as_slice(), expected)
        );
    }
}
