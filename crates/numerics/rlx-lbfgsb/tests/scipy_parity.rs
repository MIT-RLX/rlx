// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! rlx-lbfgsb against `scipy.optimize.minimize(method="L-BFGS-B")` on 300 generated
//! problems (parity/models/scipy/lbfgsb_fixture.py in exg): the objective is evaluated
//! bit-identically on both sides, so the optimizer alone is compared — x bit for bit, the
//! iteration and evaluation counts, the status.

use serde_json::Value;

/// Python `float.hex()` (`0x1.8p+3`, `-0x0.0p+0`, `inf`, `-inf`).
fn hexf(s: &str) -> f64 {
    match s {
        "inf" => return f64::INFINITY,
        "-inf" => return f64::NEG_INFINITY,
        _ => {}
    }
    let (neg, s) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
    let s = s.trim_start_matches("0x");
    let (mant, exp) = s.split_once('p').unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let mut bits: u64 = u64::from_str_radix(int, 16).unwrap();
    let mut e: i32 = exp.parse().unwrap();
    for c in frac.chars() {
        bits = (bits << 4) | c.to_digit(16).unwrap() as u64;
        e -= 4;
    }
    // exact: at most 53 significant bits
    let v = bits as f64 * 2f64.powi(e);
    if neg { -v } else { v }
}

#[test]
fn matches_scipy() {
    // the vendor BLAS is part of the parity (see rlx_cpu::scipy_blas)
    assert!(
        rlx_cpu::scipy_blas::uses_accelerate() || !cfg!(target_vendor = "apple"),
        "Accelerate is off: rlx-lbfgsb is only at parity through it"
    );
    let path = format!(
        "{}/.cache/rlx-parity/lbfgsb.json",
        std::env::var("HOME").unwrap()
    );
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("SKIP: {path} missing");
        return;
    };
    let cases: Vec<Value> = serde_json::from_str(&text).unwrap();
    let arr = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| hexf(x.as_str().unwrap()))
            .collect::<Vec<f64>>()
    };
    let mut bad = Vec::new();
    for (k, c) in cases.iter().enumerate() {
        let (a, cc, x0) = (arr(&c["a"]), arr(&c["c"]), arr(&c["x0"]));
        let n = x0.len();
        let bounds: Option<Vec<(f64, f64)>> = c["bounds"].as_array().map(|b| {
            b.iter()
                .map(|p| (hexf(p[0].as_str().unwrap()), hexf(p[1].as_str().unwrap())))
                .collect()
        });
        let fg = |x: &[f64]| {
            let mut f = 0.0f64;
            let mut g = vec![0.0f64; n];
            for i in 0..n - 1 {
                let t = x[i + 1] - x[i] * x[i];
                f += a[i] * (t * t);
                g[i + 1] += 2.0 * a[i] * t;
                g[i] -= 4.0 * a[i] * t * x[i];
            }
            for i in 0..n {
                let e = x[i] - cc[i];
                f += e * e;
                g[i] += 2.0 * e;
            }
            (f, g)
        };
        let opts = rlx_lbfgsb::Options {
            maxiter: c["maxiter"].as_u64().unwrap() as usize,
            maxcor: c["maxcor"].as_u64().unwrap() as usize,
            ..Default::default()
        };
        let r = rlx_lbfgsb::minimize(fg, &x0, bounds.as_deref(), &opts);
        let want = arr(&c["x"]);
        let same =
            r.x.iter()
                .zip(&want)
                .all(|(p, q)| p.to_bits() == q.to_bits());
        let counts = r.nit as u64 == c["nit"].as_u64().unwrap()
            && r.nfev as u64 == c["nfev"].as_u64().unwrap()
            && r.status as i64 == c["status"].as_i64().unwrap();
        if !(same && counts) {
            bad.push(format!(
                "case {k}: x {same}, nit {} vs {}, nfev {} vs {}, status {} vs {}",
                r.nit, c["nit"], r.nfev, c["nfev"], r.status, c["status"]
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} cases differ:\n{}",
        bad.len(),
        cases.len(),
        bad.iter().take(12).cloned().collect::<Vec<_>>().join("\n")
    );
    eprintln!("{} L-BFGS-B cases identical", cases.len());
}
