// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Step-for-step parity with the paper's NumPy code
//! (`scripts/reference_vectors.py` writes the vectors).

use rlx_bounded_es::{BoundedEs, Sde, log_density_from_score};

fn reference(name: &str) -> Vec<f64> {
    include_str!("vectors/reference.txt")
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .unwrap_or_else(|| panic!("no vector {name}"))
        .split(' ')
        .map(|v| v.parse().unwrap())
        .collect()
}

#[track_caller]
fn assert_close(name: &str, got: &[f64]) {
    let want = reference(name);
    assert_eq!(got.len(), want.len(), "{name}: length");
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-11, "{name}: off by {worst:e}");
}

fn start(n: usize, d: usize) -> Vec<f64> {
    (0..n * d)
        .map(|i| 1.5 * (1.3 * i as f64 + 0.2).sin())
        .collect()
}

fn quartic(x: &[f64], _t: f64, out: &mut [f64]) {
    for (r, out) in x.as_chunks::<3>().0.iter().zip(out) {
        let wells: f64 = r.iter().map(|x| 0.25 * x.powi(4) - 0.5 * x * x).sum();
        *out = wells + 0.3 * r[0] * r[2];
    }
}

fn quartic_grad(x: &[f64], _t: f64, out: &mut [f64]) {
    for (r, out) in x.as_chunks::<3>().0.iter().zip(out.as_chunks_mut::<3>().0) {
        for (o, x) in out.iter_mut().zip(r) {
            *o = x.powi(3) - x;
        }
        out[0] += 0.3 * r[2];
        out[2] += 0.3 * r[0];
    }
}

fn moving(d: usize) -> impl Fn(&[f64], f64, &mut [f64]) {
    move |x, t, out| {
        for (r, out) in x.chunks_exact(d).zip(out) {
            *out = 2.0 * r.iter().map(|x| (x - t.sin()).powi(2)).sum::<f64>();
        }
    }
}

#[test]
fn langevin_and_its_path() {
    let mut es = BoundedEs::new(0.0, 0.5, 200.0).seed(7);
    es.record_every = Some(50);
    let run = es.sample(&start(4, 3), 3, &Sde::langevin(), quartic);
    assert_close("langevin_x", &run.x);
    assert_close("langevin_t", &run.times);
    assert_close("langevin_path", &run.path.concat());
}

#[test]
fn averaged_equation() {
    let es = BoundedEs::new(0.0, 0.5, 200.0).seed(7);
    let run = es.sample_averaged(&start(4, 3), 3, &Sde::langevin(), quartic_grad);
    assert_close("averaged_x", &run.x);
}

#[test]
fn drift_time_varying_diffusion_gains_and_ratios() {
    let mut es = BoundedEs::new(0.25, 1.0, 150.0).gains(1.5, 2.0).seed(3);
    es.ratios = Some(vec![1.3, 0.8]);
    es.steps_per_period = 14;
    let sde = Sde::new(|t| 0.4 + 0.3 * t).with_drift(|x, t, out| {
        for (o, x) in out.iter_mut().zip(x) {
            *o = -0.5 * x * (1.0 + t);
        }
    });
    assert_close("driven_x", &es.sample(&start(5, 2), 2, &sde, moving(2)).x);
}

#[test]
fn one_coordinate() {
    let es = BoundedEs::new(0.0, 0.5, 100.0).seed(1);
    let run = es.sample(&start(3, 1), 1, &Sde::langevin(), moving(1));
    assert_close("one_dim_x", &run.x);
}

#[test]
fn line_integral_of_a_score() {
    let mut log_p = log_density_from_score(3, 5, Some(vec![0.1, -0.2, 0.3]), |x, t, out| {
        quartic_grad(x, t, out);
        out.iter_mut().for_each(|v| *v *= -(1.0 + t));
    });
    let mut out = [0.0; 4];
    log_p(&start(4, 3), 0.5, &mut out);
    assert_close("line_integral", &out);
}

/// Theorem 1: with shared noise, the gap to the limit equation closes like
/// `ω^{-1/2}`.
#[test]
fn gap_to_the_limit_closes_with_frequency() {
    let x0 = start(60, 3);
    let gap = |omega: f64| {
        let es = BoundedEs::new(0.0, 0.5, omega).seed(11);
        let a = es.sample(&x0, 3, &Sde::langevin(), quartic).x;
        let b = es.sample_averaged(&x0, 3, &Sde::langevin(), quartic_grad).x;
        let sq: f64 = a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum();
        (sq / a.len() as f64).sqrt()
    };
    let (lo, hi) = (gap(250.0), gap(4000.0));
    let slope = (hi / lo).ln() / 16f64.ln();
    println!("rms gap {lo:.4} at 250, {hi:.4} at 4000: slope {slope:.2}");
    assert!((-0.65..-0.35).contains(&slope), "slope {slope}");
}
