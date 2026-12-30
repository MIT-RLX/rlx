// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A scalar for models that return only a score.

/// Nodes and weights of the `n`-point Gauss–Legendre rule on `[0, 1]`.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    assert!(n > 0, "gauss_legendre: need at least one node");
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..n {
        // Newton on P_n from the Chebyshev estimate of its i-th largest root.
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p, mut prev) = (1.0, 0.0);
            for j in 0..n {
                let j = j as f64;
                (p, prev) = (((2.0 * j + 1.0) * z * p - j * prev) / (j + 1.0), p);
            }
            dp = n as f64 * (z * p - prev) / (z * z - 1.0);
            let step = p / dp;
            z -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        nodes[n - 1 - i] = 0.5 * (z + 1.0);
        weights[n - 1 - i] = 1.0 / ((1.0 - z * z) * dp * dp);
    }
    (nodes, weights)
}

/// `log p_t` up to a constant, from a score: the line integral
/// `∫₀¹ ⟨score(b + u (x − b), t), x − b⟩ du` with `n_nodes` Gauss–Legendre
/// nodes.
///
/// `score(x, t, out)` writes one row per row of `x`; it is called once per
/// value with the `n_nodes · n` points of all the chains. `base` is `b`, the
/// origin when `None`. The result has the signature
/// [`BoundedEs::sample`](crate::BoundedEs::sample) takes, but it is `log p`:
/// negate it for `J`. It is exact only when the score is a gradient.
pub fn log_density_from_score(
    d: usize,
    n_nodes: usize,
    base: Option<Vec<f64>>,
    mut score: impl FnMut(&[f64], f64, &mut [f64]),
) -> impl FnMut(&[f64], f64, &mut [f64]) {
    let (nodes, weights) = gauss_legendre(n_nodes);
    let base = base.unwrap_or_else(|| vec![0.0; d]);
    assert_eq!(base.len(), d, "log_density_from_score: base must be [d]");
    let (mut points, mut s) = (Vec::new(), Vec::new());
    move |x, t, out| {
        points.clear();
        for u in &nodes {
            for row in x.chunks_exact(d) {
                points.extend(row.iter().zip(&base).map(|(x, b)| b + u * (x - b)));
            }
        }
        s.resize(points.len(), 0.0);
        score(&points, t, &mut s);
        out.fill(0.0);
        for (s, w) in s.chunks_exact(x.len().max(1)).zip(&weights) {
            for ((out, s), x) in out.iter_mut().zip(s.chunks_exact(d)).zip(x.chunks_exact(d)) {
                let dot: f64 = (0..d).map(|i| s[i] * (x[i] - base[i])).sum();
                *out += w * dot;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_is_exact_to_degree_2n_minus_1() {
        for n in 1..=32 {
            let (u, w) = gauss_legendre(n);
            for p in 0..2 * n {
                let got: f64 = u.iter().zip(&w).map(|(u, w)| w * u.powi(p as i32)).sum();
                assert!((got - 1.0 / (p + 1) as f64).abs() < 1e-14, "n={n} p={p}");
            }
        }
    }
}
