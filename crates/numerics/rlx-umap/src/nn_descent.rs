// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! NN-Descent approximate k-NN — [`rlx_knn::nn_descent`] (parallel,
//! deterministic, RP-forest seeded) in this crate's flat `i32` layout.

/// Approximate euclidean k-NN: `(indices, distances)` flat row-major `[n, k]`,
/// ascending by distance.
pub fn nn_descent(data: &[f32], n: usize, d: usize, k: usize) -> (Vec<i32>, Vec<f32>) {
    nn_descent_with(data, n, d, k, rlx_knn::Metric::Euclidean)
}

/// [`nn_descent`] under `metric`.
pub fn nn_descent_with(
    data: &[f32],
    n: usize,
    d: usize,
    k: usize,
    metric: rlx_knn::Metric,
) -> (Vec<i32>, Vec<f32>) {
    assert!(k < n, "k ({k}) must be < n ({n})");
    assert_eq!(data.len(), n * d, "data must be [n, d]");
    let g = rlx_knn::nn_descent(data, d, metric, &rlx_knn::NnDescentParams::new(k));
    (
        g.indices.into_iter().map(|j| j as i32).collect(),
        g.distances,
    )
}
