// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Exact k-NN by blocked brute force, with distance and top-k selection
//! fused: no `[n_queries, n]` distance matrix is ever stored, so memory is
//! `O(n_queries · k)` instead of `O(n_queries · n)`.
//!
//! Queries are processed in blocks on Rayon workers. Each worker streams the
//! data through in cache-sized blocks and scores a pair of queries against
//! four rows at a time with the 2×4 register-tiled kernels, keeping a bounded
//! heap per query. Distances are the same bits the one-pair kernels give, and
//! ties are broken by index, so results don't depend on blocking or threads.

use rayon::prelude::*;

use crate::distance::{Kernel, Metric, normalize};
use crate::graph::KnnGraph;
use crate::heap::TopK;

/// Queries per worker task.
const QUERY_BLOCK: usize = 32;
/// Data rows per cache block (scaled down for wide rows).
fn data_block(dim: usize) -> usize {
    ((192 * 1024) / (4 * dim.max(1))).clamp(16, 1024) & !3
}

/// Normalised copy for cosine, borrowed otherwise.
pub(crate) fn prepared(data: &[f32], dim: usize, metric: Metric) -> std::borrow::Cow<'_, [f32]> {
    if metric.normalizes() {
        let mut v = data.to_vec();
        v.par_chunks_mut(dim.max(1)).for_each(normalize);
        std::borrow::Cow::Owned(v)
    } else {
        std::borrow::Cow::Borrowed(data)
    }
}

/// The `k` nearest rows of `data` to each row of `queries`.
///
/// With `exclude_self`, query `i` skips data row `i` (use it for a dataset's
/// own k-NN graph, `queries == data`). Rows with fewer than `k` candidates are
/// padded with [`crate::heap::EMPTY`] and infinite distances.
pub fn exact_knn(
    data: &[f32],
    queries: &[f32],
    dim: usize,
    k: usize,
    metric: Metric,
    exclude_self: bool,
) -> KnnGraph {
    assert!(dim > 0, "dim must be positive");
    assert_eq!(data.len() % dim, 0);
    assert_eq!(queries.len() % dim, 0);
    let n = data.len() / dim;
    let nq = queries.len() / dim;
    let data = prepared(data, dim, metric);
    let queries = prepared(queries, dim, metric);
    let kernel = metric.kernel();
    let block = data_block(dim);

    let mut indices = vec![crate::heap::EMPTY; nq * k];
    let mut distances = vec![f32::INFINITY; nq * k];
    indices
        .par_chunks_mut(QUERY_BLOCK * k.max(1))
        .zip(distances.par_chunks_mut(QUERY_BLOCK * k.max(1)))
        .enumerate()
        .for_each(|(b, (idx_out, dist_out))| {
            let q0 = b * QUERY_BLOCK;
            let q1 = (q0 + QUERY_BLOCK).min(nq);
            let mut heaps: Vec<TopK> = (q0..q1).map(|_| TopK::new(k)).collect();
            let skip = |qi: usize, j: usize| exclude_self && qi == j;
            for d0 in (0..n).step_by(block) {
                let d1 = (d0 + block).min(n);
                let row = |j: usize| &data[j * dim..(j + 1) * dim];
                let mut qi = q0;
                while qi < q1 {
                    let pair = qi + 1 < q1;
                    let qa = &queries[qi * dim..(qi + 1) * dim];
                    let qb = if pair {
                        &queries[(qi + 1) * dim..(qi + 2) * dim]
                    } else {
                        qa
                    };
                    let mut j = d0;
                    while j + 4 <= d1 {
                        let rows = [row(j), row(j + 1), row(j + 2), row(j + 3)];
                        let ds = if pair {
                            kernel.distance_2x4(qa, qb, rows)
                        } else {
                            [kernel.distance4(qa, rows); 2]
                        };
                        for (h, q) in [(qi, 0usize), (qi + 1, 1)]
                            .into_iter()
                            .take(1 + pair as usize)
                        {
                            let heap = &mut heaps[h - q0];
                            for r in 0..4 {
                                let d = ds[q][r];
                                if d <= heap.bound() && !skip(h, j + r) {
                                    heap.push(d, (j + r) as u32);
                                }
                            }
                        }
                        j += 4;
                    }
                    while j < d1 {
                        for (h, q) in [(qi, qa), (qi + 1, qb)].into_iter().take(1 + pair as usize) {
                            if !skip(h, j) {
                                let d = kernel.distance(q, row(j));
                                heaps[h - q0].push(d, j as u32);
                            }
                        }
                        j += 1;
                    }
                    qi += 2;
                }
            }
            for (h, heap) in heaps.iter().enumerate() {
                for (s, (d, i)) in heap.sorted().into_iter().enumerate() {
                    idx_out[h * k + s] = i;
                    dist_out[h * k + s] = metric.finish(d);
                }
            }
        });
    KnnGraph {
        n: nq,
        k,
        indices,
        distances,
    }
}

/// `C[m, n] = A[m, k] · B[n, k]ᵀ`, row-major (a BLAS `sgemm` with B
/// transposed), overwriting `C`. Arguments: `(a, b, c, m, k, n)`.
pub type GemmBt<'a> = &'a (dyn Fn(&[f32], &[f32], &mut [f32], usize, usize, usize) + Sync);

/// Queries per GEMM tile.
const GEMM_QUERY_TILE: usize = 1024;
/// Data rows per GEMM tile.
const GEMM_DATA_TILE: usize = 4096;

/// [`exact_knn`] with the dot products computed by a matrix multiply (e.g.
/// Accelerate on Apple's AMX units, or any BLAS), for wide rows where
/// distance computation is compute-bound.
///
/// Each tile of query × data dot products comes from one `gemm` call;
/// squared euclidean distances follow as `‖q‖² + ‖x‖² − 2 q·x`. Because that
/// expansion rounds differently from a direct difference, each query keeps
/// `k + max(8, k / 2)` candidates, which are then rescored with the exact
/// kernels — so the result (indices and distances) is that of
/// [`exact_knn`] unless a true neighbour falls outside the widened list by
/// rounding alone.
pub fn exact_knn_gemm(
    data: &[f32],
    queries: &[f32],
    dim: usize,
    k: usize,
    metric: Metric,
    exclude_self: bool,
    gemm: GemmBt<'_>,
) -> KnnGraph {
    assert!(dim > 0, "dim must be positive");
    assert!(data.len().is_multiple_of(dim) && queries.len().is_multiple_of(dim));
    let n = data.len() / dim;
    let nq = queries.len() / dim;
    let data = prepared(data, dim, metric);
    let queries = prepared(queries, dim, metric);
    let kernel = metric.kernel();
    let wide = (k + (k / 2).max(8)).min(n);
    let data_norms: Vec<f32> = data
        .par_chunks(dim)
        .map(|r| crate::distance::dot(r, r))
        .collect();
    let query_norms: Vec<f32> = queries
        .par_chunks(dim)
        .map(|r| crate::distance::dot(r, r))
        .collect();
    let mut heaps: Vec<TopK> = (0..nq).map(|_| TopK::new(wide)).collect();
    let mut tile = vec![0f32; GEMM_QUERY_TILE * GEMM_DATA_TILE];
    for q0 in (0..nq).step_by(GEMM_QUERY_TILE) {
        let q1 = (q0 + GEMM_QUERY_TILE).min(nq);
        let qa = &queries[q0 * dim..q1 * dim];
        for d0 in (0..n).step_by(GEMM_DATA_TILE) {
            let d1 = (d0 + GEMM_DATA_TILE).min(n);
            let cols = d1 - d0;
            let c = &mut tile[..(q1 - q0) * cols];
            gemm(qa, &data[d0 * dim..d1 * dim], c, q1 - q0, dim, cols);
            heaps[q0..q1]
                .par_iter_mut()
                .zip(c.par_chunks(cols))
                .enumerate()
                .for_each(|(r, (heap, dots))| {
                    let qi = q0 + r;
                    let qn = query_norms[qi];
                    for (j, &dot) in dots.iter().enumerate() {
                        let jj = d0 + j;
                        let d = match kernel {
                            Kernel::SqL2 => qn + data_norms[jj] - 2.0 * dot,
                            Kernel::OneMinusDot => 1.0 - dot,
                            Kernel::NegDot => -dot,
                        };
                        if d <= heap.bound() && !(exclude_self && qi == jj) {
                            heap.push(d, jj as u32);
                        }
                    }
                });
        }
    }
    // Rescore the widened lists exactly.
    let mut indices = vec![crate::heap::EMPTY; nq * k];
    let mut distances = vec![f32::INFINITY; nq * k];
    indices
        .par_chunks_mut(k.max(1))
        .zip(distances.par_chunks_mut(k.max(1)))
        .zip(heaps.par_iter())
        .enumerate()
        .for_each(|(qi, ((idx, dist), heap))| {
            let q = &queries[qi * dim..(qi + 1) * dim];
            let mut exact = TopK::new(k);
            for &(_, j) in heap.as_slice() {
                exact.push(
                    kernel.distance(q, &data[j as usize * dim..(j as usize + 1) * dim]),
                    j,
                );
            }
            for (s, (d, j)) in exact.sorted().into_iter().enumerate() {
                idx[s] = j;
                dist[s] = metric.finish(d);
            }
        });
    KnnGraph {
        n: nq,
        k,
        indices,
        distances,
    }
}

/// A portable [`GemmBt`] (blocked, Rayon-parallel, using this crate's
/// kernels) for tests and for targets without a BLAS.
pub fn naive_gemm_bt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    c[..m * n]
        .par_chunks_mut(n)
        .enumerate()
        .for_each(|(i, row)| {
            let ai = &a[i * k..(i + 1) * k];
            for (j, v) in row.iter_mut().enumerate() {
                *v = crate::distance::dot(ai, &b[j * k..(j + 1) * k]);
            }
        });
}

/// Exact top-`k` of one query by score, best first (for small exact scans).
pub fn exact_search(
    data: &[f32],
    dim: usize,
    query: &[f32],
    k: usize,
    kernel: Kernel,
) -> Vec<(f32, u32)> {
    let n = data.len() / dim;
    let mut heap = TopK::new(k);
    let mut j = 0;
    while j + 4 <= n {
        let rows = [
            &data[j * dim..(j + 1) * dim],
            &data[(j + 1) * dim..(j + 2) * dim],
            &data[(j + 2) * dim..(j + 3) * dim],
            &data[(j + 3) * dim..(j + 4) * dim],
        ];
        let ds = kernel.distance4(query, rows);
        for r in 0..4 {
            heap.push(ds[r], (j + r) as u32);
        }
        j += 4;
    }
    while j < n {
        heap.push(
            kernel.distance(query, &data[j * dim..(j + 1) * dim]),
            j as u32,
        );
        j += 1;
    }
    heap.sorted()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::mix;

    fn data(n: usize, dim: usize, salt: u64) -> Vec<f32> {
        (0..n * dim)
            .map(|i| ((mix(i as u64 ^ salt) >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
            .collect()
    }

    fn naive(
        data: &[f32],
        q: &[f32],
        dim: usize,
        k: usize,
        skip: Option<usize>,
        metric: Metric,
    ) -> Vec<u32> {
        let mut s: Vec<(f32, u32)> = data
            .chunks_exact(dim)
            .enumerate()
            .filter(|(j, _)| Some(*j) != skip)
            .map(|(j, v)| {
                let d = match metric {
                    Metric::Cosine => {
                        let nq = q.iter().map(|x| x * x).sum::<f32>().sqrt();
                        let nv = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                        1.0 - q.iter().zip(v).map(|(a, b)| a * b).sum::<f32>() / (nq * nv)
                    }
                    Metric::InnerProduct => -q.iter().zip(v).map(|(a, b)| a * b).sum::<f32>(),
                    _ => q.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum::<f32>(),
                };
                (d, j as u32)
            })
            .collect();
        s.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        s.into_iter().take(k).map(|(_, j)| j).collect()
    }

    #[test]
    fn matches_naive_for_every_metric_and_odd_shapes() {
        for (n, nq, dim) in [(103, 37, 13), (300, 65, 64), (9, 3, 5)] {
            let d = data(n, dim, 1);
            let q = data(nq, dim, 2);
            for metric in [
                Metric::SqEuclidean,
                Metric::Euclidean,
                Metric::Cosine,
                Metric::InnerProduct,
            ] {
                let k = 5.min(n);
                let g = exact_knn(&d, &q, dim, k, metric, false);
                for i in 0..nq {
                    let want = naive(&d, &q[i * dim..(i + 1) * dim], dim, k, None, metric);
                    let got = &g.indices[i * k..(i + 1) * k];
                    let overlap = got.iter().filter(|x| want.contains(x)).count();
                    // Float reordering may swap exact near-ties only.
                    assert!(
                        overlap + 1 >= k,
                        "metric {metric:?} n {n} q {i}: {got:?} vs {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn gemm_variant_matches_direct_kernels() {
        for (n, nq, dim) in [(5000, 300, 48), (700, 1100, 9)] {
            let d = data(n, dim, 4);
            let q = data(nq, dim, 5);
            for metric in [Metric::Euclidean, Metric::Cosine, Metric::InnerProduct] {
                let direct = exact_knn(&d, &q, dim, 10, metric, false);
                let gemm = exact_knn_gemm(&d, &q, dim, 10, metric, false, &naive_gemm_bt);
                assert_eq!(gemm.indices, direct.indices, "{metric:?} n {n}");
                assert_eq!(gemm.distances, direct.distances, "{metric:?} n {n}");
            }
            let selfg = exact_knn_gemm(&d, &d, dim, 7, Metric::Euclidean, true, &naive_gemm_bt);
            assert_eq!(selfg, exact_knn(&d, &d, dim, 7, Metric::Euclidean, true));
        }
    }

    #[test]
    fn self_graph_excludes_self() {
        let dim = 16;
        let d = data(200, dim, 3);
        let g = exact_knn(&d, &d, dim, 7, Metric::Euclidean, true);
        for i in 0..200 {
            let row = &g.indices[i * 7..(i + 1) * 7];
            assert!(!row.contains(&(i as u32)));
            assert_eq!(
                row,
                &naive(
                    &d,
                    &d[i * dim..(i + 1) * dim],
                    dim,
                    7,
                    Some(i),
                    Metric::Euclidean
                )[..]
            );
            assert!(
                g.distances[i * 7..(i + 1) * 7]
                    .windows(2)
                    .all(|w| w[0] <= w[1])
            );
        }
    }
}
