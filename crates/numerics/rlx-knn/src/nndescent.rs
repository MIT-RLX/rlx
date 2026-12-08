// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! NN-Descent (Dong, Moses & Li 2011) as PyNNDescent and rinnd run it.
//!
//! 1. A random-projection forest's leaves seed every row's neighbour heap
//!    (all pairs within a leaf), topped up with random rows.
//! 2. Each iteration samples, per row, up to `max_candidates` "new" (not yet
//!    joined) and "old" neighbours, forward and reverse, by a hashed priority.
//! 3. The local join scores new×new and new×old candidate pairs; pairs that
//!    would improve either endpoint's heap become updates.
//! 4. Updates are applied in parallel: each thread owns a contiguous range of
//!    rows and applies, in a fixed order, the updates aimed at its rows.
//!
//! Work runs in fixed row blocks and fixed task chunks, and every row's
//! updates arrive in the same order whatever the thread count, so the graph
//! is deterministic for a given seed.

use std::time::Instant;

use rayon::prelude::*;

use crate::distance::{Kernel, Metric};
use crate::exact::prepared;
use crate::graph::KnnGraph;
use crate::heap::{EMPTY, NeighborHeap, push_row};
use crate::tree::{Rng, forest_leaves, mix};

/// NN-Descent settings; `None` picks PyNNDescent's defaults for the data size.
#[derive(Clone, Debug)]
pub struct NnDescentParams {
    pub k: usize,
    /// RP trees seeding the graph (default `min(64, 5 + round(n^0.25))`).
    pub n_trees: Option<usize>,
    /// Largest leaf (default `clamp(5k, 60, 256)`).
    pub leaf_size: Option<usize>,
    /// Candidates sampled per row per iteration (default `min(k, 60)`).
    pub max_candidates: Option<usize>,
    /// Iteration cap (default `max(5, round(log2 n))`).
    pub n_iters: Option<usize>,
    /// Stop when an iteration changes fewer than `delta · n · k` entries.
    pub delta: f32,
    pub seed: u64,
}

impl NnDescentParams {
    pub fn new(k: usize) -> Self {
        NnDescentParams {
            k,
            n_trees: None,
            leaf_size: None,
            max_candidates: None,
            n_iters: None,
            delta: 0.001,
            seed: 42,
        }
    }
}

/// Per-phase timings and update counts.
#[derive(Clone, Debug, Default)]
pub struct NnDescentStats {
    pub forest_seconds: f64,
    pub init_seconds: f64,
    pub iteration_seconds: Vec<f64>,
    pub updates: Vec<usize>,
}

/// Rows per join block (as PyNNDescent): updates are applied between blocks,
/// which bounds update memory and lets later blocks use tighter thresholds.
const BLOCK_ROWS: usize = 16_384;
/// Rows per generation task inside a block.
const TASK_ROWS: usize = 64;

#[derive(Clone, Copy)]
struct Update {
    row: u32,
    other: u32,
    d: f32,
}

/// Owner partition of the rows.
#[derive(Clone, Copy)]
struct Owners {
    rows_per: usize,
    count: usize,
}

impl Owners {
    fn new(n: usize) -> Self {
        let count = rayon::current_num_threads().max(1).min(n.max(1));
        let rows_per = n.div_ceil(count).max(1);
        Owners {
            rows_per,
            count: n.div_ceil(rows_per).max(1),
        }
    }

    #[inline]
    fn of(&self, row: u32) -> usize {
        row as usize / self.rows_per
    }
}

/// Per-task buckets of updates by owner.
type Buckets = Vec<Vec<Update>>;

fn emit(b: &mut Buckets, owners: Owners, p: u32, q: u32, d: f32) {
    b[owners.of(p)].push(Update {
        row: p,
        other: q,
        d,
    });
    b[owners.of(q)].push(Update {
        row: q,
        other: p,
        d,
    });
}

/// Apply every task's buckets in task order; returns the entries changed.
fn apply(heap: &mut NeighborHeap, owners: Owners, tasks: &[Buckets]) -> usize {
    let k = heap.k;
    let chunk = owners.rows_per * k;
    heap.distances
        .par_chunks_mut(chunk)
        .zip(heap.indices.par_chunks_mut(chunk))
        .zip(heap.flags.par_chunks_mut(chunk))
        .enumerate()
        .map(|(o, ((dist, idx), flags))| {
            let base = o * owners.rows_per;
            let mut changed = 0;
            for t in tasks {
                for u in &t[o] {
                    let r = (u.row as usize - base) * k;
                    changed += push_row(
                        &mut dist[r..r + k],
                        &mut idx[r..r + k],
                        &mut flags[r..r + k],
                        u.d,
                        u.other,
                        true,
                    ) as usize;
                }
            }
            changed
        })
        .sum()
}

/// The approximate k-NN graph of `data`'s rows (self excluded).
pub fn nn_descent(data: &[f32], dim: usize, metric: Metric, params: &NnDescentParams) -> KnnGraph {
    nn_descent_with_stats(data, dim, metric, params).0
}

/// [`nn_descent`] plus phase timings.
pub fn nn_descent_with_stats(
    data: &[f32],
    dim: usize,
    metric: Metric,
    params: &NnDescentParams,
) -> (KnnGraph, NnDescentStats) {
    assert!(
        dim > 0 && data.len().is_multiple_of(dim),
        "data must be [n, dim]"
    );
    let n = data.len() / dim;
    let k = params.k;
    assert!(k >= 1 && k < n, "k ({k}) must be in 1..n ({n})");
    let data = prepared(data, dim, metric);
    let data = &data[..];
    let kernel = metric.kernel();
    let angular = matches!(metric, Metric::Cosine | Metric::InnerProduct);

    let n_trees = params
        .n_trees
        .unwrap_or_else(|| (5 + (n as f64).powf(0.25).round() as usize).min(64));
    let leaf_size = params
        .leaf_size
        .unwrap_or((5 * k).clamp(60, 256))
        .max(k + 1);
    let max_candidates = params.max_candidates.unwrap_or(k.min(60)).max(1);
    let n_iters = params
        .n_iters
        .unwrap_or(((n as f64).log2().round() as usize).max(5));
    let owners = Owners::new(n);
    let mut stats = NnDescentStats::default();
    let row = |i: u32| &data[i as usize * dim..(i as usize + 1) * dim];

    // 1. Forest leaves → all-pairs updates, in batches of leaves.
    let started = Instant::now();
    let leaves = forest_leaves(data, n, dim, n_trees, leaf_size, angular, params.seed);
    stats.forest_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut heap = NeighborHeap::new(n, k);
    let pairs_per_batch = 4_000_000usize;
    let mut start = 0;
    while start < leaves.len() {
        let mut end = start;
        let mut pairs = 0;
        while end < leaves.len() && pairs < pairs_per_batch {
            pairs += leaves[end].len() * leaves[end].len() / 2;
            end += 1;
        }
        let snapshot = &heap;
        let tasks: Vec<Buckets> = leaves[start..end]
            .par_chunks(8)
            .map(|group| {
                let mut b: Buckets = vec![Vec::new(); owners.count];
                for leaf in group {
                    for (a, &p) in leaf.iter().enumerate() {
                        let mut rest = &leaf[a + 1..];
                        while rest.len() >= 4 {
                            let qs = [rest[0], rest[1], rest[2], rest[3]];
                            let ds = kernel.distance4(row(p), qs.map(row));
                            for r in 0..4 {
                                if ds[r] < snapshot.worst(p as usize)
                                    || ds[r] < snapshot.worst(qs[r] as usize)
                                {
                                    emit(&mut b, owners, p, qs[r], ds[r]);
                                }
                            }
                            rest = &rest[4..];
                        }
                        for &q in rest {
                            let d = kernel.distance(row(p), row(q));
                            if d < snapshot.worst(p as usize) || d < snapshot.worst(q as usize) {
                                emit(&mut b, owners, p, q, d);
                            }
                        }
                    }
                }
                b
            })
            .collect();
        apply(&mut heap, owners, &tasks);
        start = end;
    }
    drop(leaves);
    random_fill(&mut heap, data, dim, kernel, params.seed);
    stats.init_seconds = started.elapsed().as_secs_f64();

    // 2–4. Iterate.
    let mut new_c = NeighborHeap::new(n, max_candidates);
    let mut old_c = NeighborHeap::new(n, max_candidates);
    for iter in 0..n_iters {
        let started = Instant::now();
        build_candidates(
            &mut heap,
            &mut new_c,
            &mut old_c,
            owners,
            params.seed ^ mix(iter as u64 + 1),
        );
        let mut changed = 0usize;
        for b0 in (0..n).step_by(BLOCK_ROWS) {
            let b1 = (b0 + BLOCK_ROWS).min(n);
            let snapshot = &heap;
            let (nc, oc) = (&new_c, &old_c);
            let tasks: Vec<Buckets> = (b0..b1)
                .step_by(TASK_ROWS)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|t0| {
                    let mut b: Buckets = vec![Vec::new(); owners.count];
                    let mut others: Vec<u32> = Vec::with_capacity(2 * max_candidates);
                    for i in t0..(t0 + TASK_ROWS).min(b1) {
                        let news: Vec<u32> = nc.indices
                            [i * max_candidates..(i + 1) * max_candidates]
                            .iter()
                            .copied()
                            .filter(|&x| x != EMPTY)
                            .collect();
                        if news.is_empty() {
                            continue;
                        }
                        let olds = oc.indices[i * max_candidates..(i + 1) * max_candidates]
                            .iter()
                            .copied()
                            .filter(|&x| x != EMPTY);
                        let olds: Vec<u32> = olds.collect();
                        for (a, &p) in news.iter().enumerate() {
                            others.clear();
                            others.extend_from_slice(&news[a + 1..]);
                            others.extend(olds.iter().copied().filter(|&q| q != p));
                            let wp = snapshot.worst(p as usize);
                            let mut rest = &others[..];
                            while rest.len() >= 4 {
                                let qs = [rest[0], rest[1], rest[2], rest[3]];
                                let ds = kernel.distance4(row(p), qs.map(row));
                                for r in 0..4 {
                                    if ds[r] < wp || ds[r] < snapshot.worst(qs[r] as usize) {
                                        emit(&mut b, owners, p, qs[r], ds[r]);
                                    }
                                }
                                rest = &rest[4..];
                            }
                            for &q in rest {
                                let d = kernel.distance(row(p), row(q));
                                if d < wp || d < snapshot.worst(q as usize) {
                                    emit(&mut b, owners, p, q, d);
                                }
                            }
                        }
                    }
                    b
                })
                .collect();
            changed += apply(&mut heap, owners, &tasks);
        }
        stats
            .iteration_seconds
            .push(started.elapsed().as_secs_f64());
        stats.updates.push(changed);
        if (changed as f64) <= params.delta as f64 * (n * k) as f64 {
            break;
        }
    }

    heap.sort_rows();
    let distances = heap.distances.iter().map(|&d| metric.finish(d)).collect();
    (
        KnnGraph {
            n,
            k,
            indices: heap.indices,
            distances,
        },
        stats,
    )
}

/// Top up rows the forest left short with random rows.
fn random_fill(heap: &mut NeighborHeap, data: &[f32], dim: usize, kernel: Kernel, seed: u64) {
    let n = heap.n;
    let k = heap.k;
    heap.distances
        .par_chunks_mut(k)
        .zip(heap.indices.par_chunks_mut(k))
        .zip(heap.flags.par_chunks_mut(k))
        .enumerate()
        .for_each(|(i, ((dist, idx), flags))| {
            if dist[0].is_finite() {
                return;
            }
            let mut rng = Rng::new(seed ^ mix(i as u64) ^ 0xF111);
            let xi = &data[i * dim..(i + 1) * dim];
            for _ in 0..(4 * k).max(16) {
                if dist[0].is_finite() {
                    break;
                }
                let j = rng.below(n);
                if j != i {
                    let d = kernel.distance(xi, &data[j * dim..(j + 1) * dim]);
                    push_row(dist, idx, flags, d, j as u32, true);
                }
            }
        });
}

/// Sample each row's new and old candidates (forward and reverse edges) by a
/// hashed priority, then mark the sampled forward new entries old.
fn build_candidates(
    heap: &mut NeighborHeap,
    new_c: &mut NeighborHeap,
    old_c: &mut NeighborHeap,
    owners: Owners,
    seed: u64,
) {
    let k = heap.k;
    let m = new_c.k;
    for h in [&mut *new_c, &mut *old_c] {
        h.indices.fill(EMPTY);
        h.distances.fill(f32::INFINITY);
    }
    let prio = |i: u32, j: u32| (mix(seed ^ ((i as u64) << 32 | j as u64)) >> 40) as f32;
    let chunk = owners.rows_per * m;
    let (hi, hf) = (&heap.indices, &heap.flags);
    new_c
        .distances
        .par_chunks_mut(chunk)
        .zip(new_c.indices.par_chunks_mut(chunk))
        .zip(
            old_c
                .distances
                .par_chunks_mut(chunk)
                .zip(old_c.indices.par_chunks_mut(chunk)),
        )
        .enumerate()
        .for_each(|(o, ((nd, ni), (od, oi)))| {
            let lo = (o * owners.rows_per) as u32;
            let hi_row = lo + (nd.len() / m) as u32;
            let mut scratch = vec![0u8; m];
            // Every owner scans all rows in order, keeping targets it owns:
            // pushes reach each target in the same order for any thread count.
            for i in 0..heap.n as u32 {
                for s in 0..k {
                    let j = hi[i as usize * k + s];
                    if j == EMPTY {
                        continue;
                    }
                    let new = hf[i as usize * k + s] != 0;
                    let p = prio(i.min(j), i.max(j));
                    let (cd, ci) = if new {
                        (&mut *nd, &mut *ni)
                    } else {
                        (&mut *od, &mut *oi)
                    };
                    for (target, cand) in [(i, j), (j, i)] {
                        if target >= lo && target < hi_row {
                            let r = (target - lo) as usize * m;
                            push_row(
                                &mut cd[r..r + m],
                                &mut ci[r..r + m],
                                &mut scratch,
                                p,
                                cand,
                                false,
                            );
                        }
                    }
                }
            }
        });
    // Sampled forward new entries have now been joined: mark them old.
    let nci = &new_c.indices;
    heap.indices
        .par_chunks(k)
        .zip(heap.flags.par_chunks_mut(k))
        .enumerate()
        .for_each(|(i, (idx, flags))| {
            let sampled = &nci[i * m..(i + 1) * m];
            for s in 0..k {
                if flags[s] != 0 && sampled.contains(&idx[s]) {
                    flags[s] = 0;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::exact_knn;

    fn clustered(n: usize, dim: usize) -> Vec<f32> {
        let g = |s: u64| ((mix(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
        (0..n)
            .flat_map(|i| {
                let c = mix(i as u64) % 20;
                (0..dim)
                    .map(move |j| 4.0 * g(c * 1000 + j as u64) + g(((i as u64) << 16) ^ j as u64))
            })
            .collect()
    }

    #[test]
    fn high_recall_against_exact_for_each_metric() {
        let (n, dim, k) = (3000, 24, 10);
        let data = clustered(n, dim);
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let truth = exact_knn(&data, &data, dim, k, metric, true);
            let g = nn_descent(&data, dim, metric, &NnDescentParams::new(k));
            let recall = g.recall_against(&truth);
            assert!(recall > 0.97, "{metric:?} recall {recall}");
            for i in 0..n {
                assert!(!g.row(i).contains(&(i as u32)), "self edge in row {i}");
                assert!(g.row_distances(i).windows(2).all(|w| w[0] <= w[1]));
            }
        }
    }

    #[test]
    fn deterministic_across_thread_counts() {
        let (n, dim, k) = (2000, 16, 8);
        let data = clustered(n, dim);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| nn_descent(&data, dim, Metric::SqEuclidean, &NnDescentParams::new(k)))
        };
        let a = run(1);
        assert_eq!(a, run(3));
        assert_eq!(a, run(8));
    }
}
