// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Best-first graph search (PyNNDescent / rinnd) and a static search index.
//!
//! [`greedy`] is generic over the graph ([`Neighbors`]) and the distance
//! ([`Space`]), so the HNSW in `rlx-runtime` runs the same loop:
//!
//! - a reusable [`Workspace`]: epoch-stamped visited set, a min-heap frontier
//!   and a bounded max-heap of results — no allocation per query, and
//!   `O(log ef)` per step instead of linear scans;
//! - a vertex's unvisited neighbours are gathered (their rows prefetched)
//!   and scored four at a time;
//! - the search stops when the nearest unexpanded candidate is beyond
//!   `max + ε · (max − min_distance)` of the current results (`ε = 0` is the
//!   classic `ef` stop; larger values explore further).
//!
//! [`SearchIndex`] is the full rinnd pipeline over a fixed dataset:
//! NN-Descent graph → diversified search graph → vertex reordering (tree
//! leaves or reverse Cuthill–McKee) → an RP tree whose leaf gives each query
//! its entry points, with optional 8-bit codes and exact reranking.

use rayon::prelude::*;

use crate::distance::{Kernel, Metric, norm, normalize, prefetch};
use crate::exact::prepared;
use crate::graph::{Csr, KnnGraph, SearchGraphParams, inverse, search_graph};
use crate::heap::{EMPTY, MinHeap, TopK};
use crate::nndescent::{NnDescentParams, nn_descent};
use crate::quant::{Sq8, Sq8Query};
use crate::tree::FlatTree;
use crate::visited::Visited;

/// Out-neighbours of a vertex.
pub trait Neighbors {
    fn neighbors(&self, v: u32) -> &[u32];
    /// Hint that `v`'s row will be read soon.
    fn prefetch(&self, _v: u32) {}
}

impl Neighbors for Csr {
    #[inline]
    fn neighbors(&self, v: u32) -> &[u32] {
        Csr::neighbors(self, v as usize)
    }

    #[inline]
    fn prefetch(&self, v: u32) {
        prefetch(Csr::neighbors(self, v as usize), 1);
    }
}

/// Distance from the current query to a vertex (lower = closer).
pub trait Space {
    fn distance(&self, i: u32) -> f32;
    fn distance4(&self, ids: [u32; 4]) -> [f32; 4] {
        ids.map(|i| self.distance(i))
    }
    fn prefetch(&self, _i: u32) {}
}

/// Exact distances to `f32` rows.
pub struct RowSpace<'a> {
    pub data: &'a [f32],
    pub dim: usize,
    pub query: &'a [f32],
    pub kernel: Kernel,
}

impl RowSpace<'_> {
    #[inline]
    fn row(&self, i: u32) -> &[f32] {
        &self.data[i as usize * self.dim..(i as usize + 1) * self.dim]
    }
}

impl Space for RowSpace<'_> {
    #[inline]
    fn distance(&self, i: u32) -> f32 {
        self.kernel.distance(self.query, self.row(i))
    }

    #[inline]
    fn distance4(&self, ids: [u32; 4]) -> [f32; 4] {
        self.kernel.distance4(self.query, ids.map(|i| self.row(i)))
    }

    #[inline]
    fn prefetch(&self, i: u32) {
        prefetch(self.row(i), 4);
    }
}

/// Approximate distances to [`Sq8`] codes.
pub struct CodeSpace<'a> {
    pub codes: &'a Sq8,
    pub query: &'a Sq8Query,
}

impl Space for CodeSpace<'_> {
    #[inline]
    fn distance(&self, i: u32) -> f32 {
        self.codes.distance(self.query, i)
    }

    #[inline]
    fn distance4(&self, ids: [u32; 4]) -> [f32; 4] {
        self.codes.distance4(self.query, ids)
    }

    #[inline]
    fn prefetch(&self, i: u32) {
        prefetch(self.codes.row(i), 2);
    }
}

/// Per-thread search state; reuse it across queries.
#[derive(Clone, Debug, Default)]
pub struct Workspace {
    pub visited: Visited,
    frontier: MinHeap,
    pub results: TopK,
    pending: Vec<u32>,
    query: Vec<f32>,
    codes: Sq8Query,
}

#[inline]
fn bound(results: &TopK, epsilon: f32, min_distance: f32) -> f32 {
    if !results.is_full() {
        return f32::INFINITY;
    }
    let max = results.bound();
    max + epsilon * (max - min_distance)
}

/// Best-first search from `seeds` over a graph of `n` vertices, keeping the
/// `ef` best in `ws.results`.
///
/// `min_distance` is a lower bound on any distance (0 for non-negative
/// distances); it only scales `epsilon`.
pub fn greedy<G: Neighbors + ?Sized, S: Space + ?Sized>(
    graph: &G,
    space: &S,
    n: usize,
    seeds: &[u32],
    ef: usize,
    epsilon: f32,
    min_distance: f32,
    ws: &mut Workspace,
) {
    ws.visited.reset(n);
    ws.frontier.clear();
    ws.results.reset(ef.max(1));
    let mut pending = std::mem::take(&mut ws.pending);
    pending.clear();
    pending.extend(
        seeds
            .iter()
            .copied()
            .filter(|&s| !ws.visited.check_and_mark(s)),
    );
    let mut b = f32::INFINITY;
    score(space, &pending, ws, &mut b, epsilon, min_distance);
    b = bound(&ws.results, epsilon, min_distance);
    while let Some((d, v)) = ws.frontier.pop() {
        if ws.results.is_full() && d >= b {
            break;
        }
        pending.clear();
        for &nb in graph.neighbors(v) {
            if nb != EMPTY && !ws.visited.check_and_mark(nb) {
                space.prefetch(nb);
                pending.push(nb);
            }
        }
        score(space, &pending, ws, &mut b, epsilon, min_distance);
    }
    ws.pending = pending;
}

#[inline]
fn score<S: Space + ?Sized>(
    space: &S,
    ids: &[u32],
    ws: &mut Workspace,
    b: &mut f32,
    epsilon: f32,
    min_distance: f32,
) {
    let mut consider = |d: f32, i: u32, ws: &mut Workspace| {
        if d < *b {
            if ws.results.push(d, i) {
                *b = bound(&ws.results, epsilon, min_distance);
            }
            ws.frontier.push(d, i);
        }
    };
    let (fours, rest) = ids.as_chunks::<4>();
    for &four in fours {
        let ds = space.distance4(four);
        for r in 0..4 {
            consider(ds[r], four[r], ws);
        }
    }
    for &i in rest {
        consider(space.distance(i), i, ws);
    }
}

/// Vertex numbering of a [`SearchIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Leaf order of the entry tree (rinnd's default): the points a query
    /// starts from are contiguous.
    Tree,
    /// Reverse Cuthill–McKee over the search graph.
    Rcm,
    /// Input order.
    Identity,
}

/// [`SearchIndex::build`] settings.
#[derive(Clone, Debug)]
pub struct IndexParams {
    /// k of the underlying NN-Descent graph.
    pub graph_k: usize,
    pub nn: Option<NnDescentParams>,
    pub search_graph: SearchGraphParams,
    /// Entry-tree leaf size: how many points a search starts from.
    pub tree_leaf_size: usize,
    pub order: Order,
    /// Search over 8-bit codes, then rerank exactly.
    pub quantize: bool,
    pub seed: u64,
}

impl Default for IndexParams {
    fn default() -> Self {
        IndexParams {
            graph_k: 30,
            nn: None,
            search_graph: SearchGraphParams::default(),
            tree_leaf_size: 48,
            order: Order::Tree,
            quantize: false,
            seed: 42,
        }
    }
}

/// A static approximate nearest-neighbour index.
pub struct SearchIndex {
    dim: usize,
    metric: Metric,
    /// Rows in search order (normalised for cosine).
    data: Vec<f32>,
    graph: Csr,
    tree: FlatTree,
    /// `original[internal] = input row`.
    original: Vec<u32>,
    codes: Option<Sq8>,
    max_norm: f32,
}

impl SearchIndex {
    pub fn build(data: &[f32], dim: usize, metric: Metric, params: &IndexParams) -> Self {
        let n = data.len() / dim;
        assert!(n >= 2, "need at least two rows");
        let k = params.graph_k.min(n - 1).max(1);
        let mut nn = params.nn.clone().unwrap_or_else(|| NnDescentParams::new(k));
        nn.k = k;
        nn.seed = params.seed;
        let knn = nn_descent(data, dim, metric, &nn);
        Self::from_graph(data, dim, metric, &knn, params)
    }

    /// Build from an existing k-NN graph of `data`.
    pub fn from_graph(
        data: &[f32],
        dim: usize,
        metric: Metric,
        knn: &KnnGraph,
        params: &IndexParams,
    ) -> Self {
        let n = data.len() / dim;
        let kernel = metric.kernel();
        let prepared = prepared(data, dim, metric);
        let graph = search_graph(knn, &prepared, dim, kernel, params.search_graph);
        let angular = matches!(metric, Metric::Cosine | Metric::InnerProduct);
        let leaf = params.tree_leaf_size.max(1);
        let (order, tree) = match params.order {
            Order::Tree => {
                let mut tree = FlatTree::build(
                    &prepared,
                    dim,
                    (0..n as u32).collect(),
                    leaf,
                    angular,
                    params.seed,
                );
                let order: Vec<u32> = tree.leaves().flatten().copied().collect();
                tree.renumber(&inverse(&order));
                (order, tree)
            }
            Order::Rcm | Order::Identity => {
                let order = if params.order == Order::Rcm {
                    graph.reverse_cuthill_mckee()
                } else {
                    (0..n as u32).collect()
                };
                let mut tree = FlatTree::build(
                    &prepared,
                    dim,
                    (0..n as u32).collect(),
                    leaf,
                    angular,
                    params.seed,
                );
                tree.renumber(&inverse(&order));
                (order, tree)
            }
        };
        let graph = graph.permuted(&order);
        let mut rows = vec![0f32; n * dim];
        rows.par_chunks_mut(dim)
            .zip(order.par_iter())
            .for_each(|(r, &o)| {
                r.copy_from_slice(&prepared[o as usize * dim..(o as usize + 1) * dim])
            });
        let codes = params.quantize.then(|| Sq8::fit(&rows, dim, kernel));
        let max_norm = rows.chunks_exact(dim).map(norm).fold(0.0f32, f32::max);
        SearchIndex {
            dim,
            metric,
            data: rows,
            graph,
            tree,
            original: order,
            codes,
            max_norm,
        }
    }

    pub fn len(&self) -> usize {
        self.original.len()
    }

    pub fn is_empty(&self) -> bool {
        self.original.is_empty()
    }

    pub fn graph(&self) -> &Csr {
        &self.graph
    }

    pub fn is_quantized(&self) -> bool {
        self.codes.is_some()
    }

    /// The `k` nearest rows to `query` as `(input row, distance)`, nearest
    /// first. `ef ≥ k` is the result-list width (recall vs. time); `epsilon`
    /// widens the stop rule.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        epsilon: f32,
        ws: &mut Workspace,
    ) -> Vec<(u32, f32)> {
        let kernel = self.metric.kernel();
        let mut q = std::mem::take(&mut ws.query);
        q.clear();
        q.extend_from_slice(query);
        if self.metric.normalizes() {
            normalize(&mut q);
        }
        let min_distance = match kernel {
            Kernel::NegDot => -norm(&q) * self.max_norm,
            _ => 0.0,
        };
        let seeds = self.tree.leaf_of(&q);
        let ef = ef.max(k);
        let exact = RowSpace {
            data: &self.data,
            dim: self.dim,
            query: &q,
            kernel,
        };
        let mut found: Vec<(f32, u32)> = if let Some(codes) = &self.codes {
            let mut pq = std::mem::take(&mut ws.codes);
            codes.prepare(&q, &mut pq);
            greedy(
                &self.graph,
                &CodeSpace { codes, query: &pq },
                self.len(),
                seeds,
                ef,
                epsilon,
                min_distance,
                ws,
            );
            ws.codes = pq;
            ws.results
                .as_slice()
                .iter()
                .map(|&(_, i)| (exact.distance(i), i))
                .collect()
        } else {
            greedy(
                &self.graph,
                &exact,
                self.len(),
                seeds,
                ef,
                epsilon,
                min_distance,
                ws,
            );
            ws.results.as_slice().to_vec()
        };
        ws.query = q;
        found.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        found.truncate(k);
        found
            .into_iter()
            .map(|(d, i)| (self.original[i as usize], self.metric.finish(d)))
            .collect()
    }

    /// [`Self::search`] for every row of `queries`, in parallel.
    pub fn search_batch(&self, queries: &[f32], k: usize, ef: usize, epsilon: f32) -> KnnGraph {
        let nq = queries.len() / self.dim;
        let rows: Vec<Vec<(u32, f32)>> = queries
            .par_chunks(self.dim)
            .map_init(Workspace::default, |ws, q| {
                self.search(q, k, ef, epsilon, ws)
            })
            .collect();
        let mut g = KnnGraph {
            n: nq,
            k,
            indices: vec![EMPTY; nq * k],
            distances: vec![f32::INFINITY; nq * k],
        };
        for (i, r) in rows.into_iter().enumerate() {
            for (s, (j, d)) in r.into_iter().enumerate() {
                g.indices[i * k + s] = j;
                g.distances[i * k + s] = d;
            }
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::exact_knn;
    use crate::tree::mix;

    fn clustered(n: usize, dim: usize, salt: u64) -> Vec<f32> {
        let g = |s: u64| ((mix(s) >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
        (0..n)
            .flat_map(|i| {
                let c = mix(i as u64 ^ salt) % 30;
                (0..dim).map(move |j| {
                    3.0 * g(c * 1000 + j as u64) + g(((i as u64) << 16) ^ j as u64 ^ salt)
                })
            })
            .collect()
    }

    #[test]
    fn index_search_recall_for_metrics_orders_and_codes() {
        let (n, dim) = (4000, 32);
        let data = clustered(n, dim, 1);
        let queries = clustered(200, dim, 2);
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let truth = exact_knn(&data, &queries, dim, 10, metric, false);
            for (order, quantize) in [
                (Order::Tree, false),
                (Order::Rcm, false),
                (Order::Identity, true),
            ] {
                let params = IndexParams {
                    order,
                    quantize,
                    ..IndexParams::default()
                };
                let index = SearchIndex::build(&data, dim, metric, &params);
                let got = index.search_batch(&queries, 10, 40, 0.1);
                let recall = got.recall_against(&truth);
                assert!(
                    recall > 0.95,
                    "{metric:?} {order:?} quantize={quantize}: recall {recall}"
                );
            }
        }
    }
}
