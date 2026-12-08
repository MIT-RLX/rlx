// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! k-NN graphs and the search graphs derived from them.
//!
//! A search graph is built as PyNNDescent / rinnd do: diversify each row of
//! the k-NN graph (drop `i → j` when a kept neighbour `c` of `i` is closer to
//! `j` than `i` is, by factor `alpha`), do the same over the reverse edges,
//! take the union and cap the degree. [`Csr::reverse_cuthill_mckee`] numbers
//! vertices so graph neighbours sit close together in memory.

use rayon::prelude::*;

use crate::distance::Kernel;
use crate::heap::EMPTY;

/// Row-major `[n, k]` neighbour lists, ascending by distance; missing
/// entries are [`EMPTY`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KnnGraph {
    pub n: usize,
    pub k: usize,
    pub indices: Vec<u32>,
    pub distances: Vec<f32>,
}

impl KnnGraph {
    pub fn row(&self, i: usize) -> &[u32] {
        &self.indices[i * self.k..(i + 1) * self.k]
    }

    pub fn row_distances(&self, i: usize) -> &[f32] {
        &self.distances[i * self.k..(i + 1) * self.k]
    }

    /// Mean fraction of each row's entries found in `truth`'s row (recall@k).
    pub fn recall_against(&self, truth: &KnnGraph) -> f64 {
        assert_eq!(self.n, truth.n);
        let k = self.k.min(truth.k);
        let hits: usize = (0..self.n)
            .into_par_iter()
            .map(|i| {
                let want = &truth.row(i)[..k];
                self.row(i)[..k]
                    .iter()
                    .filter(|j| **j != EMPTY && want.contains(j))
                    .count()
            })
            .sum();
        hits as f64 / (self.n * k).max(1) as f64
    }
}

/// Compressed sparse rows: `targets[offsets[v]..offsets[v + 1]]` are `v`'s
/// out-neighbours.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Csr {
    pub offsets: Vec<u32>,
    pub targets: Vec<u32>,
}

impl Csr {
    pub fn from_rows(rows: Vec<Vec<u32>>) -> Self {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0u32);
        let mut total = 0u32;
        for r in &rows {
            total += r.len() as u32;
            offsets.push(total);
        }
        let mut targets = Vec::with_capacity(total as usize);
        for r in rows {
            targets.extend(r);
        }
        Csr { offsets, targets }
    }

    /// The k-NN graph's edges (skipping empty slots).
    pub fn from_knn(g: &KnnGraph) -> Self {
        Self::from_rows(
            (0..g.n)
                .map(|i| g.row(i).iter().copied().filter(|&j| j != EMPTY).collect())
                .collect(),
        )
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn neighbors(&self, v: usize) -> &[u32] {
        &self.targets[self.offsets[v] as usize..self.offsets[v + 1] as usize]
    }

    pub fn num_edges(&self) -> usize {
        self.targets.len()
    }

    pub fn max_degree(&self) -> usize {
        (0..self.n())
            .map(|v| self.neighbors(v).len())
            .max()
            .unwrap_or(0)
    }

    /// Reverse every edge.
    pub fn transpose(&self) -> Csr {
        let n = self.n();
        let mut counts = vec![0u32; n + 1];
        for &t in &self.targets {
            counts[t as usize + 1] += 1;
        }
        for i in 0..n {
            counts[i + 1] += counts[i];
        }
        let offsets = counts.clone();
        let mut fill = counts;
        let mut targets = vec![0u32; self.targets.len()];
        for v in 0..n {
            for &t in self.neighbors(v) {
                targets[fill[t as usize] as usize] = v as u32;
                fill[t as usize] += 1;
            }
        }
        Csr { offsets, targets }
    }

    /// Reverse Cuthill–McKee order over the symmetrised graph: `order[new] =
    /// old`. Breadth-first from low-degree seeds, neighbours by degree.
    pub fn reverse_cuthill_mckee(&self) -> Vec<u32> {
        let n = self.n();
        let t = self.transpose();
        let sym: Vec<Vec<u32>> = (0..n)
            .into_par_iter()
            .map(|v| {
                let mut row: Vec<u32> = self
                    .neighbors(v)
                    .iter()
                    .chain(t.neighbors(v))
                    .copied()
                    .filter(|&u| u as usize != v)
                    .collect();
                row.sort_unstable();
                row.dedup();
                row
            })
            .collect();
        let degree: Vec<usize> = sym.iter().map(Vec::len).collect();
        let mut seeds: Vec<u32> = (0..n as u32).collect();
        seeds.sort_by_key(|&v| (degree[v as usize], v));
        let mut visited = vec![false; n];
        let mut order: Vec<u32> = Vec::with_capacity(n);
        for seed in seeds {
            if visited[seed as usize] {
                continue;
            }
            visited[seed as usize] = true;
            order.push(seed);
            let mut head = order.len() - 1;
            while head < order.len() {
                let v = order[head] as usize;
                head += 1;
                let added = order.len();
                for &u in &sym[v] {
                    if !visited[u as usize] {
                        visited[u as usize] = true;
                        order.push(u);
                    }
                }
                order[added..].sort_by_key(|&u| (degree[u as usize], u));
            }
        }
        order.reverse();
        order
    }

    /// The same graph with vertex `order[new]` renamed `new`.
    pub fn permuted(&self, order: &[u32]) -> Csr {
        let new_of_old = inverse(order);
        Csr::from_rows(
            order
                .par_iter()
                .map(|&old| {
                    self.neighbors(old as usize)
                        .iter()
                        .map(|&t| new_of_old[t as usize])
                        .collect()
                })
                .collect(),
        )
    }
}

/// `inverse(order)[old] = new`.
pub fn inverse(order: &[u32]) -> Vec<u32> {
    let mut inv = vec![0u32; order.len()];
    for (new, &old) in order.iter().enumerate() {
        inv[old as usize] = new as u32;
    }
    inv
}

/// Keep `candidates` (ascending by distance to the base) that no kept
/// neighbour `c` beats: drop `j` when `alpha · d(c, j) < d(base, j)`.
/// `alpha = 1` is the HNSW / PyNNDescent rule; larger values keep more long
/// edges.
pub fn diversify_row(
    candidates: &[(f32, u32)],
    data: &[f32],
    dim: usize,
    kernel: Kernel,
    alpha: f32,
    max_degree: usize,
) -> Vec<u32> {
    let row = |i: u32| &data[i as usize * dim..(i as usize + 1) * dim];
    let mut kept: Vec<u32> = Vec::with_capacity(max_degree.min(candidates.len()));
    for &(d_ij, j) in candidates {
        if kept.len() >= max_degree {
            break;
        }
        let dominated = kept
            .iter()
            .any(|&c| alpha * kernel.distance(row(c), row(j)) < d_ij);
        if !dominated {
            kept.push(j);
        }
    }
    kept
}

/// Options for [`search_graph`].
#[derive(Clone, Copy, Debug)]
pub struct SearchGraphParams {
    /// Diversification relaxation (`>= 1`).
    pub alpha: f32,
    /// Degree cap after the union, as a multiple of the k-NN graph's `k`.
    pub degree_multiplier: f32,
}

impl Default for SearchGraphParams {
    fn default() -> Self {
        SearchGraphParams {
            alpha: 1.0,
            degree_multiplier: 1.5,
        }
    }
}

/// Diversified forward ∪ diversified reverse edges of `g`, degree-capped.
/// `data` must be prepared for `kernel` (normalised for cosine), and `g`'s
/// row order must be ascending by distance.
pub fn search_graph(
    g: &KnnGraph,
    data: &[f32],
    dim: usize,
    kernel: Kernel,
    params: SearchGraphParams,
) -> Csr {
    let row = |i: u32| &data[i as usize * dim..(i as usize + 1) * dim];
    let forward = Csr::from_rows(
        (0..g.n)
            .into_par_iter()
            .map(|i| {
                let cands: Vec<(f32, u32)> = g
                    .row(i)
                    .iter()
                    .filter(|&&j| j != EMPTY && j as usize != i)
                    .map(|&j| (kernel.distance(row(i as u32), row(j)), j))
                    .collect();
                diversify_row(&cands, data, dim, kernel, params.alpha, g.k)
            })
            .collect(),
    );
    let reverse = forward.transpose();
    let max_degree = ((g.k as f32 * params.degree_multiplier).round() as usize).max(1);
    Csr::from_rows(
        (0..g.n)
            .into_par_iter()
            .map(|i| {
                let mut rev: Vec<(f32, u32)> = reverse
                    .neighbors(i)
                    .iter()
                    .map(|&j| (kernel.distance(row(i as u32), row(j)), j))
                    .collect();
                rev.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let rev = diversify_row(&rev, data, dim, kernel, params.alpha, max_degree);
                // Union, nearest first, capped.
                let mut all: Vec<(f32, u32)> = forward
                    .neighbors(i)
                    .iter()
                    .chain(&rev)
                    .map(|&j| (kernel.distance(row(i as u32), row(j)), j))
                    .collect();
                all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                all.dedup_by_key(|e| e.1);
                all.truncate(max_degree);
                all.into_iter().map(|(_, j)| j).collect()
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_and_rcm_are_permutations() {
        let g = Csr::from_rows(vec![vec![1, 2], vec![2], vec![0, 3], vec![]]);
        let t = g.transpose();
        assert_eq!(t.neighbors(2), &[0, 1]);
        assert_eq!(t.neighbors(0), &[2]);
        let order = g.reverse_cuthill_mckee();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3]);
        let p = g.permuted(&order);
        assert_eq!(p.num_edges(), g.num_edges());
        let inv = inverse(&order);
        for v in 0..4 {
            let mut want: Vec<u32> = g.neighbors(v).iter().map(|&t| inv[t as usize]).collect();
            let mut got = p.neighbors(inv[v] as usize).to_vec();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want);
        }
    }

    #[test]
    fn diversify_drops_shadowed_neighbours() {
        // Points on a line: 0, 1, 2. From 0, neighbour 2 is shadowed by 1.
        let data = [0.0f32, 1.0, 2.0];
        let kept = diversify_row(&[(1.0, 1), (4.0, 2)], &data, 1, Kernel::SqL2, 1.0, 8);
        assert_eq!(kept, vec![1]);
        // A large alpha keeps it.
        let kept = diversify_row(&[(1.0, 1), (4.0, 2)], &data, 1, Kernel::SqL2, 5.0, 8);
        assert_eq!(kept, vec![1, 2]);
    }
}
