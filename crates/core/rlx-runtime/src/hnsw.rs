// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Compact **HNSW** (Hierarchical Navigable Small World) index for approximate
//! top-k relevance search — the sub-linear "smart arrangement" that lets KV
//! retrieval navigate hundreds of thousands of blocks (→ million-token context)
//! in `O(log N)` instead of a linear key scan.
//!
//! Purpose-built for the KV-retention block store: each block contributes one
//! **key** (mean K, width `dim`); a query (the newest token's K) searches for
//! the most relevant blocks by **inner product** (MIPS — the same `dot` score
//! the exact retrieval uses). It is *append-only* (blocks are written once as
//! context grows and never removed from the index — retrieval *copies* the
//! selected blocks' data), which is HNSW's sweet spot: no delete churn, stable
//! sub-linear search.
//!
//! Deterministic: node levels are derived from the insertion index via a
//! splitmix64 hash (no RNG), so an index rebuilt from the same inserts is
//! bit-identical — important for reproducible decode. [`Hnsw::build`] is
//! deterministic too.
//!
//! Layout and search follow rinnd (see `rlx-knn`):
//!
//! - vectors live in one contiguous `[n, dim]` buffer, level-0 links in a flat
//!   `[n, m0]` array; only the ~`n/m` nodes above level 0 carry upper links;
//! - layer search is [`rlx_knn::greedy`]: a reusable per-thread workspace
//!   (epoch visited set, min-heap frontier, bounded result heap), neighbours
//!   scored four at a time with NEON/AVX2 kernels and prefetch, and an
//!   optional `ε` stop rule ([`HnswConfig::epsilon`]);
//! - [`Hnsw::build`] bulk-loads a known set: the level-0 graph comes from a
//!   parallel NN-Descent k-NN graph, pruned with the same heuristic and
//!   refined with search paths (Vamana-style) so clusters stay bridged;
//! - [`HnswConfig::quantize`] searches level 0 over 8-bit codes and reranks
//!   exactly.

use std::cell::RefCell;

use rayon::prelude::*;
use rlx_knn::distance::{Kernel, dot, normalize, prefetch};
use rlx_knn::half::{dot_f16, dot4_f16, sq_l2_4_f16, sq_l2_f16};
use rlx_knn::heap::{EMPTY, MinHeap, TopK};
use rlx_knn::quant::{Sq8, Sq8Query};
use rlx_knn::search::{CodeSpace, Neighbors, Space, Workspace, greedy};
use rlx_knn::visited::Visited;
use rlx_knn::{Csr, NnDescentParams, nn_descent};

/// Similarity metric. All are expressed as a **score where higher = more
/// relevant**, so navigation/search is a uniform max-search (L2 uses negative
/// squared distance).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Inner product (maximum-inner-product search). Matches the exact
    /// retrieval's `dot(query, block_key)` relevance.
    ///
    /// The graph is built on raw inner products too. Reducing MIPS to
    /// euclidean search (each key augmented to norm `M` with
    /// `sqrt(M² − ‖x‖²)`) was measured and rejected: on a 20k × 64 Gaussian
    /// mixture with norms in 0.5–1.5×, recall@10 at `ef = 64` fell from 0.986
    /// to 0.786 (cf. Morozov & Babenko 2018, non-metric graphs for MIPS).
    ///
    /// Inner products are not a metric (a key need not be its own best
    /// match), so a few keys can end up with no in-links. Measured on 62.6k
    /// real 32-dim keys: 10 unreachable after [`Hnsw::build`], none of them in
    /// any key's exact top-10; 12 after inserts, affecting 9 of 626,400
    /// top-10 slots.
    Dot,
    /// Cosine similarity (dot of L2-normalized vectors). Magnitude-invariant.
    Cosine,
    /// **Euclidean distance** (score = `−‖a−b‖²`). A true metric (triangle
    /// inequality holds), so the greedy small-world navigation is theoretically
    /// sound — often better-conditioned than MIPS for retrieval.
    L2,
}

/// HNSW build/search parameters. Defaults suit block counts up to ~1e6.
#[derive(Clone, Copy, Debug)]
pub struct HnswConfig {
    /// Neighbors per node at levels > 0.
    pub m: usize,
    /// Neighbors per node at level 0 (typically `2·m`).
    pub m0: usize,
    /// Candidate-list width during insertion (quality vs build cost).
    pub ef_construction: usize,
    /// Metric.
    pub metric: Metric,
    /// Level-0 search keeps expanding while a candidate is within
    /// `worst + ε·(worst − lower bound)` of the results: `0` is the classic
    /// `ef` stop, larger values trade time for recall without widening `ef`.
    pub epsilon: f32,
    /// Search level 0 over per-feature 8-bit codes, then rerank the `ef`
    /// best exactly. Codes are fitted once the index holds
    /// [`QUANTIZE_FIT_MIN`] vectors (or at [`Hnsw::build`]).
    pub quantize: bool,
    /// Store vectors as IEEE half floats: half the vector memory (the bulk of
    /// the index at embedding widths). Every distance — construction, search
    /// and the rerank after [`Self::quantize`] — is then computed on the
    /// stored halves (widened exactly to `f32`), so scores carry half
    /// rounding (relative error ≤ 2⁻¹¹ per component).
    pub half_storage: bool,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            m0: 32,
            ef_construction: 100,
            metric: Metric::Dot,
            epsilon: 0.0,
            quantize: false,
            half_storage: false,
        }
    }
}

/// Vectors needed before [`HnswConfig::quantize`] fits its codes.
pub const QUANTIZE_FIT_MIN: usize = 1024;

/// [`Hnsw::build`] inserts one at a time below this many vectors.
const BULK_MIN: usize = 256;

/// Deterministic uniform in `(0, 1]` from a 64-bit index (splitmix64).
fn hash_unit(mut z: u64) -> f64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map to (0, 1]; +1 avoids 0 so ln() is finite.
    ((z >> 11) as f64 + 1.0) / ((1u64 << 53) as f64)
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::default());
    static NODE_ROW: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static PATH: RefCell<(Visited, MinHeap, TopK)> = RefCell::new(Default::default());
}

/// Nodes per [`Hnsw::refine_level0`] batch.
const REFINE_BATCH: usize = 1024;

/// A compact HNSW index over `f32` vectors of fixed `dim`.
pub struct Hnsw {
    dim: usize,
    cfg: HnswConfig,
    ml: f64,
    /// `[n, dim]`; L2-normalised for [`Metric::Cosine`].
    rows: Rows,
    /// Largest `‖x‖²` inserted (bounds inner products for `epsilon`).
    max_norm2: f32,
    levels: Vec<u8>,
    /// Level-0 links, `m0` slots per node; `deg0` are used.
    links0: Vec<u32>,
    deg0: Vec<u32>,
    /// `upper[id][l - 1]` = links at level `l ≥ 1`.
    upper: Vec<Vec<Vec<u32>>>,
    entry: Option<u32>,
    max_level: usize,
    codes: Option<Sq8>,
}

/// Stored vectors: `f32`, or IEEE half bit patterns
/// ([`HnswConfig::half_storage`]).
enum Rows {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

/// One layer of the graph, for [`greedy`].
struct Layer<'a> {
    h: &'a Hnsw,
    level: usize,
}

impl Neighbors for Layer<'_> {
    #[inline]
    fn neighbors(&self, v: u32) -> &[u32] {
        self.h.links(v, self.level)
    }

    #[inline]
    fn prefetch(&self, v: u32) {
        if self.level == 0 {
            let m0 = self.h.cfg.m0;
            prefetch(&self.h.links0[v as usize * m0..(v as usize + 1) * m0], 2);
        }
    }
}

/// Distances from a vector `x` (a query, or an inserted node's row) to the
/// stored nodes — the same kernel for construction and search.
struct BuildSpace<'a> {
    h: &'a Hnsw,
    x: &'a [f32],
}

impl Space for BuildSpace<'_> {
    #[inline]
    fn distance(&self, i: u32) -> f32 {
        self.h.dist(self.x, i)
    }

    #[inline]
    fn distance4(&self, ids: [u32; 4]) -> [f32; 4] {
        self.h.dist4(self.x, ids)
    }

    #[inline]
    fn prefetch(&self, i: u32) {
        self.h.prefetch_row(i);
    }
}

impl Hnsw {
    /// New empty index for `dim`-wide vectors.
    pub fn new(dim: usize, cfg: HnswConfig) -> Self {
        Hnsw {
            dim,
            cfg,
            ml: 1.0 / (cfg.m.max(2) as f64).ln(),
            rows: if cfg.half_storage {
                Rows::F16(Vec::new())
            } else {
                Rows::F32(Vec::new())
            },
            max_norm2: 0.0,
            levels: Vec::new(),
            links0: Vec::new(),
            deg0: Vec::new(),
            upper: Vec::new(),
            entry: None,
            max_level: 0,
            codes: None,
        }
    }

    /// Number of indexed vectors.
    pub fn len(&self) -> usize {
        self.levels.len()
    }
    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// The configuration.
    pub fn config(&self) -> HnswConfig {
        self.cfg
    }

    /// Bytes of stored vector data.
    pub fn vector_bytes(&self) -> usize {
        match &self.rows {
            Rows::F32(r) => 4 * r.len(),
            Rows::F16(r) => 2 * r.len(),
        }
    }

    #[inline]
    fn span(&self, i: u32) -> std::ops::Range<usize> {
        i as usize * self.dim..(i as usize + 1) * self.dim
    }

    /// Append a (normalised) row.
    fn push_row(&mut self, v: &[f32]) {
        match &mut self.rows {
            Rows::F32(r) => r.extend_from_slice(v),
            Rows::F16(r) => rlx_knn::half::encode(v, r),
        }
    }

    /// Row `i` as `f32` into `out`.
    fn row_into(&self, i: u32, out: &mut Vec<f32>) {
        match &self.rows {
            Rows::F32(r) => {
                out.clear();
                out.extend_from_slice(&r[self.span(i)]);
            }
            Rows::F16(r) => rlx_knn::half::decode(&r[self.span(i)], out),
        }
    }

    /// Every row as `f32` (borrowed when stored so).
    fn rows_f32(&self) -> std::borrow::Cow<'_, [f32]> {
        match &self.rows {
            Rows::F32(r) => std::borrow::Cow::Borrowed(r),
            Rows::F16(r) => {
                let mut out = Vec::new();
                rlx_knn::half::decode(r, &mut out);
                std::borrow::Cow::Owned(out)
            }
        }
    }

    #[inline]
    fn prefetch_row(&self, i: u32) {
        match &self.rows {
            Rows::F32(r) => prefetch(&r[self.span(i)], 4),
            Rows::F16(r) => prefetch(&r[self.span(i)], 2),
        }
    }

    /// Kernel distance (lower = closer) from `x` to node `j`.
    #[inline]
    fn dist(&self, x: &[f32], j: u32) -> f32 {
        let k = self.query_kernel();
        match &self.rows {
            Rows::F32(r) => k.distance(x, &r[self.span(j)]),
            Rows::F16(r) => {
                let y = &r[self.span(j)];
                match k {
                    Kernel::SqL2 => sq_l2_f16(x, y),
                    Kernel::OneMinusDot => 1.0 - dot_f16(x, y),
                    Kernel::NegDot => -dot_f16(x, y),
                }
            }
        }
    }

    /// [`Self::dist`] for four nodes.
    #[inline]
    fn dist4(&self, x: &[f32], ids: [u32; 4]) -> [f32; 4] {
        let k = self.query_kernel();
        match &self.rows {
            Rows::F32(r) => k.distance4(x, ids.map(|i| &r[self.span(i)])),
            Rows::F16(r) => {
                let ys = ids.map(|i| &r[self.span(i)]);
                match k {
                    Kernel::SqL2 => sq_l2_4_f16(x, ys),
                    Kernel::OneMinusDot => dot4_f16(x, ys).map(|d| 1.0 - d),
                    Kernel::NegDot => dot4_f16(x, ys).map(|d| -d),
                }
            }
        }
    }

    #[inline]
    fn level_for(&self, id: u32) -> usize {
        ((-hash_unit(id as u64 + 1).ln() * self.ml).floor() as usize).min(u8::MAX as usize)
    }

    #[inline]
    fn links(&self, id: u32, level: usize) -> &[u32] {
        if level == 0 {
            let at = id as usize * self.cfg.m0;
            &self.links0[at..at + self.deg0[id as usize] as usize]
        } else {
            self.upper[id as usize]
                .get(level - 1)
                .map(Vec::as_slice)
                .unwrap_or(&[])
        }
    }

    fn set_links(&mut self, id: u32, level: usize, list: &[u32]) {
        if level == 0 {
            let m0 = self.cfg.m0;
            let at = id as usize * m0;
            let n = list.len().min(m0);
            self.links0[at..at + n].copy_from_slice(&list[..n]);
            self.links0[at + n..at + m0].fill(EMPTY);
            self.deg0[id as usize] = n as u32;
        } else {
            self.upper[id as usize][level - 1] = list.to_vec();
        }
    }

    /// Query-side kernel (lower = closer).
    fn query_kernel(&self) -> Kernel {
        match self.cfg.metric {
            Metric::L2 => Kernel::SqL2,
            Metric::Cosine => Kernel::OneMinusDot,
            Metric::Dot => Kernel::NegDot,
        }
    }

    /// Kernel distance → score (higher = closer).
    #[inline]
    fn score_of(&self, d: f32) -> f32 {
        match self.cfg.metric {
            Metric::Cosine => 1.0 - d,
            _ => -d,
        }
    }

    /// Construction distance between nodes `a` and `b` (lower = closer).
    #[inline]
    fn node_distance(&self, a: u32, b: u32) -> f32 {
        self.with_row(a, |x| self.dist(x, b))
    }

    /// Run `f` on node `a`'s row as `f32` (borrowed, or widened once into a
    /// per-thread buffer for half storage).
    #[inline]
    fn with_row<R>(&self, a: u32, f: impl FnOnce(&[f32]) -> R) -> R {
        match &self.rows {
            Rows::F32(r) => f(&r[self.span(a)]),
            Rows::F16(_) => NODE_ROW.with(|buf| {
                let mut buf = buf.borrow_mut();
                self.row_into(a, &mut buf);
                f(&buf)
            }),
        }
    }

    /// Greedy walk down from `level_top` to `level_bottom + 1`.
    fn descend<S: Space>(
        &self,
        space: &S,
        mut cur: u32,
        level_top: usize,
        level_bottom: usize,
    ) -> u32 {
        let mut cur_d = space.distance(cur);
        let mut lvl = level_top;
        while lvl > level_bottom {
            let mut changed = true;
            while changed {
                changed = false;
                for &nb in self.links(cur, lvl) {
                    let d = space.distance(nb);
                    if d < cur_d {
                        cur_d = d;
                        cur = nb;
                        changed = true;
                    }
                }
            }
            lvl -= 1;
        }
        cur
    }

    /// Best-first search of one layer: `(distance, id)` ascending, up to `ef`.
    fn search_layer<S: Space>(
        &self,
        space: &S,
        seeds: &[u32],
        ef: usize,
        level: usize,
        epsilon: f32,
        min_distance: f32,
    ) -> Vec<(f32, u32)> {
        WORKSPACE.with(|ws| {
            let mut ws = ws.borrow_mut();
            greedy(
                &Layer { h: self, level },
                space,
                self.len(),
                seeds,
                ef,
                epsilon,
                min_distance,
                &mut ws,
            );
            ws.results.sorted()
        })
    }

    /// **HNSW heuristic neighbor selection** (Malkov & Yashunin, Algorithm 4).
    /// Walk candidates nearest-first and keep `e` only if it is MORE similar to the
    /// base than to any neighbor already kept — so selected links point in *diverse*
    /// directions and long-range "bridge" links (e.g. to an outlier) survive,
    /// instead of collapsing onto one dense cluster. Naive top-m pruning deletes an
    /// outlier's back-links (it's dissimilar to the cluster) and orphans it → 0%
    /// recall; the heuristic preserves them. Backfills to `m` from leftovers so node
    /// degree isn't wasted (HNSW `keepPrunedConnections`).
    ///
    /// `cands` must be ascending by distance to the base.
    fn select_neighbors(&self, cands: &[(f32, u32)], m: usize) -> Vec<u32> {
        let mut kept: Vec<u32> = Vec::with_capacity(m);
        for &(d_e, e) in cands {
            if kept.len() >= m {
                break;
            }
            // Keep e iff it's closer to the base than to every already-kept r.
            if self.with_row(e, |x| kept.iter().all(|&r| d_e <= self.dist(x, r))) {
                kept.push(e);
            }
        }
        if kept.len() < m {
            for &(_, e) in cands {
                if kept.len() >= m {
                    break;
                }
                if !kept.contains(&e) {
                    kept.push(e);
                }
            }
        }
        kept
    }

    /// `ids` sorted by construction distance to `base`, deduplicated.
    fn sorted_by_distance(&self, base: u32, ids: impl Iterator<Item = u32>) -> Vec<(f32, u32)> {
        let mut c: Vec<(f32, u32)> = ids
            .filter(|&j| j != base)
            .map(|j| (self.node_distance(base, j), j))
            .collect();
        c.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        c.dedup_by_key(|e| e.1);
        c
    }

    /// Append node storage for `vector`; returns its id and level.
    fn push_node(&mut self, vector: &[f32]) -> (u32, usize) {
        let id = self.len() as u32;
        let norm2 = dot(vector, vector);
        let mut row = vector.to_vec();
        if self.cfg.metric == Metric::Cosine {
            normalize(&mut row);
        }
        self.push_row(&row);
        self.max_norm2 = self.max_norm2.max(norm2);
        let level = self.level_for(id);
        self.levels.push(level as u8);
        self.links0.extend(std::iter::repeat_n(EMPTY, self.cfg.m0));
        self.deg0.push(0);
        self.upper.push(vec![Vec::new(); level]);
        if self.cfg.quantize {
            if let Some(codes) = &mut self.codes {
                codes.push(&row);
            } else if self.len() >= QUANTIZE_FIT_MIN {
                self.codes = Some(Sq8::fit(&self.rows_f32(), self.dim, self.query_kernel()));
            }
        }
        (id, level)
    }

    /// Insert `vector`, returning its node id (= insertion order). The id is the
    /// caller's block handle; store the mapping id→block yourself.
    pub fn insert(&mut self, vector: &[f32]) -> u32 {
        let (id, level) = self.push_node(vector);
        if self.entry.is_none() {
            self.entry = Some(id);
            self.max_level = level;
            return id;
        }
        self.connect(id, level, 0);
        if level > self.max_level {
            self.max_level = level;
            self.entry = Some(id);
        }
        id
    }

    /// Link node `id` (already stored) at levels `lowest..=min(level, max)`.
    ///
    /// Connect only at levels that already exist in the graph (`≤ max_level`).
    /// If the new node's level exceeds it, its higher levels stay empty (it
    /// becomes the new entry) — connecting there would index into entry nodes
    /// that have no slot at that level.
    fn connect(&mut self, id: u32, level: usize, lowest: usize) {
        let Some(entry) = self.entry else { return };
        let top = level.min(self.max_level);
        if top < lowest {
            return;
        }
        let mut x = Vec::new();
        self.row_into(id, &mut x);
        // Phase 1: greedy descend from the entry down to `top + 1`.
        let cur = {
            let space = BuildSpace { h: self, x: &x };
            self.descend(&space, entry, self.max_level, top)
        };
        // Phase 2: best-first search and heuristic linking, level by level.
        let mut ep = vec![cur];
        for l in (lowest..=top).rev() {
            let cands = {
                let space = BuildSpace { h: self, x: &x };
                self.search_layer(&space, &ep, self.cfg.ef_construction, l, 0.0, 0.0)
            };
            let cands: Vec<(f32, u32)> = cands.into_iter().filter(|&(_, j)| j != id).collect();
            let m = if l == 0 { self.cfg.m0 } else { self.cfg.m };
            let selected = self.select_neighbors(&cands, m);
            self.set_links(id, l, &selected);
            // Link back, pruning a neighbor's list if it now exceeds the budget.
            for &nb in &selected {
                self.link_back(nb, l, id);
            }
            // Descend: next level's entry points = this level's candidates.
            ep = cands.into_iter().map(|(_, j)| j).collect();
            if ep.is_empty() {
                ep = vec![cur];
            }
        }
    }

    /// Add `id` to `nb`'s links at level `l`, pruning by the heuristic when
    /// the list is full; returns whether `id` was kept.
    fn link_back(&mut self, nb: u32, l: usize, id: u32) -> bool {
        let m = if l == 0 { self.cfg.m0 } else { self.cfg.m };
        let existing = self.links(nb, l);
        if existing.contains(&id) {
            return true;
        }
        let list = if existing.len() < m {
            let mut list = existing.to_vec();
            list.push(id);
            list
        } else {
            let cands = self.sorted_by_distance(nb, existing.iter().copied().chain([id]));
            self.select_neighbors(&cands, m)
        };
        let kept = list.contains(&id);
        self.set_links(nb, l, &list);
        kept
    }

    /// Bulk-load `data` (`[n, dim]`, row-major): the same index [`insert`]
    /// would grow (ids in row order, same levels and upper layers), with the
    /// level-0 graph built in parallel from an NN-Descent k-NN graph instead
    /// of `n` sequential searches. Each node's level-0 links are its `m0`
    /// k-NN candidates ∪ reverse edges, pruned by the same heuristic, then
    /// refined once with the nodes a search for it expands (Vamana-style),
    /// which restores links between clusters.
    ///
    /// [`insert`]: Self::insert
    pub fn build(dim: usize, cfg: HnswConfig, data: &[f32]) -> Self {
        assert!(
            dim > 0 && data.len().is_multiple_of(dim),
            "data must be [n, dim]"
        );
        let n = data.len() / dim;
        let mut h = Hnsw::new(dim, cfg);
        if n < BULK_MIN.max(cfg.m0 + 2) {
            for v in data.chunks_exact(dim) {
                h.insert(v);
            }
            return h;
        }
        // Storage.
        let mut rows = data.to_vec();
        if cfg.metric == Metric::Cosine {
            rows.par_chunks_mut(dim).for_each(normalize);
        }
        if cfg.quantize && n >= QUANTIZE_FIT_MIN {
            h.codes = Some(Sq8::fit(&rows, dim, h.query_kernel()));
        }
        h.rows = if cfg.half_storage {
            let mut half = Vec::with_capacity(rows.len());
            rlx_knn::half::encode(&rows, &mut half);
            Rows::F16(half)
        } else {
            Rows::F32(rows)
        };
        h.max_norm2 = data
            .par_chunks(dim)
            .map(|r| dot(r, r))
            .reduce(|| 0.0, f32::max);
        h.levels = (0..n as u32).map(|i| h.level_for(i) as u8).collect();
        h.links0 = vec![EMPTY; n * cfg.m0];
        h.deg0 = vec![0; n];
        h.upper = h
            .levels
            .iter()
            .map(|&l| vec![Vec::new(); l as usize])
            .collect();

        // Level 0 from the k-NN graph.
        let params = NnDescentParams::new(cfg.m0.min(n - 1));
        let knn = match cfg.metric {
            Metric::L2 => nn_descent(data, dim, rlx_knn::Metric::SqEuclidean, &params),
            Metric::Cosine => nn_descent(data, dim, rlx_knn::Metric::Cosine, &params),
            Metric::Dot => nn_descent(data, dim, rlx_knn::Metric::InnerProduct, &params),
        };
        let forward = Csr::from_rows(
            (0..n as u32)
                .into_par_iter()
                .map(|i| {
                    let cands = h.sorted_by_distance(
                        i,
                        knn.row(i as usize).iter().copied().filter(|&j| j != EMPTY),
                    );
                    h.select_neighbors(&cands, cfg.m0)
                })
                .collect(),
        );
        let reverse = forward.transpose();
        let rows: Vec<Vec<u32>> = (0..n as u32)
            .into_par_iter()
            .map(|i| {
                let ids = forward
                    .neighbors(i as usize)
                    .iter()
                    .chain(reverse.neighbors(i as usize))
                    .copied();
                h.select_neighbors(&h.sorted_by_distance(i, ids), cfg.m0)
            })
            .collect();
        for (i, r) in rows.iter().enumerate() {
            h.set_links(i as u32, 0, r);
        }

        // Upper layers: the usual insertion, restricted to levels ≥ 1.
        h.entry = Some(0);
        h.max_level = h.levels[0] as usize;
        for id in 1..n as u32 {
            let level = h.levels[id as usize] as usize;
            if level == 0 {
                continue;
            }
            h.connect(id, level, 1);
            if level > h.max_level {
                h.max_level = level;
                h.entry = Some(id);
            }
        }
        h.refine_level0();
        h
    }

    /// One Vamana-style pass over level 0 (Subramanya et al. 2019, DiskANN).
    ///
    /// A k-NN graph only offers each node candidates from its own
    /// neighbourhood, so on clustered data no link crosses between clusters
    /// and searches that start in the wrong one stay there (measured: recall
    /// stuck near 0.85 at any `ef` on real 32-dim embeddings, against 0.99
    /// for sequential inserts). Here each node also gets as candidates every
    /// node a search for it *expands* on the way from the entry — far-away
    /// nodes included — and the heuristic keeps the useful bridges.
    ///
    /// Batches of [`REFINE_BATCH`] nodes search in parallel on the graph as it
    /// stood before the batch; their links are then applied in id order, so
    /// the result is deterministic.
    fn refine_level0(&mut self) {
        let Some(entry) = self.entry else { return };
        let n = self.len();
        let m0 = self.cfg.m0;
        for b0 in (0..n).step_by(REFINE_BATCH) {
            let b1 = (b0 + REFINE_BATCH).min(n);
            let updates: Vec<Vec<u32>> = (b0 as u32..b1 as u32)
                .into_par_iter()
                .map(|u| {
                    let path = self.search_path(u, entry);
                    let cands = self.sorted_by_distance(
                        u,
                        path.into_iter().chain(self.links(u, 0).iter().copied()),
                    );
                    self.select_neighbors(&cands, m0)
                })
                .collect();
            let mut back: Vec<(u32, u32)> = Vec::new();
            for (u, list) in (b0 as u32..b1 as u32).zip(updates) {
                back.extend(list.iter().map(|&nb| (nb, u)));
                self.set_links(u, 0, &list);
            }
            // Back links grouped by target: each target is pruned once.
            back.sort_unstable();
            let groups: Vec<&[(u32, u32)]> = back.chunk_by(|a, b| a.0 == b.0).collect();
            let lists: Vec<(u32, Vec<u32>)> = groups
                .par_iter()
                .map(|g| {
                    let nb = g[0].0;
                    let existing = self.links(nb, 0);
                    let mut ids: Vec<u32> = existing.to_vec();
                    ids.extend(g.iter().map(|&(_, u)| u).filter(|u| !existing.contains(u)));
                    if ids.len() <= m0 {
                        (nb, ids)
                    } else {
                        (
                            nb,
                            self.select_neighbors(
                                &self.sorted_by_distance(nb, ids.into_iter()),
                                m0,
                            ),
                        )
                    }
                })
                .collect();
            for (nb, list) in lists {
                self.set_links(nb, 0, &list);
            }
        }
    }

    /// Nodes expanded by a best-first level-0 search (width
    /// `ef_construction`) for node `u`'s row, from `entry`.
    fn search_path(&self, u: u32, entry: u32) -> Vec<u32> {
        let mut x = Vec::new();
        self.row_into(u, &mut x);
        let space = BuildSpace { h: self, x: &x };
        let start = self.descend(&space, entry, self.max_level, 0);
        PATH.with(|state| {
            let (visited, frontier, results) = &mut *state.borrow_mut();
            visited.reset(self.len());
            frontier.clear();
            results.reset(self.cfg.ef_construction.max(1));
            let d = space.distance(start);
            visited.check_and_mark(start);
            frontier.push(d, start);
            results.push(d, start);
            let mut path = Vec::new();
            while let Some((d, v)) = frontier.pop() {
                if results.is_full() && d > results.bound() {
                    break;
                }
                path.push(v);
                for &w in self.links(v, 0) {
                    if !visited.check_and_mark(w) {
                        let dw = space.distance(w);
                        if dw < results.bound() {
                            results.push(dw, w);
                            frontier.push(dw, w);
                        }
                    }
                }
            }
            path.retain(|&v| v != u);
            path
        })
    }

    /// Level-0 graph neighbors of `id` — the blocks HNSW considers most similar
    /// to it. Used to *expand* a retrieval hit with its semantic neighborhood for
    /// richer context (the small-world graph already encodes this adjacency, so
    /// expansion is free — no extra search).
    pub fn neighbors(&self, id: u32) -> &[u32] {
        if (id as usize) < self.len() {
            self.links(id, 0)
        } else {
            &[]
        }
    }

    /// Level-0 search for `query` with result width `ef`: `(id, score)`
    /// best-first.
    fn search_level0(&self, query: &[f32], ef: usize) -> Vec<(u32, f32)> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        let mut q = query.to_vec();
        if self.cfg.metric == Metric::Cosine {
            normalize(&mut q);
        }
        let kernel = self.query_kernel();
        let exact = BuildSpace { h: self, x: &q };
        // Descend upper levels greedily to a single entry point.
        let cur = self.descend(&exact, entry, self.max_level, 0);
        // A lower bound on any distance, scaling `epsilon`.
        let min_distance = match kernel {
            Kernel::NegDot => -dot(&q, &q).sqrt() * self.max_norm2.sqrt(),
            _ => 0.0,
        };
        let mut found = if let Some(codes) = &self.codes {
            let mut pq = Sq8Query::default();
            codes.prepare(&q, &mut pq);
            let approx = self.search_layer(
                &CodeSpace { codes, query: &pq },
                &[cur],
                ef,
                0,
                self.cfg.epsilon,
                min_distance,
            );
            let mut exact: Vec<(f32, u32)> = approx
                .into_iter()
                .map(|(_, i)| (exact.distance(i), i))
                .collect();
            exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            exact
        } else {
            self.search_layer(&exact, &[cur], ef, 0, self.cfg.epsilon, min_distance)
        };
        found.dedup_by_key(|e| e.1);
        found
            .into_iter()
            .map(|(d, i)| (i, self.score_of(d)))
            .collect()
    }

    /// Approximate top-`k` most relevant node ids for `query`, best-first.
    /// `ef` (≥ k) trades recall for cost; `ef = max(k, 64)` is a good default.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        let mut res = self.search_level0(query, ef.max(k));
        res.truncate(k);
        res
    }

    /// **Fuzzy** top-k: like [`search`](Self::search) but drops matches whose
    /// score is below `min_score`, so weak/irrelevant hits aren't forced in when
    /// there are fewer than `k` confident matches. Returns 0..=k results.
    pub fn search_fuzzy(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        min_score: f32,
    ) -> Vec<(u32, f32)> {
        self.search(query, k, ef)
            .into_iter()
            .filter(|&(_, s)| s >= min_score)
            .collect()
    }

    /// **Radius / range** query: every node within a similarity `threshold`
    /// (score ≥ threshold) of `query`, up to `max` results, best-first. Tolerant
    /// (fuzzy) recall — returns *all* sufficiently-relevant blocks rather than a
    /// fixed count, so context that clears the relevance bar isn't cut off by k.
    /// For `L2`, `threshold` is a negative squared distance (e.g. `-r²`).
    pub fn search_radius(
        &self,
        query: &[f32],
        threshold: f32,
        max: usize,
        ef: usize,
    ) -> Vec<(u32, f32)> {
        // Widen the level-0 exploration (ef ≥ max) then keep everything in range.
        let mut res = self.search_level0(query, ef.max(max));
        res.retain(|&(_, s)| s >= threshold);
        res.truncate(max);
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_topk(vecs: &[Vec<f32>], q: &[f32], k: usize) -> Vec<u32> {
        let mut s: Vec<(u32, f32)> = vecs
            .iter()
            .enumerate()
            .map(|(i, v)| (i as u32, v.iter().zip(q).map(|(a, b)| a * b).sum::<f32>()))
            .collect();
        s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        s.truncate(k);
        s.into_iter().map(|(i, _)| i).collect()
    }

    // Deterministic pseudo-random vectors (no RNG dep).
    fn gen_vecs(n: usize, dim: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..dim)
                    .map(|j| {
                        let h = super::hash_unit((i as u64) << 20 ^ (j as u64 + 1));
                        (h as f32) * 2.0 - 1.0
                    })
                    .collect()
            })
            .collect()
    }

    fn recall_at_10(h: &Hnsw, vecs: &[Vec<f32>], queries: &[Vec<f32>], ef: usize) -> usize {
        queries
            .iter()
            .map(|q| {
                let want = brute_topk(vecs, q, 10);
                h.search(q, 10, ef)
                    .iter()
                    .filter(|(id, _)| want.contains(id))
                    .count()
            })
            .sum()
    }

    #[test]
    fn empty_search_is_empty() {
        let h = Hnsw::new(8, HnswConfig::default());
        assert!(h.search(&[0.0; 8], 5, 32).is_empty());
    }

    #[test]
    fn recall_matches_brute_force_top1() {
        let dim = 32;
        let vecs = gen_vecs(2000, dim);
        let mut h = Hnsw::new(dim, HnswConfig::default());
        for v in &vecs {
            h.insert(v);
        }
        assert_eq!(h.len(), 2000);
        // top-1 recall over many queries should be high.
        let mut hits = 0;
        let queries = gen_vecs(100, dim);
        for (qi, q) in queries.iter().enumerate() {
            let _ = qi;
            let got = h.search(q, 1, 64);
            let want = brute_topk(&vecs, q, 1);
            if !got.is_empty() && got[0].0 == want[0] {
                hits += 1;
            }
        }
        assert!(hits >= 90, "top-1 recall too low: {hits}/100");
    }

    // REGRESSION GUARD for the "HNSW recall 0% at scale" bug (1M telemetry).
    // A dense CLUSTER of near-identical vectors + a few OUTLIER "needles" (distinct
    // directions). Naive top-m selection ORPHANED the outliers (0/8 — their back-
    // links from cluster nodes got pruned as dissimilar, so greedy nav never entered
    // them). The HNSW diversity heuristic (Alg. 4) preserves those bridge links →
    // outliers stay reachable. Brute force is the 100% oracle.
    #[test]
    fn outlier_needles_expose_naive_neighbor_selection() {
        let dim = 32;
        let n_cluster = 3000usize;
        let n_needle = 8usize;
        // Cluster: all near a base direction (small per-dim jitter) → one dense blob.
        let base: Vec<f32> = (0..dim).map(|j| if j == 0 { 1.0 } else { 0.0 }).collect();
        let mut vecs: Vec<Vec<f32>> = (0..n_cluster)
            .map(|i| {
                let mut v = base.clone();
                for (j, x) in v.iter_mut().enumerate() {
                    *x += 0.05
                        * (super::hash_unit((i as u64) << 20 ^ (j as u64 + 1)) as f32 * 2.0 - 1.0);
                }
                v
            })
            .collect();
        // Needles: distinct one-hot-ish outlier directions (dims 5..5+n_needle).
        let needle_ids: Vec<u32> = (0..n_needle)
            .map(|i| {
                let mut v = vec![0.0f32; dim];
                v[5 + i] = 1.0;
                vecs.push(v);
                (n_cluster + i) as u32
            })
            .collect();
        let flat: Vec<f32> = vecs.concat();
        for (name, h) in [
            ("insert", {
                let mut h = Hnsw::new(dim, HnswConfig::default());
                for v in &vecs {
                    h.insert(v);
                }
                h
            }),
            ("build", Hnsw::build(dim, HnswConfig::default(), &flat)),
        ] {
            let mut hnsw_hits = 0usize;
            let mut brute_hits = 0usize;
            for (i, &nid) in needle_ids.iter().enumerate() {
                let mut q = vec![0.0f32; dim];
                q[5 + i] = 1.0; // query == needle direction
                if h.search(&q, 4, 400).iter().any(|&(id, _)| id == nid) {
                    hnsw_hits += 1;
                }
                if brute_topk(&vecs, &q, 4).contains(&nid) {
                    brute_hits += 1;
                }
            }
            eprintln!(
                "[hnsw-diag] {name}: outlier needles: HNSW {hnsw_hits}/{n_needle}, brute {brute_hits}/{n_needle}"
            );
            assert_eq!(
                brute_hits, n_needle,
                "brute force must find every outlier needle"
            );
            // With the diversity heuristic the outliers keep their in-links and stay
            // reachable — HNSW must now find (nearly) all of them (was 0/8 before).
            assert!(
                hnsw_hits >= n_needle - 1,
                "{name}: HNSW orphaned outliers ({hnsw_hits}/{n_needle}) — diversity heuristic regressed"
            );
        }
    }

    #[test]
    fn recall_at_10_is_high() {
        let dim = 24;
        let vecs = gen_vecs(3000, dim);
        let mut h = Hnsw::new(dim, HnswConfig::default());
        for v in &vecs {
            h.insert(v);
        }
        let queries = gen_vecs(50, dim);
        let overlap = recall_at_10(&h, &vecs, &queries, 100);
        // ≥85% of the true top-10 recovered on average.
        assert!(
            overlap >= 50 * 10 * 85 / 100,
            "recall@10 too low: {overlap}/500"
        );
    }

    #[test]
    fn bulk_build_matches_insert_recall_for_every_metric() {
        let dim = 24;
        let vecs = gen_vecs(3000, dim);
        let flat: Vec<f32> = vecs.concat();
        let queries = gen_vecs(50, dim);
        for metric in [Metric::Dot, Metric::L2, Metric::Cosine] {
            let cfg = HnswConfig {
                metric,
                ..Default::default()
            };
            let built = Hnsw::build(dim, cfg, &flat);
            assert_eq!(built.len(), 3000);
            // Same levels and entry as growing it one insert at a time.
            let mut grown = Hnsw::new(dim, cfg);
            for v in &vecs {
                grown.insert(v);
            }
            assert_eq!(built.levels, grown.levels);
            assert_eq!(built.entry, grown.entry);
            if metric == Metric::Dot {
                let b = recall_at_10(&built, &vecs, &queries, 100);
                let g = recall_at_10(&grown, &vecs, &queries, 100);
                assert!(
                    b >= 450 && b + 15 >= g,
                    "{metric:?}: build {b}/500 vs insert {g}/500"
                );
            }
            // Bulk-built indexes keep growing by insert.
            let mut grown_more = built;
            grown_more.insert(&vecs[0]);
            assert_eq!(grown_more.len(), 3001);
            assert!(
                grown_more
                    .search(&vecs[0], 2, 64)
                    .iter()
                    .any(|&(id, _)| id == 3000)
            );
        }
    }

    // REGRESSION GUARD: a bulk build over tight clusters just larger than `m0`.
    // Every member's k-NN candidates (and reverse edges) are its cluster mates,
    // so a level-0 graph wired from the k-NN graph alone has no links between
    // clusters. About 1 in 9 clusters of 34 has no node above level 0, so the
    // descent ends in another cluster and level 0 cannot leave it (real
    // embeddings: recall stuck near 0.85 at any ef). `refine_level0` adds the
    // nodes a search expands on its way in as candidates, restoring bridges.
    #[test]
    fn bulk_build_bridges_tight_clusters() {
        let dim = 16;
        let (clusters, size) = (400usize, 34usize);
        let unit = |s: u64| super::hash_unit(s) as f32 * 2.0 - 1.0;
        let vecs: Vec<Vec<f32>> = (0..clusters * size)
            .map(|i| {
                let c = (i / size) as u64;
                (0..dim as u64)
                    .map(|j| {
                        10.0 * unit(c << 32 ^ j) + 0.01 * unit((i as u64) << 20 ^ j ^ 0xC0FFEE)
                    })
                    .collect()
            })
            .collect();
        let flat: Vec<f32> = vecs.concat();
        let queries: Vec<Vec<f32>> = (0..200u64)
            .map(|q| {
                let c = q * 2;
                (0..dim as u64)
                    .map(|j| 10.0 * unit(c << 32 ^ j) + 0.01 * unit(q << 40 ^ j))
                    .collect()
            })
            .collect();
        let cfg = HnswConfig {
            metric: Metric::L2,
            ..Default::default()
        };
        let l2_recall = |h: &Hnsw| -> usize {
            queries
                .iter()
                .map(|q| {
                    let mut by: Vec<(f32, u32)> = vecs
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            (
                                v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum(),
                                i as u32,
                            )
                        })
                        .collect();
                    by.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let want: Vec<u32> = by[..10].iter().map(|e| e.1).collect();
                    h.search(q, 10, 64)
                        .iter()
                        .filter(|(id, _)| want.contains(id))
                        .count()
                })
                .sum()
        };
        let built = l2_recall(&Hnsw::build(dim, cfg, &flat));
        let mut grown = Hnsw::new(dim, cfg);
        for v in &vecs {
            grown.insert(v);
        }
        let grown = l2_recall(&grown);
        eprintln!("[hnsw-diag] tight clusters recall@10: build {built}/2000, insert {grown}/2000");
        assert!(
            built >= 1950 && built + 20 >= grown,
            "build {built}/2000 vs insert {grown}/2000"
        );
    }

    #[test]
    fn half_storage_halves_memory_and_keeps_recall() {
        let dim = 32;
        let vecs = gen_vecs(4000, dim);
        let flat: Vec<f32> = vecs.concat();
        let queries = gen_vecs(50, dim);
        for metric in [Metric::Dot, Metric::L2] {
            let full = HnswConfig {
                metric,
                ..Default::default()
            };
            let half = HnswConfig {
                half_storage: true,
                ..full
            };
            for (name, f, h) in [
                (
                    "build",
                    Hnsw::build(dim, full, &flat),
                    Hnsw::build(dim, half, &flat),
                ),
                (
                    "insert",
                    {
                        let mut x = Hnsw::new(dim, full);
                        vecs.iter().for_each(|v| {
                            x.insert(v);
                        });
                        x
                    },
                    {
                        let mut x = Hnsw::new(dim, half);
                        vecs.iter().for_each(|v| {
                            x.insert(v);
                        });
                        x
                    },
                ),
            ] {
                assert_eq!(h.vector_bytes() * 2, f.vector_bytes());
                if metric == Metric::Dot {
                    let (rf, rh) = (
                        recall_at_10(&f, &vecs, &queries, 64),
                        recall_at_10(&h, &vecs, &queries, 64),
                    );
                    assert!(rh + 10 >= rf, "{name}: half {rh}/500 vs f32 {rf}/500");
                }
                // Scores are the exact ones up to half rounding of the keys.
                let q = &queries[3];
                for (id, s) in h.search(q, 5, 64) {
                    let v = &vecs[id as usize];
                    let want = match metric {
                        Metric::L2 => -v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum::<f32>(),
                        _ => v.iter().zip(q).map(|(a, b)| a * b).sum::<f32>(),
                    };
                    assert!(
                        (s - want).abs() <= 2e-3 * want.abs().max(1.0),
                        "{name} {metric:?}: {s} vs {want}"
                    );
                }
            }
        }
        // With codes, the rerank reads the halves.
        let both = Hnsw::build(
            dim,
            HnswConfig {
                quantize: true,
                half_storage: true,
                ..Default::default()
            },
            &flat,
        );
        assert!(recall_at_10(&both, &vecs, &queries, 64) >= 450);
    }

    #[test]
    fn quantized_and_epsilon_search() {
        let dim = 32;
        let vecs = gen_vecs(4000, dim);
        let flat: Vec<f32> = vecs.concat();
        let queries = gen_vecs(50, dim);
        let plain = Hnsw::build(dim, HnswConfig::default(), &flat);
        let quant = Hnsw::build(
            dim,
            HnswConfig {
                quantize: true,
                ..Default::default()
            },
            &flat,
        );
        assert!(quant.codes.is_some());
        let p = recall_at_10(&plain, &vecs, &queries, 64);
        let q = recall_at_10(&quant, &vecs, &queries, 64);
        assert!(q + 25 >= p, "quantized recall {q}/500 vs exact {p}/500");
        // Quantized scores are exact (reranked).
        let (id, s) = quant.search(&queries[0], 1, 64)[0];
        let want: f32 = queries[0]
            .iter()
            .zip(&vecs[id as usize])
            .map(|(a, b)| a * b)
            .sum();
        assert!((s - want).abs() < 1e-4 * want.abs().max(1.0));
        // Dot search on this set is already exact at ef = 10; L2 is not.
        let l2 = |epsilon| {
            Hnsw::build(
                dim,
                HnswConfig {
                    metric: Metric::L2,
                    epsilon,
                    ..Default::default()
                },
                &flat,
            )
        };
        let l2_recall = |h: &Hnsw| -> usize {
            queries
                .iter()
                .map(|q| {
                    let mut by_l2: Vec<(f32, u32)> = vecs
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            (
                                v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum(),
                                i as u32,
                            )
                        })
                        .collect();
                    by_l2.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let want: Vec<u32> = by_l2[..10].iter().map(|e| e.1).collect();
                    h.search(q, 10, 10)
                        .iter()
                        .filter(|(id, _)| want.contains(id))
                        .count()
                })
                .sum()
        };
        let (narrow, wide) = (l2_recall(&l2(0.0)), l2_recall(&l2(0.5)));
        assert!(
            wide > narrow,
            "epsilon should widen the search: {wide} vs {narrow}"
        );
    }

    #[test]
    fn l2_metric_recall() {
        let dim = 32;
        let vecs = gen_vecs(1500, dim);
        let mut h = Hnsw::new(
            dim,
            HnswConfig {
                metric: Metric::L2,
                ..Default::default()
            },
        );
        for v in &vecs {
            h.insert(v);
        }
        let queries = gen_vecs(50, dim);
        let mut hits = 0;
        for q in &queries {
            let mut s: Vec<(u32, f32)> = vecs
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    (
                        i as u32,
                        -v.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum::<f32>(),
                    )
                })
                .collect();
            s.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let got = h.search(q, 1, 64);
            if !got.is_empty() && got[0].0 == s[0].0 {
                hits += 1;
            }
        }
        assert!(hits >= 44, "L2 top-1 recall too low: {hits}/50");
    }

    #[test]
    fn fuzzy_and_radius_filter_by_score() {
        let dim = 24;
        let vecs = gen_vecs(1000, dim);
        let mut h = Hnsw::new(dim, HnswConfig::default()); // Dot
        for v in &vecs {
            h.insert(v);
        }
        // Query = a stored vector → its self-dot (‖v‖²) is a high score.
        let q = &vecs[42];
        let self_score = q.iter().map(|x| x * x).sum::<f32>();
        // Radius at 90% of the self score returns a bounded, in-range set incl. #42.
        let r = h.search_radius(q, self_score * 0.9, 50, 128);
        assert!(
            r.iter().all(|&(_, s)| s >= self_score * 0.9),
            "radius kept out-of-range"
        );
        assert!(
            r.iter().any(|&(id, _)| id == 42),
            "radius missed the exact match"
        );
        assert!(r.len() < vecs.len(), "radius should not return everything");
        // Fuzzy top-k with a floor above most matches → few strong hits.
        let f = h.search_fuzzy(q, 20, 128, self_score * 0.9);
        assert!(f.len() <= 20 && f.iter().all(|&(_, s)| s >= self_score * 0.9));
    }

    #[test]
    fn deterministic_rebuild() {
        let dim = 16;
        let vecs = gen_vecs(500, dim);
        let build = || {
            let mut h = Hnsw::new(dim, HnswConfig::default());
            for v in &vecs {
                h.insert(v);
            }
            h.search(&vecs[0], 10, 64)
        };
        assert_eq!(build(), build());
        let flat: Vec<f32> = vecs.concat();
        let bulk = || Hnsw::build(dim, HnswConfig::default(), &flat).search(&vecs[0], 10, 64);
        assert_eq!(bulk(), bulk());
    }
}
