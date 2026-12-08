// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A labelled vector index: embeddings in, the labels nearest a query out.
//!
//! Each vector carries a label (an entry id, a document id, …); one label may
//! hold several vectors (a template and its example queries), and
//! [`VectorIndex::best_labels`] gives each label's best match once. Search is
//! exact up to [`VectorIndex::exact_limit`] vectors and through
//! [`Hnsw`] past it, built when the index first grows past the limit.
//! Vectors of the wrong width or with a non-finite component are refused, not
//! compared on their common prefix.
//!
//! [`VectorIndex::to_bytes`] keeps the labels and vectors; reading them back
//! rebuilds the HNSW graph, which is deterministic, so the index is the same
//! one.

use anyhow::{Result, bail, ensure};

use crate::hnsw::{Hnsw, HnswConfig, Metric};
use rlx_knn::distance::{dot, norm, sq_l2};

/// Vectors searched exactly by default: a scan of this many is well under a
/// millisecond at embedding widths, and exact.
pub const DEFAULT_EXACT_LIMIT: usize = 4096;

const MAGIC: &[u8; 8] = b"RLXVIDX1";

/// One match: the vector's id (insertion order), its label, and its score
/// (higher is closer, as in [`Metric`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit<'a> {
    pub id: u32,
    pub label: &'a str,
    pub score: f32,
}

pub struct VectorIndex {
    dim: usize,
    cfg: HnswConfig,
    exact_limit: usize,
    labels: Vec<String>,
    /// `len × dim`, row-major.
    vectors: Vec<f32>,
    norms: Vec<f32>,
    hnsw: Option<Hnsw>,
    /// Read-only search index from [`VectorIndex::freeze`].
    frozen: Option<rlx_knn::SearchIndex>,
}

thread_local! {
    static FROZEN_WORKSPACE: std::cell::RefCell<rlx_knn::Workspace> = Default::default();
}

impl std::fmt::Debug for VectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorIndex")
            .field("dim", &self.dim)
            .field("metric", &self.cfg.metric)
            .field("len", &self.len())
            .field("hnsw", &self.hnsw.is_some())
            .finish()
    }
}

impl VectorIndex {
    /// An empty index of `dim`-wide vectors, `metric` scored.
    pub fn new(dim: usize, metric: Metric) -> Self {
        Self::with_config(
            dim,
            HnswConfig {
                metric,
                ..HnswConfig::default()
            },
            DEFAULT_EXACT_LIMIT,
        )
    }

    /// [`Self::new`] with the HNSW parameters and the size past which search
    /// goes through HNSW.
    pub fn with_config(dim: usize, cfg: HnswConfig, exact_limit: usize) -> Self {
        Self {
            dim,
            cfg,
            exact_limit,
            labels: Vec::new(),
            vectors: Vec::new(),
            norms: Vec::new(),
            hnsw: None,
            frozen: None,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn metric(&self) -> Metric {
        self.cfg.metric
    }

    /// Switch searches to a static index for read-only use: rlx-knn's
    /// [`SearchIndex`](rlx_knn::SearchIndex) (NN-Descent graph, diversified,
    /// tree-ordered vertices, entry points from an RP tree), searched with
    /// `ef = max(k, 64)` and `ε = 0.1`. At equal or better recall@10 it was
    /// 1.2–1.6× faster than the HNSW on 62k real 32-dim embeddings and no
    /// faster on MNIST (784-dim), measured on a heavily loaded machine. Scores
    /// are unchanged (this index's own formula). The next [`Self::insert`]
    /// drops it and search returns to the HNSW, which keeps growing as before;
    /// [`Self::to_bytes`] is unaffected. While frozen the vectors are held
    /// twice (the static index keeps its own reordered copy). A no-op at or
    /// below [`Self::exact_limit`], where search is exact.
    pub fn freeze(&mut self) {
        if self.len() <= self.exact_limit || self.len() < 2 {
            return;
        }
        let metric = match self.cfg.metric {
            Metric::Dot => rlx_knn::Metric::InnerProduct,
            Metric::Cosine => rlx_knn::Metric::Cosine,
            Metric::L2 => rlx_knn::Metric::SqEuclidean,
        };
        self.frozen = Some(rlx_knn::SearchIndex::build(
            &self.vectors,
            self.dim,
            metric,
            &rlx_knn::IndexParams::default(),
        ));
    }

    /// Whether [`Self::freeze`] is in effect.
    pub fn is_frozen(&self) -> bool {
        self.frozen.is_some()
    }

    pub fn exact_limit(&self) -> usize {
        self.exact_limit
    }

    pub fn len(&self) -> usize {
        self.labels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    pub fn label(&self, id: u32) -> &str {
        &self.labels[id as usize]
    }

    pub fn vector(&self, id: u32) -> &[f32] {
        let at = id as usize * self.dim;
        &self.vectors[at..at + self.dim]
    }

    fn check(&self, what: &str, v: &[f32]) -> Result<()> {
        ensure!(
            v.len() == self.dim,
            "{what} is {} wide; the index holds {}-wide vectors",
            v.len(),
            self.dim
        );
        if let Some(i) = v.iter().position(|x| !x.is_finite()) {
            bail!("{what} has a non-finite component at {i}");
        }
        Ok(())
    }

    /// Add `vector` under `label`; its id.
    pub fn insert(&mut self, label: &str, vector: &[f32]) -> Result<u32> {
        self.check("the vector", vector)?;
        self.frozen = None;
        let id = self.labels.len() as u32;
        self.labels.push(label.to_string());
        self.vectors.extend_from_slice(vector);
        self.norms.push(norm(vector));
        if let Some(h) = &mut self.hnsw {
            h.insert(vector);
        } else if self.len() > self.exact_limit {
            // Bulk-load everything so far (parallel); later vectors insert.
            self.hnsw = Some(Hnsw::build(self.dim, self.cfg, &self.vectors));
        }
        Ok(id)
    }

    fn score(&self, q: &[f32], q_norm: f32, id: u32) -> f32 {
        let v = self.vector(id);
        match self.cfg.metric {
            Metric::Dot => dot(q, v),
            Metric::Cosine => {
                let den = q_norm * self.norms[id as usize];
                if den > 1e-12 { dot(q, v) / den } else { 0.0 }
            }
            Metric::L2 => -sq_l2(q, v),
        }
    }

    /// Ids and scores of up to `k` nearest vectors, best first.
    fn nearest(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        if let Some(f) = &self.frozen {
            let q_norm = norm(query);
            return FROZEN_WORKSPACE.with(|ws| {
                f.search(query, k, k.max(64), 0.1, &mut ws.borrow_mut())
                    .into_iter()
                    .map(|(id, _)| (id, self.score(query, q_norm, id)))
                    .collect()
            });
        }
        if let Some(h) = &self.hnsw {
            // Scores from the index's own formula, so both paths agree.
            let q_norm = norm(query);
            return h
                .search(query, k, k.max(64))
                .into_iter()
                .map(|(id, _)| (id, self.score(query, q_norm, id)))
                .collect();
        }
        let q_norm = norm(query);
        let mut all: Vec<(u32, f32)> = (0..self.len() as u32)
            .map(|id| (id, self.score(query, q_norm, id)))
            .collect();
        let k = k.min(all.len());
        if k == 0 {
            return Vec::new();
        }
        let by_score = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        all.select_nth_unstable_by(k - 1, by_score);
        all.truncate(k);
        all.sort_by(by_score);
        all
    }

    /// Up to `k` nearest vectors to `query`, best first.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Hit<'_>>> {
        self.check("the query", query)?;
        Ok(self
            .nearest(query, k)
            .into_iter()
            .map(|(id, score)| self.hit(id, score))
            .collect())
    }

    /// Up to `k` labels nearest `query`, each by its best vector, best first,
    /// keeping only those scoring at least `min_score`.
    pub fn best_labels(&self, query: &[f32], k: usize, min_score: f32) -> Result<Vec<Hit<'_>>> {
        self.check("the query", query)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        // A label may hold several of the nearest vectors: look wider than k
        // until k labels are found or the index is spent.
        let mut wide = k.saturating_mul(8).min(self.len());
        loop {
            let mut out: Vec<Hit<'_>> = Vec::new();
            // Past a score under the bar, looking wider finds nothing more.
            let mut below = false;
            for (id, score) in self.nearest(query, wide) {
                if score < min_score {
                    below = true;
                    break;
                }
                let label = self.label(id);
                if !out.iter().any(|h| h.label == label) {
                    out.push(self.hit(id, score));
                    if out.len() == k {
                        break;
                    }
                }
            }
            if out.len() == k || wide >= self.len() || below {
                return Ok(out);
            }
            wide = wide.saturating_mul(4).min(self.len());
        }
    }

    /// The label nearest `query`, when it scores at least `min_score`.
    pub fn best(&self, query: &[f32], min_score: f32) -> Result<Option<Hit<'_>>> {
        Ok(self.best_labels(query, 1, min_score)?.into_iter().next())
    }

    /// `label`'s best vector for `query`, scored exactly (none when the
    /// index holds no vector under `label`): how near a query is to one
    /// label, whatever else is nearer.
    pub fn label_score(&self, query: &[f32], label: &str) -> Result<Option<Hit<'_>>> {
        self.check("the query", query)?;
        let q_norm = norm(query);
        Ok((0..self.len() as u32)
            .filter(|&id| self.label(id) == label)
            .map(|id| (id, self.score(query, q_norm, id)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|(id, score)| self.hit(id, score)))
    }

    fn hit(&self, id: u32, score: f32) -> Hit<'_> {
        Hit {
            id,
            label: self.label(id),
            score,
        }
    }

    /// The index as bytes: its settings, labels and vectors (little-endian).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(48 + self.vectors.len() * 4);
        b.extend_from_slice(MAGIC);
        let metric = match self.cfg.metric {
            Metric::Dot => 0u32,
            Metric::Cosine => 1,
            Metric::L2 => 2,
        };
        for v in [
            self.dim,
            metric as usize,
            self.cfg.m,
            self.cfg.m0,
            self.cfg.ef_construction,
            self.exact_limit,
            self.len(),
        ] {
            b.extend_from_slice(&(v as u64).to_le_bytes());
        }
        for l in &self.labels {
            b.extend_from_slice(&(l.len() as u64).to_le_bytes());
            b.extend_from_slice(l.as_bytes());
        }
        for x in &self.vectors {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    /// Read back [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader { bytes, at: 0 };
        ensure!(r.take(8)? == MAGIC, "not an RLX vector index");
        let mut header = [0usize; 7];
        for h in &mut header {
            *h = r.u64()? as usize;
        }
        let [dim, metric, m, m0, ef_construction, exact_limit, len] = header;
        let metric = match metric {
            0 => Metric::Dot,
            1 => Metric::Cosine,
            2 => Metric::L2,
            x => bail!("unknown metric {x}"),
        };
        let cfg = HnswConfig {
            m,
            m0,
            ef_construction,
            metric,
            ..HnswConfig::default()
        };
        let mut index = Self::with_config(dim, cfg, exact_limit);
        let mut labels = Vec::with_capacity(len.min(1 << 20));
        for _ in 0..len {
            let n = r.u64()? as usize;
            labels.push(String::from_utf8(r.take(n)?.to_vec())?);
        }
        let width = len
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("index size overflows"))?;
        let vectors = rlx_ir::bytes::decode_le_vec::<f32>(r.take(width)?);
        ensure!(
            r.at == bytes.len(),
            "{} bytes after the index",
            bytes.len() - r.at
        );
        for (i, label) in labels.iter().enumerate() {
            index.insert(label, &vectors[i * dim..(i + 1) * dim])?;
        }
        Ok(index)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.bytes.len());
        let Some(end) = end else {
            bail!("the index ends early");
        };
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic vectors in `[-1, 1)`.
    fn vecs(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut rng = rlx_ir::Philox4x32::new(seed);
        (0..n)
            .map(|_| (0..dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect())
            .collect()
    }

    #[test]
    fn exact_search_ranks_by_the_metric() {
        let mut ix = VectorIndex::new(2, Metric::Cosine);
        ix.insert("east", &[1.0, 0.0]).unwrap();
        ix.insert("north", &[0.0, 3.0]).unwrap();
        ix.insert("north-east", &[2.0, 2.0]).unwrap();
        let hits = ix.search(&[1.0, 0.2], 2).unwrap();
        assert_eq!(hits[0].label, "east");
        assert_eq!(hits[1].label, "north-east");
        assert!((hits[0].score - 1.0 / 1.04f32.sqrt()).abs() < 1e-6);
        let mut l2 = VectorIndex::new(2, Metric::L2);
        l2.insert("far", &[10.0, 0.0]).unwrap();
        l2.insert("near", &[1.0, 1.0]).unwrap();
        let best = l2.search(&[0.0, 0.0], 1).unwrap()[0];
        assert_eq!((best.label, best.score), ("near", -2.0));
    }

    #[test]
    fn wrong_widths_and_non_finite_values_are_refused() {
        let mut ix = VectorIndex::new(3, Metric::Dot);
        assert!(ix.insert("a", &[1.0, 2.0]).is_err());
        assert!(ix.insert("a", &[1.0, f32::NAN, 0.0]).is_err());
        ix.insert("a", &[1.0, 2.0, 3.0]).unwrap();
        assert!(ix.search(&[1.0; 4], 1).is_err());
        assert!(ix.best(&[f32::INFINITY, 0.0, 0.0], 0.0).is_err());
        assert!(
            VectorIndex::new(3, Metric::Dot)
                .search(&[0.0; 3], 5)
                .unwrap()
                .is_empty()
        );
    }

    /// Several vectors per label: each label once, by its best, and the
    /// threshold turns a weak best into no match.
    #[test]
    fn best_labels_dedupe_and_threshold() {
        let mut ix = VectorIndex::new(2, Metric::Cosine);
        for v in [[1.0, 0.0], [0.99, 0.1], [0.98, 0.2]] {
            ix.insert("convert", &v).unwrap();
        }
        ix.insert("rescale", &[0.7, 0.7]).unwrap();
        ix.insert("sample_size", &[-1.0, 0.0]).unwrap();
        let hits = ix.best_labels(&[1.0, 0.05], 3, -2.0).unwrap();
        let labels: Vec<&str> = hits.iter().map(|h| h.label).collect();
        assert_eq!(labels, ["convert", "rescale", "sample_size"]);
        let close = ix.best_labels(&[1.0, 0.05], 3, 0.5).unwrap();
        assert_eq!(close.len(), 2);
        assert_eq!(
            ix.best(&[1.0, 0.05], 0.9).unwrap().unwrap().label,
            "convert"
        );
        assert!(ix.best(&[0.0, -1.0], 0.5).unwrap().is_none());
        // One label's best, though another's is nearer.
        let ss = ix
            .label_score(&[1.0, 0.05], "sample_size")
            .unwrap()
            .unwrap();
        assert_eq!((ss.id, ss.label), (4, "sample_size"));
        assert!(ss.score < -0.99);
        assert!(ix.label_score(&[1.0, 0.0], "nothing").unwrap().is_none());
    }

    /// Past the exact limit, HNSW answers: top-1 agrees with the exact scan
    /// on nearly every query, and its scores are the exact formula's.
    #[test]
    fn hnsw_past_the_limit_agrees_with_exact() {
        let dim = 24;
        let data = vecs(1500, dim, 7);
        let cfg = HnswConfig {
            metric: Metric::Cosine,
            ..HnswConfig::default()
        };
        let mut exact = VectorIndex::with_config(dim, cfg, usize::MAX);
        let mut approx = VectorIndex::with_config(dim, cfg, 200);
        for (i, v) in data.iter().enumerate() {
            exact.insert(&format!("e{}", i % 300), v).unwrap();
            approx.insert(&format!("e{}", i % 300), v).unwrap();
        }
        assert!(approx.hnsw.is_some() && exact.hnsw.is_none());
        let queries = vecs(100, dim, 99);
        let mut agree = 0;
        for q in &queries {
            let a = approx.search(q, 1).unwrap()[0];
            let e = exact.search(q, 1).unwrap()[0];
            if a.id == e.id {
                assert_eq!(a.score, e.score);
                agree += 1;
            }
            let la = approx.best_labels(q, 5, f32::NEG_INFINITY).unwrap();
            assert_eq!(la.len(), 5);
        }
        assert!(agree >= 95, "top-1 agreement {agree}/100");
    }

    #[test]
    fn bytes_round_trip_to_the_same_index() {
        let dim = 16;
        let cfg = HnswConfig {
            metric: Metric::L2,
            ..HnswConfig::default()
        };
        let mut ix = VectorIndex::with_config(dim, cfg, 50);
        for (i, v) in vecs(120, dim, 3).iter().enumerate() {
            ix.insert(&format!("entry-{}", i % 40), v).unwrap();
        }
        let bytes = ix.to_bytes();
        let back = VectorIndex::from_bytes(&bytes).unwrap();
        assert_eq!(
            (back.len(), back.dim(), back.metric()),
            (120, dim, Metric::L2)
        );
        assert_eq!(back.exact_limit(), 50);
        assert_eq!(back.to_bytes(), bytes);
        for q in vecs(20, dim, 11) {
            assert_eq!(ix.search(&q, 4).unwrap(), back.search(&q, 4).unwrap());
        }
        assert!(VectorIndex::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(VectorIndex::from_bytes(b"RLXVIDX0").is_err());
    }

    #[test]
    fn frozen_index_matches_exact_and_thaws_on_insert() {
        let dim = 24;
        let data = vecs(5000, dim, 21);
        let queries = vecs(40, dim, 22);
        for metric in [Metric::L2, Metric::Cosine, Metric::Dot] {
            let cfg = HnswConfig {
                metric,
                ..HnswConfig::default()
            };
            let mut ix = VectorIndex::with_config(dim, cfg, 100);
            let mut exact = VectorIndex::with_config(dim, cfg, usize::MAX);
            for (i, v) in data.iter().enumerate() {
                ix.insert(&format!("e{i}"), v).unwrap();
                exact.insert(&format!("e{i}"), v).unwrap();
            }
            let recall = |ix: &VectorIndex| -> usize {
                queries
                    .iter()
                    .map(|q| {
                        let want: Vec<u32> =
                            exact.search(q, 10).unwrap().iter().map(|h| h.id).collect();
                        ix.search(q, 10)
                            .unwrap()
                            .iter()
                            .filter(|h| want.contains(&h.id))
                            .count()
                    })
                    .sum()
            };
            let hnsw = recall(&ix);
            ix.freeze();
            assert!(ix.is_frozen());
            let frozen = recall(&ix);
            assert!(
                frozen >= 380,
                "{metric:?}: frozen recall {frozen}/400 (hnsw {hnsw}/400)"
            );
            // Scores come from the index's formula either way.
            let q = &queries[0];
            let (f, e) = (ix.search(q, 1).unwrap()[0], exact.search(q, 1).unwrap()[0]);
            if f.id == e.id {
                assert_eq!(f.score, e.score);
            }
            ix.insert("late", &queries[1]).unwrap();
            assert!(!ix.is_frozen());
            assert_eq!(ix.search(&queries[1], 1).unwrap()[0].label, "late");
        }
    }
}
