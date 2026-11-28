// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sensitivity: the output KL each item costs at each code, alone.
//!
//! [`Model`] is what the compiler needs of a network: logits per calibration
//! batch, and a way to put one item's values in place. [`Scorer`] turns that
//! into KL from the original; [`Measurer`] is the [`Model`] of an RLX graph
//! with f32 params.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::{Dim, Graph};
use rlx_runtime::{CompiledGraph, Session};
use serde::{Deserialize, Serialize};

use crate::code::Code;
use crate::item::Item;
use crate::plan::Plan;

/// One calibration batch: named graph inputs.
pub type Batch = Vec<(String, Vec<f32>)>;

/// One item at one code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub item: String,
    pub code: Code,
    pub bits: u64,
    pub weights: u64,
    /// Mean per-position KL(original ‖ quantized), in nats.
    pub kl: f64,
    /// Filled by [`Measurements::predict`], not measured.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub predicted: bool,
}

/// Every record of a measurement run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Measurements {
    pub records: Vec<Record>,
}

impl Measurements {
    /// `item`'s records, in measurement order.
    pub fn options(&self, item: &str) -> Vec<&Record> {
        self.records.iter().filter(|r| r.item == item).collect()
    }

    pub fn get(&self, item: &str, code: Code) -> Option<&Record> {
        self.records
            .iter()
            .find(|r| r.item == item && r.code == code)
    }

    /// Append `other`'s records (measurements made in separate runs).
    pub fn extend(&mut self, other: Measurements) {
        self.records.extend(other.records);
    }

    /// Record `item` at `code` as costing no KL: the code it is stored in
    /// (the original's own bytes), so the plan may keep it as is.
    pub fn keep(&mut self, item: &Item, code: Code) -> Result<()> {
        let bits = item
            .bits(code)
            .with_context(|| format!("item {}: {code} does not divide its rows", item.name))?;
        self.records
            .retain(|r| !(r.item == item.name && r.code == code));
        self.records.push(Record {
            item: item.name.clone(),
            code,
            bits,
            weights: item.weights(),
            kl: 0.0,
            predicted: false,
        });
        Ok(())
    }

    /// Fill the options of `menu` an item was not measured at, as LookAtMyQuant
    /// does: the item's KL at `anchor` × the median, over items of the same
    /// `group` measured at both, of KL(code) ÷ KL(anchor) (pooled over every
    /// item when its group has none). Items without an anchor record are left
    /// alone. Returns how many records it added.
    pub fn predict(
        &mut self,
        items: &[Item],
        menu: &[Code],
        anchor: Code,
        group: impl Fn(&Item) -> String,
    ) -> usize {
        let measured =
            |m: &Self, i: &str, c: Code| m.get(i, c).filter(|r| !r.predicted).map(|r| r.kl);
        let ratios = |members: &[&Item], code: Code| -> Option<f64> {
            let mut r: Vec<f64> = members
                .iter()
                .filter_map(|it| {
                    let a = measured(self, &it.name, anchor)?;
                    let c = measured(self, &it.name, code)?;
                    (a > 0.0).then_some(c / a)
                })
                .collect();
            if r.is_empty() {
                return None;
            }
            r.sort_by(f64::total_cmp);
            Some(r[r.len() / 2])
        };
        let all: Vec<&Item> = items.iter().collect();
        let mut add = Vec::new();
        for it in items {
            let Some(a) = measured(self, &it.name, anchor) else {
                continue;
            };
            let g = group(it);
            let peers: Vec<&Item> = items.iter().filter(|o| group(o) == g).collect();
            for &code in menu {
                if self.get(&it.name, code).is_some() {
                    continue;
                }
                let (Some(bits), Some(ratio)) = (
                    it.bits(code),
                    ratios(&peers, code).or_else(|| ratios(&all, code)),
                ) else {
                    continue;
                };
                add.push(Record {
                    item: it.name.clone(),
                    code,
                    bits,
                    weights: it.weights(),
                    kl: a * ratio,
                    predicted: true,
                });
            }
        }
        let n = add.len();
        self.records.extend(add);
        n
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("records serialize")
    }

    pub fn from_json(s: &str) -> Result<Self> {
        serde_json::from_str(s).context("parse measurements")
    }
}

/// A network the compiler can measure.
pub trait Model {
    /// Number of calibration batches.
    fn batches(&self) -> usize;
    /// Length of the logits' last axis.
    fn vocab(&self) -> usize;
    /// Logits (`positions × vocab`) of batch `b` with the weights as they are.
    fn logits(&mut self, b: usize) -> Result<Vec<f32>>;
    /// `item`'s original values, row-major in its quantization layout.
    fn original(&self, item: &Item) -> Result<Vec<f32>>;
    /// Put `values` (as [`Self::original`] returns them) in place of `item`'s
    /// weights, in every param it writes.
    fn install(&mut self, item: &Item, values: &[f32]) -> Result<()>;

    /// Put `item`'s original weights back (`orig` = [`Self::original`]). A
    /// model that keeps the original encoded can skip re-encoding it.
    fn restore(&mut self, item: &Item, orig: &[f32]) -> Result<()> {
        self.install(item, orig)
    }

    /// Importance weights for `item` (`cols` values per group of rows, as
    /// [`Code::encode_weighted`] takes them), when the model has an imatrix.
    fn importance(&self, _item: &Item) -> Option<Vec<f32>> {
        None
    }

    /// `E[x xᵀ]` over `item`'s columns (row-major `cols × cols`), when the
    /// model has one: codes are then placed with LDLQ error feedback
    /// (feature `ldlq`).
    fn hessian(&self, _item: &Item) -> Option<&[f64]> {
        None
    }
}

/// `item` at `code` from its original values, with the model's importance.
fn coded<M: Model>(model: &M, item: &Item, code: Code, orig: &[f32]) -> Result<Vec<f32>> {
    let qw = model.importance(item);
    let (rows, cols) = (item.num_rows(), item.quant_dims().1);
    #[cfg(feature = "ldlq")]
    if let Some(h) = model.hessian(item)
        && crate::ldlq::block_width(code, cols).is_some()
    {
        return Ok(crate::ldlq::quantize(orig, rows, cols, h, code, qw.as_deref(), 0.01)?.0);
    }
    let _ = rows;
    code.round_trip_weighted(orig, cols, qw.as_deref())
}

/// KL of a [`Model`]'s output from its original's.
pub struct Scorer<M: Model> {
    pub model: M,
    /// The original's log-probabilities, per batch.
    reference: Vec<Vec<f32>>,
}

impl<M: Model> Scorer<M> {
    /// Runs the original once for the reference.
    pub fn new(mut model: M) -> Result<Self> {
        ensure!(model.batches() > 0, "need at least one calibration batch");
        let v = model.vocab();
        let reference = (0..model.batches())
            .map(|b| {
                let mut l = model.logits(b)?;
                log_softmax_rows(&mut l, v);
                Ok(l)
            })
            .collect::<Result<_>>()?;
        Ok(Self { model, reference })
    }

    /// Mean per-position KL(original ‖ current) over every batch.
    pub fn kl(&mut self) -> Result<f64> {
        let v = self.model.vocab();
        let (mut sum, mut n) = (0.0f64, 0usize);
        for b in 0..self.reference.len() {
            let q = self.model.logits(b)?;
            ensure!(
                q.len() == self.reference[b].len(),
                "batch {b}: {} logits, reference {}",
                q.len(),
                self.reference[b].len()
            );
            sum += kl_rows_sum(&self.reference[b], &q, v);
            n += q.len() / v;
        }
        Ok(sum / n.max(1) as f64)
    }

    /// Each item alone at each code of `menu` it admits (the code's block
    /// divides its rows) and that `measurements` does not hold yet.
    /// `progress` sees each record as it is made; records are appended to
    /// `measurements` as they come, so a caller can save between items.
    pub fn measure_into(
        &mut self,
        measurements: &mut Measurements,
        items: &[Item],
        menu: &[Code],
        mut progress: impl FnMut(&Record, &Measurements),
    ) -> Result<()> {
        for item in items {
            let codes: Vec<(Code, u64)> = menu
                .iter()
                .filter(|&&c| measurements.get(&item.name, c).is_none())
                .filter_map(|&c| item.bits(c).map(|b| (c, b)))
                .collect();
            if codes.is_empty() {
                continue;
            }
            let orig = self.model.original(item)?;
            for (code, bits) in codes {
                let q = coded(&self.model, item, code, &orig)?;
                self.model.install(item, &q)?;
                let kl = self.kl()?;
                let r = Record {
                    item: item.name.clone(),
                    code,
                    bits,
                    weights: item.weights(),
                    kl,
                    predicted: false,
                };
                measurements.records.push(r.clone());
                progress(&r, measurements);
            }
            self.model.restore(item, &orig)?;
        }
        Ok(())
    }

    /// [`Self::measure_into`] into fresh measurements.
    pub fn measure(
        &mut self,
        items: &[Item],
        menu: &[Code],
        mut progress: impl FnMut(&Record),
    ) -> Result<Measurements> {
        let mut m = Measurements::default();
        self.measure_into(&mut m, items, menu, |r, _| progress(r))?;
        Ok(m)
    }

    /// The KL of `plan` with every item at its code together (to check that
    /// damage adds up). The original weights are back afterwards.
    pub fn kl_of(&mut self, plan: &Plan) -> Result<f64> {
        for c in &plan.choices {
            let orig = self.model.original(&c.item)?;
            let q = coded(&self.model, &c.item, c.code, &orig)?;
            self.model.install(&c.item, &q)?;
        }
        let kl = self.kl();
        for c in &plan.choices {
            let orig = self.model.original(&c.item)?;
            self.model.restore(&c.item, &orig)?;
        }
        kl
    }
}

/// An RLX graph with f32 params, run on calibration batches.
///
/// The graph is compiled once; each measurement uploads the changed params.
pub struct GraphModel {
    exec: CompiledGraph,
    params: HashMap<String, Vec<f32>>,
    hessians: HashMap<String, Vec<f64>>,
    batches: Vec<Batch>,
    output: usize,
    vocab: usize,
}

impl GraphModel {
    /// `output` is the index of the graph output holding logits over its last
    /// axis; every param of `graph` must be in `params`.
    pub fn new(
        session: &Session,
        graph: Graph,
        params: HashMap<String, Vec<f32>>,
        batches: Vec<Batch>,
        output: usize,
    ) -> Result<Self> {
        let Some(&out) = graph.outputs.get(output) else {
            bail!(
                "graph has {} outputs, no output {output}",
                graph.outputs.len()
            );
        };
        let vocab = match graph.shape(out).dims().last() {
            Some(Dim::Static(v)) if *v > 0 => *v,
            d => bail!("output {output}: last axis must be a static vocabulary, got {d:?}"),
        };
        let mut exec = session.compile(graph);
        for (name, data) in &params {
            exec.set_param(name, data);
        }
        Ok(Self {
            exec,
            params,
            hessians: HashMap::new(),
            batches,
            output,
            vocab,
        })
    }

    /// Hessians per param (as [`crate::ldlq::HessianTap`] collects them) for
    /// LDLQ placement of the items stored as `x @ W` (feature `ldlq`).
    pub fn with_hessians(mut self, hessians: HashMap<String, Vec<f64>>) -> Self {
        self.hessians = hessians;
        self
    }
}

impl Model for GraphModel {
    fn batches(&self) -> usize {
        self.batches.len()
    }

    fn vocab(&self) -> usize {
        self.vocab
    }

    fn logits(&mut self, b: usize) -> Result<Vec<f32>> {
        let inputs: Vec<(&str, &[f32])> = self.batches[b]
            .iter()
            .map(|(n, v)| (n.as_str(), v.as_slice()))
            .collect();
        Ok(self.exec.run(&inputs).swap_remove(self.output))
    }

    fn original(&self, item: &Item) -> Result<Vec<f32>> {
        let w = self
            .params
            .get(&item.param)
            .with_context(|| format!("item {}: no param {}", item.name, item.param))?;
        Ok(item.gather(w))
    }

    fn hessian(&self, item: &Item) -> Option<&[f64]> {
        let cols = item.quant_dims().1;
        let h = self.hessians.get(&item.param)?;
        (item.layout == crate::item::Layout::Transposed
            && item.is_whole()
            && h.len() == cols * cols)
            .then_some(h.as_slice())
    }

    fn install(&mut self, item: &Item, values: &[f32]) -> Result<()> {
        let mut out = HashMap::new();
        for p in item.params() {
            let w = self
                .params
                .get(p)
                .with_context(|| format!("no param {p}"))?;
            out.insert(p.to_string(), w.clone());
        }
        item.scatter(values, out.get_mut(&item.param).expect("inserted above"));
        item.scatter_tied(values, &mut out)?;
        for (name, data) in &out {
            self.exec.set_param(name, data);
        }
        Ok(())
    }
}

/// [`Scorer`] over a [`GraphModel`], with param-level overrides.
pub struct Measurer(pub Scorer<GraphModel>);

impl Measurer {
    /// See [`GraphModel::new`].
    pub fn new(
        session: &Session,
        graph: Graph,
        params: HashMap<String, Vec<f32>>,
        batches: Vec<Batch>,
        output: usize,
    ) -> Result<Self> {
        ensure!(!batches.is_empty(), "need at least one calibration batch");
        Ok(Self(Scorer::new(GraphModel::new(
            session, graph, params, batches, output,
        )?)?))
    }

    /// The original params.
    pub fn params(&self) -> &HashMap<String, Vec<f32>> {
        &self.0.model.params
    }

    /// See [`GraphModel::with_hessians`].
    pub fn with_hessians(mut self, hessians: HashMap<String, Vec<f64>>) -> Self {
        self.0.model.hessians = hessians;
        self
    }

    /// KL with `overrides` in place of the original params, which are
    /// restored afterwards.
    pub fn kl_with(&mut self, overrides: &HashMap<String, Vec<f32>>) -> Result<f64> {
        let m = &mut self.0.model;
        for (name, data) in overrides {
            ensure!(m.params.contains_key(name), "unknown param {name}");
            m.exec.set_param(name, data);
        }
        let kl = self.0.kl();
        let m = &mut self.0.model;
        for name in overrides.keys() {
            m.exec.set_param(name, &m.params[name]);
        }
        kl
    }

    /// The held-out KL of `plan` as it would be built: every item at its code
    /// (LDLQ-placed where the model has Hessians) and the cache sites at the
    /// plan's widths. The original params are back afterwards.
    pub fn kl_of_plan(&mut self, plan: &Plan) -> Result<f64> {
        let cache = plan.cache_params()?;
        for (name, data) in &cache {
            ensure!(
                self.0.model.params.contains_key(name),
                "unknown cache param {name}"
            );
            self.0.model.exec.set_param(name, data);
        }
        let kl = self.0.kl_of(plan);
        let m = &mut self.0.model;
        for name in cache.keys() {
            m.exec.set_param(name, &m.params[name]);
        }
        kl
    }

    /// See [`Scorer::measure`].
    pub fn measure(
        &mut self,
        items: &[Item],
        menu: &[Code],
        progress: impl FnMut(&Record),
    ) -> Result<Measurements> {
        self.0.measure(items, menu, progress)
    }
}

/// In-place log-softmax over consecutive rows of `vocab` values.
pub fn log_softmax_rows(x: &mut [f32], vocab: usize) {
    par_rows(x.chunks_exact_mut(vocab).collect(), |row| {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m as f64
            + row
                .iter()
                .map(|&v| ((v - m) as f64).exp())
                .sum::<f64>()
                .ln();
        for v in row.iter_mut() {
            *v = (*v as f64 - lse) as f32;
        }
    });
}

/// `Σ_rows KL(p ‖ softmax(q))`: `lp` holds the reference's log-probabilities
/// and `q` raw logits, both rows of `vocab`. The log-softmax of `q` is fused
/// in (nothing is written back); rows run in parallel and their values are
/// summed in row order, so the result does not depend on the thread count.
pub fn kl_rows_sum(lp: &[f32], q: &[f32], vocab: usize) -> f64 {
    assert_eq!(
        lp.len(),
        q.len(),
        "kl: reference and logits differ in length"
    );
    let mut per = vec![0f64; lp.len() / vocab.max(1)];
    let rows: Vec<(&mut f64, (&[f32], &[f32]))> = per
        .iter_mut()
        .zip(lp.chunks_exact(vocab).zip(q.chunks_exact(vocab)))
        .collect();
    par_rows(rows, |(out, (lp, q))| {
        let m = q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m as f64 + q.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>().ln();
        // log q is rounded to f32 as `log_softmax_rows` rounds the reference,
        // so a model equal to the original scores exactly 0. The weight
        // p = exp(lp) takes an f32 exp: its rounding multiplies
        // log p − log q, near zero wherever p is not.
        *out = lp
            .iter()
            .zip(q)
            .map(|(&a, &b)| {
                let lq = (b as f64 - lse) as f32;
                a.exp() as f64 * (a as f64 - lq as f64)
            })
            .sum();
    });
    per.iter().sum()
}

/// `f` over every row, the rows split evenly across the cores.
fn par_rows<T: Send>(rows: Vec<T>, f: impl Fn(T) + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    if rows.len() < 2 || threads < 2 {
        rows.into_iter().for_each(f);
        return;
    }
    let per = rows.len().div_ceil(threads);
    let mut it = rows.into_iter();
    std::thread::scope(|s| {
        loop {
            let chunk: Vec<T> = it.by_ref().take(per).collect();
            if chunk.is_empty() {
                break;
            }
            let f = &f;
            s.spawn(move || chunk.into_iter().for_each(f));
        }
    });
}

#[cfg(test)]
mod kl_tests {
    use super::*;

    fn logits(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect()
    }

    /// The fused, parallel KL is the two-pass one (log-softmax written back,
    /// then `Σ exp(lp)(lp − lq)` in f64), and exactly 0 for the original.
    #[test]
    fn fused_kl_matches_two_pass() {
        let (v, rows) = (3001, 37);
        let raw = logits(v * rows, 1, 16.0);
        let mut lp = raw.clone();
        log_softmax_rows(&mut lp, v);
        assert_eq!(kl_rows_sum(&lp, &raw, v), 0.0);

        let noise = logits(v * rows, 2, 0.2);
        let q: Vec<f32> = raw.iter().zip(&noise).map(|(a, b)| a + b).collect();
        let mut lq = q.clone();
        log_softmax_rows(&mut lq, v);
        let two_pass: f64 = lp
            .iter()
            .zip(&lq)
            .map(|(&a, &b)| (a as f64).exp() * (a as f64 - b as f64))
            .sum();
        let fused = kl_rows_sum(&lp, &q, v);
        assert!(
            (fused - two_pass).abs() <= 1e-6 * two_pass,
            "fused {fused} vs two-pass {two_pass}"
        );
    }
}
