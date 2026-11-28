// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A plan: one code per item, and what it costs.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::cache::{CacheRecord, CacheSite};
use crate::code::Code;
use crate::item::Item;
use crate::knapsack;
use crate::measure::Measurements;
use crate::target::Target;

/// What the plan may spend, in the target's units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Budget {
    /// Bits per weight over all items (a disk budget).
    BitsPerWeight(f64),
    /// An absolute cost: a reference file's size in bits, say.
    Cost(f64),
    /// What storing every item at this code costs.
    Match(Code),
}

/// One item's code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub item: Item,
    pub code: Code,
    pub bits: u64,
    pub cost: f64,
    /// The measured KL of this item alone at this code.
    pub kl: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub target: Target,
    pub budget: f64,
    pub cost: f64,
    /// Sum of the chosen options' KL: the plan's KL if damage adds up.
    pub predicted_kl: f64,
    pub choices: Vec<Choice>,
    /// The KV cache's widths, when the plan prices the cache
    /// ([`Plan::allocate_with_cache`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache: Vec<CacheChoice>,
}

/// One cache site's width.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheChoice {
    pub site: CacheSite,
    pub bits: u8,
    pub bits_per_token: u64,
    pub cost: f64,
    /// The measured KL of this site alone at this width.
    pub kl: f64,
}

/// A param stored at one code, in its quantization layout (`shape` is
/// `[rows, cols]` with blocks along `cols`).
pub struct PackedTensor {
    pub name: String,
    pub shape: [usize; 2],
    pub code: Code,
    pub bytes: Vec<u8>,
}

fn options<'a>(item: &Item, m: &'a Measurements) -> Result<Vec<&'a crate::measure::Record>> {
    let opts = m.options(&item.name);
    if opts.is_empty() {
        bail!("item {} has no measurements", item.name);
    }
    Ok(opts)
}

fn build(
    items: &[Item],
    m: &Measurements,
    target: &Target,
    pick: &[usize],
    budget: f64,
) -> Result<Plan> {
    let mut choices = Vec::with_capacity(items.len());
    for (item, &k) in items.iter().zip(pick) {
        let r = options(item, m)?[k];
        choices.push(Choice {
            item: item.clone(),
            code: r.code,
            bits: r.bits,
            cost: target.price(r.code, r.bits, r.weights),
            kl: r.kl,
        });
    }
    Ok(Plan {
        target: target.clone(),
        budget,
        cost: choices.iter().map(|c| c.cost).sum(),
        predicted_kl: choices.iter().map(|c| c.kl.max(0.0)).sum(),
        choices,
        cache: Vec::new(),
    })
}

/// Cache records grouped by site, in first-seen order.
fn cache_groups(cache: &[CacheRecord]) -> Vec<Vec<&CacheRecord>> {
    let mut out: Vec<Vec<&CacheRecord>> = Vec::new();
    for r in cache {
        match out.iter_mut().find(|g| g[0].site.name == r.site.name) {
            Some(g) => g.push(r),
            None => out.push(vec![r]),
        }
    }
    out
}

fn cache_choice(target: &Target, r: &CacheRecord) -> CacheChoice {
    let bpt = r.site.bits_per_token(r.bits);
    CacheChoice {
        site: r.site.clone(),
        bits: r.bits,
        bits_per_token: bpt,
        cost: target.price_cache(bpt),
        kl: r.kl,
    }
}

impl Plan {
    /// The least-summed-KL plan within `budget` under `target`.
    pub fn allocate(
        items: &[Item],
        m: &Measurements,
        target: &Target,
        budget: Budget,
    ) -> Result<Plan> {
        Self::allocate_with_cells(items, m, target, budget, knapsack::DEFAULT_CELLS)
    }

    /// [`Self::allocate`] with an explicit knapsack resolution.
    pub fn allocate_with_cells(
        items: &[Item],
        m: &Measurements,
        target: &Target,
        budget: Budget,
        cells: usize,
    ) -> Result<Plan> {
        let budget = match budget {
            Budget::Cost(c) => c,
            Budget::BitsPerWeight(b) => b * items.iter().map(|i| i.weights() as f64).sum::<f64>(),
            Budget::Match(code) => Self::uniform(items, m, target, code)?.cost,
        };
        let groups = items
            .iter()
            .map(|item| {
                Ok(options(item, m)?
                    .iter()
                    .map(|r| (target.price(r.code, r.bits, r.weights), r.kl.max(0.0)))
                    .collect())
            })
            .collect::<Result<Vec<Vec<_>>>>()?;
        let pick = knapsack::solve(&groups, budget, cells)?;
        build(items, m, target, &pick, budget)
    }

    /// The least-summed-KL plan over the weights *and* the KV cache's widths
    /// (`cache`: [`crate::cache::measure`] records), within `budget` under
    /// `target` — which prices the cache through its `context`.
    pub fn allocate_with_cache(
        items: &[Item],
        m: &Measurements,
        cache: &[CacheRecord],
        target: &Target,
        budget: f64,
    ) -> Result<Plan> {
        let mut groups = items
            .iter()
            .map(|item| {
                Ok(options(item, m)?
                    .iter()
                    .map(|r| (target.price(r.code, r.bits, r.weights), r.kl.max(0.0)))
                    .collect())
            })
            .collect::<Result<Vec<Vec<_>>>>()?;
        let sites = cache_groups(cache);
        for g in &sites {
            groups.push(
                g.iter()
                    .map(|r| {
                        (
                            target.price_cache(r.site.bits_per_token(r.bits)),
                            r.kl.max(0.0),
                        )
                    })
                    .collect(),
            );
        }
        let pick = knapsack::solve(&groups, budget, knapsack::DEFAULT_CELLS)?;
        let mut plan = build(items, m, target, &pick[..items.len()], budget)?;
        plan.cache = sites
            .iter()
            .zip(&pick[items.len()..])
            .map(|(g, &k)| cache_choice(target, g[k]))
            .collect();
        plan.cost += plan.cache.iter().map(|c| c.cost).sum::<f64>();
        plan.predicted_kl += plan.cache.iter().map(|c| c.kl.max(0.0)).sum::<f64>();
        Ok(plan)
    }

    /// [`Self::uniform`] with every cache site at `cache_bits`.
    pub fn uniform_with_cache(
        items: &[Item],
        m: &Measurements,
        cache: &[CacheRecord],
        target: &Target,
        code: Code,
        cache_bits: u8,
    ) -> Result<Plan> {
        let mut plan = Self::uniform(items, m, target, code)?;
        for g in cache_groups(cache) {
            let r = g.iter().find(|r| r.bits == cache_bits).with_context(|| {
                format!(
                    "site {} was not measured at {cache_bits} bits",
                    g[0].site.name
                )
            })?;
            plan.cache.push(cache_choice(target, r));
        }
        plan.cost += plan.cache.iter().map(|c| c.cost).sum::<f64>();
        plan.predicted_kl += plan.cache.iter().map(|c| c.kl.max(0.0)).sum::<f64>();
        plan.budget = plan.cost;
        Ok(plan)
    }

    /// This plan with every cache site at `bits` (a stock mix's f16 cache,
    /// say), priced under its target.
    pub fn with_cache_bits(mut self, cache: &[CacheRecord], bits: u8) -> Result<Plan> {
        for g in cache_groups(cache) {
            let r = g.iter().find(|r| r.bits == bits).with_context(|| {
                format!("site {} was not measured at {bits} bits", g[0].site.name)
            })?;
            let c = cache_choice(&self.target, r);
            self.cost += c.cost;
            self.budget += c.cost;
            self.predicted_kl += c.kl.max(0.0);
            self.cache.push(c);
        }
        Ok(self)
    }

    /// Cache bits per token of the plan's widths.
    pub fn cache_bits_per_token(&self) -> u64 {
        self.cache.iter().map(|c| c.bits_per_token).sum()
    }

    /// The params that set the cache sites to the plan's widths (on the
    /// [`crate::cache::instrument`]ed graph).
    pub fn cache_params(&self) -> Result<HashMap<String, Vec<f32>>> {
        let mut out = HashMap::new();
        for c in &self.cache {
            out.extend(crate::cache::params(&c.site, c.bits)?);
        }
        Ok(out)
    }

    /// Every item at `code`: the reference a uniform format gives.
    pub fn uniform(items: &[Item], m: &Measurements, target: &Target, code: Code) -> Result<Plan> {
        Self::assign(items, m, target, |_| code)
    }

    /// A fixed rule's plan: `code_of` picks each item's code (a stock mix
    /// such as llama.cpp's Q4_K_M, say). Its budget is its own cost.
    pub fn assign(
        items: &[Item],
        m: &Measurements,
        target: &Target,
        code_of: impl Fn(&Item) -> Code,
    ) -> Result<Plan> {
        let pick = items
            .iter()
            .map(|item| {
                let code = code_of(item);
                options(item, m)?
                    .iter()
                    .position(|r| r.code == code)
                    .with_context(|| format!("item {} was not measured at {code}", item.name))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut plan = build(items, m, target, &pick, 0.0)?;
        plan.budget = plan.cost;
        Ok(plan)
    }

    pub fn weights(&self) -> u64 {
        self.choices.iter().map(|c| c.item.weights()).sum()
    }

    pub fn bits(&self) -> u64 {
        self.choices.iter().map(|c| c.bits).sum()
    }

    pub fn bits_per_weight(&self) -> f64 {
        self.bits() as f64 / self.weights().max(1) as f64
    }

    /// Weights per code, for a summary.
    pub fn code_histogram(&self) -> Vec<(Code, u64)> {
        let mut h: Vec<(Code, u64)> = Vec::new();
        for c in &self.choices {
            match h.iter_mut().find(|(k, _)| *k == c.code) {
                Some((_, n)) => *n += c.item.weights(),
                None => h.push((c.code, c.item.weights())),
            }
        }
        h.sort_by_key(|(c, _)| c.ggml().to_u32());
        h
    }

    /// The quantized params (decoded back to f32) for every param the plan
    /// touches, from the original `params`.
    pub fn apply(&self, params: &HashMap<String, Vec<f32>>) -> Result<HashMap<String, Vec<f32>>> {
        let mut out: HashMap<String, Vec<f32>> = HashMap::new();
        for c in &self.choices {
            c.item.apply_into(c.code, params, &mut out)?;
        }
        Ok(out)
    }

    /// The packed bytes of every item, tied params stored once under the
    /// item's own. A GGUF tensor has one type, so each item must cover its
    /// whole param.
    pub fn pack(&self, params: &HashMap<String, Vec<f32>>) -> Result<Vec<PackedTensor>> {
        self.choices
            .iter()
            .map(|c| {
                ensure!(
                    c.item.is_whole(),
                    "item {} is a row bucket; a GGUF tensor stores one type",
                    c.item.name
                );
                let w = params
                    .get(&c.item.param)
                    .with_context(|| format!("no param {}", c.item.param))?;
                let (rows, cols) = c.item.quant_dims();
                Ok(PackedTensor {
                    name: c.item.param.clone(),
                    shape: [rows, cols],
                    code: c.code,
                    bytes: c.code.encode(&c.item.gather(w))?,
                })
            })
            .collect()
    }

    /// Write the packed items as a GGUF file, shapes as `rlx-gguf-convert`
    /// passes them (outer dimension first).
    pub fn write_gguf(
        &self,
        params: &HashMap<String, Vec<f32>>,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        let mut w = rlx_gguf::GgufWriter::new();
        for t in self.pack(params)? {
            w.add_tensor_bytes(t.name, t.shape.to_vec(), t.code.ggml(), t.bytes)?;
        }
        w.write_to_path(path)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("plan serializes")
    }

    pub fn from_json(s: &str) -> Result<Self> {
        serde_json::from_str(s).context("parse plan")
    }
}
