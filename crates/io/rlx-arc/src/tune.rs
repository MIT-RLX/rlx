// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! More than supervised pairs: where the training data comes from, and
//! three more ways to train on it, every one over the same trainer (a LoRA
//! on a package's `train` function, the adapter at each best held-out score
//! kept, see [`crate::sft`]).
//!
//! **Data.** [`with_new_numbers`] makes a pair's twins: each number of the
//! query that is a parameter replaced, in the query and the parameters
//! alike, kept only when the schema, the entry's checks and its program
//! accept them. [`rewordings`] asks a model to say a query in other words,
//! every number kept, the parameters the same. [`rejection_sample`] (STaR /
//! RFT) has the extractor answer a query several times, sampled, and keeps
//! an answer when it checks, runs and most samples agree on it: labels from
//! the model's own answers, no gold needed; the disagreeing and failing
//! samples are its preference pairs' losers.
//!
//! **Training.** [`distill`]: the student matches a teacher package's
//! distribution at each completion row (its top tokens, renormalized),
//! blended with the cross-entropy on the pair (`alpha`). [`dpo`]: direct
//! preference optimization on (chosen, rejected) completions, the
//! reference the untrained model (a LoRA starts at zero). [`grpo`]: group
//! relative policy optimization with verifiable rewards — each round the
//! current policy samples a group per query, each sample's reward is what
//! the cache can check (it parses and checks, its program runs, it matches
//! the gold or the group's consensus), its advantage the reward less the
//! group's mean over their spread.
//!
//! DPO and GRPO step each completion on its own (the trainer's batch is one
//! sequence): a weighted cross-entropy step, the weight its share of the
//! objective's gradient (`±β·σ(−z)` per token for DPO, the advantage for
//! GRPO). Adam normalizes each step, so this is the objective's gradient
//! split across steps, not one step on their sum.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rlx_runtime::model::trainer::open_function;
use rlx_runtime::model::{Model, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::sft::{
    Epoch, Rng, Row, SftConfig, SftExample, SftReport, Tuner, batch, mean_loss, row_of, seq_for,
    split,
};
use crate::{Entry, Extracted, Solver};

// ---- data ------------------------------------------------------------------

/// The numbers written in `text`, with where each is: `(start, end, value)`.
fn numbers_in(text: &str) -> Vec<(usize, usize, f64)> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let starts = b[i].is_ascii_digit()
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'.'));
        if !starts {
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len()
            && (b[i].is_ascii_digit()
                || b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit())
        {
            i += 1;
        }
        // A number glued to letters (`x2`, `4-person` is fine) is not one.
        if i < b.len() && b[i].is_ascii_alphabetic() {
            continue;
        }
        if let Ok(v) = text[s..i].parse::<f64>() {
            out.push((s, i, v));
        }
    }
    out
}

/// A new number like `v` (its digits after the point, its size within a
/// factor of 3), from `rng`.
fn like(v: f64, written: &str, rng: &mut Rng) -> f64 {
    let decimals = written.split_once('.').map_or(0, |(_, d)| d.len());
    let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
    let scale = 3f64.powf(u * 2.0 - 1.0);
    let x = (v.abs().max(if decimals > 0 { 0.1 } else { 2.0 })) * scale;
    let p = 10f64.powi(decimals as i32);
    let x = (x * p).round() / p;
    if decimals == 0 { x.max(1.0) } else { x }
}

fn write_number(v: f64, decimals: usize) -> String {
    format!("{v:.decimals$}")
}

/// `params` with every number equal to `from` (in lists too) set to `to`.
fn substitute(params: &Value, from: f64, to: &Value) -> (Value, bool) {
    match params {
        Value::Number(n) if n.as_f64().is_some_and(|x| (x - from).abs() < 1e-9) => {
            (to.clone(), true)
        }
        Value::Array(a) => {
            let mut hit = false;
            let v = a
                .iter()
                .map(|x| {
                    let (y, h) = substitute(x, from, to);
                    hit |= h;
                    y
                })
                .collect();
            (Value::Array(v), hit)
        }
        Value::Object(o) => {
            let mut hit = false;
            let v = o
                .iter()
                .map(|(k, x)| {
                    let (y, h) = substitute(x, from, to);
                    hit |= h;
                    (k.clone(), y)
                })
                .collect();
            (Value::Object(v), hit)
        }
        other => (other.clone(), false),
    }
}

/// Whether `params` are an answer the cache accepts for `query`: the
/// schema, the entry's checks, and its program.
pub fn accepted(entry: &Entry, query: &str, params: &Value, solver: &mut dyn Solver) -> bool {
    let Ok(schema) = entry.schema() else {
        return false;
    };
    schema.check(params).is_ok()
        && matches!(entry.failed_check(params, query), Ok(None))
        && solver.solve(entry, params).is_ok()
}

/// Up to `n` twins of a pair: the query's numbers that are parameters
/// replaced by new ones of their kind, in both, each twin accepted.
pub fn with_new_numbers(
    entry: &Entry,
    query: &str,
    params: &Value,
    n: usize,
    seed: u64,
    solver: &mut dyn Solver,
) -> Vec<SftExample> {
    let mut rng = Rng::new(seed);
    let nums = numbers_in(query);
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    seen.insert(query.to_string());
    for _ in 0..n * 8 {
        if out.len() >= n {
            break;
        }
        let (mut q, mut p) = (String::new(), params.clone());
        let mut last = 0;
        let mut changed = false;
        for &(s, e, v) in &nums {
            let written = &query[s..e];
            let decimals = written.split_once('.').map_or(0, |(_, d)| d.len());
            let new = like(v, written, &mut rng);
            let as_json = if decimals == 0 {
                json!(new as i64)
            } else {
                json!(new)
            };
            let (np, hit) = substitute(&p, v, &as_json);
            q += &query[last..s];
            if hit {
                q += &write_number(new, decimals);
                p = np;
                changed = true;
            } else {
                q += written;
            }
            last = e;
        }
        q += &query[last..];
        if changed && seen.insert(q.clone()) && accepted(entry, &q, &p, solver) {
            out.push(SftExample::new(entry, &q, &p));
        }
    }
    out
}

/// Up to `n` rewordings of a pair's query by `model` (sampled, seeded),
/// each keeping every number of the query; the parameters the same, each
/// accepted.
pub fn rewordings(
    model: &mut dyn Model,
    entry: &Entry,
    query: &str,
    params: &Value,
    n: usize,
    seed: u64,
    solver: &mut dyn Solver,
) -> Result<Vec<SftExample>> {
    let prompt = format!(
        "Rewrite the question in different words. Keep every number exactly as written.\n\
         Question: Convert 5 km to miles.\nRewrite: How many miles is 5 km?\n\
         Question: {}\nRewrite:",
        query.replace(['\n', '\r'], " ")
    );
    let want: Vec<String> = numbers_in(query)
        .iter()
        .map(|&(s, e, _)| query[s..e].to_string())
        .collect();
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    seen.insert(query.trim().to_lowercase());
    for k in 0..n * 3 {
        if out.len() >= n {
            break;
        }
        let text = model.generate_text(
            &prompt,
            &json!({"temperature": 0.9, "seed": seed.wrapping_add(k as u64), "max_tokens": 48}),
        )?;
        let line = text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("")
            .to_string();
        let got: Vec<String> = numbers_in(&line)
            .iter()
            .map(|&(s, e, _)| line[s..e].to_string())
            .collect();
        let keeps = {
            let (mut a, mut b) = (want.clone(), got.clone());
            a.sort();
            b.sort();
            a == b
        };
        if line.len() > 3
            && keeps
            && seen.insert(line.to_lowercase())
            && accepted(entry, &line, params, solver)
        {
            out.push(SftExample::new(entry, &line, params));
        }
    }
    Ok(out)
}

/// What sampling an extractor on one query gave.
#[derive(Debug, Clone, Default)]
pub struct Sampled {
    /// The answer most samples agree on, when enough do.
    pub chosen: Option<Value>,
    /// How many samples gave it.
    pub agree: usize,
    /// Every sample's completion, and whether it was accepted.
    pub samples: Vec<(String, Option<Value>)>,
}

/// `k` sampled extractions of `query` (seeded, `temperature`), each one's
/// completion and its parameters when they are accepted.
pub fn sample(
    model: &mut dyn Model,
    entry: &Entry,
    query: &str,
    k: usize,
    temperature: f32,
    seed: u64,
    options: &Value,
    solver: &mut dyn Solver,
) -> Result<Vec<(String, Option<Value>)>> {
    let mut out = Vec::new();
    for i in 0..k {
        let mut o = options.clone();
        if !o.is_object() {
            o = json!({});
        }
        o["temperature"] = json!(temperature);
        o["seed"] = json!(seed.wrapping_mul(1000).wrapping_add(i as u64));
        o["candidates"] = json!(1);
        match crate::extract(model, entry, query, &o)? {
            Extracted::Params(p) => {
                let ok = solver.solve(entry, &p).is_ok();
                out.push((entry.render_params(&p), ok.then_some(p)));
            }
            Extracted::Miss { text, .. } => out.push((text, None)),
        }
    }
    Ok(out)
}

/// Rejection sampling (STaR / RFT): `k` samples; the accepted answer at
/// least `min_agree` of them give (and more than any other) is chosen.
pub fn rejection_sample(
    model: &mut dyn Model,
    entry: &Entry,
    query: &str,
    k: usize,
    min_agree: usize,
    seed: u64,
    options: &Value,
    solver: &mut dyn Solver,
) -> Result<Sampled> {
    let samples = sample(model, entry, query, k, 0.8, seed, options, solver)?;
    let mut votes: HashMap<String, (usize, Value)> = HashMap::new();
    for (_, p) in &samples {
        if let Some(p) = p {
            votes.entry(p.to_string()).or_insert((0, p.clone())).0 += 1;
        }
    }
    let mut ranked: Vec<(usize, Value)> = votes.into_values().collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.0));
    let top = ranked.first().cloned();
    let clear = match (ranked.first(), ranked.get(1)) {
        (Some(a), Some(b)) => a.0 > b.0,
        (Some(_), None) => true,
        _ => false,
    };
    Ok(match top {
        Some((n, p)) if n >= min_agree.max(1) && clear => Sampled {
            chosen: Some(p),
            agree: n,
            samples,
        },
        _ => Sampled {
            chosen: None,
            agree: top.map_or(0, |t| t.0),
            samples,
        },
    })
}

/// A preference: for `query`, `chosen` over `rejected`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreferencePair {
    pub entry: String,
    pub query: String,
    pub chosen: String,
    pub rejected: String,
}

impl Sampled {
    /// Its preference pairs: the chosen answer over each distinct sample
    /// that is not it.
    pub fn pairs(&self, entry: &Entry, query: &str) -> Vec<PreferencePair> {
        let Some(c) = &self.chosen else {
            return Vec::new();
        };
        let chosen = entry.render_params(c);
        let mut seen = std::collections::HashSet::new();
        self.samples
            .iter()
            .filter(|(text, p)| p.as_ref() != Some(c) && !text.trim().is_empty() && *text != chosen)
            .filter(|(text, _)| seen.insert(text.clone()))
            .map(|(text, _)| PreferencePair {
                entry: entry.id.clone(),
                query: query.to_string(),
                chosen: chosen.clone(),
                rejected: text.clone(),
            })
            .collect()
    }
}

// ---- training --------------------------------------------------------------

fn rows_of(
    entries: &[Entry],
    data: &[SftExample],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
) -> Result<(Vec<Row>, usize)> {
    let mut rows = Vec::new();
    let mut discarded = 0;
    for d in data {
        match row_of(entries, &d.entry, &d.query, &d.completion, tokenize, config)? {
            Some(r) => rows.push(r),
            None => discarded += 1,
        }
    }
    Ok((rows, discarded))
}

#[derive(Debug, Clone)]
pub struct DistillConfig {
    /// The soft loss's share; `1 − alpha` is the pair's cross-entropy.
    pub alpha: f32,
    /// The teacher's softmax temperature.
    pub temperature: f32,
    /// The teacher's top tokens kept at each row, renormalized.
    pub top_k: usize,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            temperature: 1.0,
            top_k: 64,
        }
    }
}

/// A teacher's sparse distribution at each completion row of a pair.
type Targets = Vec<(usize, Vec<(u32, f32)>)>;

/// `teacher`'s distribution at `r`'s completion rows.
fn teach(
    teacher: &mut rlx_runtime::model::trainer::FunctionRunner,
    r: &Row,
    seq: usize,
    vocab: usize,
    c: &DistillConfig,
) -> Result<Targets> {
    let b = batch(r, seq, 0);
    let logits = teacher.run(&b[..1])?.remove(0);
    ensure!(
        logits.len() == seq * vocab,
        "the teacher's logits are not [{seq}, {vocab}]"
    );
    let mut out = Vec::new();
    for i in r.prompt.saturating_sub(1)..r.ids.len() - 1 {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let mut idx: Vec<u32> = (0..vocab as u32).collect();
        let k = c.top_k.clamp(1, vocab);
        idx.select_nth_unstable_by(k - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        idx.truncate(k);
        let m = idx
            .iter()
            .map(|&t| row[t as usize])
            .fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = idx
            .iter()
            .map(|&t| ((row[t as usize] - m) / c.temperature).exp())
            .collect();
        let z: f32 = e.iter().sum();
        out.push((
            i,
            idx.into_iter().zip(e.into_iter().map(|x| x / z)).collect(),
        ));
    }
    Ok(out)
}

fn dense(t: &Targets, seq: usize, vocab: usize) -> Tensor {
    let mut v = vec![0f32; seq * vocab];
    for (i, row) in t {
        for &(tok, p) in row {
            v[i * vocab + tok as usize] = p;
        }
    }
    Tensor::f32("targets", vec![seq, vocab], &v)
}

/// Distil `teacher` (a package with a `train` function and the same
/// tokenizer) into `package` on `data`.
#[allow(clippy::too_many_arguments)]
pub fn distill(
    package: &Path,
    teacher: &Path,
    entries: &[Entry],
    data: &[SftExample],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
    dc: &DistillConfig,
    out: &Path,
    mut progress: impl FnMut(&Epoch),
) -> Result<SftReport> {
    let (rows, discarded) = rows_of(entries, data, tokenize, config)?;
    ensure!(
        rows.len() >= 2,
        "{} usable pairs: distilling needs two at least",
        rows.len()
    );
    let mut rng = Rng::new(config.seed);
    let (train, held) = split(rows.len(), config.holdout, &mut rng);
    let seq = seq_for(rows.iter().map(|r| r.ids.len()).max().unwrap_or(16));
    let device = rlx_runtime::device_parse::parse_device(&config.device)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    // The teacher's distributions, once, then the teacher dropped.
    let targets: Vec<Targets> = {
        let mut t = open_function(
            teacher.to_str().context("a UTF-8 teacher path")?,
            "train",
            &json!({"seq": seq}),
            device,
        )?;
        let first = batch(&rows[0], seq, 0);
        let vocab = t.run(&first[..1])?[0].len() / seq;
        let mut all = Vec::new();
        for r in &rows {
            all.push(teach(&mut t, r, seq, vocab, dc)?);
        }
        all
    };
    let loss = json!({"distill": {"logits": "logits", "targets": "targets", "mask": "mask",
                                  "labels": "labels", "alpha": dc.alpha}});
    let mut t = Tuner::open(package, loss, seq, config, out, "distill")?;
    let vocab = t
        .trainer
        .inputs()
        .iter()
        .find(|(n, _)| n == "targets")
        .and_then(|(_, d)| d.last().copied())
        .context("the trainer has no targets input")?;
    let index: HashMap<*const Row, usize> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r as *const Row, i))
        .collect();
    let extra = |r: &Row| vec![dense(&targets[index[&(r as *const Row)]], seq, vocab)];
    let held_rows: Vec<&Row> = held.iter().map(|&i| &rows[i]).collect();
    let start = mean_loss(&mut t.trainer, &held_rows, seq, &extra)?;
    t.begin(start);
    for epoch in 1..=config.epochs {
        let clock = std::time::Instant::now();
        let mut ord = train.clone();
        rng.shuffle(&mut ord);
        let mut sum = 0.0;
        for &i in &ord {
            let mut b = batch(&rows[i], seq, 0);
            b.extend(extra(&rows[i]));
            sum += t.trainer.step(&b)?;
        }
        let e = Epoch {
            epoch,
            train_loss: sum / ord.len().max(1) as f32,
            held_out_loss: mean_loss(&mut t.trainer, &held_rows, seq, &extra)?,
            seconds: clock.elapsed().as_secs_f64(),
        };
        progress(&e);
        if t.end(e, config.epochs)? {
            break;
        }
    }
    Ok(t.report(train.len(), held.len(), discarded))
}

fn weight(w: f32) -> Tensor {
    Tensor::f32("weight", vec![1], &[w])
}

fn weighted_ce() -> Value {
    json!({"cross_entropy": {"logits": "logits", "labels": "labels", "mask": "mask",
                             "weight": "weight"}})
}

/// `config`, its trainer opened to accumulate gradients.
fn accumulating(config: &SftConfig) -> SftConfig {
    let mut config = config.clone();
    if config.trainer.is_object() {
        config.trainer["accumulate"] = json!(true);
    }
    config
}

/// A completion's log-probability under the trainer now: `−CE · tokens`.
fn logp(t: &mut Tuner, r: &Row) -> Result<f32> {
    let mut b = batch(r, t.seq, 0);
    b.push(weight(1.0));
    Ok(-t.trainer.loss(&b)? * r.completion_len() as f32)
}

/// DPO on `pairs`, `held` (verified pairs) the held-out cross-entropy that
/// keeps the best adapter. `beta` is the preference's temperature.
#[allow(clippy::too_many_arguments)]
pub fn dpo(
    package: &Path,
    entries: &[Entry],
    pairs: &[PreferencePair],
    held: &[SftExample],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
    beta: f32,
    out: &Path,
    mut progress: impl FnMut(&Epoch),
) -> Result<SftReport> {
    let mut rows = Vec::new();
    let mut discarded = 0;
    for p in pairs {
        let w = row_of(entries, &p.entry, &p.query, &p.chosen, tokenize, config)?;
        let l = row_of(entries, &p.entry, &p.query, &p.rejected, tokenize, config)?;
        match (w, l) {
            (Some(w), Some(l)) => rows.push((w, l)),
            _ => discarded += 1,
        }
    }
    ensure!(!rows.is_empty(), "no usable preference pairs");
    let (held_rows, _) = rows_of(entries, held, tokenize, config)?;
    ensure!(
        !held_rows.is_empty(),
        "DPO keeps its best adapter by held-out pairs: give some"
    );
    let longest = rows
        .iter()
        .flat_map(|(w, l)| [w.ids.len(), l.ids.len()])
        .chain(held_rows.iter().map(|r| r.ids.len()))
        .max()
        .unwrap_or(16);
    let seq = seq_for(longest);
    let mut t = Tuner::open(
        package,
        weighted_ce(),
        seq,
        &accumulating(config),
        out,
        "dpo",
    )?;
    // The reference: the model untrained (its LoRA is zero).
    let mut reference = Vec::new();
    for (w, l) in &rows {
        reference.push((logp(&mut t, w)?, logp(&mut t, l)?));
    }
    let held_refs: Vec<&Row> = held_rows.iter().collect();
    let one = |_: &Row| vec![weight(1.0)];
    let start = mean_loss(&mut t.trainer, &held_refs, seq, &one)?;
    t.begin(start);
    let mut rng = Rng::new(config.seed);
    for epoch in 1..=config.epochs {
        let clock = std::time::Instant::now();
        let mut ord: Vec<usize> = (0..rows.len()).collect();
        rng.shuffle(&mut ord);
        let mut sum = 0.0;
        for &i in &ord {
            let (w, l) = &rows[i];
            let (rw, rl) = reference[i];
            let z = beta * ((logp(&mut t, w)? - rw) - (logp(&mut t, l)? - rl));
            // −log σ(z), and its gradient's coefficient β·σ(−z).
            sum += (1.0 + (-z).exp()).ln();
            let c = beta / (1.0 + z.exp());
            // loss = w·CE_mean = −w·logp/n: `c·n` raises the chosen
            // completion's log-probability by c, `−c·n` lowers the other's.
            // Both in one update: Adam takes a step of one size whatever the
            // weight, so apart the two would each move as far.
            let mut b = batch(w, seq, 0);
            b.push(weight(c * w.completion_len() as f32));
            t.trainer.accumulate(&b)?;
            let mut b = batch(l, seq, 0);
            b.push(weight(-c * l.completion_len() as f32));
            t.trainer.step(&b)?;
        }
        let e = Epoch {
            epoch,
            train_loss: sum / ord.len() as f32,
            held_out_loss: mean_loss(&mut t.trainer, &held_refs, seq, &one)?,
            seconds: clock.elapsed().as_secs_f64(),
        };
        progress(&e);
        if t.end(e, config.epochs)? {
            break;
        }
    }
    Ok(t.report(rows.len(), held_rows.len(), discarded))
}

/// A query to learn from: its entry, and the gold answer if there is one.
#[derive(Debug, Clone)]
pub struct Prompted {
    pub entry: String,
    pub query: String,
    pub gold: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct GrpoConfig {
    /// Samples per query per round.
    pub group: usize,
    pub temperature: f32,
    /// Samples per held-out query, for the score.
    pub held_samples: usize,
    /// The extraction options the samples are drawn with.
    pub extract_options: Value,
}

/// Sets the held-out draws' seeds apart from the rounds'.
const HELD_SEED: u64 = 0x5EED_0000_0000_0000;

impl Default for GrpoConfig {
    fn default() -> Self {
        Self {
            group: 4,
            held_samples: 4,
            temperature: 0.8,
            extract_options: json!({"max_tokens": 96}),
        }
    }
}

/// A sample's reward: 0 if it is not accepted; 0.5 if it is; 1 if it is
/// the gold answer (with no gold: the group's most common accepted one).
fn rewards(samples: &[(String, Option<Value>)], gold: Option<&Value>) -> Vec<f32> {
    let mut votes: HashMap<String, usize> = HashMap::new();
    for p in samples.iter().filter_map(|s| s.1.as_ref()) {
        *votes.entry(p.to_string()).or_default() += 1;
    }
    let consensus = votes
        .iter()
        .max_by_key(|(_, n)| **n)
        .filter(|(_, n)| **n >= 2)
        .map(|(k, _)| k.clone());
    samples
        .iter()
        .map(|(_, p)| match p {
            None => 0.0,
            Some(p) => {
                let right = match gold {
                    Some(g) => p == g,
                    None => consensus.as_deref() == Some(&p.to_string()),
                };
                if right { 1.0 } else { 0.5 }
            }
        })
        .collect()
}

/// Each distinct sample's advantage (its reward against the group's mean, in
/// the group's deviations), the copies of one summed: they total zero.
fn advantages(samples: &[(String, Option<Value>)], r: &[f32]) -> Vec<(String, f32)> {
    let mean = r.iter().sum::<f32>() / r.len().max(1) as f32;
    let sd = (r.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / r.len().max(1) as f32).sqrt();
    let mut out: Vec<(String, f32)> = Vec::new();
    if sd < 1e-6 {
        return out; // a group all alike says nothing
    }
    for ((text, _), reward) in samples.iter().zip(r) {
        let adv = (reward - mean) / sd;
        match out.iter_mut().find(|(t, _)| t == text) {
            Some(o) => o.1 += adv,
            None => out.push((text.clone(), adv)),
        }
    }
    out.retain(|(_, a)| a.abs() >= 1e-6);
    out
}

/// GRPO with verifiable rewards on `queries`, `policy(adapter)` the model
/// the samples are drawn from (the base for `None`). Each round (an
/// "epoch") samples with the policy as trained so far; the held-out score
/// is how far short of 1 the mean reward of samples on `held` falls (graded,
/// where the greedy answer's right or wrong is coarse on a few queries).
#[allow(clippy::too_many_arguments)]
pub fn grpo(
    package: &Path,
    entries: &[Entry],
    queries: &[Prompted],
    held: &[Prompted],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    policy: &mut dyn FnMut(Option<&Path>) -> Result<Box<dyn Model>>,
    solver: &mut dyn Solver,
    config: &SftConfig,
    gc: &GrpoConfig,
    out: &Path,
    mut progress: impl FnMut(&Epoch),
) -> Result<SftReport> {
    let entry = |id: &str| {
        entries
            .iter()
            .find(|e| e.id == id)
            .with_context(|| format!("no entry `{id}`"))
    };
    // The length: the longest prompt and a completion as long as samples
    // may be.
    let budget = gc
        .extract_options
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(96) as usize;
    let mut longest = 0;
    for q in queries.iter().chain(held) {
        let e = entry(&q.entry)?;
        longest =
            longest.max(tokenize(&crate::sft::prompt_of(e, &q.query, config.max_examples))?.len());
    }
    let seq = seq_for(longest + budget);
    let mut t = Tuner::open(
        package,
        weighted_ce(),
        seq,
        &accumulating(config),
        out,
        "grpo",
    )?;
    let current = out.with_extension("current.rlxp");
    // The same draws every round (seeds by query): the rounds compare.
    let shortfall = |model: &mut dyn Model, solver: &mut dyn Solver| -> Result<f32> {
        let mut sum = 0.0;
        for (i, q) in held.iter().enumerate() {
            let samples = sample(
                model,
                entry(&q.entry)?,
                &q.query,
                gc.held_samples,
                gc.temperature,
                config.seed ^ HELD_SEED ^ i as u64,
                &gc.extract_options,
                solver,
            )?;
            let r = rewards(&samples, q.gold.as_ref());
            sum += 1.0 - r.iter().sum::<f32>() / r.len().max(1) as f32;
        }
        Ok(sum / held.len().max(1) as f32)
    };
    let mut model = policy(None)?;
    let start = shortfall(model.as_mut(), solver)?;
    t.begin(start);
    let mut trained = 0usize;
    for round in 1..=config.epochs {
        let clock = std::time::Instant::now();
        let mut steps = Vec::new();
        let mut mean_reward = 0.0;
        for (qi, q) in queries.iter().enumerate() {
            let e = entry(&q.entry)?;
            let seed = config.seed ^ ((round as u64) << 32) ^ qi as u64;
            let samples = sample(
                model.as_mut(),
                e,
                &q.query,
                gc.group,
                gc.temperature,
                seed,
                &gc.extract_options,
                solver,
            )?;
            let r = rewards(&samples, q.gold.as_ref());
            let mean = r.iter().sum::<f32>() / r.len() as f32;
            mean_reward += mean;
            let mut group = Vec::new();
            for (text, adv) in advantages(&samples, &r) {
                if let Some(row) = row_of(entries, &q.entry, &q.query, &text, tokenize, config)?
                    && row.ids.len() <= seq
                {
                    group.push((row, adv / gc.group as f32));
                }
            }
            if !group.is_empty() {
                steps.push(group);
            }
        }
        drop(model);
        // Steps after sampling: the samples are the policy's of this round.
        let mut order: Vec<usize> = (0..steps.len()).collect();
        Rng::new(config.seed ^ round as u64).shuffle(&mut order);
        for &i in &order {
            // A group is one update.
            for (k, (row, adv)) in steps[i].iter().enumerate() {
                let mut b = batch(row, seq, 0);
                b.push(weight(*adv));
                if k + 1 < steps[i].len() {
                    t.trainer.accumulate(&b)?;
                } else {
                    t.trainer.step(&b)?;
                }
            }
            trained += steps[i].len();
        }
        t.save_current(&current)?;
        model = policy(Some(&current))?;
        let e = Epoch {
            epoch: round,
            // GRPO's "train loss": the round's mean reward, negated.
            train_loss: -mean_reward / queries.len().max(1) as f32,
            held_out_loss: shortfall(model.as_mut(), solver)?,
            seconds: clock.elapsed().as_secs_f64(),
        };
        progress(&e);
        if t.end(e, config.epochs)? {
            break;
        }
    }
    let _ = std::fs::remove_file(&current);
    Ok(t.report(trained, held.len(), 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::entries;

    fn ok(_: &Entry, _: &Value) -> Result<Value> {
        Ok(Value::Null)
    }

    #[test]
    fn numbers_are_found_where_written() {
        let n: Vec<f64> = numbers_in("convert 12.5 km to mi, 4-person, x2 and 3")
            .iter()
            .map(|x| x.2)
            .collect();
        assert_eq!(n, [12.5, 4.0, 3.0]);
    }

    /// Twins change the query's parameter numbers in both places, and only
    /// those; each is a pair the entry accepts.
    #[test]
    fn twins_have_new_numbers_in_query_and_params() {
        let es = entries();
        let units = &es[0];
        let params = json!({"value": 5, "from": "km", "to": "mi"});
        let twins = with_new_numbers(units, "convert 5 km to mi", &params, 4, 7, &mut ok);
        assert_eq!(twins.len(), 4);
        for t in &twins {
            let v: Value = serde_json::from_str(&t.completion).unwrap();
            let n = v["value"].as_f64().unwrap();
            assert_eq!(t.query, format!("convert {} km to mi", n as i64));
            assert_ne!(n, 5.0);
            assert_eq!(v["from"], "km");
        }
        // A program that refuses everything: no twins.
        let mut no = |_: &Entry, _: &Value| -> Result<Value> { anyhow::bail!("no") };
        assert!(with_new_numbers(units, "convert 5 km to mi", &params, 4, 7, &mut no).is_empty());
    }

    #[test]
    fn rewards_rank_gold_over_accepted_over_failed() {
        let a = json!({"x": 1});
        let b = json!({"x": 2});
        let s = vec![
            ("a".into(), Some(a.clone())),
            ("b".into(), Some(b.clone())),
            ("c".into(), None),
            ("a".into(), Some(a.clone())),
        ];
        assert_eq!(rewards(&s, Some(&b)), [0.5, 1.0, 0.0, 0.5]);
        // No gold: the consensus is right.
        assert_eq!(rewards(&s, None), [1.0, 0.5, 0.0, 1.0]);
    }

    /// Copies count: three right answers and one wrong balance out.
    #[test]
    fn advantages_total_zero() {
        let s: Vec<(String, Option<Value>)> =
            ["a", "a", "a", "b"].map(|t| (t.to_string(), None)).to_vec();
        let a = advantages(&s, &[1.0, 1.0, 1.0, 0.0]);
        assert_eq!(a.len(), 2);
        assert!(a[0].1 > 0.0 && a[1].1 < 0.0);
        assert!((a[0].1 + a[1].1).abs() < 1e-5, "{a:?}");
        assert!(advantages(&s, &[0.5; 4]).is_empty());
    }

    #[test]
    fn a_consensus_gives_pairs_against_the_rest() {
        let es = entries();
        let a = json!({"value": 5, "from": "km", "to": "mi"});
        let s = Sampled {
            chosen: Some(a.clone()),
            agree: 2,
            samples: vec![
                (es[0].render_params(&a), Some(a.clone())),
                ("{\"value\": 5, \"from\": \"mi\"".into(), None),
                (es[0].render_params(&a), Some(a.clone())),
            ],
        };
        let p = s.pairs(&es[0], "convert 5 km to mi");
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].chosen, es[0].render_params(&a));
        assert!(p[0].rejected.contains("mi\""));
    }
}
