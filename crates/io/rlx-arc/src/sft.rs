// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Supervised fine-tuning of the extractor on its own verified answers.
//!
//! Every query the cache answers — parameters that kept to the schema,
//! passed the entry's checks and ran its program — is a training pair: the
//! extraction prompt, and the parameters as the entry writes them. Gather
//! them ([`SftExample::of_hit`], or [`SftExample::new`] from any source,
//! [`save_jsonl`] / [`load_jsonl`] between runs), then [`fine_tune`] a
//! package that has a training function (`rlx-export --train`): a LoRA
//! over its projections, the loss on the completion's tokens only, an epoch
//! at a time; after each, the loss on the held-out pairs, the adapter saved
//! when it is the best yet, training stopped after `patience` epochs with
//! no better. The adapter at `out` is the best epoch's; it opens as the
//! base with the update merged (`open_source(out)`), the extractor
//! [`crate::extract`] takes.
//!
//! The prompt is [`crate::extraction_prompt_with`]'s (the plain prompt,
//! not the `chat` one): what the model is trained on is what it is asked.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_runtime::model::Tensor;
use rlx_runtime::model::trainer::PackageTrainer;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Entry, Example, Routed};

/// One training pair: an entry's query and its parameters as written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SftExample {
    pub entry: String,
    pub query: String,
    /// The completion: the parameters as [`Entry::render_params`] writes
    /// them (the model's own answer, in its examples' form).
    pub completion: String,
}

impl SftExample {
    pub fn new(entry: &Entry, query: &str, params: &Value) -> Self {
        Self {
            entry: entry.id.clone(),
            query: query.to_string(),
            completion: entry.render_params(params),
        }
    }

    /// `query` asks something else than `entry`: the model writes `null`
    /// (extracted with `abstain`).
    pub fn refusal(entry: &Entry, query: &str) -> Self {
        Self {
            entry: entry.id.clone(),
            query: query.to_string(),
            completion: "null".into(),
        }
    }

    /// The pair a route answered, if it did.
    pub fn of_hit(entries: &[Entry], query: &str, routed: &Routed) -> Option<Self> {
        let Routed::Hit { entry, params, .. } = routed else {
            return None;
        };
        let e = entries.iter().find(|e| &e.id == entry)?;
        Some(Self::new(e, query, params))
    }
}

/// A refusal for each of `pairs` by the entry most like its own: the other
/// entry its words find first (an entry of none of them, the next in order).
pub fn hard_negatives(entries: &[Entry], pairs: &[SftExample]) -> Vec<SftExample> {
    let mut words = crate::lexical::LexicalIndex::new();
    for e in entries {
        for key in crate::CacheRouter::keys(e) {
            words.add(&e.id, key);
        }
    }
    pairs
        .iter()
        .filter_map(|p| {
            let (near, _) = words
                .scores(&p.query)
                .into_iter()
                .find(|(id, _)| *id != p.entry)?;
            let e = entries.iter().find(|e| e.id == near)?;
            Some(SftExample::refusal(e, &p.query))
        })
        .collect()
}

/// Refusals as [`hard_negatives`], spread over the entries: each refuses at
/// most `share` of as many queries as it answers among `pairs` (rounded up),
/// so that none learns to refuse more than it answers, and only queries it
/// could be tried on ([`Entry::can_take`]). A query goes to the likest of
/// its nearest few entries with room, or to none.
pub fn balanced_negatives(entries: &[Entry], pairs: &[SftExample], share: f64) -> Vec<SftExample> {
    const NEAREST: usize = 4;
    let mut words = crate::lexical::LexicalIndex::new();
    for e in entries {
        for key in crate::CacheRouter::keys(e) {
            words.add(&e.id, key);
        }
    }
    let mut room: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for e in entries {
        let answers = pairs.iter().filter(|p| p.entry == e.id).count();
        room.insert(&e.id, (answers as f64 * share).ceil() as usize);
    }
    let mut out = Vec::new();
    // Every entry's queries in turn, not the first entry's alone while there
    // is room: in strides.
    let stride = ((1.0 / share.clamp(0.01, 1.0)).floor() as usize).max(1);
    for p in (0..stride).flat_map(|at| pairs.iter().skip(at).step_by(stride)) {
        let takes = |id: &str| entries.iter().find(|e| e.id == id && e.can_take(&p.query));
        let near = words.scores(&p.query);
        let e = near
            .iter()
            .filter(|(id, _)| *id != p.entry)
            .filter_map(|(id, _)| takes(id))
            .take(NEAREST)
            .find(|e| room[e.id.as_str()] > 0);
        if let Some(e) = e {
            *room.get_mut(e.id.as_str()).expect("every entry") -= 1;
            out.push(SftExample::refusal(e, &p.query));
        }
    }
    out
}

/// Pairs one JSON object a line.
pub fn save_jsonl(path: &Path, data: &[SftExample]) -> Result<()> {
    let mut out = String::new();
    for d in data {
        out += &serde_json::to_string(d)?;
        out.push('\n');
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

pub fn load_jsonl(path: &Path) -> Result<Vec<SftExample>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            serde_json::from_str(l).with_context(|| format!("{}:{}", path.display(), i + 1))
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct SftConfig {
    /// Epochs at most.
    pub epochs: usize,
    /// Epochs with no better held-out loss before training stops.
    pub patience: usize,
    /// Every `holdout`-th pair (after a seeded shuffle) is held out for the
    /// epoch's loss; at least one.
    pub holdout: usize,
    pub seed: u64,
    /// The trainer's options over the package's `train` defaults
    /// (`optimizer`, `train: {lora: …}`).
    pub trainer: Value,
    /// Examples shown in each prompt, those nearest the query by words
    /// (all of the entry's by default), as extraction is asked.
    pub max_examples: Option<usize>,
    /// Pairs longer than this many tokens are left out.
    pub max_seq: usize,
    /// Where it trains (`"cpu"`, `"metal"`, `"gpu"`, …; the trainer's
    /// `device`).
    pub device: String,
}

impl Default for SftConfig {
    fn default() -> Self {
        Self {
            epochs: 20,
            patience: 3,
            holdout: 5,
            seed: 0,
            trainer: json!({}),
            max_examples: None,
            max_seq: 1024,
            device: "cpu".into(),
        }
    }
}

/// What a fine-tune did, an epoch a line.
#[derive(Debug, Clone, Serialize)]
pub struct SftReport {
    pub train: usize,
    pub held_out: usize,
    /// Pairs left out: no completion, no entry, or longer than the
    /// sequence.
    pub discarded: usize,
    pub seq: usize,
    /// The held-out loss before training.
    pub start_loss: f32,
    pub epochs: Vec<Epoch>,
    /// The epoch whose adapter `out` holds (0: none beat the start).
    pub best_epoch: usize,
    pub best_loss: f32,
    pub stopped_early: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Epoch {
    pub epoch: usize,
    pub train_loss: f32,
    pub held_out_loss: f32,
    pub seconds: f64,
}

/// One pair as the trainer takes it: ids, the next id at each row, and a
/// mask on the completion's rows.
pub(crate) struct Row {
    pub(crate) ids: Vec<u32>,
    /// Where the completion starts.
    pub(crate) prompt: usize,
}

impl Row {
    /// Completion tokens (the rows the loss counts).
    pub(crate) fn completion_len(&self) -> usize {
        self.ids.len() - self.prompt
    }
}

/// `r`'s row at the training length `seq`, padded with `pad`.
pub(crate) fn batch(r: &Row, seq: usize, pad: u32) -> Vec<Tensor> {
    let mut ids = vec![pad; seq];
    let mut labels = vec![0f32; seq];
    let mut mask = vec![0f32; seq];
    for (i, &t) in r.ids.iter().enumerate() {
        ids[i] = t;
    }
    // Row i predicts token i + 1: the completion's tokens are predicted from
    // the row before each.
    for i in r.prompt.saturating_sub(1)..r.ids.len() - 1 {
        labels[i] = r.ids[i + 1] as f32;
        mask[i] = 1.0;
    }
    vec![
        // Ids as f32: the trainer feeds integer inputs so.
        Tensor::f32(
            "input_ids",
            vec![1, seq],
            &ids.iter().map(|&t| t as f32).collect::<Vec<_>>(),
        ),
        Tensor::f32("labels", vec![seq], &labels),
        Tensor::f32("mask", vec![seq], &mask),
    ]
}

/// The extraction prompt `query` is trained under: its entry's examples
/// (the nearest `max_examples`), not the query itself if it is one.
pub(crate) fn prompt_of(entry: &Entry, query: &str, max_examples: Option<usize>) -> String {
    let shown: Vec<&Example> = match max_examples {
        Some(k) => entry.nearest_examples(query, k),
        None => entry.examples.iter().collect(),
    };
    // A pair whose query is one of the examples shown would be copied, not
    // learnt: show the others.
    let shown: Vec<&Example> = shown.into_iter().filter(|e| e.query != query).collect();
    crate::extraction_prompt_with(entry, query, &shown)
}

/// `d` as a row, or `None` (no entry, no completion, too long).
pub(crate) fn row_of(
    entries: &[Entry],
    entry: &str,
    query: &str,
    completion: &str,
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
) -> Result<Option<Row>> {
    let Some(entry) = entries.iter().find(|e| e.id == entry) else {
        return Ok(None);
    };
    if completion.trim().is_empty() {
        return Ok(None);
    }
    let mut ids = tokenize(&prompt_of(entry, query, config.max_examples))?;
    let prompt = ids.len();
    ids.extend(tokenize(completion)?);
    Ok((ids.len() <= config.max_seq).then_some(Row { ids, prompt }))
}

/// A seeded xorshift: shuffles and samples, the same for a seed.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15 | 1)
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

/// `0..n` shuffled, every `holdout`-th held out (one at least): (train,
/// held).
pub(crate) fn split(n: usize, holdout: usize, rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let every = holdout.max(2);
    let (mut train, mut held) = (Vec::new(), Vec::new());
    for (k, &i) in order.iter().enumerate() {
        if k % every == every - 1 || (held.is_empty() && k + 1 == order.len()) {
            held.push(i);
        } else {
            train.push(i);
        }
    }
    (train, held)
}

/// The training length for rows this long: rounded up to 16.
pub(crate) fn seq_for(longest: usize) -> usize {
    longest.max(16).div_ceil(16) * 16
}

/// A trainer on `package` at `seq` with `loss`, and the epochs' early
/// stopping: the adapter saved at each best held-out score, training
/// stopped after `patience` epochs with none better.
pub(crate) struct Tuner {
    pub(crate) trainer: PackageTrainer,
    pub(crate) seq: usize,
    out: std::path::PathBuf,
    name: String,
    patience: usize,
    since: usize,
    pub(crate) start: f32,
    pub(crate) best: (usize, f32),
    pub(crate) epochs: Vec<Epoch>,
    /// The best epoch's LoRA factors, kept when asked (`keep_best`).
    pub(crate) best_updates: Option<Vec<rlx_runtime::model::rlxp::LoraUpdate>>,
    pub(crate) keep_best: bool,
}

impl Tuner {
    pub(crate) fn open(
        package: &Path,
        loss: Value,
        seq: usize,
        config: &SftConfig,
        out: &Path,
        what: &str,
    ) -> Result<Self> {
        Self::open_with(package, loss, seq, config, out, what, &Default::default())
    }

    /// [`Self::open`] with `extra` frozen param values (a QAT grid).
    pub(crate) fn open_with(
        package: &Path,
        loss: Value,
        seq: usize,
        config: &SftConfig,
        out: &Path,
        what: &str,
        extra: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        let mut options = config.trainer.clone();
        if !options.is_object() {
            bail!("the trainer options are a JSON object");
        }
        options["dims"] = json!({"seq": seq});
        options["device"] = json!(config.device);
        if !loss.is_null() {
            options["loss"] = loss;
        }
        let path = package.to_str().context("a UTF-8 package path")?;
        Ok(Self {
            trainer: rlx_runtime::model::trainer::open_trainer_with(path, &options, extra)?,
            seq,
            out: out.to_path_buf(),
            name: format!(
                "{}-{what}",
                package
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model")
            ),
            patience: config.patience,
            since: 0,
            start: f32::INFINITY,
            best: (0, f32::INFINITY),
            epochs: Vec::new(),
            best_updates: None,
            keep_best: false,
        })
    }

    /// The score before training (lower is better).
    pub(crate) fn begin(&mut self, score: f32) {
        self.start = score;
        self.best = (0, score);
    }

    /// The end of an epoch: saved when best; true to stop.
    pub(crate) fn end(&mut self, e: Epoch, max_epochs: usize) -> Result<bool> {
        let epoch = e.epoch;
        if e.held_out_loss < self.best.1 {
            self.best = (epoch, e.held_out_loss);
            self.since = 0;
            self.trainer.save_adapter(&self.out, &self.name)?;
            if self.keep_best {
                self.best_updates = Some(self.trainer.lora_updates()?);
            }
        } else {
            self.since += 1;
        }
        self.epochs.push(e);
        Ok(self.since >= self.patience && epoch < max_epochs || epoch >= max_epochs)
    }

    /// The trainer's adapter now (not the best): what a policy samples from.
    pub(crate) fn save_current(&mut self, path: &Path) -> Result<()> {
        self.trainer.save_adapter(path, &self.name)
    }

    pub(crate) fn report(self, train: usize, held_out: usize, discarded: usize) -> SftReport {
        let stopped_early = self.since >= self.patience;
        SftReport {
            train,
            held_out,
            discarded,
            seq: self.seq,
            start_loss: self.start,
            best_epoch: self.best.0,
            best_loss: self.best.1,
            stopped_early,
            epochs: self.epochs,
        }
    }
}

/// The mean loss of `rows` (at weight 1 when the loss takes one).
pub(crate) fn mean_loss(
    trainer: &mut PackageTrainer,
    rows: &[&Row],
    seq: usize,
    extra: &dyn Fn(&Row) -> Vec<Tensor>,
) -> Result<f32> {
    let mut sum = 0.0;
    for r in rows {
        let mut b = batch(r, seq, 0);
        b.extend(extra(r));
        sum += trainer.loss(&b)?;
    }
    Ok(sum / rows.len().max(1) as f32)
}

/// Fine-tune `package` on `data` (see the module docs), the best adapter
/// written to `out`. `tokenize` is the package's tokenizer, without special
/// tokens added.
pub fn fine_tune(
    package: &Path,
    entries: &[Entry],
    data: &[SftExample],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
    out: &Path,
    progress: impl FnMut(&Epoch),
) -> Result<SftReport> {
    Ok(sft_loop(
        package, entries, data, tokenize, config, out, progress, None,
    )?
    .0)
}

/// The SFT loop: with `qat`, its frozen grids (`extra`) and the trainer's
/// `qat` option, the best epoch's factors returned too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sft_loop(
    package: &Path,
    entries: &[Entry],
    data: &[SftExample],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
    out: &Path,
    mut progress: impl FnMut(&Epoch),
    qat: Option<(&std::collections::HashMap<String, Vec<f32>>, Value)>,
) -> Result<(SftReport, Option<Vec<rlx_runtime::model::rlxp::LoraUpdate>>)> {
    let mut rows = Vec::new();
    let mut discarded = 0;
    for d in data {
        match row_of(entries, &d.entry, &d.query, &d.completion, tokenize, config)? {
            Some(r) => rows.push(r),
            None => discarded += 1,
        }
    }
    ensure!(
        rows.len() >= 2,
        "{} usable pairs: fine-tuning needs two at least",
        rows.len()
    );
    let mut rng = Rng::new(config.seed);
    let (train, held) = split(rows.len(), config.holdout, &mut rng);
    // One length for all (the trainer compiles once).
    let seq = seq_for(rows.iter().map(|r| r.ids.len()).max().unwrap_or(16));
    let mut t = match &qat {
        None => Tuner::open(package, Value::Null, seq, config, out, "sft")?,
        Some((extra, q)) => {
            let mut c = config.clone();
            c.trainer["qat"] = q.clone();
            let mut t = Tuner::open_with(package, Value::Null, seq, &c, out, "qat", extra)?;
            t.keep_best = true;
            t
        }
    };
    let held_rows: Vec<&Row> = held.iter().map(|&i| &rows[i]).collect();
    let none = |_: &Row| Vec::new();
    let start = mean_loss(&mut t.trainer, &held_rows, seq, &none)?;
    t.begin(start);
    for epoch in 1..=config.epochs {
        let clock = std::time::Instant::now();
        // Each epoch in its own seeded order.
        let mut ord = train.clone();
        rng.shuffle(&mut ord);
        let mut sum = 0.0;
        for &i in &ord {
            sum += t.trainer.step(&batch(&rows[i], seq, 0))?;
        }
        let e = Epoch {
            epoch,
            train_loss: sum / ord.len().max(1) as f32,
            held_out_loss: mean_loss(&mut t.trainer, &held_rows, seq, &none)?,
            seconds: clock.elapsed().as_secs_f64(),
        };
        progress(&e);
        if t.end(e, config.epochs)? {
            break;
        }
    }
    let best = t.best_updates.take();
    Ok((t.report(train.len(), held.len(), discarded), best))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::entries;

    /// Only the completion's tokens are learnt: row i predicts token i + 1,
    /// so the mask covers the rows from the prompt's last to the one before
    /// the completion's last; the padding counts for nothing.
    #[test]
    fn the_loss_is_on_the_completion_only() {
        let r = Row {
            ids: vec![10, 11, 12, 20, 21],
            prompt: 3,
        };
        let b = batch(&r, 8, 0);
        let ids = b[0].to_f32().unwrap();
        let (labels, mask) = (b[1].to_f32().unwrap(), b[2].to_f32().unwrap());
        assert_eq!(ids, [10.0, 11.0, 12.0, 20.0, 21.0, 0.0, 0.0, 0.0]);
        assert_eq!(mask, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&labels[2..4], [20.0, 21.0]);
    }

    #[test]
    fn pairs_come_from_hits_and_round_trip() {
        let es = entries();
        let params = json!({"value": 5, "from": "km", "to": "mi"});
        let hit = Routed::Hit {
            entry: "units.length".into(),
            score: 1.0,
            params: params.clone(),
            answer: json!(null),
            attempts: Vec::new(),
            tier: crate::Tier::Lexical,
        };
        let d = SftExample::of_hit(&es, "convert 5 km to mi", &hit).unwrap();
        assert_eq!(d.completion, es[0].render_params(&params));
        let miss = Routed::Miss {
            nearest: None,
            attempts: Vec::new(),
            tier: crate::Tier::Rejected,
        };
        assert!(SftExample::of_hit(&es, "q", &miss).is_none());
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("pairs.jsonl");
        save_jsonl(&p, &[d.clone(), d.clone()]).unwrap();
        assert_eq!(load_jsonl(&p).unwrap(), vec![d.clone(), d]);
    }

    #[test]
    fn balanced_negatives_keep_to_their_share() {
        let es = entries();
        let p = json!({"value": 5, "from": "km", "to": "mi"});
        // All of one entry: the others answer nothing, and refuse nothing.
        let mut pairs: Vec<SftExample> = (0..8)
            .map(|i| SftExample::new(&es[0], &format!("convert {i} km to mi"), &p))
            .collect();
        assert!(balanced_negatives(&es, &pairs, 0.25).is_empty());
        let other = json!({"d": 0.4, "power": 0.9});
        for i in 0..8 {
            let q = format!("participants to detect 0.{i} at power 0.9");
            pairs.push(SftExample::new(&es[1], &q, &other));
        }
        let n = balanced_negatives(&es, &pairs, 0.25);
        for e in &es[..2] {
            assert_eq!(n.iter().filter(|x| x.entry == e.id).count(), 2, "{}", e.id);
        }
        assert!(n.iter().all(|x| x.completion == "null"));
        let own = |x: &SftExample| {
            pairs
                .iter()
                .any(|p| p.query == x.query && p.entry == x.entry)
        };
        assert!(!n.iter().any(own));
    }

    #[test]
    fn a_hard_negative_refuses_by_another_entry() {
        let es = entries();
        let p = json!({"value": 5, "from": "km", "to": "mi"});
        let pairs = [SftExample::new(&es[0], "convert 5 km to mi", &p)];
        let n = hard_negatives(&es, &pairs);
        assert_eq!(n.len(), 1);
        assert_ne!(n[0].entry, pairs[0].entry);
        assert_eq!(
            (n[0].query.as_str(), n[0].completion.as_str()),
            ("convert 5 km to mi", "null")
        );
    }
}
