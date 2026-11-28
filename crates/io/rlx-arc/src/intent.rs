// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which entry a query asks, learned from confirmed queries: a logistic
//! regression per entry over the query's words, the choices it names and its
//! numbers masked (they are the parameters, not the problem). Host
//! arithmetic, microseconds a query, the same fit every time.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{Result, anyhow, ensure};
use serde::{Deserialize, Serialize};

use crate::Entry;

const STEPS: usize = 600;
const RATE: f32 = 4.0;
const MOMENTUM: f32 = 0.9;
const DECAY: f32 = 1e-5;
/// Most a query of an entry of few counts for.
const GAIN: f32 = 8.0;

/// A fitted model: kept with serde, or fitted again.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentModel {
    /// The entries it tells apart.
    labels: Vec<String>,
    /// Names of choices (their words joined by spaces) and what stands for
    /// them.
    masks: BTreeMap<String, String>,
    /// Words of the longest name.
    longest: usize,
    /// Each feature's weight for each label.
    weights: BTreeMap<String, Vec<f32>>,
    bias: Vec<f32>,
}

impl IntentModel {
    /// Fit on `confirmed` queries, each with the id of its entry, and the
    /// entries' own examples; `none` are queries that ask none of them.
    /// Entries with no query are not told apart.
    pub fn fit(entries: &[Entry], confirmed: &[(String, String)], none: &[String]) -> Result<Self> {
        let mut texts: Vec<(&str, &str)> = Vec::new();
        for (id, query) in confirmed {
            let entry = entries.iter().find(|e| e.id == *id);
            let entry = entry.ok_or_else(|| anyhow!("no entry `{id}`"))?;
            texts.push((&entry.id, query));
        }
        for e in entries {
            let own = e.examples.iter().map(|x| x.query.as_str());
            texts.extend(own.map(|q| (e.id.as_str(), q)));
        }
        ensure!(!texts.is_empty(), "no queries to learn from");
        let labels: BTreeSet<&str> = texts.iter().map(|t| t.0).collect();
        let labels: Vec<String> = labels.into_iter().map(String::from).collect();
        let masks = masks_of(entries);
        let longest = masks.keys().map(|k| k.split(' ').count()).max();
        let mut model = Self {
            labels,
            masks,
            longest: longest.unwrap_or(0),
            weights: BTreeMap::new(),
            bias: Vec::new(),
        };
        model.train(&texts, none);
        Ok(model)
    }

    fn train(&mut self, texts: &[(&str, &str)], none: &[String]) {
        let k = self.labels.len();
        let mut ids: BTreeMap<String, usize> = BTreeMap::new();
        let mut rows: Vec<(Vec<usize>, f32, Option<usize>)> = Vec::new();
        let asked = texts.iter().map(|t| (Some(t.0), t.1));
        for (label, query) in asked.chain(none.iter().map(|q| (None, q.as_str()))) {
            let features = self.features(query);
            let scale = 1.0 / (features.len().max(1) as f32).sqrt();
            let row = features
                .into_iter()
                .map(|f| {
                    let next = ids.len();
                    *ids.entry(f).or_insert(next)
                })
                .collect();
            let of = label.and_then(|x| self.labels.iter().position(|l| l == x));
            rows.push((row, scale, of));
        }
        // An entry of few queries counts each for more.
        let mut gain = vec![0.0f32; k];
        for j in rows.iter().filter_map(|r| r.2) {
            gain[j] += 1.0;
        }
        for g in &mut gain {
            *g = ((rows.len() as f32 - *g) / *g).clamp(1.0, GAIN);
        }
        // The last row of weights is the bias.
        let width = (ids.len() + 1) * k;
        let (mut w, mut v) = (vec![0.0f32; width], vec![0.0f32; width]);
        let bias = ids.len() * k;
        let per = 1.0 / rows.len() as f32;
        let mut z = vec![0.0f32; k];
        for _ in 0..STEPS {
            let mut grad: Vec<f32> = w.iter().map(|x| x * DECAY).collect();
            for (row, scale, label) in &rows {
                z.copy_from_slice(&w[bias..]);
                for f in row {
                    for (z, x) in z.iter_mut().zip(&w[f * k..]) {
                        *z += scale * x;
                    }
                }
                for (j, z) in z.iter_mut().enumerate() {
                    let is = *label == Some(j);
                    let weight = if is { gain[j] } else { 1.0 };
                    *z = (sigmoid(*z) - f32::from(u8::from(is))) * weight * per;
                }
                for f in row {
                    for (g, z) in grad[f * k..].iter_mut().zip(&z) {
                        *g += scale * z;
                    }
                }
                for (g, z) in grad[bias..].iter_mut().zip(&z) {
                    *g += z;
                }
            }
            for ((w, v), g) in w.iter_mut().zip(&mut v).zip(&grad) {
                *v = MOMENTUM * *v - RATE * g;
                *w += *v;
            }
        }
        self.bias = w[bias..].to_vec();
        self.weights = ids
            .into_iter()
            .map(|(f, i)| (f, w[i * k..(i + 1) * k].to_vec()))
            .collect();
    }

    /// Whether it can give `id`.
    pub fn knows(&self, id: &str) -> bool {
        self.labels.iter().any(|l| l == id)
    }

    /// How likely `query` asks each entry, best first (ties by id). Each is
    /// its own yes or no: a query like none of them scores low for all.
    pub fn scores(&self, query: &str) -> Vec<(String, f32)> {
        let features = self.features(query);
        let scale = 1.0 / (features.len().max(1) as f32).sqrt();
        let mut z = self.bias.clone();
        for w in features.iter().filter_map(|f| self.weights.get(f)) {
            for (z, x) in z.iter_mut().zip(w) {
                *z += scale * x;
            }
        }
        let mut out: Vec<(String, f32)> = self
            .labels
            .iter()
            .cloned()
            .zip(z.into_iter().map(sigmoid))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// `query`'s words masked: the words, each pair of neighbours, how many
    /// of each mask, and the words' three-letter pieces (for misspellings).
    fn features(&self, query: &str) -> BTreeSet<String> {
        let words = self.masked(query);
        let mut out = BTreeSet::new();
        let mut counts: HashMap<&str, usize> = HashMap::new();
        let mut before = "^";
        for w in &words {
            out.insert(w.clone());
            out.insert(format!("{before} {w}"));
            before = w;
            if w.starts_with(['@', '#']) {
                *counts.entry(w).or_default() += 1;
            } else if w.chars().count() > 3 {
                let c: Vec<char> = format!("<{w}>").chars().collect();
                for p in c.windows(3) {
                    out.insert(format!("~{}", p.iter().collect::<String>()));
                }
            }
        }
        out.insert(format!("{before} $"));
        for (w, n) in counts {
            out.insert(format!("{w} x{}", n.min(3)));
        }
        out
    }

    fn masked(&self, query: &str) -> Vec<String> {
        let words = words(query);
        let mut out = Vec::new();
        let mut i = 0;
        while i < words.len() {
            let most = self.longest.min(words.len() - i);
            let named = (1..=most).rev().find_map(|n| {
                let mask = self.masks.get(&words[i..i + n].join(" "))?;
                Some((n, mask.clone()))
            });
            let (n, word) = named.unwrap_or_else(|| {
                let number = words[i].starts_with(|c: char| c.is_numeric());
                (1, if number { "#".into() } else { words[i].clone() })
            });
            out.push(word);
            i += n;
        }
        out
    }
}

/// The names of every entry's choices that have names, each to the
/// parameters it can be a value of.
fn masks_of(entries: &[Entry]) -> BTreeMap<String, String> {
    let mut of: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    for e in entries {
        let props = e.params["properties"].as_object();
        for (param, p) in props.into_iter().flatten() {
            let choices = p["enum"].as_array().into_iter().flatten();
            for c in choices.filter_map(|c| c.as_str()) {
                let Some(names) = e.aliases.get(c) else {
                    continue;
                };
                for name in std::iter::once(c).chain(names.iter().map(String::as_str)) {
                    let w = words(name);
                    if !w.is_empty() {
                        of.entry(w.join(" ")).or_default().insert(param);
                    }
                }
            }
        }
    }
    of.into_iter()
        .map(|(name, params)| {
            let params: Vec<&str> = params.into_iter().collect();
            (name, format!("@{}", params.join("|")))
        })
        .collect()
}

/// Lowercase words, a number (with its decimals) apart from the letters by
/// it.
fn words(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let digit = |i: usize| c.get(i).is_some_and(|c| c.is_numeric());
    let mut out: Vec<String> = Vec::new();
    let mut last = None;
    for (i, ch) in c.iter().enumerate() {
        let point = *ch == '.' && i > 0 && digit(i - 1) && digit(i + 1);
        let kind = (ch.is_alphanumeric() || point).then(|| ch.is_numeric() || point);
        if let Some(k) = kind {
            if last != Some(k) {
                out.push(String::new());
            }
            let word = out.last_mut().expect("just pushed");
            word.extend(ch.to_lowercase());
        }
        last = kind;
    }
    out
}

fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Two entries over the same parameter, and one over two of it.
    fn entries() -> Vec<Entry> {
        let colour = json!({"enum": ["red", "blue", "green"]});
        let aliases = json!({"red": ["crimson"], "blue": [], "green": []});
        let of = |id: &str, props: serde_json::Value, example: (&str, serde_json::Value)| {
            let required: Vec<String> = props.as_object().unwrap().keys().cloned().collect();
            serde_json::from_value::<Entry>(json!({
                "id": id, "template": id, "program": id, "aliases": aliases,
                "params": {"type": "object", "properties": props, "required": required},
                "examples": [{"query": example.0, "params": example.1}],
            }))
            .unwrap()
        };
        vec![
            of(
                "price",
                json!({"a": colour}),
                ("how much is red", json!({"a": "red"})),
            ),
            of(
                "stock",
                json!({"a": colour}),
                ("how many red are left", json!({"a": "red"})),
            ),
            of(
                "mix",
                json!({"a": colour, "b": colour}),
                ("red with blue", json!({"a": "red", "b": "blue"})),
            ),
        ]
    }

    fn fitted() -> IntentModel {
        let confirmed: Vec<(String, String)> = [
            ("price", "cost of blue"),
            ("price", "price of crimson please"),
            ("stock", "remaining blue"),
            ("stock", "stock of red"),
            ("mix", "blue/red"),
            ("mix", "combine green and red"),
        ]
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .to_vec();
        IntentModel::fit(&entries(), &confirmed, &[]).unwrap()
    }

    #[test]
    fn words_not_values_decide() {
        let m = fitted();
        let top = |q: &str| m.scores(q)[0].0.clone();
        assert_eq!(top("cost of green"), "price");
        assert_eq!(top("remaining crimson"), "stock");
        // Two choices named: only one entry takes two.
        assert_eq!(top("green/blue"), "mix");
        // A misspelling shares most of its pieces.
        assert_eq!(top("remainig green"), "stock");
        assert_eq!(
            m.masked("7.5 Crimson, 2x blue"),
            ["#", "@a|b", "#", "x", "@a|b"]
        );
    }

    #[test]
    fn a_fit_repeats_and_is_kept() {
        let m = fitted();
        assert_eq!(m, fitted());
        let text = serde_json::to_string(&m).unwrap();
        let back: IntentModel = serde_json::from_str(&text).unwrap();
        assert_eq!(back.scores("stock of blue"), m.scores("stock of blue"));
        assert!(m.knows("mix") && !m.knows("other"));
        let other = [("other".to_string(), "q".to_string())];
        assert!(IntentModel::fit(&entries(), &other, &[]).is_err());
    }
}
