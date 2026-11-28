// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Models for the tests: scripted extractors over ASCII and a bag-of-words
//! embedder, so routing runs end to end without weights.

use std::collections::HashMap;

use anyhow::Result;
use rlx_runtime::lm::LmRunner;
use rlx_runtime::model::{Model, ModelInfo, Tensor, TextCodec, lm_model};
use serde_json::{Value, json};

use crate::Entry;

pub const STOP: u32 = 128;

/// ASCII, one id per byte, and a stop id.
pub struct Ascii;

impl TextCodec for Ascii {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(ids
            .iter()
            .filter(|&&i| i < STOP)
            .map(|&i| i as u8 as char)
            .collect())
    }
    fn stop_ids(&self) -> Vec<u32> {
        vec![STOP]
    }
}

/// Logits that pick `want` (lower ASCII codes likelier after it).
fn prefer(want: u32) -> Vec<f32> {
    (0..=STOP)
        .map(|i| {
            if i == want {
                10.0
            } else {
                -(i as f32) / 1000.0
            }
        })
        .collect()
}

/// Writes `target` one character per step after whatever prompt it is
/// given, then stops.
struct Writes {
    target: Vec<u8>,
    prompt: Option<usize>,
}

impl LmRunner for Writes {
    fn family(&self) -> &'static str {
        "writes"
    }
    fn vocab_size(&self) -> usize {
        STOP as usize + 1
    }
    fn predict_logits(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        let at = ids.len() - *self.prompt.get_or_insert(ids.len());
        Ok(prefer(self.target.get(at).map_or(STOP, |&b| b as u32)))
    }
}

pub fn writer(target: &str) -> Box<dyn Model> {
    let runner = Writes {
        target: target.bytes().collect(),
        prompt: None,
    };
    lm_model(
        Box::new(runner),
        Some(Box::new(Ascii)),
        ModelInfo::default(),
    )
}

/// Answers the extraction prompt's last `Query:` for its `Problem:` from a
/// table keyed by (a word of the problem, the query), reading its own output
/// back from the context. Anything else gets `{`, then wants to stop: the
/// schema keeps decoding going, on the lowest admitted codes (a run of tabs
/// first), so a small `max_tokens` turns it into a miss.
struct Answers(HashMap<(String, String), Vec<u8>>);

impl LmRunner for Answers {
    fn family(&self) -> &'static str {
        "answers"
    }
    fn vocab_size(&self) -> usize {
        STOP as usize + 1
    }
    fn predict_logits(&mut self, ids: &[u32]) -> anyhow::Result<Vec<f32>> {
        let text = Ascii.decode(ids)?;
        let (head, written) = text.rsplit_once("\nJSON: ").expect("an extraction prompt");
        let query = head.rsplit_once("Query: ").map_or("", |(_, q)| q);
        let problem = head
            .lines()
            .find_map(|l| l.strip_prefix("Problem: "))
            .unwrap_or("");
        let target = self
            .0
            .iter()
            .filter(|((word, q), _)| q == query && problem.contains(word.as_str()))
            // The most specific row: an empty word matches every prompt.
            .max_by_key(|((word, _), _)| word.len())
            .map_or(b"{".as_slice(), |(_, a)| a.as_slice());
        Ok(prefer(
            target.get(written.len()).map_or(STOP, |&b| b as u32),
        ))
    }
}

pub fn answering(table: &[(&str, &str, &str)]) -> Box<dyn Model> {
    let table = table
        .iter()
        .map(|(word, q, a)| ((word.to_string(), q.to_string()), a.bytes().collect()))
        .collect();
    lm_model(
        Box::new(Answers(table)),
        Some(Box::new(Ascii)),
        ModelInfo::default(),
    )
}

/// Each lower-cased word hashed into one of `DIM` buckets, L2-normalised:
/// texts sharing words are near.
pub struct BagOfWords;

pub const DIM: usize = 64;

impl Model for BagOfWords {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            task: "embedding".into(),
            family: "bag-of-words".into(),
            ..ModelInfo::default()
        }
    }
    fn run(&mut self, _inputs: &[Tensor], _options: &Value) -> Result<Vec<Tensor>> {
        anyhow::bail!("embeds only")
    }
    fn embed(&mut self, texts: &[&str], _options: &Value) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| bag(t)).collect())
    }
}

fn bag(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    for word in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let h = word
            .to_lowercase()
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
            });
        v[(h % DIM as u64) as usize] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= n);
    v
}

/// Two entries of different classes: length conversion, and sample size.
pub fn entries() -> Vec<Entry> {
    let units: Entry = serde_json::from_value(json!({
        "id": "units.length",
        "template": "convert {value} {from} to {to}",
        "params": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "minimum": 0, "maximum": 1000000},
                "from": {"enum": ["km", "mi", "m"]},
                "to": {"enum": ["km", "mi", "m"]}
            },
            "required": ["value", "from", "to"]
        },
        "program": "convert_length",
        "examples": [
            {"query": "convert 5 km to mi", "params": {"value": 5, "from": "km", "to": "mi"}}
        ]
    }))
    .unwrap();
    let power: Entry = serde_json::from_value(json!({
        "id": "stats.sample_size",
        "template": "participants needed for effect size {d} at power {power}",
        "params": {
            "type": "object",
            "properties": {
                "d": {"type": "number", "minimum": 0.05, "maximum": 3},
                "power": {"type": "number", "minimum": 0.5, "maximum": 0.99}
            },
            "required": ["d", "power"]
        },
        "program": "sample_size",
        "examples": [
            {"query": "how many participants for effect size 0.5 at power 0.8", "params": {"d": 0.5, "power": 0.8}}
        ]
    }))
    .unwrap();
    vec![units, power]
}
