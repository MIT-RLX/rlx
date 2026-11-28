// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whether a candidate's parameters answer the query: what each tier knows
//! of it ([`Signals`]), weighed by one calibrated score ([`AcceptModel`]),
//! below whose threshold the router abstains.
//!
//! Constrained decoding always fills a schema, so "it parses" says little.
//! The signals are how well the entry matches (words, embedding, each with
//! its lead over the next entry), how much of the query the parameters take,
//! how much likelier the query makes them than no query does, and how close
//! the template filled with them is to the query.

use anyhow::{Result, ensure};
use rlx_runtime::model::Model;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Entry, extraction_prompt};

/// What is known of one candidate. A signal with nothing to read it from
/// (no embedder, a model that scores no text) is 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Signals {
    /// The entry's BM25 score, and its lead over the best other entry's.
    pub lexical: f32,
    pub lexical_lead: f32,
    /// The entry's cosine, and its lead over the best other entry's.
    pub cosine: f32,
    pub cosine_lead: f32,
    /// The share of the query's numbers the parameters use, and how many
    /// numbers it has (up to 4: none is a sign of no problem at all).
    pub coverage: f32,
    pub numbers: f32,
    /// The parameters' mean token log-probability given the query, and how
    /// much that is above the same with no query.
    pub likelihood: f32,
    pub gain: f32,
    /// The cosine of the query and the template filled with the parameters.
    pub round_trip: f32,
}

/// How many signals there are.
pub const SIGNALS: usize = 9;

impl Signals {
    fn values(&self) -> [f32; SIGNALS] {
        [
            self.lexical,
            self.lexical_lead,
            self.cosine,
            self.cosine_lead,
            self.coverage,
            self.numbers,
            self.likelihood,
            self.gain,
            self.round_trip,
        ]
    }
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

/// `params`' mean token log-probability after the extraction prompt of
/// `query`, and how much above the prompt of no query it is.
pub fn likelihood(
    model: &mut dyn Model,
    entry: &Entry,
    query: &str,
    params: &Value,
) -> Result<(f32, f32)> {
    let text = entry.render_params(params);
    let given = mean(&model.text_logprob(&extraction_prompt(entry, query), &text)?);
    let alone = mean(&model.text_logprob(&extraction_prompt(entry, ""), &text)?);
    Ok((given, given - alone))
}

/// A logistic score of the [`Signals`], and the threshold it accepts from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceptModel {
    pub mean: [f32; SIGNALS],
    pub scale: [f32; SIGNALS],
    pub weights: [f32; SIGNALS],
    pub bias: f32,
    /// Accepted from here.
    pub threshold: f32,
    /// From here, the candidates after are not tried.
    pub sure: f32,
}

impl AcceptModel {
    /// The probability, as fitted, that the candidate answers the query.
    pub fn score(&self, s: &Signals) -> f32 {
        let z: f32 = s
            .values()
            .iter()
            .zip(&self.mean)
            .zip(&self.scale)
            .zip(&self.weights)
            .map(|(((x, m), d), w)| (x - m) / d * w)
            .sum();
        1.0 / (1.0 + (-(z + self.bias)).exp())
    }

    /// Fitted to candidates labelled right or wrong (L2-regularized
    /// logistic regression, full-batch), accepting at most `false_accepts`
    /// of the wrong ones.
    pub fn fit(data: &[(Signals, bool)], false_accepts: f32) -> Result<Self> {
        let right = data.iter().filter(|d| d.1).count();
        ensure!(
            right > 0 && right < data.len(),
            "an accept score is fitted to right and wrong candidates: {right} of {} are right",
            data.len()
        );
        let n = data.len() as f32;
        let x: Vec<[f32; SIGNALS]> = data.iter().map(|d| d.0.values()).collect();
        let mut m = Self {
            mean: [0.0; SIGNALS],
            scale: [1.0; SIGNALS],
            weights: [0.0; SIGNALS],
            bias: 0.0,
            threshold: 0.5,
            sure: 0.5,
        };
        for k in 0..SIGNALS {
            m.mean[k] = x.iter().map(|v| v[k]).sum::<f32>() / n;
            let var = x.iter().map(|v| (v[k] - m.mean[k]).powi(2)).sum::<f32>() / n;
            m.scale[k] = if var > 1e-12 { var.sqrt() } else { 1.0 };
        }
        for _ in 0..3000 {
            let mut g = [0.0; SIGNALS];
            let mut gb = 0.0;
            for (d, v) in data.iter().zip(&x) {
                let err = m.score(&d.0) - f32::from(u8::from(d.1));
                gb += err / n;
                for k in 0..SIGNALS {
                    g[k] += err * (v[k] - m.mean[k]) / m.scale[k] / n;
                }
            }
            for k in 0..SIGNALS {
                m.weights[k] -= 0.3 * (g[k] + 0.01 * m.weights[k]);
            }
            m.bias -= 0.3 * gb;
        }
        m.set_threshold(data, false_accepts);
        Ok(m)
    }

    /// The threshold that accepts at most `false_accepts` of `data`'s wrong
    /// candidates; sure where none of them is.
    pub fn set_threshold(&mut self, data: &[(Signals, bool)], false_accepts: f32) {
        let mut wrong: Vec<f32> = data
            .iter()
            .filter(|d| !d.1)
            .map(|d| self.score(&d.0))
            .collect();
        wrong.sort_by(|a, b| b.total_cmp(a));
        let allowed = (wrong.len() as f32 * false_accepts).floor() as usize;
        let above = |x: Option<&f32>| x.map_or(0.0, |x| x + 1e-6);
        self.threshold = above(wrong.get(allowed));
        self.sure = above(wrong.first()).max(self.threshold);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> Vec<(Signals, bool)> {
        (0..40)
            .map(|i| {
                let right = i % 2 == 0;
                let jitter = (i % 7) as f32 * 0.02;
                let s = Signals {
                    coverage: if right { 0.9 } else { 0.3 } + jitter,
                    gain: if right { 1.0 } else { 0.1 } - jitter,
                    // Says nothing.
                    lexical: (i % 5) as f32,
                    ..Signals::default()
                };
                (s, right)
            })
            .collect()
    }

    #[test]
    fn a_fit_separates_what_the_signals_separate() {
        let d = data();
        let m = AcceptModel::fit(&d, 0.0).unwrap();
        for (s, right) in &d {
            assert_eq!(m.score(s) >= m.threshold, *right, "{s:?}");
        }
        assert!(m.weights[0].abs() < 0.2 * m.weights[4].abs(), "{m:?}");
        let json = serde_json::to_string(&m).unwrap();
        assert_eq!(serde_json::from_str::<AcceptModel>(&json).unwrap(), m);
    }

    #[test]
    fn the_threshold_bounds_false_accepts() {
        // Labels the signals cannot separate.
        let mut d = data();
        for (i, x) in d.iter_mut().enumerate() {
            x.1 = i % 3 == 0;
        }
        for rate in [0.0, 0.1, 0.5] {
            let m = AcceptModel::fit(&d, rate).unwrap();
            let wrong: Vec<f32> = d.iter().filter(|x| !x.1).map(|x| m.score(&x.0)).collect();
            let taken = wrong.iter().filter(|s| **s >= m.threshold).count();
            assert!(taken as f32 <= rate * wrong.len() as f32, "{rate}: {taken}");
        }
        assert!(AcceptModel::fit(&d[..1], 0.1).is_err());
    }
}
