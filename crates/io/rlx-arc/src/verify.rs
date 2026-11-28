// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whether an entry is fit to answer for the large model: a [`Suite`] of
//! cases — queries of the entry's class (the original, reworded, with other
//! parameters) with the parameters and answers they should give, and
//! queries outside the class — run through the entry the way routing does.
//!
//! Four stages, each its own pass rate:
//!
//! - **program**: the case's parameters, solved, give its answer;
//! - **extraction**: the query's extracted parameters are the case's;
//! - **routing**: the query, routed, is answered by this entry with the
//!   case's answer;
//! - **rejection**: an outside query is not answered by this entry (a hit
//!   there is a confident wrong answer).
//!
//! A [`Policy`] sets the least rate each stage must reach for the entry to
//! be accepted. The report also sets the scores of the class's queries
//! against the outside ones: where a `min_score` would tell them apart.

use std::collections::BTreeMap;

use anyhow::{Result, anyhow};
use rlx_runtime::model::Model;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{CacheRouter, Extracted, Routed, Solver, extract};

/// A query of the entry's class and what it should give.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Case {
    pub query: String,
    /// How the case was made (`"original"`, `"phrasal"`, `"parametric"`, …):
    /// rates are reported per kind as well.
    #[serde(default = "original")]
    pub kind: String,
    /// The parameters the query states (checks extraction; with `answer`,
    /// the program).
    #[serde(default)]
    pub params: Option<Value>,
    /// The answer the query should get (checks the program and routing).
    #[serde(default)]
    pub answer: Option<Value>,
}

fn original() -> String {
    "original".into()
}

/// The cases of one entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Suite {
    pub entry: String,
    pub cases: Vec<Case>,
    /// Queries outside the entry's class.
    #[serde(default)]
    pub outside: Vec<String>,
}

/// Numbers are equal within `abs + rel·|expected|`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tolerance {
    pub abs: f64,
    pub rel: f64,
}

impl Default for Tolerance {
    fn default() -> Self {
        Self {
            abs: 1e-9,
            rel: 1e-6,
        }
    }
}

impl Tolerance {
    /// Where `got` differs from `want`, if it does: objects key by key,
    /// arrays item by item, numbers within the tolerance, the rest equal.
    pub fn differs(&self, got: &Value, want: &Value) -> Option<String> {
        self.diff(got, want, "$")
    }

    fn diff(&self, got: &Value, want: &Value, path: &str) -> Option<String> {
        match (got, want) {
            (Value::Number(g), Value::Number(w)) => {
                let (g, w) = (g.as_f64()?, w.as_f64()?);
                ((g - w).abs() > self.abs + self.rel * w.abs())
                    .then(|| format!("{path}: {g}, not {w}"))
            }
            (Value::Object(g), Value::Object(w)) => {
                if let Some(k) = w.keys().find(|k| !g.contains_key(*k)) {
                    return Some(format!("{path}: no `{k}`"));
                }
                if let Some(k) = g.keys().find(|k| !w.contains_key(*k)) {
                    return Some(format!("{path}: unexpected `{k}`"));
                }
                w.iter()
                    .find_map(|(k, wv)| self.diff(&g[k], wv, &format!("{path}.{k}")))
            }
            (Value::Array(g), Value::Array(w)) => {
                if g.len() != w.len() {
                    return Some(format!("{path}: {} items, not {}", g.len(), w.len()));
                }
                g.iter()
                    .zip(w)
                    .enumerate()
                    .find_map(|(i, (gv, wv))| self.diff(gv, wv, &format!("{path}[{i}]")))
            }
            _ => (got != want).then(|| format!("{path}: {got}, not {want}")),
        }
    }
}

/// The least pass rate per stage for acceptance, and how answers compare.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Policy {
    pub program: f64,
    pub extraction: f64,
    pub routing: f64,
    pub rejection: f64,
    pub tolerance: Tolerance,
    /// Times each extraction runs (seeds 0..); more than one only tells
    /// anything when the extractor samples.
    pub repeats: usize,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            program: 1.0,
            extraction: 0.9,
            routing: 0.9,
            rejection: 1.0,
            tolerance: Tolerance::default(),
            repeats: 1,
        }
    }
}

/// One stage's outcome for one case: `None` passed, else why not.
pub type Outcome = Option<String>;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CaseReport {
    pub query: String,
    pub kind: String,
    /// The query's score against the entry.
    pub score: Option<f32>,
    /// Absent for a stage the case gives nothing to check.
    pub program: Option<Outcome>,
    /// One per repeat.
    pub extraction: Vec<Outcome>,
    pub routing: Option<Outcome>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OutsideReport {
    pub query: String,
    pub score: Option<f32>,
    pub rejection: Outcome,
}

/// Passed of run; no rate when none ran.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Rate {
    pub passed: usize,
    pub run: usize,
}

impl Rate {
    pub fn value(&self) -> Option<f64> {
        (self.run > 0).then(|| self.passed as f64 / self.run as f64)
    }

    fn add(&mut self, outcome: &Outcome) {
        self.run += 1;
        self.passed += outcome.is_none() as usize;
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Rates {
    pub program: Rate,
    pub extraction: Rate,
    pub routing: Rate,
    pub rejection: Rate,
}

/// Where the class's queries and the outside ones score against the entry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Separation {
    /// The lowest a class query scored.
    pub lowest_inside: f32,
    /// The highest an outside query scored.
    pub highest_outside: f32,
}

impl Separation {
    /// Whether some `min_score` keeps every class query and no outside one.
    pub fn separable(&self) -> bool {
        self.lowest_inside > self.highest_outside
    }

    /// The midpoint, when separable.
    pub fn suggested_min_score(&self) -> Option<f32> {
        self.separable()
            .then(|| (self.lowest_inside + self.highest_outside) / 2.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    pub entry: String,
    pub accepted: bool,
    /// Why not, when not.
    pub reasons: Vec<String>,
    pub rates: Rates,
    /// The same, per case kind (extraction and routing).
    pub by_kind: BTreeMap<String, Rates>,
    pub separation: Option<Separation>,
    pub cases: Vec<CaseReport>,
    pub outside: Vec<OutsideReport>,
}

/// Run `suite` against its entry in `router`.
pub fn verify(
    router: &CacheRouter,
    suite: &Suite,
    embedder: &mut dyn Model,
    extractor: &mut dyn Model,
    solver: &mut dyn Solver,
    policy: &Policy,
) -> Result<Report> {
    let entry = router
        .entry(&suite.entry)
        .ok_or_else(|| anyhow!("the router holds no entry `{}`", suite.entry))?;
    let tol = &policy.tolerance;
    let mut rates = Rates::default();
    let mut by_kind: BTreeMap<String, Rates> = BTreeMap::new();
    let mut cases = Vec::new();
    for case in &suite.cases {
        let kind = by_kind.entry(case.kind.clone()).or_default();
        let program = match (&case.params, &case.answer) {
            (Some(p), Some(want)) => Some(match solver.solve(entry, p) {
                Ok(got) => tol.differs(&got, want),
                Err(e) => Some(format!("program: {e:#}")),
            }),
            _ => None,
        };
        if let Some(o) = &program {
            rates.program.add(o);
            kind.program.add(o);
        }
        let mut extraction = Vec::new();
        if let Some(want) = &case.params {
            for seed in 0..policy.repeats.max(1) {
                let mut options = router.extract_options();
                if let Some(o) = options.as_object_mut() {
                    o.insert("seed".into(), json!(seed));
                }
                let outcome = match extract(extractor, entry, &case.query, &options)? {
                    Extracted::Params(got) => tol.differs(&got, want),
                    Extracted::Miss { reason, .. } => Some(format!("miss: {reason}")),
                };
                rates.extraction.add(&outcome);
                kind.extraction.add(&outcome);
                extraction.push(outcome);
            }
        }
        let routed = router.route(&case.query, embedder, extractor, solver)?;
        let routing = match (&routed, &case.answer) {
            (Routed::Hit { entry: e, .. }, _) if *e != suite.entry => {
                Some(Some(format!("answered by `{e}`")))
            }
            (Routed::Hit { answer, .. }, Some(want)) => Some(tol.differs(answer, want)),
            (Routed::Hit { .. }, None) => Some(None),
            (
                Routed::Miss {
                    attempts, nearest, ..
                },
                _,
            ) => {
                let why = attempts
                    .iter()
                    .find(|a| a.entry == suite.entry)
                    .and_then(|a| a.miss.clone())
                    .unwrap_or_else(|| match nearest {
                        Some((n, s)) => format!("not a candidate (nearest `{n}`, {s:.3})"),
                        None => "not a candidate".into(),
                    });
                Some(Some(format!("miss: {why}")))
            }
        };
        if let Some(o) = &routing {
            rates.routing.add(o);
            kind.routing.add(o);
        }
        cases.push(CaseReport {
            query: case.query.clone(),
            kind: case.kind.clone(),
            score: router.score(&case.query, embedder, &suite.entry)?,
            program,
            extraction,
            routing,
        });
    }
    let mut outside = Vec::new();
    for query in &suite.outside {
        let rejection = match router.route(query, embedder, extractor, solver)? {
            Routed::Hit { entry: e, .. } if e == suite.entry => {
                Some("answered by this entry".to_string())
            }
            _ => None,
        };
        rates.rejection.add(&rejection);
        outside.push(OutsideReport {
            query: query.clone(),
            score: router.score(query, embedder, &suite.entry)?,
            rejection,
        });
    }
    let lowest = cases.iter().filter_map(|c| c.score).reduce(f32::min);
    let highest = outside.iter().filter_map(|o| o.score).reduce(f32::max);
    let separation = lowest.zip(highest).map(|(l, h)| Separation {
        lowest_inside: l,
        highest_outside: h,
    });
    let mut reasons = Vec::new();
    if suite.cases.is_empty() {
        reasons.push("no cases".to_string());
    }
    for (name, rate, least) in [
        ("program", rates.program, policy.program),
        ("extraction", rates.extraction, policy.extraction),
        ("routing", rates.routing, policy.routing),
        ("rejection", rates.rejection, policy.rejection),
    ] {
        if let Some(v) = rate.value()
            && v < least
        {
            reasons.push(format!(
                "{name}: {}/{} passed, under {least}",
                rate.passed, rate.run
            ));
        }
    }
    Ok(Report {
        entry: suite.entry.clone(),
        accepted: reasons.is_empty(),
        reasons,
        rates,
        by_kind,
        separation,
        cases,
        outside,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{BagOfWords, answering, entries};
    use crate::{Entry, RouterConfig};

    fn router() -> CacheRouter {
        let mut r = CacheRouter::new(RouterConfig {
            min_score: 0.5,
            candidates: 1,
            extract_options: json!({"max_tokens": 48}),
            ..RouterConfig::default()
        });
        for e in entries() {
            r.add(e, &mut BagOfWords).unwrap();
        }
        r
    }

    /// Lehr's rule: about 16/d² participants per group at 80% power.
    fn sample_size(entry: &Entry, p: &Value) -> Result<Value> {
        anyhow::ensure!(entry.program == "sample_size", "not this program");
        let d = p["d"].as_f64().unwrap();
        Ok(json!({"n": (16.0 / (d * d)).ceil()}))
    }

    const Q1: &str = "how many participants for effect size 0.5 at power 0.8";
    const Q2: &str = "participants needed at power 0.8 for an effect size of 0.5";
    const Q3: &str = "how many participants for effect size 0.25 at power 0.8";

    fn suite() -> Suite {
        serde_json::from_value(json!({
            "entry": "stats.sample_size",
            "cases": [
                {"query": Q1, "params": {"d": 0.5, "power": 0.8}, "answer": {"n": 64}},
                {"query": Q2, "kind": "phrasal", "params": {"d": 0.5, "power": 0.8}, "answer": {"n": 64}},
                {"query": Q3, "kind": "parametric", "params": {"d": 0.25, "power": 0.8}, "answer": {"n": 256}}
            ],
            "outside": ["convert 5 km to mi", "write a poem about autumn"]
        }))
        .unwrap()
    }

    fn extractor() -> Box<dyn Model> {
        answering(&[
            ("participants", Q1, r#"{"d": 0.5, "power": 0.8}"#),
            ("participants", Q2, r#"{"d": 0.5, "power": 0.8}"#),
            ("participants", Q3, r#"{"d": 0.25, "power": 0.8}"#),
        ])
    }

    #[test]
    fn a_sound_entry_is_accepted() {
        let r = router();
        let mut lm = extractor();
        let rep = verify(
            &r,
            &suite(),
            &mut BagOfWords,
            lm.as_mut(),
            &mut sample_size,
            &Policy::default(),
        )
        .unwrap();
        assert!(rep.accepted, "{:?}", rep.reasons);
        assert_eq!(rep.rates.program, Rate { passed: 3, run: 3 });
        assert_eq!(rep.rates.extraction, Rate { passed: 3, run: 3 });
        assert_eq!(rep.rates.routing, Rate { passed: 3, run: 3 });
        assert_eq!(rep.rates.rejection, Rate { passed: 2, run: 2 });
        assert_eq!(rep.by_kind["phrasal"].routing.value(), Some(1.0));
        let sep = rep.separation.unwrap();
        assert!(sep.separable(), "{sep:?}");
        let m = sep.suggested_min_score().unwrap();
        assert!(sep.highest_outside < m && m < sep.lowest_inside);
    }

    #[test]
    fn a_program_bug_is_caught_before_routing_hides_it() {
        let r = router();
        let mut lm = extractor();
        // Off by one at small effects only.
        let mut buggy = |e: &Entry, p: &Value| -> Result<Value> {
            let mut v = sample_size(e, p)?;
            if p["d"].as_f64() < Some(0.3) {
                v["n"] = json!(v["n"].as_f64().unwrap() + 1.0);
            }
            Ok(v)
        };
        let rep = verify(
            &r,
            &suite(),
            &mut BagOfWords,
            lm.as_mut(),
            &mut buggy,
            &Policy::default(),
        )
        .unwrap();
        assert!(!rep.accepted);
        assert_eq!(rep.rates.program, Rate { passed: 2, run: 3 });
        assert_eq!(rep.cases[2].program, Some(Some("$.n: 257, not 256".into())));
        assert!(
            rep.reasons[0].starts_with("program: 2/3"),
            "{:?}",
            rep.reasons
        );
    }

    /// The extractor reads the reworded query's effect size wrong: the
    /// phrasal kind fails extraction and routing, and the rate falls under
    /// the policy's.
    #[test]
    fn a_misread_rewording_fails_extraction() {
        let r = router();
        let mut lm = answering(&[
            ("participants", Q1, r#"{"d": 0.5, "power": 0.8}"#),
            ("participants", Q2, r#"{"d": 0.8, "power": 0.5}"#),
            ("participants", Q3, r#"{"d": 0.25, "power": 0.8}"#),
        ]);
        let rep = verify(
            &r,
            &suite(),
            &mut BagOfWords,
            lm.as_mut(),
            &mut sample_size,
            &Policy::default(),
        )
        .unwrap();
        assert!(!rep.accepted);
        assert_eq!(
            rep.by_kind["phrasal"].extraction,
            Rate { passed: 0, run: 1 }
        );
        assert_eq!(
            rep.by_kind["original"].extraction,
            Rate { passed: 1, run: 1 }
        );
        assert_eq!(
            rep.cases[1].extraction[0].as_deref(),
            Some("$.d: 0.8, not 0.5")
        );
        assert_eq!(rep.cases[1].routing, Some(Some("$.n: 25, not 64".into())));
        assert_eq!(rep.reasons.len(), 2, "{:?}", rep.reasons);
    }

    /// An outside query close enough to clear the bar is answered by the
    /// entry: rejection fails. The bar was set too low, not the embedding:
    /// every class query still scores above it, and the suggested bar turns
    /// it away.
    #[test]
    fn a_false_hit_outside_the_class_rejects_the_entry() {
        let r = router();
        // Its numbers in it: a grounded false hit.
        let near = "how many participants for effect size 1 at power 0.8 in a rat study";
        let mut s = suite();
        s.outside.push(near.into());
        let mut lm = answering(&[
            ("participants", Q1, r#"{"d": 0.5, "power": 0.8}"#),
            ("participants", Q2, r#"{"d": 0.5, "power": 0.8}"#),
            ("participants", Q3, r#"{"d": 0.25, "power": 0.8}"#),
            ("participants", near, r#"{"d": 1, "power": 0.8}"#),
        ]);
        let rep = verify(
            &r,
            &s,
            &mut BagOfWords,
            lm.as_mut(),
            &mut sample_size,
            &Policy::default(),
        )
        .unwrap();
        assert!(!rep.accepted);
        assert_eq!(rep.rates.rejection, Rate { passed: 2, run: 3 });
        assert_eq!(
            rep.outside[2].rejection.as_deref(),
            Some("answered by this entry")
        );
        let sep = rep.separation.unwrap();
        assert!(sep.separable(), "{sep:?}");
        assert!(sep.suggested_min_score().unwrap() > r.config().min_score);
    }

    #[test]
    fn tolerance_compares_structurally() {
        let t = Tolerance {
            abs: 0.0,
            rel: 1e-3,
        };
        assert_eq!(t.differs(&json!({"n": 64.03}), &json!({"n": 64})), None);
        assert_eq!(
            t.differs(&json!({"n": 64.1}), &json!({"n": 64})),
            Some("$.n: 64.1, not 64".into())
        );
        assert_eq!(
            t.differs(&json!({"a": [1, 2]}), &json!({"a": [1, 2, 3]})),
            Some("$.a: 2 items, not 3".into())
        );
        assert_eq!(
            t.differs(&json!({"a": 1, "b": 2}), &json!({"a": 1})),
            Some("$: unexpected `b`".into())
        );
        assert_eq!(
            t.differs(&json!(["x"]), &json!(["y"])),
            Some(r#"$[0]: "x", not "y""#.into())
        );
    }

    #[test]
    fn suites_read_from_json_and_name_their_entry() {
        let s = suite();
        assert_eq!(s.cases[0].kind, "original");
        let mut missing = s.clone();
        missing.entry = "no.such".into();
        let mut lm = extractor();
        let e = verify(
            &router(),
            &missing,
            &mut BagOfWords,
            lm.as_mut(),
            &mut sample_size,
            &Policy::default(),
        )
        .unwrap_err();
        assert!(e.to_string().contains("no.such"));
    }
}
