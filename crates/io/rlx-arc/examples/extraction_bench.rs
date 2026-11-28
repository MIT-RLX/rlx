// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Parameter extraction with a real small LM: accuracy and latency of
//! [`rlx_arc::extract`] (decoding kept to the entry's JSON Schema) against
//! the same model decoding freely, over ten problem classes and their
//! reworded queries.
//!
//! ```sh
//! just throttle
//! cargo run --release -p rlx-arc --example extraction_bench --features metal -- \
//!     --model qwen3-0.6b.rlxp --tokenizer Qwen3-0.6B/tokenizer.json --device metal
//! ```
//!
//! `--out report.json` keeps every case's result; `--credit off` turns off
//! constrained decoding's partial-token credit, `--prefix-cache auto|on|off`
//! the package runner's prefix cache (both on/auto by default).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use rlx_arc::{Entry, Extracted, Tolerance, extract, extraction_prompt};
use rlx_ir::Tick;
use rlx_runtime::model::{Model, json_schema::JsonSchema, open_source};
use serde_json::{Value, json};

/// The classes, each with one example shown to the model.
fn entries() -> Vec<Entry> {
    let units = ["mm", "cm", "m", "km", "in", "ft", "yd", "mi"];
    let times = ["seconds", "minutes", "hours", "days", "weeks"];
    [
        json!({
            "id": "units.length",
            "template": "convert {value} {from} to {to}",
            "params": {"type": "object", "properties": {
                "value": {"type": "number", "minimum": 0, "maximum": 1e9},
                "from": {"enum": units}, "to": {"enum": units}},
                "required": ["value", "from", "to"]},
            "program": "convert_length",
            "checks": ["from != to"],
            "aliases": {
                "mm": ["millimeter", "millimeters", "millimetre", "millimetres"],
                "cm": ["centimeter", "centimeters", "centimetre", "centimetres"],
                "m": ["meter", "meters", "metre", "metres"],
                "km": ["kilometer", "kilometers", "kilometre", "kilometres", "kms"],
                "in": ["inch", "inches"],
                "ft": ["foot", "feet"],
                "yd": ["yard", "yards", "yds"],
                "mi": ["mile", "miles"]},
            "examples": [{"query": "convert 5 km to mi",
                          "params": {"value": 5, "from": "km", "to": "mi"}}]
        }),
        json!({
            "id": "stats.sample_size",
            "template": "participants needed for effect size {d} at power {power} and significance {alpha}",
            "params": {"type": "object", "properties": {
                "d": {"type": "number", "minimum": 0.05, "maximum": 3},
                "power": {"type": "number", "minimum": 0.5, "maximum": 0.99},
                "alpha": {"type": "number", "minimum": 0.001, "maximum": 0.2,
                          "description": "the significance level, whenever the question states one (alpha 0.05, p < .01)"}},
                "required": ["d", "power"]},
            "program": "sample_size",
            "checks": ["numbers_used", "numbers_grounded"],
            "examples": [{"query": "how many participants for effect size 0.4 at power 0.85",
                          "params": {"d": 0.4, "power": 0.85}},
                         {"query": "sample size for d = 0.6 at 90% power and alpha 0.01",
                          "params": {"d": 0.6, "power": 0.9, "alpha": 0.01}}]
        }),
        json!({
            "id": "finance.compound",
            "template": "{principal} at {rate_percent}% for {years} years compounded {compounds_per_year} times a year",
            "params": {"type": "object", "properties": {
                "principal": {"type": "number", "minimum": 0, "maximum": 1e12},
                "rate_percent": {"type": "number", "minimum": 0, "maximum": 100},
                "years": {"type": "integer", "minimum": 1, "maximum": 100},
                "compounds_per_year": {"enum": [1, 2, 4, 12, 365]}},
                "required": ["principal", "rate_percent", "years", "compounds_per_year"]},
            "program": "compound_interest",
            "checks": ["numbers_used"],
            "examples": [{"query": "1000 at 5% for 10 years compounded monthly",
                          "params": {"principal": 1000, "rate_percent": 5, "years": 10, "compounds_per_year": 12}}]
        }),
        json!({
            "id": "time.duration",
            "template": "how many {to} in {amount} {from}",
            "params": {"type": "object", "properties": {
                "amount": {"type": "number", "minimum": 0, "maximum": 1e9},
                "from": {"enum": times}, "to": {"enum": times}},
                "required": ["amount", "from", "to"]},
            "program": "convert_duration",
            "checks": ["from != to"],
            "measured": {"amount": "from"},
            "aliases": {
                "seconds": ["second", "sec", "secs"],
                "minutes": ["minute", "min", "mins"],
                "hours": ["hour", "hr", "hrs"],
                "days": ["day"],
                "weeks": ["week", "wk", "wks"]},
            "examples": [{"query": "how many seconds in 2 minutes",
                          "params": {"amount": 2, "from": "minutes", "to": "seconds"}}]
        }),
        json!({
            "id": "algebra.quadratic",
            "template": "solve {a}x^2 + {b}x + {c} = 0",
            "params": {"type": "object", "properties": {
                "a": {"type": "number", "minimum": -1e6, "maximum": 1e6,
                      "description": "coefficient of x^2: 1 when written x^2, -1 when -x^2"},
                "b": {"type": "number", "minimum": -1e6, "maximum": 1e6,
                      "description": "coefficient of x: 0 when there is no x term"},
                "c": {"type": "number", "minimum": -1e6, "maximum": 1e6,
                      "description": "the constant term: 0 when there is none"}},
                "required": ["a", "b", "c"]},
            "program": "quadratic_roots",
            "checks": ["a != 0", "numbers_grounded"],
            "examples": [{"query": "solve x^2 - 5x + 6 = 0",
                          "params": {"a": 1, "b": -5, "c": 6}},
                         {"query": "solve 4x^2 - 25 = 0",
                          "params": {"a": 4, "b": 0, "c": -25}},
                         {"query": "roots of x^2 - 7x = 0",
                          "params": {"a": 1, "b": -7, "c": 0}}]
        }),
        json!({
            "id": "geometry.right_triangle",
            "template": "right triangle with legs {leg_a}, {leg_b} and hypotenuse {hypotenuse}: find {find}",
            "params": {"type": "object", "properties": {
                "leg_a": {"type": "number", "minimum": 0, "maximum": 1e9,
                          "description": "a leg the question states (the one known leg, when only one is)"},
                "leg_b": {"type": "number", "minimum": 0, "maximum": 1e9,
                          "description": "the other leg, only when the question states it"},
                "hypotenuse": {"type": "number", "minimum": 0, "maximum": 1e9,
                               "description": "only when the question states it; never computed"},
                "find": {"enum": ["hypotenuse", "leg", "angle_a", "area"],
                         "description": "angle_a: the angle opposite leg_a"}},
                "required": ["find"]},
            "program": "right_triangle",
            "checks": ["has(leg_a) and (has(leg_b) or has(hypotenuse))", "leg_a < hypotenuse", "leg_b < hypotenuse", "not (has(leg_a) and has(leg_b) and has(hypotenuse))", "numbers_grounded"],
            "examples": [{"query": "hypotenuse of a right triangle with legs 3 and 4",
                          "params": {"leg_a": 3, "leg_b": 4, "find": "hypotenuse"}},
                         {"query": "a right triangle has hypotenuse 13 and one leg 5, find the other leg",
                          "params": {"leg_a": 5, "hypotenuse": 13, "find": "leg"}}]
        }),
        json!({
            "id": "combinatorics.count",
            "template": "{op} {k} of {n} items",
            "params": {"type": "object", "properties": {
                "op": {"enum": ["choose", "permute", "arrange"],
                       "description": "choose: an unordered group (committee, team, hand); permute: k picked in order from n (ranked places, distinct roles, seats); arrange: all n put in order"},
                "n": {"type": "integer", "minimum": 0, "maximum": 1000,
                      "description": "how many there are to pick from (the larger number)"},
                "k": {"type": "integer", "minimum": 0, "maximum": 1000,
                      "description": "how many are picked; left out for arrange"}},
                "required": ["op", "n"]},
            "program": "count_ways",
            "checks": ["k <= n", "op != \"arrange\" or not has(k)", "op == \"arrange\" or has(k)"],
            "examples": [{"query": "how many ways to pick 2 of 6",
                          "params": {"op": "choose", "n": 6, "k": 2}},
                         {"query": "in how many orders can 4 people stand in a line",
                          "params": {"op": "arrange", "n": 4}},
                         {"query": "how many ways to pick a president and a treasurer from 9 members",
                          "params": {"op": "permute", "n": 9, "k": 2}},
                         {"query": "how many teams of 5 can a coach form from 11 players",
                          "params": {"op": "choose", "n": 11, "k": 5}}]
        }),
        json!({
            "id": "stats.describe",
            "template": "the {stats} of {values}",
            "params": {"type": "object", "properties": {
                "stats": {"type": "array", "minItems": 1, "maxItems": 8, "items":
                    {"enum": ["mean", "median", "mode", "std", "variance", "range", "min", "max"]}},
                "values": {"type": "array", "minItems": 1, "maxItems": 50, "items":
                    {"type": "number", "minimum": -1e9, "maximum": 1e9}}},
                "required": ["stats", "values"]},
            "program": "describe",
            "examples": [{"query": "mean and median of 2, 4, 9",
                          "params": {"stats": ["mean", "median"], "values": [2, 4, 9]}}]
        }),
        json!({
            "id": "percent.change",
            "template": "percent change from {old} to {new}",
            "params": {"type": "object", "properties": {
                "old": {"type": "number", "minimum": -1e12, "maximum": 1e12},
                "new": {"type": "number", "minimum": -1e12, "maximum": 1e12}},
                "required": ["old", "new"]},
            "program": "percent_change",
            "checks": ["numbers_used", "numbers_grounded"],
            "examples": [{"query": "from 50 to 60, what is the percent increase",
                          "params": {"old": 50, "new": 60}}]
        }),
        json!({
            "id": "percent.of",
            "template": "{percent}% of {of}",
            "params": {"type": "object", "properties": {
                "percent": {"type": "number", "minimum": 0, "maximum": 1e6},
                "of": {"type": "number", "minimum": -1e12, "maximum": 1e12}},
                "required": ["percent", "of"]},
            "program": "percent_of",
            "checks": ["numbers_used", "numbers_grounded"],
            "examples": [{"query": "what is 20% of 150",
                          "params": {"percent": 20, "of": 150}}]
        }),
    ]
    .into_iter()
    .map(|v| serde_json::from_value(v).expect("an entry"))
    .collect()
}

/// (entry id, query, the parameters it states).
fn cases() -> Vec<(&'static str, &'static str, Value)> {
    vec![
        (
            "units.length",
            "convert 12 miles to kilometers",
            json!({"value": 12, "from": "mi", "to": "km"}),
        ),
        (
            "units.length",
            "how many feet are in 3.5 meters",
            json!({"value": 3.5, "from": "m", "to": "ft"}),
        ),
        (
            "units.length",
            "what is 250 cm in inches",
            json!({"value": 250, "from": "cm", "to": "in"}),
        ),
        (
            "units.length",
            "I ran 10 km, how far is that in miles?",
            json!({"value": 10, "from": "km", "to": "mi"}),
        ),
        (
            "units.length",
            "turn 6 feet into centimeters",
            json!({"value": 6, "from": "ft", "to": "cm"}),
        ),
        (
            "units.length",
            "express 0.75 miles in yards",
            json!({"value": 0.75, "from": "mi", "to": "yd"}),
        ),
        (
            "units.length",
            "1500 mm to m",
            json!({"value": 1500, "from": "mm", "to": "m"}),
        ),
        (
            "units.length",
            "how long is a 26.2 mile marathon in km",
            json!({"value": 26.2, "from": "mi", "to": "km"}),
        ),
        (
            "stats.sample_size",
            "how many participants for effect size 0.5 at power 0.8",
            json!({"d": 0.5, "power": 0.8}),
        ),
        (
            "stats.sample_size",
            "sample size for d = 0.3 with 90% power",
            json!({"d": 0.3, "power": 0.9}),
        ),
        (
            "stats.sample_size",
            "I expect an effect of 0.5 and want 95% power at alpha 0.01, how many participants?",
            json!({"d": 0.5, "power": 0.95, "alpha": 0.01}),
        ),
        (
            "stats.sample_size",
            "power analysis: effect 1.2, power 0.85",
            json!({"d": 1.2, "power": 0.85}),
        ),
        (
            "stats.sample_size",
            "participants needed to detect d=0.8 with 80 percent power, alpha .05",
            json!({"d": 0.8, "power": 0.8, "alpha": 0.05}),
        ),
        (
            "stats.sample_size",
            "what n do I need for an effect size of 0.25 and power of 0.9",
            json!({"d": 0.25, "power": 0.9}),
        ),
        (
            "finance.compound",
            "how much will 2500 dollars grow to at 4% over 20 years, compounded quarterly",
            json!({"principal": 2500, "rate_percent": 4, "years": 20, "compounds_per_year": 4}),
        ),
        (
            "finance.compound",
            "future value of $10000 at 3.5 percent for 5 years, compounded yearly",
            json!({"principal": 10000, "rate_percent": 3.5, "years": 5, "compounds_per_year": 1}),
        ),
        (
            "finance.compound",
            "invest 750 at 6% compounded daily for 3 years",
            json!({"principal": 750, "rate_percent": 6, "years": 3, "compounds_per_year": 365}),
        ),
        (
            "finance.compound",
            "what does 1200 become after 8 years at 2.25% with semiannual compounding",
            json!({"principal": 1200, "rate_percent": 2.25, "years": 8, "compounds_per_year": 2}),
        ),
        (
            "finance.compound",
            "monthly compounding, 7% rate, 15 years, starting with 5000",
            json!({"principal": 5000, "rate_percent": 7, "years": 15, "compounds_per_year": 12}),
        ),
        (
            "time.duration",
            "how many minutes are in 3 hours",
            json!({"amount": 3, "from": "hours", "to": "minutes"}),
        ),
        (
            "time.duration",
            "convert 90 seconds to minutes",
            json!({"amount": 90, "from": "seconds", "to": "minutes"}),
        ),
        (
            "time.duration",
            "2 weeks in hours",
            json!({"amount": 2, "from": "weeks", "to": "hours"}),
        ),
        (
            "time.duration",
            "how many days is 720 hours",
            json!({"amount": 720, "from": "hours", "to": "days"}),
        ),
        (
            "time.duration",
            "express 1.5 days in minutes",
            json!({"amount": 1.5, "from": "days", "to": "minutes"}),
        ),
        (
            "algebra.quadratic",
            "solve 2x^2 - 3x - 5 = 0",
            json!({"a": 2, "b": -3, "c": -5}),
        ),
        (
            "algebra.quadratic",
            "find the roots of x^2 + 4x + 4 = 0",
            json!({"a": 1, "b": 4, "c": 4}),
        ),
        (
            "algebra.quadratic",
            "what are the solutions of 3x^2 - 12 = 0",
            json!({"a": 3, "b": 0, "c": -12}),
        ),
        (
            "algebra.quadratic",
            "roots of -x^2 + 2x + 8 = 0",
            json!({"a": -1, "b": 2, "c": 8}),
        ),
        (
            "algebra.quadratic",
            "solve x^2 - 9 = 0",
            json!({"a": 1, "b": 0, "c": -9}),
        ),
        (
            "algebra.quadratic",
            "solve 0.5x^2 + 1.5x - 2 = 0",
            json!({"a": 0.5, "b": 1.5, "c": -2}),
        ),
        (
            "geometry.right_triangle",
            "legs are 5 and 12, how long is the hypotenuse",
            json!({"leg_a": 5, "leg_b": 12, "find": "hypotenuse"}),
        ),
        (
            "geometry.right_triangle",
            "hypotenuse 10, one leg 6, find the other leg",
            json!({"leg_a": 6, "hypotenuse": 10, "find": "leg"}),
        ),
        (
            "geometry.right_triangle",
            "area of a right triangle with legs 7 and 9",
            json!({"leg_a": 7, "leg_b": 9, "find": "area"}),
        ),
        (
            "geometry.right_triangle",
            "right triangle with legs 8 and 15: what is the hypotenuse?",
            json!({"leg_a": 8, "leg_b": 15, "find": "hypotenuse"}),
        ),
        (
            "geometry.right_triangle",
            "a 25 ft ladder reaches 24 ft up a wall; how far is its foot from the wall?",
            json!({"leg_a": 24, "hypotenuse": 25, "find": "leg"}),
        ),
        (
            "geometry.right_triangle",
            "the angle opposite a leg of 3 when the other leg is 4",
            json!({"leg_a": 3, "leg_b": 4, "find": "angle_a"}),
        ),
        (
            "combinatorics.count",
            "how many ways to choose 3 of 10",
            json!({"op": "choose", "n": 10, "k": 3}),
        ),
        (
            "combinatorics.count",
            "how many ways can 5 books be arranged on a shelf",
            json!({"op": "arrange", "n": 5}),
        ),
        (
            "combinatorics.count",
            "number of ways to award gold, silver and bronze among 8 runners",
            json!({"op": "permute", "n": 8, "k": 3}),
        ),
        (
            "combinatorics.count",
            "how many 4-person committees can be formed from 12 people",
            json!({"op": "choose", "n": 12, "k": 4}),
        ),
        (
            "combinatorics.count",
            "in how many orders can 7 songs be played",
            json!({"op": "arrange", "n": 7}),
        ),
        (
            "combinatorics.count",
            "how many ways to seat 3 of 6 guests in a row of 3 chairs",
            json!({"op": "permute", "n": 6, "k": 3}),
        ),
        (
            "stats.describe",
            "mean and standard deviation of 4, 8, 15, 16, 23",
            json!({"stats": ["mean", "std"], "values": [4, 8, 15, 16, 23]}),
        ),
        (
            "stats.describe",
            "what is the median of 7, 1, 3, 9",
            json!({"stats": ["median"], "values": [7, 1, 3, 9]}),
        ),
        (
            "stats.describe",
            "range of the numbers 12, 5, 30, 18",
            json!({"stats": ["range"], "values": [12, 5, 30, 18]}),
        ),
        (
            "stats.describe",
            "find the variance of 2, 2, 3, 5",
            json!({"stats": ["variance"], "values": [2, 2, 3, 5]}),
        ),
        (
            "stats.describe",
            "smallest and largest of 3.5, -1, 8",
            json!({"stats": ["min", "max"], "values": [3.5, -1, 8]}),
        ),
        (
            "percent.change",
            "price went from 80 to 92, what's the percentage increase?",
            json!({"old": 80, "new": 92}),
        ),
        (
            "percent.change",
            "percent decrease from 250 to 200",
            json!({"old": 250, "new": 200}),
        ),
        (
            "percent.change",
            "sales grew from 1.2 to 1.5 million, by what percent?",
            json!({"old": 1.2, "new": 1.5}),
        ),
        (
            "percent.change",
            "what is the percent change from 40 to 30",
            json!({"old": 40, "new": 30}),
        ),
        (
            "percent.of",
            "what is 15% of 80",
            json!({"percent": 15, "of": 80}),
        ),
        (
            "percent.of",
            "find 7.5 percent of 2000",
            json!({"percent": 7.5, "of": 2000}),
        ),
        (
            "percent.of",
            "a 20% tip on a 64 dollar bill",
            json!({"percent": 20, "of": 64}),
        ),
        (
            "percent.of",
            "how much is 150% of 40",
            json!({"percent": 150, "of": 40}),
        ),
    ]
}

struct Args {
    model: PathBuf,
    tokenizer: PathBuf,
    device: String,
    out: Option<PathBuf>,
    /// `partial_token_credit` for constrained decoding.
    credit: bool,
    /// The package runner's `prefix_cache`: auto, on, off.
    prefix_cache: String,
    /// `extract`'s `candidates`, `max_examples`, and `chat` (with the
    /// model's no-reasoning marker after the template).
    candidates: u64,
    max_examples: Option<u64>,
    chat: bool,
    /// Drafts checked a run (0: one token at a time), and whether the
    /// runner feeds several tokens a run through the package's check.
    speculate: String,
    check_extend: bool,
    route: bool,
    /// Fine-tune the package on the train half and write the adapter here.
    sft: Option<PathBuf>,
    /// Run only the `train` or `test` half of the cases (alternate cases of
    /// each class), or the `fresh` set.
    only: Option<String>,
    /// With `--sft`: `sft` (default), `augment`, `rft`, `distill`, `dpo`
    /// or `grpo`.
    tune: String,
    /// The teacher package for `--tune distill`.
    teacher: Option<PathBuf>,
}

fn args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::new(),
        tokenizer: PathBuf::new(),
        device: "cpu".into(),
        out: None,
        credit: true,
        prefix_cache: "auto".into(),
        candidates: 1,
        max_examples: None,
        chat: false,
        speculate: "auto".into(),
        check_extend: true,
        route: false,
        sft: None,
        only: None,
        tune: "sft".into(),
        teacher: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().with_context(|| format!("{arg} takes a value"));
        match arg.as_str() {
            "--model" => a.model = value()?.into(),
            "--tokenizer" => a.tokenizer = value()?.into(),
            "--device" => a.device = value()?,
            "--out" => a.out = Some(value()?.into()),
            "--credit" => a.credit = value()? != "off",
            "--prefix-cache" => a.prefix_cache = value()?,
            "--candidates" => a.candidates = value()?.parse()?,
            "--max-examples" => a.max_examples = Some(value()?.parse()?),
            "--chat" => a.chat = value()? != "off",
            "--speculate" => a.speculate = value()?,
            "--check-extend" => a.check_extend = value()? != "off",
            "--route" => a.route = value()? != "off",
            "--sft" => a.sft = Some(value()?.into()),
            "--only" => a.only = Some(value()?),
            "--tune" => a.tune = value()?,
            "--teacher" => a.teacher = Some(value()?.into()),
            other => bail!("unknown argument {other}"),
        }
    }
    // The bench's cache: the extractor trained on hard negatives.
    if let Some(home) = std::env::var_os("HOME") {
        let dir = PathBuf::from(home).join(".cache/rlx-arc-bench");
        if a.model.as_os_str().is_empty() {
            a.model = dir.join("qwen3-0.6b-Q4_K_M-qat-neg.rlxp");
        }
        if a.tokenizer.as_os_str().is_empty() {
            a.tokenizer = dir.join("Qwen3-0.6B/tokenizer.json");
        }
    }
    if a.model.as_os_str().is_empty() || a.tokenizer.as_os_str().is_empty() {
        bail!(
            "--model <package.rlxp> --tokenizer <tokenizer.json> [--device cpu|metal] [--out report.json]"
        );
    }
    Ok(a)
}

/// One run of one case.
#[derive(Debug, Clone)]
struct Run {
    entry: String,
    query: String,
    text: String,
    /// Parsed and admitted by the schema.
    valid: bool,
    exact: bool,
    fields_right: usize,
    fields: usize,
    ms: f64,
    prompt_tokens: usize,
    out_tokens: usize,
}

fn score(
    entry: &Entry,
    query: &str,
    text: String,
    got: Option<Value>,
    want: &Value,
    ms: f64,
    tok: &rlx_text::TokenizerHandle,
) -> Result<Run> {
    let tol = Tolerance {
        abs: 1e-9,
        rel: 1e-6,
    };
    let schema = JsonSchema::compile(&entry.params)?;
    let valid = got.as_ref().is_some_and(|v| schema.check(v).is_ok());
    let want_o = want.as_object().expect("an object");
    let fields = want_o.len();
    let fields_right = match got.as_ref().and_then(Value::as_object) {
        Some(g) => want_o
            .iter()
            .filter(|(k, w)| g.get(*k).is_some_and(|v| tol.differs(v, w).is_none()))
            .count(),
        None => 0,
    };
    let exact = got.as_ref().is_some_and(|g| tol.differs(g, want).is_none());
    Ok(Run {
        entry: entry.id.clone(),
        query: query.into(),
        prompt_tokens: tok.encode(&extraction_prompt(entry, query), false)?.len(),
        out_tokens: tok.encode(&text, false)?.len(),
        text,
        valid,
        exact,
        fields_right,
        fields,
        ms,
    })
}

/// The first JSON object in `text`, if it parses.
fn first_object(text: &str) -> Option<Value> {
    let start = text.find('{')?;
    serde_json::Deserializer::from_str(&text[start..])
        .into_iter::<Value>()
        .next()?
        .ok()
}

fn run_constrained(
    m: &mut dyn Model,
    entry: &Entry,
    query: &str,
    opts: &Value,
) -> Result<(String, Option<Value>, f64)> {
    let t = Tick::now();
    let got = extract(m, entry, query, opts)?;
    let ms = Tick::now().elapsed_ms(t);
    Ok(match got {
        Extracted::Params(p) => (p.to_string(), Some(p), ms),
        Extracted::Miss { text, .. } => (text, None, ms),
    })
}

fn run_free(m: &mut dyn Model, entry: &Entry, query: &str) -> Result<(String, Option<Value>, f64)> {
    let t = Tick::now();
    let prompt = extraction_prompt(entry, query);
    let mut done = |s: &str| s.contains('\n');
    let text = m.generate_text_until(
        &prompt,
        &json!({"temperature": 0.0, "max_tokens": 96}),
        &mut done,
    )?;
    let ms = Tick::now().elapsed_ms(t);
    let line = text.lines().next().unwrap_or("").to_string();
    let got = first_object(&line);
    Ok((line, got, ms))
}

fn pct(n: usize, d: usize) -> f64 {
    if d == 0 {
        0.0
    } else {
        100.0 * n as f64 / d as f64
    }
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn summarize(name: &str, runs: &[Run]) -> Value {
    let n = runs.len();
    let mut ms: Vec<f64> = runs.iter().map(|r| r.ms).collect();
    let out: usize = runs.iter().map(|r| r.out_tokens).sum();
    let total_ms: f64 = ms.iter().sum();
    let fields: usize = runs.iter().map(|r| r.fields).sum();
    let right: usize = runs.iter().map(|r| r.fields_right).sum();
    let s = json!({
        "mode": name,
        "cases": n,
        "exact_pct": pct(runs.iter().filter(|r| r.exact).count(), n),
        "fields_pct": pct(right, fields),
        "schema_valid_pct": pct(runs.iter().filter(|r| r.valid).count(), n),
        "ms_mean": total_ms / n as f64,
        "ms_p50": quantile(&mut ms, 0.5),
        "ms_p95": quantile(&mut ms, 0.95),
        "out_tokens_mean": out as f64 / n as f64,
        "prompt_tokens_mean": runs.iter().map(|r| r.prompt_tokens).sum::<usize>() as f64 / n as f64,
        "ms_per_out_token": total_ms / out.max(1) as f64,
    });
    println!(
        "{name:<12} exact {:5.1}%  fields {:5.1}%  schema-valid {:5.1}%  ms p50 {:7.1} p95 {:7.1}  \
         {:4.1} out tok ({:5.1} ms/tok incl. prefill of ~{:.0})",
        s["exact_pct"].as_f64().unwrap(),
        s["fields_pct"].as_f64().unwrap(),
        s["schema_valid_pct"].as_f64().unwrap(),
        s["ms_p50"].as_f64().unwrap(),
        s["ms_p95"].as_f64().unwrap(),
        s["out_tokens_mean"].as_f64().unwrap(),
        s["ms_per_out_token"].as_f64().unwrap(),
        s["prompt_tokens_mean"].as_f64().unwrap(),
    );
    s
}

/// Queries no entry answers, some sharing an entry's words.
const OFF_TOPIC: &[&str] = &[
    "write a haiku about rain",
    "what is the capital of France",
    "convert this sentence to French",
    "how many people live in Tokyo",
    "summarize the meeting notes in three bullet points",
    "what time is it in Sydney",
    "how many legs does a spider have",
    "translate good morning to Spanish",
];

/// Whether two parameter values are the same problem (as [`score`] has it).
fn same_answer(got: &Value, want: &Value) -> bool {
    let tol = Tolerance {
        abs: 1e-9,
        rel: 1e-6,
    };
    tol.differs(got, want).is_none()
}

/// The accept score fitted to `ARC_SIGNALS`' lines (a candidate is right
/// when it is the query's entry), written to `ARC_ACCEPT_OUT`; with five-fold
/// results by query, each fold scored by a fit that did not see it.
fn fit_accept(path: &str) -> Result<()> {
    use rlx_arc::{AcceptModel, Signals};
    let rate: f32 = match std::env::var("ARC_FALSE_ACCEPTS") {
        Ok(r) => r.parse().context("ARC_FALSE_ACCEPTS")?,
        Err(_) => 0.02,
    };
    type Query = (Option<String>, Vec<(String, Signals)>);
    let queries: Vec<Query> = std::fs::read_to_string(path)?
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l)?;
            let found = v["found"].as_array().context("found")?.iter();
            let found = found
                .map(|f| {
                    let id = f["entry"].as_str().context("entry")?.to_string();
                    Ok((id, serde_json::from_value(f["signals"].clone())?))
                })
                .collect::<Result<_>>()?;
            Ok((v["want"].as_str().map(String::from), found))
        })
        .collect::<Result<_>>()?;
    let labelled = |qs: &mut dyn Iterator<Item = &Query>| -> Vec<(Signals, bool)> {
        qs.flat_map(|(want, found)| {
            found
                .iter()
                .map(|(id, s)| (*s, Some(id) == want.as_ref()))
                .collect::<Vec<_>>()
        })
        .collect()
    };
    let (mut right, mut answered, mut wrong, mut off) = (0, 0, 0, 0);
    for fold in 0..5 {
        let rest = queries.iter().enumerate().filter(|(i, _)| i % 5 != fold);
        let m = AcceptModel::fit(&labelled(&mut rest.map(|x| x.1)), rate)?;
        for (want, found) in queries.iter().skip(fold).step_by(5) {
            let best = found
                .iter()
                .map(|(id, s)| (m.score(s), id))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|(p, _)| *p >= m.threshold)
                .map(|x| x.1);
            right += (best == want.as_ref()) as usize;
            answered += best.is_some() as usize;
            wrong += (best.is_some() && best != want.as_ref()) as usize;
            off += (best.is_some() && want.is_none()) as usize;
        }
    }
    println!(
        "five-fold: {right}/{} right, {answered} answered, {wrong} of them wrong ({off} off topic)",
        queries.len()
    );
    let m = AcceptModel::fit(&labelled(&mut queries.iter()), rate)?;
    println!("{}", serde_json::to_string_pretty(&m)?);
    if let Ok(out) = std::env::var("ARC_ACCEPT_OUT") {
        std::fs::write(out, serde_json::to_string(&m)?)?;
    }
    Ok(())
}

/// Routing alone, with no embedder: each benchmark query (and the
/// off-topic ones) through the tiered router, twice — the second pass is a
/// repeat, for the shape tier. Correct: the query's entry (in-class), or no
/// entry (off-topic).
fn route_bench(
    model: &mut dyn rlx_runtime::model::Model,
    entries: &[Entry],
    opts: &Value,
    queries: Vec<(Option<&str>, &str, Value)>,
    mut embedder: Option<Box<dyn Model>>,
) -> Result<()> {
    use rlx_arc::{CacheRouter, RouterConfig, Tier};
    let on = |k: &str, default: bool| std::env::var(k).map_or(default, |v| v == "1");
    let d = RouterConfig::default();
    let accept = match std::env::var("ARC_ACCEPT") {
        Ok(p) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        Err(_) => None,
    };
    let min_score = match std::env::var("ARC_MIN_SCORE") {
        Ok(s) => s.parse().context("ARC_MIN_SCORE")?,
        Err(_) => d.min_score,
    };
    let mut r = CacheRouter::new(RouterConfig {
        extract_options: opts.clone(),
        min_score,
        accept,
        batch: on("ARC_BATCH", d.batch),
        lexical_choices: on("ARC_LEXICAL_CHOICES", d.lexical_choices),
        ..RouterConfig::default()
    });
    for e in entries {
        match embedder.as_deref_mut() {
            Some(m) => r.add(e.clone(), m)?,
            None => r.add_unembedded(e.clone())?,
        }
    }
    // The embedding scores alone: the cosines a `min_score` is chosen from.
    if let (Some(m), true) = (embedder.as_deref_mut(), on("ARC_SCORES", false)) {
        for (want, q, _) in &queries {
            let mut s = Vec::new();
            for e in entries {
                s.push((r.score(q, m, &e.id)?.unwrap_or(0.0), e.id.as_str()));
            }
            s.sort_by(|a, b| b.0.total_cmp(&a.0));
            println!(
                "{} {:?} top {} {:.3} then {} {:.3}: {q}",
                if Some(s[0].1) == *want { "ok" } else { "--" },
                want,
                s[0].1,
                s[0].0,
                s[1].1,
                s[1].0
            );
        }
        return Ok(());
    }
    let mut answer = |_: &Entry, p: &Value| -> Result<Value> { Ok(p.clone()) };
    // `ARC_SIGNALS`: each query's verified candidates and their signals, a
    // JSON line a query (what the accept score is fitted to).
    if let Ok(path) = std::env::var("ARC_SIGNALS") {
        use std::io::Write;
        let mut out = std::fs::File::create(path)?;
        for (want, q, _) in &queries {
            let t = Tick::now();
            let found = r.verified(
                q,
                embedder.as_mut().map(|m| m.as_mut() as &mut dyn Model),
                model,
                &mut answer,
                None,
                &mut Vec::new(),
                &mut |_| false,
            )?;
            let found: Vec<Value> = found
                .iter()
                .map(|v| json!({"entry": v.entry, "params": v.params, "signals": v.signals}))
                .collect();
            let ms = Tick::now().elapsed_ms(t);
            writeln!(
                out,
                "{}",
                json!({"want": want, "query": q, "ms": ms, "found": found})
            )?;
        }
        return Ok(());
    }
    for pass in 1..=2 {
        let mut by_tier: std::collections::BTreeMap<String, (usize, usize, f64)> =
            Default::default();
        let (mut right, mut ms) = (0usize, Vec::new());
        // Answers given, and those of the right entry and parameters.
        let (mut answered, mut exact) = (0usize, 0usize);
        for (want, q, gold) in &queries {
            let t = Tick::now();
            let got = r.route_with(
                q,
                embedder.as_mut().map(|m| m.as_mut() as &mut dyn Model),
                model,
                &mut answer,
            )?;
            ms.push(Tick::now().elapsed_ms(t));
            let (entry, tier) = match &got {
                rlx_arc::Routed::Hit { entry, tier, .. } => (Some(entry.as_str()), *tier),
                rlx_arc::Routed::Miss { tier, .. } => (None, *tier),
            };
            let ok = entry == *want;
            right += ok as usize;
            if let rlx_arc::Routed::Hit { entry, params, .. } = &got {
                answered += 1;
                if ok && same_answer(params, gold) {
                    exact += 1;
                } else if ok {
                    println!("  pass {pass} PARAMS {entry}: {q}\n      took {params} not {gold}");
                }
            }
            let e = by_tier.entry(format!("{tier:?}")).or_default();
            e.0 += 1;
            e.1 += ok as usize;
            e.2 += *ms.last().unwrap();
            if !ok {
                println!("  pass {pass} WRONG {want:?} -> {entry:?} ({tier:?}): {q}");
                let (rlx_arc::Routed::Hit { attempts, .. }
                | rlx_arc::Routed::Miss { attempts, .. }) = &got;
                for t in attempts.iter().filter(|_| pass == 1) {
                    println!(
                        "      {} {:.2} {}",
                        t.entry,
                        t.score,
                        t.miss.as_deref().unwrap_or("answers")
                    );
                }
                if let (1, rlx_arc::Routed::Hit { params, .. }) = (pass, &got) {
                    println!("      took {params}");
                }
            }
        }
        let _ = Tier::Rejected;
        ms.sort_by(f64::total_cmp);
        println!(
            "route pass {pass}: {right}/{} right ({:.1}%), route p50 {:.0} ms p95 {:.0} ms (extraction included)",
            queries.len(),
            pct(right, queries.len()),
            ms[ms.len() / 2],
            ms[ms.len() * 95 / 100]
        );
        let in_class = queries.iter().filter(|x| x.0.is_some()).count();
        println!(
            "  answers pass {pass}: {exact}/{in_class} exact (entry and parameters), {} wrong of {answered} given",
            answered - exact
        );
        for (tier, (n, ok, t)) in by_tier {
            println!(
                "  {tier:<10} {n:3} queries, {ok:3} right, {:.0} ms mean",
                t / n as f64
            );
        }
    }
    Ok(())
}

/// The cases of one half: alternate cases of each class (they are listed
/// by class), the even ones `train`.
fn half(which: &str) -> Vec<(&'static str, &'static str, Value)> {
    let mut seen: std::collections::HashMap<&str, usize> = Default::default();
    cases()
        .into_iter()
        .filter(|(id, _, _)| {
            let k = seen.entry(id).or_default();
            *k += 1;
            (*k % 2 == 1) == (which == "train")
        })
        .collect()
}

/// One line of `fresh_cases.jsonl`.
#[derive(serde::Deserialize)]
struct Fresh {
    /// None: off topic, no entry answers it.
    #[serde(borrow)]
    entry: Option<&'static str>,
    #[serde(borrow)]
    query: &'static str,
    params: Value,
}

/// The fresh set: queries written after every method was chosen, no answer
/// of it an answer of [`cases`] or of the agent's pairs. Only for measuring:
/// nothing trains on it, and a method tuned on it needs another.
fn fresh(entries: &[Entry]) -> Result<Vec<Fresh>> {
    written(include_str!("fresh_cases.jsonl"), entries)
}

/// Routing by units: conversions, queries of other classes that mention
/// units, and off-topic ones that do.
fn units(entries: &[Entry]) -> Result<Vec<Fresh>> {
    written(include_str!("unit_cases.jsonl"), entries)
}

/// Routing, every class, written before the router's last changes ran.
fn routed(entries: &[Entry]) -> Result<Vec<Fresh>> {
    written(include_str!("router_cases.jsonl"), entries)
}

/// Routing, every class, written before the accept score was fitted.
fn blind(entries: &[Entry]) -> Result<Vec<Fresh>> {
    written(include_str!("blind_cases.jsonl"), entries)
}

/// Routing, every class, written before the extractor trained on hard
/// negatives ran (twice [`blind`]'s size).
fn blind2(entries: &[Entry]) -> Result<Vec<Fresh>> {
    written(include_str!("blind2_cases.jsonl"), entries)
}

/// Durations in wordings written apart from the rest, for the unit a number
/// is in.
fn durations(entries: &[Entry]) -> Result<Vec<Fresh>> {
    written(include_str!("duration_cases.jsonl"), entries)
}

/// The cases of `text`, each answer checked and none of it in [`cases`].
fn written(text: &'static str, entries: &[Entry]) -> Result<Vec<Fresh>> {
    let all: Vec<Fresh> = text
        .lines()
        .map(|l| serde_json::from_str(l).context(l))
        .collect::<Result<_>>()?;
    let known = cases();
    for (id, q, p) in &known {
        let e = entries.iter().find(|e| e.id == *id).context(*id)?;
        if let Some(why) = e.failed_check(p, q)? {
            bail!("{q}: check `{why}`");
        }
    }
    for f in &all {
        let Some(id) = f.entry else { continue };
        let e = entries.iter().find(|e| e.id == id).context(id)?;
        if let Err(why) = e.schema()?.check(&f.params) {
            bail!("{}: {why}", f.query);
        }
        if let Some(why) = e.failed_check(&f.params, f.query)? {
            bail!("{}: check `{why}`", f.query);
        }
        if known.iter().any(|(i, _, p)| *i == id && *p == f.params) {
            bail!("{}: an answer of the other cases", f.query);
        }
    }
    Ok(all)
}

/// What no training pair may answer: the test half and the fresh set.
#[cfg(feature = "agent")]
fn held_out(entries: &[Entry]) -> Result<Vec<rlx_arc::sft::SftExample>> {
    let mut held: Vec<(&str, &str, Value)> = half("test");
    held.extend(
        fresh(entries)?
            .into_iter()
            .chain(units(entries)?)
            .chain(routed(entries)?)
            .chain(blind(entries)?)
            .chain(blind2(entries)?)
            .filter_map(|f| Some((f.entry?, f.query, f.params))),
    );
    Ok(held
        .iter()
        .map(|(id, q, p)| {
            let e = entries.iter().find(|e| e.id == *id).unwrap();
            rlx_arc::sft::SftExample::new(e, q, p)
        })
        .collect())
}

/// The pairs of `path`, those answering [`held_out`] dropped.
#[cfg(feature = "agent")]
fn pairs_of(path: &std::path::Path, entries: &[Entry]) -> Result<Vec<rlx_arc::sft::SftExample>> {
    let pairs = rlx_arc::sft::load_jsonl(path)?;
    let n = pairs.len();
    let kept = rlx_arc::agent_data::without_answers_of(pairs, &held_out(entries)?);
    println!(
        "{} pairs of {} ({} with a held-out answer dropped)",
        kept.len(),
        path.display(),
        n - kept.len()
    );
    Ok(kept)
}

#[cfg(all(feature = "training", not(feature = "agent")))]
fn pairs_of(_: &std::path::Path, _: &[Entry]) -> Result<Vec<rlx_arc::sft::SftExample>> {
    bail!("pairs need the `agent` feature")
}

#[cfg(feature = "training")]
fn sft(
    a: &Args,
    entries: &[Entry],
    tok: &rlx_text::TokenizerHandle,
    out: &std::path::Path,
) -> Result<()> {
    use rlx_arc::sft::{SftConfig, SftExample, fine_tune};
    use rlx_arc::tune;
    let entry = |id: &str| entries.iter().find(|e| e.id == id).unwrap();
    let gold: Vec<SftExample> = half("train")
        .iter()
        .map(|(id, q, want)| SftExample::new(entry(id), q, want))
        .collect();
    let env = |k: &str| std::env::var(k).ok();
    let config = SftConfig {
        epochs: env("SFT_EPOCHS").and_then(|v| v.parse().ok()).unwrap_or(20),
        trainer: json!({"optimizer": {"lr": env("SFT_LR").and_then(|v| v.parse::<f64>().ok()).unwrap_or(2e-4)}}),
        device: a.device.clone(),
        ..SftConfig::default()
    };
    // No program binaries here: accepted is the schema and the checks.
    let mut runs = |_: &Entry, _: &Value| -> Result<Value> { Ok(Value::Null) };
    let open = |path: &std::path::Path| -> Result<Box<dyn rlx_runtime::model::Model>> {
        open_source(
            path.to_str().context("a UTF-8 path")?,
            json!({"device": a.device}),
        )
    };
    let extract_opts = json!({"max_tokens": 96, "partial_token_credit": true});
    let mut tokenize = |t: &str| -> Result<Vec<u32>> { tok.encode(t, false) };
    let progress = |e: &rlx_arc::sft::Epoch| {
        println!(
            "epoch {:2}: train {:.4}  held-out {:.4}  ({:.0} s)",
            e.epoch, e.train_loss, e.held_out_loss, e.seconds
        )
    };
    println!(
        "tuning {} by {} on the train half ({} cases): {config:?}",
        a.model.display(),
        a.tune,
        gold.len()
    );
    let report = match a.tune.as_str() {
        "sft" => fine_tune(
            &a.model,
            entries,
            &gold,
            &mut tokenize,
            &config,
            out,
            progress,
        )?,
        "augment" => {
            let mut data = gold.clone();
            let mut model = open(&a.model)?;
            for (i, (id, q, want)) in half("train").iter().enumerate() {
                let e = entry(id);
                data.extend(tune::with_new_numbers(e, q, want, 4, i as u64, &mut runs));
                data.extend(tune::rewordings(
                    model.as_mut(),
                    e,
                    q,
                    want,
                    2,
                    i as u64,
                    &mut runs,
                )?);
            }
            drop(model);
            println!("augmented: {} pairs from {}", data.len(), gold.len());
            for d in data.iter().skip(gold.len()).take(6) {
                println!("  {}  ->  {}", d.query, d.completion);
            }
            fine_tune(
                &a.model,
                entries,
                &data,
                &mut tokenize,
                &config,
                out,
                progress,
            )?
        }
        "rft" | "dpo" => {
            let mut model = open(&a.model)?;
            let (mut kept, mut right, mut pairs) = (Vec::new(), 0, Vec::new());
            for (i, (id, q, want)) in half("train").iter().enumerate() {
                let e = entry(id);
                let s = tune::rejection_sample(
                    model.as_mut(),
                    e,
                    q,
                    6,
                    3,
                    i as u64,
                    &extract_opts,
                    &mut runs,
                )?;
                if let Some(c) = &s.chosen {
                    right += (c == want) as usize;
                    kept.push(SftExample::new(e, q, c));
                }
                if a.tune == "dpo" {
                    // The gold answer over every sample that is not it.
                    let chosen = e.render_params(want);
                    let mut seen = std::collections::HashSet::new();
                    for (text, p) in &s.samples {
                        if p.as_ref() != Some(want) && *text != chosen && seen.insert(text.clone())
                        {
                            pairs.push(tune::PreferencePair {
                                entry: e.id.clone(),
                                query: q.to_string(),
                                chosen: chosen.clone(),
                                rejected: text.clone(),
                            });
                        }
                    }
                }
            }
            drop(model);
            println!(
                "rejection sampling: {} of {} queries kept, {right} of them the gold answer",
                kept.len(),
                gold.len()
            );
            if a.tune == "rft" {
                fine_tune(
                    &a.model,
                    entries,
                    &kept,
                    &mut tokenize,
                    &config,
                    out,
                    progress,
                )?
            } else {
                println!("{} preference pairs", pairs.len());
                tune::dpo(
                    &a.model,
                    entries,
                    &pairs,
                    &gold,
                    &mut tokenize,
                    &config,
                    0.1,
                    out,
                    progress,
                )?
            }
        }
        "distill" => {
            let teacher = a
                .teacher
                .as_ref()
                .context("--tune distill needs --teacher <package>")?;
            tune::distill(
                &a.model,
                teacher,
                entries,
                &gold,
                &mut tokenize,
                &config,
                &tune::DistillConfig::default(),
                out,
                progress,
            )?
        }
        "grpo" => {
            let all: Vec<tune::Prompted> = half("train")
                .iter()
                .map(|(id, q, want)| tune::Prompted {
                    entry: id.to_string(),
                    query: q.to_string(),
                    gold: Some(want.clone()),
                })
                .collect();
            // Every 5th held out for the round's score.
            let (queries, held): (Vec<_>, Vec<_>) =
                all.into_iter().enumerate().partition(|(i, _)| i % 5 != 4);
            let queries: Vec<_> = queries.into_iter().map(|x| x.1).collect();
            let held: Vec<_> = held.into_iter().map(|x| x.1).collect();
            let base = a.model.clone();
            let mut policy = |adapter: Option<&std::path::Path>| open(adapter.unwrap_or(&base));
            let gc = tune::GrpoConfig {
                extract_options: extract_opts.clone(),
                ..Default::default()
            };
            let config = SftConfig {
                epochs: env("SFT_EPOCHS").and_then(|v| v.parse().ok()).unwrap_or(6),
                ..config.clone()
            };
            tune::grpo(
                &a.model,
                entries,
                &queries,
                &held,
                &mut tokenize,
                &mut policy,
                &mut runs,
                &config,
                &gc,
                out,
                progress,
            )?
        }
        "qat" => {
            // `--model` the GGUF exported widened with `--train`; the
            // recoded GGUF written beside its source, `-qat` before `.gguf`.
            let setup = rlx_arc::qat::qat_setup(&a.model, &["*proj.weight".to_string()])?;
            println!(
                "QAT grids for {} tensors of {}",
                setup.tensors.len(),
                setup.gguf.display()
            );
            // The gold pairs, and `ARC_QAT_PAIRS`' (the agent's, say).
            let mut data = gold.clone();
            let mut tag = "qat";
            if let Some(p) = env("ARC_QAT_PAIRS") {
                data.extend(pairs_of(std::path::Path::new(&p), entries)?);
                tag = "qat-pairs";
            }
            with_negatives(entries, &mut data);
            let stem = setup
                .gguf
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model");
            // `ARC_QAT_TAG` names another run's GGUF apart.
            let tag = env("ARC_QAT_TAG").unwrap_or_else(|| tag.into());
            let dest = setup.gguf.with_file_name(format!("{stem}-{tag}.gguf"));
            anyhow::ensure!(!dest.exists(), "{} exists", dest.display());
            let (report, updates) = rlx_arc::qat::qat_fine_tune(
                &a.model,
                &setup,
                entries,
                &data,
                &mut tokenize,
                &config,
                out,
                progress,
            )?;
            let n = rlx_arc::qat::qat_requantize(&setup, &updates, &dest)?;
            println!("recoded {n} tensors into {}", dest.display());
            report
        }
        "agent" => agent_tune(
            a,
            entries,
            &gold,
            &mut runs,
            &mut tokenize,
            &config,
            out,
            progress,
        )?,
        other => anyhow::bail!("--tune {other}: sft, augment, rft, distill, dpo, grpo or agent"),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// A refusal by the nearest wrong entry for each pair (`ARC_NEGATIVES=0`:
/// none).
#[cfg(feature = "training")]
fn with_negatives(entries: &[Entry], data: &mut Vec<rlx_arc::sft::SftExample>) {
    if std::env::var("ARC_NEGATIVES").map_or(true, |v| v != "0") {
        let n = rlx_arc::sft::hard_negatives(entries, data);
        println!("and {} hard negatives", n.len());
        data.extend(n);
    }
}

/// Pairs an agent writes (`ARC_AGENT_PAIRS`, written there the first
/// time, read after), the train half's queries its seeds and the test
/// half's excluded; then SFT on the gold pairs and them.
#[cfg(all(feature = "training", feature = "agent"))]
#[allow(clippy::too_many_arguments)]
fn agent_tune(
    a: &Args,
    entries: &[Entry],
    gold: &[rlx_arc::sft::SftExample],
    runs: &mut dyn rlx_arc::Solver,
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &rlx_arc::sft::SftConfig,
    out: &std::path::Path,
    progress: impl FnMut(&rlx_arc::sft::Epoch),
) -> Result<rlx_arc::sft::SftReport> {
    use rlx_arc::agent_data::{AgentDataConfig, agent_pairs};
    use rlx_arc::sft::{fine_tune, save_jsonl};
    let env = |k: &str| std::env::var(k).ok();
    let saved = PathBuf::from(
        env("ARC_AGENT_PAIRS").unwrap_or_else(|| "/tmp/arc-agent-pairs.jsonl".into()),
    );
    let pairs = if saved.exists() {
        pairs_of(&saved, entries)?
    } else {
        // The executables beside this example's directory (target/<profile>).
        let bins = std::env::current_exe()?
            .parent()
            .and_then(|p| p.parent())
            .context("the target directory")?
            .to_path_buf();
        let config = AgentDataConfig {
            cli: rlx_agent::AgentCli::parse(
                &env("ARC_AGENT_CLI").unwrap_or_else(|| "claude".into()),
            )
            .context("ARC_AGENT_CLI: claude, cursor, copilot or codex")?,
            model: env("ARC_AGENT_MODEL"),
            per_entry: env("ARC_AGENT_PER_ENTRY")
                .and_then(|v| v.parse().ok())
                .unwrap_or(20),
            max_budget_usd: Some(
                env("ARC_AGENT_BUDGET")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(5.0),
            ),
            max_turns: Some(120),
            timeout: Some(std::time::Duration::from_secs(1800)),
            agent_bin: bins.join("rlx-agent"),
            check_bin: bins.join("rlx-arc"),
        };
        let exclude = held_out(entries)?;
        let run_dir = std::env::temp_dir().join(format!("arc-agent-{}", std::process::id()));
        println!(
            "asking {:?} for {} pairs per entry in {}",
            config.cli,
            config.per_entry,
            run_dir.display()
        );
        let got = agent_pairs(&run_dir, entries, gold, &exclude, &config, runs, |e| {
            eprintln!("{e}")
        })?;
        println!(
            "agent: {} pairs kept, {} rejected, cost {:?} USD, {:?} turns; it said: {}",
            got.kept.len(),
            got.rejected.len(),
            got.cost_usd,
            got.turns,
            got.final_text.as_deref().unwrap_or("")
        );
        for (line, why) in got.rejected.iter().take(10) {
            println!("  rejected line {line}: {why}");
        }
        save_jsonl(&saved, &got.kept)?;
        got.kept
    };
    let mut per: std::collections::BTreeMap<&str, usize> = Default::default();
    for p in &pairs {
        *per.entry(p.entry.as_str()).or_default() += 1;
    }
    println!("agent pairs ({}): {per:?}", pairs.len());
    for p in pairs.iter().step_by((pairs.len() / 8).max(1)).take(8) {
        println!("  {}  ->  {}", p.query, p.completion);
    }
    if env("ARC_AGENT_ONLY").is_some() {
        // The pairs only (the GPU is busy): train later from the file.
        std::process::exit(0);
    }
    let mut data = gold.to_vec();
    data.extend(pairs);
    with_negatives(entries, &mut data);
    fine_tune(&a.model, entries, &data, tokenize, config, out, progress)
}

#[cfg(all(feature = "training", not(feature = "agent")))]
#[allow(clippy::too_many_arguments)]
fn agent_tune(
    _: &Args,
    _: &[Entry],
    _: &[rlx_arc::sft::SftExample],
    _: &mut dyn rlx_arc::Solver,
    _: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    _: &rlx_arc::sft::SftConfig,
    _: &std::path::Path,
    _: impl FnMut(&rlx_arc::sft::Epoch),
) -> Result<rlx_arc::sft::SftReport> {
    anyhow::bail!("--tune agent needs the `agent` feature")
}

#[cfg(not(feature = "training"))]
fn sft(_: &Args, _: &[Entry], _: &rlx_text::TokenizerHandle, _: &std::path::Path) -> Result<()> {
    anyhow::bail!("--sft needs the `training` feature")
}

fn main() -> Result<()> {
    let a = args()?;
    rlx_text::install_model_tokenizer();
    let tok = rlx_text::load_tokenizer(&a.tokenizer)?;
    let mut entries = entries();
    if std::env::var_os("ARC_NO_ALIASES").is_some() {
        entries.iter_mut().for_each(|e| e.aliases.clear());
    }
    if std::env::var_os("ARC_NO_MEASURED").is_some() {
        entries.iter_mut().for_each(|e| e.measured.clear());
    }
    for e in &entries {
        e.validate()?;
    }
    if let Some(out) = &a.sft {
        return sft(&a, &entries, &tok, out);
    }
    if let Ok(signals) = std::env::var("ARC_FIT") {
        return fit_accept(&signals);
    }
    let t = Tick::now();
    let mut model = open_source(
        a.model.to_str().context("a UTF-8 path")?,
        json!({"device": a.device, "prefix_cache": a.prefix_cache, "check_extend": a.check_extend}),
    )?;
    println!(
        "opened {} on {} in {:.0} ms (partial-token credit {}, prefix cache {})",
        a.model.display(),
        a.device,
        Tick::now().elapsed_ms(t),
        if a.credit { "on" } else { "off" },
        a.prefix_cache
    );
    let mut opts = json!({
        "max_tokens": 96,
        "partial_token_credit": a.credit,
        "candidates": a.candidates,
        "speculate": a.speculate.parse::<u64>().map_or(json!(a.speculate), |n| json!(n)),
        "chat": a.chat,
        // Qwen3's marker for an answer with no reasoning before it.
        "chat_prefix": "<think>\n\n</think>\n\n",
    });
    // Refusals on, as the router has them; `ARC_ABSTAIN=0` for a model not
    // trained on them.
    opts["abstain"] = json!(std::env::var("ARC_ABSTAIN").map_or(true, |v| v != "0"));
    if let Some(k) = a.max_examples {
        opts["max_examples"] = json!(k);
    }
    println!("extract options: {opts}");
    // The first call compiles; time it apart.
    let t = Tick::now();
    run_constrained(model.as_mut(), &entries[0], "convert 1 m to cm", &opts)?;
    let cold = Tick::now().elapsed_ms(t);
    run_free(model.as_mut(), &entries[0], "convert 1 m to cm")?;
    println!("first call (compiles): {cold:.0} ms\n");
    if a.route {
        let set = match a.only.as_deref() {
            Some("fresh") => fresh(&entries)?
                .into_iter()
                .map(|f| (f.entry, f.query, f.params))
                .collect(),
            Some("units") => units(&entries)?
                .into_iter()
                .map(|f| (f.entry, f.query, f.params))
                .collect(),
            Some("router") => routed(&entries)?
                .into_iter()
                .map(|f| (f.entry, f.query, f.params))
                .collect(),
            Some("blind") => blind(&entries)?
                .into_iter()
                .map(|f| (f.entry, f.query, f.params))
                .collect(),
            Some("blind2") => blind2(&entries)?
                .into_iter()
                .map(|f| (f.entry, f.query, f.params))
                .collect(),
            Some("dev") => {
                let mut v: Vec<(Option<&str>, &str, Value)> = cases()
                    .into_iter()
                    .map(|(id, q, p)| (Some(id), q, p))
                    .chain(OFF_TOPIC.iter().map(|q| (None, *q, Value::Null)))
                    .collect();
                for set in [fresh(&entries)?, units(&entries)?, routed(&entries)?] {
                    v.extend(set.into_iter().map(|f| (f.entry, f.query, f.params)));
                }
                v
            }
            None => cases()
                .into_iter()
                .map(|(id, q, p)| (Some(id), q, p))
                .chain(OFF_TOPIC.iter().map(|q| (None, *q, Value::Null)))
                .collect(),
            Some(h) => {
                bail!(
                    "--route with --only {h}: fresh, units, router, blind, blind2, dev, or none for every case"
                )
            }
        };
        // `ARC_EMBEDDER`: the embedding tier's package.
        let embedder = match std::env::var("ARC_EMBEDDER") {
            Ok(p) => Some(open_source(&p, json!({"device": a.device}))?),
            Err(_) => None,
        };
        return route_bench(model.as_mut(), &entries, &opts, set, embedder);
    }

    let mut constrained = Vec::new();
    let mut free = Vec::new();
    let run = match &a.only {
        Some(h) if h == "fresh" || h == "durations" || h == "blind2" => match h.as_str() {
            "fresh" => fresh(&entries)?,
            "durations" => durations(&entries)?,
            _ => blind2(&entries)?,
        }
        .into_iter()
        .filter_map(|f| Some((f.entry?, f.query, f.params)))
        .collect(),
        Some(h) if h == "train" || h == "test" => half(h),
        Some(h) => bail!("--only {h}: train, test, fresh, blind2 or durations"),
        None => cases(),
    };
    for (id, query, want) in run {
        let entry = entries.iter().find(|e| e.id == id).expect("an entry");
        let (text, got, ms) = run_constrained(model.as_mut(), entry, query, &opts)?;
        constrained.push(score(entry, query, text, got, &want, ms, &tok)?);
        let (text, got, ms) = run_free(model.as_mut(), entry, query)?;
        free.push(score(entry, query, text, got, &want, ms, &tok)?);
        let (c, f) = (constrained.last().unwrap(), free.last().unwrap());
        println!(
            "{:<18} {:<5} {:<5} {:6.0} ms  {query}\n{:>32} {}\n{:>32} {}",
            id,
            if c.exact { "ok" } else { "MISS" },
            if f.exact { "ok" } else { "miss" },
            c.ms,
            "schema:",
            c.text,
            "free:",
            f.text
        );
    }
    println!();
    let mut report = json!({"model": a.model, "device": a.device, "credit": a.credit,
                            "prefix_cache": a.prefix_cache, "summary": []});
    for (name, runs) in [("schema", &constrained), ("free", &free)] {
        report["summary"]
            .as_array_mut()
            .unwrap()
            .push(summarize(name, runs));
    }
    println!();
    for e in &entries {
        let c: Vec<Run> = constrained
            .iter()
            .filter(|r| r.entry == e.id)
            .cloned()
            .collect();
        let f: Vec<Run> = free.iter().filter(|r| r.entry == e.id).cloned().collect();
        println!(
            "{:<18} schema exact {:5.1}%   free exact {:5.1}%   (of {})",
            e.id,
            pct(c.iter().filter(|r| r.exact).count(), c.len()),
            pct(f.iter().filter(|r| r.exact).count(), f.len()),
            c.len()
        );
    }
    if let Some(out) = &a.out {
        report["cases"] = constrained
            .iter()
            .zip(&free)
            .map(|(c, f)| {
                json!({"entry": c.entry, "query": c.query,
                       "schema": {"text": c.text, "exact": c.exact, "valid": c.valid, "ms": c.ms},
                       "free": {"text": f.text, "exact": f.exact, "valid": f.valid, "ms": f.ms}})
            })
            .collect();
        std::fs::write(out, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every written set is admitted: schemas, checks, no answer of
    /// [`cases`].
    #[test]
    fn written_sets_load() {
        let es = entries();
        for set in [fresh, units, routed, blind, blind2, durations] {
            set(&es).unwrap();
        }
        assert_eq!(blind2(&es).unwrap().len(), 180);
    }
}
