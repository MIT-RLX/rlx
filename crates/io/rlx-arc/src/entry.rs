// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A cache entry: one problem class and the program that solves it.

use std::collections::BTreeMap;

use anyhow::{Result, anyhow, bail};
use rlx_runtime::model::json_schema::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One solved problem class.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    #[serde(default = "first_version")]
    pub version: u32,
    /// The problem class in words, each parameter as `{name}`: what
    /// queries are matched against.
    pub template: String,
    /// JSON Schema of the parameters: an object whose `properties` are
    /// the template's parameters.
    pub params: Value,
    /// The package entry that computes the answer from the parameters.
    pub program: String,
    /// Queries with their parameters: shown to the extractor, and checked
    /// against the schema by [`Entry::validate`].
    #[serde(default)]
    pub examples: Vec<Example>,
    /// Conditions on the parameters the schema cannot state, in
    /// [`crate::check`]'s language (`k <= n`, `numbers_used`): an
    /// extraction failing one is a miss.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checks: Vec<String>,
    /// How queries write the schema's string choices, when not only as the
    /// choice itself (`"ft": ["feet", "foot"]`). Queries find the entry by
    /// these words, and a choice listed here holds only when the query
    /// names it, itself or an alias: one it does not name is a guess.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, Vec<String>>,
    /// Number parameters and the string choice that is their unit
    /// (`"amount": "from"`). A query that writes one after the other ("98
    /// days") settles the choice: decoding keeps to it, and another unit for
    /// that number is a miss.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub measured: BTreeMap<String, String>,
    /// Names that settle a choice without being needed, unlike
    /// [`Self::aliases`] (a choice may also be asked in other words): a query
    /// with one ("ManufacturersModelName") gets that choice, the longest name
    /// deciding, and any other is a miss.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub says: BTreeMap<String, Vec<String>>,
    /// Pairs of parameters told apart by what the query writes between them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joined: Vec<Joined>,
    /// Wordings confirmed to ask this entry ([`crate::CacheRouter::learn`]):
    /// more texts it is found by, not shown to the extractor.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wordings: Vec<String>,
    /// Where the entry came from (source trace, builder model, …).
    #[serde(default)]
    pub source: Value,
}

fn first_version() -> u32 {
    1
}

/// Two parameters of the same named choices ([`Entry::aliases`]), or two
/// numbers, the smaller first ("12-16", "from 12 to 16"): a query
/// that joins two of them ("red over blue") settles which is which. Decoding
/// keeps to it, and the two the other way round are a miss. A query that
/// joins none, or joins pairs that disagree, settles nothing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Joined {
    /// The parameter before the joining words, and the one after.
    pub first: String,
    pub then: String,
    /// What joins them (`"/"`, `"divided by"`).
    pub by: Vec<String>,
    /// Words that may stand around a join ("red paint over the blue").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skip: Vec<String>,
    /// Words anywhere in a query that make it settle nothing ("inverse").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unless: Vec<String>,
}

/// A query of the entry's class and the parameters it states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Example {
    pub query: String,
    pub params: Value,
}

impl Entry {
    /// The parameter schema decoding keeps to: `params`, whose `x-order`
    /// (when it has one) fixes the order the parameters are written in.
    /// There is no default order: measured on Qwen3-0.6B, writing the
    /// numbers before the choice they decide (`n`, `k`, then `op`) beat
    /// deciding first, and the template's order beat neither.
    pub fn decoding_params(&self) -> Value {
        self.params.clone()
    }

    /// [`Self::decoding_params`] for `query`: of the choices a query must
    /// name ([`Self::aliases`]), those it names (all, when it names none: the
    /// value is then a miss), and a unit it states ([`Self::measured`]) the
    /// only one. Nothing [`Self::failed_check`] would pass is left out.
    pub fn decoding_params_for(&self, query: &str) -> Value {
        let mut params = self.decoding_params();
        if let Some(props) = params["properties"].as_object_mut() {
            for p in props.values_mut() {
                let Some(choices) = p.get("enum").and_then(Value::as_array) else {
                    continue;
                };
                let left: Vec<Value> = choices
                    .iter()
                    .filter(|c| c.as_str().is_none_or(|c| self.may_take(c, query)))
                    .cloned()
                    .collect();
                if !left.is_empty() && left.len() < choices.len() {
                    p["enum"] = Value::from(left);
                }
            }
        }
        for unit in self.measured.values() {
            if let [(_, choice)] = self.stated_units(unit, query)[..] {
                params["properties"][unit.as_str()]["enum"] = Value::from(vec![choice]);
            }
        }
        for (p, c) in self.all_said(query) {
            params["properties"][p.as_str()]["enum"] = Value::from(vec![c]);
        }
        for j in &self.joined {
            if self.is_number(&j.first) {
                let Some((lo, hi)) = self.stated_range(j, query) else {
                    continue;
                };
                // One the schema refuses leaves decoding as it was.
                let schema = JsonSchema::compile(&params["properties"][j.first.as_str()]);
                let last = JsonSchema::compile(&params["properties"][j.then.as_str()]);
                let fits = |s: &anyhow::Result<JsonSchema, _>, x| {
                    s.as_ref().is_ok_and(|s| s.check(&number(x)).is_ok())
                };
                if fits(&schema, lo) && fits(&last, hi) {
                    params["properties"][j.first.as_str()] =
                        serde_json::json!({"enum": [number(lo)]});
                    params["properties"][j.then.as_str()] =
                        serde_json::json!({"enum": [number(hi)]});
                }
                continue;
            }
            if let Some((first, then)) = self.stated_pair(j, query) {
                params["properties"][j.first.as_str()]["enum"] = Value::from(vec![first]);
                params["properties"][j.then.as_str()]["enum"] = Value::from(vec![then]);
            }
        }
        params
    }

    /// Whether decoding for `query` keeps to fewer choices than the schema.
    pub(crate) fn narrows(&self, query: &str) -> bool {
        self.decoding_params_for(query) != self.decoding_params()
    }

    /// The one value `query`'s names leave: every parameter a choice that
    /// [`Self::decoding_params_for`] keeps to one, by what the query names,
    /// and the value passing the checks. `None` when any is left open.
    pub fn only_value(&self, query: &str) -> Option<Value> {
        if !self.narrows(query) {
            return None;
        }
        // Choices of the schema itself: a stated range is kept to its
        // numbers too, but numbers are left to the model.
        let choices = |p: &str| !self.choices_of(p).is_empty();
        let params = self.decoding_params_for(query);
        let mut value = serde_json::Map::new();
        for (p, schema) in params["properties"].as_object()? {
            if !choices(p) {
                return None;
            }
            match schema
                .get("enum")
                .and_then(Value::as_array)
                .map(Vec::as_slice)
            {
                Some([one]) => value.insert(p.clone(), one.clone()),
                _ => return None,
            };
        }
        let value = Value::Object(value);
        let fits = self.schema().is_ok_and(|s| s.check(&value).is_ok());
        let passes = matches!(self.failed_check(&value, query), Ok(None));
        (fits && passes).then_some(value)
    }

    /// Whether `query` names a choice for each parameter that needs one
    /// named ([`Self::aliases`]): any extraction is otherwise a miss.
    pub fn can_take(&self, query: &str) -> bool {
        self.unnamed(query).is_empty()
    }

    /// The parameters that need a choice named ([`Self::aliases`]) and that
    /// `query` names none of, in the schema's `required` order: what to ask
    /// for before the entry can answer it.
    pub fn unnamed(&self, query: &str) -> Vec<&str> {
        let required = self.params["required"].as_array();
        required
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|p| {
                let choices = self.choices_of(p);
                !choices.is_empty() && !choices.iter().any(|c| self.may_take(c, query))
            })
            .collect()
    }

    /// The number parameters `query` leaves out: those past the numbers it
    /// writes (a choice's names, "P3" or "run 2", are no such number), in the
    /// schema's `required` order. Of a [`Self::joined`] pair stated by one
    /// number, the edge it is not: after "to", "below", "until" and the like
    /// it is the second, else the first.
    pub fn unstated(&self, query: &str) -> Vec<&str> {
        let required = self.params["required"].as_array();
        let wanted: Vec<&str> = required
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|p| self.is_number(p))
            .collect();
        let written = self.numbers_written(query);
        if written.len() >= wanted.len() {
            return Vec::new();
        }
        if let ([(_, before)], Some(j)) = (&written[..], self.joined.first())
            && wanted.contains(&j.first.as_str())
            && wanted.contains(&j.then.as_str())
        {
            const UPPER: [&str; 10] = [
                "to", "until", "till", "below", "under", "through", "than", "max", "maximum", "-",
            ];
            let is_then = UPPER.contains(&before.as_str());
            let left = if is_then { &j.first } else { &j.then };
            return wanted.into_iter().filter(|p| p == left).collect();
        }
        wanted.into_iter().skip(written.len()).collect()
    }

    /// What `query` leaves out ([`Self::unnamed`], then [`Self::unstated`]).
    pub fn missing(&self, query: &str) -> Vec<&str> {
        let mut out = self.unnamed(query);
        out.extend(self.unstated(query));
        out
    }

    /// The numbers `query` writes outside the names of choices it names,
    /// each with the word before it.
    fn numbers_written(&self, query: &str) -> Vec<(f64, String)> {
        let mut text = query.to_lowercase();
        let mut named: Vec<String> = Vec::new();
        for p in self.params["properties"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, _)| k)
        {
            for c in self.choices_of(p) {
                let aliases = self.aliases.get(c).into_iter().flatten();
                named.extend(
                    std::iter::once(c)
                        .chain(aliases.map(String::as_str))
                        .filter(|n| n.chars().any(|x| x.is_ascii_digit()) && names(query, n))
                        .map(str::to_lowercase),
                );
            }
        }
        named.sort_by_key(|n| std::cmp::Reverse(n.len()));
        for n in &named {
            text = blank_word(&text, n);
        }
        let mut out = Vec::new();
        let mut before = String::new();
        for w in text.split_whitespace() {
            let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '-');
            let xs = crate::check::query_numbers(w);
            let parts: Vec<&str> = w.split('-').collect();
            for (i, x) in xs.into_iter().enumerate() {
                let prev = match i {
                    0 if parts.len() > 1 && parts[0].is_empty() => "-".to_string(),
                    0 => before.clone(),
                    _ => "-".to_string(),
                };
                out.push((x, prev));
            }
            before = w.to_string();
        }
        out
    }

    /// Whether `params`, all choices, hold one `query` names by
    /// [`Self::aliases`]. With a number among them, the number anchors them.
    pub(crate) fn names_a_choice(&self, params: &Value, query: &str) -> bool {
        if crate::check::holds_a_number(params) {
            return false;
        }
        let mut strings = Vec::new();
        crate::check::strings_in(params, &mut strings);
        let mut named = strings.iter().filter(|s| self.aliases.contains_key(**s));
        named.any(|s| self.may_take(s, query))
    }

    /// Whether `choice` may be a value for `query`: named by it, or one it
    /// need not name.
    fn may_take(&self, choice: &str, query: &str) -> bool {
        let Some(aliases) = self.aliases.get(choice) else {
            return true;
        };
        names(query, choice) || aliases.iter().any(|x| names(query, x))
    }

    /// The choice of `param` that `query` says outright ([`Self::says`]):
    /// the one with the longest name there, when no other has one as long.
    fn said(&self, param: &str, query: &str) -> Option<&str> {
        let mut best: Option<(usize, &str)> = None;
        let mut tied = false;
        for c in self.choices_of(param) {
            let names_of = self.says.get(c).into_iter().flatten();
            let long = names_of
                .filter(|n| names(query, n))
                .map(|n| named_words(n).len())
                .max();
            let Some(n) = long else { continue };
            match best {
                Some((m, _)) if m > n => {}
                Some((m, _)) if m == n => tied = true,
                _ => (best, tied) = (Some((n, c)), false),
            }
        }
        best.filter(|_| !tied).map(|b| b.1)
    }

    /// The parameters of [`Self::says`] choices, and what `query` says.
    fn all_said(&self, query: &str) -> Vec<(String, &str)> {
        if self.says.is_empty() {
            return Vec::new();
        }
        let props = self.params["properties"].as_object();
        props
            .into_iter()
            .flatten()
            .filter_map(|(p, _)| Some((p.clone(), self.said(p, query)?)))
            .collect()
    }

    /// The first of `params` that is not what the query says.
    fn missaid(&self, params: &Value, query: &str) -> Option<String> {
        self.all_said(query).into_iter().find_map(|(p, c)| {
            let given = params.get(&p)?.as_str()?;
            (given != c).then(|| format!("the query says `{c}`"))
        })
    }

    /// Whether `param` is a number.
    fn is_number(&self, param: &str) -> bool {
        matches!(
            self.params["properties"][param]["type"].as_str(),
            Some("number" | "integer")
        )
    }

    /// The ascending range `query` states for two joined numbers, when it
    /// states one.
    fn stated_range(&self, joined: &Joined, query: &str) -> Option<(f64, f64)> {
        let by: Vec<&str> = joined.by.iter().map(String::as_str).collect();
        let skip: Vec<&str> = joined.skip.iter().map(String::as_str).collect();
        let mut found = crate::check::ranges(query, &by, &skip);
        found.dedup();
        match found[..] {
            [r] => Some(r),
            _ => None,
        }
    }

    /// The choices of parameter `unit`.
    fn choices_of(&self, unit: &str) -> Vec<&str> {
        let choices = self.params["properties"][unit]["enum"].as_array();
        choices
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect()
    }

    /// The numbers of `query` a choice of `unit` (or its alias) follows.
    fn stated_units(&self, unit: &str, query: &str) -> Vec<(f64, &str)> {
        let (mut names, mut owners) = (Vec::new(), Vec::new());
        for c in self.choices_of(unit) {
            let aliases = self.aliases.get(c).into_iter().flatten();
            for name in std::iter::once(c).chain(aliases.map(String::as_str)) {
                names.push(named_words(name));
                owners.push(c);
            }
        }
        crate::check::measured_numbers(query, &names)
            .into_iter()
            .map(|(x, n)| (x, owners[n]))
            .collect()
    }

    /// The choices `query` joins as `joined` says, when all its joins agree.
    fn stated_pair(&self, joined: &Joined, query: &str) -> Option<(&str, &str)> {
        let q = joining_words(query);
        let at = |i: usize, w: &[String]| q[i..].starts_with(w);
        if joined.unless.iter().any(|x| {
            let w = joining_words(x);
            (0..q.len()).any(|i| at(i, &w))
        }) {
            return None;
        }
        // Each choice named, where its name starts and ends: the longest
        // name at a place.
        let mut named: Vec<(usize, usize, &str)> = Vec::new();
        for i in 0..q.len() {
            let mut best: Option<(usize, &str)> = None;
            for c in self.choices_of(&joined.first) {
                let aliases = self.aliases.get(c).into_iter().flatten();
                for name in std::iter::once(c).chain(aliases.map(String::as_str)) {
                    let w = joining_words(name);
                    if !w.is_empty() && at(i, &w) && best.is_none_or(|b| w.len() > b.0) {
                        best = Some((w.len(), c));
                    }
                }
            }
            if let Some((n, c)) = best {
                named.push((i, i + n, c));
            }
        }
        let by: Vec<Vec<String>> = joined.by.iter().map(|x| joining_words(x)).collect();
        let mut pair = None;
        for w in named.windows(2) {
            let ((_, end, first), (start, _, then)) = (w[0], w[1]);
            if first == then || end >= start {
                continue;
            }
            let skipped = |x: &&String| !joined.skip.iter().any(|s| s.eq_ignore_ascii_case(x));
            let between: Vec<String> = q[end..start].iter().filter(skipped).cloned().collect();
            if !by.contains(&between) {
                continue;
            }
            if pair.is_some_and(|p| p != (first, then)) {
                return None;
            }
            pair = Some((first, then));
        }
        pair
    }

    /// The two of `params` the query joins otherwise.
    fn misjoined(&self, params: &Value, query: &str) -> Option<String> {
        self.joined.iter().find_map(|j| {
            if self.is_number(&j.first) {
                let (lo, hi) = self.stated_range(j, query)?;
                let (a, b) = (
                    params.get(&j.first)?.as_f64()?,
                    params.get(&j.then)?.as_f64()?,
                );
                let close = |x: f64, y: f64| (x - y).abs() <= 1e-9 * y.abs().max(1.0);
                return (!close(a, lo) || !close(b, hi))
                    .then(|| format!("the query has {} {lo}, {} {hi}", j.first, j.then));
            }
            let (first, then) = self.stated_pair(j, query)?;
            let is = |p: &str, c: &str| params.get(p).and_then(Value::as_str) == Some(c);
            (!is(&j.first, first) || !is(&j.then, then))
                .then(|| format!("the query has {} `{first}`, {} `{then}`", j.first, j.then))
        })
    }

    /// The first number of `params` the query gives another unit.
    fn mismeasured(&self, params: &Value, query: &str) -> Option<String> {
        self.measured.iter().find_map(|(number, unit)| {
            let (x, u) = (params.get(number)?.as_f64()?, params.get(unit)?.as_str()?);
            let stated = self.stated_units(unit, query);
            let mut own = stated
                .iter()
                .filter(|(v, _)| (v - x).abs() <= 1e-9 * x.abs().max(1.0))
                .peekable();
            let (_, said) = *own.peek()?;
            own.all(|(_, s)| *s != u)
                .then(|| format!("the query has {number} in `{said}`"))
        })
    }

    /// The order parameters are written in (see [`Self::decoding_params`]).
    pub fn param_order(&self) -> Vec<String> {
        self.decoding_params()
            .get("x-order")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// `params` as JSON with its keys in [`Self::param_order`] (the rest
    /// after, sorted): how the extractor is shown the examples.
    pub fn render_params(&self, params: &Value) -> String {
        let Some(o) = params.as_object() else {
            return params.to_string();
        };
        let order = self.param_order();
        // A `Value`'s own order depends on serde_json's features.
        let mut rest: Vec<&String> = o.keys().filter(|k| !order.contains(k)).collect();
        rest.sort();
        let keys = order.iter().filter(|k| o.contains_key(*k)).chain(rest);
        let parts: Vec<String> = keys
            .map(|k| format!("{}:{}", Value::String(k.clone()), o[k]))
            .collect();
        format!("{{{}}}", parts.join(","))
    }

    /// The compiled parameter schema (as decoding keeps to it).
    pub fn schema(&self) -> Result<JsonSchema> {
        JsonSchema::compile(&self.decoding_params())
            .map_err(|e| anyhow!("entry `{}`: {e}", self.id))
    }

    /// The parsed [`Self::checks`].
    pub fn parsed_checks(&self) -> Result<Vec<crate::check::Check>> {
        self.checks
            .iter()
            .map(|c| {
                crate::check::Check::parse(c).map_err(|e| anyhow!("entry `{}`: check {e}", self.id))
            })
            .collect()
    }

    /// The first of [`Self::checks`] `params` fails, if any, or the first
    /// choice with [`Self::aliases`] the query does not name.
    pub fn failed_check(&self, params: &Value, query: &str) -> Result<Option<String>> {
        let failed = self
            .parsed_checks()?
            .into_iter()
            .find(|c| !c.holds(params, query))
            .map(|c| c.source().to_string());
        Ok(failed
            .or_else(|| {
                self.unnamed_choice(params, query)
                    .map(|c| format!("the query names `{c}`"))
            })
            .or_else(|| self.mismeasured(params, query))
            .or_else(|| self.misjoined(params, query))
            .or_else(|| self.missaid(params, query)))
    }

    /// The first string of `params` with [`Self::aliases`] that `query`
    /// names neither itself nor by one.
    fn unnamed_choice(&self, params: &Value, query: &str) -> Option<String> {
        if self.aliases.is_empty() {
            return None;
        }
        let mut strings = Vec::new();
        crate::check::strings_in(params, &mut strings);
        strings
            .into_iter()
            .find(|s| !self.may_take(s, query))
            .map(String::from)
    }

    /// Up to `k` of the examples, those sharing the most words with
    /// `query` first (ties in their own order).
    pub fn nearest_examples(&self, query: &str, k: usize) -> Vec<&Example> {
        let words = |s: &str| -> std::collections::HashSet<String> {
            s.split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(str::to_lowercase)
                .collect()
        };
        let q = words(query);
        let mut scored: Vec<(usize, f64, &Example)> = self
            .examples
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let w = words(&e.query);
                let inter = w.intersection(&q).count() as f64;
                let union = w.union(&q).count().max(1) as f64;
                (i, inter / union, e)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.into_iter().take(k).map(|(_, _, e)| e).collect()
    }

    /// The template with its placeholders filled from `params` (one left
    /// out is nothing): the problem as the entry would say it.
    pub fn fill(&self, params: &Value) -> String {
        let mut out = String::new();
        let mut rest = self.template.as_str();
        while let Some((before, after)) = rest.split_once('{') {
            out += before;
            let Some((name, tail)) = after.split_once('}') else {
                return out + "{" + after;
            };
            match params.get(name) {
                Some(Value::String(s)) => out += s,
                Some(Value::Array(a)) => {
                    let parts: Vec<String> = a
                        .iter()
                        .map(|v| v.as_str().map_or_else(|| v.to_string(), String::from))
                        .collect();
                    out += &parts.join(", ");
                }
                None | Some(Value::Null) => {}
                Some(v) => out += &v.to_string(),
            }
            rest = tail;
        }
        out + rest
    }

    /// The template's `{name}` placeholders, in order.
    pub fn placeholders(&self) -> Vec<&str> {
        let mut out = Vec::new();
        let mut rest = self.template.as_str();
        while let Some(open) = rest.find('{') {
            let Some(close) = rest[open..].find('}') else {
                break;
            };
            out.push(&rest[open + 1..open + close]);
            rest = &rest[open + close + 1..];
        }
        out
    }

    /// Whether the entry holds together: the schema compiles and is an
    /// object, every placeholder is one of its properties, and every
    /// example's parameters are admitted.
    pub fn validate(&self) -> Result<()> {
        let schema = self.schema()?;
        let props = self
            .params
            .get("properties")
            .and_then(Value::as_object)
            .filter(|_| self.params.get("type").and_then(Value::as_str) == Some("object"))
            .ok_or_else(|| {
                anyhow!(
                    "entry `{}`: parameters are an object schema with `properties`",
                    self.id
                )
            })?;
        for p in self.placeholders() {
            if !props.contains_key(p) {
                bail!(
                    "entry `{}`: the template's `{{{p}}}` is not a parameter",
                    self.id
                );
            }
        }
        let mut choices = Vec::new();
        crate::router::choices_in(&self.params, &mut choices);
        if let Some(c) = self.aliases.keys().find(|c| !choices.contains(&c.as_str())) {
            bail!("entry `{}`: `{c}` has aliases but is no choice", self.id);
        }
        for j in &self.joined {
            let of = self.choices_of(&j.first);
            let numbers = self.is_number(&j.first) && self.is_number(&j.then);
            if !numbers && (of.is_empty() || of != self.choices_of(&j.then)) {
                bail!(
                    "entry `{}`: `{}` and `{}` are joined: parameters of the same choices, or numbers",
                    self.id,
                    j.first,
                    j.then
                );
            }
        }
        for (number, unit) in &self.measured {
            if !props.contains_key(number) || self.choices_of(unit).is_empty() {
                bail!(
                    "entry `{}`: `{number}` is measured in `{unit}`: a parameter and one of string choices",
                    self.id
                );
            }
        }
        for (i, ex) in self.examples.iter().enumerate() {
            schema
                .check(&ex.params)
                .map_err(|e| anyhow!("entry `{}` example {i}: {e}", self.id))?;
            if let Some(c) = self.failed_check(&ex.params, &ex.query)? {
                bail!("entry `{}` example {i} fails its check `{c}`", self.id);
            }
        }
        Ok(())
    }
}

/// `text`'s words, lowercase, a number apart from the letters after it
/// (`5km`).
fn named_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut last = None;
    for c in text.chars() {
        let kind = c.is_alphanumeric().then(|| c.is_numeric());
        if let Some(k) = kind {
            if last != Some(k) {
                out.push(String::new());
            }
            out.last_mut()
                .expect("just pushed")
                .extend(c.to_lowercase());
        }
        last = kind;
    }
    out
}

/// Whether `query` has `name` as words of its own: a number ending it is not
/// the start of something longer (`p3` is not in "P3b").
/// `text` with each `word` in it (not inside a longer word) blanked.
fn blank_word(text: &str, word: &str) -> String {
    let mut out = text.to_string();
    let mut from = 0;
    while let Some(i) = out[from..].find(word).map(|i| i + from) {
        let end = i + word.len();
        let alnum = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
        if !alnum(out[..i].chars().next_back()) && !alnum(out[end..].chars().next()) {
            out.replace_range(i..end, &" ".repeat(word.len()));
        }
        from = end;
    }
    out
}

fn names(query: &str, name: &str) -> bool {
    let w = named_words(name);
    let q = named_words(query);
    let glued = glued_words(query);
    let number = |x: &String| x.starts_with(char::is_numeric);
    !w.is_empty()
        && (0..(q.len() + 1).saturating_sub(w.len())).any(|i| {
            let end = i + w.len();
            let runs_on = number(&q[end - 1]) && glued.get(end) == Some(&true);
            q[i..end] == w[..] && !runs_on
        })
}

/// For each of [`named_words`], whether nothing stands between it and the
/// one before.
fn glued_words(text: &str) -> Vec<bool> {
    let mut out = Vec::new();
    let mut last = None;
    for c in text.chars() {
        let kind = c.is_alphanumeric().then(|| c.is_numeric());
        if kind.is_some() && last != kind {
            out.push(last.is_some());
        }
        last = kind;
    }
    out
}

fn number(x: f64) -> Value {
    match x.fract() == 0.0 && x.abs() < 1e15 {
        true => Value::from(x as i64),
        false => Value::from(x),
    }
}

/// [`named_words`], and the marks between them that can join two.
fn joining_words(text: &str) -> Vec<String> {
    let mut spaced = String::new();
    for c in text.chars() {
        match c {
            '/' | ':' | '÷' => spaced.extend([' ', c, ' ']),
            c => spaced.push(c),
        }
    }
    spaced
        .split_whitespace()
        .flat_map(|w| match w {
            "/" | ":" | "÷" => vec![w.to_string()],
            w => named_words(w),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn units() -> Entry {
        serde_json::from_value(json!({
            "id": "units.length",
            "template": "convert {value} {from} to {to}",
            "params": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "minimum": 0},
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
        .unwrap()
    }

    #[test]
    fn a_whole_entry_validates() {
        let e = units();
        assert_eq!(e.version, 1);
        assert_eq!(e.placeholders(), ["value", "from", "to"]);
        e.validate().unwrap();
    }

    #[test]
    fn mismatches_are_named() {
        let mut e = units();
        e.template.push_str(" in {places} places");
        assert!(e.validate().unwrap_err().to_string().contains("{places}"));

        let mut e = units();
        e.examples[0].params = json!({"value": 5, "from": "ft", "to": "mi"});
        let msg = e.validate().unwrap_err().to_string();
        assert!(msg.contains("example 0") && msg.contains("$.from"), "{msg}");

        let mut e = units();
        e.params = json!({"type": "string"});
        assert!(e.validate().is_err());
    }

    #[test]
    fn a_template_is_filled_from_its_parameters() {
        let mut e = units();
        e.template = "the {stats} of {values} {gone}in {to}".into();
        let p = json!({"stats": ["mean", "max"], "values": [1, 2.5], "to": "mi"});
        assert_eq!(e.fill(&p), "the mean, max of 1, 2.5 in mi");
    }

    /// The unit a query writes after the number is the one decoded, and
    /// another is a miss; two of them settle nothing.
    #[test]
    fn a_stated_unit_is_kept_to() {
        let mut e = units();
        e.aliases = BTreeMap::from([
            ("km".into(), vec!["kilometers".into()]),
            ("mi".into(), vec!["miles".into()]),
        ]);
        e.measured = BTreeMap::from([("value".into(), "from".into())]);
        e.validate().unwrap();
        let from = |q: &str| e.decoding_params_for(q)["properties"]["from"]["enum"].clone();
        assert_eq!(from("98 kilometers, in miles"), json!(["km"]));
        assert_eq!(from("how many miles in 5 km"), json!(["km"]));
        for open in ["km to miles of 5", "3 miles 5 km in m"] {
            assert_eq!(from(open), json!(["km", "mi", "m"]), "{open}");
        }
        let q = "98 kilometers, in miles";
        let p = |f: &str, t: &str| json!({"value": 98, "from": f, "to": t});
        assert_eq!(e.failed_check(&p("km", "mi"), q).unwrap(), None);
        let why = e.failed_check(&p("mi", "km"), q).unwrap().unwrap();
        assert!(why.contains("in `km`"), "{why}");
        e.measured = BTreeMap::from([("value".into(), "value".into())]);
        assert!(e.validate().is_err());
    }

    /// Decoding keeps to the choices the query names, and to all of them when
    /// it names none.
    #[test]
    fn decoding_keeps_to_named_choices() {
        let mut e = units();
        e.aliases = BTreeMap::from([
            ("km".into(), vec!["kilometers".into()]),
            ("mi".into(), vec!["miles".into()]),
        ]);
        let left = |q: &str| e.decoding_params_for(q)["properties"]["to"]["enum"].clone();
        // `m` need not be named.
        assert_eq!(left("5 kilometers to m"), json!(["km", "m"]));
        assert_eq!(left("5 miles to km"), json!(["km", "mi", "m"]));
        assert!(e.narrows("5 kilometers") && !e.narrows("miles to km"));
        let mut all = e.clone();
        all.aliases.insert("m".into(), vec![]);
        let to = |q: &str| all.decoding_params_for(q)["properties"]["to"]["enum"].clone();
        assert_eq!(to("a poem"), json!(["km", "mi", "m"]));
        assert_eq!(to("in kilometers"), json!(["km"]));
    }

    /// A choice with aliases must be named by the query, itself or by one.
    #[test]
    fn a_name_is_not_the_start_of_another() {
        assert!(names("P3 and P4", "p3") && names("5km", "km") && names("s2r1", "s2 r1"));
        assert!(!names("the P3b at Cz", "P3") && names("the P3b at Cz", "cz"));
        assert!(!names("P30", "P3") && !names("", "P3"));
    }

    #[test]
    fn a_stated_range_and_a_said_choice_are_kept_to() {
        let e: Entry = serde_json::from_value(serde_json::json!({
            "id": "cut", "template": "{how} from {lo} to {hi}", "program": "cut",
            "params": {"type": "object", "required": ["how", "lo", "hi"], "properties": {
                "how": {"enum": ["file", "file_notes", "hand"]},
                "lo": {"type": "number", "minimum": 0, "maximum": 100},
                "hi": {"type": "number", "minimum": 0, "maximum": 100}}},
            "joined": [{"first": "lo", "then": "hi", "by": ["-", "to", "and"], "skip": ["cm"]}],
            "says": {"file": ["a.txt", "a"], "file_notes": ["a.txt notes"]},
        }))
        .unwrap();
        e.validate().unwrap();
        let range = |q: &str| {
            let p = e.decoding_params_for(q);
            let one = |k: &str| p["properties"][k]["enum"][0].as_f64();
            Some((one("lo")?, one("hi")?))
        };
        assert_eq!(range("12-16 cm of run 1"), Some((12.0, 16.0)));
        assert_eq!(range("between 1 and 40 cm"), Some((1.0, 40.0)));
        assert_eq!(range("7.5 cm to 12"), Some((7.5, 12.0)));
        for q in [
            "16 to 12",
            "3 to 5 or 6 to 8",
            "C3-4",
            "12 then 16",
            "20 to 300",
            "no numbers",
        ] {
            assert_eq!(range(q), None, "{q}");
        }
        let params = |lo: i32, hi: i32| serde_json::json!({"how": "hand", "lo": lo, "hi": hi});
        let failed = |p: &Value, q: &str| e.failed_check(p, q).unwrap().is_some();
        assert!(!failed(&params(12, 16), "12-16") && failed(&params(0, 16), "12-16"));
        let how = |q: &str| e.decoding_params_for(q)["properties"]["how"]["enum"].clone();
        assert_eq!(how("a.txt, 1 to 2"), serde_json::json!(["file"]));
        assert_eq!(how("a.txt notes"), serde_json::json!(["file_notes"]));
        assert_eq!(how("by hand").as_array().unwrap().len(), 3);
        assert!(failed(&params(1, 2), "a.txt, 1 to 2"));
    }

    #[test]
    fn a_stated_pair_is_kept_to() {
        let colour = serde_json::json!({"enum": ["red", "blue", "green"]});
        let mut e: Entry = serde_json::from_value(serde_json::json!({
            "id": "mix", "template": "{top} over {under}", "program": "mix",
            "params": {"type": "object", "required": ["top", "under"],
                       "properties": {"top": colour, "under": colour}},
            "aliases": {"red": ["crimson"], "blue": [], "green": []},
            "joined": [{"first": "top", "then": "under", "by": ["/", "to", "divided by"],
                        "skip": ["paint", "the"], "unless": ["inverse"]}],
        }))
        .unwrap();
        e.validate().unwrap();
        let pinned = |q: &str| {
            let p = e.decoding_params_for(q);
            let one = |k: &str| match p["properties"][k]["enum"].as_array().unwrap()[..] {
                [ref c] => c.as_str().map(String::from),
                _ => None,
            };
            Some((one("top")?, one("under")?))
        };
        let pair = |a: &str, b: &str| Some((a.to_string(), b.to_string()));
        assert_eq!(pinned("Crimson/green"), pair("red", "green"));
        assert_eq!(pinned("green-to-red"), pair("green", "red"));
        assert_eq!(
            pinned("green paint divided by the blue paint"),
            pair("green", "blue")
        );
        // Not joined, joined by other words, both ways round, or turned over.
        for q in [
            "green, then blue",
            "green to divide blue",
            "green/blue or blue/green",
            "inverse of green/blue",
        ] {
            assert_eq!(pinned(q), None, "{q}");
        }
        let given = |a: &str, b: &str, q: &str| {
            let p = serde_json::json!({"top": a, "under": b});
            e.failed_check(&p, q).unwrap()
        };
        assert_eq!(given("red", "green", "red/green"), None);
        assert!(given("green", "red", "red/green").is_some());
        assert_eq!(given("green", "red", "green and red"), None);
        e.joined[0].then = "other".into();
        assert!(e.validate().is_err());
    }

    #[test]
    fn a_named_choice_is_needed_and_anchors() {
        let e: Entry = serde_json::from_value(serde_json::json!({
            "id": "paint", "template": "{colour}", "program": "paint",
            "params": {"type": "object", "required": ["colour"],
                       "properties": {"colour": {"enum": ["red", "blue"]}}},
            "aliases": {"red": ["crimson"], "blue": []},
        }))
        .unwrap();
        assert!(e.can_take("some crimson") && !e.can_take("some green"));
        assert_eq!(e.unnamed("some green"), ["colour"]);
        assert!(e.unnamed("some blue").is_empty());
        let red = serde_json::json!({"colour": "red"});
        assert!(e.names_a_choice(&red, "some crimson"));
        assert!(!e.names_a_choice(&red, "some blue"));
        let counted = serde_json::json!({"colour": "red", "n": 3});
        assert!(!e.names_a_choice(&counted, "some crimson"));
        // Nothing needs naming: anything may be asked.
        assert!(units().can_take("anything"));
        // One named: the value is settled; none or both: left to the model.
        assert_eq!(e.only_value("some crimson"), Some(red.clone()));
        assert_eq!(e.only_value("some green"), None);
        assert_eq!(e.only_value("crimson or blue"), None);
        // A number among the parameters is never settled by names, even
        // a range stated outright.
        assert_eq!(units().only_value("convert 12 mi to km"), None);
        let ranged: Entry = serde_json::from_value(serde_json::json!({
            "id": "power", "template": "power from {low} to {high} Hz at {ch}", "program": "p",
            "params": {"type": "object", "required": ["ch", "high", "low"],
                       "properties": {"ch": {"enum": ["C3", "Pz"]},
                                      "low": {"type": "number"}, "high": {"type": "number"}}},
            "aliases": {"C3": [], "Pz": []},
            "joined": [{"first": "low", "then": "high", "by": ["to", "-"]}],
        }))
        .unwrap();
        assert_eq!(ranged.only_value("power from 1 to 30 Hz at C3"), None);
    }

    /// A number left out is asked for, a channel's digits are no number,
    /// and one edge of a range says which edge is missing.
    #[test]
    fn a_number_left_out_is_missing() {
        let e: Entry = serde_json::from_value(serde_json::json!({
            "id": "power", "template": "power from {low} to {high} Hz at {ch}", "program": "p",
            "params": {"type": "object", "required": ["ch", "high", "low"],
                       "properties": {"ch": {"enum": ["C3", "Pz"]},
                                      "low": {"type": "number"}, "high": {"type": "number"}}},
            "aliases": {"C3": [], "Pz": []},
            "joined": [{"first": "low", "then": "high", "by": ["to", "-"]}],
        }))
        .unwrap();
        assert!(e.missing("power from 1 to 30 Hz at C3").is_empty());
        assert!(e.missing("1-30 Hz at C3").is_empty());
        assert_eq!(e.missing("power up to 30 Hz at C3"), ["low"]);
        assert_eq!(e.missing("power from 8 Hz at C3"), ["high"]);
        assert_eq!(e.missing("power at C3"), ["high", "low"]);
        assert_eq!(e.missing("power from 1 to 30 Hz"), ["ch"]);
        // Only the digits of what the query names are names.
        assert_eq!(e.unstated("power at C3 to 30"), ["low"]);
    }

    #[test]
    fn a_choice_the_query_does_not_name_fails() {
        let mut e = units();
        e.checks.clear();
        let p = json!({"value": 5, "from": "km", "to": "mi"});
        assert_eq!(e.failed_check(&p, "5 of them").unwrap(), None);
        e.aliases = BTreeMap::from([
            ("km".to_string(), vec!["kilometers".to_string()]),
            ("mi".to_string(), vec!["miles".to_string()]),
        ]);
        e.validate().unwrap();
        for q in ["5 Kilometers in miles", "5km to mi"] {
            assert_eq!(e.failed_check(&p, q).unwrap(), None, "{q}");
        }
        assert!(e.failed_check(&p, "a 5 km walk east").unwrap().is_some());
        e.aliases.insert("parsec".into(), vec![]);
        assert!(e.validate().is_err());
    }
}
