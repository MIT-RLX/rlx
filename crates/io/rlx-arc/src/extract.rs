// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An entry's parameters from a query: a small LM writes them as JSON,
//! decoding kept to the entry's schema, and the value is checked before it
//! is used.

use anyhow::{Result, ensure};
use rlx_runtime::model::Model;
use serde_json::{Value, json};

use crate::{Entry, Example};

/// What extraction gave.
#[derive(Debug, Clone, PartialEq)]
pub enum Extracted {
    /// Parameters the entry's schema and checks admit.
    Params(Value),
    /// No admitted parameters (the text ran out before the value closed,
    /// or does not check): the query is a miss for this entry.
    Miss { text: String, reason: String },
}

/// The prompt the extractor completes: the entry's class and schema, its
/// examples as solved turns, then `query`.
pub fn extraction_prompt(entry: &Entry, query: &str) -> String {
    let all: Vec<&Example> = entry.examples.iter().collect();
    extraction_prompt_with(entry, query, &all)
}

fn line(s: &str) -> String {
    s.replace(['\n', '\r'], " ")
}

fn header(entry: &Entry) -> String {
    format!(
        "Write the parameters of the query as JSON.\nProblem: {}\nParameters: {}\n",
        line(&entry.template),
        entry.decoding_params()
    )
}

/// [`extraction_prompt`] showing `examples` only.
pub fn extraction_prompt_with(entry: &Entry, query: &str, examples: &[&Example]) -> String {
    let mut p = header(entry);
    for ex in examples {
        p += &format!(
            "\nQuery: {}\nJSON: {}\n",
            line(&ex.query),
            entry.render_params(&ex.params)
        );
    }
    p += &format!("\nQuery: {}\nJSON: ", line(query));
    p
}

/// The parameters of `query` for `entry`, written by `model` (a text
/// generator with a tokenizer), decoding kept to the entry's schema in its
/// parameter order, then checked against the schema and the entry's
/// checks. `options` are the model's sampling options (greedy and 256
/// tokens unless they say otherwise), and:
///
/// - `candidates` (1): when a parse fails a check, up to this many in all
///   are decoded, the later ones sampled (seeded), and the first that
///   checks is taken;
/// - `max_examples`: show only the examples sharing the most words with
///   the query (all by default);
/// - `abstain` (false): the model may write `null`, the query asking
///   something else, which is a miss (one trained on refusals,
///   `SftExample::refusal`: an untrained one may overuse it);
/// - `abstain_min` (0): a `null` whose probability under the prompt is
///   below this is not taken: decoding is redone with `null` not admitted
///   (not with `chat`);
/// - `settle_named` (false): when the query's names leave one value
///   ([`Entry::only_value`]), it is taken without the model, which then
///   neither writes nor refuses it;
/// - `chat` (false): put the instructions and examples through the model's
///   chat template as turns, `chat_prefix` written after it (a model's
///   no-reasoning marker, say).
pub fn extract(
    model: &mut dyn Model,
    entry: &Entry,
    query: &str,
    options: &Value,
) -> Result<Extracted> {
    extract_with(model, entry, query, None, options)
}

/// `query` extracted for each of `entries` at once, as [`extract`](fn@crate::extract::extract): for a
/// model that mostly writes the schema unaided (a fine-tuned one). See
/// [`extract_batch_with`].
pub fn extract_batch(
    model: &mut dyn Model,
    entries: &[&Entry],
    query: &str,
    options: &Value,
) -> Result<Vec<Extracted>> {
    let asked: Vec<(&Entry, Option<Vec<&Example>>)> = entries.iter().map(|e| (*e, None)).collect();
    extract_batch_with(model, &asked, query, options)
}

/// [`extract_batch`] showing each entry's examples as [`extract_with`] does.
/// Every entry is decoded freely in one batch ([`Model::generate_batch`]).
/// Text that is already what decoding kept to the schema writes is settled
/// by the checks; any other entry is extracted on its own. So is every entry
/// when the options ask for what a batch does not do (`chat`, sampling).
/// The two decodings can part only where partial-token credit would lift
/// another token over the likeliest, or a batched step rounds differently.
pub fn extract_batch_with(
    model: &mut dyn Model,
    entries: &[(&Entry, Option<Vec<&Example>>)],
    query: &str,
    options: &Value,
) -> Result<Vec<Extracted>> {
    let alone = |model: &mut dyn Model, (e, shown): &(&Entry, Option<Vec<&Example>>)| {
        extract_with(model, e, query, shown.as_deref(), options)
    };
    if entries.len() < 2 || !batchable(options) {
        return entries.iter().map(|e| alone(&mut *model, e)).collect();
    }
    let prompts: Vec<String> = entries
        .iter()
        .map(|(e, given)| {
            extraction_prompt_with(e, query, &shown(e, query, given.as_deref(), options))
        })
        .collect();
    let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let tokens = options.get("max_tokens").cloned().unwrap_or(json!(256));
    let free = json!({"temperature": 0.0, "max_tokens": tokens});
    let texts = model.generate_batch(&refs, &free)?;
    ensure!(
        texts.len() == entries.len(),
        "{} texts for {} prompts",
        texts.len(),
        entries.len()
    );
    let mut out = Vec::with_capacity(entries.len());
    for (asked, text) in entries.iter().zip(&texts) {
        if option_is(options, "settle_named")
            && let Some(value) = asked.0.only_value(query)
        {
            out.push(Extracted::Params(value));
            continue;
        }
        out.push(match settled(asked.0, query, text, options)? {
            Some(got) => got,
            None => alone(&mut *model, asked)?,
        });
    }
    Ok(out)
}

/// Whether a batch of free greedy texts stands for what `options` ask.
fn batchable(options: &Value) -> bool {
    options.as_object().is_none_or(|o| {
        o.iter().all(|(k, v)| match k.as_str() {
            "candidates"
            | "max_examples"
            | "chat_prefix"
            | "abstain"
            | "abstain_min"
            | "settle_named"
            | "max_tokens"
            | "partial_token_credit"
            | "speculate" => true,
            "chat" => v == &json!(false),
            "temperature" => v.as_f64() == Some(0.0),
            _ => false,
        })
    })
}

/// What freely decoded `text` settles: its parameters, or the miss that
/// decoding kept to the schema comes to as well. `None`: to be extracted on
/// its own (not the schema's value as written, or more candidates to try).
fn settled(entry: &Entry, query: &str, text: &str, options: &Value) -> Result<Option<Extracted>> {
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let Some(Ok(value)) = values.next() else {
        return Ok(None);
    };
    let written = &text[..values.byte_offset()];
    if value.is_null() && option_is(options, "abstain") {
        if abstain_min(options) > 0.0 {
            return Ok(None);
        }
        return Ok(Some(Extracted::Miss {
            text: written.to_string(),
            reason: REFUSED.into(),
        }));
    }
    // Its keys in the schema's order, nothing written twice.
    let bare = |s: &str| s.split_whitespace().collect::<String>();
    if !written.starts_with('{')
        || bare(written) != bare(&entry.render_params(&value))
        || entry.schema()?.check(&value).is_err()
    {
        return Ok(None);
    }
    Ok(match entry.failed_check(&value, query)? {
        None => Some(Extracted::Params(value)),
        Some(_) if candidates(options) > 1 || entry.narrows(query) => None,
        Some(c) => Some(Extracted::Miss {
            text: written.to_string(),
            reason: format!("check `{c}` fails for {written}"),
        }),
    })
}

/// Why a model's `null` is a miss.
const REFUSED: &str = "the query asks something else";

fn option_is(options: &Value, key: &str) -> bool {
    options.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn abstain_min(options: &Value) -> f64 {
    options
        .get("abstain_min")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

fn candidates(options: &Value) -> u64 {
    let asked = options.get("candidates").and_then(Value::as_u64);
    asked.unwrap_or(1).max(1)
}

/// The examples shown: those given, or as `max_examples` asks.
fn shown<'e>(
    entry: &'e Entry,
    query: &str,
    given: Option<&[&'e Example]>,
    options: &Value,
) -> Vec<&'e Example> {
    match (given, options.get("max_examples").and_then(Value::as_u64)) {
        (Some(e), _) => e.to_vec(),
        (None, Some(k)) => entry.nearest_examples(query, k as usize),
        (None, None) => entry.examples.iter().collect(),
    }
}

/// [`extract`](fn@crate::extract::extract) showing `examples` (picked elsewhere, nearest by embedding,
/// say) instead of choosing them.
pub fn extract_with(
    model: &mut dyn Model,
    entry: &Entry,
    query: &str,
    examples: Option<&[&Example]>,
    options: &Value,
) -> Result<Extracted> {
    if option_is(options, "settle_named")
        && let Some(value) = entry.only_value(query)
    {
        return Ok(Extracted::Params(value));
    }
    let schema = entry.schema()?;
    let get = |k: &str| options.get(k);
    let candidates = candidates(options);
    let shown = shown(entry, query, examples, options);
    let chat = option_is(options, "chat");
    let mut base = json!({"temperature": 0.0, "max_tokens": 256});
    if let (Some(o), Some(caller)) = (base.as_object_mut(), options.as_object()) {
        for (k, v) in caller {
            if ![
                "candidates",
                "max_examples",
                "chat",
                "chat_prefix",
                "abstain",
                "abstain_min",
                "settle_named",
            ]
            .contains(&k.as_str())
            {
                o.insert(k.clone(), v.clone());
            }
        }
    }
    let abstain = option_is(options, "abstain");
    let written = match abstain {
        true => json!({"anyOf": [entry.decoding_params_for(query), {"type": "null"}]}),
        false => entry.decoding_params_for(query),
    };
    base["response_format"] = json!({
        "type": "json_schema",
        "json_schema": {"name": entry.id, "schema": written},
    });
    let prompt = if chat {
        let mut messages = vec![json!({"role": "system", "content": header(entry)})];
        for ex in &shown {
            messages
                .push(json!({"role": "user", "content": format!("Query: {}", line(&ex.query))}));
            messages.push(json!({"role": "assistant", "content": entry.render_params(&ex.params)}));
        }
        messages.push(json!({"role": "user", "content": format!("Query: {}", line(query))}));
        base["messages"] = Value::Array(messages);
        get("chat_prefix")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    } else {
        extraction_prompt_with(entry, query, &shown)
    };
    let mut misses = Vec::new();
    let mut last_text = String::new();
    for i in 0..candidates {
        let mut opts = base.clone();
        if i > 0 {
            opts["temperature"] = json!(0.7);
            opts["top_p"] = json!(0.95);
            opts["seed"] = json!(i);
        }
        let mut text = model.generate_text(&prompt, &opts)?;
        if abstain && !chat && text.trim() == "null" && abstain_min(options) > 0.0 {
            let p: f32 = model.text_logprob(&prompt, "null")?.iter().sum();
            if f64::from(p.exp()) < abstain_min(options) {
                opts["response_format"]["json_schema"]["schema"] = entry.decoding_params_for(query);
                text = model.generate_text(&prompt, &opts)?;
            }
        }
        last_text = text.clone();
        let value: Value = match serde_json::from_str(text.trim()) {
            Ok(v) => v,
            Err(e) => {
                misses.push(format!("not one whole JSON value: {e}"));
                continue;
            }
        };
        if abstain && value.is_null() {
            misses.push(REFUSED.into());
            break;
        }
        if let Err(reason) = schema.check(&value) {
            misses.push(reason);
            continue;
        }
        match entry.failed_check(&value, query)? {
            None => return Ok(Extracted::Params(value)),
            Some(c) => misses.push(format!("check `{c}` fails for {text}")),
        }
    }
    Ok(Extracted::Miss {
        text: last_text,
        reason: misses.join("; "),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{entries, writer};

    #[test]
    fn a_refusal_is_a_miss_only_when_asked_for() {
        let e = entry();
        let ask = |text: &str, abstain: bool| {
            let o = json!({"max_tokens": 64, "abstain": abstain});
            extract(writer(text).as_mut(), &e, "a poem", &o).unwrap()
        };
        let Extracted::Miss { reason, .. } = ask("null", true) else {
            panic!("a refusal")
        };
        assert!(reason.contains("something else"));
        let written = r#"{"count":5,"from":"km","to":"mi"}"#;
        assert!(matches!(ask(written, true), Extracted::Params(_)));
        assert!(!matches!(ask("null", false), Extracted::Params(v) if v.is_null()));
    }

    /// A `null` less likely than `abstain_min` is decoded again without it.
    #[test]
    fn an_unsure_refusal_is_not_taken() {
        let e = entry();
        let refused = |min: f64| {
            let o = json!({"max_tokens": 64, "abstain": true, "abstain_min": min});
            let got = extract(writer("null").as_mut(), &e, "a poem", &o).unwrap();
            matches!(got, Extracted::Miss { reason, .. } if reason == REFUSED)
        };
        assert!(refused(0.0) && refused(0.5));
        assert!(!refused(1.0));
        let o = json!({"abstain": true, "abstain_min": 0.5});
        assert_eq!(settled(&e, "q", "null", &o).unwrap(), None);
    }

    /// With `settle_named`, a value the names leave is taken however the
    /// model would refuse it.
    #[test]
    fn a_named_value_is_settled_without_the_model() {
        let e: Entry = serde_json::from_value(json!({
            "id": "paint", "template": "{colour}", "program": "paint",
            "params": {"type": "object", "required": ["colour"],
                       "properties": {"colour": {"enum": ["red", "blue"]}}},
            "aliases": {"red": ["crimson"], "blue": []},
        }))
        .unwrap();
        let o = |on: bool| json!({"abstain": true, "settle_named": on});
        let got = extract(writer("null").as_mut(), &e, "some crimson", &o(true)).unwrap();
        assert_eq!(got, Extracted::Params(json!({"colour": "red"})));
        let got = extract(writer("null").as_mut(), &e, "some crimson", &o(false)).unwrap();
        assert!(matches!(got, Extracted::Miss { .. }));
        let got = extract(writer("null").as_mut(), &e, "some colour", &o(true)).unwrap();
        assert!(matches!(got, Extracted::Miss { .. }));
    }

    /// What the free batch writes is kept when it checks.
    #[test]
    fn a_batch_gives_what_one_by_one_does() {
        let es = entries();
        let all: Vec<&Entry> = es.iter().collect();
        let q = "convert 12 mi to km";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        let table = [("convert", q, a)];
        let o = json!({"max_tokens": 48});
        let batch = extract_batch(crate::testing::answering(&table).as_mut(), &all, q, &o).unwrap();
        for (e, got) in es.iter().zip(batch) {
            let one = extract(crate::testing::answering(&table).as_mut(), e, q, &o).unwrap();
            match (&got, &one) {
                (Extracted::Params(a), Extracted::Params(b)) => assert_eq!(a, b),
                (Extracted::Miss { .. }, Extracted::Miss { .. }) => {}
                _ => panic!("{got:?} vs {one:?}"),
            }
        }
    }

    /// A check's miss is settled in the batch; what the schema would write
    /// otherwise, more candidates and a refusal's `null` are told apart.
    #[test]
    fn free_text_settles_only_what_the_schema_writes() {
        let mut e = entry();
        e.checks = vec!["from != to".into()];
        let o = json!({});
        let at = |text: &str, o: &Value| settled(&e, "q", text, o).unwrap();
        let good = r#"{"count": 2, "from": "km", "to": "mi"}"#;
        let more = format!("{good}\n\nQuery: more");
        assert!(matches!(at(&more, &o), Some(Extracted::Params(_))));
        let same = r#"{"count":2,"from":"km","to":"km"}"#;
        let Some(Extracted::Miss { reason, .. }) = at(same, &o) else {
            panic!("a failed check")
        };
        assert!(reason.contains("check `from != to`"), "{reason}");
        assert_eq!(at(same, &json!({"candidates": 3})), None);
        for other in [
            "",
            "null",
            r#"{"count": 2, "from": "km""#,
            r#"{"from":"km","to":"mi","count":2}"#,
            r#"{"count":2,"count":2,"from":"km","to":"mi"}"#,
            r#"{"count":2,"from":"ft","to":"mi"}"#,
        ] {
            assert_eq!(at(other, &o), None, "{other}");
        }
        let refused = at("null", &json!({"abstain": true}));
        assert!(matches!(refused, Some(Extracted::Miss { .. })));
        assert!(
            batchable(&json!({"candidates": 3, "temperature": 0, "speculate": "auto"}))
                && batchable(&Value::Null)
        );
        for o in [
            json!({"chat": true}),
            json!({"temperature": 0.5}),
            json!({"top_k": 4}),
        ] {
            assert!(!batchable(&o), "{o}");
        }
    }

    fn entry() -> Entry {
        serde_json::from_value(json!({
            "id": "units.length",
            "template": "convert {count} values from {from} to {to}",
            "params": {
                "type": "object",
                "properties": {
                    "from": {"enum": ["km", "mi", "m"]},
                    "to": {"enum": ["km", "mi", "m"]},
                    "count": {"type": "integer", "minimum": 1, "maximum": 600}
                },
                "required": ["from", "to"]
            },
            "program": "convert_length",
            "examples": [{"query": "km to mi", "params": {"from": "km", "to": "mi"}}]
        }))
        .unwrap()
    }

    #[test]
    fn the_prompt_shows_the_class_schema_and_examples() {
        let p = extraction_prompt(&entry(), "mi\nto km");
        assert!(p.starts_with("Write the parameters"));
        assert!(p.contains("Problem: convert {count} values from {from} to {to}"));
        let shown = p.lines().find(|l| l.starts_with("JSON: {")).unwrap();
        assert!(
            shown.contains(r#""from":"km""#) && shown.contains(r#""to":"mi""#),
            "{p}"
        );
        assert!(p.ends_with("Query: mi to km\nJSON: "));
    }

    #[test]
    fn admitted_parameters_come_back() {
        let mut m = writer(r#"{"count": 30, "from": "mi", "to": "km"}"#);
        let got = extract(m.as_mut(), &entry(), "30 values from mi to km", &json!({})).unwrap();
        assert_eq!(
            got,
            Extracted::Params(json!({"from": "mi", "to": "km", "count": 30}))
        );
    }

    /// The model reaches for `ft` and `900`; decoding keeps it to the
    /// schema (`km`, from the likeliest admitted letters, and a two-digit
    /// number). Admitted is not right: that is for the entry's checks.
    #[test]
    fn decoding_keeps_a_wayward_model_admitted() {
        let mut m = writer(r#"{"count": 900, "from": "ft", "to": "km"}"#);
        let got = extract(m.as_mut(), &entry(), "900 values from ft to km", &json!({})).unwrap();
        let Extracted::Params(p) = got else {
            panic!("{got:?}");
        };
        assert_eq!(p["from"], "km");
        let s = p["count"].as_i64().unwrap();
        assert!((1..=600).contains(&s), "{p}");
    }

    /// A parse failing the entry's check is a miss; with candidates, a
    /// sampled one that checks is taken instead.
    #[test]
    fn a_failed_check_is_a_miss_or_the_next_candidate() {
        let mut e = entry();
        e.checks = vec!["from != to".into()];
        let mut m = writer(r#"{"count": 2, "from": "km", "to": "km"}"#);
        let got = extract(m.as_mut(), &e, "2 values from km to km", &json!({})).unwrap();
        let Extracted::Miss { reason, .. } = got else {
            panic!("{got:?}");
        };
        assert!(reason.contains("check `from != to`"), "{reason}");
        // The prompt shows examples in the entry's order.
        let p = extraction_prompt(&e, "q");
        assert!(p.contains(r#"JSON: {"from":"km","to":"mi"}"#), "{p}");
        assert!(
            e.param_order().is_empty(),
            "no order unless the entry gives one"
        );
    }

    #[test]
    fn running_out_of_tokens_is_a_miss() {
        let mut m = writer(r#"{"from": "mi", "to": "km"}"#);
        let got = extract(m.as_mut(), &entry(), "mi to km", &json!({"max_tokens": 8})).unwrap();
        let Extracted::Miss { text, reason } = got else {
            panic!("{got:?}");
        };
        assert_eq!(text, r#"{"from":"#);
        assert!(reason.contains("whole JSON"), "{reason}");
    }
}
