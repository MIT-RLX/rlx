// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A query of several steps, each a cached problem, a later one taking an
//! earlier one's answer: a small LM writes the steps, every number of the
//! query kept and none added, and each is routed on its own. A step that
//! misses is the whole query's miss.

use anyhow::{Result, bail};
use rlx_runtime::model::Model;
use serde_json::{Value, json};

use crate::{CacheRouter, Routed, Solver};

/// Where a step takes the answer before it.
pub const ANSWER: &str = "{answer}";

/// Most steps of a plan.
const MAX_STEPS: usize = 4;

/// One step routed.
#[derive(Debug, Clone)]
pub struct Step {
    /// As routed, the answer before it written in.
    pub query: String,
    pub routed: Routed,
}

/// What a composed route gave.
#[derive(Debug, Clone)]
pub enum Composed {
    /// Every step answered; the last one's answer is the query's.
    Hit { answer: Value, steps: Vec<Step> },
    /// No plan, or a step that missed (the last of `steps`).
    Miss { reason: String, steps: Vec<Step> },
}

/// `query` as steps, written by `model` (a text generator), or why not.
pub fn plan(
    model: &mut dyn Model,
    query: &str,
) -> Result<std::result::Result<Vec<String>, String>> {
    let one = query.replace(['\n', '\r'], " ");
    let prompt = format!(
        "Split the query into steps, each a question of its own. A step that needs the result of \
         the step before it writes {ANSWER}. Keep every number; add none.\n\n\
         Query: double 4 and then subtract 3\n\
         JSON: {{\"steps\":[\"double 4\",\"subtract 3 from {ANSWER}\"]}}\n\n\
         Query: what is the sum of 2 and 5\n\
         JSON: {{\"steps\":[\"what is the sum of 2 and 5\"]}}\n\n\
         Query: {one}\nJSON: "
    );
    let schema = json!({"type": "object", "required": ["steps"], "properties": {"steps":
        {"type": "array", "minItems": 1, "maxItems": MAX_STEPS,
         "items": {"type": "string", "minLength": 1}}}});
    let text = model.generate_text(
        &prompt,
        &json!({"temperature": 0.0, "max_tokens": 128,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "plan", "schema": schema}}}),
    )?;
    let v: Value = serde_json::from_str(text.trim()).unwrap_or(Value::Null);
    let steps: Vec<String> = v["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.as_str().map(String::from))
        .collect();
    Ok(sound(query, &steps).map(|()| steps))
}

/// Whether `steps` say what `query` does: its numbers, each as often, and
/// an answer taken by every step after the first.
fn sound(query: &str, steps: &[String]) -> std::result::Result<(), String> {
    if steps.is_empty() {
        return Err("no steps".into());
    }
    let sorted = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v
    };
    let have = steps
        .iter()
        .flat_map(|s| crate::check::query_numbers(s))
        .collect();
    if sorted(have) != sorted(crate::check::query_numbers(query)) {
        return Err(format!("the steps' numbers are not the query's: {steps:?}"));
    }
    for (i, s) in steps.iter().enumerate() {
        if s.contains(ANSWER) != (i > 0) {
            return Err(format!(
                "step {i} of {steps:?}: {ANSWER} is for the steps after the first"
            ));
        }
    }
    Ok(())
}

/// The one number of `answer`: itself, or an object's only one.
fn number_of(answer: &Value) -> Option<f64> {
    match answer {
        Value::Number(n) => n.as_f64(),
        Value::Object(o) => {
            let mut n = o.values().filter_map(Value::as_f64);
            n.next().filter(|_| n.next().is_none())
        }
        _ => None,
    }
}

/// `query` planned and each step routed by `router`.
pub fn route_composed(
    router: &CacheRouter,
    query: &str,
    mut embedder: Option<&mut dyn Model>,
    extractor: &mut dyn Model,
    solver: &mut dyn Solver,
) -> Result<Composed> {
    let planned = match plan(extractor, query)? {
        Ok(steps) => steps,
        Err(reason) => {
            return Ok(Composed::Miss {
                reason,
                steps: Vec::new(),
            });
        }
    };
    let mut steps: Vec<Step> = Vec::new();
    let mut last: Option<Value> = None;
    for s in planned {
        let q = match &last {
            None => s,
            Some(a) => match number_of(a) {
                Some(n) => s.replace(ANSWER, &n.to_string()),
                None => {
                    let reason = format!("`{s}` takes one number, not {a}");
                    return Ok(Composed::Miss { reason, steps });
                }
            },
        };
        let e = embedder.as_mut().map(|e| &mut **e as &mut dyn Model);
        let routed = router.route_with(&q, e, extractor, solver)?;
        let answer = match &routed {
            Routed::Hit { answer, .. } => Some(answer.clone()),
            Routed::Miss { .. } => None,
        };
        let reason = format!("no entry answers `{q}`");
        steps.push(Step { query: q, routed });
        if answer.is_none() {
            return Ok(Composed::Miss { reason, steps });
        }
        last = answer;
    }
    match last {
        Some(answer) => Ok(Composed::Hit { answer, steps }),
        None => bail!("a plan has a step"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{answering, entries, writer};
    use crate::{Entry, RouterConfig};

    #[test]
    fn a_plan_keeps_the_querys_numbers() {
        let q = "convert 3 mi to km then take 20%";
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(sound(q, &s(&["convert 3 mi to km", "20% of {answer}"])).is_ok());
        for bad in [
            s(&["convert 3 mi to km"]),
            s(&["convert 3 mi to km", "20% of 5"]),
            s(&["convert 3 mi to km", "20% of 4"]),
            s(&["convert {answer} mi to km", "3 and 20% of {answer}"]),
            s(&[]),
        ] {
            assert!(sound(q, &bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_planned_query_is_written_as_steps() {
        let mut lm = writer(r#"{"steps":["add 1 to 2","add 3 to {answer}"]}"#);
        let got = plan(lm.as_mut(), "add 1 to 2, then 3").unwrap().unwrap();
        assert_eq!(got, ["add 1 to 2", "add 3 to {answer}"]);
    }

    #[test]
    fn answers_are_one_number() {
        assert_eq!(number_of(&json!(2.5)), Some(2.5));
        assert_eq!(number_of(&json!({"km": 4.8, "unit": "km"})), Some(4.8));
        assert_eq!(number_of(&json!({"lo": 1, "hi": 2})), None);
        assert_eq!(number_of(&json!("x")), None);
    }

    /// A plan that is not sound answers nothing.
    #[test]
    fn an_unsound_plan_is_a_miss() {
        let mut r = CacheRouter::new(RouterConfig::default());
        for e in entries() {
            r.add_unembedded(e).unwrap();
        }
        let mut lm = answering(&[]);
        // (The scripted extractor writes no plan.)
        let mut solve = |_: &Entry, p: &Value| -> Result<Value> { Ok(p.clone()) };
        let got = route_composed(&r, "convert 5 km to mi", None, lm.as_mut(), &mut solve);
        assert!(matches!(got.unwrap(), Composed::Miss { .. }));
    }
}
