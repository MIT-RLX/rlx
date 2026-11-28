// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Training pairs written by an agent ([`rlx_agent`]): an installed agent
//! CLI, given the entries (problem, parameter schema, checks, examples) and
//! some seed queries in a workspace, writes new `(query, params)` pairs to
//! `pairs.jsonl`, and checks them as it goes with `check_program` (the
//! `rlx-arc check-pairs` validator: [`check_pairs`]). What it leaves is read
//! back and kept only when the cache accepts it — the schema, the entry's
//! checks and its program — and its query is new (not a seed, not one held
//! out).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use rlx_agent::workspace::Workspace;
use rlx_agent::{AgentCli, AgentRun};
use serde_json::{Value, json};

use crate::sft::SftExample;
use crate::{Entry, Solver};

/// The file the agent writes, a pair a line: `{"entry", "query", "params"}`.
pub const PAIRS: &str = "pairs.jsonl";

/// Each line of `pairs` checked against `entries`: the pair, or why not.
pub fn check_pairs(
    entries: &[Entry],
    pairs: &str,
) -> Vec<(usize, std::result::Result<(String, String, Value), String>)> {
    let mut seen = HashSet::new();
    pairs
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let mut one = || -> std::result::Result<(String, String, Value), String> {
                let v: Value = serde_json::from_str(l).map_err(|e| format!("not JSON: {e}"))?;
                let id = v["entry"].as_str().ok_or("no \"entry\"")?;
                let query = v["query"].as_str().ok_or("no \"query\"")?.trim();
                let params = v.get("params").cloned().ok_or("no \"params\"")?;
                let entry = entries
                    .iter()
                    .find(|e| e.id == id)
                    .ok_or(format!("no entry `{id}`"))?;
                if query.is_empty() {
                    return Err("an empty query".into());
                }
                entry
                    .schema()
                    .map_err(|e| e.to_string())?
                    .check(&params)
                    .map_err(|e| format!("params break the schema: {e}"))?;
                if let Some(why) = entry
                    .failed_check(&params, query)
                    .map_err(|e| e.to_string())?
                {
                    return Err(format!("a check fails: {why}"));
                }
                if !seen.insert(query.to_lowercase()) {
                    return Err("a query already written".into());
                }
                Ok((id.to_string(), query.to_string(), params))
            };
            (i + 1, one())
        })
        .collect()
}

/// `pairs` but those giving, for the same entry, the answer of one of
/// `held`: what keeps a held-out set apart from pairs written elsewhere.
pub fn without_answers_of(pairs: Vec<SftExample>, held: &[SftExample]) -> Vec<SftExample> {
    let answer = |x: &SftExample| serde_json::from_str::<Value>(&x.completion).ok();
    pairs
        .into_iter()
        .filter(|p| {
            let a = answer(p);
            !held.iter().any(|h| {
                h.entry == p.entry
                    && (h.completion == p.completion || a.is_some() && a == answer(h))
            })
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct AgentDataConfig {
    pub cli: AgentCli,
    pub model: Option<String>,
    /// New pairs asked for each entry.
    pub per_entry: usize,
    pub max_budget_usd: Option<f64>,
    pub max_turns: Option<usize>,
    pub timeout: Option<Duration>,
    /// The `rlx-agent` executable (serves the workspace).
    pub agent_bin: PathBuf,
    /// The `rlx-arc` executable (`check-pairs`).
    pub check_bin: PathBuf,
}

/// What an agent's dataset run gave.
#[derive(Debug, Clone)]
pub struct AgentData {
    pub kept: Vec<SftExample>,
    /// Lines left out, and why.
    pub rejected: Vec<(usize, String)>,
    pub cost_usd: Option<f64>,
    pub turns: Option<u64>,
    pub final_text: Option<String>,
}

fn prompt(per_entry: usize, entries: usize) -> String {
    format!(
        "You are writing training data for a small model that turns a user's question into the \
         parameters of a known problem, as JSON.\n\n\
         The workspace has `entries.json` (each problem: its id, template, parameter schema, \
         checks and examples) and `seeds.jsonl` (questions already in the data). Write {per_entry} \
         NEW pairs for each of the {entries} entries to `{PAIRS}`, one JSON object a line: \
         {{\"entry\": <id>, \"query\": <a question>, \"params\": <its parameters>}}.\n\n\
         Make them varied and hard in the ways a small model gets wrong: other wordings and \
         registers (terse, chatty, a word problem), every option of each enum, units written \
         out or abbreviated, numbers as words where natural, the order of facts changed, \
         implied values (x^2 means a coefficient 1), choose vs. arrange vs. permute, n and k \
         given in either order. Every number in the params must be written in the query (or be \
         implied by it the way the examples show). Do not copy a seed or an example.\n\n\
         After writing, call `check_program` and fix or remove every line it rejects, until \
         it accepts them all. Then reply with one line: how many pairs you wrote."
    )
}

/// Ask an agent for new pairs (see the module docs). `exclude`: pairs
/// held out or tested on; neither their queries nor their answers come back
/// (another wording of a tested answer is a tested query).
pub fn agent_pairs(
    run_dir: &Path,
    entries: &[Entry],
    seeds: &[SftExample],
    exclude: &[SftExample],
    config: &AgentDataConfig,
    solver: &mut dyn Solver,
    on_event: impl FnMut(&rlx_agent::events::Event),
) -> Result<AgentData> {
    let ws = run_dir.join("workspace");
    std::fs::create_dir_all(&ws)?;
    std::fs::write(
        ws.join("entries.json"),
        serde_json::to_string_pretty(entries)?,
    )?;
    let seed_lines: Vec<String> = seeds
        .iter()
        .map(|s| json!({"entry": s.entry, "query": s.query}).to_string())
        .collect();
    std::fs::write(ws.join("seeds.jsonl"), seed_lines.join("\n") + "\n")?;
    std::fs::write(ws.join(PAIRS), "")?;
    let workspace =
        Workspace::new(&ws, [PAIRS.to_string(), "NOTES.md".to_string()]).with_check(vec![
            config.check_bin.display().to_string(),
            "check-pairs".into(),
        ]);
    // Not "workspace": the Claude CLI reserves that server name and drops
    // it, leaving the agent no tools.
    let server = workspace.server(
        "rlx_files",
        &config.agent_bin,
        &["workspace-mcp".to_string()],
    );
    let mut run = AgentRun::new(config.cli, run_dir, vec![server]);
    run.model = config.model.clone();
    run.max_turns = config.max_turns;
    run.max_budget_usd = config.max_budget_usd;
    run.timeout = config.timeout;
    run.prepare().map_err(|e| anyhow!(e))?;
    let out = run
        .run(&prompt(config.per_entry, entries.len()), on_event)
        .map_err(|e| anyhow!(e))?;
    let text = std::fs::read_to_string(run.workspace.join(PAIRS))
        .with_context(|| format!("the agent's {PAIRS}"))?;
    let banned: HashSet<String> = seeds
        .iter()
        .map(|s| s.query.to_lowercase())
        .chain(exclude.iter().map(|x| x.query.to_lowercase()))
        .chain(
            entries
                .iter()
                .flat_map(|e| e.examples.iter().map(|x| x.query.to_lowercase())),
        )
        .collect();
    let (mut kept, mut rejected) = (Vec::new(), Vec::new());
    for (line, r) in check_pairs(entries, &text) {
        match r {
            Ok((id, query, params)) => {
                let entry = entries.iter().find(|e| e.id == id).expect("checked");
                if banned.contains(&query.to_lowercase()) {
                    rejected.push((line, "a seed, example or held-out query".into()));
                } else if without_answers_of(vec![SftExample::new(entry, &query, &params)], exclude)
                    .is_empty()
                {
                    rejected.push((line, "a held-out answer".into()));
                } else if let Err(e) = solver.solve(entry, &params) {
                    rejected.push((line, format!("the program refuses it: {e:#}")));
                } else {
                    kept.push(SftExample::new(entry, &query, &params));
                }
            }
            Err(why) => rejected.push((line, why)),
        }
    }
    Ok(AgentData {
        kept,
        rejected,
        cost_usd: out.summary.cost_usd,
        turns: out.summary.num_turns,
        final_text: out.summary.final_text.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::entries;

    /// What the agent's `check_program` says, line by line: accepted pairs,
    /// and each rejection's reason.
    #[test]
    fn pairs_are_checked_line_by_line() {
        let es = entries();
        let text = [
            r#"{"entry": "units.length", "query": "how many km is 3 mi", "params": {"value": 3, "from": "mi", "to": "km"}}"#,
            r#"{"entry": "units.length", "query": "3 furlongs in km", "params": {"value": 3, "from": "furlong", "to": "km"}}"#,
            r#"{"entry": "nope", "query": "q", "params": {}}"#,
            "",
            r#"not json"#,
            r#"{"entry": "units.length", "query": "How many km is 3 mi", "params": {"value": 3, "from": "mi", "to": "km"}}"#,
        ]
        .join("\n");
        let got = check_pairs(&es, &text);
        assert_eq!(got.len(), 5, "the blank line is skipped");
        assert!(got[0].1.is_ok());
        assert_eq!(got[0].0, 1);
        assert!(got[1].1.as_ref().unwrap_err().contains("schema"));
        assert!(got[2].1.as_ref().unwrap_err().contains("no entry"));
        assert_eq!(got[3].0, 5);
        assert!(got[3].1.as_ref().unwrap_err().contains("not JSON"));
        assert!(got[4].1.as_ref().unwrap_err().contains("already written"));
    }

    /// Another wording, or key order, of a held-out answer is left out; the
    /// same answer of another entry is not.
    #[test]
    fn held_out_answers_are_left_out_whatever_the_wording() {
        let x = |entry: &str, completion: &str| SftExample {
            entry: entry.into(),
            query: "q".into(),
            completion: completion.into(),
        };
        let held = [x("a", r#"{"n": 5, "op": "arrange"}"#)];
        let pairs = vec![
            x("a", r#"{"op":"arrange","n":5}"#),
            x("a", r#"{"op":"arrange","n":6}"#),
            x("b", r#"{"op":"arrange","n":5}"#),
        ];
        assert_eq!(without_answers_of(pairs.clone(), &held), pairs[1..]);
    }
}
