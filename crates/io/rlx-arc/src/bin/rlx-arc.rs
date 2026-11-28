// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `rlx-arc check-pairs <dir>`: each line of `<dir>/pairs.jsonl` checked
//! against `<dir>/entries.json` (an agent's `check_program`, see
//! `rlx_arc::agent_data`). Exit 1 when any line is rejected.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some("check-pairs"), Some(dir)) = (args.first().map(String::as_str), args.last()) else {
        eprintln!("usage: rlx-arc check-pairs <dir>");
        std::process::exit(2);
    };
    let dir = std::path::Path::new(dir);
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name)).unwrap_or_else(|e| {
            eprintln!("{name}: {e}");
            std::process::exit(2)
        })
    };
    let entries: Vec<rlx_arc::Entry> =
        serde_json::from_str(&read("entries.json")).unwrap_or_else(|e| {
            eprintln!("entries.json: {e}");
            std::process::exit(2)
        });
    let results = rlx_arc::agent_data::check_pairs(&entries, &read(rlx_arc::agent_data::PAIRS));
    let mut by_entry: std::collections::BTreeMap<String, usize> = Default::default();
    let mut bad = 0;
    for (line, r) in &results {
        match r {
            Ok((id, _, _)) => *by_entry.entry(id.clone()).or_default() += 1,
            Err(why) => {
                bad += 1;
                println!("line {line}: {why}");
            }
        }
    }
    println!(
        "{} of {} lines accepted",
        results.len() - bad,
        results.len()
    );
    for (id, n) in &by_entry {
        println!("  {id}: {n}");
    }
    std::process::exit(if bad > 0 { 1 } else { 0 });
}
