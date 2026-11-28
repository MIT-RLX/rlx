// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An entry's aliases mined from confirmed queries: the words that queries
//! write for a choice they do not name.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;

use crate::Entry;

/// Words that stand for a choice of `entry`, by choice: each in at least
/// `support` of the `confirmed` queries (with their parameters) that take
/// the choice without naming it, in none that do not take it, and in none
/// of the entry's own texts. A word that fits two choices fits neither.
pub fn mine_aliases(
    entry: &Entry,
    confirmed: &[(String, Value)],
    support: usize,
) -> BTreeMap<String, Vec<String>> {
    let mut choices = Vec::new();
    crate::router::choices_in(&entry.params, &mut choices);
    let words = |t: &str| -> HashSet<String> {
        crate::lexical::words(t)
            .into_iter()
            .filter(|w| w.chars().all(char::is_alphabetic))
            .collect()
    };
    let own: HashSet<String> = std::iter::once(entry.template.as_str())
        .chain(entry.examples.iter().map(|e| e.query.as_str()))
        .flat_map(&words)
        .collect();
    let queries: Vec<(HashSet<String>, Vec<&str>)> = confirmed
        .iter()
        .map(|(q, p)| {
            let mut taken = Vec::new();
            crate::check::strings_in(p, &mut taken);
            (words(q), taken)
        })
        .collect();
    let mut found: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut owners: HashMap<String, usize> = HashMap::new();
    for c in &choices {
        let known = |w: &HashSet<String>| {
            let aliases = entry.aliases.get(*c).into_iter().flatten();
            std::iter::once(*c)
                .chain(aliases.map(String::as_str))
                .any(|n| words(n).iter().all(|x| w.contains(x)) && !words(n).is_empty())
        };
        let mut count: HashMap<&str, usize> = HashMap::new();
        for (w, taken) in &queries {
            if taken.contains(c) && !known(w) {
                for x in w {
                    *count.entry(x).or_default() += 1;
                }
            }
        }
        let mut mined: Vec<String> = count
            .into_iter()
            .filter(|(w, n)| {
                *n >= support
                    && !own.contains(*w)
                    && !queries
                        .iter()
                        .any(|(q, taken)| q.contains(*w) && !taken.contains(c))
            })
            .map(|(w, _)| w.to_string())
            .collect();
        mined.sort();
        for w in &mined {
            *owners.entry(w.clone()).or_default() += 1;
        }
        if !mined.is_empty() {
            found.insert(c.to_string(), mined);
        }
    }
    for mined in found.values_mut() {
        mined.retain(|w| owners[w] == 1);
    }
    found.retain(|_, mined| !mined.is_empty());
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::entries;
    use serde_json::json;

    #[test]
    fn a_word_only_a_choices_queries_write_is_its_alias() {
        let units = &entries()[0];
        let q = |q: &str, from: &str, to: &str| {
            (q.to_string(), json!({"value": 1, "from": from, "to": to}))
        };
        let seen = [
            q("1 kilometers as mi please", "km", "mi"),
            q("want 7 kilometers now as mi", "km", "mi"),
            q("4 mi as m please", "mi", "m"),
            q("9 mi as m now", "mi", "m"),
        ];
        let got = mine_aliases(units, &seen, 2);
        assert_eq!(
            got,
            BTreeMap::from([("km".to_string(), vec!["kilometers".to_string()])])
        );
        // Seen once is not enough.
        assert!(mine_aliases(units, &seen[..1], 2).is_empty());
    }
}
