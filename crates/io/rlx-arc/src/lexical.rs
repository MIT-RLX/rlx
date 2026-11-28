// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Words, not vectors: a BM25 index over each entry's keys (its template and
//! example queries), and a query's **shape** — its words with every number
//! masked — for the router's cheapest tiers. Microseconds, no model.

use std::collections::{HashMap, HashSet};

/// A query's words: lowercased runs of letters and digits, a run with a
/// digit masked as `#` (the parameters vary, the problem does not); a
/// template's `{placeholders}` left out.
pub fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            let w = if cur.chars().any(|c| c.is_ascii_digit()) {
                "#".to_string()
            } else {
                cur.to_lowercase()
            };
            out.push(w);
            cur.clear();
        }
    };
    for c in text.chars() {
        match c {
            '{' => {
                flush(&mut cur, &mut out);
                depth += 1;
            }
            '}' => {
                depth = depth.saturating_sub(1);
                cur.clear();
            }
            c if depth > 0 => {
                let _ = c;
            }
            c if c.is_alphanumeric() || c == '.' && cur.chars().any(|d| d.is_ascii_digit()) => {
                // A number ends at a letter: `5km`, `9x`.
                if c.is_alphabetic() && cur.starts_with(|d: char| d.is_ascii_digit()) {
                    flush(&mut cur, &mut out);
                }
                cur.push(c)
            }
            // Marks that say what is asked, as words of their own.
            '%' => {
                flush(&mut cur, &mut out);
                out.push("percent".into());
            }
            '^' | '=' => {
                flush(&mut cur, &mut out);
                out.push(c.into());
            }
            _ => flush(&mut cur, &mut out),
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// The query's shape: its words, numbers masked, as one string. Two
/// queries of one shape ask the same problem of other numbers.
pub fn shape(query: &str) -> String {
    words(query).join(" ")
}

/// BM25 over labelled documents; a label (an entry) may hold several.
#[derive(Debug, Clone, Default)]
pub struct LexicalIndex {
    docs: Vec<(String, HashMap<String, f32>, f32)>,
    df: HashMap<String, usize>,
    total_len: f32,
    /// Words a label's parameters are named by ([`Self::add_names`]).
    names: HashMap<String, HashSet<String>>,
}

const K1: f32 = 1.2;
const B: f32 = 0.75;

impl LexicalIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Index `text` under `label`.
    pub fn add(&mut self, label: &str, text: &str) {
        let mut tf: HashMap<String, f32> = HashMap::new();
        let ws = words(text);
        for w in &ws {
            *tf.entry(w.clone()).or_default() += 1.0;
        }
        for w in tf.keys() {
            *self.df.entry(w.clone()).or_default() += 1;
        }
        self.total_len += ws.len() as f32;
        self.docs.push((label.to_string(), tf, ws.len() as f32));
    }

    /// The words of `text` name one of `label`'s parameter choices: each in
    /// a query counts for it as a word once in a document of ordinary
    /// length, unless another label's texts use the word (`in`, `to`).
    pub fn add_names(&mut self, label: &str, text: &str) {
        let names = self.names.entry(label.to_string()).or_default();
        for w in words(text) {
            if w != "#" && names.insert(w.clone()) {
                *self.df.entry(w).or_default() += 1;
            }
        }
    }

    /// Every label's best document score for `query` (its names' words
    /// counted with each), best first (ties by label).
    pub fn scores(&self, query: &str) -> Vec<(String, f32)> {
        if self.docs.is_empty() {
            return Vec::new();
        }
        let avg = (self.total_len / self.docs.len() as f32).max(1.0);
        // The names of a label are one more text.
        let n = (self.docs.len() + self.names.len()) as f32;
        let mut q = words(query);
        q.sort();
        q.dedup();
        let idf = |w: &str| {
            let df = self.df.get(w).copied().unwrap_or(0) as f32;
            (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
        };
        let shared = |w: &str, label: &str| {
            self.docs
                .iter()
                .any(|(l, tf, _)| l != label && tf.contains_key(w))
        };
        let named: HashMap<&str, HashSet<&str>> = self
            .names
            .iter()
            .map(|(label, names)| {
                let hit = q
                    .iter()
                    .filter(|w| names.contains(*w) && !shared(w, label))
                    .map(String::as_str)
                    .collect();
                (label.as_str(), hit)
            })
            .collect();
        let mut best: HashMap<&str, f32> = HashMap::new();
        for (label, tf, len) in &self.docs {
            let mut s = 0.0;
            for w in &q {
                let f = tf.get(w).copied().unwrap_or(0.0);
                let text = f * (K1 + 1.0) / (f + K1 * (1.0 - B + B * len / avg));
                let name = named
                    .get(label.as_str())
                    .is_some_and(|h| h.contains(w.as_str()));
                s += idf(w) * text.max(f32::from(u8::from(name)));
            }
            let e = best.entry(label.as_str()).or_insert(0.0);
            if s > *e {
                *e = s;
            }
        }
        let mut out: Vec<(String, f32)> =
            best.into_iter().map(|(l, s)| (l.to_string(), s)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_mask_numbers_and_drop_placeholders() {
        assert_eq!(
            words("Convert 12.5 Miles to {to}!"),
            ["convert", "#", "miles", "to"]
        );
        assert_eq!(shape("convert 3 km to mi"), shape("Convert 250 km to mi"));
        assert_ne!(shape("convert 3 km to mi"), shape("convert 3 mi to km"));
        assert_eq!(
            words("solve 9x^2 - 9 = 0"),
            ["solve", "#", "x", "^", "#", "#", "=", "#"]
        );
        assert_eq!(words("5km at 3%"), ["#", "km", "at", "#", "percent"]);
    }

    /// A choice's names find its label; a word other texts use does not.
    #[test]
    fn names_find_their_label() {
        let mut ix = LexicalIndex::new();
        ix.add("units", "convert {value} {from} to {to}");
        ix.add("order", "in how many orders can 4 people stand");
        for n in ["ft", "feet", "in", "inches", "m", "meters"] {
            ix.add_names("units", n);
        }
        let s = ix.scores("8.5 feet as inches");
        assert_eq!(s[0].0, "units");
        assert!(s[0].1 > 1.5, "{s:?}");
        let s = ix.scores("in");
        assert_eq!((s[0].0.as_str(), s[1].1), ("order", 0.0));
    }

    #[test]
    fn bm25_ranks_the_entry_sharing_rare_words() {
        let mut ix = LexicalIndex::new();
        ix.add("units", "convert {value} {from} to {to}");
        ix.add("units", "convert 5 km to mi");
        ix.add("count", "how many ways to pick 2 of 6");
        ix.add("pct", "what is 20% of 150");
        let s = ix.scores("how many ways can 5 books be arranged");
        assert_eq!(s[0].0, "count");
        let s = ix.scores("convert 12 miles to km");
        assert_eq!(s[0].0, "units");
        assert!(
            ix.scores("a poem about autumn")
                .iter()
                .all(|(_, v)| *v == 0.0)
        );
    }
}
