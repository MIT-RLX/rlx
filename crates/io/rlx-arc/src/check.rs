// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An entry's checks: conditions on extracted parameters that a JSON
//! Schema cannot state, in a small language.
//!
//! ```text
//! check  = or
//! or     = and ("or" and)*
//! and    = not ("and" not)*
//! not    = "not" not | atom
//! atom   = "(" check ")" | "has(" name ")" | "numbers_used" | term op term
//! op     = "<" | "<=" | ">" | ">=" | "==" | "!="
//! term   = name | number | "string"
//! ```
//!
//! A comparison naming a parameter the extraction left out holds (there is
//! nothing to compare); `has(name)` asks whether it is there.
//! `numbers_used` holds when every number in the query is a parameter's
//! value, or a parameter's value as a percentage (`95%` → `0.95`), numbers
//! after `^` (exponents) aside. `numbers_grounded` is the reverse: every
//! number in the parameters is in the query (so, or as a percentage), 0 and
//! 1 aside (implied: `x^2`, no constant term) — it catches a value copied
//! from an example or computed rather than stated.

use anyhow::{Result, bail, ensure};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq)]
enum Term {
    Name(String),
    Num(f64),
    Str(String),
}

#[derive(Debug, Clone, PartialEq)]
enum Expr {
    Or(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
    Has(String),
    NumbersUsed,
    NumbersGrounded,
    Cmp(Term, String, Term),
}

/// A parsed check.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    source: String,
    expr: Expr,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Num(f64),
    Str(String),
    Op(String),
    Open,
    Close,
}

fn lex(s: &str) -> Result<Vec<Tok>> {
    let c: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '(' {
            out.push(Tok::Open);
            i += 1;
        } else if ch == ')' {
            out.push(Tok::Close);
            i += 1;
        } else if ch == '"' {
            let start = i + 1;
            let end = (start..c.len())
                .find(|&j| c[j] == '"')
                .ok_or_else(|| anyhow::anyhow!("`{s}`: an unclosed string"))?;
            out.push(Tok::Str(c[start..end].iter().collect()));
            i = end + 1;
        } else if "<>=!".contains(ch) {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let op = if ["<=", ">=", "==", "!="].contains(&two.as_str()) {
                two
            } else if ch == '<' || ch == '>' {
                ch.to_string()
            } else {
                bail!("`{s}`: `{ch}` is not an operator")
            };
            i += op.len();
            out.push(Tok::Op(op));
        } else if ch.is_ascii_digit() || ch == '-' || ch == '.' {
            let start = i;
            i += 1;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            let t: String = c[start..i].iter().collect();
            out.push(Tok::Num(
                t.parse()
                    .map_err(|_| anyhow::anyhow!("`{s}`: `{t}` is not a number"))?,
            ));
        } else if ch.is_alphanumeric() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_' || c[i] == '.') {
                i += 1;
            }
            out.push(Tok::Word(c[start..i].iter().collect()));
        } else {
            bail!("`{s}`: unexpected `{ch}`");
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    at: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }

    fn word(&self, w: &str) -> bool {
        matches!(self.peek(), Some(Tok::Word(x)) if x == w)
    }

    fn or(&mut self) -> Result<Expr> {
        let mut e = self.and()?;
        while self.word("or") {
            self.at += 1;
            e = Expr::Or(Box::new(e), Box::new(self.and()?));
        }
        Ok(e)
    }

    fn and(&mut self) -> Result<Expr> {
        let mut e = self.not()?;
        while self.word("and") {
            self.at += 1;
            e = Expr::And(Box::new(e), Box::new(self.not()?));
        }
        Ok(e)
    }

    fn not(&mut self) -> Result<Expr> {
        if self.word("not") {
            self.at += 1;
            return Ok(Expr::Not(Box::new(self.not()?)));
        }
        self.atom()
    }

    fn term(&mut self) -> Result<Term> {
        let t = match self.peek() {
            Some(Tok::Word(w)) => Term::Name(w.clone()),
            Some(Tok::Num(n)) => Term::Num(*n),
            Some(Tok::Str(s)) => Term::Str(s.clone()),
            other => bail!("expected a name, number or string, not {other:?}"),
        };
        self.at += 1;
        Ok(t)
    }

    fn atom(&mut self) -> Result<Expr> {
        match self.peek() {
            Some(Tok::Open) => {
                self.at += 1;
                let e = self.or()?;
                ensure!(self.peek() == Some(&Tok::Close), "an unclosed `(`");
                self.at += 1;
                Ok(e)
            }
            Some(Tok::Word(w)) if w == "numbers_used" => {
                self.at += 1;
                Ok(Expr::NumbersUsed)
            }
            Some(Tok::Word(w)) if w == "numbers_grounded" => {
                self.at += 1;
                Ok(Expr::NumbersGrounded)
            }
            Some(Tok::Word(w)) if w == "has" => {
                self.at += 1;
                ensure!(self.peek() == Some(&Tok::Open), "`has` takes `(name)`");
                self.at += 1;
                let Term::Name(n) = self.term()? else {
                    bail!("`has` takes a parameter name");
                };
                ensure!(self.peek() == Some(&Tok::Close), "`has(` unclosed");
                self.at += 1;
                Ok(Expr::Has(n))
            }
            _ => {
                let a = self.term()?;
                let Some(Tok::Op(op)) = self.peek().cloned() else {
                    bail!("expected a comparison after {a:?}");
                };
                self.at += 1;
                let b = self.term()?;
                Ok(Expr::Cmp(a, op, b))
            }
        }
    }
}

impl Check {
    pub fn parse(source: &str) -> Result<Self> {
        let mut p = Parser {
            toks: lex(source)?,
            at: 0,
        };
        let expr = p.or()?;
        ensure!(
            p.at == p.toks.len(),
            "`{source}`: trailing {:?}",
            &p.toks[p.at..]
        );
        Ok(Self {
            source: source.into(),
            expr,
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Whether `params` (extracted from `query`) meet it.
    pub fn holds(&self, params: &Value, query: &str) -> bool {
        eval(&self.expr, params, query)
    }
}

fn value_of<'a>(t: &'a Term, params: &'a Value) -> Option<Value> {
    match t {
        Term::Name(n) => params.get(n).cloned(),
        Term::Num(x) => Some(serde_json::json!(x)),
        Term::Str(s) => Some(Value::String(s.clone())),
    }
}

fn eval(e: &Expr, params: &Value, query: &str) -> bool {
    match e {
        Expr::Or(a, b) => eval(a, params, query) || eval(b, params, query),
        Expr::And(a, b) => eval(a, params, query) && eval(b, params, query),
        Expr::Not(a) => !eval(a, params, query),
        Expr::Has(n) => params.get(n).is_some_and(|v| !v.is_null()),
        Expr::NumbersUsed => numbers_used(params, query),
        Expr::NumbersGrounded => numbers_grounded(params, query),
        Expr::Cmp(a, op, b) => {
            let (Some(x), Some(y)) = (value_of(a, params), value_of(b, params)) else {
                return true;
            };
            match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => match op.as_str() {
                    "<" => x < y,
                    "<=" => x <= y,
                    ">" => x > y,
                    ">=" => x >= y,
                    "==" => (x - y).abs() <= 1e-9 * x.abs().max(1.0),
                    _ => (x - y).abs() > 1e-9 * x.abs().max(1.0),
                },
                _ => match op.as_str() {
                    "==" => x == y,
                    "!=" => x != y,
                    _ => false,
                },
            }
        }
    }
}

/// The numbers written in `query` (unsigned; none after `^`).
pub(crate) fn query_numbers(query: &str) -> Vec<f64> {
    let c: Vec<char> = query.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let starts = c[i].is_ascii_digit()
            || (c[i] == '.' && c.get(i + 1).is_some_and(char::is_ascii_digit));
        if !starts {
            i += 1;
            continue;
        }
        let start = i;
        while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.' || c[i] == ',') {
            i += 1;
        }
        let text: String = c[start..i]
            .iter()
            .filter(|&&ch| ch != ',')
            .collect::<String>()
            .trim_end_matches('.')
            .to_string();
        let exponent = start > 0 && c[start - 1] == '^';
        // `2,` ending a list is the number 2, not a thousands separator.
        if !exponent && let Ok(x) = text.parse::<f64>() {
            out.push(x);
        } else if !exponent {
            for part in c[start..i].iter().collect::<String>().split(',') {
                if let Ok(x) = part.trim_end_matches('.').parse::<f64>() {
                    out.push(x);
                }
            }
        }
    }
    out
}

/// Each number of `query` (written, or spelled up to twenty) that one of
/// `names` directly follows (a space or a hyphen between), with which name:
/// the longest, when several do.
pub(crate) fn measured_numbers(query: &str, names: &[Vec<String>]) -> Vec<(f64, usize)> {
    // Words and numbers, each with whether only spaces and hyphens came
    // before it.
    let c: Vec<char> = query.chars().collect();
    let mut toks: Vec<(String, bool)> = Vec::new();
    let (mut i, mut near) = (0, true);
    while i < c.len() {
        let start = i;
        if c[i].is_ascii_digit() {
            let part = |j: usize| {
                c[j].is_ascii_digit()
                    || matches!(c[j], '.' | ',') && c.get(j + 1).is_some_and(char::is_ascii_digit)
            };
            while i < c.len() && part(i) {
                i += 1;
            }
        } else if c[i].is_alphabetic() {
            while i < c.len() && c[i].is_alphabetic() {
                i += 1;
            }
        } else {
            near &= c[i].is_whitespace() || c[i] == '-';
            i += 1;
            continue;
        }
        // `.5` is not 5.
        let text: String = c[start..i].iter().collect();
        let dot = start > 0 && c[start - 1] == '.' && c[start].is_ascii_digit();
        let text = if dot { format!("0.{text}") } else { text };
        toks.push((text.to_lowercase().replace(',', ""), near));
        near = true;
    }
    let value = |t: &str| {
        let spelled = SPELLED.iter().position(|x| *x == t).map(|x| x as f64);
        spelled.or_else(|| t.parse().ok().filter(|_| t.as_bytes()[0].is_ascii_digit()))
    };
    let follows = |at: usize, name: &[String]| {
        !name.is_empty()
            && toks
                .get(at..at + name.len())
                .is_some_and(|t| t.iter().zip(name).all(|((w, near), n)| *near && w == n))
    };
    (0..toks.len())
        .filter_map(|at| {
            let x = value(&toks[at].0)?;
            let hit = (0..names.len()).filter(|&n| follows(at + 1, &names[n]));
            Some((x, hit.max_by_key(|&n| names[n].len())?))
        })
        .collect()
}

/// The ascending pairs of written numbers of `query` with one of `by` between
/// them (and perhaps words of `skip`): a number that goes on a word (`C3-4`)
/// is none.
pub(crate) fn ranges(query: &str, by: &[&str], skip: &[&str]) -> Vec<(f64, f64)> {
    let c: Vec<char> = query.to_lowercase().chars().collect();
    let digit = |i: usize| c.get(i).is_some_and(char::is_ascii_digit);
    // Words, numbers and marks; each number's value.
    let mut toks: Vec<(String, Option<f64>)> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let start = i;
        if digit(i) || c[i] == '.' && digit(i + 1) {
            while digit(i) || c.get(i) == Some(&'.') && digit(i + 1) {
                i += 1;
            }
            let text: String = c[start..i].iter().collect();
            let own = start == 0 || !c[start - 1].is_alphanumeric();
            let value = text.parse().ok().filter(|_| own);
            toks.push((text, value));
        } else if c[i].is_alphabetic() {
            while c.get(i).is_some_and(|x| x.is_alphabetic()) {
                i += 1;
            }
            toks.push((c[start..i].iter().collect(), None));
        } else {
            if !c[i].is_whitespace() {
                let mark = if matches!(c[i], '\u{2013}' | '\u{2014}') {
                    '-'
                } else {
                    c[i]
                };
                toks.push((mark.to_string(), None));
            }
            i += 1;
        }
    }
    let numbers: Vec<usize> = (0..toks.len()).filter(|&i| toks[i].1.is_some()).collect();
    numbers
        .windows(2)
        .filter_map(|w| {
            let between: Vec<&str> = toks[w[0] + 1..w[1]]
                .iter()
                .map(|t| t.0.as_str())
                .filter(|t| !skip.contains(t))
                .collect();
            let (a, b) = (toks[w[0]].1?, toks[w[1]].1?);
            (a < b && by.contains(&between.join(" ").as_str())).then_some((a, b))
        })
        .collect()
}

/// The strings in `v`, at any depth.
pub(crate) fn strings_in<'v>(v: &'v Value, out: &mut Vec<&'v str>) {
    match v {
        Value::String(s) => out.push(s),
        Value::Array(a) => a.iter().for_each(|x| strings_in(x, out)),
        Value::Object(o) => o.values().for_each(|x| strings_in(x, out)),
        _ => {}
    }
}

fn numbers_in(v: &Value, out: &mut Vec<f64>) {
    match v {
        Value::Number(n) => out.extend(n.as_f64()),
        Value::Array(a) => a.iter().for_each(|x| numbers_in(x, out)),
        Value::Object(o) => o.values().for_each(|x| numbers_in(x, out)),
        _ => {}
    }
}

/// Whether `params` hold a number.
pub(crate) fn holds_a_number(params: &Value) -> bool {
    let mut have = Vec::new();
    numbers_in(params, &mut have);
    !have.is_empty()
}

fn numbers_used(params: &Value, query: &str) -> bool {
    let mut have = Vec::new();
    numbers_in(params, &mut have);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(1.0);
    query_numbers(query).iter().all(|&q| {
        have.iter()
            .any(|&v| close(v.abs(), q) || close(v.abs() * 100.0, q))
    })
}

fn numbers_grounded(params: &Value, query: &str) -> bool {
    let mut have = Vec::new();
    numbers_in(params, &mut have);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(1.0);
    let q = query_numbers(query);
    have.iter().all(|&v| {
        let v = v.abs();
        v == 0.0 || v == 1.0 || q.iter().any(|&x| close(v, x) || close(v * 100.0, x))
    })
}

/// The numbers a query may spell, by value.
const SPELLED: [&str; 21] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
];

/// How much of `query` the parameters take: whether any value comes from
/// it (a number written in it, or a string of two or more characters it
/// contains, when the numbers with it are at most one), and the share of
/// its numbers they use (1 when it has none).
/// What a router asks of a candidate's parameters before trusting them:
/// constrained decoding always gives parameters, even for a query that
/// asks something else.
pub fn grounding(params: &Value, query: &str) -> (bool, f64) {
    let mut have = Vec::new();
    numbers_in(params, &mut have);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(1.0);
    let matches = |v: f64, x: f64| close(v.abs(), x) || close(v.abs() * 100.0, x);
    let q = query_numbers(query);
    let spelled = spelled_numbers(query);
    let used = q
        .iter()
        .filter(|&&x| have.iter().any(|&v| matches(v, x)))
        .count();
    let mut strings = Vec::new();
    strings_in(params, &mut strings);
    // A string anchors when its words are words of the query (`leg` is
    // not in "legs").
    let words = |t: &str| -> Vec<String> {
        t.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect()
    };
    let qw = words(query);
    let anchored = used > 0
        // Two spelled numbers taken ("three of ten"); one is too often prose.
        || spelled
            .iter()
            .filter(|&&x| have.iter().any(|&v| close(v, x)))
            .count()
            > 1
        || have.len() <= 1
            && strings.iter().any(|s| {
                let sw = words(s);
                s.chars().count() >= 2 && !sw.is_empty() && sw.iter().all(|w| qw.contains(w))
            });
    let coverage = if q.is_empty() {
        1.0
    } else {
        used as f64 / q.len() as f64
    };
    (anchored, coverage)
}

fn spelled_numbers(query: &str) -> Vec<f64> {
    query
        .split(|c: char| !c.is_alphabetic())
        .filter_map(|w| SPELLED.iter().position(|s| s.eq_ignore_ascii_case(w)))
        .map(|at| at as f64)
        .collect()
}

/// Whether a number `query` writes fills more of `params` than it is
/// written (0 and 1 aside: they may be implied): copied to fill the
/// parameters. One chosen from `schema`'s `enum` of a parameter may be
/// implied too (`quarterly` is 4) and is not counted.
pub fn repeats_a_number(params: &Value, query: &str, schema: &Value) -> bool {
    let mut have = Vec::new();
    for (name, v) in params.as_object().into_iter().flatten() {
        if schema["properties"][name].get("enum").is_none() {
            numbers_in(v, &mut have);
        }
    }
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(1.0);
    let mut q = query_numbers(query);
    q.extend(spelled_numbers(query));
    have.iter().any(|&v| {
        let v = v.abs();
        let written = q
            .iter()
            .filter(|&&x| close(v, x) || close(v * 100.0, x))
            .count();
        v != 0.0
            && v != 1.0
            && written > 0
            && have.iter().filter(|w| close(w.abs(), v)).count() > written
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measured_number_is_followed_by_its_unit() {
        let names: Vec<Vec<String>> = [vec!["days"], vec!["hour"], vec!["sq", "days"]]
            .iter()
            .map(|n| n.iter().map(|w| w.to_string()).collect())
            .collect();
        let at = |q: &str| measured_numbers(q, &names);
        assert_eq!(at("98 days, in weeks"), [(98.0, 0)]);
        assert_eq!(at("a 6.5-hour trip and 1,200days"), [(6.5, 1), (1200.0, 0)]);
        assert_eq!(at("Ten Days; .5 hour"), [(10.0, 0), (0.5, 1)]);
        assert_eq!(at("5 sq days"), [(5.0, 2)]);
        for none in [
            "3, days",
            "days 4",
            "how many days is 720",
            "2 more days",
            "",
        ] {
            assert_eq!(at(none), [], "{none}");
        }
    }
    use serde_json::json;

    fn holds(src: &str, p: Value, q: &str) -> bool {
        Check::parse(src).unwrap().holds(&p, q)
    }

    #[test]
    fn grounding_needs_a_value_from_the_query() {
        assert_eq!(
            grounding(&json!({"value": 12, "from": "mi"}), "convert 12 mi to km"),
            (true, 1.0)
        );
        // Parameters made up for a query with nothing to take.
        assert!(
            !grounding(
                &json!({"principal": 1000, "rate": 0.05}),
                "write a haiku about rain"
            )
            .0
        );
        assert!(
            !grounding(
                &json!({"values": [3]}),
                "summarize the notes in three bullet points"
            )
            .0
        );
        // A string the query contains anchors it; half its numbers used.
        assert_eq!(
            grounding(&json!({"op": "choose", "n": 6}), "choose from 6 of 7"),
            (true, 0.5)
        );
        assert!(grounding(&json!({"op": "choose", "n": 10, "k": 3}), "three of ten").0);
        // A word alone does not vouch for numbers no one wrote.
        assert!(!grounding(&json!({"op": "choose", "n": 1, "k": 1}), "choose a name").0);
        // A percentage as a fraction.
        assert!(grounding(&json!({"percent": 0.2}), "a 20% tip").0);
        // Whole words only.
        assert!(!grounding(&json!({"find": "leg"}), "how many legs does a spider have").0);
        assert!(grounding(&json!({"find": "leg"}), "the other leg of the triangle").0);
    }

    #[test]
    fn comparisons_names_and_logic() {
        assert!(holds("k <= n", json!({"n": 5, "k": 3}), ""));
        assert!(!holds("k <= n", json!({"n": 3, "k": 5}), ""));
        assert!(
            holds("k <= n", json!({"n": 5}), ""),
            "k left out: nothing to compare"
        );
        let arrange = r#"op != "arrange" or not has(k)"#;
        assert!(holds(arrange, json!({"op": "arrange", "n": 5}), ""));
        assert!(!holds(
            arrange,
            json!({"op": "arrange", "n": 5, "k": 5}),
            ""
        ));
        assert!(holds(arrange, json!({"op": "permute", "n": 6, "k": 3}), ""));
        assert!(holds(
            "(a > 0 and b > 0) or c == 1",
            json!({"a": -1, "b": 1, "c": 1}),
            ""
        ));
        for bad in ["k <", "has k", "k ~ n", "(k < n", "\"open"] {
            assert!(Check::parse(bad).is_err(), "{bad}");
        }
    }

    /// Every number in the query a value, a value as a percentage, or an
    /// exponent.
    #[test]
    fn numbers_used_catches_a_dropped_value() {
        let q = "I expect an effect of 0.5 and want 95% power at alpha 0.01";
        assert!(holds(
            "numbers_used",
            json!({"d": 0.5, "power": 0.95, "alpha": 0.01}),
            q
        ));
        assert!(!holds("numbers_used", json!({"d": 0.5, "power": 0.95}), q));
        assert!(holds(
            "numbers_used",
            json!({"a": 1, "b": 0, "c": -9}),
            "solve x^2 - 9 = 0"
        ));
        assert!(holds(
            "numbers_used",
            json!({"stats": ["mean"], "values": [4, 8, 15]}),
            "mean of 4, 8, 15"
        ));
        assert!(holds(
            "numbers_used",
            json!({"alpha": 0.05, "d": 0.8, "power": 0.8}),
            "d=0.8 with 80 percent power, alpha .05"
        ));
        // The reverse: a value the query never states.
        let q = "sample size for d = 0.3 with 90% power";
        assert!(holds(
            "numbers_grounded",
            json!({"d": 0.3, "power": 0.9}),
            q
        ));
        assert!(!holds(
            "numbers_grounded",
            json!({"alpha": 0.01, "d": 0.3, "power": 0.9}),
            q
        ));
        assert!(holds(
            "numbers_grounded",
            json!({"a": 1, "b": 0, "c": -9}),
            "solve x^2 - 9 = 0"
        ));
        assert!(!holds(
            "numbers_grounded",
            json!({"find": "angle_a", "hypotenuse": 5, "leg_a": 3, "leg_b": 4}),
            "the angle opposite a leg of 3 when the other leg is 4"
        ));
    }

    #[test]
    fn one_mention_fills_one_value() {
        let none = json!({});
        let twice = |p: Value, q: &str| repeats_a_number(&p, q, &none);
        assert!(twice(json!({"old": 20, "new": 20}), "20 miles a day"));
        assert!(!twice(json!({"a": 5, "b": 5}), "legs 5 and 5"));
        assert!(!twice(json!({"a": 4, "b": 4}), "4 years, four times"));
        assert!(!twice(json!({"a": 1, "b": 1}), "x^2 + x + 1"));
        // A choice may be implied: quarterly is 4.
        let schema = json!({"properties": {"times": {"enum": [1, 4, 12]}}});
        let p = json!({"rate": 4, "times": 4});
        assert!(twice(p.clone(), "4% compounded quarterly"));
        assert!(!repeats_a_number(&p, "4% compounded quarterly", &schema));
    }
}
