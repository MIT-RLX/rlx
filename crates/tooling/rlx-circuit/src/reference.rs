// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::table::*;

/// One non-space token and whether whitespace precedes it.
struct Tok<'a> {
    f: &'a [f32],
    spaced: bool,
}

impl Tok<'_> {
    fn is(&self, feature: usize) -> bool {
        self.f[feature] > 0.5
    }
    fn is_op(&self) -> bool {
        self.is(F_PLUS) || self.is(F_MINUS) || self.is(F_TIMES)
    }
}

/// What the circuit does with the logits after `ids`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Leave them alone.
    Pass,
    /// Force this token.
    Force(u32),
    /// The answer is complete ([`Spec::closing`], [`Spec::whole`]): suppress digit
    /// tokens.
    Close,
}

/// The circuit's decision after `ids`. Plain host code over integers;
/// [`crate::insert`] must agree.
pub fn decide(spec: &Spec, table: &TokenTable, ids: &[u32]) -> Decision {
    let ids = table.window(spec, ids);
    let Some((answer, written)) = evaluate(spec, table, &ids) else {
        return Decision::Pass;
    };
    if answer.starts_with(&written) {
        return match answer.get(written.len()) {
            Some(&t) => Decision::Force(t),
            None if spec.closing => Decision::Close,
            None => Decision::Pass,
        };
    }
    // The answer, then a point. Of as many tokens as the window's answer holds.
    let pointed = match written.split_last() {
        Some((t, head)) => head == answer && table.points.contains(&Some(*t)),
        None => false,
    };
    if spec.whole && pointed && written.len() <= spec.answer_tokens() {
        Decision::Close
    } else {
        Decision::Pass
    }
}

/// The answer token the circuit forces after `ids`, if any.
pub fn next_token(spec: &Spec, table: &TokenTable, ids: &[u32]) -> Option<u32> {
    match decide(spec, table, ids) {
        Decision::Force(t) => Some(t),
        _ => None,
    }
}

/// The answer's tokens and what is written of it. `ids` is a window.
fn evaluate(spec: &Spec, table: &TokenTable, ids: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    let rows: Vec<&[f32]> = ids.iter().map(|&i| table.row(i)).collect();
    let spaced: Vec<bool> = (0..ids.len())
        .map(|i| rows[i][F_LEAD] > 0.5 || (i > 0 && rows[i - 1][F_TRAIL] > 0.5))
        .collect();
    let eq = rows.iter().rposition(|r| r[F_EQUALS] > 0.5)?;

    // Nearest token first. A space after whitespace stays in and matches
    // nothing, so double spaces abstain.
    let toks: Vec<Tok> = (0..eq)
        .rev()
        .filter(|&i| rows[i][F_SPACE] < 0.5 || spaced[i])
        .take(spec.expr_tokens())
        .map(|i| Tok {
            f: rows[i],
            spaced: spaced[i],
        })
        .collect();

    let (b, mut at) = operand(spec, &toks, 0)?;
    let b_spaced = toks[at - 1].spaced;
    let tok = toks.get(at)?;
    let separate = tok.is(F_MINUS) && !tok.is(F_JOINT) && toks.get(at + 1).is_some_and(Tok::is_op);
    if separate {
        at += 1;
    }
    let op = toks.get(at)?;
    if !op.is_op() || (separate && op.is(F_JOINT)) {
        return None;
    }
    let negative_b = separate || op.is(F_JOINT);
    if negative_b && b_spaced {
        return None;
    }
    let (a, end) = operand(spec, &toks, at + 1)?;
    let left_spaced = toks[end - 1].spaced;
    let starts = |t: &Tok| t.is(F_ABSENT) || t.is(F_EQUALS);
    let before = toks.get(end)?;
    // A line break starts an expression unless the line before it goes on
    // (`4 *` / `125 - 2 =`).
    let begins = |i: usize| -> bool {
        let Some(t) = toks.get(i) else { return false };
        let ended = |p: &Tok| starts(p) || p.is(F_WORD) || p.is(F_LINE) || p.is(F_DIGITS);
        t.is(F_WORD) || (t.is(F_LINE) && toks.get(i + 1).is_some_and(ended))
    };
    let negative_a = before.is(F_MINUS) && !before.is(F_JOINT);
    if negative_a {
        let prev = toks.get(end + 1)?;
        let allowed = starts(prev) || begins(end + 1);
        if left_spaced || !allowed || !(before.spaced || prev.is(F_EQUALS)) {
            return None;
        }
    } else if !(starts(before) || (begins(end) && left_spaced)) {
        return None;
    }

    let a = if negative_a { -a } else { a };
    let b = if negative_b { -b } else { b };
    let value = if op.is(F_TIMES) {
        a * b
    } else if op.is(F_PLUS) {
        a + b
    } else {
        a - b
    };

    let written = &ids[eq + 1..];
    let answer = answer(spec, table, value, spaced[eq], written.first().copied());
    Some((answer, written.to_vec()))
}

/// The unspaced digit run starting at `from`, and the index after it.
fn operand(spec: &Spec, toks: &[Tok], from: usize) -> Option<(i64, usize)> {
    let mut end = from;
    let (mut value, mut scale, mut count) = (0i64, 1i64, 0usize);
    let mut top = 0;
    while let Some(t) = toks.get(end).filter(|t| t.is(F_DIGITS)) {
        if end > from && toks[end - 1].spaced {
            return None;
        }
        for c in 0..t.f[F_COUNT] as usize {
            count += 1;
            if count > spec.digits {
                return None;
            }
            top = t.f[F_VALUE + c] as i64;
            value += top * scale;
            scale *= 10;
        }
        end += 1;
    }
    (count == 1 || (count > 1 && top != 0)).then_some((value, end))
}

fn answer(
    spec: &Spec,
    table: &TokenTable,
    value: i64,
    equals_spaced: bool,
    first: Option<u32>,
) -> Vec<u32> {
    let mut out = Vec::new();
    let wrote_space = first == Some(table.space);
    let wrote_joint = first.is_some() && first == table.space_minus;
    let spaced = wrote_space || wrote_joint || (first.is_none() && equals_spaced);
    match (value < 0, spaced, table.space_minus) {
        (true, true, Some(joint)) if !wrote_space => out.push(joint),
        (negative, _, _) => {
            if spaced {
                out.push(table.space);
            }
            if negative {
                out.push(table.minus);
            }
        }
    }
    let digits = value.unsigned_abs().to_string();
    let m = table.chunk;
    let mut rest = digits.as_str();
    while !rest.is_empty() {
        let len = match spec.grouping {
            Grouping::Right => (rest.len() - 1) % m + 1,
            Grouping::Left => m.min(rest.len()),
        };
        let (head, tail) = rest.split_at(len);
        let v: usize = head.parse().expect("digits");
        out.push(table.chunk_ids[(len - 1) * 1000 + v] as u32);
        rest = tail;
    }
    out
}
