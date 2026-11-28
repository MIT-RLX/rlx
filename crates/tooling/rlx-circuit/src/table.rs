// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

/// Which end of a number its multi-digit tokens are aligned to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grouping {
    /// `1|245` — short chunk first.
    Right,
    /// `124|5` — short chunk last.
    Left,
}

/// Size of a circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spec {
    /// Most digits per operand, 1..=6.
    pub digits: usize,
    pub grouping: Grouping,
    pub(crate) closing: bool,
    pub(crate) whole: bool,
}

impl Spec {
    pub fn new(digits: usize, grouping: Grouping) -> Result<Self, String> {
        // Digit columns reach 81 * digits and the sign test sums 2^(2 digits);
        // both stay far below 2^24. Larger sizes are untested, not impossible.
        if !(1..=6).contains(&digits) {
            return Err(format!("digits must be 1..=6, got {digits}"));
        }
        Ok(Self {
            digits,
            grouping,
            closing: false,
            whole: false,
        })
    }

    /// Also keep digits off the end of a complete answer (off by default):
    /// right after it the logits of digit tokens are suppressed, the others
    /// left as they are. Without this a model may run on, `31181` → `311811`.
    pub fn closing(mut self, on: bool) -> Self {
        self.closing = on;
        self
    }

    /// Also keep digits off a comma or a full stop that follows a complete answer
    /// (off by default; with [`Self::closing`]), which a model may write as if the
    /// number went on: `-100` → `-100,000`, `8` → `8.0`. It also refuses a list
    /// with nothing between, `1+1=2,3+3=6`.
    pub fn whole(mut self, on: bool) -> Self {
        self.whole = on;
        self
    }

    /// Digits in a result (a product has at most `2 * digits`).
    pub fn result_digits(&self) -> usize {
        2 * self.digits
    }

    /// Non-space tokens inspected before `=`: two operands, two signs, the
    /// operator, the token before the expression, and the one before that.
    pub(crate) fn expr_tokens(&self) -> usize {
        2 * self.digits + 5
    }

    /// Tokens of an answer: space, sign, one token per digit at worst.
    pub(crate) fn answer_tokens(&self) -> usize {
        self.result_digits() + 2
    }

    /// Token window. Single spaces at most double the expression, so a window
    /// this long sees the whole expression until its answer is complete.
    pub fn window(&self) -> usize {
        2 * self.expr_tokens() + self.answer_tokens() + 2
    }
}

/// Longest digit chunk a token may hold.
pub(crate) const MAX_CHUNK: usize = 3;

// Columns of `TokenTable::features`.
pub(crate) const F_SPACE: usize = 0;
pub(crate) const F_PLUS: usize = 1;
pub(crate) const F_MINUS: usize = 2;
pub(crate) const F_TIMES: usize = 3;
pub(crate) const F_EQUALS: usize = 4;
pub(crate) const F_DIGITS: usize = 5;
pub(crate) const F_COUNT: usize = 6;
pub(crate) const F_LEAD: usize = 7;
pub(crate) const F_TRAIL: usize = 8;
pub(crate) const F_WORD: usize = 9;
pub(crate) const F_ABSENT: usize = 10;
/// A single line break: ends what is before it, unless that goes on.
pub(crate) const F_LINE: usize = 11;
/// An operator and a unary minus in one token (`+-`).
pub(crate) const F_JOINT: usize = 12;
/// First of `MAX_CHUNK` digit values, least significant first.
pub(crate) const F_VALUE: usize = 13;
pub(crate) const FEATURES: usize = F_VALUE + MAX_CHUNK;

/// The vocabulary as the lexer sees it.
#[derive(Debug, Clone)]
pub struct TokenTable {
    pub(crate) vocab: usize,
    pub(crate) chunk: usize,
    /// `[vocab + 1, FEATURES]`; the last row is the padding id.
    pub(crate) features: Vec<f32>,
    /// `chunk_ids[(len - 1) * 1000 + value]`, zero where unused.
    pub(crate) chunk_ids: Vec<f32>,
    pub(crate) space: u32,
    pub(crate) minus: u32,
    pub(crate) space_minus: Option<u32>,
    /// `,` and `.`, where the vocabulary has them.
    pub(crate) points: [Option<u32>; 2],
}

impl TokenTable {
    /// Classify decoded token strings (`" +"`, not `"Ġ+"`). `None` marks a
    /// special token. Numbers must be separate tokens, as in the Qwen,
    /// Llama 3 and Granite tokenizers; a token such as `" 12"` is never read
    /// as a number, so circuits abstain around it.
    pub fn from_strings<S: AsRef<str>>(tokens: &[Option<S>]) -> Result<Self, String> {
        let vocab = tokens.len();
        if vocab >= 1 << 24 {
            return Err(format!("vocabulary of {vocab} ids is not exact in f32"));
        }
        let mut ids: HashMap<&str, u32> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            if let Some(t) = t {
                ids.entry(t.as_ref()).or_insert(i as u32);
            }
        }
        let need = |s: &str| {
            ids.get(s)
                .copied()
                .ok_or_else(|| format!("vocabulary has no token {s:?}"))
        };
        let (space, minus) = (need(" ")?, need("-")?);

        // A chunk length is usable only if every zero-padded value has a token.
        let mut chunk = 0;
        let mut chunk_ids = vec![0f32; MAX_CHUNK * 1000];
        for len in 1..=MAX_CHUNK {
            let found: Option<Vec<u32>> = (0..10usize.pow(len as u32))
                .map(|v| ids.get(format!("{v:0len$}").as_str()).copied())
                .collect();
            let Some(found) = found else { break };
            for (v, id) in found.into_iter().enumerate() {
                chunk_ids[(len - 1) * 1000 + v] = id as f32;
            }
            chunk = len;
        }
        if chunk == 0 {
            return Err("vocabulary lacks a single-digit token".into());
        }

        let mut features = vec![0f32; (vocab + 1) * FEATURES];
        for (t, row) in tokens.iter().zip(features.chunks_mut(FEATURES)) {
            match t {
                Some(t) => classify(t.as_ref(), chunk, row),
                // A special token ends whatever came before it.
                None => {
                    row[F_WORD] = 1.0;
                    row[F_TRAIL] = 1.0;
                }
            }
        }
        let pad = &mut features[vocab * FEATURES..];
        pad[F_ABSENT] = 1.0;
        pad[F_TRAIL] = 1.0;

        Ok(Self {
            vocab,
            chunk,
            features,
            chunk_ids,
            space,
            minus,
            space_minus: ids.get(" -").copied(),
            points: [",", "."].map(|p| ids.get(p).copied()),
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Id that fills the window before the start of the text.
    pub fn padding_id(&self) -> u32 {
        self.vocab as u32
    }

    /// Longest digit run the tokenizer holds in one token.
    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// The last `spec.window()` ids of `ids`, padded on the left.
    pub fn window(&self, spec: &Spec, ids: &[u32]) -> Vec<u32> {
        let w = spec.window();
        let tail = &ids[ids.len().saturating_sub(w)..];
        let mut out = vec![self.padding_id(); w - tail.len()];
        out.extend_from_slice(tail);
        out
    }

    /// 1 where a token is a run of digits.
    pub(crate) fn digit_mask(&self) -> Vec<f32> {
        (0..self.vocab)
            .map(|i| self.features[i * FEATURES + F_DIGITS])
            .collect()
    }

    /// Whether `id` is a run of digits.
    pub fn is_digits(&self, id: u32) -> bool {
        self.row(id)[F_DIGITS] > 0.5
    }

    pub(crate) fn row(&self, id: u32) -> &[f32] {
        let i = id as usize * FEATURES;
        &self.features[i..i + FEATURES]
    }
}

/// Words an expression may follow: they cannot operate on it.
const STARTERS: [&str; 6] = [" is", " are", " was", " be", " equals", " compute"];

fn classify(t: &str, chunk: usize, row: &mut [f32]) {
    if t == " " {
        row[F_SPACE] = 1.0;
        row[F_TRAIL] = 1.0;
        return;
    }
    if !t.is_empty() && t.len() <= chunk && t.bytes().all(|b| b.is_ascii_digit()) {
        row[F_DIGITS] = 1.0;
        row[F_COUNT] = t.len() as f32;
        for (c, b) in t.bytes().rev().enumerate() {
            row[F_VALUE + c] = f32::from(b - b'0');
        }
        return;
    }
    let body = t.strip_prefix(' ').unwrap_or(t);
    let (op_text, joint) = match body {
        "+-" | "--" | "*-" => (&body[..1], true),
        _ => (body, false),
    };
    let op = match op_text {
        "+" => Some(F_PLUS),
        "-" => Some(F_MINUS),
        "*" | "×" => Some(F_TIMES),
        "=" => Some(F_EQUALS),
        _ => None,
    };
    if let Some(f) = op {
        row[f] = 1.0;
        row[F_JOINT] = f32::from(u8::from(joint));
        row[F_LEAD] = f32::from(u8::from(body.len() != t.len()));
        return;
    }
    if t.starts_with(char::is_whitespace) {
        row[F_LEAD] = 1.0;
    }
    if t.ends_with(char::is_whitespace) {
        row[F_TRAIL] = 1.0;
    }
    // What an expression may follow. Most words may not: in `4 \times 125 - 2`,
    // `4 times 125 - 2` and `half of 10 + 4` the word is part of it. Nor may
    // other symbols (`/`, `(`, `$`, `%`), or punctuation set apart by a space,
    // which can be an operator (`3 : 4`).
    let body = t.trim();
    let last = body.chars().last();
    // LaTeX spacing (`\,`, `\;`, `\!`) follows operators.
    let sentence =
        !t.contains('\\') && !t.starts_with(char::is_whitespace) && body.ends_with(['.', ':', '?']);
    let ends_word = sentence || STARTERS.contains(&t);
    let breaks = if last.is_none() {
        t.matches('\n').count()
    } else {
        0
    };
    if ends_word || breaks > 1 {
        row[F_WORD] = 1.0;
    } else if breaks == 1 {
        row[F_LINE] = 1.0;
    }
}
