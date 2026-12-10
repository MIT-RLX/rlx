// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Thin wrapper around the `tokenizers` crate.
//!
//! Many `rlx-<family>` runners import `tokenizers::Tokenizer` directly
//! and re-implement the same "load from path → encode → decode" dance.
//! This module collapses that to one entry point.
//!
//! Prompts of at least [`PARALLEL_ENCODE_MIN_CHARS`] (`6,000`) characters
//! are tokenized in parallel across safe newline/whitespace boundaries on
//! non-wasm targets after verifying per-boundary BPE/pre-tokenizer
//! equivalence against single-chunk encoding, falling back seamlessly to
//! single-threaded encoding when boundaries cannot be verified.

use anyhow::{Context, Result};
use std::path::Path;

pub use tokenizers::Tokenizer as RawTokenizer;

/// Minimum prompt character length to engage parallel chunked tokenization.
pub const PARALLEL_ENCODE_MIN_CHARS: usize = 6_000;

/// Minimum chunk size in bytes so thread-pool overhead stays negligible.
#[cfg(not(target_family = "wasm"))]
const MIN_PARALLEL_CHUNK_BYTES: usize = 2_000;

/// Maximum number of parallel chunks per prompt.
#[cfg(not(target_family = "wasm"))]
const MAX_PARALLEL_CHUNKS: usize = 16;

/// Owned tokenizer handle. Use [`load_tokenizer`] to construct.
pub struct TokenizerHandle {
    inner: RawTokenizer,
}

impl TokenizerHandle {
    pub fn from_raw(raw: RawTokenizer) -> Self {
        Self { inner: raw }
    }

    pub fn raw(&self) -> &RawTokenizer {
        &self.inner
    }

    pub fn raw_mut(&mut self) -> &mut RawTokenizer {
        &mut self.inner
    }

    /// Encode `text` and return token ids.
    ///
    /// Prompts with `>= 6,000` characters use parallel chunked tokenization on
    /// multi-core hosts with per-boundary equivalence verification so the output
    /// is bit-exact with single-threaded encoding.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        encode_raw_parallel(&self.inner, text, add_special)
    }

    /// Encode `text` single-threaded (bypassing parallel chunking).
    pub fn encode_serial(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        encode_raw_serial(&self.inner, text, add_special)
    }

    /// Decode ids back to a string.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        self.inner
            .decode(ids, skip_special)
            .map_err(|e| anyhow::anyhow!("tokenizer decode: {e}"))
    }
}

/// Single-threaded encode helper over [`RawTokenizer`].
pub fn encode_raw_serial(raw: &RawTokenizer, text: &str, add_special: bool) -> Result<Vec<u32>> {
    let enc = raw
        .encode(text, add_special)
        .map_err(|e| anyhow::anyhow!("tokenizer encode: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Encode `text` in parallel across safe boundaries when `text` has at least
/// [`PARALLEL_ENCODE_MIN_CHARS`] characters, verifying local boundary
/// equivalence so output IDs are bit-exact with [`encode_raw_serial`].
pub fn encode_raw_parallel(raw: &RawTokenizer, text: &str, add_special: bool) -> Result<Vec<u32>> {
    #[cfg(target_family = "wasm")]
    {
        return encode_raw_serial(raw, text, add_special);
    }

    #[cfg(not(target_family = "wasm"))]
    {
        if !meets_parallel_threshold(text) {
            return encode_raw_serial(raw, text, add_special);
        }
        let threads = rayon::current_num_threads();
        if threads <= 1 {
            return encode_raw_serial(raw, text, add_special);
        }
        if add_special
            && raw
                .get_post_processor()
                .is_some_and(|p| tokenizers::PostProcessor::added_tokens(p, false) > 0)
        {
            return encode_raw_serial(raw, text, add_special);
        }

        let target_chunks =
            (text.len() / MIN_PARALLEL_CHUNK_BYTES).clamp(1, threads.min(MAX_PARALLEL_CHUNKS));
        if target_chunks < 2 {
            return encode_raw_serial(raw, text, add_special);
        }

        let candidates = find_safe_splits(text, target_chunks);
        if candidates.is_empty() {
            return encode_raw_serial(raw, text, add_special);
        }

        let verified = verify_boundaries(raw, text, &candidates);
        if verified.is_empty() {
            return encode_raw_serial(raw, text, add_special);
        }

        use rayon::prelude::*;
        let mut ranges = Vec::with_capacity(verified.len() + 1);
        let mut start = 0usize;
        for b in verified {
            ranges.push(&text[start..b]);
            start = b;
        }
        ranges.push(&text[start..]);

        let encoded_chunks: Vec<Vec<u32>> = ranges
            .par_iter()
            .map(|chunk| encode_raw_serial(raw, chunk, false))
            .collect::<Result<Vec<_>>>()?;

        let total_len: usize = encoded_chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total_len);
        for ids in encoded_chunks {
            out.extend_from_slice(&ids);
        }
        Ok(out)
    }
}

#[cfg(not(target_family = "wasm"))]
fn meets_parallel_threshold(text: &str) -> bool {
    if text.len() < PARALLEL_ENCODE_MIN_CHARS {
        return false;
    }
    if text.len() >= PARALLEL_ENCODE_MIN_CHARS * 4 {
        return true;
    }
    text.chars().nth(PARALLEL_ENCODE_MIN_CHARS - 1).is_some()
}

#[cfg(not(target_family = "wasm"))]
fn snap_char_floor(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(not(target_family = "wasm"))]
fn snap_char_ceil(text: &str, mut idx: usize) -> usize {
    idx = idx.min(text.len());
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[cfg(not(target_family = "wasm"))]
fn is_ascii_boundary_word(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

#[cfg(not(target_family = "wasm"))]
fn not_inside_angle_tag(text: &str, pos: usize) -> bool {
    let lookback_start = snap_char_floor(text, pos.saturating_sub(64));
    let tail = &text.as_bytes()[lookback_start..pos];
    for &b in tail.iter().rev() {
        if b == b'>' {
            return true;
        }
        if b == b'<' {
            return false;
        }
    }
    true
}

#[cfg(not(target_family = "wasm"))]
fn find_best_newline_split(
    text: &str,
    lo: usize,
    hi: usize,
    ideal: usize,
    double: bool,
) -> Option<usize> {
    let bytes = text.as_bytes();
    let needle: &[u8] = if double { b"\n\n" } else { b"\n" };
    let window = &bytes[lo..hi];
    let mut best: Option<(usize, usize)> = None;
    let mut i = 0usize;

    while i + needle.len() <= window.len() {
        if &window[i..i + needle.len()] == needle {
            let run_start = lo + i;
            let mut run_end = run_start + needle.len();
            while run_end < hi && (bytes[run_end] == b'\n' || bytes[run_end] == b'\r') {
                run_end += 1;
            }
            if run_start > 0 && run_end < text.len() {
                let prev = bytes[run_start - 1];
                let next = bytes[run_end];
                let prev_ok = is_ascii_boundary_word(prev) || prev == b'\n' || prev == b'\r';
                if prev_ok
                    && is_ascii_boundary_word(next)
                    && text.is_char_boundary(run_end)
                    && not_inside_angle_tag(text, run_start)
                {
                    let dist = run_end.abs_diff(ideal);
                    if best.is_none_or(|(bd, _)| dist < bd) {
                        best = Some((dist, run_end));
                    }
                }
            }
            i = run_end - lo;
        } else {
            i += 1;
        }
    }
    best.map(|(_, pos)| pos)
}

#[cfg(not(target_family = "wasm"))]
fn find_best_space_split(text: &str, lo: usize, hi: usize, ideal: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut best: Option<(usize, usize)> = None;
    let mut i = lo;

    while i < hi {
        if bytes[i] == b' ' {
            let run_start = i;
            let mut run_end = i + 1;
            while run_end < hi && bytes[run_end] == b' ' {
                run_end += 1;
            }
            if run_start > 0 && run_end < text.len() {
                let prev = bytes[run_start - 1];
                let next = bytes[run_end];
                // Split BEFORE `' '` so ByteLevel/Qwen word-leading space attaches
                // identically to the following token.
                if is_ascii_boundary_word(prev)
                    && is_ascii_boundary_word(next)
                    && text.is_char_boundary(run_start)
                    && not_inside_angle_tag(text, run_start)
                {
                    let dist = run_start.abs_diff(ideal);
                    if best.is_none_or(|(bd, _)| dist < bd) {
                        best = Some((dist, run_start));
                    }
                }
            }
            i = run_end;
        } else {
            i += 1;
        }
    }
    best.map(|(_, pos)| pos)
}

#[cfg(not(target_family = "wasm"))]
fn find_safe_splits(text: &str, num_chunks: usize) -> Vec<usize> {
    let min_gap = 512usize;
    let search_radius = 1024usize;
    let mut splits = Vec::with_capacity(num_chunks.saturating_sub(1));
    let mut prev = 0usize;

    for k in 1..num_chunks {
        let ideal = (k * text.len()) / num_chunks;
        let min_pos = prev + min_gap;
        let max_pos = text.len().saturating_sub(min_gap);
        if min_pos >= max_pos {
            break;
        }
        let lo = snap_char_ceil(text, ideal.saturating_sub(search_radius).max(min_pos));
        let hi = snap_char_floor(text, ideal.saturating_add(search_radius).min(max_pos));
        if lo >= hi {
            continue;
        }
        let picked = find_best_newline_split(text, lo, hi, ideal, true)
            .or_else(|| find_best_newline_split(text, lo, hi, ideal, false))
            .or_else(|| find_best_space_split(text, lo, hi, ideal));
        if let Some(pos) = picked
            && pos > prev
            && pos < text.len()
        {
            splits.push(pos);
            prev = pos;
        }
    }
    splits
}

#[cfg(not(target_family = "wasm"))]
fn context_lo(text: &str, boundary: usize) -> usize {
    let target = boundary.saturating_sub(96);
    if target == 0 {
        return 0;
    }
    let lo = snap_char_ceil(text, boundary.saturating_sub(256));
    let hi = snap_char_floor(text, boundary.saturating_sub(32));
    if lo < hi {
        if let Some(pos) = find_best_newline_split(text, lo, hi, target, false)
            .or_else(|| find_best_space_split(text, lo, hi, target))
        {
            return pos;
        }
    }
    snap_char_floor(text, target)
}

#[cfg(not(target_family = "wasm"))]
fn context_hi(text: &str, boundary: usize) -> usize {
    let target = (boundary + 96).min(text.len());
    if target >= text.len() {
        return text.len();
    }
    let lo = snap_char_ceil(text, (boundary + 32).min(text.len()));
    let hi = snap_char_floor(text, (boundary + 256).min(text.len()));
    if lo < hi {
        if let Some(pos) = find_best_newline_split(text, lo, hi, target, false)
            .or_else(|| find_best_space_split(text, lo, hi, target))
        {
            return pos;
        }
    }
    snap_char_ceil(text, target)
}

#[cfg(not(target_family = "wasm"))]
fn verify_boundaries(raw: &RawTokenizer, text: &str, candidates: &[usize]) -> Vec<usize> {
    use rayon::prelude::*;

    let ok: Vec<bool> = candidates
        .par_iter()
        .map(|&b| {
            let lo = context_lo(text, b);
            let hi = context_hi(text, b);
            if lo >= b || b >= hi {
                return false;
            }
            let Ok(combined) = raw.encode(&text[lo..hi], false) else {
                return false;
            };
            let Ok(left) = raw.encode(&text[lo..b], false) else {
                return false;
            };
            let Ok(right) = raw.encode(&text[b..hi], false) else {
                return false;
            };
            let c = combined.get_ids();
            let l = left.get_ids();
            let r = right.get_ids();
            c.len() == l.len() + r.len() && &c[..l.len()] == l && &c[l.len()..] == r
        })
        .collect();

    candidates
        .iter()
        .zip(ok)
        .filter_map(|(&b, valid)| valid.then_some(b))
        .collect()
}

/// Load a HF-format `tokenizer.json` from disk.
///
/// A model directory, or a `tokenizer.json` path that does not exist beside a
/// `tiktoken.model` (Kimi-K2/K3, …), loads that TikToken file instead
/// ([`crate::tiktoken::load_tiktoken_dir`]).
pub fn load_tokenizer(path: &Path) -> Result<TokenizerHandle> {
    let dir = if path.is_dir() {
        Some(path)
    } else if !path.exists() {
        path.parent()
    } else {
        None
    };
    if let Some(dir) = dir {
        if dir.join("tokenizer.json").is_file() {
            return load_tokenizer(&dir.join("tokenizer.json"));
        }
        if dir.join("tiktoken.model").is_file() {
            return crate::tiktoken::load_tiktoken_dir(dir);
        }
    }
    let raw = RawTokenizer::from_file(path)
        .map_err(|e| anyhow::anyhow!("loading tokenizer at {path:?}: {e}"))
        .with_context(|| format!("tokenizer.json at {path:?}"))?;
    Ok(TokenizerHandle::from_raw(raw))
}

/// Standalone decode helper (no handle needed).
pub fn decode_ids(t: &TokenizerHandle, ids: &[u32], skip_special: bool) -> Result<String> {
    t.decode(ids, skip_special)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiktoken::{SpecialToken, TikTokenSpec, from_ranks};

    fn synthetic_bpe_tokenizer() -> TokenizerHandle {
        let mut ranks: Vec<(Vec<u8>, u32)> = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
        let mut next = 256u32;
        for w in [
            b"hello".as_slice(),
            b" world",
            b"    ",
            b"return",
            b"\n\n",
            b"function",
            b"const",
            b"value",
            b"\"key\"",
        ] {
            ranks.push((w.to_vec(), next));
            next += 1;
        }
        let spec = TikTokenSpec {
            pattern: crate::tiktoken::CL100K_PATTERN.into(),
            specials: vec![
                SpecialToken {
                    content: "<|im_start|>".into(),
                    id: next,
                    special: true,
                },
                SpecialToken {
                    content: "<|im_end|>".into(),
                    id: next + 1,
                    special: true,
                },
            ],
        };
        from_ranks(&ranks, &spec).unwrap()
    }

    #[test]
    fn parallel_encode_matches_serial_across_diverse_prompts() {
        let tok = synthetic_bpe_tokenizer();

        let prose =
            "The quick brown fox jumps over the lazy dog in the morning sun.\n\n".repeat(200);
        let code =
            "fn compute_item(x: usize) -> usize {\n    let y = x * 2;\n    return y + 1;\n}\n\n"
                .repeat(200);
        let json = "{\"id\": 123, \"name\": \"alpha\", \"items\": [1, 2, 3, 4], \"ok\": true}\n"
            .repeat(200);
        let single_line = "alpha beta gamma delta epsilon zeta eta theta iota kappa ".repeat(300);
        let repeated_newlines = "block1\n\n\n\nblock2\n\n\nblock3\n\nblock4 ".repeat(400);
        let special_tags =
            "<|im_start|>user\nhello world\n\nnext paragraph<|im_end|>\n".repeat(250);
        let solid_word = "abcdefghij".repeat(800);

        for (name, text) in [
            ("prose", prose.as_str()),
            ("code", code.as_str()),
            ("json", json.as_str()),
            ("single_line", single_line.as_str()),
            ("repeated_newlines", repeated_newlines.as_str()),
            ("special_tags", special_tags.as_str()),
            ("solid_word", solid_word.as_str()),
        ] {
            assert!(text.chars().count() >= PARALLEL_ENCODE_MIN_CHARS);
            for add_special in [false, true] {
                let want = tok.encode_serial(text, add_special).unwrap();
                let got = tok.encode(text, add_special).unwrap();
                assert_eq!(got, want, "mismatch on {name} add_special={add_special}");
            }
        }
    }

    #[test]
    fn parallel_encode_falls_back_cleanly_on_prepend_metaspace() {
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};

        let vocab: tokenizers::models::bpe::Vocab = [
            ("<unk>", 0),
            ("▁hello", 1),
            ("▁world", 2),
            ("▁", 3),
            ("\n", 4),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut raw = RawTokenizer::new(bpe);
        raw.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::First, true)));
        let tok = TokenizerHandle::from_raw(raw);

        let text = "hello world\n\nhello world ".repeat(400);
        let want = tok.encode_serial(&text, false).unwrap();
        let got = tok.encode(&text, false).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn real_inkling2_parallel_encode_matches_serial_bit_exact() {
        let Some(path_os) = std::env::var_os("TEST_TOKENIZER_JSON") else {
            return;
        };
        let path = Path::new(&path_os);
        if !path.is_file() {
            return;
        }
        let tok = load_tokenizer(path).unwrap();
        let prose =
            "In distributed systems, prefix caching reduces time-to-first-token.\n\n".repeat(250);
        let code = "def solve(xs):\n    return [x * 2 for x in xs if x > 0]\n\n".repeat(250);
        let json = "{\"model\":\"inkling\",\"url\":\"https://example.com/a\\n/b\",\"n\":42}\n\n"
            .repeat(200);
        let single_line = "tokenizing long single line prompts in parallel with rayon ".repeat(250);
        let newlines = "alpha\n\n\n\nbeta\n\nhttps://a\n\n/b\n\ngamma\n\n".repeat(250);

        for (name, text) in [
            ("prose", prose.as_str()),
            ("code", code.as_str()),
            ("json", json.as_str()),
            ("single_line", single_line.as_str()),
            ("newlines_and_urls", newlines.as_str()),
        ] {
            for add_special in [false, true] {
                let want = tok.encode_serial(text, add_special).unwrap();
                let got = tok.encode(text, add_special).unwrap();
                assert_eq!(
                    got, want,
                    "inkling2 mismatch on {name} add_special={add_special}"
                );
            }
        }
    }
}
