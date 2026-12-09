// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Incremental detokenization for streaming generation.
//!
//! `TokenizerHandle::decode` is batch-only. Decoding tokens one at a time
//! and concatenating breaks on two fronts:
//!   - **Byte-level BPE** (GPT-2/Qwen) splits a single multi-byte UTF-8
//!     char across two tokens; decoding the first alone yields the U+FFFD
//!     replacement char, which must not be emitted to the client.
//!   - **SentencePiece** decides leading spaces from context, so per-token
//!     decode mis-spaces word boundaries.
//!
//! Both [`StreamingDetokenizer`] and [`DetokenizerState`] use tail-seeded
//! incremental detokenization (matching vLLM PR `#67153`):
//! instead of re-decoding the entire prompt + generation prefix on every
//! token (`O(N)` per delta), they prime and maintain a bounded tail window
//! containing [`INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET`] (`5`) non-empty
//! tokens plus up to `3` UTF-8 boundary extension tokens (walked back at
//! most `256` tokens), falling back to the full slice only when the seed
//! cannot satisfy the UTF-8 / non-empty invariant.

use crate::tokenizer::TokenizerHandle;
use anyhow::Result;

/// Minimum number of non-empty decoded tokens required in a tail seed
/// (matches vLLM PR `#67153`).
pub const INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET: usize = 5;

/// Maximum additional non-empty extensions when the candidate tail ends in
/// U+FFFD (a 4-byte UTF-8 scalar spans at most 4 byte-level tokens).
const MAX_UTF8_SEED_EXTENSION: usize = 3;

/// Maximum backward walk when searching for non-empty tokens (e.g. runs of
/// skipped special tokens).
const MAX_SEED_WINDOW: usize = 256;

/// Re-seed the active decode window once it grows to this many tokens and
/// has no trailing incomplete UTF-8 character, keeping long generations `O(1)`
/// amortized per step.
const REBASE_WINDOW_LEN: usize = 64;

/// Select the minimal suffix of `ids` that primes incremental detokenization
/// with identical subsequent deltas to priming with all of `ids`.
///
/// Walks backward up to [`MAX_SEED_WINDOW`] tokens collecting
/// [`INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET`] tokens that each decode to
/// non-empty text under `skip_special`. If the resulting window ends in
/// `U+FFFD` (meaning the window starts inside a trailing multi-byte UTF-8
/// sequence, or `ids` itself ends in `U+FFFD`), extends up to
/// [`MAX_UTF8_SEED_EXTENSION`] more non-empty tokens. Falls back to `ids`
/// when the invariant cannot be met (including when `ids` itself ends with
/// an incomplete UTF-8 sequence).
pub fn tail_seed_slice<'a>(tok: &TokenizerHandle, ids: &'a [u32], skip_special: bool) -> &'a [u32] {
    if ids.len() <= INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET {
        return ids;
    }
    let mut start = ids.len();
    let min_start = start.saturating_sub(MAX_SEED_WINDOW);
    let mut needed = INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET;

    for _ in 0..=MAX_UTF8_SEED_EXTENSION {
        while start > min_start && needed > 0 {
            start -= 1;
            if let Ok(piece) = tok.decode(&[ids[start]], skip_special)
                && !piece.is_empty()
            {
                needed -= 1;
            }
        }
        if needed > 0 {
            break;
        }
        let window = &ids[start..];
        if let Ok(text) = tok.decode(window, skip_special)
            && !text.ends_with('\u{FFFD}')
        {
            return window;
        }
        needed = 1;
    }
    ids
}

/// Borrow-free incremental detokenizer state for schedulers (such as
/// `ContinuousBatcher`) that store per-sequence state without holding a
/// borrow on [`TokenizerHandle`].
#[derive(Debug, Clone)]
pub struct DetokenizerState {
    skip_special: bool,
    window: Vec<u32>,
    /// Byte offset into `tok.decode(&self.window, self.skip_special)` that
    /// has already been emitted.
    emitted: usize,
    pending_tail: bool,
}

impl DetokenizerState {
    /// Start an empty detokenizer stream.
    pub fn new(skip_special: bool) -> Self {
        Self {
            skip_special,
            window: Vec::new(),
            emitted: 0,
            pending_tail: false,
        }
    }

    /// Prime the stream from an existing prompt prefix using a bounded tail
    /// seed instead of re-decoding the full prompt on every generated token.
    pub fn from_prompt(
        tok: &TokenizerHandle,
        prompt_ids: &[u32],
        skip_special: bool,
    ) -> Result<Self> {
        if prompt_ids.is_empty() {
            return Ok(Self::new(skip_special));
        }
        let seed = tail_seed_slice(tok, prompt_ids, skip_special);
        let seed_text = tok.decode(seed, skip_special)?;
        let emitted = seed_text.trim_end_matches('\u{FFFD}').len();
        Ok(Self {
            skip_special,
            window: seed.to_vec(),
            emitted,
            pending_tail: emitted < seed_text.len(),
        })
    }

    /// Append one generated token and emit any newly-stable text suffix.
    pub fn push(&mut self, tok: &TokenizerHandle, id: u32) -> Result<String> {
        self.window.push(id);
        let full = tok.decode(&self.window, self.skip_special)?;
        let (delta, new_emitted) = advance(&full, self.emitted);
        let delta_out = delta.to_string();
        self.emitted = new_emitted;
        self.pending_tail = new_emitted < full.len();

        if !self.pending_tail && self.window.len() >= REBASE_WINDOW_LEN {
            let tail = tail_seed_slice(tok, &self.window, self.skip_special);
            if tail.len() < self.window.len() {
                let tail_text = tok.decode(tail, self.skip_special)?;
                if !tail_text.ends_with('\u{FFFD}') {
                    self.emitted = tail_text.len();
                    self.window = tail.to_vec();
                }
            }
        }

        Ok(delta_out)
    }

    /// Flush any held-back tail at end of generation.
    pub fn finish(&mut self, tok: &TokenizerHandle) -> Result<String> {
        if self.window.is_empty() {
            return Ok(String::new());
        }
        let full = tok.decode(&self.window, self.skip_special)?;
        let out = if self.emitted < full.len() && full.is_char_boundary(self.emitted) {
            full[self.emitted..].to_string()
        } else {
            String::new()
        };
        self.emitted = full.len();
        self.pending_tail = false;
        Ok(out)
    }
}

/// Streaming detokenizer over a borrowed [`TokenizerHandle`].
///
/// ```ignore
/// let mut detok = StreamingDetokenizer::new(&tok, true);
/// for id in decoded_token_stream {
///     let delta = detok.push(id)?;   // emit to the client as it stabilizes
///     if !delta.is_empty() { send(delta); }
/// }
/// send(detok.finish()?);             // flush any held-back tail
/// ```
pub struct StreamingDetokenizer<'t> {
    tok: &'t TokenizerHandle,
    state: DetokenizerState,
    /// Generated tokens pushed so far (via [`push`](Self::push)).
    pushed: Vec<u32>,
}

impl<'t> StreamingDetokenizer<'t> {
    pub fn new(tok: &'t TokenizerHandle, skip_special: bool) -> Self {
        Self {
            tok,
            state: DetokenizerState::new(skip_special),
            pushed: Vec::new(),
        }
    }

    /// Prime a streaming detokenizer from an already-encoded prompt using a
    /// bounded tail seed (avoiding O(prompt_len) re-decodes per step).
    pub fn from_prompt(
        tok: &'t TokenizerHandle,
        prompt_ids: &[u32],
        skip_special: bool,
    ) -> Result<Self> {
        Ok(Self {
            tok,
            state: DetokenizerState::from_prompt(tok, prompt_ids, skip_special)?,
            pushed: Vec::new(),
        })
    }

    /// Append a token and return any newly-stable text (may be empty when
    /// the token only extends an incomplete multi-byte char).
    pub fn push(&mut self, id: u32) -> Result<String> {
        self.pushed.push(id);
        self.state.push(self.tok, id)
    }

    /// Flush everything decoded so far, including a held-back tail. Call
    /// once at the end of generation (after the last `push`).
    pub fn finish(&mut self) -> Result<String> {
        self.state.finish(self.tok)
    }

    /// The generated text decoded so far (tokens passed to [`push`](Self::push)).
    pub fn text(&self) -> Result<String> {
        self.tok.decode(&self.pushed, self.state.skip_special)
    }

    /// Generated tokens accumulated so far.
    pub fn ids(&self) -> &[u32] {
        &self.pushed
    }
}

/// Stateless incremental detokenization: decode `ids` and return the next
/// *stable* text beyond byte offset `emitted`, plus the new offset. Lets a
/// caller (e.g. a continuous-batching scheduler) keep per-sequence `(ids,
/// emitted)` state without holding a borrow of the tokenizer.
pub fn incremental_emit(
    tok: &TokenizerHandle,
    ids: &[u32],
    emitted: usize,
    skip_special: bool,
) -> Result<(String, usize)> {
    let full = tok.decode(ids, skip_special)?;
    let (delta, new_emitted) = advance(&full, emitted);
    Ok((delta.to_string(), new_emitted))
}

fn advance(full: &str, emitted: usize) -> (&str, usize) {
    let stable = full.trim_end_matches('\u{FFFD}').len();
    // Invariant: append-only generation keeps `full[..emitted]` fixed, so
    // `emitted` stays a char boundary. Guard defensively anyway.
    if stable <= emitted || emitted > full.len() || !full.is_char_boundary(emitted) {
        return ("", emitted.min(full.len()));
    }
    (&full[emitted..stable], stable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiktoken::{SpecialToken, TikTokenSpec, from_ranks};
    use std::path::Path;

    fn byte_level_test_tokenizer() -> TokenizerHandle {
        let mut ranks: Vec<(Vec<u8>, u32)> = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
        let mut next = 256u32;
        for w in [
            b"hello".as_slice(),
            b" world",
            b"    ",
            b"def ",
            b"return",
            b"\n\n",
            b"foo",
            b"bar",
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
                SpecialToken {
                    content: "<|pad|>".into(),
                    id: next + 2,
                    special: true,
                },
            ],
        };
        from_ranks(&ranks, &spec).unwrap()
    }

    fn metaspace_test_tokenizer() -> TokenizerHandle {
        use tokenizers::AddedToken;
        use tokenizers::models::bpe::BPE;
        use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};

        let vocab: tokenizers::models::bpe::Vocab = [
            ("<unk>", 0),
            ("<s>", 1),
            ("</s>", 2),
            ("▁hello", 3),
            ("▁world", 4),
            ("▁foo", 5),
            ("▁bar", 6),
            ("▁baz", 7),
            ("▁qux", 8),
            ("▁code", 9),
            ("▁", 10),
            (",", 11),
            (".", 12),
            ("\n", 13),
            ("a", 14),
            ("b", 15),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut raw = crate::tokenizer::RawTokenizer::new(bpe);
        raw.add_special_tokens(&[
            AddedToken::from("<unk>", true),
            AddedToken::from("<s>", true),
            AddedToken::from("</s>", true),
        ]);
        raw.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::Always, true)));
        raw.with_decoder(Some(tokenizers::decoders::metaspace::Metaspace::new(
            '▁',
            tokenizers::decoders::metaspace::PrependScheme::Always,
            true,
        )));
        TokenizerHandle::from_raw(raw)
    }

    fn full_prefix_deltas(
        tok: &TokenizerHandle,
        prompt: &[u32],
        cont: &[u32],
        skip_special: bool,
    ) -> (Vec<String>, String) {
        let mut seq = prompt.to_vec();
        let init = tok.decode(&seq, skip_special).unwrap();
        let mut emitted = init.trim_end_matches('\u{FFFD}').len();
        let mut deltas = Vec::with_capacity(cont.len());
        for &id in cont {
            seq.push(id);
            let (d, next_e) = incremental_emit(tok, &seq, emitted, skip_special).unwrap();
            emitted = next_e;
            deltas.push(d);
        }
        let full = tok.decode(&seq, skip_special).unwrap();
        let tail = if emitted < full.len() {
            full[emitted..].to_string()
        } else {
            String::new()
        };
        (deltas, tail)
    }

    fn tail_seeded_deltas(
        tok: &TokenizerHandle,
        prompt: &[u32],
        cont: &[u32],
        skip_special: bool,
    ) -> (Vec<String>, String) {
        let mut detok = StreamingDetokenizer::from_prompt(tok, prompt, skip_special).unwrap();
        let mut deltas = Vec::with_capacity(cont.len());
        for &id in cont {
            deltas.push(detok.push(id).unwrap());
        }
        let tail = detok.finish().unwrap();
        (deltas, tail)
    }

    #[test]
    fn emits_growing_suffix() {
        let (d, e) = advance("Hello", 0);
        assert_eq!(d, "Hello");
        assert_eq!(e, 5);
        let (d, e) = advance("Hello world", e);
        assert_eq!(d, " world");
        assert_eq!(e, 11);
    }

    #[test]
    fn holds_back_incomplete_multibyte() {
        let (d, e) = advance("hi\u{FFFD}", 2);
        assert_eq!(d, "");
        assert_eq!(e, 2);
        let (d, e) = advance("hié", 2);
        assert_eq!(d, "é");
        assert_eq!(e, "hié".len());
    }

    #[test]
    fn no_change_emits_nothing() {
        let (d, e) = advance("abc", 3);
        assert_eq!(d, "");
        assert_eq!(e, 3);
    }

    #[test]
    fn trailing_replacement_run_held_back() {
        let (d, e) = advance("ok\u{FFFD}\u{FFFD}", 2);
        assert_eq!(d, "");
        assert_eq!(e, 2);
    }

    #[test]
    fn tail_seeded_matches_full_prefix_across_diverse_inputs() {
        let tok = byte_level_test_tokenizer();
        let pad_id = tok.encode("<|pad|>", false).unwrap()[0];
        let im_start = tok.encode("<|im_start|>", false).unwrap()[0];
        let im_end = tok.encode("<|im_end|>", false).unwrap()[0];

        let samples = [
            "The quick brown fox jumps over the lazy dog. ",
            "def f(x):\n    return {k: v for k, v in x.items() if v}\n",
            "机器学习是人工智能的一个分支。東京は日本の首都です。",
            "Emoji 👩‍👩‍👧‍👦 🇧🇪 🧑🏽‍💻 ✨🔥 café naïve résumé ",
            "\t\n    spaces and\ttabs\n\n\n",
        ];

        // Build prompts covering prose, code, CJK, emoji, empty/special runs, and truncated UTF-8.
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        for s in samples {
            let mut p = Vec::new();
            p.push(im_start);
            p.extend(tok.encode(&s.repeat(12), false).unwrap());
            p.push(im_end);
            prompts.push(p);
        }
        // Prompt ending with a run of special tokens (skipped when skip_special=true).
        let mut special_tail = tok.encode("hello world foo bar baz qux", false).unwrap();
        special_tail.extend(std::iter::repeat_n(pad_id, 20));
        prompts.push(special_tail);

        // Prompt ending with >256 skipped special tokens (must fall back safely).
        let mut huge_special = tok.encode("hello world", false).unwrap();
        huge_special.extend(std::iter::repeat_n(pad_id, 270));
        prompts.push(huge_special);

        // Prompt cut mid-emoji (incomplete trailing UTF-8).
        let emoji_ids = tok.encode("prefix hello world 🔥", false).unwrap();
        prompts.push(emoji_ids[..emoji_ids.len() - 2].to_vec());

        // Short & empty prompts.
        prompts.push(vec![]);
        prompts.push(tok.encode("hi", false).unwrap());

        let cont = tok
            .encode(
                "    if x:\n        return \"🔥中é\" # done\n<|im_end|>",
                false,
            )
            .unwrap();

        for skip in [true, false] {
            for (idx, prompt) in prompts.iter().enumerate() {
                let (want_d, want_t) = full_prefix_deltas(&tok, prompt, &cont, skip);
                let (got_d, got_t) = tail_seeded_deltas(&tok, prompt, &cont, skip);
                assert_eq!(got_d, want_d, "delta mismatch on prompt {idx} skip={skip}");
                assert_eq!(got_t, want_t, "tail mismatch on prompt {idx} skip={skip}");
            }
        }
    }

    #[test]
    fn tail_seeded_preserves_metaspace_leading_spaces() {
        let tok = metaspace_test_tokenizer();
        // Repeat enough tokens so both initial seed and sliding rebase trigger.
        let mut prompt = vec![1u32]; // <s>
        for _ in 0..30 {
            prompt.extend([3, 4, 5, 6, 7, 8, 9]);
        }
        let mut cont = Vec::new();
        for _ in 0..20 {
            cont.extend([3, 10, 4, 11, 5, 13, 6, 12]);
        }
        for skip in [true, false] {
            let (want_d, want_t) = full_prefix_deltas(&tok, &prompt, &cont, skip);
            let (got_d, got_t) = tail_seeded_deltas(&tok, &prompt, &cont, skip);
            assert_eq!(got_d, want_d, "metaspace delta mismatch skip={skip}");
            assert_eq!(got_t, want_t, "metaspace tail mismatch skip={skip}");
        }
    }

    #[test]
    fn sliding_rebase_long_generation_matches_full_decode() {
        let tok = byte_level_test_tokenizer();
        let cont = tok
            .encode(
                &"def step(i):\n    return f\"item-{i}-🔥-中\"\n".repeat(16),
                false,
            )
            .unwrap();
        assert!(cont.len() > REBASE_WINDOW_LEN * 2);
        let (want_d, want_t) = full_prefix_deltas(&tok, &[], &cont, true);
        let mut detok = StreamingDetokenizer::new(&tok, true);
        let got_d: Vec<String> = cont.iter().map(|&id| detok.push(id).unwrap()).collect();
        let got_t = detok.finish().unwrap();
        assert_eq!(got_d, want_d);
        assert_eq!(got_t, want_t);
        assert_eq!(detok.ids(), cont.as_slice());
        assert_eq!(detok.text().unwrap(), tok.decode(&cont, true).unwrap());
    }

    #[test]
    fn real_inkling2_tokenizer_identity_when_present() {
        let Some(path_os) = std::env::var_os("TEST_TOKENIZER_JSON") else {
            return;
        };
        let path = Path::new(&path_os);
        if !path.is_file() {
            return;
        }
        let tok = crate::tokenizer::load_tokenizer(path).unwrap();
        let prompt_text = "<|message_user|>\n".to_string()
            + &"def f(x):\n    return {k: v for k, v in x.items() if v} # 机器学习 🚀\n".repeat(40)
            + "<|end_message|>\n<|message_model|>\n";
        let mut prompt = tok.encode(&prompt_text, false).unwrap();
        // Also test trailing emoji cut + special tokens.
        let emoji = tok.encode("👩‍👩‍👧‍👦 🇧🇪 🧑🏽‍💻 日本語", false).unwrap();
        let cont = tok
            .encode(
                "    result = [1, 2, 3] # ✨🔥 中文 café\n<|end_message|>",
                false,
            )
            .unwrap();

        for skip in [true, false] {
            let (want_d, want_t) = full_prefix_deltas(&tok, &prompt, &cont, skip);
            let (got_d, got_t) = tail_seeded_deltas(&tok, &prompt, &cont, skip);
            assert_eq!(got_d, want_d, "inkling2 delta mismatch skip={skip}");
            assert_eq!(got_t, want_t, "inkling2 tail mismatch skip={skip}");
            let seed = tail_seed_slice(&tok, &prompt, skip);
            assert!(
                seed.len() < prompt.len(),
                "expected tail seed ({}) < full prompt ({})",
                seed.len(),
                prompt.len()
            );
        }

        // Cut inside multi-byte emoji at end of prompt.
        prompt.extend_from_slice(&emoji[..emoji.len().saturating_sub(1)]);
        for skip in [true, false] {
            let (want_d, want_t) = full_prefix_deltas(&tok, &prompt, &cont, skip);
            let (got_d, got_t) = tail_seeded_deltas(&tok, &prompt, &cont, skip);
            assert_eq!(
                got_d, want_d,
                "inkling2 cut-emoji delta mismatch skip={skip}"
            );
            assert_eq!(
                got_t, want_t,
                "inkling2 cut-emoji tail mismatch skip={skip}"
            );
        }
    }
}
