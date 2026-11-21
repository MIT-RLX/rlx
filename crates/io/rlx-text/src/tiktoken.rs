// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! TikToken BPE files (`tiktoken.model`: one `base64(token) rank` per line, as
//! Kimi-K2/K3, DeepSeek and others ship) loaded as an ordinary
//! [`TokenizerHandle`], so every caller of `tokenizers` works on them unchanged.
//!
//! The file is converted, in memory, into the `tokenizers` model it is
//! equivalent to:
//!
//! * byte-level BPE: each token's bytes through GPT-2's byte→char table, the
//!   rank as its id;
//! * merges derived from the ranks — token `t` of rank `r` is the merge of the
//!   two parts that rank-ordered BPE over `t`'s bytes, using only ranks `< r`,
//!   ends with. Listed by `r`, so `tokenizers`' merge priority is tiktoken's;
//! * `ignore_merges`: a pre-token that is itself in the vocabulary is emitted
//!   whole, as tiktoken does before merging;
//! * the split regex as a `Split` pre-tokenizer (`fancy-regex`, so lookaheads
//!   and class intersections work), then byte-level without its own regex;
//! * special tokens as added tokens.
//!
//! [`TikTokenSpec::kimi`] is Moonshot's `tokenization_kimi.py` setup.

use crate::tokenizer::{RawTokenizer, TokenizerHandle};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

/// `cl100k_base`'s split pattern (the usual default for TikToken files).
pub const CL100K_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Kimi-K2 / K3's split pattern (`tokenization_kimi.py`: Han runs split from
/// other letters, cased words with optional contractions).
pub const KIMI_PATTERN: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One special token: its text, id, and whether `decode(.., skip_special =
/// true)` drops it (`added_tokens_decoder[id].special`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialToken {
    pub content: String,
    pub id: u32,
    pub special: bool,
}

/// How to read a TikToken file: the split pattern and the special tokens.
#[derive(Debug, Clone)]
pub struct TikTokenSpec {
    pub pattern: String,
    pub specials: Vec<SpecialToken>,
}

impl TikTokenSpec {
    /// Kimi's setup (`tokenization_kimi.py`): [`KIMI_PATTERN`], and the 256 ids
    /// after the BPE vocabulary reserved for special tokens — named from
    /// `tokenizer_config.json`'s `added_tokens_decoder` (`config` is its text),
    /// the rest `<|reserved_token_{id}|>`.
    pub fn kimi(n_base: u32, tokenizer_config: Option<&str>) -> Result<Self> {
        Ok(Self {
            pattern: KIMI_PATTERN.into(),
            specials: reserved_specials(n_base, 256, tokenizer_config)?,
        })
    }
}

/// `count` special-token ids starting at `n_base`, named from an HF
/// `tokenizer_config.json` (`added_tokens_decoder`) where it names them.
pub fn reserved_specials(
    n_base: u32,
    count: u32,
    tokenizer_config: Option<&str>,
) -> Result<Vec<SpecialToken>> {
    let mut named: HashMap<u32, (String, bool)> = HashMap::new();
    if let Some(text) = tokenizer_config {
        let v: serde_json::Value = serde_json::from_str(text).context("tokenizer_config.json")?;
        if let Some(m) = v.get("added_tokens_decoder").and_then(|m| m.as_object()) {
            for (k, t) in m {
                let id: u32 = k.parse().context("added_tokens_decoder id")?;
                let content = t
                    .get("content")
                    .and_then(|c| c.as_str())
                    .context("added token without content")?;
                let special = t.get("special").and_then(|s| s.as_bool()).unwrap_or(false);
                named.insert(id, (content.to_string(), special));
            }
        }
    }
    let end = (n_base + count).max(named.keys().max().map_or(0, |m| m + 1));
    Ok((n_base..end)
        .map(|id| match named.remove(&id) {
            Some((content, special)) => SpecialToken {
                content,
                id,
                special,
            },
            None => SpecialToken {
                content: format!("<|reserved_token_{id}|>"),
                id,
                special: true,
            },
        })
        .collect())
}

/// Parse a `tiktoken.model` body into `(token bytes, rank)`.
pub fn parse_ranks(text: &str) -> Result<Vec<(Vec<u8>, u32)>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(n, l)| {
            let mut it = l.split_whitespace();
            let (Some(tok), Some(rank)) = (it.next(), it.next()) else {
                bail!("tiktoken line {}: expected `<base64> <rank>`", n + 1);
            };
            Ok((
                base64_decode(tok).with_context(|| format!("tiktoken line {}", n + 1))?,
                rank.parse()
                    .with_context(|| format!("tiktoken line {}: rank", n + 1))?,
            ))
        })
        .collect()
}

/// Load a TikToken file with `spec`.
pub fn load_tiktoken(path: &Path, spec: &TikTokenSpec) -> Result<TokenizerHandle> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path:?}"))?;
    from_ranks(&parse_ranks(&text)?, spec)
}

/// A model directory's TikToken tokenizer (`tiktoken.model` +
/// `tokenizer_config.json`), with the Kimi setup when `config.json`'s
/// `model_type` is a Kimi model and `cl100k_base`'s pattern otherwise.
pub fn load_tiktoken_dir(dir: &Path) -> Result<TokenizerHandle> {
    let text = std::fs::read_to_string(dir.join("tiktoken.model"))
        .with_context(|| format!("reading {:?}", dir.join("tiktoken.model")))?;
    let ranks = parse_ranks(&text)?;
    let n_base = ranks.iter().map(|(_, r)| r + 1).max().unwrap_or(0);
    let tok_cfg = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok();
    let model_type = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| {
            v.get("model_type")
                .and_then(|m| m.as_str())
                .map(String::from)
        });
    let spec = match model_type.as_deref() {
        Some(m) if m.starts_with("kimi") || m == "deepseek_v3" => {
            TikTokenSpec::kimi(n_base, tok_cfg.as_deref())?
        }
        _ => TikTokenSpec {
            pattern: CL100K_PATTERN.into(),
            specials: reserved_specials(n_base, 256, tok_cfg.as_deref())?,
        },
    };
    from_ranks(&ranks, &spec)
}

/// Build the tokenizer from `(token bytes, rank)` pairs.
pub fn from_ranks(ranks: &[(Vec<u8>, u32)], spec: &TikTokenSpec) -> Result<TokenizerHandle> {
    let byte_char = byte_to_char();
    let to_str = |b: &[u8]| -> String { b.iter().map(|&x| byte_char[x as usize]).collect() };
    let rank_of: HashMap<&[u8], u32> = ranks.iter().map(|(b, r)| (b.as_slice(), *r)).collect();
    ensure!(
        rank_of.len() == ranks.len(),
        "tiktoken file repeats a token"
    );

    let mut vocab = serde_json::Map::with_capacity(ranks.len());
    for (b, r) in ranks {
        vocab.insert(to_str(b), (*r).into());
    }
    let mut by_rank: Vec<&(Vec<u8>, u32)> = ranks.iter().filter(|(b, _)| b.len() > 1).collect();
    by_rank.sort_by_key(|(_, r)| *r);
    let mut merges = Vec::with_capacity(by_rank.len());
    for (b, r) in by_rank {
        // tokens BPE cannot reach as one merge stay reachable whole (ignore_merges)
        if let Some((left, right)) = last_merge(b, *r, &rank_of) {
            merges.push(serde_json::json!([to_str(left), to_str(right)]));
        }
    }
    let added: Vec<serde_json::Value> = spec
        .specials
        .iter()
        .map(|s| {
            serde_json::json!({
                "id": s.id, "content": s.content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": s.special,
            })
        })
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": spec.pattern}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            ],
        },
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": true, "vocab": vocab, "merges": merges,
        },
    });
    let raw = RawTokenizer::from_str(&json.to_string())
        .map_err(|e| anyhow::anyhow!("building the TikToken tokenizer: {e}"))?;
    Ok(TokenizerHandle::from_raw(raw))
}

/// The two parts tiktoken's rank-ordered BPE joins last when it builds `token`
/// from its bytes using only ranks below `rank`; `None` when that does not end
/// in exactly two parts.
fn last_merge<'a>(
    token: &'a [u8],
    rank: u32,
    rank_of: &HashMap<&[u8], u32>,
) -> Option<(&'a [u8], &'a [u8])> {
    // part boundaries; parts are token[b[i]..b[i+1]]
    let mut b: Vec<usize> = (0..=token.len()).collect();
    while b.len() > 3 {
        let mut best: Option<(u32, usize)> = None;
        for i in 0..b.len() - 2 {
            if let Some(&r) = rank_of.get(&token[b[i]..b[i + 2]])
                && r < rank
                && best.is_none_or(|(br, _)| r < br)
            {
                best = Some((r, i));
            }
        }
        let (_, i) = best?;
        b.remove(i + 1);
    }
    (b.len() == 3).then(|| (&token[b[0]..b[1]], &token[b[1]..b[2]]))
}

/// GPT-2's byte → printable char table (the byte-level alphabet).
fn byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let printable =
        |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut extra = 0u32;
    for b in 0..256u32 {
        table[b as usize] = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            extra += 1;
            char::from_u32(255 + extra).unwrap()
        };
    }
    table
}

fn base64_decode(s: &str) -> Result<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    }
    let digits: Vec<u32> = s
        .bytes()
        .filter(|&c| c != b'=')
        .map(|c| val(c).with_context(|| format!("bad base64 byte {:?}", c as char)))
        .collect::<Result<_>>()?;
    let mut out = Vec::with_capacity(digits.len() * 3 / 4);
    for chunk in digits.chunks(4) {
        let n = chunk.iter().fold(0u32, |a, &d| (a << 6) | d) << (6 * (4 - chunk.len()));
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        out.extend_from_slice(&bytes[..chunk.len().saturating_sub(1)]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("IQ==").unwrap(), b"!");
        assert_eq!(base64_decode("YWJj").unwrap(), b"abc");
    }

    /// A tiny vocabulary: bytes + "ab", "abc", "bc" — tiktoken would merge
    /// a·b first (rank 256), then ab·c (rank 258).
    #[test]
    fn tiny_vocab_encodes_like_tiktoken() {
        let mut ranks: Vec<(Vec<u8>, u32)> = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
        ranks.push((b"ab".to_vec(), 256));
        ranks.push((b"bc".to_vec(), 257));
        ranks.push((b"abc".to_vec(), 258));
        let spec = TikTokenSpec {
            pattern: CL100K_PATTERN.into(),
            specials: vec![SpecialToken {
                content: "<|end|>".into(),
                id: 259,
                special: true,
            }],
        };
        let t = from_ranks(&ranks, &spec).unwrap();
        assert_eq!(t.encode("abc", false).unwrap(), vec![258]);
        assert_eq!(t.encode("abd", false).unwrap(), vec![256, b'd' as u32]);
        assert_eq!(t.encode("abc<|end|>", false).unwrap(), vec![258, 259]);
        assert_eq!(t.decode(&[258, 259], true).unwrap(), "abc");
        assert_eq!(t.decode(&[258, 259], false).unwrap(), "abc<|end|>");
    }
}
