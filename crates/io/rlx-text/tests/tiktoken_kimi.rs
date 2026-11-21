// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Kimi TikToken tokenizer against OpenAI's `tiktoken` on the real
//! vocabulary. Needs `RLX_KIMI_TOKENIZER_DIR` (a `moonshotai/Kimi-K3` checkout's
//! `tiktoken.model`, `tokenizer_config.json`, `config.json`) and
//! `RLX_KIMI_TOKENIZER_REF` (JSON `{texts, with_special}` from `tiktoken.Encoding`
//! built as `tokenization_kimi.py` builds it); skipped without them.

use std::path::PathBuf;

#[test]
fn kimi_matches_tiktoken() {
    let (Ok(dir), Ok(reference)) = (
        rlx_ir::env::read("RLX_KIMI_TOKENIZER_DIR"),
        rlx_ir::env::read("RLX_KIMI_TOKENIZER_REF"),
    ) else {
        eprintln!("skipped: set RLX_KIMI_TOKENIZER_DIR and RLX_KIMI_TOKENIZER_REF");
        return;
    };
    let dir = PathBuf::from(dir);
    // the generic loader finds it too, given the missing `tokenizer.json`
    let t = rlx_text::load_tokenizer(&dir.join("tokenizer.json")).unwrap();
    let r: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
    let texts: Vec<String> = serde_json::from_value(r["texts"].clone()).unwrap();
    let want: Vec<Vec<u32>> = serde_json::from_value(r["with_special"].clone()).unwrap();
    let mut bad = 0;
    for (text, want) in texts.iter().zip(&want) {
        let got = t.encode(text, false).unwrap();
        if &got != want {
            bad += 1;
            eprintln!("MISMATCH {text:?}\n  got  {got:?}\n  want {want:?}");
        }
        assert_eq!(&t.decode(&got, false).unwrap(), text, "round trip {text:?}");
    }
    assert_eq!(bad, 0, "{bad} of {} texts encode differently", texts.len());
}
