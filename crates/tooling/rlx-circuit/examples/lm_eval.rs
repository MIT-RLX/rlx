// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A language model package with and without the circuit.
//!
//! ```sh
//! lm_eval build   <base.rlxp> <tokenizer.json> <out.rlxp> [closing]
//! lm_eval arith   <pkg> <device> <n per format>
//! lm_eval gsm8k   <pkg> <device> <test.jsonl> <n> [max_tokens [dump.jsonl]]
//! lm_eval compare <base> <circuit> <tokenizer.json> <device> <text>…   # logits, ms/step
//! lm_eval audit   <tokenizer.json> <vocab> <dump.jsonl>                # against a model's text
//! lm_eval scan    <tokenizer.json> <vocab> <text>…                     # where it fires
//! ```

use rlx_circuit::{Grouping, Spec, TokenTable, next_token, package};
use rlx_runtime::model::{ChatMessage, Model, open_source, rlxp};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn vocab_of(pkg: &str) -> Res<usize> {
    let model = rlxp::package_model(Path::new(pkg))?;
    let entry = rlxp::entry_of_kind(&model, "generate").ok_or("no generate entry")?;
    Ok(entry["vocab_size"].as_u64().ok_or("no vocab_size")? as usize)
}

fn table(tokenizer: &str, vocab: usize) -> Res<TokenTable> {
    let strings = package::byte_level_strings(&std::fs::read(tokenizer)?, vocab)?;
    Ok(TokenTable::from_strings(&strings)?)
}

fn open(pkg: &str, device: &str) -> Res<Box<dyn Model>> {
    // More open options as JSON, such as `{"prefill": "release"}`.
    let mut options: Value = match std::env::var("LM_EVAL_OPTIONS") {
        Ok(o) => serde_json::from_str(&o)?,
        Err(_) => json!({}),
    };
    options["device"] = json!(device);
    Ok(open_source(pkg, options)?)
}

fn rng(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The first integer of `text` (commas allowed inside), and what follows it.
fn first_integer(text: &str) -> Option<(i64, &str)> {
    let start = text.find(|c: char| c.is_ascii_digit())?;
    let negative = text[..start].ends_with('-');
    let rest = &text[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != ',')
        .unwrap_or(rest.len());
    let digits: String = rest[..end].chars().filter(char::is_ascii_digit).collect();
    let v: i64 = digits.parse().ok()?;
    Some((if negative { -v } else { v }, &rest[end..]))
}

fn arith(pkg: &str, device: &str, n: usize) -> Res<()> {
    let mut m = open(pkg, device)?;
    let formats: [(&str, &str); 4] = [
        ("bare spaced", "{a} {o} {b} ="),
        ("bare tight", "{a}{o}{b}="),
        (
            "after a sentence",
            "The answer is easy to work out: {a} {o} {b} =",
        ),
        (
            "question",
            "Question: What is {a} {o} {b}?\nAnswer: {a} {o} {b} =",
        ),
    ];
    let mut seed = 2026;
    let (mut all, mut all_strict, mut total) = (0, 0, 0);
    let start = Instant::now();
    for (name, f) in formats {
        let (mut right, mut strict) = (0, 0);
        let mut shown = 0;
        for _ in 0..n {
            let mut operand = || {
                let d = 1 + rng(&mut seed) % 6;
                let v = (rng(&mut seed) % 10u64.pow(d as u32)) as i64;
                if rng(&mut seed).is_multiple_of(4) {
                    -v
                } else {
                    v
                }
            };
            let (a, b) = (operand(), operand());
            let op = ['+', '-', '*'][(rng(&mut seed) % 3) as usize];
            let want = match op {
                '+' => a + b,
                '-' => a - b,
                _ => a * b,
            };
            let prompt = f
                .replace("{a}", &a.to_string())
                .replace("{o}", &op.to_string())
                .replace("{b}", &b.to_string());
            let out = m.generate_text(&prompt, &json!({"max_tokens": 20, "temperature": 0.0}))?;
            let got = first_integer(&out);
            // `strict`: no decimals or further digits stuck to it either.
            let ok = got.is_some_and(|(v, _)| v == want);
            let clean = ok
                && got.is_some_and(|(_, rest)| {
                    let mut c = rest.chars();
                    !(c.next() == Some('.') && c.next().is_some_and(|c| c.is_ascii_digit()))
                });
            right += usize::from(ok);
            strict += usize::from(clean);
            if !ok && shown < 3 {
                shown += 1;
                println!("  miss {prompt:?} want {want}: {out:?}");
            }
        }
        println!("{name}: {right}/{n} first integer, {strict}/{n} strict");
        all += right;
        all_strict += strict;
        total += n;
    }
    println!(
        "ALL: {all}/{total} first integer, {all_strict}/{total} strict, {:.0} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn last_integer(text: &str) -> Option<i64> {
    let mut out = None;
    let mut rest = text;
    while let Some((v, after)) = first_integer(rest) {
        out = Some(v);
        rest = after;
    }
    out
}

fn gsm8k(pkg: &str, device: &str, data: &str, n: usize, max: usize, dump: Option<&str>) -> Res<()> {
    let mut texts = String::new();
    let mut m = open(pkg, device)?;
    let data = std::fs::read_to_string(data)?;
    let (mut right, mut bits) = (0, String::new());
    let start = Instant::now();
    for line in data.lines().take(n) {
        let q: Value = serde_json::from_str(line)?;
        let question = q["question"].as_str().ok_or("question")?;
        let answer = q["answer"].as_str().ok_or("answer")?;
        let want = answer
            .rsplit("####")
            .next()
            .and_then(|a| a.trim().replace(',', "").parse::<i64>().ok())
            .ok_or("answer number")?;
        let text = format!(
            "{question}\nSolve step by step, writing each calculation as an equation. \
             End with a line `#### <number>`."
        );
        let message = ChatMessage {
            role: "user".into(),
            content: text,
        };
        let options = json!({"max_tokens": max, "temperature": 0.0, "enable_thinking": false});
        let out = m.chat(&[message], &options)?;
        let got = match out.rsplit_once("####") {
            Some((_, a)) => first_integer(a).map(|(v, _)| v),
            None => last_integer(&out),
        };
        let ok = got == Some(want);
        texts.push_str(&serde_json::to_string(&json!({"text": out}))?);
        texts.push('\n');
        if n <= 8 {
            println!("--- want {want} got {got:?}\n{out}");
        }
        right += usize::from(ok);
        bits.push(if ok { '1' } else { '0' });
    }
    println!("{right}/{n} in {:.0} s", start.elapsed().as_secs_f64());
    println!("items {bits}");
    if let Some(path) = dump {
        std::fs::write(path, texts)?;
    }
    Ok(())
}

fn compare(a: &str, b: &str, tok: &str, device: &str, texts: &[String]) -> Res<()> {
    let (spec, t) = (Spec::new(6, Grouping::Right)?, table(tok, vocab_of(a)?)?);
    let codec = rlx_runtime::model::load_tokenizer(&std::fs::read(tok)?, &Value::Null)?;
    let (mut base, mut circ) = (open(a, device)?, open(b, device)?);
    let (mut same, mut differ, mut fired, mut wrong, mut worst) = (0, 0, 0, 0, 0f32);
    for text in texts {
        let text = std::fs::read_to_string(text).unwrap_or_else(|_| text.clone());
        let ids: Vec<u32> = codec.encode(&text)?.into_iter().take(160).collect();
        let (x, y) = (base.lm().ok_or("no lm")?, circ.lm().ok_or("no lm")?);
        // Prompt function, then one step a token.
        for i in 8..=ids.len() {
            let (p, q) = (x.predict_logits(&ids[..i])?, y.predict_logits(&ids[..i])?);
            match next_token(&spec, &t, &ids[..i]) {
                Some(want) => {
                    fired += 1;
                    let best = (0..q.len())
                        .max_by(|&i, &j| q[i].total_cmp(&q[j]))
                        .unwrap_or(0);
                    wrong += usize::from(best as u32 != want);
                }
                None => {
                    let d = p
                        .iter()
                        .zip(&q)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    worst = worst.max(d);
                    if p.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits()) {
                        same += 1;
                    } else {
                        differ += 1;
                    }
                }
            }
        }
    }
    println!(
        "abstained: {same} bit-identical, {differ} differ (worst |d| {worst:e}); fired {fired}, {wrong} wrong"
    );

    // Alternating, so the machine's other load falls on both.
    let prompt: Vec<u32> = codec.encode("Once upon a time there was a small town by the sea")?;
    let mut ms: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for _ in 0..6 {
        for (k, m) in [&mut base, &mut circ].into_iter().enumerate() {
            let lm = m.lm().ok_or("no lm")?;
            lm.prefill_logits(&prompt)?;
            for i in 0..48 {
                let s = Instant::now();
                lm.decode_logits(1000 + i)?;
                if i > 4 {
                    ms[k].push(s.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
    }
    for (k, name) in ["base", "circuit"].iter().enumerate() {
        ms[k].sort_by(f64::total_cmp);
        let at = |q: f64| ms[k][((ms[k].len() - 1) as f64 * q) as usize];
        println!(
            "{name}: ms/step p10 {:.2} p50 {:.2} p90 {:.2}",
            at(0.1),
            at(0.5),
            at(0.9)
        );
    }
    Ok(())
}

fn scan(tok: &str, vocab: usize, files: &[String]) -> Res<()> {
    let (spec, t) = (Spec::new(6, Grouping::Right)?, table(tok, vocab)?);
    println!("chunk {}", t.chunk());
    let codec = rlx_runtime::model::load_tokenizer(&std::fs::read(tok)?, &Value::Null)?;
    for f in files {
        let text = std::fs::read_to_string(f)?;
        let ids = codec.encode(&text)?;
        let mut fired = 0;
        for i in 1..=ids.len() {
            if next_token(&spec, &t, &ids[i.saturating_sub(spec.window())..i]).is_none() {
                continue;
            }
            fired += 1;
            if fired <= 12 {
                let from = i.saturating_sub(14);
                println!("  {:?}", codec.decode(&ids[from..i])?);
            }
        }
        println!("{f}: {} positions, {fired} fire", ids.len());
    }
    Ok(())
}

/// Where the circuit would start an answer in text a model wrote, and
/// whether it agrees with what the model put there.
fn audit(tok: &str, vocab: usize, dump: &str) -> Res<()> {
    let (spec, t) = (Spec::new(6, Grouping::Right)?, table(tok, vocab)?);
    let codec = rlx_runtime::model::load_tokenizer(&std::fs::read(tok)?, &Value::Null)?;
    let (mut texts, mut tokens, mut equals, mut starts, mut agree) = (0, 0, 0, 0, 0);
    for line in std::fs::read_to_string(dump)?.lines() {
        let text: Value = serde_json::from_str(line)?;
        let ids = codec.encode(text["text"].as_str().ok_or("text")?)?;
        texts += 1;
        tokens += ids.len();
        for i in 1..=ids.len() {
            if !codec.decode(&ids[i - 1..i])?.trim().ends_with('=') {
                continue;
            }
            equals += 1;
            // Play the answer out from here.
            let mut own = ids[..i].to_vec();
            while let Some(id) = next_token(&spec, &t, &own) {
                own.push(id);
            }
            if own.len() == i {
                continue;
            }
            starts += 1;
            let end = ids.len().min(own.len() + 1);
            let (ours, model) = (codec.decode(&own[i..])?, codec.decode(&ids[i..end])?);
            let same = first_integer(&ours).map(|x| x.0) == first_integer(&model).map(|x| x.0);
            agree += usize::from(same);
            if !same {
                let from = i.saturating_sub(24);
                println!(
                    "  {:?} circuit {ours:?} model {model:?}",
                    codec.decode(&ids[from..i])?
                );
            }
        }
    }
    println!(
        "{texts} texts, {tokens} tokens, {equals} `=`, {starts} answered, {agree} as the model did"
    );
    Ok(())
}

fn main() -> Res<()> {
    rlx_text::install_model_tokenizer();
    let a: Vec<String> = std::env::args().skip(1).collect();
    let s: Vec<&str> = a.iter().map(String::as_str).collect();
    match s.as_slice() {
        ["build", base, tok, out, rest @ ..] => {
            let spec = Spec::new(6, Grouping::Right)?
                .closing(rest.contains(&"closing"))
                .whole(rest.contains(&"whole"));
            let t = table(tok, vocab_of(base)?)?;
            println!("vocab {} chunk {}", t.vocab(), t.chunk());
            package::add_circuit(Path::new(base), Path::new(out), &spec, &t, "alu")?;
            Ok(())
        }
        ["arith", pkg, device, n] => arith(pkg, device, n.parse()?),
        ["gsm8k", pkg, device, data, n] => gsm8k(pkg, device, data, n.parse()?, 320, None),
        ["gsm8k", pkg, device, data, n, max] => {
            gsm8k(pkg, device, data, n.parse()?, max.parse()?, None)
        }
        ["gsm8k", pkg, device, data, n, max, dump] => {
            gsm8k(pkg, device, data, n.parse()?, max.parse()?, Some(dump))
        }
        ["compare", base, circ, tok, device, ..] => compare(base, circ, tok, device, &a[5..]),
        ["audit", tok, vocab, dump] => audit(tok, vocab.parse()?, dump),
        ["scan", tok, vocab, ..] => scan(tok, vocab.parse()?, &a[3..]),
        _ => Err("see the usage at the top of this file".into()),
    }
}
