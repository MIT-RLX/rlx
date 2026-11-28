// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A small stateful language model package, with and without the circuit,
//! through every way the runtime decodes: prompt function, steps, growth,
//! rewinds, batches, continuous batching, speculative checks, snapshots.

use rlx_circuit::{Grouping, Spec, TokenTable, next_token, package::add_circuit};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Dim, Graph, NodeId, Op, Shape};
use rlx_runtime::model::{Model, Tensor, TextCodec, open_source, rlxp, set_tokenizer_loader};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// One character a token; `.` (id 0) is never an operator.
const CHARS: &str = ".0123456789+-*= x/$";
const WIDTH: usize = 8;

fn vocab() -> usize {
    CHARS.len()
}

fn strings() -> Vec<Option<String>> {
    CHARS.chars().map(|c| Some(c.to_string())).collect()
}

fn encode(text: &str) -> Vec<u32> {
    text.chars()
        .map(|c| CHARS.find(c).unwrap() as u32)
        .collect()
}

fn decode(ids: &[u32]) -> String {
    ids.iter()
        .map(|&i| CHARS.as_bytes()[i as usize] as char)
        .collect()
}

struct Codec;
impl TextCodec for Codec {
    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(encode(text))
    }
    fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        Ok(decode(ids))
    }
}

/// `[token, logit]`: the base model's logits depend on the token alone.
fn head() -> Vec<f32> {
    let v = vocab();
    (0..v * v)
        .map(|i| ((i * 7919 + 13) % 101) as f32 * 0.1)
        .collect()
}

const CAP: Dim = Dim::Dynamic(0);
const BATCH: Dim = Dim::Dynamic(1);

fn f32s(d: &[Dim]) -> Shape {
    Shape::from_dims(d, DType::F32)
}

fn fixed(n: usize) -> Dim {
    Dim::Static(n)
}

/// `tokens` at a time after the cache: logits `[batch, tokens, vocab]`.
fn step(name: &str, batch: Dim, tokens: usize, starts: bool) -> Graph {
    let mut g = Graph::new(name);
    let v = vocab();
    let n = fixed(tokens);
    let ids = g.input("input_ids", f32s(&[batch, n]));
    let pos = g.input("position", Shape::new(&[1], DType::F32));
    if starts {
        g.input("starts", f32s(&[batch]));
    }
    let cache = g.input("past_k_0", f32s(&[batch, CAP, fixed(WIDTH)]));
    let embed = g.param("embed", Shape::new(&[v, WIDTH], DType::F32));
    let table = g.param("head", Shape::new(&[v, v], DType::F32));
    let rows = g.gather(embed, ids, 0, f32s(&[batch, n, fixed(WIDTH)]));
    let next = g.add_node(
        Op::DynamicUpdateSlice { axis: 1 },
        vec![cache, rows, pos],
        f32s(&[batch, CAP, fixed(WIDTH)]),
    );
    let logits = g.gather(table, ids, 0, f32s(&[batch, n, fixed(v)]));
    g.set_outputs(vec![logits, next]);
    g.set_vars(vec![(cache, 1)]);
    g
}

fn prefill(seq: usize) -> Graph {
    let mut g = Graph::new("prefill");
    let v = vocab();
    let ids = g.input("input_ids", Shape::new(&[1, seq], DType::F32));
    let last = g.input("last", Shape::new(&[1], DType::F32));
    let embed = g.param("embed", Shape::new(&[v, WIDTH], DType::F32));
    let table = g.param("head", Shape::new(&[v, v], DType::F32));
    let rows = g.gather_(embed, ids, 0);
    let at: NodeId = g.gather_(ids, last, 1);
    let logits = g.gather_(table, at, 0);
    g.set_outputs(vec![logits, rows]);
    g
}

fn write_base(dir: &Path) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
    let path = dir.join("base.rlxp");
    let v = vocab();
    let mut module = rlx_ir::rlxmodel::Module::new(vec![
        step("step", BATCH, 1, true),
        prefill(24),
        step("check", fixed(1), 4, false),
    ]);
    module.dims = vec![("cap".into(), 0), ("batch".into(), 1)];
    module.model = Some(json!({
        "name": "chars", "family": "chars",
        "entries": {"generate": {
            "functions": ["step"],
            "sizes": [{"cap": 8, "batch": 1}, {"cap": 32, "batch": 1}],
            "batch": "batch",
            "max_context": 256,
            "tokenizer": "tokenizer.json",
            "vocab_size": v,
            "inputs": {"input_ids": "token", "position": "position", "starts": "starts"},
            "state_update": "replace",
            "state": [["past_k_0", 1]],
            "logits": 0,
            "prefill": {
                "function": "prefill",
                "inputs": {"input_ids": "tokens", "last": "last"},
                "logits": 0,
                "state": [1],
            },
            "check": {
                "function": "check",
                "sizes": [{"cap": 64}, {"cap": 128}],
                "tokens": 4,
                "inputs": {"input_ids": "tokens", "position": "position"},
                "logits": 0,
            },
        }},
    }));
    let embed: Vec<f32> = (0..v * WIDTH).map(|i| i as f32 * 0.25).collect();
    rlxp::save_package_module(
        &path,
        &module,
        &[
            Tensor::f32("embed", vec![v, WIDTH], &embed),
            Tensor::f32("head", vec![v, v], &head()),
        ],
        &[],
    )
    .unwrap();
    path
}

const PROMPTS: &[&str] = &[
    "5 + 3 =",
    "x. 12 * 12 =",
    "7-9=",
    ". -5 - -3 =",
    "x. 1 + 2 + 3 =",
    "x 12 + 3 =",
    "8 / 2 + 3 =",
    "$5+3=",
    "999999 * 999999 =",
    "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx. 100000-1=",
    "x",
];

struct Case {
    spec: Spec,
    table: TokenTable,
}

impl Case {
    /// What greedy decoding gives: the circuit's token, else the model's.
    fn expect(&self, prompt: &str, n: usize) -> Vec<u32> {
        let (v, head) = (vocab(), head());
        let mut ids = encode(prompt);
        for _ in 0..n {
            let t = next_token(&self.spec, &self.table, &ids).unwrap_or_else(|| {
                let row = &head[*ids.last().unwrap() as usize * v..][..v];
                (0..v)
                    .rev()
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .unwrap() as u32
            });
            ids.push(t);
        }
        ids.split_off(encode(prompt).len())
    }

    fn logits_agree(&self, ids: &[u32], got: &[f32], at: &str) {
        let v = vocab();
        match next_token(&self.spec, &self.table, ids) {
            Some(t) => {
                let best = (0..v).max_by(|&a, &b| got[a].total_cmp(&got[b])).unwrap();
                assert_eq!(best as u32, t, "{at}");
            }
            None => {
                let row = &head()[*ids.last().unwrap() as usize * v..][..v];
                let same = got.iter().zip(row).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "logits changed: {at}");
            }
        }
    }
}

fn open(path: &Path, device: &str, options: Value) -> Box<dyn Model> {
    let mut o = json!({"device": device});
    for (k, v) in options.as_object().unwrap() {
        o[k] = v.clone();
    }
    open_source(path.to_str().unwrap(), o).unwrap()
}

fn devices() -> Vec<&'static str> {
    use rlx_runtime::Device;
    [
        ("cpu", Device::Cpu),
        ("metal", Device::Metal),
        ("mlx", Device::Mlx),
        ("gpu", Device::Gpu),
        ("vulkan", Device::Vulkan),
        ("cuda", Device::Cuda),
        ("rocm", Device::Rocm),
    ]
    .into_iter()
    .filter(|(_, d)| rlx_runtime::is_available(*d))
    .map(|(n, _)| n)
    .collect()
}

#[test]
fn every_decode_path_sees_the_history() {
    set_tokenizer_loader(|_, _| Ok(Box::new(Codec)));
    let dir = std::env::temp_dir().join(format!("rlx-circuit-{}", std::process::id()));
    let base = write_base(&dir);
    let before = std::fs::read(&base).unwrap();
    let case = Case {
        spec: Spec::new(6, Grouping::Right).unwrap(),
        table: TokenTable::from_strings(&strings()).unwrap(),
    };
    let path = dir.join("circuit.rlxp");
    add_circuit(&base, &path, &case.spec, &case.table, "alu").unwrap();

    // Nothing an existing reader would refuse, and the input as it was.
    assert_eq!(std::fs::read(&base).unwrap(), before);
    let (old, new) = (
        rlxp::package_model(&base).unwrap(),
        rlxp::package_model(&path).unwrap(),
    );
    assert_eq!(rlxp::features_of(&old), rlxp::features_of(&new));
    assert_eq!(old["features"], new["features"]);
    // Twice, or over itself, is refused.
    assert!(add_circuit(&base, &base, &case.spec, &case.table, "alu").is_err());
    let again = dir.join("again.rlxp");
    assert!(add_circuit(&path, &again, &case.spec, &case.table, "alu").is_err());

    let n = 18;
    let mut covered = 0;
    for device in devices() {
        let off = json!({"speculative": false, "check_extend": false});
        for (what, options) in [
            ("steps", off.clone()),
            (
                "check",
                json!({"speculative": false, "check_extend": true, "prefix_cache": "on"}),
            ),
            ("speculative", json!({"speculative": true})),
        ] {
            let mut m = open(&path, device, options);
            for p in PROMPTS {
                let got = m.generate_text(p, &json!({"max_tokens": n})).unwrap();
                let want = decode(&case.expect(p, n));
                assert_eq!(got, want, "{device} {what} {p:?}");
                covered += 1;
            }
            // The logits themselves, token by token, then back at a prefix.
            let lm = m.lm().unwrap();
            for p in PROMPTS {
                let mut ids = encode(p);
                for t in case.expect(p, 6) {
                    let got = lm.predict_logits(&ids).unwrap();
                    case.logits_agree(&ids, &got, &format!("{device} {what} {:?}", decode(&ids)));
                    ids.push(t);
                }
                let cut = encode(p);
                let got = lm.predict_logits(&cut).unwrap();
                case.logits_agree(&cut, &got, &format!("{device} {what} back {p:?}"));
            }
            // A snapshot resumes with its history.
            let ids = encode("x. 12 + 30 = ");
            lm.prefill_logits(&ids).unwrap();
            let snap = lm.export_session().unwrap();
            lm.predict_logits(&encode("7-9=")).unwrap();
            assert!(lm.restore_session(&snap), "{device} {what}");
            let got = lm.decode_logits(encode("4")[0]).unwrap();
            let mut ids = ids;
            ids.extend(encode("4"));
            case.logits_agree(&ids, &got, &format!("{device} {what} snapshot"));
        }

        // Lockstep batches, their shared prefix through the prompt function.
        let mut m = open(&path, device, off.clone());
        let got = m
            .generate_batch(PROMPTS, &json!({"max_tokens": n}))
            .unwrap();
        for (p, got) in PROMPTS.iter().zip(got) {
            assert_eq!(got, decode(&case.expect(p, n)), "{device} batch {p:?}");
        }

        // Continuous batching: requests join at their own start rows, over
        // rows other requests left.
        let mut m = open(&path, device, off.clone());
        let lm = m.lm().unwrap();
        lm.serve_open(2).unwrap();
        let mut waiting: Vec<&str> = PROMPTS.iter().copied().filter(|p| p.len() < 30).collect();
        let total = waiting.len();
        let mut running: Vec<Option<(&str, Vec<u32>)>> = vec![None, None];
        let mut finished = 0;
        while finished < total {
            while running.iter().any(Option::is_none)
                && let Some(p) = waiting.pop()
            {
                let slot = lm.serve_add(&encode(p)).unwrap();
                running[slot] = Some((p, Vec::new()));
            }
            for (slot, token) in lm.serve_step().unwrap() {
                let Some((p, out)) = running[slot].as_mut() else {
                    continue;
                };
                out.push(token);
                if out.len() == 14 {
                    assert_eq!(*out, case.expect(p, 14), "{device} serving {p:?}");
                    lm.serve_remove(slot);
                    running[slot] = None;
                    finished += 1;
                }
            }
        }

        // Without the circuit, the base package still runs as it did.
        let mut m = open(&base, device, off);
        let got = m.lm().unwrap().predict_logits(&encode("5 + 3 =")).unwrap();
        let v = vocab();
        assert_eq!(got, head()[encode("=")[0] as usize * v..][..v], "{device}");
        println!("{device}: every path");
    }
    assert!(covered >= PROMPTS.len() * 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn what_it_cannot_cover_is_refused() {
    set_tokenizer_loader(|_, _| Ok(Box::new(Codec)));
    let dir = std::env::temp_dir().join(format!("rlx-circuit-refuse-{}", std::process::id()));
    let base = write_base(&dir);
    let spec = Spec::new(6, Grouping::Right).unwrap();
    let table = TokenTable::from_strings(&strings()).unwrap();
    let pack = rlx_runtime::pkg::open_rlxp(&base).unwrap();
    let module = || pack.module_with(rlx_pkg::MaterializeMode::HotOnly).unwrap();
    let refused = |change: &dyn Fn(&mut Value)| {
        let mut m = module();
        let mut model = m.model.clone().unwrap();
        change(&mut model);
        model.as_object_mut().unwrap().remove("features");
        m.model = Some(model);
        let path = dir.join("changed.rlxp");
        rlxp::save_package_module(&path, &m, &[], &[]).unwrap();
        add_circuit(&path, &dir.join("out.rlxp"), &spec, &table, "alu").unwrap_err()
    };
    let generate = "/entries/generate";
    let e = refused(&|m| {
        m.pointer_mut(generate).unwrap()["media"] = json!({"embed": {}});
    });
    assert!(e.contains("media"), "{e}");
    let e = refused(&|m| {
        m.pointer_mut(generate).unwrap()["inputs"]["position"] = json!("rope_offset");
    });
    assert!(e.contains("position"), "{e}");
    let e = refused(&|m| {
        m.pointer_mut(generate).unwrap()["prefill"]["inputs"] = json!({"input_ids": "tokens"});
    });
    assert!(e.contains("last"), "{e}");
    let wrong = TokenTable::from_strings(&strings()[..vocab() - 1]).unwrap();
    let e = add_circuit(&base, &dir.join("out.rlxp"), &spec, &wrong, "alu").unwrap_err();
    assert!(e.contains("logits"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
