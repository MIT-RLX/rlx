// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `chain` and `groups` optimizer configs: the host against the optimizers
//! they spell out, the device against the host, rates, checkpoints both ways.
#![cfg(feature = "training")]

use rlx_bind::ApiResult;
use rlx_bind::runtime::train::{Resident, Trainer, TrainerConfig, fused_rule, optimizer};
use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_optim::{AdamW, Chain, Groups, Muon, Optimizer, Piece};
use rlx_runtime::Device;
use serde_json::{Value, json};

const BATCH: usize = 4;
const ROWS: usize = 5;
const COLS: usize = 3;

fn regression() -> Graph {
    let f32s = |s: &[usize]| Shape::new(s, DType::F32);
    let mut g = Graph::new("mse");
    let x = g.input("x", f32s(&[BATCH, ROWS]));
    let t = g.input("t", f32s(&[BATCH, COLS]));
    let w = g.param("w", f32s(&[ROWS, COLS]));
    let b = g.param("b", f32s(&[1, COLS]));
    let pred = g.mm(x, w);
    let biased = g.add(pred, b);
    let diff = g.sub(biased, t);
    let sq = g.mul(diff, diff);
    let loss = g.mean(sq, vec![0, 1], false);
    g.set_outputs(vec![loss]);
    g
}

fn data(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + seed * 13 + 3) as f32 * 0.37).sin())
        .collect()
}

fn try_trainer(optimizer: &Value, device: &str, resident: Resident) -> ApiResult<Trainer> {
    Trainer::new(
        regression(),
        TrainerConfig {
            wrt: vec!["w".into(), "b".into()],
            init: vec![
                ("w".into(), data(5, ROWS * COLS)),
                ("b".into(), data(9, COLS)),
            ],
            device: device.into(),
            optimizer: optimizer.clone(),
            policy: None,
            clip_norm: None,
            resident,
            training: Default::default(),
        },
    )
}

fn host(optimizer: &Value) -> Trainer {
    try_trainer(optimizer, "cpu", Resident::Off).unwrap()
}

/// Resident trainers on every verified device this build has.
fn residents(optimizer: &Value) -> Vec<(&'static str, Trainer)> {
    [("metal", Device::Metal), ("gpu", Device::Gpu)]
        .into_iter()
        .filter(|(_, d)| rlx_runtime::is_available(*d))
        .map(|(n, _)| {
            (
                n,
                try_trainer(optimizer, n, Resident::On).unwrap_or_else(|e| panic!("{n}: {e}")),
            )
        })
        .collect()
}

fn train(t: &mut Trainer, steps: std::ops::Range<usize>) -> Vec<f32> {
    steps
        .map(|s| {
            let (x, y) = (data(s, BATCH * ROWS), data(s + 50, BATCH * COLS));
            t.step(&[("x", &x), ("t", &y)]).unwrap()
        })
        .collect()
}

fn close(what: &str, a: &mut Trainer, b: &mut Trainer, tol: f32) {
    // A resident trainer lists them by name, a host one in `wrt`'s order.
    let (mut a, mut b) = (a.params(), b.params());
    a.sort_by(|x, y| x.0.cmp(&y.0));
    b.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(a.len(), b.len());
    for ((n, x), (m, y)) in a.iter().zip(&b) {
        assert_eq!(n, m);
        for (x, y) in x.iter().zip(y) {
            assert!(
                (x - y).abs() <= tol * y.abs().max(1.0),
                "{what}: {n} {x} vs {y}"
            );
        }
    }
}

fn configs() -> Vec<Value> {
    vec![
        json!({"kind": "chain", "lr": 0.02, "pieces": ["sign"]}),
        json!({"kind": "chain", "lr": 0.02, "pieces": [
            {"piece": "clip_norm", "max": 0.3}, "muon", {"piece": "trustCap", "rho": 0.02}]}),
        json!({"kind": "chain", "lr": 0.05, "pieces": [
            "adam", {"piece": "decay", "weight_decay": 0.01}]}),
        json!({"kind": "chain", "lr": 0.02, "pieces": [
            {"piece": "momentum", "mu": 0.9, "nesterov": true}, {"piece": "scale", "factor": 2.0},
            {"piece": "ema", "beta": 0.5}]}),
        json!({"kind": "groups", "default": {"kind": "adamw", "lr": 0.05}, "groups": [
            {"names": "w*", "optimizer": {"kind": "chain", "lr": 0.02, "pieces": ["muon"]}}]}),
        json!({"kind": "groups", "default": {"kind": "chain", "lr": 0.04, "pieces": ["adam"]},
               "groups": [{"names": ["b", "c"], "ndim": 2,
                           "optimizer": {"kind": "muon_adamw", "lr": 0.01}}]}),
    ]
}

#[test]
fn configs_build_what_they_spell() {
    let run = |opt: &mut dyn Optimizer| {
        let (mut w, mut b) = (data(1, 15), data(2, 3));
        for s in 0..4 {
            opt.step("w", &[5, 3], &mut w, &data(s, 15));
            opt.step("b", &[3], &mut b, &data(s + 9, 3));
            opt.end_iteration();
        }
        (w, b)
    };
    let mut got = optimizer(
        None,
        &json!({"kind": "chain", "lr": 0.02, "pieces": [
            {"piece": "clip_norm", "max": 0.3}, "muon", {"piece": "decay", "weight_decay": 0.1}]}),
    )
    .unwrap();
    let mut want = Chain::new(0.02)
        .then(Piece::ClipNorm(0.3))
        .then_all(Piece::MUON)
        .then(Piece::Decay(0.1));
    assert_eq!(run(&mut *got.optimizer), run(&mut want));

    let mut got = optimizer(
        None,
        &json!({"kind": "groups", "default": {"kind": "adamw", "lr": 0.05}, "groups": [
            {"ndim": 2, "optimizer": {"kind": "muon", "lr": 0.02}}]}),
    )
    .unwrap();
    assert_eq!(got.lr, 0.05);
    let mut want = Groups::new(AdamW::new(0.05)).group_scaled(
        |_, s| s.len() == 2,
        Muon::new(0.02),
        0.02 / 0.05,
    );
    assert_eq!(run(&mut *got.optimizer), run(&mut want));
    got.optimizer.set_lr(0.01);
    want.set_lr(0.01);
    assert_eq!(run(&mut *got.optimizer), run(&mut want), "after set_lr");
}

#[test]
fn the_device_matches_the_host() {
    for c in configs() {
        let mut h = host(&c);
        train(&mut h, 0..6);
        h.set_lr(0.01);
        train(&mut h, 6..10);
        for (name, mut d) in residents(&c) {
            train(&mut d, 0..6);
            // A new base rate reaches every group at its own ratio.
            d.set_lr(0.01);
            train(&mut d, 6..10);
            close(&format!("{c} on {name}"), &mut d, &mut h, 2e-4);
        }
    }
}

#[cfg(feature = "gguf-io")]
#[test]
fn checkpoints_resume_on_either_path() {
    let dir = std::env::temp_dir().join(format!("rlx-composed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (i, c) in configs().into_iter().enumerate() {
        let mut whole = host(&c);
        train(&mut whole, 0..10);

        let from_host = dir.join(format!("h{i}.gguf"));
        let mut h = host(&c);
        train(&mut h, 0..5);
        h.save(from_host.to_str().unwrap()).unwrap();
        // host → host is exact.
        let mut again = host(&c);
        again.load(from_host.to_str().unwrap()).unwrap();
        train(&mut again, 5..10);
        assert_eq!(again.params(), whole.params(), "{c}");

        // host → device, then device → host.
        for (name, mut d) in residents(&c) {
            d.load(from_host.to_str().unwrap()).unwrap();
            train(&mut d, 5..8);
            let from_device = dir.join(format!("{name}{i}.gguf"));
            d.save(from_device.to_str().unwrap()).unwrap();
            let mut back = host(&c);
            back.load(from_device.to_str().unwrap()).unwrap();
            train(&mut back, 8..10);
            close(&format!("{c} through {name}"), &mut back, &mut whole, 2e-4);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "gguf-io")]
#[test]
fn a_differently_built_optimizer_refuses_the_checkpoint() {
    let path = std::env::temp_dir().join(format!("rlx-structure-{}.gguf", std::process::id()));
    let path = path.to_str().unwrap();
    let chain = |pieces: Value| json!({"kind": "chain", "lr": 0.02, "pieces": pieces});
    let groups = |names: &str, pieces: Value| {
        json!({"kind": "groups", "default": {"kind": "adamw", "lr": 0.05},
               "groups": [{"names": names, "optimizer": chain(pieces)}]})
    };
    // (written by, refused by): the state's names line up in each.
    for (a, b) in [
        (chain(json!(["momentum"])), chain(json!(["ema"]))),
        (
            chain(json!(["momentum"])),
            chain(json!(["momentum", "sign"])),
        ),
        (
            groups("w", json!(["momentum"])),
            groups("w", json!(["ema"])),
        ),
        (
            groups("w", json!(["momentum"])),
            groups("b", json!(["momentum"])),
        ),
    ] {
        let mut t = host(&a);
        train(&mut t, 0..3);
        t.save(path).unwrap();
        let before = host(&b).params();
        let mut other = host(&b);
        let err = other.load(path).unwrap_err();
        assert!(err.message.contains("train quietly wrong"), "{err}");
        assert_eq!(other.params(), before, "a refused load changed the params");
        for (name, mut d) in residents(&b) {
            assert!(d.load(path).is_err(), "{b} on {name} took {a}");
        }
        host(&a).load(path).unwrap();
    }
    // Constants and rates may change.
    let mut t = host(&chain(json!([{"piece": "momentum", "mu": 0.9}])));
    train(&mut t, 0..3);
    t.save(path).unwrap();
    let mut other =
        json!({"kind": "chain", "lr": 0.5, "pieces": [{"piece": "momentum", "mu": 0.5}]});
    host(&other).load(path).unwrap();
    other["pieces"] = json!(["momentum", "decay"]);
    assert!(host(&other).load(path).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn what_cannot_be_fused_says_so() {
    let three = json!({"kind": "chain", "pieces": ["adam", "muon"]});
    let err = fused_rule(&optimizer(None, &three).unwrap()).unwrap_err();
    assert!(err.message.contains("two state buffers"), "{err}");
    let long = json!({"kind": "chain", "pieces": vec!["sign"; 9]});
    let err = fused_rule(&optimizer(None, &long).unwrap()).unwrap_err();
    assert!(err.message.contains("at most 8"), "{err}");
    let host_only = json!({"kind": "groups", "default": "adamw",
                           "groups": [{"names": "w", "optimizer": "lion"}]});
    for (name, d) in [("metal", Device::Metal), ("gpu", Device::Gpu)] {
        if rlx_runtime::is_available(d) {
            let err = try_trainer(&host_only, name, Resident::On).err().unwrap();
            assert!(err.message.contains("'lion' runs on the host"), "{err}");
        }
    }
    // All of them run on the host.
    for c in [three, long, host_only] {
        train(&mut host(&c), 0..2);
    }
}

#[test]
fn name_patterns_select() {
    // sgd at rate 1 moves a param by its gradient; the default holds still.
    for (pattern, name, hit) in [
        ("w", "w", true),
        ("w", "w2", false),
        ("w*", "w2", true),
        ("*.bias", "enc.bias", true),
        ("*.bias", "enc.bias2", false),
        ("enc.*.w", "enc.0.attn.w", true),
        ("enc.*.w", "enc.w", false),
        ("*", "anything", true),
        ("a*a", "a", false),
        ("*x*y*", "1x2y3", true),
        ("*x*y*", "1y2x3", false),
    ] {
        let mut opt = optimizer(
            None,
            &json!({"kind": "groups", "default": {"kind": "sgd", "lr": 1e-6},
                    "groups": [{"names": pattern, "optimizer": {"kind": "sgd", "lr": 1.0}}]}),
        )
        .unwrap();
        let mut p = [0.0f32];
        opt.optimizer.step(name, &[1], &mut p, &[1.0]);
        assert_eq!(p[0] < -0.5, hit, "{pattern} on {name}: {p:?}");
    }
}
