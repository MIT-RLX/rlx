// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `FusedRule::Chain` on every available device against rlx-optim's host
//! `Chain` driven by CPU gradients. Needs `training`.

#![cfg(all(feature = "training", feature = "cpu"))]

mod common;

use std::collections::HashMap;

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Shape};
use rlx_optim::{Chain, Groups, Optimizer, Piece};
use rlx_runtime::train::{
    AdamSpec, ChainSpec, FuseError, FusedRule, ResidentTrainer, TrainableParam,
};
use rlx_runtime::{CompileOptions, Device, Session};

const ROWS: usize = 5;
const COLS: usize = 3;
const BATCH: usize = 4;
const STEPS: usize = 8;

/// `mean((x·w + b − t)²)` with a tall `w` (its Newton–Schulz is transposed).
fn regression() -> (Graph, Vec<TrainableParam>) {
    let mut g = Graph::new("mse");
    let x = g.input("x", Shape::new(&[BATCH, ROWS], DType::F32));
    let t = g.input("t", Shape::new(&[BATCH, COLS], DType::F32));
    let w = g.param("w", Shape::new(&[ROWS, COLS], DType::F32));
    let b = g.param("b", Shape::new(&[1, COLS], DType::F32));
    let pred = g.mm(x, w);
    let biased = g.add(pred, b);
    let diff = g.sub(biased, t);
    let sq = g.mul(diff, diff);
    let loss = g.mean(sq, vec![0, 1], false);
    g.set_outputs(vec![loss]);
    let wrt = [("w", w), ("b", b)]
        .map(|(n, node)| TrainableParam {
            name: n.into(),
            node,
        })
        .to_vec();
    (g, wrt)
}

fn data(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + seed * 13 + 3) as f32 * 0.37).sin())
        .collect()
}

fn initial() -> HashMap<String, Vec<f32>> {
    HashMap::from([
        ("w".to_string(), data(5, ROWS * COLS)),
        ("b".to_string(), data(9, COLS)),
    ])
}

fn batch(step: usize) -> (Vec<f32>, Vec<f32>) {
    (data(step, BATCH * ROWS), data(step + 50, BATCH * COLS))
}

/// Host reference: CPU gradients through `opt`.
fn host(opt: &mut dyn Optimizer) -> HashMap<String, Vec<f32>> {
    let (forward, wrt) = regression();
    let ids: Vec<_> = wrt.iter().map(|p| p.node).collect();
    let mut grad =
        Session::new(Device::Cpu).compile(rlx_opt::autodiff::grad_with_loss(&forward, &ids));
    let mut params = initial();
    for s in 0..STEPS {
        for (n, v) in &params {
            grad.set_param(n, v);
        }
        let (x, t) = batch(s);
        let outs = grad.run(&[("x", &x), ("t", &t), ("d_output", &[1.0])]);
        for (i, (n, shape)) in [("w", [ROWS, COLS]), ("b", [1, COLS])].iter().enumerate() {
            opt.step(n, shape, params.get_mut(*n).unwrap(), &outs[1 + i]);
        }
        opt.end_iteration();
    }
    params
}

fn trainer(rules: &[FusedRule], device: Device) -> ResidentTrainer {
    let (forward, wrt) = regression();
    let o = CompileOptions::new();
    match rules {
        [one] => ResidentTrainer::with_rule(&forward, &wrt, &initial(), one, device, &o),
        many => ResidentTrainer::with_rules(&forward, &wrt, &initial(), many, device, &o),
    }
    .expect("fuses")
}

fn train(t: &mut ResidentTrainer, steps: std::ops::Range<usize>) {
    for s in steps {
        let (x, y) = batch(s);
        let loss = t.step(&[("x", &x), ("t", &y)])[0][0];
        assert!(loss.is_finite(), "loss {loss} at step {s}");
    }
}

fn close(what: &str, got: &HashMap<String, Vec<f32>>, want: &HashMap<String, Vec<f32>>, tol: f32) {
    for (n, w) in want {
        for (i, (a, b)) in got[n].iter().zip(w).enumerate() {
            assert!(
                (a - b).abs() <= tol * b.abs().max(1.0),
                "{what}: {n}[{i}] {a} vs {b}"
            );
        }
    }
}

/// The devices this build can run, CPU first.
fn devices() -> Vec<Device> {
    let all: Vec<Device> = [
        Device::Cpu,
        Device::Metal,
        Device::Mlx,
        Device::Gpu,
        Device::Vulkan,
        Device::Cuda,
        Device::Rocm,
    ]
    .into_iter()
    .filter(|d| rlx_runtime::is_available(*d))
    .collect();
    eprintln!("devices: {all:?}");
    all
}

fn chains() -> Vec<(&'static str, Vec<Piece>)> {
    let momentum = |nesterov| Piece::Momentum { mu: 0.9, nesterov };
    vec![
        ("sgd", vec![]),
        ("momentum", vec![momentum(false)]),
        ("nesterov", vec![momentum(true)]),
        ("clip, inactive", vec![Piece::ClipNorm(1e3)]),
        ("clip, active", vec![Piece::ClipNorm(0.1)]),
        ("ema + sign", vec![Piece::Ema(0.9), Piece::Sign]),
        ("adam + decay", vec![Piece::ADAM, Piece::Decay(0.01)]),
        ("muon", Piece::MUON.to_vec()),
        ("scale", vec![Piece::Scale(0.5)]),
        (
            "trust cap, active",
            vec![momentum(false), Piece::TrustCap(0.005)],
        ),
        ("trust cap, inactive", vec![Piece::TrustCap(10.0)]),
        // Two one-buffer pieces: the second takes the second buffer.
        ("momentum + ema", vec![momentum(false), Piece::Ema(0.5)]),
        (
            "muon with everything",
            vec![
                Piece::ClipNorm(0.5),
                Piece::Momentum {
                    mu: 0.95,
                    nesterov: true,
                },
                Piece::Orthogonalize { steps: 5 },
                Piece::Decay(0.01),
                Piece::Scale(0.7),
                Piece::TrustCap(0.02),
            ],
        ),
    ]
}

#[test]
fn chains_match_the_host_on_every_device() {
    let _gpu = common::serialize_gpu();
    for (name, pieces) in chains() {
        let mut opt = Chain::new(0.02).then_all(pieces);
        let rule = FusedRule::Chain(ChainSpec::from(&opt));
        let want = host(&mut opt);
        assert_ne!(want, initial(), "{name} did not move");
        for d in devices() {
            let mut t = trainer(&[rule], d);
            train(&mut t, 0..STEPS);
            let what = format!("{name} on {d:?} (resident: {})", t.is_resident());
            close(&what, &t.params(), &want, 2e-4);
        }
    }
}

/// The cases above exercise their pieces: an active clip or cap changes the
/// result, an inactive one does not, and no two other chains agree.
#[test]
fn chain_cases_are_distinct() {
    let _gpu = common::serialize_gpu();
    let results: Vec<_> = chains()
        .into_iter()
        .map(|(n, p)| (n, host(&mut Chain::new(0.02).then_all(p))))
        .collect();
    for (i, (a, x)) in results.iter().enumerate() {
        for (b, y) in &results[..i] {
            let plain = |n: &str| n == "sgd" || n.ends_with("inactive");
            assert_eq!(x == y, plain(a) && plain(b), "{a} vs {b}");
        }
    }
}

#[test]
fn metal_and_mlx_keep_the_chain_on_the_device() {
    let _gpu = common::serialize_gpu();
    for d in devices() {
        if matches!(d, Device::Metal | Device::Mlx) {
            let rule = FusedRule::Chain(ChainSpec::new(0.02).then_all(Piece::MUON));
            assert!(
                trainer(&[rule], d).is_resident(),
                "{d:?} fell back to the host"
            );
        }
    }
}

#[test]
fn groups_on_the_device_match_host_groups() {
    let _gpu = common::serialize_gpu();
    let muon = Chain::new(0.02).then_all(Piece::MUON);
    let adam = Chain::new(0.05).then(Piece::ADAM).then(Piece::Decay(0.01));
    let rules = [&muon, &adam].map(|c| FusedRule::Chain(ChainSpec::from(c)));
    let want = host(&mut Groups::new(adam).group(|n, _| n == "w", muon));
    for d in devices() {
        let mut t = trainer(&rules, d);
        train(&mut t, 0..STEPS);
        close(&format!("groups on {d:?}"), &t.params(), &want, 2e-4);
    }
    // A chain next to a built-in rule.
    let mixed = [
        rules[0],
        FusedRule::Adam(AdamSpec {
            weight_decay: 0.01,
            ..AdamSpec::new(0.05)
        }),
    ];
    for d in devices() {
        let mut t = trainer(&mixed, d);
        train(&mut t, 0..STEPS);
        close(&format!("mixed rules on {d:?}"), &t.params(), &want, 2e-4);
    }
}

#[test]
fn rate_freezing_and_resume() {
    let _gpu = common::serialize_gpu();
    let rule = FusedRule::Chain(
        ChainSpec::new(0.02)
            .then(Piece::ClipNorm(0.5))
            .then(Piece::ADAM),
    );
    for d in devices() {
        // Freezing holds the param and its state.
        let mut t = trainer(&[rule], d);
        assert!(t.set_frozen("b", true));
        train(&mut t, 0..3);
        assert_eq!(t.params()["b"], initial()["b"], "{d:?}");
        let (_, m, v) = t.moments().into_iter().find(|(n, ..)| n == "b").unwrap();
        assert!(m.iter().chain(&v).all(|x| *x == 0.0), "{d:?}");

        // A zero rate moves nothing.
        let mut t = trainer(&[rule], d);
        t.set_lr(0.0);
        train(&mut t, 0..2);
        assert_eq!(t.params(), initial(), "{d:?}");

        // Restored state takes the steps the uninterrupted run takes.
        let mut whole = trainer(&[rule], d);
        train(&mut whole, 0..STEPS);
        let mut first = trainer(&[rule], d);
        train(&mut first, 0..4);
        let (params, moments) = (first.params(), first.moments());
        let mut second = trainer(&[rule], d);
        second.set_params(&params);
        assert!(second.restore_moments(&moments, first.steps()));
        train(&mut second, 4..STEPS);
        close(
            &format!("resume on {d:?}"),
            &second.params(),
            &whole.params(),
            1e-6,
        );
    }
}

#[test]
fn a_zero_gradient_is_finite_everywhere() {
    let _gpu = common::serialize_gpu();
    // x = 0 and t = b: every gradient is exactly zero.
    let pieces = [
        Piece::ClipNorm(0.5),
        Piece::Orthogonalize { steps: 5 },
        Piece::Sign,
        Piece::TrustCap(0.1),
    ];
    let rule = FusedRule::Chain(ChainSpec::new(0.1).then_all(pieces));
    for d in devices() {
        let mut t = trainer(&[rule], d);
        let x = vec![0.0; BATCH * ROWS];
        let y: Vec<f32> = initial()["b"].repeat(BATCH);
        t.step(&[("x", &x), ("t", &y)]);
        assert_eq!(t.params(), initial(), "{d:?}");
    }
}

#[test]
fn a_chain_with_too_much_state_is_refused() {
    let _gpu = common::serialize_gpu();
    let spec = ChainSpec::new(0.1).then(Piece::Ema(0.9)).then(Piece::ADAM);
    assert_eq!(spec.buffers(), 3);
    let (forward, wrt) = regression();
    let err = ResidentTrainer::with_rule(
        &forward,
        &wrt,
        &initial(),
        &FusedRule::Chain(spec),
        Device::Cpu,
        &CompileOptions::new(),
    )
    .err();
    assert!(matches!(err, Some(FuseError::ChainState { buffers: 3 })));
}
