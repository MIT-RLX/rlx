// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Distillation lowers a quantized plan's KL from the original, on the
//! batches it trained on and on held-out ones, at the same codes.
#![cfg(feature = "distill")]

use std::collections::HashMap;

use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_quantc::distill::{DistillConfig, distill};
use rlx_quantc::{Code, Measurer, Plan, Target, item};
use rlx_runtime::{Device, Session};

fn rand(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

const S: usize = 32;
const D: usize = 256;
const F: usize = 512;
const V: usize = 256;

fn lm() -> (Graph, HashMap<String, Vec<f32>>) {
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("lm");
    let t = g.input("tokens", Shape::new(&[S], DType::I32));
    let emb = g.param("embed", f32s(&[V, D]));
    let x = g.gather_(emb, t, 0);
    let up = g.param("up", f32s(&[D, F]));
    let h = g.mm(x, up);
    let h = g.gelu(h);
    let down = g.param("down", f32s(&[F, D]));
    let h = g.mm(h, down);
    let x = g.add(x, h);
    let head = g.param("head", f32s(&[D, V]));
    let y = g.mm(x, head);
    g.set_outputs(vec![y]);
    let params = HashMap::from([
        ("embed".to_string(), rand(V * D, 1, 2.0)),
        ("up".to_string(), rand(D * F, 2, 0.3)),
        ("down".to_string(), rand(F * D, 3, 0.3)),
        ("head".to_string(), rand(D * V, 4, 0.4)),
    ]);
    (g, params)
}

fn batches(n: usize, seed: u64) -> Vec<rlx_quantc::measure::Batch> {
    (0..n as u64)
        .map(|b| {
            let t: Vec<f32> = rand(S, seed + b, 1.0)
                .iter()
                .map(|x| ((x + 0.5) * V as f32).floor().clamp(0.0, (V - 1) as f32))
                .collect();
            vec![("tokens".to_string(), t)]
        })
        .collect()
}

#[test]
fn distillation_lowers_the_plans_kl() {
    let (g, params) = lm();
    let items = item::discover(&g, 0);
    let menu = Code::parse_menu("Q2_K").unwrap();
    let session = Session::new(Device::Cpu);
    let (train, held) = (batches(8, 100), batches(4, 900));
    let mut m = Measurer::new(&session, g.clone(), params.clone(), train.clone(), 0).unwrap();
    let sens = m.measure(&items, &menu, |_| {}).unwrap();
    let plan = Plan::uniform(&items, &sens, &Target::disk(), "Q2_K".parse().unwrap()).unwrap();
    let mut held_m = Measurer::new(&session, g.clone(), params.clone(), held, 0).unwrap();
    let before = (
        m.kl_with(&plan.apply(&params).unwrap()).unwrap(),
        held_m.kl_with(&plan.apply(&params).unwrap()).unwrap(),
    );

    let cfg = DistillConfig {
        steps: 80,
        lr: 2e-3,
        ..Default::default()
    };
    let mut losses = Vec::new();
    let tuned = distill(&session, &g, 0, &params, &plan, &train, &cfg, |_, l| {
        losses.push(l)
    })
    .unwrap();
    let after = (m.kl_with(&tuned).unwrap(), held_m.kl_with(&tuned).unwrap());
    eprintln!(
        "KL train {:.4} → {:.4}, held out {:.4} → {:.4}",
        before.0, after.0, before.1, after.1
    );
    assert!(losses.iter().all(|l| l.is_finite()));
    // Still the plan's codes: every item re-encodes to itself.
    for c in &plan.choices {
        let w = c.item.gather(&tuned[&c.item.param]);
        assert_eq!(c.code.round_trip(&w).unwrap(), w, "{}", c.item.name);
    }
    assert!(
        after.0 < 0.8 * before.0,
        "train KL {} → {}",
        before.0,
        after.0
    );
    assert!(after.1 < before.1, "held-out KL {} → {}", before.1, after.1);
}
