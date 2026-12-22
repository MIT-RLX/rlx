// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `MoeFfnStage` — the FFN half of a Gemma 4 MoE decoder layer — against a
//! host transcription of transformers' `Gemma4TextDecoderLayer` (the
//! `enable_moe_block` branch), `Gemma4TextRouter` and `Gemma4TextExperts`,
//! in f64 (CPU).
//!
//! Weights are published the way the loaders publish Gemma 4's plain-`w`
//! norms — as `w − 1`, so the stage's `1 + w` rebuilds `w` — and in HF's
//! expert layout (`gate_up_proj` `[E, 2I, H]`, gate rows first). Every token
//! is checked to have a clear gap between its `k`-th and `k+1`-th router
//! probability, so the comparison is not at the mercy of a near-tie.

use rlx_flow::blocks::MoeFfnStage;
use rlx_flow::{FlowStage, MapWeights, ModelFlow};
use rlx_ir::{DType, Shape};
use rlx_runtime::{Device, Session};

const S: usize = 6;
const H: usize = 8;
const E: usize = 6;
const K: usize = 2;
// `2·I != H`, so an expert bank in the wrong orientation cannot pass for the
// right one (`[E, 2I, H]` and `[E, H, 2I]` would otherwise be the same shape).
const I: usize = 3;
const F: usize = 5;
const EPS: f64 = 1e-6;
const LP: &str = "model.layers.0";

/// Deterministic values in `[-scale, scale)`.
fn vals(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * scale
        })
        .collect()
}

struct Weights {
    norms: Vec<(String, Vec<f64>)>,
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
    proj: Vec<f64>,
    scale: Vec<f64>,
    per_expert: Vec<f64>,
    gate_up: Vec<f64>,
    exp_down: Vec<f64>,
}

fn weights() -> Weights {
    let names = [
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm_1",
        "pre_feedforward_layernorm_2",
        "post_feedforward_layernorm_2",
        "post_feedforward_layernorm",
    ];
    Weights {
        // Gains around 1, as trained norms are.
        norms: names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let g = vals(H, 10 + i as u64, 0.3)
                    .iter()
                    .map(|v| 1.0 + v)
                    .collect();
                (n.to_string(), g)
            })
            .collect(),
        gate: vals(F * H, 20, 0.5),
        up: vals(F * H, 21, 0.5),
        down: vals(H * F, 22, 0.5),
        proj: vals(E * H, 23, 1.5),
        scale: vals(H, 24, 0.3).iter().map(|v| 1.0 + v).collect(),
        per_expert: vals(E, 25, 0.4).iter().map(|v| 1.0 + v).collect(),
        gate_up: vals(E * 2 * I * H, 26, 0.5),
        exp_down: vals(E * H * I, 27, 0.5),
    }
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn map_weights(w: &Weights) -> MapWeights {
    let mut m = MapWeights::default();
    for (n, g) in &w.norms {
        let published: Vec<f64> = g.iter().map(|v| v - 1.0).collect();
        m.insert(format!("{LP}.{n}.weight"), f32s(&published), vec![H]);
    }
    m.insert(
        format!("{LP}.mlp.gate_proj.weight"),
        f32s(&w.gate),
        vec![F, H],
    );
    m.insert(format!("{LP}.mlp.up_proj.weight"), f32s(&w.up), vec![F, H]);
    m.insert(
        format!("{LP}.mlp.down_proj.weight"),
        f32s(&w.down),
        vec![H, F],
    );
    m.insert(
        format!("{LP}.router.proj.weight"),
        f32s(&w.proj),
        vec![E, H],
    );
    m.insert(format!("{LP}.router.scale"), f32s(&w.scale), vec![H]);
    m.insert(
        format!("{LP}.router.per_expert_scale"),
        f32s(&w.per_expert),
        vec![E],
    );
    m.insert(
        format!("{LP}.experts.gate_up_proj"),
        f32s(&w.gate_up),
        vec![E, 2 * I, H],
    );
    m.insert(
        format!("{LP}.experts.down_proj"),
        f32s(&w.exp_down),
        vec![E, H, I],
    );
    m
}

fn rms(x: &[f64], gain: Option<&[f64]>) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + EPS;
    let r = ms.powf(-0.5);
    x.iter()
        .enumerate()
        .map(|(i, v)| v * r * gain.map_or(1.0, |g| g[i]))
        .collect()
}

/// `y = W x` for row-major `W` `[out, in]`.
fn linear(w: &[f64], x: &[f64], out: usize) -> Vec<f64> {
    let n = x.len();
    (0..out)
        .map(|o| (0..n).map(|j| w[o * n + j] * x[j]).sum())
        .collect()
}

fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
}

/// One token through the Gemma 4 MoE FFN; also the router's k-th / (k+1)-th
/// probability gap.
fn reference_token(w: &Weights, h: &[f64]) -> (Vec<f64>, f64) {
    let norm = |n: &str| w.norms.iter().find(|(m, _)| m == n).unwrap().1.as_slice();

    // Dense branch.
    let x = rms(h, Some(norm("pre_feedforward_layernorm")));
    let g = linear(&w.gate, &x, F);
    let u = linear(&w.up, &x, F);
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| gelu_tanh(*g) * u).collect();
    let dense = rms(
        &linear(&w.down, &a, H),
        Some(norm("post_feedforward_layernorm_1")),
    );

    // Router, on the residual.
    let r: Vec<f64> = rms(h, None)
        .iter()
        .zip(&w.scale)
        .map(|(v, s)| v * s * (H as f64).powf(-0.5))
        .collect();
    let logits = linear(&w.proj, &r, E);
    let m = logits.iter().cloned().fold(f64::MIN, f64::max);
    let z: f64 = logits.iter().map(|l| (l - m).exp()).sum();
    let probs: Vec<f64> = logits.iter().map(|l| (l - m).exp() / z).collect();
    let mut order: Vec<usize> = (0..E).collect();
    order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    let gap = probs[order[K - 1]] - probs[order[K]];
    let top = &order[..K];
    let total: f64 = top.iter().map(|&e| probs[e]).sum();

    // Experts.
    let x2 = rms(h, Some(norm("pre_feedforward_layernorm_2")));
    let mut routed = vec![0.0; H];
    for &e in top {
        let wt = probs[e] / total * w.per_expert[e];
        let gu = linear(&w.gate_up[e * 2 * I * H..(e + 1) * 2 * I * H], &x2, 2 * I);
        let act: Vec<f64> = (0..I).map(|i| gelu_tanh(gu[i]) * gu[I + i]).collect();
        let out = linear(&w.exp_down[e * H * I..(e + 1) * H * I], &act, H);
        for (r, o) in routed.iter_mut().zip(out) {
            *r += wt * o;
        }
    }
    let routed = rms(&routed, Some(norm("post_feedforward_layernorm_2")));

    let y: Vec<f64> = dense.iter().zip(&routed).map(|(a, b)| a + b).collect();
    (rms(&y, Some(norm("post_feedforward_layernorm"))), gap)
}

/// Build, bind the flow's params, and run on CPU.
fn run_flow(flow: ModelFlow, weights: &mut MapWeights, x: &[f32]) -> Vec<f32> {
    let built = flow.build(weights).expect("flow build");
    let (g, params) = built.into_graph_parts().expect("graph parts");
    let mut c = Session::new(Device::Cpu).compile(g);
    for (k, v) in &params {
        c.set_param(k.as_str(), v.as_slice());
    }
    c.run(&[("x", x)]).swap_remove(0)
}

#[test]
fn gemma4_moe_ffn_matches_the_transformers_layer() {
    let w = weights();
    let x = vals(S * H, 99, 2.0);

    let flow = ModelFlow::new("gemma4_moe_ffn")
        .input("x", Shape::new(&[1, S, H], DType::F32))
        .stage(FlowStage::ZeroBeta {
            name: "zero_beta".into(),
            len: H,
        })
        .stage(FlowStage::GemmaMoeFfn(
            MoeFfnStage::hf(LP, E, K, H, I).with_eps(EPS as f32),
        ));
    let got = run_flow(flow, &mut map_weights(&w), &f32s(&x));
    assert_eq!(got.len(), S * H);

    let mut worst = 0f64;
    for t in 0..S {
        let (want, gap) = reference_token(&w, &x[t * H..(t + 1) * H]);
        assert!(
            gap > 1e-3,
            "token {t}: router gap {gap:.2e} too close to call"
        );
        for (j, want) in want.iter().enumerate() {
            let d = (got[t * H + j] as f64 - want).abs() / want.abs().max(1.0);
            worst = worst.max(d);
        }
    }
    assert!(worst < 1e-4, "worst relative error {worst:.3e}");
}

/// Swapping the gate and up halves of the expert bank must change the result:
/// the test above would otherwise not see which half is which.
#[test]
fn the_gate_half_is_the_first_half() {
    let w = weights();
    let x = vals(S * H, 99, 2.0);
    let mut swapped = map_weights(&w);
    let mut gu = vec![0f32; E * 2 * I * H];
    for e in 0..E {
        let src = &w.gate_up[e * 2 * I * H..(e + 1) * 2 * I * H];
        let dst = &mut gu[e * 2 * I * H..(e + 1) * 2 * I * H];
        for (d, s) in dst[..I * H].iter_mut().zip(&src[I * H..]) {
            *d = *s as f32;
        }
        for (d, s) in dst[I * H..].iter_mut().zip(&src[..I * H]) {
            *d = *s as f32;
        }
    }
    swapped.insert(format!("{LP}.experts.gate_up_proj"), gu, vec![E, 2 * I, H]);

    let run = |mut weights: MapWeights| {
        let flow = ModelFlow::new("gemma4_moe_ffn")
            .input("x", Shape::new(&[1, S, H], DType::F32))
            .stage(FlowStage::ZeroBeta {
                name: "zero_beta".into(),
                len: H,
            })
            .stage(FlowStage::GemmaMoeFfn(MoeFfnStage::hf(LP, E, K, H, I)));
        run_flow(flow, &mut weights, &f32s(&x))
    };
    let a = run(map_weights(&w));
    let b = run(swapped);
    let diff: f32 = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum();
    assert!(diff > 1e-2, "gate/up order made no difference ({diff})");
}
