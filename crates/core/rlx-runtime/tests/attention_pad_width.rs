// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `PadAttentionWidth` (asymmetric → symmetric attention, for backends whose
//! kernel has one head width) gives the asymmetric op's result: causal and
//! with an additive bias, V narrower and wider than Q / K.

use rlx_fusion::Pass;
use rlx_fusion::pad_attention_width::PadAttentionWidth;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

fn fill(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0
                - 1.0
        })
        .collect()
}

fn graph(h: usize, kvh: usize, dk: usize, dv: usize, s: usize, kv: usize, bias: bool) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("asym");
    let q = g.input("q", Shape::new(&[1, s, h * dk], f));
    let k = g.input("k", Shape::new(&[1, kv, kvh * dk], f));
    let v = g.input("v", Shape::new(&[1, kv, kvh * dv], f));
    let mut ins = vec![q, k, v];
    if bias {
        ins.push(g.input("bias", Shape::new(&[1, h, s, kv], f)));
    }
    let a = g.add_node(
        Op::Attention {
            num_heads: h,
            head_dim: dk,
            v_head_dim: Some(dv),
            mask_kind: if bias {
                MaskKind::Bias
            } else {
                MaskKind::Causal
            },
            score_scale: None,
            attn_logit_softcap: None,
        },
        ins,
        Shape::new(&[1, s, h * dv], f),
    );
    g.set_outputs(vec![a]);
    g
}

fn check(h: usize, kvh: usize, dk: usize, dv: usize, bias: bool) {
    let (s, kv) = (3usize, 5usize);
    let feeds = [
        ("q", fill(s * h * dk, 1)),
        ("k", fill(kv * kvh * dk, 2)),
        ("v", fill(kv * kvh * dv, 3)),
        ("bias", fill(h * s * kv, 4)),
    ];
    let refs: Vec<(&str, &[f32])> = feeds
        .iter()
        .filter(|(n, _)| bias || *n != "bias")
        .map(|(n, v)| (*n, v.as_slice()))
        .collect();
    let want = Session::new(Device::Cpu)
        .compile(graph(h, kvh, dk, dv, s, kv, bias))
        .run(&refs)
        .remove(0);
    let rewritten = PadAttentionWidth.run(graph(h, kvh, dk, dv, s, kv, bias));
    assert!(
        !rewritten.nodes().iter().any(|n| matches!(
            n.op,
            Op::Attention {
                v_head_dim: Some(_),
                ..
            }
        )),
        "asymmetric attention left in the graph"
    );
    let got = Session::new(Device::Cpu)
        .compile(rewritten)
        .run(&refs)
        .remove(0);
    let d = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        d < 1e-5,
        "h={h} kvh={kvh} dk={dk} dv={dv} bias={bias}: max |Δ| {d:.3e}"
    );
}

#[test]
fn narrower_values_causal_and_biased() {
    check(3, 3, 6, 4, false);
    check(3, 3, 6, 4, true);
}

#[test]
fn wider_values_causal_and_biased() {
    check(2, 2, 4, 7, false);
    check(2, 2, 4, 7, true);
}

/// K / V with fewer (shared) heads than Q, padded before they are expanded.
#[test]
fn shared_kv_heads() {
    check(4, 2, 6, 4, false);
    check(4, 2, 4, 7, true);
}
