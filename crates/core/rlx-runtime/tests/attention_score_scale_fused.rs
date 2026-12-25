// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Two CPU rewrites of projection → 3 × narrow → attention → projection keep its
//! result: the fused block of small batches, whose kernel only knows the score
//! scale `head_dim^-0.5`, and attention that reads the projection in place of the
//! narrows, whose buffer the plan may give to the attention's own output.

#![cfg(feature = "cpu")]

use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use rlx_runtime::{Device, Session};

const HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const WIDTH: usize = HEADS * HEAD_DIM;

fn data(n: usize, seed: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + seed) * 0.618_034).fract() * 2.0 - 1.0)
        .collect()
}

/// The scale as the op's own field, or multiplied into the queries, which no
/// fusion matches.
fn run(seq: usize, scale: f32, in_op: bool) -> Vec<f32> {
    let f = DType::F32;
    let mut g = Graph::new("scaled_attention");
    let x = g.input("x", Shape::new(&[1, seq, WIDTH], f));
    let w = g.param("qkv", Shape::new(&[WIDTH, 3 * WIDTH], f));
    let o = g.param("out", Shape::new(&[WIDTH, WIDTH], f));
    let qkv = g.mm(x, w);
    let mut q = g.narrow_(qkv, 2, 0, WIDTH);
    let k = g.narrow_(qkv, 2, WIDTH, WIDTH);
    let v = g.narrow_(qkv, 2, 2 * WIDTH, WIDTH);
    if !in_op {
        let by = g.constant(f64::from(scale * (HEAD_DIM as f32).sqrt()), f);
        q = g.mul(q, by);
    }
    let a = g.add_node(
        Op::Attention {
            num_heads: HEADS,
            head_dim: HEAD_DIM,
            v_head_dim: None,
            mask_kind: MaskKind::Causal,
            score_scale: in_op.then_some(scale),
            attn_logit_softcap: None,
        },
        vec![q, k, v],
        Shape::new(&[1, seq, WIDTH], f),
    );
    let y = g.mm(a, o);
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Cpu).compile(g);
    c.set_param("qkv", &data(3 * WIDTH * WIDTH, 0.3));
    c.set_param("out", &data(WIDTH * WIDTH, 0.7));
    c.finalize_params();
    c.run(&[("x", &data(seq * WIDTH, 0.1))]).remove(0)
}

#[test]
fn rewritten_attention_matches_the_plain_one() {
    // The fused block takes up to 64 rows.
    for seq in [1, 7, 64, 65, 200] {
        for scale in [(HEAD_DIM as f32).powf(-0.5), 1.0, 0.1] {
            let (got, want) = (run(seq, scale, true), run(seq, scale, false));
            let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let off = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                off <= 2e-6 * top,
                "{seq} rows, scale {scale}: off by {off} of {top}"
            );
        }
    }
}
