// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `vmap_params` stacks independent models into one graph: member `i` of
//! the batched graph must give the loss and the parameter gradients of the
//! original graph run alone with member `i`'s params and inputs.
//!
//! The model is a pre-norm transformer block (LayerNorm, q/k/v and output
//! projections with bias, attention with an additive bias mask shared over
//! heads, a GELU MLP, residuals) plus a concat/narrow, an expanded scale
//! and a softmax readout — the ops a small set transformer lowers to.

use rlx_autodiff::{GradWithLossOptions, Wrt, grad_with_loss_wrt, vmap_params};
use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};

const B: usize = 2;
const S: usize = 3;
const D: usize = 8;
const H: usize = 2;
const F: usize = 16;
const MEMBERS: usize = 3;

const PARAMS: [(&str, &[usize]); 13] = [
    ("ln.gamma", &[D]),
    ("ln.beta", &[D]),
    ("q.w", &[D, D]),
    ("q.b", &[D]),
    ("k.w", &[D, D]),
    ("k.b", &[D]),
    ("v.w", &[D, D]),
    ("v.b", &[D]),
    ("o.w", &[D, D]),
    ("fc1.w", &[D, F]),
    ("fc1.b", &[F]),
    ("fc2.w", &[F, D]),
    ("scale", &[D]),
];

const INPUTS: [(&str, &[usize]); 3] = [
    ("x", &[B, S, D]),
    ("bias", &[B, 1, S, S]),
    ("target", &[B, S, D]),
];

fn sh(d: &[usize]) -> Shape {
    Shape::new(d, DType::F32)
}

fn model() -> Graph {
    let mut g = Graph::new("block");
    let x = g.input("x", sh(&[B, S, D]));
    let bias = g.input("bias", sh(&[B, 1, S, S]));
    let target = g.input("target", sh(&[B, S, D]));
    let p: Vec<NodeId> = PARAMS.iter().map(|(n, d)| g.param(*n, sh(d))).collect();
    let [gamma, beta, qw, qb, kw, kb, vw, vb, ow, w1, b1, w2, scale] = p[..] else {
        unreachable!()
    };
    let bsd = sh(&[B, S, D]);
    let y = g.layer_norm(x, gamma, beta, -1, 1e-5, bsd.clone());
    let lin = |g: &mut Graph, x: NodeId, w: NodeId, b: Option<NodeId>, out: usize| {
        let m = g.matmul(x, w, sh(&[B, S, out]));
        match b {
            Some(b) => g.binary(BinaryOp::Add, m, b, sh(&[B, S, out])),
            None => m,
        }
    };
    let q = lin(&mut g, y, qw, Some(qb), D);
    let k = lin(&mut g, y, kw, Some(kb), D);
    let v = lin(&mut g, y, vw, Some(vb), D);
    let a = g.attention_bias(q, k, v, bias, H, D / H, bsd.clone());
    let o = lin(&mut g, a, ow, None, D);
    let h = g.binary(BinaryOp::Add, x, o, bsd.clone());
    let f = lin(&mut g, h, w1, Some(b1), F);
    let f = g.activation(Activation::Gelu, f, sh(&[B, S, F]));
    let f = lin(&mut g, f, w2, None, D);
    let h = g.binary(BinaryOp::Add, h, f, bsd.clone());
    let c = g.concat(vec![x, h], 2, sh(&[B, S, 2 * D]));
    let h = g.add_node(
        Op::Narrow {
            axis: 2,
            start: D,
            len: D,
        },
        vec![c],
        bsd.clone(),
    );
    let s = g.add_node(
        Op::Expand {
            target_shape: vec![B as i64, S as i64, D as i64],
        },
        vec![scale],
        bsd.clone(),
    );
    let h = g.binary(BinaryOp::Mul, h, s, bsd.clone());
    let pr = g.softmax(h, -1, bsd.clone());
    let t = g.binary(BinaryOp::Mul, pr, target, bsd);
    let loss = g.reduce(t, ReduceOp::Sum, vec![0, 1, 2], false, sh(&[1]));
    g.set_outputs(vec![loss]);
    g
}

/// The batched model with its loss summed over members.
fn stacked() -> Graph {
    let names: Vec<&str> = PARAMS.iter().map(|(n, _)| *n).collect();
    let inputs: Vec<&str> = INPUTS.iter().map(|(n, _)| *n).collect();
    let mut g = vmap_params(&model(), &inputs, &names, MEMBERS);
    let per_member = g.outputs[0];
    let per_member = g.reshape(per_member, vec![MEMBERS as i64], sh(&[MEMBERS]));
    let total = g.reduce(per_member, ReduceOp::Sum, vec![0], true, sh(&[1]));
    g.set_outputs(vec![total, per_member]);
    g
}

fn values(seed: usize, len: usize, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (((i * 7 + seed * 31 + 3) % 17) as f32 - 8.0) / 8.0)
        .collect()
}

fn numel(d: &[usize]) -> usize {
    d.iter().product()
}

/// Member `m`'s value of every param and input.
fn member(m: usize) -> Vec<(&'static str, Vec<f32>)> {
    let mut v = Vec::new();
    for (i, (n, d)) in PARAMS.iter().enumerate() {
        let mut x = values(m * 101 + i, numel(d), 0.5);
        if *n == "ln.gamma" || *n == "scale" {
            x.iter_mut().for_each(|g| *g += 1.0);
        }
        v.push((*n, x));
    }
    for (i, (n, d)) in INPUTS.iter().enumerate() {
        let mut x = values(m * 211 + 50 + i, numel(d), 1.0);
        if *n == "bias" {
            // Mask the last key of batch row 1, differently per member.
            for (j, b) in x.iter_mut().enumerate() {
                *b = if j >= S * S && j % S == (m % S) {
                    -1e4
                } else {
                    0.0
                };
            }
        }
        v.push((*n, x));
    }
    v
}

fn run(g: Graph, values: &[(&str, Vec<f32>)], feeds_d_output: bool) -> Vec<Vec<f32>> {
    let params: Vec<&str> = PARAMS.iter().map(|(n, _)| *n).collect();
    let mut c = rlx::Session::new(rlx::Device::Cpu).compile(g);
    let mut feeds: Vec<(&str, &[f32])> = Vec::new();
    for (n, v) in values {
        if params.contains(n) {
            c.set_param(n, v);
        } else {
            feeds.push((n, v));
        }
    }
    let one = [1.0f32];
    if feeds_d_output {
        feeds.push(("d_output", &one));
    }
    c.run(&feeds)
}

fn stack(members: &[Vec<(&'static str, Vec<f32>)>]) -> Vec<(&'static str, Vec<f32>)> {
    (0..members[0].len())
        .map(|i| {
            let n = members[0][i].0;
            (n, members.iter().flat_map(|m| m[i].1.clone()).collect())
        })
        .collect()
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        let tol = 1e-4 * (1.0 + x.abs().max(y.abs()));
        assert!((x - y).abs() <= tol, "{what}[{i}]: {x} vs {y}");
    }
}

#[test]
fn stacked_members_match_separate_forward_passes() {
    let members: Vec<_> = (0..MEMBERS).map(member).collect();
    let out = run(stacked(), &stack(&members), false);
    let mut total = 0.0;
    for (m, values) in members.iter().enumerate() {
        let alone = run(model(), values, false)[0][0];
        close(&[out[1][m]], &[alone], &format!("loss of member {m}"));
        total += alone;
    }
    close(&[out[0][0]], &[total], "summed loss");
}

#[test]
fn stacked_gradients_are_each_members_own() {
    let wrt: Vec<Wrt> = PARAMS
        .iter()
        .map(|(n, _)| Wrt::Leaf(n.to_string()))
        .collect();
    let opts = GradWithLossOptions::STRICT.with_aux(false);
    let members: Vec<_> = (0..MEMBERS).map(member).collect();
    let batched = run(
        grad_with_loss_wrt(&stacked(), &wrt, opts),
        &stack(&members),
        true,
    );
    for (m, values) in members.iter().enumerate() {
        let alone = run(grad_with_loss_wrt(&model(), &wrt, opts), values, true);
        for (i, (n, d)) in PARAMS.iter().enumerate() {
            let len = numel(d);
            let slice = &batched[1 + i][m * len..(m + 1) * len];
            close(slice, &alone[1 + i], &format!("d{n} of member {m}"));
        }
    }
}
