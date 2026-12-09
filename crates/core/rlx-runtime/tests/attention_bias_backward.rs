// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Attention with an additive `MaskKind::Bias` mask: CPU gradients against
//! central differences of the forward pass.
//!
//! The CPU backward thunks once took "mask offset 0" to mean "no mask", but
//! offset 0 is a valid arena slot — often the first graph input — so the bias
//! was silently dropped from the gradient while the forward kept it. This
//! declares the bias as the first input to put it there.

use rlx_autodiff::grad_with_loss;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

const B: usize = 1;
const H: usize = 2;
const S: usize = 12;
const D: usize = 8;

fn graph(grad: bool) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attn_bias");
    let bias = g.input("bias", Shape::new(&[B, H, S, S], f));
    let q = g.input("q", Shape::new(&[B, S, H * D], f));
    let k = g.input("k", Shape::new(&[B, S, H * D], f));
    let v = g.input("v", Shape::new(&[B, S, H * D], f));
    let y = g.add_node(
        rlx_ir::Op::Attention {
            num_heads: H,
            head_dim: D,
            v_head_dim: None,
            mask_kind: MaskKind::Bias,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![q, k, v, bias],
        Shape::new(&[B, S, H * D], f),
    );
    g.set_outputs(vec![y]);
    if grad {
        grad_with_loss(&g, &[q, k, v])
    } else {
        g
    }
}

#[test]
fn bias_mask_gradients_match_finite_differences() {
    let n = B * S * H * D;
    let mut x: Vec<Vec<f32>> = vec![
        (0..n).map(|i| ((i as f32) * 0.31).sin()).collect(),
        (0..n).map(|i| ((i as f32) * 0.17).cos()).collect(),
        (0..n).map(|i| ((i as f32) * 0.11).sin()).collect(),
    ];
    let dy: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos()).collect();
    // A causal band of width 4 (−1e4 elsewhere) plus a ±1 shift: dropping it
    // changes every gradient by far more than the tolerance.
    let bias: Vec<f32> = (0..B * H * S * S)
        .map(|i| {
            let (qi, ki) = ((i / S) % S, i % S);
            if ki > qi || qi - ki > 4 {
                -1e4
            } else {
                ((i as f32) * 0.37).sin()
            }
        })
        .collect();
    let mut fwd = Session::new(Device::Cpu).compile(graph(false));
    let mut loss = |x: &[Vec<f32>]| -> f64 {
        let y = fwd.run(&[("bias", &bias), ("q", &x[0]), ("k", &x[1]), ("v", &x[2])]);
        y[0].iter()
            .zip(&dy)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum()
    };
    let grads = Session::new(Device::Cpu).compile(graph(true)).run(&[
        ("bias", &bias),
        ("q", &x[0]),
        ("k", &x[1]),
        ("v", &x[2]),
        ("d_output", &dy),
    ]);
    // grad_with_loss outputs [y, dq, dk, dv].
    let mut worst = 0.0f64;
    for w in 0..3 {
        for i in (0..n).step_by(7) {
            let h = 1e-2f32;
            let orig = x[w][i];
            x[w][i] = orig + h;
            let lp = loss(&x);
            x[w][i] = orig - h;
            let lm = loss(&x);
            x[w][i] = orig;
            let fd = (lp - lm) / (2.0 * f64::from(h));
            let got = f64::from(grads[w + 1][i]);
            worst = worst.max((got - fd).abs() / (fd.abs() + 1e-2));
        }
    }
    assert!(
        worst < 2e-2,
        "bias-mask gradient off finite differences by {worst:.3e}"
    );
}
