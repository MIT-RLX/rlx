// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `ResizeNearest2x`'s VJP (a 2×2 sum-pool of the cotangent) against central
//! finite differences of the forward graph on the CPU backend.

use rlx_autodiff::{GradWithLossOptions, Wrt, grad_with_loss_wrt};
use rlx_ir::{DType, Graph, Op, Shape};

const N: usize = 2;
const C: usize = 3;
const H: usize = 4;
const W: usize = 5;

fn graph() -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("resize");
    let x = g.input("x", Shape::new(&[N, C, H, W], f));
    let y = g.add_node(
        Op::ResizeNearest2x,
        vec![x],
        Shape::new(&[N, C, 2 * H, 2 * W], f),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn resize_nearest2x_vjp_matches_finite_differences() {
    let n_in = N * C * H * W;
    let x0: Vec<f32> = (0..n_in)
        .map(|i| ((i * 37 % 23) as f32 - 11.0) / 7.0)
        .collect();
    let cot: Vec<f32> = (0..4 * n_in)
        .map(|i| 0.5 + 0.25 * ((i % 7) as f32))
        .collect();
    let bwd = grad_with_loss_wrt(
        &graph(),
        &[Wrt::Leaf("x".into())],
        GradWithLossOptions::STRICT.with_aux(false),
    );
    let grad = rlx::Session::new(rlx::Device::Cpu)
        .compile(bwd)
        .run(&[("x", &x0[..]), ("d_output", &cot[..])])[1]
        .clone();
    assert_eq!(grad.len(), n_in);
    let mut fwd = rlx::Session::new(rlx::Device::Cpu).compile(graph());
    let mut probe = |x: &[f32]| -> f64 {
        fwd.run(&[("x", x)])[0]
            .iter()
            .zip(&cot)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum()
    };
    let eps = 1e-2f32; // linear, so the difference is exact
    let mut worst = 0f64;
    for i in 0..n_in {
        let (mut xp, mut xm) = (x0.clone(), x0.clone());
        xp[i] += eps;
        xm[i] -= eps;
        let fd = (probe(&xp) - probe(&xm)) / (2.0 * eps as f64);
        assert!(fd.abs() > 1e-3, "every input reaches the output");
        worst = worst.max((fd - grad[i] as f64).abs());
    }
    assert!(
        worst < 1e-3,
        "worst |autodiff - finite difference| = {worst}"
    );
}
