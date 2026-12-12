// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `clone_for_cache` must carry device-resident params.
//!
//! `share_params_from` aliases the donor's `gpu_params` and drops the
//! receiver's host param maps. A clone rebuilt only from the host maps
//! would then have no weights at all.

#![cfg(rlx_mlx_host)]

use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, Shape};
use rlx_mlx::{MlxExecutable, MlxMode};

fn s4() -> Shape {
    Shape::new(&[4], DType::F32)
}

/// `x + w`, with `w` a param.
fn graph() -> Graph {
    let mut g = Graph::new("clone_after_share");
    let x = g.input("x", s4());
    let w = g.param("w", s4());
    let out = g.binary(BinaryOp::Add, x, w, s4());
    g.set_outputs(vec![out]);
    g
}

#[test]
fn clone_of_share_receiver_keeps_weights() {
    let w = [10.0f32, 20.0, 30.0, 40.0];
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let want: Vec<f32> = x.iter().zip(&w).map(|(a, b)| a + b).collect();

    let mut donor = MlxExecutable::compile_with_mode(graph(), MlxMode::Compiled);
    donor.set_param("w", &w);
    // Materialize the donor's device-resident params.
    assert_eq!(donor.run(&[("x", &x)])[0], want);

    let mut receiver = MlxExecutable::compile_with_mode(graph(), MlxMode::Compiled);
    receiver.set_param("w", &w);
    assert!(receiver.share_params_from(&donor), "share should succeed");
    assert_eq!(receiver.run(&[("x", &x)])[0], want);

    let mut clone = receiver.clone_for_cache();
    let got = clone
        .run_read_outputs(&[("x", &x)], None)
        .expect("clone of a share receiver must still have its weights");
    assert_eq!(got[0], want);
}
