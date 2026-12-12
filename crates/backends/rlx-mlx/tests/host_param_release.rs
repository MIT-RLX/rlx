// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Params resident only on device (host bytes dropped).
//!
//! `share_params_from` always drops the receiver's host bytes; the
//! `release-host-params` feature drops them on every executable once the
//! compiled path has uploaded them. Each path that builds leaves from the
//! host maps (Lazy via `set_active_extent`, compiled fallback) must read them
//! back, and rebinding / copying must still see the right values.

#![cfg(rlx_mlx_host)]

use rlx_ir::op::{BinaryOp, Op};
use rlx_ir::{DType, Graph, Shape};
use rlx_mlx::{MlxExecutable, MlxMode};

const X: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
const W: [f32; 4] = [10.0, 20.0, 30.0, 40.0];

/// `x + w`, with `w` a param of dtype `w_dt` (cast to f32 when half).
fn graph(w_dt: DType) -> Graph {
    let s4 = Shape::new(&[4], DType::F32);
    let mut g = Graph::new("host_param_release");
    let x = g.input("x", s4.clone());
    let mut w = g.param("w", Shape::new(&[4], w_dt));
    if w_dt != DType::F32 {
        w = g.add_node(Op::Cast { to: DType::F32 }, vec![w], s4.clone());
    }
    let out = g.binary(BinaryOp::Add, x, w, s4);
    g.set_outputs(vec![out]);
    g
}

fn add(x: &[f32], w: &[f32]) -> Vec<f32> {
    x.iter().zip(w).map(|(a, b)| a + b).collect()
}

fn compiled_with(w: &[f32]) -> MlxExecutable {
    let mut exe = MlxExecutable::compile_with_mode(graph(DType::F32), MlxMode::Compiled);
    exe.set_param("w", w);
    exe
}

/// Lazy run (forced via an active extent covering the whole axis).
fn run_lazy(exe: &mut MlxExecutable) -> Vec<f32> {
    exe.set_active_extent(Some((4, 4)));
    let out = exe.run(&[("x", &X)]).remove(0);
    exe.set_active_extent(None);
    out
}

#[test]
fn share_receiver_runs_lazy() {
    let mut donor = compiled_with(&W);
    assert_eq!(donor.run(&[("x", &X)])[0], add(&X, &W));

    let mut receiver = compiled_with(&W);
    assert!(receiver.share_params_from(&donor));
    assert_eq!(receiver.host_param_bytes(), 0);
    // Lazy builds leaves from the host maps, which sharing emptied.
    assert_eq!(run_lazy(&mut receiver), add(&X, &W));
    assert_eq!(receiver.run(&[("x", &X)])[0], add(&X, &W));
}

#[cfg(feature = "release-host-params")]
#[test]
fn compiled_run_releases_and_lazy_restores() {
    let mut exe = compiled_with(&W);
    assert_eq!(exe.host_param_bytes(), 16);
    assert_eq!(exe.run(&[("x", &X)])[0], add(&X, &W));
    assert_eq!(exe.host_param_bytes(), 0, "host copy dropped after upload");
    // Replays from the device copy.
    assert_eq!(exe.run(&[("x", &X)])[0], add(&X, &W));
    // Lazy reads the param back from the device.
    assert_eq!(run_lazy(&mut exe), add(&X, &W));
    assert_eq!(exe.host_param_bytes(), 16);
}

#[cfg(feature = "release-host-params")]
#[test]
fn rebind_after_release_sees_new_value() {
    let mut exe = compiled_with(&W);
    exe.run(&[("x", &X)]);
    assert_eq!(exe.host_param_bytes(), 0);
    let w2 = [5.0f32, 6.0, 7.0, 8.0];
    exe.set_param("w", &w2);
    assert_eq!(exe.run(&[("x", &X)])[0], add(&X, &w2));
    assert_eq!(run_lazy(&mut exe), add(&X, &w2));
}

#[cfg(feature = "release-host-params")]
#[test]
fn copy_and_share_from_released_donor() {
    let mut donor = compiled_with(&W);
    donor.run(&[("x", &X)]);
    assert_eq!(donor.host_param_bytes(), 0);

    // Layout check must see the donor's released param.
    let mut copied = compiled_with(&[0.0; 4]);
    assert!(copied.copy_params_from(&donor));
    assert_eq!(copied.run(&[("x", &X)])[0], add(&X, &W));
    assert_eq!(run_lazy(&mut copied), add(&X, &W));

    let mut shared = compiled_with(&[0.0; 4]);
    assert!(shared.share_params_from(&donor));
    assert_eq!(shared.run(&[("x", &X)])[0], add(&X, &W));

    // A different layout is still refused.
    let mut odd = MlxExecutable::compile_with_mode(graph(DType::F16), MlxMode::Compiled);
    odd.set_param("w", &W);
    assert!(!odd.share_params_from(&donor));
    assert!(!odd.copy_params_from(&donor));
}

#[cfg(feature = "release-host-params")]
#[test]
fn half_param_released_and_restored() {
    // An F16 graph param is held in the typed map; restore reads its bytes back.
    let mut exe = MlxExecutable::compile_with_mode(graph(DType::F16), MlxMode::Compiled);
    exe.set_param("w", &W);
    assert_eq!(exe.host_param_bytes(), 8);
    assert_eq!(exe.run(&[("x", &X)])[0], add(&X, &W));
    assert_eq!(exe.host_param_bytes(), 0);
    assert_eq!(run_lazy(&mut exe), add(&X, &W));
    assert_eq!(exe.host_param_bytes(), 8);
}

#[cfg(feature = "release-host-params")]
#[test]
fn clone_of_released_executable_runs_lazy() {
    let mut exe = compiled_with(&W);
    exe.run(&[("x", &X)]);
    let mut clone = exe.clone_for_cache();
    assert_eq!(clone.run(&[("x", &X)])[0], add(&X, &W));
    assert_eq!(run_lazy(&mut clone), add(&X, &W));
}
