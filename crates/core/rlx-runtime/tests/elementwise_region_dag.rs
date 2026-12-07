// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A region built from chains that meet (`x + Σ win_j · w_j`, then a gate)
//! computes what the unfused ops do, on every backend that keeps regions.
//! The CPU run with regions unfused is the reference.
//!
//! The flag is read from the process environment, so everything runs in one
//! test function.

mod common;

use rlx_ir::{DType, Graph, Op, Shape, op::Activation, op::BinaryOp};
use rlx_runtime::{Device, Session};

const T: usize = 5;
const C: usize = 96;
const K: usize = 4;

fn graph() -> Graph {
    let s = Shape::new(&[T, C], DType::F32);
    let mut g = Graph::new("region_dag");
    let x = g.input("x", s.clone());
    let gate = g.input("gate", s.clone());
    let mut out = x;
    for j in 0..K {
        let win = g.input(format!("win{j}"), s.clone());
        let w = g.input(format!("w{j}"), Shape::new(&[1, C], DType::F32));
        let p = g.binary(BinaryOp::Mul, win, w, s.clone());
        out = g.binary(BinaryOp::Add, out, p, s.clone());
    }
    let sig = g.add_node(Op::Activation(Activation::Sigmoid), vec![gate], s.clone());
    let th = g.add_node(Op::Activation(Activation::Tanh), vec![out], s.clone());
    let y = g.binary(BinaryOp::Mul, th, sig, s.clone());
    let y = g.binary(BinaryOp::Sub, y, x, s);
    g.set_outputs(vec![y]);
    g
}

fn feeds() -> Vec<(String, Vec<f32>)> {
    let mut f = vec![
        (
            "x".to_string(),
            (0..T * C).map(|i| (i as f32 * 0.37).sin()).collect(),
        ),
        (
            "gate".to_string(),
            (0..T * C).map(|i| (i as f32 * 0.11).cos() * 3.0).collect(),
        ),
    ];
    for j in 0..K {
        f.push((
            format!("win{j}"),
            (0..T * C)
                .map(|i| ((i * (j + 2)) as f32 * 0.07).cos())
                .collect(),
        ));
        f.push((
            format!("w{j}"),
            (0..C)
                .map(|i| ((i + j) as f32 * 0.21).sin() * 0.5)
                .collect(),
        ));
    }
    f
}

fn run(device: Device) -> Vec<f32> {
    let f = feeds();
    let inputs: Vec<(&str, &[f32])> = f.iter().map(|(n, v)| (n.as_str(), v.as_slice())).collect();
    Session::new(device)
        .compile(graph())
        .run(&inputs)
        .pop()
        .expect("one output")
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-5, "{what} [{i}]: {g} vs reference {w}");
    }
}

#[test]
fn merged_region_matches_unfused_ops() {
    let _gpu = common::serialize_gpu();
    let want = run(Device::Cpu);
    rlx_ir::env::set("RLX_KEEP_ELEMENTWISE_REGIONS", "1");
    let cpu = run(Device::Cpu);
    // Metal only where a device is present (`skip_unless` fails instead under
    // `RLX_REQUIRE_DEVICE`); the CPU comparison runs regardless.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let metal = (!common::skip_unless(Device::Metal)).then(|| run(Device::Metal));
    rlx_ir::env::remove("RLX_KEEP_ELEMENTWISE_REGIONS");
    assert_close(&cpu, &want, "cpu, regions kept");
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(metal) = metal {
        assert_close(&metal, &want, "metal, regions kept");
    }
}
