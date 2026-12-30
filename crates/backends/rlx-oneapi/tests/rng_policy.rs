// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::RngNormal` / `Op::RngUniform` under every `RngOptions`, at compile time
//! and after `set_rng`, against the generators in `rlx_ir`.
//!
//! The policy used to stop at the executable: both the host walk and the
//! device path's CPU fallback evaluated random ops with the default seed. With
//! no Level Zero device this covers the host walk; on Intel hardware, the
//! fallback.

use rlx_ir::{DType, Graph, Op, RngOptions, Shape};
use rlx_oneapi::backend::OneApiExecutable;

const N: usize = 65;
const KEY: u64 = 0x5eed_1234_abcd_0001;

fn graph() -> Graph {
    let shape = Shape::new(&[N], DType::F32);
    let mut g = Graph::new("rng");
    let normal = Op::RngNormal {
        mean: 0.5,
        scale: 2.0,
        key: KEY,
        op_seed: None,
    };
    let uniform = Op::RngUniform {
        low: -1.0,
        high: 3.0,
        key: KEY + 1,
        op_seed: None,
    };
    let a = g.add_node(normal, vec![], shape.clone());
    let b = g.add_node(uniform, vec![], shape);
    g.set_outputs(vec![a, b]);
    g
}

fn reference(rng: RngOptions) -> Vec<Vec<f32>> {
    let (mut a, mut b) = (vec![0.0; N], vec![0.0; N]);
    rlx_ir::fill_normal_like(&mut a, 0.5, 2.0, rng, KEY, None);
    rlx_ir::fill_uniform_like(&mut b, -1.0, 3.0, rng, KEY + 1, None);
    vec![a, b]
}

#[test]
fn random_ops_follow_the_policy() {
    let policies = [
        RngOptions::philox(1),
        RngOptions::philox(2),
        RngOptions::zero(),
        RngOptions::ort(3),
        RngOptions::ort(4),
        RngOptions::bnns(4),
        RngOptions::philox(1),
    ];
    let mut reused = OneApiExecutable::compile_rng(graph(), RngOptions::philox(9));
    for rng in policies {
        let mut fresh = OneApiExecutable::compile_rng(graph(), rng);
        assert_eq!(fresh.run(&[]), reference(rng), "compiled with {rng:?}");
        reused.set_rng(rng);
        assert_eq!(reused.run(&[]), reference(rng), "set_rng {rng:?}");
    }
}
