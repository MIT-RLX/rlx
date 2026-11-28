// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native SPIR-V Reduce vs CPU over every axis position.
//!
//! `reduce.comp` used to handle the last axis only, so every Reduce was
//! routed through the host (download, reduce on the CPU, upload) — a
//! non-last Reduce on the GPU path had once come out wrong. It now strides
//! over any contiguous axis range ([outer, r, inner]); non-contiguous axis
//! sets still take the host route. Both are checked here for all five ops.

use rlx_ir::op::ReduceOp;
use rlx_ir::{DType, Graph, Shape};
use rlx_vulkan::backend::VulkanExecutable;

fn skip() -> bool {
    rlx_ir::env::skip_unless_device("vulkan", true, rlx_vulkan::is_available())
}

fn graph(dims: &[usize], op: ReduceOp, axes: &[usize], keep_dim: bool) -> Graph {
    let mut g = Graph::new("reduce");
    let x = g.input("x", Shape::new(dims, DType::F32));
    let out: Vec<usize> = dims
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| match (axes.contains(&i), keep_dim) {
            (false, _) => Some(d),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect();
    let y = g.reduce(x, op, axes.to_vec(), keep_dim, Shape::new(&out, DType::F32));
    g.set_outputs(vec![y]);
    g
}

#[test]
fn reduce_matches_cpu_on_every_axis_range() {
    if skip() {
        return;
    }
    let dims = [3usize, 5, 4, 6];
    let len: usize = dims.iter().product();
    // Values near 1 keep Prod finite over 360 elements.
    let x: Vec<f32> = (0..len)
        .map(|i| 1.0 + (((i * 7919) % 97) as f32 - 48.0) / 400.0)
        .collect();
    let ops = [
        ReduceOp::Sum,
        ReduceOp::Mean,
        ReduceOp::Max,
        ReduceOp::Min,
        ReduceOp::Prod,
    ];
    let axis_sets: [&[usize]; 9] = [
        &[3],
        &[2],
        &[1],
        &[0],
        &[1, 2],
        &[0, 1, 2, 3],
        &[2, 3],
        // Non-contiguous: host route.
        &[0, 2],
        &[1, 3],
    ];
    for op in ops {
        for axes in axis_sets {
            for keep_dim in [false, true] {
                let inputs: [(&str, &[f32]); 1] = [("x", &x)];
                let want = {
                    use rlx::prelude::*;
                    Session::new(Device::Cpu)
                        .compile(graph(&dims, op, axes, keep_dim))
                        .run(&inputs)
                        .remove(0)
                };
                let got = VulkanExecutable::compile(graph(&dims, op, axes, keep_dim))
                    .run(&inputs)
                    .remove(0);
                assert_eq!(got.len(), want.len(), "{op:?} {axes:?}: length");
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 1e-5 * scale,
                    "{op:?} axes {axes:?} keep_dim={keep_dim}: max |Δ| {worst} (scale {scale})"
                );
            }
        }
    }
}
