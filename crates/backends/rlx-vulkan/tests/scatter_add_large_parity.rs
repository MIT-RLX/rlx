// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Large `ScatterAdd` vs CPU.
//!
//! Past `out_dim * num_updates > 2^24`, ScatterAdd runs `scatter_add_atomic`
//! (zero, then a compare-and-swap add per update) instead of the
//! output-centric scan, which at 60k rows x 240k updates took seconds per
//! dispatch and tripped amdgpu's ring timeout (DEVICE_LOST). This covers it,
//! including a hot destination that thousands of updates hit.

use rlx_ir::{DType, Graph, Op, Shape};
use rlx_vulkan::backend::VulkanExecutable;

mod common;

fn build(updates: usize, out_dim: usize, trailing: usize) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("scatter_large");
    let u = g.input("u", Shape::new(&[updates, trailing], f));
    let i = g.input("i", Shape::new(&[updates], f));
    let out = g.add_node(
        Op::ScatterAdd { axis: 0 },
        vec![u, i],
        Shape::new(&[out_dim, trailing], f),
    );
    g.set_outputs(vec![out]);
    g
}

#[test]
fn large_scatter_add_matches_cpu() {
    if rlx_ir::env::skip_unless_device("vulkan", true, rlx_vulkan::is_available()) {
        return;
    }
    let _gpu = common::serialize_gpu();
    let (updates, out_dim, trailing) = (12_000usize, 3_000usize, 3usize);
    assert!(
        (updates * out_dim) as u64 > 1 << 24,
        "must take the atomic path"
    );
    let u: Vec<f32> = (0..updates * trailing)
        .map(|k| ((k * 2654435761) % 1999) as f32 / 1000.0 - 1.0)
        .collect();
    // A third of the updates hit row 7; the rest spread out.
    let i: Vec<f32> = (0..updates)
        .map(|k| {
            if k % 3 == 0 {
                7.0
            } else {
                ((k * 7919) % out_dim) as f32
            }
        })
        .collect();
    let inputs: Vec<(&str, &[f32])> = vec![("u", &u), ("i", &i)];
    let want = {
        use rlx::prelude::*;
        Session::new(Device::Cpu)
            .compile(build(updates, out_dim, trailing))
            .run(&inputs)
            .remove(0)
    };
    let got = VulkanExecutable::compile(build(updates, out_dim, trailing))
        .run(&inputs)
        .remove(0);
    assert_eq!(want.len(), got.len());
    // Atomic adds sum in another order: compare relative to the magnitude.
    let worst = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0f32, f32::max);
    assert!(worst < 1e-3, "worst relative error {worst}");
}
