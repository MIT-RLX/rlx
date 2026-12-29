// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `update_gpu_handle_slice` writes part of a resident input in place: the
//! next run, which does not feed that input, must see the new elements and
//! the old ones around them. A backend that returns `true` without moving the
//! bytes, or that clobbers the rest of the input, fails here. A backend
//! without slice updates returns `false` and is skipped; the caller then
//! binds the whole input again.

use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;
const N: usize = 12;

/// `out = x * 2 + bias`, so the output shows every element of `x`.
fn graph() -> Graph {
    let mut g = Graph::new("slice_update");
    let x = g.input("x", Shape::new(&[N], F));
    let b = g.input("bias", Shape::new(&[N], F));
    let two = g.param("two", Shape::new(&[N], F));
    let y = g.mul(x, two);
    let out = g.add(y, b);
    g.set_outputs(vec![out]);
    g
}

fn devices() -> Vec<(&'static str, Device)> {
    [
        ("cpu", Device::Cpu),
        ("metal", Device::Metal),
        ("mlx", Device::Mlx),
        ("wgpu", Device::Gpu),
        ("cuda", Device::Cuda),
        ("rocm", Device::Rocm),
        ("vulkan", Device::Vulkan),
    ]
    .into_iter()
    .filter(|(_, d)| rlx_runtime::is_available(*d))
    .collect()
}

#[test]
fn a_slice_update_lands_in_place_and_keeps_the_rest() {
    let _gpu = common::serialize_gpu();
    let mut checked = 0;
    for (name, dev) in devices() {
        let mut c = Session::new(dev).compile(graph());
        c.set_param("two", &[2.0f32; N]);
        c.finalize_params();
        let x: Vec<f32> = (0..N).map(|i| i as f32).collect();
        let bias = vec![0.5f32; N];
        if !c.bind_gpu_handle("x", &x) {
            eprintln!("  {name}: no resident inputs — skipping");
            continue;
        }
        let first = c.run(&[("bias", &bias)]).remove(0);
        let want: Vec<f32> = x.iter().map(|v| 2.0 * v + 0.5).collect();
        assert_eq!(first, want, "{name}: bound input");

        let patch = [100.0f32, 101.0, 102.0];
        if !c.update_gpu_handle_slice("x", 5, &patch) {
            eprintln!("  {name}: no slice updates — skipping");
            continue;
        }
        let mut x2 = x.clone();
        x2[5..8].copy_from_slice(&patch);
        let want: Vec<f32> = x2.iter().map(|v| 2.0 * v + 0.5).collect();
        for run in 0..2 {
            let got = c.run(&[("bias", &bias)]).remove(0);
            assert_eq!(got, want, "{name}: run {run} after the slice update");
        }
        // Out of range: refused, and the input is unchanged.
        assert!(
            !c.update_gpu_handle_slice("x", N - 1, &patch),
            "{name}: range past the end"
        );
        assert_eq!(
            c.run(&[("bias", &bias)]).remove(0),
            want,
            "{name}: after a refused update"
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "no backend supports slice updates of resident inputs"
    );
}
