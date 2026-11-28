// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **A cloned executable runs as its source does.**
//!
//! Backends that clone by compiling again get constants from the graph, but
//! parameters and resident caches were handed to the source alone. A clone that
//! leaves them out computes on zeros, with no error.

use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

mod common;

const F: DType = DType::F32;
const ROW: usize = 4;
const CAP: usize = 4;

/// Devices whose executables say they clone.
fn clonable(graph: impl Fn() -> Graph) -> Vec<(&'static str, CompiledGraph)> {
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
    .map(|(n, d)| (n, Session::new(d).compile(graph())))
    .filter(|(_, c)| c.capabilities().clone)
    .collect()
}

/// `x @ [a b]`, the two weights fused into one static pack.
fn weights() -> Graph {
    let mut g = Graph::new("weights");
    let x = g.input("x", Shape::new(&[1, 2], F));
    let a = g.param("a", Shape::new(&[2, 2], F));
    let b = g.param("b", Shape::new(&[2, 2], F));
    let ya = g.mm(x, a);
    let w = g.concat_(vec![a, b], 1);
    let yw = g.mm(x, w);
    g.set_outputs(vec![ya, yw]);
    g
}

#[test]
fn a_clone_has_the_parameters() {
    let _gpu = common::serialize_gpu();
    for (name, mut c) in clonable(weights) {
        c.set_param("a", &[1.0, 2.0, 3.0, 4.0]);
        c.set_param("b", &[5.0, 6.0, 7.0, 8.0]);
        c.finalize_params();
        let x: &[f32] = &[1.0, 10.0];
        let want = vec![vec![31.0, 42.0], vec![31.0, 42.0, 75.0, 86.0]];
        assert_eq!(c.run(&[("x", x)]), want, "{name}: the source");
        let mut d = c.clone();
        for run in 0..2 {
            assert_eq!(d.run(&[("x", x)]), want, "{name}: the clone, run {run}");
        }
        // Each has its own.
        d.set_param("a", &[0.0; 4]);
        assert_eq!(c.run(&[("x", x)]), want, "{name}: the source after");
        assert_eq!(
            d.run(&[("x", x)])[1],
            [0.0, 0.0, 75.0, 86.0],
            "{name}: the clone's own"
        );
        eprintln!("  {name}: parameters");
    }
}

/// `x @ a` and `x @ b`.
fn two_weights() -> Graph {
    let mut g = Graph::new("two_weights");
    let x = g.input("x", Shape::new(&[1, 2], F));
    let a = g.param("a", Shape::new(&[2, 2], F));
    let b = g.param("b", Shape::new(&[2, 2], F));
    let ya = g.mm(x, a);
    let yb = g.mm(x, b);
    g.set_outputs(vec![ya, yb]);
    g
}

/// Weights handed over as f16: each keeps its values when the next one comes.
#[test]
fn a_clone_has_half_parameters() {
    let _gpu = common::serialize_gpu();
    let half = |v: [f32; 4]| -> Vec<u8> {
        v.iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect()
    };
    for (name, mut c) in clonable(two_weights) {
        c.set_param_typed("a", &half([1.0, 2.0, 3.0, 4.0]), DType::F16);
        c.set_param_typed("b", &half([5.0, 6.0, 7.0, 8.0]), DType::F16);
        c.finalize_params();
        let x: &[f32] = &[1.0, 10.0];
        let want = vec![vec![31.0, 42.0], vec![75.0, 86.0]];
        assert_eq!(c.run(&[("x", x)]), want, "{name}: the source");
        assert_eq!(c.clone().run(&[("x", x)]), want, "{name}: the clone");
        // Set again: the others stay.
        c.set_param_typed("a", &half([2.0, 4.0, 6.0, 8.0]), DType::F16);
        let want = vec![vec![62.0, 84.0], vec![75.0, 86.0]];
        assert_eq!(c.run(&[("x", x)]), want, "{name}: set again");
        eprintln!("  {name}: half parameters");
    }
}

fn cache() -> Graph {
    let mut g = Graph::new("cache");
    let cache = g.input("past_k", Shape::new(&[1, CAP, ROW], F));
    let one = g.param("one", Shape::new(&[1, CAP, ROW], F));
    let out = g.mul(cache, one);
    g.set_outputs(vec![out]);
    g
}

#[test]
fn a_clone_has_the_resident_cache_and_its_feeds() {
    let _gpu = common::serialize_gpu();
    for (name, mut c) in clonable(cache) {
        c.set_param("one", &[1.0; CAP * ROW]);
        c.finalize_params();
        let mut want = vec![0.0f32; CAP * ROW];
        want[..ROW].copy_from_slice(&[11.0, 12.0, 13.0, 14.0]);
        if !c.bind_gpu_handle("past_k", &want) || !c.register_kv_row_feed("past_k", 0) {
            eprintln!("  {name}: no resident KV row feed — skipping");
            continue;
        }
        let _ = c.run(&[]);
        if !c.feed_kv_row(0, 1, ROW) {
            eprintln!("  {name}: no resident KV row feed — skipping");
            continue;
        }
        want.copy_within(..ROW, ROW);
        let mut d = c.clone();
        assert_eq!(d.run(&[])[0], want, "{name}: the clone's cache");

        // The clone's feeds go on from there, into its own cache.
        assert!(d.feed_kv_row(0, 2, ROW), "{name}");
        assert_eq!(c.run(&[])[0], want, "{name}: the source's cache");
        want.copy_within(..ROW, 2 * ROW);
        assert_eq!(d.run(&[])[0], want, "{name}: the clone's feed");
        eprintln!("  {name}: cache and feeds");
    }
}
