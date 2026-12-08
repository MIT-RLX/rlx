// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A binary op whose operands differ in rank follows NumPy: the shorter shape
//! is aligned to the trailing axes. That holds when *both* operands broadcast
//! (`[1, 5, 1, 4] + [3, 4]` → `[1, 5, 3, 4]`), not only when one of them is the
//! output's shape. That case once gave silently wrong values on the CPU (its
//! `BiasAdd` fast path read a broadcasting lhs as if it were output-shaped).

mod common;

use rlx_ir::op::{BinaryOp, Op};
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

/// NumPy broadcast of two shapes.
fn broadcast(a: &[usize], b: &[usize]) -> Vec<usize> {
    let r = a.len().max(b.len());
    let pad = |s: &[usize]| [vec![1; r - s.len()], s.to_vec()].concat();
    let (a, b) = (pad(a), pad(b));
    a.iter()
        .zip(&b)
        .map(|(&x, &y)| {
            assert!(x == y || x == 1 || y == 1, "not broadcastable");
            x.max(y)
        })
        .collect()
}

/// `a + b` by explicit NumPy indexing.
fn reference(a: &[usize], av: &[f32], b: &[usize], bv: &[f32]) -> Vec<f32> {
    let out = broadcast(a, b);
    let r = out.len();
    let pad = |s: &[usize]| [vec![1; r - s.len()], s.to_vec()].concat();
    let (pa, pb) = (pad(a), pad(b));
    let n: usize = out.iter().product();
    (0..n)
        .map(|i| {
            let mut rem = i;
            let mut idx = vec![0; r];
            for d in (0..r).rev() {
                idx[d] = rem % out[d];
                rem /= out[d];
            }
            let flat = |p: &[usize]| {
                (0..r).fold(0, |f, d| f * p[d] + if p[d] == 1 { 0 } else { idx[d] })
            };
            av[flat(&pa)] + bv[flat(&pb)]
        })
        .collect()
}

fn run(device: Device, a: &[usize], b: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let f = DType::F32;
    let out = broadcast(a, b);
    let av: Vec<f32> = (0..a.iter().product::<usize>()).map(|i| i as f32).collect();
    let bv: Vec<f32> = (0..b.iter().product::<usize>())
        .map(|i| 1000.0 * i as f32)
        .collect();
    let mut g = Graph::new("broadcast");
    let x = g.input("a", Shape::new(a, f));
    let y = g.input("b", Shape::new(b, f));
    let z = g.add_node(Op::Binary(BinaryOp::Add), vec![x, y], Shape::new(&out, f));
    g.set_outputs(vec![z]);
    let got = Session::new(device)
        .compile(g)
        .run(&[("a", &av), ("b", &bv)])
        .remove(0);
    (got, reference(a, &av, b, &bv))
}

fn check(device: Device) {
    let cases: &[(&[usize], &[usize])] = &[
        // both broadcast, ranks differ — the case that was wrong
        (&[1, 5, 1, 4], &[3, 4]),
        (&[5, 1, 4], &[3, 4]),
        (&[3, 4], &[5, 1, 4]),
        (&[2, 5, 1, 4], &[3, 1]),
        (&[5, 1], &[3]),
        // both broadcast, same rank
        (&[1, 5, 1, 4], &[1, 1, 3, 4]),
        (&[2, 1], &[1, 3]),
        // one side is the output's shape
        (&[1, 5, 3, 4], &[3, 4]),
        (&[3, 4], &[1, 5, 3, 4]),
        (&[1, 5, 3, 4], &[4]),
    ];
    for &(a, b) in cases {
        let (got, want) = run(device, a, b);
        assert_eq!(got.len(), want.len(), "{device:?} {a:?} + {b:?}: length");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{device:?} {a:?} + {b:?} at {i}");
        }
    }
}

#[test]
fn both_sides_broadcast_across_a_rank_difference_cpu() {
    check(Device::Cpu);
}

#[test]
#[cfg(all(target_os = "macos", feature = "metal"))]
fn both_sides_broadcast_across_a_rank_difference_metal() {
    let _gpu = common::serialize_gpu();
    check(Device::Metal);
}

#[test]
#[cfg(all(target_os = "macos", feature = "mlx"))]
fn both_sides_broadcast_across_a_rank_difference_mlx() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Mlx, "mlx") {
        return;
    }
    check(Device::Mlx);
}

#[test]
#[cfg(feature = "gpu")]
fn both_sides_broadcast_across_a_rank_difference_wgpu() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Gpu, "wgpu") {
        return;
    }
    check(Device::Gpu);
}

#[test]
#[cfg(feature = "cuda")]
fn both_sides_broadcast_across_a_rank_difference_cuda() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless_available(Device::Cuda, "cuda") {
        return;
    }
    check(Device::Cuda);
}
