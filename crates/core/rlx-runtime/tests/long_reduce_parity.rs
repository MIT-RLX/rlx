// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::Reduce` over a long range with few outputs, against the CPU, on every
//! GPU backend compiled in: sum, mean, max, min and prod, over the leading
//! axis, the last axis and a middle one. rlx-vulkan runs these with one
//! workgroup per output (`reduce_tree.comp`) — one thread per output summed
//! `[66848, 16]` over axis 0 in 18.7 ms — and the short or many-output cases
//! next to them with one thread each. Softmax likewise (`softmax_tree.comp`).

#![cfg(any(feature = "vulkan", feature = "gpu", feature = "cuda"))]

use rlx_ir::op::{Op, ReduceOp};
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

mod common;

const F: DType = DType::F32;

fn reduce(dims: &[usize], axis: usize, op: ReduceOp) -> Graph {
    let mut g = Graph::new("long_reduce");
    let x = g.input("x", Shape::new(dims, F));
    let mut out = dims.to_vec();
    out.remove(axis);
    let y = g.add_node(
        Op::Reduce {
            op,
            axes: vec![axis],
            keep_dim: false,
        },
        vec![x],
        Shape::new(&out, F),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn long_reductions_match_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    let cases: [(&[usize], usize); 5] = [
        (&[20000, 3], 0),   // long leading axis, three outputs
        (&[5, 4099], 1),    // long last axis
        (&[2, 3000, 4], 1), // a middle axis
        (&[260, 16400], 0), // long, but enough outputs for one thread each
        (&[100, 9], 0),     // short
    ];
    for (dims, axis) in cases {
        let n: usize = dims.iter().product();
        for op in [
            ReduceOp::Sum,
            ReduceOp::Mean,
            ReduceOp::Max,
            ReduceOp::Min,
            ReduceOp::Prod,
        ] {
            // Near 1 for a product of thousands of terms.
            let x: Vec<f32> = (0..n)
                .map(|i| match op {
                    ReduceOp::Prod => 1.0 + (((i * 7919) % 201) as f32 - 100.0) * 1e-5,
                    _ => (((i * 7919) % 211) as f32 - 105.0) / 37.0,
                })
                .collect();
            let want = Session::new(Device::Cpu)
                .compile(reduce(dims, axis, op))
                .run(&[("x", &x)]);
            for &d in &devices {
                let got = Session::new(d)
                    .compile(reduce(dims, axis, op))
                    .run(&[("x", &x)]);
                let worst = got[0]
                    .iter()
                    .zip(&want[0])
                    .map(|(&a, &b)| rel_err(a, b))
                    .fold(0f32, nan_max);
                assert_eq!(
                    got[0].len(),
                    want[0].len(),
                    "{dims:?} axis {axis} {op:?} {d:?}"
                );
                assert!(
                    worst <= 1e-4,
                    "{dims:?} axis {axis} {op:?} {d:?}: max rel |Δ| {worst}"
                );
            }
        }
    }
}

#[test]
fn long_softmax_matches_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    // (dims, axis): long last axis, long middle axis, short rows (one thread
    // each).
    let cases: [(&[usize], usize); 3] = [(&[6, 9000], 1), (&[3, 700, 5], 1), (&[50, 40], 1)];
    for (dims, axis) in cases {
        let n: usize = dims.iter().product();
        let x: Vec<f32> = (0..n)
            // Past exp's f32 range without the max shift.
            .map(|i| ((i * 7919) % 211) as f32 - 105.0)
            .collect();
        let graph = || {
            let mut g = Graph::new("long_softmax");
            let xi = g.input("x", Shape::new(dims, F));
            let y = g.add_node(
                Op::Softmax { axis: axis as i32 },
                vec![xi],
                Shape::new(dims, F),
            );
            g.set_outputs(vec![y]);
            g
        };
        let want = Session::new(Device::Cpu).compile(graph()).run(&[("x", &x)]);
        for &d in &devices {
            let got = Session::new(d).compile(graph()).run(&[("x", &x)]);
            let worst = got[0]
                .iter()
                .zip(&want[0])
                .map(|(&a, &b)| if a == b { 0.0 } else { (a - b).abs() })
                .fold(0f32, nan_max);
            assert!(
                worst <= 1e-6,
                "softmax {dims:?} axis {axis} {d:?}: max |Δ| {worst}"
            );
        }
    }
}

/// `f32::max` that keeps NaN: a NaN difference fails the check instead of
/// vanishing from the fold.
fn nan_max(m: f32, d: f32) -> f32 {
    if d.is_nan() || d > m { d } else { m }
}

/// Last-axis LayerNorm and RmsNorm over long rows
/// (rlx-vulkan: a workgroup per row, `fused_residual_norm_row.comp` without
/// its residual) and short ones (a thread per row), against the CPU.
#[test]
fn long_norms_match_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    for (rows, n) in [(3usize, 4096usize), (1, 1024), (50, 64)] {
        for kind in 0..2 {
            let graph = || {
                let mut g = Graph::new("long_norm");
                let x = g.input("x", Shape::new(&[rows, n], F));
                let gamma = g.input("g", Shape::new(&[n], F));
                let beta = g.input("b", Shape::new(&[n], F));
                let (op, inputs) = match kind {
                    0 => (
                        Op::LayerNorm {
                            axis: -1,
                            eps: 1e-5,
                        },
                        vec![x, gamma, beta],
                    ),
                    _ => (
                        Op::RmsNorm {
                            axis: -1,
                            eps: 1e-5,
                        },
                        vec![x, gamma, beta],
                    ),
                };
                let y = g.add_node(op, inputs, Shape::new(&[rows, n], F));
                g.set_outputs(vec![y]);
                g
            };
            let x: Vec<f32> = (0..rows * n)
                .map(|i| (((i * 7919) % 211) as f32 - 105.0) / 37.0 + 0.3)
                .collect();
            let gm: Vec<f32> = (0..n).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
            let bt: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.2 - 0.6).collect();
            let feeds: [(&str, &[f32]); 3] = [("x", &x), ("g", &gm), ("b", &bt)];
            let want = Session::new(Device::Cpu).compile(graph()).run(&feeds);
            for &d in &devices {
                let got = Session::new(d).compile(graph()).run(&feeds);
                let worst = got[0]
                    .iter()
                    .zip(&want[0])
                    .map(|(&a, &b)| rel_err(a, b))
                    .fold(0f32, nan_max);
                assert!(
                    worst <= 1e-4,
                    "norm kind {kind} [{rows}, {n}] {d:?}: max rel |Δ| {worst}"
                );
            }
        }
    }
}

/// Last-axis CumSum / CumProd / CumMax, inclusive and exclusive, over long
/// rows (rlx-vulkan: a workgroup per row, `cumscan_row.comp`) and short ones,
/// against the CPU.
#[test]
fn long_scans_match_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    for (rows, cols) in [(5usize, 3000usize), (2, 600), (100, 40)] {
        for kind in 0..3 {
            for exclusive in [false, true] {
                let graph = || {
                    let mut g = Graph::new("long_scan");
                    let x = g.input("x", Shape::new(&[rows, cols], F));
                    let op = match kind {
                        0 => Op::Cumsum {
                            axis: -1,
                            exclusive,
                        },
                        1 => Op::CumProd {
                            axis: -1,
                            exclusive,
                        },
                        _ => Op::CumMax {
                            axis: -1,
                            exclusive,
                        },
                    };
                    let y = g.add_node(op, vec![x], Shape::new(&[rows, cols], F));
                    g.set_outputs(vec![y]);
                    g
                };
                let x: Vec<f32> = (0..rows * cols)
                    .map(|i| {
                        let u = ((i * 7919) % 211) as f32 - 105.0;
                        if kind == 1 { 1.0 + u * 1e-5 } else { u / 37.0 }
                    })
                    .collect();
                let want = Session::new(Device::Cpu).compile(graph()).run(&[("x", &x)]);
                for &d in &devices {
                    let got = Session::new(d).compile(graph()).run(&[("x", &x)]);
                    let worst = got[0]
                        .iter()
                        .zip(&want[0])
                        .map(|(&a, &b)| rel_err(a, b))
                        .fold(0f32, nan_max);
                    assert!(
                        worst <= 1e-4,
                        "scan kind {kind} excl {exclusive} [{rows}, {cols}] {d:?}: max rel |Δ| {worst}"
                    );
                }
            }
        }
    }
}

/// `|a − b| / max(|b|, 1)`, zero when equal (so two equal infinities match).
fn rel_err(a: f32, b: f32) -> f32 {
    if a == b {
        0.0
    } else {
        (a - b).abs() / b.abs().max(1.0)
    }
}

/// Softmax cross-entropy (soft targets and integer labels) and its backward
/// over vocabulary-long rows (rlx-vulkan: a workgroup per row) and short
/// ones, against the CPU.
#[test]
fn long_cross_entropy_matches_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    for (rows, cols) in [(4usize, 5000usize), (3, 600), (50, 40)] {
        let logits: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7919) % 211) as f32 - 105.0) / 11.0)
            .collect();
        let mut targets = vec![0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                targets[r * cols + c] = ((r + c) % 3) as f32 / (cols as f32);
            }
        }
        let labels: Vec<f32> = (0..rows).map(|r| ((r * 37 + 11) % cols) as f32).collect();
        let d_loss: Vec<f32> = (0..rows).map(|r| 0.5 + r as f32 * 0.25).collect();
        for kind in 0..3 {
            let graph = || {
                let mut g = Graph::new("long_sce");
                let l = g.input("l", Shape::new(&[rows, cols], F));
                let y = match kind {
                    0 => {
                        let t = g.input("t", Shape::new(&[rows, cols], F));
                        g.softmax_cross_entropy(l, t)
                    }
                    1 => {
                        let lab = g.input("y", Shape::new(&[rows], F));
                        g.softmax_cross_entropy_with_logits(l, lab)
                    }
                    _ => {
                        let lab = g.input("y", Shape::new(&[rows], F));
                        let dl = g.input("d", Shape::new(&[rows], F));
                        g.softmax_cross_entropy_backward(l, lab, dl)
                    }
                };
                g.set_outputs(vec![y]);
                g
            };
            let feeds: Vec<(&str, &[f32])> = match kind {
                0 => vec![("l", &logits), ("t", &targets)],
                1 => vec![("l", &logits), ("y", &labels)],
                _ => vec![("l", &logits), ("y", &labels), ("d", &d_loss)],
            };
            let want = Session::new(Device::Cpu).compile(graph()).run(&feeds);
            for &d in &devices {
                let got = Session::new(d).compile(graph()).run(&feeds);
                let worst = got[0]
                    .iter()
                    .zip(&want[0])
                    .map(|(&a, &b)| rel_err(a, b))
                    .fold(0f32, nan_max);
                assert!(
                    worst <= 1e-4,
                    "sce kind {kind} [{rows}, {cols}] {d:?}: max rel |Δ| {worst}"
                );
            }
        }
    }
}

/// LayerNorm backward w.r.t. the input over long rows (rlx-vulkan: a
/// workgroup per row) and short ones, against the CPU.
#[test]
fn long_layer_norm_backward_matches_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    for (rows, n) in [(3usize, 4096usize), (1, 768), (50, 64)] {
        let graph = || {
            let mut g = Graph::new("ln_bwd");
            let x = g.input("x", Shape::new(&[rows, n], F));
            let gamma = g.input("g", Shape::new(&[n], F));
            let dy = g.input("dy", Shape::new(&[rows, n], F));
            let y = g.add_node(
                Op::LayerNormBackwardInput {
                    axis: -1,
                    eps: 1e-5,
                },
                vec![x, gamma, dy],
                Shape::new(&[rows, n], F),
            );
            g.set_outputs(vec![y]);
            g
        };
        let x: Vec<f32> = (0..rows * n)
            .map(|i| (((i * 7919) % 211) as f32 - 105.0) / 37.0 + 0.3)
            .collect();
        let gm: Vec<f32> = (0..n).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
        let dy: Vec<f32> = (0..rows * n)
            .map(|i| (((i * 104729) % 97) as f32 - 48.0) / 50.0)
            .collect();
        let feeds: [(&str, &[f32]); 3] = [("x", &x), ("g", &gm), ("dy", &dy)];
        let want = Session::new(Device::Cpu).compile(graph()).run(&feeds);
        for &d in &devices {
            let got = Session::new(d).compile(graph()).run(&feeds);
            let worst = got[0]
                .iter()
                .zip(&want[0])
                .map(|(&a, &b)| rel_err(a, b))
                .fold(0f32, nan_max);
            assert!(
                worst <= 1e-4,
                "ln bwd [{rows}, {n}] {d:?}: max rel |Δ| {worst}"
            );
        }
    }
}

/// Cumsum backward (a suffix sum), inclusive and exclusive, over long rows
/// (rlx-vulkan / rlx-cuda: the row scan run from the end) and short ones,
/// against the CPU.
#[test]
fn long_cumsum_backward_matches_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    for (rows, cols) in [(5usize, 3000usize), (2, 600), (100, 40)] {
        for exclusive in [false, true] {
            let graph = || {
                let mut g = Graph::new("cumsum_bwd");
                let dy = g.input("dy", Shape::new(&[rows, cols], F));
                let y = g.add_node(
                    Op::CumsumBackward {
                        axis: -1,
                        exclusive,
                    },
                    vec![dy],
                    Shape::new(&[rows, cols], F),
                );
                g.set_outputs(vec![y]);
                g
            };
            let dy: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 7919) % 211) as f32 - 105.0) / 37.0)
                .collect();
            let want = Session::new(Device::Cpu)
                .compile(graph())
                .run(&[("dy", &dy)]);
            for &d in &devices {
                let got = Session::new(d).compile(graph()).run(&[("dy", &dy)]);
                let worst = got[0]
                    .iter()
                    .zip(&want[0])
                    .map(|(&a, &b)| rel_err(a, b))
                    .fold(0f32, nan_max);
                assert!(
                    worst <= 1e-4,
                    "cumsum bwd excl {exclusive} [{rows}, {cols}] {d:?}: max rel |Δ| {worst}"
                );
            }
        }
    }
}

/// GroupNorm backward w.r.t. the input (NCHW) — rlx-vulkan: a workgroup per
/// (batch, group) — against the CPU: large groups, and small ones.
#[test]
fn group_norm_backward_matches_cpu() {
    let _gpu = common::serialize_gpu();
    let devices: Vec<Device> = [
        (Device::Vulkan, "vulkan"),
        (Device::Gpu, "gpu"),
        (Device::Cuda, "cuda"),
    ]
    .into_iter()
    .filter(|&(d, label)| !common::skip_unless_available(d, label))
    .map(|(d, _)| d)
    .collect();
    for (n, c, h, w, groups) in [(2usize, 32usize, 16usize, 16usize, 8usize), (1, 8, 3, 3, 2)] {
        let len = n * c * h * w;
        let graph = || {
            let mut g = Graph::new("gn_bwd");
            let x = g.input("x", Shape::new(&[n, c, h, w], F));
            let gamma = g.input("gamma", Shape::new(&[c], F));
            let beta = g.input("beta", Shape::new(&[c], F));
            let dy = g.input("dy", Shape::new(&[n, c, h, w], F));
            let dx = g.group_norm_backward_input(x, gamma, beta, dy, groups, 1e-5);
            g.set_outputs(vec![dx]);
            g
        };
        let x: Vec<f32> = (0..len)
            .map(|i| (((i * 7919) % 211) as f32 - 105.0) / 37.0 + 0.2)
            .collect();
        let dy: Vec<f32> = (0..len)
            .map(|i| (((i * 104729) % 97) as f32 - 48.0) / 50.0)
            .collect();
        let gm: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 * 0.05).collect();
        let bt = vec![0.1f32; c];
        let feeds: [(&str, &[f32]); 4] = [("x", &x), ("gamma", &gm), ("beta", &bt), ("dy", &dy)];
        let want = Session::new(Device::Cpu).compile(graph()).run(&feeds);
        for &d in &devices {
            let got = Session::new(d).compile(graph()).run(&feeds);
            let worst = got[0]
                .iter()
                .zip(&want[0])
                .map(|(&a, &b)| rel_err(a, b))
                .fold(0f32, nan_max);
            assert!(
                worst <= 1e-4,
                "gn bwd [{n}, {c}, {h}, {w}] / {groups} {d:?}: max rel |Δ| {worst}"
            );
        }
    }
}
