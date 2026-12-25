// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Scans along any axis, and rank-4 attention whose sequence is as long as it
//! has heads: `rlx_ir::canonical_layout` from a user's graph to its numbers.

#![cfg(feature = "cpu")]

use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, NodeId, Shape};
use rlx_opt::autodiff::grad_with_loss;
use rlx_runtime::{Device, Session};

fn f(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

fn wave(n: usize, step: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * step).sin() + 0.1 * i as f32 / n as f32)
        .collect()
}

fn run(g: Graph, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
    Session::new(Device::Cpu).compile(g).run(inputs)
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let same = a == b || (a - b).abs() <= 1e-5 * (1.0 + b.abs());
        assert!(same, "{what} at {i}: {a} vs {b}");
    }
}

const DIMS: [usize; 3] = [2, 3, 4];

/// A scan along `axis` by its definition; `back` runs it from the end.
fn scan(
    x: &[f32],
    axis: usize,
    exclusive: bool,
    back: bool,
    start: f32,
    step: fn(f32, f32) -> f32,
) -> Vec<f32> {
    let stride: usize = DIMS[axis + 1..].iter().product();
    let len = DIMS[axis];
    let mut out = vec![0f32; x.len()];
    for first in (0..x.len()).filter(|i| i / stride % len == 0) {
        let mut acc = start;
        for j in 0..len {
            let at = first + stride * if back { len - 1 - j } else { j };
            let next = step(acc, x[at]);
            out[at] = if exclusive { acc } else { next };
            acc = next;
        }
    }
    out
}

#[test]
fn scans_run_along_any_axis() {
    let x = wave(DIMS.iter().product(), 0.7);
    let sum: fn(f32, f32) -> f32 = |a, b| a + b;
    let product: fn(f32, f32) -> f32 = |a, b| a * b;
    for (axis, at) in [(0, 0), (1, 1), (2, 2), (-1, 2), (-2, 1), (-3, 0)] {
        for exclusive in [false, true] {
            let mut g = Graph::new("scans");
            let i = g.input("x", f(&DIMS));
            let ys = [
                g.cumsum(i, axis, exclusive, f(&DIMS)),
                g.cumprod(i, axis, exclusive, f(&DIMS)),
                g.cummax(i, axis, exclusive, f(&DIMS)),
                g.cumsum_backward(i, f(&DIMS), axis, exclusive),
            ];
            g.set_outputs(ys.to_vec());
            let out = run(g, &[("x", &x)]);
            let want = [
                scan(&x, at, exclusive, false, 0.0, sum),
                scan(&x, at, exclusive, false, 1.0, product),
                scan(&x, at, exclusive, false, f32::NEG_INFINITY, f32::max),
                scan(&x, at, exclusive, true, 0.0, sum),
            ];
            for ((name, got), want) in ["sum", "product", "max", "sum backward"]
                .iter()
                .zip(&out)
                .zip(&want)
            {
                close(got, want, &format!("{name}, axis {axis}, {exclusive}"));
            }
        }
    }
}

const B: usize = 2;
const H: usize = 4;
const D: usize = 3;

/// How the operands reach the attention.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Operands {
    /// `[B, S, H·D]`, which nothing can misread.
    Packed,
    /// `[B, S, H, D]`.
    HeadsSecond,
    /// `[B, H, S, D]`.
    HeadsFirst,
}

/// Attention over `s` positions, back in `[B, S, H·D]`.
fn attention(g: &mut Graph, x: [NodeId; 3], s: usize, how: Operands, mask: MaskKind) -> NodeId {
    let packed = [B as i64, s as i64, (H * D) as i64];
    let [q, k, v] = x.map(|x| {
        if how == Operands::Packed {
            return x;
        }
        let x = g.reshape_(x, vec![B as i64, s as i64, H as i64, D as i64]);
        match how {
            Operands::HeadsFirst => g.transpose_(x, vec![0, 2, 1, 3]),
            _ => x,
        }
    });
    let shape = g.shape(q).clone();
    let mut y = g.attention_kind(q, k, v, H, D, mask, shape);
    if how == Operands::HeadsFirst {
        y = g.transpose_(y, vec![0, 2, 1, 3]);
    }
    g.reshape_(y, packed.to_vec())
}

fn operands(g: &mut Graph, s: usize) -> [NodeId; 3] {
    ["q", "k", "v"].map(|name| g.input(name, f(&[B, s, H * D])))
}

#[test]
fn attention_as_long_as_its_heads_keeps_them_apart() {
    for s in [H - 1, H, H + 1] {
        let n = B * s * H * D;
        let (q, k, v) = (wave(n, 0.31), wave(n, 0.17), wave(n, 0.53));
        for mask in [MaskKind::None, MaskKind::Causal] {
            let of = |how| {
                let mut g = Graph::new("attention");
                let x = operands(&mut g, s);
                let y = attention(&mut g, x, s, how, mask);
                g.set_outputs(vec![y]);
                run(g, &[("q", &q), ("k", &k), ("v", &v)]).remove(0)
            };
            let want = of(Operands::Packed);
            for how in [Operands::HeadsSecond, Operands::HeadsFirst] {
                close(
                    &of(how),
                    &want,
                    &format!("{how:?}, {s} positions, {mask:?}"),
                );
            }
        }
    }
}

#[test]
fn gradients_keep_the_heads_apart_too() {
    for s in [H, H + 1] {
        let n = B * s * H * D;
        let (q, k, v, t) = (wave(n, 0.31), wave(n, 0.17), wave(n, 0.53), wave(n, 0.41));
        let of = |how| {
            let mut g = Graph::new("attention");
            let x = operands(&mut g, s);
            let weights = g.input("t", f(&[B, s, H * D]));
            let y = attention(&mut g, x, s, how, MaskKind::Causal);
            let y = g.mul(y, weights);
            let loss = g.sum(y, vec![0, 1, 2], false);
            g.set_outputs(vec![loss]);
            let grad = grad_with_loss(&g, &x);
            let inputs: [(&str, &[f32]); 5] = [
                ("q", &q),
                ("k", &k),
                ("v", &v),
                ("t", &t),
                ("d_output", &[1.0]),
            ];
            run(grad, &inputs)
        };
        let want = of(Operands::Packed);
        for how in [Operands::HeadsSecond, Operands::HeadsFirst] {
            for (i, (got, want)) in of(how).iter().zip(&want).enumerate() {
                close(got, want, &format!("{how:?}, {s} positions, output {i}"));
            }
        }
    }
}
