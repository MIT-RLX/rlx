// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Attention with a `MaskKind::Bias` mask that broadcasts over heads or batch
//! (`[B, 1, S, S]`, `[1, 1, S, S]`, `[S, S]`): forward and gradients must equal
//! the same bias materialized as `[B, H, S, S]`.
//!
//! The CPU and Metal kernels index the bias at `((b · H + h) · S + q) · S + k`
//! with no strides, so a head-shared window or padding bias once gave every
//! head above 0 another row's bias, or bytes past the end of the tensor.
//! `legalize_custom_attention_mask` now widens such a bias first.
//!
//!   cargo test -p rlx-runtime --features metal --test attention_bias_broadcast

#![cfg(feature = "cpu")]

mod common;

use rlx_autodiff::grad_with_loss;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session, is_available};

const B: usize = 3;
const H: usize = 2;
const S: usize = 5;
const D: usize = 4;

#[allow(clippy::vec_init_then_push)]
fn devices() -> Vec<Device> {
    let mut v = vec![Device::Cpu];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    v.push(Device::Metal);
    #[cfg(feature = "cuda")]
    v.push(Device::Cuda);
    v.retain(|&d| is_available(d));
    v
}

fn graph(bias_dims: &[usize]) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("attn_bias_broadcast");
    let q = g.input("q", Shape::new(&[B, S, H * D], f));
    let k = g.input("k", Shape::new(&[B, S, H * D], f));
    let v = g.input("v", Shape::new(&[B, S, H * D], f));
    let bias = g.input("bias", Shape::new(bias_dims, f));
    let y = g.add_node(
        rlx_ir::Op::Attention {
            num_heads: H,
            head_dim: D,
            v_head_dim: None,
            mask_kind: MaskKind::Bias,
            score_scale: None,
            attn_logit_softcap: None,
        },
        vec![q, k, v, bias],
        Shape::new(&[B, S, H * D], f),
    );
    g.set_outputs(vec![y]);
    grad_with_loss(&g, &[q, k, v])
}

/// `bias` (right-aligned against `[B, H, S, S]`) materialized in full.
fn widen(bias: &[f32], dims: &[usize]) -> Vec<f32> {
    let mut four = [1usize; 4];
    four[4 - dims.len()..].copy_from_slice(dims);
    let mut out = Vec::with_capacity(B * H * S * S);
    for b in 0..B {
        for h in 0..H {
            for i in 0..S * S {
                let (bb, hh) = (b % four[0], h % four[1]);
                out.push(bias[(bb * four[1] + hh) * S * S + i]);
            }
        }
    }
    out
}

#[test]
fn broadcast_bias_matches_the_materialized_bias() {
    let _gpu = common::serialize_gpu();
    let n = B * S * H * D;
    let x: Vec<Vec<f32>> = (0..3)
        .map(|t| {
            (0..n)
                .map(|i| ((i * (t + 3)) as f32 * 0.13).sin())
                .collect()
        })
        .collect();
    let dy: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).cos()).collect();
    for dims in [
        vec![B, 1, S, S],
        vec![1, 1, S, S],
        vec![1, H, S, S],
        vec![S, S],
    ] {
        let len: usize = dims.iter().product();
        // A band (−1e4 outside) plus a per-entry shift, different per slot.
        let bias: Vec<f32> = (0..len)
            .map(|i| {
                let (qi, ki) = ((i / S) % S, i % S);
                if qi.abs_diff(ki) > 1 + (i / (S * S)) % 3 {
                    -1e4
                } else {
                    (i as f32 * 0.37).sin()
                }
            })
            .collect();
        let full = widen(&bias, &dims);
        let feeds = |b: &[f32]| -> Vec<Vec<f32>> {
            Session::new(Device::Cpu)
                .compile(graph(&[B, H, S, S]))
                .run(&[
                    ("q", &x[0]),
                    ("k", &x[1]),
                    ("v", &x[2]),
                    ("bias", b),
                    ("d_output", &dy),
                ])
        };
        let want = feeds(&full);
        for dev in devices() {
            let got = Session::new(dev).compile(graph(&dims)).run(&[
                ("q", &x[0]),
                ("k", &x[1]),
                ("v", &x[2]),
                ("bias", &bias),
                ("d_output", &dy),
            ]);
            // [y, dq, dk, dv]
            for (o, (g, w)) in got.iter().zip(&want).enumerate() {
                let err = g
                    .iter()
                    .zip(w)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err < 1e-4,
                    "{dev:?} bias {dims:?} output {o}: max error {err:.3e}"
                );
            }
        }
    }
}
