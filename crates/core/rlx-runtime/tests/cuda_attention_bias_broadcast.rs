// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CUDA reads an additive attention mask by strides instead of widening it to
//! `[B, H, Sq, Sk]`, and one K / V head for every query head: same rows as the
//! CPU, which widens the mask and is given the head repeated.

#![cfg(feature = "cuda")]

mod common;

use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

const B: usize = 2;
const H: usize = 4;
const D: usize = 64;

fn run(device: Device, kv_heads: usize, sq: usize, sk: usize, mask: [usize; 4]) -> Vec<f32> {
    let f = DType::F32;
    let val = |i: usize, w: f32| ((i as f32) * w).sin();
    let q: Vec<f32> = (0..B * H * sq * D).map(|i| val(i, 0.37)).collect();
    // The CPU gets the shared head written out once per query head.
    let stored = if device == Device::Cpu { H } else { kv_heads };
    let kv = |w: f32| -> Vec<f32> {
        let head = sk * D;
        (0..B * stored * head)
            .map(|i| {
                let (b, h, at) = (i / head / stored, i / head % stored, i % head);
                val((b * kv_heads + h % kv_heads) * head + at, w)
            })
            .collect()
    };
    let m: Vec<f32> = (0..mask.iter().product::<usize>())
        .map(|i| if i % 5 == 3 { -1e9 } else { val(i, 0.11) })
        .collect();
    let mut g = Graph::new("bias");
    let qi = g.input("q", Shape::new(&[B, H, sq, D], f));
    let ki = g.input("k", Shape::new(&[B, stored, sk, D], f));
    let vi = g.input("v", Shape::new(&[B, stored, sk, D], f));
    let mi = g.input("m", Shape::new(&mask, f));
    let op = Op::Attention {
        num_heads: H,
        head_dim: D,
        v_head_dim: None,
        mask_kind: MaskKind::Bias,
        score_scale: None,
        attn_logit_softcap: None,
    };
    let y = g.add_node(op, vec![qi, ki, vi, mi], Shape::new(&[B, H, sq, D], f));
    g.set_outputs(vec![y]);
    let (k, v) = (kv(0.23), kv(0.71));
    Session::new(device)
        .compile(g)
        .run(&[("q", &q), ("k", &k), ("v", &v), ("m", &m)])
        .remove(0)
}

#[test]
fn shared_masks_and_heads_match_cpu() {
    let _gpu = common::serialize_gpu();
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    for (sq, sk) in [(1, 7), (5, 40), (64, 64), (48, 200)] {
        for mask in [[1, 1], [B, 1], [1, H], [B, H]] {
            for kv_heads in [1, H] {
                let mask = [mask[0], mask[1], sq, sk];
                let want = run(Device::Cpu, kv_heads, sq, sk, mask);
                let got = run(Device::Cuda, kv_heads, sq, sk, mask);
                assert_eq!(want.len(), got.len());
                let worst = want.iter().zip(&got).fold(0f32, |a, (w, g)| {
                    let d = (w - g).abs();
                    if d.is_nan() { f32::INFINITY } else { a.max(d) }
                });
                assert!(
                    worst < 2e-3,
                    "mask {mask:?}, {kv_heads} K/V heads: off by {worst}"
                );
            }
        }
    }
}
