// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `AttentionBackward` on wgpu == CPU for the rank-3 `[B, S, H·D]` layout with
//! several heads — the layout `attention_` builders emit and autodiff
//! differentiates. The lowering used to read it as head-folded
//! `[B·H, S, D]` (batch = B / H, i.e. 0 for B = 1), so every multi-head ViT
//! gradient came back wrong on wgpu while one head happened to be right.

use rlx_ir::op::{AttentionBwdWrt, MaskKind};
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

fn build(b: usize, s: usize, nh: usize, dh: usize, wrt: AttentionBwdWrt) -> Graph {
    let f = DType::F32;
    let shape = Shape::new(&[b, s, nh * dh], f);
    let mut g = Graph::new("attention_backward_multihead");
    let q = g.input("q", shape.clone());
    let k = g.input("k", shape.clone());
    let v = g.input("v", shape.clone());
    let dy = g.input("dy", shape.clone());
    let d = g.add_node(
        Op::AttentionBackward {
            num_heads: nh,
            head_dim: dh,
            mask_kind: MaskKind::None,
            wrt,
        },
        vec![q, k, v, dy],
        shape,
    );
    g.set_outputs(vec![d]);
    g
}

#[test]
fn wgpu_multihead_attention_backward_matches_cpu() {
    if rlx_ir::env::skip_unless_device("wgpu", true, rlx_runtime::is_available(Device::Gpu)) {
        eprintln!("skip: wgpu unavailable");
        return;
    }
    for (b, s, nh, dh) in [(1, 16, 2, 16), (1, 50, 6, 64), (2, 33, 4, 32), (1, 8, 1, 8)] {
        let n = b * s * nh * dh;
        let wave = |k: f32| (0..n).map(|i| ((i as f32) * k).sin()).collect::<Vec<f32>>();
        let (q, k, v, dy) = (wave(0.017), wave(0.013), wave(0.011), wave(0.019));
        let feeds = [("q", &q[..]), ("k", &k[..]), ("v", &v[..]), ("dy", &dy[..])];
        for wrt in [
            AttentionBwdWrt::Query,
            AttentionBwdWrt::Key,
            AttentionBwdWrt::Value,
        ] {
            let cpu = Session::new(Device::Cpu)
                .compile(build(b, s, nh, dh, wrt))
                .run(&feeds)
                .remove(0);
            let gpu = Session::new(Device::Gpu)
                .compile(build(b, s, nh, dh, wrt))
                .run(&feeds)
                .remove(0);
            let scale = cpu.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let diff = cpu
                .iter()
                .zip(&gpu)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff <= 1e-4 * scale.max(1e-6),
                "b={b} s={s} heads={nh} dh={dh} {wrt:?}: max|cpu−wgpu| {diff} of {scale}"
            );
        }
    }
}
