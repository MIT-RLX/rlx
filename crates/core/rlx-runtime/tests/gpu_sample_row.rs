// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The block-per-row `sample_row` (rlx-cuda, rlx-wgpu) picks the same tokens
//! as the thread-per-row `sample` it replaces (`RLX_CUDA_SAMPLE_SERIAL=1`,
//! `RLX_WGPU_SAMPLE_SERIAL=1`) on each backend: greedy,
//! top-k, top-p, both, over small and vocabulary-sized rows and batches.
//! The kept set is found by binary search instead of one pick per pass, so
//! this checks that the two agree on which tokens survive and on the draw.

#![cfg(any(feature = "cuda", feature = "gpu"))]

use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

mod common;

fn run(
    device: Device,
    b: usize,
    v: usize,
    k: usize,
    p: f32,
    temp: f32,
    seed: u64,
    logits: &[f32],
) -> Vec<f32> {
    let mut g = Graph::new("sample");
    let l = g.input("l", Shape::new(&[b, v], DType::F32));
    let y = g.sample(l, k, p, temp, seed, Shape::new(&[b], DType::F32));
    g.set_outputs(vec![y]);
    Session::new(device)
        .compile(g)
        .run(&[("l", logits)])
        .pop()
        .unwrap()
}

#[test]
fn sample_row_matches_serial_kernel() {
    let _gpu = common::serialize_gpu();
    let backends: Vec<(Device, &str)> = [
        (Device::Cuda, "cuda", "RLX_CUDA_SAMPLE_SERIAL"),
        (Device::Gpu, "gpu", "RLX_WGPU_SAMPLE_SERIAL"),
    ]
    .into_iter()
    .filter(|&(d, label, _)| !common::skip_unless_available(d, label))
    .map(|(d, _, var)| (d, var))
    .collect();
    // (batch, vocab, top_k, top_p, temperature, seed)
    let cases = [
        (4usize, 256usize, 0usize, 1.0f32, 0.0f32, 0u64),
        (3, 1024, 1, 1.0, 1.0, 42),
        (2, 32000, 40, 1.0, 0.8, 7),
        (2, 4096, 0, 0.9, 1.0, 123),
        (5, 8192, 50, 0.95, 0.7, 999),
        (1, 151936, 50, 1.0, 0.8, 3),
        (2, 151936, 0, 0.5, 1.0, 11),
        (3, 50000, 200, 0.8, 1.2, 5),
    ];
    for (b, v, k, p, temp, seed) in cases {
        // Smooth logits for the small cases, a near-flat tail for the
        // vocabulary-sized ones (so top-p keeps many tokens), with ties.
        let logits: Vec<f32> = (0..b * v)
            .map(|i| {
                let r = (i % v) as f32;
                if v > 20000 {
                    ((i % 97) as f32 * 0.05) + if i % v < 30 { 4.0 } else { 0.0 }
                } else {
                    (r * 0.37).sin() * 3.0 + (i / v) as f32 * 0.1
                }
            })
            .collect();
        for &(device, var) in &backends {
            rlx_ir::env::set(var, "1");
            let serial = run(device, b, v, k, p, temp, seed, &logits);
            rlx_ir::env::unset(var);
            let row = run(device, b, v, k, p, temp, seed, &logits);
            assert_eq!(
                row, serial,
                "{device:?} b {b} v {v} k {k} p {p} t {temp}: sample_row {row:?} vs serial {serial:?}"
            );
        }
    }
}
