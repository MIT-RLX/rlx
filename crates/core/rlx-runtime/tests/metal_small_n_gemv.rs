// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Narrow f32 products (`n < 64`, a few rows) run on Metal with one
//! threadgroup per output (`blas::small_n_gemv`) rather than MPS or the
//! tiled sgemm. Checks them
//! against a host reference at the shapes looped / MoE decoders produce,
//! including the `m > 4` row groups and a partial last group.
#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use common::GpuTestGuard;
use rlx_ir::*;
use rlx_runtime::{Device, Session};

#[test]
fn small_n_matmul_metal_matches_reference() {
    let _gpu_guard = GpuTestGuard::acquire(Device::Metal);
    let k = 2304;
    for (m, n) in [
        (1, 1),
        (1, 24),
        (1, 63),
        (2, 4),
        (3, 1),
        (5, 1),
        (7, 3),
        (16, 32),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.013).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.029).cos() * 0.1).collect();
        let mut want = vec![0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                want[r * n + c] = (0..k)
                    .map(|i| a[r * k + i] as f64 * b[i * n + c] as f64)
                    .sum();
            }
        }

        let mut g = Graph::new("small_n_matmul");
        let x = g.input("a", Shape::new(&[m, k], DType::F32));
        let w = g.param("b", Shape::new(&[k, n], DType::F32));
        let y = g.add_node(Op::MatMul, vec![x, w], Shape::new(&[m, n], DType::F32));
        g.set_outputs(vec![y]);
        let mut compiled = Session::new(Device::Metal).compile(g);
        compiled.set_param("b", &b);
        let got = compiled.run(&[("a", a.as_slice())]).pop().unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let err = (*g as f64 - w).abs() / w.abs().max(1.0);
            assert!(err < 1e-5, "m={m} n={n} [{i}]: metal {g} vs reference {w}");
        }
    }
}
