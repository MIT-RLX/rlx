// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Packed matmuls of a wide weight equal the host's: Q4_K, decoded inside the
//! multiply for any number of rows, and Q5_K / Q6_K, dequantized in several slices; with private and
//! with shared parameters.

#![cfg(feature = "cuda")]

mod common;

use rlx_gguf::GgmlType;
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

#[test]
fn wide_dequant_matmul_matches_host() {
    let _gpu = common::serialize_gpu();
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    // Two full slices of 32-column tiles and a ragged third.
    let k = 8192usize;
    let step = rlx_cuda::gguf_gpu::gguf_slice_rows(1, k, 1 << 20);
    let n = 2 * step + 37;
    let values: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * 0.37).sin() * (1.0 + ((i / k) % 7) as f32))
        .collect();
    for (scheme, ty) in [
        (QuantScheme::GgufQ4K, GgmlType::Q4K),
        (QuantScheme::GgufQ5K, GgmlType::Q5K),
        (QuantScheme::GgufQ6K, GgmlType::Q6K),
    ] {
        let packed = rlx_gguf::quantize(&values, ty).unwrap();
        let w = rlx_gguf::dequant_typed(ty, &packed, k * n, "w").unwrap();
        // One row, a few, and each tile size: full, part, and more than one.
        for m in [1usize, 3, 9, 27, 45, 100] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
            let want: Vec<f32> = (0..m * n)
                .map(|o| {
                    let (x, w) = (&x[o / n * k..][..k], &w[o % n * k..][..k]);
                    x.iter()
                        .zip(w)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum::<f64>() as f32
                })
                .collect();
            for shared in [false, true] {
                rlx_cuda::vmem::set_enabled_for_test(shared);
                let got = rlx_runtime::with_param_sharing_scope("wide-dequant", || {
                    let mut g = Graph::new("wide");
                    let xi = g.input("x", Shape::new(&[m, k], DType::F32));
                    let wi = g.param("w", Shape::new(&[packed.len()], DType::U8));
                    let y = g.add_node(
                        Op::DequantMatMul { scheme },
                        vec![xi, wi],
                        Shape::new(&[m, n], DType::F32),
                    );
                    g.set_outputs(vec![y]);
                    let mut c = Session::new(Device::Cuda).compile(g);
                    c.set_param_typed("w", &packed, DType::U8);
                    c.run(&[("x", &x)]).remove(0)
                });
                rlx_runtime::release_param_sharing_scope("wide-dequant");
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                let worst = want.iter().zip(&got).fold(0f32, |a, (w, g)| {
                    let d = (w - g).abs();
                    if d.is_nan() { f32::INFINITY } else { a.max(d) }
                });
                assert!(got.len() == want.len());
                assert!(
                    worst / scale < 1e-5,
                    "{scheme:?}, {m} rows, shared {shared}: off by {}",
                    worst / scale
                );
            }
        }
    }
}
