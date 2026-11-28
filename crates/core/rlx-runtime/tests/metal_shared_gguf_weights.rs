// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GGUF-packed weights shared by two Metal executables of one
//! `with_param_sharing_scope` (a prefill shape and a decode shape): the
//! weights go to the shared weight buffer — one copy, not an arena copy per
//! executable — and the encoders read them there. Dense Q8_0 (GEMV at m = 1,
//! generic dequant at m = 4) and expert banks in Q8_0 (per-row GEMV), NVFP4
//! and Q5_K (generic grouped dequant), against the host decode.

use rlx_ir::quant::QuantScheme;
use rlx_ir::*;
use rlx_runtime::{Device, Session};

mod common;

fn ggml(s: QuantScheme) -> rlx_gguf::GgmlType {
    use rlx_gguf::GgmlType as T;
    [
        T::Q8_0,
        T::NVFP4,
        T::Q2K,
        T::Q3K,
        T::Q4K,
        T::Q5K,
        T::Q6K,
        T::Q4_0,
        T::Q4_1,
        T::IQ4NL,
        T::IQ4XS,
        T::IQ3XXS,
        T::IQ3S,
        T::IQ2XXS,
        T::IQ2XS,
        T::IQ2S,
        T::IQ1S,
        T::IQ1M,
    ]
    .into_iter()
    .find(|&t| rlx_gguf::quant_scheme(t) == Some(s))
    .unwrap_or_else(|| panic!("no ggml type for {s:?}"))
}

fn weights(rows: usize, k: usize) -> Vec<f32> {
    (0..rows * k)
        .map(|i| ((i as f32) * 0.37).sin() * (1.0 + ((i / 32) % 5) as f32))
        .collect()
}

/// `x [m, k] · Wᵀ` (dense) and the routed expert matmul, one graph.
fn graph(
    m: usize,
    k: usize,
    n: usize,
    dense: (QuantScheme, usize),
    bank: (QuantScheme, usize),
) -> Graph {
    let mut g = Graph::new("shared_gguf");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let e = g.input("e", Shape::new(&[m], DType::F32));
    let wd = g.param("wd", Shape::new(&[dense.1], DType::U8));
    let wb = g.param("wb", Shape::new(&[bank.1], DType::U8));
    let yd = g.add_node(
        Op::DequantMatMul { scheme: dense.0 },
        vec![x, wd],
        Shape::new(&[m, n], DType::F32),
    );
    let yb = g.dequant_grouped_matmul_packed(x, wb, e, bank.0, Shape::new(&[m, n], DType::F32));
    g.set_outputs(vec![yd, yb]);
    g
}

fn check(dense_s: QuantScheme, bank_s: QuantScheme) {
    let _gpu = common::serialize_gpu();
    if common::skip_unless(Device::Metal) {
        return;
    }
    // The split normally waits for 512 MB of shareable weights.
    rlx_ir::env::set("RLX_METAL_WEIGHT_SPLIT_MIN", "1");
    // ≥ 256 KiB each, so both go to the weight buffer under a scope.
    let (k, n, experts) = (1024usize, 2048usize, 4usize);
    let dense = rlx_gguf::quantize(&weights(n, k), ggml(dense_s)).unwrap();
    let bank = rlx_gguf::quantize(&weights(experts * n, k), ggml(bank_s)).unwrap();
    let wd = rlx_gguf::dequant_typed(ggml(dense_s), &dense, n * k, "wd").unwrap();
    let wb = rlx_gguf::dequant_typed(ggml(bank_s), &bank, experts * n * k, "wb").unwrap();
    let scope = format!("metal-shared-gguf-{dense_s:?}-{bank_s:?}");
    let mut exes = Vec::new();
    for (i, m) in [4usize, 1].into_iter().enumerate() {
        let g = graph(m, k, n, (dense_s, dense.len()), (bank_s, bank.len()));
        let mut c = rlx_runtime::with_param_sharing_scope(&scope, || {
            Session::new(Device::Metal).compile(g)
        });
        for (name, bytes) in [("wd", &dense), ("wb", &bank)] {
            let present = c.param_already_set(name);
            assert_eq!(present, i > 0, "m={m}: param_already_set({name})");
            if !present {
                c.set_param_typed(name, bytes, DType::U8);
            }
        }
        let stats = c.memory_stats().expect("Metal reports memory stats");
        assert!(
            stats.weight_buffer_bytes >= dense.len() + bank.len(),
            "m={m}: packed weights not in the weight buffer: {stats:?}"
        );
        if i > 0 {
            assert!(
                stats.shared_weight_params >= 2,
                "m={m}: weights not shared: {stats:?}"
            );
        }
        exes.push((m, c));
    }
    for (m, c) in &mut exes {
        let m = *m;
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
        let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % experts) as f32).collect();
        let outs = c.run(&[("x", &x), ("e", &idx)]);
        let want_d: Vec<f32> = (0..m * n)
            .map(|o| (0..k).map(|j| x[o / n * k + j] * wd[o % n * k + j]).sum())
            .collect();
        let want_b: Vec<f32> = (0..m * n)
            .map(|o| {
                let (r, col) = (o / n, o % n);
                let e = idx[r] as usize;
                (0..k)
                    .map(|j| x[r * k + j] * wb[(e * n + col) * k + j])
                    .sum()
            })
            .collect();
        for (what, want, got) in [("dense", &want_d, &outs[0]), ("bank", &want_b, &outs[1])] {
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let worst = want
                .iter()
                .zip(got)
                .fold(0f32, |a, (p, q)| a.max((p - q).abs()));
            assert!(
                worst / scale < 1e-4,
                "{dense_s:?}/{bank_s:?} m={m} {what}: relative |Δ| {}",
                worst / scale
            );
        }
    }
}

#[test]
fn q8_0_dense_and_q8_0_bank_shared() {
    check(QuantScheme::GgufQ8_0, QuantScheme::GgufQ8_0);
}

#[test]
fn nvfp4_bank_shared() {
    check(QuantScheme::GgufQ8_0, QuantScheme::GgufNVFP4);
}

#[test]
fn q5_k_bank_shared() {
    check(QuantScheme::GgufQ8_0, QuantScheme::GgufQ5K);
}

/// Every dense scheme whose kernels read `bind_gguf_weight`'s buffer, at
/// m = 1 (its GEMV) and m = 4 (its GEMM or the generic dequant).
#[test]
fn every_k_quant_and_iq_dense_shared() {
    use QuantScheme as Q;
    for s in [
        Q::GgufQ2K,
        Q::GgufQ3K,
        Q::GgufQ4K,
        Q::GgufQ5K,
        Q::GgufQ6K,
        Q::GgufQ4_0,
        Q::GgufQ4_1,
        Q::GgufIQ4NL,
        Q::GgufIQ4XS,
        Q::GgufIQ3XXS,
        Q::GgufIQ3S,
        Q::GgufIQ2XXS,
        Q::GgufIQ2XS,
        Q::GgufIQ2S,
        Q::GgufIQ1S,
        Q::GgufIQ1M,
    ] {
        check(s, Q::GgufQ8_0);
    }
}
