// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An `m > 1` GGUF matmul that runs a fused Metal GEMM (Q4_K / Q5_K / Q6_K /
//! Q8_0 up to the fused cap) reads the packed weight, so its executable
//! reserves no `k · n` f32 dequant scratch — and still computes what the CPU
//! computes. A scheme with no fused GEMM (Q3_K) keeps its scratch; above the
//! fused cap the dequant→MPS GEMM runs in row tiles within
//! `RLX_METAL_DEQUANT_TILE_BYTES`, so its scratch is one tile.

#![cfg(all(feature = "metal", target_os = "macos"))]

use rlx_gguf::GgmlType;
use rlx_ir::quant::QuantScheme;
use rlx_ir::*;
use rlx_runtime::{Device, Session};

mod common;

const K: usize = 1024;
const N: usize = 4096;

fn run(device: Device, ty: GgmlType, packed: &[u8], x: &[f32]) -> (Vec<f32>, usize) {
    let m = x.len() / K;
    let scheme = match ty {
        GgmlType::BF16 => QuantScheme::GgufBF16,
        _ => rlx_gguf::quant_scheme(ty).unwrap(),
    };
    let mut g = Graph::new("gguf_prefill");
    let xi = g.input("x", Shape::new(&[m, K], DType::F32));
    let w = g.param("w", Shape::new(&[packed.len()], DType::U8));
    let y = g.add_node(
        Op::DequantMatMul { scheme },
        vec![xi, w],
        Shape::new(&[m, N], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut exec = Session::new(device).compile(g);
    exec.set_param_typed("w", packed, DType::U8);
    let out = exec.run(&[("x", x)]).remove(0);
    let arena = exec.memory_stats().map_or(0, |s| s.arena_bytes);
    (out, arena)
}

fn weights() -> Vec<f32> {
    (0..N * K)
        .map(|i| ((i * 2_654_435_761usize) % 2001) as f32 / 1000.0 - 1.0)
        .collect()
}

fn acts(m: usize) -> Vec<f32> {
    (0..m * K)
        .map(|i| ((i * 40_503usize) % 997) as f32 / 997.0 - 0.5)
        .collect()
}

fn check(ty: GgmlType, got: &[f32], want: &[f32]) {
    let err = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
    assert!(err <= 1e-4 * scale, "{ty:?}: max |Δ| {err} of {scale}");
}

#[test]
fn fused_prefill_gemm_reserves_no_f32_scratch() {
    let _gpu = common::serialize_gpu();
    let w = weights();
    let x = acts(64);
    let slab = K * N * 4;
    for (ty, fused) in [
        (GgmlType::Q4K, true),
        (GgmlType::Q5K, true),
        (GgmlType::Q6K, true),
        (GgmlType::Q8_0, true),
        (GgmlType::Q3K, false),
    ] {
        let packed = rlx_gguf::quantize(&w, ty).unwrap();
        let (want, _) = run(Device::Cpu, ty, &packed, &x);
        let (got, arena) = run(Device::Metal, ty, &packed, &x);
        check(ty, &got, &want);
        if fused {
            assert!(
                arena < slab,
                "{ty:?}: arena {arena} holds a {slab} B f32 slab"
            );
        } else {
            assert!(
                arena >= slab,
                "{ty:?}: arena {arena} lost its {slab} B scratch"
            );
        }
    }
}

#[test]
fn dequant_gemm_runs_in_row_tiles() {
    let _gpu = common::serialize_gpu();
    // 1 MiB of f32 = 256 rows of k = 1024: 16 tiles, each MPS GEMM writing
    // its columns of the [128, 4096] result.
    let _tile = rlx_ir::env::scoped("RLX_METAL_DEQUANT_TILE_BYTES", (1u64 << 20).to_string());
    let w = weights();
    let x = acts(128); // above the fused GEMMs' default cap of 96
    let slab = K * N * 4;
    for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q3K, GgmlType::BF16] {
        let packed = rlx_gguf::quantize(&w, ty).unwrap();
        let (want, _) = run(Device::Cpu, ty, &packed, &x);
        let (got, arena) = run(Device::Metal, ty, &packed, &x);
        check(ty, &got, &want);
        assert!(
            arena < slab,
            "{ty:?}: arena {arena} holds a {slab} B f32 slab"
        );
    }
}
