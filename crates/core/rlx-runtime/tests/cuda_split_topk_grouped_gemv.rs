// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CUDA split-N top-k (`k = 16`) and the grouped small-m GGUF GEMV
//! (`dequant_matmul_gguf_gemv_rows_id`), against host references:
//!
//! - the split top-k candidate scratch is per executable, so two executables
//!   run from two threads never see each other's candidates;
//! - an expert slab that is not a whole number of 4-byte words (Q8_0 rows are
//!   34 B) decodes from the right byte, matching the host-sorted path (m > 128);
//! - a row routed to an expert outside the bank comes back as zeros, not the
//!   previous run's values.

#![cfg(feature = "cuda")]

mod common;

use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

fn missing() -> bool {
    rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available())
}

fn lcg(n: usize, seed: u64, distinct: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % distinct) as f32 * 0.25 - 3.0
        })
        .collect()
}

fn topk_reference(x: &[f32], cols: usize, k: usize) -> Vec<f32> {
    x.chunks_exact(cols)
        .flat_map(|row| {
            let mut idx: Vec<usize> = (0..cols).collect();
            idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            idx.into_iter().take(k).map(|i| i as f32)
        })
        .collect()
}

fn topk_graph(rows: usize, cols: usize, k: usize) -> Graph {
    let mut g = Graph::new("topk");
    let x = g.input("x", Shape::new(&[rows, cols], DType::F32));
    let y = g.add_node(Op::TopK { k }, vec![x], Shape::new(&[rows, k], DType::F32));
    g.set_outputs(vec![y]);
    g
}

#[test]
fn split_topk_matches_reference() {
    let _gpu = common::serialize_gpu();
    if missing() {
        return;
    }
    for &(rows, cols, distinct) in &[
        (1usize, 4096usize, 1u64 << 20),
        (3, 4097, 1 << 20),
        (2, 151_936, 1 << 20),
        (4, 5000, 7),        // heavy ties
        (512, 4096, 64),     // most rows the split form covers
        (513, 4096, 64),     // single-block kernel
        (2, 64 * 16 + 1, 1), // all tied
    ] {
        let x = lcg(rows * cols, rows as u64 * 31 + cols as u64, distinct);
        let got = Session::new(Device::Cuda)
            .compile(topk_graph(rows, cols, 16))
            .run(&[("x", &x)])
            .remove(0);
        assert_eq!(got, topk_reference(&x, cols, 16), "rows={rows} cols={cols}");
    }
}

/// Two executables on two threads. With one process-wide scratch, 5–7% of
/// runs returned the other thread's top-k.
#[test]
fn split_topk_concurrent_executables() {
    let _gpu = common::serialize_gpu();
    if missing() {
        return;
    }
    let (rows, cols) = (64usize, 32_768usize);
    let threads: Vec<_> = (0..2u64)
        .map(|t| {
            std::thread::spawn(move || {
                let x = lcg(rows * cols, 1000 + t, 1 << 22);
                let want = topk_reference(&x, cols, 16);
                let mut exe = Session::new(Device::Cuda).compile(topk_graph(rows, cols, 16));
                (0..200)
                    .filter(|_| exe.run(&[("x", &x)]).remove(0) != want)
                    .count()
            })
        })
        .collect();
    let wrong: Vec<usize> = threads.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(wrong.iter().all(|&w| w == 0), "{wrong:?} of 200 runs wrong");
}

fn ggml(s: QuantScheme) -> rlx_gguf::GgmlType {
    match s {
        QuantScheme::GgufQ4K => rlx_gguf::GgmlType::Q4K,
        QuantScheme::GgufQ6K => rlx_gguf::GgmlType::Q6K,
        QuantScheme::GgufQ8_0 => rlx_gguf::GgmlType::Q8_0,
        QuantScheme::GgufNVFP4 => rlx_gguf::GgmlType::NVFP4,
        o => panic!("no ggml type for {o:?}"),
    }
}

fn grouped_exe(
    bank: &[u8],
    m: usize,
    k: usize,
    n: usize,
    s: QuantScheme,
) -> rlx_runtime::CompiledGraph {
    let mut g = Graph::new("grouped");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let e = g.input("e", Shape::new(&[m], DType::F32));
    let w = g.param("w", Shape::new(&[bank.len()], DType::U8));
    let y = g.dequant_grouped_matmul_packed(x, w, e, s, Shape::new(&[m, n], DType::F32));
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Cuda).compile(g);
    c.set_param_typed("w", bank, DType::U8);
    c
}

/// Relative max |Δ| of the CUDA grouped matmul against the host decode.
fn grouped_rel_err(s: QuantScheme, m: usize, k: usize, n: usize, experts: usize) -> f32 {
    let w: Vec<f32> = (0..experts * n * k)
        .map(|i| ((i as f32) * 0.37).sin() * (1.0 + ((i / 16) % 5) as f32))
        .collect();
    let bank = rlx_gguf::quantize(&w, ggml(s)).unwrap();
    let wd = rlx_gguf::dequant_typed(ggml(s), &bank, experts * n * k, "w").unwrap();
    let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.013).sin()).collect();
    let idx: Vec<f32> = (0..m).map(|r| ((r * 3 + 1) % experts) as f32).collect();
    let got = grouped_exe(&bank, m, k, n, s)
        .run(&[("x", &x), ("e", &idx)])
        .remove(0);
    let want: Vec<f32> = (0..m * n)
        .map(|o| {
            let (r, c) = (o / n, o % n);
            let e = idx[r] as usize;
            (0..k).map(|j| x[r * k + j] * wd[(e * n + c) * k + j]).sum()
        })
        .collect();
    let scale = want.iter().fold(1e-6f32, |a, v| a.max(v.abs()));
    want.iter()
        .zip(&got)
        .fold(0f32, |a, (p, q)| a.max((p - q).abs()))
        / scale
}

#[test]
fn grouped_small_m_matches_host() {
    let _gpu = common::serialize_gpu();
    if missing() {
        return;
    }
    let mut bad = Vec::new();
    for s in [
        QuantScheme::GgufQ4K,
        QuantScheme::GgufQ6K,
        QuantScheme::GgufQ8_0,
        QuantScheme::GgufNVFP4,
    ] {
        for m in [1usize, 5, 16, 17, 64, 128, 129] {
            let rel = grouped_rel_err(s, m, 512, 72, 4);
            if rel.is_nan() || rel >= 1e-4 {
                bad.push((s, m, rel));
            }
        }
    }
    assert!(bad.is_empty(), "grouped small-m mismatch: {bad:?}");
}

/// Q8_0, k = 32, n = 3: each expert slab is 102 B (≡ 2 mod 4), so experts
/// past the first start mid-word. m = 4 is the small-m GEMV, m = 129 the
/// host-sorted path.
#[test]
fn grouped_odd_slab_bytes() {
    let _gpu = common::serialize_gpu();
    if missing() {
        return;
    }
    for m in [4usize, 129] {
        let rel = grouped_rel_err(QuantScheme::GgufQ8_0, m, 32, 3, 3);
        assert!(rel < 1e-4, "m={m}: odd-slab Q8_0 relative |Δ| {rel}");
    }
}

/// A row routed to an expert outside the bank on the small-m path: the same
/// executable first runs it with a valid expert, so stale output would show.
#[test]
fn grouped_small_m_out_of_range_expert_row_is_zero() {
    let _gpu = common::serialize_gpu();
    if missing() {
        return;
    }
    let (m, k, n, experts) = (4usize, 256usize, 8usize, 2usize);
    let w: Vec<f32> = (0..experts * n * k)
        .map(|i| ((i as f32) * 0.1).cos())
        .collect();
    let bank = rlx_gguf::quantize(&w, rlx_gguf::GgmlType::Q8_0).unwrap();
    let mut exe = grouped_exe(&bank, m, k, n, QuantScheme::GgufQ8_0);
    let x = vec![1.0f32; m * k];
    let valid: Vec<f32> = (0..m).map(|r| (r % experts) as f32).collect();
    let first = exe.run(&[("x", &x), ("e", &valid)]).remove(0);
    assert!(first[..n].iter().any(|v| *v != 0.0));
    for bad in [experts as f32, -1.0] {
        let mut idx = valid.clone();
        idx[0] = bad;
        let out = exe.run(&[("x", &x), ("e", &idx)]).remove(0);
        assert_eq!(&out[..n], &vec![0.0f32; n][..], "expert {bad}");
        assert_eq!(&out[n..], &first[n..], "expert {bad}: other rows");
    }
}
