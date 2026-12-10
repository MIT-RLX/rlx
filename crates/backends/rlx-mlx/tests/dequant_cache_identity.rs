// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The process-wide MLX weight cache keys some entries by Param name so a
//! model's prefill / decode-bucket executables share one upload. A name alone
//! is not an identity: two live executables binding different bytes under the
//! same name, or a re-bind on one executable, used to run the first weights
//! seen (found by `exact_probe_mlx`). Covers the MLX-affine and GGUF Q8_0
//! native paths, interleaved runs of two live executables, and a re-bind.

use rlx_ir::exact_probe::{exact_int4_dequant_matmul_case, probe_dequant_matmul_graph};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{CompiledGraph, Device, Session};

fn skip() -> bool {
    rlx_ir::env::skip_unless_device("mlx", true, rlx_runtime::is_available(Device::Mlx))
}

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn assert_close(tag: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{tag}");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g as f64 - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{tag} [{i}]: {g} vs {w} (stale cached weights?)"
        );
    }
}

const M: usize = 2;
const K: usize = 64;
const N: usize = 8;

/// MLX affine 4-bit `x · w`: (graph, x, bound params, reference) for `seed`.
fn affine_case(seed: u64) -> (Graph, Vec<f32>, [(String, Vec<u8>); 3], Vec<f64>) {
    let c = exact_int4_dequant_matmul_case(M, K, N, 32, seed);
    let (w, s, b) = c.to_mlx_affine4_inputs();
    let scheme = QuantScheme::MlxAffine {
        bits: 4,
        group_size: 32,
    };
    let g = probe_dequant_matmul_graph(M, K, N, scheme, w.len(), K / 32).0;
    let params = [
        ("w".to_string(), w),
        ("s".to_string(), f32b(&s)),
        ("z".to_string(), f32b(&b)),
    ];
    (g, c.x, params, c.expected_matmul_mn)
}

fn bind(exe: &mut CompiledGraph, params: &[(String, Vec<u8>)]) {
    for (name, bytes) in params {
        let dt = if name == "w" { DType::U8 } else { DType::F32 };
        exe.set_param_typed(name, bytes, dt);
    }
}

#[test]
fn mlx_affine_same_param_name_different_weights() {
    if skip() {
        return;
    }
    let (g_a, x_a, p_a, want_a) = affine_case(7);
    let (g_b, x_b, p_b, want_b) = affine_case(17);
    let mut a = Session::new(Device::Mlx).compile(g_a);
    let mut b = Session::new(Device::Mlx).compile(g_b);
    bind(&mut a, &p_a);
    bind(&mut b, &p_b);
    // Interleave so each run follows the other executable's cache fill.
    for round in 0..2 {
        let out = a.run(&[("x", &x_a)]).remove(0);
        assert_close(&format!("affine A round {round}"), &out, &want_a);
        let out = b.run(&[("x", &x_b)]).remove(0);
        assert_close(&format!("affine B round {round}"), &out, &want_b);
    }
    // Re-bind A with B's weights: A must follow.
    bind(&mut a, &p_b);
    let out = a.run(&[("x", &x_b)]).remove(0);
    assert_close("affine A re-bound", &out, &want_b);
}

/// GGUF Q8_0 `[n, k]` blocks (f16 `d`, 32 × i8) with `d = 2^e` per row and
/// small codes, so the reference is exact.
fn q8_0_case(seed: i32) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::new();
    let mut w = vec![0f32; N * K];
    for j in 0..N {
        let e = (j as i32 + seed) % 3 - 1; // d ∈ {0.5, 1, 2}
        let d = 2f32.powi(e);
        let d_bits: u16 = ((15 + e) as u16) << 10; // f16 2^e
        for blk in 0..K / 32 {
            bytes.extend_from_slice(&d_bits.to_le_bytes());
            for t in 0..32 {
                let p = blk * 32 + t;
                let q = (((p * 7 + j * 3) as i32 + seed * 5) % 31 - 15) as i8;
                bytes.push(q as u8);
                w[j * K + p] = d * q as f32;
            }
        }
    }
    (bytes, w)
}

fn q8_0_graph(nbytes: usize) -> Graph {
    let mut g = Graph::new("q8_0_cache");
    let x = g.input("x", Shape::new(&[M, K], DType::F32));
    let w = g.param("w", Shape::new(&[nbytes], DType::U8));
    let y = g.dequant_matmul_packed(x, w, QuantScheme::GgufQ8_0, Shape::new(&[M, N], DType::F32));
    g.set_outputs(vec![y]);
    g
}

fn q8_0_reference(x: &[f32], w_nk: &[f32]) -> Vec<f64> {
    (0..M * N)
        .map(|ij| {
            let (i, j) = (ij / N, ij % N);
            (0..K)
                .map(|p| x[i * K + p] as f64 * w_nk[j * K + p] as f64)
                .sum()
        })
        .collect()
}

#[test]
fn gguf_q8_0_same_param_name_different_weights() {
    if skip() {
        return;
    }
    let x: Vec<f32> = (0..M * K).map(|i| ((i * 5) % 7) as f32 - 3.0).collect();
    let (bytes_a, w_a) = q8_0_case(0);
    let (bytes_b, w_b) = q8_0_case(1);
    let (want_a, want_b) = (q8_0_reference(&x, &w_a), q8_0_reference(&x, &w_b));
    let mut a = Session::new(Device::Mlx).compile(q8_0_graph(bytes_a.len()));
    let mut b = Session::new(Device::Mlx).compile(q8_0_graph(bytes_b.len()));
    a.set_param_typed("w", &bytes_a, DType::U8);
    b.set_param_typed("w", &bytes_b, DType::U8);
    for round in 0..2 {
        let out = a.run(&[("x", &x)]).remove(0);
        assert_close(&format!("q8_0 A round {round}"), &out, &want_a);
        let out = b.run(&[("x", &x)]).remove(0);
        assert_close(&format!("q8_0 B round {round}"), &out, &want_b);
    }
    a.set_param_typed("w", &bytes_b, DType::U8);
    let out = a.run(&[("x", &x)]).remove(0);
    assert_close("q8_0 A re-bound", &out, &want_b);
}
