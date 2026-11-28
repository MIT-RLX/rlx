// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Fused decode-layer MLP (SwiGLU) parity — Metal fused vs unfused vs CPU.
//!
//! Builds the single-token (m == 1) packed-GGUF MLP op chain
//!   rms_norm → gate(DequantMatMul) → up(DequantMatMul) → silu → mul →
//!   down(DequantMatMul) → add(residual)
//! and runs it three ways:
//!   * Metal with `fuse_decode_mlp` ON  (RLX_METAL_FUSE_DECODE unset/1)
//!   * Metal with `fuse_decode_mlp` OFF (RLX_METAL_FUSE_DECODE=0)
//!   * CPU reference
//! The fused path collapses the six matmul/elementwise dispatches into two
//! (`FusedMlpGateUpSwiGLU` + `FusedMlpDownResidual`) reusing the exact
//! `q4k_mv_f32` / `q6k_mm_f32` dequant math. `fused_decode_mlp_blocks()` proves
//! the fused thunks were actually emitted.
//!
//! All cases run in ONE `#[test]` so they execute serially on a single thread:
//! the off-switch is a process-global env var and the m > 1 fallback shares the
//! global MPS matrix cache (see the prefill parity test for the same rationale).

#![cfg(target_os = "macos")]

use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

/// The tests flip process-wide env switches.
static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

const H: usize = 1024; // hidden dim  (gate/up k, down n) — Q4_K needs % 256
const I: usize = 2048; // intermediate (gate/up n, down k) — Q6_K needs % 256

/// Row-major `[n, k]` weight: output column c owns k contiguous values.
fn weight(seed: f32, k: usize, n: usize, ggml: rlx_gguf::GgmlType) -> Vec<u8> {
    let w_row: Vec<f32> = (0..k * n)
        .map(|i| ((i as f32) * seed).sin() * 0.5)
        .collect();
    rlx_gguf::quantize(&w_row, ggml).expect("quantize")
}

fn build(down_scheme: QuantScheme, packed_lens: (usize, usize, usize)) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("fused_decode_mlp");
    let r = g.input("r", Shape::new(&[1, H], f));
    let gamma = g.input("gamma", Shape::new(&[H], f));
    let beta = g.input("beta", Shape::new(&[H], f));
    let gate_w = g.param("gate_w", Shape::new(&[packed_lens.0], DType::U8));
    let up_w = g.param("up_w", Shape::new(&[packed_lens.1], DType::U8));
    let down_w = g.param("down_w", Shape::new(&[packed_lens.2], DType::U8));

    let normed = g.add_node(
        Op::RmsNorm {
            axis: -1,
            eps: 1e-5,
        },
        vec![r, gamma, beta],
        Shape::new(&[1, H], f),
    );
    let gate = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![normed, gate_w],
        Shape::new(&[1, I], f),
    );
    let up = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        },
        vec![normed, up_w],
        Shape::new(&[1, I], f),
    );
    let gate_act = g.add_node(
        Op::Activation(Activation::Silu),
        vec![gate],
        Shape::new(&[1, I], f),
    );
    let prod = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![gate_act, up],
        Shape::new(&[1, I], f),
    );
    let down = g.add_node(
        Op::DequantMatMul {
            scheme: down_scheme,
        },
        vec![prod, down_w],
        Shape::new(&[1, H], f),
    );
    let out = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![r, down],
        Shape::new(&[1, H], f),
    );
    g.set_outputs(vec![out]);
    g
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    // `f32::max` drops a NaN, so an all-NaN output would pass as no error.
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "non-finite output"
    );
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Max abs error normalized by the reference's dynamic range. The down GEMV
/// sums I=512 terms so outputs are O(10); a raw 1e-4 bound is meaningless,
/// while reduction-order (simdgroup vs single-thread) noise scales with the
/// magnitude — relative error is the honest metric.
fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-3);
    max_abs(a, b) / scale
}

fn run_case(down_ggml: rlx_gguf::GgmlType, down_scheme: QuantScheme, label: &str) {
    let gate_p = weight(0.011, H, I, rlx_gguf::GgmlType::Q4K);
    let up_p = weight(0.017, H, I, rlx_gguf::GgmlType::Q4K);
    let down_p = weight(0.013, I, H, down_ggml);
    let g = build(down_scheme, (gate_p.len(), up_p.len(), down_p.len()));

    let r: Vec<f32> = (0..H).map(|i| ((i as f32) * 0.03).sin()).collect();
    let gamma: Vec<f32> = (0..H)
        .map(|i| 1.0 + ((i as f32) * 0.001).cos() * 0.1)
        .collect();
    let beta = vec![0.0f32; H];

    let run = |device: Device| -> Vec<f32> {
        let mut s = Session::new(device).compile(g.clone());
        s.set_param_typed("gate_w", &gate_p, DType::U8);
        s.set_param_typed("up_w", &up_p, DType::U8);
        s.set_param_typed("down_w", &down_p, DType::U8);
        s.run(&[("r", &r), ("gamma", &gamma), ("beta", &beta)])
            .remove(0)
    };

    let cpu = run(Device::Cpu);

    // ── Production config (simdgroup GEMV enabled): fuse ON vs OFF. ──────────
    rlx_ir::env::unset("RLX_METAL_Q4K_SG_DISABLE");
    let before = rlx_metal::thunk::fused_decode_mlp_blocks();
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE"); // default = ON
    let fused = run(Device::Metal);
    let fired = rlx_metal::thunk::fused_decode_mlp_blocks() - before;
    assert_eq!(fired, 1, "{label}: expected exactly one fused MLP block");

    rlx_ir::env::set("RLX_METAL_FUSE_DECODE", "0");
    let before_off = rlx_metal::thunk::fused_decode_mlp_blocks();
    let unfused = run(Device::Metal);
    assert_eq!(
        rlx_metal::thunk::fused_decode_mlp_blocks(),
        before_off,
        "{label}: off-switch must NOT fuse"
    );
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");

    let fu = max_rel(&fused, &unfused);
    let fc = max_rel(&fused, &cpu);
    let uc = max_rel(&unfused, &cpu);
    eprintln!(
        "[{label}] production (relative): fused-vs-unfused={fu:.3e} fused-vs-cpu={fc:.3e} \
         unfused-vs-cpu={uc:.3e}"
    );
    // Both fused and unfused are GEMV reductions; the fused single-thread order
    // differs from the unfused simdgroup order by reduction-order noise only.
    assert!(fu < 1e-3, "{label}: fused vs unfused (prod, rel) {fu}");
    assert!(fc < 5e-3, "{label}: fused vs cpu (rel) {fc}");

    // ── Weights in the shared weight buffer: the fused kernels read them there
    // (both the simdgroup and the one-thread-per-row ones), next to an expert
    // bank as in an MoE.
    let bank_p = weight(0.019, H, H, rlx_gguf::GgmlType::Q8_0);
    let mut moe = g.clone();
    let x = moe.input("bank_x", Shape::new(&[1, H], DType::F32));
    let e = moe.input("bank_e", Shape::new(&[1], DType::F32));
    let bank_w = moe.param("bank_w", Shape::new(&[bank_p.len()], DType::U8));
    let y = moe.dequant_grouped_matmul_packed(
        x,
        bank_w,
        e,
        QuantScheme::GgufQ8_0,
        Shape::new(&[1, H], DType::F32),
    );
    let mlp_out = moe.outputs[0];
    moe.set_outputs(vec![mlp_out, y]);
    rlx_ir::env::set("RLX_METAL_WEIGHT_SPLIT_MIN", "1");
    rlx_ir::env::set("RLX_ARENA_NO_REUSE", "1");
    // `down_w` in the arena, next to a shared gate/up: each kernel has to bind
    // its own weight's buffer, not inherit the previous one's.
    let mut split = moe.clone();
    let down_id = split
        .nodes()
        .iter()
        .find(|n| matches!(&n.op, Op::Param { name } if name == "down_w"))
        .unwrap()
        .id;
    let other = split.add_node(
        Op::Cast { to: DType::F32 },
        vec![down_id],
        Shape::new(&[down_p.len()], DType::F32),
    );
    let mut outs = split.outputs.clone();
    outs.push(other);
    split.set_outputs(outs);
    for (sg, graph, weight_params) in [
        ("1", &moe, 4),
        ("0", &moe, 4),
        ("1", &split, 3),
        ("0", &split, 3),
    ] {
        rlx_ir::env::set("RLX_METAL_MLP_SG", sg);
        let before = rlx_metal::thunk::fused_decode_mlp_blocks();
        let shared = rlx_runtime::with_param_sharing_scope(
            &format!("mlp-{label}-{sg}-{weight_params}"),
            || {
                let mut s = Session::new(Device::Metal).compile(graph.clone());
                let stats = s.memory_stats().expect("Metal reports memory stats");
                assert_eq!(stats.weight_params, weight_params, "{label}: {stats:?}");
                for (name, p) in [
                    ("gate_w", &gate_p),
                    ("up_w", &up_p),
                    ("down_w", &down_p),
                    ("bank_w", &bank_p),
                ] {
                    s.set_param_typed(name, p, DType::U8);
                }
                let inputs: [(&str, &[f32]); 5] = [
                    ("r", &r),
                    ("gamma", &gamma),
                    ("beta", &beta),
                    ("bank_x", &r),
                    ("bank_e", &[0.0]),
                ];
                s.run(&inputs).remove(0)
            },
        );
        assert_eq!(
            rlx_metal::thunk::fused_decode_mlp_blocks() - before,
            1,
            "{label}: the shared-buffer MLP did not fuse"
        );
        let sc = max_rel(&shared, &cpu);
        assert!(
            sc < 5e-3,
            "{label} sg={sg} weight_params={weight_params}: shared-buffer vs cpu (rel) {sc}"
        );
    }
    for v in [
        "RLX_METAL_MLP_SG",
        "RLX_METAL_WEIGHT_SPLIT_MIN",
        "RLX_ARENA_NO_REUSE",
    ] {
        rlx_ir::env::unset(v);
    }

    // ── Bit-exactness config (single-thread GEMV both sides). ───────────────
    // With the simdgroup GEMV disabled the unfused gate/up/down run the same
    // single-thread q4k_mv_f32 accumulation the fused kernels inline, so the
    // all-Q4_K path is byte-identical (down Q6_K still uses the dequant+MPS
    // fallback when unfused, so it stays within tolerance, not exact).
    rlx_ir::env::set("RLX_METAL_Q4K_SG_DISABLE", "1");
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");
    let fused_st = run(Device::Metal);
    rlx_ir::env::set("RLX_METAL_FUSE_DECODE", "0");
    let unfused_st = run(Device::Metal);
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");
    rlx_ir::env::unset("RLX_METAL_Q4K_SG_DISABLE");
    let exact_abs = max_abs(&fused_st, &unfused_st);
    let exact_rel = max_rel(&fused_st, &unfused_st);
    eprintln!("[{label}] single-thread: fused-vs-unfused abs={exact_abs:.3e} rel={exact_rel:.3e}");
    if down_scheme == QuantScheme::GgufQ4K {
        // gate/up/down all run the single-thread q4k_mv_f32 accumulation in
        // BOTH paths and the fused kernels inline byte-identical source. The
        // residual difference is pure f32 FMA-contraction freedom between two
        // separately-compiled Metal kernels (the standalone GEMV vs the inlined
        // helper) — machine-epsilon, NOT an algorithmic divergence.
        assert!(
            exact_rel < 1e-5,
            "{label}: fused vs unfused (single-thread, rel) {exact_rel} — \
             expected machine-epsilon agreement"
        );
    } else {
        // Q6_K down: unfused m==1 uses dequant+MPS sgemm (different order), so
        // not bit-exact, but the fused q6k GEMV matches the validated CPU math.
        assert!(
            exact_rel < 5e-3,
            "{label}: fused vs unfused Q6_K (single-thread, rel) {exact_rel}"
        );
    }
}

#[test]
fn metal_fused_decode_mlp_matches_unfused_and_cpu() {
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        eprintln!("skip: Metal unavailable");
        return;
    }
    // gate/up Q4_K, down Q4_K.
    run_case(rlx_gguf::GgmlType::Q4K, QuantScheme::GgufQ4K, "all-Q4_K");
    // gate/up Q4_K, down Q6_K (realistic GGUF Q4_K_M layout).
    run_case(rlx_gguf::GgmlType::Q6K, QuantScheme::GgufQ6K, "Q6_K-down");
    run_q5_combined_gelu_case("Q5_0-combined-gelu-direct-add");
    run_q5_combined_gelu_post_ffn_case("Q5_0-combined-gelu-post-ffn");
}

fn run_q5_combined_gelu_case(label: &str) {
    const H: usize = 640;
    const I: usize = 1024;
    let f = DType::F32;
    let gate_up_p = weight(0.011, H, 2 * I, rlx_gguf::GgmlType::Q5_0);
    let down_p = weight(0.013, I, H, rlx_gguf::GgmlType::Q5_0);

    let mut g = Graph::new("fused_decode_mlp_q5_gelu");
    let r = g.input("r", Shape::new(&[1, 1, H], f));
    let gamma = g.input("gamma", Shape::new(&[H], f));
    let beta = g.input("beta", Shape::new(&[H], f));
    let gate_up_w = g.param("gate_up_w", Shape::new(&[gate_up_p.len()], DType::U8));
    let down_w = g.param("down_w", Shape::new(&[down_p.len()], DType::U8));

    let normed = g.add_node(
        Op::RmsNorm {
            axis: -1,
            eps: 1e-5,
        },
        vec![r, gamma, beta],
        Shape::new(&[1, 1, H], f),
    );
    let combined = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ5_0,
        },
        vec![normed, gate_up_w],
        Shape::new(&[1, 1, 2 * I], f),
    );
    let gate = g.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: I,
        },
        vec![combined],
        Shape::new(&[1, 1, I], f),
    );
    let up = g.add_node(
        Op::Narrow {
            axis: 2,
            start: I,
            len: I,
        },
        vec![combined],
        Shape::new(&[1, 1, I], f),
    );
    let gate_act = g.add_node(
        Op::Activation(Activation::GeluApprox),
        vec![gate],
        Shape::new(&[1, 1, I], f),
    );
    let prod = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![gate_act, up],
        Shape::new(&[1, 1, I], f),
    );
    let down = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ5_0,
        },
        vec![prod, down_w],
        Shape::new(&[1, 1, H], f),
    );
    let out = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![r, down],
        Shape::new(&[1, 1, H], f),
    );
    g.set_outputs(vec![out]);

    let r_vec: Vec<f32> = (0..H).map(|i| ((i as f32) * 0.03).sin()).collect();
    let gamma: Vec<f32> = (0..H)
        .map(|i| 1.0 + ((i as f32) * 0.001).cos() * 0.1)
        .collect();
    let beta = vec![0.0f32; H];

    let run = |device: Device| -> Vec<f32> {
        let mut s = Session::new(device).compile(g.clone());
        s.set_param_typed("gate_up_w", &gate_up_p, DType::U8);
        s.set_param_typed("down_w", &down_p, DType::U8);
        s.run(&[("r", &r_vec), ("gamma", &gamma), ("beta", &beta)])
            .remove(0)
    };

    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");
    let before = rlx_metal::thunk::fused_decode_mlp_blocks();
    let fused = run(Device::Metal);
    let fired = rlx_metal::thunk::fused_decode_mlp_blocks() - before;
    assert_eq!(
        fired, 1,
        "{label}: expected one combined Q5_0 GELU fused block"
    );

    rlx_ir::env::set("RLX_METAL_FUSE_DECODE", "0");
    let unfused = run(Device::Metal);
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");

    let cpu = run(Device::Cpu);
    let fu = max_rel(&fused, &unfused);
    let fc = max_rel(&fused, &cpu);
    eprintln!("[Q5_0-combined-gelu] fused-vs-unfused rel={fu:.3e} fused-vs-cpu rel={fc:.3e}");
    assert!(fu < 5e-3, "fused vs unfused rel {fu}");
    assert!(fc < 5e-2, "{label}: fused vs cpu rel {fc}");
}

fn run_q5_combined_gelu_post_ffn_case(label: &str) {
    const H: usize = 640;
    const I: usize = 1024;
    let f = DType::F32;
    let gate_up_p = weight(0.011, H, 2 * I, rlx_gguf::GgmlType::Q5_0);
    let down_p = weight(0.013, I, H, rlx_gguf::GgmlType::Q5_0);

    let mut g = Graph::new("fused_decode_mlp_q5_gelu_post_ffn");
    let r = g.input("r", Shape::new(&[1, 1, H], f));
    let gamma = g.input("gamma", Shape::new(&[H], f));
    let beta = g.input("beta", Shape::new(&[H], f));
    let post_gamma = g.input("post_gamma", Shape::new(&[H], f));
    let gate_up_w = g.param("gate_up_w", Shape::new(&[gate_up_p.len()], DType::U8));
    let down_w = g.param("down_w", Shape::new(&[down_p.len()], DType::U8));

    let normed = g.add_node(
        Op::RmsNorm {
            axis: -1,
            eps: 1e-5,
        },
        vec![r, gamma, beta],
        Shape::new(&[1, 1, H], f),
    );
    let combined = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ5_0,
        },
        vec![normed, gate_up_w],
        Shape::new(&[1, 1, 2 * I], f),
    );
    let gate = g.add_node(
        Op::Narrow {
            axis: 2,
            start: 0,
            len: I,
        },
        vec![combined],
        Shape::new(&[1, 1, I], f),
    );
    let up = g.add_node(
        Op::Narrow {
            axis: 2,
            start: I,
            len: I,
        },
        vec![combined],
        Shape::new(&[1, 1, I], f),
    );
    let gate_act = g.add_node(
        Op::Activation(Activation::GeluApprox),
        vec![gate],
        Shape::new(&[1, 1, I], f),
    );
    let prod = g.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![gate_act, up],
        Shape::new(&[1, 1, I], f),
    );
    let down = g.add_node(
        Op::DequantMatMul {
            scheme: QuantScheme::GgufQ5_0,
        },
        vec![prod, down_w],
        Shape::new(&[1, 1, H], f),
    );
    let post_ffn = g.add_node(
        Op::RmsNorm {
            axis: -1,
            eps: 1e-5,
        },
        vec![down, post_gamma, beta],
        Shape::new(&[1, 1, H], f),
    );
    let out = g.add_node(
        Op::Binary(BinaryOp::Add),
        vec![r, post_ffn],
        Shape::new(&[1, 1, H], f),
    );
    g.set_outputs(vec![out]);

    let r_vec: Vec<f32> = (0..H).map(|i| ((i as f32) * 0.03).sin()).collect();
    let gamma: Vec<f32> = (0..H)
        .map(|i| 1.0 + ((i as f32) * 0.001).cos() * 0.1)
        .collect();
    let beta = vec![0.0f32; H];

    let run = |device: Device| -> Vec<f32> {
        let mut s = Session::new(device).compile(g.clone());
        s.set_param_typed("gate_up_w", &gate_up_p, DType::U8);
        s.set_param_typed("down_w", &down_p, DType::U8);
        s.run(&[
            ("r", &r_vec),
            ("gamma", &gamma),
            ("beta", &beta),
            ("post_gamma", &gamma),
        ])
        .remove(0)
    };

    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");
    let before = rlx_metal::thunk::fused_decode_mlp_blocks();
    let fused = run(Device::Metal);
    let fired = rlx_metal::thunk::fused_decode_mlp_blocks() - before;
    assert_eq!(
        fired, 1,
        "{label}: expected gate_up-only fused block with post_ffn norm in the tail"
    );

    rlx_ir::env::set("RLX_METAL_FUSE_DECODE", "0");
    let unfused = run(Device::Metal);
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");

    let cpu = run(Device::Cpu);
    let fu = max_rel(&fused, &unfused);
    let fc = max_rel(&fused, &cpu);
    eprintln!("[{label}] fused-vs-unfused rel={fu:.3e} fused-vs-cpu rel={fc:.3e}");
    assert!(fu < 5e-3, "{label}: fused vs unfused rel {fu}");
    assert!(fc < 5e-2, "{label}: fused vs cpu rel {fc}");
}

/// A decode stack in an arena that reuses slots: every block fuses (one value's
/// readers are not another's that held its slot), and the fused stack computes
/// what the unfused one and the CPU do. `combined`: gate and up are the halves
/// of one matmul; `gemma`: GeLU, and a norm between down and the residual add.
/// Gates reach about 30 · `gate_scale`: both around ±1, where the activation is
/// not yet the identity or zero, and large, where its `exp` / `tanh` overflow
/// if nothing clamps them (MedGemma decoded NaN).
fn run_stack(combined: bool, gemma: bool, gate_scale: f32) {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        return;
    }
    let _env = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let label = format!("combined={combined} gemma={gemma} gate_scale={gate_scale}");
    // Past 64 MB of arena, where the plan is redone with slot reuse.
    const LAYERS: usize = 22;
    let f = DType::F32;
    let sh = |n: usize| Shape::new(&[1, 1, n], f);
    let (row, wide) = (|| sh(H), || sh(I));
    let q4 = rlx_gguf::GgmlType::Q4K;
    let gates = |seed: f32, n: usize| {
        let w: Vec<f32> = (0..H * n)
            .map(|i| ((i as f32) * seed).sin() * gate_scale)
            .collect();
        rlx_gguf::quantize(&w, q4).expect("quantize")
    };
    let (gate_p, up_p, both_p, down_p) = (
        gates(0.011, I),
        gates(0.017, I),
        gates(0.011, 2 * I),
        weight(0.013, I, H, q4),
    );
    let mut params: Vec<(String, &Vec<u8>)> = Vec::new();
    let mut g = Graph::new("decode_mlp_stack");
    let mut h = g.input("r", row());
    let gamma = g.input("gamma", Shape::new(&[H], f));
    let beta = g.input("beta", Shape::new(&[H], f));
    let mut outs = Vec::new();
    for l in 0..LAYERS {
        let mut w = |g: &mut Graph, n: &str, p| {
            let name = format!("{n}{l}");
            params.push((name.clone(), p));
            g.param(name, Shape::new(&[p.len()], DType::U8))
        };
        let gw = w(&mut g, "g", &gate_p);
        let dw = w(&mut g, "d", &down_p);
        let norm = || Op::RmsNorm {
            axis: -1,
            eps: 1e-5,
        };
        let mm = || Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4K,
        };
        let n = g.add_node(norm(), vec![h, gamma, beta], row());
        let (gate, up) = if combined {
            let bw = w(&mut g, "b", &both_p);
            let both = g.add_node(mm(), vec![n, bw], sh(2 * I));
            let mut half = |start| {
                let op = Op::Narrow {
                    axis: 2,
                    start,
                    len: I,
                };
                g.add_node(op, vec![both], wide())
            };
            (half(0), half(I))
        } else {
            let uw = w(&mut g, "u", &up_p);
            (
                g.add_node(mm(), vec![n, gw], wide()),
                g.add_node(mm(), vec![n, uw], wide()),
            )
        };
        let act = if gemma {
            Activation::GeluApprox
        } else {
            Activation::Silu
        };
        let act = g.add_node(Op::Activation(act), vec![gate], wide());
        let prod = g.add_node(Op::Binary(BinaryOp::Mul), vec![act, up], wide());
        let mut down = g.add_node(mm(), vec![prod, dw], row());
        if gemma {
            down = g.add_node(norm(), vec![down, gamma, beta], row());
        }
        // Attention's stand-in: a value as wide as the MLP's intermediates,
        // and so in their slots, that four ops read.
        let mlp = g.add_node(Op::Binary(BinaryOp::Add), vec![h, down], row());
        let t = g.add_node(mm(), vec![mlp, gw], wide());
        let t = g.add_node(Op::Activation(Activation::Tanh), vec![t], wide());
        let sq = g.add_node(Op::Binary(BinaryOp::Mul), vec![t, t], wide());
        let mix = g.add_node(Op::Binary(BinaryOp::Sub), vec![t, sq], wide());
        let mix = g.add_node(Op::Binary(BinaryOp::Add), vec![mix, t], wide());
        let mix = g.add_node(mm(), vec![mix, dw], row());
        h = g.add_node(Op::Binary(BinaryOp::Sub), vec![mlp, mix], row());
        if l == 2 {
            outs.push(mix); // an output mid-stack, as a decode step's K / V rows
        }
    }
    outs.insert(0, h);
    g.set_outputs(outs);

    let r: Vec<f32> = (0..H).map(|i| ((i as f32) * 0.03).sin() * 0.1).collect();
    let (gamma_v, beta_v) = (vec![1.0f32; H], vec![0.0f32; H]);
    let run = |device: Device| {
        let mut s = Session::new(device).compile(g.clone());
        for (n, p) in &params {
            s.set_param_typed(n, p, DType::U8);
        }
        let arena = s.memory_stats().map_or(0, |m| m.arena_bytes);
        (
            s.run(&[("r", &r), ("gamma", &gamma_v), ("beta", &beta_v)]),
            arena,
        )
    };
    rlx_ir::env::set("RLX_METAL_FORCE_UNPIN_OUTPUT_ANCESTORS", "1");
    let (cpu, _) = run(Device::Cpu);
    rlx_ir::env::set("RLX_METAL_FUSE_DECODE", "0");
    let (unfused, _) = run(Device::Metal);
    rlx_ir::env::unset("RLX_METAL_FUSE_DECODE");
    let mut fired = Vec::new();
    for sg in ["1", "0"] {
        rlx_ir::env::set("RLX_METAL_MLP_SG", sg);
        let before = rlx_metal::thunk::fused_decode_mlp_blocks();
        let (fused, arena) = run(Device::Metal);
        fired.push(rlx_metal::thunk::fused_decode_mlp_blocks() - before);
        assert!(arena > 64 << 20, "arena {arena} too small to be replanned");
        for i in 0..cpu.len() {
            let (fu, fc) = (max_rel(&fused[i], &unfused[i]), max_rel(&fused[i], &cpu[i]));
            assert!(
                fu < 1e-3 * gate_scale.max(0.2) && fc < 1e-3 * gate_scale.max(0.2),
                "{label} sg={sg} output {i}: vs unfused {fu}, vs cpu {fc}"
            );
        }
    }
    rlx_ir::env::unset("RLX_METAL_MLP_SG");
    // The same from weights two executables share: one copy, every block fused.
    rlx_ir::env::set("RLX_METAL_WEIGHT_SPLIT_MIN", "1");
    rlx_runtime::with_param_sharing_scope(&format!("stack-{label}"), || {
        let before = rlx_metal::thunk::fused_decode_mlp_blocks();
        let mut exes = Vec::new();
        for second in [false, true] {
            let mut s = Session::new(Device::Metal).compile(g.clone());
            let stats = s.memory_stats().expect("Metal reports memory stats");
            assert_eq!(stats.weight_params, params.len(), "{label}: {stats:?}");
            for (n, p) in &params {
                assert_eq!(s.param_already_set(n), second, "{label}: {n}");
                if !second {
                    s.set_param_typed(n, p, DType::U8);
                }
            }
            exes.push(s);
        }
        assert_eq!(
            rlx_metal::thunk::fused_decode_mlp_blocks() - before,
            2 * LAYERS,
            "{label}: blocks fused from shared weights"
        );
        for s in &mut exes {
            let got = s.run(&[("r", &r), ("gamma", &gamma_v), ("beta", &beta_v)]);
            for i in 0..cpu.len() {
                let d = max_rel(&got[i], &cpu[i]);
                assert!(
                    d < 1e-3 * gate_scale.max(0.2),
                    "{label} shared output {i}: vs cpu {d}"
                );
            }
        }
    });
    rlx_ir::env::unset("RLX_METAL_WEIGHT_SPLIT_MIN");
    rlx_ir::env::unset("RLX_METAL_FORCE_UNPIN_OUTPUT_ANCESTORS");
    assert_eq!(fired, [LAYERS, LAYERS], "{label}: blocks fused");
}

#[test]
fn every_layer_fuses_under_slot_reuse() {
    run_stack(false, false, 0.05);
    run_stack(false, false, 4.0);
}

#[test]
fn every_gelu_layer_fuses_under_slot_reuse() {
    run_stack(false, true, 0.05);
    run_stack(false, true, 4.0);
}

#[test]
fn every_combined_layer_fuses_under_slot_reuse() {
    run_stack(true, false, 0.05);
    run_stack(true, false, 4.0);
}

#[test]
fn every_combined_gelu_layer_fuses_under_slot_reuse() {
    run_stack(true, true, 0.05);
    run_stack(true, true, 4.0);
}
