// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `sdpa_prefill_fa2_d{64,128}` against the CPU backend: every mask kind,
//! both layouts, GQA, cross-attention lengths, ragged tails (lengths that are
//! not multiples of the 32-row / 32-key tiles), batch 2 and a logit softcap.
//! The cases run on `sdpa_prefill_fa2m`; `RLX_METAL_PREFILL_FA2M=0` runs them
//! on FA2 at head_dim 64 and `sdpa_prefill_fa2w` at 128,
//! `RLX_METAL_PREFILL_FA2W=0` on FA2 at 128 and `RLX_METAL_PREFILL_FA2=0` on the
//! older 8-row kernel. The tests that pick a kernel set these process-wide, so
//! every test holds [`env_lock`].

#![cfg(target_os = "macos")]

use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};
use std::sync::{Mutex, MutexGuard};

/// Serializes the tests: kernel selection reads process-wide settings.
fn env_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `f` with `RLX_METAL_PREFILL_FA2M` set to `v` (`None` removes it).
fn with_fa2m(v: Option<&str>, f: impl FnOnce()) {
    match v {
        Some(v) => rlx_ir::env::set("RLX_METAL_PREFILL_FA2M", v),
        None => rlx_ir::env::remove("RLX_METAL_PREFILL_FA2M"),
    }
    f();
    rlx_ir::env::remove("RLX_METAL_PREFILL_FA2M");
}

#[derive(Clone, Copy, Debug)]
struct Case {
    b: usize,
    h: usize,
    kv_h: usize,
    sq: usize,
    sk: usize,
    d: usize,
    mask: MaskKind,
    bhsd: bool,
    softcap: Option<f32>,
}

fn data(n: usize, a: f32, b: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * a).sin() * b).collect()
}

/// Build the graph and its feeds.
fn build(c: Case) -> (Graph, Vec<(&'static str, Vec<f32>)>) {
    let f = DType::F32;
    let mut g = Graph::new("fa2");
    let (qs, ks) = if c.bhsd {
        (
            Shape::new(&[c.b, c.h, c.sq, c.d], f),
            Shape::new(&[c.b, c.kv_h, c.sk, c.d], f),
        )
    } else {
        (
            Shape::new(&[c.b, c.sq, c.h * c.d], f),
            Shape::new(&[c.b, c.sk, c.kv_h * c.d], f),
        )
    };
    let q = g.input("q", qs.clone());
    let k = g.input("k", ks.clone());
    let v = g.input("v", ks);
    let mut feeds = vec![
        ("q", data(c.b * c.sq * c.h * c.d, 0.031, 1.3)),
        ("k", data(c.b * c.sk * c.kv_h * c.d, 0.047, 1.1)),
        ("v", data(c.b * c.sk * c.kv_h * c.d, 0.013, 1.0)),
    ];
    let mut inputs = vec![q, k, v];
    match c.mask {
        MaskKind::Custom => {
            let m = g.input("mask", Shape::new(&[c.b, c.sk], f));
            inputs.push(m);
            // Each batch row keeps a different prefix of keys.
            let mut mk = vec![0.0f32; c.b * c.sk];
            for bi in 0..c.b {
                let keep = c.sk - bi * (c.sk / 3);
                for j in 0..keep {
                    mk[bi * c.sk + j] = 1.0;
                }
            }
            feeds.push(("mask", mk));
        }
        MaskKind::Bias => {
            let m = g.input("mask", Shape::new(&[c.b, c.h, c.sq, c.sk], f));
            inputs.push(m);
            feeds.push(("mask", data(c.b * c.h * c.sq * c.sk, 0.017, 2.0)));
        }
        _ => {}
    }
    let y = g.add_node(
        Op::Attention {
            num_heads: c.h,
            head_dim: c.d,
            v_head_dim: None,
            mask_kind: c.mask,
            score_scale: None,
            attn_logit_softcap: c.softcap,
        },
        inputs,
        qs,
    );
    g.set_outputs(vec![y]);
    (g, feeds)
}

fn run(dev: Device, g: Graph, feeds: &[(&'static str, Vec<f32>)]) -> Vec<f32> {
    let mut s = Session::new(dev).compile(g);
    let refs: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    s.run(&refs).remove(0)
}

fn check(c: Case) {
    let (g, feeds) = build(c);
    let metal = run(Device::Metal, g.clone(), &feeds);
    let cpu = run(Device::Cpu, g, &feeds);
    let worst = metal
        .iter()
        .zip(&cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // The CPU softcap uses a polynomial tanh (`rlx_cpu::vmath::tanh_poly`,
    // absolute-error bounded); the Metal kernels use `precise::tanh`. Both
    // Metal kernels differ from the CPU by the same ~3e-3 there.
    let tol = if c.softcap.is_some() { 5e-3 } else { 2e-4 };
    eprintln!("{c:?}: max_abs {worst:.2e}");
    assert!(worst.is_finite() && worst < tol, "{c:?}: max_abs {worst}");
}

fn metal() -> bool {
    !rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    )
}

fn base(d: usize) -> Case {
    Case {
        b: 1,
        h: 4,
        kv_h: 4,
        sq: 77,
        sk: 77,
        d,
        mask: MaskKind::None,
        bhsd: false,
        softcap: None,
    }
}

#[test]
fn fa2_masks_and_head_dims_match_cpu() {
    let _env = env_lock();
    if !metal() {
        return;
    }
    for fa2m in [None, Some("0")] {
        with_fa2m(fa2m, || {
            // 80 and 96 run `sdpa_prefill_fa2m` or, with it off, the 8-row kernel.
            for d in [64, 80, 96, 128] {
                for mask in [
                    MaskKind::None,
                    MaskKind::Causal,
                    MaskKind::Custom,
                    MaskKind::Bias,
                    MaskKind::SlidingWindow(20),
                ] {
                    check(Case { mask, ..base(d) });
                }
            }
        });
    }
}

#[test]
fn fa2_layouts_gqa_and_lengths_match_cpu() {
    let _env = env_lock();
    if !metal() {
        return;
    }
    for fa2m in [None, Some("0")] {
        with_fa2m(fa2m, layouts_gqa_and_lengths);
    }
}

fn layouts_gqa_and_lengths() {
    for d in [128, 96, 80] {
        layouts_case(d);
    }
}

fn layouts_case(d: usize) {
    // BHSD layout, batch 2.
    check(Case {
        b: 2,
        bhsd: true,
        ..base(d)
    });
    // GQA: 8 query heads over 2 KV heads, causal.
    check(Case {
        h: 8,
        kv_h: 2,
        mask: MaskKind::Causal,
        ..base(d)
    });
    // Cross-attention lengths (queries at the end of a longer context).
    check(Case {
        sq: 40,
        sk: 131,
        ..base(d)
    });
    check(Case {
        sq: 40,
        sk: 131,
        mask: MaskKind::Causal,
        ..base(d)
    });
    // Exact multiples of the tiles, and a padding mask over batch 2.
    check(Case {
        b: 2,
        sq: 64,
        sk: 64,
        mask: MaskKind::Custom,
        ..base(d)
    });
    // Logit softcap.
    check(Case {
        softcap: Some(30.0),
        ..base(64)
    });
}

/// FLUX-3-sized attention (batch 2, 24 heads, 1664 tokens, key mask) at
/// head_dim 128 and 64: parity, and the time per call of FA2, the wide FA2
/// (`sdpa_prefill_fa2w`, head_dim 128), `sdpa_prefill_fa2m` and the 8-row
/// kernels (scalar and MMA), back to back in one process — timings across
/// processes on a shared machine vary more than the kernels.
#[test]
fn fa2_long_sequence_matches_cpu() {
    let _env = env_lock();
    if !metal() {
        return;
    }
    for d in [128, 64] {
        long_case(d);
    }
}

fn long_case(d: usize) {
    let c = Case {
        b: 2,
        h: 24,
        kv_h: 24,
        sq: 1664,
        sk: 1664,
        d,
        mask: MaskKind::Custom,
        bhsd: false,
        softcap: None,
    };
    let (g, feeds) = build(c);
    let refs: Vec<(&str, &[f32])> = feeds.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    let flops = 4.0 * (c.b * c.h) as f64 * (c.sq * c.sk * c.d) as f64;
    // (label, RLX_METAL_PREFILL_FA2, _FA_MMA, _FA2W, _FA2M)
    let kernels = [
        ("fa2", None, None, Some("0"), Some("0")),
        ("fa2w", None, None, None, Some("0")),
        ("fa2m", None, None, None, None),
        ("fa (scalar)", Some("0"), Some("0"), None, None),
        ("fa (mma)", Some("0"), Some("1"), None, None),
    ];
    // Three rounds over the kernels; each reports its fastest call, the
    // figure least moved by other work on a shared machine.
    let mut best = vec![f64::INFINITY; kernels.len()];
    let mut outs = Vec::new();
    for round in 0..3 {
        for (i, &(label, fa2, mma, fa2w, fa2m)) in kernels.iter().enumerate() {
            // At head_dim 64, `RLX_METAL_PREFILL_FA2M=0` already runs FA2.
            if d != 128 && label == "fa2w" {
                continue;
            }
            for (key, val) in [
                ("RLX_METAL_PREFILL_FA2", fa2),
                ("RLX_METAL_PREFILL_FA_MMA", mma),
                ("RLX_METAL_PREFILL_FA2W", fa2w),
                ("RLX_METAL_PREFILL_FA2M", fa2m),
            ] {
                match val {
                    Some(v) => rlx_ir::env::set(key, v),
                    None => rlx_ir::env::remove(key),
                }
            }
            let mut s = Session::new(Device::Metal).compile(g.clone());
            let out = s.run(&refs).remove(0);
            for _ in 0..4 {
                let t0 = std::time::Instant::now();
                let _ = s.run(&refs);
                best[i] = best[i].min(t0.elapsed().as_secs_f64());
            }
            if round == 0 {
                outs.push((label, out));
            }
        }
    }
    for (&(label, ..), dt) in kernels.iter().zip(&best) {
        if dt.is_infinite() {
            continue;
        }
        eprintln!(
            "d {d} {label}: {:.1} ms/call, {:.2} TFLOPS",
            dt * 1e3,
            flops / dt / 1e12
        );
    }
    rlx_ir::env::remove("RLX_METAL_PREFILL_FA2");
    rlx_ir::env::remove("RLX_METAL_PREFILL_FA_MMA");
    rlx_ir::env::remove("RLX_METAL_PREFILL_FA2W");
    rlx_ir::env::remove("RLX_METAL_PREFILL_FA2M");
    let cpu = run(Device::Cpu, g, &feeds);
    for (label, out) in &outs {
        let worst = out
            .iter()
            .zip(&cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("long d {d} {label}: max_abs {worst:.2e}");
        assert!(worst < 2e-4, "long d {d} {label}: max_abs {worst}");
    }
}

/// Key padding with whole 32-key tiles masked at the start and in the middle
/// (which the kernel skips), partly masked tiles around them, a batch row
/// with every key live, and one with none. That row stays on the unskipped
/// path, where every score ties at the mask value. FA2 and `sdpa_prefill_fa2w`
/// let the zero V rows padding the last 32-key tile tie too, so each query
/// gets the sum of V over the keys divided by the padded key count;
/// `sdpa_prefill_fa2m` gives padding keys weight 0, so it
/// divides by the key count, as the CPU backend does (skipping would give 0).
#[test]
fn fa2_skips_fully_masked_key_tiles() {
    let _env = env_lock();
    if !metal() {
        return;
    }
    for (d, fa2m) in [
        (64, None),
        (64, Some("0")),
        (80, None),
        (96, None),
        (128, None),
        (128, Some("0")),
    ] {
        with_fa2m(fa2m, || skip_case(d, fa2m.is_none()));
    }
}

fn skip_case(d: usize, fa2m: bool) {
    {
        let c = Case {
            b: 3,
            sq: 70,
            sk: 300,
            mask: MaskKind::Custom,
            ..base(d)
        };
        let (g, mut feeds) = build(c);
        let live = |bi: usize, j: usize| match bi {
            0 => (40..72).contains(&j) || (200..230).contains(&j),
            1 => true,
            _ => false,
        };
        let mask: Vec<f32> = (0..c.b * c.sk)
            .map(|i| live(i / c.sk, i % c.sk) as u8 as f32)
            .collect();
        feeds.iter_mut().find(|f| f.0 == "mask").unwrap().1 = mask;
        let metal = run(Device::Metal, g.clone(), &feeds);
        let cpu = run(Device::Cpu, g, &feeds);
        let row = c.sq * c.h * d;
        let worst = metal[..2 * row]
            .iter()
            .zip(&cpu[..2 * row])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("d {d}: live rows max_abs {worst:.2e}");
        assert!(worst < 2e-4, "d {d}: max_abs {worst}");
        // The row with no live key: the sum of V over the keys / padded count.
        let padded = if fa2m { c.sk } else { c.sk.div_ceil(32) * 32 };
        let v = &feeds.iter().find(|f| f.0 == "v").unwrap().1;
        let hd = c.h * d;
        let mean: Vec<f32> = (0..hd)
            .map(|x| (0..c.sk).map(|j| v[(2 * c.sk + j) * hd + x]).sum::<f32>() / padded as f32)
            .collect();
        let worst = metal[2 * row..]
            .iter()
            .enumerate()
            .map(|(i, a)| (a - mean[i % hd]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "d {d}: no-live row max_abs {worst}");
    }
}

/// Head_dim 128 past several query tiles, on `sdpa_prefill_fa2m` and on the
/// 8-simdgroup (64-row) `sdpa_prefill_fa2w` it uses from 256 query rows:
/// every mask kind, ragged query and key tails, GQA, the BHSD layout, and
/// causal with more keys than queries.
#[test]
fn fa2w_wide_tiles_match_cpu() {
    let _env = env_lock();
    if !metal() {
        return;
    }
    for fa2m in [None, Some("0")] {
        with_fa2m(fa2m, wide_tiles);
    }
}

fn wide_tiles() {
    let wide = Case {
        sq: 301,
        sk: 301,
        ..base(128)
    };
    for mask in [
        MaskKind::None,
        MaskKind::Causal,
        MaskKind::Custom,
        MaskKind::Bias,
        MaskKind::SlidingWindow(40),
    ] {
        check(Case { mask, ..wide });
    }
    check(Case {
        b: 2,
        h: 8,
        kv_h: 2,
        mask: MaskKind::Causal,
        ..wide
    });
    check(Case {
        b: 2,
        bhsd: true,
        mask: MaskKind::Custom,
        ..wide
    });
    check(Case {
        sq: 270,
        sk: 515,
        mask: MaskKind::Causal,
        ..wide
    });
    check(Case {
        softcap: Some(30.0),
        ..wide
    });
}
