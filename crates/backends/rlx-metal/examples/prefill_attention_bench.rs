// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GPU time of the Metal prefill attention kernels on one shape, with the
//! kernel picked per arm in the same process.
//!
//! ```sh
//! cargo run --release -p rlx-metal --example prefill_attention_bench -- \
//!     B H SQ SK D [none|causal|padding] [LIVE_KEYS] [ROUNDS] [ARMS]
//! ```
//!
//! Each arm is a set of `RLX_*` settings: `fa2m` is the default selection,
//! `fa2w` sets `RLX_METAL_PREFILL_FA2M=0` (FA2 at head_dim 64), `fa2` also
//! sets `RLX_METAL_PREFILL_FA2W=0`, and `fa3` sets `RLX_METAL_PREFILL_FA3=1`
//! (head_dim 64). `ARMS` is a comma list (default `fa2m,fa2w`).
//! The rounds interleave the arms, and the time reported is the minimum over
//! rounds of the attention thunk's own GPU span (`RLX_METAL_THUNK_PROFILE`),
//! so Q/K/V upload and readback are not counted. On a shared machine only
//! arms timed in the same run are comparable. A padding mask keeps the first
//! `LIVE_KEYS` keys of each batch row; TFLOPS counts live keys only (half the
//! scores for causal). Every arm's output is compared with the first arm's.

#[cfg(not(target_os = "macos"))]
fn main() {
    println!("Metal is macOS-only.");
}

#[cfg(target_os = "macos")]
fn main() {
    use rlx_ir::op::MaskKind;
    use rlx_ir::{DType, Graph, Op, Shape};
    use rlx_metal::backend::MetalExecutable;
    use rlx_metal::{install_runtime_config, runtime_config};

    let a: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, d: usize| a.get(i).map_or(d, |s| s.parse().expect("number"));
    let (b, h, sq) = (num(0, 2), num(1, 24), num(2, 1664));
    let sk = num(3, sq);
    let d = num(4, 128);
    let mask = match a.get(5).map(String::as_str).unwrap_or("none") {
        "none" => MaskKind::None,
        "causal" => MaskKind::Causal,
        "padding" => MaskKind::Custom,
        m => panic!("mask `{m}`: none, causal or padding"),
    };
    let live = num(6, sk).min(sk);
    let rounds = num(7, 5);

    const ARMS: &[(&str, &[(&str, &str)])] = &[
        ("fa2m", &[]),
        ("fa2w", &[("RLX_METAL_PREFILL_FA2M", "0")]),
        (
            "fa2",
            &[
                ("RLX_METAL_PREFILL_FA2M", "0"),
                ("RLX_METAL_PREFILL_FA2W", "0"),
            ],
        ),
        ("fa3", &[("RLX_METAL_PREFILL_FA3", "1")]),
    ];
    let pick = a.get(8).map_or("fa2m,fa2w", String::as_str);
    let arms: Vec<_> = pick
        .split(',')
        .map(|n| {
            *ARMS
                .iter()
                .find(|(a, _)| *a == n)
                .unwrap_or_else(|| panic!("arm `{n}`"))
        })
        .collect();

    let f = DType::F32;
    let qs = Shape::new(&[b, h, sq, d], f);
    let mut g = Graph::new("prefill_attention_bench");
    let mut inputs = vec![
        g.input("q", qs.clone()),
        g.input("k", Shape::new(&[b, h, sk, d], f)),
        g.input("v", Shape::new(&[b, h, sk, d], f)),
    ];
    if mask == MaskKind::Custom {
        inputs.push(g.input("mask", Shape::new(&[b, sk], f)));
    }
    let y = g.add_node(
        Op::Attention {
            num_heads: h,
            head_dim: d,
            v_head_dim: None,
            mask_kind: mask,
            score_scale: None,
            attn_logit_softcap: None,
        },
        inputs,
        qs,
    );
    g.set_outputs(vec![y]);

    let data = |n: usize, s: f32| (0..n).map(|i| (i as f32 * s).sin()).collect::<Vec<f32>>();
    let qv = data(b * h * sq * d, 0.031);
    let kv = data(b * h * sk * d, 0.047);
    let vv = data(b * h * sk * d, 0.013);
    let mv: Vec<f32> = (0..b * sk)
        .map(|i| ((i % sk) < live) as u8 as f32)
        .collect();
    let mut feeds: Vec<(&str, &[f32])> = vec![("q", &qv), ("k", &kv), ("v", &vv)];
    if mask == MaskKind::Custom {
        feeds.push(("mask", &mv));
    }

    let mut cfg = runtime_config();
    cfg.disable_mpsgraph = true;
    install_runtime_config(cfg);
    rlx_ir::env::set("RLX_METAL_THUNK_PROFILE", "1");
    let set = |kv: &[(&str, &str)], on: bool| {
        for (k, v) in kv {
            if on {
                rlx_ir::env::set(k, *v);
            } else {
                rlx_ir::env::remove(k);
            }
        }
    };
    let mut exes: Vec<MetalExecutable> = arms
        .iter()
        .map(|(_, kv)| {
            set(kv, true);
            let e = MetalExecutable::compile(g.clone());
            set(kv, false);
            e
        })
        .collect();

    let mut best = vec![f64::INFINITY; arms.len()];
    let mut outs = vec![Vec::new(); arms.len()];
    for _ in 0..rounds {
        for (i, exe) in exes.iter_mut().enumerate() {
            set(arms[i].1, true);
            rlx_metal::thunk_profile::reset();
            outs[i] = exe.run(&feeds).remove(0);
            if let Some(ms) = rlx_metal::thunk_profile::total_ms() {
                best[i] = best[i].min(ms);
            }
            set(arms[i].1, false);
        }
    }
    rlx_ir::env::remove("RLX_METAL_THUNK_PROFILE");

    let scores = match mask {
        MaskKind::Causal => (sq * sk) as f64 / 2.0,
        _ => (sq * live) as f64,
    };
    let flops = 4.0 * (b * h) as f64 * scores * d as f64;
    println!("b{b} h{h} sq{sq} sk{sk} d{d} {mask:?} live {live}, min of {rounds}");
    for (i, (name, _)) in arms.iter().enumerate() {
        let diff = outs[i]
            .iter()
            .zip(&outs[0])
            .map(|(x, y)| (x - y).abs())
            // NaN-propagating: `f32::max` would drop a NaN difference.
            .fold(0.0f32, |m, v| {
                if m.is_nan() || v.is_nan() {
                    f32::NAN
                } else {
                    m.max(v)
                }
            });
        println!(
            "  {name:<6} {:>9.3} ms  {:>5.2} TFLOPS  max|Δ vs {}| {diff:.1e}",
            best[i],
            flops / (best[i] / 1e3) / 1e12,
            arms[0].0
        );
    }
}
