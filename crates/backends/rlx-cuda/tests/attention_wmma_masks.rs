// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Tensor-Core (fp16 WMMA) attention kernel against a host f64 reference
//! for every mask kind, next to the scalar kernel on the same graph.
//!
//! The kernel used to take only no mask or a causal one; a binary,
//! sliding-window or additive-bias mask ran the scalar kernel. Each case runs
//! with the variant forced to `Scalar`, `Wmma` (f16 operands) and `Precise`
//! (f16 hi + lo operands). Each Tensor-Core output must differ from the
//! scalar one, which shows it actually ran rather than falling back; the
//! split one must also be about as close to the reference as the scalar one. 100 queries and keys leave partial tiles on both
//! axes; batch 2 checks the mask's batch stride. Head dims 64 and 40 run the
//! 64-wide kernel (40 zero-padded), 128 and 80 the 128-wide one.

use rlx_cuda::{AttentionVariant, install_runtime_config, runtime_config};
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

const DEV: Device = Device::Cuda;
const B: usize = 2;
const H: usize = 2;
const S: usize = 100;
const SCALE: f32 = 0.125;

/// The tests switch the process-wide attention policy; one at a time.
static POLICY: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn available() -> bool {
    !rlx_ir::env::skip_unless_device("cuda", true, rlx_runtime::is_available(DEV))
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn wave(n: usize, f: f32, amp: f32) -> Vec<f32> {
    (0..n).map(|i| ((i as f32) * f).sin() * amp).collect()
}

/// One mask case: the op's kind, the mask tensor (if any) and the score each
/// `(b, h, i, j)` gets from it (`None` = key excluded).
struct Case {
    name: &'static str,
    kind: MaskKind,
    mask: Option<(Vec<usize>, Vec<f32>)>,
    adjust: Box<dyn Fn(usize, usize, usize, usize, f64) -> Option<f64>>,
}

fn cases() -> Vec<Case> {
    // Key padding per sequence: the second one keeps its first 70 keys.
    let keep = |b: usize, j: usize| b == 0 || j < 70;
    let custom: Vec<f32> = (0..B * S)
        .map(|e| f32::from(u8::from(keep(e / S, e % S))))
        .collect();
    // A full [B, H, S, S] bias: smooth values plus key padding at -1e9, the
    // way a relative-position model writes it.
    let full: Vec<f32> = (0..B * H * S * S)
        .map(|e| {
            let (b, j) = (e / (H * S * S), e % S);
            if keep(b, j) {
                ((e as f32) * 0.0137).sin() * 2.0
            } else {
                -1e9
            }
        })
        .collect();
    let full_ref = full.clone();
    // A [B, 1, 1, S] bias broadcast over heads and queries.
    let row: Vec<f32> = (0..B * S)
        .map(|e| ((e as f32) * 0.31).cos() * 1.5)
        .collect();
    let row_ref = row.clone();
    let window = 7usize;
    vec![
        Case {
            name: "none",
            kind: MaskKind::None,
            mask: None,
            adjust: Box::new(|_, _, _, _, s| Some(s)),
        },
        Case {
            name: "causal",
            kind: MaskKind::Causal,
            mask: None,
            adjust: Box::new(|_, _, i, j, s| (j <= i).then_some(s)),
        },
        Case {
            name: "sliding window 7",
            kind: MaskKind::SlidingWindow(window),
            mask: None,
            adjust: Box::new(move |_, _, i, j, s| (j <= i && i - j <= window).then_some(s)),
        },
        Case {
            name: "binary key mask [B, S]",
            kind: MaskKind::Custom,
            mask: Some((vec![B, S], custom)),
            adjust: Box::new(move |b, _, _, j, s| Some(if keep(b, j) { s } else { -1e9 })),
        },
        Case {
            name: "bias [B, H, S, S]",
            kind: MaskKind::Bias,
            mask: Some((vec![B, H, S, S], full)),
            adjust: Box::new(move |b, h, i, j, s| {
                Some(s + f64::from(full_ref[((b * H + h) * S + i) * S + j]))
            }),
        },
        Case {
            name: "bias [B, 1, 1, S]",
            kind: MaskKind::Bias,
            mask: Some((vec![B, 1, 1, S], row)),
            adjust: Box::new(move |b, _, _, j, s| Some(s + f64::from(row_ref[b * S + j]))),
        },
    ]
}

fn reference(q: &[f32], k: &[f32], v: &[f32], case: &Case, hd: usize) -> Vec<f32> {
    let dim = H * hd;
    let at = |x: &[f32], b: usize, t: usize, h: usize, d: usize| {
        f64::from(x[(b * S + t) * dim + h * hd + d])
    };
    let mut out = vec![0f32; B * S * dim];
    for b in 0..B {
        for h in 0..H {
            for i in 0..S {
                let sc: Vec<Option<f64>> = (0..S)
                    .map(|j| {
                        let dot: f64 = (0..hd).map(|d| at(q, b, i, h, d) * at(k, b, j, h, d)).sum();
                        (case.adjust)(b, h, i, j, dot * f64::from(SCALE))
                    })
                    .collect();
                let mx = sc.iter().flatten().cloned().fold(f64::MIN, f64::max);
                let w: Vec<f64> = sc
                    .iter()
                    .map(|s| s.map_or(0.0, |s| (s - mx).exp()))
                    .collect();
                let z: f64 = w.iter().sum();
                for d in 0..hd {
                    let o: f64 = (0..S).map(|j| w[j] * at(v, b, j, h, d)).sum();
                    out[(b * S + i) * dim + h * hd + d] = (o / z) as f32;
                }
            }
        }
    }
    out
}

fn run(q: &[f32], k: &[f32], v: &[f32], case: &Case, hd: usize) -> Vec<f32> {
    let dim = H * hd;
    let mut g = Graph::new("attn_masks");
    let x = Shape::new(&[B, S, dim], DType::F32);
    let mut ins = vec![
        g.input("q", x.clone()),
        g.input("k", x.clone()),
        g.input("v", x.clone()),
    ];
    if let Some((shape, _)) = &case.mask {
        ins.push(g.input("mask", Shape::new(shape, DType::F32)));
    }
    let y = g.add_node(
        Op::Attention {
            num_heads: H,
            head_dim: hd,
            v_head_dim: None,
            mask_kind: case.kind,
            score_scale: Some(SCALE),
            attn_logit_softcap: None,
        },
        ins,
        x,
    );
    g.set_outputs(vec![y]);
    let mut feeds = vec![("q", q), ("k", k), ("v", v)];
    if let Some((_, m)) = &case.mask {
        feeds.push(("mask", m.as_slice()));
    }
    Session::new(DEV).compile(g).run(&feeds).remove(0)
}

#[test]
fn wmma_attention_every_mask_kind() {
    if !available() {
        return;
    }
    let _policy = POLICY.lock().unwrap_or_else(|e| e.into_inner());
    let base = runtime_config();
    for hd in [64, 40, 128, 80] {
        let n = B * S * H * hd;
        let (q, k, v) = (
            wave(n, 0.021, 1.5),
            wave(n, 0.017, 1.5),
            wave(n, 0.013, 1.0),
        );
        for case in cases() {
            let want = reference(&q, &k, &v, &case, hd);
            let mut got = Vec::new();
            for variant in [
                AttentionVariant::Scalar,
                AttentionVariant::Wmma,
                AttentionVariant::Precise,
            ] {
                let mut cfg = base.clone();
                cfg.attention = variant;
                install_runtime_config(cfg);
                got.push(run(&q, &k, &v, &case, hd));
            }
            install_runtime_config(base.clone());
            let err = |i: usize| max_abs(&got[i], &want);
            let (scalar, wmma, precise) = (err(0), err(1), err(2));
            let name = format!("head_dim {hd}, {}", case.name);
            eprintln!("{name}: vs host scalar {scalar:.2e}, f16 {wmma:.2e}, split {precise:.2e}");
            assert!(scalar < 1e-4, "{name}: scalar {scalar}");
            // f16 Q/K/V: measured ≤ 9.2e-4 (RTX 3080 Ti). A kernel that
            // ignores a mask is off by 1.25 at the sliding window.
            assert!(wmma < 1e-2, "{name}: f16 {wmma}");
            // Split operands: within 2× of the f32 scalar kernel's error.
            assert!(precise < 2.0 * scalar.max(1e-6), "{name}: split {precise}");
            for (i, kind) in [(1, "f16"), (2, "split")] {
                assert!(
                    max_abs(&got[i], &got[0]) > 0.0,
                    "{name}: {kind} output equals scalar; did it run?"
                );
            }
        }
    }
}

/// Fewer queries than keys (a chunk after a cached prefix): query `i` sits at
/// position `i + (SK − SQ)`. With 300 keys and a 100-key window the kernels
/// skip key tiles on both sides of each block's window, which the square
/// case above barely reaches.
#[test]
fn wmma_attention_query_offset_and_window_skip() {
    if !available() {
        return;
    }
    let _policy = POLICY.lock().unwrap_or_else(|e| e.into_inner());
    const SQ: usize = 80;
    const SK: usize = 300;
    let base = runtime_config();
    for hd in [64, 128] {
        let dim = H * hd;
        let q = wave(B * SQ * dim, 0.019, 1.5);
        let k = wave(B * SK * dim, 0.023, 1.5);
        let v = wave(B * SK * dim, 0.011, 1.0);
        for (name, kind, window) in [
            ("causal", MaskKind::Causal, usize::MAX),
            ("sliding window 100", MaskKind::SlidingWindow(100), 100),
        ] {
            let mut want = vec![0f32; B * SQ * dim];
            for b in 0..B {
                for h in 0..H {
                    for i in 0..SQ {
                        let pos = i + SK - SQ;
                        let keys: Vec<usize> =
                            (0..SK).filter(|&j| j <= pos && pos - j <= window).collect();
                        let sc: Vec<f64> = keys
                            .iter()
                            .map(|&j| {
                                (0..hd)
                                    .map(|d| {
                                        f64::from(q[(b * SQ + i) * dim + h * hd + d])
                                            * f64::from(k[(b * SK + j) * dim + h * hd + d])
                                    })
                                    .sum::<f64>()
                                    * f64::from(SCALE)
                            })
                            .collect();
                        let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                        let w: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                        let z: f64 = w.iter().sum();
                        for d in 0..hd {
                            let o: f64 = keys
                                .iter()
                                .zip(&w)
                                .map(|(&j, w)| w * f64::from(v[(b * SK + j) * dim + h * hd + d]))
                                .sum();
                            want[(b * SQ + i) * dim + h * hd + d] = (o / z) as f32;
                        }
                    }
                }
            }
            for (variant, tol) in [
                (AttentionVariant::Scalar, 1e-4),
                (AttentionVariant::Wmma, 1e-2),
                (AttentionVariant::Precise, 1e-4),
            ] {
                let mut cfg = base.clone();
                cfg.attention = variant;
                install_runtime_config(cfg);
                let mut g = Graph::new("attn_offset");
                let ins = vec![
                    g.input("q", Shape::new(&[B, SQ, dim], DType::F32)),
                    g.input("k", Shape::new(&[B, SK, dim], DType::F32)),
                    g.input("v", Shape::new(&[B, SK, dim], DType::F32)),
                ];
                let y = g.add_node(
                    Op::Attention {
                        num_heads: H,
                        head_dim: hd,
                        v_head_dim: None,
                        mask_kind: kind,
                        score_scale: Some(SCALE),
                        attn_logit_softcap: None,
                    },
                    ins,
                    Shape::new(&[B, SQ, dim], DType::F32),
                );
                g.set_outputs(vec![y]);
                let got = Session::new(DEV)
                    .compile(g)
                    .run(&[("q", &q), ("k", &k), ("v", &v)])
                    .remove(0);
                let err = max_abs(&got, &want);
                eprintln!("head_dim {hd}, {name}, {variant:?}: vs host {err:.2e}");
                assert!(err < tol, "head_dim {hd}, {name}, {variant:?}: {err}");
            }
            install_runtime_config(base.clone());
        }
    }
}
