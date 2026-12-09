// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Groups` and `Chain` against the hand-written optimizers they compose.

use rlx_optim::{AdamW, Chain, Groups, Lion, Muon, MuonAdamW, OptItem, Optimizer, Piece};

const MAT: [usize; 2] = [3, 4];

/// Pseudo-random values in [-1, 1): an integer hash scaled by a power of two,
/// so every call site computes the same bits. (`sin` here was 1 ulp off at
/// call sites LLVM constant-folded — it folds to the correctly rounded value,
/// Apple's runtime `sinf` is not always — so a "resume" compared against a
/// "straight run" saw different gradients depending on inlining.)
fn grad(step: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = ((i * 7 + step * 13 + 3) as u32).wrapping_mul(2_654_435_761) >> 8;
            h as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// Five steps on a matrix and a vector; both parameters afterwards.
fn run(opt: &mut dyn Optimizer) -> (Vec<f32>, Vec<f32>) {
    let (mut w, mut b) = (grad(91, 12), grad(17, 5));
    steps(opt, &mut w, &mut b, 0..5);
    (w, b)
}

fn steps(opt: &mut dyn Optimizer, w: &mut [f32], b: &mut [f32], r: std::ops::Range<usize>) {
    for s in r {
        opt.step("w", &MAT, w, &grad(s, 12));
        opt.step("b", &[5], b, &grad(s + 40, 5));
        opt.end_iteration();
    }
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < tol, "{a:?} vs {b:?}");
    }
}

#[test]
fn chain_is_muon_on_matrices() {
    let (w, _) = run(&mut Chain::new(0.02)
        .then_all(Piece::MUON)
        .then(Piece::Decay(0.01)));
    let (want, _) = run(&mut Muon::new(0.02).with_weight_decay(0.01));
    close(&w, &want, 1e-6);
}

#[test]
fn chain_is_adamw_and_lion() {
    let got = run(&mut Chain::new(0.02).then(Piece::ADAM).then(Piece::Decay(0.01)));
    let want = run(&mut AdamW::new(0.02).with_weight_decay(0.01));
    close(&got.0, &want.0, 1e-6);
    close(&got.1, &want.1, 1e-6);

    let lion = Lion::new(0.02);
    // Lion mixes the new gradient in with beta1, so only its first step is an
    // EMA and a sign.
    let (mut a, mut b) = (vec![1.0f32; 5], vec![1.0f32; 5]);
    let g = grad(2, 5);
    let mut l = lion;
    l.step("b", &[5], &mut a, &g);
    Chain::new(0.02)
        .then(Piece::Ema(0.9))
        .then(Piece::Sign)
        .step("b", &[5], &mut b, &g);
    close(&a, &b, 1e-6);
}

#[test]
fn pieces_clip_scale_and_cap() {
    let g = [3.0f32, 4.0];
    let mut p = [10.0f32, 0.0];
    Chain::new(1.0)
        .then(Piece::ClipNorm(1.0))
        .step("p", &[2], &mut p, &g);
    close(&p, &[10.0 - 0.6, -0.8], 1e-6);
    let mut p = [10.0f32, 0.0];
    Chain::new(1.0)
        .then(Piece::Scale(0.5))
        .step("p", &[2], &mut p, &g);
    close(&p, &[8.5, -2.0], 1e-6);
    // ‖lr·u‖ = 5 is cut to 0.05·‖θ‖ = 0.5.
    let mut p = [10.0f32, 0.0];
    Chain::new(1.0)
        .then(Piece::TrustCap(0.05))
        .step("p", &[2], &mut p, &g);
    close(&p, &[10.0 - 0.3, -0.4], 1e-6);
}

#[test]
fn groups_are_muon_adamw() {
    let mut groups = Groups::new(AdamW::new(0.1).with_weight_decay(0.01)).group_scaled(
        |_, s| MuonAdamW::is_matrix(s),
        // The rate and decay as MuonAdamW computes them, to the bit.
        Muon::new(0.1 * 0.2).with_weight_decay(0.01 / 0.2),
        0.2,
    );
    let mut reference = MuonAdamW::new(0.1).with_weight_decay(0.01);
    assert_eq!(run(&mut groups), run(&mut reference));
    groups.set_lr(0.03);
    reference.set_lr(0.03);
    assert_eq!(run(&mut groups), run(&mut reference), "after set_lr");
}

#[test]
fn first_matching_group_wins_and_batches_route_alike() {
    let make = || {
        Groups::new(AdamW::new(0.1))
            .group(|n, _| n == "w", Lion::new(0.1))
            .group(|_, s| s.len() == 2, Muon::new(0.1))
    };
    let g = make();
    assert_eq!(g.len(), 3);
    assert_eq!(g.group_of("w", &MAT), 0);
    assert_eq!(g.group_of("other", &MAT), 1);
    assert_eq!(g.group_of("b", &[5]), 2);

    let (gw, gb) = (grad(1, 12), grad(2, 5));
    let (mut w, mut o, mut b) = (vec![1.0; 12], vec![1.0; 12], vec![1.0; 5]);
    let mut single = make();
    single.step("w", &MAT, &mut w, &gw);
    single.step("other", &MAT, &mut o, &gw);
    single.step("b", &[5], &mut b, &gb);
    let (mut w2, mut o2, mut b2) = (vec![1.0; 12], vec![1.0; 12], vec![1.0; 5]);
    make().step_batch(&mut [
        OptItem {
            name: "b",
            shape: &[5],
            param: &mut b2,
            grad: &gb,
        },
        OptItem {
            name: "w",
            shape: &MAT,
            param: &mut w2,
            grad: &gw,
        },
        OptItem {
            name: "other",
            shape: &MAT,
            param: &mut o2,
            grad: &gw,
        },
    ]);
    assert_eq!((w, o, b), (w2, o2, b2));
}

#[test]
fn nested_state_resumes_bit_exactly() {
    let make = || {
        Groups::new(
            Chain::new(0.02)
                .then(Piece::ClipNorm(1.0))
                .then(Piece::ADAM)
                .then(Piece::Decay(0.01)),
        )
        .group(|_, s| s.len() == 2, Chain::new(0.02).then_all(Piece::MUON))
    };
    let want = run(&mut make());
    let (mut w, mut b) = (grad(91, 12), grad(17, 5));
    let mut first = make();
    steps(&mut first, &mut w, &mut b, 0..2);
    let state = first.state_dict().expect("every group has state");
    let mut second = make();
    assert!(second.load_state_dict(&state));
    steps(&mut second, &mut w, &mut b, 2..5);
    assert_eq!((w, b), want);
    // State from other groups or pieces is refused.
    assert!(!Groups::new(AdamW::new(0.1)).load_state_dict(&state));
    assert!(!Chain::new(0.1).then(Piece::Sign).load_state_dict(&state));
}
