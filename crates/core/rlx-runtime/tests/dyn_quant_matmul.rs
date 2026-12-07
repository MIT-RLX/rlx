// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::DynQuantMatMul`: the CPU's integer kernel, the common f32 lowering every
//! other backend runs, and the same op inside a `Scan` body all give the same
//! numbers.

mod common;

use rlx_fusion::LowerDynQuantMatMul;
use rlx_fusion::pass::Pass;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

const M: usize = 3;
const K: usize = 40;
const N: usize = 9;

fn data() -> (Vec<f32>, Vec<u8>, Vec<f32>) {
    let mut seed = 11u32;
    let mut rnd = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut x: Vec<f32> = (0..M * K).map(|_| rnd() * 3.0 - 1.0).collect();
    // A row of zeros (a fresh recurrent state) and an all-positive row.
    x[K..2 * K].fill(0.0);
    for v in &mut x[2 * K..] {
        *v = v.abs() + 0.25;
    }
    let w: Vec<u8> = (0..N * K)
        .map(|_| ((rnd() * 255.0 - 127.5) as i8) as u8)
        .collect();
    let ws: Vec<f32> = (0..N).map(|_| 0.001 + rnd() * 0.01).collect();
    (x, w, ws)
}

fn graph() -> Graph {
    let mut g = Graph::new("dq");
    let x = g.input("x", Shape::new(&[1, M, K], DType::F32));
    let w = g.param("w", Shape::new(&[N, K], DType::I8));
    let s = g.param("s", Shape::new(&[N], DType::F32));
    let y = g.dyn_quant_matmul(x, w, s);
    g.set_outputs(vec![y]);
    g
}

fn run(device: Device, g: Graph) -> Vec<f32> {
    let (x, w, ws) = data();
    let mut c = Session::new(device).compile(g);
    c.set_param_typed("w", &w, DType::I8);
    c.set_param("s", &ws);
    c.run(&[("x", &x)]).remove(0)
}

fn reference() -> Vec<f32> {
    let (x, w, ws) = data();
    let mut out = vec![0f32; M * N];
    for r in 0..M {
        let row = &x[r * K..(r + 1) * K];
        let hi = row
            .iter()
            .fold(f32::NEG_INFINITY, |a, &b| a.max(b))
            .max(0.0);
        let lo = (-row.iter().fold(f32::INFINITY, |a, &b| a.min(b))).max(0.0);
        let s = ((hi + lo) / 255.0).clamp(f32::MIN_POSITIVE, f32::MAX);
        let zp = (lo / s).clamp(0.0, 255.0).round_ties_even();
        for j in 0..N {
            let mut acc = 0i32;
            for p in 0..K {
                let q = ((row[p] / s).round_ties_even() + zp).clamp(0.0, 255.0) - zp;
                acc += q as i32 * i32::from(w[j * K + p] as i8);
            }
            out[r * N + j] = acc as f32 * (s * ws[j]);
        }
    }
    out
}

#[test]
fn cpu_kernel_and_common_lowering_match_the_contract() {
    let want = reference();
    assert_eq!(run(Device::Cpu, graph()), want, "native CPU kernel");
    let lowered = LowerDynQuantMatMul.run(graph());
    assert_eq!(run(Device::Cpu, lowered), want, "common lowering on CPU");
}

#[test]
fn every_available_backend_matches() {
    let _gpu = common::serialize_gpu();
    let want = reference();
    for device in rlx_runtime::available_devices() {
        let got = run(device, graph());
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err <= 1e-6, "{device:?}: max |Δ| {err}");
    }
}

#[test]
fn inside_a_scan_body() {
    use rlx_ir::Op;
    use rlx_ir::infer::GraphExt;
    // Carry h [M·N]; each step h ← DynQuantMatMul(x_t, w, s) + h, with the
    // weights broadcast into the body as int8.
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let mut body = Graph::new("step");
    let h = body.input("h", f(&[M * N]));
    let w = body.input("w", Shape::new(&[N, K], DType::I8));
    let s = body.input("s", f(&[N]));
    let xt = body.input("x_t", f(&[M * K]));
    let xt = body.reshape_(xt, vec![M as i64, K as i64]);
    let y = body.dyn_quant_matmul(xt, w, s);
    let y = body.reshape_(y, vec![(M * N) as i64]);
    let h2 = body.add(y, h);
    body.set_outputs(vec![h2]);

    let mut g = Graph::new("scan");
    let h0 = g.input("h0", f(&[M * N]));
    let w = g.param("w", Shape::new(&[N, K], DType::I8));
    let s = g.param("s", f(&[N]));
    let xs = g.input("xs", f(&[2, M * K]));
    let out = g.add_node(
        Op::Scan {
            body: Box::new(body),
            length: 2,
            save_trajectory: false,
            num_bcast: 2,
            num_xs: 1,
            num_checkpoints: 0,
        },
        vec![h0, w, s, xs],
        f(&[M * N]),
    );
    g.set_outputs(vec![out]);

    let (x, wb, ws) = data();
    let mut xs = x.clone();
    xs.extend_from_slice(&x);
    let mut c = Session::new(Device::Cpu).compile(g);
    c.set_param_typed("w", &wb, DType::I8);
    c.set_param("s", &ws);
    let got = c.run(&[("h0", &[0.0; M * N]), ("xs", &xs)]).remove(0);
    let want: Vec<f32> = reference().iter().map(|v| v + v).collect();
    assert_eq!(got, want);
}
