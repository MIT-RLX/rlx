// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! LDLQ error feedback against plain rounding, its bytes, and the Hessian tap.
#![cfg(feature = "ldlq")]

use std::rc::Rc;

use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_quantc::Code;
use rlx_quantc::ldlq::{self, HessianTap};
use rlx_runtime::{Device, Session};

fn rand(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

/// `n` inputs of `cols` correlated features (a random mixing of fewer
/// sources plus noise), and their mean `x xᵀ`.
fn correlated(n: usize, cols: usize) -> (Vec<f32>, Vec<f64>) {
    let k = cols / 4;
    let z = rand(n * k, 11, 2.0);
    let a = rand(k * cols, 12, 1.0);
    let noise = rand(n * cols, 13, 0.05);
    let mut x = vec![0f32; n * cols];
    for r in 0..n {
        for c in 0..cols {
            let mut s = noise[r * cols + c];
            for j in 0..k {
                s += z[r * k + j] * a[j * cols + c];
            }
            x[r * cols + c] = s;
        }
    }
    let mut h = vec![0f64; cols * cols];
    for r in 0..n {
        for i in 0..cols {
            let xi = x[r * cols + i] as f64;
            for j in 0..cols {
                h[i * cols + j] += xi * x[r * cols + j] as f64;
            }
        }
    }
    h.iter_mut().for_each(|v| *v /= n as f64);
    (x, h)
}

#[test]
fn ldlq_beats_rounding_in_output_error() {
    let (rows, cols) = (48, 512);
    let (_, h) = correlated(1024, cols);
    let w = rand(rows * cols, 21, 0.1);
    let qw: Vec<f32> = (0..cols).map(|i| h[i * cols + i] as f32).collect();
    for name in ["Q4_K", "Q3_K", "Q2_K", "Q4_0", "IQ2_XXS", "Q8_0"] {
        let c: Code = name.parse().unwrap();
        let rtn = c.round_trip_weighted(&w, cols, Some(&qw)).unwrap();
        let (q, bytes) = ldlq::quantize(&w, rows, cols, &h, c, Some(&qw), 0.01).unwrap();
        // The bytes are the code's own tensor of exactly these values.
        assert_eq!(c.decode(&bytes, rows * cols).unwrap(), q, "{name}");
        let e_rtn = ldlq::weighted_error(&w, &rtn, rows, cols, &h);
        let e_ldlq = ldlq::weighted_error(&w, &q, rows, cols, &h);
        eprintln!("{name}: LDLQ / rounding = {:.3}", e_ldlq / e_rtn);
        assert!(
            e_ldlq < 0.8 * e_rtn,
            "{name}: LDLQ {e_ldlq:.4e} vs rounding {e_rtn:.4e}"
        );
    }
}

#[test]
fn hessian_tap_is_the_mean_outer_product() {
    let (n, cols, out) = (24usize, 64usize, 8usize);
    let mut g = Graph::new("h");
    let x = g.input("x", Shape::new(&[n, cols], DType::F32));
    let w = g.param("w", Shape::new(&[cols, out], DType::F32));
    let y = g.mm(x, w);
    g.set_outputs(vec![y]);
    let xs = rand(n * cols, 5, 1.0);
    let tap = Rc::new(HessianTap::new(4096));
    rlx_runtime::taps::with_tap(tap.clone(), || {
        let mut c = Session::new(Device::Cpu).compile(g);
        c.set_param("w", &rand(cols * out, 6, 1.0));
        c.run(&[("x", &xs)]);
        c.run(&[("x", &xs)]);
    });
    let h = &tap.hessians()["w"];
    for i in 0..cols {
        for j in 0..cols {
            let want: f64 = (0..n)
                .map(|r| xs[r * cols + i] as f64 * xs[r * cols + j] as f64)
                .sum::<f64>()
                / n as f64;
            assert!((h[i * cols + j] - want).abs() < 1e-6 * want.abs().max(1.0));
        }
    }
}

/// A small MLP LM: per-item KL with LDLQ-placed codes is lower than with
/// rounding, item by item at the low widths, on the same calibration.
#[test]
fn ldlq_lowers_measured_kl_on_a_graph() {
    use rlx_quantc::{Measurer, item};
    use std::collections::HashMap;
    let (s, d, f, v) = (32usize, 256usize, 512usize, 256usize);
    let f32s = |dims: &[usize]| Shape::new(dims, DType::F32);
    let mut g = Graph::new("lm");
    let t = g.input("tokens", Shape::new(&[s], DType::I32));
    let emb = g.param("embed", f32s(&[v, d]));
    let x = g.gather_(emb, t, 0);
    let up = g.param("up", f32s(&[d, f]));
    let h = g.mm(x, up);
    let h = g.gelu(h);
    let down = g.param("down", f32s(&[f, d]));
    let h = g.mm(h, down);
    let x = g.add(x, h);
    let head = g.param("head", f32s(&[d, v]));
    let y = g.mm(x, head);
    g.set_outputs(vec![y]);
    let params = HashMap::from([
        ("embed".to_string(), rand(v * d, 1, 2.0)),
        ("up".to_string(), rand(d * f, 2, 0.3)),
        ("down".to_string(), rand(f * d, 3, 0.3)),
        ("head".to_string(), rand(d * v, 4, 0.4)),
    ]);
    let batches: Vec<_> = (0..4)
        .map(|b| {
            let t: Vec<f32> = rand(s, 50 + b, 1.0)
                .iter()
                .map(|x| ((x + 0.5) * v as f32).floor().clamp(0.0, (v - 1) as f32))
                .collect();
            vec![("tokens".to_string(), t)]
        })
        .collect::<Vec<_>>();
    let tap = Rc::new(HessianTap::new(4096));
    rlx_runtime::taps::with_tap(tap.clone(), || {
        let mut c = Session::new(Device::Cpu).compile(g.clone());
        for (n, w) in &params {
            c.set_param(n, w);
        }
        for b in &batches {
            c.run(&[("tokens", &b[0].1)]);
        }
    });
    let items: Vec<_> = item::discover(&g, 0)
        .into_iter()
        .filter(|i| i.layout == rlx_quantc::Layout::Transposed)
        .collect();
    let menu = Code::parse_menu("Q2_K,Q3_K").unwrap();
    let session = Session::new(Device::Cpu);
    let mut plain = Measurer::new(&session, g.clone(), params.clone(), batches.clone(), 0).unwrap();
    let mut placed = Measurer::new(&session, g, params, batches, 0)
        .unwrap()
        .with_hessians(tap.hessians());
    let a = plain.measure(&items, &menu, |_| {}).unwrap();
    let b = placed.measure(&items, &menu, |_| {}).unwrap();
    let total = |m: &rlx_quantc::Measurements| m.records.iter().map(|r| r.kl).sum::<f64>();
    eprintln!(
        "summed KL: rounding {:.5}, LDLQ {:.5}",
        total(&a),
        total(&b)
    );
    assert!(total(&b) < 0.9 * total(&a));
}
