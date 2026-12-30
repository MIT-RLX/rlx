// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The step graph on every available backend, against the host sampler.
//!
//! ```sh
//! cargo test -p rlx-bounded-es --release --features metal,gpu,mlx --test device -- --nocapture
//! ```

use rlx_bounded_es::{
    BoundedEs, DeviceConfig, DeviceSampler, GraphError, Noise, Sde, log_density_from_score,
    step_graph, value_graph_from_score,
};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::Activation;
use rlx_ir::{DType, Graph, NodeId, Shape};
use rlx_runtime::{Device, Session, available_devices};

fn f32s(dims: &[usize]) -> Shape {
    Shape::new(dims, DType::F32)
}

fn sin(g: &mut Graph, x: NodeId) -> NodeId {
    let s = g.shape(x).clone();
    g.activation(Activation::Sin, x, s)
}

const W: [f32; 6] = [0.9, -0.4, 0.2, 0.7, -0.5, 0.3];

/// `J = ½‖x W‖² + ¼ Σ (x − sin t)²`, `x: [n, 3]`, `W: [3, 2]` a param.
fn value_graph(n: usize) -> Graph {
    let mut g = Graph::new("value");
    let x = g.input("x", f32s(&[n, 3]));
    let t = g.input("t", f32s(&[1]));
    let w = g.param("w", f32s(&[3, 2]));
    let y = g.mm(x, w);
    let y2 = g.mul(y, y);
    let a = g.sum(y2, vec![1], false);
    let c = sin(&mut g, t);
    let e = g.sub(x, c);
    let e2 = g.mul(e, e);
    let b = g.sum(e2, vec![1], false);
    let (ha, hb) = (g.constant(0.5, DType::F32), g.constant(0.25, DType::F32));
    let a = g.mul(a, ha);
    let b = g.mul(b, hb);
    let j = g.add(a, b);
    g.set_outputs(vec![j]);
    g
}

fn value_host(x: &[f64], t: f64, out: &mut [f64]) {
    for (r, out) in x.as_chunks::<3>().0.iter().zip(out) {
        let y = |c: usize| (0..3).map(|i| r[i] * W[2 * i + c] as f64).sum::<f64>();
        let e: f64 = r.iter().map(|x| (x - t.sin()).powi(2)).sum();
        *out = 0.5 * (y(0).powi(2) + y(1).powi(2)) + 0.25 * e;
    }
}

/// `f = −½ x (1 + t)`, with a rank-0 time.
fn drift_graph(n: usize) -> Graph {
    let mut g = Graph::new("drift");
    let x = g.input("x", f32s(&[n, 3]));
    let t = g.input("t", Shape::scalar(DType::F32));
    let h = g.constant(-0.5, DType::F32);
    let xt = g.mul(x, t);
    let s = g.add(x, xt);
    let f = g.mul(s, h);
    g.set_outputs(vec![f]);
    g
}

fn start(n: usize) -> Vec<f32> {
    (0..3 * n)
        .map(|i| 1.5 * (1.3 * i as f32 + 0.2).sin())
        .collect()
}

/// Same noise in, same chains out: the graph is the host sampler on every
/// backend, over a step count that does not divide into the unroll.
#[test]
fn graph_follows_the_host_sampler() {
    let n = 7;
    let es = BoundedEs::new(0.25, 1.0, 150.0).gains(1.5, 2.0).seed(3);
    let g = |t: f64| 0.4 + 0.3 * t;
    let x0 = start(n);
    let x0_f64: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
    let sde = Sde::new(g).with_drift(|x, t, out| {
        for (o, x) in out.iter_mut().zip(x) {
            *o = -0.5 * x * (1.0 + t);
        }
    });
    let want = es.sample(&x0_f64, 3, &sde, value_host).x;
    assert_ne!(es.schedule(3).steps % 16, 0);
    for device in available_devices() {
        for unroll in [1, 16] {
            let config = DeviceConfig {
                unroll,
                noise: Some(Noise::Host),
                ..Default::default()
            };
            let (value, drift) = (value_graph(n), drift_graph(n));
            let mut s = DeviceSampler::new(device, &value, Some(&drift), 1.5, config).unwrap();
            s.set_param("w", &W);
            let got = s.sample(&es, &x0, g);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (*a as f64 - b).abs())
                .fold(0.0, f64::max);
            println!(
                "{device:?} unroll {unroll}: max |Δ| {worst:.1e}, resident {}",
                s.resident()
            );
            assert!(worst < 1e-3, "{device:?} unroll {unroll}: off by {worst:e}");
            // A second run starts over, whatever the first left on the device.
            assert_eq!(s.sample(&es, &x0, g), got, "{device:?}: not repeatable");
        }
    }
}

/// In-graph noise samples the right distribution. Reusing a run's draws would
/// show as a variance several times too large.
#[test]
fn device_noise_samples_the_target() {
    let (n, d) = (1000, 2);
    let mut value = Graph::new("half_square");
    let x = value.input("x", f32s(&[n, d]));
    let x2 = value.mul(x, x);
    let s = value.sum(x2, vec![1], true);
    let h = value.constant(0.5, DType::F32);
    let j = value.mul(s, h);
    value.set_outputs(vec![j]);
    let es = BoundedEs::new(0.0, 4.0, 300.0).seed(5);
    for device in available_devices() {
        let config = DeviceConfig {
            noise: Some(Noise::Device),
            ..Default::default()
        };
        let mut s = DeviceSampler::new(device, &value, None, 1.0, config).unwrap();
        let x = s.sample(&es, &vec![2.0; n * d], |_| std::f64::consts::SQRT_2);
        for i in 0..d {
            let c: Vec<f64> = x.iter().skip(i).step_by(d).map(|&v| v as f64).collect();
            let mean = c.iter().sum::<f64>() / n as f64;
            let var = c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
            println!("{device:?} x{i}: mean {mean:.3}, variance {var:.3}");
            // 4 standard errors, plus the dither: all chains sit up to
            // g/√ω = 0.08 off the limit, in phase.
            assert!(mean.abs() < 0.25, "{device:?}: mean {mean}");
            assert!((var - 1.0).abs() < 0.3, "{device:?}: variance {var}");
        }
        let other = s.sample(&es.clone().seed(6), &vec![2.0; n * d], |_| 1.0);
        assert_ne!(x, other);
    }
}

/// The line-integral graph is the host line integral.
#[test]
fn score_graph_matches_the_host_line_integral() {
    let (n, q) = (5, 6);
    let mut score = Graph::new("score");
    let x = score.input("x", f32s(&[n * q, 3]));
    let t = score.input("t", f32s(&[1, 1]));
    let sx = sin(&mut score, x);
    let s = score.mul(sx, t);
    score.set_outputs(vec![s]);
    let g = value_graph_from_score(&score, q, -1.0).unwrap();
    assert!(step_graph(&g, None, 1.0, 2, Noise::Device).is_ok());

    let x0 = start(n);
    let mut want = vec![0.0; n];
    let x0_f64: Vec<f64> = x0.iter().map(|&v| v as f64).collect();
    let host_score = |x: &[f64], t: f64, out: &mut [f64]| {
        out.iter_mut().zip(x).for_each(|(o, x)| *o = x.sin() * t);
    };
    log_density_from_score(3, q, None, host_score)(&x0_f64, 0.7, &mut want);
    let got = Session::new(Device::Cpu)
        .compile(g)
        .run(&[("x", &x0), ("t", &[0.7])]);
    for (a, b) in got[0].iter().zip(&want) {
        assert!((*a as f64 + b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn model_graphs_that_break_the_contract_are_refused() {
    let build = |g: &Graph| step_graph(g, None, 1.0, 1, Noise::Device).map(|_| ());
    let mut extra = Graph::new("extra");
    let x = extra.input("x", f32s(&[4, 2]));
    let c = extra.input("class", f32s(&[4, 2]));
    let y = extra.mul(x, c);
    let j = extra.sum(y, vec![1], false);
    extra.set_outputs(vec![j]);
    assert!(matches!(build(&extra), Err(GraphError::Model(m)) if m.contains("class")));

    let mut vector = Graph::new("vector");
    let x = vector.input("x", f32s(&[4, 2]));
    vector.set_outputs(vec![x]);
    assert!(matches!(build(&vector), Err(GraphError::Model(m)) if m.contains("must return")));

    let drift = drift_graph(9);
    let err = step_graph(&value_graph(7), Some(&drift), 1.0, 1, Noise::Device);
    assert!(matches!(err, Err(GraphError::Model(m)) if m.contains("[9, 3]")));
}
