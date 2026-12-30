// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Langevin sampling of a four-mode Gaussian mixture from energy values, on
//! the host and on every available device.
//!
//! ```sh
//! cargo run --release -p rlx-bounded-es --example four_modes --features metal
//! ```

use std::time::Instant;

use rlx_bounded_es::{BoundedEs, DeviceConfig, DeviceSampler, Noise, Sde};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::Activation;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::available_devices;

const MODES: [[f64; 2]; 4] = [[1.5, 1.5], [-1.5, 1.5], [-1.5, -1.5], [1.5, -1.5]];
const WIDTH: f64 = 0.5;

/// `−log Σ_m exp(−‖x − μ_m‖² / 2σ²)`.
fn energy(x: &[f64], _t: f64, out: &mut [f64]) {
    for (x, out) in x.as_chunks::<2>().0.iter().zip(out) {
        let p: f64 = MODES
            .iter()
            .map(|m| (x[0] - m[0]).powi(2) + (x[1] - m[1]).powi(2))
            .map(|r2| (-r2 / (2.0 * WIDTH * WIDTH)).exp())
            .sum();
        *out = -p.ln();
    }
}

fn energy_graph(n: usize) -> Graph {
    let f = DType::F32;
    let mut g = Graph::new("four_modes");
    let x = g.input("x", Shape::new(&[n, 2], f));
    let column = Shape::new(&[n, 1], f);
    let scale = g.constant(-1.0 / (2.0 * WIDTH * WIDTH), f);
    let coords = [g.narrow_(x, 1, 0, 1), g.narrow_(x, 1, 1, 1)];
    let mut p = None;
    for m in MODES {
        let mut r2 = None;
        for (c, m) in coords.iter().zip(m) {
            let m = g.constant(m, f);
            let e = g.sub(*c, m);
            let e2 = g.mul(e, e);
            r2 = Some(r2.map_or(e2, |r| g.add(r, e2)));
        }
        let e = g.mul(r2.unwrap(), scale);
        let e = g.activation(Activation::Exp, e, column.clone());
        p = Some(p.map_or(e, |p| g.add(p, e)));
    }
    let l = g.activation(Activation::Log, p.unwrap(), column.clone());
    let j = g.activation(Activation::Neg, l, column);
    g.set_outputs(vec![j]);
    g
}

/// Share of chains per quadrant, and their rms distance from its mode over σ
/// (1 when each mode is sampled exactly).
fn report(name: &str, x: &[f64], seconds: f64, steps: usize) {
    let n = x.len() / 2;
    let mut count = [0usize; 4];
    let mut r2 = 0.0;
    for x in x.as_chunks::<2>().0.iter() {
        let m = (0..4)
            .find(|&m| (0..2).all(|i| x[i].is_sign_negative() == (MODES[m][i] < 0.0)))
            .unwrap();
        count[m] += 1;
        r2 += (x[0] - MODES[m][0]).powi(2) + (x[1] - MODES[m][1]).powi(2);
    }
    let share = count.map(|c| format!("{:.3}", c as f64 / n as f64));
    let spread = (r2 / (2 * n) as f64).sqrt() / WIDTH;
    println!(
        "{name:<10} modes [{}]  spread {spread:.3}  {seconds:6.2} s  {:.0} µs/step",
        share.join(" "),
        1e6 * seconds / steps as f64
    );
}

fn main() {
    let n: usize = std::env::args().nth(1).map_or(4000, |a| {
        a.parse()
            .expect("usage: four_modes [chains] [host-noise | device-noise]")
    });
    let noise = match std::env::args().nth(2).as_deref() {
        Some("device-noise") => Some(Noise::Device),
        Some("host-noise") => Some(Noise::Host),
        _ => None,
    };
    let es = BoundedEs::new(0.0, 5.0, 1000.0);
    let steps = es.schedule(2).steps;
    println!("{n} chains, {steps} steps");
    let x0: Vec<f64> = (0..2 * n).map(|i| 2.0 * (1.7 * i as f64).sin()).collect();

    let t = Instant::now();
    let run = es.sample(&x0, 2, &Sde::langevin(), energy);
    report("host f64", &run.x, t.elapsed().as_secs_f64(), steps);

    let x0: Vec<f32> = x0.iter().map(|&v| v as f32).collect();
    let graph = energy_graph(n);
    for device in available_devices() {
        let config = DeviceConfig {
            noise,
            ..Default::default()
        };
        let mut s = DeviceSampler::new(device, &graph, None, 1.0, config).expect("step graph");
        let t = Instant::now();
        let x = s.sample(&es, &x0, |_| std::f64::consts::SQRT_2);
        let seconds = t.elapsed().as_secs_f64();
        let x: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        report(&format!("{device:?}"), &x, seconds, steps);
    }
}
