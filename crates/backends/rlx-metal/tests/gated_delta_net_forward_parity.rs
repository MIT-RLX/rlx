// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Metal `Op::GatedDeltaNet` against the CPU kernel, outputs and carried
//! state: state size 16 takes the one-thread-per-head kernel, 64 and 128 the
//! simdgroup one, each with both gate modes, with and without a carry.

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

const B: usize = 2;
const S: usize = 9;
const H: usize = 3;

fn hashed(seed: u64, i: usize) -> f32 {
    let mut x = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    ((x >> 40) as f32) / 8_388_608.0 - 1.0
}

fn run(device: Device, n: usize, gate_per_channel: bool, carry_state: bool) -> Vec<Vec<f32>> {
    let f = DType::F32;
    let bshn = Shape::new(&[B, S, H, n], f);
    let bsh = Shape::new(&[B, S, H], f);
    let gate_shape = if gate_per_channel { &bshn } else { &bsh };
    let mut g = Graph::new("gdn_forward");
    let mut inputs = vec![
        g.input("q", bshn.clone()),
        g.input("k", bshn.clone()),
        g.input("v", bshn.clone()),
        g.input("g", gate_shape.clone()),
        g.input("beta", bsh.clone()),
    ];
    if carry_state {
        inputs.push(g.input("state", Shape::new(&[B, H, n, n], f)));
    }
    let state = inputs.get(5).copied();
    let y = g.add_node(
        Op::GatedDeltaNet {
            state_size: n,
            carry_state,
            gate_per_channel,
        },
        inputs,
        bshn,
    );
    let mut outs = vec![y];
    if let Some(state) = state {
        // The op updates `state` in place; read it after `y`.
        let zero = g.add_node(
            Op::Constant {
                data: 0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], f),
        );
        let sum = g.sum(y, vec![0, 1, 2, 3], false);
        let dep = g.mul(sum, zero);
        outs.push(g.add(state, dep));
    }
    g.set_outputs(outs);

    let (qkv, heads) = (B * S * H * n, B * S * H);
    let fill = |seed, len, at: f32, by: f32| -> Vec<f32> {
        (0..len).map(|i| at + by * hashed(seed, i)).collect()
    };
    // Keys and queries near unit length, decay below 1.
    let unit = (n as f32).powf(-0.5);
    let q = fill(1, qkv, 0.0, unit);
    let k = fill(2, qkv, 0.0, unit);
    let v = fill(3, qkv, 0.0, 0.8);
    let gate = fill(4, if gate_per_channel { qkv } else { heads }, -0.4, 0.15);
    let beta = fill(5, heads, 0.5, 0.2);
    let state = fill(6, B * H * n * n, 0.0, 0.1);
    let mut feeds: Vec<(&str, &[f32])> = vec![
        ("q", &q),
        ("k", &k),
        ("v", &v),
        ("g", &gate),
        ("beta", &beta),
    ];
    if carry_state {
        feeds.push(("state", &state));
    }
    Session::new(device).compile(g).run(&feeds)
}

#[test]
fn metal_scan_matches_cpu() {
    for n in [16, 64, 128] {
        for gate_per_channel in [false, true] {
            for carry in [false, true] {
                let cpu = run(Device::Cpu, n, gate_per_channel, carry);
                let metal = run(Device::Metal, n, gate_per_channel, carry);
                assert_eq!(cpu.len(), 1 + carry as usize);
                for (what, (c, m)) in ["output", "state"].iter().zip(cpu.iter().zip(&metal)) {
                    assert_eq!(c.len(), m.len());
                    let peak = c.iter().fold(0f32, |a, x| a.max(x.abs()));
                    let worst = c.iter().zip(m).fold(0f32, |a, (x, y)| {
                        let d = (x - y).abs();
                        if d.is_nan() { f32::INFINITY } else { a.max(d) }
                    });
                    assert!(
                        peak > 0.0 && worst <= 2e-6 * peak.max(1.0),
                        "n {n}, per-channel {gate_per_channel}, carry {carry}, {what}: \
                         {worst} (peak {peak})"
                    );
                }
            }
        }
    }
}
