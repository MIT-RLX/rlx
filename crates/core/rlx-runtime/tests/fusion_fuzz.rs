// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Random small graphs, each run as it is and with every node kept as an
//! output. Nothing can be fused away in the second, so a pattern that matches
//! where it should not (a bias that broadcasts, an operand of another shape)
//! shows as a difference.
//!
//! `FUSION_FUZZ=<cases>` runs more than the default; `FUSION_FUZZ_SEED` runs
//! one.

#![cfg(feature = "cpu")]

use rlx_ir::infer::GraphExt;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use rlx_opt::autodiff::grad_with_loss;
use rlx_runtime::{Device, Session};

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as usize % n
    }
}

struct Net {
    g: Graph,
    rng: Rng,
    /// Weights by name, and inputs.
    params: Vec<(String, Vec<f32>)>,
    inputs: Vec<(String, Vec<f32>)>,
}

impl Net {
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.rng.below(4001) as f32 - 2000.0) / 1000.0)
            .collect()
    }

    fn leaf(&mut self, dims: &[usize]) -> NodeId {
        let v = self.values(dims.iter().product());
        let shape = Shape::new(dims, DType::F32);
        if self.rng.below(2) == 0 {
            let name = format!("w{}", self.params.len());
            self.params.push((name.clone(), v));
            self.g.param(name, shape)
        } else {
            let name = format!("x{}", self.inputs.len());
            self.inputs.push((name.clone(), v));
            self.g.input(name, shape)
        }
    }

    fn dims(&self, x: NodeId) -> Vec<usize> {
        let dims = self.g.shape(x).dims().iter();
        dims.map(|d| d.unwrap_static()).collect()
    }

    /// A shape that broadcasts against `dims`: some axes one long, some
    /// leading axes missing.
    fn broadcastable(&mut self, dims: &[usize]) -> Vec<usize> {
        let mut out = dims.to_vec();
        match self.rng.below(4) {
            0 => {}
            1 => {
                out.drain(..self.rng.below(dims.len()));
            }
            _ => {
                for d in &mut out {
                    if self.rng.below(2) == 0 {
                        *d = 1;
                    }
                }
                let keep = 1 + self.rng.below(out.len());
                out.drain(..out.len() - keep);
            }
        }
        out
    }

    /// Something to combine `x` with: an earlier node that broadcasts, or a leaf.
    fn partner(&mut self, x: NodeId) -> NodeId {
        let dims = self.dims(x);
        let fits = |d: &[usize]| {
            d.len() <= dims.len()
                && (d.iter().rev())
                    .zip(dims.iter().rev())
                    .all(|(a, b)| a == b || *a == 1)
        };
        let old: Vec<NodeId> = (self.g.nodes().iter())
            .map(|n| n.id)
            .filter(|&i| fits(&self.dims(i)))
            .collect();
        if !old.is_empty() && self.rng.below(2) == 0 {
            return old[self.rng.below(old.len())];
        }
        let shape = self.broadcastable(&dims);
        self.leaf(&shape)
    }

    fn binary(&mut self, x: NodeId, y: NodeId, kind: usize) -> NodeId {
        let (a, b) = if self.rng.below(2) == 0 {
            (x, y)
        } else {
            (y, x)
        };
        match kind {
            0 | 1 => self.g.add(a, b),
            2 => self.g.sub(a, b),
            _ => self.g.mul(a, b),
        }
    }

    fn activation(&mut self, x: NodeId) -> NodeId {
        match self.rng.below(6) {
            0 => self.g.relu(x),
            1 => self.g.gelu(x),
            2 | 3 => self.g.silu(x),
            4 => self.g.tanh(x),
            _ => self.g.sigmoid(x),
        }
    }

    fn matmul(&mut self, x: NodeId) -> NodeId {
        let from = *self.dims(x).last().unwrap();
        let to = [4, 6, 6][self.rng.below(3)];
        let w = self.leaf(&[from, to]);
        self.g.mm(x, w)
    }

    fn norm(&mut self, x: NodeId) -> NodeId {
        let d = *self.dims(x).last().unwrap();
        let (gamma, beta) = (self.leaf(&[d]), self.leaf(&[d]));
        if self.rng.below(2) == 0 {
            self.g.ln(x, gamma, beta, 1e-5)
        } else {
            self.g.rms_norm(x, gamma, beta, 1e-5)
        }
    }

    /// Self-attention with two heads, from one projection or three.
    fn attention(&mut self, x: NodeId) -> NodeId {
        let d = self.dims(x);
        let (b, s, heads, dim) = (d[0], d[1], 2, 4);
        let width = heads * dim;
        let split = |net: &mut Net, x: NodeId| {
            let x = (net.g).reshape_(x, [b, s, heads, dim].map(|d| d as i64).to_vec());
            net.g.transpose_(x, vec![0, 2, 1, 3])
        };
        let qkv: Vec<NodeId> = if self.rng.below(2) == 0 {
            let w = self.leaf(&[d[2], 3 * width]);
            let all = self.g.mm(x, w);
            (0..3)
                .map(|i| self.g.narrow_(all, 2, i * width, width))
                .collect()
        } else {
            (0..3)
                .map(|_| {
                    let w = self.leaf(&[d[2], width]);
                    self.g.mm(x, w)
                })
                .collect()
        };
        let mask = [MaskKind::None, MaskKind::Causal][self.rng.below(2)];
        let shape = |g: &Graph, q: NodeId| g.shape(q).clone();
        if self.rng.below(2) == 0 {
            let y = shape(&self.g, qkv[0]);
            return (self.g).attention_kind(qkv[0], qkv[1], qkv[2], heads, dim, mask, y);
        }
        let [q, k, v] = [qkv[0], qkv[1], qkv[2]].map(|x| split(self, x));
        let y = shape(&self.g, q);
        let y = self.g.attention_kind(q, k, v, heads, dim, mask, y);
        let y = self.g.transpose_(y, vec![0, 2, 1, 3]);
        self.g.reshape_(y, [b, s, width].map(|d| d as i64).to_vec())
    }

    fn step(&mut self, x: NodeId) -> NodeId {
        let dims = self.dims(x);
        let rank = dims.len();
        match self.rng.below(20) {
            0..=2 => {
                let y = self.partner(x);
                let kind = self.rng.below(4);
                self.binary(x, y, kind)
            }
            3 => self.activation(x),
            4 | 5 => {
                // A linear layer, with what a bias may look like.
                let y = self.matmul(x);
                let b = self.partner(y);
                let y = self.binary(y, b, 0);
                if self.rng.below(2) == 0 {
                    self.activation(y)
                } else {
                    y
                }
            }
            6 => self.matmul(x),
            7 => self.norm(x),
            8 => {
                // A residual, then its norm.
                let y = self.partner(x);
                let y = self.binary(x, y, 0);
                self.norm(y)
            }
            9 => {
                // A gate: two linears, one through an activation.
                let w = self.leaf(&[dims[rank - 1], 6]);
                let v = self.leaf(&[dims[rank - 1], 6]);
                let (a, b) = (self.g.mm(x, w), self.g.mm(x, v));
                let b = self.activation(b);
                self.binary(a, b, 3)
            }
            10 => {
                let (scale, shift) = (self.partner(x), self.partner(x));
                let one = self.g.constant(1.0, DType::F32);
                let scale = self.g.add(one, scale);
                let y = self.binary(x, scale, 3);
                self.binary(y, shift, 0)
            }
            11 if rank >= 2 => {
                let mut perm: Vec<usize> = (0..rank).collect();
                perm.swap(rank - 1, rank - 2);
                self.g.transpose_(x, perm)
            }
            12 if rank == 3 => {
                let to = [(dims[0] * dims[1]) as i64, dims[2] as i64];
                self.g.reshape_(x, to.to_vec())
            }
            13 | 14 => {
                let axis = self.rng.below(rank);
                self.g.sm(x, axis as i32)
            }
            15 => {
                let (axis, exclusive) = (self.rng.below(rank) as i32, self.rng.below(2) == 0);
                let shape = self.g.shape(x).clone();
                self.g.cumsum(x, axis, exclusive, shape)
            }
            16 if dims[rank - 1] >= 4 => {
                // Split along the features, and join in either order.
                let half = dims[rank - 1] / 2;
                let a = self.g.narrow_(x, rank - 1, 0, half);
                let b = self.g.narrow_(x, rank - 1, half, dims[rank - 1] - half);
                let b = self.activation(b);
                self.g.concat_(vec![b, a], rank - 1)
            }
            17 => {
                let axis = self.rng.below(rank);
                let mean = self.g.mean(x, vec![axis], true);
                self.binary(x, mean, 2)
            }
            18 if rank == 3 => self.attention(x),
            _ => self.activation(x),
        }
    }
}

fn run(net: &Net, g: &Graph, outputs: Vec<NodeId>) -> Vec<Vec<f32>> {
    let mut g = g.clone();
    g.set_outputs(outputs);
    let mut compiled = Session::new(Device::Cpu).compile(g.clone());
    for (name, v) in &net.params {
        compiled.set_param(name, v);
    }
    let mut inputs: Vec<(&str, &[f32])> = (net.inputs.iter())
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    if g.input_id("d_output").is_some() {
        inputs.push(("d_output", &[1.0]));
    }
    compiled.run(&inputs)
}

fn net(seed: u64) -> (Net, NodeId) {
    let mut net = Net {
        g: Graph::new("fuzz"),
        rng: Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1),
        params: Vec::new(),
        inputs: Vec::new(),
    };
    let dims: &[usize] = [&[2, 4, 6][..], &[1, 4, 6], &[4, 6], &[1, 6]][net.rng.below(4)];
    let v = net.values(dims.iter().product());
    net.inputs.push(("x0".into(), v));
    let mut x = net.g.input("x0", Shape::new(dims, DType::F32));
    for _ in 0..2 + net.rng.below(5) {
        x = net.step(x);
    }
    (net, x)
}

/// `outputs` of `g` alone, against the same with every computed node kept.
fn compare(net: &Net, g: &Graph, outputs: &[NodeId]) -> Result<(), String> {
    let inner: Vec<NodeId> = (g.nodes().iter())
        .filter(|n| {
            !matches!(
                n.op,
                Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
            )
        })
        .map(|n| n.id)
        .collect();
    let quiet = |outputs: Vec<NodeId>| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(net, g, outputs)))
            .map_err(|_| "panicked".to_string())
    };
    let whole = quiet(outputs.to_vec())?;
    let all = quiet(inner.clone())?;
    // A sum that cancels keeps the rounding of its terms.
    let largest = |v: &[f32]| v.iter().fold(0f32, |m, v| m.max(v.abs()));
    let terms = all.iter().fold(1f32, |m, v| m.max(largest(v)));
    let mut moved = None;
    for (whole, id) in whole.iter().zip(outputs) {
        let Some(at) = inner.iter().position(|i| i == id) else {
            continue;
        };
        let kept = &all[at];
        if whole.len() != kept.len() {
            return Err(format!("{} values, not {}", whole.len(), kept.len()));
        }
        let tolerance = 2e-4 * largest(kept) + 2e-6 * terms;
        for (i, (a, b)) in whole.iter().zip(kept).enumerate() {
            if a.is_finite() != b.is_finite() || (a - b).abs() > tolerance {
                // Unless rounding alone does as much to this graph.
                if moved.is_none() {
                    moved = Some(run(&nudged(net), g, inner.clone()));
                }
                let by = (moved.iter().flat_map(|m| m[at].iter().zip(kept)))
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                if a.is_finite() && b.is_finite() && (a - b).abs() <= 8.0 * by {
                    continue;
                }
                return Err(format!("{id}, value {i}: {a}, not {b}\n{g}"));
            }
        }
    }
    Ok(())
}

/// `net` with every input and parameter off by about one rounding error.
fn nudged(net: &Net) -> Net {
    let nudge = |all: &[(String, Vec<f32>)]| {
        (all.iter())
            .map(|(n, v)| {
                let v = (v.iter().enumerate())
                    .map(|(i, x)| x * (1.0 + [f32::EPSILON, -f32::EPSILON][i % 2]))
                    .collect();
                (n.clone(), v)
            })
            .collect()
    };
    Net {
        g: net.g.clone(),
        rng: Rng(1),
        params: nudge(&net.params),
        inputs: nudge(&net.inputs),
    }
}

fn forward(seed: u64) -> Result<(), String> {
    let (net, x) = net(seed);
    compare(&net, &net.g, &[x])
}

fn gradients(seed: u64) -> Result<(), String> {
    let (mut net, x) = net(seed);
    let axes = (0..net.dims(x).len()).collect();
    let square = net.g.mul(x, x);
    let loss = net.g.mean(square, axes, false);
    net.g.set_outputs(vec![loss]);
    let wrt: Vec<NodeId> = (net.g.nodes().iter())
        .filter(|n| matches!(n.op, Op::Param { .. } | Op::Input { .. }))
        .map(|n| n.id)
        .collect();
    let back = grad_with_loss(&net.g, &wrt);
    let outputs = back.outputs.clone();
    compare(&net, &back, &outputs)
}

fn check(cases: u64, case: fn(u64) -> Result<(), String>) {
    let number = |name: &str| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
    let seeds = match number("FUSION_FUZZ_SEED") {
        Some(seed) => seed..seed + 1,
        None => 0..number("FUSION_FUZZ").unwrap_or(cases),
    };
    let failed: Vec<(u64, String)> = seeds.filter_map(|s| Some((s, case(s).err()?))).collect();
    for (seed, why) in failed.iter().take(5) {
        eprintln!("seed {seed}: {why}");
    }
    let seeds: Vec<u64> = failed.iter().map(|f| f.0).collect();
    assert!(seeds.is_empty(), "{} seeds differ: {seeds:?}", seeds.len());
}

#[test]
fn a_fused_graph_computes_what_its_nodes_do() {
    check(400, forward);
}

#[test]
fn fused_gradients_are_what_their_nodes_compute() {
    check(200, gradients);
}

/// A seed that found a bug: three linears read an attention, and it was fused
/// with the first of them.
#[test]
fn seeds_that_once_failed() {
    for seed in [11_091] {
        forward(seed).unwrap();
    }
}
