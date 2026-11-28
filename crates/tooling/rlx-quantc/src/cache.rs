// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The KV cache as knapsack items: one width per layer's keys and per layer's
//! values, priced per token of context (LookAtMyQuant's cache items).
//!
//! [`instrument`] rewrites a graph so every `Op::Attention` reads its K and V
//! through a simulated cache: per head vector, a Hadamard rotation, a scale by
//! its RMS (kept at 16 bits), uniform rounding with the Gaussian-optimal step
//! for the width, and the inverse rotation; the first position stays exact
//! (it is the attention sink: its scores are large enough that a 1% error
//! in its key moves every softmax). The width lives in four small
//! params per site ([`params`]), so every width is measured on one compiled
//! graph. Uniform rounding stands in for LookAtMyQuant's Lloyd–Max levels
//! (a few percent more error per value; no per-level comparisons).

use std::collections::HashMap;

use anyhow::{Result, bail};
use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::{DType, Dim, Graph, GraphExt, Node, NodeId, Op, Shape};
use serde::{Deserialize, Serialize};

/// Which operand of an attention a site simulates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kv {
    K,
    V,
}

/// One simulated cache tensor: the K or V of one attention.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheSite {
    /// `attn{i}.k` / `attn{i}.v`, `i` counting attentions in graph order.
    pub name: String,
    pub kv: Kv,
    pub head_dim: usize,
    /// Values per token (heads × head dim).
    pub per_token: usize,
}

impl CacheSite {
    /// Cache bits per token at `bits` per value: the values plus a 16-bit
    /// scale per head vector (none at 16 bits, which stores values as is).
    pub fn bits_per_token(&self, bits: u8) -> u64 {
        let heads = (self.per_token / self.head_dim) as u64;
        if bits >= 16 {
            self.per_token as u64 * 16
        } else {
            self.per_token as u64 * bits as u64 + heads * 16
        }
    }
}

/// The widths LookAtMyQuant offers for the cache.
pub const CACHE_MENU: [u8; 7] = [2, 3, 4, 5, 6, 8, 16];

/// Step of the MSE-optimal uniform midrise quantizer of N(0, 1) at `bits`
/// (Max 1960), for 1..=8 bits.
fn gaussian_step(bits: u8) -> f32 {
    [
        1.596, 0.9957, 0.5860, 0.3352, 0.1881, 0.1041, 0.0569, 0.0308,
    ][bits as usize - 1]
}

/// The site's params at `bits` (`step`, `lo`, `hi`, `mix`); 16 bits is exact.
pub fn params(site: &CacheSite, bits: u8) -> Result<HashMap<String, Vec<f32>>> {
    let p = |s: &str| format!("{}.{s}", site.name);
    let (step, lo, hi, mix) = match bits {
        16 => (1.0, -1.0, 0.0, 1.0),
        1..=8 => {
            let half = (1i32 << (bits - 1)) as f32;
            (gaussian_step(bits), -half, half - 1.0, 0.0)
        }
        b => bail!("cache width {b}: 1–8 or 16 bits"),
    };
    Ok(HashMap::from([
        (p("step"), vec![step]),
        (p("lo"), vec![lo]),
        (p("hi"), vec![hi]),
        (p("mix"), vec![mix]),
    ]))
}

/// Orthonormal Sylvester Hadamard of order `n` (a power of two; symmetric,
/// so it is its own inverse), else the identity.
fn rotation(n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n * n];
    if !n.is_power_of_two() {
        for i in 0..n {
            h[i * n + i] = 1.0;
        }
        return h;
    }
    let s = 1.0 / (n as f32).sqrt();
    for i in 0..n {
        for j in 0..n {
            h[i * n + j] = if (i & j).count_ones().is_multiple_of(2) {
                s
            } else {
                -s
            };
        }
    }
    h
}

fn static_dims(g: &Graph, id: NodeId) -> Option<Vec<usize>> {
    g.shape(id)
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(v) => Some(*v),
            _ => None,
        })
        .collect()
}

/// The simulated cache on `x` (`[..., d]`, static): returns the node every
/// reader of `x` should use instead. `params` gets the site's fixed params.
fn simulate(
    g: &mut Graph,
    x: NodeId,
    name: &str,
    seq_axis: usize,
    params: &mut HashMap<String, Vec<f32>>,
) -> NodeId {
    let dims = static_dims(g, x).expect("checked static");
    let d = *dims.last().unwrap();
    let n: usize = dims.iter().product::<usize>() / d;
    let f32s = |s: &[usize]| Shape::new(s, DType::F32);
    let p = |s: &str| format!("{name}.{s}");
    params.insert(p("rot"), rotation(d));
    let rot = g.param(p("rot"), f32s(&[d, d]));
    let [step, lo, hi, mix] = ["step", "lo", "hi", "mix"].map(|s| g.param(p(s), f32s(&[1])));
    let x2 = g.reshape_(x, vec![n as i64, d as i64]);
    let r = g.mm(x2, rot);
    let r2 = g.mul(r, r);
    let ms = g.mean(r2, vec![1], true);
    let eps = g.constant(1e-12, DType::F32);
    let ms = g.add(ms, eps);
    let rms = g.sqrt(ms);
    let z = g.div(r, rms);
    let u = g.div(z, step);
    let nd = f32s(&[n, d]);
    let fl = g.add_node(Op::Activation(Activation::Floor), vec![u], nd.clone());
    let fl = g.add_node(Op::Binary(BinaryOp::Max), vec![fl, lo], nd.clone());
    let fl = g.add_node(Op::Binary(BinaryOp::Min), vec![fl, hi], nd);
    let half = g.constant(0.5, DType::F32);
    let fl = g.add(fl, half);
    let zq = g.mul(fl, step);
    let q = g.mul(zq, rms);
    let back = g.mm(q, rot);
    // 1 on the rows of sequence position 0 (kept exact), else 0.
    let first: Vec<u8> = (0..n)
        .flat_map(|r| {
            let mut rem = r;
            let mut pos = 0;
            for (ax, &len) in dims[..dims.len() - 1].iter().enumerate().rev() {
                if ax == seq_axis {
                    pos = rem % len;
                }
                rem /= len;
            }
            (if pos == 0 { 1f32 } else { 0f32 }).to_le_bytes()
        })
        .collect();
    let first = g.add_node(Op::Constant { data: first }, vec![], f32s(&[n, 1]));
    let mix = g.add_node(Op::Binary(BinaryOp::Max), vec![first, mix], f32s(&[n, 1]));
    let diff = g.sub(x2, back);
    let keep = g.mul(diff, mix);
    let out = g.add(back, keep);
    let shape: Vec<i64> = dims.iter().map(|&v| v as i64).collect();
    g.reshape_(out, shape)
}

/// `graph` with every attention's K and V read through a simulated cache,
/// the sites in graph order, and the params the rewrite added (at 16 bits,
/// so the rewritten graph computes what `graph` does until a site's width is
/// set with [`params`]). Attentions whose K / V shape is not static are left
/// alone.
pub fn instrument(graph: &Graph) -> Result<(Graph, Vec<CacheSite>, HashMap<String, Vec<f32>>)> {
    // Which nodes feed an attention's K / V, and as which site.
    let mut targets: HashMap<NodeId, (CacheSite, usize)> = HashMap::new();
    let mut sites = Vec::new();
    let mut att = 0;
    for n in graph.nodes() {
        let Op::Attention { num_heads, .. } = n.op else {
            continue;
        };
        if n.inputs.len() < 3 {
            continue;
        }
        // Query tokens: the rank-4 query axis that is not the heads (a
        // prefill graph's K/V hold that many tokens).
        let Some(q) = static_dims(graph, n.inputs[0]) else {
            continue;
        };
        let tokens = match q.as_slice() {
            [_, a, b, _] => {
                if *b == num_heads {
                    *a
                } else {
                    *b
                }
            }
            [_, s, _] => *s,
            _ => continue,
        };
        let batch = q[0];
        for (kv, input) in [(Kv::K, n.inputs[1]), (Kv::V, n.inputs[2])] {
            let Some(dims) = static_dims(graph, input) else {
                continue;
            };
            let (Some(&d), true) = (dims.last(), dims.len() >= 3) else {
                continue;
            };
            if targets.contains_key(&input) {
                continue;
            }
            let per_token = dims.iter().product::<usize>() / (batch * tokens).max(1);
            // The sequence axis: the one holding `tokens` (`[B, S, H, D]`
            // first, the dominant layout), else `[B, H, S, D]`.
            let seq_axis = if dims.len() == 4 && dims[1] != tokens && dims[2] == tokens {
                2
            } else {
                1
            };
            let site = CacheSite {
                name: format!("attn{att}.{}", if kv == Kv::K { "k" } else { "v" }),
                kv,
                head_dim: d,
                per_token,
            };
            targets.insert(input, (site.clone(), seq_axis));
            sites.push(site);
        }
        att += 1;
    }
    let mut params = HashMap::new();
    let mut out = Graph::new(graph.name.clone());
    let mut map: Vec<NodeId> = Vec::with_capacity(graph.nodes().len());
    let mut real: Vec<NodeId> = Vec::with_capacity(graph.nodes().len());
    for n in graph.nodes() {
        let inputs: Vec<NodeId> = n.inputs.iter().map(|i| map[i.0 as usize]).collect();
        let id = out.add_node(n.op.clone(), inputs.clone(), n.shape.clone());
        *out.node_mut(id) = Node {
            id,
            inputs,
            ..n.clone()
        };
        real.push(id);
        match targets.get(&n.id) {
            Some((site, seq_axis)) => {
                map.push(simulate(&mut out, id, &site.name, *seq_axis, &mut params))
            }
            None => map.push(id),
        }
    }
    out.outputs = graph.outputs.iter().map(|o| map[o.0 as usize]).collect();
    out.set_output_names(graph.output_names().to_vec());
    out.set_vars(
        graph
            .vars()
            .iter()
            .map(|(v, k)| (real[v.0 as usize], *k))
            .collect(),
    );
    out.set_sym_attrs(
        graph
            .sym_attrs()
            .iter()
            .map(|a| {
                let mut a = a.clone();
                a.node = real[a.node.0 as usize];
                a
            })
            .collect(),
    );
    out.set_sym_defs(graph.sym_defs().to_vec());
    for s in &sites {
        params.extend(self::params(s, 16)?);
    }
    Ok((out, sites, params))
}

/// Whether `param` is one [`instrument`] added (not a model weight: keep it
/// out of [`crate::item::discover`]'s items).
pub fn is_cache_param(param: &str) -> bool {
    param.starts_with("attn")
        && ["rot", "step", "lo", "hi", "mix"]
            .iter()
            .any(|s| param.ends_with(&format!(".k.{s}")) || param.ends_with(&format!(".v.{s}")))
}

/// One site at one width, alone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheRecord {
    pub site: CacheSite,
    pub bits: u8,
    pub kl: f64,
}

/// Each site alone at each width of `menu`, on `m` (built on an
/// [`instrument`]ed graph with its params).
pub fn measure(
    m: &mut crate::measure::Measurer,
    sites: &[CacheSite],
    menu: &[u8],
    mut progress: impl FnMut(&CacheRecord),
) -> Result<Vec<CacheRecord>> {
    let mut out = Vec::new();
    for s in sites {
        for &bits in menu {
            let kl = if bits >= 16 {
                0.0
            } else {
                m.kl_with(&params(s, bits)?)?
            };
            let r = CacheRecord {
                site: s.clone(),
                bits,
                kl,
            };
            progress(&r);
            out.push(r);
        }
    }
    Ok(out)
}
