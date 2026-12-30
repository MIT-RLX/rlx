// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The sampler as an rlx graph, spliced around a model graph.
//!
//! Everything that varies from step to step (dither phase, amplitudes, time)
//! is an input computed on the host in f64, so one compiled graph serves any
//! frequency, gain on the dither, diffusion and step count. In particular the
//! phase arrives reduced modulo 2π: `ω t` itself runs to thousands of radians,
//! where f32 has lost the digits the cosine needs.

use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, Op};
use rlx_ir::{ComposeError, DType, Graph, NodeId, Shape, Splice, Spliced};

use crate::gauss_legendre;

/// Leaf names. A model graph declares [`X`](io::X) and optionally
/// [`T`](io::T); the step graph adds the `es.*` inputs, one row per unrolled
/// step (`U` rows).
pub mod io {
    /// Model input: the chains, `[n, d]` f32.
    pub const X: &str = "x";
    /// Model input (optional): time, one f32 of any rank.
    pub const T: &str = "t";
    /// Step graph input: the chains, `[n, d]`; fed by output 0.
    pub const CHAINS: &str = "es.x";
    /// `ω_i t mod 2π`, `[U, d]`.
    pub const PHASE: &str = "es.phase";
    /// `g √(α ω_i) dt`, `[U, d]`.
    pub const DITHER: &str = "es.dither";
    /// `g √dt`, `[U, 1]`.
    pub const SIGMA: &str = "es.sigma";
    /// `dt`, `[U, 1]`; present with a drift graph.
    pub const DT: &str = "es.dt";
    /// `t`, `[U, 1]`; present when the model reads time.
    pub const TIME: &str = "es.t";
    /// Standard normal draws, `[U, n, d]`; present with [`Noise::Host`](super::Noise::Host).
    pub const NOISE: &str = "es.noise";
}

/// Where the step graph's Gaussian noise comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// `Op::RngNormal` nodes: nothing uploaded. The runner must change the
    /// seed (`CompiledGraph::set_rng`) before every run. For a small model
    /// this was faster on CUDA and slower on Metal, MLX and wgpu.
    Device,
    /// The [`io::NOISE`] input: `U · n · d` floats per run, the same draws on
    /// every backend and as the host sampler.
    Host,
}

/// Why a model graph cannot be sampled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GraphError {
    /// The model graph breaks the contract in [`io`].
    Model(String),
    /// Value and drift graphs could not be combined.
    Compose(ComposeError),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Model(why) => f.write_str(why),
            Self::Compose(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for GraphError {}

impl From<ComposeError> for GraphError {
    fn from(e: ComposeError) -> Self {
        Self::Compose(e)
    }
}

/// A built step graph and the sizes it was built for.
#[derive(Clone, Debug)]
pub struct EsGraph {
    /// Output 0 is the chains after `unroll` steps.
    pub graph: Graph,
    /// Number of chains.
    pub n: usize,
    /// Coordinates per chain.
    pub d: usize,
    /// Steps per run of the graph.
    pub unroll: usize,
}

/// Build the graph of `unroll` consecutive sampler steps.
///
/// `value` maps [`io::X`] `[n, d]` (and [`io::T`]) to `n` values of `J`;
/// `drift`, if given, maps the same inputs to the base drift `[n, d]`. Both
/// are f32, and everything else they need must be a param: params keep their
/// names, and one that both graphs declare is shared. `k` is the gain on `J`.
pub fn step_graph(
    value: &Graph,
    drift: Option<&Graph>,
    k: f64,
    unroll: usize,
    noise: Noise,
) -> Result<EsGraph, GraphError> {
    if unroll == 0 {
        return Err(GraphError::Model("unroll must be at least 1".into()));
    }
    let (n, d, value_t) = model_inputs(value)?;
    check_output(value, "value", &[&[n], &[n, 1]])?;
    let mut drift_t = None;
    if let Some(f) = drift {
        let (fn_, fd, t) = model_inputs(f)?;
        if (fn_, fd) != (n, d) {
            return Err(GraphError::Model(format!(
                "drift graph takes [{fn_}, {fd}] chains, value graph [{n}, {d}]"
            )));
        }
        check_output(f, "drift", &[&[n, d]])?;
        drift_t = t;
    }

    let f32s = |dims: &[usize]| Shape::new(dims, DType::F32);
    let mut g = Graph::new("bounded_es_step");
    let mut x = g.input(io::CHAINS, f32s(&[n, d]));
    let phase = g.input(io::PHASE, f32s(&[unroll, d]));
    let dither = g.input(io::DITHER, f32s(&[unroll, d]));
    let sigma = g.input(io::SIGMA, f32s(&[unroll, 1]));
    let dt = drift.map(|_| g.input(io::DT, f32s(&[unroll, 1])));
    let time =
        (value_t.is_some() || drift_t.is_some()).then(|| g.input(io::TIME, f32s(&[unroll, 1])));
    let host_noise = (noise == Noise::Host).then(|| g.input(io::NOISE, f32s(&[unroll, n, d])));
    let k = g.constant(k, DType::F32);

    for u in 0..unroll {
        let j = splice_model(&mut g, value, x, value_t.as_ref(), time, u)?;
        let j = g.reshape_(j, vec![n as i64, 1]);
        let kj = g.mul(j, k);
        let phase = g.narrow_(phase, 0, u, 1);
        let theta = g.add(kj, phase);
        let cos = g.activation(Activation::Cos, theta, f32s(&[n, d]));
        let amp = g.narrow_(dither, 0, u, 1);
        let mut step = g.mul(cos, amp);
        if let (Some(f), Some(dt)) = (drift, dt) {
            let f = splice_model(&mut g, f, x, drift_t.as_ref(), time, u)?;
            let dt = g.narrow_(dt, 0, u, 1);
            let f = g.mul(f, dt);
            step = g.add(step, f);
        }
        let z = match host_noise {
            Some(noise) => {
                let z = g.narrow_(noise, 0, u, 1);
                g.reshape_(z, vec![n as i64, d as i64])
            }
            None => g.append_node(
                Op::RngNormal {
                    mean: 0.0,
                    scale: 1.0,
                    key: u as u64,
                    op_seed: None,
                },
                vec![],
                f32s(&[n, d]),
                None,
            ),
        };
        let sigma = g.narrow_(sigma, 0, u, 1);
        let z = g.mul(z, sigma);
        step = g.add(step, z);
        x = g.add(x, step);
    }
    g.set_outputs(vec![x]);
    Ok(EsGraph {
        graph: g,
        n,
        d,
        unroll,
    })
}

/// The value graph of a model that returns only a score: the graph form of
/// [`log_density_from_score`](crate::log_density_from_score), based at the
/// origin, times `scale`.
///
/// `score` must take [`io::X`] as `[n_nodes · n, d]` and return the same
/// shape. Use `scale = -1` for `J = −log p`.
pub fn value_graph_from_score(
    score: &Graph,
    n_nodes: usize,
    scale: f64,
) -> Result<Graph, GraphError> {
    let (rows, d, t_shape) = model_inputs(score)?;
    check_output(score, "score", &[&[rows, d]])?;
    if n_nodes == 0 || !rows.is_multiple_of(n_nodes) {
        return Err(GraphError::Model(format!(
            "score graph takes {rows} rows, not a multiple of {n_nodes} nodes"
        )));
    }
    let n = rows / n_nodes;
    let (nodes, weights) = gauss_legendre(n_nodes);
    let (q, ni, di) = (n_nodes as i64, n as i64, d as i64);

    let mut g = Graph::new(format!("{}_line_integral", score.name));
    let x = g.input(io::X, Shape::new(&[n, d], DType::F32));
    let mut splice = Splice::new();
    if let Some(shape) = t_shape {
        let t = g.input(io::T, shape);
        splice = splice.bind(io::T, t);
    }
    let x3 = g.reshape_(x, vec![1, ni, di]);
    let u = column(&mut g, nodes.iter().copied());
    let points = g.mul(x3, u);
    let points = g.reshape_(points, vec![q * ni, di]);
    let s = g.splice(score, &splice.bind(io::X, points))?.outputs[0];
    let s = g.reshape_(s, vec![q, ni, di]);
    let w = column(&mut g, weights.iter().map(|w| w * scale));
    let s = g.mul(s, w);
    let s = g.sum(s, vec![0], false);
    let s = g.mul(s, x);
    let j = g.sum(s, vec![1], false);
    g.set_outputs(vec![j]);
    Ok(g)
}

/// `[len, 1, 1]` constant.
fn column(g: &mut Graph, values: impl ExactSizeIterator<Item = f64>) -> NodeId {
    let shape = Shape::new(&[values.len(), 1, 1], DType::F32);
    let data = values.flat_map(|v| (v as f32).to_le_bytes()).collect();
    g.append_node(Op::Constant { data }, vec![], shape, None)
}

fn splice_model(
    g: &mut Graph,
    model: &Graph,
    x: NodeId,
    t_shape: Option<&Shape>,
    time: Option<NodeId>,
    u: usize,
) -> Result<NodeId, GraphError> {
    let mut splice = Splice::new().bind(io::X, x);
    if let (Some(shape), Some(time)) = (t_shape, time) {
        let t = g.narrow_(time, 0, u, 1);
        let dims = vec![1; shape.rank()];
        splice = splice.bind(io::T, g.reshape_(t, dims));
    }
    let Spliced { outputs, .. } = g.splice(model, &splice)?;
    Ok(outputs[0])
}

/// `(n, d, shape of t)` of a model graph, checking its inputs.
fn model_inputs(model: &Graph) -> Result<(usize, usize, Option<Shape>), GraphError> {
    let bad = |why: String| GraphError::Model(format!("graph {:?}: {why}", model.name));
    let (mut chains, mut t) = (None, None);
    for node in model.nodes() {
        let Op::Input { name } = &node.op else {
            continue;
        };
        let s = &node.shape;
        match (name.as_str(), static_dims(s).as_deref()) {
            (io::X, Some(&[n, d])) if s.dtype() == DType::F32 => chains = Some((n, d)),
            (io::X, _) => return Err(bad(format!("input \"x\" must be f32 [n, d], is {s}"))),
            (io::T, Some(dims)) if s.dtype() == DType::F32 && dims.iter().all(|&d| d == 1) => {
                t = Some(s.clone())
            }
            (io::T, _) => return Err(bad(format!("input \"t\" must be one f32, is {s}"))),
            _ => {
                return Err(bad(format!(
                    "input {name:?} is neither \"x\" nor \"t\"; make it a param"
                )));
            }
        }
    }
    let (n, d) = chains.ok_or_else(|| bad("no input \"x\"".into()))?;
    Ok((n, d, t))
}

fn check_output(model: &Graph, role: &str, allowed: &[&[usize]]) -> Result<(), GraphError> {
    let shape = model.outputs.first().map(|&o| model.shape(o));
    let ok = shape.is_some_and(|s| {
        s.dtype() == DType::F32
            && static_dims(s).is_some_and(|dims| allowed.contains(&dims.as_slice()))
    });
    if ok {
        return Ok(());
    }
    let found = shape.map_or("no output".to_string(), |s| s.to_string());
    Err(GraphError::Model(format!(
        "{role} graph {:?} must return f32 {:?}, returns {found}",
        model.name, allowed[0]
    )))
}

fn static_dims(s: &Shape) -> Option<Vec<usize>> {
    s.is_static()
        .then(|| s.dims().iter().map(|d| d.unwrap_static()).collect())
}
