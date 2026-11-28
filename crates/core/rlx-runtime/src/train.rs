// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device-resident training: the optimizer update fused into the graph.
//!
//! A host-side optimizer downloads the gradients, updates the parameters on the
//! CPU, and re-uploads them — every step. Measured on an MNIST MLP
//! (`784→128→10`, batch 64, 102 k parameters), that host half is **40–55% of the
//! step and does not vary with the device**:
//!
//! | device | forward+backward+upload | host optimizer | total |
//! |---|---|---|---|
//! | cpu | 207 µs | 255 µs | 462 µs |
//! | metal | 402 µs | 275 µs | 677 µs |
//! | wgpu | 4825 µs | 302 µs | 5127 µs |
//!
//! Buying a faster device does nothing for that column. So this module appends
//! the update to the backward graph as ordinary ops — `m' = β₁m + (1-β₁)g`,
//! `v' = β₂v + (1-β₂)g²`, `p' = p - lr·m̂/(√v̂+ε)` — and keeps the parameters and
//! moments in device buffers across steps via
//! [`bind_gpu_handle`](crate::CompiledGraph::bind_gpu_handle) +
//! [`set_gpu_handle_feed`](crate::CompiledGraph::set_gpu_handle_feed). Forward,
//! backward and update become one on-device computation, and only the scalar
//! loss is read back.
//!
//! Backends without handle support — CPU included — take a host-chained path
//! that feeds the parameters and moments as ordinary inputs and reads the
//! updated values back. The arithmetic is the same graph either way, so results
//! match; only the transfers differ. [`ResidentTrainer::is_resident`] reports
//! which path is live, because "resident" that silently fell back is a
//! performance claim nobody can check.
//!
//! Lifted from `rlx-models`' `rlx-tune`, which had it but could not share it:
//! nothing here is model-specific, and a binding should not have to reach into
//! a downstream repo for the fast path.

use std::collections::HashMap;

use rlx_ir::infer::GraphExt;
use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};

use rlx_optim::Piece;

use crate::{CompileOptions, CompiledGraph, Device, Session};

/// Which trainable parameter, by name and node.
///
/// The node id is what autodiff differentiates against; the name is what binds
/// the value. Both are needed because the backward graph renumbers nothing but
/// re-tags the parameter as an input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainableParam {
    pub name: String,
    pub node: NodeId,
}

/// Adam / AdamW hyperparameters.
///
/// `weight_decay > 0` gives AdamW's decoupled decay (`p -= lr·wd·p`), not
/// L2-in-the-gradient; the two differ once the moments are involved, and
/// conflating them is a silent change of algorithm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamSpec {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamSpec {
    fn default() -> Self {
        Self {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }
}

impl AdamSpec {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            ..Self::default()
        }
    }
}

/// Why a fused step could not be built.
#[derive(Debug)]
pub enum FuseError {
    /// The forward graph has no outputs, so there is no loss to differentiate.
    NoLoss,
    /// `wrt` was empty — nothing to train.
    NoTrainableParams,
    /// A named parameter is not a `Param` in the forward graph.
    UnknownParam(String),
    /// No initial value was supplied for a trainable parameter.
    MissingInitialValue(String),
    /// A chain's pieces keep more state than the step carries (see [`ChainSpec`]).
    ChainState { buffers: usize },
    /// [`ResidentTrainer::with_rules`] got a different number of rules than params.
    RulesPerParam { rules: usize, params: usize },
}

impl std::fmt::Display for FuseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoLoss => write!(
                f,
                "the forward graph has no outputs; the first must be the loss"
            ),
            Self::NoTrainableParams => write!(f, "no trainable parameters were given"),
            Self::UnknownParam(name) => write!(f, "'{name}' is not a Param in the forward graph"),
            Self::ChainState { buffers } => write!(
                f,
                "a fused chain carries two state buffers a param, its pieces need {buffers}"
            ),
            Self::RulesPerParam { rules, params } => {
                write!(
                    f,
                    "{rules} rules for {params} trainable params; give one each"
                )
            }
            Self::MissingInitialValue(name) => {
                write!(f, "no initial value for trainable parameter '{name}'")
            }
        }
    }
}

impl std::error::Error for FuseError {}

/// Where one fused parameter's updated `p' / m' / v'` and its gradient's
/// squared norm land in the outputs.
#[derive(Clone, Debug)]
struct FusedParam {
    name: String,
    m_name: String,
    v_name: String,
    scale_name: String,
    p_out: usize,
    m_out: usize,
    v_out: usize,
    grad_sq_out: usize,
    /// With accumulation: the accumulator's input and output.
    acc: Option<(String, usize)>,
}

/// The fused forward+backward+update graph and its output layout.
struct FusedStep {
    graph: Graph,
    params: Vec<FusedParam>,
}

/// Muon hyperparameters for the fused step: rlx-optim's `Muon` on the device,
/// and with `adamw` set its `MuonAdamW` (AdamW for every param that is not a
/// matrix with both sides above 1, Muon's rate `muon_scale` × the AdamW one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuonSpec {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub weight_decay: f32,
    pub ns_steps: u32,
    /// `(a, b, c)` of `X ← a·X + b·(XXᵀ)X + c·(XXᵀ)²X`.
    pub ns_coeffs: (f32, f32, f32),
    pub adamw: Option<AdamSpec>,
    pub muon_scale: f32,
}

impl MuonSpec {
    /// rlx-optim's `Muon::new` defaults.
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            momentum: 0.95,
            nesterov: true,
            weight_decay: 0.0,
            ns_steps: 5,
            ns_coeffs: (3.4445, -4.7750, 2.0315),
            adamw: None,
            muon_scale: 1.0,
        }
    }
}

/// Most pieces of a [`ChainSpec`].
pub const MAX_PIECES: usize = 8;

/// rlx-optim's `Chain` on the device: its [`Piece`]s in order, then
/// `θ ← θ − lr·u`.
///
/// The step carries two state buffers a param: momentum and EMA pieces keep
/// one each, Adam two. A chain needing more is refused when the step is built
/// ([`FuseError::ChainState`]). The first buffer is the `m` of
/// [`ResidentTrainer::moments`], the second the `v`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainSpec {
    pub lr: f32,
    pieces: [Option<Piece>; MAX_PIECES],
}

impl ChainSpec {
    /// Plain SGD until pieces are added.
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            pieces: [None; MAX_PIECES],
        }
    }

    /// Append a piece.
    ///
    /// # Panics
    /// Past [`MAX_PIECES`].
    pub fn then(mut self, piece: Piece) -> Self {
        let slot = self.pieces.iter_mut().find(|p| p.is_none());
        *slot.unwrap_or_else(|| panic!("a fused chain has at most {MAX_PIECES} pieces")) =
            Some(piece);
        self
    }

    /// Append several.
    pub fn then_all(self, pieces: impl IntoIterator<Item = Piece>) -> Self {
        pieces.into_iter().fold(self, Self::then)
    }

    pub fn pieces(&self) -> impl Iterator<Item = Piece> + '_ {
        self.pieces.iter().flatten().copied()
    }

    /// State buffers its pieces keep.
    pub fn buffers(&self) -> usize {
        self.pieces()
            .map(|p| match p {
                Piece::Momentum { .. } | Piece::Ema(_) => 1,
                Piece::Adam { .. } => 2,
                _ => 0,
            })
            .sum()
    }

    /// Its Adam piece, whose corrections the step feeds.
    fn adam(&self) -> Option<AdamSpec> {
        self.pieces().find_map(|p| match p {
            Piece::Adam { beta1, beta2, eps } => Some(AdamSpec {
                lr: self.lr,
                beta1,
                beta2,
                eps,
                weight_decay: 0.0,
            }),
            _ => None,
        })
    }
}

impl From<&rlx_optim::Chain> for ChainSpec {
    /// The pieces and rate of a host chain (not its state).
    ///
    /// # Panics
    /// Past [`MAX_PIECES`].
    fn from(chain: &rlx_optim::Chain) -> Self {
        Self::new(chain.lr).then_all(chain.pieces().iter().copied())
    }
}

/// The update the fused step runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FusedRule {
    Adam(AdamSpec),
    Muon(MuonSpec),
    Chain(ChainSpec),
}

impl FusedRule {
    /// The rate fed as `__lr`.
    fn lr(&self) -> f32 {
        match self {
            Self::Adam(a) => a.lr,
            Self::Muon(m) => m.adamw.map_or(m.lr, |a| a.lr),
            Self::Chain(c) => c.lr,
        }
    }

    /// The Adam part, whose bias corrections the step feeds.
    fn adam(&self) -> Option<AdamSpec> {
        match self {
            Self::Adam(a) => Some(*a),
            Self::Muon(m) => m.adamw,
            Self::Chain(c) => c.adam(),
        }
    }
}

/// `p'`, `m'`, `v'` of one param's AdamW update (gated: `gate` 0 holds all three).
#[allow(clippy::too_many_arguments)]
fn adam_update(
    g: &mut Graph,
    spec: &AdamSpec,
    p: NodeId,
    grad: NodeId,
    m: NodeId,
    v: NodeId,
    gate: NodeId,
    lr: NodeId,
    bc1: NodeId,
    bc2: NodeId,
) -> (NodeId, NodeId, NodeId) {
    let f = DType::F32;
    let c_b1 = g.constant(spec.beta1 as f64, f);
    let c_1mb1 = g.constant((1.0 - spec.beta1) as f64, f);
    let c_b2 = g.constant(spec.beta2 as f64, f);
    let c_1mb2 = g.constant((1.0 - spec.beta2) as f64, f);
    let c_eps = g.constant(spec.eps as f64, f);
    // Each builder call takes `&mut g`, so every intermediate needs its own
    // binding rather than nesting.
    // m' = β₁·m + (1-β₁)·g
    let m_decayed = g.mul(m, c_b1);
    let g_scaled = g.mul(grad, c_1mb1);
    let m_new = g.add(m_decayed, g_scaled);
    // v' = β₂·v + (1-β₂)·g²
    let sq = g.mul(grad, grad);
    let v_decayed = g.mul(v, c_b2);
    let sq_scaled = g.mul(sq, c_1mb2);
    let v_new = g.add(v_decayed, sq_scaled);
    // p' = p - gate·lr·(m'/bc1)/(√(v'/bc2)+ε)
    let mhat = g.div(m_new, bc1);
    let vhat = g.div(v_new, bc2);
    let root = g.sqrt(vhat);
    let denom = g.add(root, c_eps);
    let ratio = g.div(mhat, denom);
    let update = g.mul(ratio, lr);
    let gated = g.mul(update, gate);
    let stepped = g.sub(p, gated);
    let p_new = if spec.weight_decay != 0.0 {
        let c_wd = g.constant(spec.weight_decay as f64, f);
        let lrwd = g.mul(lr, c_wd);
        let decay = g.mul(p, lrwd);
        let gated_decay = g.mul(decay, gate);
        g.sub(stepped, gated_decay)
    } else {
        stepped
    };
    let m_kept = hold(g, gate, m_new, m);
    let v_kept = hold(g, gate, v_new, v);
    (p_new, m_kept, v_kept)
}

/// `gate·new + (1−gate)·old`: freezing holds the state too, so unfreezing
/// resumes rather than lurching on state built from updates never applied.
fn hold(g: &mut Graph, gate: NodeId, new: NodeId, old: NodeId) -> NodeId {
    let one = g.constant(1.0, DType::F32);
    let keep = g.sub(one, gate);
    let taken = g.mul(new, gate);
    let held = g.mul(old, keep);
    g.add(taken, held)
}

/// Newton–Schulz orthogonalization of the `[rows, cols]` matrix `dir`, scaled
/// by `√max(rows, cols)`.
fn orthogonalize(
    g: &mut Graph,
    dir: NodeId,
    rows: usize,
    cols: usize,
    steps: u32,
    coeffs: (f32, f32, f32),
) -> NodeId {
    let f = DType::F32;
    // X = G / ‖G‖_F, the smaller side as rows (the Gram is min × min).
    let sq = g.mul(dir, dir);
    let total = g.sum(sq, vec![0, 1], false);
    let norm = g.sqrt(total);
    let c_tiny = g.constant(1e-12, f);
    let fro = g.add(norm, c_tiny);
    let mut x = g.div(dir, fro);
    let transposed = rows > cols;
    if transposed {
        x = g.transpose_(x, vec![1, 0]);
    }
    let (a, b, c) = coeffs;
    let (ca, cb, cc) = (
        g.constant(a as f64, f),
        g.constant(b as f64, f),
        g.constant(c as f64, f),
    );
    for _ in 0..steps {
        let xt = g.transpose_(x, vec![1, 0]);
        let gram = g.mm(x, xt);
        let gram2 = g.mm(gram, gram);
        let bg = g.mul(gram, cb);
        let cg = g.mul(gram2, cc);
        let poly = g.add(bg, cg);
        let px = g.mm(poly, x);
        let ax = g.mul(x, ca);
        x = g.add(ax, px);
    }
    if transposed {
        x = g.transpose_(x, vec![1, 0]);
    }
    let c_s = g.constant((rows.max(cols) as f64).sqrt(), f);
    g.mul(x, c_s)
}

/// `p'`, `m'` of one param's Muon update: momentum, then for a `[rows, cols]`
/// matrix the Newton–Schulz orthogonalization scaled by `√max(rows, cols)`;
/// for anything else momentum SGD. `lr_factor` scales `lr` (MuonAdamW's
/// `muon_scale`); `wd` is the decoupled decay on that rate.
#[allow(clippy::too_many_arguments)]
fn muon_update(
    g: &mut Graph,
    spec: &MuonSpec,
    matrix: Option<(usize, usize)>,
    p: NodeId,
    grad: NodeId,
    m: NodeId,
    gate: NodeId,
    lr: NodeId,
    lr_factor: f32,
    wd: f32,
) -> (NodeId, NodeId) {
    let f = DType::F32;
    let c_mu = g.constant(spec.momentum as f64, f);
    // m' = μ·m + g
    let m_decayed = g.mul(m, c_mu);
    let m_new = g.add(m_decayed, grad);
    // Nesterov: g + μ·m'; else m'.
    let dir = if spec.nesterov {
        let ahead = g.mul(m_new, c_mu);
        g.add(grad, ahead)
    } else {
        m_new
    };
    let step = match matrix {
        Some((rows, cols)) => orthogonalize(g, dir, rows, cols, spec.ns_steps, spec.ns_coeffs),
        None => dir,
    };
    // p' = p − gate·lr·factor·(step + wd·p)
    let with_decay = if wd != 0.0 {
        let c_wd = g.constant(wd as f64, f);
        let decay = g.mul(p, c_wd);
        g.add(step, decay)
    } else {
        step
    };
    let rate = if lr_factor != 1.0 {
        let c_f = g.constant(lr_factor as f64, f);
        g.mul(lr, c_f)
    } else {
        lr
    };
    let update = g.mul(with_decay, rate);
    let gated = g.mul(update, gate);
    let p_new = g.sub(p, gated);
    (p_new, hold(g, gate, m_new, m))
}

/// `p'` and the two state buffers of one param's [`ChainSpec`] update.
#[allow(clippy::too_many_arguments)]
fn chain_update(
    g: &mut Graph,
    spec: &ChainSpec,
    dims: &[usize],
    p: NodeId,
    grad: NodeId,
    state: [NodeId; 2],
    gate: NodeId,
    lr: NodeId,
    bc: Option<(NodeId, NodeId)>,
) -> Result<(NodeId, NodeId, NodeId), FuseError> {
    let buffers = spec.buffers();
    if buffers > state.len() {
        return Err(FuseError::ChainState { buffers });
    }
    let f = DType::F32;
    let norm = |g: &mut Graph, x: NodeId| {
        let sq = g.mul(x, x);
        let total = if dims.is_empty() {
            sq
        } else {
            g.sum(sq, (0..dims.len()).collect(), false)
        };
        g.sqrt(total)
    };
    let max = |g: &mut Graph, a: NodeId, b: NodeId| {
        let shape = g.shape(a).clone();
        g.binary(BinaryOp::Max, a, b, shape)
    };
    let mut new_state = state;
    let mut next = 0;
    let mut u = grad;
    for piece in spec.pieces() {
        match piece {
            Piece::ClipNorm(limit) => {
                // u · limit / max(‖u‖, limit)
                let n = norm(g, u);
                let c_limit = g.constant(limit as f64, f);
                let c_tiny = g.constant(1e-30, f);
                let floor = max(g, n, c_limit);
                let denom = max(g, floor, c_tiny);
                let s = g.div(c_limit, denom);
                u = g.mul(u, s);
            }
            Piece::Momentum { mu, nesterov } => {
                let c_mu = g.constant(mu as f64, f);
                let decayed = g.mul(state[next], c_mu);
                let m = g.add(decayed, u);
                u = if nesterov {
                    let ahead = g.mul(m, c_mu);
                    g.add(u, ahead)
                } else {
                    m
                };
                new_state[next] = m;
                next += 1;
            }
            Piece::Ema(beta) => {
                let c_b = g.constant(beta as f64, f);
                let c_1mb = g.constant((1.0 - beta) as f64, f);
                let decayed = g.mul(state[next], c_b);
                let taken = g.mul(u, c_1mb);
                u = g.add(decayed, taken);
                new_state[next] = u;
                next += 1;
            }
            Piece::Adam { beta1, beta2, eps } => {
                let (bc1, bc2) = bc.expect("an Adam piece feeds its corrections");
                let c_b1 = g.constant(beta1 as f64, f);
                let c_1mb1 = g.constant((1.0 - beta1) as f64, f);
                let c_b2 = g.constant(beta2 as f64, f);
                let c_1mb2 = g.constant((1.0 - beta2) as f64, f);
                let c_eps = g.constant(eps as f64, f);
                let m_decayed = g.mul(state[next], c_b1);
                let m_taken = g.mul(u, c_1mb1);
                let m = g.add(m_decayed, m_taken);
                let sq = g.mul(u, u);
                let v_decayed = g.mul(state[next + 1], c_b2);
                let v_taken = g.mul(sq, c_1mb2);
                let v = g.add(v_decayed, v_taken);
                let mhat = g.div(m, bc1);
                let vhat = g.div(v, bc2);
                let root = g.sqrt(vhat);
                let denom = g.add(root, c_eps);
                u = g.div(mhat, denom);
                new_state[next] = m;
                new_state[next + 1] = v;
                next += 2;
            }
            Piece::Orthogonalize { steps } => {
                if rlx_optim::MuonAdamW::is_matrix(dims) {
                    let coeffs = MuonSpec::new(0.0).ns_coeffs;
                    u = orthogonalize(g, u, dims[0], dims[1], steps, coeffs);
                }
            }
            Piece::Sign => {
                // u / max(|u|, tiny): ±1, and 0 at 0 on every backend.
                let mag = g.abs(u);
                let c_tiny = g.constant(1e-30, f);
                let denom = max(g, mag, c_tiny);
                u = g.div(u, denom);
            }
            Piece::Decay(wd) => {
                let c_wd = g.constant(wd as f64, f);
                let decay = g.mul(p, c_wd);
                u = g.add(u, decay);
            }
            Piece::Scale(s) => {
                let c_s = g.constant(s as f64, f);
                u = g.mul(u, c_s);
            }
            Piece::TrustCap(rho) => {
                // u · cap / max(lr·‖u‖, cap), cap = ρ·max(‖θ‖, 1e-6)
                let n = norm(g, u);
                let rate = g.abs(lr);
                let step = g.mul(n, rate);
                let size = norm(g, p);
                let c_floor = g.constant(1e-6, f);
                let size = max(g, size, c_floor);
                let c_rho = g.constant(rho as f64, f);
                let cap = g.mul(size, c_rho);
                let c_tiny = g.constant(1e-30, f);
                let denom = max(g, step, cap);
                let denom = max(g, denom, c_tiny);
                let s = g.div(cap, denom);
                u = g.mul(u, s);
            }
        }
    }
    let update = g.mul(u, lr);
    let gated = g.mul(update, gate);
    let p_new = g.sub(p, gated);
    // Buffers no piece uses pass through.
    let mut kept = state;
    for i in 0..next {
        kept[i] = hold(g, gate, new_state[i], state[i]);
    }
    Ok((p_new, kept[0], kept[1]))
}

/// Append the update of `rule` to the backward of `forward` w.r.t. `wrt`.
///
/// Outputs become `[loss, aux…, p'₀, m'₀, v'₀, p'₁, …]`. Per-parameter inputs
/// `{name}__m` / `{name}__v` carry the state (Muon's momentum in `m`; `v`
/// passes through for its matrices) and `{name}__scale` gates the update (1 to
/// train, 0 to freeze); shared scalars `__lr` and, when an Adam part runs,
/// `__bc1`, `__bc2` carry the learning rate and the bias corrections, so a
/// schedule needs no recompile.
/// The rules of a fused step: one for every param, with one rate (`__lr`)
/// and Adam corrections (`__bc1`, `__bc2`), or each param its own, with its
/// own (`<name>__lr`, `<name>__bc1`, `<name>__bc2`).
#[derive(Clone, Copy)]
enum Rules<'a> {
    Shared(&'a FusedRule),
    Each(&'a [FusedRule]),
}

fn fused_graph(
    forward: &Graph,
    wrt: &[TrainableParam],
    rules: Rules<'_>,
    accumulate: bool,
) -> Result<FusedStep, FuseError> {
    if forward.outputs.is_empty() {
        return Err(FuseError::NoLoss);
    }
    if wrt.is_empty() {
        return Err(FuseError::NoTrainableParams);
    }
    let wrt_ids: Vec<NodeId> = wrt.iter().map(|s| s.node).collect();
    let mut g = rlx_opt::autodiff::grad_with_loss(forward, &wrt_ids);
    let f = DType::F32;

    // `grad_with_loss` emits [loss, aux…, grads…] — aux being the forward's
    // outputs[1..], mirrored through. The gradients are the last `wrt.len()`.
    let grad_start = g
        .outputs
        .len()
        .checked_sub(wrt.len())
        .ok_or(FuseError::NoTrainableParams)?;
    let mut outputs: Vec<NodeId> = g.outputs[..grad_start].to_vec();
    let grads: Vec<NodeId> = g.outputs[grad_start..].to_vec();

    let shared = match rules {
        Rules::Shared(rule) => Some((
            g.input("__lr", Shape::scalar(f)),
            rule.adam().map(|_| {
                (
                    g.input("__bc1", Shape::scalar(f)),
                    g.input("__bc2", Shape::scalar(f)),
                )
            }),
        )),
        Rules::Each(rs) if rs.len() != wrt.len() => {
            return Err(FuseError::RulesPerParam {
                rules: rs.len(),
                params: wrt.len(),
            });
        }
        Rules::Each(_) => None,
    };

    // Accumulation: `__take` 1 adds this run's gradient (0 ignores it),
    // `__apply` 1 updates with the sum and empties it (0 holds everything).
    let accumulation = accumulate.then(|| {
        (
            g.input("__take", Shape::scalar(f)),
            g.input("__apply", Shape::scalar(f)),
        )
    });

    let mut params = Vec::with_capacity(wrt.len());
    let mut param_ids = Vec::with_capacity(wrt.len());
    for (i, slot) in wrt.iter().enumerate() {
        let p = g
            .param_id(&slot.name)
            .ok_or_else(|| FuseError::UnknownParam(slot.name.clone()))?;
        let rule = match rules {
            Rules::Shared(r) => r,
            Rules::Each(rs) => &rs[i],
        };
        let (lr, bc) = match shared {
            Some(s) => s,
            None => (
                g.input(format!("{}__lr", slot.name), Shape::scalar(f)),
                rule.adam().map(|_| {
                    (
                        g.input(format!("{}__bc1", slot.name), Shape::scalar(f)),
                        g.input(format!("{}__bc2", slot.name), Shape::scalar(f)),
                    )
                }),
            ),
        };
        param_ids.push(p);
        let shape = g.shape(p).clone();
        let grad = grads[i];
        let m_name = format!("{}__m", slot.name);
        let v_name = format!("{}__v", slot.name);
        let scale_name = format!("{}__scale", slot.name);
        let m = g.input(&m_name, shape.clone());
        let v = g.input(&v_name, shape.clone());
        // Scalar gate: 1 trains, 0 freezes.
        let gate = g.input(&scale_name, Shape::scalar(f));
        let acc_name = format!("{}__acc", slot.name);
        let (grad, gate, acc_new) = match accumulation {
            Some((take, apply)) => {
                let acc = g.input(&acc_name, shape.clone());
                let taken = g.mul(grad, take);
                let total = g.add(acc, taken);
                let one = g.constant(1.0, f);
                let keep = g.sub(one, apply);
                let kept = g.mul(total, keep);
                (total, g.mul(gate, apply), Some(kept))
            }
            None => (grad, gate, None),
        };
        let dims: Vec<usize> = shape
            .dims()
            .iter()
            .map(|d| match d {
                rlx_ir::Dim::Static(n) => *n,
                rlx_ir::Dim::Dynamic(_) => 0,
            })
            .collect();
        let (p_new, m_kept, v_kept) = match rule {
            FusedRule::Adam(spec) => {
                let (bc1, bc2) = bc.expect("Adam feeds its corrections");
                adam_update(&mut g, spec, p, grad, m, v, gate, lr, bc1, bc2)
            }
            FusedRule::Muon(spec) => {
                let is_matrix = dims.len() == 2 && dims[0] > 1 && dims[1] > 1;
                match (spec.adamw, is_matrix) {
                    // MuonAdamW: AdamW for what is not a matrix.
                    (Some(adam), false) => {
                        let (bc1, bc2) = bc.expect("MuonAdamW feeds its corrections");
                        adam_update(&mut g, &adam, p, grad, m, v, gate, lr, bc1, bc2)
                    }
                    (adamw, _) => {
                        // Muon's matrices are rank 2 (rlx-optim's `Muon`
                        // orthogonalizes any; MuonAdamW only both sides > 1).
                        let matrix = (dims.len() == 2 && (adamw.is_none() || is_matrix))
                            .then(|| (dims[0], dims[1]));
                        let (factor, wd) = match adamw {
                            Some(a) => (spec.muon_scale, a.weight_decay / spec.muon_scale),
                            None => (1.0, spec.weight_decay),
                        };
                        let (p_new, m_kept) =
                            muon_update(&mut g, spec, matrix, p, grad, m, gate, lr, factor, wd);
                        (p_new, m_kept, v)
                    }
                }
            }
            FusedRule::Chain(spec) => {
                chain_update(&mut g, spec, &dims, p, grad, [m, v], gate, lr, bc)?
            }
        };
        let p_out = outputs.len();
        outputs.push(p_new);
        let m_out = outputs.len();
        outputs.push(m_kept);
        let v_out = outputs.len();
        outputs.push(v_kept);
        // ‖g‖², a scalar read back only when asked for (reports, monitoring).
        let rank = dims.len();
        let grad_sq = g.mul(grad, grad);
        let grad_sq = if rank == 0 {
            grad_sq
        } else {
            g.sum(grad_sq, (0..rank).collect(), false)
        };
        let grad_sq_out = outputs.len();
        outputs.push(grad_sq);
        let acc = acc_new.map(|kept| {
            outputs.push(kept);
            (acc_name, outputs.len() - 1)
        });
        params.push(FusedParam {
            name: slot.name.clone(),
            m_name,
            v_name,
            scale_name,
            p_out,
            m_out,
            v_out,
            grad_sq_out,
            acc,
        });
    }
    g.set_outputs(outputs);

    // Autodiff is done, so re-tag the trainable params as **inputs**: only graph
    // inputs can be bound to device-resident handles. The node id is unchanged,
    // so every reference to it still resolves.
    for (slot, &p) in wrt.iter().zip(&param_ids) {
        g.node_mut(p).op = Op::Input {
            name: slot.name.clone(),
        };
    }
    Ok(FusedStep { graph: g, params })
}

/// A trainer whose optimizer runs **inside** the compiled graph.
pub struct ResidentTrainer {
    compiled: CompiledGraph,
    params: Vec<FusedParam>,
    /// The Adam part's betas for the bias corrections, and `lr` the rate fed
    /// as `__lr` (for Muon alone, only `lr` is read).
    spec: AdamSpec,
    rule: FusedRule,
    step_count: i32,
    /// How many outputs precede the first `p'` — 1 for the loss plus any aux
    /// outputs the forward graph declared.
    leading_outputs: usize,
    /// Host mirrors: the source of truth on the fallback path, a lazily
    /// refreshed cache on the resident one.
    param_vals: HashMap<String, Vec<f32>>,
    m_vals: HashMap<String, Vec<f32>>,
    v_vals: HashMap<String, Vec<f32>>,
    /// With accumulation: the gradients summed so far.
    acc_vals: HashMap<String, Vec<f32>>,
    /// Per-parameter update gate, 1.0 or 0.0.
    gates: HashMap<String, f32>,
    resident: bool,
    /// [`Self::with_rules`]: each param's own rule, rate and step count.
    each: Option<Each>,
}

/// Per-param rules ([`ResidentTrainer::with_rules`]), in `params` order.
struct Each {
    rules: Vec<FusedRule>,
    lrs: Vec<f32>,
    steps: Vec<i32>,
}

impl ResidentTrainer {
    /// Compile the fused step for `device`, seeding parameters from `initial`
    /// (moments start at zero).
    ///
    /// Parameters present in `initial` but absent from `wrt` are uploaded once
    /// and never updated — the cheap kind of frozen, and how a LoRA base weight
    /// is held.
    pub fn new(
        forward: &Graph,
        wrt: &[TrainableParam],
        initial: &HashMap<String, Vec<f32>>,
        spec: &AdamSpec,
        device: Device,
    ) -> Result<Self, FuseError> {
        Self::with_options(forward, wrt, initial, spec, device, &CompileOptions::new())
    }

    /// [`Self::new`] with explicit compile options (precision policy, fusion).
    pub fn with_options(
        forward: &Graph,
        wrt: &[TrainableParam],
        initial: &HashMap<String, Vec<f32>>,
        spec: &AdamSpec,
        device: Device,
        options: &CompileOptions,
    ) -> Result<Self, FuseError> {
        Self::with_rule(
            forward,
            wrt,
            initial,
            &FusedRule::Adam(*spec),
            device,
            options,
        )
    }

    /// [`Self::with_options`] for any fused rule: AdamW, or Muon / MuonAdamW
    /// with the Newton–Schulz orthogonalization in the graph.
    pub fn with_rule(
        forward: &Graph,
        wrt: &[TrainableParam],
        initial: &HashMap<String, Vec<f32>>,
        rule: &FusedRule,
        device: Device,
        options: &CompileOptions,
    ) -> Result<Self, FuseError> {
        Self::build(
            forward,
            wrt,
            initial,
            Rules::Shared(rule),
            device,
            options,
            false,
        )
    }

    /// [`Self::with_rule`] that can also [`Self::accumulate`] gradients: one
    /// more buffer a param, summed on the device. [`Self::step`] updates with
    /// the sum of what was accumulated and its own.
    pub fn with_accumulation(
        forward: &Graph,
        wrt: &[TrainableParam],
        initial: &HashMap<String, Vec<f32>>,
        rule: &FusedRule,
        device: Device,
        options: &CompileOptions,
    ) -> Result<Self, FuseError> {
        Self::build(
            forward,
            wrt,
            initial,
            Rules::Shared(rule),
            device,
            options,
            true,
        )
    }

    /// [`Self::with_rule`] with each param's own rule (`rules[i]` for
    /// `wrt[i]`) and its own rate ([`Self::set_param_lr`], from its rule's
    /// `lr`) and step count: the groups of an optimizer program, on the device.
    pub fn with_rules(
        forward: &Graph,
        wrt: &[TrainableParam],
        initial: &HashMap<String, Vec<f32>>,
        rules: &[FusedRule],
        device: Device,
        options: &CompileOptions,
    ) -> Result<Self, FuseError> {
        Self::build(
            forward,
            wrt,
            initial,
            Rules::Each(rules),
            device,
            options,
            false,
        )
    }

    fn build(
        forward: &Graph,
        wrt: &[TrainableParam],
        initial: &HashMap<String, Vec<f32>>,
        rules: Rules<'_>,
        device: Device,
        options: &CompileOptions,
        accumulate: bool,
    ) -> Result<Self, FuseError> {
        let leading_outputs = forward.outputs.len();
        let step = fused_graph(forward, wrt, rules, accumulate)?;
        let rule = match rules {
            Rules::Shared(r) => r,
            Rules::Each(rs) => &rs[0],
        };
        let each = match rules {
            Rules::Shared(_) => None,
            Rules::Each(rs) => Some(Each {
                rules: rs.to_vec(),
                lrs: rs.iter().map(FusedRule::lr).collect(),
                steps: vec![0; rs.len()],
            }),
        };
        let spec = AdamSpec {
            lr: rule.lr(),
            ..rule.adam().unwrap_or_default()
        };
        let mut compiled = Session::new(device).compile_with(step.graph, options);

        let trainable: Vec<&str> = step.params.iter().map(|p| p.name.as_str()).collect();
        for (name, data) in initial {
            if !trainable.contains(&name.as_str()) {
                compiled.set_param(name, data);
            }
        }

        let mut param_vals = HashMap::new();
        let mut m_vals = HashMap::new();
        let mut v_vals = HashMap::new();
        let mut acc_vals = HashMap::new();
        let mut gates = HashMap::new();
        for fp in &step.params {
            let start = initial
                .get(&fp.name)
                .ok_or_else(|| FuseError::MissingInitialValue(fp.name.clone()))?
                .clone();
            let zeros = vec![0.0f32; start.len()];
            param_vals.insert(fp.name.clone(), start);
            m_vals.insert(fp.name.clone(), zeros.clone());
            if fp.acc.is_some() {
                acc_vals.insert(fp.name.clone(), zeros.clone());
            }
            v_vals.insert(fp.name.clone(), zeros);
            gates.insert(fp.name.clone(), 1.0);
        }

        // All-or-nothing: a half-resident step would read some parameters from
        // the device and some from the host, which is a correctness hazard, not
        // a partial optimization.
        let resident = try_bind_resident(
            &mut compiled,
            &step.params,
            &param_vals,
            &m_vals,
            &v_vals,
            &acc_vals,
        );

        Ok(Self {
            compiled,
            params: step.params,
            spec,
            rule: *rule,
            step_count: 0,
            leading_outputs,
            param_vals,
            m_vals,
            v_vals,
            acc_vals,
            gates,
            resident,
            each,
        })
    }

    /// With [`Self::with_rules`]: set param `name`'s rate (no recompile).
    /// False when the name is not trainable or the rules are shared.
    pub fn set_param_lr(&mut self, name: &str, lr: f32) -> bool {
        let Some(i) = self.params.iter().position(|p| p.name == name) else {
            return false;
        };
        match self.each.as_mut() {
            Some(e) => {
                e.lrs[i] = lr;
                true
            }
            None => false,
        }
    }

    /// With [`Self::with_rules`]: param `name`'s step count (its Adam bias
    /// corrections), as a carried-over optimizer state has it.
    pub fn set_param_steps(&mut self, name: &str, steps: u64) -> bool {
        let Some(i) = self.params.iter().position(|p| p.name == name) else {
            return false;
        };
        match self.each.as_mut() {
            Some(e) => {
                e.steps[i] = steps as i32;
                true
            }
            None => false,
        }
    }

    /// With [`Self::with_rules`]: each param's step count, in `trainable` order.
    pub fn param_steps(&self) -> Option<Vec<u64>> {
        self.each
            .as_ref()
            .map(|e| e.steps.iter().map(|&s| s as u64).collect())
    }

    /// The per-param scalars of a [`Self::with_rules`] step: `(input, value)`.
    /// `advance`: this is a training step, so each counter moves on first.
    fn each_scalars(&mut self, advance: bool) -> Vec<(String, [f32; 1])> {
        let Some(e) = self.each.as_mut() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for (i, fp) in self.params.iter().enumerate() {
            if advance {
                e.steps[i] += 1;
            }
            out.push((format!("{}__lr", fp.name), [e.lrs[i]]));
            if let Some(a) = e.rules[i].adam() {
                let t = e.steps[i].max(1);
                out.push((format!("{}__bc1", fp.name), [1.0 - a.beta1.powi(t)]));
                out.push((format!("{}__bc2", fp.name), [1.0 - a.beta2.powi(t)]));
            }
        }
        out
    }

    /// Whether parameters and moments live in device buffers.
    ///
    /// False means the host-chained fallback is running: same arithmetic, same
    /// results, but a round trip per step.
    pub fn is_resident(&self) -> bool {
        self.resident
    }

    pub fn device(&self) -> Device {
        self.compiled.device()
    }

    pub fn steps(&self) -> u64 {
        self.step_count as u64
    }

    /// The learning rate is a scalar graph input, so a schedule costs no
    /// recompile and nothing on the resident path.
    pub fn set_lr(&mut self, lr: f32) {
        self.spec.lr = lr;
    }

    pub fn lr(&self) -> f32 {
        self.spec.lr
    }

    /// Hold or release a parameter. Returns false if the name is not trainable.
    pub fn set_frozen(&mut self, name: &str, frozen: bool) -> bool {
        match self.gates.get_mut(name) {
            Some(gate) => {
                *gate = if frozen { 0.0 } else { 1.0 };
                true
            }
            None => false,
        }
    }

    pub fn is_frozen(&self, name: &str) -> bool {
        self.gates.get(name).is_some_and(|g| *g == 0.0)
    }

    pub fn trainable(&self) -> impl Iterator<Item = &str> {
        self.params.iter().map(|p| p.name.as_str())
    }

    /// One step on `inputs`, returning `[loss, aux…]`.
    ///
    /// On the resident path only these are read back; `p' / m' / v'` never leave
    /// the device.
    pub fn step(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.step_reading(inputs, false).0
    }

    /// Add `inputs`' gradient to the sum the next [`Self::step`] applies,
    /// moving nothing else (a trainer [`Self::with_accumulation`]); returns
    /// `[loss, aux…]`.
    ///
    /// # Panics
    /// On a trainer built without accumulation.
    pub fn accumulate(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        assert!(
            self.accumulates(),
            "this trainer was built without accumulation"
        );
        self.run_held(inputs, 1.0)
    }

    /// Whether [`Self::accumulate`] can be called.
    pub fn accumulates(&self) -> bool {
        self.params.iter().any(|p| p.acc.is_some())
    }

    /// [`Self::step`], also reading back each trainable param's gradient
    /// norm for this step (in [`Self::trainable`]'s order): one scalar per
    /// param, so monitoring costs no gradient download.
    pub fn step_with_grad_norms(&mut self, inputs: &[(&str, &[f32])]) -> (Vec<Vec<f32>>, Vec<f32>) {
        let (outs, norms) = self.step_reading(inputs, true);
        (outs, norms.unwrap_or_default())
    }

    fn step_reading(
        &mut self,
        inputs: &[(&str, &[f32])],
        grad_norms: bool,
    ) -> (Vec<Vec<f32>>, Option<Vec<f32>>) {
        self.step_count += 1;
        let seed = [1.0f32];
        let lr = [self.spec.lr];
        let bc1 = [1.0 - self.spec.beta1.powi(self.step_count)];
        let bc2 = [1.0 - self.spec.beta2.powi(self.step_count)];

        let gate_values: Vec<(String, [f32; 1])> = self
            .params
            .iter()
            .map(|fp| (fp.scale_name.clone(), [self.gates[&fp.name]]))
            .collect();

        let each = self.each_scalars(true);
        let mut run_inputs: Vec<(&str, &[f32])> = inputs.to_vec();
        run_inputs.push(("d_output", &seed));
        if self.each.is_some() {
            for (name, value) in &each {
                run_inputs.push((name.as_str(), value));
            }
        } else {
            run_inputs.push(("__lr", &lr));
            if self.rule.adam().is_some() {
                run_inputs.push(("__bc1", &bc1));
                run_inputs.push(("__bc2", &bc2));
            }
        }
        for (name, value) in &gate_values {
            run_inputs.push((name.as_str(), value));
        }
        if self.accumulates() {
            run_inputs.push(("__take", &[1.0]));
            run_inputs.push(("__apply", &[1.0]));
        }

        let mut wanted: Vec<usize> = (0..self.leading_outputs).collect();
        if grad_norms {
            wanted.extend(self.params.iter().map(|fp| fp.grad_sq_out));
        }
        let norms = |sq: &[Vec<f32>]| -> Vec<f32> {
            sq.iter()
                .map(|v| v.first().copied().unwrap_or(f32::NAN).max(0.0).sqrt())
                .collect()
        };
        if self.resident {
            let mut outs = self.compiled.run_read_outputs(&run_inputs, Some(&wanted));
            let sq = outs.split_off(self.leading_outputs.min(outs.len()));
            (outs, grad_norms.then(|| norms(&sq)))
        } else {
            for fp in &self.params {
                run_inputs.push((fp.name.as_str(), &self.param_vals[&fp.name]));
                run_inputs.push((fp.m_name.as_str(), &self.m_vals[&fp.name]));
                run_inputs.push((fp.v_name.as_str(), &self.v_vals[&fp.name]));
                if let Some((acc, _)) = &fp.acc {
                    run_inputs.push((acc.as_str(), &self.acc_vals[&fp.name]));
                }
            }
            let outs = self.compiled.run(&run_inputs);
            for fp in &self.params {
                copy_out(&mut self.param_vals, &fp.name, outs.get(fp.p_out));
                copy_out(&mut self.m_vals, &fp.name, outs.get(fp.m_out));
                copy_out(&mut self.v_vals, &fp.name, outs.get(fp.v_out));
                if let Some((_, out)) = &fp.acc {
                    copy_out(&mut self.acc_vals, &fp.name, outs.get(*out));
                }
            }
            let sq = grad_norms.then(|| {
                let sq: Vec<Vec<f32>> = self
                    .params
                    .iter()
                    .map(|fp| outs.get(fp.grad_sq_out).cloned().unwrap_or_default())
                    .collect();
                norms(&sq)
            });
            (outs.into_iter().take(self.leading_outputs).collect(), sq)
        }
    }

    /// Run the graph without taking a step: `[loss, aux…]` only.
    ///
    /// Every gate is held at zero and the step counter is left alone, so a
    /// validation pass neither moves the weights nor advances Adam's bias
    /// correction. The update ops still execute — their results are simply
    /// written back unchanged — which costs a little arithmetic and saves
    /// compiling a second graph.
    pub fn forward_only(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.run_held(inputs, 0.0)
    }

    /// A run that holds every param and moment, `take` of its gradient added
    /// to the accumulated.
    fn run_held(&mut self, inputs: &[(&str, &[f32])], take: f32) -> Vec<Vec<f32>> {
        let take = [take];
        let seed = [1.0f32];
        let lr = [self.spec.lr];
        // The counter is not advanced, so reuse the *current* corrections.
        let t = self.step_count.max(1);
        let bc1 = [1.0 - self.spec.beta1.powi(t)];
        let bc2 = [1.0 - self.spec.beta2.powi(t)];
        let held: Vec<(String, [f32; 1])> = self
            .params
            .iter()
            .map(|fp| (fp.scale_name.clone(), [0.0f32]))
            .collect();

        let each = self.each_scalars(false);
        let mut run_inputs: Vec<(&str, &[f32])> = inputs.to_vec();
        run_inputs.push(("d_output", &seed));
        if self.each.is_some() {
            for (name, value) in &each {
                run_inputs.push((name.as_str(), value));
            }
        } else {
            run_inputs.push(("__lr", &lr));
            if self.rule.adam().is_some() {
                run_inputs.push(("__bc1", &bc1));
                run_inputs.push(("__bc2", &bc2));
            }
        }
        for (name, value) in &held {
            run_inputs.push((name.as_str(), value));
        }
        if self.accumulates() {
            run_inputs.push(("__take", &take));
            run_inputs.push(("__apply", &[0.0]));
        }
        let wanted: Vec<usize> = (0..self.leading_outputs).collect();
        if self.resident {
            self.compiled.run_read_outputs(&run_inputs, Some(&wanted))
        } else {
            for fp in &self.params {
                run_inputs.push((fp.name.as_str(), &self.param_vals[&fp.name]));
                run_inputs.push((fp.m_name.as_str(), &self.m_vals[&fp.name]));
                run_inputs.push((fp.v_name.as_str(), &self.v_vals[&fp.name]));
                if let Some((acc, _)) = &fp.acc {
                    run_inputs.push((acc.as_str(), &self.acc_vals[&fp.name]));
                }
            }
            let outs = self.compiled.run(&run_inputs);
            for fp in &self.params {
                if let Some((_, out)) = &fp.acc {
                    copy_out(&mut self.acc_vals, &fp.name, outs.get(*out));
                }
            }
            outs.into_iter().take(self.leading_outputs).collect()
        }
    }

    /// Current trainable weights, reading back from the device when resident.
    pub fn params(&mut self) -> HashMap<String, Vec<f32>> {
        // Before the first step the device holds what the mirrors hold.
        if self.resident && self.step_count > 0 {
            for fp in &self.params {
                if let Some(v) = self.compiled.read_gpu_handle(&fp.name) {
                    self.param_vals.insert(fp.name.clone(), v);
                }
            }
        }
        self.param_vals.clone()
    }

    /// Overwrite the trainable weights — resuming from a checkpoint.
    ///
    /// Rebinds the device buffers on the resident path, so the next step sees
    /// the restored values rather than the ones already on the device.
    pub fn set_params(&mut self, values: &HashMap<String, Vec<f32>>) {
        for (name, data) in values {
            if let Some(slot) = self.param_vals.get_mut(name) {
                let n = slot.len().min(data.len());
                slot[..n].copy_from_slice(&data[..n]);
            } else {
                self.compiled.set_param(name, data);
            }
        }
        if self.resident {
            for fp in &self.params {
                self.compiled
                    .bind_gpu_handle(&fp.name, &self.param_vals[&fp.name]);
                self.compiled.set_gpu_handle_feed(&fp.name, fp.p_out);
            }
        }
    }

    /// Optimizer moments, for checkpointing. `(name, m, v)` per parameter.
    pub fn moments(&mut self) -> Vec<(String, Vec<f32>, Vec<f32>)> {
        if self.resident && self.step_count > 0 {
            for fp in &self.params {
                if let Some(m) = self.compiled.read_gpu_handle(&fp.m_name) {
                    self.m_vals.insert(fp.name.clone(), m);
                }
                if let Some(v) = self.compiled.read_gpu_handle(&fp.v_name) {
                    self.v_vals.insert(fp.name.clone(), v);
                }
            }
        }
        self.params
            .iter()
            .map(|fp| {
                (
                    fp.name.clone(),
                    self.m_vals[&fp.name].clone(),
                    self.v_vals[&fp.name].clone(),
                )
            })
            .collect()
    }

    /// Restore moments and the step counter from a checkpoint.
    ///
    /// The counter matters: Adam's bias correction is a function of it, so
    /// resuming at step 0 with warm moments takes a step the uninterrupted run
    /// never would.
    pub fn restore_moments(
        &mut self,
        moments: &[(String, Vec<f32>, Vec<f32>)],
        step_count: u64,
    ) -> bool {
        let mut all = true;
        for (name, m, v) in moments {
            if let Some(slot) = self.m_vals.get_mut(name) {
                let n = slot.len().min(m.len());
                slot[..n].copy_from_slice(&m[..n]);
            } else {
                all = false;
            }
            if let Some(slot) = self.v_vals.get_mut(name) {
                let n = slot.len().min(v.len());
                slot[..n].copy_from_slice(&v[..n]);
            } else {
                all = false;
            }
        }
        self.step_count = step_count as i32;
        if self.resident {
            for fp in &self.params {
                self.compiled
                    .bind_gpu_handle(&fp.m_name, &self.m_vals[&fp.name]);
                self.compiled
                    .bind_gpu_handle(&fp.v_name, &self.v_vals[&fp.name]);
                self.compiled.set_gpu_handle_feed(&fp.m_name, fp.m_out);
                self.compiled.set_gpu_handle_feed(&fp.v_name, fp.v_out);
            }
        }
        all
    }
}

fn copy_out(map: &mut HashMap<String, Vec<f32>>, name: &str, out: Option<&Vec<f32>>) {
    if let (Some(dst), Some(src)) = (map.get_mut(name), out) {
        let n = dst.len().min(src.len());
        dst[..n].copy_from_slice(&src[..n]);
    }
}

/// Bind parameters and moments as device buffers and feed the updated outputs
/// back into them. True only if every bind and feed succeeded.
fn try_bind_resident(
    compiled: &mut CompiledGraph,
    params: &[FusedParam],
    param_vals: &HashMap<String, Vec<f32>>,
    m_vals: &HashMap<String, Vec<f32>>,
    v_vals: &HashMap<String, Vec<f32>>,
    acc_vals: &HashMap<String, Vec<f32>>,
) -> bool {
    let mut ok = true;
    for fp in params {
        ok &= compiled.bind_gpu_handle(&fp.name, &param_vals[&fp.name]);
        ok &= compiled.bind_gpu_handle(&fp.m_name, &m_vals[&fp.name]);
        ok &= compiled.bind_gpu_handle(&fp.v_name, &v_vals[&fp.name]);
        ok &= compiled.set_gpu_handle_feed(&fp.name, fp.p_out);
        ok &= compiled.set_gpu_handle_feed(&fp.m_name, fp.m_out);
        ok &= compiled.set_gpu_handle_feed(&fp.v_name, fp.v_out);
        if let Some((acc, out)) = &fp.acc {
            ok &= compiled.bind_gpu_handle(acc, &acc_vals[&fp.name]);
            ok &= compiled.set_gpu_handle_feed(acc, *out);
        }
    }
    ok
}

#[cfg(test)]
mod tests_support {
    use super::*;
    use rlx_ir::infer::GraphExt;

    /// `loss = mean((x·w + b - t)^2)` — small, but it exercises a matmul, a
    /// broadcast add and a reduction, so the backward has real structure.
    pub fn regression(batch: usize, dim: usize) -> (Graph, Vec<TrainableParam>) {
        let mut g = Graph::new("mse");
        let x = g.input("x", Shape::new(&[batch, dim], DType::F32));
        let t = g.input("t", Shape::new(&[batch, dim], DType::F32));
        let w = g.param("w", Shape::new(&[dim, dim], DType::F32));
        let b = g.param("b", Shape::new(&[1, dim], DType::F32));
        let pred = g.mm(x, w);
        let biased = g.add(pred, b);
        let diff = g.sub(biased, t);
        let sq = g.mul(diff, diff);
        let loss = g.mean(sq, vec![0, 1], false);
        g.set_outputs(vec![loss]);
        let wrt = vec![
            TrainableParam {
                name: "w".into(),
                node: w,
            },
            TrainableParam {
                name: "b".into(),
                node: b,
            },
        ];
        (g, wrt)
    }

    pub fn initial(dim: usize) -> HashMap<String, Vec<f32>> {
        let mut map = HashMap::new();
        map.insert(
            "w".to_string(),
            (0..dim * dim).map(|i| 0.01 * (i % 7) as f32).collect(),
        );
        map.insert("b".to_string(), vec![0.0; dim]);
        map
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::*;
    use super::*;
    use rlx_ir::infer::GraphExt;

    #[test]
    fn the_fused_update_matches_a_host_optimizer() {
        // The claim this module rests on: fusing the optimizer into the graph
        // changes *where* the arithmetic happens, not what it computes. Compared
        // against `rlx-optim`'s AdamW driven from the same gradients — which is
        // the optimizer the host path would have used.
        const DIM: usize = 4;
        const BATCH: usize = 2;
        let spec = AdamSpec {
            lr: 0.05,
            weight_decay: 0.01,
            ..AdamSpec::default()
        };
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let t: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];

        // Fused.
        let (forward, wrt) = regression(BATCH, DIM);
        let start = initial(DIM);
        let mut fused =
            ResidentTrainer::new(&forward, &wrt, &start, &spec, Device::Cpu).expect("fuses");
        let mut fused_losses = Vec::new();
        for _ in 0..12 {
            let out = fused.step(&[("x", &x), ("t", &t)]);
            fused_losses.push(out[0][0]);
        }
        let fused_params = fused.params();

        // Host: the same backward graph, gradients through `rlx-optim`.
        let (forward2, _) = regression(BATCH, DIM);
        let w_id = forward2.param_id("w").unwrap();
        let b_id = forward2.param_id("b").unwrap();
        let backward = rlx_opt::autodiff::grad_with_loss(&forward2, &[w_id, b_id]);
        let mut compiled = Session::new(Device::Cpu).compile(backward);
        let mut opt = rlx_optim::AdamW::new(spec.lr);
        opt.beta1 = spec.beta1;
        opt.beta2 = spec.beta2;
        opt.eps = spec.eps;
        opt.weight_decay = spec.weight_decay;
        let mut host: HashMap<String, Vec<f32>> = initial(DIM);
        let mut host_losses = Vec::new();
        for _ in 0..12 {
            compiled.set_param("w", &host["w"]);
            compiled.set_param("b", &host["b"]);
            let outs = compiled.run(&[("x", &x), ("t", &t), ("d_output", &[1.0])]);
            host_losses.push(outs[0][0]);
            let shapes: [(&str, Vec<usize>); 2] = [("w", vec![DIM, DIM]), ("b", vec![1, DIM])];
            for (i, (name, shape)) in shapes.iter().enumerate() {
                let param = host.get_mut(*name).unwrap();
                rlx_optim::Optimizer::step(&mut opt, name, shape, param, &outs[1 + i]);
            }
            rlx_optim::Optimizer::end_iteration(&mut opt);
        }

        // Step 1 runs both on identical parameters, so it isolates "same
        // formula" from "same rounding": it must agree exactly.
        assert_eq!(
            fused_losses[0].to_bits(),
            host_losses[0].to_bits(),
            "the first step should be bit-identical: {} vs {}",
            fused_losses[0],
            host_losses[0]
        );

        // Later steps drift by float reordering, not by algorithm: the fused
        // graph evaluates `p - lr·wd·p` where `rlx-optim` evaluates
        // `p·(1 - lr·wd)`, and twelve compounding steps of that is tens of f32
        // ulps. The bound is relative and stated rather than tuned until green.
        const REL: f32 = 1e-5;
        for (step, (a, b)) in fused_losses.iter().zip(host_losses.iter()).enumerate() {
            assert!(
                (a - b).abs() <= REL * b.abs().max(1.0),
                "step {step}: fused loss {a} vs host {b}"
            );
        }
        for name in ["w", "b"] {
            for (i, (a, b)) in fused_params[name].iter().zip(host[name].iter()).enumerate() {
                assert!(
                    (a - b).abs() <= REL * b.abs().max(1.0),
                    "{name}[{i}]: fused {a} vs host {b}"
                );
            }
        }
        // Loss must actually have moved, or the comparison proves nothing.
        assert!(
            fused_losses[11] < fused_losses[0] * 0.5,
            "the fused trainer did not learn: {fused_losses:?}"
        );
    }

    #[test]
    fn the_fused_step_reads_back_the_gradient_norms() {
        const DIM: usize = 4;
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let t: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];
        let (forward, wrt) = regression(2, DIM);
        let mut fused = ResidentTrainer::new(
            &forward,
            &wrt,
            &initial(DIM),
            &AdamSpec::new(0.01),
            Device::Cpu,
        )
        .expect("fuses");
        let (outs, norms) = fused.step_with_grad_norms(&[("x", &x), ("t", &t)]);

        // The host gradients at the same (starting) params.
        let (forward2, _) = regression(2, DIM);
        let ids = [
            forward2.param_id("w").unwrap(),
            forward2.param_id("b").unwrap(),
        ];
        let mut host =
            Session::new(Device::Cpu).compile(rlx_opt::autodiff::grad_with_loss(&forward2, &ids));
        let start = initial(DIM);
        host.set_param("w", &start["w"]);
        host.set_param("b", &start["b"]);
        let h = host.run(&[("x", &x), ("t", &t), ("d_output", &[1.0])]);
        assert_eq!(outs.len(), 1, "only the loss besides the norms");
        assert!((outs[0][0] - h[0][0]).abs() < 1e-6);
        let norm = |v: &[f32]| v.iter().map(|g| g * g).sum::<f32>().sqrt();
        assert_eq!(norms.len(), 2);
        for (got, want) in norms.iter().zip([norm(&h[1]), norm(&h[2])]) {
            assert!(
                (got - want).abs() <= 1e-5 * want.max(1.0),
                "{got} vs {want}"
            );
        }
        // The plain step reads none.
        assert_eq!(fused.step(&[("x", &x), ("t", &t)]).len(), 1);
    }

    /// The fused `rule` and the host `opt` from the same start, 12 steps each →
    /// (fused losses, host losses, fused params, host params).
    #[allow(clippy::type_complexity)]
    fn fused_and_host(
        rule: FusedRule,
        mut opt: Box<dyn rlx_optim::Optimizer>,
    ) -> (
        Vec<f32>,
        Vec<f32>,
        HashMap<String, Vec<f32>>,
        HashMap<String, Vec<f32>>,
    ) {
        const DIM: usize = 4;
        const BATCH: usize = 2;
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let t: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];
        let (forward, wrt) = regression(BATCH, DIM);
        let mut fused = ResidentTrainer::with_rule(
            &forward,
            &wrt,
            &initial(DIM),
            &rule,
            Device::Cpu,
            &CompileOptions::new(),
        )
        .expect("fuses");
        let fused_losses: Vec<f32> = (0..12)
            .map(|_| fused.step(&[("x", &x), ("t", &t)])[0][0])
            .collect();

        let (forward2, _) = regression(BATCH, DIM);
        let ids = [
            forward2.param_id("w").unwrap(),
            forward2.param_id("b").unwrap(),
        ];
        let mut compiled =
            Session::new(Device::Cpu).compile(rlx_opt::autodiff::grad_with_loss(&forward2, &ids));
        let mut host = initial(DIM);
        let mut host_losses = Vec::new();
        for _ in 0..12 {
            compiled.set_param("w", &host["w"]);
            compiled.set_param("b", &host["b"]);
            let outs = compiled.run(&[("x", &x), ("t", &t), ("d_output", &[1.0])]);
            host_losses.push(outs[0][0]);
            let mut w = host["w"].clone();
            let mut b = host["b"].clone();
            let mut items = [
                rlx_optim::OptItem {
                    name: "w",
                    shape: &[DIM, DIM],
                    param: &mut w,
                    grad: &outs[1],
                },
                rlx_optim::OptItem {
                    name: "b",
                    shape: &[1, DIM],
                    param: &mut b,
                    grad: &outs[2],
                },
            ];
            opt.step_batch(&mut items);
            opt.end_iteration();
            host.insert("w".into(), w);
            host.insert("b".into(), b);
        }
        (fused_losses, host_losses, fused.params(), host)
    }

    fn assert_close(
        fused: &[f32],
        host: &[f32],
        fp: &HashMap<String, Vec<f32>>,
        hp: &HashMap<String, Vec<f32>>,
    ) {
        // The Newton–Schulz iteration is fifteen f32 matmuls a step; the host
        // sums its Frobenius norm in f64. The bound is relative and stated.
        const REL: f32 = 1e-4;
        for (step, (a, b)) in fused.iter().zip(host).enumerate() {
            assert!(
                (a - b).abs() <= REL * b.abs().max(1.0),
                "step {step}: fused {a} vs host {b}"
            );
        }
        for name in ["w", "b"] {
            for (i, (a, b)) in fp[name].iter().zip(&hp[name]).enumerate() {
                assert!(
                    (a - b).abs() <= REL * b.abs().max(1.0),
                    "{name}[{i}]: fused {a} vs host {b}"
                );
            }
        }
        assert!(fused[11] < fused[0] * 0.9, "did not learn: {fused:?}");
    }

    #[test]
    fn the_fused_muon_matches_rlx_optims_muon() {
        let mut spec = MuonSpec::new(0.02);
        spec.weight_decay = 0.01;
        let mut host = rlx_optim::Muon::new(0.02);
        host.weight_decay = 0.01;
        let (f, h, fp, hp) = fused_and_host(FusedRule::Muon(spec), Box::new(host));
        assert_close(&f, &h, &fp, &hp);
        // Without Nesterov too.
        let mut spec = MuonSpec::new(0.02);
        spec.nesterov = false;
        let mut host = rlx_optim::Muon::new(0.02);
        host.nesterov = false;
        let (f, h, fp, hp) = fused_and_host(FusedRule::Muon(spec), Box::new(host));
        assert_close(&f, &h, &fp, &hp);
    }

    #[test]
    fn the_fused_muon_adamw_matches_rlx_optims() {
        let lr = 0.05;
        let host = rlx_optim::MuonAdamW::new(lr).with_weight_decay(0.01);
        let adamw = AdamSpec {
            lr,
            beta1: host.adamw.beta1,
            beta2: host.adamw.beta2,
            eps: host.adamw.eps,
            weight_decay: 0.01,
        };
        let spec = MuonSpec {
            lr: lr * host.muon_scale,
            adamw: Some(adamw),
            muon_scale: host.muon_scale,
            ..MuonSpec::new(lr)
        };
        let (f, h, fp, hp) = fused_and_host(FusedRule::Muon(spec), Box::new(host));
        assert_close(&f, &h, &fp, &hp);
    }

    /// Twelve steps of `t` on the regression → (losses, params).
    fn run_steps(t: &mut ResidentTrainer) -> (Vec<f32>, HashMap<String, Vec<f32>>) {
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let y: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];
        let losses = (0..12)
            .map(|_| t.step(&[("x", &x), ("t", &y)])[0][0])
            .collect();
        (losses, t.params())
    }

    #[test]
    fn rules_per_param_make_the_shared_rules_steps() {
        const DIM: usize = 4;
        let (forward, wrt) = regression(2, DIM);
        let opts = CompileOptions::new();
        let adam = AdamSpec {
            weight_decay: 0.01,
            ..AdamSpec::new(0.05)
        };
        // One rule for both, given once or once each: the same step, bit for bit.
        let mut shared = ResidentTrainer::with_rule(
            &forward,
            &wrt,
            &initial(DIM),
            &FusedRule::Adam(adam),
            Device::Cpu,
            &opts,
        )
        .expect("fuses");
        let mut each = ResidentTrainer::with_rules(
            &forward,
            &wrt,
            &initial(DIM),
            &[FusedRule::Adam(adam); 2],
            Device::Cpu,
            &opts,
        )
        .expect("fuses");
        assert_eq!(run_steps(&mut shared), run_steps(&mut each));
        assert_eq!(each.param_steps(), Some(vec![12, 12]));

        // MuonAdamW is Muon on the matrix and AdamW on the rest: as two rules.
        let ms = 0.2;
        let muon_adamw = FusedRule::Muon(MuonSpec {
            lr: 0.05 * ms,
            adamw: Some(adam),
            muon_scale: ms,
            ..MuonSpec::new(0.05)
        });
        let muon_w = FusedRule::Muon(MuonSpec {
            lr: 0.05 * ms,
            weight_decay: 0.01 / ms,
            ..MuonSpec::new(0.05 * ms)
        });
        let rules: Vec<FusedRule> = wrt
            .iter()
            .map(|p| {
                if p.name == "w" {
                    muon_w
                } else {
                    FusedRule::Adam(adam)
                }
            })
            .collect();
        let mut one = ResidentTrainer::with_rule(
            &forward,
            &wrt,
            &initial(DIM),
            &muon_adamw,
            Device::Cpu,
            &opts,
        )
        .expect("fuses");
        let mut two =
            ResidentTrainer::with_rules(&forward, &wrt, &initial(DIM), &rules, Device::Cpu, &opts)
                .expect("fuses");
        let ((la, pa), (lb, pb)) = (run_steps(&mut one), run_steps(&mut two));
        for (a, b) in la.iter().zip(&lb) {
            assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "{la:?} vs {lb:?}");
        }
        for (name, a) in &pa {
            for (x, y) in a.iter().zip(&pb[name]) {
                assert!((x - y).abs() <= 1e-6 * x.abs().max(1.0), "{name}");
            }
        }

        // A rate of its own: b's 0 holds it while w trains.
        let mut held = ResidentTrainer::with_rules(
            &forward,
            &wrt,
            &initial(DIM),
            &[FusedRule::Adam(adam); 2],
            Device::Cpu,
            &opts,
        )
        .expect("fuses");
        assert!(held.set_param_lr("b", 0.0));
        assert!(!held.set_param_lr("nope", 0.0));
        let (_, p) = run_steps(&mut held);
        assert_eq!(p["b"], initial(DIM)["b"]);
        assert_ne!(p["w"], initial(DIM)["w"]);
        assert!(!shared.set_param_lr("w", 0.0), "shared rules have one rate");
        assert!(
            ResidentTrainer::with_rules(
                &forward,
                &wrt,
                &initial(DIM),
                &[FusedRule::Adam(adam)],
                Device::Cpu,
                &opts
            )
            .is_err()
        );
    }

    #[test]
    fn freezing_holds_a_parameter_and_its_moments() {
        // The gate multiplies the whole delta *including* the moment refresh, so
        // unfreezing resumes rather than lurching on moments built from
        // gradients that were never applied.
        const DIM: usize = 4;
        let (forward, wrt) = regression(2, DIM);
        let start = initial(DIM);
        let mut trainer =
            ResidentTrainer::new(&forward, &wrt, &start, &AdamSpec::new(0.1), Device::Cpu)
                .expect("fuses");
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let t: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];

        assert!(trainer.set_frozen("b", true));
        assert!(!trainer.set_frozen("nope", true));
        assert!(trainer.is_frozen("b"));
        for _ in 0..5 {
            trainer.step(&[("x", &x), ("t", &t)]);
        }
        let held = trainer.params();
        assert_eq!(held["b"], start["b"], "a frozen parameter moved");
        assert_ne!(held["w"], start["w"], "the unfrozen parameter did not move");
        // Moments held too.
        let moments = trainer.moments();
        let (_, m_b, v_b) = moments.iter().find(|(n, _, _)| n == "b").unwrap();
        assert!(
            m_b.iter().all(|x| *x == 0.0) && v_b.iter().all(|x| *x == 0.0),
            "a frozen parameter accumulated moments"
        );

        trainer.set_frozen("b", false);
        for _ in 0..5 {
            trainer.step(&[("x", &x), ("t", &t)]);
        }
        assert_ne!(
            trainer.params()["b"],
            start["b"],
            "unfreezing did not resume updates"
        );
    }

    #[test]
    fn moments_and_step_count_round_trip() {
        // Resuming needs the counter as much as the buffers: Adam's bias
        // correction is a function of it, so restoring moments at step 0 takes a
        // step the uninterrupted run never would.
        const DIM: usize = 4;
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let t: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];
        let spec = AdamSpec::new(0.05);

        let (forward, wrt) = regression(2, DIM);
        let mut a =
            ResidentTrainer::new(&forward, &wrt, &initial(DIM), &spec, Device::Cpu).unwrap();
        for _ in 0..6 {
            a.step(&[("x", &x), ("t", &t)]);
        }
        let snapshot = a.params();
        let moments = a.moments();
        let steps = a.steps();
        let continued = {
            let mut out = Vec::new();
            for _ in 0..6 {
                out.push(a.step(&[("x", &x), ("t", &t)])[0][0]);
            }
            out
        };

        let (forward2, wrt2) = regression(2, DIM);
        let mut b =
            ResidentTrainer::new(&forward2, &wrt2, &initial(DIM), &spec, Device::Cpu).unwrap();
        b.set_params(&snapshot);
        assert!(b.restore_moments(&moments, steps));
        let resumed: Vec<f32> = (0..6)
            .map(|_| b.step(&[("x", &x), ("t", &t)])[0][0])
            .collect();

        for (step, (a, b)) in continued.iter().zip(resumed.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "step {step}: resumed {b} != uninterrupted {a}"
            );
        }
    }

    #[test]
    fn an_unknown_trainable_parameter_is_an_error_not_a_panic() {
        let (forward, _) = regression(2, 4);
        let wrt = vec![TrainableParam {
            name: "nope".into(),
            node: NodeId(0),
        }];
        match ResidentTrainer::new(
            &forward,
            &wrt,
            &initial(4),
            &AdamSpec::default(),
            Device::Cpu,
        ) {
            Err(FuseError::UnknownParam(name)) => assert_eq!(name, "nope"),
            Err(other) => panic!("wrong error: {other}"),
            Ok(_) => panic!("'nope' is not a Param, so this must fail"),
        }
    }

    #[test]
    fn aux_outputs_survive_the_fusion() {
        // A forward graph ending in [loss, logits] should still hand both back:
        // reading accuracy during training should not cost a second forward.
        let mut g = Graph::new("aux");
        let x = g.input("x", Shape::new(&[2, 3], DType::F32));
        let w = g.param("w", Shape::new(&[3, 3], DType::F32));
        let logits = g.mm(x, w);
        let sq = g.mul(logits, logits);
        let loss = g.mean(sq, vec![0, 1], false);
        g.set_outputs(vec![loss, logits]);
        let wrt = vec![TrainableParam {
            name: "w".into(),
            node: w,
        }];
        let mut start = HashMap::new();
        start.insert("w".to_string(), vec![0.1; 9]);

        let mut trainer =
            ResidentTrainer::new(&g, &wrt, &start, &AdamSpec::new(0.01), Device::Cpu).unwrap();
        let out = trainer.step(&[("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
        assert_eq!(
            out.len(),
            2,
            "expected [loss, logits], got {} outputs",
            out.len()
        );
        assert_eq!(out[0].len(), 1, "loss should be scalar");
        assert_eq!(out[1].len(), 6, "logits should be [2, 3]");
    }
}

#[cfg(test)]
mod forward_only_tests {
    use super::tests_support::*;
    use super::*;

    /// The loss is a mean over rows: rows accumulated (here unequal weights,
    /// one negative) then stepped are the step on their summed gradient, a
    /// validation pass between them adding nothing. On every device here.
    #[test]
    fn accumulated_gradients_step_as_their_sum() {
        let weighted = || {
            let mut g = Graph::new("weighted");
            let x = g.input("x", Shape::new(&[1, 4], DType::F32));
            let t = g.input("t", Shape::new(&[1, 4], DType::F32));
            let k = g.input("k", Shape::new(&[1], DType::F32));
            let w = g.param("w", Shape::new(&[4, 4], DType::F32));
            let pred = g.mm(x, w);
            let diff = g.sub(pred, t);
            let sq = g.mul(diff, diff);
            let mean = g.sum(sq, vec![0, 1], false);
            let mean = g.reshape(mean, vec![1], Shape::new(&[1], DType::F32));
            let loss = g.mul(mean, k);
            let loss = g.sum(loss, vec![0], false);
            g.set_outputs(vec![loss]);
            let wrt = vec![TrainableParam {
                name: "w".into(),
                node: w,
            }];
            (g, wrt)
        };
        let rows: [([f32; 4], [f32; 4], f32); 3] = [
            ([1.0, 0.5, -0.5, 2.0], [1.0, -1.0, 0.5, 0.0], 1.0),
            ([0.25, -1.0, 1.5, 0.0], [0.0, 2.0, -1.0, 1.0], -0.3),
            ([0.7, 0.1, 0.2, -0.4], [0.5, 0.5, 0.0, -1.0], 0.6),
        ];
        let start = HashMap::from([("w".to_string(), initial(4)["w"].clone())]);
        let rule = FusedRule::Adam(AdamSpec {
            weight_decay: 0.01,
            ..AdamSpec::new(0.05)
        });
        for device in crate::available_devices() {
            let (g, wrt) = weighted();
            let mut acc = ResidentTrainer::with_accumulation(
                &g,
                &wrt,
                &start,
                &rule,
                device,
                &CompileOptions::new(),
            )
            .unwrap();
            // The reference: the gradients, summed on the host.
            let id = g.param_id("w").unwrap();
            let mut grads =
                Session::new(Device::Cpu).compile(rlx_opt::autodiff::grad_with_loss(&g, &[id]));
            let mut host = start["w"].clone();
            let (mut m, mut v) = (vec![0.0f32; 16], vec![0.0f32; 16]);
            for step in 1..=3 {
                grads.set_param("w", &host);
                let mut sum = vec![0.0f32; 16];
                for (i, (x, t, k)) in rows.iter().enumerate() {
                    let k = [*k];
                    let feeds: [(&str, &[f32]); 3] = [("x", x), ("t", t), ("k", &k)];
                    let out = grads.run(&[feeds[0], feeds[1], feeds[2], ("d_output", &[1.0])]);
                    sum.iter_mut().zip(&out[1]).for_each(|(a, b)| *a += b);
                    if i + 1 < rows.len() {
                        acc.accumulate(&feeds);
                        acc.forward_only(&feeds);
                    } else {
                        acc.step(&feeds);
                    }
                }
                for i in 0..16 {
                    m[i] = 0.9 * m[i] + 0.1 * sum[i];
                    v[i] = 0.999 * v[i] + 0.001 * sum[i] * sum[i];
                    let mh = m[i] / (1.0 - 0.9f32.powi(step));
                    let vh = v[i] / (1.0 - 0.999f32.powi(step));
                    host[i] -= 0.05 * mh / (vh.sqrt() + 1e-8) + 0.05 * 0.01 * host[i];
                }
                assert_eq!(acc.steps(), step as u64);
                for (a, b) in acc.params()["w"].iter().zip(&host) {
                    assert!((a - b).abs() < 1e-4, "{device:?} step {step}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn forward_only_moves_nothing() {
        // A validation pass must not move the weights and must not advance
        // Adam's bias correction, or the next real step differs from the one an
        // un-validated run would have taken.
        let (forward, wrt) = regression(2, 4);
        let start = initial(4);
        let mut trainer =
            ResidentTrainer::new(&forward, &wrt, &start, &AdamSpec::new(0.05), Device::Cpu)
                .unwrap();
        let x: Vec<f32> = vec![1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.0];
        let t: Vec<f32> = vec![1.0, -1.0, 0.5, 0.0, 0.0, 2.0, -1.0, 1.0];

        for _ in 0..4 {
            trainer.step(&[("x", &x), ("t", &t)]);
        }
        let before = trainer.params();
        let steps_before = trainer.steps();
        let moments_before = trainer.moments();

        let evaluated = trainer.forward_only(&[("x", &x), ("t", &t)]);
        assert_eq!(evaluated.len(), 1);
        assert_eq!(
            trainer.steps(),
            steps_before,
            "forward_only advanced the counter"
        );
        assert_eq!(trainer.params(), before, "forward_only moved the weights");
        assert_eq!(
            trainer.moments(),
            moments_before,
            "forward_only moved the moments"
        );

        // And the next real step matches one taken without the validation pass.
        let with_eval = trainer.step(&[("x", &x), ("t", &t)])[0][0];
        let (forward2, wrt2) = regression(2, 4);
        let mut clean = ResidentTrainer::new(
            &forward2,
            &wrt2,
            &initial(4),
            &AdamSpec::new(0.05),
            Device::Cpu,
        )
        .unwrap();
        for _ in 0..4 {
            clean.step(&[("x", &x), ("t", &t)]);
        }
        let without_eval = clean.step(&[("x", &x), ("t", &t)])[0][0];
        assert_eq!(
            with_eval.to_bits(),
            without_eval.to_bits(),
            "a validation pass changed the trajectory: {with_eval} vs {without_eval}"
        );
    }
}
