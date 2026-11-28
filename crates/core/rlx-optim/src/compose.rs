// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Optimizers built from parts: [`Groups`] gives each part of a model its own
//! optimizer, [`Chain`] builds one optimizer from [`Piece`]s.

use std::collections::HashMap;

use crate::common::zeros_entry;
use crate::muon::newton_schulz_orth;
use crate::{OptItem, Optimizer, OptimizerState};

/// Chooses parameters by name and shape.
pub type Selector = Box<dyn Fn(&str, &[usize]) -> bool + Send + Sync>;

struct Group {
    /// `None` takes everything left.
    selector: Option<Selector>,
    optimizer: Box<dyn Optimizer>,
    /// Learning rate relative to the one given to `set_lr`.
    lr_ratio: f32,
}

/// A different optimizer for each part of a model: a parameter goes to the
/// first group whose selector accepts it, and to the default when none does.
///
/// ```
/// use rlx_optim::{AdamW, Groups, Lion, Muon};
/// let opt = Groups::new(AdamW::new(3e-4))
///     .group(|name, _| name.starts_with("wte"), Lion::new(1e-4))
///     .group(|_, shape| shape.len() == 2, Muon::new(2e-2));
/// # let _ = opt;
/// ```
///
/// The state dict is keyed by group position, so resume with the same groups
/// in the same order.
pub struct Groups {
    /// The default is last.
    groups: Vec<Group>,
}

impl Groups {
    /// Every parameter to `default`, until groups are added.
    pub fn new(default: impl Optimizer + 'static) -> Self {
        Self {
            groups: vec![Group {
                selector: None,
                optimizer: Box::new(default),
                lr_ratio: 1.0,
            }],
        }
    }

    /// Parameters `selector` accepts (and no earlier group took) to
    /// `optimizer`, at `set_lr`'s rate.
    pub fn group(
        self,
        selector: impl Fn(&str, &[usize]) -> bool + Send + Sync + 'static,
        optimizer: impl Optimizer + 'static,
    ) -> Self {
        self.group_scaled(selector, optimizer, 1.0)
    }

    /// [`Self::group`], at `lr_ratio` × `set_lr`'s rate. The optimizer's own
    /// initial rate is untouched until `set_lr`.
    pub fn group_scaled(
        mut self,
        selector: impl Fn(&str, &[usize]) -> bool + Send + Sync + 'static,
        optimizer: impl Optimizer + 'static,
        lr_ratio: f32,
    ) -> Self {
        let last = self.groups.len() - 1;
        self.groups.insert(
            last,
            Group {
                selector: Some(Box::new(selector)),
                optimizer: Box::new(optimizer),
                lr_ratio,
            },
        );
        self
    }

    /// Index of the group `(name, shape)` goes to (the default is last).
    pub fn group_of(&self, name: &str, shape: &[usize]) -> usize {
        self.groups
            .iter()
            .position(|g| g.selector.as_ref().is_none_or(|s| s(name, shape)))
            .expect("the default group takes everything")
    }

    /// Number of groups, the default included.
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    /// Never: there is always a default.
    pub fn is_empty(&self) -> bool {
        false
    }
}

impl Optimizer for Groups {
    fn step(&mut self, name: &str, shape: &[usize], param: &mut [f32], grad: &[f32]) {
        let g = self.group_of(name, shape);
        self.groups[g].optimizer.step(name, shape, param, grad);
    }

    fn step_batch(&mut self, items: &mut [OptItem<'_>]) {
        // One batch per group, so a group's own batching still applies.
        let mut batches: Vec<Vec<OptItem<'_>>> =
            (0..self.groups.len()).map(|_| Vec::new()).collect();
        for it in items.iter_mut() {
            batches[self.group_of(it.name, it.shape)].push(OptItem {
                name: it.name,
                shape: it.shape,
                param: &mut *it.param,
                grad: it.grad,
            });
        }
        for (g, mut batch) in self.groups.iter_mut().zip(batches) {
            if !batch.is_empty() {
                g.optimizer.step_batch(&mut batch);
            }
        }
    }

    fn end_iteration(&mut self) {
        for g in &mut self.groups {
            g.optimizer.end_iteration();
        }
    }

    fn set_lr(&mut self, lr: f32) {
        for g in &mut self.groups {
            g.optimizer.set_lr(lr * g.lr_ratio);
        }
    }

    fn lr_scale(&self, name: &str) -> f32 {
        // Shapes are unknown here; selectors that need one see an empty shape.
        self.groups[self.group_of(name, &[])]
            .optimizer
            .lr_scale(name)
    }

    /// `None` when any group's optimizer has no state dict.
    fn state_dict(&self) -> Option<OptimizerState> {
        let mut out = OptimizerState::default();
        for (i, g) in self.groups.iter().enumerate() {
            let s = g.optimizer.state_dict()?;
            // The groups advance together; ones without a counter say 0.
            out.step = out.step.max(s.step);
            out.buffers
                .extend(s.buffers.into_iter().map(|(k, v)| (format!("g{i}.{k}"), v)));
        }
        Some(out)
    }

    fn load_state_dict(&mut self, state: &OptimizerState) -> bool {
        let n = self.groups.len();
        let known = |k: &str| (0..n).any(|i| k.starts_with(&format!("g{i}.")));
        if !state.buffers.iter().all(|(k, _)| known(k)) {
            return false;
        }
        self.groups.iter_mut().enumerate().all(|(i, g)| {
            let prefix = format!("g{i}.");
            g.optimizer.load_state_dict(&OptimizerState {
                step: state.step,
                buffers: state
                    .buffers
                    .iter()
                    .filter_map(|(k, v)| Some((k.strip_prefix(&prefix)?.to_string(), v.clone())))
                    .collect(),
            })
        })
    }
}

/// One stage of a [`Chain`]: each rewrites the update `u`, which starts as the
/// gradient; the chain then takes `θ ← θ − lr·u`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    /// `u ← u · min(1, max/‖u‖)`, per tensor.
    ClipNorm(f32),
    /// `m ← μ·m + u`; `u ← m`, or `u + μ·m` with Nesterov.
    Momentum { mu: f32, nesterov: bool },
    /// `m ← β·m + (1−β)·u`; `u ← m`.
    Ema(f32),
    /// Adam's bias-corrected `m̂ / (√v̂ + ε)`.
    Adam { beta1: f32, beta2: f32, eps: f32 },
    /// `u ← √max(m, n) · orth(u)` by Newton–Schulz, as in [`crate::Muon`];
    /// matrices with both sides above 1 only, everything else passes through.
    Orthogonalize { steps: u32 },
    /// `u ← sign(u)`.
    Sign,
    /// Decoupled decay: `u ← u + λ·θ`.
    Decay(f32),
    /// `u ← s·u`.
    Scale(f32),
    /// Cap the move: `‖lr·u‖ ≤ ρ·‖θ‖`, per tensor.
    TrustCap(f32),
}

impl Piece {
    /// Muon's momentum and orthogonalization defaults.
    pub const MUON: [Piece; 2] = [
        Piece::Momentum {
            mu: 0.95,
            nesterov: true,
        },
        Piece::Orthogonalize { steps: 5 },
    ];
    /// Adam's defaults.
    pub const ADAM: Piece = Piece::Adam {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
    };

    /// Whether it keeps buffers (first, second).
    fn slots(self) -> (bool, bool) {
        match self {
            Piece::Momentum { .. } | Piece::Ema(_) => (true, false),
            Piece::Adam { .. } => (true, true),
            _ => (false, false),
        }
    }
}

/// An optimizer made of [`Piece`]s applied in order.
///
/// ```
/// use rlx_optim::{Chain, Piece};
/// // Muon with gradient clipping, decay and a trust cap.
/// let opt = Chain::new(0.02)
///     .then(Piece::ClipNorm(1.0))
///     .then_all(Piece::MUON)
///     .then(Piece::Decay(0.01))
///     .then(Piece::TrustCap(0.05));
/// # let _ = opt;
/// ```
#[derive(Clone, Debug)]
pub struct Chain {
    pub lr: f32,
    pieces: Vec<Piece>,
    step: u64,
    /// Per piece: first and second buffers by parameter.
    m: Vec<HashMap<String, Vec<f32>>>,
    v: Vec<HashMap<String, Vec<f32>>>,
}

impl Chain {
    /// Plain SGD until pieces are added.
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            pieces: Vec::new(),
            step: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    /// Append a piece.
    pub fn then(mut self, piece: Piece) -> Self {
        self.pieces.push(piece);
        self.m.push(HashMap::new());
        self.v.push(HashMap::new());
        self
    }

    /// Append several.
    pub fn then_all(self, pieces: impl IntoIterator<Item = Piece>) -> Self {
        pieces.into_iter().fold(self, Self::then)
    }

    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }
}

fn norm(x: &[f32]) -> f32 {
    let s: f64 = x.iter().map(|a| f64::from(*a) * f64::from(*a)).sum();
    s.sqrt() as f32
}

fn scale(x: &mut [f32], s: f32) {
    x.iter_mut().for_each(|a| *a *= s);
}

impl Optimizer for Chain {
    fn step(&mut self, name: &str, shape: &[usize], param: &mut [f32], grad: &[f32]) {
        debug_assert_eq!(param.len(), grad.len());
        let mut u = grad.to_vec();
        for (i, piece) in self.pieces.iter().enumerate() {
            match *piece {
                Piece::ClipNorm(max) => {
                    let n = norm(&u);
                    if n > max {
                        scale(&mut u, max / n);
                    }
                }
                Piece::Momentum { mu, nesterov } => {
                    let m = zeros_entry(&mut self.m[i], name, u.len());
                    for (m, u) in m.iter_mut().zip(&mut u) {
                        *m = mu * *m + *u;
                        *u = if nesterov { *u + mu * *m } else { *m };
                    }
                }
                Piece::Ema(beta) => {
                    let m = zeros_entry(&mut self.m[i], name, u.len());
                    for (m, u) in m.iter_mut().zip(&mut u) {
                        *m = beta * *m + (1.0 - beta) * *u;
                        *u = *m;
                    }
                }
                Piece::Adam { beta1, beta2, eps } => {
                    let t = (self.step + 1) as f64;
                    let (b1, b2) = (f64::from(beta1), f64::from(beta2));
                    let (bc1, bc2) = (1.0 - b1.powf(t), 1.0 - b2.powf(t));
                    let m = zeros_entry(&mut self.m[i], name, u.len());
                    let v = zeros_entry(&mut self.v[i], name, u.len());
                    for ((m, v), u) in m.iter_mut().zip(v.iter_mut()).zip(&mut u) {
                        let g = f64::from(*u);
                        let nm = b1 * f64::from(*m) + (1.0 - b1) * g;
                        let nv = b2 * f64::from(*v) + (1.0 - b2) * g * g;
                        (*m, *v) = (nm as f32, nv as f32);
                        *u = ((nm / bc1) / ((nv / bc2).sqrt() + f64::from(eps))) as f32;
                    }
                }
                Piece::Orthogonalize { steps } => {
                    if crate::MuonAdamW::is_matrix(shape) {
                        let (r, c) = (shape[0], shape[1]);
                        u = newton_schulz_orth(&u, r, c, steps, (3.4445, -4.7750, 2.0315));
                        scale(&mut u, (r.max(c) as f32).sqrt());
                    }
                }
                Piece::Sign => u
                    .iter_mut()
                    .for_each(|a| *a = if *a == 0.0 { 0.0 } else { a.signum() }),
                Piece::Decay(wd) => u.iter_mut().zip(&*param).for_each(|(u, p)| *u += wd * p),
                Piece::Scale(s) => scale(&mut u, s),
                Piece::TrustCap(rho) => {
                    let (step, cap) = (self.lr.abs() * norm(&u), rho * norm(param).max(1e-6));
                    if step > cap {
                        scale(&mut u, cap / step);
                    }
                }
            }
        }
        for (p, u) in param.iter_mut().zip(&u) {
            *p -= self.lr * u;
        }
    }

    fn end_iteration(&mut self) {
        self.step += 1;
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }

    fn state_dict(&self) -> Option<OptimizerState> {
        let mut out = OptimizerState {
            step: self.step,
            buffers: Vec::new(),
        };
        for (i, p) in self.pieces.iter().enumerate() {
            if p.slots().0 {
                out.extend_slot(&format!("p{i}m"), &self.m[i]);
            }
            if p.slots().1 {
                out.extend_slot(&format!("p{i}v"), &self.v[i]);
            }
        }
        Some(out)
    }

    fn load_state_dict(&mut self, state: &OptimizerState) -> bool {
        let known = |k: &str| {
            self.pieces.iter().enumerate().any(|(i, p)| {
                (p.slots().0 && k.starts_with(&format!("p{i}m/")))
                    || (p.slots().1 && k.starts_with(&format!("p{i}v/")))
            })
        };
        if !state.buffers.iter().all(|(k, _)| known(k)) {
            return false;
        }
        self.step = state.step;
        for i in 0..self.pieces.len() {
            state.take_slot(&format!("p{i}m"), &mut self.m[i]);
            state.take_slot(&format!("p{i}v"), &mut self.v[i]);
        }
        true
    }
}
