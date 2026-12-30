// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # rlx-bounded-es — sampling from a model through its values alone
//!
//! Stochastic bounded extremum seeking (A. Scheinker, *Gradient-Free Sampling
//! from Generative Models via Stochastic Bounded Extremum Seeking*,
//! arXiv:2610.04568; port of the MIT-licensed
//! [reference](https://github.com/alexscheinker/gradient-free-sampling)).
//! Every coordinate of a chain carries a fast cosine dither whose phase is
//! shifted by the value of `J`:
//!
//! ```text
//! dx_i = [ f_i + g √(α ω_i) cos(ω_i t + k J(x, t)) ] dt + g dW_i
//! ```
//!
//! The wiggle `δ_i ≈ g √(α/ω_i) sin θ_i` changes `J` by `∂_i J · δ_i`, which
//! feeds back through the phase; averaged over a period this leaves
//! `−(k α / 2) g² ∂_i J`. Distinct frequencies keep the coordinates apart. As
//! `ω → ∞` the chains follow
//!
//! ```text
//! dx = [ f − (k α / 2) g² ∇J ] dt + g dW
//! ```
//!
//! with one evaluation of `J` per chain and step, whatever the dimension.
//!
//! | target | `J` | [`Sde`] | gains |
//! |---|---|---|---|
//! | `e^{-E}` (Langevin) | `E` | [`Sde::langevin`] | `k = α = 1` |
//! | diffusion model, reverse time | `−log p` at forward time `T − τ` | drift = −(forward drift), `g` = forward diffusion | `k = 1, α = 2` |
//!
//! ## Which entry point
//!
//! - [`BoundedEs::sample`] — any Rust closure as the model, f64 on the host.
//! - `DeviceSampler` (feature `device`) — the model is an rlx graph; the
//!   chains stay on the device between steps.
//! - [`BoundedEs::sample_averaged`] — the limit equation, from a gradient. It
//!   is the check on the other two, and the better sampler when a gradient is
//!   available: this method needs many small steps.
//!
//! ## Choosing `ω`
//!
//! The gap to the limit closes like `ω^{-1/2}` at best and the cost grows
//! like `ω`. `J` sits inside a cosine: one dither swing, about
//! `g √(α/ω)` per coordinate, should change `k J` by less than about a radian.
//! The `ω` needed grows at least in proportion to the dimension.

#[cfg(feature = "device")]
mod device;
#[cfg(feature = "graph")]
mod graph;
mod host;
mod score;

#[cfg(feature = "device")]
pub use device::{DeviceConfig, DeviceSampler};
#[cfg(feature = "graph")]
pub use graph::{EsGraph, GraphError, Noise, io, step_graph, value_graph_from_score};
pub use host::{BoundedEs, Run, Schedule, Sde};
pub use score::{gauss_legendre, log_density_from_score};

/// The README's examples, compiled as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
