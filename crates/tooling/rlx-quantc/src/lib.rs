// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Quantization compiler.** A port of the LookAtMyQuant method
//! (<https://github.com/ShinMegamiBoson/lookatmyquant>, MIT) onto RLX graphs.
//!
//! A uniform format gives every tensor the same code. The compiler instead
//! measures what each stored piece of a model costs the *output* when it alone
//! is compressed, then picks one code per piece so the whole model fits a
//! budget with the least summed damage:
//!
//! 1. **Items** ([`item`]) — every 2-D weight a graph reads through `MatMul`
//!    or `Gather`, optionally split into row buckets (an embedding table ranked
//!    by token frequency, say).
//! 2. **Measure** ([`measure`]) — quantize one item at one code, leave the rest
//!    exact, and record the KL of the model's output distribution from the
//!    original on calibration batches. Model-agnostic: any [`Model`] (an RLX
//!    graph with f32 params is [`GraphModel`]); options not measured can be
//!    predicted from an anchor code ([`Measurements::predict`]).
//! 3. **Price** ([`target`]) — a target turns an option into a cost: stored
//!    bits, plus decode operations at a price, over the batch size.
//! 4. **Allocate** ([`knapsack`], [`plan`]) — exact multiple-choice knapsack
//!    (dynamic programming over the cost, costs rounded up so the plan never
//!    exceeds the budget) for the least summed KL.
//! 5. **Apply** — [`plan::Plan::apply`] gives the fake-quantized f32 params
//!    (to score the plan with [`measure::Measurer::kl_with`]),
//!    [`plan::Plan::pack`] the packed GGUF bytes per param.
//!
//! Around that core:
//!
//! - [`imatrix`] — an importance matrix (collected by a graph tap, like
//!   `llama-imatrix`) weights the encoders, as `llama-quantize --imatrix`.
//! - [`cache`] — the KV cache's widths as items: a graph rewrite simulates
//!   the cache on every attention; targets with a `context` price it.
//! - `ldlq` (feature `ldlq`) — GPTQ / LDLQ error feedback through the input
//!   Hessian, for any GGUF code; the bytes stay a plain GGUF tensor.
//! - `distill` (feature `distill`) — fine-tune a plan's quantized weights
//!   toward the original (straight-through, Adam), codes unchanged.
//! - [`moe`] — a code per group of experts in one bank, as a graph rewrite
//!   every backend runs.
//! - [`trellis`] — bitshift trellis codes (QTIP), for measurement: RLX has
//!   no trellis decode kernel.
//!
//! The menu ([`code`]) is the GGUF tensor types `rlx-gguf` encodes
//! (byte-identical to llama.cpp's), so a plan runs through
//! `Op::DequantMatMul` on every backend and in llama.cpp. The method assumes
//! damage adds up across items; [`measure::Measurer::kl_with`] on the applied
//! plan checks that against [`plan::Plan::predicted_kl`].

pub mod cache;
pub mod code;
#[cfg(feature = "distill")]
pub mod distill;
pub mod imatrix;
pub mod item;
pub mod knapsack;
#[cfg(feature = "ldlq")]
pub mod ldlq;
pub mod measure;
pub mod moe;
pub mod pack;
pub mod plan;
pub mod target;
pub mod trellis;

pub use code::Code;
pub use imatrix::{Imatrix, ImatrixTap, Importance};
pub use item::{Item, Layout};
pub use measure::{GraphModel, Measurements, Measurer, Model, Record, Scorer};
pub use plan::{Budget, Choice, PackedTensor, Plan};
pub use target::Target;
