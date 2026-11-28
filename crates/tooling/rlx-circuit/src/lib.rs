// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **rlx-circuit** — exact integer arithmetic as graph nodes beside a language
//! model.
//!
//! [`insert`] appends a circuit that reads a window of token ids and, when the
//! window ends in `A op B =` (plus any part of the answer already written),
//! replaces the logits by a one-hot choice of the next answer token. Otherwise
//! the logits pass through a `Where` unchanged. No weight of the model is read
//! or written.
//!
//! - [`TokenTable`] — what each vocabulary entry means to the lexer (data, so
//!   nothing here depends on a model).
//! - [`next_token`] — the same decision made on the host, the reference the
//!   lowering is tested against.
//! - [`insert`] — the lowering. Every value is an integer small enough to be
//!   exact in f32.
//!
//! - `package` (feature) — add the circuit to an `.rlxp` language model, its
//!   token history kept as one more K/V cache.
//!
//! Motivated by arXiv:2611.26450, which hides such circuits inside pretrained
//! weights; owning the graph makes that unnecessary.

mod lower;
#[cfg(feature = "package")]
pub mod package;
mod reference;
mod table;

pub use lower::{Inserted, insert};
pub use reference::{Decision, decide, next_token};
pub use table::{Grouping, Spec, TokenTable};
