// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Agentic reasoning caching (ARC, arXiv:2611.09891): a problem a large
//! model reasoned through once is kept as an [`Entry`] — a template of the
//! problem class, a JSON Schema of its parameters, and the program that
//! solves it. A new query of that class is answered without the large model:
//! a small LM [`extract`](fn@crate::extract::extract)s the parameters, decoding kept to the schema, and
//! the extracted value is checked against it before anything runs. A value
//! that fails the check is a miss (hand the query to the large model), not a
//! wrong answer.
//!
//! Nothing here knows a domain: entries are data, programs are package
//! entries.

pub mod accept;
#[cfg(feature = "agent")]
pub mod agent_data;
pub mod check;
pub mod compose;
pub mod entry;
pub mod extract;
pub mod grow;
pub mod intent;
pub mod lexical;
#[cfg(feature = "training")]
pub mod qat;
pub mod router;
#[cfg(feature = "training")]
pub mod sft;
pub mod solver;
pub mod store;
#[cfg(test)]
mod testing;
#[cfg(feature = "training")]
pub mod tune;
pub mod verify;

pub use accept::{AcceptModel, Signals};
pub use entry::{Entry, Example, Joined};
pub use extract::{
    Extracted, extract, extract_batch, extract_batch_with, extract_with, extraction_prompt,
    extraction_prompt_with,
};
pub use intent::IntentModel;
pub use router::{Attempt, CacheRouter, Learned, Ranking, Routed, RouterConfig, Solver, Tier};
pub use solver::PackageSolver;
pub use store::SaveReport;
pub use verify::{Case, Policy, Report, Suite, Tolerance, verify};
