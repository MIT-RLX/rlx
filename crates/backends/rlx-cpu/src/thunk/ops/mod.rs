// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
mod attention;
pub use attention::*;
mod conv;
pub use conv::*;
mod custom;
pub(crate) use custom::*;
mod double_single;
mod dyn_quant;
pub(crate) use double_single::*;
pub use dyn_quant::dyn_quant_matmul;
pub(crate) use dyn_quant::{compile_dyn_quant_mat_mul, exec_dyn_quant_mat_mul};
mod elementwise;
pub use elementwise::*;
mod gather_fused;
pub use gather_fused::{FusedGather, FusedTable};
pub(crate) use gather_fused::{
    cpu_runs as gather_folds_run_on_cpu, exec_gather_fused, lower as lower_gather_fold,
};
pub(crate) mod helpers;
pub(crate) use helpers::*;
mod linalg;
pub(crate) use linalg::*;
mod matmul;
pub(crate) use matmul::*;
mod norm;
pub use norm::*;
mod quant;
pub use quant::*;
mod reduce;
pub use reduce::*;
mod rnn;
pub use rnn::*;
mod signal;
pub use signal::*;
mod splat;
pub(crate) use splat::*;
mod spline;
pub(crate) use spline::*;
