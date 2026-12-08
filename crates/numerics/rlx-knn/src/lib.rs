// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Nearest-neighbour search for RLX, after
//! [rinnd](https://github.com/eugenehp/rinnd) / PyNNDescent.
//!
//! - [`distance`] — NEON / AVX2 kernels: one pair, one query × four rows, a
//!   2×4 register tile, and `f32 × u8` code kernels.
//! - [`exact`] — exact k-NN with distance and top-k selection fused: blocked,
//!   parallel, never stores a distance matrix; or with the dot products from
//!   a caller's GEMM (BLAS / Accelerate), rescored exactly.
//! - [`nndescent`] — parallel, deterministic NN-Descent seeded by an RP
//!   forest ([`tree`]).
//! - [`graph`] — k-NN graphs, diversified search graphs, reverse
//!   Cuthill–McKee ordering.
//! - [`search`] — best-first graph search with a reusable [`Workspace`],
//!   batched distances and prefetch, and [`SearchIndex`], the static index.
//! - [`quant`] — per-feature 8-bit codes searched asymmetrically.
//! - [`half`] — IEEE half-precision rows scored against `f32` queries.
//!
//! The only dependency is Rayon.

pub mod distance;
pub mod exact;
pub mod graph;
pub mod half;
pub mod heap;
pub mod nndescent;
pub mod quant;
pub mod search;
pub mod tree;
pub mod visited;

pub use distance::{Kernel, Metric};
pub use exact::{exact_knn, exact_knn_gemm};
pub use graph::{Csr, KnnGraph, SearchGraphParams};
pub use nndescent::{NnDescentParams, NnDescentStats, nn_descent, nn_descent_with_stats};
pub use search::{IndexParams, Order, SearchIndex, Workspace, greedy};
