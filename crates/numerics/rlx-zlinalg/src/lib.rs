// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # rlx-zlinalg — dense complex linear algebra in pure Rust
//!
//! The complex (`z`) routines NumPy and SciPy call through LAPACK, with the
//! same algorithms and conventions:
//!
//! | function | LAPACK | NumPy / SciPy |
//! |---|---|---|
//! | [`lu`], [`solve`], [`inv`], [`det`] | `zgetrf`, `zgetrs` | `linalg.inv`, `linalg.solve`, `linalg.det` |
//! | [`svd`], [`singular_values`], [`cond`] | `zgebrd`, `zbdsqr` | `linalg.svd`, `linalg.cond` |
//! | [`schur`], [`eig`], [`eigvals`] | `zgehrd`, `zhseqr`, `ztrevc` | `linalg.eig`, `scipy.linalg.schur` |
//! | [`pinv`], [`lstsq`] | via the svd (`zgelsd`'s cutoff) | `linalg.pinv`, `linalg.lstsq` |
//! | [`matrix_power`], [`fractional_matrix_power`] | | `linalg.matrix_power`, `scipy.linalg.fractional_matrix_power` |
//!
//! Results agree with NumPy to rounding (about 1e-15 relative for well
//! conditioned problems); they are not bit-for-bit. No dependencies.

mod complex;
mod eig;
mod householder;
mod lu;
mod matfn;
mod matrix;
mod pinv;
mod svd;

pub use complex::C64;
pub use eig::{Eig, Schur, eig, eigvals, hessenberg, schur};
pub use lu::{Lu, det, inv, lu, solve};
pub use matfn::{fractional_matrix_power, matrix_power};
pub use matrix::ZMat;
pub use pinv::{lstsq, pinv};
pub use svd::{Svd, cond, singular_values, svd};

/// Why a decomposition failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinalgError {
    /// The matrix is (exactly) singular.
    Singular,
    /// The operation needs a square matrix.
    NotSquare,
    /// Operand shapes do not agree.
    DimensionMismatch,
    /// The matrix has no elements.
    Empty,
    /// The input (or the result) contains infinities or NaNs.
    NotFinite,
    /// An iteration did not converge.
    NoConvergence,
}

impl core::fmt::Display for LinalgError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            LinalgError::Singular => "singular matrix",
            LinalgError::NotSquare => "matrix is not square",
            LinalgError::DimensionMismatch => "dimension mismatch",
            LinalgError::Empty => "empty matrix",
            LinalgError::NotFinite => "matrix contains infinities or NaNs",
            LinalgError::NoConvergence => "iteration did not converge",
        })
    }
}

impl std::error::Error for LinalgError {}
