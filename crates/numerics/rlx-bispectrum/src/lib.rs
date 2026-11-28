// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Selective G-bispectra for RLX: features of a signal that are exactly
//! invariant to a group action and complete (the signal is recoverable up
//! to that action, for generic inputs).
//!
//! A port of the `bispectrum` PyTorch library (Mathe, Myers Lantow,
//! Mataigne, Miolane — NeurIPS 2026, arXiv:2605.07270) to rlx graphs:
//!
//! | type | group / domain | input | output (per row) |
//! |---|---|---|---|
//! | [`CnOnCn`] / [`So2OnS1`] | `C_n` on itself | `n` | `2n` (complex, real-block) |
//! | [`TorusOnTorus`] | `C_{n_1} × … × C_{n_d}` | `Π n_i` | `2 Π n_i` (complex) |
//! | [`DnOnDn`] | dihedral `D_n` | `2n` | `5 + 16⌊(n−1)/2⌋` selective (real) |
//! | [`OctaOnOcta`] | octahedral `O` | `24` | `172` selective, `576` full (real) |
//! | [`So2OnDisk`] | SO(2) on the disk | `L²` | `2 · output_size` (complex) |
//! | [`So3OnS2`] | SO(3) on the sphere | `nlat · nlon` | `2 · output_size` (complex) |
//! | [`FiniteGroupBispectrum`] | any [`FiniteGroup`] with real irreps | group order | chosen pairs |
//!
//! Complex outputs use the real-block layout of `Op::Fft`: the real parts of
//! all coefficients, then all imaginary parts. Coefficient order matches the
//! Python library's `index_map`.
//!
//! # How it runs
//!
//! Every bispectrum is a fixed polynomial of the input: the Fourier
//! transform is linear (`x = F(f)`) and each output is a weighted sum of
//! `x_i x_j x_k`, a contraction of shared bilinear rows with `x`, or (SO(3)'s
//! CG power entries) a sum of squared bilinear rows. Group-specific work
//! (irreps, Clebsch–Gordan, Bessel roots, quadrature) happens once, on the
//! host in f64, producing a [`PolyInvariant`]. Its Fourier step is a dense
//! matrix (finite groups, disk), a grid DFT (cyclic, torus — per-axis
//! `Op::Fft` or DFT matmuls, see [`FourierPath`]; never a `|G|²` matrix on
//! the host), or a two-stage spherical-harmonic transform (SO(3)). The graph
//! uses core primitives only (`MatMul`, `Fft`, axis-0 `Gather`, `Mul`,
//! `Narrow`, `Reshape`, `Reduce`, `Concat`, `Transpose`), so it runs on every
//! rlx backend and is differentiable in both AD modes.
//!
//! ```no_run
//! use rlx_bispectrum::{Bispectrum, CnOnCn};
//!
//! let bsp = CnOnCn::new(8, true).unwrap();
//! let graph = bsp.graph(4, rlx_ir::DType::F32); // input "f": [4, 8] → [4, 16]
//! # let _ = graph;
//! ```
//!
//! Every type offers the selective set and a full set (`selective = false`;
//! the Python library has full sets only for the abelian groups and SO(3)).
//!
//! # Inversion
//!
//! [`TorusOnTorus::invert`] (cyclic and torus, Algorithm 2 of Mataigne et
//! al.), [`So2OnDisk::invert`] (the Myers–Miolane bootstrap) and
//! [`FiniteGroupBispectrum::invert`] (dihedral, octahedral, any finite group:
//! bootstrap from `F(ρ0)` and an orthogonal frame for the seed irrep, exact
//! chain extraction through the Clebsch–Gordan blocks, Levenberg–Marquardt
//! polish) recover a signal up to the group action, from selective or full
//! coefficients, in f64. SO(3) inversion is an open problem (the Python
//! `SO3onS2.invert` raises).

mod disk;
mod finite;
mod invariant;
mod linalg;
mod so3;
mod torus;
mod wigner;

pub use disk::{DiskCoefficient, So2OnDisk, bessel_jn, default_bandlimit};
pub use finite::{DnOnDn, FiniteGroup, FiniteGroupBispectrum, Irrep, OctaOnOcta};
pub use invariant::{Contraction, Output, PolyInvariant, Term, Term2};
pub use so3::So3OnS2;
pub use torus::{CnOnCn, FourierPath, So2OnS1, TorusOnTorus};

use rlx_ir::{DType, Graph, NodeId};

/// Errors from building or inverting a bispectrum.
#[derive(Clone, Debug, PartialEq)]
pub enum BispectrumError {
    /// Bad sizes, malformed group data, or an unsupported configuration.
    Invalid(String),
    /// A numerically singular step (zero pivot, rank-deficient basis).
    Singular(String),
}

impl std::fmt::Display for BispectrumError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid bispectrum configuration: {m}"),
            Self::Singular(m) => write!(f, "singular bispectrum computation: {m}"),
        }
    }
}

impl std::error::Error for BispectrumError {}

/// Common surface of every bispectrum in this crate.
pub trait Bispectrum {
    /// The host-derived tables this bispectrum evaluates.
    fn invariant(&self) -> &PolyInvariant;

    /// Whether coefficients are complex (output is real-block, twice as
    /// wide as [`Self::output_size`]).
    fn is_complex(&self) -> bool;

    /// Scalars per input row.
    fn input_len(&self) -> usize {
        self.invariant().input_len()
    }

    /// Scalars per output row.
    fn output_len(&self) -> usize {
        self.invariant().output_len()
    }

    /// Bispectral coefficients per row (complex ones count once).
    fn output_size(&self) -> usize {
        let n = self.output_len();
        if self.is_complex() { n / 2 } else { n }
    }

    /// Append to `g`: `f` is `[B, input_len]` (F32/F64), result
    /// `[B, output_len]`.
    fn build(&self, g: &mut Graph, f: NodeId) -> NodeId {
        self.invariant().build(g, f)
    }

    /// Standalone graph with input `"f"` of shape `[batch, input_len]`.
    fn graph(&self, batch: usize, dtype: DType) -> Graph {
        self.invariant().graph(batch, dtype)
    }

    /// Host f64 evaluation (`[batch, input_len]` → `[batch, output_len]`).
    fn eval(&self, f: &[f64]) -> Vec<f64> {
        self.invariant().eval(f)
    }
}
