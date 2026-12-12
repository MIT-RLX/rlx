// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # rlx-imreg — dipy.align's volume registration, bit for bit
//!
//! `mne.transforms.compute_volume_registration` runs dipy 1.12's `affine_registration`
//! (centre of mass, then translation, rigid and affine fits maximising Parzen-window mutual
//! information with SciPy's L-BFGS-B over a Gaussian scale space) and its
//! `SymmetricDiffeomorphicRegistration` (cross-correlation). This crate reproduces those
//! from dipy's Cython source and the SciPy 1.18.1 `ndimage` C it calls, matched against the
//! compiled extensions SciPy and dipy ship for macOS arm64.
//!
//! Volumes are C-ordered `[nslices][nrows][ncols]` flat slices with a [`Shape`].

pub mod crosscorr;
pub mod imaffine;
pub mod imwarp;
pub mod linalg;
pub mod metric;
pub mod ndimage;
pub mod parzen;
pub mod transforms;
pub mod vfields;

/// Whether the reference reproduced is the clang-contracted macOS arm64 build (`a*b + c`
/// fused where one expression has it) rather than the Linux x86-64 wheels (SSE2, no FMA):
/// [`rlx_libm::platform::apple_reference`], so Linux, wasm and a process that called
/// `use_linux_reference()` take the Linux arm.
#[inline]
pub(crate) fn fused() -> bool {
    rlx_libm::platform::apple_reference()
}

/// `a*b + c` as the reproduced build computes a product added in one C expression: fused
/// (clang's contraction on macOS arm64) or rounded twice (the SSE2 Linux wheels).
pub(crate) trait Fmadd {
    fn fmadd(self, b: f64, c: f64) -> f64;
}

impl Fmadd for f64 {
    #[inline(always)]
    fn fmadd(self, b: f64, c: f64) -> f64 {
        if fused() {
            self.mul_add(b, c)
        } else {
            self * b + c
        }
    }
}

/// A volume's `(nslices, nrows, ncols)`.
pub type Shape = [usize; 3];

/// Why a registration could not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A grid-to-world (or derived) affine LAPACK cannot invert; dipy raises
    /// `LinAlgError` there.
    Singular(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::Singular(what) => write!(f, "singular matrix: {what}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
