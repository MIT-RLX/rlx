// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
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

/// A volume's `(nslices, nrows, ncols)`.
pub type Shape = [usize; 3];
