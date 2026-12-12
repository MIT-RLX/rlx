// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # rlx-linux-ref — the Linux x86-64 reference, bit for bit, in pure Rust
//!
//! What NumPy 2.3.5 / SciPy 1.17.1 compute on the Linux x86-64 reference machine
//! (an AVX2 Intel, Haswell kernels; msi), reproduced operation for operation so a
//! Rust port agrees with them exactly on Linux and in wasm:
//!
//! * [`openblas`] — OpenBLAS 0.3.30's Haswell kernels and level-2/3 drivers
//!   (`ddot`, `dnrm2`, `drot`, `dger`, `dgemv`, `dgemm` incl. its thread
//!   partitioning, `dsyrk`, `dtrmm`, `dgesv` with one and with several right-hand
//!   sides), and the LAPACK SciPy 1.18's own extensions call through the wheel's
//!   bundled 0.3.31 (`daxpy`, `dpotrf`, `dtrtrs` — threaded even for two columns);
//! * [`lapack`] — the reference LAPACK 3.12 OpenBLAS bundles (gfortran, no FMA):
//!   `dgelsd` with blocked `dgebrd`/`dgeqrf`/`dormqr`/`dormlq` and the divide-and-
//!   conquer `dlalsd`; `dsyevr` (`scipy.linalg.eigh`) with blocked `dsytrd`,
//!   the MRRR `dstemr` and `dormtr`;
//! * [`xss`] — x86-simd-sort's AVX2 `argsort` (what `np.argsort` dispatches to);
//! * [`x87`] — 64-bit-significand `long double` arithmetic (`nrm2.S`, pocketfft's
//!   `ldbl_t`).
//!
//! Every module is checked against the reference in `tests/` (fixtures generated
//! on the reference by `tools/`), zero tolerance.
//!
//! numpy's OpenBLAS release is selectable process-wide ([`use_numpy_openblas`]): 0.3.30
//! (numpy 2.3, the default) or 0.3.34 (numpy 2.5.5's snapshot `0.3.34.237.2`), whose
//! `dgemm` rounds thread ranges to 8 and whose LAPACK takes 3.12.1's `DLARF1F`,
//! `DLARFT_LVL2` (below `NX = 64`), `DORMQR`/`DORMLQ` block sizes, `DLAED4` step and
//! `DLASD7` deflation — but not its `DLAED2` tolerance (the compiled routine still
//! multiplies by 8). `DBDSQR`'s changed `DLASQ1` return is not modelled (no caller here
//! takes that path). `tests/openblas_0_3_34.rs` checks the same cases against fixtures
//! regenerated on msi (`tests/fixtures/openblas_0_3_34/` for the routines that moved).

// Deliberate in a line-for-line port of reference LAPACK / OpenBLAS (flagged
// by clippy 1.99). The control flow mirrors the Fortran/C source so the port
// can be reviewed against it, and every result is checked bit for bit:
// - `mut_range_bound`: Fortran evaluates DO-loop bounds once, so updating `I1`
//   inside DLARRB's loop leaves the iteration unchanged but feeds later tests —
//   exactly what a Rust range does.
// - `if_same_then_else`: DLARRV's `IF … ELSE IF … ELSE GO TO` keeps the second
//   test unevaluated when the first holds, as the reference does.
// - `manual_memcpy`, `explicit_counter_loop`, `needless_late_init`,
//   `int_plus_one`, `assign_op_pattern`, `manual_div_ceil`: shape only, kept as
//   the source writes them.
#![allow(
    clippy::mut_range_bound,
    clippy::if_same_then_else,
    clippy::manual_memcpy,
    clippy::explicit_counter_loop,
    clippy::needless_late_init,
    clippy::int_plus_one,
    clippy::assign_op_pattern,
    clippy::manual_div_ceil
)]

/// Which OpenBLAS release numpy's wheel bundles on the reference machine. Releases round
/// differently: 0.3.34 (numpy 2.5) rounds `dgemm`'s thread ranges to `preferred_size = 8`
/// and bundles reference LAPACK 3.12.1, whose Householder updates differ from 3.12's.
/// Process-wide, like `rlx_libm::platform`; the default is 0.3.30 (numpy 2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenBlas {
    /// numpy 2.3 (scipy-openblas 0.3.30, LAPACK 3.12).
    V0_3_30,
    /// numpy 2.5 (scipy-openblas 0.3.34, LAPACK 3.12.1).
    V0_3_34,
}

static OPENBLAS: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

/// From now on, in this process, reproduce numpy's OpenBLAS `v`.
pub fn use_numpy_openblas(v: OpenBlas) {
    OPENBLAS.store(v as u8, core::sync::atomic::Ordering::Relaxed);
}

/// Reproducing numpy's 0.3.34 (LAPACK 3.12.1).
pub(crate) fn v34() -> bool {
    numpy_openblas() == OpenBlas::V0_3_34
}

/// The numpy OpenBLAS release being reproduced ([`use_numpy_openblas`]).
pub fn numpy_openblas() -> OpenBlas {
    match OPENBLAS.load(core::sync::atomic::Ordering::Relaxed) {
        0 => OpenBlas::V0_3_30,
        _ => OpenBlas::V0_3_34,
    }
}

pub mod lapack;
mod lapack_dc;
mod lapack_dqds;
mod lapack_eig;
mod lapack_mrrr;
mod lapack_syevd;
pub mod openblas;
pub mod x87;
pub mod xss;

/// CBLAS `CblasRowMajor` / `CblasColMajor`.
pub const ROW_MAJOR: i32 = 101;
pub const COL_MAJOR: i32 = 102;
/// CBLAS `CblasNoTrans` / `CblasTrans`.
pub const NO_TRANS: i32 = 111;
pub const TRANS: i32 = 112;

pub use lapack_eig::{DSYEVR_MAX_N, dsyevr_lower, dsytrd_lower_pub as dsytrd_lower};
pub use lapack_syevd::{dstevd_v, dsyevd_lower};
