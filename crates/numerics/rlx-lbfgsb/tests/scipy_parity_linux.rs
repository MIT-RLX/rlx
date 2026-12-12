// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! rlx-lbfgsb against SciPy 1.18.1's Linux x86-64 wheel (an SSE2 build without FMA, its
//! bundled OpenBLAS 0.3.31) on the same 300 problems, replayed on any host after
//! `use_linux_reference()` (`tests/vectors/lbfgsb_linux-x86_64.json`, from
//! `parity/models/scipy/lbfgsb_fixture.py` run on msi).

use serde_json::Value;

#[test]
fn matches_scipy_linux_x86_64() {
    rlx_libm::platform::use_linux_reference();
    assert!(!rlx_cpu::scipy_blas::uses_accelerate());
    check(include_str!("vectors/lbfgsb_linux-x86_64.json"));
}

include!("common/check.rs");
