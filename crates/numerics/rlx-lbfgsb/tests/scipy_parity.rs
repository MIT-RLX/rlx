// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! rlx-lbfgsb against `scipy.optimize.minimize(method="L-BFGS-B")` on 300 generated
//! problems (`tests/vectors/`, from parity/models/scipy/lbfgsb_fixture.py in exg): the objective is evaluated
//! bit-identically on both sides, so the optimizer alone is compared — x bit for bit, the
//! iteration and evaluation counts, the status.

use serde_json::Value;

#[test]
fn matches_scipy() {
    // the vendor BLAS is part of the parity (see rlx_cpu::scipy_blas)
    assert!(
        rlx_cpu::scipy_blas::uses_accelerate() || !cfg!(target_vendor = "apple"),
        "Accelerate is off: rlx-lbfgsb is only at parity through it"
    );
    // the fixture of the platform whose reference this host reproduces
    check(if cfg!(target_vendor = "apple") {
        include_str!("vectors/lbfgsb_macos_arm64.json")
    } else {
        include_str!("vectors/lbfgsb_linux-x86_64.json")
    });
}

include!("common/check.rs");
