// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact parity against scipy.ndimage 1.18.1 / dipy 1.12.1 on Linux x86-64 (msi's
//! wheels: SSE2 builds without FMA, glibc's libm, OpenBLAS), replayed on every host
//! after `use_linux_reference()` (`tests/vectors/linux-x86_64/vectors.json`).

use rlx_imreg::ndimage;
use serde_json::Value;

fn vectors() -> Value {
    serde_json::from_str(include_str!("vectors/linux-x86_64/vectors.json")).unwrap()
}
fn setup() {
    rlx_libm::platform::use_linux_reference();
}

include!("common/cases.rs");
