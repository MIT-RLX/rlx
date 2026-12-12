// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact parity against scipy.ndimage 1.18.1 / dipy 1.12.1 on macOS arm64
//! (`tests/vectors/vectors.json` from `tools/gen_vectors.py`).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use rlx_imreg::ndimage;
use serde_json::Value;

fn vectors() -> Value {
    serde_json::from_str(include_str!("vectors/vectors.json")).unwrap()
}
fn setup() {}

include!("common/cases.rs");
