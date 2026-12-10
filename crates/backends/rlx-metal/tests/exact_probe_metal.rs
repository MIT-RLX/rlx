// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live `rlx-metal` zero-tolerance exact & bounded operator verification probes
//! (same suite as `exact_probe_cpu` / `exact_probe_cuda`, incl. `Int4Block`).

#![cfg(target_os = "macos")]

use std::time::Instant;

use rlx_ir::exact_probe::run_standard_probe_suite;
use rlx_runtime::{Device, Session};

#[test]
fn metal_exact_probes_suite() {
    if rlx_ir::env::skip_unless_device(
        "metal",
        cfg!(target_os = "macos"),
        rlx_runtime::is_available(Device::Metal),
    ) {
        return;
    }
    let rep = run_standard_probe_suite("rlx-metal", None, true, |g, ins, pars| {
        let mut s = Session::new(Device::Metal).compile(g.clone());
        for &(n, b, dt) in pars {
            s.set_param_typed(n, b, dt);
        }
        let t0 = Instant::now();
        let outs = s.run(ins);
        (outs, t0.elapsed().as_secs_f64() * 1e6)
    });
    assert_eq!(rep.exit_code, 0, "{rep:?}");
    eprintln!("{rep:?} | timings_us={:?}", rep.timings_us);
}
