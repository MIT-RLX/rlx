// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live `rlx-cuda` zero-tolerance exact & bounded operator verification probes.

use std::time::Instant;

use rlx_ir::exact_probe::run_standard_probe_suite;
use rlx_runtime::{Device, Session};

#[test]
fn cuda_exact_probes_suite() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_runtime::is_available(Device::Cuda)) {
        return;
    }
    let dev = rlx_cuda::device::device_name().unwrap_or_else(|| "unknown-cuda".into());
    let uuid = rlx_cuda::device::cuda_context()
        .and_then(|c| c.uuid().ok())
        .map(|u| {
            let h: String = u.bytes.iter().map(|b| format!("{b:02x}")).collect();
            format!("GPU-{h}")
        });
    let rep = run_standard_probe_suite(&format!("rlx-cuda:{dev}"), uuid, true, |g, ins, pars| {
        let mut s = Session::new(Device::Cuda).compile(g.clone());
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
