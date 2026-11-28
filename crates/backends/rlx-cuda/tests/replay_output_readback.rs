// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Regression: a captured-graph replay must return *this* run's outputs.
//!
//! The replay path queues the output device→host copy into page-locked staging
//! and then reads the staging. A copy into page-locked memory is truly
//! asynchronous, so the read has to wait for it; when it does not, the host
//! reads whatever the previous run left there. Identical inputs every run (as in
//! a benchmark) hide that completely, so each run here feeds a different value,
//! and the output is large enough that the copy is still in flight when the
//! host starts reading.
//!
//! One test function: the env options are process-global (see
//! `set_param_under_capture.rs`).

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

const N: usize = 1 << 22;

#[test]
fn replay_returns_current_outputs() {
    if rlx_ir::env::skip_unless_device("cuda", true, rlx_cuda::is_available()) {
        return;
    }
    rlx_ir::env::set("RLX_CUDA_EXEC_MODE", "graph");
    rlx_ir::env::set("RLX_CUDA_WHOLE_GRAPH_CAPTURE", "1");

    let mut g = Graph::new("replay_readback");
    let x = g.input("x", Shape::new(&[N], DType::F32));
    let two = g.full(&[N], 2.0, DType::F32);
    let y = g.mul(x, two);
    g.set_outputs(vec![y]);

    let mut s = Session::new(Device::Cuda).compile(g);
    // Past the eager warm-up and the capturing run, well into replays.
    for step in 1..=12u32 {
        let k = step as f32;
        let out = s.run(&[("x", &vec![k; N])]).pop().expect("output");
        assert_eq!(out.len(), N);
        for &j in &[0, N / 2, N - 1] {
            assert_eq!(
                out[j],
                2.0 * k,
                "step {step}, element {j}: got {}, want {} — the replay returned \
                 a previous run's output",
                out[j],
                2.0 * k
            );
        }
    }
}
