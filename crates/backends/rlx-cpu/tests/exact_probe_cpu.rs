// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Live `rlx-cpu` zero-tolerance exact & bounded operator verification probes.

use rlx_cpu::arena::Arena;
use rlx_cpu::thunk::{compile_thunks, execute_thunks};
use rlx_ir::exact_probe::{run_int4block_probe, run_standard_probe_suite};
use rlx_ir::{DType, Graph, Op};

fn run_cpu(
    g: &Graph,
    ins: &[(&str, &[f32])],
    pars: &[(&str, &[u8], DType)],
) -> (Vec<Vec<f32>>, f64) {
    let mut ar = Arena::from_plan(rlx_opt::memory::plan_memory(g));
    let sc = compile_thunks(g, &ar);
    for nd in g.nodes() {
        let off = ar.byte_offset(nd.id);
        let mut wr = |b: &[u8]| ar.raw_buf_mut()[off..off + b.len()].copy_from_slice(b);
        if let Op::Input { name } = &nd.op
            && let Some(i) = ins.iter().find(|p| p.0 == name)
        {
            wr(&i.1.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        } else if let Op::Param { name } = &nd.op
            && let Some(p) = pars.iter().find(|p| p.0 == name)
        {
            wr(p.1);
        }
    }
    execute_thunks(&sc, ar.raw_buf_mut());
    let mut outs = Vec::with_capacity(g.outputs.len());
    for &id in &g.outputs {
        let (off, n) = (ar.byte_offset(id), g.node(id).shape.num_elements().unwrap());
        let sl = &ar.raw_buf()[off..off + n * 4];
        outs.push(
            sl.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        );
    }
    (outs, 0.0)
}

#[test]
fn cpu_exact_probes_suite() {
    let rep = run_standard_probe_suite("rlx-cpu", None, true, run_cpu);
    assert_eq!(rep.exit_code, 0, "{rep:?}");
    eprintln!("{rep:?}");
}

/// `Int4Block` nibbles are signed `[-8, 7]` (issue #25). Covers the m = 1
/// fused path and the m > 1 dequant + sgemm path at 0 ULP.
#[test]
fn cpu_int4block_signed_nibbles_exact() {
    for s in [[1, 32, 4], [1, 128, 128], [2, 64, 8], [5, 96, 7]] {
        for sd in [7u64, 17] {
            run_int4block_probe(&s, sd, run_cpu).0.unwrap();
        }
    }
}
