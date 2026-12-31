// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A causal mask gives what the same mask spelled out as an additive bias
//! gives. On the blocked GEMM the first scores blocks of rows against only the
//! keys they may see; the second always scores the full matrix.

use rlx_cpu::arena::Arena;
use rlx_cpu::thunk::{compile_thunks, execute_thunks};
use rlx_ir::bytes::AlignedCast;
use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, Op, Shape};

const NH: usize = 3;
const DH: usize = 16;
const HS: usize = NH * DH;

fn run(batch: usize, seq: usize, keys: usize, mask: MaskKind) -> Vec<f32> {
    let f = DType::F32;
    let mut g = Graph::new("attn_causal");
    let mut ins = vec![
        g.input("q", Shape::new(&[batch, seq, HS], f)),
        g.input("k", Shape::new(&[batch, keys, HS], f)),
        g.input("v", Shape::new(&[batch, keys, HS], f)),
    ];
    if matches!(mask, MaskKind::Bias) {
        ins.push(g.input("bias", Shape::new(&[batch, NH, seq, keys], f)));
    }
    let out = g.add_node(
        Op::Attention {
            num_heads: NH,
            head_dim: DH,
            v_head_dim: None,
            mask_kind: mask,
            score_scale: None,
            attn_logit_softcap: None,
        },
        ins,
        Shape::new(&[batch, seq, HS], f),
    );
    g.set_outputs(vec![out]);

    let mut arena = Arena::from_plan(rlx_opt::memory::plan_memory(&g));
    let sched = compile_thunks(&g, &arena);
    for node in g.nodes() {
        let Op::Input { name } = &node.op else {
            continue;
        };
        let n = node.shape.num_elements().unwrap();
        let data: Vec<f32> = if name == "bias" {
            // The query rows are the last `seq` of the `keys` positions.
            (0..n)
                .map(|i| {
                    let (q, k) = (i / keys % seq, i % keys);
                    if k > keys - seq + q { -1e9 } else { 0.0 }
                })
                .collect()
        } else {
            let salt = name.len() + usize::from(name.as_bytes()[0]);
            (0..n)
                .map(|i| ((i * 7919 + salt * 104_729) % 2003) as f32 / 700.0 - 1.4)
                .collect()
        };
        let off = arena.byte_offset(node.id);
        unsafe {
            let p = arena.raw_buf_mut().as_mut_ptr().add(off);
            std::ptr::copy_nonoverlapping(data.as_ptr(), p.aligned_cast::<f32>(), n);
        }
    }
    execute_thunks(&sched, arena.raw_buf_mut());
    let p = unsafe { arena.raw_buf().as_ptr().add(arena.byte_offset(out)) };
    unsafe { std::slice::from_raw_parts(p.aligned_cast::<f32>(), batch * seq * HS) }.to_vec()
}

#[test]
fn causal_matches_the_mask_as_a_bias() {
    // Block edges, a cache longer than the query, two batches, and few rows
    // against many keys (each past the path's minimum of work).
    for (batch, seq, keys) in [
        (1, 129, 129),
        (1, 128, 128),
        (1, 100, 130),
        (2, 150, 150),
        (1, 12, 1000),
    ] {
        let got = run(batch, seq, keys, MaskKind::Causal);
        let want = run(batch, seq, keys, MaskKind::Bias);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 2e-5, "b{batch} q{seq} k{keys}: max |d| {worst:e}");
    }
}
