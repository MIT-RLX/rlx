// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A static weight pack (a `Concat` over `Param`s, built on run 1 and skipped
//! after) must share no byte of its slot with anything, **including buffers
//! that die before it is built**: those are written again on run 2, over a pack
//! that is not. The backend's own guard compares offsets only, so a buffer that
//! overlaps from another offset is this planner's to prevent. Device-free.

use rlx_ir::{DType, Graph, GraphExt, Op, Shape};

const F: DType = DType::F32;

/// A wide activation dies, a small one takes the start of its bytes, and a pack
/// is born while the rest are free.
fn graph() -> Graph {
    let mut g = Graph::new("pack_over_dead_activation");
    let x = g.input("x", Shape::new(&[1, 4096], F));
    let down = g.param("down", Shape::new(&[4096, 8], F));
    let a = g.param("a", Shape::new(&[8, 16], F));
    let b = g.param("b", Shape::new(&[8, 16], F));
    let wide = g.relu(x);
    let h = g.mm(wide, down);
    let small = g.relu(h);
    let pack = g.concat_(vec![a, b], 1);
    let y = g.mm(small, pack);
    g.set_outputs(vec![y]);
    g
}

#[test]
fn a_static_pack_shares_no_bytes_with_an_earlier_buffer() {
    let g = graph();
    let plan = rlx_cuda::arena::plan_f32_uniform(&g, 16);
    let pack = g
        .nodes()
        .iter()
        .find(|n| matches!(n.op, Op::Concat { .. }))
        .expect("the pack");
    let p = &plan.assignments[&pack.id];
    for n in g.nodes().iter().filter(|n| n.id != pack.id) {
        let Some(s) = plan.assignments.get(&n.id) else {
            continue;
        };
        assert!(
            s.offset + s.size <= p.offset || p.offset + p.size <= s.offset,
            "the pack at {}..{} shares bytes with {} ({}) at {}..{}",
            p.offset,
            p.offset + p.size,
            n.id,
            n.op,
            s.offset,
            s.offset + s.size
        );
    }
}
