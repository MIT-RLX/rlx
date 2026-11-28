// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Chains that meet at one node fuse into one region.
//!
//! A depthwise causal conv written as `x + Σ_j win_j · w_j` is `K` products,
//! each its own chain, joined by a line of adds. The marker used to extend only
//! a single chain, so every add whose operands came from two chains started a
//! new region and the conv stayed `2K` dispatches. Regions are SSA over steps,
//! so the whole tree is one region.

use rlx_fusion::fusion::MarkElementwiseRegions;
use rlx_fusion::limits::{FusionLimits, with_fusion_limits};
use rlx_ir::{DType, Graph, NodeId, Op, Shape, op::BinaryOp};

fn mark(g: Graph) -> Graph {
    with_fusion_limits(FusionLimits::GPU_NATIVE, || {
        rlx_fusion::pass::run_passes(g, &[&MarkElementwiseRegions], false)
    })
}

fn regions(g: &Graph) -> Vec<(usize, u32)> {
    g.nodes()
        .iter()
        .filter_map(|n| match &n.op {
            Op::ElementwiseRegion {
                chain, num_inputs, ..
            } => Some((chain.len(), *num_inputs)),
            _ => None,
        })
        .collect()
}

/// `x + Σ_{j<k} win_j · w_j`, windows `[t, c]`, taps `[1, c]` (a trailing
/// broadcast the region reads by modulus).
fn conv(k: usize, shared_product: bool) -> (Graph, Vec<NodeId>) {
    let (t, c) = (3, 8);
    let s = Shape::new(&[t, c], DType::F32);
    let mut g = Graph::new("conv");
    let x = g.input("x", s.clone());
    let mut out = x;
    let mut products = Vec::new();
    for j in 0..k {
        let win = g.input(format!("win{j}"), s.clone());
        let w = g.input(format!("w{j}"), Shape::new(&[1, c], DType::F32));
        let p = g.binary(BinaryOp::Mul, win, w, s.clone());
        products.push(p);
        out = g.binary(BinaryOp::Add, out, p, s.clone());
    }
    let mut outs = vec![out];
    if shared_product {
        // The first product is also read outside: it must stay its own output.
        outs.push(products[0]);
    }
    g.set_outputs(outs);
    (g, products)
}

#[test]
fn chains_meeting_at_an_add_become_one_region() {
    let g = mark(conv(4, false).0);
    assert!(rlx_ir::verify::verify(&g).is_empty());
    // 4 products + 4 adds, over x and 4 (window, tap) pairs.
    assert_eq!(regions(&g), vec![(8, 9)]);
    assert!(
        !g.nodes().iter().any(|n| matches!(n.op, Op::Binary(_))),
        "every binary is inside the region"
    );
}

#[test]
fn a_member_read_elsewhere_stays_an_output() {
    let g = mark(conv(4, true).0);
    assert!(rlx_ir::verify::verify(&g).is_empty());
    // The shared product cannot be absorbed (it has two readers), so it is an
    // external input of the region and still a graph output of its own.
    let outs: Vec<&Op> = g.outputs.iter().map(|o| &g.node(*o).op).collect();
    assert!(matches!(outs[0], Op::ElementwiseRegion { .. }));
    assert!(matches!(outs[1], Op::Binary(BinaryOp::Mul)));
    // x, the shared product and three (window, tap) pairs.
    assert_eq!(regions(&g), vec![(7, 8)]);
}

#[test]
fn a_merge_past_the_caps_keeps_regions_within_them() {
    // 12 taps: 24 steps over 25 inputs — over the 16-input cap merged whole.
    let g = mark(conv(12, false).0);
    assert!(rlx_ir::verify::verify(&g).is_empty());
    let rs = regions(&g);
    assert!(!rs.is_empty(), "still fuses, in admissible pieces");
    for (steps, inputs) in rs {
        assert!(
            steps <= 32 && inputs <= 16,
            "{steps} steps / {inputs} inputs"
        );
    }
}
