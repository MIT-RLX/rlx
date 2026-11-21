// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! CPU `Concat` with empty operands — a KV cache before its first row
//! (`[b, 0, w]`). When every operand was empty the kernel still read each one
//! at its arena offset, which is not a real slot, and overflowed (a debug
//! panic, `attempt to add with overflow`); an empty operand now contributes
//! nothing. `all_empty_operands` failed before the fix.

use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

#[test]
fn empty_operand_contributes_nothing() {
    let w = 4usize;
    let mut g = Graph::new("concat_empty");
    let cache = g.input("cache", Shape::new(&[1, 0, w], DType::F32));
    let new = g.input("new", Shape::new(&[1, 2, w], DType::F32));
    let c = g.add_node(
        Op::Concat { axis: 1 },
        vec![cache, new],
        Shape::new(&[1, 2, w], DType::F32),
    );
    g.set_outputs(vec![c]);
    let mut cg = Session::new(Device::Cpu).compile(g);
    let rows: Vec<f32> = (0..2 * w).map(|i| i as f32).collect();
    let got = cg.run(&[("cache", &[]), ("new", &rows)]).remove(0);
    assert_eq!(got, rows);
}

/// Every operand empty: the result is empty too, and the step still runs.
#[test]
fn all_empty_operands() {
    let w = 4usize;
    let mut g = Graph::new("concat_all_empty");
    let cache = g.input("cache", Shape::new(&[1, 0, w], DType::F32));
    let other = g.input("other", Shape::new(&[1, 0, w], DType::F32));
    let x = g.input("x", Shape::new(&[1, 1, w], DType::F32));
    let c = g.add_node(
        Op::Concat { axis: 1 },
        vec![cache, other],
        Shape::new(&[1, 0, w], DType::F32),
    );
    let c2 = g.add_node(
        Op::Concat { axis: 1 },
        vec![c, x],
        Shape::new(&[1, 1, w], DType::F32),
    );
    g.set_outputs(vec![c2]);
    let mut cg = Session::new(Device::Cpu).compile(g);
    let xs = vec![1.0, 2.0, 3.0, 4.0];
    let got = cg
        .run(&[("cache", &[]), ("other", &[]), ("x", &xs)])
        .remove(0);
    assert_eq!(got, xs);
}
