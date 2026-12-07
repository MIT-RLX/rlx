// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A graph that declares the same param twice (one `Op::Param` node per read, same name)
//! binds both reads with one `set_param`. Each node used to get its own slot, and all but
//! one stayed zero.

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

#[test]
fn same_name_params_are_one_tensor() {
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("dup");
    let x = g.input("x", f(&[2, 2]));
    let w1 = g.param("w", f(&[2, 2]));
    let y = g.mm(x, w1);
    let w2 = g.param("w", f(&[2, 2]));
    let y = g.mm(y, w2);
    g.set_outputs(vec![y]);
    let mut c = Session::new(Device::Cpu).compile(g);
    c.set_param("w", &[2.0, 0.0, 0.0, 3.0]);
    let got = c.run(&[("x", &[1.0, 1.0, 1.0, 1.0])]).remove(0);
    assert_eq!(got, [4.0, 9.0, 4.0, 9.0]);
}
