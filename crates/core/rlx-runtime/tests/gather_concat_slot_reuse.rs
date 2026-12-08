// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `y = Gather(Concat([t, zeros]), idx)` twice, with only `y1 - y2` as
//! output: rlx-cpu fuses the two Gathers into the `Sub`, but builds the Concat
//! (it folds without in-place Concat tables). The planner kept only the
//! Concat's *inputs* live until the fused step (what `gather_fold_reads`
//! reports under every fold), so the Concat's own slot was reused first and
//! both Gathers read the same reused bytes — the difference came out exactly 0.

use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

const N: usize = 256;

/// How each branch computes the Concat's first table, `t` (computed, never an
/// input, so its slot is the planner's to reuse).
#[derive(Clone, Copy, Debug)]
enum Table {
    /// `tanh(x)`.
    Tanh,
    /// `Gather(x, perm) * scale`: itself a fusable Gather product, as
    /// colmap-rs built it.
    GatherMul,
}

fn graph(table: Table) -> Graph {
    let mut g = Graph::new("gather_concat_reuse");
    let col = Shape::new(&[N, 1], DType::F32);
    let x = g.input("x", col.clone());
    let xb = g.input("xb", col.clone());
    let scale = g.input("scale", col.clone());
    let scale_b = g.input("scale_b", col.clone());
    let perm = g.input("perm", Shape::new(&[N], DType::I64));
    let idx = g.input("idx", Shape::new(&[N], DType::I64));
    let zeros = g.param("zeros", Shape::new(&[1, 1], DType::F32));
    let mut branch = |src, s| {
        let t = match table {
            Table::Tanh => g.add_node(Op::Activation(Activation::Tanh), vec![src], col.clone()),
            Table::GatherMul => {
                let gx = g.add_node(Op::Gather { axis: 0 }, vec![src, perm], col.clone());
                g.add_node(Op::Binary(BinaryOp::Mul), vec![gx, s], col.clone())
            }
        };
        let cat = g.add_node(
            Op::Concat { axis: 0 },
            vec![t, zeros],
            Shape::new(&[N + 1, 1], DType::F32),
        );
        g.add_node(Op::Gather { axis: 0 }, vec![cat, idx], col.clone())
    };
    let y1 = branch(x, scale);
    let y2 = branch(xb, scale_b);
    let d = g.add_node(Op::Binary(BinaryOp::Sub), vec![y1, y2], col.clone());
    g.set_outputs(vec![d]);
    g
}

#[test]
fn gather_of_concat_reads_live_inputs() {
    let x: Vec<f32> = (0..N).map(|i| (i as f32 * 0.37).sin()).collect();
    let scale: Vec<f32> = (0..N).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
    // `xb` / `scale_b` zero, so y2 = 0 and the result is y1 itself.
    let zero = vec![0.0f32; N];
    let perm: Vec<i64> = (0..N).map(|i| ((i * 37) % N) as i64).collect();
    // Reverse order, plus the padding row (index N) every 7th.
    let idx: Vec<i64> = (0..N)
        .map(|i| {
            if i % 7 == 0 {
                N as i64
            } else {
                (N - 1 - i) as i64
            }
        })
        .collect();
    let as_f32 = |v: &[i64]| v.iter().map(|&j| j as f32).collect::<Vec<f32>>();
    let (perm_f, idx_f) = (as_f32(&perm), as_f32(&idx));
    let mut failed = vec![];
    for table in [Table::Tanh, Table::GatherMul] {
        let t = |r: usize| match table {
            Table::Tanh => x[r].tanh(),
            Table::GatherMul => x[perm[r] as usize] * scale[r],
        };
        let want: Vec<f32> = idx
            .iter()
            .map(|&j| if j as usize == N { 0.0 } else { t(j as usize) })
            .collect();
        for dev in rlx_runtime::available_devices() {
            if dev == Device::Xdna {
                continue;
            }
            let mut c = Session::new(dev).compile(graph(table));
            c.set_param("zeros", &[0.0]);
            let got = c
                .run(&[
                    ("x", &x),
                    ("xb", &zero),
                    ("scale", &scale),
                    ("scale_b", &zero),
                    ("perm", &perm_f),
                    ("idx", &idx_f),
                ])
                .remove(0);
            let bad = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| (*a - *b).abs() > 1e-5)
                .count();
            eprintln!("{table:?} {dev:?}: {bad}/{N} wrong");
            if bad > 0 {
                failed.push(format!(
                    "{table:?} {dev:?}: {bad}/{N} (first {:?})",
                    &got[..4]
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
