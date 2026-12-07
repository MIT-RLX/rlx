// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lower `Op::DynQuantMatMul` to f32 primitives for backends without an integer
//! kernel. Every step is the op's contract written out, so the result is the
//! native kernel's bit for bit while the integer sum stays below 2²⁴:
//!
//! ```text
//!   x2    = Reshape(x, [m, k])
//!   hi    = Relu(ReduceMax(x2, 1))          lo = Relu(−ReduceMin(x2, 1))
//!   s     = Min(Max((hi + lo) / 255, f32::MIN_POSITIVE), f32::MAX)
//!   zp    = Round(Min(Max(lo / s, 0), 255))
//!   q     = Min(Max(Round(x2 / s) + zp, 0), 255) − zp
//!   acc   = MatMul(q, Transpose(Cast(w, F32)))
//!   out   = Reshape(acc · (s · w_scale) [+ bias], [.., n])
//! ```

use crate::pass::Pass;
use rlx_ir::op::{Activation, BinaryOp, ReduceOp};
use rlx_ir::*;
use std::collections::HashMap;

pub struct LowerDynQuantMatMul;

impl Pass for LowerDynQuantMatMul {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::DynQuantMatMul]
    }

    fn name(&self) -> &str {
        "lower_dyn_quant_matmul"
    }

    fn run(&self, graph: Graph) -> Graph {
        if !graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::DynQuantMatMul { .. }))
        {
            return graph;
        }
        let mut g = Graph::new(&graph.name);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
        for node in graph.nodes() {
            let inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
            let new_id = match node.op {
                Op::DynQuantMatMul { .. } => lower_one(&mut g, &inputs, &node.shape),
                _ => g.add_node(node.op.clone(), inputs, node.shape.clone()),
            };
            id_map.insert(node.id, new_id);
        }
        g.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
        g
    }
}

fn lower_one(g: &mut Graph, inputs: &[NodeId], out_shape: &Shape) -> NodeId {
    let (x, w, ws) = (inputs[0], inputs[1], inputs[2]);
    let f = DType::F32;
    let xs = g.node(x).shape.clone();
    let k = xs.dim(xs.rank() - 1).unwrap_static();
    let n = g.node(w).shape.dim(0).unwrap_static();
    let m = xs.num_elements().expect("dyn_quant_matmul: static x") / k.max(1);
    let mk = Shape::new(&[m, k], f);
    let col = Shape::new(&[m, 1], f);
    let scalar = Shape::new(&[], f);

    let c = |g: &mut Graph, v: f32| {
        g.add_node(
            Op::Constant {
                data: v.to_le_bytes().to_vec(),
            },
            vec![],
            scalar.clone(),
        )
    };
    let bin = |g: &mut Graph, op: BinaryOp, a: NodeId, b: NodeId, s: &Shape| {
        g.add_node(Op::Binary(op), vec![a, b], s.clone())
    };
    let act = |g: &mut Graph, a: Activation, x: NodeId, s: &Shape| {
        g.add_node(Op::Activation(a), vec![x], s.clone())
    };
    let clamp = |g: &mut Graph, x: NodeId, lo: f32, hi: f32, s: &Shape| {
        let lo = c(g, lo);
        let hi = c(g, hi);
        let y = bin(g, BinaryOp::Max, x, lo, s);
        bin(g, BinaryOp::Min, y, hi, s)
    };
    let reduce = |g: &mut Graph, op: ReduceOp, x: NodeId| {
        g.add_node(
            Op::Reduce {
                op,
                axes: vec![1],
                keep_dim: true,
            },
            vec![x],
            col.clone(),
        )
    };

    let x2 = g.add_node(
        Op::Reshape {
            new_shape: vec![m as i64, k as i64],
        },
        vec![x],
        mk.clone(),
    );
    let mx = reduce(g, ReduceOp::Max, x2);
    let hi = act(g, Activation::Relu, mx, &col);
    let mn = reduce(g, ReduceOp::Min, x2);
    let mn = act(g, Activation::Neg, mn, &col);
    let lo = act(g, Activation::Relu, mn, &col);
    let range = bin(g, BinaryOp::Add, hi, lo, &col);
    let k255 = c(g, 255.0);
    let s = bin(g, BinaryOp::Div, range, k255, &col);
    let s = clamp(g, s, f32::MIN_POSITIVE, f32::MAX, &col);
    let zp = bin(g, BinaryOp::Div, lo, s, &col);
    let zp = clamp(g, zp, 0.0, 255.0, &col);
    let zp = act(g, Activation::Round, zp, &col);
    let q = bin(g, BinaryOp::Div, x2, s, &mk);
    let q = act(g, Activation::Round, q, &mk);
    let q = bin(g, BinaryOp::Add, q, zp, &mk);
    let q = clamp(g, q, 0.0, 255.0, &mk);
    let q = bin(g, BinaryOp::Sub, q, zp, &mk);

    let wf = if g.node(w).shape.dtype() == f {
        w
    } else {
        g.add_node(Op::Cast { to: f }, vec![w], Shape::new(&[n, k], f))
    };
    let wt = g.add_node(
        Op::Transpose { perm: vec![1, 0] },
        vec![wf],
        Shape::new(&[k, n], f),
    );
    let mn_shape = Shape::new(&[m, n], f);
    let acc = g.add_node(Op::MatMul, vec![q, wt], mn_shape.clone());
    let ws = g.add_node(
        Op::Reshape {
            new_shape: vec![1, n as i64],
        },
        vec![ws],
        Shape::new(&[1, n], f),
    );
    let mult = bin(g, BinaryOp::Mul, s, ws, &mn_shape);
    let mut y = bin(g, BinaryOp::Mul, acc, mult, &mn_shape);
    if let Some(&b) = inputs.get(3) {
        let b = g.add_node(
            Op::Reshape {
                new_shape: vec![1, n as i64],
            },
            vec![b],
            Shape::new(&[1, n], f),
        );
        y = bin(g, BinaryOp::Add, y, b, &mn_shape);
    }
    let dims: Vec<i64> = out_shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static() as i64)
        .collect();
    g.add_node(Op::Reshape { new_shape: dims }, vec![y], out_shape.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_to_primitives_only() {
        let mut g = Graph::new("dq");
        let x = g.input("x", Shape::new(&[2, 3, 8], DType::F32));
        let w = g.param("w", Shape::new(&[5, 8], DType::I8));
        let s = g.param("s", Shape::new(&[5], DType::F32));
        let y = g.dyn_quant_matmul(x, w, s);
        g.set_outputs(vec![y]);
        let out = LowerDynQuantMatMul.run(g);
        assert!(
            !out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::DynQuantMatMul { .. }))
        );
        let o = out.node(out.outputs[0]);
        assert_eq!(o.shape, Shape::new(&[2, 3, 5], DType::F32));
    }
}
