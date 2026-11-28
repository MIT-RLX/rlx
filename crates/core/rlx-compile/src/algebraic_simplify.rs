// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Algebraic simplification on graphs with constant leaves.
//!
//! Complements [`crate::const_fold::ConstantFolding`] by rewriting ops that have
//! one constant operand and one dynamic operand (e.g. `mul(x, 0) → 0`).

use rlx_fusion::pass::Pass;
use rlx_ir::op::BinaryOp;
use rlx_ir::{Graph, NodeId, Op};
use std::collections::HashMap;

fn decode_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn encode_f32(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn constant_f32_values(graph: &Graph, id: NodeId) -> Option<Vec<f32>> {
    match &graph.node(id).op {
        Op::Constant { data } => Some(decode_f32(data)),
        _ => None,
    }
}

fn is_all_zero(v: &[f32]) -> bool {
    v.iter().all(|&x| x == 0.0)
}

fn is_all_one(v: &[f32]) -> bool {
    v.iter().all(|&x| x == 1.0)
}

fn zeros_like(graph: &mut Graph, shape: &rlx_ir::Shape) -> NodeId {
    let n = shape.num_elements().unwrap_or(1);
    graph.add_node(
        Op::Constant {
            data: encode_f32(&vec![0.0; n]),
        },
        vec![],
        shape.clone(),
    )
}

/// A transpose that moves only size-1 axes leaves the row-major bytes where
/// they were: the non-unit axes keep their relative order. Decode-time graphs
/// are full of them (`[1, h, d] → [h, 1, d]` at one token), and as reshapes they
/// cost no copy. Static shapes only.
fn transpose_is_reshape(graph: &Graph, input: NodeId, perm: &[usize]) -> bool {
    let shape = &graph.node(input).shape;
    if shape.rank() != perm.len() {
        return false;
    }
    let mut last = None;
    for &axis in perm {
        let d = shape.dim(axis);
        if !d.is_static() {
            return false;
        }
        let d = d.unwrap_static();
        if d != 1 {
            if last.is_some_and(|l| axis < l) {
                return false;
            }
            last = Some(axis);
        }
    }
    true
}

/// One pass of local binary simplification.
pub fn algebraic_simplify(graph: &Graph) -> Graph {
    let mut out = Graph::new(graph.name.clone());
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let simplified = if let Op::Binary(op) = &node.op {
            if new_inputs.len() != 2 {
                None
            } else {
                let (a, b) = (new_inputs[0], new_inputs[1]);
                let a_const = constant_f32_values(&out, a);
                let b_const = constant_f32_values(&out, b);
                let out_elems = node.shape.num_elements().unwrap_or(0);
                let const_matches = |c: &[f32]| c.len() == out_elems || c.len() == 1;
                // Folding `x + 0` away is only sound when `x` already HAS the
                // node's shape. `add(param[1,G,d], zeros[B,G,d])` is the idiom
                // for broadcasting a learned query across the batch — dropping
                // the add leaves consumers with a [1,G,d] tensor where [B,G,d]
                // was declared. CPU broadcasts on the fly and hides it; MLX
                // rejects the reshape and the model dies on that backend only.
                let keeps_shape = |id: NodeId| out.node(id).shape == node.shape;
                match (op, a_const.as_deref(), b_const.as_deref()) {
                    (BinaryOp::Add, Some(c), None)
                        if const_matches(c) && is_all_zero(c) && keeps_shape(b) =>
                    {
                        Some(b)
                    }
                    (BinaryOp::Add, None, Some(c))
                        if const_matches(c) && is_all_zero(c) && keeps_shape(a) =>
                    {
                        Some(a)
                    }
                    (BinaryOp::Sub, None, Some(c))
                        if const_matches(c) && is_all_zero(c) && keeps_shape(a) =>
                    {
                        Some(a)
                    }
                    (BinaryOp::Mul, Some(c), None)
                        if const_matches(c) && (is_all_zero(c) || is_all_one(c)) =>
                    {
                        if is_all_zero(c) {
                            Some(zeros_like(&mut out, &node.shape))
                        } else if keeps_shape(b) {
                            Some(b)
                        } else {
                            None
                        }
                    }
                    (BinaryOp::Mul, None, Some(c))
                        if const_matches(c) && (is_all_zero(c) || is_all_one(c)) =>
                    {
                        if is_all_zero(c) {
                            Some(zeros_like(&mut out, &node.shape))
                        } else if keeps_shape(a) {
                            Some(a)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
        } else {
            None
        };

        let op = match &node.op {
            Op::Transpose { perm }
                if new_inputs.len() == 1 && transpose_is_reshape(&out, new_inputs[0], perm) =>
            {
                let dims = node.shape.dims();
                match dims
                    .iter()
                    .map(|d| d.is_static().then(|| d.unwrap_static()))
                    .collect::<Option<Vec<_>>>()
                {
                    Some(dims) => Op::Reshape {
                        new_shape: dims.into_iter().map(|d| d as i64).collect(),
                    },
                    None => node.op.clone(),
                }
            }
            _ => node.op.clone(),
        };
        let new_id = if let Some(reuse_id) = simplified {
            reuse_id
        } else {
            out.add_node(op, new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }

    let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|o| id_map[o]).collect();
    out.set_outputs(new_outputs);
    out
}

pub struct AlgebraicSimplify;

impl Pass for AlgebraicSimplify {
    fn name(&self) -> &str {
        "algebraic_simplify"
    }

    fn run(&self, graph: Graph) -> Graph {
        algebraic_simplify(&graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::Shape;
    use rlx_ir::op::BinaryOp;
    use rlx_ir::*;

    #[test]
    fn mul_by_zero_scalar_zeros_output() {
        let s = Shape::new(&[4], DType::F32);
        let mut g = Graph::new("t");
        let x = g.input("x", s.clone());
        let z = g.add_node(
            Op::Constant {
                data: 0.0f32.to_le_bytes().to_vec(),
            },
            vec![],
            Shape::new(&[1], DType::F32),
        );
        let y = g.binary(BinaryOp::Mul, x, z, s.clone());
        g.set_outputs(vec![y]);

        let out = algebraic_simplify(&g);
        assert!(matches!(out.node(out.outputs[0]).op, Op::Constant { .. }));
    }

    #[test]
    fn transpose_of_unit_axes_becomes_reshape() {
        let mut g = Graph::new("t");
        let x = g.input("x", Shape::new(&[1, 4, 3], DType::F32));
        let moved = g.add_node(
            Op::Transpose {
                perm: vec![1, 0, 2],
            },
            vec![x],
            Shape::new(&[4, 1, 3], DType::F32),
        );
        let real = g.add_node(
            Op::Transpose {
                perm: vec![0, 2, 1],
            },
            vec![x],
            Shape::new(&[1, 3, 4], DType::F32),
        );
        g.set_outputs(vec![moved, real]);

        let out = algebraic_simplify(&g);
        match &out.node(out.outputs[0]).op {
            Op::Reshape { new_shape } => assert_eq!(new_shape, &[4, 1, 3]),
            other => panic!("unit-axis transpose kept as {other:?}"),
        }
        assert!(matches!(out.node(out.outputs[1]).op, Op::Transpose { .. }));
    }
}
