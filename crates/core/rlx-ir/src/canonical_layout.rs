// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Rewrite ops into the one axis layout every backend's kernel reads.
//!
//! Two op families accept more layouts than the kernels do:
//!
//! * **Scans** ([`Op::Cumsum`], [`Op::CumProd`], [`Op::CumMax`],
//!   [`Op::CumsumBackward`]) take any axis, and the kernels run along the last
//!   one. Another axis is transposed to the end and back.
//! * **Rank-4 attention** takes `[B, H, S, D]` and `[B, S, H, D]`, and the
//!   kernels tell them apart by which axis is `num_heads` long. When the query
//!   is as long as there are heads both fit, and the kernels read
//!   `[B, H, S, D]`: a `[B, S, H, D]` attention then mixed heads with
//!   positions, silently and at that one length only. [`tied_heads_axis`] settles
//!   it from the key's shape and from how the operands were built, and the
//!   attention is given `[B, H, S, D]` operands, which cannot be misread.
//!
//! An operand whose layout nothing reveals (a graph input with `S == H`) keeps
//! the kernels' reading, `[B, H, S, D]`.

use crate::op::Op;
use crate::shape::Dim;
use crate::{Graph, NodeId, Shape};
use std::collections::HashMap;

/// Swaps the sequence and head axes of a rank-4 attention operand.
const SWAP: [usize; 4] = [0, 2, 1, 3];

/// Apply every rewrite described in the [module docs](self). A graph that needs
/// none comes back as it is.
pub fn canonicalize_layouts(graph: Graph) -> Graph {
    let plans: Vec<Option<Vec<usize>>> = (graph.nodes().iter())
        .map(|n| scan_perm(&graph, n).or_else(|| attention_perm(&graph, n)))
        .collect();
    if plans.iter().all(Option::is_none) {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut ids: HashMap<NodeId, NodeId> = HashMap::new();
    let mut moved: HashMap<(NodeId, Vec<usize>), NodeId> = HashMap::new();
    for (node, plan) in graph.nodes().iter().zip(&plans) {
        let mut inputs: Vec<NodeId> = node.inputs.iter().map(|i| ids[i]).collect();
        let id = match plan {
            None => out.add_node(node.op.clone(), inputs, node.shape.clone()),
            Some(perm) => {
                // Attention masks are indexed by batch, head, query and key
                // whatever the operand layout, so they stay.
                let operands = match node.op {
                    Op::Attention { .. } => 3,
                    Op::AttentionBackward { .. } | Op::AttentionBackwardAll { .. } => 4,
                    _ => 1,
                };
                for x in inputs.iter_mut().take(operands) {
                    *x = *(moved.entry((*x, perm.clone())))
                        .or_insert_with(|| transpose(&mut out, *x, perm));
                }
                let shape = permuted(&node.shape, perm);
                let id = out.add_node(on_last_axis(&node.op, perm.len()), inputs, shape);
                // Both permutations are swaps, their own inverse.
                transpose(&mut out, id, perm)
            }
        };
        ids.insert(node.id, id);
    }
    out.set_outputs(graph.outputs.iter().map(|i| ids[i]).collect());
    out.set_output_names(graph.output_names().to_vec());
    out.set_vars(graph.vars().iter().map(|&(i, o)| (ids[&i], o)).collect());
    out.set_sym_defs(graph.sym_defs().to_vec());
    // Symbolic attributes name a node; every one still has its counterpart.
    out.set_sym_attrs(
        (graph.sym_attrs().iter().cloned())
            .map(|mut a| {
                a.node = ids[&a.node];
                a
            })
            .collect(),
    );
    out
}

fn permuted(shape: &Shape, perm: &[usize]) -> Shape {
    let dims: Vec<Dim> = perm.iter().map(|&p| shape.dim(p)).collect();
    Shape::from_dims(&dims, shape.dtype())
}

fn transpose(g: &mut Graph, x: NodeId, perm: &[usize]) -> NodeId {
    let shape = permuted(g.shape(x), perm);
    g.add_node(
        Op::Transpose {
            perm: perm.to_vec(),
        },
        vec![x],
        shape,
    )
}

fn on_last_axis(op: &Op, rank: usize) -> Op {
    let mut op = op.clone();
    if let Op::Cumsum { axis, .. }
    | Op::CumProd { axis, .. }
    | Op::CumMax { axis, .. }
    | Op::CumsumBackward { axis, .. } = &mut op
    {
        *axis = rank as i32 - 1;
    }
    op
}

/// The swap that brings a scan's axis to the end; `None` when it is there.
fn scan_perm(g: &Graph, node: &crate::Node) -> Option<Vec<usize>> {
    let (Op::Cumsum { axis, .. }
    | Op::CumProd { axis, .. }
    | Op::CumMax { axis, .. }
    | Op::CumsumBackward { axis, .. }) = node.op
    else {
        return None;
    };
    let rank = g.shape(*node.inputs.first()?).rank();
    let ax = if axis < 0 { axis + rank as i32 } else { axis } as usize;
    if ax + 1 >= rank {
        return None;
    }
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(ax, rank - 1);
    Some(perm)
}

/// [`SWAP`] for an attention that is `[B, S, H, D]` where the kernels would
/// read `[B, H, S, D]`.
fn attention_perm(g: &Graph, node: &crate::Node) -> Option<Vec<usize>> {
    let (Op::Attention { num_heads, .. }
    | Op::AttentionBackward { num_heads, .. }
    | Op::AttentionBackwardAll { num_heads, .. }) = node.op
    else {
        return None;
    };
    let operands = node.inputs.get(..3)?;
    (tied_heads_axis(g, operands, num_heads) == Some(2)).then(|| SWAP.to_vec())
}

/// The heads' axis (1 or 2) of rank-4 `[q, k, v]` whose query has
/// `num_heads` on both; `None` when it does not, or when nothing tells.
pub fn tied_heads_axis(g: &Graph, qkv: &[NodeId], num_heads: usize) -> Option<usize> {
    let size = |x: NodeId, axis: usize| match g.shape(x).dim(axis) {
        Dim::Static(n) => Some(n),
        Dim::Dynamic(_) => None,
    };
    let (q, k) = (qkv[0], qkv[1]);
    if num_heads < 2
        || qkv.iter().any(|&x| g.shape(x).rank() != 4)
        || size(q, 1) != Some(num_heads)
        || size(q, 2) != Some(num_heads)
    {
        return None;
    }
    // The key has at most `num_heads` heads, and a whole share of them.
    let heads = |n: usize| n > 0 && num_heads.is_multiple_of(n);
    if let (Some(k1), Some(k2)) = (size(k, 1), size(k, 2)) {
        match (heads(k1), heads(k2)) {
            (true, false) => return Some(1),
            (false, true) => return Some(2),
            _ => {}
        }
    }
    qkv.iter()
        .find_map(|&x| split_axis(g, x, 1, 2, 3))
        .map(|first| if first { 1 } else { 2 })
}

/// Walk back from `x` to where its heads were split off the features (or its
/// steps were joined), following axes `a` and `b` and the feature axis `d`.
/// `Some(true)`: `a` is the heads; `Some(false)`: `b` is.
fn split_axis(g: &Graph, mut x: NodeId, mut a: usize, mut b: usize, mut d: usize) -> Option<bool> {
    let [na, nb, nd] = [a, b, d].map(|axis| g.shape(x).dim(axis));
    loop {
        let node = g.node(x);
        match &node.op {
            Op::Transpose { perm } => {
                (a, b, d) = (*perm.get(a)?, *perm.get(b)?, *perm.get(d)?);
            }
            Op::Reshape { .. } => {
                let groups = reshape_groups(g.shape(node.inputs[0]), &node.shape)?;
                let group = |axis: usize| groups.iter().find(|(_, o)| o.contains(&axis));
                let (ga, gb, gd) = (group(a)?, group(b)?, group(d)?);
                match (ga == gd, gb == gd) {
                    (true, false) => return Some(true),
                    (false, true) => return Some(false),
                    (true, true) => return None,
                    (false, false) => {}
                }
                // Heads folded into the batch, `[B·H, S, D]`: the heads are the
                // innermost axis that was folded.
                let back = |(i, _): &(Vec<usize>, Vec<usize>), size: Dim| {
                    let from = *i.last()?;
                    (i.len() == 1 || g.shape(node.inputs[0]).dim(from) == size).then_some(from)
                };
                (a, b, d) = (back(ga, na)?, back(gb, nb)?, back(gd, nd)?);
                if a == b {
                    return None;
                }
            }
            // A cache grows along the sequence.
            Op::Concat { axis } if *axis == a => return Some(false),
            Op::Concat { axis } if *axis == b => return Some(true),
            Op::Concat { .. }
            | Op::Rope { .. }
            | Op::Activation(_)
            | Op::Cast { .. }
            | Op::StopGradient
            | Op::Narrow { .. }
            | Op::LayerNorm { .. }
            | Op::RmsNorm { .. } => {}
            Op::Binary(_) => {
                // Follow the operand that was not broadcast.
                let same = |i: &&NodeId| g.shape(**i).dims() == node.shape.dims();
                x = *node.inputs.iter().find(same)?;
                continue;
            }
            _ => return None,
        }
        x = *node.inputs.first()?;
        if g.shape(x).rank() <= a.max(b).max(d) {
            return None;
        }
    }
}

/// The smallest runs of input and output axes that hold the same elements,
/// ignoring axes of length one on the input side; `None` for a dynamic shape.
fn reshape_groups(from: &Shape, to: &Shape) -> Option<Vec<(Vec<usize>, Vec<usize>)>> {
    let dims = |s: &Shape| -> Option<Vec<usize>> {
        (s.dims().iter())
            .map(|d| match d {
                Dim::Static(n) => Some(*n),
                Dim::Dynamic(_) => None,
            })
            .collect()
    };
    let (from, to) = (dims(from)?, dims(to)?);
    if from.contains(&0) || to.contains(&0) {
        return None;
    }
    let mut ins = (0..from.len()).filter(|&i| from[i] != 1).peekable();
    let mut groups = Vec::new();
    let mut o = 0;
    while o < to.len() {
        if to[o] == 1 {
            groups.push((Vec::new(), vec![o]));
            o += 1;
            continue;
        }
        let first = ins.next()?;
        let (mut i, mut j) = (vec![first], vec![o]);
        let (mut pi, mut po) = (from[first], to[o]);
        o += 1;
        while pi != po {
            if pi < po {
                let n = ins.next()?;
                pi *= from[n];
                i.push(n);
            } else {
                po *= *to.get(o)?;
                j.push(o);
                o += 1;
            }
        }
        groups.push((i, j));
    }
    Some(groups)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DType;
    use crate::infer::GraphExt;
    use crate::op::MaskKind;

    const B: usize = 2;
    const H: usize = 4;
    const D: usize = 3;

    fn f(dims: &[usize]) -> Shape {
        Shape::new(dims, DType::F32)
    }

    fn attend(g: &mut Graph, q: NodeId, k: NodeId) -> NodeId {
        let s = g.shape(q).clone();
        g.attention_kind(q, k, k, H, D, MaskKind::None, s)
    }

    /// The perms of the transposes feeding the graph's only attention.
    fn rewritten(mut g: Graph, y: NodeId) -> bool {
        g.set_outputs(vec![y]);
        let before = g.len();
        let out = canonicalize_layouts(g);
        assert!(crate::verify::verify_all(&out).is_empty());
        let again = canonicalize_layouts(out.clone());
        assert_eq!(again.len(), out.len(), "the rewrite is not idempotent");
        out.len() != before
    }

    #[test]
    fn heads_split_off_the_features_are_axis_two() {
        let mut g = Graph::new("t");
        let x = g.input("x", f(&[B, H, H * D]));
        let q = g.reshape_(x, vec![B as i64, H as i64, H as i64, D as i64]);
        let y = attend(&mut g, q, q);
        assert!(rewritten(g, y));
    }

    #[test]
    fn heads_moved_forward_are_axis_one() {
        let mut g = Graph::new("t");
        let x = g.input("x", f(&[B, H, H * D]));
        let q = g.reshape_(x, vec![B as i64, H as i64, H as i64, D as i64]);
        let q = g.transpose_(q, vec![0, 2, 1, 3]);
        let y = attend(&mut g, q, q);
        assert!(!rewritten(g, y));
    }

    /// `Op::Rope` runs with the heads folded into the batch.
    #[test]
    fn heads_folded_into_the_batch_are_followed() {
        for back in [false, true] {
            let mut g = Graph::new("t");
            let x = g.input("x", f(&[B, H, H * D]));
            let q = g.reshape_(x, vec![B as i64, H as i64, H as i64, D as i64]);
            let q = g.transpose_(q, vec![0, 2, 1, 3]);
            let q = g.reshape_(q, vec![(B * H) as i64, H as i64, D as i64]);
            let mut q = g.reshape_(q, vec![B as i64, H as i64, H as i64, D as i64]);
            if back {
                q = g.transpose_(q, vec![0, 2, 1, 3]);
            }
            let y = attend(&mut g, q, q);
            assert_eq!(rewritten(g, y), back);
        }
    }

    #[test]
    fn a_longer_key_settles_it() {
        let mut g = Graph::new("t");
        let q = g.input("q", f(&[B, H, H, D]));
        let k = g.input("k", f(&[B, 9, H, D]));
        let y = attend(&mut g, q, k);
        assert!(rewritten(g, y));
        let mut g = Graph::new("t");
        let q = g.input("q", f(&[B, H, H, D]));
        let k = g.input("k", f(&[B, H, 9, D]));
        let y = attend(&mut g, q, k);
        assert!(!rewritten(g, y));
    }

    #[test]
    fn nothing_known_keeps_the_kernels_reading() {
        let mut g = Graph::new("t");
        let q = g.input("q", f(&[B, H, H, D]));
        let y = attend(&mut g, q, q);
        assert!(!rewritten(g, y));
    }

    #[test]
    fn scans_move_to_the_last_axis() {
        for (axis, moved) in [(0, true), (1, true), (-2, true), (2, false), (-1, false)] {
            let mut g = Graph::new("t");
            let x = g.input("x", f(&[2, 3, 5]));
            let y = g.cumsum(x, axis, false, f(&[2, 3, 5]));
            assert_eq!(rewritten(g, y), moved, "axis {axis}");
        }
    }
}
