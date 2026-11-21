// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Turn asymmetric `Attention` (V / output head width `v_head_dim` ≠ the Q / K
//! width `head_dim`, as MLA uses) into the symmetric op, for backends whose
//! kernel only has one head width.
//!
//! Zero-padding a head to a common width `w = max(head_dim, v_head_dim)` is
//! exact: zero Q / K columns add nothing to `q · k`, and zero V columns give
//! zero output columns, which are sliced off. The score scale is pinned to the
//! original `head_dim^-0.5` (the symmetric op would otherwise use `w^-0.5`).
//!
//! ```text
//! V [b, kv, h·v] → [b, kv, h, v] → pad → [b, kv, h, w] → [b, kv, h·w]
//! (Q, K likewise when head_dim < w)
//! out [b, s, h·w] → [b, s, h, w] → narrow v → [b, s, h·v]
//! ```

use std::collections::HashMap;

use rlx_ir::op::PadMode;
use rlx_ir::{Dim, Graph, NodeId, Op, OpKind, Shape};

use crate::Pass;

fn static3(shape: &Shape) -> Option<[usize; 3]> {
    let d: Vec<usize> = shape
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            Dim::Dynamic(_) => None,
        })
        .collect::<Option<_>>()?;
    d.try_into().ok()
}

/// `x` `[b, s, h·from]` with each head zero-padded to `to`.
fn pad_heads(g: &mut Graph, x: NodeId, heads: usize, from: usize, to: usize) -> Option<NodeId> {
    if from == to {
        return Some(x);
    }
    let shape = g.node(x).shape.clone();
    let [b, s, w] = static3(&shape)?;
    if w != heads * from {
        return None;
    }
    let dt = shape.dtype();
    let at = |d: &[usize]| d.iter().map(|&n| n as i64).collect::<Vec<i64>>();
    let split = g.add_node(
        Op::Reshape {
            new_shape: at(&[b, s, heads, from]),
        },
        vec![x],
        Shape::new(&[b, s, heads, from], dt),
    );
    let padded = g.add_node(
        Op::Pad {
            pads: vec![[0, 0], [0, 0], [0, 0], [0, to - from]],
            mode: PadMode::Constant(0.0),
        },
        vec![split],
        Shape::new(&[b, s, heads, to], dt),
    );
    Some(g.add_node(
        Op::Reshape {
            new_shape: at(&[b, s, heads * to]),
        },
        vec![padded],
        Shape::new(&[b, s, heads * to], dt),
    ))
}

/// See the module docs.
pub struct PadAttentionWidth;

impl Pass for PadAttentionWidth {
    fn trigger_kinds(&self) -> &[OpKind] {
        &[OpKind::Attention]
    }

    fn name(&self) -> &str {
        "pad_attention_width"
    }

    fn run(&self, graph: Graph) -> Graph {
        let asymmetric = |op: &Op| matches!(op, Op::Attention { head_dim, v_head_dim: Some(v), .. } if v != head_dim);
        if !graph.nodes().iter().any(|n| asymmetric(&n.op)) {
            return graph;
        }
        let mut out = Graph::new(&graph.name);
        let mut map: HashMap<NodeId, NodeId> = HashMap::new();
        for node in graph.nodes() {
            let inputs: Vec<NodeId> = node.inputs.iter().map(|i| map[i]).collect();
            let rewritten = match &node.op {
                Op::Attention {
                    num_heads,
                    head_dim,
                    v_head_dim: Some(v),
                    mask_kind,
                    score_scale,
                    attn_logit_softcap,
                } if v != head_dim && inputs.len() >= 3 => (|| {
                    let (h, hd, v) = (*num_heads, *head_dim, *v);
                    let w = hd.max(v);
                    let [b, s, _] = static3(&node.shape)?;
                    // K / V may carry fewer (shared) heads than Q
                    let [_, _, kw] = static3(&out.node(inputs[1]).shape)?;
                    let kv = (kw % hd == 0).then_some(kw / hd)?;
                    let mut ins = inputs.clone();
                    ins[0] = pad_heads(&mut out, ins[0], h, hd, w)?;
                    ins[1] = pad_heads(&mut out, ins[1], kv, hd, w)?;
                    ins[2] = pad_heads(&mut out, ins[2], kv, v, w)?;
                    let dt = node.shape.dtype();
                    let attn = out.add_node(
                        Op::Attention {
                            num_heads: h,
                            head_dim: w,
                            v_head_dim: None,
                            mask_kind: *mask_kind,
                            // keep the original scale, not w^-0.5
                            score_scale: Some(score_scale.unwrap_or((hd as f32).powf(-0.5))),
                            attn_logit_softcap: *attn_logit_softcap,
                        },
                        ins,
                        Shape::new(&[b, s, h * w], dt),
                    );
                    let split = out.add_node(
                        Op::Reshape {
                            new_shape: vec![b as i64, s as i64, h as i64, w as i64],
                        },
                        vec![attn],
                        Shape::new(&[b, s, h, w], dt),
                    );
                    let narrow = out.add_node(
                        Op::Narrow {
                            axis: 3,
                            start: 0,
                            len: v,
                        },
                        vec![split],
                        Shape::new(&[b, s, h, v], dt),
                    );
                    Some(out.add_node(
                        Op::Reshape {
                            new_shape: vec![b as i64, s as i64, (h * v) as i64],
                        },
                        vec![narrow],
                        node.shape.clone(),
                    ))
                })(),
                _ => None,
            };
            let id = match rewritten {
                Some(id) => id,
                None => {
                    let id = out.add_node(node.op.clone(), inputs, node.shape.clone());
                    let n = out.node_mut(id);
                    n.name = node.name.clone();
                    n.origin = node.origin.clone();
                    id
                }
            };
            map.insert(node.id, id);
        }
        out.set_outputs(graph.outputs.iter().map(|o| map[o]).collect());
        out.set_vars(graph.vars().iter().map(|(i, o)| (map[i], *o)).collect());
        out
    }
}
