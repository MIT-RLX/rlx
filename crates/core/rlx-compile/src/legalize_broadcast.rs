// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Broadcast legalization pass.
//!
//! `rlx-cpu`'s `Op::Binary` lowering uses `out[i] = lhs[i % lhs_len] OP
//! rhs[i % rhs_len]` (the `BiasAdd` / `BinaryFull` thunks). That's
//! correct iff each operand's shape is either:
//!
//! * identical to the output shape, or
//! * a scalar (single element), or
//! * a *trailing* slice of the output's shape, with no leading
//!   broadcast 1s — e.g. `[N, C] + [C]` where `C` is the trailing axis.
//!
//! Anything else — particularly the canonical conv-bias pattern
//! `[N, C, H, W] + [1, C, 1, 1]` — would interleave bias values across
//! all positions instead of channel-broadcasting them. Rather than
//! grow the thunks into a stride-aware kernel for every backend, this
//! pass rewrites the IR ahead of lowering: inserts a real `Op::Expand`
//! before each problem operand, materializing the broadcast in a
//! dedicated kernel that *does* understand axis strides. The output of
//! the pass is a graph whose `Op::Binary` nodes are all element-wise
//! over identically-shaped operands, so every backend's modulo-style
//! binary lowering becomes correct.
//!
//! This costs an extra arena buffer per legalized binary, but the
//! correctness win dominates — and the buffer's lifetime is tight
//! (single consumer), so memory planning recycles it aggressively.

use rlx_ir::shape::Dim;
use rlx_ir::{Graph, Node, NodeId, Op, Shape};
use std::collections::HashMap;

use rlx_fusion::pass::Pass;

/// Pass that materializes non-trailing broadcasts via `Op::Expand`.
pub struct LegalizeBroadcast;

impl LegalizeBroadcast {
    pub fn new() -> Self {
        Self
    }
}

impl Default for LegalizeBroadcast {
    fn default() -> Self {
        Self::new()
    }
}

impl Pass for LegalizeBroadcast {
    fn name(&self) -> &str {
        "legalize_broadcast"
    }
    fn run(&self, graph: Graph) -> Graph {
        run(graph)
    }
}

/// Free-function form for callers that don't go through the `Pass`
/// trait machinery (most backends).
pub fn run(graph: Graph) -> Graph {
    legalize_custom_attention_mask(run_with_remap(graph).0)
}

/// As [`run`], for a backend whose binary kernel handles any broadcast between
/// *static* shapes by strides (rlx-cpu's `BinaryFull`): only operands with a
/// dynamic dimension, which that kernel indexes by modulo, are materialised.
///
/// The `Expand` is a full-size copy of the broadcast operand. For the
/// conv-bias pattern `[N, C, D, H, W] + [1, C, 1, 1, 1]` that is one extra
/// write and read of the whole activation per bias, scale and shift — on a
/// SynthSeg U-Net over a 192×224×224 volume, 53–59% of the CPU forward pass.
pub fn run_static_strided(graph: Graph) -> Graph {
    legalize_custom_attention_mask(run_impl(graph, true).0)
}

/// As [`run`], for a backend whose forward attention kernels take the mask's
/// strides ([`rlx_ir::mask_strides_for_shape`]; rlx-cuda): a rank-4 additive
/// mask shared over heads stays one copy. Widened, a `[1, 1, 128, 32K]` mask
/// for 2 × 16 heads is 0.5 GiB.
pub fn run_strided_attention_mask(graph: Graph) -> Graph {
    legalize_attention_mask(run_with_remap(graph).0, true)
}

/// Run the pass and additionally return a `NodeId` remap from old →
/// new graph. Useful when callers need to translate references
/// (inputs, params, outputs) they captured before legalization.
pub fn run_with_remap(graph: Graph) -> (Graph, HashMap<NodeId, NodeId>) {
    run_impl(graph, false)
}

fn run_impl(graph: Graph, keep_static: bool) -> (Graph, HashMap<NodeId, NodeId>) {
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();

    for node in graph.nodes() {
        let new_id = legalize_node(node, &graph, &id_map, &mut out, keep_static);
        id_map.insert(node.id, new_id);
    }

    let new_outputs: Vec<NodeId> = graph.outputs.iter().map(|id| id_map[id]).collect();
    out.set_outputs(new_outputs);
    (out, id_map)
}

fn legalize_node(
    node: &Node,
    fwd_graph: &Graph,
    id_map: &HashMap<NodeId, NodeId>,
    out: &mut Graph,
    keep_static: bool,
) -> NodeId {
    let new_inputs: Vec<NodeId> = node.inputs.iter().map(|id| id_map[id]).collect();

    // For Op::Binary, expand each operand to the output shape if it's
    // mid-broadcast (i.e., shape differs and isn't a clean trailing
    // bias). Equal-shape, scalar, and trailing-broadcast operands are
    // left alone — those paths are already correct.
    if matches!(node.op, Op::Binary(_)) && node.inputs.len() == 2 {
        let out_shape = &node.shape;
        let lhs_shape = fwd_graph.node(node.inputs[0]).shape.clone();
        let rhs_shape = fwd_graph.node(node.inputs[1]).shape.clone();

        let static_ok = keep_static
            && [&lhs_shape, &rhs_shape, out_shape]
                .iter()
                .all(|s| is_static(s));
        if static_ok {
            return out.add_node(node.op.clone(), new_inputs, node.shape.clone());
        }
        let lhs_id = maybe_expand(new_inputs[0], &lhs_shape, out_shape, out);
        let rhs_id = maybe_expand(new_inputs[1], &rhs_shape, out_shape, out);
        return out.add_node(node.op.clone(), vec![lhs_id, rhs_id], node.shape.clone());
    }

    // Pass-through for everything else: copy node verbatim (with input
    // remapping).
    out.add_node(node.op.clone(), new_inputs, node.shape.clone())
}

/// Materialize a batch-broadcast `MaskKind::Custom` attention mask.
///
/// The mask is documented as `[B, S_k]`, and the CPU, Metal and Vulkan kernels
/// read it at a hard-coded `mask[b * S_k + k]` — they have no mask strides to
/// zero. So a legitimate `[1, S_k]` mask (one key-padding row broadcast over the
/// batch) makes every batch above 0 read PAST THE END of the tensor, into
/// whatever the arena happened to place next to it.
///
/// Same trade as [`LegalizeBroadcast`] itself: materialize the broadcast in the
/// IR rather than teach three kernels about strides. `[B, S_k]` is a handful of
/// floats, so the copy is free next to the attention it feeds.
///
/// The stride-driven backends (CUDA, ROCm, wgpu) get this right on their own via
/// [`rlx_ir::mask_strides_for_shape`]; expanding first is harmless there.
///
/// Split out from [`LegalizeBroadcast`] so Metal can run it alone — Metal's
/// binary kernels are stride-aware and deliberately skip the rest of that pass.
///
/// A `MaskKind::Bias` mask gets the same treatment: the CPU and Metal forward
/// and backward kernels read it as `[B, H, S_q, S_k]` at a hard-coded
/// `((b · H + h) · S_q + q) · S_k + k`, so a bias shared over heads
/// (`[B, 1, S_q, S_k]`, the usual additive window or padding bias) or over
/// the batch gave every head above 0 another row's bias or bytes past the
/// end of the tensor. It is widened to `[B, H, S_q, S_k]` once per mask.
pub fn legalize_custom_attention_mask(graph: Graph) -> Graph {
    legalize_attention_mask(graph, false)
}

fn legalize_attention_mask(graph: Graph, strided: bool) -> Graph {
    let needs = graph.nodes().iter().any(|n| {
        matches!(
            n.op,
            Op::Attention {
                mask_kind: rlx_ir::op::MaskKind::Custom | rlx_ir::op::MaskKind::Bias,
                ..
            } | Op::AttentionBackward {
                mask_kind: rlx_ir::op::MaskKind::Bias,
                ..
            } | Op::AttentionBackwardAll {
                mask_kind: rlx_ir::op::MaskKind::Bias,
                ..
            }
        )
    });
    if !needs {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    let mut widened: HashMap<(NodeId, [usize; 4]), NodeId> = HashMap::new();
    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|id| id_map[id]).collect();
        let new_id = widen_custom_mask(node, &graph, &new_inputs, &mut out)
            .or_else(|| {
                let by_stride = strided
                    && matches!(node.op, Op::Attention { .. })
                    && graph.node(*node.inputs.get(3)?).shape.rank() == 4;
                if by_stride {
                    return None;
                }
                widen_bias_mask(node, &graph, &new_inputs, &mut out, &mut widened)
            })
            .unwrap_or_else(|| out.add_node(node.op.clone(), new_inputs, node.shape.clone()));
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|i| id_map[i]).collect());
    out
}

/// `Some(new_id)` when `node` is an attention whose custom mask had to be
/// widened; `None` to copy the node through unchanged.
fn widen_custom_mask(
    node: &Node,
    fwd_graph: &Graph,
    new_inputs: &[NodeId],
    out: &mut Graph,
) -> Option<NodeId> {
    let Op::Attention {
        num_heads,
        head_dim,
        mask_kind: rlx_ir::op::MaskKind::Custom,
        ..
    } = &node.op
    else {
        return None;
    };
    if node.inputs.len() < 4 {
        return None;
    }
    let q_shape = &fwd_graph.node(node.inputs[0]).shape;
    let k_shape = &fwd_graph.node(node.inputs[1]).shape;
    let m_shape = &fwd_graph.node(node.inputs[3]).shape;
    if q_shape.rank() < 3 || k_shape.rank() < 3 {
        return None;
    }
    let m_elems = m_shape.num_elements()?;
    let geom = rlx_ir::attention_geom(q_shape, k_shape, *num_heads, *head_dim);
    // Exactly one key row present where the kernel will index `batch` of them.
    // Anything else is either already correct or a shape this mask kind does not
    // define (a per-query mask — that is what `MaskKind::Bias` is for).
    if geom.batch <= 1 || m_elems != geom.seq_k {
        return None;
    }
    let dt = m_shape.dtype();
    let flat = out.reshape(
        new_inputs[3],
        vec![1, geom.seq_k as i64],
        Shape::new(&[1, geom.seq_k], dt),
    );
    let wide = out.add_node(
        Op::Expand {
            target_shape: vec![geom.batch as i64, geom.seq_k as i64],
        },
        vec![flat],
        Shape::new(&[geom.batch, geom.seq_k], dt),
    );
    let mut ins = new_inputs.to_vec();
    ins[3] = wide;
    Some(out.add_node(node.op.clone(), ins, node.shape.clone()))
}

/// `Some(new_id)` when `node` is an attention (forward or backward) whose
/// additive bias broadcasts over heads or batch and had to be widened to
/// `[B, H, S_q, S_k]`; `None` to copy the node through unchanged.
fn widen_bias_mask(
    node: &Node,
    fwd_graph: &Graph,
    new_inputs: &[NodeId],
    out: &mut Graph,
    widened: &mut HashMap<(NodeId, [usize; 4]), NodeId>,
) -> Option<NodeId> {
    use rlx_ir::op::MaskKind;
    let (num_heads, head_dim, at) = match &node.op {
        Op::Attention {
            num_heads,
            head_dim,
            mask_kind: MaskKind::Bias,
            ..
        } => (*num_heads, *head_dim, 3),
        Op::AttentionBackward {
            num_heads,
            head_dim,
            mask_kind: MaskKind::Bias,
            ..
        }
        | Op::AttentionBackwardAll {
            num_heads,
            head_dim,
            mask_kind: MaskKind::Bias,
        } => (*num_heads, *head_dim, 4),
        _ => return None,
    };
    if node.inputs.len() <= at {
        return None;
    }
    let q_shape = &fwd_graph.node(node.inputs[0]).shape;
    let k_shape = &fwd_graph.node(node.inputs[1]).shape;
    let m_shape = &fwd_graph.node(node.inputs[at]).shape;
    if q_shape.rank() < 3 || k_shape.rank() < 3 {
        return None;
    }
    let geom = rlx_ir::attention_geom(q_shape, k_shape, num_heads, head_dim);
    let full = [geom.batch, geom.heads, geom.seq_q, geom.seq_k];
    let dims: Vec<usize> = m_shape
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => Some(*n),
            Dim::Dynamic(_) => None,
        })
        .collect::<Option<_>>()?;
    if dims.iter().product::<usize>() == full.iter().product::<usize>() {
        return None;
    }
    // Right-aligned against [B, H, S_q, S_k], every axis full or 1.
    if dims.len() > 4 {
        return None;
    }
    let mut four = [1usize; 4];
    four[4 - dims.len()..].copy_from_slice(&dims);
    if four.iter().zip(&full).any(|(&d, &f)| d != f && d != 1) {
        return None;
    }
    let src = new_inputs[at];
    let wide = *widened.entry((src, full)).or_insert_with(|| {
        let dt = m_shape.dtype();
        let at4 = |d: &[usize]| d.iter().map(|&n| n as i64).collect::<Vec<i64>>();
        let four_id = if dims.len() == 4 {
            src
        } else {
            out.reshape(src, at4(&four), Shape::new(&four, dt))
        };
        out.add_node(
            Op::Expand {
                target_shape: at4(&full),
            },
            vec![four_id],
            Shape::new(&full, dt),
        )
    });
    let mut ins = new_inputs.to_vec();
    ins[at] = wide;
    Some(out.add_node(node.op.clone(), ins, node.shape.clone()))
}

fn maybe_expand(id: NodeId, src: &Shape, target: &Shape, out: &mut Graph) -> NodeId {
    if shape_eq(src, target) {
        return id;
    }
    if is_scalar(src) {
        return id;
    }
    if is_clean_trailing_broadcast(src, target) {
        return id;
    }

    // Non-trivial broadcast: materialize via Op::Expand.
    let target_dims_i64: Vec<i64> = target
        .dims()
        .iter()
        .map(|d| match d {
            Dim::Static(n) => *n as i64,
            Dim::Dynamic(_) => -1,
        })
        .collect();
    out.add_node(
        Op::Expand {
            target_shape: target_dims_i64,
        },
        vec![id],
        target.clone(),
    )
}

fn is_static(s: &Shape) -> bool {
    s.dims().iter().all(|d| matches!(d, Dim::Static(_)))
}

fn shape_eq(a: &Shape, b: &Shape) -> bool {
    a.dims() == b.dims() && a.dtype() == b.dtype()
}

fn is_scalar(s: &Shape) -> bool {
    let n: usize = s
        .dims()
        .iter()
        .filter_map(|d| match d {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .product();
    n == 1
}

/// Returns `true` when `src` is a "clean trailing slice" of `target`:
/// every dim of `src` matches the corresponding right-aligned dim of
/// `target` exactly (no broadcast-via-1 within `src`). This is the
/// pattern the modulo-indexed `BinaryFull` kernel handles correctly.
fn is_clean_trailing_broadcast(src: &Shape, target: &Shape) -> bool {
    let s_dims = src.dims();
    let t_dims = target.dims();
    if s_dims.len() > t_dims.len() {
        return false;
    }
    let off = t_dims.len() - s_dims.len();
    for i in 0..s_dims.len() {
        match (s_dims[i], t_dims[off + i]) {
            (Dim::Static(a), Dim::Static(b)) if a == b => {}
            // Matching dynamic dims (same symbol) — treat as equal.
            (Dim::Dynamic(a), Dim::Dynamic(b)) if a == b => {}
            // Anything else (including 1 vs N) — not a clean trailing
            // pattern; needs Expand.
            _ => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::op::*;
    use rlx_ir::*;

    #[test]
    fn passthrough_for_equal_shapes() {
        let f = DType::F32;
        let mut g = Graph::new("eq");
        let a = g.input("a", Shape::new(&[4, 8], f));
        let b = g.input("b", Shape::new(&[4, 8], f));
        let c = g.binary(BinaryOp::Add, a, b, Shape::new(&[4, 8], f));
        g.set_outputs(vec![c]);
        let n_before = g.len();
        let g2 = run(g);
        assert_eq!(g2.len(), n_before, "no Expand inserted for equal shapes");
    }

    #[test]
    fn passthrough_for_trailing_bias() {
        let f = DType::F32;
        let mut g = Graph::new("trail");
        let a = g.input("a", Shape::new(&[4, 8], f));
        let b = g.input("b", Shape::new(&[8], f));
        let c = g.binary(BinaryOp::Add, a, b, Shape::new(&[4, 8], f));
        g.set_outputs(vec![c]);
        let n_before = g.len();
        let g2 = run(g);
        assert_eq!(
            g2.len(),
            n_before,
            "no Expand inserted for trailing-bias broadcast"
        );
    }

    #[test]
    fn inserts_expand_for_channel_broadcast() {
        let f = DType::F32;
        let mut g = Graph::new("chan");
        let a = g.input("a", Shape::new(&[1, 2, 3, 3], f));
        let b = g.input("b", Shape::new(&[1, 2, 1, 1], f));
        let c = g.binary(BinaryOp::Add, a, b, Shape::new(&[1, 2, 3, 3], f));
        g.set_outputs(vec![c]);
        let n_before = g.len();
        let g2 = run(g);
        assert!(
            g2.len() > n_before,
            "Expand should be inserted for [1,2,1,1] → [1,2,3,3]"
        );
        // Find the Expand node.
        let has_expand = g2.nodes().iter().any(|n| matches!(n.op, Op::Expand { .. }));
        assert!(has_expand);
    }
}
