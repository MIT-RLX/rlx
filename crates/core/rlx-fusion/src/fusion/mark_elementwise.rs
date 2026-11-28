// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `mark_elementwise` — extracted from the `fusion` module for navigability (see `mod.rs`).

#![allow(unused_imports)]

use crate::pass::{Pass, PassResult};
use rlx_ir::op::*;
use rlx_ir::*;
use std::collections::HashMap;

// ── Helper: graph rewriter ──────────────────────────────────────────────

use crate::graph_rewrite::Rewriter;

// ── Pass 1: MatMul + Bias + Activation → FusedMatMulBiasAct ─────────────

use super::*;

pub struct MarkElementwiseRegions;

impl Pass for MarkElementwiseRegions {
    fn name(&self) -> &str {
        "mark_elementwise_regions"
    }

    fn run(&self, graph: Graph) -> Graph {
        self.run_with_status(graph).graph
    }

    fn run_with_status(&self, graph: Graph) -> PassResult {
        // Tally consumer counts for every node id.
        let mut consumers: HashMap<NodeId, usize> = HashMap::new();
        for node in graph.nodes() {
            for &input in &node.inputs {
                *consumers.entry(input).or_insert(0) += 1;
            }
        }
        for &out in &graph.outputs {
            *consumers.entry(out).or_insert(0) += 1;
        }

        // Predicate: does this op qualify for chain inclusion? Newer scalar
        // activations (`Activation::region_fusable() == false`) stay on the
        // standalone kernel path — the fused-region kernels don't carry their
        // opcodes yet.
        let chain_eligible = |op: &Op| -> bool {
            match op {
                Op::Activation(a) => a.region_fusable(),
                Op::Binary(b) => b.region_fusable(),
                Op::Cast { .. } | Op::Compare(_) | Op::Where => true,
                _ => false,
            }
        };

        // Per-node refinement: a `Cast { to }` only qualifies when the
        // destination dtype matches the operand's dtype. The chain
        // kernel runs entirely in f32 register scratch and writes the
        // tail back to the output node's arena slot — which is sized
        // for the tail dtype. A cross-dtype Cast inside the chain would
        // lose precision (no actual conversion happens in scratch) AND
        // mis-size the final write (an F16 output slot is half the
        // bytes of f32). Same-dtype Casts are trivially propagated.
        let chain_step_safe = |graph: &Graph, node: &rlx_ir::Node| -> bool {
            // Complex ops (C64/C128) can never join an element-wise region: the
            // region kernel processes one f32 lane per thread and cannot re-pair
            // the interleaved `[re, im]` lanes (complex mul ≠ per-lane mul, a
            // complex cast is a lane MOVE). Keep them as standalone Binary/Cast
            // nodes so each backend's dedicated complex kernel runs instead.
            if node.shape.dtype().is_complex()
                || node
                    .inputs
                    .iter()
                    .any(|id| graph.shape(*id).dtype().is_complex())
            {
                return false;
            }
            match &node.op {
                Op::Cast { to } => {
                    let in_dt = graph.shape(node.inputs[0]).dtype();
                    *to == in_dt
                }
                _ => true,
            }
        };

        // For each node, compute which region it belongs to. A region is a
        // set of chain-eligible nodes whose every member but one (the tail)
        // has exactly one consumer, inside the region; the tail is the only
        // member read from outside. A node joins the regions of every input
        // that is such a single-consumer member, so `a·w0 + b·w1` (two
        // chains meeting at an add) becomes one region rather than three —
        // the chain encoding is SSA over steps, a DAG fits as well as a line.
        // `region_of` maps a member to its region's root; `chain_step_idx`
        // is the member's topological position (the order its step runs in).
        let pos: HashMap<NodeId, u32> = graph
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id, i as u32))
            .collect();
        let mut region_of: HashMap<NodeId, NodeId> = HashMap::new();
        let mut chain_step_idx: HashMap<NodeId, u32> = HashMap::new();
        let mut members_of: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        let limits = crate::limits::active_fusion_limits();

        for node in graph.nodes() {
            if !chain_eligible(&node.op) {
                continue;
            }
            if !chain_step_safe(&graph, node) {
                continue;
            }
            // Each input must either match the output element count
            // exactly OR be a trailing-shape broadcast. The kernel reads
            // `arena[input_offs[i] + (gid % input_modulus[i])]` for
            // broadcast inputs; non-broadcast inputs leave the modulus
            // at 0 to skip the modulo.
            //
            // "Its element count divides the output's" is NOT enough: a
            // per-channel `[1,C,1,1]` against `[N,C,H,W]` divides too, and
            // `gid % C` then walks the channel with the innermost axis —
            // a batch-norm scale fused this way was wrong in 70 of 120
            // elements on CPU and wgpu alike. Mid-shape broadcasts stay out
            // of the region (LegalizeBroadcast materialises them later).
            let out_shape = &node.shape;
            let shape_ok = node
                .inputs
                .iter()
                .all(|id| region_indexable(graph.shape(*id), out_shape));
            if !shape_ok {
                continue;
            }
            // Regions this node can absorb: those of inputs that are members
            // read only by this node. An input read elsewhere too stays the
            // tail of its own region and is an external input here. BLAS /
            // splat render ops are explicit fusion boundaries.
            let mut roots: Vec<NodeId> = Vec::new();
            let mut boundary = false;
            for &input in &node.inputs {
                if graph.node(input).op.is_fusion_boundary() {
                    boundary = true;
                    break;
                }
                if let Some(&root) = region_of.get(&input)
                    && consumers.get(&input).copied() == Some(1)
                    && !roots.contains(&root)
                {
                    roots.push(root);
                }
            }
            if boundary {
                roots.clear();
            }
            let fits = |roots: &[NodeId]| {
                let mut set: std::collections::HashSet<NodeId> = roots
                    .iter()
                    .flat_map(|r| members_of[r].iter().copied())
                    .collect();
                set.insert(node.id);
                if set.len() as u32 > limits.max_elementwise_steps {
                    return false;
                }
                let mut external: std::collections::HashSet<NodeId> = Default::default();
                for m in &set {
                    let inputs = if *m == node.id {
                        &node.inputs
                    } else {
                        &graph.node(*m).inputs
                    };
                    for inp in inputs {
                        if !set.contains(inp) {
                            external.insert(*inp);
                        }
                    }
                }
                external.len() as u32 <= limits.max_elementwise_inputs
            };
            if !roots.is_empty() && !fits(&roots) {
                // Too big merged: keep the first region only if that fits,
                // else start afresh.
                roots.truncate(1);
                if !fits(&roots) {
                    roots.clear();
                }
            }
            let root = roots.first().copied().unwrap_or(node.id);
            let mut members = members_of.remove(&root).unwrap_or_default();
            for r in &roots[roots.len().min(1)..] {
                for m in members_of.remove(r).unwrap_or_default() {
                    region_of.insert(m, root);
                    members.push(m);
                }
            }
            members.push(node.id);
            members_of.insert(root, members);
            region_of.insert(node.id, root);
            chain_step_idx.insert(node.id, pos[&node.id]);
        }

        // Group nodes by region_id; only regions with ≥2 nodes are worth fusing.
        // The "region tail" (= last node) becomes the new ElementwiseRegion node.
        let mut by_region: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
        for node in graph.nodes() {
            if let Some(&root) = region_of.get(&node.id) {
                by_region.entry(root).or_default().push(node.id);
            }
        }

        // Each region's "tail" is the node with the highest chain_step_idx.
        // For correctness, the tail must be the only node in the region with
        // a non-region or multi-consumer outflow — otherwise the region would
        // span past it. Skip regions where the tail isn't unique (= chain
        // forks internally).
        let mut tail_of_region: HashMap<NodeId, NodeId> = HashMap::new();
        for (root, members) in &by_region {
            if members.len() < 2 {
                continue;
            }
            let max_idx = members.iter().map(|id| chain_step_idx[id]).max().unwrap();
            let tails: Vec<_> = members
                .iter()
                .filter(|id| chain_step_idx[id] == max_idx)
                .collect();
            if tails.len() != 1 {
                continue;
            }
            tail_of_region.insert(*root, *tails[0]);
        }

        // Drop regions that exceed what a native region kernel can express.
        //
        // This check belongs HERE, in the analysis phase, and used to live in
        // the rewrite below — which was a latent correctness bug, not a style
        // point. The rewrite replaces every non-tail member with a
        // `NodeId(u32::MAX)` sentinel on the promise that the tail will emit
        // the real region and rewire them. Bailing out at the tail broke that
        // promise after the sentinels were already written, leaving consumers
        // pointing at a node that does not exist:
        //
        //   IR verifier failed after pass `mark_elementwise_regions`:
        //     at %20: input %4294967295 references non-existent node
        //
        // Only `debug_assert_valid!` caught it, so a release build handed the
        // dangling operand to the backend. Reproduces with 20 distinct inputs
        // against `max_elementwise_inputs: 16`.
        let over_limit = |members: &[NodeId]| {
            let limits = crate::limits::active_fusion_limits();
            if members.len() as u32 > limits.max_elementwise_steps {
                return true;
            }
            // External inputs = operands of members that are not themselves
            // members. Counted the same way the rewrite does, so the two
            // phases cannot disagree about which regions are admissible.
            let member_set: std::collections::HashSet<NodeId> = members.iter().copied().collect();
            let mut external: std::collections::HashSet<NodeId> = Default::default();
            for m in members {
                for &inp in &graph.node(*m).inputs {
                    if !member_set.contains(&inp) {
                        external.insert(inp);
                    }
                }
            }
            external.len() as u32 > limits.max_elementwise_inputs
        };

        // Drop "regions" that aren't worth fusing (size < 2 or non-unique tail)
        // or that no kernel could express.
        let by_region: HashMap<NodeId, Vec<NodeId>> = by_region
            .into_iter()
            .filter(|(root, members)| tail_of_region.contains_key(root) && !over_limit(members))
            .collect();

        if by_region.is_empty() {
            return PassResult::unchanged(graph);
        }

        // Rewrite the graph: copy non-region nodes verbatim; for each region,
        // emit a single ElementwiseRegion at the tail's position (in topo order)
        // and replace each region member's NodeId in the id map with that.
        let mut rw = Rewriter::new(&graph.name);
        // Track region nodes already emitted (we emit at tail's topo position).
        let mut emitted_region: HashMap<NodeId, NodeId> = HashMap::new();

        for node in graph.nodes() {
            if let Some(&root) = region_of.get(&node.id)
                && let Some(&tail) = tail_of_region.get(&root)
            {
                if emitted_region.contains_key(&root) {
                    // Member but tail already emitted (or not tail). Map to
                    // either the new region node (if tail) or to a sentinel
                    // we never look up directly. Internal members are not
                    // referenced after fusion (single-consumer guarantee),
                    // so we map them to the region node id for safety.
                    let region_new = emitted_region[&root];
                    rw.replace(node.id, region_new);
                    continue;
                }
                if node.id == tail {
                    // Sort region members in topological (= chain step) order.
                    let members = &by_region[&root];
                    let mut ordered: Vec<NodeId> = members.clone();
                    ordered.sort_by_key(|id| chain_step_idx[id]);

                    // Collect external inputs (chain inputs that aren't members).
                    // SSA: each chain step refers to either an external input
                    // or a previous step. Build the chain.
                    let mut external_inputs: Vec<NodeId> = Vec::new();
                    let mut input_idx_of: HashMap<NodeId, u32> = HashMap::new();
                    let mut step_idx_of: HashMap<NodeId, u32> = HashMap::new();
                    for (i, member_id) in ordered.iter().enumerate() {
                        step_idx_of.insert(*member_id, i as u32);
                        let n = graph.node(*member_id);
                        for &inp in &n.inputs {
                            if !step_idx_of.contains_key(&inp) && !input_idx_of.contains_key(&inp) {
                                let idx = external_inputs.len() as u32;
                                input_idx_of.insert(inp, idx);
                                external_inputs.push(inp);
                            }
                        }
                    }

                    // The analysis phase already dropped over-limit regions,
                    // so reaching here means the two phases disagreed about
                    // what is admissible. Bailing out now cannot be done
                    // safely — this region's non-tail members were replaced by
                    // sentinels on the way in, and there is no longer anything
                    // to rewire them to. Say so instead of emitting a graph
                    // with dangling operands.
                    let limits = crate::limits::active_fusion_limits();
                    debug_assert!(
                        external_inputs.len() as u32 <= limits.max_elementwise_inputs
                            && ordered.len() as u32 <= limits.max_elementwise_steps,
                        "mark_elementwise_regions: region at {root:?} passed the analysis \
                         phase with {} inputs / {} steps but exceeds limits {}/{} — the \
                         two phases must agree, or members already replaced by sentinels \
                         are left dangling",
                        external_inputs.len(),
                        ordered.len(),
                        limits.max_elementwise_inputs,
                        limits.max_elementwise_steps,
                    );

                    let resolve = |id: NodeId| -> ChainOperand {
                        if let Some(&i) = input_idx_of.get(&id) {
                            ChainOperand::Input(i)
                        } else {
                            ChainOperand::Step(step_idx_of[&id])
                        }
                    };
                    let mut chain: Vec<ChainStep> = Vec::with_capacity(ordered.len());
                    for member_id in &ordered {
                        let n = graph.node(*member_id);
                        let step = match &n.op {
                            Op::Activation(a) => ChainStep::Activation(*a, resolve(n.inputs[0])),
                            Op::Cast { to } => ChainStep::Cast(*to, resolve(n.inputs[0])),
                            Op::Binary(op) => {
                                ChainStep::Binary(*op, resolve(n.inputs[0]), resolve(n.inputs[1]))
                            }
                            Op::Compare(op) => {
                                ChainStep::Compare(*op, resolve(n.inputs[0]), resolve(n.inputs[1]))
                            }
                            Op::Where => ChainStep::Where(
                                resolve(n.inputs[0]),
                                resolve(n.inputs[1]),
                                resolve(n.inputs[2]),
                            ),
                            _ => unreachable!("non-chain-eligible op in region"),
                        };
                        chain.push(step);
                    }

                    // PLAN L2 quality: per-input broadcast metadata.
                    // `scalar_input_mask` is the fast-path bitfield
                    // (bit `i` set ⇒ input `i` is a single-element
                    // scalar). `input_modulus[i]` is the per-input
                    // element count: 0 means "no broadcast" (kernel
                    // reads gid directly), >0 means tile by modulo.
                    // Encoder enforces `out_elems % in_elems == 0`
                    // upstream so the modulo divides cleanly.
                    let mut scalar_input_mask: u32 = 0;
                    let mut input_modulus = [0u32; 16];
                    let region_shape_elems = graph.node(tail).shape.num_elements();
                    for (i, &ext) in external_inputs.iter().enumerate() {
                        if i >= 16 {
                            break;
                        }
                        let in_elems = graph.shape(ext).num_elements();
                        match (in_elems, region_shape_elems) {
                            (Some(1), Some(o)) if o != 1 => {
                                scalar_input_mask |= 1u32 << i;
                                input_modulus[i] = 1;
                            }
                            (Some(i_n), Some(o)) if i_n != o && i_n > 0 => {
                                input_modulus[i] = i_n as u32;
                            }
                            _ => { /* no broadcast: leave modulus 0 */ }
                        }
                    }
                    let region_new = rw.add_fused(
                        Op::ElementwiseRegion {
                            chain,
                            num_inputs: external_inputs.len() as u32,
                            scalar_input_mask,
                            input_modulus,
                            prologue: RegionPrologue::None,
                            prologue_input: 0,
                        },
                        &external_inputs,
                        graph.node(tail).shape.clone(),
                    );
                    emitted_region.insert(root, region_new);
                    rw.replace(node.id, region_new);
                    continue;
                } else {
                    // Region member but not tail; skip (will be replaced
                    // when the tail is processed).
                    rw.replace(node.id, NodeId(u32::MAX)); // sentinel
                    continue;
                }
            }
            rw.copy_node(node);
        }

        // Final cleanup pass: any sentinel id_map entries get rewired to
        // their region's emitted node now that emission is done.
        // (Actually the order above means tails are processed in topo
        // order and members appear before tails in topo order, so by the
        // time a member's consumer is rewritten its id_map points to the
        // sentinel. Fix-up: walk again, rewrite sentinels.)
        // Simpler approach: process region members in second pass.
        // The current order processes tail last per region, so non-tail
        // members get sentinels. Their consumers are either other region
        // members (which we don't directly use the input from) or the
        // tail itself. Since the tail builds its own chain via members
        // directly from the original graph, the rewriter's id_map for
        // non-tail members is only consulted for the tail's input list —
        // which we resolve via `external_inputs` (already correctly
        // mapped via add_fused → map_inputs). So sentinels are safe.

        rw.finish_reporting(&graph.outputs)
    }
}

/// Whether a region kernel can read `src` at output element `gid` as
/// `src[gid]` (same element count) or `src[gid % len(src)]` (scalar, or a
/// trailing slice of `out` once `src`'s leading 1s are dropped). Any other
/// broadcast — a 1 inside `src`'s non-leading dims — is not a modulus.
fn region_indexable(src: &Shape, out: &Shape) -> bool {
    let (Some(i), Some(o)) = (src.num_elements(), out.num_elements()) else {
        return false;
    };
    if i == o || i == 1 {
        return true;
    }
    if i == 0 || o % i != 0 {
        return false;
    }
    let s = src.dims();
    let lead = s.iter().take_while(|d| matches!(d, Dim::Static(1))).count();
    let s = &s[lead..];
    let t = out.dims();
    if s.len() > t.len() {
        return false;
    }
    s.iter()
        .zip(&t[t.len() - s.len()..])
        .all(|(a, b)| match (a, b) {
            (Dim::Static(a), Dim::Static(b)) => a == b,
            (Dim::Dynamic(a), Dim::Dynamic(b)) => a == b,
            _ => false,
        })
}

// ── PLAN L2 fallback: UnfuseElementwiseRegions ───────────────────────
//
// Decompose `Op::ElementwiseRegion` back into its constituent atomic
// ops (Activation / Cast / Binary / Compare). The output of the
// region is replaced with the result of the chain's last step;
// internal step results become individual nodes wired into the rest
// of the graph. Used by backends that don't have a native region
// kernel — they get the *correctness* of L2's IR-level fusion (no op
// missing) without needing to implement region codegen. Run BEFORE
// the backend's own lowering. No-op when the graph contains no
// ElementwiseRegion nodes.
