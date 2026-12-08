// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Weight packs: a fused weight stored once, as a param of its own.
//!
//! The QKV and gate/up fusions read one combined weight, `Concat` of the
//! separate weight params. Run as is, that concat is a second resident copy of
//! those weights in the activation arena, private to the executable and
//! rebuilt every run. When every weight in such a concat is read by it alone,
//! the concat is replaced here by a param of its own, the pack, and the
//! separate params leave the graph: [`set_param`](super::MetalExecutable::set_param)
//! of a part writes its slice of the pack. The pack is an ordinary weight —
//! weight buffer, sharing scope — so the fusion costs no memory.
//!
//! Weights read anywhere else as well (a backward graph's `dX = dY·Wᵀ`) keep
//! the concat. `RLX_METAL_NO_WEIGHT_PACKS=1` keeps every concat.
//!
//! Concats nest: a MoE router fused with its shared expert's gate/up reads
//! `Concat(router, Concat(gate, up))`. The inner concat becomes a pack first;
//! when the outer one packs it in turn, the inner pack's parts are re-pointed
//! at the outer pack — otherwise their writes land in a pack nothing reads and
//! the outer pack's slice of it stays zero.

use rlx_ir::{DType, Graph, NodeId, Op};
use std::collections::HashMap;

/// Where a part's values go in its pack, element-wise: row `r` of the part,
/// `inner` long, lands at `r * stride + offset` in the pack.
#[derive(Debug, Clone)]
pub(crate) struct PackPart {
    /// The pack's param name.
    pub pack: String,
    pub rows: usize,
    pub inner: usize,
    pub stride: usize,
    pub offset: usize,
}

impl PackPart {
    /// Elements in the part.
    pub fn len(&self) -> usize {
        self.rows * self.inner
    }
}

pub(crate) fn enabled() -> bool {
    !rlx_ir::env::flag("RLX_METAL_NO_WEIGHT_PACKS")
}

/// Turn each eligible weight concat of `graph` into a pack param, in place,
/// and return the parts by param name. The parts are left without readers,
/// for dead-code elimination.
pub(crate) fn pack_weight_concats(graph: &mut Graph) -> HashMap<String, PackPart> {
    let mut readers: HashMap<NodeId, usize> = HashMap::new();
    for node in graph.nodes() {
        for &i in &node.inputs {
            *readers.entry(i).or_default() += 1;
        }
    }
    for &o in &graph.outputs {
        *readers.entry(o).or_default() += 1;
    }
    let mut parts: HashMap<String, PackPart> = HashMap::new();
    // Packs made so far, by name: their concat axis and leaf names.
    let mut packs: HashMap<String, (usize, Vec<String>)> = HashMap::new();
    let ids: Vec<NodeId> = graph.nodes().iter().map(|n| n.id).collect();
    for id in ids {
        let node = graph.node(id);
        let Op::Concat { axis } = node.op else {
            continue;
        };
        if node.shape.dtype() != DType::F32 || graph.outputs.contains(&id) {
            continue;
        }
        let mut names = Vec::with_capacity(node.inputs.len());
        let mut inners = Vec::with_capacity(node.inputs.len());
        let mut rows = None;
        let ok = node.inputs.iter().all(|&i| {
            let p = graph.node(i);
            let Op::Param { name } = &p.op else {
                return false;
            };
            if !p.shape.is_static() {
                return false;
            }
            let dims: Vec<usize> = p.shape.dims().iter().map(|d| d.unwrap_static()).collect();
            if p.shape.dtype() != DType::F32
                || readers.get(&i) != Some(&1)
                || axis >= dims.len()
                || names.contains(name)
            {
                return false;
            }
            // An inner pack folds in only along the same axis; its parts'
            // rows are then the outer pack's rows.
            if packs.get(name).is_some_and(|(a, _)| *a != axis) {
                return false;
            }
            let r: usize = dims[..axis].iter().product();
            if *rows.get_or_insert(r) != r {
                return false;
            }
            names.push(name.clone());
            inners.push(dims[axis..].iter().product::<usize>());
            true
        });
        if !ok || names.len() < 2 {
            continue;
        }
        let rows = rows.unwrap_or(1);
        let stride: usize = inners.iter().sum();
        // The leaf weights' names make the pack's: the same weights packed the
        // same way in another executable are the same pack, for sharing.
        let leaves: Vec<String> = names
            .iter()
            .flat_map(|n| match packs.get(n) {
                Some((_, inner)) => inner.clone(),
                None => vec![n.clone()],
            })
            .collect();
        let pack_name = format!("pack@{axis}:{}", leaves.join("|"));
        let mut offset = 0;
        for (name, inner) in names.into_iter().zip(inners) {
            if let Some((_, inner_leaves)) = packs.remove(&name) {
                // Re-point the inner pack's parts: same rows, the outer stride,
                // shifted by where the inner pack sits in the outer one.
                for leaf in &inner_leaves {
                    let part = parts.get_mut(leaf).expect("inner pack part");
                    part.pack = pack_name.clone();
                    part.stride = stride;
                    part.offset += offset;
                }
            } else {
                parts.insert(
                    name,
                    PackPart {
                        pack: pack_name.clone(),
                        rows,
                        inner,
                        stride,
                        offset,
                    },
                );
            }
            offset += inner;
        }
        packs.insert(pack_name.clone(), (axis, leaves));
        let n = graph.node_mut(id);
        n.op = Op::Param { name: pack_name };
        n.inputs.clear();
    }
    parts
}

/// Copy the part's values `src` (f32) into the pack at `dst` (f32), at most
/// `part.len()` of them.
///
/// # Safety
/// `dst` must be valid for writes of `part.rows * part.stride` f32s.
pub(crate) unsafe fn scatter(part: &PackPart, src: &[f32], dst: *mut f32) {
    let n = src.len().min(part.len());
    for r in 0..n.div_ceil(part.inner.max(1)) {
        let from = &src[r * part.inner..((r + 1) * part.inner).min(n)];
        unsafe {
            std::ptr::copy_nonoverlapping(
                from.as_ptr(),
                dst.add(r * part.stride + part.offset),
                from.len(),
            )
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::{GraphExt, Shape};

    fn qkv(extra_reader: bool) -> Graph {
        let f = DType::F32;
        let mut g = Graph::new("packs");
        let x = g.input("x", Shape::new(&[4, 8], f));
        let wq = g.param("q", Shape::new(&[8, 6], f));
        let wk = g.param("k", Shape::new(&[8, 2], f));
        let w = g.add_node(Op::Concat { axis: 1 }, vec![wq, wk], Shape::new(&[8, 8], f));
        let y = g.matmul(x, w, Shape::new(&[4, 8], f));
        let mut outs = vec![y];
        if extra_reader {
            outs.push(g.transpose_(wq, vec![1, 0]));
        }
        g.set_outputs(outs);
        g
    }

    #[test]
    fn a_concat_of_lone_weights_becomes_a_pack() {
        let mut g = qkv(false);
        let parts = pack_weight_concats(&mut g);
        let (q, k) = (&parts["q"], &parts["k"]);
        assert_eq!((q.rows, q.inner, q.stride, q.offset), (8, 6, 8, 0));
        assert_eq!((k.rows, k.inner, k.stride, k.offset), (8, 2, 8, 6));
        assert_eq!(q.pack, "pack@1:q|k");
        assert!(g.param_id("pack@1:q|k").is_some());
    }

    #[test]
    fn a_weight_read_elsewhere_keeps_its_concat() {
        let mut g = qkv(true);
        assert!(pack_weight_concats(&mut g).is_empty());
        assert!(g.nodes().iter().any(|n| matches!(n.op, Op::Concat { .. })));
    }

    /// `Concat(router, Concat(gate, up))` — a MoE router fused with its
    /// shared expert. Every leaf must land in the one pack the matmul reads.
    #[test]
    fn a_nested_concat_packs_every_leaf_into_the_outer_pack() {
        let f = DType::F32;
        let mut g = Graph::new("nested");
        let x = g.input("x", Shape::new(&[4, 8], f));
        let router = g.param("router", Shape::new(&[8, 2], f));
        let gate = g.param("gate", Shape::new(&[8, 3], f));
        let up = g.param("up", Shape::new(&[8, 3], f));
        let shared = g.add_node(
            Op::Concat { axis: 1 },
            vec![gate, up],
            Shape::new(&[8, 6], f),
        );
        let w = g.add_node(
            Op::Concat { axis: 1 },
            vec![router, shared],
            Shape::new(&[8, 8], f),
        );
        let y = g.matmul(x, w, Shape::new(&[4, 8], f));
        g.set_outputs(vec![y]);

        let parts = pack_weight_concats(&mut g);
        let pack = "pack@1:router|gate|up";
        assert_eq!(parts.len(), 3, "{parts:?}");
        for (name, offset, inner) in [("router", 0, 2), ("gate", 2, 3), ("up", 5, 3)] {
            let p = &parts[name];
            assert_eq!(p.pack, pack, "{name}");
            assert_eq!(
                (p.rows, p.inner, p.stride, p.offset),
                (8, inner, 8, offset),
                "{name}"
            );
        }
        assert!(g.param_id(pack).is_some());
        // The matmul reads the outer pack.
        let mm = g.node(y);
        assert!(matches!(&g.node(mm.inputs[1]).op, Op::Param { name } if name == pack));

        let mut packed = vec![0f32; 64];
        for (name, base) in [("router", 100.0), ("gate", 200.0), ("up", 300.0)] {
            let p = &parts[name];
            let src: Vec<f32> = (0..p.len()).map(|i| base + i as f32).collect();
            unsafe { scatter(p, &src, packed.as_mut_ptr()) };
        }
        assert!(
            packed.iter().all(|&v| v != 0.0),
            "a slice of the pack was never written"
        );
        assert_eq!(
            &packed[8..16],
            &[102.0, 103.0, 203.0, 204.0, 205.0, 303.0, 304.0, 305.0]
        );
    }

    /// Different axes do not compose: the outer concat stays, reading the
    /// inner pack as an ordinary weight.
    #[test]
    fn an_inner_pack_on_another_axis_keeps_the_outer_concat() {
        let f = DType::F32;
        let mut g = Graph::new("axes");
        let x = g.input("x", Shape::new(&[4, 8], f));
        let a = g.param("a", Shape::new(&[4, 4], f));
        let b = g.param("b", Shape::new(&[4, 4], f));
        let c = g.param("c", Shape::new(&[8, 4], f));
        let ab = g.add_node(Op::Concat { axis: 0 }, vec![a, b], Shape::new(&[8, 4], f));
        let w = g.add_node(Op::Concat { axis: 1 }, vec![ab, c], Shape::new(&[8, 8], f));
        let y = g.matmul(x, w, Shape::new(&[4, 8], f));
        g.set_outputs(vec![y]);

        let parts = pack_weight_concats(&mut g);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts["a"].pack, "pack@0:a|b");
        assert!(
            g.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Concat { axis: 1 }))
        );
    }

    #[test]
    fn scatter_interleaves_rows() {
        let mut g = qkv(false);
        let parts = pack_weight_concats(&mut g);
        let mut pack = vec![0f32; 64];
        let q: Vec<f32> = (0..48).map(|i| i as f32).collect();
        let k: Vec<f32> = (0..16).map(|i| 100.0 + i as f32).collect();
        unsafe {
            scatter(&parts["q"], &q, pack.as_mut_ptr());
            scatter(&parts["k"], &k, pack.as_mut_ptr());
        }
        for r in 0..8 {
            assert_eq!(&pack[r * 8..r * 8 + 6], &q[r * 6..r * 6 + 6]);
            assert_eq!(&pack[r * 8 + 6..r * 8 + 8], &k[r * 2..r * 2 + 2]);
        }
    }
}
