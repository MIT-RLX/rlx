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
//! separate params leave the graph: [`set_param`](super::RocmExecutable::set_param)
//! of a part writes its slice of the pack.
//!
//! Concats nest: a MoE router fused with its shared expert's gate/up reads
//! `Concat(router, Concat(gate, up))`. The inner concat becomes a pack first;
//! when the outer one packs it in turn, the inner pack's parts are re-pointed
//! at the outer pack.
//!
//! Opt-out: `RLX_ROCM_NO_WEIGHT_PACKS=1` keeps every concat un-packed.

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
    !rlx_ir::env::flag("RLX_ROCM_NO_WEIGHT_PACKS")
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

/// Upload a pack part slice `src` into device buffer address `pack_base`
/// (`part.rows * part.stride` f32s on device). Uses `hipMemcpy2D` when available
/// for a single DMA transfer across strided rows, else a per-row `hipMemcpyHtoD`.
pub(crate) fn upload_pack_part(
    rt: &crate::hip::HipRuntime,
    part: &PackPart,
    src: &[f32],
    pack_base: crate::hip::HipDeviceptr,
) {
    let n = src.len().min(part.len());
    if n == 0 || part.inner == 0 {
        return;
    }
    // Contiguous fast path (axis == 0 or full-row upload matching stride).
    if part.inner == part.stride {
        let dst = pack_base + (part.offset * 4) as u64;
        unsafe {
            let _ = (rt.hip_memcpy_htod)(dst, src.as_ptr() as *const _, n * 4);
        }
        return;
    }
    let full_rows = n / part.inner;
    let rem = n % part.inner;
    const HIP_MEMCPY_HOST_TO_DEVICE: std::ffi::c_int = 1;
    if full_rows > 0 {
        if let Some(copy2d) = rt.hip_memcpy_2d {
            let dst = (pack_base + (part.offset * 4) as u64) as *mut std::ffi::c_void;
            unsafe {
                let res = copy2d(
                    dst,
                    part.stride * 4,
                    src.as_ptr() as *const _,
                    part.inner * 4,
                    part.inner * 4,
                    full_rows,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                );
                if res.0 == 0 {
                    if rem > 0 {
                        let tail_dst =
                            pack_base + ((full_rows * part.stride + part.offset) * 4) as u64;
                        let tail_src = &src[full_rows * part.inner..full_rows * part.inner + rem];
                        let _ =
                            (rt.hip_memcpy_htod)(tail_dst, tail_src.as_ptr() as *const _, rem * 4);
                    }
                    return;
                }
            }
        }
    }
    for r in 0..n.div_ceil(part.inner) {
        let from = &src[r * part.inner..((r + 1) * part.inner).min(n)];
        let dst = pack_base + ((r * part.stride + part.offset) * 4) as u64;
        unsafe {
            let _ = (rt.hip_memcpy_htod)(dst, from.as_ptr() as *const _, from.len() * 4);
        }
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
        let mm = g.node(y);
        assert!(matches!(&g.node(mm.inputs[1]).op, Op::Param { name } if name == pack));
    }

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
}
