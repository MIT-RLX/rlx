// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! FFTs that read their input through the Transpose before them and write
//! their output into the Transpose after them, through per-element offset
//! maps, so neither Transpose runs. Graph analysis only, shared by the GPU
//! backends that run such an FFT (rlx-cuda, rlx-vulkan) and by the memory
//! planner ([`MemoryPlanOptions::fold_ffts`](crate::memory::MemoryPlanOptions)).

use std::collections::{HashMap, HashSet};

use rlx_ir::{DType, Graph, NodeId, Op};

fn node_dims(graph: &Graph, id: NodeId) -> Vec<usize> {
    graph
        .node(id)
        .shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect()
}

/// A forward/inverse `Op::Fft` that reads its input through the Transpose
/// before it and/or writes its output straight into the Transpose after it
/// (`Step::FftMapped`, per-element offset maps), so neither runs. The
/// transposes of a multi-axis FFT (`transpose → Fft → transpose`) fold away.
#[derive(Clone, Copy, Debug, Default)]
pub struct FftFold {
    /// `(source buffer, the Transpose read through)`.
    pub input: Option<(NodeId, NodeId)>,
    /// The Transpose whose slot the FFT writes.
    pub output: Option<NodeId>,
    /// A multiply by a one-element constant ahead of the input Transpose,
    /// applied as part of the output scale (the FFT is linear).
    pub scale: Option<f32>,
}

/// Rows of up to this many elements get maps (u32 per element).
pub const FFT_MAP_MAX_ELEMS: usize = 1 << 22;

/// [`FftFold`]s by FFT node, and the Transposes they replace. Only for f32
/// FFTs whose transform length `single_kernel` accepts (the backend's
/// one-kernel path; always a power of two ≥ 2 here): chains of
/// `Transpose [→ Reshape…] → Fft` and `Fft [→ Reshape…] → Transpose` where
/// the intermediate nodes have no other reader and are not graph outputs.
/// A Transpose between two FFTs is read through by the second.
pub fn fft_folds(
    graph: &Graph,
    single_kernel: impl Fn(usize) -> bool,
) -> (HashMap<NodeId, FftFold>, HashSet<NodeId>) {
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            readers.entry(i).or_default().push(n.id);
        }
    }
    let only_reader = |id: NodeId| -> Option<NodeId> {
        match readers.get(&id).map(Vec::as_slice) {
            Some([r]) if !graph.outputs.contains(&id) => Some(*r),
            _ => None,
        }
    };
    let f32_transpose = |id: NodeId| {
        let t = graph.node(id);
        matches!(t.op, Op::Transpose { .. }) && t.shape.dtype() == DType::F32
    };
    let eligible = |n: &rlx_ir::Node| {
        let Op::Fft { .. } = n.op else { return false };
        let shape = &graph.node(n.inputs[0]).shape;
        if shape.dtype() != DType::F32 || shape.num_elements().is_none_or(|e| e > FFT_MAP_MAX_ELEMS)
        {
            return false;
        }
        let nc = rlx_ir::fft::fft_meta(shape).n_complex;
        nc.is_power_of_two() && nc >= 2 && single_kernel(nc)
    };
    let mut folds: HashMap<NodeId, FftFold> = HashMap::new();
    let mut replaced: HashSet<NodeId> = HashSet::new();
    for n in graph.nodes().iter().filter(|n| eligible(n)) {
        // Transpose [→ Reshape…] → this FFT.
        let mut t = n.inputs[0];
        let mut chain = vec![];
        let mut next = n.id;
        while matches!(graph.node(t).op, Op::Reshape { .. }) && only_reader(t) == Some(next) {
            chain.push(t);
            next = t;
            t = graph.node(t).inputs[0];
        }
        if f32_transpose(t) && only_reader(t) == Some(next) {
            let fold = folds.entry(n.id).or_default();
            fold.input = Some((graph.node(t).inputs[0], t));
            replaced.insert(t);
            replaced.extend(chain);
            // Source = scalar · y (through Reshapes): read y, scale the output.
            let (mut x, mut next) = (graph.node(t).inputs[0], t);
            let mut views = vec![];
            while matches!(graph.node(x).op, Op::Reshape { .. }) && only_reader(x) == Some(next) {
                views.push(x);
                next = x;
                x = graph.node(x).inputs[0];
            }
            let m = graph.node(x);
            if matches!(m.op, Op::Binary(rlx_ir::op::BinaryOp::Mul))
                && only_reader(x) == Some(next)
                && let Some((y, c)) = [(m.inputs[0], m.inputs[1]), (m.inputs[1], m.inputs[0])]
                    .into_iter()
                    .find_map(|(y, mut c)| {
                        // Through the Expand broadcast legalisation adds.
                        while matches!(graph.node(c).op, Op::Expand { .. } | Op::Reshape { .. }) {
                            c = graph.node(c).inputs[0];
                        }
                        let k = graph.node(c);
                        match &k.op {
                            // One value, possibly expanded to the full shape.
                            Op::Constant { data }
                                if k.shape.dtype() == DType::F32
                                    && graph.node(y).shape == m.shape
                                    && data.len() >= 4
                                    && data.len() % 4 == 0
                                    && data
                                        .as_chunks::<4>()
                                        .0
                                        .iter()
                                        .all(|w| w[..] == data[..4]) =>
                            {
                                Some((y, f32::from_le_bytes([data[0], data[1], data[2], data[3]])))
                            }
                            _ => None,
                        }
                    })
            {
                fold.input = Some((y, t));
                fold.scale = Some(c);
                replaced.insert(x);
                replaced.extend(views);
            }
        }
    }
    for n in graph.nodes().iter().filter(|n| eligible(n)) {
        // This FFT [→ Reshape…] → Transpose (not one another FFT reads through).
        let Some(mut t) = only_reader(n.id) else {
            continue;
        };
        while matches!(graph.node(t).op, Op::Reshape { .. }) {
            match only_reader(t) {
                Some(u) => t = u,
                None => break,
            }
        }
        if f32_transpose(t) && !replaced.contains(&t) {
            folds.entry(n.id).or_default().output = Some(t);
            replaced.insert(t);
        }
    }
    (folds, replaced)
}

fn row_major_strides(d: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; d.len()];
    for i in (0..d.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * d[i + 1];
    }
    s
}

fn unravel_into(mut f: usize, d: &[usize], c: &mut [usize]) {
    for i in (0..d.len()).rev() {
        c[i] = f % d[i];
        f /= d[i];
    }
}

fn transpose_perm(graph: &Graph, t: NodeId) -> Vec<usize> {
    match &graph.node(t).op {
        Op::Transpose { perm } => perm.clone(),
        other => unreachable!("folded through a Transpose, found {other:?}"),
    }
}

/// For each element of Transpose `t`'s output (flat), its offset in `t`'s
/// input: reading through `t`.
pub fn read_through_map(graph: &Graph, t: NodeId) -> Vec<u32> {
    let (od, p) = (node_dims(graph, t), transpose_perm(graph, t));
    let is = row_major_strides(&node_dims(graph, graph.node(t).inputs[0]));
    let mut c = vec![0usize; od.len()];
    (0..od.iter().product::<usize>())
        .map(|f| {
            unravel_into(f, &od, &mut c);
            (0..od.len()).map(|q| c[q] * is[p[q]]).sum::<usize>() as u32
        })
        .collect()
}

/// For each element of Transpose `t`'s input (flat), its offset in `t`'s
/// output: writing through `t`.
pub fn write_through_map(graph: &Graph, t: NodeId) -> Vec<u32> {
    let (id, p) = (
        node_dims(graph, graph.node(t).inputs[0]),
        transpose_perm(graph, t),
    );
    let os = row_major_strides(&node_dims(graph, t));
    let mut at_out = vec![0usize; p.len()];
    for (q, &d) in p.iter().enumerate() {
        at_out[d] = os[q];
    }
    let mut c = vec![0usize; id.len()];
    (0..id.iter().product::<usize>())
        .map(|f| {
            unravel_into(f, &id, &mut c);
            (0..id.len()).map(|d| c[d] * at_out[d]).sum::<usize>() as u32
        })
        .collect()
}

/// Element offset maps of an [`FftFold`] over the FFT's `[outer, 2n]` view:
/// where element `f` is read from (relative to the input source) and written
/// to (relative to the output Transpose's slot).
pub fn fft_fold_maps(graph: &Graph, fft: NodeId, fold: &FftFold) -> (Vec<u32>, Vec<u32>) {
    let total = graph.node(fft).shape.num_elements().unwrap_or(0) as u32;
    let input = match fold.input {
        Some((_, t)) => read_through_map(graph, t),
        None => (0..total).collect(),
    };
    let output = match fold.output {
        Some(t) => write_through_map(graph, t),
        None => (0..total).collect(),
    };
    (input, output)
}
