// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Leading-axis Gathers a GPU backend fuses with what reads them — the
//! binary that combines two (or three) of them, the batched MatMul that sums
//! a bucket of such products — into one kernel per result, plus the axis-0
//! Concats such Gathers read in place. Graph analysis only: shared by the
//! backends that run the fused kernel (rlx-cuda, rlx-vulkan) and by the
//! memory planner, which has to keep a fused step's inputs live until it runs
//! ([`MemoryPlanOptions::fold_gathers`](crate::memory::MemoryPlanOptions)).

use std::collections::{HashMap, HashSet};

use rlx_ir::{DType, Graph, NodeId, Op};

/// Which folds a backend runs. A fold left out stays separate ops.
#[derive(Clone, Copy, Debug)]
pub struct GatherFoldOptions {
    /// `GatherMode::Triple` (a three-factor product).
    pub triple: bool,
    /// `GatherMode::Pair` (a half-sum of two row windows).
    pub pair: bool,
    /// Axis-0 Concat tables read in place (`GatherFolds::concat_tables`).
    pub concat_tables: bool,
    /// A term bucket's batched MatMul summed in (`GatherFold::contract`).
    pub contract: bool,
    /// A step writing straight into the Transpose after it
    /// (`GatherFolds::write_through`).
    pub write_through: bool,
    /// Tables read through a 2-D `[1, 0]` Transpose (`GatherFolds::read_through`).
    pub read_through: bool,
}

impl GatherFoldOptions {
    /// Every fold.
    pub const ALL: Self = Self {
        triple: true,
        pair: true,
        concat_tables: true,
        contract: true,
        write_through: true,
        read_through: true,
    };
}

/// `Neg` nodes folded into the `Concat`s reading them (`Step::Concat`'s
/// `neg_mask`): a real Neg not a graph output, every consumer a real
/// Concat. Its input must then stay live until those Concats run.
pub fn negs_folded_into_concat(graph: &Graph) -> HashSet<NodeId> {
    let real_concat =
        |n: &rlx_ir::Node| matches!(n.op, Op::Concat { .. }) && !n.shape.dtype().is_complex();
    // Candidate → (has a reader, every reader so far a real Concat).
    let mut ok: HashMap<NodeId, (bool, bool)> = graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(n.op, Op::Activation(rlx_ir::op::Activation::Neg))
                && !n.shape.dtype().is_complex()
                && !graph.outputs.contains(&n.id)
        })
        .map(|n| (n.id, (false, true)))
        .collect();
    for n in graph.nodes() {
        for i in &n.inputs {
            if let Some((read, all)) = ok.get_mut(i) {
                *read = true;
                *all &= real_concat(n);
            }
        }
    }
    ok.retain(|_, &mut (read, all)| read && all);
    ok.into_keys().collect()
}

/// One `Step::GatherBinary`: row by row from up to three leading-axis
/// Gathers `A[ia]`, `B[ib]`, `C[ic]` (tables possibly Concats read in place).
#[derive(Clone, Debug)]
pub struct GatherFold {
    /// 1–3 Gathers (A, then B, then C).
    pub gathers: Vec<NodeId>,
    pub mode: GatherMode,
    /// `(coefficients, k)`: output row `i` is `Σ_s coef[i·k + s] · v(i·k + s)`
    /// — the batched `[n, 1, k] · [n, k, B]` MatMul that sums a term bucket,
    /// folded in (not with [`GatherMode::Pair`]).
    pub contract: Option<(NodeId, u32)>,
}

/// What a [`GatherFold`] computes (ops are IR binary opcodes 0–3).
#[derive(Clone, Copy, Debug)]
pub enum GatherMode {
    /// `A[ia]`: a Gather whose Concat table is read in place.
    Single,
    /// `op(A[ia], B[ib])`.
    Binary { op: u32 },
    /// `op2(v[s1 + i], v[s2 + i])` of `v = op(A, B)`: a half-sum.
    Pair { op: u32, op2: u32, s1: u32, s2: u32 },
    /// `op3(op(A, B), C[ic])` (operands swapped when `c_first`).
    Triple { op: u32, op3: u32, c_first: bool },
}

/// What [`gather_folds`] fuses: steps keyed by the node whose value they
/// write, the nodes they make unnecessary, and the Gather tables that are
/// axis-0 Concats read segment by segment instead of materialised.
#[derive(Default)]
pub struct GatherFolds {
    pub by_out: HashMap<NodeId, GatherFold>,
    /// A step's output written straight into the Transpose after it (through
    /// Reshapes): step output → that Transpose (also in `elided`).
    pub write_through: HashMap<NodeId, NodeId>,
    pub elided: HashSet<NodeId>,
    pub concat_tables: HashSet<NodeId>,
    /// Tables (or Concat-table segments) that are a 2-D `[1, 0]` Transpose
    /// only fused Gathers read: read through, by column, from its input
    /// (Transpose → input; the Transpose in `elided`).
    pub read_through: HashMap<NodeId, NodeId>,
}

/// Leading-axis Gathers fused with what reads them, into one
/// `Step::GatherBinary` each:
///
/// - a real Add/Sub/Mul/Div of two Gathers of its own shape, each read by
///   nothing else;
/// - joined by a second such binary of two leading-row windows (Narrows, or
///   the whole) of the first, read by nothing else (a half-sum), or of the
///   first and a third lone Gather (a three-factor product);
/// - and every Gather reading an axis-0 Concat of ≤ 8 real inputs that only
///   Gathers read: the table is read in place, segment by segment (with
///   [`negs_folded_into_concat`] signs), the Concat never materialised.
///
/// No fused intermediate may be a graph output. The planner keeps every
/// table and index live until the step runs ([`gather_fold_reads`]).
/// `opts` turns off what a backend cannot run; `taken_transposes` are
/// Transposes something else already folds (an FFT reads or writes through
/// them), which a step must not also write into or read through.
pub fn gather_folds(
    graph: &Graph,
    opts: GatherFoldOptions,
    taken_transposes: &HashSet<NodeId>,
) -> GatherFolds {
    use rlx_ir::op::BinaryOp;
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            readers.entry(i).or_default().push(n.id);
        }
    }
    let n_readers = |id: NodeId| readers.get(&id).map_or(0, Vec::len);
    let out = |id: NodeId| graph.outputs.contains(&id);
    let arith =
        |n: &rlx_ir::Node| -> Option<u32> {
            let real = !n.shape.dtype().is_complex() && n.shape.dtype() != DType::F64;
            match n.op {
                Op::Binary(
                    op @ (BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div),
                ) if real && n.inputs.len() == 2 && n.inputs[0] != n.inputs[1] => Some(op.opcode()),
                _ => None,
            }
        };
    let is_gather = |id: NodeId| {
        let g = graph.node(id);
        matches!(g.op, Op::Gather { axis: 0 })
            && !g.shape.dtype().is_complex()
            && g.shape.dtype() != DType::F64
    };
    let lone_gather = |id: NodeId, shape: &rlx_ir::Shape| {
        is_gather(id) && graph.node(id).shape == *shape && n_readers(id) == 1 && !out(id)
    };
    // Binaries of two lone Gathers.
    let mut base: HashMap<NodeId, u32> = HashMap::new();
    for n in graph.nodes() {
        if let Some(op) = arith(n)
            && lone_gather(n.inputs[0], &n.shape)
            && lone_gather(n.inputs[1], &n.shape)
        {
            base.insert(n.id, op);
        }
    }
    let mut f = GatherFolds::default();
    let mut inner_used: HashSet<NodeId> = HashSet::new();
    for n in graph.nodes() {
        let Some(op2) = arith(n) else { continue };
        let same_shape = |id: NodeId| graph.node(id).shape == n.shape;
        if !same_shape(n.inputs[0]) || !same_shape(n.inputs[1]) {
            continue;
        }
        let gathers_of = |p: NodeId| graph.node(p).inputs.clone();
        // A base binary read only by `n` and a third lone Gather.
        let lone_inner = |p: NodeId| {
            base.contains_key(&p) && !inner_used.contains(&p) && n_readers(p) == 1 && !out(p)
        };
        let (a, b) = (n.inputs[0], n.inputs[1]);
        let triple = if lone_inner(a) && lone_gather(b, &n.shape) {
            Some((a, b, false))
        } else if lone_inner(b) && lone_gather(a, &n.shape) {
            Some((b, a, true))
        } else {
            None
        };
        if let Some((p, c, c_first)) = triple.filter(|_| opts.triple) {
            inner_used.insert(p);
            f.elided.insert(p);
            let mut gathers = gathers_of(p);
            gathers.push(c);
            let mode = GatherMode::Triple {
                op: base[&p],
                op3: op2,
                c_first,
            };
            f.by_out.insert(
                n.id,
                GatherFold {
                    gathers,
                    mode,
                    contract: None,
                },
            );
            continue;
        }
        // (inner binary, start row) of an operand: the binary itself or a
        // leading-axis Narrow of it read only by `n`.
        let window = |id: NodeId| -> Option<(NodeId, u32, Option<NodeId>)> {
            if base.contains_key(&id) {
                return Some((id, 0, None));
            }
            let w = graph.node(id);
            match w.op {
                Op::Narrow { axis: 0, start, .. }
                    if base.contains_key(&w.inputs[0]) && n_readers(id) == 1 && !out(id) =>
                {
                    Some((w.inputs[0], start as u32, Some(id)))
                }
                _ => None,
            }
        };
        if !opts.pair {
            continue;
        }
        let (Some((p, s1, w1)), Some((q, s2, w2))) = (window(a), window(b)) else {
            continue;
        };
        let p_readers_ok = readers.get(&p).is_some_and(|r| {
            r.iter()
                .all(|&u| u == n.id || Some(u) == w1 || Some(u) == w2)
        });
        if p != q || out(p) || inner_used.contains(&p) || !p_readers_ok {
            continue;
        }
        inner_used.insert(p);
        f.elided.insert(p);
        f.elided.extend(w1.into_iter().chain(w2));
        let mode = GatherMode::Pair {
            op: base[&p],
            op2,
            s1,
            s2,
        };
        f.by_out.insert(
            n.id,
            GatherFold {
                gathers: gathers_of(p),
                mode,
                contract: None,
            },
        );
    }
    for (id, op) in base {
        if !inner_used.contains(&id) {
            let gathers = graph.node(id).inputs.clone();
            f.by_out.insert(
                id,
                GatherFold {
                    gathers,
                    mode: GatherMode::Binary { op },
                    contract: None,
                },
            );
        }
    }
    let mut fused: HashSet<NodeId> = f.by_out.values().flat_map(|g| g.gathers.clone()).collect();
    // Concat tables only Gathers read (as the table): read in place; their
    // other Gathers become single-Gather steps.
    for c in graph.nodes() {
        let reads_as_table = |u: &NodeId| {
            is_gather(*u) && graph.node(*u).inputs[0] == c.id && graph.node(*u).inputs[1] != c.id
        };
        if opts.concat_tables
            && matches!(c.op, Op::Concat { axis: 0 })
            && (1..=8).contains(&c.inputs.len())
            && !c.shape.dtype().is_complex()
            && c.shape.dtype() != DType::F64
            && !out(c.id)
            && readers
                .get(&c.id)
                .is_some_and(|r| r.iter().all(reads_as_table))
        {
            f.concat_tables.insert(c.id);
            f.elided.insert(c.id);
            for &u in &readers[&c.id] {
                if fused.insert(u) {
                    let fold = GatherFold {
                        gathers: vec![u],
                        mode: GatherMode::Single,
                        contract: None,
                    };
                    f.by_out.insert(u, fold);
                }
            }
        }
    }
    // A table (or Concat-table segment) that is a 2-D [1, 0] Transpose read
    // only by fused Gathers, those Concat tables, and Negs folded into them:
    // the steps read its input by column instead.
    if opts.read_through {
        let negs = negs_folded_into_concat(graph);
        for t in graph.nodes() {
            // Not one an FFT writes into or reads through: its input is then
            // never materialised.
            let transposed_2d = matches!(&t.op, Op::Transpose { perm } if perm[..] == [1, 0])
                && t.shape.dtype() == DType::F32
                && !out(t.id)
                && !taken_transposes.contains(&t.id);
            if !transposed_2d {
                continue;
            }
            let fused_table = |u: NodeId| {
                fused.contains(&u)
                    && graph.node(u).inputs[0] == t.id
                    && graph.node(u).inputs[1] != t.id
            };
            let ok = readers.get(&t.id).is_some_and(|r| {
                r.iter().all(|&u| {
                    fused_table(u)
                        || f.concat_tables.contains(&u)
                        || (negs.contains(&u)
                            && readers
                                .get(&u)
                                .is_some_and(|ru| ru.iter().all(|c| f.concat_tables.contains(c))))
                })
            });
            if ok {
                f.read_through.insert(t.id, t.inputs[0]);
                f.elided.insert(t.id);
            }
        }
    }
    // A step whose result, reshaped to [n, k, B], only a batched MatMul with
    // constant [n, 1, k] coefficients reads: the step sums the bucket itself.
    let keys: Vec<NodeId> = f.by_out.keys().copied().collect();
    for o in keys.into_iter().filter(|_| opts.contract) {
        if matches!(f.by_out[&o].mode, GatherMode::Pair { .. }) || out(o) || n_readers(o) != 1 {
            continue;
        }
        let r = readers[&o][0];
        let rn = graph.node(r);
        if !matches!(rn.op, Op::Reshape { .. })
            || rn.shape.rank() != 3
            || n_readers(r) != 1
            || out(r)
        {
            continue;
        }
        let mm = readers[&r][0];
        let mn = graph.node(mm);
        if !matches!(mn.op, Op::MatMul) || mn.inputs.len() != 2 || mn.inputs[1] != r {
            continue;
        }
        let c = graph.node(mn.inputs[0]);
        let (rd, cd) = (node_dims(graph, r), node_dims(graph, c.id));
        if matches!(c.op, Op::Constant { .. })
            && c.shape.dtype() == DType::F32
            && cd.len() == 3
            && cd[0] == rd[0]
            && cd[1] == 1
            && cd[2] == rd[1]
        {
            let mut fold = f.by_out.remove(&o).expect("key");
            fold.contract = Some((c.id, rd[1] as u32));
            f.by_out.insert(mm, fold);
            f.elided.insert(o);
            f.elided.insert(r);
        }
    }
    // A step whose result only a Transpose reads (through Reshapes) writes
    // into that Transpose's slot — unless an FFT already reads through it.
    for &o in f.by_out.keys().filter(|_| opts.write_through) {
        let Some(mut t) = (n_readers(o) == 1 && !out(o)).then(|| readers[&o][0]) else {
            continue;
        };
        while matches!(graph.node(t).op, Op::Reshape { .. }) && n_readers(t) == 1 && !out(t) {
            t = readers[&t][0];
        }
        let tn = graph.node(t);
        if matches!(tn.op, Op::Transpose { .. })
            && tn.shape.dtype() == DType::F32
            && !taken_transposes.contains(&t)
            && !f.elided.contains(&t)
        {
            f.write_through.insert(o, t);
        }
    }
    f.elided.extend(f.write_through.values().copied());
    // A single-Gather step writes its own node: not elided.
    let singles: HashSet<NodeId> = f
        .by_out
        .iter()
        .filter(|(_, g)| matches!(g.mode, GatherMode::Single))
        .map(|(&k, _)| k)
        .collect();
    f.elided
        .extend(fused.into_iter().filter(|g| !singles.contains(g)));
    f
}

/// A fused Gather's table as `(source, rows, negated)` segments: the Concat's
/// inputs when it is one of `folds.concat_tables` (a folded `Neg` read
/// through its input), else the table itself; a Transpose read through
/// (`folds.read_through`) as its input — see [`table_segments_transposed`]
/// for which.
pub fn table_segments(
    graph: &Graph,
    table: NodeId,
    folds: &GatherFolds,
    negs: &HashSet<NodeId>,
) -> Vec<(NodeId, usize, bool)> {
    table_segments_transposed(graph, table, folds, negs)
        .into_iter()
        .map(|(src, rows, neg, _)| (src, rows, neg))
        .collect()
}

/// [`table_segments`] with whether each source is read transposed: its
/// segment's row `r`, column `d` at `d · rows + r` of the source.
pub fn table_segments_transposed(
    graph: &Graph,
    table: NodeId,
    folds: &GatherFolds,
    negs: &HashSet<NodeId>,
) -> Vec<(NodeId, usize, bool, bool)> {
    let rows = |id: NodeId| graph.node(id).shape.dims()[0].unwrap_static();
    let seg = |id: NodeId, neg: bool| {
        let r = rows(id);
        let src = if neg { graph.node(id).inputs[0] } else { id };
        match folds.read_through.get(&src) {
            Some(&x) => (x, r, neg, true),
            None => (src, r, neg, false),
        }
    };
    if !folds.concat_tables.contains(&table) {
        return vec![seg(table, false)];
    }
    graph
        .node(table)
        .inputs
        .iter()
        .map(|&i| seg(i, negs.contains(&i)))
        .collect()
}

fn node_dims(graph: &Graph, id: NodeId) -> Vec<usize> {
    graph
        .node(id)
        .shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect()
}

/// `(tensor, fused result)`: every tensor a fused step reads when it runs —
/// each Gather's indices and its table (an in-place Concat's inputs, a folded
/// Neg's input) — keyed to the node whose value the step writes. A planner
/// keeps each tensor live as long as that node.
pub fn gather_fold_reads(graph: &Graph, folds: &GatherFolds) -> Vec<(NodeId, NodeId)> {
    let negs = negs_folded_into_concat(graph);
    let mut reads = Vec::new();
    for (&out, fold) in &folds.by_out {
        for &g in &fold.gathers {
            let (table, idx) = (graph.node(g).inputs[0], graph.node(g).inputs[1]);
            for (src, _, _) in table_segments(graph, table, folds, &negs) {
                reads.push((src, out));
            }
            reads.push((idx, out));
        }
    }
    reads
}

/// Words of a fused step's parameter block, the layout rlx-vulkan's
/// `gather_fused.comp` and rlx-wgpu's `gather_fused.wgsl` read:
/// `0 n_out, 1 dim, 2 mode, 3 op, 4 op2, 5 s1, 6 s2, 7 op3, 8 c_first, 9 k,
/// 10 coef offset, 11 out offset, 12–14 index offsets, 15 split`, then per
/// table `t` at `16 + 17·t`: rows, flags (bit j: segment j negated; bit
/// 8 + j: read transposed), ends\[7\], offsets\[8\]; word
/// 67 the offset of the output's u32 offset map ([`NO_MAP`]: none), set by
/// the backend that places it.
pub const FOLD_WORDS: usize = 68;

/// Output elements from which a contraction is no longer split over a
/// workgroup ([`FoldParams::split`]).
pub const SPLIT_MAX_OUT: u32 = 16384;

/// Word 67 of a parameter block with no output map.
pub const NO_MAP: u32 = u32::MAX;

/// One fused step, lowered for a kernel with the [`FOLD_WORDS`] layout.
pub struct FoldParams {
    pub words: [u32; FOLD_WORDS],
    /// Every tensor the step reads (tables or their segments, indices,
    /// coefficients).
    pub reads: Vec<NodeId>,
    /// Output elements and row width.
    pub n_out: u32,
    pub dim: u32,
    /// Lanes summing each row (1: one thread per output element; above:
    /// one 256-thread workgroup per output row).
    pub split: u32,
    /// The Transpose written through (`GatherFolds::write_through`): the
    /// out offset is its slot's, and the step needs its write map.
    pub through: Option<NodeId>,
}

/// Lower `fold`, whose value is node `out`'s, with `off` giving each tensor's
/// f32-element offset as the kernel addresses it.
pub fn fold_params(
    graph: &Graph,
    folds: &GatherFolds,
    fold: &GatherFold,
    out: NodeId,
    off: impl Fn(NodeId) -> u32,
) -> FoldParams {
    let negs = negs_folded_into_concat(graph);
    let through = folds.write_through.get(&out).copied();
    let mut w = [0u32; FOLD_WORDS];
    let mut reads = Vec::new();
    let mut dim = 0u32;
    for (t, &g) in fold.gathers.iter().enumerate() {
        let (table, idx) = (graph.node(g).inputs[0], graph.node(g).inputs[1]);
        let segs = table_segments_transposed(graph, table, folds, &negs);
        let rows: usize = segs.iter().map(|s| s.1).sum();
        let base = 16 + 17 * t;
        w[base] = rows as u32;
        w[base + 2..base + 9].fill(rows as u32);
        let mut end = 0u32;
        for (j, &(src, r, neg, transposed)) in segs.iter().enumerate() {
            end += r as u32;
            if j < 7 {
                w[base + 2 + j] = end;
            }
            w[base + 9 + j] = off(src);
            w[base + 1] |= u32::from(neg) << j | u32::from(transposed) << (8 + j);
            reads.push(src);
        }
        w[12 + t] = off(idx);
        reads.push(idx);
        let d: u32 = graph.node(table).shape.dims()[1..]
            .iter()
            .map(|d| d.unwrap_static() as u32)
            .product::<u32>()
            .max(1);
        assert!(t == 0 || d == dim, "fused gathers of unequal row widths");
        dim = d;
    }
    let n_out = graph.node(out).shape.num_elements().unwrap_or(0) as u32;
    let (mode, op, op2, s1, s2, op3, c_first) = match fold.mode {
        GatherMode::Single => (0, 0, 0, 0, 0, 0, false),
        GatherMode::Binary { op } => (1, op, 0, 0, 0, 0, false),
        GatherMode::Pair { op, op2, s1, s2 } => (2, op, op2, s1, s2, 0, false),
        GatherMode::Triple { op, op3, c_first } => (3, op, 0, 0, 0, op3, c_first),
    };
    let (k, coef) = fold.contract.map_or((0, 0), |(c, k)| {
        reads.push(c);
        (k, off(c))
    });
    // Long sums over a workgroup (rlx-cuda's launch): `split` lanes of `dim`
    // threads per output row — for few outputs only. A fixed 256-thread
    // workgroup idles the lanes past `split`, and with enough outputs one
    // thread each already fills the GPU: bispectrum SO3 0.22 → 0.18 ms on
    // Vulkan, 0.26 → 0.23 on wgpu (RTX 3080 Ti) splitting below this only.
    let split = if k >= 8 && dim <= 128 && n_out < SPLIT_MAX_OUT {
        let cap = (256 / dim).min(k / 2).max(2);
        1u32 << (31 - cap.leading_zeros())
    } else {
        1
    };
    w[..12].copy_from_slice(&[
        n_out,
        dim,
        mode,
        op,
        op2,
        s1,
        s2,
        op3,
        u32::from(c_first),
        k,
        coef,
        off(through.unwrap_or(out)),
    ]);
    w[15] = split;
    w[67] = NO_MAP;
    FoldParams {
        words: w,
        reads,
        n_out,
        dim,
        split,
        through,
    }
}

/// Nodes a backend running `gathers` and `ffts` need not compute: the ones
/// those folds replace (`gathers.elided`, `fft_replaced`) and the ones left
/// with no reader that still runs (a Neg only a Concat table read, the Expand
/// of a scale folded into an FFT). A fold's own reads keep a node live.
pub fn fold_skips(
    graph: &Graph,
    gathers: &GatherFolds,
    ffts: &HashMap<NodeId, crate::fft_fold::FftFold>,
    fft_replaced: &HashSet<NodeId>,
) -> HashSet<NodeId> {
    let mut skip: HashSet<NodeId> = gathers.elided.iter().chain(fft_replaced).copied().collect();
    let mut needed: HashSet<NodeId> = graph.outputs.iter().copied().collect();
    let mut fold_reads: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (t, out) in gather_fold_reads(graph, gathers) {
        fold_reads.entry(out).or_default().push(t);
    }
    for (&o, f) in &gathers.by_out {
        if let Some((c, _)) = f.contract {
            fold_reads.entry(o).or_default().push(c);
        }
    }
    for (&fft, f) in ffts {
        if let Some((src, _)) = f.input {
            fold_reads.entry(fft).or_default().push(src);
        }
    }
    // A Transpose a step writes into is that step's value.
    let written_by: HashMap<NodeId, NodeId> = ffts
        .iter()
        .filter_map(|(&fft, f)| f.output.map(|t| (t, fft)))
        .chain(gathers.write_through.iter().map(|(&o, &t)| (t, o)))
        .collect();
    for n in graph.nodes().iter().rev() {
        if !needed.contains(&n.id) {
            continue;
        }
        if let Some(&w) = written_by.get(&n.id) {
            needed.insert(w);
        }
        if skip.contains(&n.id) {
            continue;
        }
        if let Some(reads) = fold_reads.get(&n.id) {
            needed.extend(reads.iter().copied());
        }
        // A folded FFT reads its source, not its own (replaced) input.
        if !ffts.get(&n.id).is_some_and(|f| f.input.is_some()) {
            needed.extend(n.inputs.iter().copied());
        }
    }
    let mut readers: HashMap<NodeId, usize> = HashMap::new();
    for n in graph.nodes() {
        for &i in &n.inputs {
            *readers.entry(i).or_default() += 1;
        }
    }
    for n in graph.nodes() {
        let computes = !matches!(
            n.op,
            Op::Input { .. } | Op::Param { .. } | Op::Constant { .. }
        );
        if computes && readers.get(&n.id).is_some_and(|&r| r > 0) && !needed.contains(&n.id) {
            skip.insert(n.id);
        }
    }
    skip
}
