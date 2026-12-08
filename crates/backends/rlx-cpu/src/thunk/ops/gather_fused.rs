// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]

//! Leading-axis Gathers fused with what reads them (`rlx_opt::gather_fold`),
//! row by row: the binary (or three-factor product, or half-sum) of the
//! gathered rows, a term bucket's coefficient-weighted sum, axis-0 Concat
//! tables read segment by segment, a following Transpose written through.
//! The gathered rows are never materialised.

use rlx_ir::bytes::AlignedCast;
use std::sync::Arc;

use rlx_ir::{DType, Graph, NodeId};
use rlx_opt::gather_fold::{GatherFold, GatherFolds, GatherMode};

use crate::arena::Arena;

/// One gathered operand: its table's row segments and its index tensor.
#[derive(Clone, Debug)]
pub struct FusedTable {
    /// Rows of the whole table (indices clamp to it).
    pub rows: usize,
    /// `(byte offset, end row, negated)` per segment, in row order.
    pub segs: Vec<(usize, usize, bool)>,
    /// Byte offset of the indices, and whether they are i64 (else f32).
    pub idx: usize,
    pub idx_i64: bool,
}

/// A fused Gather step (`Thunk::GatherFused`).
#[derive(Clone, Debug)]
pub struct FusedGather {
    /// Output rows, row width (f32 elements).
    pub rows: usize,
    pub dim: usize,
    pub tabs: Vec<FusedTable>,
    pub mode: GatherMode,
    /// `(coefficients byte offset, k)`: row i is Σ_s coef[i·k + s] · v(i·k + s).
    pub contract: Option<(usize, usize)>,
    pub out: usize,
    /// Element `o` of the result lands at `out_map[o]` (a Transpose written
    /// through), else at `o`.
    pub out_map: Option<Arc<[u32]>>,
}

/// Whether the CPU runs `folds`: every table, index and result f32 (indices
/// i64 or f32, as `Thunk::Gather` reads them) and in the arena.
pub(crate) fn cpu_runs(graph: &Graph, arena: &Arena, folds: &GatherFolds) -> bool {
    let negs = rlx_opt::gather_fold::negs_folded_into_concat(graph);
    folds.by_out.iter().all(|(&out, fold)| {
        let f32_in_arena =
            |id: NodeId| graph.node(id).shape.dtype() == DType::F32 && arena.has_buffer(id);
        let target = folds.write_through.get(&out).copied().unwrap_or(out);
        f32_in_arena(out)
            && arena.has_buffer(target)
            && fold.contract.is_none_or(|(c, _)| f32_in_arena(c))
            && fold.gathers.iter().all(|&g| {
                let (table, idx) = (graph.node(g).inputs[0], graph.node(g).inputs[1]);
                let idx_dt = graph.node(idx).shape.dtype();
                matches!(idx_dt, DType::F32 | DType::I64)
                    && arena.has_buffer(idx)
                    && rlx_opt::gather_fold::table_segments(graph, table, folds, &negs)
                        .iter()
                        .all(|&(src, _, _)| f32_in_arena(src))
            })
    })
}

/// Lower `fold`, whose value is node `out`'s.
pub(crate) fn lower(
    graph: &Graph,
    arena: &Arena,
    folds: &GatherFolds,
    fold: &GatherFold,
    out: NodeId,
) -> FusedGather {
    let negs = rlx_opt::gather_fold::negs_folded_into_concat(graph);
    let mut dim = 0usize;
    let tabs = fold
        .gathers
        .iter()
        .map(|&g| {
            let (table, idx) = (graph.node(g).inputs[0], graph.node(g).inputs[1]);
            let mut end = 0usize;
            let segs: Vec<(usize, usize, bool)> =
                rlx_opt::gather_fold::table_segments(graph, table, folds, &negs)
                    .into_iter()
                    .map(|(src, rows, neg)| {
                        end += rows;
                        (arena.byte_offset(src), end, neg)
                    })
                    .collect();
            dim = graph.node(table).shape.dims()[1..]
                .iter()
                .map(|d| d.unwrap_static())
                .product::<usize>()
                .max(1);
            FusedTable {
                rows: end,
                segs,
                idx: arena.byte_offset(idx),
                idx_i64: graph.node(idx).shape.dtype() == DType::I64,
            }
        })
        .collect();
    let n_out = graph.node(out).shape.num_elements().unwrap_or(0);
    let through = folds.write_through.get(&out).copied();
    FusedGather {
        rows: n_out / dim.max(1),
        dim,
        tabs,
        mode: fold.mode,
        contract: fold
            .contract
            .map(|(c, k)| (arena.byte_offset(c), k as usize)),
        out: arena.byte_offset(through.unwrap_or(out)),
        out_map: through.map(|t| rlx_opt::fft_fold::write_through_map(graph, t).into()),
    }
}

/// `a ← op(a, b)` elementwise.
#[inline(always)]
fn bin(op: u32, a: &mut [f32], b: &[f32]) {
    match op {
        0 => a.iter_mut().zip(b).for_each(|(x, y)| *x += *y),
        1 => a.iter_mut().zip(b).for_each(|(x, y)| *x -= *y),
        2 => a.iter_mut().zip(b).for_each(|(x, y)| *x *= *y),
        _ => a.iter_mut().zip(b).for_each(|(x, y)| *x /= *y),
    }
}

/// `b ← op(a, b)` elementwise.
#[inline(always)]
fn bin_rev(op: u32, a: &[f32], b: &mut [f32]) {
    match op {
        0 => b.iter_mut().zip(a).for_each(|(y, x)| *y += *x),
        1 => b.iter_mut().zip(a).for_each(|(y, x)| *y = *x - *y),
        2 => b.iter_mut().zip(a).for_each(|(y, x)| *y *= *x),
        _ => b.iter_mut().zip(a).for_each(|(y, x)| *y = *x / *y),
    }
}

impl FusedTable {
    /// Row `i`'s index, clamped to the table (as the GPU kernels do).
    #[inline(always)]
    unsafe fn row_of(&self, base: *mut u8, i: usize) -> usize {
        let r = if self.idx_i64 {
            (*base.add(self.idx).aligned_cast::<i64>().add(i)).max(0) as usize
        } else {
            (*base.add(self.idx).aligned_cast::<f32>().add(i)).max(0.0) as usize
        };
        r.min(self.rows - 1)
    }

    /// Gather rows `r0..` of the operand into `dst` (whole rows of `d`).
    #[inline(always)]
    unsafe fn load_rows(&self, base: *mut u8, r0: usize, d: usize, dst: &mut [f32]) {
        // Fixed widths copy as register moves; a runtime-length copy of 8 or
        // 16 floats is a `memcpy` call per row.
        match d {
            4 => self.load_rows_n::<4>(base, r0, dst),
            8 => self.load_rows_n::<8>(base, r0, dst),
            16 => self.load_rows_n::<16>(base, r0, dst),
            32 => self.load_rows_n::<32>(base, r0, dst),
            _ => self.load_rows_dyn(base, r0, d, dst),
        }
    }

    /// The segment holding table row `r`: `(row pointer, negated)`.
    #[inline(always)]
    unsafe fn seg_row(&self, base: *mut u8, r: usize, d: usize) -> (*const f32, bool) {
        let mut lo = 0;
        for &(off, end, neg) in &self.segs {
            if r < end {
                return (base.add(off).aligned_cast::<f32>().add((r - lo) * d), neg);
            }
            lo = end;
        }
        unreachable!("row {r} past the table's {} rows", self.rows)
    }

    #[inline(always)]
    unsafe fn load_rows_n<const D: usize>(&self, base: *mut u8, r0: usize, dst: &mut [f32]) {
        let (rows, _) = dst.as_chunks_mut::<D>();
        if let [(off, _, neg)] = self.segs[..] {
            let tab = base.add(off) as *const [f32; D];
            for (j, out) in rows.iter_mut().enumerate() {
                let src = *tab.add(self.row_of(base, r0 + j));
                *out = if neg { src.map(|x| -x) } else { src };
            }
            return;
        }
        for (j, out) in rows.iter_mut().enumerate() {
            let (p, neg) = self.seg_row(base, self.row_of(base, r0 + j), D);
            let src = *(p as *const [f32; D]);
            *out = if neg { src.map(|x| -x) } else { src };
        }
    }

    unsafe fn load_rows_dyn(&self, base: *mut u8, r0: usize, d: usize, dst: &mut [f32]) {
        for (j, out) in dst.chunks_exact_mut(d).enumerate() {
            let (p, neg) = self.seg_row(base, self.row_of(base, r0 + j), d);
            let src = std::slice::from_raw_parts(p, d);
            if neg {
                out.iter_mut().zip(src).for_each(|(o, s)| *o = -*s);
            } else {
                out.copy_from_slice(src);
            }
        }
    }
}

impl FusedGather {
    /// The fused values of gathered rows `r0..` (modes Single, Binary,
    /// Triple; Pair's inner binary) into `v`, with `t` as scratch of the
    /// same length.
    unsafe fn base_rows(&self, base: *mut u8, r0: usize, v: &mut [f32], t: &mut [f32]) {
        let d = self.dim;
        self.tabs[0].load_rows(base, r0, d, v);
        match self.mode {
            GatherMode::Single => {}
            GatherMode::Binary { op } | GatherMode::Pair { op, .. } => {
                self.tabs[1].load_rows(base, r0, d, t);
                bin(op, v, t);
            }
            GatherMode::Triple { op, op3, c_first } => {
                self.tabs[1].load_rows(base, r0, d, t);
                bin(op, v, t);
                self.tabs[2].load_rows(base, r0, d, t);
                if c_first {
                    bin_rev(op3, t, v); // v = op3(c, ab)
                } else {
                    bin(op3, v, t);
                }
            }
        }
    }
}

/// Floats per block buffer: a block of rows is gathered, combined and
/// stored while it sits in L1.
const BLOCK: usize = 2048;

/// Gathered floats (rows · width · terms per row) from which a step is split
/// over the rayon pool.
const PAR_MIN: usize = 1 << 16;

pub(crate) unsafe fn exec_gather_fused(g: &FusedGather, base: *mut u8) {
    let terms = match (g.mode, g.contract) {
        (GatherMode::Pair { .. }, _) => 2,
        (_, Some((_, k))) => k,
        _ => 1,
    };
    let work = g.rows * g.dim * terms;
    // An engaged spin pool (small graphs): output rows split over its threads.
    let b = base as usize;
    if crate::pool::spin_split(g.rows, work, &|i0, i1| g.run(b as *mut u8, i0, i1)) {
        return;
    }
    let threads = rayon::current_num_threads();
    let chunks = if threads > 1 && work >= 2 * PAR_MIN {
        threads.min(work / PAR_MIN)
    } else {
        1
    };
    if chunks <= 1 {
        g.run(base, 0, g.rows);
        return;
    }
    use rayon::prelude::*;
    // Disjoint output rows per chunk.
    let b = base as usize;
    let per = g.rows.div_ceil(chunks);
    (0..chunks).into_par_iter().for_each(|c| {
        let i0 = c * per;
        let i1 = (i0 + per).min(g.rows);
        if i0 < i1 {
            g.run(b as *mut u8, i0, i1);
        }
    });
}

impl FusedGather {
    /// Output rows `start..end`.
    unsafe fn run(&self, base: *mut u8, start: usize, end: usize) {
        let g = self;
        let d = g.dim;
        let out = base.add(g.out).aligned_cast::<f32>();
        let mut v = vec![0f32; BLOCK.max(d)];
        let mut t = vec![0f32; BLOCK.max(d)];
        let mut w = vec![0f32; BLOCK.max(d)];
        let store = |i0: usize, rows: &[f32]| match &g.out_map {
            Some(map) => {
                for (j, &x) in rows.iter().enumerate() {
                    *out.add(map[i0 * d + j] as usize) = x;
                }
            }
            None => std::ptr::copy_nonoverlapping(rows.as_ptr(), out.add(i0 * d), rows.len()),
        };
        match (g.mode, g.contract) {
            (GatherMode::Pair { op2, s1, s2, .. }, _) => {
                let per = (BLOCK / d).max(1);
                let mut i0 = start;
                while i0 < end {
                    let n = per.min(end - i0) * d;
                    g.base_rows(base, s1 as usize + i0, &mut v[..n], &mut t[..n]);
                    g.base_rows(base, s2 as usize + i0, &mut w[..n], &mut t[..n]);
                    bin(op2, &mut v[..n], &w[..n]);
                    store(i0, &v[..n]);
                    i0 += n / d;
                }
            }
            (_, Some((coef, k))) => {
                // Blocks of whole output rows: their k terms each, then the sums.
                let per = (BLOCK / (d * k)).max(1);
                let c = base.add(coef).aligned_cast::<f32>();
                let mut acc = vec![0f32; per * d];
                let mut i0 = start;
                while i0 < end {
                    let rows = per.min(end - i0);
                    let n = rows * k * d;
                    if v.len() < n {
                        v.resize(n, 0.0);
                        t.resize(n, 0.0);
                    }
                    g.base_rows(base, i0 * k, &mut v[..n], &mut t[..n]);
                    let a = &mut acc[..rows * d];
                    a.fill(0.0);
                    for (ri, ar) in a.chunks_exact_mut(d).enumerate() {
                        for s in 0..k {
                            let r = ri * k + s;
                            let cr = *c.add(i0 * k + r);
                            ar.iter_mut()
                                .zip(&v[r * d..(r + 1) * d])
                                .for_each(|(x, y)| *x += cr * *y);
                        }
                    }
                    store(i0, a);
                    i0 += rows;
                }
            }
            _ => {
                let per = (BLOCK / d).max(1);
                let mut i0 = start;
                while i0 < end {
                    let n = per.min(end - i0) * d;
                    g.base_rows(base, i0, &mut v[..n], &mut t[..n]);
                    store(i0, &v[..n]);
                    i0 += n / d;
                }
            }
        }
    }
}
