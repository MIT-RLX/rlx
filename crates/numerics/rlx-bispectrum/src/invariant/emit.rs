// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Graph emission shared by every bispectrum: bucketed segment products
//! (`Σ coef · Π srcs[j][idx]` per output row) and constant tensors.

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};

/// Static batch size and dtype of the graph being built.
#[derive(Clone, Copy)]
pub(crate) struct Ctx {
    pub batch: usize,
    pub dtype: DType,
}

/// Rows computed in groups, then put back in index order.
#[derive(Default)]
pub(crate) struct Assembly {
    parts: Vec<NodeId>,
    order: Vec<usize>,
    /// Items that are identically zero (emitted as one constant block).
    pub zero: Vec<usize>,
}

impl Assembly {
    /// Emit `Σ coef · Π_j srcs[j][idx_j]` for each `(index, terms)` item,
    /// bucketed by term count (see [`bucket_width`]) so each bucket pads
    /// little; items without terms are identically zero.
    pub fn emit<const N: usize>(
        &mut self,
        g: &mut Graph,
        srcs: [NodeId; N],
        items: impl IntoIterator<Item = (usize, Vec<([u32; N], f64)>)>,
        ctx: Ctx,
    ) {
        let mut buckets: std::collections::BTreeMap<usize, Vec<(usize, Vec<([u32; N], f64)>)>> =
            Default::default();
        for (i, ts) in items {
            if ts.is_empty() {
                self.zero.push(i);
            } else {
                buckets
                    .entry(bucket_width(ts.len()))
                    .or_default()
                    .push((i, ts));
            }
        }
        // A bucket costs ~N+3 graph ops whatever its size, so fold narrow
        // buckets into the next wider one unless that pads many slots
        // (small tables: few ops; large ones: little padding).
        const MIN_SAVED_SLOTS: usize = 8192;
        let mut merged: Vec<(usize, Vec<(usize, Vec<([u32; N], f64)>)>)> = Vec::new();
        for (width, members) in buckets.into_iter().rev() {
            match merged.last_mut() {
                Some((wider, acc)) if (*wider - width) * members.len() < MIN_SAVED_SLOTS => {
                    acc.extend(members);
                }
                _ => merged.push((width, members)),
            }
        }
        // One bucket: its rows in item order, zero items as all-zero rows,
        // so `finish` needs no concat or reordering gather.
        if let [(_, members)] = merged.as_mut_slice() {
            members.extend(self.zero.drain(..).map(|i| (i, vec![([0; N], 0.0)])));
            members.sort_by_key(|(i, _)| *i);
        }
        for (_, members) in merged {
            let rows: Vec<&Vec<([u32; N], f64)>> = members.iter().map(|(_, ts)| ts).collect();
            self.parts.push(segment_products(g, srcs, &rows, ctx));
            self.order.extend(members.iter().map(|(i, _)| *i));
        }
    }

    /// `[n, B]` with row `i` holding item `i`.
    pub fn finish(self, g: &mut Graph, n: usize, ctx: Ctx) -> NodeId {
        let (rows, row_of) = self.finish_rows(g, n, ctx);
        if row_of.iter().enumerate().all(|(i, &r)| i as u32 == r) {
            return rows;
        }
        let perm = index_const(g, &row_of.iter().map(|&r| r as i32).collect::<Vec<_>>());
        g.gather_(rows, perm, 0)
    }

    /// The `[n, B]` rows in computed order, and the row of each item — for a
    /// consumer that indexes them anyway (no reordering gather).
    pub fn finish_rows(mut self, g: &mut Graph, n: usize, ctx: Ctx) -> (NodeId, Vec<u32>) {
        if !self.zero.is_empty() {
            let z = self.zero.len();
            self.parts.push(float_const(
                g,
                &vec![0.0; z * ctx.batch],
                &[z, ctx.batch],
                ctx.dtype,
            ));
            self.order.extend(&self.zero);
        }
        debug_assert_eq!(self.order.len(), n);
        let rows = if self.parts.len() == 1 {
            self.parts[0]
        } else {
            g.concat_(self.parts, 0)
        };
        let mut row_of = vec![0u32; n];
        for (p, &o) in self.order.iter().enumerate() {
            row_of[o] = p as u32;
        }
        (rows, row_of)
    }
}

/// Padded width for a row of `n` terms: the next of 1, 2, 3, 4, 6, 8, 12, …
/// (steps of ≈√2), so aggregate padding stays near 1.15× while the bucket
/// (graph op) count grows only logarithmically.
fn bucket_width(n: usize) -> usize {
    let p = n.next_power_of_two();
    if p >= 4 && n <= p / 4 * 3 {
        p / 4 * 3
    } else {
        p
    }
}

/// `Σ_k coef_k · Π_j srcs[j][idx_kj]` per row (sources `[*, B]`), rows
/// padded to the widest (unused slots gather row 0 with weight 0). Result
/// `[rows, B]`.
fn segment_products<const N: usize>(
    g: &mut Graph,
    srcs: [NodeId; N],
    rows: &[&Vec<([u32; N], f64)>],
    ctx: Ctx,
) -> NodeId {
    let n = rows.len();
    let k = rows.iter().map(|r| r.len()).max().unwrap_or(0).max(1);
    let t = n * k;
    let mut idx = vec![vec![0i32; t]; N];
    let mut coef = vec![0.0f64; t];
    for (r, ts) in rows.iter().enumerate() {
        for (s, (ix, c)) in ts.iter().enumerate() {
            for (j, &v) in ix.iter().enumerate() {
                idx[j][r * k + s] = v as i32;
            }
            coef[r * k + s] = *c;
        }
    }
    let mut prod = None;
    for (src, ix) in srcs.iter().zip(&idx) {
        let ix = index_const(g, ix);
        let factor = g.gather_(*src, ix, 0); // [T, B]
        prod = Some(match prod {
            None => factor,
            Some(p) => g.mul(p, factor),
        });
    }
    let prod = prod.unwrap();
    if k == 1 {
        // A single all-ones coefficient (squares) needs no multiply.
        return if coef.iter().all(|&c| c == 1.0) {
            prod
        } else {
            let coef = float_const(g, &coef, &[t, 1], ctx.dtype);
            g.mul(prod, coef)
        };
    }
    // Σ_s coef[r, s] · prod[r, s, :] as one batched product
    // `[n, 1, k] · [n, k, B]` (no separate scale, transpose and reduce).
    let p = g.reshape_(prod, vec![n as i64, k as i64, ctx.batch as i64]);
    let coef = float_const(g, &coef, &[n, 1, k], ctx.dtype);
    let r = g.mm(coef, p); // [n, 1, B]
    g.reshape_(r, vec![n as i64, ctx.batch as i64])
}

pub(crate) fn float_const(g: &mut Graph, data: &[f64], dims: &[usize], dtype: DType) -> NodeId {
    let bytes: Vec<u8> = match dtype {
        DType::F64 => data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::F32 => data
            .iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect(),
        other => panic!("bispectrum graphs support F32/F64 inputs, got {other:?}"),
    };
    g.add_node(
        Op::Constant { data: bytes },
        vec![],
        Shape::new(dims, dtype),
    )
}

pub(crate) fn index_const(g: &mut Graph, idx: &[i32]) -> NodeId {
    let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.add_node(
        Op::Constant { data: bytes },
        vec![],
        Shape::new(&[idx.len()], DType::I32),
    )
}
