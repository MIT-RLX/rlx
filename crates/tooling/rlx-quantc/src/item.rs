// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The knapsack's rows: one [`Item`] per stored piece that gets its own code.

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::{DType, Dim, Graph, Op};
use serde::{Deserialize, Serialize};

use crate::code::Code;

/// Which axis a code's blocks run along.
///
/// GGUF stores a linear as `[out, in]` with blocks along `in`, and a table
/// as `[rows, dim]` with blocks along `dim` — so a row decodes on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Layout {
    /// Blocks along the param's last axis (a `Gather` table, or the lhs of
    /// `MatMul(W, x)`).
    Rows,
    /// Blocks along the param's first axis: the rhs `[in, out]` of
    /// `MatMul(x, W)`, quantized as its `[out, in]` transpose.
    Transposed,
}

/// Another param holding the same matrix (a tied output head, say): it takes
/// the item's values and costs no storage of its own.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tied {
    pub param: String,
    pub shape: [usize; 2],
    pub layout: Layout,
}

/// One stored piece: a whole 2-D param, or a set of its rows (in the
/// quantization layout).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Item {
    /// Unique item name (the param name, or `"{param}.{bucket}"`).
    pub name: String,
    /// The graph param it lives in.
    pub param: String,
    /// The param's shape as declared in the graph.
    pub shape: [usize; 2],
    pub layout: Layout,
    /// The rows (of the quantization layout) this item covers; `None` = all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<Vec<u32>>,
    /// Params that hold the same matrix and are written with it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tied: Vec<Tied>,
}

impl Item {
    pub fn whole(param: impl Into<String>, shape: [usize; 2], layout: Layout) -> Self {
        let param = param.into();
        Self {
            name: param.clone(),
            param,
            shape,
            layout,
            rows: None,
            tied: Vec::new(),
        }
    }

    /// Every param this item writes: its own, then the tied ones.
    pub fn params(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.param.as_str()).chain(self.tied.iter().map(|t| t.param.as_str()))
    }

    /// This item as seen in tied param `t`.
    fn view(&self, t: &Tied) -> Item {
        Item {
            name: self.name.clone(),
            param: t.param.clone(),
            shape: t.shape,
            layout: t.layout,
            rows: self.rows.clone(),
            tied: Vec::new(),
        }
    }

    /// `(rows, cols)` of the quantization layout: blocks run along `cols`.
    pub fn quant_dims(&self) -> (usize, usize) {
        match self.layout {
            Layout::Rows => (self.shape[0], self.shape[1]),
            Layout::Transposed => (self.shape[1], self.shape[0]),
        }
    }

    pub fn num_rows(&self) -> usize {
        self.rows.as_ref().map_or(self.quant_dims().0, |r| r.len())
    }

    /// Weights this item stores.
    pub fn weights(&self) -> u64 {
        (self.num_rows() * self.quant_dims().1) as u64
    }

    /// Stored bits at `code`; `None` when the code's block does not divide a row.
    pub fn bits(&self, code: Code) -> Option<u64> {
        code.row_bits(self.quant_dims().1)
            .map(|b| b * self.num_rows() as u64)
    }

    /// Whether the item covers its whole param.
    pub fn is_whole(&self) -> bool {
        self.rows.is_none()
    }

    /// This item's rows of `w` (the param, as declared), row-major in the
    /// quantization layout.
    pub fn gather(&self, w: &[f32]) -> Vec<f32> {
        let (r, c) = self.quant_dims();
        let mut out = Vec::with_capacity(self.num_rows() * c);
        let mut row = |i: usize| match self.layout {
            Layout::Rows => out.extend_from_slice(&w[i * c..(i + 1) * c]),
            Layout::Transposed => out.extend((0..c).map(|j| w[j * r + i])),
        };
        match &self.rows {
            None => (0..r).for_each(&mut row),
            Some(rows) => rows.iter().for_each(|&i| row(i as usize)),
        }
        out
    }

    /// Write `vals` (as returned by [`Self::gather`]) back into `w`.
    pub fn scatter(&self, vals: &[f32], w: &mut [f32]) {
        let (r, c) = self.quant_dims();
        let mut put = |k: usize, i: usize| {
            let src = &vals[k * c..(k + 1) * c];
            match self.layout {
                Layout::Rows => w[i * c..(i + 1) * c].copy_from_slice(src),
                Layout::Transposed => {
                    for (j, &v) in src.iter().enumerate() {
                        w[j * r + i] = v;
                    }
                }
            }
        };
        match &self.rows {
            None => (0..r).for_each(|i| put(i, i)),
            Some(rows) => rows
                .iter()
                .enumerate()
                .for_each(|(k, &i)| put(k, i as usize)),
        }
    }

    /// Replace this item's part of `w` by its values at `code`.
    pub fn apply(&self, code: Code, w: &mut [f32]) -> Result<()> {
        ensure!(
            w.len() == self.shape[0] * self.shape[1],
            "item {}: param has {} elements, shape {:?}",
            self.name,
            w.len(),
            self.shape
        );
        let q = code.round_trip(&self.gather(w))?;
        self.scatter(&q, w);
        Ok(())
    }

    /// Write this item at `code` into `out`, its own param and every tied
    /// one. A param not yet in `out` starts as a copy of `originals`'.
    pub fn apply_into(
        &self,
        code: Code,
        originals: &HashMap<String, Vec<f32>>,
        out: &mut HashMap<String, Vec<f32>>,
    ) -> Result<()> {
        for p in self.params() {
            if !out.contains_key(p) {
                let w = originals.get(p).with_context(|| format!("no param {p}"))?;
                out.insert(p.to_string(), w.clone());
            }
        }
        let w = out.get_mut(&self.param).expect("inserted above");
        self.apply(code, w)?;
        let q = self.gather(w);
        self.scatter_tied(&q, out)
    }

    /// Write `vals` (as [`Self::gather`] returns them) into every tied param
    /// held in `params`.
    pub fn scatter_tied(&self, vals: &[f32], params: &mut HashMap<String, Vec<f32>>) -> Result<()> {
        for t in &self.tied {
            let w = params
                .get_mut(&t.param)
                .with_context(|| format!("no tied param {}", t.param))?;
            ensure!(
                w.len() == t.shape[0] * t.shape[1],
                "tied param {}: {} elements, shape {:?}",
                t.param,
                w.len(),
                t.shape
            );
            self.view(t).scatter(vals, w);
        }
        Ok(())
    }

    /// Split into buckets of rows. `order` ranks the quantization-layout rows
    /// (most important first — token frequency for an embedding table);
    /// `sizes` are the bucket sizes in that order and must cover `order`.
    pub fn buckets(&self, order: &[u32], sizes: &[usize]) -> Result<Vec<Item>> {
        ensure!(self.is_whole(), "item {} is already a bucket", self.name);
        let rows = self.quant_dims().0;
        ensure!(
            sizes.iter().sum::<usize>() == order.len() && order.len() == rows,
            "item {}: buckets {:?} must cover all {rows} rows once",
            self.name,
            sizes
        );
        let mut seen = vec![false; rows];
        for &i in order {
            let i = i as usize;
            if i >= rows || std::mem::replace(&mut seen[i], true) {
                bail!("item {}: row order repeats or overruns row {i}", self.name);
            }
        }
        let mut out = Vec::with_capacity(sizes.len());
        let mut at = 0;
        for (k, &n) in sizes.iter().enumerate() {
            out.push(Item {
                name: format!("{}.{k}", self.name),
                rows: Some(order[at..at + n].to_vec()),
                ..self.clone()
            });
            at += n;
        }
        Ok(out)
    }
}

/// Every 2-D f32 param of `graph` read as a `MatMul` operand or a `Gather`
/// table, with at least `min_weights` elements. The layout follows the first
/// such use.
pub fn discover(graph: &Graph, min_weights: usize) -> Vec<Item> {
    let mut out: Vec<Item> = Vec::new();
    for node in graph.nodes() {
        let Op::Param { name } = &node.op else {
            continue;
        };
        let dims = node.shape.dims();
        let (2, DType::F32) = (dims.len(), node.shape.dtype()) else {
            continue;
        };
        let (Dim::Static(a), Dim::Static(b)) = (dims[0], dims[1]) else {
            continue;
        };
        if a * b < min_weights {
            continue;
        }
        let layout = graph.nodes().iter().find_map(|user| {
            let pos = user.inputs.iter().position(|&i| i == node.id)?;
            match (&user.op, pos) {
                (Op::MatMul, 1) => Some(Layout::Transposed),
                (Op::MatMul, 0) | (Op::Gather { axis: 0 }, 0) => Some(Layout::Rows),
                _ => None,
            }
        });
        if let Some(layout) = layout {
            out.push(Item::whole(name.clone(), [a, b], layout));
        }
    }
    out
}

/// Merge whole items whose matrices are identical in the quantization layout
/// (tied weights stored as separate params): the later one becomes a
/// [`Tied`] param of the first, so it is measured, coded and counted once.
pub fn tie_identical(items: Vec<Item>, params: &HashMap<String, Vec<f32>>) -> Result<Vec<Item>> {
    let mut out: Vec<Item> = Vec::with_capacity(items.len());
    let mut cache: Vec<Option<Vec<f32>>> = Vec::new();
    'next: for it in items {
        if it.is_whole() {
            let w = params
                .get(&it.param)
                .with_context(|| format!("no param {}", it.param))?;
            let mine = it.gather(w);
            for (k, kept) in out.iter_mut().enumerate() {
                if !kept.is_whole() || kept.quant_dims() != it.quant_dims() {
                    continue;
                }
                let theirs = cache[k].get_or_insert_with(|| kept.gather(&params[&kept.param]));
                if *theirs == mine {
                    kept.tied.push(Tied {
                        param: it.param.clone(),
                        shape: it.shape,
                        layout: it.layout,
                    });
                    kept.tied.extend(it.tied);
                    continue 'next;
                }
            }
        }
        out.push(it);
        cache.push(None);
    }
    Ok(out)
}
