// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The shared execution form of every bispectrum in this crate.
//!
//! A G-bispectrum is a fixed polynomial of the input signal: the group
//! Fourier transform is linear (`x = f · W`), and each output scalar is
//!
//! - a weighted sum of triple products `x_i · x_j · x_k` ([`Output::Cubic`]),
//! - a contraction `Σ c · q_r · x_v` of shared bilinear rows
//!   `q_r = Σ c x_i x_j` with single variables ([`Output::Contract`]) — the
//!   factored form of a Clebsch–Gordan coupling, cheaper than its expansion
//!   into monomials, or
//! - a sum of squared shared rows `Σ q_r²` ([`Output::SumSquares`], SO(3)'s
//!   CG power entries).
//!
//! [`PolyInvariant`] holds exactly those tables, so per-group code only has
//! to *derive* them on the host (in f64); evaluation is one graph shape for
//! every group. The Fourier step itself is a [`plan::FourierPlan`] (dense
//! matrix, grid DFT/FFT, or two-stage), evaluated the same way on the host
//! and in the graph.
//!
//! The graph uses core primitives only — `MatMul`, axis-0 `Gather`, `Mul`,
//! `Reshape`, `Reduce(Sum)`, `Concat`, `Transpose` — so it runs on every
//! backend that runs an embedding lookup, and reverse/forward-mode autodiff
//! come for free.

mod complex;
mod emit;
pub(crate) mod plan;

use std::collections::HashMap;

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId, Shape};

pub(crate) use complex::{CLin, Comp, real_block, triple_conj};
use emit::{Assembly, Ctx};
use plan::FourierPlan;

use crate::BispectrumError;

/// One monomial `coef · x[idx[0]] · x[idx[1]] · x[idx[2]]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub idx: [u32; 3],
    pub coef: f64,
}

/// One monomial `coef · x[idx[0]] · x[idx[1]]` of a bilinear row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term2 {
    pub idx: [u32; 2],
    pub coef: f64,
}

/// `coef · q[row] · x[var]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contraction {
    pub row: u32,
    pub var: u32,
    pub coef: f64,
}

/// How one output scalar is computed from the Fourier variables `x` and the
/// shared bilinear rows `q`.
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// `Σ coef · x_i x_j x_k`.
    Cubic(Vec<Term>),
    /// `Σ coef · q_row · x_var`.
    Contract(Vec<Contraction>),
    /// `Σ_{r ∈ rows} q_r²`.
    SumSquares(Vec<u32>),
}

/// `x = F(f)`, shared bilinear rows `q(x)`, then one [`Output`] per scalar.
///
/// Construction merges duplicate monomials and drops coefficients that
/// cancel to rounding noise.
#[derive(Clone, Debug)]
pub struct PolyInvariant {
    n_in: usize,
    d: usize,
    plan: FourierPlan,
    rows: Vec<Vec<Term2>>,
    outputs: Vec<Output>,
    /// Graph-side plan: outputs are the real-block `a·b·conj(c)` of these.
    triples: Option<Vec<[CLin; 3]>>,
}

fn merge<K: Copy + Eq + std::hash::Hash + Ord>(
    terms: impl IntoIterator<Item = (K, f64)>,
) -> Vec<(K, f64)> {
    let mut acc: HashMap<K, f64> = HashMap::new();
    let mut scale = 0.0f64;
    for (k, coef) in terms {
        *acc.entry(k).or_insert(0.0) += coef;
        scale = scale.max(coef.abs());
    }
    let tol = scale * 1e-12;
    let mut v: Vec<(K, f64)> = acc.into_iter().filter(|(_, c)| c.abs() > tol).collect();
    v.sort_by_key(|t| t.0);
    v
}

fn sorted<const N: usize>(mut idx: [u32; N]) -> [u32; N] {
    idx.sort_unstable();
    idx
}

impl PolyInvariant {
    /// Validate and canonicalize the tables; `fourier` is the row-major
    /// `[n_in, d]` analysis matrix (`x = f · W`).
    pub fn new(
        n_in: usize,
        d: usize,
        fourier: Vec<f64>,
        rows: Vec<Vec<Term2>>,
        outputs: Vec<Output>,
    ) -> Result<Self, BispectrumError> {
        Self::from_plan(n_in, d, FourierPlan::Dense(fourier), rows, outputs)
    }

    /// [`Self::new`] with any Fourier plan.
    pub(crate) fn from_plan(
        n_in: usize,
        d: usize,
        plan: FourierPlan,
        rows: Vec<Vec<Term2>>,
        outputs: Vec<Output>,
    ) -> Result<Self, BispectrumError> {
        plan.check(n_in, d)?;
        let bad_var = |i: u32| i as usize >= d;
        let n_rows = rows.len();
        let mut merged_rows: Vec<Vec<Term2>> = Vec::with_capacity(n_rows);
        for (r, row) in rows.into_iter().enumerate() {
            if row.iter().any(|t| t.idx.iter().any(|&i| bad_var(i))) {
                return Err(BispectrumError::Invalid(format!(
                    "row {r}: variable out of range (d = {d})"
                )));
            }
            merged_rows.push(
                merge(row.into_iter().map(|t| (sorted(t.idx), t.coef)))
                    .into_iter()
                    .map(|(idx, coef)| Term2 { idx, coef })
                    .collect(),
            );
        }
        let mut merged = Vec::with_capacity(outputs.len());
        for (o, out) in outputs.into_iter().enumerate() {
            let invalid = || BispectrumError::Invalid(format!("output {o}: index out of range"));
            merged.push(match out {
                Output::Cubic(ts) => {
                    if ts.iter().any(|t| t.idx.iter().any(|&i| bad_var(i))) {
                        return Err(invalid());
                    }
                    Output::Cubic(
                        merge(ts.into_iter().map(|t| (sorted(t.idx), t.coef)))
                            .into_iter()
                            .map(|(idx, coef)| Term { idx, coef })
                            .collect(),
                    )
                }
                Output::Contract(cs) => {
                    if cs
                        .iter()
                        .any(|c| c.row as usize >= n_rows || bad_var(c.var))
                    {
                        return Err(invalid());
                    }
                    // A row that cancelled to nothing contributes nothing.
                    let live = |r: u32| !merged_rows[r as usize].is_empty();
                    Output::Contract(
                        merge(
                            cs.into_iter()
                                .filter(|c| live(c.row))
                                .map(|c| ((c.row, c.var), c.coef)),
                        )
                        .into_iter()
                        .map(|((row, var), coef)| Contraction { row, var, coef })
                        .collect(),
                    )
                }
                Output::SumSquares(rs) => {
                    if rs.iter().any(|&r| r as usize >= n_rows) {
                        return Err(invalid());
                    }
                    let rs: Vec<u32> = rs
                        .into_iter()
                        .filter(|&r| !merged_rows[r as usize].is_empty())
                        .collect();
                    Output::SumSquares(rs)
                }
            });
        }
        Ok(Self {
            n_in,
            d,
            plan,
            rows: merged_rows,
            outputs: merged,
            triples: None,
        })
    }

    /// Cubic-only invariant (one monomial list per output).
    pub fn cubic(
        n_in: usize,
        d: usize,
        fourier: Vec<f64>,
        terms: Vec<Vec<Term>>,
    ) -> Result<Self, BispectrumError> {
        Self::new(
            n_in,
            d,
            fourier,
            Vec::new(),
            terms.into_iter().map(Output::Cubic).collect(),
        )
    }

    /// Replace the Fourier plan (same `n_in`, `d`; it must describe the same
    /// transform).
    pub(crate) fn with_plan(mut self, plan: FourierPlan) -> Self {
        plan.check(self.n_in, self.d).expect("fourier plan shape");
        self.plan = plan;
        self
    }

    /// Evaluate in the graph as complex products: the outputs must be the
    /// real-block `[Re, Im]` of `a·b·conj(c)` for each triple (as built by
    /// [`triple_conj`] + [`real_block`]). The graph then gathers each factor's
    /// (re, im) once and multiplies in complex arithmetic instead of summing
    /// eight real monomials; the host path is unchanged.
    pub(crate) fn with_complex_triples(mut self, triples: Vec<[CLin; 3]>) -> Self {
        assert_eq!(2 * triples.len(), self.outputs.len());
        self.triples = Some(triples);
        self
    }

    /// Scalars per input row.
    pub fn input_len(&self) -> usize {
        self.n_in
    }

    /// Real Fourier variables (`x` width).
    pub fn fourier_len(&self) -> usize {
        self.d
    }

    /// Scalars per output row.
    pub fn output_len(&self) -> usize {
        self.outputs.len()
    }

    /// Shared bilinear rows.
    pub fn rows(&self) -> &[Vec<Term2>] {
        &self.rows
    }

    /// Form of each output scalar.
    pub fn outputs(&self) -> &[Output] {
        &self.outputs
    }

    /// Fourier variables `x = F(f)` for `batch` rows (`[batch, input_len]`
    /// → `[batch, fourier_len]`), in f64.
    pub fn fourier_eval(&self, f: &[f64]) -> Vec<f64> {
        self.plan.eval_host(f, self.n_in, self.d)
    }

    fn row_values(&self, x: &[f64]) -> Vec<f64> {
        self.rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|t| t.coef * x[t.idx[0] as usize] * x[t.idx[1] as usize])
                    .sum()
            })
            .collect()
    }

    /// Outputs from Fourier variables (`[batch, fourier_len]` →
    /// `[batch, output_len]`), in f64.
    pub fn eval_fourier(&self, x: &[f64]) -> Vec<f64> {
        let batch = x.len() / self.d.max(1);
        let n_out = self.output_len();
        let mut out = vec![0.0; batch * n_out];
        for b in 0..batch {
            let xb = &x[b * self.d..(b + 1) * self.d];
            let q = self.row_values(xb);
            let v = |i: u32| xb[i as usize];
            for (o, form) in self.outputs.iter().enumerate() {
                out[b * n_out + o] = match form {
                    Output::Cubic(ts) => ts
                        .iter()
                        .map(|t| t.coef * v(t.idx[0]) * v(t.idx[1]) * v(t.idx[2]))
                        .sum(),
                    Output::Contract(cs) => cs
                        .iter()
                        .map(|c| c.coef * q[c.row as usize] * v(c.var))
                        .sum(),
                    Output::SumSquares(rs) => {
                        rs.iter().map(|&r| q[r as usize] * q[r as usize]).sum()
                    }
                };
            }
        }
        out
    }

    /// Exact Jacobian `∂out/∂x` at one row of Fourier variables, row-major
    /// `[output_len, fourier_len]`.
    pub fn jacobian_fourier(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.d, "jacobian_fourier takes one row of x");
        let d = self.d;
        let q = self.row_values(x);
        // ∂q_r/∂x += scale · ∂q_r, accumulated into `row`.
        let add_row_grad = |row: &mut [f64], r: usize, scale: f64| {
            for t in &self.rows[r] {
                let [a, b] = t.idx.map(|v| v as usize);
                row[a] += scale * t.coef * x[b];
                row[b] += scale * t.coef * x[a];
            }
        };
        let mut j = vec![0.0; self.outputs.len() * d];
        for (o, form) in self.outputs.iter().enumerate() {
            let row = &mut j[o * d..(o + 1) * d];
            match form {
                Output::Cubic(ts) => {
                    for t in ts {
                        let [a, b, c] = t.idx.map(|v| v as usize);
                        row[a] += t.coef * x[b] * x[c];
                        row[b] += t.coef * x[a] * x[c];
                        row[c] += t.coef * x[a] * x[b];
                    }
                }
                Output::Contract(cs) => {
                    for c in cs {
                        let (r, v) = (c.row as usize, c.var as usize);
                        add_row_grad(row, r, c.coef * x[v]);
                        row[v] += c.coef * q[r];
                    }
                }
                Output::SumSquares(rs) => {
                    for &r in rs {
                        add_row_grad(row, r as usize, 2.0 * q[r as usize]);
                    }
                }
            }
        }
        j
    }

    /// Host evaluation in f64: `f` is `[batch, input_len]` row-major, result
    /// `[batch, output_len]`. This is the reference the graph is checked
    /// against; it is also a direct CPU path for small batches.
    pub fn eval(&self, f: &[f64]) -> Vec<f64> {
        self.eval_fourier(&self.fourier_eval(f))
    }

    /// Append the invariant to `g`. `f` must be `[B, input_len]` (F32 or
    /// F64, static `B`); the result is `[B, output_len]` in the same dtype.
    pub fn build(&self, g: &mut Graph, f: NodeId) -> NodeId {
        let fs = g.shape(f).clone();
        assert_eq!(fs.rank(), 2, "bispectrum input must be [batch, features]");
        let batch = fs.dim(0).unwrap_static();
        assert_eq!(
            fs.dim(1).unwrap_static(),
            self.n_in,
            "bispectrum input has {} features, expected {}",
            fs.dim(1).unwrap_static(),
            self.n_in
        );
        let dtype = fs.dtype();
        let ctx = Ctx { batch, dtype };

        // Fourier stage: a tensor whose rows hold the variables, and the row
        // of each variable (`None`: the rows are the variables, in order).
        let (spec, var_rows) = self.plan.build(g, f, self.n_in, self.d, ctx);

        if let Some(triples) = &self.triples {
            // Index the spectrum directly: no separate variable gather.
            return complex::complex_triples(g, spec, var_rows.as_deref(), triples, ctx);
        }
        // Terms index the spectrum's rows directly (no variable gather).
        let xt = spec;
        let v = |i: u32| var_rows.as_ref().map_or(i, |r| r[i as usize] as u32);
        let vs = |ix: [u32; 3]| ix.map(v);

        // Shared bilinear rows q [R, B], in computed order: `q_row[r]` is the
        // row of bilinear row `r` (its consumers index it, no reordering).
        let q = if self.rows.is_empty() {
            None
        } else {
            let items: Vec<Vec<([u32; 2], f64)>> = self
                .rows
                .iter()
                .map(|row| row.iter().map(|t| (t.idx.map(v), t.coef)).collect())
                .collect();
            let mut acc = Assembly::default();
            acc.emit(g, [xt, xt], items.into_iter().enumerate(), ctx);
            Some(acc.finish_rows(g, self.rows.len(), ctx))
        };

        let mut acc = Assembly::default();
        let cubic = self
            .outputs
            .iter()
            .enumerate()
            .filter_map(|(o, f)| match f {
                Output::Cubic(ts) => Some((o, ts.iter().map(|t| (vs(t.idx), t.coef)).collect())),
                _ => None,
            });
        acc.emit(g, [xt, xt, xt], cubic, ctx);
        if let Some((q, q_row)) = &q {
            let qr = |r: u32| q_row[r as usize];
            let contract = self
                .outputs
                .iter()
                .enumerate()
                .filter_map(|(o, f)| match f {
                    Output::Contract(cs) => Some((
                        o,
                        cs.iter().map(|c| ([qr(c.row), v(c.var)], c.coef)).collect(),
                    )),
                    _ => None,
                });
            acc.emit(g, [*q, xt], contract, ctx);
            // Σ q_r² as products of two gathered rows (no q⊙q tensor).
            let squares = self
                .outputs
                .iter()
                .enumerate()
                .filter_map(|(o, f)| match f {
                    Output::SumSquares(rs) => {
                        Some((o, rs.iter().map(|&r| ([qr(r), qr(r)], 1.0)).collect()))
                    }
                    _ => None,
                });
            acc.emit(g, [*q, *q], squares, ctx);
        }
        // Outputs referring to rows when there are none are identically zero.
        for (o, f) in self.outputs.iter().enumerate() {
            if q.is_none() && !matches!(f, Output::Cubic(_)) {
                acc.zero.push(o);
            }
        }
        let rows = acc.finish(g, self.outputs.len(), ctx);
        g.transpose_(rows, vec![1, 0]) // [B, n_out]
    }

    /// Standalone graph: input `"f"` `[batch, input_len]`, one output.
    pub fn graph(&self, batch: usize, dtype: DType) -> Graph {
        let mut g = Graph::new("bispectrum");
        let f = g.input("f", Shape::new(&[batch, self.n_in], dtype));
        let out = self.build(&mut g, f);
        g.set_outputs(vec![out]);
        g
    }
}
