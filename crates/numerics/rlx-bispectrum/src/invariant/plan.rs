// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Fourier step `x = F(f)` — the linear map from the signal to the
//! real Fourier variables — on the host (f64) and in the graph.
//!
//! - [`FourierPlan::Dense`]: an explicit `[n_in, d]` matrix (finite groups,
//!   the disk).
//! - [`FourierPlan::Grid`]: the DFT of a real signal on a row-major grid
//!   (cyclic, torus). The host evaluates it axis by axis, so no `|G|²` matrix
//!   is ever formed; the graph uses per-axis `Op::Fft`, the transpose-free
//!   two-axis DFT, a per-axis DFT, or a dense matrix, by shape.
//! - [`FourierPlan::TwoStage`]: `[n_a, n_b]` input, a matmul along `n_b`
//!   then one matrix per resulting column along `n_a` (the spherical-harmonic
//!   transform: longitude DFT, then per-order Legendre quadrature).
//!
//! In the graph each plan yields a tensor whose rows hold the variables plus
//! the row of each variable, so a consumer can index it directly instead of
//! gathering `x` first.

use std::f64::consts::TAU;

use rlx_ir::fft::FftNorm;
use rlx_ir::infer::GraphExt;
use rlx_ir::{Graph, NodeId, Op};

use super::emit::{Ctx, float_const, index_const};
use crate::BispectrumError;

/// Grids of three or more axes above this many points use the per-axis DFT
/// in the graph (non-FFT path); smaller ones a dense matrix, whose single
/// matmul beats the per-axis transposes (32×32 measured: 0.29 vs 0.56 ms).
const SEPARABLE_MIN_POINTS: usize = 4096;

#[derive(Clone, Debug)]
pub(crate) enum FourierPlan {
    /// Row-major `[n_in, d]`.
    Dense(Vec<f64>),
    Grid(GridPlan),
    TwoStage(TwoStage),
}

/// DFT (`e^{−2πi⟨k,t/n⟩}`, unnormalized) of a real signal on the grid `ns`.
#[derive(Clone, Debug)]
pub(crate) struct GridPlan {
    pub ns: Vec<usize>,
    /// Frequency (flat, row-major) and is-imaginary of each variable.
    pub var_of: Vec<(usize, bool)>,
    /// Per-axis `Op::Fft` in the graph instead of DFT matmuls.
    pub fft: bool,
    /// On the per-axis paths, carry batch rows `j` and `j + B/2` as one
    /// complex signal (even batches): half the transform work, ~6 more ops.
    pub pair_batch: bool,
}

/// `Y = f · M1` over rows of `n_b`, then column `j` of `Y` times `M2[j]`
/// over `n_a`; variable `v` is row `var_rows[v]` (`j·r + i`) of the result.
#[derive(Clone, Debug)]
pub(crate) struct TwoStage {
    pub n_a: usize,
    pub n_b: usize,
    pub c: usize,
    pub r: usize,
    /// `[n_b, c]`.
    pub m1: Vec<f64>,
    /// `[c, n_a, r]`.
    pub m2: Vec<f64>,
    pub var_rows: Vec<u32>,
}

impl FourierPlan {
    pub fn check(&self, n_in: usize, d: usize) -> Result<(), BispectrumError> {
        let bad = |m: String| Err(BispectrumError::Invalid(m));
        match self {
            Self::Dense(w) if w.len() != n_in * d => bad(format!(
                "fourier table has {} entries, expected n_in*d = {}",
                w.len(),
                n_in * d
            )),
            Self::Grid(p) if p.ns.iter().product::<usize>() != n_in || p.var_of.len() != d => {
                bad(format!(
                    "grid {:?} does not match {n_in} inputs / {d} variables",
                    p.ns
                ))
            }
            Self::TwoStage(t)
                if t.n_a * t.n_b != n_in
                    || t.var_rows.len() != d
                    || t.m1.len() != t.n_b * t.c
                    || t.m2.len() != t.c * t.n_a * t.r =>
            {
                bad("two-stage tables do not match the input/variable counts".into())
            }
            _ => Ok(()),
        }
    }

    /// `[batch, n_in]` → `[batch, d]`, in f64.
    pub fn eval_host(&self, f: &[f64], n_in: usize, d: usize) -> Vec<f64> {
        let batch = f.len() / n_in.max(1);
        assert_eq!(
            batch * n_in,
            f.len(),
            "input length {} is not a multiple of {n_in}",
            f.len()
        );
        let mut x = vec![0.0; batch * d];
        for (row, xb) in f.chunks_exact(n_in).zip(x.chunks_exact_mut(d)) {
            match self {
                Self::Dense(w) => {
                    for (i, &fi) in row.iter().enumerate() {
                        if fi != 0.0 {
                            let wi = &w[i * d..(i + 1) * d];
                            xb.iter_mut().zip(wi).for_each(|(xv, wv)| *xv += fi * wv);
                        }
                    }
                }
                Self::Grid(p) => {
                    let (re, im) = grid_dft_host(row, &p.ns);
                    for (xv, &(k, imag)) in xb.iter_mut().zip(&p.var_of) {
                        *xv = if imag { im[k] } else { re[k] };
                    }
                }
                Self::TwoStage(t) => {
                    // Y[a, j] = Σ_b f[a·n_b + b] M1[b, j]; Z[j, i] = Σ_a Y[a, j] M2[j, a, i].
                    let mut y = vec![0.0; t.n_a * t.c];
                    for a in 0..t.n_a {
                        for b in 0..t.n_b {
                            let fv = row[a * t.n_b + b];
                            if fv != 0.0 {
                                let m = &t.m1[b * t.c..(b + 1) * t.c];
                                let ya = &mut y[a * t.c..(a + 1) * t.c];
                                ya.iter_mut().zip(m).for_each(|(yv, mv)| *yv += fv * mv);
                            }
                        }
                    }
                    let mut z = vec![0.0; t.c * t.r];
                    for j in 0..t.c {
                        for a in 0..t.n_a {
                            let yv = y[a * t.c + j];
                            let m = &t.m2[(j * t.n_a + a) * t.r..(j * t.n_a + a + 1) * t.r];
                            let zj = &mut z[j * t.r..(j + 1) * t.r];
                            zj.iter_mut().zip(m).for_each(|(zv, mv)| *zv += yv * mv);
                        }
                    }
                    for (xv, &rw) in xb.iter_mut().zip(&t.var_rows) {
                        *xv = z[rw as usize];
                    }
                }
            }
        }
        x
    }

    /// Graph Fourier stage of `f [B, n_in]`: a tensor whose rows hold the
    /// variables, and the row of each variable (`None`: row `v` is variable
    /// `v`).
    pub fn build(
        &self,
        g: &mut Graph,
        f: NodeId,
        n_in: usize,
        d: usize,
        ctx: Ctx,
    ) -> (NodeId, Option<Vec<i32>>) {
        let dense = |g: &mut Graph, w: &[f64]| {
            let w = float_const(g, w, &[n_in, d], ctx.dtype);
            let x = g.mm(f, w); // [B, d]
            (g.transpose_(x, vec![1, 0]), None) // [d, B]
        };
        match self {
            Self::Dense(w) => dense(g, w),
            Self::Grid(p) if p.fft => walk_axes(g, f, p, ctx, AxisOp::Fft),
            Self::Grid(p) if p.ns.len() == 2 => {
                let (t, r) = dft_2d(g, f, p, ctx);
                (t, Some(r))
            }
            Self::Grid(p) if p.ns.len() > 2 && n_in > SEPARABLE_MIN_POINTS => {
                walk_axes(g, f, p, ctx, AxisOp::Dft)
            }
            Self::Grid(p) => dense(g, &grid_dense_matrix(p)),
            Self::TwoStage(t) => {
                let (z, r) = two_stage(g, f, t, ctx);
                (z, Some(r))
            }
        }
    }
}

/// Phase `⟨k, t/n⟩ mod 1`, reduced per axis in integers so large grids keep
/// full precision.
fn phase(k: usize, t: usize, ns: &[usize]) -> f64 {
    let (mut k, mut t, mut acc) = (k, t, 0.0);
    for &n in ns.iter().rev() {
        acc += ((k % n) * (t % n) % n) as f64 / n as f64;
        k /= n;
        t /= n;
    }
    acc
}

/// In-place unnormalized DFT of one complex grid signal along every axis
/// (O(|G|·Σ nᵢ)): `e^{−2πi⟨k,t/n⟩}`, or `e^{+…}` when `inverse`.
pub(crate) fn grid_dft(re: &mut [f64], im: &mut [f64], ns: &[usize], inverse: bool) {
    let sign = if inverse { -1.0 } else { 1.0 };
    let len = re.len();
    let mut inner = 1;
    for &n in ns.iter().rev() {
        let outer = len / (n * inner);
        let (c, s): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|j| {
                let th = TAU * j as f64 / n as f64;
                (th.cos(), sign * th.sin())
            })
            .unzip();
        let (mut lr, mut li) = (vec![0.0; n], vec![0.0; n]);
        for o in 0..outer {
            for i in 0..inner {
                let at = |t: usize| (o * n + t) * inner + i;
                for k in 0..n {
                    let (mut ar, mut ai) = (0.0, 0.0);
                    for t in 0..n {
                        let j = (k * t) % n;
                        // (re + i·im)·(cos ∓ i·sin)
                        ar += re[at(t)] * c[j] + im[at(t)] * s[j];
                        ai += im[at(t)] * c[j] - re[at(t)] * s[j];
                    }
                    lr[k] = ar;
                    li[k] = ai;
                }
                for k in 0..n {
                    re[at(k)] = lr[k];
                    im[at(k)] = li[k];
                }
            }
        }
        inner *= n;
    }
}

/// Full complex spectrum of one real grid signal, indexed by flat frequency.
fn grid_dft_host(f: &[f64], ns: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let mut re = f.to_vec();
    let mut im = vec![0.0; f.len()];
    grid_dft(&mut re, &mut im, ns, false);
    (re, im)
}

/// The dense `[|G|, d]` real-DFT matrix of a grid plan (only for grids the
/// graph keeps dense).
fn grid_dense_matrix(p: &GridPlan) -> Vec<f64> {
    let g: usize = p.ns.iter().product();
    let d = p.var_of.len();
    let mut w = vec![0.0; g * d];
    for t in 0..g {
        for (v, &(k, imag)) in p.var_of.iter().enumerate() {
            let ang = TAU * phase(k, t, &p.ns);
            w[t * d + v] = if imag { -ang.sin() } else { ang.cos() };
        }
    }
    w
}

#[derive(Clone, Copy, PartialEq)]
enum Axis {
    Batch,
    /// Untransformed grid axis.
    T(usize),
    /// Transformed (frequency) axis.
    K(usize),
    ReIm,
}

#[derive(Clone, Copy)]
enum AxisOp {
    /// `Op::Fft` (the first, real stage feeds `concat(x, x − x)`).
    Fft,
    /// A `[k_in, 2n]` DFT matmul.
    Dft,
}

/// DFT matrix along one axis, columns `(re/im, k)`; rows `t` for a real
/// input, `(re/im, t)` for a complex one:
/// `(a + ib)·e^{−iθ} = (a cos θ + b sin θ) + i(b cos θ − a sin θ)`.
fn axis_dft_matrix(n: usize, complex: bool) -> Vec<f64> {
    let k_in = if complex { 2 * n } else { n };
    let mut m = vec![0.0; k_in * 2 * n];
    for ri_in in 0..k_in / n {
        for t in 0..n {
            for k in 0..n {
                let th = TAU * ((k * t) % n) as f64 / n as f64;
                let (c, s) = (th.cos(), th.sin());
                let row = (ri_in * n + t) * 2 * n;
                let (re, im) = if ri_in == 0 { (c, -s) } else { (s, c) };
                m[row + k] = re;
                m[row + n + k] = im;
            }
        }
    }
    m
}

/// Per-axis transform of a real grid signal `f [B, Π n]`, last axis first,
/// each axis brought to the end behind its re/im block (the 2N real-block
/// layout `Op::Fft` and the DFT matrices share). Read with one 2-D
/// transpose and the variables' rows, never a rank-(d+2) final permute.
///
/// For an even batch, rows `j` and `j + B/2` travel as one complex signal
/// `z = ½(f_j + i·f_{j+B/2})` — half the transform work and transposes —
/// and are separated at the end (see [`unpack_pairs`]).
fn walk_axes(
    g: &mut Graph,
    f: NodeId,
    p: &GridPlan,
    ctx: Ctx,
    op: AxisOp,
) -> (NodeId, Option<Vec<i32>>) {
    let ns = &p.ns;
    let last = ns.len() - 1;
    let paired = p.pair_batch && ctx.batch >= 2 && ctx.batch.is_multiple_of(2);
    let h = if paired { ctx.batch / 2 } else { ctx.batch };
    let size = |a: Axis| match a {
        Axis::Batch => h,
        Axis::T(j) | Axis::K(j) => ns[j],
        Axis::ReIm => 2,
    };
    let dims = |l: &[Axis]| l.iter().map(|&a| size(a) as i64).collect::<Vec<i64>>();
    let permute = |g: &mut Graph, t: NodeId, from: &[Axis], to: &[Axis]| {
        let perm: Vec<usize> = to
            .iter()
            .map(|a| from.iter().position(|b| b == a).unwrap())
            .collect();
        if perm.iter().enumerate().all(|(i, &q)| i == q) {
            t
        } else {
            g.transpose_(t, perm)
        }
    };
    let (mut labels, mut t) = if paired {
        // The two batch halves become the re/im block of z, laid out
        // (Batch, T0…, ReIm, T_last) so the first axis needs no permute.
        let half = float_const(g, &[0.5], &[1, 1], ctx.dtype);
        let f = g.mul(f, half);
        let lead = ns[..last].iter().product::<usize>() as i64;
        let z = g.reshape_(f, vec![2, h as i64, lead, ns[last] as i64]);
        let z = g.transpose_(z, vec![1, 2, 0, 3]); // [h, lead, re/im, n_last]
        let labels: Vec<Axis> = std::iter::once(Axis::Batch)
            .chain((0..last).map(Axis::T))
            .chain([Axis::ReIm, Axis::T(last)])
            .collect();
        let z = g.reshape_(z, dims(&labels));
        (labels, z)
    } else {
        let labels: Vec<Axis> = std::iter::once(Axis::Batch)
            .chain((0..ns.len()).map(Axis::T))
            .collect();
        let t = g.reshape_(f, dims(&labels));
        (labels, t)
    };
    for j in (0..ns.len()).rev() {
        let n = ns[j];
        let complex = labels.contains(&Axis::ReIm);
        let keep: Vec<Axis> = labels
            .iter()
            .copied()
            .filter(|&a| a != Axis::ReIm && a != Axis::T(j))
            .collect();
        let mut to = keep.clone();
        if complex {
            to.push(Axis::ReIm);
        }
        to.push(Axis::T(j));
        t = permute(g, t, &labels, &to);
        let rows: usize = keep.iter().map(|&a| size(a)).product();
        let k_in = if complex { 2 * n } else { n };
        let block = g.reshape_(t, vec![rows as i64, k_in as i64]);
        t = match op {
            AxisOp::Dft => {
                let m = float_const(g, &axis_dft_matrix(n, complex), &[k_in, 2 * n], ctx.dtype);
                g.mm(block, m)
            }
            AxisOp::Fft => {
                let block = if complex {
                    block
                } else {
                    let zero = g.sub(block, block);
                    g.concat_(vec![block, zero], 1)
                };
                let shape = g.shape(block).clone();
                g.add_node(
                    Op::Fft {
                        inverse: false,
                        norm: FftNorm::Backward,
                        algo: Default::default(),
                    },
                    vec![block],
                    shape,
                )
            }
        };
        labels = keep;
        labels.push(Axis::ReIm);
        labels.push(Axis::K(j));
        t = g.reshape_(t, dims(&labels));
    }
    // Batch first, everything else flattened: one 2-D transpose.
    if labels[0] != Axis::Batch {
        let mut to = vec![Axis::Batch];
        to.extend(labels.iter().copied().filter(|&a| a != Axis::Batch));
        t = permute(g, t, &labels, &to);
        labels = to;
    }
    let rest: usize = labels[1..].iter().map(|&a| size(a)).product();
    let t = g.reshape_(t, vec![h as i64, rest as i64]);
    let tt = g.transpose_(t, vec![1, 0]); // [rest, h]
    let row_of = |k: usize, imag: bool| -> i32 {
        let mut km = vec![0; ns.len()];
        let mut flat = k;
        for i in (0..ns.len()).rev() {
            km[i] = flat % ns[i];
            flat /= ns[i];
        }
        labels[1..].iter().fold(0usize, |acc, &a| {
            let (v, s) = match a {
                Axis::K(j) => (km[j], ns[j]),
                Axis::ReIm => (usize::from(imag), 2),
                _ => unreachable!("only frequency and re/im axes remain"),
            };
            acc * s + v
        }) as i32
    };
    if paired {
        (unpack_pairs(g, tt, rest, &p.var_of, ns, row_of), None)
    } else {
        let rows = p.var_of.iter().map(|&(k, imag)| row_of(k, imag)).collect();
        (tt, Some(rows))
    }
}

/// Separate the spectra of two real signals packed as `z = ½(a + i·b)`:
/// with `Z = F(z)`, `F(a)[k] = Z[k] + conj Z[−k]` and
/// `F(b)[k] = −i(Z[k] − conj Z[−k])`, i.e. per real component
///
/// ```text
/// Re a = Zr[k] + Zr[−k]    Im a = Zi[k] − Zi[−k]
/// Re b = Zi[k] + Zi[−k]    Im b = Zr[−k] − Zr[k]
/// ```
///
/// — each variable one signed pair of rows of `[Z; −Z]`. `z [rest, h]` →
/// `[d, 2h]` (columns: the `a` batch, then the `b` batch).
fn unpack_pairs(
    g: &mut Graph,
    z: NodeId,
    rest: usize,
    var_of: &[(usize, bool)],
    ns: &[usize],
    row_of: impl Fn(usize, bool) -> i32,
) -> NodeId {
    let neg_freq = |k: usize| -> usize {
        let (mut flat, mut out, mut stride) = (k, 0, 1);
        for &n in ns.iter().rev() {
            out += ((n - flat % n) % n) * stride;
            flat /= n;
            stride *= n;
        }
        out
    };
    let r = rest as i32;
    let d = var_of.len();
    let (mut i1, mut i2) = (Vec::with_capacity(2 * d), Vec::with_capacity(2 * d));
    // (first row, second row, second negated) for the a, then the b batch.
    for b_part in [false, true] {
        for &(k, imag) in var_of {
            let nk = neg_freq(k);
            let (first, second, negate) = match (b_part, imag) {
                (false, false) => (row_of(k, false), row_of(nk, false), false),
                (false, true) => (row_of(k, true), row_of(nk, true), true),
                (true, false) => (row_of(k, true), row_of(nk, true), false),
                (true, true) => (row_of(nk, false), row_of(k, false), true),
            };
            i1.push(first);
            i2.push(if negate { r + second } else { second });
        }
    }
    let neg = g.neg(z);
    let src = g.concat_(vec![z, neg], 0); // [2·rest, h]
    let i1 = index_const(g, &i1);
    let i2 = index_const(g, &i2);
    let a = g.gather_(src, i1, 0);
    let b = g.gather_(src, i2, 0);
    let sum = g.add(a, b); // [2d, h]: (batch half, variable; column)
    let h = g.shape(z).dim(1).unwrap_static() as i64;
    let sum = g.reshape_(sum, vec![2, d as i64, h]);
    let sum = g.transpose_(sum, vec![1, 0, 2]);
    g.reshape_(sum, vec![d as i64, 2 * h]) // [d, 2h]
}

/// Two-axis DFT with no rank-≥3 transposes (slow on some CPU backends).
/// Along axis 2, `Y = f·[C₂ | −S₂]` gives `(Re, Im)` and
/// `Y′ = f·[−S₂ | −C₂]` gives `(Im, −Re)`; along axis 1,
/// `(a + ib)e^{−iθ} = (a cos θ + b sin θ) + i(b cos θ − a sin θ)` is then
/// one batched left product `Z = [C₁ | S₁] · [Y; Y′]`.
fn dft_2d(g: &mut Graph, f: NodeId, p: &GridPlan, ctx: Ctx) -> (NodeId, Vec<i32>) {
    let (n1, n2) = (p.ns[0], p.ns[1]);
    let b = ctx.batch;
    let trig = |n: usize, k: usize, t: usize| {
        let th = TAU * ((k * t) % n) as f64 / n as f64;
        (th.cos(), th.sin())
    };
    // Right factors [n2, 2·n2]: columns (re/im, k2).
    let (mut y, mut yp) = (vec![0.0; n2 * 2 * n2], vec![0.0; n2 * 2 * n2]);
    for t in 0..n2 {
        for k in 0..n2 {
            let (c, s) = trig(n2, k, t);
            y[t * 2 * n2 + k] = c;
            y[t * 2 * n2 + n2 + k] = -s;
            yp[t * 2 * n2 + k] = -s;
            yp[t * 2 * n2 + n2 + k] = -c;
        }
    }
    // Left factor [n1, 2·n1] = [C₁ | S₁], tiled over the batch.
    let mut left = vec![0.0; n1 * 2 * n1];
    for k in 0..n1 {
        for t in 0..n1 {
            let (c, s) = trig(n1, k, t);
            left[k * 2 * n1 + t] = c;
            left[k * 2 * n1 + n1 + t] = s;
        }
    }
    let left: Vec<f64> = std::iter::repeat_n(left, b).flatten().collect();
    let rows_in = g.reshape_(f, vec![(b * n1) as i64, n2 as i64]);
    let my = float_const(g, &y, &[n2, 2 * n2], ctx.dtype);
    let myp = float_const(g, &yp, &[n2, 2 * n2], ctx.dtype);
    let y = g.mm(rows_in, my);
    let yp = g.mm(rows_in, myp);
    let y = g.reshape_(y, vec![b as i64, n1 as i64, (2 * n2) as i64]);
    let yp = g.reshape_(yp, vec![b as i64, n1 as i64, (2 * n2) as i64]);
    let stacked = g.concat_(vec![y, yp], 1); // [B, 2·n1, 2·n2]
    let left = float_const(g, &left, &[b, n1, 2 * n1], ctx.dtype);
    let z = g.mm(left, stacked); // [B, n1, 2·n2]: (k1; re/im, k2)
    let z = g.reshape_(z, vec![b as i64, (n1 * 2 * n2) as i64]);
    let zt = g.transpose_(z, vec![1, 0]);
    let rows = p
        .var_of
        .iter()
        .map(|&(k, imag)| ((k / n2) * 2 * n2 + usize::from(imag) * n2 + k % n2) as i32)
        .collect();
    (zt, rows)
}

/// `f [B, n_a·n_b]` through the [`TwoStage`] matrices → `[c·r, B]`.
fn two_stage(g: &mut Graph, f: NodeId, t: &TwoStage, ctx: Ctx) -> (NodeId, Vec<i32>) {
    let b = ctx.batch;
    let rows = g.reshape_(f, vec![(b * t.n_a) as i64, t.n_b as i64]);
    let m1 = float_const(g, &t.m1, &[t.n_b, t.c], ctx.dtype);
    let y = g.mm(rows, m1); // [B·n_a, c]
    let y = g.reshape_(y, vec![b as i64, t.n_a as i64, t.c as i64]);
    let y = g.transpose_(y, vec![2, 1, 0]); // [c, n_a, B]
    // m2 per c transposed, so the product lands as [c, r, B] (one Transpose,
    // not one either side of the batched product).
    let mut m2t = vec![0.0; t.c * t.r * t.n_a];
    for c in 0..t.c {
        for a in 0..t.n_a {
            for r in 0..t.r {
                m2t[(c * t.r + r) * t.n_a + a] = t.m2[(c * t.n_a + a) * t.r + r];
            }
        }
    }
    let m2t = float_const(g, &m2t, &[t.c, t.r, t.n_a], ctx.dtype);
    let z = g.mm(m2t, y); // [c, r, B]
    let z = g.reshape_(z, vec![(t.c * t.r) as i64, b as i64]);
    (z, t.var_rows.iter().map(|&r| r as i32).collect())
}
