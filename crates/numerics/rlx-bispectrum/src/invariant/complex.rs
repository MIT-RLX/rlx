// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Complex Fourier coefficients as linear forms in the real variables, the
//! real monomials of `a·b·conj(c)` (host tables), and the graph-side complex
//! product stage of the abelian bispectra.

use rlx_ir::infer::GraphExt;
use rlx_ir::{Graph, NodeId};

use super::Term;
use super::emit::{Ctx, float_const, index_const};

/// One real component of a complex Fourier coefficient: `scale · x[var]`.
pub(crate) type Comp = Option<(u32, f64)>;

/// A complex Fourier coefficient as a linear form in `x`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CLin {
    pub re: Comp,
    pub im: Comp,
}

fn mono(out: &mut Vec<Term>, sign: f64, a: Comp, b: Comp, c: Comp) {
    if let (Some((ia, sa)), Some((ib, sb)), Some((ic, sc))) = (a, b, c) {
        out.push(Term {
            idx: [ia, ib, ic],
            coef: sign * sa * sb * sc,
        });
    }
}

/// Real and imaginary monomials of `a · b · conj(c)`.
pub(crate) fn triple_conj(a: CLin, b: CLin, c: CLin) -> (Vec<Term>, Vec<Term>) {
    let mut re = Vec::with_capacity(4);
    let mut im = Vec::with_capacity(4);
    // Re(ab c̄) = Re(ab)Re(c) + Im(ab)Im(c)
    mono(&mut re, 1.0, a.re, b.re, c.re);
    mono(&mut re, -1.0, a.im, b.im, c.re);
    mono(&mut re, 1.0, a.re, b.im, c.im);
    mono(&mut re, 1.0, a.im, b.re, c.im);
    // Im(ab c̄) = Im(ab)Re(c) − Re(ab)Im(c)
    mono(&mut im, 1.0, a.re, b.im, c.re);
    mono(&mut im, 1.0, a.im, b.re, c.re);
    mono(&mut im, -1.0, a.re, b.re, c.im);
    mono(&mut im, 1.0, a.im, b.im, c.im);
    (re, im)
}

/// Lay complex outputs out as `[re_0 … re_{m-1}, im_0 … im_{m-1}]` (the
/// 2N real-block convention of `Op::Fft`).
pub(crate) fn real_block(pairs: Vec<(Vec<Term>, Vec<Term>)>) -> Vec<Vec<Term>> {
    let (re, im): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
    re.into_iter().chain(im).collect()
}

/// `[B, 2n]` real-block `a·b·conj(c)` per triple, reading the variables from
/// `spec` (row `var_rows[v]` holds variable `v`, or row `v` when `None`).
///
/// Each complex product is one stacked multiply and a half-sum:
/// `a·b = [ar; ar; ai; ai]⊙[br; bi; −bi; br]`, whose top half plus bottom half
/// is `[ab_re; ab_im]`; then `ab·conj(c) = [ab_re; ab_im; ab_im; ab_re]⊙
/// [cr; cr; ci; −ci]` likewise gives `[Re; Im]`. ~14 graph ops at any size
/// (launch-bound GPUs), O(n·B) traffic (bandwidth-bound CPUs), and no
/// reductions (slow on some backends).
pub(crate) fn complex_triples(
    g: &mut Graph,
    spec: NodeId,
    var_rows: Option<&[i32]>,
    triples: &[[CLin; 3]],
    ctx: Ctx,
) -> NodeId {
    debug_assert!(
        triples
            .iter()
            .flatten()
            .flat_map(|c| [c.re, c.im])
            .all(|c| c.is_none_or(|(_, s)| s.abs() == 1.0)),
        "complex triple components must have unit scale"
    );
    // Source rows [spec; −spec; 0]: a component `s·x[v]` (s = ±1) is
    // `row(v)` or `R + row(v)`, a missing one is row `2R` — signs cost no
    // multiplies.
    let r_rows = g.shape(spec).dim(0).unwrap_static();
    let neg = g.neg(spec);
    let zero = float_const(g, &vec![0.0; ctx.batch], &[1, ctx.batch], ctx.dtype);
    let src = g.concat_(vec![spec, neg, zero], 0);

    let n = triples.len();
    let at = |v: u32| var_rows.map_or(v as usize, |r| r[v as usize] as usize);
    let row = |c: Comp| -> i32 {
        match c {
            None => (2 * r_rows) as i32,
            Some((v, s)) if s > 0.0 => at(v) as i32,
            Some((v, _)) => (r_rows + at(v)) as i32,
        }
    };
    let flip = |c: Comp| c.map(|(v, s)| (v, -s));
    let col = |pick: &dyn Fn(&[CLin; 3]) -> Comp| -> Vec<i32> {
        triples.iter().map(|t| row(pick(t))).collect()
    };
    let cat = |parts: [Vec<i32>; 4]| -> Vec<i32> { parts.into_iter().flatten().collect() };
    // lsrc[l] ⊙ src[r] over 4n rows, then top 2n + bottom 2n.
    let half_sum = |g: &mut Graph, lsrc: NodeId, l: &[i32], r: &[i32]| {
        let li = index_const(g, l);
        let ri = index_const(g, r);
        let lg = g.gather_(lsrc, li, 0);
        let rg = g.gather_(src, ri, 0);
        let p = g.mul(lg, rg); // [4n, B]
        let top = g.narrow_(p, 0, 0, 2 * n);
        let bottom = g.narrow_(p, 0, 2 * n, 2 * n);
        g.add(top, bottom) // [2n, B]
    };

    // a·b = [ar·br + ai·(−bi); ar·bi + ai·br].
    let ab = half_sum(
        g,
        src,
        &cat([
            col(&|t| t[0].re),
            col(&|t| t[0].re),
            col(&|t| t[0].im),
            col(&|t| t[0].im),
        ]),
        &cat([
            col(&|t| t[1].re),
            col(&|t| t[1].im),
            col(&|t| flip(t[1].im)),
            col(&|t| t[1].re),
        ]),
    );
    // ab·conj(c) = [ab_re·cr + ab_im·ci; ab_im·cr − ab_re·ci], `ab` rows read
    // from `ab` itself.
    let ni = n as i32;
    let ab_rows: Vec<i32> = (0..ni)
        .chain(ni..2 * ni)
        .chain(ni..2 * ni)
        .chain(0..ni)
        .collect();
    let out = half_sum(
        g,
        ab,
        &ab_rows,
        &cat([
            col(&|t| t[2].re),
            col(&|t| t[2].re),
            col(&|t| t[2].im),
            col(&|t| flip(t[2].im)),
        ]),
    ); // [Re; Im]
    g.transpose_(out, vec![1, 0])
}
