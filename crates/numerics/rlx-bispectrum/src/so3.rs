// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SO(3) acting on the 2-sphere.
//!
//! A real signal on an `nlat × nlon` equiangular grid (poles included,
//! `θ_k = πk/(nlat−1)`, `φ_j = 2πj/nlon`) is analysed into orthonormal
//! spherical-harmonic coefficients `F_l^m` (Condon–Shortley phase), exactly
//! as `torch_harmonics.RealSHT(grid="equiangular", norm="ortho")`:
//! longitudinal DFT, then Clenshaw–Curtis quadrature against `P̄_l^m`. Then
//!
//! - bispectral entries `β_{l1,l2,l} = Σ ⟨l1 m1; l2 m2 | l m⟩ F_{l1}^{m1} F_{l2}^{m2} conj(F_l^m)`
//! - CG power entries `P_{l1,l2,l} = Σ_m |Σ ⟨l1 m1; l2 m2 | l m⟩ F_{l1}^{m1} F_{l2}^{m2}|²`.
//!
//! The selective set (`selective = true`) is the Θ(L²) augmented invariant
//! of the `bispectrum` library — bispectral entries chosen degree by degree
//! for a linear bootstrap, then CG power entries. It is generically locally
//! complete for `lmax ≥ 4` (real Jacobian rank `(L+1)² − 3`); global orbit
//! separation is conjectural. `selective = false` gives all O(L³) bispectral
//! entries.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use crate::invariant::plan::{FourierPlan, TwoStage};
use crate::invariant::{CLin, Comp, Contraction, Output, PolyInvariant, Term2};
use crate::wigner::Wigner;
use crate::{Bispectrum, BispectrumError};

/// Bispectrum of SO(3) on S². Input `[B, nlat·nlon]` (row-major, row =
/// latitude from the north pole), output `[B, 2·output_size]` real-block
/// complex: bispectral entries then CG power entries (the latter real, with
/// zero imaginary part). On real signals each bispectral entry is real for
/// even `l1+l2+l` and imaginary for odd.
#[derive(Clone, Debug)]
pub struct So3OnS2 {
    lmax: usize,
    nlat: usize,
    nlon: usize,
    selective: bool,
    index_map: Vec<(usize, usize, usize)>,
    power_map: Vec<(usize, usize, usize)>,
    inv: PolyInvariant,
}

impl So3OnS2 {
    pub fn new(
        lmax: usize,
        nlat: usize,
        nlon: usize,
        selective: bool,
    ) -> Result<Self, BispectrumError> {
        if nlat < 2 || nlon < 1 {
            return Err(BispectrumError::Invalid(format!(
                "grid must have nlat ≥ 2 and nlon ≥ 1, got {nlat}×{nlon}"
            )));
        }
        let (index_map, power_map) = if selective {
            (selective_index_map(lmax), cg_power_index_map(lmax))
        } else {
            (full_index_map(lmax), Vec::new())
        };
        let d = (lmax + 1) * (lmax + 1);
        let w = Wigner::new(lmax);
        let f = |l: usize, m: i64| sh_coeff(l, m);

        // Shared rows y_m = Σ_{m1} ⟨l1 m1; l2 m−m1 | l m⟩ F_{l1}^{m1} F_{l2}^{m−m1}
        // (re, im) for m ≥ 0, one pair per (l1, l2, l, m), shared by both entry
        // kinds. Real signals need no m < 0 rows: CG symmetry and
        // F^{−m} = (−1)^m conj(F^m) give y_{−m} = (−1)^{l1+l2−l+m} conj(y_m).
        let mut rows: Vec<Vec<Term2>> = Vec::new();
        let mut row_of: HashMap<(usize, usize, usize, i64), (u32, u32)> = HashMap::new();
        // ((re row, sign), (im row, sign)) of y_m.
        let mut y = |l1: usize, l2: usize, l: usize, m: i64| -> ((u32, f64), (u32, f64)) {
            let (yr, yi) = *row_of.entry((l1, l2, l, m.abs())).or_insert_with(|| {
                let (mut yr, mut yi) = (Vec::new(), Vec::new());
                for (m1, m2, c) in couplings(&w, l1, l2, l, m.abs()) {
                    let (r, i) = pair_prod(f(l1, m1), f(l2, m2));
                    yr.extend(r.into_iter().map(|t| Term2 {
                        idx: t.idx,
                        coef: c * t.coef,
                    }));
                    yi.extend(i.into_iter().map(|t| Term2 {
                        idx: t.idx,
                        coef: c * t.coef,
                    }));
                }
                rows.push(yr);
                rows.push(yi);
                ((rows.len() - 2) as u32, (rows.len() - 1) as u32)
            });
            if m >= 0 {
                ((yr, 1.0), (yi, 1.0))
            } else {
                let s = if (l1 + l2 + l) as i64 % 2 == m.rem_euclid(2) {
                    1.0
                } else {
                    -1.0
                };
                ((yr, s), (yi, -s))
            }
        };

        let mut re = Vec::with_capacity(index_map.len() + power_map.len());
        let mut im = Vec::with_capacity(index_map.len() + power_map.len());
        for &(l1, l2, l) in &index_map {
            // β = Σ_m y_m conj(F_l^m):  Re = Σ yr·cr + yi·ci,  Im = Σ yi·cr − yr·ci.
            let (mut cr, mut ci) = (Vec::new(), Vec::new());
            for m in -(l as i64)..=l as i64 {
                let ((yr, sr), (yi, si)) = y(l1, l2, l, m);
                let c = f(l, m);
                if let Some((v, s)) = c.re {
                    cr.push(Contraction {
                        row: yr,
                        var: v,
                        coef: sr * s,
                    });
                    ci.push(Contraction {
                        row: yi,
                        var: v,
                        coef: si * s,
                    });
                }
                if let Some((v, s)) = c.im {
                    cr.push(Contraction {
                        row: yi,
                        var: v,
                        coef: si * s,
                    });
                    ci.push(Contraction {
                        row: yr,
                        var: v,
                        coef: -sr * s,
                    });
                }
            }
            re.push(Output::Contract(cr));
            im.push(Output::Contract(ci));
        }
        for &(l1, l2, l) in &power_map {
            // |y_{−m}| = |y_m|: each m > 0 row pair counts twice.
            let mut ids = Vec::new();
            for m in -(l as i64)..=l as i64 {
                let ((yr, _), (yi, _)) = y(l1, l2, l, m);
                ids.extend([yr, yi]);
            }
            re.push(Output::SumSquares(ids));
            im.push(Output::Cubic(Vec::new()));
        }
        re.extend(im);
        let sht = FourierPlan::TwoStage(sht_stages(lmax, nlat, nlon));
        let inv = PolyInvariant::from_plan(nlat * nlon, d, sht, rows, re)?;
        Ok(Self {
            lmax,
            nlat,
            nlon,
            selective,
            index_map,
            power_map,
            inv,
        })
    }

    pub fn lmax(&self) -> usize {
        self.lmax
    }

    /// `(nlat, nlon)`.
    pub fn grid(&self) -> (usize, usize) {
        (self.nlat, self.nlon)
    }

    pub fn selective(&self) -> bool {
        self.selective
    }

    /// `(l1, l2, l)` of each bispectral entry, in output order.
    pub fn index_map(&self) -> &[(usize, usize, usize)] {
        &self.index_map
    }

    /// `(l1, l2, l)` of each CG power entry (after the bispectral entries).
    pub fn cg_power_map(&self) -> &[(usize, usize, usize)] {
        &self.power_map
    }

    /// Evaluate the band-limited function with coefficients `coeffs` at
    /// colatitude `theta`, longitude `phi`. `coeffs` uses the Fourier
    /// variable layout of [`PolyInvariant::fourier_eval`]: per degree `l`,
    /// `F_l^0`, then `Re F_l^m, Im F_l^m` for `m = 1 … l` (`(L+1)²` values).
    pub fn synthesize_at(&self, coeffs: &[f64], theta: f64, phi: f64) -> f64 {
        assert_eq!(coeffs.len(), (self.lmax + 1) * (self.lmax + 1));
        let p = legendre(self.lmax + 1, theta.cos());
        let mut f = 0.0;
        for l in 0..=self.lmax {
            let b = var_base(l) as usize;
            f += coeffs[b] * p[0][l];
            for m in 1..=l {
                let (re, im) = (coeffs[b + 2 * m - 1], coeffs[b + 2 * m]);
                let a = m as f64 * phi;
                f += 2.0 * (re * a.cos() - im * a.sin()) * p[m][l];
            }
        }
        f
    }
}

impl Bispectrum for So3OnS2 {
    fn invariant(&self) -> &PolyInvariant {
        &self.inv
    }
    fn is_complex(&self) -> bool {
        true
    }
}

/// Nonzero `(m1, m2, ⟨l1 m1; l2 m2 | l m⟩)` with `m1 + m2 = m`.
fn couplings(w: &Wigner, l1: usize, l2: usize, l: usize, m: i64) -> Vec<(i64, i64, f64)> {
    let (l1, l2) = (l1 as i64, l2 as i64);
    ((-l1).max(m - l2)..=l1.min(m + l2))
        .filter_map(|m1| {
            let c = w.cg(l1, m1, l2, m - m1, l as i64, m);
            (c != 0.0).then_some((m1, m - m1, c))
        })
        .collect()
}

/// Variable layout: per degree `l`, `F_l^0` (one real variable), then
/// `(Re F_l^m, Im F_l^m)` for `m = 1 … l` — `(L+1)²` in total.
fn var_base(l: usize) -> u32 {
    (l * l) as u32
}

/// `F_l^m` as a linear form, using `F_l^{−m} = (−1)^m conj(F_l^m)`.
fn sh_coeff(l: usize, m: i64) -> CLin {
    let base = var_base(l);
    let am = m.unsigned_abs() as u32;
    if am == 0 {
        return CLin {
            re: Some((base, 1.0)),
            im: None,
        };
    }
    let (vr, vi) = (base + 2 * am - 1, base + 2 * am);
    if m > 0 {
        CLin {
            re: Some((vr, 1.0)),
            im: Some((vi, 1.0)),
        }
    } else {
        let s = if am.is_multiple_of(2) { 1.0 } else { -1.0 };
        CLin {
            re: Some((vr, s)),
            im: Some((vi, -s)),
        }
    }
}

fn pmono(out: &mut Vec<Term2>, sign: f64, a: Comp, b: Comp) {
    if let (Some((ia, sa)), Some((ib, sb))) = (a, b) {
        out.push(Term2 {
            idx: [ia, ib],
            coef: sign * sa * sb,
        });
    }
}

/// Real and imaginary monomials of `a · b`.
fn pair_prod(a: CLin, b: CLin) -> (Vec<Term2>, Vec<Term2>) {
    let (mut re, mut im) = (Vec::with_capacity(2), Vec::with_capacity(2));
    pmono(&mut re, 1.0, a.re, b.re);
    pmono(&mut re, -1.0, a.im, b.im);
    pmono(&mut im, 1.0, a.re, b.im);
    pmono(&mut im, 1.0, a.im, b.re);
    (re, im)
}

/// Orthonormal associated Legendre values `P̄[m][l](x)` with the
/// Condon–Shortley phase, for `m, l < n` — the `torch_harmonics.legpoly`
/// recurrence (`norm="ortho"`).
pub(crate) fn legendre(n: usize, x: f64) -> Vec<Vec<f64>> {
    let mut v = vec![vec![0.0; n]; n];
    v[0][0] = 1.0 / (4.0 * PI).sqrt();
    for l in 1..n {
        let lf = l as f64;
        v[l - 1][l] = (2.0 * lf + 1.0).sqrt() * x * v[l - 1][l - 1];
        v[l][l] = ((2.0 * lf + 1.0) * (1.0 + x) * (1.0 - x) / 2.0 / lf).sqrt() * v[l - 1][l - 1];
    }
    for l in 2..n {
        let lf = l as f64;
        for m in 0..l - 1 {
            let mf = m as f64;
            let a = ((2.0 * lf - 1.0) / (lf - mf) * (2.0 * lf + 1.0) / (lf + mf)).sqrt();
            let b = ((lf + mf - 1.0) / (lf - mf) * (2.0 * lf + 1.0) / (2.0 * lf - 3.0)
                * (lf - mf - 1.0)
                / (lf + mf))
                .sqrt();
            v[m][l] = a * x * v[m][l - 1] - b * v[m][l - 2];
        }
    }
    for (m, row) in v.iter_mut().enumerate() {
        if m % 2 == 1 {
            row.iter_mut().for_each(|p| *p = -*p);
        }
    }
    v
}

/// Equiangular colatitudes (north pole first) and Clenshaw–Curtis weights on
/// `cos θ ∈ [−1, 1]`.
pub(crate) fn equiangular_grid(nlat: usize) -> (Vec<f64>, Vec<f64>) {
    let n1 = nlat - 1;
    let theta: Vec<f64> = (0..nlat).map(|k| PI * k as f64 / n1 as f64).collect();
    let weights = if nlat == 2 {
        vec![1.0, 1.0]
    } else {
        (0..nlat)
            .map(|k| {
                let c = if k == 0 || k == n1 { 1.0 } else { 2.0 };
                let s: f64 = (1..=n1 / 2)
                    .map(|j| {
                        let b = if 2 * j == n1 { 1.0 } else { 2.0 };
                        let jf = j as f64;
                        b / (4.0 * jf * jf - 1.0) * (2.0 * PI * jf * k as f64 / n1 as f64).cos()
                    })
                    .sum();
                c / n1 as f64 * (1.0 - s)
            })
            .collect()
    };
    (theta, weights)
}

/// The analysis `F_l^m = 2π Σ_k w_k P̄_l^m(cos θ_k) · (1/nlon) Σ_j f_kj e^{−2πi mj/nlon}`
/// as two stages: longitude DFT `M1 [nlon, 2(L+1)]` (columns `(m, re/im)`;
/// orders above the Nyquist limit `m > nlon/2` are zero, as in the
/// zero-padded `rfft`), then per column the quadrature-weighted Legendre
/// table `M2 [2(L+1), nlat, L+1]` (`2π w_k P̄_l^m(cos θ_k)`, zero for `l < m`).
fn sht_stages(lmax: usize, nlat: usize, nlon: usize) -> TwoStage {
    let (c, r) = (2 * (lmax + 1), lmax + 1);
    let mut m1 = vec![0.0; nlon * c];
    for j in 0..nlon {
        for m in 0..=lmax.min(nlon / 2) {
            let ang = 2.0 * PI * ((m * j) % nlon) as f64 / nlon as f64;
            m1[j * c + 2 * m] = ang.cos() / nlon as f64;
            m1[j * c + 2 * m + 1] = -ang.sin() / nlon as f64;
        }
    }
    let (theta, wq) = equiangular_grid(nlat);
    let mut m2 = vec![0.0; c * nlat * r];
    for (k, th) in theta.iter().enumerate() {
        let p = legendre(lmax + 1, th.cos());
        for m in 0..=lmax {
            for l in m..=lmax {
                let v = 2.0 * PI * wq[k] * p[m][l];
                for ri in 0..2 {
                    m2[((2 * m + ri) * nlat + k) * r + l] = v;
                }
            }
        }
    }
    let mut var_rows = vec![0u32; (lmax + 1) * (lmax + 1)];
    for l in 0..=lmax {
        let b = var_base(l) as usize;
        var_rows[b] = l as u32; // column (0, re)
        for m in 1..=l {
            var_rows[b + 2 * m - 1] = ((2 * m) * r + l) as u32;
            var_rows[b + 2 * m] = ((2 * m + 1) * r + l) as u32;
        }
    }
    TwoStage {
        n_a: nlat,
        n_b: nlon,
        c,
        r,
        m1,
        m2,
        var_rows,
    }
}

/// All `(l1, l2, l)` with `l1 ≤ l2 ≤ lmax`, `|l1 − l2| ≤ l ≤ min(l1 + l2, lmax)`.
fn full_index_map(lmax: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    for l1 in 0..=lmax {
        for l2 in l1..=lmax {
            for l in l2 - l1..=(l1 + l2).min(lmax) {
                out.push((l1, l2, l));
            }
        }
    }
    out
}

/// `β_{l1,l2,l}` vanishes on every real signal: odd parity with a repeated
/// degree (a permutation of an `(l, l, odd)` entry).
fn identically_zero(l1: usize, l2: usize, l: usize) -> bool {
    let odd = (l1 + l2 + l) % 2 == 1;
    let repeated = l1 == l2 || l2 == l || l1 == l;
    odd && repeated
}

fn small_linear_block(lt: usize) -> Vec<(usize, usize, usize)> {
    match lt {
        4 => vec![
            (1, 3, 4),
            (2, 2, 4),
            (2, 3, 4),
            (3, 3, 4),
            (1, 4, 3),
            (2, 4, 2),
            (3, 4, 1),
            (2, 4, 3),
            (3, 4, 2),
            (3, 4, 3),
        ],
        5 => vec![
            (1, 4, 5),
            (2, 3, 5),
            (2, 4, 5),
            (3, 4, 5),
            (1, 5, 4),
            (2, 5, 3),
            (3, 5, 2),
            (4, 5, 1),
            (2, 5, 4),
            (3, 5, 4),
            (4, 5, 4),
        ],
        6 => vec![
            (1, 5, 6),
            (2, 4, 6),
            (3, 3, 6),
            (3, 4, 6),
            (1, 6, 5),
            (2, 6, 4),
            (3, 6, 3),
            (4, 6, 2),
            (5, 6, 1),
            (2, 6, 5),
            (3, 6, 5),
            (4, 6, 5),
            (5, 6, 5),
        ],
        7 => vec![
            (1, 6, 7),
            (2, 5, 7),
            (3, 4, 7),
            (4, 5, 7),
            (1, 7, 6),
            (2, 7, 5),
            (3, 7, 4),
            (4, 7, 3),
            (5, 7, 2),
            (6, 7, 1),
            (2, 7, 6),
            (3, 7, 6),
            (4, 7, 6),
            (5, 7, 6),
            (6, 7, 6),
        ],
        _ => unreachable!("explicit blocks cover degrees 4–7"),
    }
}

/// Chain rows `(a, b, ℓ)` over `1 ≤ a ≤ b ≤ ℓ−1`, `a + b ≥ ℓ`, ordered by
/// `a + b` then `a`, at most `2ℓ + 1`.
fn distinct_pair_block(lt: usize) -> Vec<(usize, usize, usize)> {
    let budget = 2 * lt + 1;
    let mut block = Vec::new();
    for s in lt..2 * lt - 1 {
        for a in 1.max(s - (lt - 1))..=s / 2 {
            let b = s - a;
            if identically_zero(a, b, lt) {
                continue;
            }
            block.push((a, b, lt));
            if block.len() == budget {
                return block;
            }
        }
    }
    block
}

/// The Θ(L²) selective bispectral index map, built degree by degree (see
/// `bispectrum.so3_on_s2._build_selective_index_map`).
fn selective_index_map(lmax: usize) -> Vec<(usize, usize, usize)> {
    let mut index_map = Vec::new();
    for lt in 0..=lmax {
        if lt == 0 {
            index_map.push((0, 0, 0));
            continue;
        }
        let budget = if lt == 4 { 10 } else { 2 * lt + 1 };
        let mut candidates = Vec::new();
        if (4..=7).contains(&lt) {
            candidates.extend(small_linear_block(lt));
        } else if lt >= 8 {
            candidates.extend(distinct_pair_block(lt));
        } else {
            let (mut chain_mixed, mut chain_self) = (Vec::new(), Vec::new());
            for l2 in (0..lt).rev() {
                for l1 in (0..=l2.min(lt - 1)).rev() {
                    if l1 + l2 >= lt && l2 - l1 <= lt {
                        if l1 < l2 {
                            chain_mixed.push((l1, l2, lt));
                        } else {
                            chain_self.push((l1, l2, lt));
                        }
                    }
                }
            }
            let mut cross_by_l1: Vec<(usize, Vec<(usize, usize, usize)>)> = Vec::new();
            if lt != 2 {
                for l1 in (1..lt).rev() {
                    let lo = lt - l1;
                    let hi = (lt - 1).min(l1 + lt);
                    let entries: Vec<_> = (lo..=hi).rev().map(|lv| (l1, lt, lv)).collect();
                    if !entries.is_empty() {
                        cross_by_l1.push((l1, entries));
                    }
                }
            }
            // Round-robin over l1 (descending), one entry per round.
            let mut cross_all = Vec::new();
            let mut round = 0;
            let mut active: Vec<usize> = (0..cross_by_l1.len()).collect();
            while !active.is_empty() {
                let mut next = Vec::new();
                for &i in &active {
                    let es = &cross_by_l1[i].1;
                    if round < es.len() {
                        cross_all.push(es[round]);
                    }
                    if round + 1 < es.len() {
                        next.push(i);
                    }
                }
                active = next;
                round += 1;
            }
            candidates.extend(chain_mixed);
            candidates.extend(cross_all);
            candidates.extend(chain_self);
        }
        candidates.push((0, lt, lt));
        for lv in (2..lt).rev() {
            if lv.is_multiple_of(2) {
                candidates.push((lt, lt, lv));
            }
        }
        if lt == 2 {
            candidates.push((2, 2, 2));
        }
        let mut seen = HashSet::new();
        let mut selected = Vec::new();
        for e in candidates {
            if !seen.contains(&e) && !identically_zero(e.0, e.1, e.2) {
                seen.insert(e);
                selected.push(e);
                if selected.len() == budget {
                    break;
                }
            }
        }
        if lt >= 3 {
            for lsc in (2..=lt).step_by(2) {
                let e = (lt, lt, lsc);
                if seen.insert(e) {
                    selected.push(e);
                }
            }
        }
        index_map.extend(selected);
    }
    index_map
}

/// CG power augmentation entries `P_{l1,l2,l}` (see
/// `bispectrum.so3_on_s2._build_cg_power_index_map`).
fn cg_power_index_map(lmax: usize) -> Vec<(usize, usize, usize)> {
    if lmax < 2 {
        return Vec::new();
    }
    let mut e = Vec::new();
    for l2 in 2..=lmax {
        let (lo_min, lo_max) = (l2 - 1, (l2 + 1).min(lmax));
        e.push((1, l2, lo_min));
        if l2 >= 4 && lo_min < lo_max {
            e.push((1, l2, lo_min + 1));
        }
    }
    for l2 in 3..=lmax {
        let (lo_min, lo_max) = (l2 - 2, (l2 + 2).min(lmax));
        e.push((2, l2, lo_min));
        if lo_min < lo_max {
            e.push((2, l2, lo_min + 1));
        }
    }
    if lmax >= 3 {
        e.push((3, 3, 2));
    }
    for l2 in 4..=lmax {
        let (lo_min, lo_max) = (l2 - 3, (l2 + 3).min(lmax));
        e.push((3, l2, lo_min));
        if l2 % 2 == 1 && l2 >= 5 {
            if lo_min < lo_max {
                e.push((3, l2, lo_min + 1));
            }
            if lo_min + 2 <= lo_max {
                e.push((3, l2, lo_min + 2));
            }
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_counts_match_library() {
        // bispectrum 0.5: (bispectral, CG power) = (35, 17) at lmax 5,
        // (344, 82) at lmax 16 (426 total, the benchmark table); full = 69 at 5.
        assert_eq!(selective_index_map(5).len(), 35);
        assert_eq!(cg_power_index_map(5).len(), 17);
        assert_eq!(selective_index_map(16).len(), 344);
        assert_eq!(cg_power_index_map(16).len(), 82);
        assert_eq!(full_index_map(5).len(), 69);
    }
}
