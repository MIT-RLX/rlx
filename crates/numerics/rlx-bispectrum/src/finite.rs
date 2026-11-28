// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bispectra of finite groups with real orthogonal irreps, acting on
//! themselves (signals `f: G → ℝ`, one value per element).
//!
//! Fourier transform `F(ρ) = Σ_g f(g) ρ(g)` (left convention: under
//! `(T_h f)(g) = f(h⁻¹g)`, `F(ρ) ↦ ρ(h) F(ρ)`), and
//!
//! `β_{ρi,ρj} = C (⊕_k F(ρ_k))ᵀ Cᵀ (F(ρi) ⊗ F(ρj))`
//!
//! with `C` the Clebsch–Gordan change of basis
//! `Cᵀ (ρi ⊗ ρj)(g) C = ⊕_k ρ_k(g)`. `C` is derived here generically:
//! multiplicities from characters, intertwiners from the projection
//! operators `E_k^{a0} = (d_k/|G|) Σ_g ρ_k(g⁻¹)_{0a} (ρi ⊗ ρj)(g)` (Serre,
//! ch. 2), each verified on every group element. When every multiplicity is
//! one (all the groups shipped here), `C (⊕F)ᵀ Cᵀ` does not depend on the
//! intertwiner sign choices, so the output is a function of the irreps alone.

use crate::invariant::{PolyInvariant, Term};
use crate::linalg::{eye, kron, lstsq, matmul, max_abs_diff, norm, solve, sqrt_psd, transpose};
use crate::{Bispectrum, BispectrumError};

/// A real orthogonal irreducible representation, `mats` row-major
/// `[|G|, dim, dim]`.
#[derive(Clone, Debug)]
pub struct Irrep {
    pub dim: usize,
    pub mats: Vec<f64>,
}

impl Irrep {
    fn at(&self, g: usize) -> &[f64] {
        let s = self.dim * self.dim;
        &self.mats[g * s..(g + 1) * s]
    }

    fn character(&self, g: usize) -> f64 {
        let m = self.at(g);
        (0..self.dim).map(|i| m[i * self.dim + i]).sum()
    }
}

/// A finite group given by its Cayley table and a complete set of real
/// orthogonal irreps.
#[derive(Clone, Debug)]
pub struct FiniteGroup {
    order: usize,
    cayley: Vec<usize>,
    inverse: Vec<usize>,
    irreps: Vec<Irrep>,
}

impl FiniteGroup {
    /// `cayley[i·|G| + j]` is the index of `g_i g_j`. Every irrep is checked
    /// to be an orthogonal homomorphism, and `Σ dim² = |G|` (completeness).
    pub fn new(
        order: usize,
        cayley: Vec<usize>,
        irreps: Vec<Irrep>,
    ) -> Result<Self, BispectrumError> {
        if cayley.len() != order * order || cayley.iter().any(|&v| v >= order) {
            return Err(BispectrumError::Invalid("malformed Cayley table".into()));
        }
        let identity = (0..order)
            .find(|&e| (0..order).all(|g| cayley[e * order + g] == g && cayley[g * order + e] == g))
            .ok_or_else(|| BispectrumError::Invalid("Cayley table has no identity".into()))?;
        let mut inverse = vec![usize::MAX; order];
        for g in 0..order {
            inverse[g] = (0..order)
                .find(|&h| cayley[g * order + h] == identity)
                .ok_or_else(|| BispectrumError::Invalid(format!("element {g} has no inverse")))?;
        }
        let total: usize = irreps.iter().map(|r| r.dim * r.dim).sum();
        if total != order {
            return Err(BispectrumError::Invalid(format!(
                "irreps are incomplete: Σ dim² = {total}, |G| = {order}"
            )));
        }
        for (ri, r) in irreps.iter().enumerate() {
            let d = r.dim;
            if r.mats.len() != order * d * d {
                return Err(BispectrumError::Invalid(format!(
                    "irrep {ri}: wrong matrix count"
                )));
            }
            for g in 0..order {
                let a = r.at(g);
                if max_abs_diff(&matmul(&transpose(a, d, d), a, d, d, d), &eye(d)) > 1e-9 {
                    return Err(BispectrumError::Invalid(format!(
                        "irrep {ri} is not orthogonal at element {g}"
                    )));
                }
                for h in 0..order {
                    let prod = matmul(a, r.at(h), d, d, d);
                    if max_abs_diff(&prod, r.at(cayley[g * order + h])) > 1e-9 {
                        return Err(BispectrumError::Invalid(format!(
                            "irrep {ri} is not a homomorphism at ({g}, {h})"
                        )));
                    }
                }
            }
        }
        Ok(Self {
            order,
            cayley,
            inverse,
            irreps,
        })
    }

    pub fn order(&self) -> usize {
        self.order
    }

    pub fn irreps(&self) -> &[Irrep] {
        &self.irreps
    }

    /// Index of `g_i g_j`.
    pub fn mul(&self, i: usize, j: usize) -> usize {
        self.cayley[i * self.order + j]
    }

    /// Index of `g⁻¹`.
    pub fn inv(&self, g: usize) -> usize {
        self.inverse[g]
    }

    /// Left translation `(T_h f)(g) = f(h⁻¹ g)` of one signal row.
    pub fn translate(&self, f: &[f64], h: usize) -> Vec<f64> {
        let hi = self.inverse[h];
        (0..self.order).map(|g| f[self.mul(hi, g)]).collect()
    }

    /// The dihedral group `D_n` (`|D_n| = 2n`), elements ordered
    /// `[e, a, …, a^{n-1}, x, ax, …, a^{n-1}x]`; irreps
    /// `[ρ0, ρ_1, …, ρ_{⌊(n-1)/2⌋}, ρ01, (ρ02, ρ03 for even n)]` with
    /// `ρ_k(a^l x^m) = R(2πkl/n) · diag(1,-1)^m`.
    pub fn dihedral(n: usize) -> Result<Self, BispectrumError> {
        if n <= 2 {
            return Err(BispectrumError::Invalid(format!(
                "n must be > 2 (D_1, D_2 are commutative; use TorusOnTorus), got {n}"
            )));
        }
        let order = 2 * n;
        let el = |l: usize, m: usize| m * n + l;
        let mut cayley = vec![0; order * order];
        for m1 in 0..2 {
            for l1 in 0..n {
                for m2 in 0..2 {
                    for l2 in 0..n {
                        let l = if m1 == 0 { l1 + l2 } else { l1 + n - l2 };
                        cayley[el(l1, m1) * order + el(l2, m2)] = el(l % n, m1 ^ m2);
                    }
                }
            }
        }
        let one_d = |val: &dyn Fn(usize, usize) -> f64| Irrep {
            dim: 1,
            mats: (0..order).map(|g| val(g % n, g / n)).collect(),
        };
        let sign = |p: usize| if p.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mut irreps = vec![one_d(&|_, _| 1.0)];
        for k in 1..=(n - 1) / 2 {
            let mut mats = Vec::with_capacity(order * 4);
            for g in 0..order {
                let (l, m) = (g % n, g / n);
                let th = std::f64::consts::TAU * ((k * l) % n) as f64 / n as f64;
                let (c, s) = (th.cos(), th.sin());
                let r = sign(m); // column 1 of R · diag(1, -1)^m
                mats.extend_from_slice(&[c, -s * r, s, c * r]);
            }
            irreps.push(Irrep { dim: 2, mats });
        }
        irreps.push(one_d(&|_, m| sign(m)));
        if n.is_multiple_of(2) {
            irreps.push(one_d(&|l, _| sign(l)));
            irreps.push(one_d(&|l, m| sign(l + m)));
        }
        Self::new(order, cayley, irreps)
    }

    /// The chiral octahedral group O (rotations of the cube, `|O| = 24`),
    /// elements the 24 signed permutation matrices with det +1 sorted
    /// lexicographically by flattened entries (identity last). Irreps
    /// `[ρ0 trivial, ρ1 the 3×3 rotations, ρ2 = ρ4·ρ1, ρ3 (2D, via O → S3),
    /// ρ4 alternating]`.
    pub fn octahedral() -> Result<Self, BispectrumError> {
        let elements = octahedral_elements();
        let order = elements.len();
        let find = |m: &[f64; 9]| {
            elements
                .iter()
                .position(|e| max_abs_diff(e, m) < 1e-12)
                .expect("octahedral group is closed")
        };
        let mut cayley = vec![0; order * order];
        for i in 0..order {
            for j in 0..order {
                let p = matmul(&elements[i], &elements[j], 3, 3, 3);
                cayley[i * order + j] = find(&p.try_into().unwrap());
            }
        }
        // |g| (entry-wise) is the axis permutation; its sign is ρ4.
        let perms: Vec<Vec<f64>> = elements
            .iter()
            .map(|e| e.iter().map(|v| v.abs()).collect())
            .collect();
        let alt: Vec<f64> = perms.iter().map(|p| det3(p)).collect();
        // Orthonormal basis of the plane ⊥ (1,1,1), which axis permutations preserve.
        let s2 = 2f64.sqrt();
        let s6 = 6f64.sqrt();
        let basis = [1.0 / s2, 1.0 / s6, -1.0 / s2, 1.0 / s6, 0.0, -2.0 / s6]; // [3, 2]
        let rho1: Vec<f64> = elements.iter().flatten().copied().collect();
        let rho2: Vec<f64> = elements
            .iter()
            .zip(&alt)
            .flat_map(|(e, &s)| e.iter().map(move |v| s * v))
            .collect();
        let rho3: Vec<f64> = perms
            .iter()
            .flat_map(|p| {
                let pb = matmul(p, &basis, 3, 3, 2);
                matmul(&transpose(&basis, 3, 2), &pb, 2, 3, 2)
            })
            .collect();
        let irreps = vec![
            Irrep {
                dim: 1,
                mats: vec![1.0; order],
            },
            Irrep { dim: 3, mats: rho1 },
            Irrep { dim: 3, mats: rho2 },
            Irrep { dim: 2, mats: rho3 },
            Irrep { dim: 1, mats: alt },
        ];
        Self::new(order, cayley, irreps)
    }
}

/// Bispectrum of a [`FiniteGroup`] acting on itself, over a chosen set of
/// irrep pairs. Input `[B, |G|]`; output `[B, Σ (d_i d_j)²]` real (each
/// pair's `d_i d_j × d_i d_j` matrix, row-major, concatenated in pair order).
#[derive(Clone, Debug)]
pub struct FiniteGroupBispectrum {
    group: FiniteGroup,
    pairs: Vec<(usize, usize)>,
    /// Clebsch–Gordan blocks of each pair.
    blocks: Vec<Vec<(usize, Vec<f64>)>>,
    /// First output scalar of each pair.
    out_offset: Vec<usize>,
    /// First Fourier variable of each irrep.
    var_offset: Vec<usize>,
    inv: PolyInvariant,
}

impl FiniteGroupBispectrum {
    pub fn new(group: FiniteGroup, pairs: &[(usize, usize)]) -> Result<Self, BispectrumError> {
        let n_g = group.order;
        let nr = group.irreps.len();
        // One Fourier variable per irrep matrix entry: Σ d² = |G| variables.
        let mut offset = Vec::with_capacity(nr);
        let mut d_total = 0;
        for r in &group.irreps {
            offset.push(d_total);
            d_total += r.dim * r.dim;
        }
        let mut fourier = vec![0.0; n_g * d_total];
        for g in 0..n_g {
            for (ri, r) in group.irreps.iter().enumerate() {
                for (e, v) in r.at(g).iter().enumerate() {
                    fourier[g * d_total + offset[ri] + e] = *v;
                }
            }
        }
        let var =
            |ri: usize, a: usize, b: usize| (offset[ri] + a * group.irreps[ri].dim + b) as u32;

        let mut terms = Vec::new();
        let mut all_blocks = Vec::with_capacity(pairs.len());
        let mut out_offset = Vec::with_capacity(pairs.len());
        for &(i, j) in pairs {
            out_offset.push(terms.len());
            if i >= nr || j >= nr {
                return Err(BispectrumError::Invalid(format!(
                    "pair ({i}, {j}): no such irrep"
                )));
            }
            let (di, dj) = (group.irreps[i].dim, group.irreps[j].dim);
            let dd = di * dj;
            let blocks = clebsch_gordan(&group, i, j)?;
            // L = C (⊕F)ᵀ Cᵀ as dense linear forms over the Fourier variables:
            // L_pr = Σ_blocks Σ_{α,β} C[p, α] F_k[β, α] C[r, β].
            let mut l = vec![0.0; dd * dd * d_total];
            for (k, cb) in &blocks {
                let dk = group.irreps[*k].dim;
                for p in 0..dd {
                    for r in 0..dd {
                        for al in 0..dk {
                            for be in 0..dk {
                                let c = cb[p * dk + al] * cb[r * dk + be];
                                if c != 0.0 {
                                    l[(p * dd + r) * d_total + var(*k, be, al) as usize] += c;
                                }
                            }
                        }
                    }
                }
            }
            // β_pq = Σ_r L_pr · F_i[r/dj, q/dj] · F_j[r%dj, q%dj].
            for p in 0..dd {
                for q in 0..dd {
                    let mut out = Vec::new();
                    for r in 0..dd {
                        let xi = var(i, r / dj, q / dj);
                        let xj = var(j, r % dj, q % dj);
                        let lf = &l[(p * dd + r) * d_total..(p * dd + r + 1) * d_total];
                        for (v, &c) in lf.iter().enumerate() {
                            if c != 0.0 {
                                out.push(Term {
                                    idx: [v as u32, xi, xj],
                                    coef: c,
                                });
                            }
                        }
                    }
                    terms.push(out);
                }
            }
            all_blocks.push(blocks);
        }
        let inv = PolyInvariant::cubic(n_g, d_total, fourier, terms)?;
        Ok(Self {
            group,
            pairs: pairs.to_vec(),
            blocks: all_blocks,
            out_offset,
            var_offset: offset,
            inv,
        })
    }

    /// Every irrep pair `(i, j)`, `i ≤ j` — the full bispectrum.
    pub fn all_pairs(group: &FiniteGroup) -> Vec<(usize, usize)> {
        let nr = group.irreps.len();
        (0..nr).flat_map(|i| (i..nr).map(move |j| (i, j))).collect()
    }

    /// Signal from Fourier variables: `f(g) = (1/|G|) Σ_ρ d_ρ tr(ρ(g)ᵀ F(ρ))`.
    pub fn signal_from_fourier(&self, x: &[f64]) -> Vec<f64> {
        let n_g = self.group.order;
        (0..n_g)
            .map(|g| {
                self.group
                    .irreps
                    .iter()
                    .enumerate()
                    .map(|(r, irrep)| {
                        let fr = &x[self.var_offset[r]..self.var_offset[r] + irrep.dim * irrep.dim];
                        irrep.dim as f64
                            * irrep.at(g).iter().zip(fr).map(|(a, b)| a * b).sum::<f64>()
                    })
                    .sum::<f64>()
                    / n_g as f64
            })
            .collect()
    }

    /// Recover signals from their bispectra (`[B, output_len]` →
    /// `[B, |G|]`), in f64, up to the group action.
    ///
    /// Bootstrap, then refinement: `F(ρ0)` from `β_{ρ0,ρ0}`; `F(ρs)` up to an
    /// orthogonal frame `Q` from `β_{ρ0,ρs} = F(ρ0) F(ρs)ᵀF(ρs)`; for each
    /// candidate `Q` every other `F(ρk)` follows exactly from a pair
    /// `(ρi, ρj)` with known, invertible `F(ρi) ⊗ F(ρj)` —
    /// `F(ρk) = (C_kᵀ β_{ij} (F(ρi) ⊗ F(ρj))⁻¹ C_k)ᵀ`. The best candidates
    /// are polished by Levenberg–Marquardt on the exact polynomial
    /// Jacobian. The pair set must contain `(0, 0)` and some `(0, s)`.
    ///
    /// Fails with [`BispectrumError::Singular`] when no candidate
    /// reproduces `beta` (degenerate signals: `F(ρ0) = 0`, singular
    /// Fourier blocks).
    pub fn invert(&self, beta: &[f64]) -> Result<Vec<f64>, BispectrumError> {
        let n_out = self.inv.output_len();
        if beta.is_empty() || !beta.len().is_multiple_of(n_out) {
            return Err(BispectrumError::Invalid(format!(
                "beta length {} is not a multiple of {n_out}",
                beta.len()
            )));
        }
        if beta.iter().any(|v| !v.is_finite()) {
            return Err(BispectrumError::Invalid(
                "beta contains non-finite entries".into(),
            ));
        }
        let p00 = self.pairs.iter().position(|&p| p == (0, 0));
        let seed = self.pairs.iter().position(|&(i, j)| (i == 0) != (j == 0));
        let (Some(p00), Some(seed)) = (p00, seed) else {
            return Err(BispectrumError::Invalid(
                "inversion needs the pairs (0, 0) and some (0, s)".into(),
            ));
        };
        let mut out = Vec::with_capacity(beta.len() / n_out * self.group.order);
        for (row, b) in beta.chunks_exact(n_out).enumerate() {
            out.extend(self.invert_row(b, p00, seed).map_err(|e| match e {
                BispectrumError::Singular(m) => {
                    BispectrumError::Singular(format!("row {row}: {m}"))
                }
                other => other,
            })?);
        }
        Ok(out)
    }

    fn invert_row(
        &self,
        beta: &[f64],
        p00: usize,
        seed: usize,
    ) -> Result<Vec<f64>, BispectrumError> {
        // Degree-3 homogeneity: solve at unit scale.
        let scale = beta.iter().fold(0.0f64, |m, v| m.max(v.abs())).cbrt();
        if scale == 0.0 {
            return Err(BispectrumError::Singular("beta is zero".into()));
        }
        let b: Vec<f64> = beta.iter().map(|v| v / scale.powi(3)).collect();
        let f0 = b[self.out_offset[p00]].cbrt();
        if f0.abs() < 1e-10 {
            return Err(BispectrumError::Singular("F(ρ0) is zero".into()));
        }
        let (i, j) = self.pairs[seed];
        let s = i.max(j);
        let ds = self.group.irreps[s].dim;
        let m: Vec<f64> = b[self.out_offset[seed]..self.out_offset[seed] + ds * ds]
            .iter()
            .map(|v| v / f0)
            .collect();
        let sq = sqrt_psd(&m, ds);

        let b_norm = norm(&b);
        let resid = |x: &[f64]| -> f64 {
            let p = self.inv.eval_fourier(x);
            norm(&p.iter().zip(&b).map(|(u, v)| u - v).collect::<Vec<_>>()) / b_norm
        };
        let at = |q: &[f64]| {
            let x = self.chain(&b, f0, s, &matmul(q, &sq, ds, ds, ds));
            (resid(&x), x)
        };
        let mut cands: Vec<(f64, Vec<f64>)> = if ds == 2 {
            // One angle (× a reflection): the chain residual vanishes exactly
            // at the true frame, so scan it densely and refine the minima —
            // a coarse frame error is amplified through ill-conditioned
            // blocks beyond what the polish can recover.
            let frame = |th: f64, refl: bool| {
                let (c, s) = (th.cos(), th.sin());
                if refl {
                    vec![c, s, s, -c]
                } else {
                    vec![c, -s, s, c]
                }
            };
            const N: usize = 360;
            let step = std::f64::consts::TAU / N as f64;
            let mut out = Vec::new();
            for refl in [false, true] {
                let r: Vec<f64> = (0..N)
                    .map(|j| at(&frame(j as f64 * step, refl)).0)
                    .collect();
                let mut minima: Vec<usize> = (0..N)
                    .filter(|&j| r[j] <= r[(j + N - 1) % N] && r[j] <= r[(j + 1) % N])
                    .collect();
                minima.sort_by(|&i, &j| r[i].total_cmp(&r[j]));
                for &j in minima.iter().take(12) {
                    // Section search (ratio (√5 − 1)/2) on [θ_{j-1}, θ_{j+1}].
                    let g = (5f64.sqrt() - 1.0) / 2.0;
                    let (mut lo, mut hi) = ((j as f64 - 1.0) * step, (j as f64 + 1.0) * step);
                    let mut c = hi - g * (hi - lo);
                    let mut d = lo + g * (hi - lo);
                    let (mut fc, mut fd) = (at(&frame(c, refl)).0, at(&frame(d, refl)).0);
                    for _ in 0..80 {
                        if fc < fd {
                            hi = d;
                            d = c;
                            fd = fc;
                            c = hi - g * (hi - lo);
                            fc = at(&frame(c, refl)).0;
                        } else {
                            lo = c;
                            c = d;
                            fc = fd;
                            d = lo + g * (hi - lo);
                            fd = at(&frame(d, refl)).0;
                        }
                    }
                    out.push(at(&frame(0.5 * (lo + hi), refl)));
                }
            }
            out
        } else {
            frames(ds).iter().map(|q| at(q)).collect()
        };
        cands.sort_by(|a, c| a.0.total_cmp(&c.0));
        let mut best = (f64::INFINITY, Vec::new());
        for (_, x0) in cands.into_iter().take(24) {
            let x = self.levenberg_marquardt(x0, &b);
            let r = resid(&x);
            if r < best.0 {
                best = (r, x);
            }
            if best.0 < 1e-12 {
                break;
            }
        }
        if best.0 > 1e-8 {
            return Err(BispectrumError::Singular(format!(
                "no reconstruction reproduces beta (relative residual {:.2e})",
                best.0
            )));
        }
        Ok(self
            .signal_from_fourier(&best.1)
            .into_iter()
            .map(|v| v * scale)
            .collect())
    }

    /// Fourier variables bootstrapped from `F(ρ0) = f0`, `F(ρs) = fs`.
    fn chain(&self, b: &[f64], f0: f64, s: usize, fs: &[f64]) -> Vec<f64> {
        let irreps = &self.group.irreps;
        let mut known: Vec<Option<Vec<f64>>> = vec![None; irreps.len()];
        known[0] = Some(vec![f0]);
        known[s] = Some(fs.to_vec());
        loop {
            let mut progress = false;
            for (p, &(i, j)) in self.pairs.iter().enumerate() {
                let (Some(fi), Some(fj)) = (&known[i], &known[j]) else {
                    continue;
                };
                if self.blocks[p].iter().all(|(k, _)| known[*k].is_some()) {
                    continue;
                }
                let (di, dj) = (irreps[i].dim, irreps[j].dim);
                let dd = di * dj;
                let a = kron(fi, di, fj, dj);
                let bp = &b[self.out_offset[p]..self.out_offset[p] + dd * dd];
                // M = β A⁻¹  ⇔  Aᵀ Mᵀ = βᵀ.
                let Some(mt) = solve(
                    &transpose(&a, dd, dd),
                    &transpose(bp, dd, dd),
                    dd,
                    dd,
                    1e-12,
                ) else {
                    continue;
                };
                let m = transpose(&mt, dd, dd);
                for (k, cb) in &self.blocks[p] {
                    if known[*k].is_some() {
                        continue;
                    }
                    let dk = irreps[*k].dim;
                    let fk_t = matmul(
                        &transpose(cb, dd, dk),
                        &matmul(&m, cb, dd, dd, dk),
                        dk,
                        dd,
                        dk,
                    );
                    known[*k] = Some(transpose(&fk_t, dk, dk));
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        let mut x = vec![0.0; self.inv.fourier_len()];
        for (r, fr) in known.iter().enumerate() {
            if let Some(fr) = fr {
                x[self.var_offset[r]..self.var_offset[r] + fr.len()].copy_from_slice(fr);
            }
        }
        x
    }

    fn levenberg_marquardt(&self, mut x: Vec<f64>, b: &[f64]) -> Vec<f64> {
        let d = x.len();
        let n = b.len();
        let b_norm = norm(b);
        let loss = |x: &[f64]| {
            let p = self.inv.eval_fourier(x);
            norm(&p.iter().zip(b).map(|(u, v)| u - v).collect::<Vec<_>>())
        };
        let mut cur = loss(&x);
        let mut mu = -1.0;
        for _ in 0..200 {
            if cur <= 1e-14 * b_norm {
                break;
            }
            let p = self.inv.eval_fourier(&x);
            let r: Vec<f64> = b.iter().zip(&p).map(|(u, v)| u - v).collect();
            let jac = self.inv.jacobian_fourier(&x);
            if mu < 0.0 {
                let col_max = (0..d)
                    .map(|c| (0..n).map(|i| jac[i * d + c].powi(2)).sum::<f64>())
                    .fold(0.0, f64::max);
                mu = 1e-3 * col_max.max(1e-12);
            }
            // Step = argmin ‖J δ − r‖² + μ‖δ‖², solved by QR of [J; √μ I].
            let mut accepted = false;
            for _ in 0..12 {
                let mut aug = jac.clone();
                aug.resize((n + d) * d, 0.0);
                for i in 0..d {
                    aug[(n + i) * d + i] = mu.sqrt();
                }
                let mut rhs = r.clone();
                rhs.resize(n + d, 0.0);
                let Some(dx) = lstsq(&aug, &rhs, n + d, d, 1e-300) else {
                    mu *= 10.0;
                    continue;
                };
                let xn: Vec<f64> = x.iter().zip(&dx).map(|(u, v)| u + v).collect();
                let ln = loss(&xn);
                if ln < cur {
                    x = xn;
                    cur = ln;
                    mu = (mu * 0.3).max(1e-30);
                    accepted = true;
                    break;
                }
                mu *= 10.0;
            }
            if !accepted {
                break;
            }
        }
        x
    }

    pub fn group(&self) -> &FiniteGroup {
        &self.group
    }

    /// Irrep pairs `(i, j)` in output order.
    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }
}

impl Bispectrum for FiniteGroupBispectrum {
    fn invariant(&self) -> &PolyInvariant {
        &self.inv
    }
    fn is_complex(&self) -> bool {
        false
    }
}

/// Bispectrum of `D_n` acting on itself. Selective: `β_{ρ0,ρ0}`,
/// `β_{ρ0,ρ1}`, `β_{ρ1,ρk}` for `k = 1 … ⌊(n-1)/2⌋` —
/// `1 + 4 + 16⌊(n-1)/2⌋` real scalars. Full: every irrep pair `i ≤ j` (in
/// [`FiniteGroup::dihedral`] irrep order). Input `[B, 2n]` ordered
/// `[f(e), f(a), …, f(a^{n-1}), f(x), f(ax), …, f(a^{n-1}x)]`.
#[derive(Clone, Debug)]
pub struct DnOnDn(FiniteGroupBispectrum);

impl DnOnDn {
    pub fn new(n: usize, selective: bool) -> Result<Self, BispectrumError> {
        let group = FiniteGroup::dihedral(n)?;
        let pairs = if selective {
            let mut p = vec![(0, 0), (0, 1)];
            p.extend((1..=(n - 1) / 2).map(|k| (1, k)));
            p
        } else {
            FiniteGroupBispectrum::all_pairs(&group)
        };
        FiniteGroupBispectrum::new(group, &pairs).map(Self)
    }
}

/// Bispectrum of the octahedral group O acting on itself. Selective:
/// `β_{ρ0,ρ0}, β_{ρ0,ρ1}, β_{ρ1,ρ1}, β_{ρ1,ρ2}` — 1 + 9 + 81 + 81 = 172 real
/// scalars (Mataigne et al. 2024, Appendix E). Full: all 15 irrep pairs
/// `i ≤ j` (576 scalars). Input `[B, 24]` in the element order of
/// [`FiniteGroup::octahedral`].
#[derive(Clone, Debug)]
pub struct OctaOnOcta(FiniteGroupBispectrum);

impl OctaOnOcta {
    pub fn new(selective: bool) -> Result<Self, BispectrumError> {
        let group = FiniteGroup::octahedral()?;
        let pairs = if selective {
            vec![(0, 0), (0, 1), (1, 1), (1, 2)]
        } else {
            FiniteGroupBispectrum::all_pairs(&group)
        };
        FiniteGroupBispectrum::new(group, &pairs).map(Self)
    }
}

macro_rules! finite_wrapper {
    ($t:ty) => {
        impl std::ops::Deref for $t {
            type Target = FiniteGroupBispectrum;
            fn deref(&self) -> &FiniteGroupBispectrum {
                &self.0
            }
        }
        impl Bispectrum for $t {
            fn invariant(&self) -> &PolyInvariant {
                &self.0.inv
            }
            fn is_complex(&self) -> bool {
                false
            }
        }
    };
}
finite_wrapper!(DnOnDn);
finite_wrapper!(OctaOnOcta);

/// Intertwiner blocks `(k, C_b [d_i d_j, d_k])` with
/// `C_bᵀ (ρi ⊗ ρj)(g) C_b = ρ_k(g)` for every `g`, spanning `ℝ^{d_i d_j}`.
fn clebsch_gordan(
    group: &FiniteGroup,
    i: usize,
    j: usize,
) -> Result<Vec<(usize, Vec<f64>)>, BispectrumError> {
    let n_g = group.order;
    let (ri, rj) = (&group.irreps[i], &group.irreps[j]);
    let dd = ri.dim * rj.dim;
    let kron_g: Vec<Vec<f64>> = (0..n_g)
        .map(|g| kron(ri.at(g), ri.dim, rj.at(g), rj.dim))
        .collect();
    let mut cols: Vec<Vec<f64>> = Vec::new();
    let mut blocks = Vec::new();
    for (k, rk) in group.irreps.iter().enumerate() {
        let dk = rk.dim;
        let mult: f64 = (0..n_g)
            .map(|g| ri.character(g) * rj.character(g) * rk.character(g))
            .sum::<f64>()
            / n_g as f64;
        let mult = mult.round() as usize;
        if mult == 0 {
            continue;
        }
        // E_k^{a0} = (d_k/|G|) Σ_g ρ_k(g⁻¹)_{0a} K(g); ρ_k orthogonal ⇒ ρ_k(g)_{a0}.
        let proj = |a: usize| {
            let mut e = vec![0.0; dd * dd];
            for (g, kg) in kron_g.iter().enumerate() {
                let w = rk.at(g)[a * dk] * dk as f64 / n_g as f64;
                for (ev, kv) in e.iter_mut().zip(kg) {
                    *ev += w * kv;
                }
            }
            e
        };
        let e00 = proj(0);
        let eas: Vec<Vec<f64>> = (1..dk).map(proj).collect();
        let mut found = 0;
        for c in 0..dd {
            if found == mult {
                break;
            }
            let mut v: Vec<f64> = (0..dd).map(|r| e00[r * dd + c]).collect();
            for prev in &cols {
                let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
                v.iter_mut().zip(prev).for_each(|(a, b)| *a -= dot * b);
            }
            let nrm = norm(&v);
            if nrm < 1e-8 {
                continue;
            }
            v.iter_mut().for_each(|a| *a /= nrm);
            let mut cb = vec![0.0; dd * dk];
            for r in 0..dd {
                cb[r * dk] = v[r];
            }
            cols.push(v.clone());
            for (a, ea) in eas.iter().enumerate() {
                let mut va: Vec<f64> = (0..dd)
                    .map(|r| (0..dd).map(|s| ea[r * dd + s] * v[s]).sum())
                    .collect();
                let nrm = norm(&va);
                va.iter_mut().for_each(|x| *x /= nrm);
                for r in 0..dd {
                    cb[r * dk + a + 1] = va[r];
                }
                cols.push(va);
            }
            for (g, kg) in kron_g.iter().enumerate() {
                let got = matmul(
                    &transpose(&cb, dd, dk),
                    &matmul(kg, &cb, dd, dd, dk),
                    dk,
                    dd,
                    dk,
                );
                let err = max_abs_diff(&got, rk.at(g));
                if err > 1e-8 {
                    return Err(BispectrumError::Invalid(format!(
                        "CG ({i},{j})→{k}: intertwiner check failed at element {g} (error {err:.2e})"
                    )));
                }
            }
            blocks.push((k, cb));
            found += 1;
        }
        if found != mult {
            return Err(BispectrumError::Invalid(format!(
                "CG ({i},{j}): found {found} of {mult} copies of irrep {k}"
            )));
        }
    }
    if cols.len() != dd {
        return Err(BispectrumError::Invalid(format!(
            "CG ({i},{j}): decomposition spans {} of {dd} dimensions",
            cols.len()
        )));
    }
    Ok(blocks)
}

fn octahedral_elements() -> Vec<[f64; 9]> {
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut out = Vec::with_capacity(24);
    for p in PERMS {
        for s in 0..8 {
            let mut m = [0.0; 9];
            for (row, &col) in p.iter().enumerate() {
                m[row * 3 + col] = if s >> row & 1 == 1 { -1.0 } else { 1.0 };
            }
            if (det3(&m) - 1.0).abs() < 1e-12 {
                out.push(m);
            }
        }
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap());
    out
}

fn det3(m: &[f64]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// Deterministic candidate frames `Q ∈ O(d)` for the bootstrap seed
/// `F(ρs) = Q S`: both signs for `d = 1`, quasi-random orthogonal matrices
/// of both determinants for `d ≥ 3` (`d = 2` is searched continuously).
fn frames(d: usize) -> Vec<Vec<f64>> {
    match d {
        1 => vec![vec![1.0], vec![-1.0]],
        _ => {
            let mut state = 0x9e37_79b9_7f4a_7c15u64;
            let mut uniform = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut out = vec![eye(d)];
            while out.len() < 64 {
                // Gram–Schmidt on Gaussian-ish columns.
                let mut cols: Vec<Vec<f64>> = Vec::with_capacity(d);
                while cols.len() < d {
                    let mut v: Vec<f64> = (0..d)
                        .map(|_| (0..6).map(|_| uniform()).sum::<f64>() - 3.0)
                        .collect();
                    for c in &cols {
                        let dot: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
                        v.iter_mut().zip(c).for_each(|(a, b)| *a -= dot * b);
                    }
                    let n = norm(&v);
                    if n > 1e-6 {
                        cols.push(v.into_iter().map(|a| a / n).collect());
                    }
                }
                out.push((0..d * d).map(|i| cols[i % d][i / d]).collect());
            }
            let flipped: Vec<Vec<f64>> = out
                .iter()
                .map(|q| {
                    (0..d * d)
                        .map(|i| if i % d == 0 { -q[i] } else { q[i] })
                        .collect()
                })
                .collect();
            out.extend(flipped);
            out
        }
    }
}
