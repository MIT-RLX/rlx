// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Abelian bispectra: the discrete d-torus `C_{n_1} × … × C_{n_d}` acting on
//! itself, with the cyclic group `C_n` as the `d = 1` case.
//!
//! `β_{k1,k2} = f̂[k1] · f̂[k2] · conj(f̂[k1 + k2])` with `f̂` the unnormalized
//! d-dimensional DFT (`e^{-2πi⟨k,t/n⟩}`) and componentwise modular addition.
//! Invariance is exact for integer cyclic shifts on each axis; fractional
//! (continuous) translations are not covered.

use std::ops::Deref;

use crate::invariant::plan::{FourierPlan, GridPlan, grid_dft};
use crate::invariant::{CLin, Output, PolyInvariant, real_block, triple_conj};
use crate::linalg::C;
use crate::{Bispectrum, BispectrumError};

/// How the graph computes the torus/cyclic Fourier step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FourierPath {
    /// Per-axis `Op::Fft` for power-of-two grids of at least
    /// `FFT_MIN_POINTS` (1024) points, DFT matmuls otherwise. Measured on an
    /// i9-12900H + RTX 3080 Ti (batch 16): from 1024 points the FFT ties or
    /// wins on every backend (32×32 CPU 0.23 vs 0.22 ms, 64×64 0.67 vs
    /// 0.85, 256×256 13.6 vs 24; wgpu 256×256 4.2 vs 10), while below it
    /// (e.g. C₁₂₈) the DFT matmul is as fast or faster.
    #[default]
    Auto,
    /// DFT matmuls (dense W in 1-D, two-axis or per-axis factorings).
    Dft,
    /// Per-axis `Op::Fft` (O(n log n); native on CPU, CUDA, Metal, wgpu,
    /// Vulkan for power-of-two lengths ≤ 1024).
    Fft,
}

/// Grids at least this large take the FFT path under [`FourierPath::Auto`].
const FFT_MIN_POINTS: usize = 1024;

/// Longest axis the `Op::Fft` path uses: the smallest native power-of-two
/// limit across the GPU backends (wgpu and Vulkan: 1024).
const FFT_MAX_LEN: usize = 1024;

/// Bispectrum of the discrete d-torus acting on itself.
///
/// Input `[B, n_1·…·n_d]` (row-major flattening of the grid), output
/// `[B, 2·output_size]` in real-block layout (all real parts, then all
/// imaginary parts).
#[derive(Clone, Debug)]
pub struct TorusOnTorus {
    ns: Vec<usize>,
    selective: bool,
    pairs: Vec<(usize, usize)>,
    generators: Vec<usize>,
    /// (frequency, is_imag) of each Fourier variable.
    vars: Vec<(usize, bool)>,
    path: FourierPath,
    pair_batch: bool,
    inv: PolyInvariant,
}

/// Bispectrum of the cyclic group `C_n` acting on itself (`n` samples).
#[derive(Clone, Debug)]
pub struct CnOnCn(TorusOnTorus);

/// `n` equally spaced samples of S¹ under the rotations `2πk/n` — the
/// finite subgroup `C_n` of SO(2); identical to [`CnOnCn`].
pub type So2OnS1 = CnOnCn;

impl CnOnCn {
    /// Selective: `n` coefficients `{(0,0), (0,1), (1,1), …, (1,n-2)}`.
    /// Full: the `n(n+1)/2` upper-triangular pairs.
    pub fn new(n: usize, selective: bool) -> Result<Self, BispectrumError> {
        if n == 0 {
            return Err(BispectrumError::Invalid("n must be positive".into()));
        }
        if selective && n < 2 {
            return Err(BispectrumError::Invalid(
                "selective=true requires n >= 2".into(),
            ));
        }
        let pairs = if selective {
            let mut p = vec![(0, 0), (0, 1)];
            p.extend((1..n - 1).map(|k| (1, k)));
            p
        } else {
            upper_pairs(n)
        };
        TorusOnTorus::with_pairs(vec![n], selective, pairs).map(Self)
    }

    /// Group order `n`.
    pub fn n(&self) -> usize {
        self.0.ns[0]
    }

    /// See [`TorusOnTorus::with_fourier`].
    pub fn with_fourier(self, path: FourierPath) -> Result<Self, BispectrumError> {
        self.0.with_fourier(path).map(Self)
    }

    /// See [`TorusOnTorus::with_batch_pairing`].
    pub fn with_batch_pairing(self, on: bool) -> Result<Self, BispectrumError> {
        self.0.with_batch_pairing(on).map(Self)
    }

    /// A chosen set of coefficients `β_{k1,k2}`, in the given order — e.g.
    /// the principal domain of a band-limited signal plus the `(0, k)`
    /// power terms, instead of all `n(n+1)/2` pairs of the full set. Each
    /// pair needs `k1, k2 < n`. [`TorusOnTorus::invert`] works when the set
    /// contains every selective pair (in either order).
    pub fn with_pairs(n: usize, pairs: Vec<(usize, usize)>) -> Result<Self, BispectrumError> {
        if n == 0 {
            return Err(BispectrumError::Invalid("n must be positive".into()));
        }
        if pairs.is_empty() {
            return Err(BispectrumError::Invalid("pairs must be non-empty".into()));
        }
        if let Some(&(a, b)) = pairs.iter().find(|&&(a, b)| a >= n || b >= n) {
            return Err(BispectrumError::Invalid(format!(
                "pair ({a}, {b}) out of range for n = {n}"
            )));
        }
        TorusOnTorus::with_pairs(vec![n], false, pairs).map(Self)
    }
}

impl Deref for CnOnCn {
    type Target = TorusOnTorus;
    fn deref(&self) -> &TorusOnTorus {
        &self.0
    }
}

impl Bispectrum for CnOnCn {
    fn invariant(&self) -> &PolyInvariant {
        &self.0.inv
    }
    fn is_complex(&self) -> bool {
        true
    }
}

impl TorusOnTorus {
    /// Selective: `|G|` coefficients from the row-major predecessor
    /// traversal (`k ↦ (e_l, k − e_l)`, `l` the first non-zero axis of `k`).
    /// Full: the `|G|(|G|+1)/2` upper-triangular pairs of flat indices.
    pub fn new(ns: &[usize], selective: bool) -> Result<Self, BispectrumError> {
        if ns.is_empty() {
            return Err(BispectrumError::Invalid("ns must be non-empty".into()));
        }
        if ns.contains(&0) {
            return Err(BispectrumError::Invalid(
                "all dimensions must be positive".into(),
            ));
        }
        if selective && ns.iter().any(|&n| n < 2) {
            return Err(BispectrumError::Invalid(
                "selective=true requires all dimensions >= 2".into(),
            ));
        }
        let g: usize = ns.iter().product();
        let pairs = if selective {
            selective_pairs(ns)
        } else {
            upper_pairs(g)
        };
        Self::with_pairs(ns.to_vec(), selective, pairs)
    }

    fn with_pairs(
        ns: Vec<usize>,
        selective: bool,
        pairs: Vec<(usize, usize)>,
    ) -> Result<Self, BispectrumError> {
        let g: usize = ns.iter().product();
        let (d, coeff, vars) = real_dft(&ns);
        let factors: Vec<[CLin; 3]> = pairs
            .iter()
            .map(|&(k1, k2)| {
                let ks = ravel(&add_mod(&unravel(k1, &ns), &unravel(k2, &ns), &ns), &ns);
                [coeff[k1], coeff[k2], coeff[ks]]
            })
            .collect();
        let triples = factors
            .iter()
            .map(|&[a, b, c]| triple_conj(a, b, c))
            .collect();
        let grid = grid_plan(&ns, &vars, FourierPath::Auto, true)?;
        let inv = PolyInvariant::from_plan(
            g,
            d,
            grid,
            Vec::new(),
            real_block(triples).into_iter().map(Output::Cubic).collect(),
        )?
        .with_complex_triples(factors);
        let generators = (0..ns.len())
            .map(|l| ravel(&unit(l, ns.len()), &ns))
            .collect();
        Ok(Self {
            ns,
            selective,
            pairs,
            generators,
            vars,
            path: FourierPath::Auto,
            pair_batch: true,
            inv,
        })
    }

    /// Choose how the graph computes the Fourier step (the host path and the
    /// coefficients are unaffected). [`FourierPath::Fft`] needs every axis a
    /// power of two in `[2, 1024]`.
    pub fn with_fourier(mut self, path: FourierPath) -> Result<Self, BispectrumError> {
        self.path = path;
        self.replan()
    }

    /// On the FFT (and large d ≥ 3 DFT) path, transform batch rows `j` and
    /// `j + B/2` together as one complex signal `½(f_j + i·f_{j+B/2})`, then
    /// separate the spectra (`F(a)[k] = Z[k] + conj Z[−k]`). On by default:
    /// half the transform flops and transpose bytes for ~6 extra small ops,
    /// which bandwidth-bound backends gain from and launch-bound ones may
    /// pay for. Measured at 32×32, batch 16 (i9-12900H one core / RTX 3080
    /// Ti, whole-graph capture; minimum / median ms): CPU 0.105 paired vs
    /// 0.122 ms; CUDA ties at 0.054 ms (rlx-cuda folds the extra ops into
    /// the FFTs and gathers). Odd batches never pair.
    pub fn with_batch_pairing(mut self, on: bool) -> Result<Self, BispectrumError> {
        self.pair_batch = on;
        self.replan()
    }

    fn replan(mut self) -> Result<Self, BispectrumError> {
        let plan = grid_plan(&self.ns, &self.vars, self.path, self.pair_batch)?;
        self.inv = self.inv.with_plan(plan);
        Ok(self)
    }

    /// Torus shape `(n_1, …, n_d)`.
    pub fn ns(&self) -> &[usize] {
        &self.ns
    }

    /// Group order `|G| = n_1 · … · n_d`.
    pub fn group_order(&self) -> usize {
        self.ns.iter().product()
    }

    /// Whether this is the selective (`O(|G|)`) coefficient set.
    pub fn selective(&self) -> bool {
        self.selective
    }

    /// Flat frequency pair `(k1, k2)` of each output coefficient.
    pub fn index_map(&self) -> &[(usize, usize)] {
        &self.pairs
    }

    /// Recover a signal from its bispectrum (Algorithm 2, Mataigne et al.
    /// 2024), in f64. A full-set `beta` is inverted from the selective
    /// coefficients it contains (`β` is symmetric in `(k1, k2)`).
    ///
    /// `beta` is `[B, 2·output_size]` real-block. The result is `[B, 2·|G|]`
    /// real-block complex signal: a Fourier-phase representative with every
    /// generator phase fixed to zero. For `d = 1` it equals the input up to a
    /// global character `f̂[k] ↦ e^{ikθ} f̂[k]`; in general check it by
    /// recomputing the selected products from its DFT.
    ///
    /// Requires every pivot `f̂[k]` used as a divisor to be non-zero (generic
    /// signals); a near-zero pivot is an error rather than inf/NaN output.
    pub fn invert(&self, beta: &[f64]) -> Result<Vec<f64>, BispectrumError> {
        let g = self.group_order();
        let m = self.pairs.len();
        if beta.is_empty() || !beta.len().is_multiple_of(2 * m) {
            return Err(BispectrumError::Invalid(format!(
                "beta length {} is not a multiple of 2·output_size = {}",
                beta.len(),
                2 * m
            )));
        }
        // Selective pair of each frequency and where its value sits in `beta`.
        let (sel, at): (Vec<(usize, usize)>, Vec<usize>) = if self.selective {
            (self.pairs.clone(), (0..g).collect())
        } else {
            // Full or custom set: find each selective pair (β is symmetric).
            let sel = selective_pairs(&self.ns);
            let index: std::collections::HashMap<(usize, usize), usize> = self
                .pairs
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| ((a.min(b), a.max(b)), i))
                .collect();
            let at = sel
                .iter()
                .map(|&(a, b)| {
                    index.get(&(a.min(b), a.max(b))).copied().ok_or_else(|| {
                        BispectrumError::Invalid(format!(
                            "coefficient set lacks the selective pair ({a}, {b}) needed to invert"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            (sel, at)
        };
        if beta.iter().any(|v| !v.is_finite()) {
            return Err(BispectrumError::Invalid(
                "beta contains non-finite entries".into(),
            ));
        }
        const EPS: f64 = 1e-10;
        let mut out = Vec::with_capacity(beta.len() / (2 * m) * 2 * g);
        for (row_i, row) in beta.chunks_exact(2 * m).enumerate() {
            let b = |k: usize| C::new(row[at[k]], row[m + at[k]]);
            let mut fh = vec![C::new(0.0, 0.0); g];
            let pivot = |fh: &[C], k: usize| -> Result<C, BispectrumError> {
                if fh[k].abs() < EPS {
                    Err(BispectrumError::Singular(format!(
                        "row {row_i}: pivot f̂[{k}] is zero or near-zero"
                    )))
                } else {
                    Ok(fh[k])
                }
            };
            // β_{0,0} = |f̂0|² f̂0.
            let b0 = b(0);
            fh[0] = C::from_polar(b0.abs().cbrt(), b0.arg());
            // Generators: β_{0,e_l} = f̂0 |f̂_{e_l}|², phase fixed to 0.
            for &e in &self.generators {
                let f0 = pivot(&fh, 0)?;
                fh[e] = C::new((b(e).div(f0)).abs().sqrt(), 0.0);
            }
            // Bootstrap: f̂[k] = conj(β_k / (f̂[k1] f̂[k2])).
            for k in 1..g {
                if self.generators.contains(&k) {
                    continue;
                }
                let (k1, k2) = sel[k];
                let den = pivot(&fh, k1)?.mul(pivot(&fh, k2)?);
                fh[k] = b(k).div(den).conj();
            }
            out.extend(inverse_dft(&fh, &self.ns));
        }
        Ok(out)
    }
}

impl Bispectrum for TorusOnTorus {
    fn invariant(&self) -> &PolyInvariant {
        &self.inv
    }
    fn is_complex(&self) -> bool {
        true
    }
}

/// Row-major predecessor traversal: `k ↦ (e_l, k − e_l)`, `l` the first
/// non-zero axis of `k`.
fn selective_pairs(ns: &[usize]) -> Vec<(usize, usize)> {
    let g: usize = ns.iter().product();
    (0..g)
        .map(|flat| {
            if flat == 0 {
                return (0, 0);
            }
            let k = unravel(flat, ns);
            let l = k.iter().position(|&v| v > 0).unwrap();
            let mut prev = k.clone();
            prev[l] -= 1;
            (ravel(&unit(l, ns.len()), ns), ravel(&prev, ns))
        })
        .collect()
}

/// Attach the graph-side Fourier step to `inv` (see [`FourierPath`]).
fn grid_plan(
    ns: &[usize],
    vars: &[(usize, bool)],
    path: FourierPath,
    pair_batch: bool,
) -> Result<FourierPlan, BispectrumError> {
    let g: usize = ns.iter().product();
    let fft_ok = ns
        .iter()
        .all(|&n| n.is_power_of_two() && (2..=FFT_MAX_LEN).contains(&n));
    let fft = match path {
        FourierPath::Fft if !fft_ok => {
            return Err(BispectrumError::Invalid(format!(
                "FourierPath::Fft needs power-of-two axes in [2, {FFT_MAX_LEN}], got {ns:?}"
            )));
        }
        FourierPath::Fft => true,
        FourierPath::Dft => false,
        FourierPath::Auto => fft_ok && g >= FFT_MIN_POINTS,
    };
    Ok(FourierPlan::Grid(GridPlan {
        ns: ns.to_vec(),
        var_of: vars.to_vec(),
        fft,
        pair_batch,
    }))
}

fn upper_pairs(g: usize) -> Vec<(usize, usize)> {
    (0..g).flat_map(|i| (i..g).map(move |j| (i, j))).collect()
}

fn unit(l: usize, d: usize) -> Vec<usize> {
    (0..d).map(|j| usize::from(j == l)).collect()
}

pub(crate) fn ravel(k: &[usize], ns: &[usize]) -> usize {
    k.iter().zip(ns).fold(0, |acc, (&ki, &n)| acc * n + ki)
}

pub(crate) fn unravel(mut flat: usize, ns: &[usize]) -> Vec<usize> {
    let mut k = vec![0; ns.len()];
    for (slot, &n) in k.iter_mut().zip(ns).rev() {
        *slot = flat % n;
        flat /= n;
    }
    k
}

fn add_mod(a: &[usize], b: &[usize], ns: &[usize]) -> Vec<usize> {
    a.iter()
        .zip(b)
        .zip(ns)
        .map(|((&x, &y), &n)| (x + y) % n)
        .collect()
}

fn neg_mod(a: &[usize], ns: &[usize]) -> Vec<usize> {
    a.iter().zip(ns).map(|(&x, &n)| (n - x) % n).collect()
}

/// Real DFT of a real signal using `f̂[−k] = conj(f̂[k])`: one variable per
/// self-conjugate frequency, a (re, im) pair per conjugate class — `|G|`
/// variables in total. Returns `(d, coefficient forms, (frequency, is_imag)
/// of each variable)`.
fn real_dft(ns: &[usize]) -> (usize, Vec<CLin>, Vec<(usize, bool)>) {
    let g: usize = ns.iter().product();
    let mut coeff = vec![CLin { re: None, im: None }; g];
    // (frequency, is_imag) per variable.
    let mut vars: Vec<(usize, bool)> = Vec::with_capacity(g);
    for k in 0..g {
        let neg = ravel(&neg_mod(&unravel(k, ns), ns), ns);
        if k > neg {
            continue; // filled from its canonical partner below
        }
        let vr = vars.len() as u32;
        vars.push((k, false));
        if neg == k {
            coeff[k] = CLin {
                re: Some((vr, 1.0)),
                im: None,
            };
        } else {
            let vi = vars.len() as u32;
            vars.push((k, true));
            coeff[k] = CLin {
                re: Some((vr, 1.0)),
                im: Some((vi, 1.0)),
            };
            coeff[neg] = CLin {
                re: Some((vr, 1.0)),
                im: Some((vi, -1.0)),
            };
        }
    }
    (vars.len(), coeff, vars)
}

/// `1/|G|`-normalized inverse DFT of a complex spectrum, returned
/// real-block.
fn inverse_dft(fh: &[C], ns: &[usize]) -> Vec<f64> {
    let g = fh.len() as f64;
    let mut re: Vec<f64> = fh.iter().map(|c| c.re).collect();
    let mut im: Vec<f64> = fh.iter().map(|c| c.im).collect();
    grid_dft(&mut re, &mut im, ns, true);
    re.into_iter().chain(im).map(|v| v / g).collect()
}
