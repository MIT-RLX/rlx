// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SO(2) acting on the unit disk (Myers & Miolane, arXiv:2511.19706).
//!
//! An `L × L` image is analysed into disk-harmonic coefficients
//! `a_{n,k}` of the basis `ψ_{nk}(r,θ) = c_{nk} J_n(λ_{nk} r) e^{inθ}`
//! (least squares over the pixels inside the disk), then
//!
//! - `b_{0,0,k} = a_{0,1}² · conj(a_{0,k})` for `k = 1 … K_0`
//! - `b_{2,n,k} = a_{1,1} · a_{n,1} · conj(a_{n+1,k})` for
//!   `n = 0 … N_m − 1`, `k = 1 … K_{n+1}`
//!
//! (the selective set), or every `a_{n1,k1} a_{n2,k2} conj(a_{n1+n2,k3})`
//! with `n1 ≤ n2`, `n1 + n2 ≤ N_m` (the full set).
//!
//! Rotating a band-limited image by `φ` maps `a_{n,k} ↦ e^{-inφ} a_{n,k}`,
//! which leaves every coefficient unchanged.

use std::f64::consts::PI;

use std::collections::HashMap;

use crate::invariant::{CLin, PolyInvariant, real_block, triple_conj};
use crate::linalg::C;
use crate::{Bispectrum, BispectrumError};

/// One disk bispectrum coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiskCoefficient {
    /// `b_{0,0,k} = a_{0,1}² conj(a_{0,k})` (selective).
    Radial { k: usize },
    /// `b_{2,n,k} = a_{1,1} a_{n,1} conj(a_{n+1,k})` (selective).
    Chain { n: usize, k: usize },
    /// `a_{n1,k1} a_{n2,k2} conj(a_{n1+n2,k3})` (full; `(n1,k1) ≤ (n2,k2)`).
    Triple {
        n1: usize,
        k1: usize,
        n2: usize,
        k2: usize,
        k3: usize,
    },
}

/// SO(2) disk bispectrum. Input `[B, L·L]` (row-major image, row = y),
/// output `[B, 2·output_size]` real-block complex.
#[derive(Clone, Debug)]
pub struct So2OnDisk {
    l: usize,
    bandlimit: f64,
    selective: bool,
    k_n: Vec<usize>,
    index_map: Vec<DiskCoefficient>,
    /// Real synthesis basis `Φ [pixels, d]` and each disk pixel's flat index.
    phi: Vec<f64>,
    pix: Vec<usize>,
    /// Real variables `(re, im)` of each `a_{n,k}` (`im` is `None` for `n = 0`).
    vars: HashMap<(usize, usize), (usize, Option<usize>)>,
    inv: PolyInvariant,
}

/// Grid Nyquist radial band-limit `π L / 2` (the default): the basis stays
/// near-orthogonal on the pixel set (`cond(Φ) ≈ 2`).
pub fn default_bandlimit(l: usize) -> f64 {
    PI * l as f64 / 2.0
}

impl So2OnDisk {
    /// `bandlimit` keeps every `(n, k)` with Bessel root `λ_{nk} ≤ bandlimit`
    /// (default [`default_bandlimit`]). The full set grows as
    /// `Σ K_{n1} K_{n2} K_{n1+n2}` (8 504 coefficients at `L = 16`, vs 76 selective).
    pub fn new(l: usize, bandlimit: Option<f64>, selective: bool) -> Result<Self, BispectrumError> {
        let lam_max = bandlimit.unwrap_or_else(|| default_bandlimit(l));
        let roots = bessel_roots_upto(lam_max);
        let k_n: Vec<usize> = roots.iter().map(Vec::len).collect();
        if k_n.len() < 2 {
            return Err(BispectrumError::Invalid(format!(
                "bandlimit {lam_max:.3} keeps no n = 1 harmonic; the selective bispectrum needs a_{{1,1}}"
            )));
        }
        let n_m = k_n.len() - 1;

        // Non-negative (n, k) sorted by root; one real variable for n = 0,
        // a (re, im) pair otherwise.
        let mut nk: Vec<(f64, usize, usize)> = roots
            .iter()
            .enumerate()
            .flat_map(|(n, rs)| rs.iter().enumerate().map(move |(k, &lam)| (lam, n, k + 1)))
            .collect();
        nk.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let dx = 2.0 / l as f64;
        let coord = |i: usize| -1.0 + dx / 2.0 + i as f64 * dx;
        let mut pix = Vec::new(); // (flat index, r, θ)
        for iy in 0..l {
            for ix in 0..l {
                let (x, y) = (coord(ix), coord(iy));
                let r = x.hypot(y);
                if r < 1.0 {
                    pix.push((iy * l + ix, r, y.atan2(x)));
                }
            }
        }
        let p = pix.len();
        let d: usize = nk.iter().map(|&(_, n, _)| if n == 0 { 1 } else { 2 }).sum();
        if d > p {
            return Err(BispectrumError::Invalid(format!(
                "{d} basis functions exceed the {p} disk pixels; lower the bandlimit"
            )));
        }
        let mut phi = vec![0.0; p * d]; // [p, d]
        let mut coeff = HashMap::new();
        let mut vars = HashMap::new();
        let mut col = 0;
        for &(lam, n, k) in &nk {
            let c = 1.0 / (PI.sqrt() * bessel_jn(n + 1, lam).abs());
            for (row, &(_, r, th)) in pix.iter().enumerate() {
                let j = bessel_jn(n, lam * r);
                if n == 0 {
                    phi[row * d + col] = c * j;
                } else {
                    let th_n = n as f64 * th;
                    phi[row * d + col] = 2.0 * c * j * th_n.cos();
                    phi[row * d + col + 1] = -2.0 * c * j * th_n.sin();
                }
            }
            vars.insert((n, k), (col, (n > 0).then_some(col + 1)));
            let v = col as u32;
            let form = if n == 0 {
                col += 1;
                CLin {
                    re: Some((v, 1.0)),
                    im: None,
                }
            } else {
                col += 2;
                CLin {
                    re: Some((v, 1.0)),
                    im: Some((v + 1, 1.0)),
                }
            };
            coeff.insert((n, k), form);
        }

        // Least-squares analysis x = (ΦᵀΦ)⁻¹ Φᵀ f_disk.
        let pinv = normal_pinv(&phi, p, d)?; // [d, p]
        let mut fourier = vec![0.0; l * l * d];
        for (row, &(flat, _, _)) in pix.iter().enumerate() {
            for v in 0..d {
                fourier[flat * d + v] = pinv[v * p + row];
            }
        }

        let a = |n: usize, k: usize| coeff[&(n, k)];
        let mut factors: Vec<[CLin; 3]> = Vec::new();
        let mut index_map = Vec::new();
        if selective {
            for k in 1..=k_n[0] {
                factors.push([a(0, 1), a(0, 1), a(0, k)]);
                index_map.push(DiskCoefficient::Radial { k });
            }
            for n in 0..n_m {
                for k in 1..=k_n[n + 1] {
                    factors.push([a(1, 1), a(n, 1), a(n + 1, k)]);
                    index_map.push(DiskCoefficient::Chain { n, k });
                }
            }
        } else {
            for n1 in 0..=n_m {
                for n2 in n1..=n_m - n1 {
                    for k1 in 1..=k_n[n1] {
                        let k2_lo = if n1 == n2 { k1 } else { 1 };
                        for k2 in k2_lo..=k_n[n2] {
                            for k3 in 1..=k_n[n1 + n2] {
                                factors.push([a(n1, k1), a(n2, k2), a(n1 + n2, k3)]);
                                index_map.push(DiskCoefficient::Triple { n1, k1, n2, k2, k3 });
                            }
                        }
                    }
                }
            }
        }
        let triples = factors
            .iter()
            .map(|&[a, b, c]| triple_conj(a, b, c))
            .collect();
        let inv = PolyInvariant::cubic(l * l, d, fourier, real_block(triples))?
            .with_complex_triples(factors);
        Ok(Self {
            l,
            bandlimit: lam_max,
            selective,
            k_n,
            index_map,
            phi,
            pix: pix.iter().map(|&(flat, _, _)| flat).collect(),
            vars,
            inv,
        })
    }

    /// Whether this is the selective coefficient set.
    pub fn selective(&self) -> bool {
        self.selective
    }

    /// Recover images from their bispectra (`[B, 2·output_size]` →
    /// `[B, L·L]`), in f64, up to a global rotation — the bootstrap of
    /// Myers & Miolane (Theorem 4.4). A full-set `beta` is inverted from the
    /// selective coefficients it contains. The result is the band-limited
    /// projection of the image (zero outside the disk).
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
        let m = n_out / 2;
        let pos: HashMap<DiskCoefficient, usize> = self
            .index_map
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i))
            .collect();
        let canon = |n1: usize, k1: usize, n2: usize, k2: usize, k3: usize| {
            let ((n1, k1), (n2, k2)) = if (n1, k1) <= (n2, k2) {
                ((n1, k1), (n2, k2))
            } else {
                ((n2, k2), (n1, k1))
            };
            DiskCoefficient::Triple { n1, k1, n2, k2, k3 }
        };
        let lookup = |c: DiskCoefficient| -> usize {
            if self.selective {
                pos[&c]
            } else {
                match c {
                    DiskCoefficient::Radial { k } => pos[&canon(0, 1, 0, 1, k)],
                    DiskCoefficient::Chain { n, k } => pos[&canon(1, 1, n, 1, k)],
                    t => pos[&t],
                }
            }
        };
        let n_m = self.k_n.len() - 1;
        let mut out = Vec::with_capacity(beta.len() / n_out * self.l * self.l);
        for (row_i, row) in beta.chunks_exact(n_out).enumerate() {
            let b = |c: DiskCoefficient| {
                let i = lookup(c);
                C::new(row[i], row[m + i])
            };
            let scale = row.iter().fold(0.0f64, |s, v| s.max(v.abs())).cbrt();
            let pivot = |z: C, what: &str| -> Result<C, BispectrumError> {
                if z.abs() <= 1e-12 * scale {
                    Err(BispectrumError::Singular(format!(
                        "row {row_i}: pivot {what} is zero"
                    )))
                } else {
                    Ok(z)
                }
            };
            let mut a: HashMap<(usize, usize), C> = HashMap::new();
            let b001 = b(DiskCoefficient::Radial { k: 1 });
            let a01 = pivot(C::from_polar(b001.abs().cbrt(), b001.arg()), "a_{0,1}")?;
            a.insert((0, 1), a01);
            let a01_sq = a01.mul(a01);
            for k in 2..=self.k_n[0] {
                a.insert((0, k), b(DiskCoefficient::Radial { k }).div(a01_sq).conj());
            }
            let a11 = pivot(
                C::new(
                    b(DiskCoefficient::Chain { n: 0, k: 1 })
                        .div(a01)
                        .abs()
                        .sqrt(),
                    0.0,
                ),
                "a_{1,1}",
            )?;
            a.insert((1, 1), a11);
            for k in 2..=self.k_n[1] {
                a.insert(
                    (1, k),
                    b(DiskCoefficient::Chain { n: 0, k })
                        .div(a11.mul(a01))
                        .conj(),
                );
            }
            for n in 1..n_m {
                let an1 = pivot(a[&(n, 1)], &format!("a_{{{n},1}}"))?;
                for k in 1..=self.k_n[n + 1] {
                    a.insert(
                        (n + 1, k),
                        b(DiskCoefficient::Chain { n, k }).div(a11.mul(an1)).conj(),
                    );
                }
            }
            let d = self.inv.fourier_len();
            let mut x = vec![0.0; d];
            for (key, &(re, im)) in &self.vars {
                let z = a[key];
                x[re] = z.re;
                if let Some(im) = im {
                    x[im] = z.im;
                }
            }
            let mut img = vec![0.0; self.l * self.l];
            for (prow, &flat) in self.pix.iter().enumerate() {
                img[flat] = self.phi[prow * d..(prow + 1) * d]
                    .iter()
                    .zip(&x)
                    .map(|(p, v)| p * v)
                    .sum();
            }
            out.extend(img);
        }
        Ok(out)
    }

    /// Image side length.
    pub fn side(&self) -> usize {
        self.l
    }

    pub fn bandlimit(&self) -> f64 {
        self.bandlimit
    }

    /// Radial counts `K_n` for `n = 0 … N_m`.
    pub fn radial_counts(&self) -> &[usize] {
        &self.k_n
    }

    /// Each output coefficient, in order.
    pub fn index_map(&self) -> &[DiskCoefficient] {
        &self.index_map
    }
}

impl Bispectrum for So2OnDisk {
    fn invariant(&self) -> &PolyInvariant {
        &self.inv
    }
    fn is_complex(&self) -> bool {
        true
    }
}

/// `(ΦᵀΦ)⁻¹ Φᵀ` via Cholesky, `[d, p]`. Refuses near-rank-deficient Φ
/// (`σ_min/σ_max < 1e-10`, the `pinv` cutoff) instead of dropping directions.
fn normal_pinv(phi: &[f64], p: usize, d: usize) -> Result<Vec<f64>, BispectrumError> {
    let mut g = vec![0.0; d * d];
    for row in phi.chunks_exact(d) {
        for i in 0..d {
            let ri = row[i];
            if ri == 0.0 {
                continue;
            }
            for j in i..d {
                g[i * d + j] += ri * row[j];
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            g[i * d + j] = g[j * d + i];
        }
    }
    let max_diag = (0..d).map(|i| g[i * d + i]).fold(0.0, f64::max);
    // In-place lower Cholesky.
    for j in 0..d {
        let mut s = g[j * d + j];
        for k in 0..j {
            s -= g[j * d + k] * g[j * d + k];
        }
        if s <= max_diag * 1e-20 {
            return Err(BispectrumError::Singular(
                "disk analysis matrix is rank deficient at this bandlimit; lower it".into(),
            ));
        }
        let ljj = s.sqrt();
        g[j * d + j] = ljj;
        for i in j + 1..d {
            let mut s = g[i * d + j];
            for k in 0..j {
                s -= g[i * d + k] * g[j * d + k];
            }
            g[i * d + j] = s / ljj;
        }
    }
    // Solve (L Lᵀ) X = Φᵀ column by column (columns = pixels).
    let mut out = vec![0.0; d * p];
    let mut y = vec![0.0; d];
    for (c, row) in phi.chunks_exact(d).enumerate() {
        for i in 0..d {
            let mut s = row[i];
            for k in 0..i {
                s -= g[i * d + k] * y[k];
            }
            y[i] = s / g[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = y[i];
            for k in i + 1..d {
                s -= g[k * d + i] * y[k];
            }
            y[i] = s / g[i * d + i];
        }
        for i in 0..d {
            out[i * p + c] = y[i];
        }
    }
    Ok(out)
}

/// `J_n(x)` for integer `n ≥ 0`: Miller's backward recurrence normalized by
/// `J_0 + 2 Σ J_{2k} = 1`, with the power series near the origin.
pub fn bessel_jn(n: usize, x: f64) -> f64 {
    let ax = x.abs();
    let odd_sign = if n % 2 == 1 && x < 0.0 { -1.0 } else { 1.0 };
    if ax < 0.1 {
        let mut term = (ax / 2.0).powi(n as i32) / factorial(n);
        let mut sum = term;
        for k in 1..6 {
            term *= -ax * ax / (4.0 * k as f64 * (n + k) as f64);
            sum += term;
        }
        return odd_sign * sum;
    }
    let base = n.max(ax.ceil() as usize);
    let mut m = base + (60.0 * (base + 1) as f64).sqrt() as usize + 20;
    m += m % 2;
    let inv_x = 1.0 / ax;
    let (mut j_up, mut j_k) = (0.0f64, 1e-30f64);
    let (mut norm_even, mut want) = (0.0f64, 0.0f64);
    for k in (1..=m).rev() {
        let j_dn = 2.0 * k as f64 * inv_x * j_k - j_up;
        j_up = j_k;
        j_k = j_dn;
        let km1 = k - 1;
        if km1 == n {
            want = j_k;
        }
        if km1 > 0 && km1.is_multiple_of(2) {
            norm_even += 2.0 * j_k;
        }
        if k % 8 == 0 {
            let s = 1.0 / j_k.abs().max(j_up.abs()).max(1.0);
            j_k *= s;
            j_up *= s;
            norm_even *= s;
            want *= s;
        }
    }
    odd_sign * want / (j_k + norm_even)
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|i| i as f64).product()
}

/// Positive roots of `J_n` up to `lam_max`, for `n = 0, 1, …` while `J_n`
/// still has a root there.
fn bessel_roots_upto(lam_max: f64) -> Vec<Vec<f64>> {
    let mut all = Vec::new();
    for n in 0.. {
        // j_{n,1} > n, and consecutive roots are more than π/2 apart.
        let mut a = (n as f64).max(0.5);
        let mut fa = bessel_jn(n, a);
        let mut roots = Vec::new();
        let h = 0.05;
        while a < lam_max {
            let b = (a + h).min(lam_max);
            let fb = bessel_jn(n, b);
            if fa == 0.0 {
                roots.push(a);
            } else if fa * fb < 0.0 {
                let (mut lo, mut hi, mut flo) = (a, b, fa);
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if mid <= lo || mid >= hi {
                        break;
                    }
                    let fm = bessel_jn(n, mid);
                    if fm == 0.0 {
                        lo = mid;
                        hi = mid;
                        break;
                    }
                    if (fm < 0.0) == (flo < 0.0) {
                        lo = mid;
                        flo = fm;
                    } else {
                        hi = mid;
                    }
                }
                roots.push(0.5 * (lo + hi));
            }
            a = b;
            fa = fb;
        }
        if roots.is_empty() {
            break;
        }
        all.push(roots);
    }
    all
}
