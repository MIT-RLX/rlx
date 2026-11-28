// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SO(3) Clebsch–Gordan coefficients `⟨l1 m1; l2 m2 | l m⟩` (Condon–Shortley
//! phase), exact at every degree.
//!
//! Racah's alternating sum cancels catastrophically in floating point at
//! high degree. Pairing its six denominator factorials turns each term into
//! three binomials over one common denominator, so the sum is an exact
//! integer; the square of the 3j symbol is then an exact ratio of integers,
//! converted to f64 once at the end.

/// Unsigned little-endian base-2³² integer: just the operations the Racah
/// sum needs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Big(Vec<u32>);

impl Big {
    fn from_u64(v: u64) -> Self {
        let mut b = Big(vec![v as u32, (v >> 32) as u32]);
        b.trim();
        b
    }

    fn trim(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    fn add(&self, o: &Big) -> Big {
        let n = self.0.len().max(o.0.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let s = u64::from(*self.0.get(i).unwrap_or(&0))
                + u64::from(*o.0.get(i).unwrap_or(&0))
                + carry;
            out.push(s as u32);
            carry = s >> 32;
        }
        out.push(carry as u32);
        let mut b = Big(out);
        b.trim();
        b
    }

    /// `self − o`, requires `self ≥ o`.
    fn sub(&self, o: &Big) -> Big {
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0i64;
        for i in 0..self.0.len() {
            let mut d = i64::from(self.0[i]) - i64::from(*o.0.get(i).unwrap_or(&0)) - borrow;
            borrow = i64::from(d < 0);
            if d < 0 {
                d += 1 << 32;
            }
            out.push(d as u32);
        }
        debug_assert_eq!(borrow, 0, "Big::sub underflow");
        let mut b = Big(out);
        b.trim();
        b
    }

    fn mul(&self, o: &Big) -> Big {
        if self.is_zero() || o.is_zero() {
            return Big(Vec::new());
        }
        let mut out = vec![0u64; self.0.len() + o.0.len() + 1];
        for (i, &a) in self.0.iter().enumerate() {
            let mut carry = 0u64;
            for (j, &b) in o.0.iter().enumerate() {
                let t = out[i + j] + u64::from(a) * u64::from(b) + carry;
                out[i + j] = t & 0xffff_ffff;
                carry = t >> 32;
            }
            let mut k = i + o.0.len();
            while carry > 0 {
                let t = out[k] + carry;
                out[k] = t & 0xffff_ffff;
                carry = t >> 32;
                k += 1;
            }
        }
        let mut b = Big(out.into_iter().map(|v| v as u32).collect());
        b.trim();
        b
    }

    fn mul_small(&self, m: u32) -> Big {
        self.mul(&Big::from_u64(u64::from(m)))
    }

    fn cmp(&self, o: &Big) -> std::cmp::Ordering {
        self.0
            .len()
            .cmp(&o.0.len())
            .then_with(|| self.0.iter().rev().cmp(o.0.iter().rev()))
    }

    /// `(mantissa, exponent)` with `self ≈ mantissa · 2^exponent`. The top
    /// three limbs always carry more than 64 significant bits, so the
    /// mantissa is correctly rounded to f64 precision.
    fn to_f64_exp(&self) -> (f64, i64) {
        let n = self.0.len();
        let take = n.min(3);
        let mant = self.0[n - take..]
            .iter()
            .rev()
            .fold(0.0f64, |acc, &l| acc * 4294967296.0 + f64::from(l));
        (mant, 32 * (n - take) as i64)
    }
}

/// Integer tables up to a degree bound, shared across many coefficients.
pub(crate) struct Wigner {
    fact: Vec<Big>,
    binom: Vec<Vec<Big>>,
}

impl Wigner {
    /// Tables for every `l1, l2, l ≤ lmax`.
    pub fn new(lmax: usize) -> Self {
        let nf = 3 * lmax + 2;
        let mut fact = vec![Big::from_u64(1)];
        for k in 1..=nf {
            let next = fact[k - 1].mul_small(k as u32);
            fact.push(next);
        }
        let nb = 2 * lmax + 1;
        let mut binom: Vec<Vec<Big>> = Vec::with_capacity(nb + 1);
        for n in 0..=nb {
            let mut row = Vec::with_capacity(n + 1);
            for k in 0..=n {
                row.push(if k == 0 || k == n {
                    Big::from_u64(1)
                } else {
                    binom[n - 1][k - 1].add(&binom[n - 1][k])
                });
            }
            binom.push(row);
        }
        Self { fact, binom }
    }

    fn c(&self, n: i64, k: i64) -> Option<&Big> {
        if k < 0 || k > n {
            None
        } else {
            Some(&self.binom[n as usize][k as usize])
        }
    }

    /// Wigner 3j symbol `(j1 j2 j3; m1 m2 m3)`.
    pub fn three_j(&self, j1: i64, j2: i64, j3: i64, m1: i64, m2: i64, m3: i64) -> f64 {
        if m1 + m2 + m3 != 0 || m1.abs() > j1 || m2.abs() > j2 || m3.abs() > j3 {
            return 0.0;
        }
        if j3 < (j1 - j2).abs() || j3 > j1 + j2 {
            return 0.0;
        }
        let (a, b, c) = (j1 + j2 - j3, j1 - j2 + j3, -j1 + j2 + j3);
        let lo = 0.max(j2 - j3 - m1).max(j1 - j3 + m2);
        let hi = a.min(j1 - m1).min(j2 + m2);
        let (mut pos, mut neg) = (Big::from_u64(0), Big::from_u64(0));
        for t in lo..=hi {
            let (Some(x), Some(y), Some(z)) =
                (self.c(a, t), self.c(b, j1 - m1 - t), self.c(c, j2 + m2 - t))
            else {
                continue;
            };
            let term = x.mul(y).mul(z);
            if t % 2 == 0 {
                pos = pos.add(&term);
            } else {
                neg = neg.add(&term);
            }
        }
        let (num, num_sign) = match pos.cmp(&neg) {
            std::cmp::Ordering::Equal => return 0.0,
            std::cmp::Ordering::Greater => (pos.sub(&neg), 1.0),
            std::cmp::Ordering::Less => (neg.sub(&pos), -1.0),
        };
        let f = |k: i64| &self.fact[k as usize];
        let numer = num
            .mul(&num)
            .mul(f(j1 + m1))
            .mul(f(j1 - m1))
            .mul(f(j2 + m2))
            .mul(f(j2 - m2))
            .mul(f(j3 + m3))
            .mul(f(j3 - m3));
        let denom = f(j1 + j2 + j3 + 1).mul(f(a)).mul(f(b)).mul(f(c));
        let (mn, en) = numer.to_f64_exp();
        let (md, ed) = denom.to_f64_exp();
        let ratio = mn / md * 2f64.powi((en - ed) as i32);
        let phase = if (j1 - j2 - m3).rem_euclid(2) == 0 {
            1.0
        } else {
            -1.0
        };
        phase * num_sign * ratio.sqrt()
    }

    /// `⟨l1 m1; l2 m2 | l m⟩ = (−1)^{l1−l2+m} √(2l+1) (l1 l2 l; m1 m2 −m)`.
    pub fn cg(&self, l1: i64, m1: i64, l2: i64, m2: i64, l: i64, m: i64) -> f64 {
        let phase = if (l1 - l2 + m).rem_euclid(2) == 0 {
            1.0
        } else {
            -1.0
        };
        phase * ((2 * l + 1) as f64).sqrt() * self.three_j(l1, l2, l, m1, m2, -m)
    }
}

#[cfg(test)]
mod tests {
    use super::Wigner;

    #[test]
    fn known_values_and_orthogonality() {
        let w = Wigner::new(40);
        // ⟨1 0; 1 0 | 2 0⟩ = √(2/3), ⟨1 1; 1 −1 | 0 0⟩ = 1/√3.
        assert!((w.cg(1, 0, 1, 0, 2, 0) - (2.0f64 / 3.0).sqrt()).abs() < 1e-15);
        assert!((w.cg(1, 1, 1, -1, 0, 0) - 1.0 / 3f64.sqrt()).abs() < 1e-15);
        assert_eq!(w.cg(1, 0, 1, 0, 1, 0), 0.0);
        // Column orthonormality Σ_{m1} ⟨l1 m1; l2 m−m1 | l m⟩² = 1, at high degree.
        for (l1, l2, l, m) in [
            (3, 4, 5, 2),
            (20, 17, 30, -7),
            (40, 40, 40, 0),
            (40, 39, 1, 1),
        ] {
            let s: f64 = (-l1..=l1)
                .map(|m1| w.cg(l1, m1, l2, m - m1, l, m).powi(2))
                .sum();
            assert!((s - 1.0).abs() < 1e-12, "({l1},{l2},{l},{m}): {s}");
        }
    }
}
