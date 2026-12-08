// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-feature affine 8-bit codes (rinnd's `sq8`), scored asymmetrically.
//!
//! Feature `j` maps as `x_j ≈ o_j + s_j · c_j`, `c_j ∈ 0..=255`, fitted to the
//! feature's range. A query is turned once into `f32` weights `u` and a
//! constant, after which each code row costs one `f32 × u8` dot product
//! ([`crate::distance::dot_u8`]) — a quarter of the memory traffic of `f32`
//! rows:
//!
//! * squared euclidean: `‖q − x̂‖² = ‖q − o‖² − 2⟨s⊙(q − o), c⟩ + ‖s⊙c‖²`,
//!   the last term stored per row;
//! * dot: `⟨q, x̂⟩ = ⟨q, o⟩ + ⟨s⊙q, c⟩`.
//!
//! Code distances steer the search; the best candidates are reranked with
//! exact distances.

use rayon::prelude::*;

use crate::distance::{Kernel, dot, dot_u8, dot_u8_4};

#[derive(Clone, Debug, Default)]
pub struct Sq8 {
    dim: usize,
    offset: Vec<f32>,
    scale: Vec<f32>,
    codes: Vec<u8>,
    /// `‖s ⊙ c‖²` per row (squared euclidean only).
    row_sq: Vec<f32>,
    kernel: Option<Kernel>,
}

/// A query prepared for [`Sq8`] distances.
#[derive(Clone, Debug, Default)]
pub struct Sq8Query {
    u: Vec<f32>,
    constant: f32,
}

impl Sq8 {
    /// Fit per-feature ranges to `data` and encode it.
    pub fn fit(data: &[f32], dim: usize, kernel: Kernel) -> Self {
        let n = data.len() / dim;
        let mut lo = vec![f32::INFINITY; dim];
        let mut hi = vec![f32::NEG_INFINITY; dim];
        for r in data.chunks_exact(dim) {
            for j in 0..dim {
                lo[j] = lo[j].min(r[j]);
                hi[j] = hi[j].max(r[j]);
            }
        }
        if n == 0 {
            lo.fill(0.0);
            hi.fill(0.0);
        }
        let scale: Vec<f32> = lo
            .iter()
            .zip(&hi)
            .map(|(l, h)| ((h - l) / 255.0).max(f32::MIN_POSITIVE))
            .collect();
        let mut q = Sq8 {
            dim,
            offset: lo,
            scale,
            codes: Vec::new(),
            row_sq: Vec::new(),
            kernel: Some(kernel),
        };
        q.codes = vec![0; n * dim];
        q.row_sq = vec![0.0; n];
        let (offset, scale) = (&q.offset, &q.scale);
        q.codes
            .par_chunks_mut(dim)
            .zip(q.row_sq.par_iter_mut())
            .zip(data.par_chunks(dim))
            .for_each(|((c, sq), x)| *sq = encode(x, offset, scale, c));
        q
    }

    /// Append a row (values outside the fitted range get the end codes).
    pub fn push(&mut self, x: &[f32]) {
        let start = self.codes.len();
        self.codes.resize(start + self.dim, 0);
        let sq = encode(x, &self.offset, &self.scale, &mut self.codes[start..]);
        self.row_sq.push(sq);
    }

    pub fn len(&self) -> usize {
        self.row_sq.len()
    }

    pub fn is_empty(&self) -> bool {
        self.row_sq.is_empty()
    }

    pub fn storage_bytes(&self) -> usize {
        self.codes.len() + 4 * (self.row_sq.len() + 2 * self.dim)
    }

    #[inline]
    pub fn row(&self, i: u32) -> &[u8] {
        &self.codes[i as usize * self.dim..(i as usize + 1) * self.dim]
    }

    /// Reorder rows: row `new` takes old row `order[new]`.
    pub fn permute(&mut self, order: &[u32]) {
        let dim = self.dim;
        let mut codes = vec![0u8; self.codes.len()];
        codes
            .par_chunks_mut(dim)
            .zip(order.par_iter())
            .for_each(|(c, &o)| {
                c.copy_from_slice(&self.codes[o as usize * dim..(o as usize + 1) * dim])
            });
        self.codes = codes;
        self.row_sq = order.iter().map(|&o| self.row_sq[o as usize]).collect();
    }

    /// Prepare `query` (already normalised for cosine).
    pub fn prepare(&self, query: &[f32], out: &mut Sq8Query) {
        out.u.clear();
        match self.kernel.unwrap_or(Kernel::SqL2) {
            Kernel::SqL2 => {
                let mut c = 0.0;
                for j in 0..self.dim {
                    let t = query[j] - self.offset[j];
                    c += t * t;
                    out.u.push(-2.0 * self.scale[j] * t);
                }
                out.constant = c;
            }
            Kernel::OneMinusDot | Kernel::NegDot => {
                out.u
                    .extend(query.iter().zip(&self.scale).map(|(q, s)| q * s));
                out.constant = dot(query, &self.offset);
            }
        }
    }

    #[inline]
    fn finish(&self, q: &Sq8Query, i: u32, raw: f32) -> f32 {
        match self.kernel.unwrap_or(Kernel::SqL2) {
            Kernel::SqL2 => q.constant + raw + self.row_sq[i as usize],
            Kernel::OneMinusDot => 1.0 - (q.constant + raw),
            Kernel::NegDot => -(q.constant + raw),
        }
    }

    /// Approximate distance from a prepared query to row `i`.
    #[inline]
    pub fn distance(&self, q: &Sq8Query, i: u32) -> f32 {
        self.finish(q, i, dot_u8(&q.u, self.row(i)))
    }

    /// [`Self::distance`] for four rows.
    #[inline]
    pub fn distance4(&self, q: &Sq8Query, ids: [u32; 4]) -> [f32; 4] {
        let raw = dot_u8_4(&q.u, ids.map(|i| self.row(i)));
        [0, 1, 2, 3].map(|r| self.finish(q, ids[r], raw[r]))
    }
}

/// Encode `x` into `c`; returns the row term `‖s ⊙ c‖²`.
fn encode(x: &[f32], offset: &[f32], scale: &[f32], c: &mut [u8]) -> f32 {
    let mut sq = 0.0;
    for j in 0..x.len() {
        let code = ((x[j] - offset[j]) / scale[j]).round().clamp(0.0, 255.0);
        c[j] = code as u8;
        let v = scale[j] * code;
        sq += v * v;
    }
    sq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_distances_track_exact_distances() {
        let dim = 40;
        let data: Vec<f32> = (0..200 * dim)
            .map(|i| ((i * 7919) % 1000) as f32 / 100.0 - 5.0)
            .collect();
        let q: Vec<f32> = (0..dim).map(|j| (j as f32 * 0.3).sin()).collect();
        for kernel in [Kernel::SqL2, Kernel::NegDot] {
            let codes = Sq8::fit(&data, dim, kernel);
            let mut pq = Sq8Query::default();
            codes.prepare(&q, &mut pq);
            for i in 0..200u32 {
                let exact = kernel.distance(&q, &data[i as usize * dim..(i as usize + 1) * dim]);
                let approx = codes.distance(&pq, i);
                assert!(
                    (exact - approx).abs() < 0.05 * exact.abs().max(10.0),
                    "{kernel:?} row {i}: {exact} vs {approx}"
                );
            }
            let four = codes.distance4(&pq, [3, 1, 4, 1]);
            assert_eq!(four[0].to_bits(), codes.distance(&pq, 3).to_bits());
        }
    }
}
