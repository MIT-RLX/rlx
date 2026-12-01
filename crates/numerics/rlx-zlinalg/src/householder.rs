// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Householder reflectors `P = I - tau v v^H` (Hermitian and unitary).

use crate::{C64, ZMat};

/// A reflector acting on indices `start..start + v.len()`.
#[derive(Clone, Debug)]
pub(crate) struct Reflector {
    pub start: usize,
    pub v: Vec<C64>,
    pub tau: f64,
}

/// The reflector taking `x` to `beta e1`, and `beta`.
pub(crate) fn reflector(start: usize, x: &[C64]) -> (Reflector, C64) {
    let tail = x[1..].iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if tail == 0.0 {
        return (
            Reflector {
                start,
                v: vec![C64::ZERO; x.len()],
                tau: 0.0,
            },
            x[0],
        );
    }
    let scale = x
        .iter()
        .fold(0.0f64, |m, v| m.max(v.re.abs()).max(v.im.abs()));
    let norm = scale
        * x.iter()
            .map(|v| (v.re / scale).powi(2) + (v.im / scale).powi(2))
            .sum::<f64>()
            .sqrt();
    let phase = if x[0].is_zero() {
        C64::ONE
    } else {
        x[0] / x[0].abs()
    };
    let mut v = x.to_vec();
    v[0] = x[0] + phase * norm;
    let vnorm2: f64 = v.iter().map(|c| c.norm_sqr()).sum();
    (
        Reflector {
            start,
            v,
            tau: 2.0 / vnorm2,
        },
        -(phase * norm),
    )
}

impl Reflector {
    /// `A <- P A` on rows `start..`, columns `c0..`.
    pub fn apply_left(&self, a: &mut ZMat, c0: usize) {
        if self.tau == 0.0 {
            return;
        }
        let w = self.left_products(a, c0);
        for k in 0..self.v.len() {
            self.left_row(&mut a.row_mut(self.start + k)[c0..], k, &w);
        }
    }

    /// `tau v^H A` on rows `start..`, columns `c0..`: for all columns at
    /// once, a row at a time (the storage is row major), summed in the same
    /// order as column by column.
    pub fn left_products(&self, a: &ZMat, c0: usize) -> Vec<C64> {
        let mut w = vec![C64::ZERO; a.cols().saturating_sub(c0)];
        for (k, vk) in self.v.iter().enumerate() {
            let vk = vk.conj();
            for (w, x) in w.iter_mut().zip(&a.row(self.start + k)[c0..]) {
                *w += vk * *x;
            }
        }
        for w in &mut w {
            *w = *w * self.tau;
        }
        w
    }

    /// The row `start + k` of `P A` (columns `c0..`) from that of `A` and
    /// [`Reflector::left_products`] `w`; columns where `w` is zero are left
    /// as they are.
    #[inline]
    pub fn left_row(&self, row: &mut [C64], k: usize, w: &[C64]) {
        let vk = self.v[k];
        for (x, w) in row.iter_mut().zip(w) {
            if !w.is_zero() {
                *x -= vk * *w;
            }
        }
    }

    /// `A <- A P` on columns `start..`, rows `r0..`.
    pub fn apply_right(&self, a: &mut ZMat, r0: usize) {
        self.apply_right_after(a, r0, |_, _| {});
    }

    /// `A <- A P` on columns `start..`, rows `r0..`, with `before(i, row)`
    /// applied to each row first (so that both are done while the row is in
    /// the cache).
    pub fn apply_right_after(
        &self,
        a: &mut ZMat,
        r0: usize,
        mut before: impl FnMut(usize, &mut [C64]),
    ) {
        let (start, len) = (self.start, self.v.len());
        let (rows, cols) = (a.rows(), a.cols());
        let data = a.as_mut_slice();
        let tau = self.tau;
        // four rows at a time: each sum is in the same order as row by row,
        // and the four are independent (so they overlap)
        let mut i = r0;
        while i + 4 <= rows {
            let block = &mut data[i * cols..(i + 4) * cols];
            let (r0, rest) = block.split_at_mut(cols);
            let (r1, rest) = rest.split_at_mut(cols);
            let (r2, r3) = rest.split_at_mut(cols);
            let mut block = [r0, r1, r2, r3];
            for (r, row) in block.iter_mut().enumerate() {
                before(i + r, row);
            }
            if tau != 0.0 {
                let mut w = [C64::ZERO; 4];
                for (k, vk) in self.v.iter().enumerate() {
                    for r in 0..4 {
                        w[r] += block[r][start + k] * *vk;
                    }
                }
                for (row, w) in block.iter_mut().zip(w) {
                    Self::update_row(&mut row[start..start + len], &self.v, w * tau);
                }
            }
            i += 4;
        }
        while i < rows {
            let row = &mut data[i * cols..(i + 1) * cols];
            before(i, row);
            if tau != 0.0 {
                let row = &mut row[start..start + len];
                let mut w = C64::ZERO;
                for (x, vk) in row.iter().zip(&self.v) {
                    w += *x * *vk;
                }
                Self::update_row(row, &self.v, w * tau);
            }
            i += 1;
        }
    }

    /// `row <- row - w v^H`, nothing when `w` is zero.
    #[inline]
    fn update_row(row: &mut [C64], v: &[C64], w: C64) {
        if w.is_zero() {
            return;
        }
        for (x, vk) in row.iter_mut().zip(v) {
            *x -= w * vk.conj();
        }
    }
}
