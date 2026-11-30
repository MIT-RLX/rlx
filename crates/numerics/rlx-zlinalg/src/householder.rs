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
        for j in c0..a.cols() {
            let mut w = C64::ZERO;
            for (k, vk) in self.v.iter().enumerate() {
                w += vk.conj() * a[(self.start + k, j)];
            }
            let w = w * self.tau;
            if w.is_zero() {
                continue;
            }
            for (k, vk) in self.v.iter().enumerate() {
                a[(self.start + k, j)] -= *vk * w;
            }
        }
    }

    /// `A <- A P` on columns `start..`, rows `r0..`.
    pub fn apply_right(&self, a: &mut ZMat, r0: usize) {
        if self.tau == 0.0 {
            return;
        }
        for i in r0..a.rows() {
            let mut w = C64::ZERO;
            for (k, vk) in self.v.iter().enumerate() {
                w += a[(i, self.start + k)] * *vk;
            }
            let w = w * self.tau;
            if w.is_zero() {
                continue;
            }
            for (k, vk) in self.v.iter().enumerate() {
                a[(i, self.start + k)] -= w * vk.conj();
            }
        }
    }
}
