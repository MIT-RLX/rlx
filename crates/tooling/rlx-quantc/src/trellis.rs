// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bitshift trellis codes (QTIP; LookAtMyQuant's `tr*` codes): `k` bits per
//! weight at close to the Gaussian rate–distortion bound.
//!
//! A sequence of `t` weights, divided by its RMS, is coded as a walk on a
//! trellis of `2^l` states: each weight shifts `k` new bits into an `l`-bit
//! state, and the weight decodes to `value(state)`, a pseudo-Gaussian of the
//! state (QTIP's "1MAD" hash). A Viterbi search finds the walk of least
//! squared error. Stored: the start state (`l` bits), `k` bits per weight
//! and a 16-bit scale per sequence.
//!
//! This is a measurement code: RLX has no trellis decode kernel, so a plan
//! that chooses it is for study (what the bits would buy), not for a file.

use anyhow::{Result, ensure};

/// A trellis code: `k` bits per weight, `l` state bits, sequences of `t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trellis {
    pub k: u32,
    pub l: u32,
    pub t: usize,
}

impl Trellis {
    pub const fn new(k: u32) -> Self {
        Self { k, l: 12, t: 256 }
    }

    /// Bits per weight, overheads included.
    pub fn bits_per_weight(&self) -> f64 {
        self.k as f64 + (self.l as f64 + 16.0) / self.t as f64
    }

    /// QTIP's 1MAD value of a state: an LCG step, its four bytes summed,
    /// centred and scaled to unit variance.
    pub fn value(state: u32) -> f32 {
        let x = state.wrapping_mul(34_038_481).wrapping_add(76_625_530);
        let s: u32 = x.to_le_bytes().iter().map(|&b| b as u32).sum();
        (s as f32 - 510.0) / 147.8
    }

    /// `w` (whole sequences of `t`) at this code, decoded.
    pub fn round_trip(&self, w: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            self.k >= 1 && self.k < self.l && self.l <= 20,
            "trellis: 1 ≤ k < l ≤ 20"
        );
        ensure!(
            w.len().is_multiple_of(self.t),
            "trellis: {} values, sequences of {}",
            w.len(),
            self.t
        );
        let seqs: Vec<&[f32]> = w.chunks(self.t).collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = seqs.len().div_ceil(threads);
        let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
            let hs: Vec<_> = seqs
                .chunks(per.max(1))
                .map(|group| {
                    s.spawn(move || {
                        group
                            .iter()
                            .flat_map(|q| self.sequence(q))
                            .collect::<Vec<f32>>()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        Ok(parts.concat())
    }

    /// One sequence: Viterbi over the trellis, at the scale of its RMS.
    fn sequence(&self, w: &[f32]) -> Vec<f32> {
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
        let scale = half::f16::from_f32(rms).to_f32();
        if scale == 0.0 {
            return vec![0.0; w.len()];
        }
        let n = 1usize << self.l;
        let mask = (n - 1) as u32;
        let fan = 1usize << self.k;
        let shift = self.l - self.k;
        let vals: Vec<f32> = (0..n as u32).map(Self::value).collect();
        let mut cost: Vec<f32> = (0..n).map(|s| (w[0] / scale - vals[s]).powi(2)).collect();
        let mut next = vec![0f32; n];
        // back[t][s] = the high bits of the predecessor of `s` at step `t`.
        let mut back = vec![0u8; (w.len() - 1) * n];
        for (step, &x) in w.iter().enumerate().skip(1) {
            let z = x / scale;
            let b = &mut back[(step - 1) * n..step * n];
            for s in 0..n as u32 {
                let low = s >> self.k;
                let (mut best, mut arg) = (f32::INFINITY, 0u8);
                for h in 0..fan as u32 {
                    let p = (low | (h << shift)) & mask;
                    let c = cost[p as usize];
                    if c < best {
                        best = c;
                        arg = h as u8;
                    }
                }
                next[s as usize] = best + (z - vals[s as usize]).powi(2);
                b[s as usize] = arg;
            }
            std::mem::swap(&mut cost, &mut next);
        }
        let mut s = (0..n).min_by(|&a, &b| cost[a].total_cmp(&cost[b])).unwrap() as u32;
        let mut out = vec![0f32; w.len()];
        for step in (0..w.len()).rev() {
            out[step] = vals[s as usize] * scale;
            if step > 0 {
                let h = back[(step - 1) * n + s as usize] as u32;
                s = ((s >> self.k) | (h << shift)) & mask;
            }
        }
        out
    }
}
