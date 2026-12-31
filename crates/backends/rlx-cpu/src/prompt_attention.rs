// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Causal attention of many query rows (a prompt), on x86-64 with AVX-512.
//!
//! A task takes a block of query rows of every head that shares one key/value
//! head, so those keys and values are packed once for all of them, and scores
//! only the keys the block may see. A general GEMM packs them again per head,
//! product and block of rows, from rows a page or so apart.

use crate::panel_gemm::{PANEL, interleave, lanes, tile};
use std::arch::x86_64::*;

/// Query rows per task, over all heads that share its keys. Independent of the
/// thread count, so the result is too.
const ROWS: usize = 128;
/// Rows of values packed at once.
const VALUES: usize = 256;
/// Registers across a piece of values, and the rows of scores they leave
/// registers for.
const WIDE: usize = 4;
const TILE: usize = 6;

/// `[batch, seq, heads, dim]` operands with the strides of their rows. The
/// queries are the last `q_s` of the `k_s` positions.
pub(crate) struct Prompt<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub batch: usize,
    pub q_s: usize,
    pub k_s: usize,
    pub nh: usize,
    /// Query heads per key/value head.
    pub group: usize,
    pub dh: usize,
    pub dh_v: usize,
    pub qrs: usize,
    pub krs: usize,
    pub vrs: usize,
    pub scale: f32,
    pub softcap: f32,
}

#[derive(Default)]
struct Scratch {
    q: Vec<f32>,
    keys: Vec<f32>,
    scores: Vec<f32>,
    values: Vec<f32>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

/// `v` with room for `n` floats, whatever they hold.
fn room(v: &mut Vec<f32>, n: usize) -> &mut [f32] {
    if v.len() < n {
        v.resize(n, 0.0);
    }
    &mut v[..n]
}

impl Prompt<'_> {
    pub(crate) fn supported(&self) -> bool {
        self.dh.is_multiple_of(16)
            && self.nh.is_multiple_of(self.group)
            && self.k_s >= self.q_s
            && crate::panel_gemm::available()
    }

    /// Write `[batch, q_s, nh·dh_v]`. Needs [`Self::supported`].
    pub(crate) fn attend(&self, out: &mut [f32]) {
        assert!(self.supported());
        let (b, nh, kv_heads) = (self.batch, self.nh, self.nh / self.group);
        assert!(self.q.len() >= b * self.q_s * self.qrs && self.qrs >= nh * self.dh);
        assert!(self.k.len() >= b * self.k_s * self.krs && self.krs >= kv_heads * self.dh);
        assert!(self.v.len() >= b * self.k_s * self.vrs && self.vrs >= kv_heads * self.dh_v);
        assert!(out.len() >= b * self.q_s * nh * self.dh_v);
        let rows = (ROWS / self.group).max(16);
        let blocks = self.q_s.div_ceil(rows);
        let per_block = b * kv_heads;
        let out = out.as_mut_ptr() as usize;
        crate::pool::par_claim(per_block * blocks, &|t| {
            // The last rows see the most keys: longest tasks first.
            let q0 = (blocks - 1 - t / per_block) * rows;
            let (batch, kv) = (t % per_block / kv_heads, t % per_block % kv_heads);
            SCRATCH.with_borrow_mut(|s| {
                // SAFETY: AVX-512F is there and the extents were checked; a task
                // writes its own heads' columns of its own rows.
                unsafe { self.block(batch, kv, q0, rows.min(self.q_s - q0), s, out as *mut f32) }
            });
        });
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn block(
        &self,
        batch: usize,
        kv: usize,
        q0: usize,
        rows: usize,
        s: &mut Scratch,
        out: *mut f32,
    ) {
        let (dh, dh_v, heads) = (self.dh, self.dh_v, self.group);
        let before = self.k_s - self.q_s + q0;
        let keys = before + rows;
        // The heads' queries below each other, without the gaps between rows.
        let q = room(&mut s.q, heads * rows * dh);
        for (i, to) in q.chunks_exact_mut(dh).enumerate() {
            let (h, r) = (kv * heads + i / rows, q0 + i % rows);
            let at = (batch * self.q_s + r) * self.qrs + h * dh;
            to.copy_from_slice(&self.q[at..][..dh]);
        }
        let scores = room(&mut s.scores, heads * rows * keys);
        let panel = room(&mut s.keys, PANEL * dh);
        let key = |j: usize| self.k[(batch * self.k_s + j) * self.krs + kv * dh..][..dh].as_ptr();
        for j0 in (0..keys).step_by(PANEL) {
            let cols = PANEL.min(keys - j0);
            for l in (0..cols).step_by(16) {
                let mut some = [key(keys - 1); 16];
                for (i, row) in some.iter_mut().enumerate().take(cols - l) {
                    *row = key(j0 + l + i);
                }
                // SAFETY: every row holds `dh` floats, the panel `dh` rows.
                unsafe { interleave(some, dh, panel[l..].as_mut_ptr()) };
            }
            for i in (0..heads * rows).step_by(8) {
                let n = 8.min(heads * rows - i);
                // SAFETY: `n` rows of `q` and of `scores`, `cols` columns from j0.
                unsafe {
                    let c = scores.as_mut_ptr().add(i * keys + j0);
                    tile::<3>(
                        n,
                        q[i * dh..].as_ptr(),
                        dh,
                        panel.as_ptr(),
                        dh,
                        c,
                        keys,
                        cols,
                        true,
                    );
                }
            }
        }
        for (i, row) in scores.chunks_exact_mut(keys).enumerate() {
            let (seen, hidden) = row.split_at_mut(before + i % rows + 1);
            self.softmax(seen);
            hidden.fill(0.0);
        }
        let piece = room(&mut s.values, VALUES * WIDE * 16);
        for j0 in (0..keys).step_by(VALUES) {
            let depth = VALUES.min(keys - j0);
            for d0 in (0..dh_v).step_by(WIDE * 16) {
                let cols = (WIDE * 16).min(dh_v - d0);
                for (j, to) in piece
                    .as_chunks_mut::<{ WIDE * 16 }>()
                    .0
                    .iter_mut()
                    .enumerate()
                    .take(depth)
                {
                    let at = (batch * self.k_s + j0 + j) * self.vrs + kv * dh_v + d0;
                    to[..cols].copy_from_slice(&self.v[at..][..cols]);
                }
                for h in 0..heads {
                    for r in (0..rows).step_by(TILE) {
                        let hs = self.nh * dh_v;
                        let at = (batch * self.q_s + q0 + r) * hs + (kv * heads + h) * dh_v + d0;
                        // SAFETY: rows r.. of this head's scores and output.
                        unsafe {
                            let a = scores.as_ptr().add((h * rows + r) * keys + j0);
                            let (n, b) = (TILE.min(rows - r), piece.as_ptr());
                            tile::<WIDE>(n, a, keys, b, depth, out.add(at), hs, cols, j0 == 0);
                        }
                    }
                }
            }
        }
    }

    /// Scores of one row to weights.
    #[target_feature(enable = "avx512f")]
    fn softmax(&self, row: &mut [f32]) {
        let mut scale = self.scale;
        if self.softcap > 0.0 {
            row.iter_mut().for_each(|s| *s *= scale);
            crate::thunk::apply_softcap(row, self.softcap);
            scale = 1.0;
        }
        let scale = _mm512_set1_ps(scale);
        let mut max = _mm512_set1_ps(f32::NEG_INFINITY);
        for c in row.chunks_mut(16) {
            let m = lanes(c.len());
            // SAFETY: the mask covers `c`, here and below.
            unsafe {
                let x = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, c.as_ptr()), scale);
                max = _mm512_mask_max_ps(max, m, max, x);
                _mm512_mask_storeu_ps(c.as_mut_ptr(), m, x);
            }
        }
        let max = _mm512_set1_ps(_mm512_reduce_max_ps(max));
        let mut sum = _mm512_setzero_ps();
        for c in row.chunks_mut(16) {
            let m = lanes(c.len());
            unsafe {
                let x = _mm512_maskz_loadu_ps(m, c.as_ptr());
                let e = _mm512_maskz_mov_ps(m, exp(_mm512_sub_ps(x, max)));
                sum = _mm512_add_ps(sum, e);
                _mm512_mask_storeu_ps(c.as_mut_ptr(), m, e);
            }
        }
        let inv = 1.0 / _mm512_reduce_add_ps(sum);
        row.iter_mut().for_each(|w| *w *= inv);
    }
}

/// `e^x` for `x <= 0`: [`crate::kernels::avx2_exp8`] in sixteen lanes.
#[target_feature(enable = "avx512f")]
#[allow(clippy::excessive_precision)]
fn exp(x: __m512) -> __m512 {
    let some = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(x, _mm512_set1_ps(-87.3));
    let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
        _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)),
    );
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6), r);
    let mut p = _mm512_set1_ps(0.001388888888888889);
    for c in [
        0.008333333333333333,
        0.041666666666666664,
        0.16666666666666666,
        0.5,
        1.0,
        1.0,
    ] {
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
    }
    _mm512_maskz_scalef_ps(some, p, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shared and own key/value heads, a cache before the queries, partial
    /// blocks and pieces, against attention spelled out in f64.
    #[test]
    fn matches_plain_attention() {
        for (batch, q_s, k_s, nh, group, dh, dh_v) in [
            (1, 150, 150, 4, 2, 32, 32),
            (2, 70, 91, 3, 1, 16, 24),
            (1, 9, 300, 4, 4, 48, 80),
        ] {
            let kv = nh / group;
            let (qrs, krs, vrs) = (nh * dh + 5, kv * dh, kv * dh_v + 16);
            let fill = |n: usize, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
            let q = fill(batch * q_s * qrs, 0.37);
            let k = fill(batch * k_s * krs, 0.23);
            let v = fill(batch * k_s * vrs, 0.11);
            for softcap in [0.0, 2.0] {
                let p = Prompt {
                    q: &q,
                    k: &k,
                    v: &v,
                    batch,
                    q_s,
                    k_s,
                    nh,
                    group,
                    dh,
                    dh_v,
                    qrs,
                    krs,
                    vrs,
                    scale: 0.7,
                    softcap,
                };
                if !p.supported() {
                    return;
                }
                let mut out = vec![9f32; batch * q_s * nh * dh_v];
                p.attend(&mut out);
                for (at, got) in out.iter().enumerate() {
                    let (d, h) = (at % dh_v, at / dh_v % nh);
                    let (r, b) = (at / dh_v / nh % q_s, at / dh_v / nh / q_s);
                    let score = |j: usize| {
                        let s: f64 = (0..dh)
                            .map(|e| {
                                f64::from(q[(b * q_s + r) * qrs + h * dh + e])
                                    * f64::from(k[(b * k_s + j) * krs + h / group * dh + e])
                            })
                            .sum::<f64>()
                            * f64::from(0.7f32);
                        let cap = f64::from(softcap);
                        if cap > 0.0 { cap * (s / cap).tanh() } else { s }
                    };
                    let w: Vec<f64> = (0..=k_s - q_s + r).map(|j| score(j).exp()).collect();
                    let want = w
                        .iter()
                        .enumerate()
                        .map(|(j, w)| w * f64::from(v[(b * k_s + j) * vrs + h / group * dh_v + d]))
                        .sum::<f64>()
                        / w.iter().sum::<f64>();
                    assert!(
                        (f64::from(*got) - want).abs() < 2e-5,
                        "q{q_s} k{k_s} h{nh}/{group} cap {softcap} [{b},{r},{h},{d}]: {got} vs {want}"
                    );
                }
            }
        }
    }
}
