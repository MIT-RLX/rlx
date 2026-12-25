// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `C = A·Bᵀ` for many rows of A and a B that is unpacked on the way, on
//! x86-64 with AVX-512.
//!
//! B's rows are written straight into the kernel's layout, a cache-sized piece
//! at a time, and A is read in place. A general GEMM called per strip of B
//! instead unpacks B, packs it again, and packs all of A for every strip.

use std::arch::x86_64::*;

/// Depth of a piece; what `fill` writes at once.
pub(crate) const DEPTH: usize = 512;
/// Rows of B taken by one call, at most: side by side they fill three registers.
/// Wider pieces crowd L2, which two threads share, and were slower.
pub(crate) const PANEL: usize = 48;
/// Rows of A per tile. With three sums each, all 32 registers are in use.
const TILE: usize = 8;

pub(crate) fn available() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

thread_local! {
    /// The unpacked piece. Kept: fresh pages for every strip cost as much as
    /// unpacking into them.
    static PIECE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `c[i·ldc + j] = Σ a[i·k + p]·b_j[p]` for the `m` rows of A and `n <= PANEL`
/// rows of B, where `fill(j, p, out)` writes `b_j[p..p + out.len()]`. `k` is a
/// multiple of 16.
///
/// # Safety
/// AVX-512F is there ([`available`]) and `c` is writable for `n` floats at each
/// of the `m` row starts.
pub(crate) unsafe fn panel_gemm(
    a: &[f32],
    m: usize,
    n: usize,
    k: usize,
    c: *mut f32,
    ldc: usize,
    fill: impl Fn(usize, usize, &mut [f32]),
) {
    assert!(a.len() >= m * k && n <= PANEL && k.is_multiple_of(16));
    PIECE.with_borrow_mut(|piece| {
        piece.resize(PANEL * DEPTH, 0.0);
        let mut rows = [[0f32; DEPTH]; 16];
        for p in (0..k).step_by(DEPTH) {
            let depth = DEPTH.min(k - p);
            for j in (0..n).step_by(16) {
                let some = 16.min(n - j);
                for (l, row) in rows[..some].iter_mut().enumerate() {
                    fill(j + l, p, &mut row[..depth]);
                }
                let rows = rows.each_ref().map(|r| r.as_ptr());
                // SAFETY: `depth` rows of the panel, 16 of its 48 columns. A
                // short last group leaves stale columns, which are not stored.
                unsafe { interleave(rows, depth, piece[j..].as_mut_ptr()) };
            }
            for i in (0..m).step_by(TILE) {
                // SAFETY: rows i.. of A hold `k >= p + depth` floats, the panel
                // `depth` rows of 48; the caller vouches for C.
                unsafe {
                    let (a, b) = (a.as_ptr().add(i * k + p), piece.as_ptr());
                    let c = c.add(i * ldc);
                    tile::<3>((m - i).min(TILE), a, k, b, depth, c, ldc, n, p == 0);
                }
            }
        }
    });
}

/// `out[p·PANEL + l] = rows[l][p]` for `p < depth`, a multiple of 16, by 16×16
/// transposes.
///
/// # Safety
/// AVX-512F is there, each row holds `depth` floats and `out` that many rows.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn interleave(rows: [*const f32; 16], depth: usize, out: *mut f32) {
    for p in (0..depth).step_by(16) {
        let mut r = [_mm512_setzero_ps(); 16];
        for (r, row) in r.iter_mut().zip(rows) {
            // SAFETY: `p + 16 <= depth`.
            *r = unsafe { _mm512_loadu_ps(row.add(p)) };
        }
        // Pairs, then fours, within 128-bit lanes; then the lanes.
        let mut t = r;
        for i in (0..16).step_by(2) {
            t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
            t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
        }
        for i in (0..16).step_by(4) {
            r[i] = _mm512_shuffle_ps::<0x44>(t[i], t[i + 2]);
            r[i + 1] = _mm512_shuffle_ps::<0xEE>(t[i], t[i + 2]);
            r[i + 2] = _mm512_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
            r[i + 3] = _mm512_shuffle_ps::<0xEE>(t[i + 1], t[i + 3]);
        }
        for i in 0..4 {
            let (ac, bd) = (
                _mm512_shuffle_f32x4::<0x88>(r[i], r[i + 4]),
                _mm512_shuffle_f32x4::<0xDD>(r[i], r[i + 4]),
            );
            let (eg, fh) = (
                _mm512_shuffle_f32x4::<0x88>(r[i + 8], r[i + 12]),
                _mm512_shuffle_f32x4::<0xDD>(r[i + 8], r[i + 12]),
            );
            let lanes = [
                _mm512_shuffle_f32x4::<0x88>(ac, eg),
                _mm512_shuffle_f32x4::<0x88>(bd, fh),
                _mm512_shuffle_f32x4::<0xDD>(ac, eg),
                _mm512_shuffle_f32x4::<0xDD>(bd, fh),
            ];
            for (q, v) in lanes.into_iter().enumerate() {
                // SAFETY: row `p + 4q + i < depth` of the panel.
                unsafe { _mm512_storeu_ps(out.add((p + 4 * q + i) * PANEL), v) };
            }
        }
    }
}

/// `rows` of A, `lda` apart, by one panel of `V` registers a row, the first
/// `cols` columns stored over C (`first`) or added to it. The sums of
/// `rows·V` registers, the panel's `V` and one more must fit in 32.
///
/// # Safety
/// AVX-512F is there; A holds `depth` floats at each row, the panel `depth` rows
/// of `16·V`, and C is writable for `cols` floats at each of its `rows`, `ldc` apart.
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn tile<const V: usize>(
    rows: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    depth: usize,
    c: *mut f32,
    ldc: usize,
    cols: usize,
    first: bool,
) {
    // SAFETY: passed on.
    unsafe {
        match rows {
            1 => tile_of::<1, V>(a, lda, b, depth, c, ldc, cols, first),
            2 => tile_of::<2, V>(a, lda, b, depth, c, ldc, cols, first),
            3 => tile_of::<3, V>(a, lda, b, depth, c, ldc, cols, first),
            4 => tile_of::<4, V>(a, lda, b, depth, c, ldc, cols, first),
            5 => tile_of::<5, V>(a, lda, b, depth, c, ldc, cols, first),
            6 => tile_of::<6, V>(a, lda, b, depth, c, ldc, cols, first),
            7 => tile_of::<7, V>(a, lda, b, depth, c, ldc, cols, first),
            8 => tile_of::<8, V>(a, lda, b, depth, c, ldc, cols, first),
            _ => unreachable!("a tile of {rows} rows"),
        }
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_of<const R: usize, const V: usize>(
    a: *const f32,
    lda: usize,
    b: *const f32,
    depth: usize,
    c: *mut f32,
    ldc: usize,
    cols: usize,
    first: bool,
) {
    let mut acc = [[_mm512_setzero_ps(); V]; R];
    // SAFETY: the extents are the caller's; masked lanes are not touched.
    unsafe {
        for p in 0..depth {
            let b = b.add(p * V * 16);
            let mut bv = [_mm512_setzero_ps(); V];
            for (v, bv) in bv.iter_mut().enumerate() {
                *bv = _mm512_loadu_ps(b.add(16 * v));
            }
            for (r, acc) in acc.iter_mut().enumerate() {
                let av = _mm512_set1_ps(*a.add(r * lda + p));
                for (s, b) in acc.iter_mut().zip(bv) {
                    *s = _mm512_fmadd_ps(av, b, *s);
                }
            }
        }
        for (r, acc) in acc.into_iter().enumerate() {
            for (v, mut s) in acc.into_iter().enumerate() {
                let mask = lanes(cols.saturating_sub(16 * v));
                let c = c.wrapping_add(r * ldc + 16 * v);
                if !first {
                    s = _mm512_add_ps(s, _mm512_maskz_loadu_ps(mask, c));
                }
                _mm512_mask_storeu_ps(c, mask, s);
            }
        }
    }
}

/// The first `n` lanes, all 16 at most.
pub(crate) fn lanes(n: usize) -> __mmask16 {
    ((1u32 << n.min(16)) - 1) as __mmask16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole and partial tiles, panels and pieces, against an f64 product.
    #[test]
    fn matches_a_plain_product() {
        if !available() {
            return;
        }
        for (m, k, n) in [
            (1, 16, 1),
            (7, 256, 48),
            (13, 528, 33),
            (16, 1024, PANEL),
            (70, 288, 17),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.11).cos()).collect();
            let ldc = n + 3;
            let mut c = vec![7f32; m * ldc];
            // SAFETY: `c` holds `m` rows of `ldc >= n` floats.
            unsafe {
                panel_gemm(&a, m, n, k, c.as_mut_ptr(), ldc, |j, p, out| {
                    out.copy_from_slice(&b[j * k + p..][..out.len()]);
                });
            }
            for (at, got) in c.iter().enumerate() {
                let (i, j) = (at / ldc, at % ldc);
                let want: f64 = if j < n {
                    (0..k)
                        .map(|p| f64::from(a[i * k + p]) * f64::from(b[j * k + p]))
                        .sum()
                } else {
                    7.0
                };
                assert!(
                    (f64::from(*got) - want).abs() < 1e-3,
                    "m{m} k{k} n{n} [{i},{j}]: {got} vs {want}"
                );
            }
        }
    }
}
