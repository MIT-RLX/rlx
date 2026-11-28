// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A quantized tensor's **grid**: every value it can hold, with its blocks'
//! scales as they are. Each element decodes as `s · q + o`, `q` an integer
//! code in `[lo, hi]`, `s` and `o` its block's (Q8_0: `d`, 0; Q4_K / Q5_K:
//! `d·sc`, `−dmin·m`; Q6_K: `d·sc`, 0). [`grid`] gives each element's `s`
//! and `o`; [`recode`] writes new values onto the same grid — the nearest
//! code, the scales kept — so a tensor changed by a small update (a
//! fine-tune merged in) is stored at its type again without a new
//! quantization: training against [`snap`] (the same rounding) is what the
//! recoded tensor computes.

use anyhow::{Result, bail, ensure};

use crate::{GgmlType, K_SCALE_SIZE, QK_K, QK8_0, read_f16_le};

/// Each element's scale and offset, and the codes' range.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
    pub lo: i32,
    pub hi: i32,
}

/// The types with a grid.
pub fn has_grid(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
    )
}

fn range(t: GgmlType) -> Result<(i32, i32)> {
    Ok(match t {
        GgmlType::Q8_0 => (-128, 127),
        GgmlType::Q4K => (0, 15),
        GgmlType::Q5K => (0, 31),
        GgmlType::Q6K => (-32, 31),
        other => bail!("{other:?} has no grid here (Q8_0, Q4_K, Q5_K, Q6_K)"),
    })
}

fn block_bytes(t: GgmlType) -> usize {
    match t {
        GgmlType::Q8_0 => 2 + QK8_0,
        GgmlType::Q4K => 4 + K_SCALE_SIZE + QK_K / 2,
        GgmlType::Q5K => 4 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2,
        GgmlType::Q6K => QK_K / 2 + QK_K / 4 + QK_K / 16 + 2,
        _ => 0,
    }
}

fn block_len(t: GgmlType) -> usize {
    if t == GgmlType::Q8_0 { QK8_0 } else { QK_K }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Each element of one block: `(index in the block, s, o)`, and a writer of
/// its code. The element order is the decoder's.
fn walk(t: GgmlType, block: &mut [u8], mut each: impl FnMut(usize, f32, f32, &mut dyn FnMut(i32))) {
    match t {
        GgmlType::Q8_0 => {
            let d = read_f16_le(&block[..2]);
            for i in 0..QK8_0 {
                each(i, d, 0.0, &mut |q| block[2 + i] = q as i8 as u8);
            }
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let d = read_f16_le(&block[0..2]);
            let dmin = read_f16_le(&block[2..4]);
            let mut sc = [0u8; K_SCALE_SIZE];
            sc.copy_from_slice(&block[4..4 + K_SCALE_SIZE]);
            let five = t == GgmlType::Q5K;
            let qh_at = 4 + K_SCALE_SIZE;
            let qs_at = qh_at + if five { QK_K / 8 } else { 0 };
            let mut out_i = 0;
            for (pair, j) in (0..8).step_by(2).enumerate() {
                for half in 0..2 {
                    let (s, m) = scale_min_k4(j + half, &sc);
                    let (s, o) = (d * s as f32, -(dmin * m as f32));
                    for l in 0..32 {
                        let at = qs_at + pair * 32 + l;
                        let bit = 1u8 << (2 * pair + half);
                        each(out_i, s, o, &mut |q| {
                            let lo = (q & 0x0F) as u8;
                            if half == 0 {
                                block[at] = (block[at] & 0xF0) | lo;
                            } else {
                                block[at] = (block[at] & 0x0F) | (lo << 4);
                            }
                            if five {
                                let h = &mut block[qh_at + l];
                                *h = if q & 16 != 0 { *h | bit } else { *h & !bit };
                            }
                        });
                        out_i += 1;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            let (ql_len, qh_len, sc_len) = (QK_K / 2, QK_K / 4, QK_K / 16);
            let d = read_f16_le(&block[ql_len + qh_len + sc_len..]);
            let sc: Vec<i8> = block[ql_len + qh_len..ql_len + qh_len + sc_len]
                .iter()
                .map(|&b| b as i8)
                .collect();
            for h in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    // The four values a (ql, qh) pair holds, as decoded.
                    for (k, (ql_at, shift, qh_shift)) in [
                        (h * 64 + l, 0u8, 0u8),
                        (h * 64 + l + 32, 0, 2),
                        (h * 64 + l, 4, 4),
                        (h * 64 + l + 32, 4, 6),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let s = d * sc[h * 8 + is + 2 * k] as f32;
                        let qh_at = ql_len + h * 32 + l;
                        each(h * 128 + l + 32 * k, s, 0.0, &mut |q| {
                            let u = (q + 32) as u8;
                            let low = &mut block[ql_at];
                            *low = (*low & !(0x0F << shift)) | ((u & 0x0F) << shift);
                            let hi = &mut block[qh_at];
                            *hi = (*hi & !(3 << qh_shift)) | (((u >> 4) & 3) << qh_shift);
                        });
                    }
                }
            }
        }
        _ => {}
    }
}

fn blocks(t: GgmlType, bytes: &[u8], n: usize) -> Result<usize> {
    range(t)?;
    let (bl, bb) = (block_len(t), block_bytes(t));
    ensure!(
        n.is_multiple_of(bl),
        "{t:?}: {n} values are not whole blocks of {bl}"
    );
    ensure!(
        bytes.len() == n / bl * bb,
        "{t:?}: {} bytes for {n} values, not {}",
        bytes.len(),
        n / bl * bb
    );
    Ok(n / bl)
}

/// Each of the `n` elements' scale and offset (the decoder's order).
pub fn grid(t: GgmlType, bytes: &[u8], n: usize) -> Result<Grid> {
    let nb = blocks(t, bytes, n)?;
    let (lo, hi) = range(t)?;
    let (bl, bb) = (block_len(t), block_bytes(t));
    let (mut scale, mut offset) = (vec![0f32; n], vec![0f32; n]);
    let mut copy = bytes.to_vec();
    for b in 0..nb {
        walk(t, &mut copy[b * bb..(b + 1) * bb], |i, s, o, _| {
            scale[b * bl + i] = s;
            offset[b * bl + i] = o;
        });
    }
    Ok(Grid {
        scale,
        offset,
        lo,
        hi,
    })
}

/// The code nearest `v` on an element's grid.
pub fn code(v: f32, s: f32, o: f32, lo: i32, hi: i32) -> i32 {
    if s == 0.0 {
        return lo.max(0).min(hi);
    }
    (((v - o) / s).round() as i32).clamp(lo, hi)
}

/// `v` snapped to an element's grid: `s · code + o`.
pub fn snap(v: f32, s: f32, o: f32, lo: i32, hi: i32) -> f32 {
    s * code(v, s, o, lo, hi) as f32 + o
}

/// `bytes` with every element's code the nearest to `values` on its grid,
/// the blocks' scales unchanged.
pub fn recode(t: GgmlType, bytes: &[u8], values: &[f32]) -> Result<Vec<u8>> {
    let n = values.len();
    let nb = blocks(t, bytes, n)?;
    let (lo, hi) = range(t)?;
    let (bl, bb) = (block_len(t), block_bytes(t));
    let mut out = bytes.to_vec();
    for b in 0..nb {
        walk(t, &mut out[b * bb..(b + 1) * bb], |i, s, o, write| {
            write(code(values[b * bl + i], s, o, lo, hi));
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    const TYPES: [GgmlType; 4] = [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K];

    /// The grid reproduces the decoder: `s · code + o` of every element is
    /// its decoded value, and recoding the decoded values gives the bytes
    /// back (bit for bit).
    #[test]
    fn the_grid_is_the_decoders_and_recoding_is_exact() {
        let n = 2 * QK_K;
        for t in TYPES {
            let bytes = crate::quantize::quantize(&values(n, 3), t).unwrap();
            let dec = crate::dequant_typed(t, &bytes, n, "t").unwrap();
            let g = grid(t, &bytes, n).unwrap();
            for i in 0..n {
                let s = snap(dec[i], g.scale[i], g.offset[i], g.lo, g.hi);
                assert!(
                    (s - dec[i]).abs() <= 1e-6 * dec[i].abs().max(1e-3),
                    "{t:?}[{i}] {s} vs {}",
                    dec[i]
                );
            }
            assert_eq!(recode(t, &bytes, &dec).unwrap(), bytes, "{t:?}");
        }
    }

    /// New values recoded decode as their snaps: what training against the
    /// grid computes is what the stored tensor holds.
    #[test]
    fn recoded_values_decode_as_snapped() {
        let n = 2 * QK_K;
        for t in TYPES {
            let bytes = crate::quantize::quantize(&values(n, 5), t).unwrap();
            let g = grid(t, &bytes, n).unwrap();
            let moved: Vec<f32> = values(n, 9)
                .iter()
                .zip(values(n, 5))
                .map(|(d, v)| v + 0.1 * d)
                .collect();
            let before = crate::dequant_typed(t, &bytes, n, "t").unwrap();
            let back =
                crate::dequant_typed(t, &recode(t, &bytes, &moved).unwrap(), n, "t").unwrap();
            let mut changed = 0;
            for i in 0..n {
                let want = snap(moved[i], g.scale[i], g.offset[i], g.lo, g.hi);
                assert!(
                    (back[i] - want).abs() <= 1e-6 * want.abs().max(1e-3),
                    "{t:?}[{i}]"
                );
                changed += (back[i] != before[i]) as usize;
            }
            assert!(changed > 0, "{t:?}: the update moved no code");
        }
    }
}
