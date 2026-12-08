// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::DynQuantMatMul` on the CPU: each row of `x` quantized to uint8 once,
//! then integer dot products against the i8 weight rows (`SDOT` on aarch64).
//!
//! `SDOT` multiplies signed bytes, so the row is stored as `q − 128` and the
//! zero point folded back with the weight's row sums:
//! `Σ (q − zp)·w = Σ (q − 128)·w + (128 − zp)·Σ w`, all in exact i32.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::thunk::*;
use rlx_ir::bytes::AlignedCast;

/// One row's quantization, in the op's f32 arithmetic: the scale, and the
/// row written as `q − 128`. Returns `(scale, 128 − zero_point)`.
#[inline]
fn quantize_row(x: &[f32], q: &mut [i8]) -> (f32, i32) {
    let (mx, mn) = min_max(x);
    let hi = mx.max(0.0);
    let lo = (-mn).max(0.0);
    let s = ((hi + lo) / 255.0).clamp(f32::MIN_POSITIVE, f32::MAX);
    let zp = (lo / s).clamp(0.0, 255.0).round_ties_even();
    // SAFETY: NEON is baseline on aarch64; 16 elements per step in bounds.
    #[cfg(target_arch = "aarch64")]
    let done = unsafe { quantize_neon(x, q, s, zp) };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for (d, &v) in q[done..].iter_mut().zip(&x[done..]) {
        let u = ((v / s).round_ties_even() + zp).clamp(0.0, 255.0);
        *d = (u as i32 - 128) as i8;
    }
    (s, 128 - zp as i32)
}

/// [`quantize_row`] written straight into the SME2 packed layout: byte `kk`
/// at `dst[(kk / 4)·64 + kk % 4]` (`k % 4 == 0`).
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
fn quantize_row_packed(x: &[f32], dst: &mut [i8]) -> (f32, i32) {
    use std::arch::aarch64::*;
    let (mx, mn) = min_max(x);
    let hi = mx.max(0.0);
    let lo = (-mn).max(0.0);
    let s = ((hi + lo) / 255.0).clamp(f32::MIN_POSITIVE, f32::MAX);
    let zp = (lo / s).clamp(0.0, 255.0).round_ties_even();
    let one = |v: f32| (((v / s).round_ties_even() + zp).clamp(0.0, 255.0) as i32 - 128) as i8;
    assert!(dst.len() >= (x.len() / 4).saturating_sub(1) * 64 + 4 || x.is_empty());
    let mut i = 0;
    // SAFETY: NEON is baseline; the 16 bytes from `x[i..]` go to four groups
    // `i / 4 ..` at 64-byte strides, inside `dst` by the assert above.
    unsafe {
        let mut tmp = [0i8; 16];
        while i + 16 <= x.len() {
            quantize_neon(&x[i..i + 16], &mut tmp, s, zp);
            let v = vreinterpretq_u32_s8(vld1q_s8(tmp.as_ptr()));
            let d = dst.as_mut_ptr().add(i / 4 * 64).aligned_cast::<u32>();
            vst1q_lane_u32::<0>(d, v);
            vst1q_lane_u32::<1>(d.add(16), v);
            vst1q_lane_u32::<2>(d.add(32), v);
            vst1q_lane_u32::<3>(d.add(48), v);
            i += 16;
        }
    }
    for (j, &v) in x.iter().enumerate().skip(i) {
        dst[j / 4 * 64 + j % 4] = one(v);
    }
    (s, 128 - zp as i32)
}

/// `(max, min)` of a row (±∞ when empty).
#[inline]
fn min_max(x: &[f32]) -> (f32, f32) {
    let (mut mx, mut mn) = (f32::NEG_INFINITY, f32::INFINITY);
    // Elements the NEON loop covered (aarch64 only).
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if x.len() >= 4 {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; loads stay inside `x`.
        unsafe {
            let (mut vmx, mut vmn) = (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::INFINITY));
            while done + 4 <= x.len() {
                let v = vld1q_f32(x.as_ptr().add(done));
                vmx = vmaxq_f32(vmx, v);
                vmn = vminq_f32(vmn, v);
                done += 4;
            }
            mx = vmaxvq_f32(vmx);
            mn = vminvq_f32(vmn);
        }
    }
    for &v in &x[done..] {
        mx = mx.max(v);
        mn = mn.min(v);
    }
    (mx, mn)
}

/// The bulk of [`quantize_row`], 16 at a time with the same IEEE operations
/// (`/`, ties-to-even, clamp); returns how many it wrote.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn quantize_neon(x: &[f32], q: &mut [i8], s: f32, zp: f32) -> usize {
    use std::arch::aarch64::*;
    let (vs, vzp) = (vdupq_n_f32(s), vdupq_n_f32(zp));
    let (lo, hi, off) = (vdupq_n_f32(0.0), vdupq_n_f32(255.0), vdupq_n_s32(128));
    let one = |p: *const f32| {
        let u = vaddq_f32(vrndnq_f32(vdivq_f32(vld1q_f32(p), vs)), vzp);
        vsubq_s32(vcvtq_s32_f32(vminq_f32(vmaxq_f32(u, lo), hi)), off)
    };
    let mut i = 0;
    while i + 16 <= x.len() {
        let p = x.as_ptr().add(i);
        let a = vcombine_s16(vmovn_s32(one(p)), vmovn_s32(one(p.add(4))));
        let b = vcombine_s16(vmovn_s32(one(p.add(8))), vmovn_s32(one(p.add(12))));
        vst1q_s8(
            q.as_mut_ptr().add(i),
            vcombine_s8(vmovn_s16(a), vmovn_s16(b)),
        );
        i += 16;
    }
    i
}

#[inline]
fn dot_scalar(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

#[cfg(target_arch = "aarch64")]
fn has_dotprod() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

/// `acc.4s += dot4(a.16b, b.16b)`. `vdotq_s32` is still unstable, so `SDOT` by hand.
#[cfg(target_arch = "aarch64")]
macro_rules! sdot {
    ($acc:ident, $a:expr, $b:expr) => {
        std::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) $acc,
            a = in(vreg) $a,
            b = in(vreg) $b,
            options(pure, nomem, nostack, preserves_flags),
        )
    };
}

/// `[Σa, Σb, Σc, Σd]` of four `i32x4` accumulators.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn hsum4(
    a: std::arch::aarch64::int32x4_t,
    b: std::arch::aarch64::int32x4_t,
    c: std::arch::aarch64::int32x4_t,
    d: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
}

/// Eight weight rows `w..` against every quantized row, over the first `body`
/// bytes (a multiple of 16): dots to `acc[r·n ..][0..8]`, the weight rows' byte
/// sums to `sums[0..8]`. Rows go two at a time so each weight load feeds two
/// `SDOT`s; row 0 pairs with a ones vector for the sums.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn sdot_block8(
    q: *const i8,
    m: usize,
    k: usize,
    body: usize,
    w: *const i8,
    n: usize,
    sums: *mut i32,
    acc: *mut i32,
) {
    use std::arch::aarch64::*;
    let z = vdupq_n_s32(0);
    let ones = vdupq_n_s8(1);
    // Rows `-1` (the ones vector) and 0 first, then pairs.
    let mut r: isize = -1;
    while r < m as isize {
        let x0 = if r < 0 {
            None
        } else {
            Some(q.add(r as usize * k))
        };
        let r1 = (r + 1) as usize;
        let two = r1 < m;
        let x1 = q.add(if two { r1 } else { 0 } * k);
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) =
            (z, z, z, z, z, z, z, z);
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6, mut b7) =
            (z, z, z, z, z, z, z, z);
        let mut p = 0;
        while p < body {
            let x = match x0 {
                Some(x0) => vld1q_s8(x0.add(p)),
                None => ones,
            };
            let y = vld1q_s8(x1.add(p));
            let v0 = vld1q_s8(w.add(p));
            let v1 = vld1q_s8(w.add(k + p));
            let v2 = vld1q_s8(w.add(2 * k + p));
            let v3 = vld1q_s8(w.add(3 * k + p));
            let v4 = vld1q_s8(w.add(4 * k + p));
            let v5 = vld1q_s8(w.add(5 * k + p));
            let v6 = vld1q_s8(w.add(6 * k + p));
            let v7 = vld1q_s8(w.add(7 * k + p));
            sdot!(a0, x, v0);
            sdot!(a1, x, v1);
            sdot!(a2, x, v2);
            sdot!(a3, x, v3);
            sdot!(a4, x, v4);
            sdot!(a5, x, v5);
            sdot!(a6, x, v6);
            sdot!(a7, x, v7);
            sdot!(b0, y, v0);
            sdot!(b1, y, v1);
            sdot!(b2, y, v2);
            sdot!(b3, y, v3);
            sdot!(b4, y, v4);
            sdot!(b5, y, v5);
            sdot!(b6, y, v6);
            sdot!(b7, y, v7);
            p += 16;
        }
        let o = if r < 0 { sums } else { acc.add(r as usize * n) };
        vst1q_s32(o, hsum4(a0, a1, a2, a3));
        vst1q_s32(o.add(4), hsum4(a4, a5, a6, a7));
        if two {
            let o = acc.add(r1 * n);
            vst1q_s32(o, hsum4(b0, b1, b2, b3));
            vst1q_s32(o.add(4), hsum4(b4, b5, b6, b7));
        }
        r += 2;
    }
}

/// Quantized activation bytes (`m·k`, at least 4 rows) from which the SME2
/// outer-product kernel beats SDOT dot products (measured on an M4 Pro:
/// 8×64 rows are faster with SDOT, 10×256 and 48×64 with SME).
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
const SME_MIN_ROW_BYTES: usize = 1024;

/// Multiply-adds below which the SDOT kernel runs on the calling thread: a
/// GEMV of a few hundred thousand takes a microsecond or two, less than waking
/// workers.
#[cfg(target_arch = "aarch64")]
const PAR_MACS: usize = 1 << 22;

/// Buffers reused across calls on a thread (a step of a recurrent network
/// calls the kernel hundreds of times with the same shapes).
#[derive(Default)]
struct Scratch {
    q: Vec<i8>,
    rows: Vec<(f32, i32)>,
    acc: Vec<i32>,
    sums: Vec<i32>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

/// `buf` grown to at least `len` (contents unspecified).
fn grown<T: Copy + Default>(buf: &mut Vec<T>, len: usize) -> &mut [T] {
    if buf.len() < len {
        buf.resize(len, T::default());
    }
    &mut buf[..len]
}

/// `out[r] = (acc[r] + c·sums) · (s · ws) [+ bias]` for one row.
#[inline]
fn scale_row(
    out: &mut [f32],
    acc: &[i32],
    sums: &[i32],
    ws: &[f32],
    bias: Option<&[f32]>,
    (s, c): (f32, i32),
) {
    let n = out.len();
    assert!(acc.len() >= n && sums.len() >= n && ws.len() >= n);
    assert!(bias.is_none_or(|b| b.len() >= n));
    // Outputs the NEON loop covered (aarch64 only).
    #[allow(unused_mut)]
    let mut j = 0;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline; every access is below `n` (asserted above).
    unsafe {
        use std::arch::aarch64::*;
        let (vs, vc) = (vdupq_n_f32(s), vdupq_n_s32(c));
        while j + 4 <= n {
            let t = vmlaq_s32(
                vld1q_s32(acc.as_ptr().add(j)),
                vld1q_s32(sums.as_ptr().add(j)),
                vc,
            );
            let mut y = vmulq_f32(
                vcvtq_f32_s32(t),
                vmulq_f32(vs, vld1q_f32(ws.as_ptr().add(j))),
            );
            if let Some(b) = bias {
                y = vaddq_f32(y, vld1q_f32(b.as_ptr().add(j)));
            }
            vst1q_f32(out.as_mut_ptr().add(j), y);
            j += 4;
        }
    }
    for j in j..n {
        let y = (acc[j] + c * sums[j]) as f32 * (s * ws[j]);
        out[j] = match bias {
            Some(b) => y + b[j],
            None => y,
        };
    }
}

/// [`dyn_quant_matmul`] on SME2: rows quantized straight into the packed
/// layout, one all-ones row for the weight sums, exact i32 dots, then scaled.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
#[allow(clippy::too_many_arguments)]
fn sme(
    sc: &mut Scratch,
    x: &[f32],
    w: &[i8],
    ws: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    use crate::intrinsics::apple_amx::sme_dq;
    // An all-ones activation row after the real ones gives the weight row sums
    // in the same pass (cheaper than summing the weights here, even when it
    // starts a tile of its own: tiles run in pairs).
    let mut p = sme_dq::PackedRows::with_buf(m, k, true, std::mem::take(&mut sc.q));
    let rows = grown(&mut sc.rows, m);
    for (r, qc) in rows.iter_mut().enumerate() {
        let base = p.index(r, 0);
        *qc = quantize_row_packed(&x[r * k..(r + 1) * k], &mut p.buf[base..]);
    }
    sme_dq::pack_ones(&mut p, m);
    let ldc = n.next_multiple_of(32);
    let acc = grown(&mut sc.acc, p.computed() * ldc);
    // SAFETY: availability checked by the caller, `k % 4 == 0`, `w` is `[n, k]`;
    // the kernel writes rows `0..=m` of `acc`, all `ldc` columns.
    unsafe { sme_dq::gemm(&p, w, n, acc, &mut sc.sums) };
    let sums = &acc[m * ldc..m * ldc + n];
    for (r, &qc) in rows.iter().enumerate() {
        let out = &mut out[r * n..(r + 1) * n];
        scale_row(out, &acc[r * ldc..r * ldc + n], sums, ws, bias, qc);
    }
    sc.q = p.into_buf();
}

/// `out[m, n] = DynQuantMatMul(x[m, k], w[n, k], ws[n]) [+ bias[n]]` — see
/// [`rlx_ir::Op::DynQuantMatMul`].
#[allow(clippy::too_many_arguments)]
pub fn dyn_quant_matmul(
    x: &[f32],
    w: &[i8],
    ws: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    SCRATCH.with_borrow_mut(|sc| {
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        if m >= 4
            && m * k >= SME_MIN_ROW_BYTES
            && k.is_multiple_of(4)
            && crate::intrinsics::apple_amx::sme_dq::is_available()
        {
            return sme(sc, x, w, ws, bias, out, m, k, n);
        }
        sdot(sc, x, w, ws, bias, out, m, k, n)
    })
}

/// [`dyn_quant_matmul`] as dot products: `SDOT` over 16-byte steps of eight
/// weight rows at a time where the CPU has it, scalar for the rest.
#[allow(clippy::too_many_arguments)]
fn sdot(
    sc: &mut Scratch,
    x: &[f32],
    w: &[i8],
    ws: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    let q = grown(&mut sc.q, m * k);
    let rows = grown(&mut sc.rows, m);
    for (r, qc) in rows.iter_mut().enumerate() {
        *qc = quantize_row(&x[r * k..(r + 1) * k], &mut q[r * k..(r + 1) * k]);
    }
    // Integer dots and weight row sums over the first `body` bytes of the first
    // `n8` weight rows (SDOT); the scalar loop below completes everything.
    let acc = grown(&mut sc.acc, m * n);
    let sums = grown(&mut sc.sums, n);
    acc.fill(0);
    sums.fill(0);
    #[allow(unused_mut)]
    let (mut n8, mut body) = (0, 0);
    #[cfg(target_arch = "aarch64")]
    if m > 0 && k >= 16 && n >= 8 && has_dotprod() {
        (n8, body) = (n / 8 * 8, k / 16 * 16);
        let (qp, wp) = (q.as_ptr() as usize, w.as_ptr() as usize);
        let (ap, sp) = (acc.as_mut_ptr() as usize, sums.as_mut_ptr() as usize);
        let blocks = |b0: usize, len: usize| {
            for b in b0..b0 + len {
                let c = b * 8;
                // SAFETY: `dotprod` detected; block `b` reads weight rows
                // `c..c + 8` and writes columns `c..c + 8` of `acc` and `sums`,
                // disjoint from every other block.
                unsafe {
                    sdot_block8(
                        qp as *const i8,
                        m,
                        k,
                        body,
                        (wp as *const i8).add(c * k),
                        n,
                        (sp as *mut i32).add(c),
                        (ap as *mut i32).add(c),
                    )
                };
            }
        };
        if m * n * k < PAR_MACS {
            blocks(0, n8 / 8);
        } else {
            crate::pool::par_for(n8 / 8, PAR_MACS.div_ceil(8 * k * m), &blocks);
        }
    }
    // Complete the sums and dots past what SDOT covered (bytes `body..k` of the
    // first `n8` weight rows, everything of the rest), then scale row-major.
    if body < k || n8 < n {
        for j in 0..n {
            let start = if j < n8 { body } else { 0 };
            let wj = &w[j * k + start..(j + 1) * k];
            sums[j] += wj.iter().map(|&v| v as i32).sum::<i32>();
            for r in 0..m {
                acc[r * n + j] += dot_scalar(&q[r * k + start..(r + 1) * k], wj);
            }
        }
    }
    for (r, &qc) in rows.iter().enumerate() {
        let out = &mut out[r * n..(r + 1) * n];
        scale_row(out, &acc[r * n..(r + 1) * n], sums, ws, bias, qc);
    }
}

pub(crate) fn compile_dyn_quant_mat_mul(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
) -> Thunk {
    let xs = &graph.node(node.inputs[0]).shape;
    let k = xs.dim(xs.rank() - 1).unwrap_static();
    let n = graph.node(node.inputs[1]).shape.dim(0).unwrap_static();
    let m = xs.num_elements().unwrap() / k.max(1);
    Thunk::DynQuantMatMul {
        x: node_offset(arena, node.inputs[0]),
        w: node_offset(arena, node.inputs[1]),
        ws: node_offset(arena, node.inputs[2]),
        bias: node.inputs.get(3).map(|&b| node_offset(arena, b)),
        out: node_offset(arena, node.id),
        m: m as u32,
        k: k as u32,
        n: n as u32,
    }
}

pub(crate) fn exec_dyn_quant_mat_mul(t: &Thunk, base: *mut u8) {
    let Thunk::DynQuantMatMul {
        x,
        w,
        ws,
        bias,
        out,
        m,
        k,
        n,
    } = t
    else {
        unreachable!()
    };
    let (m, k, n) = (*m as usize, *k as usize, *n as usize);
    // SAFETY: offsets and extents come from the memory plan for these nodes.
    unsafe {
        let x = std::slice::from_raw_parts(base.add(*x).aligned_cast::<f32>(), m * k);
        let w = std::slice::from_raw_parts(base.add(*w) as *const i8, n * k);
        let ws = std::slice::from_raw_parts(base.add(*ws).aligned_cast::<f32>(), n);
        let bias = bias.map(|b| std::slice::from_raw_parts(base.add(b).aligned_cast::<f32>(), n));
        let out = std::slice::from_raw_parts_mut(base.add(*out).aligned_cast::<f32>(), m * n);
        dyn_quant_matmul(x, w, ws, bias, out, m, k, n);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The op's contract in plain integer arithmetic.
    fn reference(
        x: &[f32],
        w: &[i8],
        ws: &[f32],
        bias: Option<&[f32]>,
        (m, k, n): (usize, usize, usize),
    ) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for r in 0..m {
            let row = &x[r * k..(r + 1) * k];
            let hi = row
                .iter()
                .fold(f32::NEG_INFINITY, |a, &b| a.max(b))
                .max(0.0);
            let lo = (-row.iter().fold(f32::INFINITY, |a, &b| a.min(b))).max(0.0);
            let s = ((hi + lo) / 255.0).clamp(f32::MIN_POSITIVE, f32::MAX);
            let zp = (lo / s).clamp(0.0, 255.0).round_ties_even() as i64;
            for j in 0..n {
                let mut acc = 0i64;
                for p in 0..k {
                    let q = ((row[p] / s).round_ties_even() as i64 + zp).clamp(0, 255);
                    acc += (q - zp) * w[j * k + p] as i64;
                }
                let y = acc as f32 * (s * ws[j]);
                out[r * n + j] = bias.map_or(y, |b| y + b[j]);
            }
        }
        out
    }

    #[test]
    fn matches_integer_reference() {
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        // k: SDOT body only, body + tail, tail only; n: whole and partial
        // tiles; m: SDOT rows and (on SME2) outer-product rows, one tile and
        // several, with a K that is not a multiple of 16.
        let shapes = [
            (1, 64, 8),
            (3, 37, 6),
            (5, 7, 3),
            (16, 256, 96),
            (2, 0, 4),
            (48, 64, 192),
            (10, 256, 70),
            (33, 36, 40),
            (480, 64, 64),
        ];
        for &(m, k, n) in &shapes {
            let x: Vec<f32> = (0..m * k).map(|_| rnd() * 4.0 - 1.5).collect();
            let w: Vec<i8> = (0..n * k).map(|_| (rnd() * 255.0 - 127.5) as i8).collect();
            let ws: Vec<f32> = (0..n).map(|_| rnd() * 0.01).collect();
            let b: Vec<f32> = (0..n).map(|_| rnd() - 0.5).collect();
            for bias in [None, Some(b.as_slice())] {
                let mut out = vec![f32::NAN; m * n];
                dyn_quant_matmul(&x, &w, &ws, bias, &mut out, m, k, n);
                let want = reference(&x, &w, &ws, bias, (m, k, n));
                assert_eq!(out, want, "m={m} k={k} n={n} bias={}", bias.is_some());
            }
        }
    }

    #[test]
    fn zero_row_gives_zero() {
        let w = vec![3i8; 2 * 16];
        let mut out = vec![1f32; 2];
        dyn_quant_matmul(&[0.0; 16], &w, &[0.5, 2.0], None, &mut out, 1, 16, 2);
        assert_eq!(out, [0.0, 0.0]);
    }

    /// Time against Accelerate / the BLAS sgemm on the f32 levels (the cost the
    /// INT8 path replaces):
    /// `cargo test -p rlx-cpu --release --lib dyn_quant_vs_sgemm -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn dyn_quant_vs_sgemm() {
        let shapes = [
            (1usize, 256usize, 768usize),
            (8, 64, 192),
            (48, 64, 192),
            (480, 64, 192),
            (10, 256, 768),
        ];
        for &(m, k, n) in &shapes {
            let x: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
            let w: Vec<i8> = (0..n * k).map(|i| (i * 7 % 255) as u8 as i8).collect();
            let ws = vec![0.01f32; n];
            let mut wf = vec![0f32; k * n];
            for j in 0..n {
                for p in 0..k {
                    wf[p * n + j] = w[j * k + p] as f32;
                }
            }
            let mut out = vec![0f32; m * n];
            let time = |f: &mut dyn FnMut()| {
                for _ in 0..2000 {
                    f();
                }
                let t = std::time::Instant::now();
                for _ in 0..10000 {
                    f();
                }
                t.elapsed().as_secs_f64() * 1e6 / 10000.0
            };
            let a = time(&mut || crate::blas::sgemm(&x, &wf, &mut out, m, k, n));
            let b = time(&mut || dyn_quant_matmul(&x, &w, &ws, None, &mut out, m, k, n));
            eprintln!("{m}x{k}x{n}: sgemm f32 {a:.2} µs, dyn_quant_matmul {b:.2} µs");
        }
    }
}
