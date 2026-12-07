// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SME2 int8 GEMM for `Op::DynQuantMatMul` with several rows (Apple M4+).
//!
//! `SMOPA ZA.S, Zn.B, Zm.B` adds a 16×16 tile of 4-byte dot products: lane
//! group `i` of `Zn` (4 consecutive K bytes of row `i`) against group `j` of
//! `Zm`. Both operands want K grouped by 4 across 16 rows, so:
//!
//! * the activations are written in that layout as they are quantized
//!   (`PackedRows`) — one extra all-ones row makes the same pass produce each
//!   weight row's byte sum, which the zero-point correction needs;
//! * the weights (`[n, k]`, row per output) are regrouped inside the kernel,
//!   32 rows at a time, by loading them into a ZA tile horizontally and storing
//!   it vertically — a 32-bit transpose, which is exactly the 4-byte grouping.
//!
//! One streaming session per call: `smstart`, every 32-column block (regroup,
//! then 2×2 tiles of 16 rows × 16 columns over all row tiles), `smstop`.
//! Outputs are exact i32 dots, `[rows_padded, n32]`.
//!
//! Compiled on every Apple aarch64 build and dispatched only when the chip
//! reports SME2 with int8 outer products and a 512-bit vector length (M4+).
//! Unlike the f32 SME GEMM there is no vendor int8 matmul to defer to, and at
//! eight or more rows this beats Accelerate's f32 GEMM on the same shapes.

/// Rows (and columns) per ZA.S tile at the 512-bit vector length.
pub const TILE: usize = 16;

unsafe extern "C" {
    /// `acc[r, c] = Σ_k a[r, k]·w[c, k]` (i32) for `tiles·16` packed rows and
    /// all `n` weight rows. `a` is [`PackedRows`]'s layout, `w` is `[n, k]` i8
    /// with `k % 4 == 0`, `acc` is `[rows, ldc]` i32 with `ldc` the
    /// column count rounded up to 32, `scratch` holds `k / 4 · 128` bytes.
    fn rlx_sme_dq_mopa(
        a: *const i8,
        w: *const i8,
        acc: *mut i32,
        k: usize,
        n: usize,
        tiles: usize,
        scratch: *mut i8,
        ldc: usize,
        rows: usize,
    );
}

core::arch::global_asm!(
    r#"
    .arch armv9-a+sme2
    .p2align 2
    .globl _rlx_sme_dq_mopa
_rlx_sme_dq_mopa:
    // x0=a  x1=w  x2=acc  x3=k (bytes)  x4=n  x5=tiles  x6=scratch  x7=ldc
    // [sp]=rows (acc rows past it are left unwritten)
    // smstart/smstop zero every SIMD&FP register, and d8-d15 are
    // callee-saved (AAPCS64): keep the caller's across streaming mode.
    ldr     x16, [sp]               // 9th argument: rows to store
    stp     d8, d9, [sp, #-96]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]
    stp     x19, x20, [sp, #64]
    str     x21, [sp, #80]
    mov     x21, x16
    smstart
    ptrue   p0.b
    lsr     x8, x3, #2              // kw = k / 4 (32-bit groups per row)
    lsl     x19, x7, #2             // acc row stride in bytes
    lsl     x20, x8, #6             // packed-A tile stride = kw · 64 bytes
    mov     x9, #0                  // c0: first column of this 32-column block
1:  cmp     x9, x4
    b.ge    9f

    // ── Regroup weight rows c0..c0+32 into scratch[g·128 + half·64 + j·4] ──
    mov     x10, #0                 // half (0, 1)
2:  mov     x11, #0                 // kb: 16-group chunk of K
3:  cmp     x11, x8
    b.ge    6f
    zero    {{za0.s}}
    whilelt p1.s, x11, x8           // groups kb .. kb+16 that exist
    mov     w12, #0                 // j: row within the half
    // row = c0 + half·16 + j; skip rows ≥ n (they stay zero)
4:  add     x13, x9, x10, lsl #4
    add     x13, x13, x12
    cmp     x13, x4
    b.ge    41f
    madd    x14, x13, x3, x1        // w + row·k
    add     x14, x14, x11, lsl #2   // + kb·4 bytes
    ld1w    {{za0h.s[w12, 0]}}, p1/z, [x14]
41: add     w12, w12, #1
    cmp     w12, #16
    b.lt    4b
    // store vertical slices g = kb .. kb+16 (those < kw)
    mov     w12, #0
5:  add     x13, x11, x12           // g
    cmp     x13, x8
    b.ge    51f
    lsl     x14, x13, #7            // g·128
    add     x14, x14, x10, lsl #6   // + half·64
    add     x14, x14, x6
    st1w    {{za0v.s[w12, 0]}}, p0, [x14]
    add     w12, w12, #1
    cmp     w12, #16
    b.lt    5b
51: add     x11, x11, #16
    b       3b
6:  add     x10, x10, #1
    cmp     x10, #2
    b.lt    2b

    // ── Row-tile pairs: ZA0/1 = tile 2t × cols 0/16, ZA2/3 = tile 2t+1 ──
    mov     x10, #0                 // t
7:  lsl     x16, x10, #1
    cmp     x16, x5
    b.ge    8f
    zero    {{za}}
    lsl     x11, x10, #1
    mul     x11, x11, x20
    add     x11, x11, x0            // a tile 2t
    add     x15, x11, x20           // a tile 2t+1
    mov     x13, x6                 // scratch
    mov     x14, x8                 // groups left
    cbz     x14, 72f
    lsl     x16, x10, #1
    add     x16, x16, #1
    cmp     x16, x5                 // a second tile in this pair?
    b.lt    71f
    // single tile: ZA0/1 only
70: ld1b    {{z0.b}}, p0/z, [x11]
    ld1b    {{z2.b}}, p0/z, [x13]
    ld1b    {{z3.b}}, p0/z, [x13, #1, mul vl]
    smopa   za0.s, p0/m, p0/m, z0.b, z2.b
    smopa   za1.s, p0/m, p0/m, z0.b, z3.b
    add     x11, x11, #64
    add     x13, x13, #128
    subs    x14, x14, #1
    b.ne    70b
    b       72f
71: ld1b    {{z0.b}}, p0/z, [x11]
    ld1b    {{z1.b}}, p0/z, [x15]
    ld1b    {{z2.b}}, p0/z, [x13]
    ld1b    {{z3.b}}, p0/z, [x13, #1, mul vl]
    smopa   za0.s, p0/m, p0/m, z0.b, z2.b
    smopa   za1.s, p0/m, p0/m, z0.b, z3.b
    smopa   za2.s, p0/m, p0/m, z1.b, z2.b
    smopa   za3.s, p0/m, p0/m, z1.b, z3.b
    add     x11, x11, #64
    add     x15, x15, #64
    add     x13, x13, #128
    subs    x14, x14, #1
    b.ne    71b
    // acc rows 32t .. 32t+32, columns c0 .. c0+32, straight from the ZA
    // slices; rows past `rows` (x21) are not stored.
72: lsl     x11, x10, #5            // 32t
    mul     x16, x11, x19
    add     x16, x16, x2
    add     x16, x16, x9, lsl #2    // + c0·4
    add     x17, x16, #64           // columns c0+16 ..
    mov     w12, #0
73: add     x13, x11, x12           // row 32t + i
    cmp     x13, x21
    b.ge    74f
    st1w    {{za0h.s[w12, 0]}}, p0, [x16]
    st1w    {{za1h.s[w12, 0]}}, p0, [x17]
74: add     x13, x13, #16           // row 32t + 16 + i
    cmp     x13, x21
    b.ge    75f
    add     x14, x16, x19, lsl #4
    add     x15, x17, x19, lsl #4
    st1w    {{za2h.s[w12, 0]}}, p0, [x14]
    st1w    {{za3h.s[w12, 0]}}, p0, [x15]
75: add     x16, x16, x19
    add     x17, x17, x19
    add     w12, w12, #1
    cmp     w12, #16
    b.lt    73b
    add     x10, x10, #1
    b       7b

8:  add     x9, x9, #32
    b       1b
9:  smstop
    ldr     x21, [sp, #80]
    ldp     x19, x20, [sp, #64]
    ldp     d10, d11, [sp, #16]
    ldp     d12, d13, [sp, #32]
    ldp     d14, d15, [sp, #48]
    ldp     d8, d9, [sp], #96
    ret
"#
);

/// True when [`gemm`] can run here: SME2, int8→int32 outer products and the
/// 512-bit vector length the kernel hardcodes. `RLX_CPU_SME_DQ=0` turns it off.
pub fn is_available() -> bool {
    use super::detect;
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        !matches!(
            rlx_ir::env::var("RLX_CPU_SME_DQ").as_deref(),
            Some("0") | Some("off") | Some("false")
        ) && detect::has_sme2()
            && detect::sme_i8i32()
            && detect::svl_bytes() == TILE * 4
    })
}

/// Packed activations for [`gemm`]: `rows` (each `k` bytes, `k % 4 == 0`)
/// plus one all-ones row, in tiles of 16 rows grouped by 4 K bytes —
/// `buf[tile][g][i·4 + d] = row(16·tile + i)[4g + d]`, the last tile padded
/// with zeros.
pub struct PackedRows {
    pub buf: Vec<i8>,
    /// Quantized rows (the ones row, if any, follows them).
    pub rows: usize,
    /// Whether an all-ones row follows ([`pack_ones`]).
    pub ones: bool,
    /// Row tiles of 16.
    pub tiles: usize,
    pub k: usize,
}

impl PackedRows {
    pub fn new(rows: usize, k: usize, ones: bool) -> Self {
        Self::with_buf(rows, k, ones, Vec::new())
    }

    /// Reusing `buf`'s allocation. Bytes of the padding rows after the ones
    /// row are left as they were: their outputs are never stored.
    pub fn with_buf(rows: usize, k: usize, ones: bool, mut buf: Vec<i8>) -> Self {
        let tiles = (rows + usize::from(ones)).div_ceil(TILE);
        if buf.len() < tiles * TILE * k {
            buf.resize(tiles * TILE * k, 0);
        }
        Self {
            buf,
            rows,
            ones,
            tiles,
            k,
        }
    }

    /// Rows the kernel computes: the quantized ones and the ones row.
    pub fn computed(&self) -> usize {
        self.rows + usize::from(self.ones)
    }

    /// The buffer back, for the next call.
    pub fn into_buf(self) -> Vec<i8> {
        self.buf
    }

    /// Byte `kk` of row `r` (the ones row is `rows`).
    #[inline(always)]
    pub fn index(&self, r: usize, kk: usize) -> usize {
        let (tile, i) = (r / TILE, r % TILE);
        tile * TILE * self.k + (kk / 4) * 64 + i * 4 + kk % 4
    }
}

/// Write the all-ones row after `rows` quantized rows (see [`PackedRows`]).
pub fn pack_ones(p: &mut PackedRows, rows: usize) {
    for kk in 0..p.k {
        let at = p.index(rows, kk);
        p.buf[at] = 1;
    }
}

/// `acc[r, c] = Σ_k a[r, k]·w[c, k]` over the packed rows (the last real row
/// being the ones row if there is one, so its outputs are the weight rows'
/// byte sums). `acc` is `[computed rows, ldc]`, `ldc = n.next_multiple_of(32)`; `scratch` is grown as
/// the weight regrouping needs.
///
/// # Safety
/// [`is_available`] must hold; `w` is `[n, k]` with `k == a.k`, `k % 4 == 0`.
pub unsafe fn gemm(a: &PackedRows, w: &[i8], n: usize, acc: &mut [i32], scratch: &mut Vec<i32>) {
    let k = a.k;
    let ldc = n.next_multiple_of(32);
    assert!(k.is_multiple_of(4) && w.len() >= n * k);
    assert!(acc.len() >= a.computed() * ldc);
    // `k / 4 · 128` bytes, as i32 for alignment.
    if scratch.len() < k * 8 {
        scratch.resize(k * 8, 0);
    }
    // SAFETY: the caller checked the hardware; the buffers have the sizes
    // the kernel reads and writes (see the extern declaration).
    unsafe {
        rlx_sme_dq_mopa(
            a.buf.as_ptr(),
            w.as_ptr(),
            acc.as_mut_ptr(),
            k,
            n,
            a.tiles,
            scratch.as_mut_ptr().cast(),
            ldc,
            a.computed(),
        )
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_matches_integer_dots() {
        if !is_available() {
            eprintln!("no SME2 int8; skipping");
            return;
        }
        let mut seed = 3u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8 as i8
        };
        // Rows below, at and past a tile; columns below and past 32; K past 64.
        for &(m, k, n) in &[
            (1, 4, 1),
            (15, 64, 192),
            (16, 68, 33),
            (48, 256, 64),
            (3, 128, 70),
        ] {
            let x: Vec<i8> = (0..m * k).map(|_| rnd()).collect();
            let w: Vec<i8> = (0..n * k).map(|_| rnd()).collect();
            let mut p = PackedRows::new(m, k, true);
            for r in 0..m {
                for kk in 0..k {
                    let at = p.index(r, kk);
                    p.buf[at] = x[r * k + kk];
                }
            }
            pack_ones(&mut p, m);
            let ldc = n.next_multiple_of(32);
            let mut acc = vec![i32::MIN; (m + 1) * ldc];
            unsafe { gemm(&p, &w, n, &mut acc, &mut Vec::new()) };
            for r in 0..=m {
                for c in 0..n {
                    let want: i32 = (0..k)
                        .map(|kk| {
                            let a = if r < m { x[r * k + kk] as i32 } else { 1 };
                            a * w[c * k + kk] as i32
                        })
                        .sum();
                    assert_eq!(acc[r * ldc + c], want, "m={m} k={k} n={n} r={r} c={c}");
                }
            }
        }
    }
}
