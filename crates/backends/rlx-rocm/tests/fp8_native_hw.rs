// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native FP8 GEMM on AMD matrix cores — the hardware check. On a GPU with
//! FP8 matrix cores (MI300A / MI300X / MI325X `gfx942`, whose cores take FNUZ
//! and get rlx's OCP codes converted; MI355X `gfx950` and RDNA4 `gfx12xx`,
//! which read them as they are) and hipBLASLt installed, the GEMM must run
//! natively: the first-use check passes, the path stays on, and every result
//! equals the exact f64 reference — E4M3 and E5M2 operands, a bias, two
//! calls. Elsewhere it says why and skips.
//!
//! ```text
//! cargo test -p rlx-rocm --release --test fp8_native_hw -- --nocapture
//! ```

use rlx_rocm::fp8_native::{Fp8Gemm, NativeFp8, native_state, run};
use rlx_rocm::hip::HipBuffer;

/// OCP FP8 code → value (E4M3FN, or E5M2 when `e5m2`).
fn ocp(c: u8, e5m2: bool) -> f64 {
    let (e_bits, m_bits, bias) = if e5m2 { (5, 2, 15) } else { (4, 3, 7) };
    let s = if c & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = i32::from((c >> m_bits) & ((1 << e_bits) - 1));
    let m = f64::from(c & ((1 << m_bits) - 1));
    let frac = m / f64::from(1u32 << m_bits);
    s * if e == 0 {
        frac * 2f64.powi(1 - bias)
    } else {
        (1.0 + frac) * 2f64.powi(e - bias)
    }
}

/// A finite code: E4M3 avoids 0x7F / 0xFF (NaN), E5M2 its all-ones exponent.
fn code(i: usize, salt: usize, e5m2: bool) -> u8 {
    let c = ((i * 37 + salt * 11) % 0x78) as u8 | (((i + salt) as u8 & 1) << 7);
    if e5m2 { c & 0xFB } else { c }
}

#[test]
fn native_fp8_gemm_runs_on_the_matrix_cores() {
    let Some(ctx) = rlx_rocm::device::rocm_context() else {
        eprintln!("skip: no ROCm device");
        return;
    };
    let arch = rlx_rocm::hip::rocm_target_arch().unwrap_or_default();
    let Some(cores) = rlx_rocm::hipblaslt::fp8_cores(&arch) else {
        eprintln!("skip: {arch} has no FP8 matrix cores (software path only)");
        return;
    };
    let Some(lt) = rlx_rocm::device::rocm_blas_lt() else {
        eprintln!("skip: {arch} has {cores:?} FP8 cores but hipBLASLt is not loadable");
        return;
    };
    eprintln!("{arch}: {cores:?} FP8 cores, hipBLASLt present");
    let (m, k, n) = (64usize, 128usize, 96usize);
    for (lhs_e5m2, rhs_e5m2) in [(false, false), (true, false), (false, true)] {
        let lhs: Vec<u8> = (0..m * k).map(|i| code(i, 1, lhs_e5m2)).collect();
        let rhs: Vec<u8> = (0..n * k).map(|i| code(i, 2, rhs_e5m2)).collect();
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.25 - 3.0).collect();
        let (ls, rs) = (0.0625f32, 0.5f32);
        // arena (bytes): lhs | rhs | scales | bias | out
        let o_rhs = m * k;
        let o_sc = (o_rhs + n * k).div_ceil(256) * 256;
        let o_bias = o_sc + 256;
        let o_out = (o_bias + n * 4).div_ceil(256) * 256;
        let len = o_out + m * n * 4;
        let mut host = vec![0u8; len];
        host[..m * k].copy_from_slice(&lhs);
        host[o_rhs..o_rhs + n * k].copy_from_slice(&rhs);
        host[o_sc..o_sc + 4].copy_from_slice(&ls.to_le_bytes());
        host[o_sc + 4..o_sc + 8].copy_from_slice(&rs.to_le_bytes());
        for (j, b) in bias.iter().enumerate() {
            host[o_bias + 4 * j..o_bias + 4 * j + 4].copy_from_slice(&b.to_le_bytes());
        }
        let mut arena = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, len).unwrap();
        arena.copy_from_host(&host).unwrap();
        let ws = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, 32 << 20).unwrap();
        let g = Fp8Gemm {
            m: m as u32,
            k: k as u32,
            n: n as u32,
            lhs: 0,
            rhs: o_rhs as u64,
            lhs_scale: o_sc as u64,
            rhs_scale: (o_sc + 4) as u64,
            out: o_out as u64,
            bias: Some(o_bias as u64),
            lhs_e5m2,
            rhs_e5m2,
        };
        for call in 0..2 {
            run(
                &ctx,
                Some(&lt),
                Some((ws.ptr, 32 << 20)),
                arena.ptr,
                ctx.default_stream,
                g,
            );
            assert_eq!(
                native_state(),
                NativeFp8::On,
                "the native FP8 GEMM was turned off (see the warning above)"
            );
            arena.copy_to_host(&mut host).unwrap();
            let out: Vec<f32> = host[o_out..o_out + m * n * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let mut worst = 0f64;
            for i in 0..m {
                for j in 0..n {
                    let want = (0..k)
                        .map(|t| ocp(lhs[i * k + t], lhs_e5m2) * ocp(rhs[j * k + t], rhs_e5m2))
                        .sum::<f64>()
                        * f64::from(ls)
                        * f64::from(rs)
                        + f64::from(bias[j]);
                    let got = f64::from(out[i * n + j]);
                    let d = (got - want).abs() / want.abs().max(1.0);
                    worst = worst.max(d);
                }
            }
            eprintln!(
                "e5m2 lhs={lhs_e5m2} rhs={rhs_e5m2} call {call}: worst relative error {worst:.2e}"
            );
            // f32 accumulation of exact FP8 products: rounding only
            assert!(worst < 1e-4, "native FP8 GEMM off by {worst:.3e}");
        }
    }
}
