// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `fp8_ocp_to_fnuz` on the GPU, every code of both formats: each finite OCP
//! value equals twice its FNUZ code's value (the scale doubles to match), -0
//! becomes +0, and OCP NaN / Inf become FNUZ NaN (0x80). Skips without ROCm.

use rlx_rocm::hip::HipBuffer;

fn ocp(c: u8, e5m2: bool) -> f64 {
    let s = if c & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m, mb, bias, emax) = if e5m2 {
        ((c >> 2) & 0x1F, c & 3, 2, 15, 31)
    } else {
        ((c >> 3) & 0xF, c & 7, 3, 7, 15)
    };
    let frac = f64::from(m) / f64::from(1u8 << mb);
    if e5m2 && e == emax {
        return if m == 0 { s * f64::INFINITY } else { f64::NAN };
    }
    if !e5m2 && e == emax && m == 7 {
        return f64::NAN;
    }
    if e == 0 {
        s * frac * 2f64.powi(1 - bias)
    } else {
        s * (1.0 + frac) * 2f64.powi(i32::from(e) - bias)
    }
}

fn fnuz(c: u8, e5m2: bool) -> f64 {
    if c == 0x80 {
        return f64::NAN;
    }
    let s = if c & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m, mb, bias) = if e5m2 {
        ((c >> 2) & 0x1F, c & 3, 2, 16)
    } else {
        ((c >> 3) & 0xF, c & 7, 3, 8)
    };
    let frac = f64::from(m) / f64::from(1u8 << mb);
    if e == 0 {
        s * frac * 2f64.powi(1 - bias)
    } else {
        s * (1.0 + frac) * 2f64.powi(i32::from(e) - bias)
    }
}

#[test]
fn every_code_converts_exactly() {
    let Some(ctx) = rlx_rocm::device::rocm_context() else {
        eprintln!("no ROCm device; skipping");
        return;
    };
    for e5m2 in [false, true] {
        let codes: Vec<u8> = (0..=255u8).collect();
        let mut src = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, 256).unwrap();
        src.copy_from_host(&codes).unwrap();
        let dst = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, 256).unwrap();
        let mut s_in = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, 1).unwrap();
        s_in.copy_from_host(&[0.375]).unwrap();
        let s_out = HipBuffer::<f32>::alloc_zeros(&ctx.runtime, 1).unwrap();
        rlx_rocm::fp8_native::convert(
            &ctx,
            ctx.default_stream,
            src.ptr,
            dst.ptr,
            256,
            e5m2,
            s_in.ptr,
            s_out.ptr,
        );
        let mut out = vec![0u8; 256];
        dst.copy_to_host(&mut out).unwrap();
        let mut scale = [0f32];
        s_out.copy_to_host(&mut scale).unwrap();
        assert_eq!(scale[0], 0.75, "the scale doubles");
        for (&c, &d) in codes.iter().zip(&out) {
            let (a, b) = (ocp(c, e5m2), fnuz(d, e5m2));
            if !a.is_finite() {
                assert_eq!(d, 0x80, "e5m2={e5m2} code {c:#04x}: NaN / Inf → FNUZ NaN");
            } else {
                assert_eq!(
                    a,
                    2.0 * b,
                    "e5m2={e5m2} code {c:#04x} → {d:#04x}: {a} vs 2·{b}"
                );
            }
        }
    }
}

/// `fp8_native::run` gives the exact result: on a GPU whose matrix cores cannot
/// do the native FP8 GEMM (any RDNA3) the first native attempt fails and the
/// process falls back; without hipBLASLt it takes the software path directly.
#[test]
fn native_attempt_falls_back_to_the_exact_result() {
    let Some(ctx) = rlx_rocm::device::rocm_context() else {
        eprintln!("no ROCm device; skipping");
        return;
    };
    let lt = rlx_rocm::device::rocm_blas_lt();
    eprintln!(
        "hipBLASLt: {}",
        if lt.is_some() {
            "present"
        } else {
            "absent (software path)"
        }
    );
    let (m, k, n) = (4usize, 32usize, 8usize);
    // E4M3 codes avoiding NaN (0x7F / 0xFF)
    let lhs: Vec<u8> = (0..m * k).map(|i| ((i * 37 + 5) % 0x7E) as u8).collect();
    let rhs: Vec<u8> = (0..n * k)
        .map(|i| (((i * 53 + 11) % 0x7E) as u8) | ((i as u8 & 1) << 7))
        .collect();
    let (ls, rs) = (0.125f32, 0.5f32);
    // arena layout (bytes): lhs | rhs | scales | out
    let (o_rhs, o_sc) = (m * k, m * k + n * k);
    let o_sc = o_sc.div_ceil(16) * 16;
    let o_out = o_sc + 16;
    let len = o_out + m * n * 4;
    let mut host = vec![0u8; len];
    host[..m * k].copy_from_slice(&lhs);
    host[o_rhs..o_rhs + n * k].copy_from_slice(&rhs);
    host[o_sc..o_sc + 4].copy_from_slice(&ls.to_le_bytes());
    host[o_sc + 4..o_sc + 8].copy_from_slice(&rs.to_le_bytes());
    let mut arena = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, len).unwrap();
    arena.copy_from_host(&host).unwrap();
    let ws = HipBuffer::<u8>::alloc_zeros(&ctx.runtime, 4 << 20).unwrap();
    let g = rlx_rocm::fp8_native::Fp8Gemm {
        m: m as u32,
        k: k as u32,
        n: n as u32,
        lhs: 0,
        rhs: o_rhs as u64,
        lhs_scale: o_sc as u64,
        rhs_scale: (o_sc + 4) as u64,
        out: o_out as u64,
        bias: None,
        lhs_e5m2: false,
        rhs_e5m2: false,
    };
    for _ in 0..2 {
        // first call: checked attempt; second: after the fallback
        rlx_rocm::fp8_native::run(
            &ctx,
            lt.as_deref(),
            Some((ws.ptr, 4 << 20)),
            arena.ptr,
            ctx.default_stream,
            g,
        );
        arena.copy_to_host(&mut host).unwrap();
        let out: Vec<f32> = host[o_out..o_out + m * n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        for i in 0..m {
            for j in 0..n {
                let want: f64 = (0..k)
                    .map(|t| ocp(lhs[i * k + t], false) * ocp(rhs[j * k + t], false))
                    .sum::<f64>()
                    * f64::from(ls)
                    * f64::from(rs);
                let got = f64::from(out[i * n + j]);
                assert!(
                    (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                    "[{i},{j}] {got} vs {want}"
                );
            }
        }
    }
}
