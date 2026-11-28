// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Per-tensor FP8 `ScaledMatMul` on AMD matrix cores, with the exact software
//! path (`scaled_matmul_decode`) as the reference and the fallback.
//!
//! rlx's FP8 codes are OCP (E4M3FN / E5M2). On OCP matrix cores (CDNA4
//! `gfx950`, RDNA4 `gfx12xx`) hipBLASLt reads them as they are. On CDNA3
//! (`gfx94x`, MI300A / MI300X / MI325X), whose matrix cores take FNUZ, each
//! operand is first converted into scratch (`fp8_ocp_to_fnuz`: same bits at half
//! the value, so the scale is doubled; -0 → +0; NaN / Inf → FNUZ NaN).
//!
//! The first native GEMM of a process is checked against the software path on
//! the same operands; a hipBLASLt error or a mismatch turns the native path
//! off for the process (one warning) and the software result stands.

use crate::device::RocmContext;
use crate::hip::{HipBuffer, HipStream};
use crate::hipblaslt::{Fp8Cores, HipblasLtContext, fp8_cores};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static DISABLED: AtomicBool = AtomicBool::new(false);
static CHECKED: AtomicBool = AtomicBool::new(false);

/// Whether this process runs per-tensor FP8 GEMMs on the matrix cores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeFp8 {
    /// No native GEMM has run yet.
    Unchecked,
    /// The first native GEMM matched the software path; later ones run natively.
    On,
    /// A hipBLASLt error or a mismatch turned it off (the warning says which).
    Off,
}

/// The native path's state in this process — what a hardware check asserts.
pub fn native_state() -> NativeFp8 {
    if DISABLED.load(Ordering::Relaxed) {
        NativeFp8::Off
    } else if CHECKED.load(Ordering::Relaxed) {
        NativeFp8::On
    } else {
        NativeFp8::Unchecked
    }
}

/// Operands of one per-tensor FP8 GEMM, as byte offsets into the arena.
#[derive(Clone, Copy)]
pub struct Fp8Gemm {
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub lhs: u64,
    pub rhs: u64,
    pub lhs_scale: u64,
    pub rhs_scale: u64,
    pub out: u64,
    pub bias: Option<u64>,
    pub lhs_e5m2: bool,
    pub rhs_e5m2: bool,
}

/// Run `g`: natively when this GPU's matrix cores and the first-use check
/// allow, else on the exact software path.
pub fn run(
    ctx: &Arc<RocmContext>,
    lt: Option<&HipblasLtContext>,
    workspace: Option<(u64, usize)>,
    arena_base: u64,
    stream: HipStream,
    g: Fp8Gemm,
) {
    let (Some(lt), Some(ws)) = (lt, workspace) else {
        return decode(ctx, arena_base, stream, g);
    };
    if DISABLED.load(Ordering::Relaxed) {
        return decode(ctx, arena_base, stream, g);
    }
    if CHECKED.swap(true, Ordering::Relaxed) {
        if let Err(e) = native(ctx, lt, ws, arena_base, stream, g) {
            disable(&e);
            decode(ctx, arena_base, stream, g);
        }
        return;
    }
    // first use: software result, then native, compared
    decode(ctx, arena_base, stream, g);
    let want = read_out(ctx, arena_base, stream, g);
    let verdict = native(ctx, lt, ws, arena_base, stream, g).and_then(|()| {
        let got = read_out(ctx, arena_base, stream, g);
        let scale = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(1.0);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(
                0f32,
                |m, d| if d.is_nan() { f32::INFINITY } else { m.max(d) },
            );
        if worst <= 1e-3 * scale {
            Ok(())
        } else {
            Err(format!(
                "native FP8 GEMM differs from the software path by {worst:.3e} \
                 (outputs up to {scale:.3e})"
            ))
        }
    });
    if let Err(e) = verdict {
        disable(&e);
        decode(ctx, arena_base, stream, g);
    }
}

fn disable(why: &str) {
    if !DISABLED.swap(true, Ordering::Relaxed) {
        eprintln!(
            "rlx-rocm: native FP8 GEMM off for this process ({why}); using the exact \
             software path"
        );
    }
}

fn read_out(ctx: &Arc<RocmContext>, arena_base: u64, stream: HipStream, g: Fp8Gemm) -> Vec<f32> {
    let mut v = vec![0f32; (g.m * g.n) as usize];
    unsafe {
        let _ = (ctx.runtime.hip_stream_sync)(stream);
        let _ = (ctx.runtime.hip_memcpy_dtoh)(
            v.as_mut_ptr() as *mut _,
            arena_base + g.out,
            v.len() * 4,
        );
    }
    v
}

fn native(
    ctx: &Arc<RocmContext>,
    lt: &HipblasLtContext,
    (ws_ptr, ws_bytes): (u64, usize),
    arena_base: u64,
    stream: HipStream,
    g: Fp8Gemm,
) -> Result<(), String> {
    let fnuz = crate::hip::rocm_target_arch()
        .and_then(|a| fp8_cores(&a))
        .is_some_and(|c| c == Fp8Cores::Fnuz);
    let abs = |off: u64| arena_base + off;
    let gemm = |lhs: u64, rhs: u64, ls: u64, rs: u64| unsafe {
        // absolute device addresses, so the base is 0
        crate::hipblaslt::matmul_fused_fp8(
            lt,
            ws_ptr,
            ws_bytes,
            0,
            g.m,
            g.k,
            g.n,
            lhs,
            rhs,
            ls,
            rs,
            abs(g.out),
            g.bias.is_some(),
            g.bias.map(abs).unwrap_or(0),
            g.lhs_e5m2,
            g.rhs_e5m2,
            stream,
        )
        .map_err(|e| format!("hipBLASLt: {e:?}"))
    };
    if !fnuz {
        return gemm(abs(g.lhs), abs(g.rhs), abs(g.lhs_scale), abs(g.rhs_scale));
    }
    let (mk, nk) = ((g.m * g.k) as usize, (g.n * g.k) as usize);
    let alloc = |len| HipBuffer::<u8>::alloc_zeros(&ctx.runtime, len).map_err(|e| format!("{e:?}"));
    let (lhs8, rhs8, scales) = (alloc(mk)?, alloc(nk)?, alloc(8)?);
    convert(
        ctx,
        stream,
        abs(g.lhs),
        lhs8.ptr,
        mk,
        g.lhs_e5m2,
        abs(g.lhs_scale),
        scales.ptr,
    );
    convert(
        ctx,
        stream,
        abs(g.rhs),
        rhs8.ptr,
        nk,
        g.rhs_e5m2,
        abs(g.rhs_scale),
        scales.ptr + 4,
    );
    let r = gemm(lhs8.ptr, rhs8.ptr, scales.ptr, scales.ptr + 4);
    unsafe {
        let _ = (ctx.runtime.hip_stream_sync)(stream);
    }
    r
}

#[allow(clippy::too_many_arguments)]
pub fn convert(
    ctx: &Arc<RocmContext>,
    stream: HipStream,
    src: u64,
    dst: u64,
    n: usize,
    e5m2: bool,
    src_scale: u64,
    dst_scale: u64,
) {
    let kernel = crate::kernels::fp8_ocp_to_fnuz_kernel(ctx);
    let (mut src, mut dst, mut ss, mut ds) = (src, dst, src_scale, dst_scale);
    let (n32, e) = (n as u32, u32::from(e5m2));
    crate::launch_kernel!(
        kernel,
        stream,
        (n32.div_ceil(256).max(1), 1, 1),
        (256, 1, 1),
        [&mut src, &mut dst, &n32, &e, &mut ss, &mut ds]
    );
}

fn decode(ctx: &Arc<RocmContext>, arena_base: u64, stream: HipStream, g: Fp8Gemm) {
    let kernel = crate::kernels::scaled_matmul_decode_kernel(ctx);
    let mut arena_ptr = arena_base;
    let fmt = |e5m2: bool| u32::from(e5m2); // OCP e4m3 = 0, e5m2 = 1
    let (lhs_fmt, rhs_fmt) = (fmt(g.lhs_e5m2), fmt(g.rhs_e5m2));
    let (scale_mode, block) = rlx_ir::ScaleLayout::PerTensor.mode_block();
    let out_f32 = crate::backend::elem_off_u32(g.out as usize);
    let has_bias = u32::from(g.bias.is_some());
    let bias_f32 = crate::backend::elem_off_u32(g.bias.unwrap_or(0) as usize);
    crate::launch_kernel!(
        kernel,
        stream,
        (g.n.div_ceil(16), g.m.div_ceil(16), 1),
        (16, 16, 1),
        [
            &mut arena_ptr,
            &g.lhs,
            &g.rhs,
            &g.lhs_scale,
            &g.rhs_scale,
            &out_f32,
            &g.m,
            &g.k,
            &g.n,
            &lhs_fmt,
            &rhs_fmt,
            &scale_mode,
            &block,
            &has_bias,
            &bias_f32
        ]
    );
}
