// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(unsafe_op_in_unsafe_fn)]
use crate::thunk::*;
use rlx_ir::bytes::AlignedCast;

#[allow(unused_variables)]
pub(crate) fn compile_fft_q(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::FftQ {
        inverse,
        norm,
        scale,
    } = &node.op
    else {
        unreachable!()
    };
    let meta = rlx_ir::fft::fft_meta(&node.shape);
    let dtype = node.shape.dtype();
    assert!(
        matches!(dtype, rlx_ir::DType::I32),
        "Op::FftQ is a fixed-point transform and requires I32, got {dtype:?}"
    );
    Thunk::Fft1dQ {
        src: node_offset(arena, node.inputs[0]),
        dst: node_offset(arena, node.id),
        outer: meta.outer as u32,
        n_complex: meta.n_complex as u32,
        inverse: *inverse,
        norm_tag: norm.tag(),
        scale_tag: scale.tag(),
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_fft(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::Fft {
        inverse,
        norm,
        algo,
    } = &node.op
    else {
        unreachable!()
    };
    {
        let shape = &node.shape;
        let meta = rlx_ir::fft::fft_meta(shape);
        let dtype = shape.dtype();
        assert!(
            matches!(
                dtype,
                rlx_ir::DType::F32 | rlx_ir::DType::F64 | rlx_ir::DType::C64
            ),
            "Op::Fft on CPU requires F32, F64, or C64, got {dtype:?}"
        );
        Thunk::Fft1d {
            src: node_offset(arena, node.inputs[0]),
            dst: node_offset(arena, node.id),
            outer: meta.outer as u32,
            n_complex: meta.n_complex as u32,
            inverse: *inverse,
            norm_tag: norm.tag(),
            dtype,
            algo: *algo,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_fft_butterfly_stage(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::FftButterflyStage { stage, n_fft } = &node.op else {
        unreachable!()
    };
    {
        let state_shape = graph.node(node.inputs[0]).shape.clone();
        assert_eq!(
            state_shape.dtype(),
            rlx_ir::DType::F32,
            "Op::FftButterflyStage requires F32 state"
        );
        let batch = state_shape.dim(0).unwrap_static() as u32;
        Thunk::FftButterflyStage {
            state_src: node_offset(arena, node.inputs[0]),
            state_dst: node_offset(arena, node.id),
            gate_src: node_offset(arena, node.inputs[1]),
            rev_src: node_offset(arena, node.inputs[2]),
            tw_re_src: node_offset(arena, node.inputs[3]),
            tw_im_src: node_offset(arena, node.inputs[4]),
            batch,
            n_fft: *n_fft,
            stage: *stage,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_log_mel(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::LogMel = &node.op else { unreachable!() };
    {
        let spec_shape = graph.node(node.inputs[0]).shape.clone();
        let filt_shape = graph.node(node.inputs[1]).shape.clone();
        let meta = rlx_ir::audio::log_mel_meta(&spec_shape, &filt_shape)
            .unwrap_or_else(|e| panic!("Op::LogMel: {e}"));
        Thunk::LogMel {
            spec: node_offset(arena, node.inputs[0]),
            filters: node_offset(arena, node.inputs[1]),
            dst: node_offset(arena, node.id),
            outer: meta.outer as u32,
            n_fft: meta.n_fft as u32,
            n_bins: meta.n_bins as u32,
            n_mels: meta.n_mels as u32,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_log_mel_backward(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::LogMelBackward = &node.op else {
        unreachable!()
    };
    {
        let spec_shape = graph.node(node.inputs[0]).shape.clone();
        let filt_shape = graph.node(node.inputs[1]).shape.clone();
        let meta = rlx_ir::audio::log_mel_meta(&spec_shape, &filt_shape)
            .unwrap_or_else(|e| panic!("Op::LogMelBackward: {e}"));
        Thunk::LogMelBackward {
            spec: node_offset(arena, node.inputs[0]),
            filters: node_offset(arena, node.inputs[1]),
            dy: node_offset(arena, node.inputs[2]),
            dst: node_offset(arena, node.id),
            outer: meta.outer as u32,
            n_fft: meta.n_fft as u32,
            n_bins: meta.n_bins as u32,
            n_mels: meta.n_mels as u32,
        }
    }
}

#[allow(unused_variables)]
pub(crate) fn compile_welch_peaks(
    node: &rlx_ir::Node,
    graph: &Graph,
    arena: &crate::arena::Arena,
    matmul_fold: &std::collections::HashMap<NodeId, (NodeId, bool, NodeId, bool)>,
    rng_shared: &std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
    rng: rlx_ir::RngOptions,
) -> Thunk {
    let Op::WelchPeaks { k, n_segments } = &node.op else {
        unreachable!()
    };
    {
        let spec_shape = graph.node(node.inputs[0]).shape.clone();
        let meta = rlx_ir::audio::welch_peaks_meta(&spec_shape, *k, *n_segments)
            .unwrap_or_else(|e| panic!("Op::WelchPeaks: {e}"));
        Thunk::WelchPeaks {
            spec: node_offset(arena, node.inputs[0]),
            dst: node_offset(arena, node.id),
            welch_batch: meta.welch_batch as u32,
            n_fft: meta.n_fft as u32,
            n_segments: meta.n_segments as u32,
            k: meta.k as u32,
        }
    }
}

#[inline(always)]
pub(crate) fn exec_fft1d(t: &Thunk, base: *mut u8) {
    let Thunk::Fft1d {
        src,
        dst,
        outer,
        n_complex,
        inverse,
        norm_tag,
        dtype,
        algo,
    } = t
    else {
        unreachable!()
    };
    if *algo != rlx_ir::FftAlgo::Native {
        unsafe {
            execute_fft1d_pocketfft(
                *src,
                *dst,
                *outer as usize,
                *n_complex as usize,
                *inverse,
                *norm_tag,
                *dtype,
                *algo,
                base,
            )
        };
        return;
    }
    unsafe {
        match dtype {
            rlx_ir::DType::F64 => execute_fft1d_f64(
                *src,
                *dst,
                *outer as usize,
                *n_complex as usize,
                *inverse,
                *norm_tag,
                base,
            ),
            rlx_ir::DType::F32 => execute_fft1d_f32(
                *src,
                *dst,
                *outer as usize,
                *n_complex as usize,
                *inverse,
                *norm_tag,
                base,
            ),
            rlx_ir::DType::C64 => execute_fft1d_c64(
                *src,
                *dst,
                *outer as usize,
                *n_complex as usize,
                *inverse,
                *norm_tag,
                base,
            ),
            other => panic!("Op::Fft on CPU requires F32/F64/C64, got {other:?}"),
        }
    }
}

#[inline(always)]
pub(crate) fn exec_fft_butterfly_stage(t: &Thunk, base: *mut u8) {
    let Thunk::FftButterflyStage {
        state_src,
        state_dst,
        gate_src,
        rev_src,
        tw_re_src,
        tw_im_src,
        batch,
        n_fft,
        stage,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_fft_butterfly_stage_f32(
            *state_src,
            *state_dst,
            *gate_src,
            *rev_src,
            *tw_re_src,
            *tw_im_src,
            *batch as usize,
            *n_fft as usize,
            *stage as usize,
            base,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_log_mel(t: &Thunk, base: *mut u8) {
    let Thunk::LogMel {
        spec,
        filters,
        dst,
        outer,
        n_fft,
        n_bins,
        n_mels,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_log_mel_f32(
            *spec,
            *filters,
            *dst,
            *outer as usize,
            *n_fft as usize,
            *n_bins as usize,
            *n_mels as usize,
            base,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_log_mel_backward(t: &Thunk, base: *mut u8) {
    let Thunk::LogMelBackward {
        spec,
        filters,
        dy,
        dst,
        outer,
        n_fft,
        n_bins,
        n_mels,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_log_mel_backward_f32(
            *spec,
            *filters,
            *dy,
            *dst,
            *outer as usize,
            *n_fft as usize,
            *n_bins as usize,
            *n_mels as usize,
            base,
        );
    }
}

#[inline(always)]
pub(crate) fn exec_welch_peaks(t: &Thunk, base: *mut u8) {
    let Thunk::WelchPeaks {
        spec,
        dst,
        welch_batch,
        n_fft,
        n_segments,
        k,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_welch_peaks_f32(
            *spec,
            *dst,
            *welch_batch as usize,
            *n_fft as usize,
            *n_segments as usize,
            *k as usize,
            base,
        );
    }
}

/// Execute a batched 1D FFT in the f64 2N-real-block layout.
/// Each "row" is `2N` f64 elements: first `N` real, then `N` imag.
/// The `outer` rows are independent and processed sequentially.
///
/// Both forward and inverse use the same Cooley-Tukey radix-2 DIT
/// kernel — only the twiddle-factor sign differs. Power-of-2 only
/// (the IR builder rejects non-power-of-2 sizes at graph-build time).
/// Batched 1D FFT on the f64 2N-real-block layout. Public so other
/// backend crates can invoke this as a host fallback against a
/// unified-memory arena (e.g. rlx-metal: sync the command buffer,
/// pass the Metal `Buffer::contents()` pointer as `base`, restart the
/// command buffer). Self-contained — no rlx-cpu state required.
///
/// Safety: `base + src` and `base + dst` must be valid for the
/// `outer * 2 * n_complex * sizeof::<f64>()` byte range and stay
/// alive for the duration of the call.
pub unsafe fn execute_fft1d_f64(
    src: usize,
    dst: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    base: *mut u8,
) {
    let row_elems = 2 * n_complex;
    let norm = rlx_ir::fft::FftNorm::from_tag(norm_tag);
    let scale = norm.output_scale(n_complex, inverse);
    let is_pow2 = n_complex.is_power_of_two();
    let use_naive = !is_pow2 && n_complex <= 16;
    let scratch_template = if is_pow2 || use_naive {
        BluesteinScratchF64::empty()
    } else {
        BluesteinScratchF64::build(n_complex, inverse)
    };

    let run_row = |bp: *mut u8,
                   re: &mut [f64],
                   im: &mut [f64],
                   scratch: &mut BluesteinScratchF64,
                   o: usize| {
        let row_offset = src + o * row_elems * std::mem::size_of::<f64>();
        let s = unsafe { sl_f64(row_offset, bp, row_elems) };
        re.copy_from_slice(&s[..n_complex]);
        im.copy_from_slice(&s[n_complex..]);
        if is_pow2 {
            fft_radix2_inplace_f64(re, im, inverse);
        } else if use_naive {
            fft_naive_inplace_f64(re, im, inverse);
        } else {
            fft_bluestein_inplace_f64(re, im, inverse, scratch);
        }
        if scale != 1.0 {
            re.iter_mut().for_each(|v| *v *= scale);
            im.iter_mut().for_each(|v| *v *= scale);
        }
        let dst_offset = dst + o * row_elems * std::mem::size_of::<f64>();
        let d = unsafe { sl_mut_f64(dst_offset, bp, row_elems) };
        d[..n_complex].copy_from_slice(re);
        d[n_complex..].copy_from_slice(im);
    };

    let parallel = outer >= 8
        && (outer as u64) * (n_complex as u64) >= (1 << 15)
        && cpu_fft_parallel_enabled();
    if parallel {
        use rayon::prelude::*;
        let p = FftArenaPtr(base);
        (0..outer).into_par_iter().for_each_init(
            || {
                (
                    vec![0f64; n_complex],
                    vec![0f64; n_complex],
                    scratch_template.clone(),
                )
            },
            move |(re, im, scratch), o| run_row(p.ptr(), re, im, scratch, o),
        );
    } else {
        let mut re = vec![0f64; n_complex];
        let mut im = vec![0f64; n_complex];
        let mut scratch = scratch_template;
        for o in 0..outer {
            run_row(base, &mut re, &mut im, &mut scratch, o);
        }
    }
}

/// Ternary pruned radix-2 butterfly stage on `[batch, n_fft, 2]` interleaved state.
pub unsafe fn execute_fft_butterfly_stage_f32(
    state_src: usize,
    state_dst: usize,
    gate_src: usize,
    rev_src: usize,
    tw_re_src: usize,
    tw_im_src: usize,
    batch: usize,
    n_fft: usize,
    stage: usize,
    base: *mut u8,
) {
    let half = n_fft / 2;
    let stride = 1usize << stage;
    let gate = unsafe { sl(gate_src, base, half) };
    let rev = unsafe { sl(rev_src, base, half) };
    let tw_re = unsafe { sl(tw_re_src, base, half) };
    let tw_im = unsafe { sl(tw_im_src, base, half) };
    let row_elems = n_fft * 2;
    for b in 0..batch {
        let in_off = state_src + b * row_elems * std::mem::size_of::<f32>();
        let out_off = state_dst + b * row_elems * std::mem::size_of::<f32>();
        let inp = unsafe { sl(in_off, base, row_elems) };
        let out = unsafe { sl_mut(out_off, base, row_elems) };
        out.copy_from_slice(inp);
        for bf in 0..half {
            if gate[bf] == 0.0 {
                continue;
            }
            let group = bf / stride;
            let k = bf % stride;
            let i0 = group * 2 * stride + k;
            let i1 = i0 + stride;
            let w_re = tw_re[bf];
            let w_im = tw_im[bf];
            let in_a_re = inp[i0 * 2];
            let in_a_im = inp[i0 * 2 + 1];
            let in_b_re = inp[i1 * 2];
            let in_b_im = inp[i1 * 2 + 1];
            let (b_re, b_im) = (
                in_b_re * w_re - in_b_im * w_im,
                in_b_re * w_im + in_b_im * w_re,
            );
            let (top_re, top_im) = (in_a_re + b_re, in_a_im + b_im);
            let (bot_re, bot_im) = (in_a_re - b_re, in_a_im - b_im);
            let (oa_re, oa_im, ob_re, ob_im) = if rev[bf] >= 0.5 {
                (bot_re, bot_im, top_re, top_im)
            } else {
                (top_re, top_im, bot_re, bot_im)
            };
            out[i0 * 2] = oa_re;
            out[i0 * 2 + 1] = oa_im;
            out[i1 * 2] = ob_re;
            out[i1 * 2 + 1] = ob_im;
        }
    }
}

/// f32 mirror of `execute_fft1d_f64`. Same public-host-fallback role.
/// native FFT batch loop: rayon-parallelize rows unless `RLX_FFT_CPU_PARALLEL`
/// is `0`/`off`/`false`. Default on.
pub(crate) fn cpu_fft_parallel_enabled() -> bool {
    !rlx_ir::env::var("RLX_FFT_CPU_PARALLEL").is_some_and(|v| {
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    })
}

/// Radix-4 CPU FFT for pure powers of four unless `RLX_FFT_RADIX4` is
/// `0`/`off`/`false`. Default on.
pub(crate) fn cpu_fft_radix4_enabled() -> bool {
    !rlx_ir::env::var("RLX_FFT_RADIX4").is_some_and(|v| {
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    })
}

/// Arena base pointer wrapper that is `Send`/`Sync` so the FFT batch loop can
/// hand it to rayon workers. Safe because every row `o` reads and writes a
/// disjoint `row_elems`-wide slice of the arena (`src`/`dst` are either equal or
/// non-overlapping regions), so concurrent rows never touch the same bytes.
#[derive(Clone, Copy)]
pub(crate) struct FftArenaPtr(*mut u8);
// SAFETY: see FftArenaPtr doc — per-row slices are disjoint.
unsafe impl Send for FftArenaPtr {}
unsafe impl Sync for FftArenaPtr {}
impl FftArenaPtr {
    /// Take by `self` so closures capture the whole (Send/Sync) wrapper rather
    /// than the bare `*mut u8` field (edition-2021 disjoint closure capture).
    #[inline]
    fn ptr(self) -> *mut u8 {
        self.0
    }
}

/// `Op::FftQ` against an arena, by byte offset.
///
/// Free-standing and public so the GPU backends can reach it: Metal runs it
/// directly on its unified-memory arena and wgpu runs it on a readback, the
/// same host-fallback pattern they already use for the FFT variants they have
/// no kernel for. WGSL has no 64-bit integers, which the Q30 twiddle products
/// need, so a native wgpu kernel would have to emulate them.
///
/// # Safety
///
/// `base + src` and `base + dst` must each address `outer * 2 * n_complex`
/// readable/writable `i32`s.
/// Largest integer f32 represents exactly.
const FFT_Q_F32_EXACT_INT: i64 = 1 << 24;

/// `Op::FftQ` against a staged span from an arena that stores integer tensors
/// as f32 *values* — CUDA, ROCm, wgpu.
///
/// Converts f32->i32, transforms, converts back. Lives here rather than in
/// `rlx-gpu-host` because that crate owns staging, not compute — and because
/// the conversions parallelize exactly like the transform does. On a 256x1024
/// batch they are over a million elements each way, which is not a rounding
/// error next to the FFT itself.
///
/// Exact while every value stays inside f32's exact-integer range; past that it
/// errors rather than dropping low bits.
#[allow(clippy::too_many_arguments)]
pub fn fft1d_q32_f32_valued(
    host: &mut [u8],
    src_elem: usize,
    dst_elem: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm: rlx_ir::fft::FftNorm,
    scale: rlx_ir::fft::FftQScale,
) -> Result<(), String> {
    use rayon::prelude::*;
    let elems = outer * 2 * n_complex;
    // Same break-even shape as the transform: below this, dispatch costs more
    // than the conversion saves.
    let parallel = elems >= (1 << 15) && cpu_fft_parallel_enabled();

    let src = &host[src_elem * 4..(src_elem + elems) * 4];
    let mut work = vec![0i32; elems];
    // Byte-wise rather than a cast: the staged buffer carries no alignment
    // guarantee, and rlx-cpu deliberately has no bytemuck dependency.
    let convert_in = |(slot, b): (&mut i32, &[u8])| -> Result<(), String> {
        let v = f32::from_le_bytes(b.try_into().unwrap());
        if !v.is_finite() || f64::from(v).abs() >= FFT_Q_F32_EXACT_INT as f64 {
            return Err(format!(
                "Op::FftQ input {v} is outside f32's exact-integer range; this backend \
                 stores integer tensors as f32 values"
            ));
        }
        *slot = v.round() as i32;
        Ok(())
    };
    if parallel {
        work.par_iter_mut()
            .zip(src.par_chunks_exact(4))
            .try_for_each(convert_in)?;
    } else {
        // `as_chunks` would hand the closure `&[u8; 4]`, but `convert_in` is
        // shared with the rayon arm above and rayon has no const-size
        // `par_as_chunks`. Keep both arms feeding the same `&[u8]` signature.
        // `unknown_lints` first: the clippy lint itself only exists from 1.100,
        // and every older toolchain rejects the bare name under the workspace's
        // `-D unknown-lints`.
        #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
        work.iter_mut()
            .zip(src.chunks_exact(4))
            .try_for_each(convert_in)?;
    }

    fft1d_q32_block_parallel(&mut work, outer, n_complex, inverse, norm, scale)?;

    if let Some(&bad) = work
        .iter()
        .find(|&&v| i64::from(v).abs() >= FFT_Q_F32_EXACT_INT)
    {
        return Err(format!(
            "Op::FftQ result {bad} exceeds f32's exact-integer range on a backend that \
             stores integers as f32 values. Use FftQScale::PerStage, or keep \
             |input| below 2^24/n."
        ));
    }
    let dst = &mut host[dst_elem * 4..(dst_elem + elems) * 4];
    if parallel {
        dst.par_chunks_exact_mut(4)
            .zip(work.par_iter())
            .for_each(|(b, &v)| b.copy_from_slice(&(v as f32).to_le_bytes()));
    } else {
        for (b, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(work.iter()) {
            b.copy_from_slice(&(v as f32).to_le_bytes());
        }
    }
    Ok(())
}

/// `fft1d_q32_block` with the batch fanned out across rows.
///
/// Rows of a block transform are independent and share only the plan's
/// read-only twiddles, so this is **bit-identical** to the serial loop — not an
/// approximation traded for speed.
///
/// Gated exactly like the f32 path: rayon dispatch costs more than it saves on
/// small batches. Without this the fixed-point kernel was the only FFT variant
/// running single-threaded, which made it look ~4x slower than f32 at
/// 256x1024 when the arithmetic itself is within a few percent.
/// `RLX_FFT_CPU_PARALLEL=0` forces serial.
pub fn fft1d_q32_block_parallel(
    data: &mut [i32],
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm: rlx_ir::fft::FftNorm,
    scale: rlx_ir::fft::FftQScale,
) -> Result<(), String> {
    let parallel = outer >= 8
        && (outer as u64) * (n_complex as u64) >= (1 << 15)
        && cpu_fft_parallel_enabled();
    if !parallel {
        return rlx_ir::fft::fft1d_q32_block(data, outer, n_complex, inverse, norm, scale);
    }
    if data.len() != outer * 2 * n_complex {
        return Err(format!(
            "fixed-point FFT expects {} elements ({outer} x 2 x {n_complex}), got {}",
            outer * 2 * n_complex,
            data.len()
        ));
    }
    let plan = rlx_ir::fft::FftQ32Plan::new(n_complex, inverse, norm, scale)?;
    use rayon::prelude::*;
    data.par_chunks_exact_mut(plan.row_elems())
        .for_each(|row| plan.run_row(row));
    Ok(())
}

pub unsafe fn execute_fft1d_q32(
    src: usize,
    dst: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    scale_tag: u32,
    base: *mut u8,
) {
    let elems = outer * 2 * n_complex;
    let s = std::slice::from_raw_parts(base.add(src).aligned_cast::<i32>(), elems);
    let d = std::slice::from_raw_parts_mut(base.add(dst).aligned_cast::<i32>(), elems);
    d.copy_from_slice(s);
    fft1d_q32_block_parallel(
        d,
        outer,
        n_complex,
        inverse,
        rlx_ir::fft::FftNorm::from_tag(norm_tag),
        rlx_ir::fft::FftQScale::from_tag(scale_tag),
    )
    .unwrap_or_else(|e| panic!("Op::FftQ: {e}"));
}

/// `Op::FftQ` on CPU.
pub(crate) fn exec_fft1d_q(t: &Thunk, base: *mut u8) {
    let Thunk::Fft1dQ {
        src,
        dst,
        outer,
        n_complex,
        inverse,
        norm_tag,
        scale_tag,
    } = t
    else {
        unreachable!()
    };
    unsafe {
        execute_fft1d_q32(
            *src,
            *dst,
            *outer as usize,
            *n_complex as usize,
            *inverse,
            *norm_tag,
            *scale_tag,
            base,
        );
    }
}

pub unsafe fn execute_fft1d_f32(
    src: usize,
    dst: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    base: *mut u8,
) {
    let row_elems = 2 * n_complex;
    let norm = rlx_ir::fft::FftNorm::from_tag(norm_tag);
    let scale = norm.output_scale(n_complex, inverse) as f32;
    let is_pow2 = n_complex.is_power_of_two();
    // Several power-of-two rows: transform FFT_LANES rows at once (one
    // twiddle per butterfly applied across the lanes, which vectorizes).
    if is_pow2 && n_complex >= 2 && outer >= 2 {
        unsafe { fft_pow2_rows_batched_f32(src, dst, outer, n_complex, inverse, scale, base) };
        return;
    }
    let use_naive = !is_pow2 && n_complex <= 16;
    // Pure powers of four take the radix-4 path (fewer stages); `RLX_FFT_RADIX4=0`
    // forces radix-2 (A/B benchmarking). n<16 stays radix-2 (win negligible).
    let use_radix4 = is_pow2 && n_complex >= 16 && is_pow4(n_complex) && cpu_fft_radix4_enabled();
    let scratch_template = if is_pow2 || use_naive {
        BluesteinScratchF32::empty()
    } else {
        BluesteinScratchF32::build(n_complex, inverse)
    };

    // One independent FFT per row. Writes to `re`/`im` scratch then to the row's
    // arena slice; safe to run rows concurrently (see FftArenaPtr).
    let run_row = |bp: *mut u8,
                   re: &mut [f32],
                   im: &mut [f32],
                   scratch: &mut BluesteinScratchF32,
                   o: usize| {
        let row_offset = src + o * row_elems * std::mem::size_of::<f32>();
        let s = unsafe { sl(row_offset, bp, row_elems) };
        re.copy_from_slice(&s[..n_complex]);
        im.copy_from_slice(&s[n_complex..]);
        if use_radix4 {
            fft_radix4_inplace_f32(re, im, inverse);
        } else if is_pow2 {
            fft_radix2_inplace_f32(re, im, inverse);
        } else if use_naive {
            fft_naive_inplace_f32(re, im, inverse);
        } else {
            fft_bluestein_inplace_f32(re, im, inverse, scratch);
        }
        if scale != 1.0 {
            re.iter_mut().for_each(|v| *v *= scale);
            im.iter_mut().for_each(|v| *v *= scale);
        }
        let dst_offset = dst + o * row_elems * std::mem::size_of::<f32>();
        let d = unsafe { sl_mut(dst_offset, bp, row_elems) };
        d[..n_complex].copy_from_slice(re);
        d[n_complex..].copy_from_slice(im);
    };

    // Rows are independent — parallelize across the batch once there's enough
    // work to amortize rayon's dispatch overhead. `for_each_init` builds the
    // re/im scratch and a scratch-template clone once per worker, not per row.
    // `RLX_FFT_CPU_PARALLEL=0` forces serial (A/B benchmarking / escape hatch).
    // Threshold: measured break-even is ~outer·n ≈ 2^15 (bench_fft_cpu_parallel);
    // below it rayon dispatch dominates and parallel regresses (e.g. 0.5× at
    // n=256 batch=16), so gate on both a row floor and total work.
    let parallel = outer >= 8
        && (outer as u64) * (n_complex as u64) >= (1 << 15)
        && cpu_fft_parallel_enabled();
    if parallel {
        use rayon::prelude::*;
        let p = FftArenaPtr(base);
        (0..outer).into_par_iter().for_each_init(
            || {
                (
                    vec![0f32; n_complex],
                    vec![0f32; n_complex],
                    scratch_template.clone(),
                )
            },
            move |(re, im, scratch), o| run_row(p.ptr(), re, im, scratch, o),
        );
    } else {
        let mut re = vec![0f32; n_complex];
        let mut im = vec![0f32; n_complex];
        let mut scratch = scratch_template;
        for o in 0..outer {
            run_row(base, &mut re, &mut im, &mut scratch, o);
        }
    }
}

/// Rows transformed together by [`fft_pow2_rows_batched_f32`].
const FFT_LANES: usize = 8;

/// Radix-2 DIT FFT of `outer` power-of-two rows (2N real-block layout),
/// [`FFT_LANES`] rows at a time in structure-of-arrays form: every butterfly
/// applies one twiddle to all lanes, so the lane loops compile to SIMD. The
/// per-row path ([`fft_radix2_inplace_f32`]) is scalar and was ~50× slower on
/// batches of short rows (1024 rows of n = 32: ~0.5 ms vs pocketfft's
/// ~10 µs). Twiddles come from one table, each `cos`/`sin` evaluated in f64
/// and rounded once (no recurrence drift).
///
/// # Safety
/// `src`/`dst` rows (`outer · 2N` f32 each) must be valid in `base`; they may
/// be the same buffer.
unsafe fn fft_pow2_rows_batched_f32(
    src: usize,
    dst: usize,
    outer: usize,
    n: usize,
    inverse: bool,
    scale: f32,
    base: *mut u8,
) {
    const W: usize = FFT_LANES;
    let bits = n.trailing_zeros();
    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let half_n = n / 2;
    let tw: Vec<(f32, f32)> = (0..half_n)
        .map(|j| {
            let th = sign * std::f64::consts::TAU * j as f64 / n as f64;
            (ref_cos(th) as f32, ref_sin(th) as f32)
        })
        .collect();
    let rev: Vec<usize> = (0..n)
        .map(|t| {
            if bits == 0 {
                0
            } else {
                t.reverse_bits() >> (usize::BITS - bits)
            }
        })
        .collect();
    let row_elems = 2 * n;
    let groups = outer.div_ceil(W);

    let run_group = |bp: *mut u8, re: &mut [[f32; W]], im: &mut [[f32; W]], gi: usize| {
        let lanes = W.min(outer - gi * W);
        let in_off = src + gi * W * row_elems * std::mem::size_of::<f32>();
        let out_off = dst + gi * W * row_elems * std::mem::size_of::<f32>();
        let rows_in = unsafe { sl(in_off, bp, lanes * row_elems) };
        let g = FftGroup {
            n,
            lanes,
            inverse,
            rev: &rev,
            tw: &tw,
        };
        fft_group(&g, rows_in, re, im);
        let rows_out = unsafe { sl_mut(out_off, bp, lanes * row_elems) };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if lanes == W && n.is_multiple_of(4) {
            lane_simd::store(rows_out, n, re, im, scale);
            return;
        }
        for l in 0..lanes {
            let d = &mut rows_out[l * row_elems..(l + 1) * row_elems];
            for t in 0..n {
                d[t] = re[t][l] * scale;
                d[n + t] = im[t][l] * scale;
            }
        }
    };

    // An engaged spin pool (small graphs): a range of groups per thread.
    let p = FftArenaPtr(base);
    if crate::pool::spin_split(groups, outer * n, &|g0, g1| {
        let (mut re, mut im) = (vec![[0f32; W]; n], vec![[0f32; W]; n]);
        for gi in g0..g1 {
            run_group(p.ptr(), &mut re, &mut im, gi);
        }
    }) {
        return;
    }
    let parallel =
        groups >= 2 && (outer as u64) * (n as u64) >= (1 << 15) && cpu_fft_parallel_enabled();
    if parallel {
        use rayon::prelude::*;
        let p = FftArenaPtr(base);
        (0..groups).into_par_iter().for_each_init(
            || (vec![[0f32; W]; n], vec![[0f32; W]; n]),
            move |(re, im), gi| run_group(p.ptr(), re, im, gi),
        );
    } else {
        let mut re = vec![[0f32; W]; n];
        let mut im = vec![[0f32; W]; n];
        for gi in 0..groups {
            run_group(base, &mut re, &mut im, gi);
        }
    }
}

/// Shared inputs of one [`FFT_LANES`]-row group of
/// [`fft_pow2_rows_batched_f32`].
struct FftGroup<'a> {
    n: usize,
    lanes: usize,
    inverse: bool,
    rev: &'a [usize],
    tw: &'a [(f32, f32)],
}

/// Load a group bit-reversed into lane-major `re`/`im` and run every radix-2
/// stage. Unused lanes of a partial group stay zero. (An AVX2-compiled copy
/// measured no faster on an i9-12900H: data movement dominates.)
fn fft_group(
    g: &FftGroup,
    rows_in: &[f32],
    re: &mut [[f32; FFT_LANES]],
    im: &mut [[f32; FFT_LANES]],
) {
    const W: usize = FFT_LANES;
    let n = g.n;
    let row_elems = 2 * n;
    // Bit-reversed load, frequency-major: each step gathers one element of
    // every lane and writes one contiguous `[f32; W]` (2× faster than
    // scattering row by row at n = 1024).
    let rows_in = &rows_in[..g.lanes * row_elems];
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let simd = g.lanes == W && n.is_multiple_of(4);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let simd = false;
    if simd {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        lane_simd::load(rows_in, n, g.rev, re, im);
    } else if g.lanes == W {
        // Full group: a constant-bound lane loop (unrolled / vectorized).
        for t in 0..n {
            let (mut r, mut i) = ([0f32; W], [0f32; W]);
            for l in 0..W {
                r[l] = rows_in[l * row_elems + t];
                i[l] = rows_in[l * row_elems + n + t];
            }
            re[g.rev[t]] = r;
            im[g.rev[t]] = i;
        }
    } else {
        for t in 0..n {
            let (mut r, mut i) = ([0f32; W], [0f32; W]);
            for l in 0..g.lanes {
                r[l] = rows_in[l * row_elems + t];
                i[l] = rows_in[l * row_elems + n + t];
            }
            re[g.rev[t]] = r;
            im[g.rev[t]] = i;
        }
    }
    // Stages len = 2 and 4 fused: their twiddles are 1 and ∓i, so no
    // multiplies. The rotation by ∓i of b is σ·(b_im, −b_re), σ = ±1.
    let first = if n >= 4 {
        let sigma = if g.inverse { -1.0f32 } else { 1.0 };
        for (r, i) in re
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<4>().0.iter_mut())
        {
            for l in 0..W {
                let (a0r, a0i) = (r[0][l] + r[1][l], i[0][l] + i[1][l]);
                let (a1r, a1i) = (r[0][l] - r[1][l], i[0][l] - i[1][l]);
                let (a2r, a2i) = (r[2][l] + r[3][l], i[2][l] + i[3][l]);
                let (a3r, a3i) = (r[2][l] - r[3][l], i[2][l] - i[3][l]);
                let (tr, ti) = (sigma * a3i, -sigma * a3r);
                r[0][l] = a0r + a2r;
                i[0][l] = a0i + a2i;
                r[2][l] = a0r - a2r;
                i[2][l] = a0i - a2i;
                r[1][l] = a1r + tr;
                i[1][l] = a1i + ti;
                r[3][l] = a1r - tr;
                i[3][l] = a1i - ti;
            }
        }
        8
    } else {
        2
    };
    let mut len = first;
    while len <= n {
        let half = len / 2;
        let stride = n / len;
        for (blk_re, blk_im) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
            let (lo_re, hi_re) = blk_re.split_at_mut(half);
            let (lo_im, hi_im) = blk_im.split_at_mut(half);
            for k in 0..half {
                let (wr, wi) = g.tw[k * stride];
                let (ar, br) = (&mut lo_re[k], &mut hi_re[k]);
                let (ai, bi) = (&mut lo_im[k], &mut hi_im[k]);
                for l in 0..W {
                    let tr = wr * br[l] - wi * bi[l];
                    let ti = wr * bi[l] + wi * br[l];
                    br[l] = ar[l] - tr;
                    bi[l] = ai[l] - ti;
                    ar[l] += tr;
                    ai[l] += ti;
                }
            }
        }
        len *= 2;
    }
}

/// The full-group load and store of [`fft_pow2_rows_batched_f32`] as 4×4
/// register transposes (SSE / NEON, both baseline): row-major `[lane, t]`
/// ↔ lane-major `[t][lane]`. 2× faster than the element loops at n = 32,
/// which compile to scalar gathers / scatters.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod lane_simd {
    use super::FFT_LANES as W;

    #[cfg(target_arch = "x86_64")]
    mod v {
        use std::arch::x86_64::*;
        pub type V = __m128;
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            unsafe { _mm_loadu_ps(p) }
        }
        #[inline(always)]
        pub unsafe fn store(p: *mut f32, v: V) {
            unsafe { _mm_storeu_ps(p, v) }
        }
        #[inline(always)]
        pub unsafe fn scale(v: V, s: f32) -> V {
            unsafe { _mm_mul_ps(v, _mm_set1_ps(s)) }
        }
        #[inline(always)]
        pub unsafe fn tr4([a, b, c, d]: [V; 4]) -> [V; 4] {
            unsafe {
                let (t0, t1) = (_mm_unpacklo_ps(a, b), _mm_unpacklo_ps(c, d));
                let (t2, t3) = (_mm_unpackhi_ps(a, b), _mm_unpackhi_ps(c, d));
                [
                    _mm_movelh_ps(t0, t1),
                    _mm_movehl_ps(t1, t0),
                    _mm_movelh_ps(t2, t3),
                    _mm_movehl_ps(t3, t2),
                ]
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    mod v {
        use std::arch::aarch64::*;
        pub type V = float32x4_t;
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            unsafe { vld1q_f32(p) }
        }
        #[inline(always)]
        pub unsafe fn store(p: *mut f32, v: V) {
            unsafe { vst1q_f32(p, v) }
        }
        #[inline(always)]
        pub unsafe fn scale(v: V, s: f32) -> V {
            unsafe { vmulq_n_f32(v, s) }
        }
        #[inline(always)]
        pub unsafe fn tr4([a, b, c, d]: [V; 4]) -> [V; 4] {
            unsafe {
                let (t0, t1) = (vtrn1q_f32(a, b), vtrn2q_f32(a, b));
                let (t2, t3) = (vtrn1q_f32(c, d), vtrn2q_f32(c, d));
                let lo = |x: V, y: V| {
                    vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(x),
                        vreinterpretq_f64_f32(y),
                    ))
                };
                let hi = |x: V, y: V| {
                    vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(x),
                        vreinterpretq_f64_f32(y),
                    ))
                };
                [lo(t0, t2), lo(t1, t3), hi(t0, t2), hi(t1, t3)]
            }
        }
    }

    /// `rows [W, 2n]` (real-block rows) → `re[rev[t]]`, `im[rev[t]]`.
    pub(super) fn load(
        rows: &[f32],
        n: usize,
        rev: &[usize],
        re: &mut [[f32; W]],
        im: &mut [[f32; W]],
    ) {
        let row = 2 * n;
        assert!(rows.len() >= W * row && n.is_multiple_of(4) && re.len() >= n && im.len() >= n);
        let p = rows.as_ptr();
        for h in 0..W / 4 {
            for (part, dst) in [&mut *re, &mut *im].into_iter().enumerate() {
                for t0 in (0..n).step_by(4) {
                    // SAFETY: rows (4h + l) < W, columns part·n + t0 + 3 < 2n.
                    let x = unsafe {
                        v::tr4(std::array::from_fn(|l| {
                            v::load(p.add((4 * h + l) * row + part * n + t0))
                        }))
                    };
                    for (q, xq) in x.into_iter().enumerate() {
                        // SAFETY: lanes 4h..4h + 4 of one `[f32; W]`.
                        unsafe { v::store(dst[rev[t0 + q]].as_mut_ptr().add(4 * h), xq) };
                    }
                }
            }
        }
    }

    /// `re`, `im` (lane-major) → `rows [W, 2n]`, times `scale`.
    pub(super) fn store(rows: &mut [f32], n: usize, re: &[[f32; W]], im: &[[f32; W]], scale: f32) {
        let row = 2 * n;
        assert!(rows.len() >= W * row && n.is_multiple_of(4) && re.len() >= n && im.len() >= n);
        let p = rows.as_mut_ptr();
        for h in 0..W / 4 {
            for (part, src) in [re, im].into_iter().enumerate() {
                for t0 in (0..n).step_by(4) {
                    // SAFETY: as in `load`, mirrored.
                    unsafe {
                        let x = v::tr4(std::array::from_fn(|q| {
                            v::load(src[t0 + q].as_ptr().add(4 * h))
                        }));
                        for (l, xl) in x.into_iter().enumerate() {
                            let xl = if scale == 1.0 {
                                xl
                            } else {
                                v::scale(xl, scale)
                            };
                            v::store(p.add((4 * h + l) * row + part * n + t0), xl);
                        }
                    }
                }
            }
        }
    }
}

/// C64 interleaved layout: each complex element is `[re: f32, im: f32]`.
pub unsafe fn execute_fft1d_c64(
    src: usize,
    dst: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    base: *mut u8,
) {
    let row_bytes = n_complex * 8;
    let norm = rlx_ir::fft::FftNorm::from_tag(norm_tag);
    let scale = norm.output_scale(n_complex, inverse) as f32;
    let is_pow2 = n_complex.is_power_of_two();
    let use_naive = !is_pow2 && n_complex <= 16;
    let scratch_template = if is_pow2 || use_naive {
        BluesteinScratchF32::empty()
    } else {
        BluesteinScratchF32::build(n_complex, inverse)
    };

    // One independent FFT per row (interleaved [re,im] complex layout).
    let run_row = |bp: *mut u8,
                   re: &mut [f32],
                   im: &mut [f32],
                   scratch: &mut BluesteinScratchF32,
                   o: usize| {
        let row_offset = src + o * row_bytes;
        for i in 0..n_complex {
            let elem_off = row_offset + i * 8;
            re[i] = f32::from_le_bytes([
                unsafe { *bp.add(elem_off) },
                unsafe { *bp.add(elem_off + 1) },
                unsafe { *bp.add(elem_off + 2) },
                unsafe { *bp.add(elem_off + 3) },
            ]);
            im[i] = f32::from_le_bytes([
                unsafe { *bp.add(elem_off + 4) },
                unsafe { *bp.add(elem_off + 5) },
                unsafe { *bp.add(elem_off + 6) },
                unsafe { *bp.add(elem_off + 7) },
            ]);
        }
        if is_pow2 {
            fft_radix2_inplace_f32(re, im, inverse);
        } else if use_naive {
            fft_naive_inplace_f32(re, im, inverse);
        } else {
            fft_bluestein_inplace_f32(re, im, inverse, scratch);
        }
        if scale != 1.0 {
            re.iter_mut().for_each(|v| *v *= scale);
            im.iter_mut().for_each(|v| *v *= scale);
        }
        let dst_row = dst + o * row_bytes;
        for i in 0..n_complex {
            let elem_off = dst_row + i * 8;
            let re_b = re[i].to_le_bytes();
            let im_b = im[i].to_le_bytes();
            for j in 0..4 {
                unsafe { *bp.add(elem_off + j) = re_b[j] };
                unsafe { *bp.add(elem_off + 4 + j) = im_b[j] };
            }
        }
    };

    let parallel = outer >= 8
        && (outer as u64) * (n_complex as u64) >= (1 << 15)
        && cpu_fft_parallel_enabled();
    if parallel {
        use rayon::prelude::*;
        let p = FftArenaPtr(base);
        (0..outer).into_par_iter().for_each_init(
            || {
                (
                    vec![0f32; n_complex],
                    vec![0f32; n_complex],
                    scratch_template.clone(),
                )
            },
            move |(re, im, scratch), o| run_row(p.ptr(), re, im, scratch, o),
        );
    } else {
        let mut re = vec![0f32; n_complex];
        let mut im = vec![0f32; n_complex];
        let mut scratch = scratch_template;
        for o in 0..outer {
            run_row(base, &mut re, &mut im, &mut scratch, o);
        }
    }
}

/// Dtype-dispatching host entry for `Op::LogMel` (shared by GPU host fallbacks).
pub unsafe fn execute_log_mel(
    spec: usize,
    filters: usize,
    dst: usize,
    outer: usize,
    n_fft: usize,
    n_bins: usize,
    n_mels: usize,
    base: *mut u8,
) {
    execute_log_mel_f32(spec, filters, dst, outer, n_fft, n_bins, n_mels, base);
}

pub unsafe fn execute_log_mel_f32(
    spec: usize,
    filters: usize,
    dst: usize,
    outer: usize,
    n_fft: usize,
    n_bins: usize,
    n_mels: usize,
    base: *mut u8,
) {
    let spec_ptr = base.add(spec).aligned_cast::<f32>();
    let filt_ptr = base.add(filters).aligned_cast::<f32>();
    let dst_ptr = base.add(dst).aligned_cast::<f32>();
    let spec = std::slice::from_raw_parts(spec_ptr, outer * n_fft * 2);
    let filters = std::slice::from_raw_parts(filt_ptr, n_mels * n_bins);
    let out = std::slice::from_raw_parts_mut(dst_ptr, outer * n_mels);
    rlx_ir::audio::log_mel_block_f32(spec, filters, outer, n_fft, n_bins, n_mels, out);
}

pub unsafe fn execute_welch_peaks_f32(
    spec: usize,
    dst: usize,
    welch_batch: usize,
    n_fft: usize,
    n_segments: usize,
    k: usize,
    base: *mut u8,
) {
    let spec_ptr = base.add(spec).aligned_cast::<f32>();
    let dst_ptr = base.add(dst).aligned_cast::<f32>();
    let outer = welch_batch * n_segments;
    let spec = std::slice::from_raw_parts(spec_ptr, outer * n_fft * 2);
    let out = std::slice::from_raw_parts_mut(dst_ptr, welch_batch * k * 2);
    rlx_ir::audio::welch_peaks_block_f32(spec, welch_batch, n_fft, n_segments, k, out);
}

pub unsafe fn execute_log_mel_backward_f32(
    spec: usize,
    filters: usize,
    dy: usize,
    dst: usize,
    outer: usize,
    n_fft: usize,
    n_bins: usize,
    n_mels: usize,
    base: *mut u8,
) {
    let spec_ptr = base.add(spec).aligned_cast::<f32>();
    let filt_ptr = base.add(filters).aligned_cast::<f32>();
    let dy_ptr = base.add(dy).aligned_cast::<f32>();
    let dst_ptr = base.add(dst).aligned_cast::<f32>();
    let spec = std::slice::from_raw_parts(spec_ptr, outer * n_fft * 2);
    let filters = std::slice::from_raw_parts(filt_ptr, n_mels * n_bins);
    let dy = std::slice::from_raw_parts(dy_ptr, outer * n_mels);
    let d_spec = std::slice::from_raw_parts_mut(dst_ptr, outer * n_fft * 2);
    d_spec.fill(0.0);
    rlx_ir::audio::log_mel_block_vjp(spec, filters, dy, outer, n_fft, n_bins, n_mels, d_spec);
}

/// Dtype-dispatching host entry for `Op::Fft` (shared by GPU host fallbacks).
pub unsafe fn execute_fft1d(
    src: usize,
    dst: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    dtype: rlx_ir::DType,
    base: *mut u8,
) {
    match dtype {
        rlx_ir::DType::F32 => {
            execute_fft1d_f32(src, dst, outer, n_complex, inverse, norm_tag, base)
        }
        rlx_ir::DType::F64 => {
            execute_fft1d_f64(src, dst, outer, n_complex, inverse, norm_tag, base)
        }
        rlx_ir::DType::C64 => {
            execute_fft1d_c64(src, dst, outer, n_complex, inverse, norm_tag, base)
        }
        other => panic!("execute_fft1d: unsupported dtype {other:?}"),
    }
}

/// f32 in-place radix-2 DIT Cooley-Tukey. Structurally identical to
/// the f64 path; twiddle recurrence is kept in f64 so accumulated
/// rotation drift doesn't dominate the per-stage error budget at
/// larger N.
pub(crate) fn fft_radix2_inplace_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(
        n.is_power_of_two(),
        "fft_radix2_f32: n={n} must be a power of two"
    );
    if n <= 1 {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let theta = sign * 2.0 * std::f64::consts::PI / (len as f64);
        let w_re_step = ref_cos(theta);
        let w_im_step = ref_sin(theta);
        let mut i = 0usize;
        while i < n {
            let mut wre = 1.0_f64;
            let mut wim = 0.0_f64;
            for k in 0..half {
                let wre_f = wre as f32;
                let wim_f = wim as f32;
                let t_re = wre_f * re[i + k + half] - wim_f * im[i + k + half];
                let t_im = wre_f * im[i + k + half] + wim_f * re[i + k + half];
                let u_re = re[i + k];
                let u_im = im[i + k];
                re[i + k] = u_re + t_re;
                im[i + k] = u_im + t_im;
                re[i + k + half] = u_re - t_re;
                im[i + k + half] = u_im - t_im;
                let new_wre = wre * w_re_step - wim * w_im_step;
                let new_wim = wre * w_im_step + wim * w_re_step;
                wre = new_wre;
                wim = new_wim;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// True for a *pure* power of four (log2 even): 4, 16, 64, 256, 1024, 4096, …
/// These take the radix-4 path; other pow-2 sizes (2·4^k) stay on radix-2.
#[inline]
pub(crate) fn is_pow4(n: usize) -> bool {
    n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2)
}

/// In-place radix-4 DIT FFT on split (re, im) f32 arrays for `n = 4^m`.
/// Half the stages of radix-2 (log4 vs log2) → half the array sweeps and
/// twiddle-recurrence iterations, a per-row win that compounds with the
/// rayon batch parallelism. Twiddles run in f64 (as in the radix-2 path).
/// Forward ω = exp(-2πi/n); inverse ω = exp(+2πi/n), no 1/N scale.
pub(crate) fn fft_radix4_inplace_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(is_pow4(n), "fft_radix4_f32: n={n} must be a power of four");
    if n <= 1 {
        return;
    }
    let m = n.trailing_zeros() / 2; // number of base-4 digits

    // Base-4 digit-reversal permutation.
    for i in 0..n {
        let mut x = i;
        let mut r = 0usize;
        for _ in 0..m {
            r = (r << 2) | (x & 3);
            x >>= 2;
        }
        if i < r {
            re.swap(i, r);
            im.swap(i, r);
        }
    }

    // `-j` multiply for the odd radix-4 outputs (sign flips for inverse).
    // forward: (-j)(a+bi) = b - ai ; inverse: (+j)(a+bi) = -b + ai.
    let jsign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let tw_sign = if inverse { 1.0_f64 } else { -1.0_f64 };

    let mut len = 4usize;
    while len <= n {
        let q = len / 4;
        let theta = tw_sign * 2.0 * std::f64::consts::PI / (len as f64);
        let wstep_re = ref_cos(theta);
        let wstep_im = ref_sin(theta);
        let mut base = 0usize;
        while base < n {
            let mut w1_re = 1.0_f64;
            let mut w1_im = 0.0_f64;
            for k in 0..q {
                // w2 = w1², w3 = w1³.
                let w2_re = w1_re * w1_re - w1_im * w1_im;
                let w2_im = 2.0 * w1_re * w1_im;
                let w3_re = w2_re * w1_re - w2_im * w1_im;
                let w3_im = w2_re * w1_im + w2_im * w1_re;

                let (i0, i1, i2, i3) = (base + k, base + k + q, base + k + 2 * q, base + k + 3 * q);
                let a_re = re[i0];
                let a_im = im[i0];
                let (w1r, w1i) = (w1_re as f32, w1_im as f32);
                let (w2r, w2i) = (w2_re as f32, w2_im as f32);
                let (w3r, w3i) = (w3_re as f32, w3_im as f32);
                let b_re = w1r * re[i1] - w1i * im[i1];
                let b_im = w1r * im[i1] + w1i * re[i1];
                let c_re = w2r * re[i2] - w2i * im[i2];
                let c_im = w2r * im[i2] + w2i * re[i2];
                let d_re = w3r * re[i3] - w3i * im[i3];
                let d_im = w3r * im[i3] + w3i * re[i3];

                let t0_re = a_re + c_re;
                let t0_im = a_im + c_im;
                let t1_re = a_re - c_re;
                let t1_im = a_im - c_im;
                let t2_re = b_re + d_re;
                let t2_im = b_im + d_im;
                let t3_re = b_re - d_re;
                let t3_im = b_im - d_im;
                // Forward: X[i1] = t1 + (-j·t3), X[i3] = t1 - (-j·t3), where
                // (-j·t3) = (t3_im, -t3_re). jsign=-1 forward / +1 inverse.
                let jt3_re = -jsign * t3_im;
                let jt3_im = jsign * t3_re;

                re[i0] = t0_re + t2_re;
                im[i0] = t0_im + t2_im;
                re[i2] = t0_re - t2_re;
                im[i2] = t0_im - t2_im;
                re[i1] = t1_re + jt3_re;
                im[i1] = t1_im + jt3_im;
                re[i3] = t1_re - jt3_re;
                im[i3] = t1_im - jt3_im;

                let nw_re = w1_re * wstep_re - w1_im * wstep_im;
                let nw_im = w1_re * wstep_im + w1_im * wstep_re;
                w1_re = nw_re;
                w1_im = nw_im;
            }
            base += len;
        }
        len <<= 2;
    }
}

/// In-place radix-2 DIT Cooley-Tukey FFT on split (real, imag) f64
/// arrays. `n = re.len() = im.len()` must be a power of two. Forward
/// uses ω = exp(-2πi/n); inverse uses ω = exp(+2πi/n) (no 1/N scale).
pub(crate) fn fft_radix2_inplace_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert!(
        n.is_power_of_two(),
        "fft_radix2: n={n} must be a power of two"
    );
    if n <= 1 {
        return;
    }

    // Bit-reverse permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Cooley-Tukey butterflies: ω_len = exp(±2πi/len).
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let theta = sign * 2.0 * std::f64::consts::PI / (len as f64);
        let w_re_step = ref_cos(theta);
        let w_im_step = ref_sin(theta);
        let mut i = 0usize;
        while i < n {
            // Twiddle starts at 1+0i for each segment.
            let mut wre = 1.0_f64;
            let mut wim = 0.0_f64;
            for k in 0..half {
                let t_re = wre * re[i + k + half] - wim * im[i + k + half];
                let t_im = wre * im[i + k + half] + wim * re[i + k + half];
                let u_re = re[i + k];
                let u_im = im[i + k];
                re[i + k] = u_re + t_re;
                im[i + k] = u_im + t_im;
                re[i + k + half] = u_re - t_re;
                im[i + k + half] = u_im - t_im;
                let new_wre = wre * w_re_step - wim * w_im_step;
                let new_wim = wre * w_im_step + wim * w_re_step;
                wre = new_wre;
                wim = new_wim;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Pre-computed chirp + filter-spectrum for one (N, direction) pair.
/// Built once per call to `execute_fft1d_f64` and reused across rows
/// when `outer > 1` — the chirp and FFT(b) don't depend on the input.
#[derive(Clone)]
pub(crate) struct BluesteinScratchF64 {
    /// Power-of-two convolution length, ≥ 2N - 1.
    m: usize,
    /// `w[k] = exp(sign · iπ · k² / N)` for k=0..N, where sign matches
    /// the requested direction. Forward chirp on the way in, output
    /// chirp on the way out.
    w_re: Vec<f64>,
    w_im: Vec<f64>,
    /// FFT of the embedded filter `b[k] = conj(w[|k|])` in length-M.
    /// Doesn't depend on the input — precomputed once.
    bf_re: Vec<f64>,
    bf_im: Vec<f64>,
    /// Workspace reused per row (avoids per-row allocation).
    ar: Vec<f64>,
    ai: Vec<f64>,
}

impl BluesteinScratchF64 {
    fn empty() -> Self {
        Self {
            m: 0,
            w_re: Vec::new(),
            w_im: Vec::new(),
            bf_re: Vec::new(),
            bf_im: Vec::new(),
            ar: Vec::new(),
            ai: Vec::new(),
        }
    }

    fn build(n: usize, inverse: bool) -> Self {
        // M = next power of two ≥ 2N - 1 keeps the inner FFT on the
        // fast radix-2 path. For N=1 fall back to M=1 (no-op convolution).
        let m = if n <= 1 {
            1
        } else {
            (2 * n - 1).next_power_of_two()
        };

        // Chirp arg reduced via k² mod 2N — without this, large N
        // bleeds precision into the trig call (n² grows quadratically).
        let mod_2n = (2 * n) as u64;
        let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
        let mut w_re = vec![0.0_f64; n];
        let mut w_im = vec![0.0_f64; n];
        for k in 0..n {
            let k2 = (k as u64).wrapping_mul(k as u64) % mod_2n;
            let theta = sign * std::f64::consts::PI * (k2 as f64) / (n as f64);
            w_re[k] = ref_cos(theta);
            w_im[k] = ref_sin(theta);
        }

        // Embed b[k] = conj(w[|k|]) into length M with the negative
        // indices wrapping to the tail: b[-j] → B[M-j] for j=1..N-1.
        let mut bf_re = vec![0.0_f64; m];
        let mut bf_im = vec![0.0_f64; m];
        if n > 0 {
            bf_re[0] = w_re[0];
            bf_im[0] = -w_im[0];
            for k in 1..n {
                bf_re[k] = w_re[k];
                bf_im[k] = -w_im[k];
                bf_re[m - k] = w_re[k];
                bf_im[m - k] = -w_im[k];
            }
        }
        if m > 1 {
            fft_radix2_inplace_f64(&mut bf_re, &mut bf_im, false);
        }

        Self {
            m,
            w_re,
            w_im,
            bf_re,
            bf_im,
            ar: vec![0.0_f64; m],
            ai: vec![0.0_f64; m],
        }
    }
}

/// Direct O(N²) DFT for small non-pow2 N (faster than Bluestein setup).
pub(crate) fn fft_naive_inplace_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut out_re = vec![0.0_f64; n];
    let mut out_im = vec![0.0_f64; n];
    for k in 0..n {
        for nn in 0..n {
            let theta = sign * 2.0 * std::f64::consts::PI * (nn as f64) * (k as f64) / (n as f64);
            let c = ref_cos(theta);
            let s = ref_sin(theta);
            out_re[k] += re[nn] * c - im[nn] * s;
            out_im[k] += re[nn] * s + im[nn] * c;
        }
    }
    re.copy_from_slice(&out_re);
    im.copy_from_slice(&out_im);
}

pub(crate) fn fft_naive_inplace_f32(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut out_re = vec![0.0_f32; n];
    let mut out_im = vec![0.0_f32; n];
    for k in 0..n {
        for nn in 0..n {
            let theta = sign * 2.0 * std::f32::consts::PI * (nn as f32) * (k as f32) / (n as f32);
            let (s, c) = ref_sincosf(theta);
            out_re[k] += re[nn] * c - im[nn] * s;
            out_im[k] += re[nn] * s + im[nn] * c;
        }
    }
    re.copy_from_slice(&out_re);
    im.copy_from_slice(&out_im);
}

/// Bluestein (chirp-z) FFT for arbitrary N. Identity used:
///   `n·k = (n² + k² - (k-n)²) / 2`
/// which lets the DFT be written as a linear convolution sandwiched
/// between two chirp multiplies:
///   `X[k] = w[k] · ((x·w) ⊛ conj(w))[k]`   where `w[n] = exp(±iπ·n²/N)`.
/// The convolution is computed via a length-M radix-2 FFT (M ≥ 2N-1).
/// Both directions stay unnormalized to match the radix-2 path, so the
/// chain rule keeps working without scaling.
pub(crate) fn fft_bluestein_inplace_f64(
    re: &mut [f64],
    im: &mut [f64],
    _inverse: bool,
    s: &mut BluesteinScratchF64,
) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert_eq!(s.w_re.len(), n);
    if n <= 1 {
        return;
    }
    let m = s.m;

    // Pre-chirp: a[k] = x[k] · w[k], zero-padded to M.
    for k in 0..m {
        s.ar[k] = 0.0;
        s.ai[k] = 0.0;
    }
    for k in 0..n {
        s.ar[k] = re[k] * s.w_re[k] - im[k] * s.w_im[k];
        s.ai[k] = re[k] * s.w_im[k] + im[k] * s.w_re[k];
    }

    // Length-M forward FFT of the padded chirped input.
    fft_radix2_inplace_f64(&mut s.ar, &mut s.ai, false);

    // Pointwise product with FFT(b). Stored back into (ar, ai).
    for k in 0..m {
        let ar = s.ar[k];
        let ai = s.ai[k];
        let br = s.bf_re[k];
        let bi = s.bf_im[k];
        s.ar[k] = ar * br - ai * bi;
        s.ai[k] = ar * bi + ai * br;
    }

    // Inverse FFT — radix-2 here is the unnormalized inverse, so we
    // divide by M to recover the true circular convolution.
    fft_radix2_inplace_f64(&mut s.ar, &mut s.ai, true);
    let inv_m = 1.0 / (m as f64);

    // Post-chirp: X[k] = w[k] · Y[k] / M for k = 0..N.
    for k in 0..n {
        let yr = s.ar[k] * inv_m;
        let yi = s.ai[k] * inv_m;
        re[k] = yr * s.w_re[k] - yi * s.w_im[k];
        im[k] = yr * s.w_im[k] + yi * s.w_re[k];
    }
}

/// f32 mirror of `BluesteinScratchF64`. Chirp is computed in f64 for
/// precision (same justification as the radix-2 f32 path: twiddles in
/// f64, butterflies in f32). The actual conv buffers are f32.
///
/// `Clone` lets each rayon worker own a copy (read-only `w`/`bf` tables plus
/// its own `ar`/`ai` convolution workspace) when the batch loop is parallel.
#[derive(Clone)]
pub(crate) struct BluesteinScratchF32 {
    m: usize,
    w_re: Vec<f32>,
    w_im: Vec<f32>,
    bf_re: Vec<f32>,
    bf_im: Vec<f32>,
    ar: Vec<f32>,
    ai: Vec<f32>,
}

impl BluesteinScratchF32 {
    fn empty() -> Self {
        Self {
            m: 0,
            w_re: Vec::new(),
            w_im: Vec::new(),
            bf_re: Vec::new(),
            bf_im: Vec::new(),
            ar: Vec::new(),
            ai: Vec::new(),
        }
    }

    fn build(n: usize, inverse: bool) -> Self {
        let m = if n <= 1 {
            1
        } else {
            (2 * n - 1).next_power_of_two()
        };

        let mod_2n = (2 * n) as u64;
        let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
        let mut w_re = vec![0.0_f32; n];
        let mut w_im = vec![0.0_f32; n];
        for k in 0..n {
            let k2 = (k as u64).wrapping_mul(k as u64) % mod_2n;
            let theta = sign * std::f64::consts::PI * (k2 as f64) / (n as f64);
            w_re[k] = ref_cos(theta) as f32;
            w_im[k] = ref_sin(theta) as f32;
        }

        let mut bf_re = vec![0.0_f32; m];
        let mut bf_im = vec![0.0_f32; m];
        if n > 0 {
            bf_re[0] = w_re[0];
            bf_im[0] = -w_im[0];
            for k in 1..n {
                bf_re[k] = w_re[k];
                bf_im[k] = -w_im[k];
                bf_re[m - k] = w_re[k];
                bf_im[m - k] = -w_im[k];
            }
        }
        if m > 1 {
            fft_radix2_inplace_f32(&mut bf_re, &mut bf_im, false);
        }

        Self {
            m,
            w_re,
            w_im,
            bf_re,
            bf_im,
            ar: vec![0.0_f32; m],
            ai: vec![0.0_f32; m],
        }
    }
}

pub(crate) fn fft_bluestein_inplace_f32(
    re: &mut [f32],
    im: &mut [f32],
    _inverse: bool,
    s: &mut BluesteinScratchF32,
) {
    let n = re.len();
    debug_assert_eq!(im.len(), n);
    debug_assert_eq!(s.w_re.len(), n);
    if n <= 1 {
        return;
    }
    let m = s.m;

    for k in 0..m {
        s.ar[k] = 0.0;
        s.ai[k] = 0.0;
    }
    for k in 0..n {
        s.ar[k] = re[k] * s.w_re[k] - im[k] * s.w_im[k];
        s.ai[k] = re[k] * s.w_im[k] + im[k] * s.w_re[k];
    }

    fft_radix2_inplace_f32(&mut s.ar, &mut s.ai, false);

    for k in 0..m {
        let ar = s.ar[k];
        let ai = s.ai[k];
        let br = s.bf_re[k];
        let bi = s.bf_im[k];
        s.ar[k] = ar * br - ai * bi;
        s.ai[k] = ar * bi + ai * br;
    }

    fft_radix2_inplace_f32(&mut s.ar, &mut s.ai, true);
    let inv_m = 1.0_f32 / (m as f32);

    for k in 0..n {
        let yr = s.ar[k] * inv_m;
        let yi = s.ai[k] * inv_m;
        re[k] = yr * s.w_re[k] - yi * s.w_im[k];
        im[k] = yr * s.w_im[k] + yi * s.w_re[k];
    }
}

/// `Op::Fft` with [`rlx_ir::FftAlgo::PocketFft`]: each row through
/// `rlx_pocketfft::engine` (pocketfft's passes, the requested contraction and
/// twiddles), one plan shared by every row. The normalization is pocketfft's `fct`
/// (the [`rlx_ir::FftNorm`] scale rounded to the element type), applied inside the
/// transform as `scipy.fft` does. Layouts as the native kernels: F32/F64 the 2N
/// real block, C64 interleaved f32 pairs.
///
/// # Safety
/// As [`execute_fft1d_f64`]: `base + src` / `base + dst` valid for `outer` rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn execute_fft1d_pocketfft(
    src: usize,
    dst: usize,
    outer: usize,
    n_complex: usize,
    inverse: bool,
    norm_tag: u32,
    dtype: rlx_ir::DType,
    algo: rlx_ir::FftAlgo,
    base: *mut u8,
) {
    use rlx_pocketfft::engine::{C2cPlan, Contraction, Cx, Options, Real, Twiddles};
    let rlx_ir::FftAlgo::PocketFft {
        contraction,
        twiddles,
    } = algo
    else {
        unreachable!("execute_fft1d_pocketfft needs FftAlgo::PocketFft")
    };
    let opt = Options {
        contraction: match contraction {
            rlx_ir::FftContraction::Platform => Contraction::Platform,
            rlx_ir::FftContraction::Clang => Contraction::Clang,
            rlx_ir::FftContraction::None => Contraction::None,
        },
        twiddles: match twiddles {
            rlx_ir::FftTwiddles::Platform => Twiddles::Platform,
            rlx_ir::FftTwiddles::AppleSinCos => Twiddles::AppleSinCos,
            rlx_ir::FftTwiddles::Separate => Twiddles::Separate,
            rlx_ir::FftTwiddles::Linux => Twiddles::Linux,
        },
    };
    // `FftNorm::output_scale`, spelled as pocketfft's `norm_fct` (`ldbl_t`)
    // `Linux` twiddles pair with the x87 `long double` on every host
    let x87 = if opt.twiddles == Twiddles::Linux {
        Some(true)
    } else {
        None
    };
    let fct = |i: u8, n: usize| match x87 {
        Some(x) => rlx_pocketfft::norm_fct_as(i, n, x),
        None => rlx_pocketfft::norm_fct(i, n),
    };
    let scale = match (rlx_ir::fft::FftNorm::from_tag(norm_tag), inverse) {
        (rlx_ir::fft::FftNorm::Ortho, _) => fct(1, n_complex),
        (rlx_ir::fft::FftNorm::Forward, true) => fct(2, n_complex),
        _ => 1.0,
    };
    let n = n_complex;
    /// One row: read `n` complex values, transform, write them back.
    /// Plans are pure functions of `(T, n, opt)`: built once per process (a few
    /// dozen live at most; the cache resets past 64 entries).
    fn plan<T: Real + Send + Sync + 'static>(n: usize, opt: Options) -> std::sync::Arc<C2cPlan<T>> {
        use std::any::{Any, TypeId};
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex, OnceLock};
        type Cache = HashMap<(TypeId, usize, Options), Arc<dyn Any + Send + Sync>>;
        static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
        let key = (TypeId::of::<T>(), n, opt);
        let cache = CACHE.get_or_init(Default::default);
        if let Some(p) = cache.lock().unwrap().get(&key) {
            return p.clone().downcast::<C2cPlan<T>>().expect("plan cache type");
        }
        let p = Arc::new(C2cPlan::<T>::new(n, opt));
        let mut c = cache.lock().unwrap();
        if c.len() >= 64 {
            c.clear();
        }
        c.insert(key, p.clone());
        p
    }
    unsafe fn rows<T: Real + Send + Sync + 'static>(
        src: usize,
        dst: usize,
        outer: usize,
        n: usize,
        interleaved: bool,
        forward: bool,
        fct: T,
        opt: Options,
        base: *mut u8,
    ) {
        let plan = plan::<T>(n, opt);
        let sz = std::mem::size_of::<T>();
        let run = |bp: *mut u8, row: &mut Vec<Cx<T>>, o: usize| {
            let s = unsafe {
                std::slice::from_raw_parts(bp.add(src + o * 2 * n * sz) as *const T, 2 * n)
            };
            row.clear();
            if interleaved {
                row.extend((0..n).map(|k| Cx::new(s[2 * k], s[2 * k + 1])));
            } else {
                row.extend((0..n).map(|k| Cx::new(s[k], s[n + k])));
            }
            plan.exec(row, forward, fct);
            let d = unsafe {
                std::slice::from_raw_parts_mut(bp.add(dst + o * 2 * n * sz) as *mut T, 2 * n)
            };
            for (k, c) in row.iter().enumerate() {
                if interleaved {
                    d[2 * k] = c.r;
                    d[2 * k + 1] = c.i;
                } else {
                    d[k] = c.r;
                    d[n + k] = c.i;
                }
            }
        };
        if outer >= 8 && (outer as u64) * (n as u64) >= (1 << 15) && cpu_fft_parallel_enabled() {
            use rayon::prelude::*;
            let p = FftArenaPtr(base);
            (0..outer)
                .into_par_iter()
                .for_each_init(|| Vec::with_capacity(n), move |row, o| run(p.ptr(), row, o));
        } else {
            let mut row = Vec::with_capacity(n);
            for o in 0..outer {
                run(base, &mut row, o);
            }
        }
    }
    unsafe {
        match dtype {
            rlx_ir::DType::F64 => {
                rows::<f64>(src, dst, outer, n, false, !inverse, scale, opt, base)
            }
            rlx_ir::DType::F32 => {
                rows::<f32>(src, dst, outer, n, false, !inverse, scale as f32, opt, base)
            }
            rlx_ir::DType::C64 => {
                rows::<f32>(src, dst, outer, n, true, !inverse, scale as f32, opt, base)
            }
            other => panic!("Op::Fft on CPU requires F32/F64/C64, got {other:?}"),
        }
    }
}

// FFT twiddles: rlx-libm's reference ports for parity (feature `parity`),
// its pure-Rust glibc ports otherwise. Setup cost only.
#[inline(always)]
fn ref_cos(x: f64) -> f64 {
    #[cfg(feature = "parity")]
    return rlx_libm::reference::cos(x);
    #[cfg(not(feature = "parity"))]
    rlx_libm::cos(x)
}
#[inline(always)]
fn ref_sin(x: f64) -> f64 {
    #[cfg(feature = "parity")]
    return rlx_libm::reference::sin(x);
    #[cfg(not(feature = "parity"))]
    rlx_libm::sin(x)
}
#[inline(always)]
fn ref_sincosf(x: f32) -> (f32, f32) {
    #[cfg(feature = "parity")]
    return rlx_libm::reference::sincosf(x);
    #[cfg(not(feature = "parity"))]
    rlx_libm::sincosf(x)
}

#[cfg(test)]
mod batched_fft_tests {
    use super::*;
    use rlx_ir::fft::FftNorm;

    /// Reference DFT of one complex row in f64.
    fn dft(re: &[f64], im: &[f64], inverse: bool) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        (0..n)
            .map(|k| {
                (0..n).fold((0.0, 0.0), |(ar, ai), t| {
                    let th = sign * std::f64::consts::TAU * ((k * t) % n) as f64 / n as f64;
                    let (c, s) = (th.cos(), th.sin());
                    (ar + re[t] * c - im[t] * s, ai + re[t] * s + im[t] * c)
                })
            })
            .unzip()
    }

    #[test]
    fn batched_pow2_rows_match_reference_dft() {
        for n in [2usize, 4, 8, 32, 64, 1024] {
            for outer in [2usize, 7, 8, 9, 33] {
                for (inverse, norm) in [
                    (false, FftNorm::Backward),
                    (true, FftNorm::Backward),
                    (true, FftNorm::Forward),
                    (false, FftNorm::Ortho),
                ] {
                    let len = outer * 2 * n;
                    let data: Vec<f32> = (0..len)
                        .map(|i| (((i * 7919) % 211) as f32 - 105.0) / 50.0)
                        .collect();
                    // In place (src == dst) and out of place.
                    for in_place in [true, false] {
                        let mut buf = vec![0f32; 2 * len];
                        buf[..len].copy_from_slice(&data);
                        let dst = if in_place { 0 } else { len * 4 };
                        let base = buf.as_mut_ptr() as *mut u8;
                        unsafe {
                            execute_fft1d_f32(0, dst, outer, n, inverse, norm.tag(), base);
                        }
                        let out = &buf[dst / 4..dst / 4 + len];
                        let scale = norm.output_scale(n, inverse);
                        let mut worst = 0f64;
                        let mut mag = 1f64;
                        for r in 0..outer {
                            let row = &data[r * 2 * n..(r + 1) * 2 * n];
                            let re: Vec<f64> = row[..n].iter().map(|&v| v as f64).collect();
                            let im: Vec<f64> = row[n..].iter().map(|&v| v as f64).collect();
                            let (wr, wi) = dft(&re, &im, inverse);
                            for k in 0..n {
                                let (gr, gi) =
                                    (out[r * 2 * n + k] as f64, out[r * 2 * n + n + k] as f64);
                                worst = worst
                                    .max((gr - wr[k] * scale).abs())
                                    .max((gi - wi[k] * scale).abs());
                                mag = mag.max((wr[k] * scale).abs()).max((wi[k] * scale).abs());
                            }
                        }
                        assert!(
                            worst <= 2e-6 * mag * (n as f64).log2().max(1.0),
                            "n={n} outer={outer} inverse={inverse} {norm:?} in_place={in_place}: \
                             max err {worst:.3e} (scale {mag:.3e})"
                        );
                    }
                }
            }
        }
    }
}
