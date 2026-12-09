// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `generators` — extracted from the `ops` module for navigability (see `mod.rs`).

#![allow(unused_imports)]

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, anyhow, bail};
use rlx_ir::dynamic::sym;
use rlx_ir::hir::{HirMut, HirNodeId, HirOp};
use rlx_ir::op::{Activation, BinaryOp, CmpOp, ReduceOp};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Dim, HirGraphExt, HirModule, Op, Shape};

use crate::bundle::RlxBundle;
use crate::bundle::{BundleManifest, BundleNode, topo_sort_nodes};
use crate::control_flow::{self, DURATION_CARRY};
use crate::rewrite::rewrite_graph;
use crate::tensor_data::i64_tensor;
use crate::tensor_data::{TypedParams, quant_matmul_weight_key};

use crate::lower::options::{ImportOptions, ImportReport};

use super::*;

pub(super) fn lower_constant_of_shape(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let shape_in = ctx.tensor(&node.inputs[0])?;
    // ONNX `ConstantOfShape` output SHAPE = the *values* of its shape input and
    // its DTYPE = the `value` attribute tensor's dtype (default float32). Derive
    // BOTH from those authoritative sources rather than the ONNX-declared
    // `output_meta`, which for a dynamic-sequence export is symbolic and
    // mis-resolves — the same stale-meta class as the gather / elementwise fixes.
    // Kokoro's ALBERT attention mask builds `ConstantOfShape(value=1.0f,
    // Concat([1, seq]))`: `output_meta` is symbolic `[unk, unk]` AND typed i64
    // (it feeds a Cast), so trusting meta gave a wrong-shape i64 all-ones tensor
    // that downstream ops read as f32 denormals → the whole attention mask
    // (`(1-mask)*finfo.min`) inverted → garbage attention. The shape-input values
    // `[1, 15]` and the float `value` are authoritative.
    let meta_s = output_shape(ctx, node, m, shape_in);
    let value_dtype = node
        .attrs
        .get("value")
        .and_then(|v| v.get("tensor"))
        .and_then(|t| t.get("dtype"))
        .and_then(|d| d.as_str())
        .map(|s| match s {
            "i64" => DType::I64,
            "i32" => DType::I32,
            "bool" => DType::Bool,
            "u8" | "uint8" => DType::U8,
            "i8" | "int8" => DType::I8,
            _ => DType::F32,
        })
        .unwrap_or_else(|| meta_s.dtype());
    let out_s = match eval_static_shape_vector(ctx, m, &node.inputs[0], 0) {
        // Non-empty shape vector → tensor with those dims filled by `value`.
        Some(dims) if !dims.is_empty() => {
            let d: Vec<usize> = dims.iter().map(|&x| x.max(0) as usize).collect();
            Shape::new(&d, value_dtype)
        }
        // Empty 1-D shape tensor (`dims=[]` / length-0) → ONNX scalar fill.
        // Soprano's causal-mask graph uses `ConstantOfShape(Constant([]))` as a
        // scalar bool; falling through to stale `output_meta` ([head_dim]=128)
        // inflated the ones mask and poisoned every attention layer.
        // RLX represents scalars as `[1]` (see `resolve_shape` for empty meta).
        Some(dims) if dims.is_empty() => Shape::new(&[1], value_dtype),
        _ => Shape::from_dims(meta_s.dims(), value_dtype),
    };
    // `num_elements()==0` means a Static(0) dim (not an empty rank-0 shape —
    // those become `[1]` above), e.g. an empty KV cache `[1,0,12,64]`. This MUST
    // stay a genuine 0-element tensor: promoting it to a filled `[1]` scalar adds
    // a phantom element that a downstream `Concat` then treats as a real sequence
    // position — MOSS's local-decoder attention attended a spurious all-zero key
    // (shifting the real key under the causal mask) → zero attention output →
    // wrong logits → garbage codes on every backend. Emit a true empty `Constant`
    // (0 bytes, rank preserved) so `Concat` drops it. Using `Op::Constant` here
    // (not a `param`) sidesteps `specialize_params`, whose `binding len == shape
    // elems` assertion on a 0-length binding was the original reason for the
    // force-promotion (MOSS prefill on CUDA) — a Constant carries its own bytes.
    if out_s.num_elements() == Some(0) {
        let id = m.add_node(Op::Constant { data: Vec::new() }, vec![], out_s);
        ctx.env.insert(node.outputs[0].clone(), id);
        return Ok(true);
    }
    let n = match out_s.num_elements() {
        Some(n) => n.clamp(1, MAX_STUB_ELEMENTS),
        None => 1,
    };
    // ONNX `ConstantOfShape` fills the output with the scalar in its `value`
    // attribute (default 0). It is NOT always zero — e.g. supertonic's duration
    // predictor / vector_estimator build an all-ones mask by prepending a
    // `ConstantOfShape(value=1)` before the real mask; defaulting to 0 zeroed the
    // first mask position and corrupted the whole downstream product.
    // ONNX `value` attribute is a scalar tensor; the parser records its value at
    // `value.tensor.scalar` (see `onnx_file`). Fall back to a bare number / array
    // form and finally 0 (the ONNX default).
    let val: f64 = node
        .attrs
        .get("value")
        .and_then(|v| {
            v.get("tensor")
                .and_then(|t| t.get("scalar"))
                .and_then(|s| s.as_f64())
                .or_else(|| {
                    v.as_array()
                        .and_then(|a| a.first())
                        .and_then(|x| x.as_f64())
                })
                .or_else(|| v.as_f64())
        })
        .unwrap_or(0.0);
    // Non-f32 fills must be written at their NATIVE width. The f32 param path below
    // stores `val as f32` bytes regardless of dtype; a Bool `ConstantOfShape(value=1)`
    // then read its 1-byte elements out of the 4-byte `1.0f32` pattern `[00,00,80,3F]`
    // → `[0,0,1,1]` repeating (MOSS codec's all-ones attention pre-mask → wrong mask
    // → softmax(all -inf) NaN). Emit an exact-width Constant for integer/bool dtypes.
    match out_s.dtype() {
        DType::I64 => {
            let bytes: Vec<u8> = std::iter::repeat_n(val as i64, n)
                .flat_map(i64::to_le_bytes)
                .collect();
            let id = m.add_node(Op::Constant { data: bytes }, vec![], out_s);
            ctx.env.insert(node.outputs[0].clone(), id);
            return Ok(true);
        }
        DType::I32 => {
            let bytes: Vec<u8> = std::iter::repeat_n(val as i32, n)
                .flat_map(i32::to_le_bytes)
                .collect();
            let id = m.add_node(Op::Constant { data: bytes }, vec![], out_s);
            ctx.env.insert(node.outputs[0].clone(), id);
            return Ok(true);
        }
        DType::Bool | DType::U8 | DType::I8 => {
            let bv: u8 = if val != 0.0 { 1 } else { 0 };
            let bytes = vec![bv; n];
            let id = m.add_node(Op::Constant { data: bytes }, vec![], out_s);
            ctx.env.insert(node.outputs[0].clone(), id);
            return Ok(true);
        }
        _ => {}
    }
    let key = format!("__const_of_shape__/{}", node.outputs[0]);
    let id = m.param(&key, out_s);
    ctx.params.insert(key, vec![val as f32; n]);
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

pub(super) fn lower_range(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    if node.inputs.len() < 3 {
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    // Resolve start/limit/delta from initializers, else fold the (possibly
    // dynamic) shape expression — e.g. the sequence mask's `arange(x.size(2))`
    // where the limit is `Gather(Shape(x), 2)`. Without this the limit defaults
    // to 0 and `arange` collapses to length 1, producing a degenerate `[1,1,1]`
    // mask that broadcasts on CPU/Metal but reshape-fails on MLX.
    let scalar = |ctx: &LowerCtx<'_>, m: &HirMut<'_>, n: &str| -> Option<i64> {
        i64_tensor(&ctx.i64_params, &ctx.params, n)
            .and_then(|v| v.first().copied())
            .or_else(|| eval_static_shape_vector(ctx, m, n, 0).and_then(|v| v.first().copied()))
    };
    let start = scalar(ctx, m, &node.inputs[0]).unwrap_or(0);
    let limit = scalar(ctx, m, &node.inputs[1])
        .or_else(|| {
            if !ctx.opts.dynamic_sequence
                && node
                    .inputs
                    .get(1)
                    .is_some_and(|s| s.ends_with("ReduceMax_output_0"))
            {
                Some(ctx.opts.sequence_length as i64)
            } else {
                None
            }
        })
        .unwrap_or(0);
    // Keep the sign of `delta`: a DESCENDING range (`arange(T-1, -1, -1)`, used by
    // the Zipformer relative-position rel-shift) has `delta < 0`. Clamping it to
    // `max(1)` silently reversed the step and — with the ascending-only length
    // formula below — collapsed the range to length 1, poisoning the rel-shift
    // indices. `delta == 0` is invalid per ONNX; treat as 1 to avoid div-by-zero.
    let delta = scalar(ctx, m, &node.inputs[2]).unwrap_or(1);
    let delta = if delta == 0 { 1 } else { delta };
    let mut len = if delta > 0 {
        if limit > start {
            ((limit - start) as usize).div_ceil(delta as usize)
        } else {
            0
        }
    } else if start > limit {
        ((start - limit) as usize).div_ceil((-delta) as usize)
    } else {
        0
    };
    // Vocos / Soprano decoder: `arange` limit is `4*(s53-1)+1` from Shape math that
    // often fails to fold at import; shape_propagate may also scribble the value_info
    // as head_dim (128). Prefer an explicit `named_lengths` pin, then meta if sane.
    if let Some(&pinned) = ctx
        .opts
        .named_lengths
        .get("4*s53 - 3")
        .or_else(|| ctx.opts.named_lengths.get("4*s53-3"))
    {
        if pinned > 1
            && (node.name.contains("arange")
                || node
                    .outputs
                    .iter()
                    .any(|o| o == "arange" || o.ends_with("/arange")))
        {
            len = pinned;
        }
    }
    if len <= 1 {
        if let Some(meta) = node.output_meta.first() {
            if let Ok(sh) = resolve_shape(meta, ctx.opts) {
                if sh.rank() == 1 {
                    let meta_len = dim_usize(sh.dim(0), ctx.opts);
                    // Reject head_dim-sized stale meta when a Vocos pin exists.
                    let looks_like_headdim = meta_len == 128 || meta_len == 64;
                    if meta_len > 1 && !looks_like_headdim {
                        len = meta_len;
                    }
                }
            }
        }
    }
    // `Range`'s output dtype follows its operands (ONNX). A FLOAT range must stay
    // f32: RoPE builds `inv_freq = exp(arange(0,dim,2).float() · -log(base)/dim)`,
    // and emitting the arange as i64 makes the downstream `Range·factor` a mixed
    // i64×f32 binary (read as garbage) → `Exp` overflows to +inf → `Cos`/`Sin` NaN →
    // the whole attention NaNs (MOSS codec decoder). Decide from the operands' HIR
    // dtype (authoritative); fall back to i64 for integer ranges (indices / masks).
    let operand_is_float = |inp: &str| -> bool {
        if let Some(&id) = ctx.env.get(inp) {
            matches!(m.shape(id).dtype(), DType::F32 | DType::F16 | DType::F64)
        } else {
            ctx.params.contains_key(inp) && !ctx.i64_params.contains_key(inp)
        }
    };
    let is_float = node.inputs.iter().take(3).any(|inp| operand_is_float(inp));
    let n = len.max(1);
    let (bytes, dtype): (Vec<u8>, DType) = if is_float {
        (
            (0..n)
                .flat_map(|i| ((start + i as i64 * delta) as f32).to_le_bytes())
                .collect(),
            DType::F32,
        )
    } else {
        (
            (0..n)
                .flat_map(|i| (start + i as i64 * delta).to_le_bytes())
                .collect(),
            DType::I64,
        )
    };
    let id = m.add_node(
        Op::Constant { data: bytes },
        vec![],
        Shape::new(&[n], dtype),
    );
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

/// ONNX `STFT` (opset 17) → a static constant-DFT-matmul subgraph of existing
/// ops (no new backend op; runs on every backend for free). Requires a STATIC
/// signal length (true once a graph-split binds the decoder's frame count).
///
/// `signal [B,L]` (or `[B,L,1]`), `frame_step`, `window [N]`, `frame_length N`,
/// attr `onesided` → `[B, n_frames, n_bins, 2]` (last axis = [real, imag]).
/// Decomposition (verified bit-close vs onnxruntime): frame the signal via a
/// baked sliding-window index `Gather` (`idx[m,n]=m·step+n`), then two matmuls
/// with the window FOLDED into the DFT matrices —
///   `COSw[n,k]=win[n]·cos(2πkn/N)`, `NSINw[n,k]=−win[n]·sin(2πkn/N)` —
/// so `re=frames·COSw`, `im=frames·NSINw`, interleaved on a new last axis.
pub(super) fn lower_stft(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    use std::f64::consts::PI;
    let signal = ctx.tensor(&node.inputs[0])?;
    let mut sig_s = m.shape(signal).clone();
    // Normalize signal to [B, L] (ONNX allows a trailing channel-1 axis).
    let signal = if sig_s.rank() == 3 && sig_s.dim(2).unwrap_static() == 1 {
        let b = sig_s.dim(0).unwrap_static();
        let l = sig_s.dim(1).unwrap_static();
        let r = m.reshape_(signal, vec![b as i64, l as i64]);
        sig_s = m.shape(r).clone();
        r
    } else {
        signal
    };
    if sig_s.rank() != 2 {
        ctx.unsupported("STFT(signal rank != 2)");
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    let scalar = |ctx: &LowerCtx<'_>, m: &HirMut<'_>, n: Option<&String>| -> Option<i64> {
        let n = n.filter(|s| !s.is_empty())?;
        i64_tensor(&ctx.i64_params, &ctx.params, n)
            .and_then(|v| v.first().copied())
            .or_else(|| eval_static_shape_vector(ctx, m, n, 0).and_then(|v| v.first().copied()))
    };
    let batch = sig_s.dim(0).unwrap_static();
    let sig_len = sig_s.dim(1).unwrap_static();
    let frame_step = scalar(ctx, m, node.inputs.get(1)).unwrap_or(0) as usize;
    // window values (f32); default rectangular. `frame_length` defaults to the
    // window length when the (optional) 4th input is absent.
    let window: Option<Vec<f32>> = node
        .inputs
        .get(2)
        .filter(|s| !s.is_empty())
        .and_then(|n| ctx.params.get(n).cloned());
    let frame_length = scalar(ctx, m, node.inputs.get(3))
        .map(|v| v as usize)
        .or_else(|| window.as_ref().map(|w| w.len()))
        .unwrap_or(0);
    if frame_length == 0 || frame_step == 0 || sig_len < frame_length {
        ctx.unsupported("STFT(non-static / degenerate frame params)");
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    let n = frame_length;
    let onesided = node
        .attrs
        .get("onesided")
        .and_then(|v| v.as_i64())
        .unwrap_or(1)
        != 0;
    let n_bins = if onesided { n / 2 + 1 } else { n };
    let n_frames = (sig_len - n) / frame_step + 1;
    let win: Vec<f32> = window.unwrap_or_else(|| vec![1.0; n]);
    if win.len() != n {
        ctx.unsupported("STFT(window length != frame_length)");
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    // Framing gather: idx[m*n + j] = m*frame_step + j  (sliding, hop < N overlaps).
    let idx: Vec<i64> = (0..n_frames)
        .flat_map(|mf| (0..n).map(move |j| (mf * frame_step + j) as i64))
        .collect();
    let idx_bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx_id = m.add_node(
        Op::Constant { data: idx_bytes },
        vec![],
        Shape::new(&[n_frames * n], DType::I64),
    );
    // Gather frames along the per-signal length axis (axis 1) — one framing
    // pattern applied to EVERY batch row, so this handles batch > 1 (the
    // ChatterBox speech_encoder's mel STFT frames `[198, 512]` — 198 pre-framed
    // rows, each a single 512-sample window → `[198, 1, 257, 2]`).
    let gathered = m.add_node(
        Op::Gather { axis: 1 },
        vec![signal, idx_id],
        Shape::new(&[batch, n_frames * n], DType::F32),
    );
    // DFT via a plain 2-D matmul over `[batch·n_frames, n]` (avoids batched-matmul
    // ambiguity); reshaped back to per-batch frames afterwards.
    let bf = batch * n_frames;
    let frames = m.reshape_(gathered, vec![bf as i64, n as i64]);
    // Window-folded DFT matrices, row-major [N, n_bins].
    let mut cos_w = vec![0f32; n * n_bins];
    let mut nsin_w = vec![0f32; n * n_bins];
    for nn in 0..n {
        for k in 0..n_bins {
            let ang = 2.0 * PI * (k as f64) * (nn as f64) / (n as f64);
            cos_w[nn * n_bins + k] = (win[nn] as f64 * ang.cos()) as f32;
            nsin_w[nn * n_bins + k] = (-(win[nn] as f64) * ang.sin()) as f32;
        }
    }
    let f32c = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let cos_id = m.add_node(
        Op::Constant { data: f32c(&cos_w) },
        vec![],
        Shape::new(&[n, n_bins], DType::F32),
    );
    let nsin_id = m.add_node(
        Op::Constant {
            data: f32c(&nsin_w),
        },
        vec![],
        Shape::new(&[n, n_bins], DType::F32),
    );
    let re = m.add_node(
        Op::MatMul,
        vec![frames, cos_id],
        Shape::new(&[bf, n_bins], DType::F32),
    );
    let im = m.add_node(
        Op::MatMul,
        vec![frames, nsin_id],
        Shape::new(&[bf, n_bins], DType::F32),
    );
    // Interleave [re, im] on a new trailing axis → [batch, n_frames, n_bins, 2].
    let re4 = m.reshape_(re, vec![batch as i64, n_frames as i64, n_bins as i64, 1]);
    let im4 = m.reshape_(im, vec![batch as i64, n_frames as i64, n_bins as i64, 1]);
    let out = m.concat_(vec![re4, im4], 3);
    ctx.env.insert(node.outputs[0].clone(), out);
    Ok(true)
}

/// ONNX `DFT` (opset 17/20) — inverse onesided / `irfft` path used by Soprano's
/// vocoder: complex `[…, n_bins=N/2+1, …, 2]` → complex `[…, N, …, 2]` with
/// imag≈0 (downstream Slice/Squeeze takes the real part as `c2r`). Forward DFT
/// and full non-onesided spectra are stubbed.
pub(super) fn lower_dft(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    use std::f64::consts::PI;
    let inverse = node
        .attrs
        .get("inverse")
        .and_then(|v| v.as_i64())
        .unwrap_or(0)
        != 0;
    let onesided_attr = node
        .attrs
        .get("onesided")
        .and_then(|v| v.as_i64())
        .unwrap_or(0)
        != 0;
    let axis_attr = node.attrs.get("axis").and_then(|v| v.as_i64()).unwrap_or(1);
    let x = ctx.tensor(&node.inputs[0])?;
    let x_s = m.shape(x).clone();
    if x_s.rank() < 2 || x_s.dim(x_s.rank() - 1).unwrap_static() != 2 {
        ctx.unsupported("DFT(expected trailing complex axis of size 2)");
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    let rank = x_s.rank();
    let axis = if axis_attr < 0 {
        (rank as i64 - 1 + axis_attr) as usize
    } else {
        axis_attr as usize
    };
    if axis >= rank - 1 {
        ctx.unsupported("DFT(axis on complex dim)");
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    let n_bins = x_s.dim(axis).unwrap_static();
    let dft_length = {
        let scalar = |ctx: &LowerCtx<'_>, m: &HirMut<'_>, n: Option<&String>| -> Option<i64> {
            let n = n.filter(|s| !s.is_empty())?;
            i64_tensor(&ctx.i64_params, &ctx.params, n)
                .and_then(|v| v.first().copied())
                .or_else(|| eval_static_shape_vector(ctx, m, n, 0).and_then(|v| v.first().copied()))
        };
        scalar(ctx, m, node.inputs.get(1))
            .map(|v| v as usize)
            .unwrap_or(n_bins)
    };
    let onesided = onesided_attr || (inverse && n_bins == dft_length / 2 + 1);
    if !(inverse && onesided && n_bins == dft_length / 2 + 1) {
        ctx.unsupported("DFT(only inverse onesided / irfft is lowered)");
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    let n = dft_length;
    let dims: Vec<usize> = (0..rank).map(|i| x_s.dim(i).unwrap_static()).collect();
    // Move DFT axis to rank-2: […, n_bins, 2] for a BF×bins matmul.
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.remove(axis);
    perm.insert(rank - 2, axis);
    let need_transpose = perm.iter().enumerate().any(|(i, &p)| i != p);
    let x_t = if need_transpose {
        m.transpose_(x, perm.clone())
    } else {
        x
    };
    let t_dims: Vec<usize> = {
        let mut out_dims = vec![0usize; rank];
        for (i, &p) in perm.iter().enumerate() {
            out_dims[i] = dims[p];
        }
        out_dims
    };
    let bf: usize = t_dims[..rank - 2].iter().product::<usize>().max(1);
    let flat = m.reshape_(x_t, vec![bf as i64, n_bins as i64, 2]);
    let re_n = m.narrow_(flat, 2, 0, 1);
    let im_n = m.narrow_(flat, 2, 1, 1);
    let re = m.reshape_(re_n, vec![bf as i64, n_bins as i64]);
    let im = m.reshape_(im_n, vec![bf as i64, n_bins as i64]);
    // ONNX inverse DFT (incl. onesided / IRFFT as implemented by ORT): uniform
    // `1/N` over the provided bins — NOT numpy/pytorch `irfft`'s Hermitian
    // convention (`2/N` on interior bins). Using the Hermitian 2× makes Vocos
    // frames ~2× too hot and destroys correlation with ORT reference PCM.
    let mut cos_w = vec![0f32; n_bins * n];
    let mut nsin_w = vec![0f32; n_bins * n];
    let scale = 1.0 / (n as f64);
    for k in 0..n_bins {
        for nn in 0..n {
            let ang = 2.0 * PI * (k as f64) * (nn as f64) / (n as f64);
            cos_w[k * n + nn] = (scale * ang.cos()) as f32;
            nsin_w[k * n + nn] = (-scale * ang.sin()) as f32;
        }
    }
    let f32c = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let cos_id = m.add_node(
        Op::Constant { data: f32c(&cos_w) },
        vec![],
        Shape::new(&[n_bins, n], DType::F32),
    );
    let nsin_id = m.add_node(
        Op::Constant {
            data: f32c(&nsin_w),
        },
        vec![],
        Shape::new(&[n_bins, n], DType::F32),
    );
    let y_re = m.add_node(
        Op::MatMul,
        vec![re, cos_id],
        Shape::new(&[bf, n], DType::F32),
    );
    let y_im = m.add_node(
        Op::MatMul,
        vec![im, nsin_id],
        Shape::new(&[bf, n], DType::F32),
    );
    let y = m.add_node(
        Op::Binary(BinaryOp::Add),
        vec![y_re, y_im],
        Shape::new(&[bf, n], DType::F32),
    );
    // Pack as complex with zero imag (matches ONNX DFT output before c2r Slice).
    let zero_s = m.add_node(
        Op::Constant {
            data: f32c(&[0f32]),
        },
        vec![],
        Shape::new(&[], DType::F32),
    );
    let y_i = m.add_node(
        Op::Binary(BinaryOp::Mul),
        vec![y, zero_s],
        Shape::new(&[bf, n], DType::F32),
    );
    let y_r = m.reshape_(y, vec![bf as i64, n as i64, 1]);
    let y_i = m.reshape_(y_i, vec![bf as i64, n as i64, 1]);
    let y_c = m.concat_(vec![y_r, y_i], 2);
    let mut t_out = t_dims.clone();
    t_out[rank - 2] = n;
    let y_shaped = m.reshape_(y_c, t_out.iter().map(|&d| d as i64).collect::<Vec<_>>());
    let out = if need_transpose {
        let mut inv = vec![0usize; rank];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        m.transpose_(y_shaped, inv)
    } else {
        y_shaped
    };
    ctx.env.insert(node.outputs[0].clone(), out);
    Ok(true)
}

/// ONNX `Einsum` (opset 12+). The `equation` attribute is forwarded verbatim
/// (UTF-8) in the op attrs; the reference kernel parses it at runtime.
pub(super) fn lower_einsum(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let equation = node
        .attrs
        .get("equation")
        .and_then(|v| v.as_str())
        .context("Einsum missing `equation` attribute")?
        .to_string();
    let inputs: Vec<HirNodeId> = node
        .inputs
        .iter()
        .filter(|s| !s.is_empty())
        .map(|n| ctx.tensor(n))
        .collect::<Result<_>>()?;
    let fallback = *inputs.first().context("Einsum needs at least one input")?;
    if let Some(id) = einsum_as_matmul(m, &equation, &inputs) {
        ctx.env.insert(node.outputs[0].clone(), id);
        return Ok(true);
    }
    // Compute the output shape from the equation + the CONCRETE input shapes (all
    // available here in the lowerer). shape_propagate often can't — its `infer_output`
    // bails if an input isn't yet in its env (e.g. MOSS RoPE's `Einsum('bs,d->bsd',
    // positions[1,seq], inv_freq[32])` whose positions come off an unpropagated
    // Slice/Cast chain), leaving the meta empty so the old `output_shape` fallback
    // used input0's shape and dropped the contracted/expanded axes (`[1,seq]` not
    // `[1,seq,32]`), collapsing the rotary embedding.
    let in_dims: Vec<Vec<i64>> = inputs
        .iter()
        .map(|&id| {
            m.shape(id)
                .dims()
                .iter()
                .map(|d| d.unwrap_static() as i64)
                .collect()
        })
        .collect();
    let out_s = einsum_out_shape(&equation, &in_dims, m.shape(fallback).dtype())
        .unwrap_or_else(|| output_shape(ctx, node, m, fallback));
    let id = m.add_node(
        Op::Custom {
            name: "onnx.Einsum".to_string(),
            num_inputs: inputs.len() as u32,
            attrs: equation.into_bytes(),
        },
        inputs,
        out_s,
    );
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

/// A two-operand contraction `A, B -> out` as transpose/reshape + one
/// (batched) matmul + reshape/transpose, so it runs on the matmul kernels
/// instead of the generic host `onnx.Einsum` loop (ALIKED's
/// `kcp,pcd->kd` descriptor aggregation: ~300M MACs, seconds on the loop).
///
/// Labels split into batch (in A, B and out), M (A and out), N (B and out)
/// and K (A and B only). Returns `None` — keeping the generic path — for
/// ellipses, repeated labels within a term, labels summed inside a single
/// operand, non-static shapes, or more than two operands.
fn einsum_as_matmul(m: &mut HirMut<'_>, equation: &str, inputs: &[HirNodeId]) -> Option<HirNodeId> {
    if inputs.len() != 2 {
        return None;
    }
    let eq: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
    if eq.contains("...") {
        return None;
    }
    let (lhs, out) = eq.split_once("->")?;
    let (ta, tb) = lhs.split_once(',')?;
    let (a, b, o): (Vec<char>, Vec<char>, Vec<char>) = (
        ta.chars().collect(),
        tb.chars().collect(),
        out.chars().collect(),
    );
    let unique = |t: &[char]| t.iter().collect::<std::collections::HashSet<_>>().len() == t.len();
    if !unique(&a) || !unique(&b) || !unique(&o) {
        return None;
    }
    let (sa, sb) = (m.shape(inputs[0]).clone(), m.shape(inputs[1]).clone());
    if sa.rank() != a.len() || sb.rank() != b.len() || !sa.is_static() || !sb.is_static() {
        return None;
    }
    let size = |c: char| -> usize {
        if let Some(i) = a.iter().position(|&x| x == c) {
            sa.dim(i).unwrap_static()
        } else {
            sb.dim(b.iter().position(|&x| x == c).unwrap())
                .unwrap_static()
        }
    };
    let (mut batch, mut mm_, mut nn, mut kk) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &c in &a {
        match (b.contains(&c), o.contains(&c)) {
            (true, true) => batch.push(c),
            (false, true) => mm_.push(c),
            (true, false) => kk.push(c),
            (false, false) => return None, // summed within A alone
        }
    }
    for &c in &b {
        match (a.contains(&c), o.contains(&c)) {
            (false, true) => nn.push(c),
            (false, false) => return None, // summed within B alone
            _ => {}
        }
    }
    if o.iter().any(|c| !a.contains(c) && !b.contains(c)) {
        return None;
    }
    // Shared labels must agree in size.
    for &c in batch.iter().chain(&kk) {
        let (ia, ib) = (
            a.iter().position(|&x| x == c)?,
            b.iter().position(|&x| x == c)?,
        );
        if sa.dim(ia).unwrap_static() != sb.dim(ib).unwrap_static() {
            return None;
        }
    }
    let prod = |l: &[char]| l.iter().map(|&c| size(c)).product::<usize>();
    let (bs, ms, ns, ks) = (prod(&batch), prod(&mm_), prod(&nn), prod(&kk));
    let perm_of = |term: &[char], order: &[char]| -> Vec<usize> {
        order
            .iter()
            .map(|c| term.iter().position(|x| x == c).unwrap())
            .collect()
    };
    let identity = |p: &[usize]| p.iter().enumerate().all(|(i, &v)| i == v);
    // A -> [batch, M, K]
    let a_order: Vec<char> = batch.iter().chain(&mm_).chain(&kk).copied().collect();
    let pa = perm_of(&a, &a_order);
    let at = if identity(&pa) {
        inputs[0]
    } else {
        m.transpose_(inputs[0], pa)
    };
    let a3 = m.reshape_(at, vec![bs as i64, ms as i64, ks as i64]);
    // B -> [batch, K, N]
    let b_order: Vec<char> = batch.iter().chain(&kk).chain(&nn).copied().collect();
    let pb = perm_of(&b, &b_order);
    let bt = if identity(&pb) {
        inputs[1]
    } else {
        m.transpose_(inputs[1], pb)
    };
    let b3 = m.reshape_(bt, vec![bs as i64, ks as i64, ns as i64]);
    let prod3 = m.mm(a3, b3); // [batch, M, N]
    // -> [batch dims..., M dims..., N dims...] -> output order.
    let mid: Vec<char> = batch.iter().chain(&mm_).chain(&nn).copied().collect();
    let mid_dims: Vec<i64> = mid.iter().map(|&c| size(c) as i64).collect();
    let expanded = m.reshape_(
        prod3,
        if mid_dims.is_empty() {
            vec![1]
        } else {
            mid_dims
        },
    );
    if mid.is_empty() {
        return Some(expanded);
    }
    let po = perm_of(&mid, &o);
    Some(if identity(&po) {
        expanded
    } else {
        m.transpose_(expanded, po)
    })
}

/// Static Einsum output shape from the equation + concrete input dims. Mirrors the
/// label bookkeeping of shape_propagate's `einsum_output_dims` but on `i64` dims →
/// `Shape`. Returns `None` for ellipsis equations, term/rank mismatches, or an
/// output label absent from the inputs (caller falls back to the meta).
fn einsum_out_shape(equation: &str, in_dims: &[Vec<i64>], dtype: DType) -> Option<Shape> {
    let eq: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
    if eq.contains("...") {
        return None;
    }
    let (lhs, rhs) = match eq.split_once("->") {
        Some((l, r)) => (l.to_string(), Some(r.to_string())),
        None => (eq.clone(), None),
    };
    let terms: Vec<&str> = lhs.split(',').collect();
    if terms.len() != in_dims.len() {
        return None;
    }
    let mut size: HashMap<char, i64> = HashMap::new();
    let mut counts: HashMap<char, usize> = HashMap::new();
    for (term, dims) in terms.iter().zip(in_dims) {
        let chars: Vec<char> = term.chars().collect();
        if chars.len() != dims.len() {
            return None;
        }
        for (c, &d) in chars.iter().zip(dims) {
            size.entry(*c).or_insert(d);
            *counts.entry(*c).or_insert(0) += 1;
        }
    }
    let out_chars: Vec<char> = match rhs {
        Some(r) => r.chars().collect(),
        None => {
            // Implicit output: labels appearing exactly once, in sorted order.
            let mut once: Vec<char> = counts
                .iter()
                .filter(|&(_, &n)| n == 1)
                .map(|(&c, _)| c)
                .collect();
            once.sort_unstable();
            once
        }
    };
    let dims: Option<Vec<usize>> = out_chars
        .iter()
        .map(|c| size.get(c).map(|&d| d.max(0) as usize))
        .collect();
    Some(Shape::new(&dims?, dtype))
}

pub(super) fn lower_resize(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let x0 = ctx.tensor(&node.inputs[0])?;
    // Prefer the SCALES-derived output shape (input × scales) — scales are
    // authoritative for Resize, whereas the declared `output_meta` /
    // propagate_shapes result frequently pins the resize to its INPUT shape
    // (symbolic `num_samples` after a graph-split; a scales-less propagate).
    // `resize_output_shape` now Errs when scales aren't readable, so the
    // `output_meta` fallback still covers sizes-based / dynamic resizes.
    let out_s_final = resize_output_shape(m, ctx, node, x0)
        .or_else(|_| resolve_shape(&node.output_meta[0], ctx.opts))
        .unwrap_or_else(|_| m.shape(x0).clone());
    // A rank-3 Resize is viewed as `[N, C, 1, L]` in its ONNX axis order —
    // never through `ensure_nchw_4d`'s BLC guess. The guess goes by dimension
    // sizes, and Resize does not need one: its scales name the axes. KittenTTS's
    // `/decoder/decode.3/upsample` is `[1, 1090, 512] → [1, 1090, 1024]` (1090
    // channels, time doubled); the guess read it as BLC, transposed it to
    // `[1, 512, 1, 1090]`, and upsampled the wrong axis, while `out_s` below
    // kept ONNX order. Nothing transposes back on the way out, so a guessed
    // transpose could only ever produce a mis-shaped result.
    let x = if m.shape(x0).rank() == 3 {
        let s = m.shape(x0).clone();
        let d = |i: usize| s.dim(i).unwrap_static() as i64;
        m.reshape_(x0, vec![d(0), d(1), 1, d(2)])
    } else {
        ensure_nchw_4d(m, x0)
    };
    let in_s = m.shape(x).clone();
    let out_s = ncl_to_nchw_shape(&out_s_final);
    let mode = node
        .attrs
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("nearest");

    // Nearest at an integer upscale, NCDHW.
    //
    // `ensure_nchw_4d` above is a rank-4 path, so a 3-D resize never reached
    // the `mode == "nearest"` branch below and fell through to the zero-filled
    // stub at the end of this function. SynthStrip has six of them in its
    // decoder: the model imported, ran, reported success, and sat 91% of full
    // scale away from onnxruntime on every backend and every compile level.
    //
    // Splitting each spatial axis into `(len, 1)` and broadcasting the
    // singleton to the scale factor gives `[N,C,D,kd,H,kh,W,kw]`, whose
    // row-major order is exactly that of `[N,C,D*kd,H*kh,W*kw]` — so both
    // reshapes are free and the Expand is the only real work. That is ONNX's
    // `asymmetric` + `floor` rule: for `out = k*in`, `src = floor(dst/k)`.
    {
        let s_in = m.shape(x0).clone();
        if mode == "nearest"
            && s_in.rank() == 5
            && out_s_final.rank() == 5
            && s_in.is_static()
            && out_s_final.is_static()
        {
            let dim = |s: &Shape, i: usize| s.dim(i).unwrap_static();
            let integral = dim(&s_in, 0) == dim(&out_s_final, 0)
                && dim(&s_in, 1) == dim(&out_s_final, 1)
                && (0..3).all(|i| {
                    let (a, b) = (dim(&s_in, 2 + i), dim(&out_s_final, 2 + i));
                    a > 0 && b >= a && b % a == 0
                });
            if integral {
                let l: Vec<usize> = (0..3).map(|i| dim(&s_in, 2 + i)).collect();
                let sc: Vec<usize> = (0..3).map(|i| dim(&out_s_final, 2 + i) / l[i]).collect();
                let (n, c) = (dim(&s_in, 0), dim(&s_in, 1));
                let split = [n, c, l[0], 1, l[1], 1, l[2], 1];
                let target = [n, c, l[0], sc[0], l[1], sc[1], l[2], sc[2]];
                let as_i64 = |v: &[usize]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
                let out_dims: Vec<usize> = (0..5).map(|i| dim(&out_s_final, i)).collect();
                let r = m.reshape_(x0, as_i64(&split));
                let e = m.add_node(
                    Op::Expand {
                        target_shape: as_i64(&target),
                    },
                    vec![r],
                    Shape::new(&target, s_in.dtype()),
                );
                let id = m.reshape_(e, as_i64(&out_dims));
                ctx.env.insert(node.outputs[0].clone(), id);
                return Ok(true);
            }
        }
    }
    // General 1-D LINEAR resize (`[N,C,1,W]→[N,C,1,W']`, e.g. the ISTFTNet NSF
    // m_source `l_sin_gen` phase up/downsample): two baked-index gathers +
    // per-position blend weights. `src=(o+½)·W/W'−½` for half_pixel (else `o·W/W'`),
    // `out[o]=x[lo]·(1−f)+x[hi]·f`. The generic path only emitted a ZERO stub.
    if (mode == "linear" || mode == "bilinear")
        && in_s.rank() == 4
        && out_s.rank() == 4
        && in_s.dim(2).unwrap_static() == 1
        && out_s.dim(2).unwrap_static() == 1
        && in_s.dim(3).unwrap_static() > 1
    {
        let w_in = in_s.dim(3).unwrap_static();
        let w_out = out_s.dim(3).unwrap_static();
        let nc = (in_s.dim(0).unwrap_static() * in_s.dim(1).unwrap_static()) as i64;
        let half = node
            .attrs
            .get("coordinate_transformation_mode")
            .and_then(|v| v.as_str())
            .map(|s| s == "half_pixel")
            .unwrap_or(false);
        let (mut lo, mut hi, mut wlo, mut whi) = (
            Vec::with_capacity(w_out),
            Vec::with_capacity(w_out),
            Vec::with_capacity(w_out),
            Vec::with_capacity(w_out),
        );
        for o in 0..w_out {
            let src = if half {
                (o as f64 + 0.5) * (w_in as f64) / (w_out as f64) - 0.5
            } else {
                o as f64 * (w_in as f64) / (w_out as f64)
            }
            .max(0.0);
            let l = (src.floor() as i64).clamp(0, w_in as i64 - 1);
            let h = (l + 1).clamp(0, w_in as i64 - 1);
            let f = (src - l as f64).clamp(0.0, 1.0) as f32;
            lo.push(l);
            hi.push(h);
            wlo.push(1.0 - f);
            whi.push(f);
        }
        let flat = m.reshape_(x, vec![nc, w_in as i64]);
        let i64c = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f32c = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let out2 = Shape::new(&[nc as usize, w_out], DType::F32);
        let lo_id = m.add_node(
            Op::Constant { data: i64c(&lo) },
            vec![],
            Shape::new(&[w_out], DType::I64),
        );
        let hi_id = m.add_node(
            Op::Constant { data: i64c(&hi) },
            vec![],
            Shape::new(&[w_out], DType::I64),
        );
        let wlo_id = m.add_node(
            Op::Constant { data: f32c(&wlo) },
            vec![],
            Shape::new(&[1, w_out], DType::F32),
        );
        let whi_id = m.add_node(
            Op::Constant { data: f32c(&whi) },
            vec![],
            Shape::new(&[1, w_out], DType::F32),
        );
        let glo = m.add_node(Op::Gather { axis: 1 }, vec![flat, lo_id], out2.clone());
        let ghi = m.add_node(Op::Gather { axis: 1 }, vec![flat, hi_id], out2.clone());
        let plo = m.add_node(Op::Binary(BinaryOp::Mul), vec![glo, wlo_id], out2.clone());
        let phi = m.add_node(Op::Binary(BinaryOp::Mul), vec![ghi, whi_id], out2.clone());
        let sum = m.add_node(Op::Binary(BinaryOp::Add), vec![plo, phi], out2);
        let id = m.reshape_(
            sum,
            vec![
                out_s_final.dim(0).unwrap_static() as i64,
                out_s_final.dim(1).unwrap_static() as i64,
                w_out as i64,
            ],
        );
        ctx.env.insert(node.outputs[0].clone(), id);
        return Ok(true);
    }
    // General static rank-4 (bi)linear / bicubic resize as two separable
    // passes: blend gathered columns along W, then gathered rows along H.
    // Source coordinates follow `coordinate_transformation_mode`
    // (align_corners, half_pixel / pytorch_half_pixel, asymmetric). Cubic uses
    // the ONNX cubic-convolution kernel with `cubic_coeff_a` and edge-clamped
    // taps (`exclude_outside = 0`, no antialias). ALIKED's feature pyramid is
    // `align_corners` bilinear; AnyCalib's DINOv2 position embeddings are
    // `half_pixel` bicubic.
    let cubic = mode == "cubic";
    let antialias = node
        .attrs
        .get("antialias")
        .and_then(|v| v.as_i64())
        .unwrap_or(0)
        != 0;
    let exclude_outside = node
        .attrs
        .get("exclude_outside")
        .and_then(|v| v.as_i64())
        .unwrap_or(0)
        != 0;
    if (mode == "linear" || mode == "bilinear" || (cubic && !exclude_outside))
        && !antialias
        && in_s.rank() == 4
        && out_s.rank() == 4
        && in_s.is_static()
        && out_s.is_static()
    {
        let d = |s: &Shape, i: usize| s.dim(i).unwrap_static();
        let (n, c, h_in, w_in) = (d(&in_s, 0), d(&in_s, 1), d(&in_s, 2), d(&in_s, 3));
        let (h_out, w_out) = (d(&out_s, 2), d(&out_s, 3));
        let ctm = node
            .attrs
            .get("coordinate_transformation_mode")
            .and_then(|v| v.as_str())
            .unwrap_or("half_pixel")
            .to_string();
        let a = node
            .attrs
            .get("cubic_coeff_a")
            .and_then(|v| v.as_f64())
            .unwrap_or(-0.75);
        let kernel = |x: f64| -> f64 {
            let x = x.abs();
            if x <= 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
            } else {
                0.0
            }
        };
        // An explicit `scales` input sets the coordinate mapping (ONNX uses the
        // given scale, not out/in): DINOv2 interpolates its position embeddings
        // with `scale = (23 + 0.1) / 37`, whose inverse differs from 37/23.
        let scales: Option<Vec<f32>> = node
            .inputs
            .get(2)
            .filter(|s| !s.is_empty())
            .and_then(|s| eval_f32_const(ctx, s, 0))
            .filter(|v| v.len() == 4 && v.iter().all(|&x| x > 0.0));
        // Per tap: (source index, weight) for every output index.
        let taps =
            |len_in: usize, len_out: usize, scale: Option<f32>| -> Vec<(Vec<i64>, Vec<f32>)> {
                let n_taps = if cubic { 4 } else { 2 };
                let mut t =
                    vec![(Vec::with_capacity(len_out), Vec::with_capacity(len_out)); n_taps];
                let clampi = |i: i64| i.clamp(0, len_in as i64 - 1);
                // Input pixels per output pixel.
                let ratio = scale
                    .map(|s| 1.0 / s as f64)
                    .unwrap_or(len_in as f64 / len_out as f64);
                for o in 0..len_out {
                    let (fi, fo) = (len_in as f64, len_out as f64);
                    let src = match ctm.as_str() {
                        "align_corners" => {
                            if len_out > 1 {
                                o as f64 * (fi - 1.0) / (fo - 1.0)
                            } else {
                                0.0
                            }
                        }
                        "asymmetric" => o as f64 * ratio,
                        "pytorch_half_pixel" if len_out == 1 => 0.0,
                        _ => (o as f64 + 0.5) * ratio - 0.5,
                    };
                    if cubic {
                        let x0 = src.floor();
                        let f = src - x0;
                        for (k, off) in [-1i64, 0, 1, 2].into_iter().enumerate() {
                            t[k].0.push(clampi(x0 as i64 + off));
                            t[k].1.push(kernel(f - off as f64) as f32);
                        }
                    } else {
                        let src = src.clamp(0.0, (len_in - 1) as f64);
                        let lo = src.floor() as i64;
                        let f = (src - lo as f64) as f32;
                        t[0].0.push(lo);
                        t[0].1.push(1.0 - f);
                        t[1].0.push((lo + 1).min(len_in as i64 - 1));
                        t[1].1.push(f);
                    }
                }
                t
            };
        let i64c = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let f32c = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        // One separable pass along axis 1 of `src` ([rows, len_in, cols]).
        let pass = |m: &mut HirMut<'_>,
                    src: HirNodeId,
                    rows: usize,
                    len_in: usize,
                    len_out: usize,
                    cols: usize,
                    scale: Option<f32>|
         -> HirNodeId {
            let s = Shape::new(&[rows, len_out, cols], DType::F32);
            let mut acc: Option<HirNodeId> = None;
            for (idx, w) in taps(len_in, len_out, scale) {
                let idx_id = m.add_node(
                    Op::Constant { data: i64c(&idx) },
                    vec![],
                    Shape::new(&[len_out], DType::I64),
                );
                let w_id = m.add_node(
                    Op::Constant { data: f32c(&w) },
                    vec![],
                    Shape::new(&[1, len_out, 1], DType::F32),
                );
                let g = m.add_node(Op::Gather { axis: 1 }, vec![src, idx_id], s.clone());
                let p = m.add_node(Op::Binary(BinaryOp::Mul), vec![g, w_id], s.clone());
                acc = Some(match acc {
                    None => p,
                    Some(prev) => m.add_node(Op::Binary(BinaryOp::Add), vec![prev, p], s.clone()),
                });
            }
            acc.expect("at least two taps")
        };
        // Pass 1: along W on [N*C*H_in, W_in, 1].
        let rows = n * c * h_in;
        let flat = m.reshape_(x, vec![rows as i64, w_in as i64, 1]);
        let wpass = pass(m, flat, rows, w_in, w_out, 1, scales.as_ref().map(|s| s[3]));
        // Pass 2: along H on [N*C, H_in, W_out].
        let nc = n * c;
        let cube = m.reshape_(wpass, vec![nc as i64, h_in as i64, w_out as i64]);
        let hpass = pass(
            m,
            cube,
            nc,
            h_in,
            h_out,
            w_out,
            scales.as_ref().map(|s| s[2]),
        );
        let up = m.reshape_(hpass, vec![n as i64, c as i64, h_out as i64, w_out as i64]);
        let id = nchw_to_ncl_if_needed(m, up, &out_s_final);
        ctx.env.insert(node.outputs[0].clone(), id);
        return Ok(true);
    }
    if mode == "nearest" && in_s.rank() == 4 && out_s.rank() == 4 {
        let h_in = in_s.dim(2).unwrap_static();
        let w_in = in_s.dim(3).unwrap_static();
        let h_out = out_s.dim(2).unwrap_static();
        let w_out = out_s.dim(3).unwrap_static();
        if h_out == h_in * 2 && w_out == w_in * 2 {
            let up = m.resize_nearest_2x(x);
            let id = nchw_to_ncl_if_needed(m, up, &out_s_final);
            ctx.env.insert(node.outputs[0].clone(), id);
            return Ok(true);
        }
        // General 1-D nearest length upsample (`[N,C,1,W]→[N,C,1,W']`, StyleTTS2
        // F0/N upsample + ISTFTNet m_source): flatten to `[N*C, W]`, gather each
        // row with the nearest index `idx[o]=floor(o·W/W')` (ONNX asymmetric +
        // floor), reshape back. The generic path below only emitted a ZERO stub.
        if h_in == 1 && h_out == 1 && w_out != w_in && w_in > 0 {
            let nc = (in_s.dim(0).unwrap_static() * in_s.dim(1).unwrap_static()) as i64;
            let flat = m.reshape_(x, vec![nc, w_in as i64]);
            let idx: Vec<i64> = (0..w_out).map(|o| ((o * w_in) / w_out) as i64).collect();
            let idx_id = m.add_node(
                Op::Constant {
                    data: idx.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
                vec![],
                Shape::new(&[w_out], DType::I64),
            );
            let gathered = m.add_node(
                Op::Gather { axis: 1 },
                vec![flat, idx_id],
                Shape::new(&[nc as usize, w_out], DType::F32),
            );
            let id = m.reshape_(
                gathered,
                vec![
                    out_s_final.dim(0).unwrap_static() as i64,
                    out_s_final.dim(1).unwrap_static() as i64,
                    w_out as i64,
                ],
            );
            ctx.env.insert(node.outputs[0].clone(), id);
            return Ok(true);
        }
        // General *integral* rank-4 nearest (`[N,C,H,W]→[N,C,H·kh,W·kw]`), the rank-4 case
        // of the NCDHW identity above: `[N,C,H,1,W,1]` broadcast to `[N,C,H,kh,W,kw]` has
        // exactly the row-major order of `[N,C,H·kh,W·kw]`, which is ONNX asymmetric+floor.
        //
        // The two branches above only cover 2×2 and *width*-only resizes, so a **height**
        // upsample fell through to the zero stub at the end of this function. KittenTTS's
        // `f0_upsamp` is one — `[1,1,1,F]→[1,1,300,F]` — and its NSF f0 source was
        // therefore imported as zeros on every backend.
        if h_in > 0
            && w_in > 0
            && h_out.is_multiple_of(h_in)
            && w_out.is_multiple_of(w_in)
            && (h_out != h_in || w_out != w_in)
        {
            let n = in_s.dim(0).unwrap_static();
            let c = in_s.dim(1).unwrap_static();
            let (kh, kw) = (h_out / h_in, w_out / w_in);
            let as_i64 = |v: &[usize]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
            let split = [n, c, h_in, 1, w_in, 1];
            let target = [n, c, h_in, kh, w_in, kw];
            let r = m.reshape_(x, as_i64(&split));
            let e = m.add_node(
                Op::Expand {
                    target_shape: as_i64(&target),
                },
                vec![r],
                Shape::new(&target, in_s.dtype()),
            );
            let up = m.reshape_(e, as_i64(&[n, c, h_out, w_out]));
            let id = nchw_to_ncl_if_needed(m, up, &out_s_final);
            ctx.env.insert(node.outputs[0].clone(), id);
            return Ok(true);
        }
    }
    let new_shape: Vec<i64> = out_s_final
        .dims()
        .iter()
        .map(|&d| d.unwrap_static() as i64)
        .collect();
    let id = if m.shape(x0).num_elements() == out_s_final.num_elements() {
        let reshaped = m.reshape_(x0, new_shape);
        nchw_to_ncl_if_needed(m, reshaped, &out_s_final)
    } else {
        // A Resize this function cannot lower. Substituting a zero-filled
        // parameter and returning Ok makes the model *run* and quietly return
        // wrong numbers — there is no signal anywhere that a chunk of the
        // graph was replaced by zeros. SynthStrip's 3-D upsamples took this
        // path for as long as it has existed.
        //
        // `RLX_ONNX_ALLOW_RESIZE_STUB=1` restores the old behaviour for anyone
        // who was relying on a model importing rather than being correct.
        if !rlx_ir::env::flag("RLX_ONNX_ALLOW_RESIZE_STUB") {
            bail!(
                "Resize at {} ({}D {:?} -> {}D {:?}, mode {mode:?}) has no lowering. \
                 Importing it as zeros would run and silently corrupt the output; \
                 set RLX_ONNX_ALLOW_RESIZE_STUB=1 to do that anyway.",
                node.name,
                m.shape(x0).rank(),
                m.shape(x0).dims(),
                out_s_final.rank(),
                out_s_final.dims(),
            );
        }
        let key = format!("__resize__/{}", node.outputs[0]);
        let n = out_s_final
            .num_elements()
            .unwrap_or(1)
            .min(MAX_STUB_ELEMENTS);
        let pid = m.param(&key, out_s_final.clone());
        ctx.params.insert(key, vec![0.0; n]);
        pid
    };
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

pub(super) fn lower_random_like(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let shape_in = ctx.tensor(
        node.inputs
            .first()
            .context("Random*Like missing shape input")?,
    )?;
    // Random*Like produces a tensor of the SAME shape as its input; the input is
    // authoritative when static (the ONNX `output_meta` can carry a symbolic dim
    // that shape-propagation defaulted — the S3Gen decoder's `RandomNormalLike`
    // over the length-64 mel came back 128).
    let in_s = m.shape(shape_in).clone();
    let out_s = if in_s.is_static() {
        in_s
    } else {
        let mut s = output_shape(ctx, node, m, shape_in);
        if s.rank() == 0 || s.num_elements().unwrap_or(0) == 0 {
            s = m.shape(shape_in).clone();
        }
        s
    };
    let tag = crate::random::node_name_tag(&node.name);
    let op_seed = crate::random::op_seed(node);
    let dist = crate::random::distribution(node);
    if ctx.opts.lower_random_as_custom {
        let id = m.add_node(
            Op::Custom {
                name: crate::random::custom_name(node).to_string(),
                num_inputs: 1,
                attrs: crate::random::custom_attrs(dist, tag),
            },
            vec![shape_in],
            out_s,
        );
        ctx.env.insert(node.outputs[0].clone(), id);
        return Ok(true);
    }
    let id = m.add_node(
        crate::random::rng_op(dist, tag, op_seed),
        vec![shape_in],
        out_s,
    );
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

pub(super) fn lower_random(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    let tag = crate::random::node_name_tag(&node.name);
    let op_seed = crate::random::op_seed(node);
    let dist = crate::random::distribution(node);
    let placeholder = m.add_node(
        Op::Constant { data: vec![0u8; 4] },
        vec![],
        Shape::new(&[1], DType::F32),
    );
    let mut inputs = Vec::new();
    let mut out_s = output_shape(ctx, node, m, placeholder);
    if let Some(shape_in) = node.inputs.first().filter(|n| !n.is_empty()) {
        let id = ctx.tensor(shape_in)?;
        inputs.push(id);
        out_s = output_shape(ctx, node, m, id);
    }
    if out_s.rank() == 0 || out_s.num_elements().unwrap_or(0) == 0 {
        anyhow::bail!("Random* at {} has no inferable output shape", node.name);
    }
    if ctx.opts.lower_random_as_custom {
        let id = m.add_node(
            Op::Custom {
                name: crate::random::custom_name(node).to_string(),
                num_inputs: inputs.len() as u32,
                attrs: crate::random::custom_attrs(dist, tag),
            },
            inputs,
            out_s,
        );
        ctx.env.insert(node.outputs[0].clone(), id);
        return Ok(true);
    }
    let id = m.add_node(crate::random::rng_op(dist, tag, op_seed), inputs, out_s);
    ctx.env.insert(node.outputs[0].clone(), id);
    Ok(true)
}

pub(super) fn lower_pad_as_concat(
    m: &mut HirMut<'_>,
    ctx: &mut LowerCtx<'_>,
    node: &BundleNode,
) -> Result<bool> {
    // Constant (zero) or edge (replicate) padding. Pad amounts come from the
    // `pads` attribute (opset < 11) or, since opset 11, the second input tensor —
    // which may be dynamically computed (VITS relative attention pads embeddings
    // to `2*len-1`). Evaluate that tensor and realize the padding as concats:
    // zero tensors for `constant` mode, replicated edge slices for `edge`.
    // (ConvNeXt depthwise convs — supertonic/luxtts/kokoro CFM decoders — use
    // `mode='edge'`; lowering it as zero-pad corrupts the conv near both borders.)
    let x = ctx.tensor(&node.inputs[0])?;
    let in_s = m.shape(x).clone();
    let rank = in_s.rank();
    let mode = node
        .attrs
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("constant");
    let edge = mode == "edge" || mode == "replicate";
    let reflect = mode == "reflect";
    let pads: Vec<i64> = node
        .attrs
        .get("pads")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|d| d.as_i64()).collect::<Vec<_>>())
        .filter(|v: &Vec<i64>| !v.is_empty())
        .or_else(|| {
            node.inputs.get(1).filter(|s| !s.is_empty()).and_then(|n| {
                eval_i64_shaped(ctx, m, n, 0)
                    .map(|(d, _)| d)
                    .or_else(|| eval_static_shape_vector(ctx, m, n, 0))
            })
        })
        .unwrap_or_default();
    if pads.is_empty() || pads.iter().all(|&p| p == 0) {
        return lower_reshape(m, ctx, node);
    }
    let mut dims: Vec<usize> = in_s.dims().iter().map(|d| d.unwrap_static()).collect();
    // A negative pad crops (ONNX): VITS' relative attention pads by
    // `len − (window + 1)`, below zero for a short sequence. Crop first,
    // then pad what is left.
    let crops_whole = pads.len() == 2 * rank
        && (0..rank)
            .any(|a| (pads[a].min(0) + pads[rank + a].min(0)).unsigned_abs() as usize >= dims[a]);
    if pads.len() < 2 * rank || crops_whole {
        if ctx.opts.strict {
            anyhow::bail!("Pad at {} has unsupported pads {pads:?}", node.name);
        }
        ctx.passthrough_stub(m, node)?;
        return Ok(true);
    }
    let mut cur = x;
    let mut pads = pads;
    for a in 0..rank {
        let (b, e) = (
            pads[a].min(0).unsigned_abs() as usize,
            pads[rank + a].min(0).unsigned_abs() as usize,
        );
        if b + e > 0 {
            cur = m.narrow_(cur, a, b, dims[a] - b - e);
            dims[a] -= b + e;
            pads[a] = pads[a].max(0);
            pads[rank + a] = pads[rank + a].max(0);
        }
    }
    let dt = in_s.dtype();
    let esize = dt.size_bytes().max(1);
    for a in 0..rank {
        // ONNX pads layout: [begin_0..begin_{r-1}, end_0..end_{r-1}].
        // `reflect` mirrors the signal WITHOUT repeating the edge sample and
        // reflects both sides against the ORIGINAL slice, so it must be built in
        // one shot per axis (numpy `pad(mode='reflect')`: `[1,2,3,4]` pad (2,2)
        // → `[3,2,1,2,3,4,3,2]`). Zero-padding it (the old fallthrough) corrupts
        // every reflect-padded frontend — e.g. Kokoro's ISTFTNet source STFT,
        // whose centering pad feeds the phase and blows the whole vocoder up.
        if reflect {
            let before_amt = pads[a].max(0) as usize;
            let after_amt = pads[rank + a].max(0) as usize;
            if before_amt == 0 && after_amt == 0 {
                continue;
            }
            let len_a = dims[a];
            if before_amt >= len_a || after_amt >= len_a {
                // Reflect can mirror at most `len-1` samples; anything larger is
                // an invalid/degenerate pad — bail rather than emit garbage.
                if ctx.opts.strict {
                    anyhow::bail!("Pad(reflect) at {} exceeds axis length", node.name);
                }
                ctx.passthrough_stub(m, node)?;
                return Ok(true);
            }
            let mut parts: Vec<HirNodeId> = Vec::with_capacity(before_amt + 1 + after_amt);
            // before block, output order x[before_amt], x[before_amt-1], …, x[1].
            for idx in (1..=before_amt).rev() {
                parts.push(m.narrow_(cur, a, idx, 1));
            }
            parts.push(cur);
            // after block, output order x[len-2], x[len-3], …, x[len-1-after_amt].
            for k in 0..after_amt {
                parts.push(m.narrow_(cur, a, len_a - 2 - k, 1));
            }
            cur = m.concat_(parts, a);
            dims[a] += before_amt + after_amt;
            continue;
        }
        for (amt, before) in [(pads[a], true), (pads[rank + a], false)] {
            if amt <= 0 {
                continue;
            }
            let pad_block = if edge {
                // Replicate the current edge slice `amt` times along axis `a`.
                // `before` copies element 0; `after` copies the last element
                // (indices already include any before-pad added this iteration).
                let start = if before { 0 } else { dims[a] - 1 };
                let edge_slice = m.narrow_(cur, a, start, 1);
                if amt == 1 {
                    edge_slice
                } else {
                    let copies = vec![edge_slice; amt as usize];
                    m.concat_(copies, a)
                }
            } else {
                let mut zshape = dims.clone();
                zshape[a] = amt as usize;
                let numel: usize = zshape.iter().product();
                m.add_node(
                    Op::Constant {
                        data: vec![0u8; numel * esize],
                    },
                    vec![],
                    Shape::new(&zshape, dt),
                )
            };
            let inputs = if before {
                vec![pad_block, cur]
            } else {
                vec![cur, pad_block]
            };
            cur = m.concat_(inputs, a);
            dims[a] += amt as usize;
        }
    }
    ctx.env.insert(node.outputs[0].clone(), cur);
    Ok(true)
}
