// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Kernel encode helpers extracted from `backend/mod.rs` for navigability.

#![allow(unused_imports)]
#![allow(dead_code)]
#![allow(clippy::too_many_arguments)]

use rlx_ir::bytes::AlignedCast;
use rlx_ir::{Graph, NodeId, Op};
use std::collections::{HashMap, HashSet};

use crate::device::metal_device;
use crate::kernels::kernels;

/// Largest `m·k·n` across every `Op::MatMul` and `Op::FusedMatMulBiasAct`
/// in the graph. Used by the MPSGraph adaptive-dispatch heuristic to
/// decide whether the per-call overhead is worth eating for this
/// workload.
pub(crate) fn max_matmul_flops_in(graph: &Graph) -> u64 {
    let mut best: u64 = 0;
    for node in graph.nodes() {
        let flops = match &node.op {
            Op::MatMul | Op::FusedMatMulBiasAct { .. } => {
                let out_shape = &node.shape;
                let n_dim = match out_shape.dim(out_shape.rank().saturating_sub(1)) {
                    d if d.is_static() => d.unwrap_static(),
                    _ => continue,
                };
                let out_total: usize = match out_shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                let m_dim = out_total / n_dim.max(1);
                let a_shape = &graph.node(node.inputs[0]).shape;
                let a_total: usize = match a_shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                let k_dim = a_total / m_dim.max(1);
                (m_dim as u64) * (k_dim as u64) * (n_dim as u64)
            }
            // `Op::Attention` is deliberately not counted, so a graph that is
            // only attention stays on the thunk kernels. Measured on an M4 Pro
            // at head_dim 128 (f32, `sdpa_prefill_fa2m` against the MPSGraph
            // lowering, both its matmul/softmax form and
            // `RLX_METAL_MPS_SDPA=1`): MPSGraph was ahead only around 1.6k
            // tokens without a causal mask (1.1-1.2x on GPU time since the
            // loader and softmax changes in `sdpa_prefill_fa2m`, 1.8x before
            // them); `sdpa_prefill_fa2m` was
            // ahead at 512 and 4096 tokens and with a causal mask (up to
            // 2.7x), and 2-8x ahead on a padded key axis, whose masked tiles
            // it skips and MPSGraph computes.
            // Conv (forward + gradients) is the bulk of a CNN's compute but was
            // invisible here — so a conv-heavy graph looked "tiny" (matmul-only)
            // and the adaptive dispatch skipped its own MPSGraph plan, losing the
            // ~2.6× fusion win. Count conv as out_elems × per-output MACs
            // (C_in/g·kH·kW = weight elems / C_out); the gradients are the same
            // order, so the forward conv alone is enough to cross the threshold.
            Op::Conv { .. } | Op::Conv2dBackwardInput { .. } | Op::Conv2dBackwardWeight { .. } => {
                let out_total: usize = match node.shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                // weight is input[1] for Conv / BackwardInput, input shapes vary
                // for BackwardWeight (output IS the weight) — use the largest
                // input's per-element fan to stay an order-of-magnitude estimate.
                let w_id = *node.inputs.last().unwrap_or(&node.inputs[0]);
                let w_shape = &graph.node(w_id).shape;
                let w_total: usize = match w_shape.num_elements() {
                    Some(v) => v,
                    None => continue,
                };
                let c_out = match w_shape.dim(0) {
                    d if d.is_static() => d.unwrap_static().max(1),
                    _ => 1,
                };
                (out_total as u64) * (w_total as u64 / c_out as u64).max(1)
            }
            _ => continue,
        };
        if flops > best {
            best = flops;
        }
    }
    best
}

pub(crate) fn gguf_dequant_dims_for_param(
    graph: &Graph,
    param_id: NodeId,
) -> Option<(usize, usize, rlx_ir::quant::QuantScheme)> {
    for node in graph.nodes() {
        if let Op::DequantMatMul { scheme } = &node.op
            && node.inputs.get(1) == Some(&param_id)
        {
            let n = node
                .shape
                .dim(node.shape.rank().saturating_sub(1))
                .unwrap_static();
            let out_total = node.shape.num_elements()?;
            let m = out_total / n.max(1);
            let a_total = graph.node(node.inputs[0]).shape.num_elements()?;
            let k = a_total / m.max(1);
            return Some((k, n, *scheme));
        }
    }
    None
}

pub(crate) fn transpose_nk_to_kn_bytes(dequant: &[f32], n: usize, k: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(k * n * 4);
    for p in 0..k {
        for j in 0..n {
            out.extend_from_slice(&dequant[j * k + p].to_le_bytes());
        }
    }
    out
}

// ── Host-side shape-aware broadcast (Apple Silicon unified memory) ──

/// Compute the in-buffer element count implied by a broadcast-stride
/// vector. A stride of 0 means "size 1" along that output axis (we
/// don't read past element 0 of that axis); a non-zero stride means
/// the axis size matches `out_dims[axis]`.
pub(crate) fn inferred_input_len(strides: &[u32], out_dims: &[u32]) -> usize {
    let mut acc: usize = 1;
    for d in 0..out_dims.len() {
        if strides[d] != 0 {
            acc *= out_dims[d] as usize;
        }
    }
    acc
}

/// Generic host-side binary broadcast. Walks the output index space,
/// decomposes into per-axis coords, and reads via the provided
/// broadcast strides (0 ⇒ replicate along that axis). Correctness-first
/// implementation — a proper MSL kernel would be a follow-on.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn binary_broadcast_host<T>(
    lhs: *const T,
    lhs_len: usize,
    rhs: *const T,
    rhs_len: usize,
    dst: *mut T,
    out_len: usize,
    rank: usize,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    op: rlx_ir::op::BinaryOp,
) where
    T: Copy
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>
        + PartialOrd,
{
    use rlx_ir::op::BinaryOp;
    let l = unsafe { std::slice::from_raw_parts(lhs, lhs_len) };
    let r = unsafe { std::slice::from_raw_parts(rhs, rhs_len) };
    let o = unsafe { std::slice::from_raw_parts_mut(dst, out_len) };
    for i in 0..out_len {
        // Decompose flat output index into per-axis coords.
        let mut rem = i;
        let mut li: usize = 0;
        let mut ri: usize = 0;
        for ax in (0..rank).rev() {
            let sz = out_dims[ax] as usize;
            let coord = rem % sz;
            rem /= sz;
            li += coord * lhs_strides[ax] as usize;
            ri += coord * rhs_strides[ax] as usize;
        }
        let lv = l[li];
        let rv = r[ri];
        o[i] = match op {
            BinaryOp::Add => lv + rv,
            BinaryOp::Sub => lv - rv,
            BinaryOp::Mul => lv * rv,
            BinaryOp::Div => lv / rv,
            BinaryOp::Max => {
                if lv >= rv {
                    lv
                } else {
                    rv
                }
            }
            BinaryOp::Min => {
                if lv <= rv {
                    lv
                } else {
                    rv
                }
            }
            BinaryOp::Pow
            | BinaryOp::Mod
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Atan2 => {
                // Not expressible at the generic `T` trait level here; these
                // ops run on the standalone binary kernel path instead.
                panic!("BinaryBroadcast {op:?} not implemented in host path");
            }
        };
    }
}

pub(crate) fn widen_input_bytes_to_f32(data: &[u8], dt: rlx_ir::DType) -> Vec<f32> {
    use rlx_ir::DType;
    match dt {
        // `data` is caller-supplied host bytes with no alignment guarantee
        // (a subslice or an mmap'd tensor at an odd offset is 1-aligned), so
        // decode through `rlx_ir::bytes` rather than reinterpreting blind.
        // `half::f16`/`bf16` are `repr(transparent)` over `u16`, so decoding
        // the bits keeps the aligned fast path zero-copy.
        DType::F32 => rlx_ir::bytes::decode_le_vec::<f32>(data),
        DType::F16 => rlx_ir::bytes::decode_le::<u16>(data)
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect(),
        DType::BF16 => rlx_ir::bytes::decode_le::<u16>(data)
            .iter()
            .map(|&b| half::bf16::from_bits(b).to_f32())
            .collect(),
        // Integer/bool inputs widen to f32 — `widen_integer_activations_to_f32`
        // rewrites their arena slots to F32, so this matches the graph dtype.
        DType::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c) as f32)
            .collect(),
        DType::I32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c) as f32)
            .collect(),
        DType::U32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as f32)
            .collect(),
        DType::Bool => data.iter().map(|&b| b as f32).collect(),
        other => panic!(
            "rlx-metal widen_input_bytes_to_f32: dtype {other:?} unsupported \
             (use direct byte write for F64/U8/I8 dtypes)"
        ),
    }
}

pub(crate) fn encode_cast(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
    src_dt: crate::thunk::HalfFlag,
    dst_dt: crate::thunk::HalfFlag,
) {
    encode_cast_bufs(enc, k, buffer, src, buffer, dst, len, src_dt, dst_dt);
}

pub(crate) fn encode_cast_bufs(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    src_buf: &crate::mtl::Buffer,
    src: usize,
    dst_buf: &crate::mtl::Buffer,
    dst: usize,
    len: u32,
    src_dt: crate::thunk::HalfFlag,
    dst_dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match (src_dt, dst_dt) {
        (HalfFlag::F32, HalfFlag::F16) => &k.cast_f32_to_f16,
        (HalfFlag::F16, HalfFlag::F32) => &k.cast_f16_to_f32,
        (a, b) if a == b => {
            let n = match a {
                HalfFlag::F32 => len,
                HalfFlag::F16 => len.div_ceil(2),
            };
            // `copy_f32` takes (arena, src_byte_off, dst_byte_off, len) — NOT
            // two pre-offset buffers. Binding it the `cast_*` way wrote zeros.
            let p = &k.copy_f32;
            let (so, doff) = (src as u64, dst as u64);
            enc.set_compute_pipeline_state(p);
            enc.set_buffer(0, Some(src_buf), 0);
            enc.set_bytes(1, 8, &so as *const u64 as *const _);
            enc.set_bytes(2, 8, &doff as *const u64 as *const _);
            enc.set_bytes(3, 4, &n as *const u32 as *const _);
            let tg_w = p.thread_execution_width().min(n as u64);
            enc.dispatch_threads(
                crate::mtl::MTLSize {
                    width: n as u64,
                    height: 1,
                    depth: 1,
                },
                crate::mtl::MTLSize {
                    width: tg_w,
                    height: 1,
                    depth: 1,
                },
            );
            return;
        }
        _ => return,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(src_buf), src as u64);
    enc.set_buffer(1, Some(dst_buf), dst as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    let tg_w = pipeline.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

// NOTE: the former hand-rolled `cast_host` table lived here. It covered only a
// dozen dtype pairs and `panic!`d on the rest (anything with I8/I16/U8, BF16,
// F64, C64, and several int/bool combos). It was replaced by a direct call to
// rlx-cpu's `exec_cast_generic` (see `backend/encode/mod.rs`, `Thunk::CastHost`),
// which converts ALL 12 dtypes correctly against the unified-memory arena.

pub(crate) fn encode_bias_add(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    data_buf: &crate::mtl::Buffer,
    data_off: usize,
    bias_buf: &crate::mtl::Buffer,
    bias_off: usize,
    m: u32,
    n: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.bias_add,
        HalfFlag::F16 => &k.bias_add_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(data_buf), data_off as u64);
    enc.set_buffer(1, Some(bias_buf), bias_off as u64);
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &m as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &n as *const u32 as *const _,
    );
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: m as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 16.min(n as u64),
        height: 16.min(m as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_fused_binary_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: rlx_ir::op::BinaryOp,
    act: rlx_ir::op::Activation,
) {
    use rlx_ir::op::{Activation, BinaryOp};
    let bin_op: u32 = op.opcode();
    let act_op: u32 = match act {
        Activation::Gelu | Activation::GeluApprox => 0,
        Activation::Silu => 1,
        Activation::Relu => 2,
        Activation::Sigmoid => 3,
        Activation::Tanh => 4,
        _ => 255,
    };
    let use_vec4 = len.is_multiple_of(4) && len >= 4;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.fused_binary_activation4);
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(4, 4, &bin_op as *const u32 as *const _);
        enc.set_bytes(5, 4, &act_op as *const u32 as *const _);
        let tg_w = k
            .fused_binary_activation4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.fused_binary_activation_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &bin_op as *const u32 as *const _);
    enc.set_bytes(5, 4, &act_op as *const u32 as *const _);
    let tg_w = k
        .fused_binary_activation_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_fused_ternary_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs0: usize,
    rhs1: usize,
    dst: usize,
    len: u32,
    op0: rlx_ir::op::BinaryOp,
    op1: rlx_ir::op::BinaryOp,
    act: rlx_ir::op::Activation,
) {
    use rlx_ir::op::{Activation, BinaryOp};
    let bin_op0 = op0.opcode();
    let bin_op1 = op1.opcode();
    let act_op: u32 = match act {
        Activation::Gelu | Activation::GeluApprox => 0,
        Activation::Silu => 1,
        Activation::Relu => 2,
        Activation::Sigmoid => 3,
        Activation::Tanh => 4,
        _ => 255,
    };
    let use_vec4 = len.is_multiple_of(4) && len >= 4;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.fused_ternary_activation4);
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs0 as u64);
        enc.set_buffer(2, Some(buffer), rhs1 as u64);
        enc.set_buffer(3, Some(buffer), dst as u64);
        enc.set_bytes(4, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &bin_op0 as *const u32 as *const _);
        enc.set_bytes(6, 4, &bin_op1 as *const u32 as *const _);
        enc.set_bytes(7, 4, &act_op as *const u32 as *const _);
        let tg_w = k
            .fused_ternary_activation4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.fused_ternary_activation_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs0 as u64);
    enc.set_buffer(2, Some(buffer), rhs1 as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    enc.set_bytes(5, 4, &bin_op0 as *const u32 as *const _);
    enc.set_bytes(6, 4, &bin_op1 as *const u32 as *const _);
    enc.set_bytes(7, 4, &act_op as *const u32 as *const _);
    let tg_w = k
        .fused_ternary_activation_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gelu_approx_out(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
) {
    debug_assert!(
        len.is_multiple_of(4) && len >= 4,
        "gelu_approx_out expects vec4 len"
    );
    let len4 = len / 4;
    enc.set_compute_pipeline_state(&k.gelu_approx_out4);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u = src as u64;
    let dst_u = dst as u64;
    enc.set_bytes(1, 8, &src_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &dst_u as *const u64 as *const _);
    enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
    let tg_w = k.gelu_approx_out4.thread_execution_width().min(len4 as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len4 as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    data_off: usize,
    len: u32,
    act: rlx_ir::op::Activation,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::Activation;
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::Gelu)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.gelu_inplace4);
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(2, 4, &len4 as *const u32 as *const _);
        let tg_w = k.gelu_inplace4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::GeluApprox)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.gelu_approx_inplace4);
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(2, 4, &len4 as *const u32 as *const _);
        let tg_w = k
            .gelu_approx_inplace4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::Silu)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.silu_inplace4);
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(2, 4, &len4 as *const u32 as *const _);
        let tg_w = k.silu_inplace4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    // Full f16 activation coverage — math promotes to f32 then stores half.
    let pipeline = match (dt, act) {
        (HalfFlag::F16, Activation::Gelu) => &k.gelu_inplace_h,
        (HalfFlag::F16, Activation::GeluApprox) => &k.gelu_approx_inplace_h,
        (HalfFlag::F16, Activation::Silu) => &k.silu_inplace_h,
        (HalfFlag::F16, Activation::Relu) => &k.relu_inplace_h,
        (HalfFlag::F16, Activation::Sigmoid) => &k.sigmoid_inplace_h,
        (HalfFlag::F16, Activation::Tanh) => &k.tanh_inplace_h,
        (HalfFlag::F16, Activation::Exp) => &k.exp_inplace_h,
        (HalfFlag::F16, Activation::Log) => &k.log_inplace_h,
        (HalfFlag::F16, Activation::Sqrt) => &k.sqrt_inplace_h,
        (HalfFlag::F16, Activation::Rsqrt) => &k.rsqrt_inplace_h,
        (HalfFlag::F16, Activation::Neg) => &k.neg_inplace_h,
        (HalfFlag::F16, Activation::Abs) => &k.abs_inplace_h,
        (HalfFlag::F16, Activation::Sin) => &k.sin_inplace_h,
        (HalfFlag::F16, Activation::Cos) => &k.cos_inplace_h,
        (HalfFlag::F16, Activation::Tan) => &k.tan_inplace_h,
        (HalfFlag::F16, Activation::Atan) => &k.atan_inplace_h,
        (HalfFlag::F16, Activation::Recip) => &k.rec_inplace_h,
        (HalfFlag::F16, Activation::Round) => &k.round_inplace_h,
        (_, Activation::Gelu) => &k.gelu_inplace,
        (_, Activation::GeluApprox) => &k.gelu_approx_inplace,
        (_, Activation::Silu) => &k.silu_inplace,
        (_, Activation::Relu) => &k.relu_inplace,
        (_, Activation::Sigmoid) => &k.sigmoid_inplace,
        (_, Activation::Tanh) => &k.tanh_inplace,
        (_, Activation::Exp) => &k.exp_inplace,
        (_, Activation::Log) => &k.log_inplace,
        (_, Activation::Sqrt) => &k.sqrt_inplace,
        (_, Activation::Rsqrt) => &k.rsqrt_inplace,
        (_, Activation::Neg) => &k.neg_inplace,
        (_, Activation::Abs) => &k.abs_inplace,
        (_, Activation::Sin) => &k.sin_inplace,
        (_, Activation::Cos) => &k.cos_inplace,
        (_, Activation::Tan) => &k.tan_inplace,
        (_, Activation::Atan) => &k.atan_inplace,
        (_, Activation::Recip) => &k.rec_inplace,
        (_, Activation::Round) => &k.round_inplace,
        // Macro-generated scalar activations: one (f32, f16) pipeline pair per
        // activation, keyed by the activation (see `scalar_activation_kernels!`).
        (
            _,
            Activation::Floor
            | Activation::Ceil
            | Activation::Trunc
            | Activation::Sign
            | Activation::Softplus
            | Activation::Elu
            | Activation::Erf
            | Activation::HardSwish
            | Activation::HardSigmoid
            | Activation::Mish
            | Activation::Softsign
            | Activation::LogSigmoid,
        ) => {
            let (f32p, f16p) = &k.scalar_acts[&act];
            if matches!(dt, HalfFlag::F16) {
                f16p
            } else {
                f32p
            }
        }
    };
    enc.set_compute_pipeline_state(pipeline);
    // Only the generated GELU kernels take the arena-base ABI. `silu_inplace`
    // is hand-written with a data pointer and `len` at buffer(1) (see
    // `icb_encoded_kernels_keep_their_buffer0_abi`); binding it here as
    // arena + offset made it apply SiLU to the arena's first bytes, with
    // `len` read from the low word of the offset — whenever the length was
    // not a multiple of 4, so the vectorised `silu_inplace4` was skipped.
    if matches!(dt, HalfFlag::F32) && matches!(act, Activation::Gelu | Activation::GeluApprox) {
        // Task #50: arena base + byte offset for activations past 4 GB.
        enc.set_buffer(0, Some(buffer), 0);
        let off = data_off as u64;
        enc.set_bytes(1, 8, &off as *const u64 as *const _);
        enc.set_bytes(
            2,
            std::mem::size_of::<u32>() as u64,
            &len as *const u32 as *const _,
        );
    } else {
        enc.set_buffer(0, Some(buffer), data_off as u64);
        enc.set_bytes(
            1,
            std::mem::size_of::<u32>() as u64,
            &len as *const u32 as *const _,
        );
    }
    let tg_size = pipeline.thread_execution_width().min(len as u64);
    let grid = crate::mtl::MTLSize {
        width: len as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_size,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

thread_local! {
    /// True while the currently-open compute encoder was created with
    /// `MTLDispatchType::Concurrent`. Set by the encoder-open path in
    /// `encode/mod.rs`.
    pub(crate) static CONCURRENT_ENCODER: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Order two dependent dispatches issued *within a single thunk*.
///
/// `concurrent_barrier_set` reasons between thunks, so any encode helper that
/// emits more than one dispatch (e.g. copy-then-activate-in-place) is opaque to
/// it and must order its own internal dependency. On a Serial encoder that
/// ordering is implicit — and `memoryBarrierWithScope:` is only valid on a
/// concurrent encoder — so this is a no-op there.
pub(crate) fn intra_thunk_barrier(enc: &crate::mtl::ComputeCommandEncoderRef) {
    if !CONCURRENT_ENCODER.with(|c| c.get()) {
        return;
    }
    // `RLX_METAL_CONCURRENT_NOBARRIER` means "no hazard barriers at all" — it
    // measures the wall-clock ceiling of full dispatch overlap, and it is also how
    // an intra-thunk barrier is shown to be load-bearing (drop it and the output
    // goes racy). Honour it here too, not only between thunks.
    static NO_BARRIER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NO_BARRIER.get_or_init(|| rlx_ir::env::flag("RLX_METAL_CONCURRENT_NOBARRIER")) {
        return;
    }
    unsafe {
        use objc::{msg_send, runtime::Object, sel, sel_impl};
        let obj = enc as *const crate::mtl::ComputeCommandEncoderRef as *mut Object;
        let _: () = msg_send![obj, memoryBarrierWithScope: 1u64];
    }
}

pub(crate) fn encode_activation_out(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src_off: usize,
    dst_off: usize,
    len: u32,
    act: rlx_ir::op::Activation,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::Activation;
    if matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(act, Activation::Silu)
    {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.silu_out4);
        enc.set_buffer(0, Some(buffer), 0);
        let src = src_off as u64;
        let dst = dst_off as u64;
        enc.set_bytes(1, 8, &src as *const u64 as *const _);
        enc.set_bytes(2, 8, &dst as *const u64 as *const _);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        let tg_w = k.silu_out4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if matches!(act, Activation::GeluApprox) && matches!(dt, HalfFlag::F32) {
        encode_gelu_approx_out(enc, k, buffer, src_off, dst_off, len);
        return;
    }
    // Fallback: copy then in-place (still one schedule node; two dispatches).
    // The in-place activation reads what the copy just wrote — a RAW dependency
    // the between-thunk hazard analysis cannot see, so order it explicitly for
    // concurrent encoders.
    encode_copy(enc, k, buffer, src_off, dst_off, len, dt);
    intra_thunk_barrier(enc);
    encode_activation(enc, k, buffer, dst_off, len, act, dt);
}

pub(crate) fn encode_layer_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.layer_norm,
        HalfFlag::F16 => &k.layer_norm_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), b as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    // One threadgroup per row; reduction requires power-of-2 threadgroup size.
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Row-major dense strides for `out_dims`.
pub(crate) fn dense_row_major_strides(out_dims: &[u32], rank: usize) -> Vec<u32> {
    let mut dense = vec![1u32; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        dense[i] = dense[i + 1].saturating_mul(out_dims[i + 1].max(1));
    }
    dense
}

pub(crate) fn broadcast_strides_u32(in_dims: &[u32], out_dims: &[u32]) -> Vec<u32> {
    let r_out = out_dims.len();
    let r_in = in_dims.len();
    let pad = r_out.saturating_sub(r_in);
    let mut strides = vec![0u32; r_out];
    let mut acc: u32 = 1;
    for d in (0..r_out).rev() {
        let in_size = if d < pad { 1 } else { in_dims[d - pad].max(1) };
        if in_size == 1 {
            strides[d] = 0;
        } else {
            strides[d] = acc;
            acc = acc.saturating_mul(in_size);
        }
    }
    strides
}

pub(crate) fn is_scalar_broadcast(strides: &[u32], rank: usize) -> bool {
    rank == 0 || (strides.len() >= rank && strides[..rank].iter().all(|&s| s == 0))
}

pub(crate) fn is_row_vector_broadcast(strides: &[u32], rank: usize, out_dims: &[u32]) -> bool {
    if rank < 2 || strides.len() < rank || strides[rank - 1] != 0 {
        return false;
    }
    let mut in_dims = Vec::with_capacity(rank);
    for i in 0..rank - 1 {
        in_dims.push(out_dims[i]);
    }
    in_dims.push(1);
    let expected = broadcast_strides_u32(&in_dims, out_dims);
    strides[..rank] == expected[..rank]
}

/// `Some(rhs_is_scalar)` when one side is dense and the other is a scalar broadcast.
pub(crate) fn detect_scalar_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<bool> {
    let rank = rank as usize;
    if out_dims.len() < rank {
        return None;
    }
    let dense = dense_row_major_strides(out_dims, rank);
    if lhs_strides.len() >= rank
        && rhs_strides.len() >= rank
        && lhs_strides[..rank] == dense[..]
        && is_scalar_broadcast(rhs_strides, rank)
    {
        return Some(true);
    }
    if rhs_strides.len() >= rank
        && lhs_strides.len() >= rank
        && rhs_strides[..rank] == dense[..]
        && is_scalar_broadcast(lhs_strides, rank)
    {
        return Some(false);
    }
    None
}

/// `Some((rows, cols, rhs_is_broadcast))` when one operand is dense row-major and the other
/// is a last-axis vector broadcast over all leading dimensions (`stride 0` on outer axes).
pub(crate) fn detect_last_axis_col_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<(u32, u32, bool)> {
    let rank = rank as usize;
    if rank < 2 || out_dims.len() < rank {
        return None;
    }
    let cols = out_dims[rank - 1];
    if cols == 0 {
        return None;
    }
    let mut rows_u64 = 1u64;
    for &d in &out_dims[..rank - 1] {
        rows_u64 = rows_u64.saturating_mul(d.max(1) as u64);
    }
    if rows_u64 == 0 || rows_u64 > u32::MAX as u64 {
        return None;
    }
    let rows = rows_u64 as u32;

    let dense = dense_row_major_strides(out_dims, rank);

    let rhs_is_vec = |strides: &[u32]| -> bool {
        strides.len() >= rank
            && strides[rank - 1] == 1
            && strides[..rank - 1].iter().all(|&s| s == 0)
    };

    if lhs_strides.len() >= rank
        && rhs_strides.len() >= rank
        && lhs_strides[..rank] == dense[..]
        && rhs_is_vec(rhs_strides)
    {
        return Some((rows, cols, true));
    }
    if rhs_strides.len() >= rank
        && lhs_strides.len() >= rank
        && rhs_strides[..rank] == dense[..]
        && rhs_is_vec(lhs_strides)
    {
        return Some((rows, cols, false));
    }
    None
}

/// `Some((rows, cols, rhs_is_broadcast))` for `[…, cols] op […, 1]` row-vector broadcast.
pub(crate) fn detect_last_axis_row_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<(u32, u32, bool)> {
    let rank = rank as usize;
    if rank < 2 || out_dims.len() < rank {
        return None;
    }
    let cols = out_dims[rank - 1];
    if cols == 0 {
        return None;
    }
    let mut rows_u64 = 1u64;
    for &d in &out_dims[..rank - 1] {
        rows_u64 = rows_u64.saturating_mul(d.max(1) as u64);
    }
    if rows_u64 == 0 || rows_u64 > u32::MAX as u64 {
        return None;
    }
    let rows = rows_u64 as u32;
    let dense = dense_row_major_strides(out_dims, rank);

    if lhs_strides.len() >= rank
        && rhs_strides.len() >= rank
        && lhs_strides[..rank] == dense[..]
        && is_row_vector_broadcast(rhs_strides, rank, out_dims)
    {
        return Some((rows, cols, true));
    }
    if rhs_strides.len() >= rank
        && lhs_strides.len() >= rank
        && rhs_strides[..rank] == dense[..]
        && is_row_vector_broadcast(lhs_strides, rank, out_dims)
    {
        return Some((rows, cols, false));
    }
    None
}

/// Exactly one broadcast axis (e.g. `[B, T, H] op [B, 1, H]`).
pub(crate) fn detect_single_axis_broadcast(
    rank: u32,
    out_dims: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
) -> Option<(u32, u32, u32, bool)> {
    let rank = rank as usize;
    if rank < 2 || out_dims.len() < rank {
        return None;
    }
    let dense = dense_row_major_strides(out_dims, rank);

    let try_side = |strides: &[u32], other: &[u32]| -> Option<(u32, u32, u32)> {
        if strides.len() < rank || other.len() < rank || other[..rank] != dense[..rank] {
            return None;
        }
        let zero_axes: Vec<usize> = (0..rank).filter(|&i| strides[i] == 0).collect();
        if zero_axes.len() != 1 {
            return None;
        }
        let ba = zero_axes[0];
        let mut in_dims = out_dims[..rank].to_vec();
        in_dims[ba] = 1;
        let expected = broadcast_strides_u32(&in_dims, out_dims);
        if strides[..rank] != expected[..rank] {
            return None;
        }
        let mut pre_u64 = 1u64;
        for &d in &out_dims[..ba] {
            pre_u64 = pre_u64.saturating_mul(d.max(1) as u64);
        }
        let mid = out_dims[ba];
        let mut post_u64 = 1u64;
        for &d in &out_dims[ba + 1..] {
            post_u64 = post_u64.saturating_mul(d.max(1) as u64);
        }
        let rows_u64 = pre_u64.saturating_mul(mid.max(1) as u64);
        if rows_u64 == 0
            || post_u64 == 0
            || rows_u64 > u32::MAX as u64
            || post_u64 > u32::MAX as u64
        {
            return None;
        }
        Some((rows_u64 as u32, post_u64 as u32, mid))
    };

    if let Some((rows, cols, mid)) = try_side(rhs_strides, lhs_strides) {
        return Some((rows, cols, mid, true));
    }
    if let Some((rows, cols, mid)) = try_side(lhs_strides, rhs_strides) {
        return Some((rows, cols, mid, false));
    }
    None
}

pub(crate) fn encode_binary_broadcast_1ax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    mid: u32,
    op: u32,
    rhs_is_broadcast: bool,
    half: bool,
) {
    let (a, b) = if rhs_is_broadcast {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = !half && cols.is_multiple_of(4) && cols >= 4;
    if use_vec4 {
        let cols4 = cols / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_1ax4);
        enc.set_buffer(0, Some(buffer), a as u64);
        enc.set_buffer(1, Some(buffer), b as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &cols4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &mid as *const u32 as *const _);
        enc.set_bytes(6, 4, &op as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: cols4 as u64,
            height: rows as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 64.min(cols4 as u64),
            height: 4.min(rows as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }
    enc.set_compute_pipeline_state(if half {
        &k.binary_broadcast_1ax_h
    } else {
        &k.binary_broadcast_1ax_f32
    });
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &mid as *const u32 as *const _);
    enc.set_bytes(6, 4, &op as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: cols as u64,
        height: rows as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32.min(cols as u64),
        height: 8.min(rows as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_binary_broadcast_rhs_scalar(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: u32,
    rhs_is_scalar: bool,
) {
    let (a, b) = if rhs_is_scalar {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = len.is_multiple_of(4) && len >= 4;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_scalar4);
        enc.set_buffer(0, Some(buffer), 0);
        let a_u = a as u64;
        let b_u = b as u64;
        let d_u = dst as u64;
        enc.set_bytes(1, 8, &a_u as *const u64 as *const _);
        enc.set_bytes(2, 8, &b_u as *const u64 as *const _);
        enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
        enc.set_bytes(4, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &op as *const u32 as *const _);
        let tg_w = k
            .binary_broadcast_rhs_scalar4
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_scalar_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let a_u = a as u64;
    let b_u = b as u64;
    let d_u = dst as u64;
    enc.set_bytes(1, 8, &a_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &b_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    enc.set_bytes(5, 4, &op as *const u32 as *const _);
    let tg_w = k
        .binary_broadcast_rhs_scalar_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_binary_broadcast_rhs_row(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    op: u32,
    rhs_is_broadcast: bool,
) {
    let (a, b) = if rhs_is_broadcast {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = cols.is_multiple_of(4) && cols >= 4;
    if use_vec4 {
        let cols4 = cols / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_row4);
        enc.set_buffer(0, Some(buffer), a as u64);
        enc.set_buffer(1, Some(buffer), b as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &cols4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &op as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: cols4 as u64,
            height: rows as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 64.min(cols4 as u64),
            height: 4.min(rows as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_row_f32);
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &op as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: cols as u64,
        height: rows as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32.min(cols as u64),
        height: 8.min(rows as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_binary_broadcast_rhs_col(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    op: u32,
    rhs_is_broadcast: bool,
) {
    let (a, b) = if rhs_is_broadcast {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    let use_vec4 = cols.is_multiple_of(4) && cols >= 4;
    if use_vec4 {
        let cols4 = cols / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_col4);
        enc.set_buffer(0, Some(buffer), a as u64);
        enc.set_buffer(1, Some(buffer), b as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &cols4 as *const u32 as *const _);
        enc.set_bytes(5, 4, &op as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: cols4 as u64,
            height: rows as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 64.min(cols4 as u64),
            height: 4.min(rows as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rhs_col_f32);
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &op as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: cols as u64,
        height: rows as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32.min(cols as u64),
        height: 8.min(rows as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_binary_broadcast_rank2(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    dim0: u32,
    dim1: u32,
    lhs_stride0: u32,
    lhs_stride1: u32,
    rhs_stride0: u32,
    rhs_stride1: u32,
    op: u32,
) {
    let use_vec4 = len.is_multiple_of(4)
        && dim1.is_multiple_of(4)
        && len >= 4
        && lhs_stride1 == 1
        && rhs_stride1 == 1;
    if use_vec4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.binary_broadcast_rank24);
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        enc.set_bytes(4, 4, &dim0 as *const u32 as *const _);
        enc.set_bytes(5, 4, &dim1 as *const u32 as *const _);
        enc.set_bytes(6, 4, &lhs_stride0 as *const u32 as *const _);
        enc.set_bytes(7, 4, &lhs_stride1 as *const u32 as *const _);
        enc.set_bytes(8, 4, &rhs_stride0 as *const u32 as *const _);
        enc.set_bytes(9, 4, &rhs_stride1 as *const u32 as *const _);
        enc.set_bytes(10, 4, &op as *const u32 as *const _);
        let tg_w = k
            .binary_broadcast_rank24
            .thread_execution_width()
            .min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.binary_broadcast_rank2_f32);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &dim0 as *const u32 as *const _);
    enc.set_bytes(5, 4, &dim1 as *const u32 as *const _);
    enc.set_bytes(6, 4, &lhs_stride0 as *const u32 as *const _);
    enc.set_bytes(7, 4, &lhs_stride1 as *const u32 as *const _);
    enc.set_bytes(8, 4, &rhs_stride0 as *const u32 as *const _);
    enc.set_bytes(9, 4, &rhs_stride1 as *const u32 as *const _);
    enc.set_bytes(10, 4, &op as *const u32 as *const _);
    let tg_w = k
        .binary_broadcast_rank2_f32
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_binary(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: rlx_ir::op::BinaryOp,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::BinaryOp;
    // Only Add/Mul/Sub/Div have vec4 kernels (`elem_{add,mul,sub,div}4`). The
    // other region-fusable ops (Max/Min/Pow) and Mod/bitwise fall back to their
    // scalar kernels, so they must NOT take the vec4 path — otherwise
    // `dispatch_len = len/4` would run the scalar kernel over only the first
    // quarter of the elements and leave the rest at zero (silent, and only when
    // `len % 4 == 0`).
    let use_vec4 = matches!(dt, HalfFlag::F32)
        && len.is_multiple_of(4)
        && len >= 4
        && matches!(
            op,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::Sub | BinaryOp::Div
        );
    // Full f16 binary coverage (Add/Mul/Sub/Div/Max/Min/Pow).
    let pipeline = match (dt, op, use_vec4) {
        (HalfFlag::F16, BinaryOp::Add, _) => &k.elem_add_h,
        (HalfFlag::F16, BinaryOp::Mul, _) => &k.elem_mul_h,
        (HalfFlag::F16, BinaryOp::Sub, _) => &k.elem_sub_h,
        (HalfFlag::F16, BinaryOp::Div, _) => &k.elem_div_h,
        (HalfFlag::F16, BinaryOp::Max, _) => &k.elem_max_h,
        (HalfFlag::F16, BinaryOp::Min, _) => &k.elem_min_h,
        (HalfFlag::F16, BinaryOp::Pow, _) => &k.elem_pow_h,
        (_, BinaryOp::Add, true) => &k.elem_add4,
        (_, BinaryOp::Mul, true) => &k.elem_mul4,
        (_, BinaryOp::Sub, true) => &k.elem_sub4,
        (_, BinaryOp::Div, true) => &k.elem_div4,
        (_, BinaryOp::Add, false) => &k.elem_add,
        (_, BinaryOp::Mul, false) => &k.elem_mul,
        (_, BinaryOp::Sub, false) => &k.elem_sub,
        (_, BinaryOp::Div, false) => &k.elem_div,
        (_, BinaryOp::Max, _) => &k.elem_max,
        (_, BinaryOp::Min, _) => &k.elem_min,
        (_, BinaryOp::Pow, _) => &k.elem_pow,
        // Mod/bitwise: single opcode-driven `elem_binop` kernel (fused_bin).
        (
            HalfFlag::F16,
            BinaryOp::Mod
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Atan2,
            _,
        ) => &k.elem_binop_h,
        (
            _,
            BinaryOp::Mod
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
            | BinaryOp::Shr
            | BinaryOp::Atan2,
            _,
        ) => &k.elem_binop,
    };
    let dispatch_len = if use_vec4 { len / 4 } else { len };
    enc.set_compute_pipeline_state(pipeline);
    let use_arena_off = matches!(dt, HalfFlag::F32)
        && matches!(
            op,
            BinaryOp::Add | BinaryOp::Mul | BinaryOp::Sub | BinaryOp::Div
        );
    if use_arena_off {
        // Task #50: arena base + byte offsets for tensors past 4 GB.
        enc.set_buffer(0, Some(buffer), 0);
        let lhs_u64 = lhs as u64;
        let rhs_u64 = rhs as u64;
        let dst_u64 = dst as u64;
        enc.set_bytes(1, 8, &lhs_u64 as *const u64 as *const _);
        enc.set_bytes(2, 8, &rhs_u64 as *const u64 as *const _);
        enc.set_bytes(3, 8, &dst_u64 as *const u64 as *const _);
        enc.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &dispatch_len as *const u32 as *const _,
        );
    } else {
        enc.set_buffer(0, Some(buffer), lhs as u64);
        enc.set_buffer(1, Some(buffer), rhs as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &dispatch_len as *const u32 as *const _,
        );
        // `elem_binop` also needs the opcode (Mod=7 … Shr=12).
        if !op.region_fusable() {
            let op_id: u32 = match op {
                BinaryOp::Mod => 7,
                BinaryOp::BitAnd => 8,
                BinaryOp::BitOr => 9,
                BinaryOp::BitXor => 10,
                BinaryOp::Shl => 11,
                BinaryOp::Shr => 12,
                BinaryOp::Atan2 => 13,
                _ => unreachable!(),
            };
            enc.set_bytes(4, 4, &op_id as *const u32 as *const _);
        }
    }
    let tg_w = pipeline.thread_execution_width().min(dispatch_len as u64);
    let grid = crate::mtl::MTLSize {
        width: dispatch_len as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_copy(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    if matches!(dt, HalfFlag::F32) && len.is_multiple_of(4) && len >= 4 {
        let len4 = len / 4;
        enc.set_compute_pipeline_state(&k.copy4);
        enc.set_buffer(0, Some(buffer), 0);
        let src_u64 = src as u64;
        let dst_u64 = dst as u64;
        enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
        enc.set_bytes(2, 8, &dst_u64 as *const u64 as *const _);
        enc.set_bytes(3, 4, &len4 as *const u32 as *const _);
        let tg_w = k.copy4.thread_execution_width().min(len4 as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len4 as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    // copy_f32 moves 4 bytes per dispatch slot. For f16, two f16 values
    // pack into one f32 slot, so we halve the dispatch count and reuse
    // the same kernel. Assumes even len (Nomic shapes always are).
    let dispatch_len = match dt {
        HalfFlag::F32 => len,
        HalfFlag::F16 => len.div_ceil(2),
    };
    enc.set_compute_pipeline_state(&k.copy_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &dst_u64 as *const u64 as *const _);
    enc.set_bytes(3, 4, &dispatch_len as *const u32 as *const _);
    let tg_w = k.copy_f32.thread_execution_width().min(dispatch_len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: dispatch_len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gather(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    table_buf: &crate::mtl::Buffer,
    table: usize,
    idx_buf: &crate::mtl::Buffer,
    idx: usize,
    dst_buf: &crate::mtl::Buffer,
    dst: usize,
    num_idx: u32,
    trailing: u32,
    dt: crate::thunk::HalfFlag,
    idx_dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match (dt, idx_dt) {
        (HalfFlag::F32, _) => &k.gather_axis0,
        (HalfFlag::F16, HalfFlag::F16) => &k.gather_axis0_h,
        (HalfFlag::F16, HalfFlag::F32) => &k.gather_axis0_h_fidx,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(table_buf), table as u64);
    enc.set_buffer(1, Some(idx_buf), idx as u64);
    enc.set_buffer(2, Some(dst_buf), dst as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &num_idx as *const u32 as *const _,
    );
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &trailing as *const u32 as *const _,
    );
    let grid = crate::mtl::MTLSize {
        width: trailing as u64,
        height: num_idx as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 16.min(trailing as u64),
        height: 16.min(num_idx as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct NarrowSegGpu {
    // u64 for the same reason as ConcatSegGpu — task #50: ≥4 GB Q4 models
    // have activation byte offsets that exceed u32.
    pub(crate) dst: u64,
    pub(crate) start: u32,
    pub(crate) len: u32,
}

pub(crate) struct PendingNarrowBatch {
    pub(crate) src: usize,
    pub(crate) outer: u32,
    pub(crate) src_axis: u32,
    pub(crate) dt: crate::thunk::HalfFlag,
    pub(crate) segments: Vec<(usize, u32, u32)>,
}

pub(crate) const NARROW_BATCH_MAX: usize = 64;

pub(crate) fn metal_narrow_batch_enabled() -> bool {
    !rlx_ir::env::flag("RLX_METAL_NARROW_BATCH")
}

pub(crate) fn narrow_segments_partition(src_axis: u32, segments: &[(u32, u32)]) -> bool {
    let mut sorted = segments.to_vec();
    sorted.sort_by_key(|(s, _)| *s);
    let mut end = 0u32;
    for (start, len) in sorted {
        if start != end {
            return false;
        }
        end = end.saturating_add(len);
    }
    end == src_axis
}

pub(crate) fn flush_pending_narrow_batch(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    batch: &mut Option<PendingNarrowBatch>,
) {
    let Some(b) = batch.take() else {
        return;
    };
    if b.segments.is_empty() {
        return;
    }
    if b.segments.len() == 1 {
        let (dst, start, len) = b.segments[0];
        encode_narrow(
            enc, k, buffer, b.src, dst, b.outer, b.src_axis, start, len, b.dt,
        );
        return;
    }
    let meta: Vec<(u32, u32)> = b
        .segments
        .iter()
        .map(|(_, start, len)| (*start, *len))
        .collect();
    if narrow_segments_partition(b.src_axis, &meta) {
        encode_split_lastax(enc, k, buffer, &b);
    } else {
        for (dst, start, len) in b.segments {
            encode_narrow(
                enc, k, buffer, b.src, dst, b.outer, b.src_axis, start, len, b.dt,
            );
        }
    }
}

pub(crate) fn try_queue_narrow_batch(
    batch: &mut Option<PendingNarrowBatch>,
    src: usize,
    dst: usize,
    outer: u32,
    src_axis: u32,
    start: u32,
    len: u32,
    dt: crate::thunk::HalfFlag,
) -> bool {
    if !metal_narrow_batch_enabled() || outer == 0 {
        return false;
    }
    if !matches!(dt, crate::thunk::HalfFlag::F32) {
        return false;
    }
    match batch {
        None => {
            *batch = Some(PendingNarrowBatch {
                src,
                outer,
                src_axis,
                dt,
                segments: vec![(dst, start, len)],
            });
            true
        }
        Some(b) if b.src == src && b.outer == outer && b.src_axis == src_axis && b.dt == dt => {
            if b.segments.len() >= NARROW_BATCH_MAX {
                return false;
            }
            let mut meta: Vec<(u32, u32)> = b.segments.iter().map(|(_, s, l)| (*s, *l)).collect();
            meta.push((start, len));
            if !narrow_segments_partition(b.src_axis, &meta) {
                return false;
            }
            b.segments.push((dst, start, len));
            true
        }
        Some(_) => false,
    }
}

pub(crate) fn encode_split_lastax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    batch: &PendingNarrowBatch,
) {
    use crate::thunk::HalfFlag;
    debug_assert!(batch.segments.len() >= 2);
    let all_segs: Vec<NarrowSegGpu> = batch
        .segments
        .iter()
        .map(|(dst, start, len)| NarrowSegGpu {
            dst: *dst as u64,
            start: *start,
            len: *len,
        })
        .collect();

    // `setBytes` takes at most 4 KiB on Apple GPUs, and the driver *aborts the
    // process* when handed more — `AGX::ComputeContext::setBytes` calls
    // `abort()`, so there is nothing to catch and no diagnostic. At 16 bytes per
    // `NarrowSegGpu` that is 256 segments; `rlx-braindyn` batches more and took
    // the whole backend sweep down with it. Each segment writes its own `dst`
    // and reads a disjoint slice of `src`, so the batch splits cleanly: encode
    // one dispatch per chunk.
    const MTL_SET_BYTES_MAX: usize = 4096;
    let max_segs = MTL_SET_BYTES_MAX / std::mem::size_of::<NarrowSegGpu>();
    for segs in all_segs.chunks(max_segs) {
        let num_seg = segs.len() as u32;
        let max_len = segs.iter().map(|s| s.len).max().unwrap_or(0);
        let use_vec4 = batch.src_axis.is_multiple_of(4)
            && segs
                .iter()
                .all(|s| (s.start % 4) == 0 && (s.len % 4) == 0 && s.len >= 4);
        if use_vec4 {
            let src_axis4 = batch.src_axis / 4;
            let max_len4 = max_len / 4;
            enc.set_compute_pipeline_state(&k.split_lastax4);
            // Bind to arena base + pass src byte offset (task #50).
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &batch.outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
            enc.set_bytes(
                5,
                std::mem::size_of_val(segs) as u64,
                segs.as_ptr() as *const _,
            );
            let src_u64 = batch.src as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: max_len4 as u64,
                height: batch.outer as u64,
                depth: num_seg as u64,
            };
            // Task #50: cap total threads per threadgroup at 1024.
            let tg_depth = (1024u64 / (64 * 4)).min(num_seg as u64).max(1);
            let tg = crate::mtl::MTLSize {
                width: 64.min(max_len4 as u64),
                height: 4.min(batch.outer as u64),
                depth: tg_depth,
            };
            enc.dispatch_threads(grid, tg);
        } else {
            enc.set_compute_pipeline_state(&k.split_lastax);
            // Bind to arena base + pass src byte offset (task #50).
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &batch.outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &batch.src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
            enc.set_bytes(
                5,
                std::mem::size_of_val(segs) as u64,
                segs.as_ptr() as *const _,
            );
            let src_u64 = batch.src as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: max_len as u64,
                height: batch.outer as u64,
                depth: num_seg as u64,
            };
            let tg_depth = (1024u64 / (32 * 8)).min(num_seg as u64).max(1);
            let tg = crate::mtl::MTLSize {
                width: 32.min(max_len as u64),
                height: 8.min(batch.outer as u64),
                depth: tg_depth,
            };
            enc.dispatch_threads(grid, tg);
        }
    }
    let _ = HalfFlag::F32;
}

pub(crate) fn encode_narrow(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    src_axis: u32,
    start: u32,
    len: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    match dt {
        HalfFlag::F32
            if start.is_multiple_of(4)
                && src_axis.is_multiple_of(4)
                && len.is_multiple_of(4)
                && len >= 4 =>
        {
            let src_axis4 = src_axis / 4;
            let start4 = start / 4;
            let len4 = len / 4;
            enc.set_compute_pipeline_state(&k.narrow_lastax4);
            // Task #50: bind to arena base + pass byte offsets as ulong.
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &start4 as *const u32 as *const _);
            enc.set_bytes(5, 4, &len4 as *const u32 as *const _);
            let src_u64 = src as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: len4 as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(len4 as u64),
                height: 4.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        HalfFlag::F32 => {
            enc.set_compute_pipeline_state(&k.narrow_lastax);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &start as *const u32 as *const _);
            enc.set_bytes(5, 4, &len as *const u32 as *const _);
            let src_u64 = src as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: len as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(len as u64),
                height: 8.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        HalfFlag::F16 => {
            enc.set_compute_pipeline_state(&k.narrow_lastax_h);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &start as *const u32 as *const _);
            enc.set_bytes(5, 4, &len as *const u32 as *const _);
            let src_u64 = src as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: len as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 32.min(len as u64),
                height: 8.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
    }
}

pub(crate) fn encode_fused_residual_ln(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    res: usize,
    g: usize,
    b: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.fused_residual_ln,
        HalfFlag::F16 => &k.fused_residual_ln_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), res as u64);
    enc.set_buffer(2, Some(buffer), g as u64);
    enc.set_buffer(3, Some(buffer), b as u64);
    enc.set_buffer(4, Some(buffer), out as u64);
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    let tg_count = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

pub(crate) fn encode_fused_residual_rms_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    res: usize,
    g: usize,
    b: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
    sum_out: usize,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.fused_residual_rms_norm,
        HalfFlag::F16 => &k.fused_residual_rms_norm_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    // Task #50: arena base + byte offsets (large set_buffer offsets drop writes).
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    let res_u = res as u64;
    let g_u = g as u64;
    let b_u = b as u64;
    let out_u = out as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &res_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &g_u as *const u64 as *const _);
    enc.set_bytes(4, 8, &b_u as *const u64 as *const _);
    enc.set_bytes(5, 8, &out_u as *const u64 as *const _);
    // Dual output (f32 kernel only): the pre-norm sum for the skip stream.
    if matches!(dt, HalfFlag::F32) {
        let sum_u = sum_out as u64;
        enc.set_bytes(8, 8, &sum_u as *const u64 as *const _);
    }
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    let tg_count = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

/// Choose the flash-decode partition count `P` for an m=1 decode attention:
/// enough `heads*P` threadgroups to fill the GPU, but ≥32 keys/partition so
/// each partition does real work. `RLX_METAL_SDPA_FLASH_P` overrides.
pub(crate) fn sdpa_flash_partitions(batch: u32, heads: u32, kv_seq: u32) -> u32 {
    sdpa_flash_partitions_tuned(batch, heads, kv_seq, 128, 32, 1)
}

/// Tile-aware partition chooser for m=1 flash decode. `tile_n` tunes
/// occupancy target (threadgroups in flight), `tile_k` tunes desired keys per
/// partition (granularity of KV slicing).
pub(crate) fn sdpa_flash_partitions_tuned(
    batch: u32,
    heads: u32,
    kv_seq: u32,
    tile_n: u32,
    tile_k: u32,
    pad_kv: u32,
) -> u32 {
    if let Some(p) = crate::runtime_config().sdpa_flash_partitions {
        return p.max(1);
    }
    let bh = (batch * heads).max(1);
    // ~128 threadgroups fills the M4 Pro; past that the combine + redundant-Q
    // overhead outweighs the occupancy gain (measured P-sweep @4k ctx: P=8→13.0,
    // P=16→12.3, P=32→11.6 tok/s at 16 heads).
    let target_tg = 128u32.max(tile_n.clamp(32, 1024));
    let by_occupancy = target_tg.div_ceil(bh).max(1);
    // ≥64 keys/partition — measured sweet spot for m=1 decode (M4 Pro): at ~256
    // ctx, P=4 (64 keys/part) beats P=8 (32/part → combine overhead ≈ base
    // kernel) and P=2; attention 6.4→3.75ms. Fewer, fatter partitions keep the
    // combine cheap while still filling the GPU; occupancy still caps P at long ctx.
    let keys_per_part = tile_k.clamp(64, 1024);
    let padded_kv = kv_seq.div_ceil(pad_kv.max(1)) * pad_kv.max(1);
    let by_keys = (padded_kv / keys_per_part).max(1);
    by_occupancy.min(by_keys).clamp(1, 64)
}

/// Flash-decoding (split-KV) SDPA for m=1 decode: `batch*heads*n_part`
/// threadgroups each attend one KV slice and write a partial online-softmax
/// state to `scratch`; `sdpa_decode_m1_combine` then merges the partials into
/// OUT. Raises the decode-attention threadgroup count from `batch*heads` (≈16)
/// to `batch*heads*n_part`, fixing the occupancy starvation. Numerically equal
/// to `sdpa_decode_m1` (same online-softmax math, just partitioned).
///
/// `scratch` must hold ≥ `batch*heads*n_part*(2+128)` floats. Requires
/// head_dim ≤ 128 and v_head_dim ≤ 128 (per-thread register accumulators).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa_flash_decode(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: &crate::mtl::Buffer,
    n_part: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    let kv_heads = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    let v_head_dim = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    let kv_v_pack: u64 = (kv_heads as u64) | ((v_head_dim as u64) << 32);
    let offs_pack: [u64; 6] = [
        q as u64,
        k_off as u64,
        v as u64,
        mask as u64,
        out as u64,
        kv_v_pack,
    ];
    let u4 = std::mem::size_of::<u32>() as u64;
    let f4 = std::mem::size_of::<f32>() as u64;

    // ── Pass 1: partials ────────────────────────────────────────────────
    // Head-dim-split variant (OPT-IN: RLX_METAL_SDPA_HDSPLIT=1) when D and vdh
    // are multiples of 32: 8 regs/thread vs 256, coalesced K/V, no cross-lane o
    // reduce. Token-identical, but MEASURED NEUTRAL on qwen3-0.6B decode — flash
    // already yields 64-128 tgs, so occupancy isn't register-limited here, and
    // it adds a per-key simd_sum. Kept for few-head / low-P models where the tg
    // count IS register-bound. Default = the proven KV-split kernel.
    // head_dim > 128 (e.g. qwen3.5-0.8B: 256) cannot use the KV-split kernels —
    // their q_reg[128]/o_acc[128] register arrays overflow. The head-dim-split
    // kernel keeps only head_dim/32 dims per lane, so a 256-wide variant fits in
    // 8 regs/thread. For 256 we FORCE hd-split (not opt-in); the gate guarantees
    // f32 KV (no f16kv-256 variant), head_dim%32==0, v_head_dim%32==0.
    let hd256 = head_dim > 128;
    let hd_split = head_dim.is_multiple_of(32)
        && v_head_dim.is_multiple_of(32)
        && (hd256 || rlx_ir::env::var("RLX_METAL_SDPA_HDSPLIT").as_deref() == Some("1"));
    let partial = match (hd_split, hd256, kv_f16) {
        (true, true, true) => &k.sdpa_decode_m1_partial_hd_256_f16kv,
        (true, true, false) => &k.sdpa_decode_m1_partial_hd_256,
        (true, false, true) => &k.sdpa_decode_m1_partial_hd_f16kv,
        (true, false, false) => &k.sdpa_decode_m1_partial_hd,
        (false, _, true) => &k.sdpa_decode_m1_partial_f16kv,
        (false, _, false) => &k.sdpa_decode_m1_partial,
    };
    enc.set_compute_pipeline_state(partial);
    for i in 0..5u64 {
        enc.set_buffer(i, Some(buffer), 0);
    }
    enc.set_bytes(5, u4, &batch as *const u32 as *const _);
    enc.set_bytes(6, u4, &heads as *const u32 as *const _);
    enc.set_bytes(7, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(8, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(9, u4, &mask_kind as *const u32 as *const _);
    enc.set_bytes(10, u4, &kv_seq as *const u32 as *const _);
    enc.set_bytes(11, u4, &kv_stride as *const u32 as *const _);
    enc.set_bytes(12, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(13, u4, &window as *const u32 as *const _);
    enc.set_bytes(14, f4, &score_scale as *const f32 as *const _);
    enc.set_bytes(15, f4, &attn_logit_softcap as *const f32 as *const _);
    enc.set_bytes(
        16,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    enc.set_buffer(17, Some(scratch), 0);
    enc.set_bytes(18, u4, &n_part as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64) * (n_part as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    // ── Pass 2: combine (reads scratch written above; Serial-ordered) ────
    // Must match the partial's per-partition SLOT stride (2 + MAX_DH).
    let combine = if hd256 {
        &k.sdpa_decode_m1_combine_256
    } else {
        &k.sdpa_decode_m1_combine
    };
    enc.set_compute_pipeline_state(combine);
    enc.set_buffer(0, Some(scratch), 0);
    enc.set_buffer(1, Some(buffer), 0);
    enc.set_bytes(2, u4, &batch as *const u32 as *const _);
    enc.set_bytes(3, u4, &heads as *const u32 as *const _);
    enc.set_bytes(4, u4, &n_part as *const u32 as *const _);
    enc.set_bytes(5, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(6, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(7, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(
        8,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    let combine_cap = if hd256 { 256 } else { 128 };
    let combine_threads = (v_head_dim.max(1) as u64).min(combine_cap);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: combine_threads,
            height: 1,
            depth: 1,
        },
    );
}

/// W8A8 flash-decode: quantize the KV cache to int8 (into `i8scratch`), then run
/// the int8 Q·K integer-dot partial + the SHARED f32 combine. Same math/shape as
/// `encode_sdpa_flash_decode` but the score dot is integer (int8×int8→int32).
/// `i8scratch` holds, in order (each 256-B aligned): int8 K, int8 V, f32 K-scales,
/// f32 V-scales. The Serial encoder guarantees quantize → partial → combine order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa_flash_decode_w8a8(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: &crate::mtl::Buffer,
    i8scratch: &crate::mtl::Buffer,
    n_part: u32,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    let kv_heads = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    let v_head_dim = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    let kv_v_pack: u64 = (kv_heads as u64) | ((v_head_dim as u64) << 32);
    let offs_pack: [u64; 6] = [
        q as u64,
        k_off as u64,
        v as u64,
        mask as u64,
        out as u64,
        kv_v_pack,
    ];
    let u4 = std::mem::size_of::<u32>() as u64;
    let f4 = std::mem::size_of::<f32>() as u64;

    // Scaling / V-source modes (env-gated probes). blk=1: per-32-block scales;
    // v_i8=0 (RLX_METAL_W8A8_VMODE=f32): exact f32 V from arena (isolates K error).
    let blk: u32 = if rlx_ir::env::flag("RLX_METAL_W8A8_BLOCK") {
        1
    } else {
        0
    };
    let v_i8: u32 = if rlx_ir::env::var("RLX_METAL_W8A8_VMODE").as_deref() == Some("f32") {
        0
    } else {
        1
    };
    let nbk = if blk != 0 { head_dim as u64 / 32 } else { 1 };

    // int8-scratch section offsets (each 256-B aligned for set_buffer). Scales are
    // nbk/nbv per row (per-32-block when blk=1, else 1 per row).
    let align256 = |x: u64| (x + 255) & !255u64;
    let nrows = (batch as u64) * (kv_heads as u64) * (kv_seq as u64);
    let i8k_off: u64 = 0;
    let i8v_off = align256(nrows * head_dim as u64);
    let ksc_off = align256(i8v_off + nrows * v_head_dim as u64);
    let vsc_off = align256(ksc_off + nrows * nbk * f4);

    // Incremental-quantize TIMING probe: RLX_METAL_W8A8_INCR=<tokens> dispatches
    // the quantize over only the last <tokens> rows instead of the whole cache —
    // GPU op timing is value-independent, so the tps is FAITHFUL to a real
    // persistent-int8-cache + incremental-append design (tokens are wrong, timing
    // is not). Answers "does incremental flip W8A8 positive" without the full
    // (RoPE-timing/prefill-seed/bucket-transition) cache-lifecycle integration.
    let incr_tokens: u64 = rlx_ir::env::var("RLX_METAL_W8A8_INCR")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let quant_rows = if incr_tokens > 0 {
        (incr_tokens * kv_heads as u64 * batch as u64).min(nrows)
    } else {
        nrows
    };

    // ── Pass 0: quantize K (and V unless v_i8==0) into the int8 scratch ──
    let quant = if kv_f16 {
        &k.kv_quant_i8_f16
    } else {
        &k.kv_quant_i8
    };
    let quant_kv = |src_off: usize, i8_off: u64, sc_off: u64, dh: u32| {
        enc.set_compute_pipeline_state(quant);
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(i8scratch), i8_off);
        enc.set_buffer(2, Some(i8scratch), sc_off);
        let src = src_off as u64;
        enc.set_bytes(
            3,
            std::mem::size_of::<u64>() as u64,
            &src as *const u64 as *const _,
        );
        let nrows32 = nrows as u32;
        enc.set_bytes(4, u4, &nrows32 as *const u32 as *const _);
        enc.set_bytes(5, u4, &dh as *const u32 as *const _);
        enc.set_bytes(6, u4, &bhsd as *const u32 as *const _);
        enc.set_bytes(7, u4, &kv_heads as *const u32 as *const _);
        enc.set_bytes(8, u4, &kv_seq as *const u32 as *const _);
        enc.set_bytes(9, u4, &kv_stride as *const u32 as *const _);
        enc.set_bytes(10, u4, &blk as *const u32 as *const _);
        let tg = 64u64;
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: quant_rows.div_ceil(tg),
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
    };
    quant_kv(k_off, i8k_off, ksc_off, head_dim);
    if v_i8 != 0 {
        quant_kv(v, i8v_off, vsc_off, v_head_dim);
    }

    // ── Pass 1: W8A8 partials (int8 Q·K integer dot) ────────────────────
    enc.set_compute_pipeline_state(&k.sdpa_decode_m1_partial_w8a8);
    enc.set_buffer(0, Some(buffer), 0); // Q (arena)
    enc.set_buffer(1, Some(i8scratch), i8k_off);
    enc.set_buffer(2, Some(i8scratch), i8v_off);
    enc.set_buffer(3, Some(buffer), 0); // mask (arena)
    enc.set_buffer(4, Some(i8scratch), ksc_off);
    enc.set_buffer(5, Some(i8scratch), vsc_off);
    enc.set_bytes(6, u4, &batch as *const u32 as *const _);
    enc.set_bytes(7, u4, &heads as *const u32 as *const _);
    enc.set_bytes(8, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(9, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(10, u4, &mask_kind as *const u32 as *const _);
    enc.set_bytes(11, u4, &kv_seq as *const u32 as *const _);
    enc.set_bytes(12, u4, &kv_stride as *const u32 as *const _);
    enc.set_bytes(13, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(14, u4, &window as *const u32 as *const _);
    enc.set_bytes(15, f4, &score_scale as *const f32 as *const _);
    enc.set_bytes(16, f4, &attn_logit_softcap as *const f32 as *const _);
    enc.set_bytes(
        17,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    enc.set_buffer(18, Some(scratch), 0);
    // q_i8: 1 = int8 Q integer dot (W8A8); 0 (RLX_METAL_W8A8_QMODE=f32) = f32 Q ·
    // dequant int8 K. Packed with n_part + v_i8 + blk into one slot (buffer 19) —
    // Metal aliases separate set_bytes past index 16.
    let q_i8: u32 = if rlx_ir::env::var("RLX_METAL_W8A8_QMODE").as_deref() == Some("f32") {
        0
    } else {
        1
    };
    // k_i8=0 (RLX_METAL_W8A8_KMODE=f32): exact K from arena — diagnostic isolation.
    let k_i8: u32 = if rlx_ir::env::var("RLX_METAL_W8A8_KMODE").as_deref() == Some("f32") {
        0
    } else {
        1
    };
    let packed19: u32 =
        (n_part & 0xFFFF) | (q_i8 << 16) | (v_i8 << 17) | (blk << 18) | (k_i8 << 19);
    enc.set_bytes(19, u4, &packed19 as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64) * (n_part as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    // ── Pass 2: combine (shared with the f32 flash path) ────────────────
    enc.set_compute_pipeline_state(&k.sdpa_decode_m1_combine);
    enc.set_buffer(0, Some(scratch), 0);
    enc.set_buffer(1, Some(buffer), 0);
    enc.set_bytes(2, u4, &batch as *const u32 as *const _);
    enc.set_bytes(3, u4, &heads as *const u32 as *const _);
    enc.set_bytes(4, u4, &n_part as *const u32 as *const _);
    enc.set_bytes(5, u4, &head_dim as *const u32 as *const _);
    enc.set_bytes(6, u4, &seq_stride as *const u32 as *const _);
    enc.set_bytes(7, u4, &bhsd as *const u32 as *const _);
    enc.set_bytes(
        8,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    let combine_threads = (v_head_dim.max(1) as u64).min(128);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (batch as u64) * (heads as u64),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: combine_threads,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sdpa(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    mask: usize,
    out: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    v_head_dim: u32,
    dt: crate::thunk::HalfFlag,
    seq_stride: u32,
    mask_kind: u32,
    window: u32,
    kv_seq: u32,
    kv_stride: u32,
    bhsd: u32,
    score_scale: f32,
    attn_logit_softcap: f32,
    kv_f16: bool,
) {
    // The kernels read these as constants right after `window`. Sentinel
    // `0.0` keeps the existing default (`1/sqrt(head_dim)`, no softcap).
    // Honour caller's score_scale (Gemma 4 sets 1.0); pass 0.0 (sentinel)
    // so the kernel computes the default itself. This matches the
    // historical MSL behaviour where `score_scale` was nonexistent.
    let kernel_score_scale: f32 = score_scale;
    let kernel_softcap: f32 = attn_logit_softcap;
    let kv_heads = if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        heads
    } else {
        kv_heads
    };
    // V/output per-head width (== head_dim for symmetric SDPA). Packed into the
    // high 32 bits of the SdpaOffsets kv_heads slot so no extra arg-table slot
    // is needed (the Metal arg-table aliases individual set_bytes past index 16).
    let v_head_dim = if v_head_dim == 0 {
        head_dim
    } else {
        v_head_dim
    };
    let kv_v_pack: u64 = (kv_heads as u64) | ((v_head_dim as u64) << 32);
    use crate::thunk::HalfFlag;
    // The two-pass `sdpa` / `sdpa_h` kernels store an [seq, seq] scores
    // matrix in threadgroup memory (`scores[64*64]`); they're correct
    // only for self-attention prefill where Lq == Lk and seq ≤ 64.
    // For longer sequences (e.g. NomicVision's seq=257
    // = 256 patches + 1 CLS) we route to `sdpa_long`, an online-softmax
    // FA-v1 variant that's O(D) memory per query row and scales to any
    // seq length. Also route decode steps (Lq=1, Lk=past+1) through
    // `sdpa_long` — the rectangular `sdpa` TG scores buffer is sized for
    // self-attention prefill; bucketed decode must use the online kernel.
    // F16 input/output isn't supported by sdpa_long yet —
    // that path falls through and would hit the seq-64 ceiling; today
    // no f16-tagged graph hits seq>64 in production.
    if matches!(dt, HalfFlag::F32) && (seq > 64 || kv_seq > 64 || kv_seq != seq) {
        // Pick between the scalar online-softmax (`sdpa_long`) and the
        // tile-based flash-attention (`sdpa_fa_f32`). FA amortizes K/V
        // reads across an 8-query tile via threadgroup memory, so it
        // wins over `sdpa_long` (~35% faster) when Lk dominates. It
        // still lags MPSGraph's batched matmul decomp for SAM3 image
        // CA (Lq=201, Lk=5184, dh=16) because MPSGraph uses
        // simdgroup_float8x8 internally; opt-in via `RLX_METAL_FA=1`
        // for benchmarking until the kernel is upgraded to use
        // simdgroup matrix primitives.
        // sdpa_fa_f32 is symmetric-only (no v_head_dim path); asymmetric MLA
        // (head_dim=192) can't reach it anyway (head_dim<=32 gate).
        let use_fa = kv_seq >= 256
            && head_dim <= 32
            && v_head_dim == head_dim
            && rlx_ir::env::flag("RLX_METAL_FA");
        // The one-query kernels read an additive bias (mask kind 3) as
        // `[B, H, 1, Lk]`. They once had no bias branch and attended to every
        // key; `sdpa_long`, the fallback that applied it, ran one thread per
        // head and cost ~50 ms per call at Lk = 2048.
        let use_decode_m1 = seq == 1
            && kv_seq != seq
            && head_dim <= 512
            && rlx_ir::env::var("RLX_METAL_SDPA_DECODE_M1").as_deref() != Some("0");
        // New prefill parallelizations (opt-in A/B). Both share sdpa_long's arg
        // layout (SdpaOffsets @ buffer 17); only the grid/threadgroup shape and
        // pipeline differ. Gated to Lq>1 (prefill) so decode still uses decode_m1.
        let use_mma = seq > 1
            && head_dim <= 64
            && v_head_dim <= 64
            && head_dim.is_multiple_of(8)
            && v_head_dim % 8 == 0
            && rlx_ir::env::flag("RLX_METAL_SDPA_MMA");
        let use_fa2 = seq > 1
            && !use_mma
            && head_dim <= 64
            && v_head_dim <= 64
            && rlx_ir::env::flag("RLX_METAL_SDPA_FA2");
        let use_splitk = seq > 1
            && !use_fa2
            && !use_mma
            && head_dim <= 128
            && v_head_dim <= 128
            && rlx_ir::env::flag("RLX_METAL_SDPA_SPLITK");
        // Tiled flash-attention prefill (fixes O(seq²) sdpa_long at head_dim=128).
        // Default for multi-row F32 prefill; the K/V tile is staged to tg memory
        // (≈Br× less DRAM than sdpa_long). Handles causal / padding / sliding /
        // additive bias / no mask (a speculative check's bias ran 25× slower in
        // sdpa_long, one thread per head). Off with RLX_METAL_PREFILL_FA=0.
        // FlashAttention-2-style prefill (`sdpa_prefill_fa2_d{64,128}`): 32 query
        // rows per threadgroup with Q and O in simdgroup-matrix registers. 3-6×
        // the scalar/MMA `sdpa_prefill_fa` at head_dim 128 over long sequences;
        // same masks and layouts. Symmetric head_dim 64 or 128 only; short
        // queries keep the 8-row kernel. Off with RLX_METAL_PREFILL_FA2=0.
        let use_prefill_fa2 = seq >= 16
            && !use_mma
            && !use_fa2
            && !use_splitk
            && !use_fa
            && matches!(dt, HalfFlag::F32)
            && (head_dim == 128
                || head_dim == 64
                // head_dim 80 and 96 have only `sdpa_prefill_fa2m`.
                || (matches!(head_dim, 80 | 96)
                    && rlx_ir::env::var("RLX_METAL_PREFILL_FA2M").as_deref() != Some("0")))
            && (v_head_dim == 0 || v_head_dim == head_dim)
            // float4 row loads/stores: every operand 16-byte aligned.
            && [q, k_off, v, out].iter().all(|o| o % 16 == 0)
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA2").as_deref() != Some("0");
        // `sdpa_prefill_fa3_d64`: the head_dim-64 FA2 kernel with K and V in
        // separate tiles (two barriers per key step instead of four), exp2
        // softmax, per-key mask. Opt-in while it is measured.
        let fa3_mode = rlx_ir::env::var("RLX_METAL_PREFILL_FA3");
        let use_prefill_fa3 = use_prefill_fa2
            && head_dim == 64
            && matches!(fa3_mode.as_deref(), Some("1") | Some("64"));
        // `=64`: 64 query rows per threadgroup (8 simdgroups).
        let fa3_rows: u32 = if fa3_mode.as_deref() == Some("64") {
            64
        } else {
            32
        };
        // head_dim 128 runs `sdpa_prefill_fa2m` (MLX's f32 layout: Q staged
        // once, 16-key tiles, scores and probabilities in registers, unrolled
        // fragment loops), 1.4-1.5x `sdpa_prefill_fa2w`; RLX_METAL_PREFILL_FA2M=0
        // runs `sdpa_prefill_fa2w` (FA2 with Q and O in registers and 4 or 8
        // simdgroups sharing each staged K/V tile, 2-2.8x FA2; 8 simdgroups
        // from 256 query rows). RLX_METAL_PREFILL_FA2W=0 runs FA2 at head_dim
        // 128. head_dim 64 also runs `sdpa_prefill_fa2m` (1.5-1.7x FA2, which
        // RLX_METAL_PREFILL_FA2M=0 restores there), and so do 80 and 96, which
        // otherwise run the 8-row `sdpa_prefill_fa`.
        let fa2_wide = use_prefill_fa2
            && !use_prefill_fa3
            && head_dim == 128
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA2W").as_deref() != Some("0");
        let fa2m_mode = rlx_ir::env::var("RLX_METAL_PREFILL_FA2M");
        let fa2m = (fa2_wide && fa2m_mode.as_deref() != Some("0"))
            || (use_prefill_fa2
                && !use_prefill_fa3
                && matches!(head_dim, 64 | 80 | 96)
                && fa2m_mode.as_deref() != Some("0"));
        let prefill_fa2w_sg: u32 = match (fa2_wide && !fa2m, seq >= 256) {
            (false, _) => 0,
            (true, true) => 8,
            (true, false) => 4,
        };
        let use_prefill_fa = seq > 1
            && !use_prefill_fa2
            && !use_mma
            && !use_fa2
            && !use_splitk
            && !use_fa
            && matches!(dt, HalfFlag::F32)
            && head_dim <= 128
            && v_head_dim <= 128
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA").as_deref() != Some("0");
        // simdgroup-MMA variant (score/PV matmuls on the Apple tensor units).
        // Opt-in (RLX_METAL_PREFILL_FA_MMA=1): measured a WASH vs the scalar FA
        // at head_dim=128 — the kernel is barrier/softmax-bound, not matmul-bound,
        // so the tensor units have nothing to bite on. Kept for other shapes/HW.
        let use_prefill_fa_mma = use_prefill_fa
            && head_dim.is_multiple_of(8)
            && v_head_dim.is_multiple_of(8)
            && rlx_ir::env::var("RLX_METAL_PREFILL_FA_MMA").as_deref() == Some("1");
        // head_dim=256 prefill (qwen3.5): none of the FA paths above apply
        // (head_dim>128), so it fell to `sdpa_long` at 1 thread/tg (single-threaded
        // per head → 55% of TTFT). Route it to the head-dim-split prefill kernel
        // (32 lanes each own head_dim/32 dims, per-key simd_sum). F32 only,
        // dims %32-aligned; off with RLX_METAL_PREFILL_HD256=0.
        // The kernel's per-lane registers hold head_dim/32 values, sized for
        // head_dim <= 512 (`MAX_DPL`); wider heads fall through to sdpa_long.
        let use_prefill_hd256 = seq > 1
            && head_dim > 128
            && head_dim <= 512
            && v_head_dim <= 512
            && head_dim.is_multiple_of(32)
            && v_head_dim.is_multiple_of(32)
            && matches!(dt, HalfFlag::F32)
            && rlx_ir::env::var("RLX_METAL_PREFILL_HD256").as_deref() != Some("0");
        let pipeline = if use_mma {
            &k.sdpa_mma
        } else if use_fa2 {
            &k.sdpa_fa2
        } else if use_splitk {
            &k.sdpa_splitk
        } else if use_fa {
            if seq > 1 {
                crate::prefill_stats::record_sdpa_prefill_fa();
            }
            &k.sdpa_fa_f32
        } else if use_prefill_fa2 {
            crate::prefill_stats::record_sdpa_prefill_fa();
            match prefill_fa2w_sg {
                _ if fa2m => {
                    let di = crate::kernels::FA2M_HEAD_DIMS
                        .iter()
                        .position(|&d| d == head_dim)
                        .expect("fa2m head_dim");
                    // Mask kinds 0-2 without a softcap have their own kernels.
                    let spec = match mask_kind {
                        0..=2 if kernel_softcap <= 0.0 => 1 + mask_kind as usize,
                        _ => 0,
                    };
                    &k.sdpa_prefill_fa2m[di][spec]
                }
                4 => &k.sdpa_prefill_fa2w4_d128,
                8 => &k.sdpa_prefill_fa2w8_d128,
                _ if head_dim == 128 => &k.sdpa_prefill_fa2_d128,
                _ if use_prefill_fa3 && fa3_rows == 64 => &k.sdpa_prefill_fa3_d64_q64,
                _ if use_prefill_fa3 => &k.sdpa_prefill_fa3_d64,
                _ => &k.sdpa_prefill_fa2_d64,
            }
        } else if use_prefill_fa {
            crate::prefill_stats::record_sdpa_prefill_fa();
            if use_prefill_fa_mma {
                &k.sdpa_prefill_fa_mma
            } else {
                &k.sdpa_prefill_fa
            }
        } else if use_prefill_hd256 {
            &k.sdpa_prefill_hd256
        } else if use_decode_m1 {
            // F16-resident KV cache: read K/V as half (f32 Q/accum/out).
            if kv_f16 {
                &k.sdpa_decode_m1_f16kv
            } else {
                &k.sdpa_decode_m1
            }
        } else if seq > 1 && rlx_ir::env::flag("RLX_METAL_SDPA_OCCPAD") {
            crate::prefill_stats::record_sdpa_long();
            // Occupancy probe: sdpa_long + 20 KB dummy tgMem (same work, lower occupancy).
            &k.sdpa_long_occpad
        } else {
            if seq > 1 {
                crate::prefill_stats::record_sdpa_long();
            }
            &k.sdpa_long
        };
        if rlx_ir::env::flag("RLX_METAL_ATTN_TRACE") {
            let chosen = [
                (use_mma, "sdpa_mma"),
                (use_fa2, "sdpa_fa2"),
                (use_splitk, "sdpa_splitk"),
                (use_fa, "sdpa_fa_f32"),
                (use_prefill_fa3, "sdpa_prefill_fa3_d64"),
                (fa2m, "sdpa_prefill_fa2m"),
                (prefill_fa2w_sg > 0, "sdpa_prefill_fa2w"),
                (use_prefill_fa2, "sdpa_prefill_fa2"),
                (use_prefill_fa, "sdpa_prefill_fa"),
                (use_prefill_hd256, "sdpa_prefill_hd256"),
                (use_decode_m1, "sdpa_decode_m1"),
            ]
            .iter()
            .find(|(on, _)| *on)
            .map_or("sdpa_long", |(_, n)| n);
            eprintln!(
                "[metal-attn] encode_sdpa kernel={chosen} seq={seq} kv_seq={kv_seq} head_dim={head_dim}"
            );
        }
        enc.set_compute_pipeline_state(pipeline);
        // Bind to arena base (offset 0) and pass byte offsets via inline
        // constants — large `set_buffer` offsets silently lose kernel writes
        // on M-series at offsets ≥ ~4 GB (task #50, same pattern as the
        // non-long `sdpa` path below).
        enc.set_buffer(0, Some(buffer), 0);
        enc.set_buffer(1, Some(buffer), 0);
        enc.set_buffer(2, Some(buffer), 0);
        enc.set_buffer(3, Some(buffer), 0);
        enc.set_buffer(4, Some(buffer), 0);
        enc.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &batch as *const u32 as *const _,
        );
        if use_decode_m1 {
            enc.set_bytes(
                6,
                std::mem::size_of::<u32>() as u64,
                &heads as *const u32 as *const _,
            );
            enc.set_bytes(
                7,
                std::mem::size_of::<u32>() as u64,
                &head_dim as *const u32 as *const _,
            );
            enc.set_bytes(
                8,
                std::mem::size_of::<u32>() as u64,
                &seq_stride as *const u32 as *const _,
            );
            enc.set_bytes(
                9,
                std::mem::size_of::<u32>() as u64,
                &mask_kind as *const u32 as *const _,
            );
            enc.set_bytes(
                10,
                std::mem::size_of::<u32>() as u64,
                &kv_seq as *const u32 as *const _,
            );
            enc.set_bytes(
                11,
                std::mem::size_of::<u32>() as u64,
                &kv_stride as *const u32 as *const _,
            );
            enc.set_bytes(
                12,
                std::mem::size_of::<u32>() as u64,
                &bhsd as *const u32 as *const _,
            );
            enc.set_bytes(
                13,
                std::mem::size_of::<u32>() as u64,
                &window as *const u32 as *const _,
            );
            enc.set_bytes(
                14,
                std::mem::size_of::<f32>() as u64,
                &kernel_score_scale as *const f32 as *const _,
            );
            enc.set_bytes(
                15,
                std::mem::size_of::<f32>() as u64,
                &kernel_softcap as *const f32 as *const _,
            );
            let long_offs_pack: [u64; 6] = [
                q as u64,
                k_off as u64,
                v as u64,
                mask as u64,
                out as u64,
                // slot 5: low 32b = kv_heads, high 32b = v_head_dim (SdpaOffsets)
                kv_v_pack,
            ];
            enc.set_bytes(
                16,
                (6 * std::mem::size_of::<u64>()) as u64,
                long_offs_pack.as_ptr() as *const _,
            );
            let n_tg = (batch as u64) * (heads as u64);
            // Split-K decode: 32 threads/head (see sdpa_decode_m1). Larger
            // head_dim falls back to tid==0 inside the kernel.
            let threads_per_tg: u64 = if head_dim <= 128 { 32 } else { 1 };
            let grid = crate::mtl::MTLSize {
                width: n_tg,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: threads_per_tg,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
            return;
        }
        // sdpa_long / FA path — also pass kv_heads at buffer 17.
        enc.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            &seq as *const u32 as *const _,
        );
        enc.set_bytes(
            7,
            std::mem::size_of::<u32>() as u64,
            &heads as *const u32 as *const _,
        );
        enc.set_bytes(
            8,
            std::mem::size_of::<u32>() as u64,
            &head_dim as *const u32 as *const _,
        );
        enc.set_bytes(
            9,
            std::mem::size_of::<u32>() as u64,
            &seq_stride as *const u32 as *const _,
        );
        enc.set_bytes(
            10,
            std::mem::size_of::<u32>() as u64,
            &mask_kind as *const u32 as *const _,
        );
        enc.set_bytes(
            11,
            std::mem::size_of::<u32>() as u64,
            &kv_seq as *const u32 as *const _,
        );
        enc.set_bytes(
            12,
            std::mem::size_of::<u32>() as u64,
            &kv_stride as *const u32 as *const _,
        );
        enc.set_bytes(
            13,
            std::mem::size_of::<u32>() as u64,
            &bhsd as *const u32 as *const _,
        );
        enc.set_bytes(
            14,
            std::mem::size_of::<u32>() as u64,
            &window as *const u32 as *const _,
        );
        enc.set_bytes(
            15,
            std::mem::size_of::<f32>() as u64,
            &kernel_score_scale as *const f32 as *const _,
        );
        enc.set_bytes(
            16,
            std::mem::size_of::<f32>() as u64,
            &kernel_softcap as *const f32 as *const _,
        );
        let long_offs_pack: [u64; 6] = [
            q as u64,
            k_off as u64,
            v as u64,
            mask as u64,
            out as u64,
            kv_v_pack,
        ];
        enc.set_bytes(
            17,
            (6 * std::mem::size_of::<u64>()) as u64,
            long_offs_pack.as_ptr() as *const _,
        );
        // GQA for long/FA is in SdpaOffsets.kv_heads (FA still indexes as MHA
        // until that kernel grows a kv_heads path — decode_m1 is the hot path).
        if use_fa2 || use_mma {
            // Br=8 query rows per threadgroup. grid = (q_tiles, H, B).
            // fa2 = 64 threads (thread-parallel matmul); mma = 32 (one simdgroup).
            const BR: u32 = 8;
            let q_tiles = seq.div_ceil(BR);
            let grid = crate::mtl::MTLSize {
                width: q_tiles as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: if use_mma { 32 } else { 64 },
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_splitk {
            // One SIMD group (32 threads) per (batch, head, query-row).
            let n_rows = (batch as u64) * (heads as u64) * (seq as u64);
            let grid = crate::mtl::MTLSize {
                width: n_rows,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_fa {
            const BR: u32 = 8;
            let q_tiles = seq.div_ceil(BR);
            let grid = crate::mtl::MTLSize {
                width: q_tiles as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_prefill_fa2 {
            // 32 query rows (4 simdgroups x 8) per threadgroup; FA3 at 64
            // rows uses 8 simdgroups.
            let rows = if use_prefill_fa3 {
                fa3_rows
            } else if fa2m {
                32
            } else if prefill_fa2w_sg > 0 {
                8 * prefill_fa2w_sg
            } else {
                32
            };
            let grid = crate::mtl::MTLSize {
                width: seq.div_ceil(rows) as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: (rows * 4) as u64,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_prefill_fa {
            // Br=8 query rows per threadgroup; grid = (q_tiles, heads, batch).
            // Scalar variant: 128 threads to stage the K/V tiles. MMA variant:
            // 32 threads (one simdgroup owns the tensor-unit matmuls).
            const BR: u32 = 8;
            let q_tiles = seq.div_ceil(BR);
            let grid = crate::mtl::MTLSize {
                width: q_tiles as u64,
                height: heads as u64,
                depth: batch as u64,
            };
            let tg = crate::mtl::MTLSize {
                width: 128, // 4 simdgroups: staging/scalar use all; MMA distributes
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else if use_prefill_hd256 {
            // One SIMD group (32 threads) per (batch, head, query row) —
            // head-dim-split flash for head_dim>128 (replaces sdpa_long's 1-thread
            // fallback). Same grid as the splitk decode path.
            let n_rows = (batch as u64) * (heads as u64) * (seq as u64);
            let grid = crate::mtl::MTLSize {
                width: n_rows,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            enc.dispatch_thread_groups(grid, tg);
        } else {
            let total = (batch as u64) * (heads as u64) * (seq as u64);
            let grid = crate::mtl::MTLSize {
                width: total,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(total).max(1),
                height: 1,
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        return;
    }
    // `sdpa_simd` = SIMD-group-parallel softmax variant of `sdpa` (same
    // dispatch: 32 threads/tg == 1 SIMD group). Opt-in for A/B while validated;
    // once proven it can become the default seq<=64 f32 path.
    let use_simd = matches!(dt, HalfFlag::F32) && rlx_ir::env::flag("RLX_METAL_SDPA_SIMD");
    // f16-scores variant: half the threadgroup memory (8 KiB) for higher
    // occupancy; f32 accumulation preserved. Requires seq<=64 (the [64,64] TG
    // scores buffer). Opt-in via RLX_METAL_SDPA_H16 (implies SIMD softmax).
    let use_h16 = matches!(dt, HalfFlag::F32)
        && rlx_ir::env::flag("RLX_METAL_SDPA_H16")
        && seq <= 64
        && kv_seq <= 64;
    let pipeline = match dt {
        HalfFlag::F32 if use_h16 => &k.sdpa_simd_h16,
        HalfFlag::F32 if use_simd => &k.sdpa_simd,
        HalfFlag::F32 => &k.sdpa,
        HalfFlag::F16 => &k.sdpa_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    // 12B Q4 GGUF activations sit at arena offsets > 4 GB. `set_buffer`'s
    // `offset` param is NSUInteger (64-bit) so the API takes it, but in
    // practice writes from kernels bound this way silently get dropped
    // (task #50 — sentinel `OUT[i]=7.0` doesn't reach the slot, even
    // though CPU writes at the same byte offset DO show up). Workaround:
    // bind to (buffer, 0) and pass byte offsets as ulong constants; the
    // kernel adds them itself. Q4K dequant uses this pattern and works
    // for offsets ≥ 14 GB.
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(buffer), 0);
    enc.set_buffer(2, Some(buffer), 0);
    enc.set_buffer(3, Some(buffer), 0);
    enc.set_buffer(4, Some(buffer), 0);
    let q_off = q as u64;
    let k_off_u = k_off as u64;
    let v_off = v as u64;
    let m_off = mask as u64;
    let o_off = out as u64;
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &batch as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &seq as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<u32>() as u64,
        &heads as *const u32 as *const _,
    );
    enc.set_bytes(
        8,
        std::mem::size_of::<u32>() as u64,
        &head_dim as *const u32 as *const _,
    );
    enc.set_bytes(
        9,
        std::mem::size_of::<u32>() as u64,
        &seq_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        10,
        std::mem::size_of::<u32>() as u64,
        &mask_kind as *const u32 as *const _,
    );
    enc.set_bytes(
        11,
        std::mem::size_of::<u32>() as u64,
        &kv_seq as *const u32 as *const _,
    );
    enc.set_bytes(
        12,
        std::mem::size_of::<u32>() as u64,
        &kv_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        13,
        std::mem::size_of::<u32>() as u64,
        &bhsd as *const u32 as *const _,
    );
    enc.set_bytes(
        14,
        std::mem::size_of::<u32>() as u64,
        &window as *const u32 as *const _,
    );
    enc.set_bytes(
        15,
        std::mem::size_of::<f32>() as u64,
        &kernel_score_scale as *const f32 as *const _,
    );
    enc.set_bytes(
        16,
        std::mem::size_of::<f32>() as u64,
        &kernel_softcap as *const f32 as *const _,
    );
    // Pack 5 byte-offsets into one inline-constant buffer (5×u64 = 40 bytes).
    // Setting them individually at buffer indices 17..21 turned out to bind
    // the SAME value to all five slots — Metal's argument table seemed to
    // alias them past index 16. Packing into one struct sidesteps that
    // (task #50, post-u64 dequant fix).
    let offs_pack: [u64; 6] = [q_off, k_off_u, v_off, m_off, o_off, kv_v_pack];
    enc.set_bytes(
        17,
        (6 * std::mem::size_of::<u64>()) as u64,
        offs_pack.as_ptr() as *const _,
    );
    let tg_count = crate::mtl::MTLSize {
        width: (batch * heads) as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

/// Native block-quantized (int8 / int4) weight matmul over the unified-memory
/// arena. `out[m,n] = x[m,k] @ dequant(wq)`, one GPU thread per output element.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    block_size: u32,
    asym: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &block_size as *const u32 as *const _);
    enc.set_bytes(9, sz, &asym as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_fp8(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    e5m2: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &e5m2 as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_nvfp4(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    global_scale: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
) {
    use rlx_ir::NVFP4_GROUP_SIZE;
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), global_scale as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    let gs = NVFP4_GROUP_SIZE as u32;
    enc.set_bytes(8, sz, &gs as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// MxFp4x2 two-level residual E2M1 fused decode-matmul (`dequant_matmul_mxfp4x2`
/// MSL kernel). `w_q`=[plane0|plane1] nibbles, `scale`=[s0|s1] f32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_mxfp4x2(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    group: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(4, sz, &m as *const u32 as *const _);
    enc.set_bytes(5, sz, &k as *const u32 as *const _);
    enc.set_bytes(6, sz, &n as *const u32 as *const _);
    enc.set_bytes(7, sz, &group as *const u32 as *const _);
    let total = (m * n) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: total.min(256),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Prefill GEMM (`m > 1`): one threadgroup per `(col, row_tile)`;
/// threads split K and stage an X tile in threadgroup memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_mlx_gemm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &m as *const u32 as *const _);
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &kind as *const u32 as *const _);
    enc.set_bytes(9, sz, &bits as *const u32 as *const _);
    enc.set_bytes(10, sz, &group_size as *const u32 as *const _);
    let n_row_tiles = m.div_ceil(8);
    let total = (n * n_row_tiles) as u64;
    let grid = crate::mtl::MTLSize {
        width: total,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Decode GEMV (`m == 1`): one threadgroup per output column.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_matmul_mlx_gemv(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(5, sz, &k as *const u32 as *const _);
    enc.set_bytes(6, sz, &n as *const u32 as *const _);
    enc.set_bytes(7, sz, &kind as *const u32 as *const _);
    enc.set_bytes(8, sz, &bits as *const u32 as *const _);
    enc.set_bytes(9, sz, &group_size as *const u32 as *const _);
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Native MoE expert GEMV (m==1): like [`encode_dequant_matmul_mlx_gemv`] plus the
/// `e_idx` buffer + `slab_bytes` so the kernel offsets into the stacked expert slab.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_dequant_matmul_mlx_gemv(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    e_idx: usize,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
    slab_bytes: u32,
    scale_bf16: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    enc.set_buffer(5, Some(buffer), e_idx as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(6, sz, &k as *const u32 as *const _);
    enc.set_bytes(7, sz, &n as *const u32 as *const _);
    enc.set_bytes(8, sz, &kind as *const u32 as *const _);
    enc.set_bytes(9, sz, &bits as *const u32 as *const _);
    enc.set_bytes(10, sz, &group_size as *const u32 as *const _);
    enc.set_bytes(11, sz, &slab_bytes as *const u32 as *const _);
    enc.set_bytes(12, sz, &scale_bf16 as *const u32 as *const _);
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Native MoE expert prefill GEMM (m>1): per-row expert via `e_idx` + `slab_bytes`.
/// One threadgroup per (col, row_tile of 8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_dequant_matmul_mlx_gemm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    scale: usize,
    zp: usize,
    dst: usize,
    e_idx: usize,
    m: u32,
    k: u32,
    n: u32,
    kind: u32,
    bits: u32,
    group_size: u32,
    slab_bytes: u32,
    scale_bf16: u32,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), w_q as u64);
    enc.set_buffer(2, Some(buffer), scale as u64);
    enc.set_buffer(3, Some(buffer), zp as u64);
    enc.set_buffer(4, Some(buffer), dst as u64);
    enc.set_buffer(5, Some(buffer), e_idx as u64);
    let sz = std::mem::size_of::<u32>() as u64;
    enc.set_bytes(6, sz, &m as *const u32 as *const _);
    enc.set_bytes(7, sz, &k as *const u32 as *const _);
    enc.set_bytes(8, sz, &n as *const u32 as *const _);
    enc.set_bytes(9, sz, &kind as *const u32 as *const _);
    enc.set_bytes(10, sz, &bits as *const u32 as *const _);
    enc.set_bytes(11, sz, &group_size as *const u32 as *const _);
    enc.set_bytes(12, sz, &slab_bytes as *const u32 as *const _);
    enc.set_bytes(13, sz, &scale_bf16 as *const u32 as *const _);
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let n_row_tiles = m.div_ceil(8);
    let grid = crate::mtl::MTLSize {
        width: (n * n_row_tiles) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_rope(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    cos: usize,
    sin: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    hidden: u32,
    head_dim: u32,
    n_rot: u32,
    dt: crate::thunk::HalfFlag,
    src_row_stride: u32,
    seq_stride: u32,
    cos_per_token: bool,
    interleaved: bool,
    cos_row_stride: u32,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.rope,
        HalfFlag::F16 => &k.rope_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), cos as u64);
    enc.set_buffer(2, Some(buffer), sin as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &batch as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &seq as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &hidden as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<u32>() as u64,
        &head_dim as *const u32 as *const _,
    );
    enc.set_bytes(
        8,
        std::mem::size_of::<u32>() as u64,
        &src_row_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        9,
        std::mem::size_of::<u32>() as u64,
        &seq_stride as *const u32 as *const _,
    );
    enc.set_bytes(
        10,
        std::mem::size_of::<u32>() as u64,
        &n_rot as *const u32 as *const _,
    );
    let cos_per_token_u32: u32 = cos_per_token as u32;
    enc.set_bytes(
        11,
        std::mem::size_of::<u32>() as u64,
        &cos_per_token_u32 as *const u32 as *const _,
    );
    let interleaved_u32: u32 = interleaved as u32;
    enc.set_bytes(
        12,
        std::mem::size_of::<u32>() as u64,
        &interleaved_u32 as *const u32 as *const _,
    );
    enc.set_bytes(
        13,
        std::mem::size_of::<u32>() as u64,
        &cos_row_stride as *const u32 as *const _,
    );
    let nh = hidden / head_dim;
    let grid = crate::mtl::MTLSize {
        width: head_dim as u64,
        height: nh as u64,
        depth: (batch * seq) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: head_dim.min(16) as u64,
        height: nh.min(8) as u64,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_rms_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    rows: u32,
    h: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F32 => &k.rms_norm,
        HalfFlag::F16 => &k.rms_norm_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    // Task #50: arena base + byte offsets for activations past 4 GB.
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let g_u64 = g as u64;
    let b_u64 = b as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &g_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &b_u64 as *const u64 as *const _);
    enc.set_bytes(4, 8, &dst_u64 as *const u64 as *const _);
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    // One threadgroup per row; power-of-2 tg size for reduction (see encode_layer_norm).
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// ggml `L2_NORM` over the last dim: `out = x / max(sqrt(sum(x²)), eps)`.
/// One threadgroup per row with a power-of-2 reduction — same dispatch shape as
/// [`encode_rms_norm`]. `eps_src` is an arena *offset*, not a value: eps
/// originates as a `Constant` node, so it is only known at run time.
pub(crate) fn encode_l2_norm_lastdim(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    eps_src: usize,
    dst: usize,
    rows: u32,
    h: u32,
    denom_out: usize,
) {
    enc.set_compute_pipeline_state(&k.l2_norm_lastdim);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let eps_u64 = eps_src as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &eps_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &dst_u64 as *const u64 as *const _);
    // `ULONG_MAX` tells the kernel not to emit the per-row denominator.
    let denom_u64 = if denom_out == crate::thunk::SENTINEL_OFF {
        u64::MAX
    } else {
        denom_out as u64
    };
    enc.set_bytes(5, 8, &denom_u64 as *const u64 as *const _);
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_ada_layer_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    scale: usize,
    shift: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    layer_norm: bool,
    lead_pack: &[u32; 17],
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.ada_layer_norm_h,
        HalfFlag::F32 => &k.ada_layer_norm,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), scale as u64);
    enc.set_buffer(2, Some(buffer), shift as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let ln: u32 = u32::from(layer_norm);
    enc.set_bytes(6, 4, &ln as *const u32 as *const _);
    enc.set_bytes(
        7,
        (lead_pack.len() * std::mem::size_of::<u32>()) as u64,
        lead_pack.as_ptr() as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gated_residual(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    y: usize,
    gate: usize,
    out: usize,
    rows: u32,
    h: u32,
    lead_pack: &[u32; 17],
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.gated_residual_h,
        HalfFlag::F32 => &k.gated_residual,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), y as u64);
    enc.set_buffer(2, Some(buffer), gate as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(
        5,
        (lead_pack.len() * std::mem::size_of::<u32>()) as u64,
        lead_pack.as_ptr() as *const _,
    );
    let n = rows.saturating_mul(h);
    let tg_w = pipeline.thread_execution_width().min(n as u64).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_ada_layer_norm_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    scale: usize,
    dy: usize,
    out: usize,
    h: u32,
    eps: f32,
    layer_norm: bool,
    seq_per_mod: u32,
    mod_rows: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.ada_layer_norm_backward_h,
        HalfFlag::F32 => &k.ada_layer_norm_backward,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), scale as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let ln: u32 = u32::from(layer_norm);
    enc.set_bytes(6, 4, &ln as *const u32 as *const _);
    enc.set_bytes(7, 4, &seq_per_mod as *const u32 as *const _);
    enc.set_bytes(8, 4, &mod_rows as *const u32 as *const _);
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: mod_rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gated_residual_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    y: usize,
    gate: usize,
    dy: usize,
    out: usize,
    h: u32,
    seq_per_mod: u32,
    mod_rows: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let pipeline = match dt {
        HalfFlag::F16 => &k.gated_residual_backward_h,
        HalfFlag::F32 => &k.gated_residual_backward,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), y as u64);
    enc.set_buffer(1, Some(buffer), gate as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &seq_per_mod as *const u32 as *const _);
    enc.set_bytes(6, 4, &mod_rows as *const u32 as *const _);
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: mod_rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_rms_norm_mul_silu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    z: usize,
    dst: usize,
    rows: u32,
    h: u32,
    eps: f32,
    silu_out: usize,
) {
    enc.set_compute_pipeline_state(&k.rms_norm_mul_silu);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u64 = src as u64;
    let g_u64 = g as u64;
    let b_u64 = b as u64;
    let z_u64 = z as u64;
    let dst_u64 = dst as u64;
    enc.set_bytes(1, 8, &src_u64 as *const u64 as *const _);
    enc.set_bytes(2, 8, &g_u64 as *const u64 as *const _);
    enc.set_bytes(3, 8, &b_u64 as *const u64 as *const _);
    enc.set_bytes(4, 8, &z_u64 as *const u64 as *const _);
    enc.set_bytes(5, 8, &dst_u64 as *const u64 as *const _);
    // `ULONG_MAX` tells the kernel not to emit `silu(z)`.
    let silu_u64 = if silu_out == crate::thunk::SENTINEL_OFF {
        u64::MAX
    } else {
        silu_out as u64
    };
    enc.set_bytes(8, 8, &silu_u64 as *const u64 as *const _);
    enc.set_bytes(
        6,
        std::mem::size_of::<u32>() as u64,
        &h as *const u32 as *const _,
    );
    enc.set_bytes(
        7,
        std::mem::size_of::<f32>() as u64,
        &eps as *const f32 as *const _,
    );
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    let grid = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_depthwise_conv1d_bsc(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    src: usize,
    wt_raw: usize,
    dst: usize,
    batch: u32,
    width: u32,
    out_seq: u32,
    channels: u32,
    kw: u32,
    silu: bool,
) {
    enc.set_compute_pipeline_state(&k.depthwise_conv1d_bsc);
    enc.set_buffer(0, Some(buffer), 0);
    let src_u = src as u64;
    enc.set_bytes(1, 8, &src_u as *const u64 as *const _);
    let wt_u = wt_raw as u64;
    enc.set_bytes(2, 8, &wt_u as *const u64 as *const _);
    let dst_u = dst as u64;
    enc.set_bytes(3, 8, &dst_u as *const u64 as *const _);
    let dims: [u32; 4] = [batch, width, out_seq, channels];
    enc.set_bytes(4, 16, dims.as_ptr() as *const _);
    let k_silu: [u32; 2] = [kw, u32::from(silu)];
    enc.set_bytes(5, 8, k_silu.as_ptr() as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    let total = batch as u64 * out_seq as u64 * channels as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_rms_norm_bwd_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gamma: usize,
    beta: usize,
    dy: usize,
    dx: usize,
    rows: u32,
    h: u32,
    eps: f32,
) {
    enc.set_compute_pipeline_state(&k.rms_norm_bwd);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), gamma as u64);
    enc.set_buffer(2, Some(buffer), beta as u64);
    enc.set_buffer(3, Some(buffer), dy as u64);
    enc.set_buffer(4, Some(buffer), dx as u64);
    enc.set_bytes(5, 4, &h as *const u32 as *const _);
    enc.set_bytes(6, 4, &eps as *const f32 as *const _);
    let wrt: u32 = 0;
    enc.set_bytes(7, 4, &wrt as *const u32 as *const _);
    let tg_w = 256u64.min(h as u64);
    // One threadgroup per row (see encode_softmax comment): dispatch_threads
    // with a row-packed grid is unreliable for reduction kernels on this
    // driver — use the uniform dispatch_thread_groups form instead.
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_rms_norm_bwd_param(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    _gamma: usize,
    _beta: usize,
    dy: usize,
    out: usize,
    rows: u32,
    h: u32,
    eps: f32,
    wrt: u32,
    inv_r_scratch: usize,
) {
    let use_parallel = inv_r_scratch != 0 && rows > 1;
    if !use_parallel {
        enc.set_compute_pipeline_state(&k.rms_norm_bwd_param);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), _gamma as u64);
        enc.set_buffer(2, Some(buffer), _beta as u64);
        enc.set_buffer(3, Some(buffer), dy as u64);
        enc.set_buffer(4, Some(buffer), out as u64);
        enc.set_bytes(5, 4, &rows as *const u32 as *const _);
        enc.set_bytes(6, 4, &h as *const u32 as *const _);
        enc.set_bytes(7, 4, &eps as *const f32 as *const _);
        enc.set_bytes(8, 4, &wrt as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        return;
    }

    if wrt == 1 {
        enc.set_compute_pipeline_state(&k.rms_norm_bwd_inv_r_f32);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), inv_r_scratch as u64);
        enc.set_bytes(2, 4, &h as *const u32 as *const _);
        enc.set_bytes(3, 4, &eps as *const f32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: rows as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256.min(rows as u64).max(1),
                height: 1,
                depth: 1,
            },
        );
    }

    enc.set_compute_pipeline_state(&k.rms_norm_bwd_param_reduce_f32);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), inv_r_scratch as u64);
    enc.set_buffer(3, Some(buffer), out as u64);
    enc.set_bytes(4, 4, &rows as *const u32 as *const _);
    enc.set_bytes(5, 4, &h as *const u32 as *const _);
    enc.set_bytes(6, 4, &wrt as *const u32 as *const _);
    let tg_w = 256u64.min(h as u64).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: h as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// True when the native `fused_attn_block` MSL kernel can serve this
/// `Op::FusedAttentionBlock`: f32, no bias, rank-3, even head_dim, and a
/// `[seq,seq]` score matrix that fits the kernel's `threadgroup float[64*64]`
/// (`seq ≤ 64`). Everything else decomposes to the primitive chain.
pub(crate) fn fab_is_native(node: &rlx_ir::Node) -> bool {
    if let Op::FusedAttentionBlock {
        head_dim, has_bias, ..
    } = &node.op
    {
        let dims = node.shape.dims();
        dims.len() == 3
            && !*has_bias
            && node.shape.dtype() == rlx_ir::DType::F32
            && dims[1].unwrap_static() <= 64
            && *head_dim % 2 == 0
    } else {
        false
    }
}

/// Expand fused ops that Metal claims for coverage but cannot HostOp through
/// CPU (`Thunk::Nop` catch-all): `FusedConvBiasAct`, `PartitionedConv`,
/// `FusedTransformerLayer`. Metal-native fused kernels (SwiGLU / FMBA /
/// ResidualLN / FAB) are left intact.
///
/// `FusedConvBiasAct` is expanded even though a bias+ReLU store epilogue is easy
/// to add to the `conv2d` kernel — measured, that is a large net LOSS: keeping the
/// fused op routes convolutions away from the faster (MPSGraph) conv path and onto
/// the naive MSL kernel. On rlx-ocr2 the detector went 8.7 ms -> 57.8 ms while the
/// recognizer's own conv+bias+relu dispatches did collapse as intended. Fusing
/// here only pays once `Op::FusedConvBiasAct` also has an MPSGraph lowering.
pub(crate) fn lower_cpu_nop_fused_for_metal(g: Graph) -> Graph {
    let expand = |n: &rlx_ir::Node| -> bool {
        // The 3D, no-epilogue form is kept fused — `thunk::compile` lowers it
        // to `Thunk::Conv3d` with a bias, and the 2D reasoning above does not
        // carry over (no MPSGraph 3D conv path to be routed away from).
        if let Op::FusedConvBiasAct {
            activation: None,
            has_residual: false,
            ..
        } = &n.op
        {
            if n.shape.rank() == 5
                && n.inputs.len() == 3
                && !rlx_ir::env::flag("RLX_METAL_EXPAND_CONV3D_BIAS")
            {
                return false;
            }
        }
        matches!(
            n.op,
            Op::FusedConvBiasAct { .. }
                | Op::PartitionedConv { .. }
                | Op::FusedTransformerLayer { .. }
        )
    };
    let needs = g.nodes().iter().any(&expand);
    if !needs {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if expand(node) {
            inline_unfused_fused_op(&mut out, &node.op, &new_inputs, &node.shape)
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

fn inline_unfused_fused_op(
    out: &mut Graph,
    op: &Op,
    inputs: &[NodeId],
    shape: &rlx_ir::Shape,
) -> NodeId {
    let mut mini = Graph::new("mtl_unfuse");
    let mut mini_ins = Vec::with_capacity(inputs.len());
    for (i, &src) in inputs.iter().enumerate() {
        let sh = out.node(src).shape.clone();
        mini_ins.push(mini.append_node(
            Op::Input {
                name: format!("in{i}"),
            },
            vec![],
            sh,
            None,
        ));
    }
    let out_id = mini.append_node(op.clone(), mini_ins, shape.clone(), None);
    mini.set_outputs(vec![out_id]);
    let expanded = rlx_opt::unfuse_fused_for_autodiff(mini);
    let mut map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    for n in expanded.nodes() {
        if let Op::Input { name } = &n.op {
            if let Some(rest) = name.strip_prefix("in") {
                if let Ok(i) = rest.parse::<usize>() {
                    map.insert(n.id, inputs[i]);
                    continue;
                }
            }
        }
        let mapped_ins: Vec<NodeId> = n.inputs.iter().map(|i| map[i]).collect();
        let id = out.add_node(n.op.clone(), mapped_ins, n.shape.clone());
        map.insert(n.id, id);
    }
    map[&expanded.outputs[0]]
}

/// Decompose non-native `Op::FusedAttentionBlock` nodes to the primitive chain
/// (via the shared `expand_attention_block`), leaving native-eligible blocks
/// intact for the `fused_attn_block` kernel. No rewrite when there is no FAB,
/// or when every FAB is already native.
pub(crate) fn lower_fab_for_metal(g: Graph) -> Graph {
    let has_fab = g
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::FusedAttentionBlock { .. }));
    if !has_fab {
        return g;
    }
    let all_native = g
        .nodes()
        .iter()
        .all(|n| !matches!(n.op, Op::FusedAttentionBlock { .. }) || fab_is_native(n));
    if all_native {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if let Op::FusedAttentionBlock {
            num_heads,
            head_dim,
            has_bias,
            has_rope,
        } = &node.op
        {
            if fab_is_native(node) {
                out.add_node(node.op.clone(), new_inputs, node.shape.clone())
            } else {
                rlx_opt::unfuse::expand_attention_block(
                    &mut out,
                    &new_inputs,
                    *num_heads,
                    *head_dim,
                    *has_bias,
                    *has_rope,
                )
            }
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

/// Split `FusedMatMulBiasAct { activation: Some(Gelu) }` into a
/// `FusedMatMulBiasAct { activation: None }` (matmul + bias) feeding a
/// standalone `Activation(Gelu)`.
///
/// Apple's MPSGraph **and** the fused `sgemm_simd_bias` epilogue mis-execute an
/// erf-GELU fused onto a matmul→bias: the result diverges by O(1) (repro:
/// `rlx-dinov3 tests/metal_isolate` case `up+b+gelu_erf` — CPU/MLX/wgpu are
/// bit-exact). A *standalone* `Activation(Gelu)` node is exact on Metal, and
/// `FusedMatMulBiasAct{None}` (matmul+bias) is exact — so decompose the erf case
/// into those two, keeping the matmul+bias fusion while routing the erf-GELU
/// through the correct path. tanh-GELU (`GeluApprox`) and SiLU epilogues apply
/// inline correctly and stay fused. Only rewrites when such a node exists.
pub(crate) fn split_erf_gelu_fmba_for_metal(g: Graph) -> Graph {
    use rlx_ir::op::Activation;
    let needs = g.nodes().iter().any(|n| {
        matches!(
            n.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::Gelu)
            }
        )
    });
    if !needs {
        return g;
    }
    let mut out = Graph::new(g.name.clone());
    let mut id_map: std::collections::HashMap<NodeId, NodeId> = std::collections::HashMap::new();
    let nodes: Vec<rlx_ir::Node> = g.nodes().to_vec();
    for node in &nodes {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = if matches!(
            node.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::Gelu)
            }
        ) {
            let mm_bias = out.add_node(
                Op::FusedMatMulBiasAct { activation: None },
                new_inputs,
                node.shape.clone(),
            );
            out.add_node(
                Op::Activation(Activation::Gelu),
                vec![mm_bias],
                node.shape.clone(),
            )
        } else {
            out.add_node(node.op.clone(), new_inputs, node.shape.clone())
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(g.outputs.iter().map(|i| id_map[i]).collect());
    out
}

#[cfg(test)]
mod split_erf_gelu_tests {
    use super::split_erf_gelu_fmba_for_metal;
    use rlx_ir::op::Activation;
    use rlx_ir::{DType, Graph, Op, Shape};

    fn fmba_graph(activation: Option<Activation>) -> Graph {
        let f = DType::F32;
        let mut g = Graph::new("t");
        let x = g.input("x", Shape::new(&[2, 4], f));
        let w = g.param("w", Shape::new(&[4, 4], f));
        let b = g.param("b", Shape::new(&[4], f));
        let fused = g.add_node(
            Op::FusedMatMulBiasAct { activation },
            vec![x, w, b],
            Shape::new(&[2, 4], f),
        );
        g.set_outputs(vec![fused]);
        g
    }

    #[test]
    fn erf_gelu_fmba_is_split_into_matmul_bias_plus_standalone_gelu() {
        let out = split_erf_gelu_fmba_for_metal(fmba_graph(Some(Activation::Gelu)));
        // The buggy fused erf-GELU node is gone …
        assert!(out.nodes().iter().all(|n| !matches!(
            n.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::Gelu)
            }
        )));
        // … replaced by a fused matmul+bias feeding a standalone GELU.
        assert!(
            out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::FusedMatMulBiasAct { activation: None }))
        );
        assert!(
            out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Activation(Activation::Gelu)))
        );
    }

    #[test]
    fn tanh_gelu_fmba_stays_fused() {
        // tanh-GELU applies inline correctly on Metal — leave it fused.
        let out = split_erf_gelu_fmba_for_metal(fmba_graph(Some(Activation::GeluApprox)));
        assert!(out.nodes().iter().any(|n| matches!(
            n.op,
            Op::FusedMatMulBiasAct {
                activation: Some(Activation::GeluApprox)
            }
        )));
        assert!(
            !out.nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Activation(_)))
        );
    }
}

/// Per native-FAB-node `(qkv, attn)` BYTE offsets *relative to the FAB scratch
/// base*, plus the total scratch size in bytes. `qkv = [B,S,3*inner]` and
/// `attn = [B,S,inner]` (both f32), each block 128-byte aligned.
pub(crate) fn fab_scratch_layout(graph: &Graph) -> (usize, Vec<(NodeId, usize, usize)>) {
    let mut rel: Vec<(NodeId, usize, usize)> = Vec::new();
    let mut cur: usize = 0;
    for node in graph.nodes() {
        if !fab_is_native(node) {
            continue;
        }
        if let Op::FusedAttentionBlock {
            num_heads,
            head_dim,
            ..
        } = &node.op
        {
            let dims = node.shape.dims();
            let b = dims[0].unwrap_static();
            let s = dims[1].unwrap_static();
            let inner = num_heads * head_dim;
            cur = (cur + 127) & !127;
            let qkv_off = cur;
            cur += b * s * 3 * inner * 4;
            cur = (cur + 127) & !127;
            let attn_off = cur;
            cur += b * s * inner * 4;
            rel.push((node.id, qkv_off, attn_off));
        }
    }
    (cur, rel)
}

pub(crate) fn rms_norm_bwd_scratch_bytes(graph: &Graph) -> usize {
    let mut max_bytes = 0usize;
    for node in graph.nodes() {
        match &node.op {
            Op::RmsNormBackwardGamma { .. } | Op::RmsNormBackwardBeta { .. } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static();
                let rows = x_shape.num_elements().unwrap() / h;
                max_bytes = max_bytes.max(rows * std::mem::size_of::<f32>());
            }
            Op::LayerNormBackwardGamma { .. } => {
                let x_shape = &graph.node(node.inputs[0]).shape;
                let h = x_shape.dim(x_shape.rank() - 1).unwrap_static();
                let rows = x_shape.num_elements().unwrap() / h;
                // mean + inv_std per row
                max_bytes = max_bytes.max(rows * 2 * std::mem::size_of::<f32>());
            }
            _ => {}
        }
    }
    max_bytes
}

/// Scratch bytes for native GRU / Elman RNN / LSTM.
///
/// Two regions, laid out in this order (see `encode_lstm`):
///   1. a ping-pong pair of `[batch, seq, dirs·hidden]` f32 buffers for
///      intermediate layer outputs — only `num_layers > 1` uses it (single-layer
///      writes straight to `dst`, and the two directions own disjoint output
///      slices). The LSTM cell state stays in registers, so it needs none.
///   2. **LSTM only**: one `[batch, seq, 4·hidden]` input-projection table for
///      `lstm_input_proj`. Every LSTM needs this, single-layer included; layers
///      and directions reuse the one buffer because their dispatches are ordered.
///
/// The region is shared and reused across ops (execution is sequential), so the
/// requirement is the max over nodes — but region 2's offset depends on region 1
/// *of the same node*, so the two are summed per node before taking that max.
pub(crate) fn rnn_gru_scratch_bytes(graph: &Graph) -> usize {
    let mut max_bytes = 0usize;
    for node in graph.nodes() {
        let (hidden, num_layers, bidirectional, is_lstm) = match &node.op {
            Op::Gru {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            }
            | Op::Rnn {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            } => (*hidden_size, *num_layers, *bidirectional, false),
            Op::Lstm {
                hidden_size,
                num_layers,
                bidirectional,
                ..
            } => (*hidden_size, *num_layers, *bidirectional, true),
            _ => continue,
        };
        if num_layers <= 1 && !is_lstm {
            continue;
        }
        let x_shape = &graph.node(node.inputs[0]).shape;
        let batch = x_shape.dim(0).unwrap_static();
        let seq = x_shape.dim(1).unwrap_static();
        let dirs = if bidirectional { 2 } else { 1 };
        // Region 1 is always reserved for LSTM so that region 2's offset
        // (`scratch + 2·layer_elems`) is valid regardless of layer count.
        let layer_elems = batch * seq * dirs * hidden;
        let proj_elems = if is_lstm { batch * seq * 4 * hidden } else { 0 };
        let elems = 2 * layer_elems + proj_elems;
        max_bytes = max_bytes.max(elems * std::mem::size_of::<f32>());
    }
    max_bytes
}

pub(crate) fn encode_layer_norm_bwd_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gamma: usize,
    dy: usize,
    dx: usize,
    rows: u32,
    h: u32,
    eps: f32,
) {
    enc.set_compute_pipeline_state(&k.layer_norm_bwd);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), gamma as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), dx as u64);
    enc.set_bytes(4, 4, &h as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= h as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w.max(1),
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_layer_norm_bwd_gamma(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dgamma: usize,
    rows: u32,
    h: u32,
    eps: f32,
    stats_scratch: usize,
) {
    let use_parallel = stats_scratch != 0 && rows > 1;
    if !use_parallel {
        enc.set_compute_pipeline_state(&k.layer_norm_bwd_gamma);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), dy as u64);
        enc.set_buffer(2, Some(buffer), dgamma as u64);
        enc.set_bytes(3, 4, &rows as *const u32 as *const _);
        enc.set_bytes(4, 4, &h as *const u32 as *const _);
        enc.set_bytes(5, 4, &eps as *const f32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 1,
                height: 1,
                depth: 1,
            },
        );
        return;
    }

    enc.set_compute_pipeline_state(&k.layer_norm_bwd_stats_f32);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), stats_scratch as u64);
    enc.set_bytes(2, 4, &h as *const u32 as *const _);
    enc.set_bytes(3, 4, &eps as *const f32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256.min(rows as u64).max(1),
            height: 1,
            depth: 1,
        },
    );

    // SIMD variant: 32-wide threadgroup per column parallelizes the row
    // reduction (the scalar kernel serializes it on one thread/column). More
    // threads/tg (two-level reduction) was measured neutral — the reduction is
    // memory-bound and small, so GPU fill isn't the limiter here.
    let use_simd = rlx_ir::env::flag("RLX_METAL_LN_GAMMA_SIMD");
    if use_simd {
        enc.set_compute_pipeline_state(&k.layer_norm_bwd_gamma_reduce_simd);
        enc.set_buffer(0, Some(buffer), x as u64);
        enc.set_buffer(1, Some(buffer), dy as u64);
        enc.set_buffer(2, Some(buffer), stats_scratch as u64);
        enc.set_buffer(3, Some(buffer), dgamma as u64);
        enc.set_bytes(4, 4, &rows as *const u32 as *const _);
        enc.set_bytes(5, 4, &h as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: h as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.layer_norm_bwd_gamma_reduce_f32);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), stats_scratch as u64);
    enc.set_buffer(3, Some(buffer), dgamma as u64);
    enc.set_bytes(4, 4, &rows as *const u32 as *const _);
    enc.set_bytes(5, 4, &h as *const u32 as *const _);
    let tg_w = 256u64.min(h as u64).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: h as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_group_norm_bwd_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gamma: usize,
    dy: usize,
    dx: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    num_groups: u32,
    eps: f32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.group_norm_bwd_input);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), gamma as u64);
    enc.set_buffer(2, Some(buffer), dy as u64);
    enc.set_buffer(3, Some(buffer), dx as u64);
    enc.set_bytes(4, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(5, 4, &num_groups as *const u32 as *const _);
    enc.set_bytes(6, 4, &eps as *const f32 as *const _);
    let groups = (n * num_groups) as u64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: groups.max(1),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_group_norm_bwd_gamma(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dgamma: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    num_groups: u32,
    eps: f32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.group_norm_bwd_gamma);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dgamma as u64);
    enc.set_bytes(3, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(4, 4, &num_groups as *const u32 as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_group_norm_bwd_beta(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    dbeta: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.group_norm_bwd_beta);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), dbeta as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_rope_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    cos: usize,
    sin: usize,
    dx: usize,
    batch: u32,
    seq: u32,
    hidden: u32,
    head_dim: u32,
    n_rot: u32,
    cos_len: u32,
    cos_row_stride: u32,
    interleaved: bool,
) {
    enc.set_compute_pipeline_state(&k.rope_bwd);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), cos as u64);
    enc.set_buffer(2, Some(buffer), sin as u64);
    enc.set_buffer(3, Some(buffer), dx as u64);
    enc.set_bytes(4, 4, &batch as *const u32 as *const _);
    enc.set_bytes(5, 4, &seq as *const u32 as *const _);
    enc.set_bytes(6, 4, &hidden as *const u32 as *const _);
    enc.set_bytes(7, 4, &head_dim as *const u32 as *const _);
    enc.set_bytes(8, 4, &n_rot as *const u32 as *const _);
    enc.set_bytes(9, 4, &cos_len as *const u32 as *const _);
    enc.set_bytes(10, 4, &cos_row_stride as *const u32 as *const _);
    let interleaved_u: u32 = interleaved as u32;
    enc.set_bytes(11, 4, &interleaved_u as *const u32 as *const _);
    let nh = hidden / head_dim.max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: head_dim as u64,
            height: nh as u64,
            depth: (batch * seq) as u64,
        },
        crate::mtl::MTLSize {
            width: head_dim.min(16) as u64,
            height: nh.min(8) as u64,
            depth: 1,
        },
    );
}

pub(crate) fn encode_cumsum(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    exclusive: bool,
) {
    enc.set_compute_pipeline_state(&k.cumsum_fwd);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &cols as *const u32 as *const _);
    let ex: u32 = if exclusive { 1 } else { 0 };
    enc.set_bytes(3, 4, &ex as *const u32 as *const _);
    // One threadgroup per row; `CUMSUM_THREADS` (256) threads scan it.
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_cum_scan(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    exclusive: bool,
    is_max: bool,
) {
    enc.set_compute_pipeline_state(&k.cum_scan);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &cols as *const u32 as *const _);
    let ex: u32 = if exclusive { 1 } else { 0 };
    enc.set_bytes(3, 4, &ex as *const u32 as *const _);
    let mx: u32 = if is_max { 1 } else { 0 };
    enc.set_bytes(4, 4, &mx as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_cumsum_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    dx: usize,
    rows: u32,
    cols: u32,
    exclusive: bool,
) {
    enc.set_compute_pipeline_state(&k.cumsum_bwd);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), dx as u64);
    enc.set_bytes(2, 4, &cols as *const u32 as *const _);
    let ex: u32 = if exclusive { 1 } else { 0 };
    enc.set_bytes(3, 4, &ex as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_gather_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    indices: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    num_idx: u32,
    trailing: u32,
) {
    let n = outer * axis_dim * trailing;
    if n > 0 {
        enc.set_compute_pipeline_state(&k.gather_bwd_zero);
        enc.set_buffer(0, Some(buffer), dst as u64);
        enc.set_bytes(1, 4, &n as *const u32 as *const _);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: n as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }
    enc.set_compute_pipeline_state(&k.gather_bwd_acc);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), indices as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &outer as *const u32 as *const _);
    enc.set_bytes(4, 4, &axis_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &num_idx as *const u32 as *const _);
    enc.set_bytes(6, 4, &trailing as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: outer as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
    );
}

/// Bytes of arena-tail scratch for the m>8 SynthMatMul recon→MPS prefill path:
/// one shared f32 [n,k] weight slab, sized to the largest such node (small-m
/// nodes use split-K and need no scratch).
pub(crate) fn synth_matmul_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::SynthMatMul { .. } = &node.op {
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            if m <= 8 {
                continue;
            }
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            // f32 recon→MPS needs the [n,k] f32 weight scratch. The opt-in f16 path
            // (RLX_METAL_SYNTH_RECON_F16) instead needs three f16 buffers: W[k,n],
            // x[m,k], dst[m,n] (256-aligned for MPS). Reserve the larger so either
            // path fits without knowing the runtime flag at compile time.
            let a256 = |b: usize| (b + 255) & !255;
            let f32_need = k * n * 4;
            let f16_need = a256(k * n * 2) + a256(m * k * 2) + a256(m * n * 2);
            max = max.max(f32_need.max(f16_need));
        }
    }
    max
}

/// f16 reconstruct: writes the dense weight W[k,n] as `half` into `w_scratch` — the
/// weight half of the RLX_METAL_SYNTH_RECON_F16 prefill path (pair with a cast of x
/// to f16 and `encode_mps_hgemm`, then cast the f16 result back to f32).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_reconstruct_h(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    indices: usize,
    codebook: usize,
    w_scratch: usize,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
) {
    enc.set_compute_pipeline_state(&k.synth_reconstruct_h);
    enc.set_buffer(0, Some(buffer), 0);
    let i_u = indices as u64;
    enc.set_bytes(1, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(2, 8, &c_u as *const u64 as *const _);
    let w_u = w_scratch as u64;
    enc.set_bytes(3, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &entry_dim as *const u32 as *const _);
    let nb = k_dim / entry_dim.max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: nb as u64,
            height: n_dim as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32u64.min(nb as u64).max(1),
            height: 8u64.min(n_dim as u64).max(1),
            depth: 1,
        },
    );
}

/// Encode a `cast_f32_to_f16` (or reverse) over `len` elements from `src` to `dst`
/// (both arena byte offsets). Used to move x into f16 and the result back to f32 for
/// the RLX_METAL_SYNTH_RECON_F16 path.
pub(crate) fn encode_arena_cast(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipe: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    src_off: usize,
    dst_off: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), src_off as u64);
    enc.set_buffer(1, Some(buffer), dst_off as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256u64.min(len as u64).max(1),
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn dequant_gguf_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    // A folded transpose of a half-width weight widens the weight into this
    // scratch before its transposeRight GEMM.
    if crate::backend::fold_weight_transposes() {
        let half =
            |n: &rlx_ir::Node| matches!(n.shape.dtype(), rlx_ir::DType::F16 | rlx_ir::DType::BF16);
        if graph
            .nodes()
            .iter()
            .any(|n| matches!(n.op, Op::Transpose { .. }) && half(n))
        {
            let readers = rlx_opt::memory::ReaderIndex::new(graph);
            for n in graph.nodes() {
                if half(n) && rlx_opt::memory::is_foldable_weight_transpose(graph, n, &readers) {
                    let elems = n.shape.num_elements().unwrap_or(0);
                    max = max.max(elems * std::mem::size_of::<f32>());
                }
            }
        }
    }
    for node in graph.nodes() {
        // A plain MatMul over a packed BF16 weight Param unpacks that weight
        // into this same scratch (`Thunk::Sgemm { b_bf16 }`).
        if matches!(node.op, Op::MatMul)
            && let Some(&b) = node.inputs.get(1)
            && graph.node(b).shape.dtype() == rlx_ir::DType::BF16
            && matches!(graph.node(b).op, Op::Param { .. })
        {
            let elems = graph.node(b).shape.num_elements().unwrap_or(0);
            max = max.max(elems * std::mem::size_of::<f32>());
        }
        if let Op::DequantMatMul { scheme } = &node.op
            && scheme.is_gguf()
        {
            // Q1_0 runs through the fused q1_0 mv/mm kernels (read packed weights
            // directly), so it never uses the dequant→f32 scratch. Skipping it
            // here avoids reserving a huge f32 slab — e.g. the Bonsai-27B tied LM
            // head [248320,5120] would demand ~5 GiB of dead scratch per graph.
            // (Mirrors wgpu's `gemv_supports_scheme` scratch skip.) The off-switch
            // RLX_METAL_Q1_0_FUSED_DISABLE reverts to the scratch path.
            let n_probe = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let m_probe = node.shape.num_elements().unwrap() / n_probe.max(1);
            let k_probe = graph.node(node.inputs[0]).shape.num_elements().unwrap() / m_probe.max(1);
            let direct_fused = match scheme {
                rlx_ir::QuantScheme::GgufQ1_0 => !rlx_ir::env::flag("RLX_METAL_Q1_0_FUSED_DISABLE"),
                rlx_ir::QuantScheme::GgufQ2_0 => !rlx_ir::env::flag("RLX_METAL_Q2_0_FUSED_DISABLE"),
                // G8_0 has a fused GEMV for decode only, so `m > 1` still
                // needs the slab. Pestle's [248320, 5120] head is the whole
                // reason: ~5 GiB reserved, and re-dequantized per token.
                rlx_ir::QuantScheme::GgufG8_0 => {
                    m_probe == 1
                        && k_probe.is_multiple_of(32)
                        && n_probe.is_multiple_of(8)
                        && !rlx_ir::env::flag("RLX_METAL_G8_0_FUSED_DISABLE")
                }
                // PTQ1_0 likewise: decode-only fused GEMV, `m > 1` keeps the
                // slab. Must stay in lockstep with `use_fused_ptq1_0_mv` in
                // `encode/mod.rs` — this is the compile-time size and that is
                // the run-time dispatch, and if they disagree the arena either
                // reserves a slab nothing writes (Ternary Bonsai 2's
                // [248320, 5120] head alone is ~5 GiB) or omits one the
                // encoder then needs.
                rlx_ir::QuantScheme::GgufPtq1_0 => {
                    m_probe == 1
                        && k_probe.is_multiple_of(128)
                        && n_probe.is_multiple_of(8)
                        && !rlx_ir::env::flag("RLX_METAL_PTQ1_0_FUSED_DISABLE")
                }
                // Decode-only fused GEMV; lockstep with `use_fused_fp8b128_mv`.
                rlx_ir::QuantScheme::Fp8E4m3B128 | rlx_ir::QuantScheme::Fp8E5m2B128 => {
                    m_probe == 1
                        && k_probe.is_multiple_of(128)
                        && !rlx_ir::env::flag("RLX_METAL_FP8B128_FUSED_DISABLE")
                }
                _ => false,
            };
            let f32_io = node.shape.dtype() == rlx_ir::DType::F32
                && graph.node(node.inputs[0]).shape.dtype() == rlx_ir::DType::F32;
            if direct_fused
                || gguf_decode_gemv_taken(*scheme, m_probe, k_probe, f32_io)
                || gguf_fused_gemm_taken(*scheme, m_probe, k_probe)
            {
                continue;
            }
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            let total = node.shape.num_elements().unwrap();
            let m = total / n.max(1);
            let x_total = graph.node(node.inputs[0]).shape.num_elements().unwrap();
            let k = x_total / m.max(1);
            // Dequantized and multiplied a row tile at a time.
            max = max.max(k * gguf_scratch_tile_rows(k, n) * std::mem::size_of::<f32>());
        }
        if let Op::DequantGroupedMatMul { .. } = &node.op {
            let in_shape = &graph.node(node.inputs[0]).shape;
            let m = in_shape.dim(in_shape.rank() - 2).unwrap_static();
            let k = in_shape.dim(in_shape.rank() - 1).unwrap_static();
            let n = node.shape.dim(node.shape.rank() - 1).unwrap_static();
            max = max.max(k * n * 4 + m * k * 4 + m * n * 4);
        }
    }
    max
}

/// Maps [`QuantScheme`] to the shared GPU `dequant_gguf` MSL kernel scheme id.
///
/// Delegates to [`rlx_gpu_host::gguf_scheme_id`] (same table as CUDA/ROCm/wgpu).
pub(crate) fn gguf_scheme_id(scheme: rlx_ir::quant::QuantScheme) -> u32 {
    rlx_gpu_host::gguf_scheme_id(scheme)
}

/// Returns `true` when this scheme has a native on-device dequant kernel
/// in the `dequant_gguf` MSL shader, `false` when callers should route
/// through the CPU dequant path (`rlx_gguf::dequant_*`) instead.
///
/// Fused GEMV (`q4k_mv_f32`, `q4_0_mv_f32`, `q8_0_mv_f32`) is separate — see
/// [docs/gguf-backend-paths.md](../../../docs/gguf-backend-paths.md).
pub fn has_metal_dequant_kernel(scheme: rlx_ir::quant::QuantScheme) -> bool {
    // Every GGUF scheme with a shared `gpu_dequant_scheme_id` has a Metal
    // branch in `dequant_gguf.msl` — keep this in sync via the IR table.
    scheme.gpu_dequant_scheme_id().is_some()
}

/// Bind the buffer (arena or shared weight buffer) the K-quant / IQ / Q4_0
/// kernels read packed weights from, before encoding one of them: `w_q` is then
/// an offset into it.
pub(crate) fn bind_gguf_weight(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    w_buffer: &crate::mtl::Buffer,
) {
    enc.set_buffer(20, Some(w_buffer), 0);
}

/// Simdgroup-cooperative Q4_K_M GEMV. 32 threads share x reads and
/// produce 8 output columns each via `simd_sum`. Constraint:
/// `n_dim % 8 == 0` (caller enforces). Adapted from llama.cpp's
/// `kernel_mul_mv_q4_K_f32_impl`.
pub(crate) fn encode_q4k_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4k_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    // u64 byte offsets (task #50) — 12B Q4 activations sit past 4 GB.
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    // 4 simdgroups per threadgroup; each simdgroup handles Q4K_NR0 output rows.
    // MUST match `Q4K_NR0` in dequant_gguf.msl (2 → more threadgroups → the m=1
    // decode GEMV fills the GPU instead of starving it at 8% of peak).
    const NSG: u64 = 4;
    const Q4K_NR0: u64 = 2;
    let n_output_groups = (n_dim.div_ceil(Q4K_NR0 as usize)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Generate a simdgroup-cooperative decode-GEMV encoder. Every `_sg` GEMV
/// kernel takes the identical 6 buffers (arena, x_off, w_off, dst_off, k_dim,
/// n_dim) and dispatches `NSG` simdgroups per threadgroup, each producing `NR0`
/// output rows via `simd_sum`; only the pipeline field + `(NSG, NR0)` differ.
/// `(NSG, NR0)` MUST match the kernel's constants in `dequant_gguf.msl`. One
/// invocation per scheme (Q6_K/Q3_K reduce one row per simdgroup → NR0 = 1).
macro_rules! sg_mv_encoder {
    ($fn_name:ident, $pipe:ident, $nsg:expr, $nr0:expr) => {
        pub(crate) fn $fn_name(
            enc: &crate::mtl::ComputeCommandEncoderRef,
            k: &crate::kernels::Kernels,
            buffer: &crate::mtl::Buffer,
            x: usize,
            w_q: usize,
            dst: usize,
            k_dim: usize,
            n_dim: usize,
        ) {
            enc.set_compute_pipeline_state(&k.$pipe);
            enc.set_buffer(0, Some(buffer), 0);
            let x_u = x as u64;
            enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
            let w_u = w_q as u64;
            enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
            let d_u = dst as u64;
            enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
            let k_u = k_dim as u32;
            enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
            let n_u = n_dim as u32;
            enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
            const NSG: u64 = $nsg;
            const NR0: u64 = $nr0;
            let n_output_groups = (n_dim.div_ceil(NR0 as usize)) as u64;
            let n_threadgroups = n_output_groups.div_ceil(NSG);
            let grid = crate::mtl::MTLSize {
                width: n_threadgroups * NSG * 32,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: NSG * 32,
                height: 1,
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
    };
}

// One simdgroup-cooperative GEMV encoder per quant scheme. `_sg` kernels adapted
// from llama.cpp's `mul_mv_q*_f32` (32-thread `simd_sum` reduction). NR0 = rows
// per simdgroup; Q6_K/Q3_K reduce a whole 256-wide super-block row per simdgroup
// so they emit one row each (NR0 = 1).
sg_mv_encoder!(encode_q8_0_mv_f32_sg_arena, q8_0_mv_f32_sg, 4, 2);

/// Simdgroup Q8_0 GEMV (`NSG = 2`, `NR0 = 4`) on the arena.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mv_f32_sg_wb(enc, k, buffer, buffer, x, w_q, dst, k_dim, n_dim)
}

/// [`encode_q8_0_mv_f32_sg`] reading the weight from `w_buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_buffer(6, Some(w_buffer), 0);
    encode_q8_0_mv_f32_sg_arena(enc, k, buffer, x, w_q, dst, k_dim, n_dim);
}

/// `fp8b128_mv_f32_sg`: the `sg_mv_encoder!` shape (NSG = 2, NR0 = 4) plus the
/// format flag at buffer 6 (`e5`: E5M2 codes, else E4M3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fp8b128_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    e5: bool,
) {
    enc.set_compute_pipeline_state(&k.fp8b128_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let e5_u = u32::from(e5);
    enc.set_bytes(6, 4, &e5_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    const NSG: u64 = 2;
    const NR0: u64 = 4;
    let n_threadgroups = (n_dim.div_ceil(NR0 as usize) as u64).div_ceil(NSG);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n_threadgroups * NSG * 32,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: NSG * 32,
            height: 1,
            depth: 1,
        },
    );
}
sg_mv_encoder!(encode_q4_0_mv_f32_sg, q4_0_mv_f32_sg, 2, 4);
sg_mv_encoder!(encode_q4_1_mv_f32_sg, q4_1_mv_f32_sg, 2, 4);
sg_mv_encoder!(encode_q6k_mv_f32_sg, q6k_mv_f32_sg, 4, 1);
sg_mv_encoder!(encode_q3k_mv_f32_sg, q3k_mv_f32_sg, 4, 2);
sg_mv_encoder!(encode_q5k_mv_f32_sg, q5k_mv_f32_sg, 4, 2);

/// Fused Q4_K / Q6_K GEMM (`m > 1`, prefill): `C[m,n] = A[m,k] @ dequant(w)^T`
/// straight from the packed weight — no f32 scratch, no MPS sgemm. Grid is
/// `(n columns) × ceil(m / TM)` row-tiles; threadgroup = up to 64 columns.
/// Caller must guarantee `k_dim % 256 == 0`. Used for `m > 1` GgufQ4K/Q6K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qk_mm_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    // TM must match Q4K_MM_TM / Q6K_MM_TM in dequant_gguf.msl.
    const TM: u64 = 8;
    let row_tiles = (m_dim as u64).div_ceil(TM);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: row_tiles,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: (n_dim as u64).min(64),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Q4_K / Q5_K GEMM with the x tile staged in threadgroup memory —
/// `q4k_mm_f32_xs` / `q5k_mm_f32_xs`. Both share this dispatch: same TM, same
/// threadgroup width, only the packed block layout differs inside the kernel.
///
/// Same arguments as [`encode_qk_mm_f32`], but dispatched as THREADGROUPS: the
/// kernel has `threadgroup_barrier`s in its k loop, so the group size must be
/// exact and out-of-range columns are clamped inside the kernel rather than
/// dropped by the dispatch.
/// `q8_0_mm_f32_sg`: one 256-thread group per 64×64 output tile, row tiles
/// fastest. Must match `Q80_SG_T` in `dequant_gguf.msl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mm_f32_sg_wb(enc, k, buffer, buffer, x, w_q, dst, m_dim, k_dim, n_dim)
}

/// [`encode_q8_0_mm_f32_sg`] reading the weight from `w_buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mm_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q8_0_mm_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    let grid = crate::mtl::MTLSize {
        width: (m_dim as u64).div_ceil(T),
        height: (n_dim as u64).div_ceil(T),
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_qk_mm_f32_xs(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_qk_mm_f32_xs_wb(
        enc, pipeline, buffer, buffer, x, w_q, dst, m_dim, k_dim, n_dim,
    )
}

/// [`encode_qk_mm_f32_xs`] binding `w_buffer` at index 7 — read by
/// `q8_0_mm_f32_xs` (the K-quant xs kernels ignore it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qk_mm_f32_xs_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    // Must match Q{4,5}K_MMX_TM / Q{4,5}K_MMX_TG in dequant_gguf.msl.
    const TM: u64 = 8;
    const TG: u64 = 64;
    let grid = crate::mtl::MTLSize {
        width: (n_dim as u64).div_ceil(TG),
        height: (m_dim as u64).div_ceil(TM),
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: TG,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(grid, tg);
}

/// Fused Q4_K_M GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` in one
/// pass, skipping the f32 dequant scratch the dequant + MPS sgemm path
/// would write. Caller must guarantee `k_dim % 256 == 0`. Decode-only
/// (`m == 1`) — m > 1 still falls through to the legacy GPU path.
/// Generate a fused single-pass decode-GEMV encoder for one K-quant / block
/// scheme. Every such kernel takes the identical 6 buffers (arena, x_off,
/// w_off, dst_off, k_dim, n_dim) and dispatches one thread per output row —
/// only the `Kernels` pipeline field differs. One invocation per quant/precision
/// (e.g. `fused_mv_encoder!(encode_q3k_mv_f32, q3k_mv_f32)`); add a matching MSL
/// kernel + `Kernels` field and the whole encoder is generated.
macro_rules! fused_mv_encoder {
    ($fn_name:ident, $pipe:ident) => {
        pub(crate) fn $fn_name(
            enc: &crate::mtl::ComputeCommandEncoderRef,
            k: &crate::kernels::Kernels,
            buffer: &crate::mtl::Buffer,
            x: usize,
            w_q: usize,
            dst: usize,
            k_dim: usize,
            n_dim: usize,
        ) {
            enc.set_compute_pipeline_state(&k.$pipe);
            enc.set_buffer(0, Some(buffer), 0);
            let x_u = x as u64;
            enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
            let w_u = w_q as u64;
            enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
            let d_u = dst as u64;
            enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
            let k_u = k_dim as u32;
            enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
            let n_u = n_dim as u32;
            enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
            let grid = crate::mtl::MTLSize {
                width: n_dim as u64,
                height: 1,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 256.min(n_dim) as u64,
                height: 1,
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
    };
}

// One line per quant/precision — MSL kernel + `Kernels` field is all else needed.
fused_mv_encoder!(encode_q3k_mv_f32, q3k_mv_f32); // Q3_K_S trunk bulk weights
fused_mv_encoder!(encode_q6k_mv_f32, q6k_mv_f32); // Q6_K LM head

/// Fused Q5_K GEMV — same launch shape as `encode_q4k_mv_f32`.
/// Fused Q2_K GEMV — same launch shape as `encode_q4k_mv_f32`.
pub(crate) fn encode_q2k_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q2k_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` reading the packed
/// 1-bit weight directly. Decode-only (`m == 1`); caller guarantees
/// `k_dim % 128 == 0`. Skips the dequant-scratch + MPS sgemm path (whose shared
/// scratch races and zeros large-n Q1_0 outputs in the full Bonsai-27B graph).
pub(crate) fn encode_q5k_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q5k_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` reading the packed
/// 1-bit weight directly. Decode-only (`m == 1`); caller guarantees
/// `k_dim % 128 == 0`. Skips the dequant-scratch + MPS sgemm path (whose shared
/// scratch races and zeros large-n Q1_0 outputs in the full Bonsai-27B graph).
pub(crate) fn encode_q4k_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4k_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMV: `dst[n] = sum_k x[k] * dequant(w[n,k])` reading the packed
/// 1-bit weight directly. Decode-only (`m == 1`); caller guarantees
/// `k_dim % 128 == 0`. Skips the dequant-scratch + MPS sgemm path (whose shared
/// scratch races and zeros large-n Q1_0 outputs in the full Bonsai-27B graph).
pub(crate) fn encode_q1_0_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_mv_f32,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_mv_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    // Weight may live in the external weight buffer (large params) or the arena
    // (small params) — the caller resolves the tag and passes the raw offset.
    enc.set_buffer(7, Some(w_buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused G8_0 decode GEMV (Doses AI Pestle `token_embd` / lm_head).
///
/// Reads the packed weight directly — no f32 dequant scratch. Pestle's head is
/// `[248320, 5120]`, so the scratch path costs a ~5 GiB slab *and* re-runs the
/// whole dequant every decoded token. Constraints: `m == 1`, `k % 32 == 0`
/// (block size), `n % 8 == 0` (caller enforces).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_g8_0_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    enc.set_compute_pipeline_state(&k.g8_0_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_v = k_dim as u32;
    enc.set_bytes(4, 4, &k_v as *const u32 as *const _);
    let n_v = n_dim as u32;
    enc.set_bytes(5, 4, &n_v as *const u32 as *const _);
    let flags: u32 = u32::from(x_f16)
        | (u32::from(dst_f16) << 1)
        | (u32::from(rlx_ir::env::flag("RLX_METAL_G8_0_SCALAR")) << 2);
    enc.set_bytes(6, 4, &flags as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    // NSG=2 simdgroups per threadgroup, G8_NR0=8 rows per simdgroup.
    const NSG: u64 = 2;
    let n_output_groups = (n_dim.div_ceil(8)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Simdgroup-cooperative Q1_0 GEMV (llama.cpp `kernel_mul_mv_q1_0_f32`).
/// 32 threads share x reads and produce 8 outputs via `simd_sum`.
/// Constraint: `n_dim % 8 == 0` (caller enforces).
pub(crate) fn encode_q1_0_mv_f32_sg_flags(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_mv_f32_sg,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_mv_f32_sg,
        rlx_ir::QuantScheme::GgufPtq1_0 => {
            if rlx_ir::env::flag("RLX_METAL_PTQ1_0_INT_PIPE") {
                &k.ptq1_0_mv_f32_sg
            } else {
                &k.ptq1_0_mv_f32_sg_fp
            }
        }
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let (nsg, nr0) = match scheme {
        rlx_ir::QuantScheme::GgufPtq1_0 => (
            // Sweepable without a rebuild: RLX_METAL_PTQ1_0_NSG. Default 2,
            // matching the sibling Q1_0/Q2_0 kernels. 4 looked marginally
            // better in two of three partial readings but was never
            // separable from background load on the tuning machine, and an
            // unjustified default is worse than a boring one — see
            // `ptq1_0_gemv_bandwidth`, which settles it in one command on an
            // idle box.
            rlx_ir::env::parse_or("RLX_METAL_PTQ1_0_NSG", 2u64).clamp(1, 8),
            4usize,
        ),
        _ => (2u64, 8usize),
    };
    let flags: u32 = u32::from(x_f16)
        | (u32::from(dst_f16) << 1)
        // bit 2: fall back to the scalar byte inner loop (A/B only).
        | (u32::from(rlx_ir::env::flag("RLX_METAL_Q2_0_SCALAR")) << 2)
        // bits 8..16: simdgroups per threadgroup (PTQ1_0's kernel reads it).
        | ((nsg as u32 & 0xFF) << 8);
    enc.set_bytes(6, 4, &flags as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    // Simdgroups per threadgroup, and rows each accumulates. Both must match
    // the kernel's `*_NSG` / `*_NR0`. PTQ1_0 carries fewer rows (its dot
    // stages 17 floats of collapse coefficients per thread) and more
    // simdgroups, which is what hides the latency of its byte-wise loads.

    let nsg_v = nsg;
    #[allow(non_snake_case)]
    let NSG: u64 = nsg_v;
    let n_output_groups = (n_dim.div_ceil(nr0)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Shared-x dual Q1_0 GEMV (simdgroup): one `x` feed, two weight matrices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q1_0_dual_mv_f32_sg_flags(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w0_raw: usize,
    w1_raw: usize,
    dst0: usize,
    dst1: usize,
    k_dim: usize,
    n0: usize,
    n1: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_dual_mv_f32_sg,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_dual_mv_f32_sg,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w0_u = w0_raw as u64;
    enc.set_bytes(2, 8, &w0_u as *const u64 as *const _);
    let w1_u = w1_raw as u64;
    enc.set_bytes(3, 8, &w1_u as *const u64 as *const _);
    let d0_u = dst0 as u64;
    enc.set_bytes(4, 8, &d0_u as *const u64 as *const _);
    let d1_u = dst1 as u64;
    enc.set_bytes(5, 8, &d1_u as *const u64 as *const _);
    let dims: [u32; 4] = [
        k_dim as u32,
        n0 as u32,
        n1 as u32,
        u32::from(x_f16) | (u32::from(dst_f16) << 1),
    ];
    enc.set_bytes(6, 16, dims.as_ptr() as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    const NSG: u64 = 2;
    let n_max = n0.max(n1);
    let n_output_groups = (n_max.div_ceil(8)) as u64;
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused Q1_0 GEMM (`m > 1`, prefill): reads the packed 1-bit weight directly,
/// accumulating a TM=8 row tile per thread — replaces the dequant-to-f32 scratch
/// + MPS sgemm path for Q1_0. Caller guarantees `k_dim % 128 == 0`.
pub(crate) fn encode_q1_0_mm_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    let pipeline = match scheme {
        rlx_ir::QuantScheme::GgufQ1_0 => &k.q1_0_mm_f32,
        rlx_ir::QuantScheme::GgufQ2_0 => &k.q2_0_mm_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    const TM: u64 = 8;
    let row_tiles = (m_dim as u64).div_ceil(TM);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: row_tiles,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: (n_dim as u64).min(64),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused decode MLP gate+up packed GEMV dispatch (`m == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_mlp_gate_up_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let g_u = gate_w as u64;
    enc.set_bytes(2, 8, &g_u as *const u64 as *const _);
    let u_u = up_w as u64;
    enc.set_bytes(3, 8, &u_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused decode MLP gate+up packed GEMV with SwiGLU epilogue (`m == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_mlp_gate_up_swiglu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scheme: rlx_ir::quant::QuantScheme,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    use rlx_ir::quant::QuantScheme;
    let pipeline = match scheme {
        QuantScheme::GgufQ4K => &k.q4k_swiglu_mv_f32,
        QuantScheme::GgufQ5_0 => &k.q5_0_swiglu_mv_f32,
        other => panic!("encode_fused_mlp_gate_up_swiglu: unsupported {other:?}"),
    };
    encode_fused_mlp_gate_up_mv_f32(enc, pipeline, buffer, x, gate_w, up_w, dst, k_dim, n_dim);
}

/// Fused Q1_0 gate+up+SwiGLU (`m == 1`). Weights in `w_buffer` (arena or external).
/// Uses simdgroup cooperative GEMV when `n_dim % 8 == 0` (Bonsai dims).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q1_0_swiglu_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    gate_raw: usize,
    up_raw: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
) {
    let use_sg = n_dim.is_multiple_of(8)
        && match scheme {
            rlx_ir::QuantScheme::GgufQ1_0 => !rlx_ir::env::flag("RLX_METAL_Q1_0_SG_DISABLE"),
            rlx_ir::QuantScheme::GgufQ2_0 => !rlx_ir::env::flag("RLX_METAL_Q2_0_SG_DISABLE"),
            _ => false,
        };
    let pipeline = match (scheme, use_sg) {
        (rlx_ir::QuantScheme::GgufQ1_0, true) => &k.q1_0_swiglu_mv_f32_sg,
        (rlx_ir::QuantScheme::GgufQ1_0, false) => &k.q1_0_swiglu_mv_f32,
        (rlx_ir::QuantScheme::GgufQ2_0, true) => &k.q2_0_swiglu_mv_f32_sg,
        (rlx_ir::QuantScheme::GgufQ2_0, false) => &k.q2_0_swiglu_mv_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let g_u = gate_raw as u64;
    enc.set_bytes(2, 8, &g_u as *const u64 as *const _);
    let u_u = up_raw as u64;
    enc.set_bytes(3, 8, &u_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    if use_sg {
        let flags: u32 = u32::from(x_f16)
        | (u32::from(dst_f16) << 1)
        // bit 2: fall back to the scalar byte inner loop (A/B only).
        | (u32::from(rlx_ir::env::flag("RLX_METAL_Q2_0_SCALAR")) << 2);
        enc.set_bytes(8, 4, &flags as *const u32 as *const _);
        const NSG: u64 = 2;
        let n_output_groups = (n_dim.div_ceil(8)) as u64;
        let n_threadgroups = n_output_groups.div_ceil(NSG);
        let grid = crate::mtl::MTLSize {
            width: n_threadgroups * NSG * 32,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: NSG * 32,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        let grid = crate::mtl::MTLSize {
            width: n_dim as u64,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 256.min(n_dim) as u64,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

/// Fused Q1_0 down GEMV + residual add (`m == 1`).
/// Uses simdgroup cooperative GEMV when `n_dim % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q1_0_mv_residual_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    scheme: rlx_ir::QuantScheme,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_raw: usize,
    res: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    x_f16: bool,
    dst_f16: bool,
    res_f16: bool,
) {
    let use_sg = n_dim.is_multiple_of(8)
        && match scheme {
            rlx_ir::QuantScheme::GgufQ1_0 => !rlx_ir::env::flag("RLX_METAL_Q1_0_SG_DISABLE"),
            rlx_ir::QuantScheme::GgufQ2_0 => !rlx_ir::env::flag("RLX_METAL_Q2_0_SG_DISABLE"),
            _ => false,
        };
    let pipeline = match (scheme, use_sg) {
        (rlx_ir::QuantScheme::GgufQ1_0, true) => &k.q1_0_mv_residual_f32_sg,
        (rlx_ir::QuantScheme::GgufQ1_0, false) => &k.q1_0_mv_residual_f32,
        (rlx_ir::QuantScheme::GgufQ2_0, true) => &k.q2_0_mv_residual_f32_sg,
        (rlx_ir::QuantScheme::GgufQ2_0, false) => &k.q2_0_mv_residual_f32,
        _ => unreachable!(),
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_raw as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let r_u = res as u64;
    enc.set_bytes(4, 8, &r_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    if use_sg {
        let flags: u32 = u32::from(x_f16) | (u32::from(dst_f16) << 1) | (u32::from(res_f16) << 2);
        enc.set_bytes(8, 4, &flags as *const u32 as *const _);
        const NSG: u64 = 2;
        let n_output_groups = (n_dim.div_ceil(8)) as u64;
        let n_threadgroups = n_output_groups.div_ceil(NSG);
        let grid = crate::mtl::MTLSize {
            width: n_threadgroups * NSG * 32,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: NSG * 32,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        let grid = crate::mtl::MTLSize {
            width: n_dim as u64,
            height: 1,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 256.min(n_dim) as u64,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

/// Fused decode MLP gate+up packed GEMV with GELU-approx epilogue (`m == 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fused_mlp_gate_up_gelu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scheme: rlx_ir::quant::QuantScheme,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    use rlx_ir::quant::QuantScheme;
    let pipeline = match scheme {
        QuantScheme::GgufQ4K => &k.q4k_gelu_mv_f32,
        QuantScheme::GgufQ5_0 => &k.q5_0_gelu_mv_f32,
        other => panic!("encode_fused_mlp_gate_up_gelu: unsupported {other:?}"),
    };
    encode_fused_mlp_gate_up_mv_f32(enc, pipeline, buffer, x, gate_w, up_w, dst, k_dim, n_dim);
}

/// Fused decode MLP down-projection GEMV + residual add (`m == 1`).
/// `dst[j] = res[j] + down(x)[j]`. `pipeline` selects Q4_K / Q5_0 / Q6_K.
/// one thread per output column. Caller guarantees `k_dim % 256 == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q4k_mv_residual_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    res: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let r_u = res as u64;
    enc.set_bytes(4, 8, &r_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Simdgroup-cooperative Q4_K down+residual GEMV (`m == 1`). Same result as
/// `encode_q4k_mv_residual_f32` but ~5× the bandwidth: NSG=4 simdgroups per
/// threadgroup, Q4K_NR0=2 rows each, 32 lanes cooperate per row. Dispatch grid
/// MUST match `q4k_mv_residual_f32_sg` (`nr0` = 2 rows a simdgroup) and
/// `q6k_mv_residual_f32_sg` (1) in dequant_gguf.msl.
pub(crate) fn encode_qk_mv_residual_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    res: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
    nr0: u64,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let r_u = res as u64;
    enc.set_bytes(4, 8, &r_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const NSG: u64 = 4;
    let n_output_groups = (n_dim as u64).div_ceil(nr0);
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Simdgroup-cooperative Q4_K gate+up+SwiGLU GEMV (`m == 1`). Same result as
/// `encode_fused_mlp_gate_up_swiglu` (Q4_K path) but ~5× the bandwidth; shares
/// the x slice across the gate and up reductions. Dispatch grid MUST match
/// `q4k_swiglu_mv_f32_sg` in dequant_gguf.msl.
pub(crate) fn encode_q4k_glu_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    x: usize,
    gate_w: usize,
    up_w: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let g_u = gate_w as u64;
    enc.set_bytes(2, 8, &g_u as *const u64 as *const _);
    let u_u = up_w as u64;
    enc.set_bytes(3, 8, &u_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const NSG: u64 = 4;
    const NR0: u64 = 2;
    let n_output_groups = (n_dim as u64).div_ceil(NR0);
    let n_threadgroups = n_output_groups.div_ceil(NSG);
    let grid = crate::mtl::MTLSize {
        width: n_threadgroups * NSG * 32,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: NSG * 32,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_q4_0_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4_0_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_q4_1_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q4_1_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_q8_0_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    encode_q8_0_mv_f32_wb(enc, k, buffer, buffer, x, w_q, dst, k_dim, n_dim)
}

/// Whether [`encode_grouped_mv_routed`] covers `scheme` at width `k_dim`.
pub(crate) fn grouped_mv_routed_ok(scheme: rlx_ir::quant::QuantScheme, k_dim: usize) -> bool {
    if rlx_ir::env::flag("RLX_METAL_ROUTED_MV_DISABLE")
        || rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE")
    {
        return false;
    }
    match scheme {
        rlx_ir::quant::QuantScheme::GgufQ8_0 => k_dim.is_multiple_of(32),
        rlx_ir::quant::QuantScheme::GgufNVFP4 => {
            k_dim.is_multiple_of(64) && !rlx_ir::env::flag("RLX_METAL_NVFP4_MV_DISABLE")
        }
        rlx_ir::quant::QuantScheme::GgufQ5K => k_dim.is_multiple_of(256),
        // `bf16_row_dot` steps four values at a time.
        rlx_ir::quant::QuantScheme::GgufBF16 => k_dim.is_multiple_of(4),
        s if routed_row_dot_reads_lut(s).is_some() => {
            k_dim.is_multiple_of(s.gguf_block_size() as usize)
        }
        _ => false,
    }
}

/// For a scheme with a `DQ_MV_ROUTED` kernel in `dequant_gguf.msl`, whether
/// that kernel reads the IQ codebook (buffer 10).
fn routed_row_dot_reads_lut(scheme: rlx_ir::quant::QuantScheme) -> Option<bool> {
    use rlx_ir::quant::QuantScheme as Q;
    match scheme {
        Q::GgufQ3K | Q::GgufIQ4NL | Q::GgufMXFP4 | Q::GgufQ2_0G64 | Q::GgufBF16 => Some(false),
        Q::GgufIQ2XXS
        | Q::GgufIQ2XS
        | Q::GgufIQ2S
        | Q::GgufIQ3XXS
        | Q::GgufIQ3S
        | Q::GgufIQ1S
        | Q::GgufIQ1M => Some(true),
        _ => None,
    }
}

/// MoE GEMV for `m` rows in one dispatch, row `r` against expert
/// `expert_idx[r]` (f32, read on the GPU) of the bank at `w_q` in `w_buffer`.
/// Unlike [`encode_dequant_grouped_matmul_gguf_per_row`] it needs no host read
/// of the routing, so no flush of the command buffer before it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_grouped_mv_routed(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    use rlx_ir::quant::QuantScheme as Q;
    let pipeline = match scheme {
        Q::GgufQ8_0 => &k.q8_0_mv_routed_f32,
        Q::GgufNVFP4 => &k.nvfp4_mv_routed_f32,
        Q::GgufQ5K => &k.q5k_mv_routed_f32_sg,
        Q::GgufQ3K => &k.q3k_mv_routed_f32,
        Q::GgufIQ4NL => &k.iq4_nl_mv_routed_f32,
        Q::GgufMXFP4 => &k.mxfp4_mv_routed_f32,
        Q::GgufQ2_0G64 => &k.q2_0_g64_mv_routed_f32,
        Q::GgufIQ2XXS => &k.iq2_xxs_mv_routed_f32,
        Q::GgufIQ2XS => &k.iq2_xs_mv_routed_f32,
        Q::GgufIQ2S => &k.iq2_s_mv_routed_f32,
        Q::GgufIQ3XXS => &k.iq3_xxs_mv_routed_f32,
        Q::GgufIQ3S => &k.iq3_s_mv_routed_f32,
        Q::GgufIQ1S => &k.iq1_s_mv_routed_f32,
        Q::GgufIQ1M => &k.iq1_m_mv_routed_f32,
        Q::GgufBF16 => &k.bf16_mv_routed_f32,
        _ => unreachable!("routed GEMV scheme guard"),
    };
    if routed_row_dot_reads_lut(scheme) == Some(true) {
        enc.set_buffer(10, Some(k.iq_grid_buffer()), 0);
    }
    let slab = ((k_dim * n) / scheme.gguf_block_size() as usize
        * scheme.gguf_block_bytes() as usize) as u64;
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [input as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u, e_u) = (k_dim as u32, n as u32, num_experts as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(w_buffer), 0);
    let idx_u = expert_idx as u64;
    enc.set_bytes(7, 8, &idx_u as *const u64 as *const _);
    enc.set_bytes(8, 8, &slab as *const u64 as *const _);
    enc.set_bytes(9, 4, &e_u as *const u32 as *const _);
    // Q8_0's routed kernel is simdgroup-cooperative: one 128-thread group per
    // (8-column band, row), so it is launched by threadgroup. Every other
    // routed scheme still runs one thread per output element.
    if matches!(scheme, Q::GgufQ8_0 | Q::GgufQ5K) {
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (n as u64).div_ceil(8),
                height: m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: m as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused NVFP4 GEMV (`k % 64 == 0`), weight from `w_buffer` (the arena or
/// the shared weight buffer, `w_q` an offset into it).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mv_f32_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.nvfp4_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u) = (k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(w_buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// [`encode_q8_0_mv_f32`] reading the weight from `w_buffer` (the shared
/// weight buffer, `w_q` a raw offset into it) instead of the arena.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q8_0_mv_f32_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.q8_0_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(6, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq4_nl_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq4_nl_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq2_xxs_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq2_xxs_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Codebook weight-synthesis matmul. One thread per output column `gid ∈ [0,n)`;
/// the kernel loops over the `m` rows internally. `x`, `codebook`, `dst` are f32
/// arena tensors; `indices` is a packed U8 arena tensor (1 byte/elem).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_matmul(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    indices: usize,
    codebook: usize,
    dst: usize,
    m: u32,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
    num_entries: u32,
    half: bool,
) {
    let split_k = m <= 8; // decode / small-M → split-K; else one-thread-per-output
    enc.set_compute_pipeline_state(match (split_k, half) {
        (true, false) => &k.synth_matmul_codebook,
        (true, true) => &k.synth_matmul_codebook_h,
        (false, false) => &k.synth_matmul_codebook_mm,
        (false, true) => &k.synth_matmul_codebook_mm_h,
    });
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let i_u = indices as u64;
    enc.set_bytes(2, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(3, 8, &c_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(5, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(7, 4, &entry_dim as *const u32 as *const _);
    enc.set_bytes(8, 4, &num_entries as *const u32 as *const _);
    enc.set_bytes(9, 4, &m as *const u32 as *const _);
    // Small M / decode: split-K — grid (32 lanes × n × m); each SIMD group's 32
    // lanes cooperate over the k-blocks + simd_sum, so the GPU isn't starved at
    // M=1. Large M: one thread per output element (n·m already saturates; split-K
    // there just adds reduction overhead).
    let (grid, tg) = if split_k {
        const KSPLIT: u64 = 32;
        (
            crate::mtl::MTLSize {
                width: KSPLIT,
                height: n_dim as u64,
                depth: m as u64,
            },
            crate::mtl::MTLSize {
                width: KSPLIT,
                height: 8u64.min(n_dim as u64).max(1),
                depth: 1,
            },
        )
    } else {
        // One thread per output element (fused prefill kernel; MPS wins here but
        // this is the correct all-shapes fallback).
        let tgh = 8u64.min(m as u64).max(1);
        let tgw = (256 / tgh).min(n_dim as u64).max(1);
        (
            crate::mtl::MTLSize {
                width: n_dim as u64,
                height: m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tgw,
                height: tgh,
                depth: 1,
            },
        )
    };
    enc.dispatch_threads(grid, tg);
}

/// Threadgroup-tiled fused codebook matmul (`simdgroup_float8x8` MMAs). A 32×32
/// output tile per threadgroup (16 simdgroups × 32 threads = 512), reconstructing
/// the weight tile on-chip from u8 indices + the L1 codebook — no dense-weight DRAM
/// materialization, no MPS launch. Targets the medium-M regime where recon→MPS's
/// fixed reconstruct→scratch→MPS cost dominates. f32 only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_matmul_tiled(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    indices: usize,
    codebook: usize,
    dst: usize,
    m: u32,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
    num_entries: u32,
    f16: bool,
) {
    enc.set_compute_pipeline_state(if f16 {
        &k.synth_matmul_codebook_tiled_h
    } else {
        &k.synth_matmul_codebook_tiled
    });
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let i_u = indices as u64;
    enc.set_bytes(2, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(3, 8, &c_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(4, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(5, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(7, 4, &entry_dim as *const u32 as *const _);
    enc.set_bytes(8, 4, &num_entries as *const u32 as *const _);
    enc.set_bytes(9, 4, &m as *const u32 as *const _);
    // One 64×64 output tile per threadgroup; 512 threads = 16 simdgroups (4×4),
    // each computing a 16×16 sub-tile (2×2 grid of 8×8 accumulators).
    let tg_count = crate::mtl::MTLSize {
        width: n_dim.div_ceil(64) as u64,
        height: m.div_ceil(64) as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32,
        height: 16,
        depth: 1,
    };
    enc.dispatch_thread_groups(tg_count, tg);
}

/// Reconstruct the dense f32 weight Wᵀ[n,k] from u8 indices + f32 codebook into
/// the arena scratch at `w_scratch` — the weight-only half of the m>8 recon→MPS
/// prefill path. Pair with `encode_mps_sgemm_bt(x, w_scratch, dst, m, k, n)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_reconstruct(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    indices: usize,
    codebook: usize,
    w_scratch: usize,
    k_dim: u32,
    n_dim: u32,
    entry_dim: u32,
) {
    enc.set_compute_pipeline_state(&k.synth_reconstruct);
    enc.set_buffer(0, Some(buffer), 0);
    let i_u = indices as u64;
    enc.set_bytes(1, 8, &i_u as *const u64 as *const _);
    let c_u = codebook as u64;
    enc.set_bytes(2, 8, &c_u as *const u64 as *const _);
    let w_u = w_scratch as u64;
    enc.set_bytes(3, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &entry_dim as *const u32 as *const _);
    let nb = k_dim / entry_dim.max(1);
    let grid = crate::mtl::MTLSize {
        width: nb as u64,
        height: n_dim as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 32u64.min(nb as u64).max(1),
        height: 8u64.min(n_dim as u64).max(1),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// KAN Gaussian-RBF spline activation. One thread per output element
/// `gid ∈ [0, rows·channels)`; channel `c = gid % channels`. `x`, `coeff`,
/// `dst` are f32 arena tensors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_spline_activation(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    coeff: usize,
    dst: usize,
    total: u32,
    channels: u32,
    num_basis: u32,
    grid_min: f32,
    grid_max: f32,
) {
    enc.set_compute_pipeline_state(&k.spline_activation);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let c_u = coeff as u64;
    enc.set_bytes(2, 8, &c_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    enc.set_bytes(4, 4, &total as *const u32 as *const _);
    enc.set_bytes(5, 4, &channels as *const u32 as *const _);
    enc.set_bytes(6, 4, &num_basis as *const u32 as *const _);
    enc.set_bytes(7, 4, &grid_min as *const f32 as *const _);
    enc.set_bytes(8, 4, &grid_max as *const f32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: total as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Fused synth backward: `dx` (`[m,k] = upstream·Ŵᵀ`, reconstruct-in-loop) or
/// `d_codebook` (`[num_entries, entry_dim]`, scatter-free block scan). One
/// dispatch, no tiling — see MSL `synth_bwd_dx` / `synth_bwd_codebook`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_synth_bwd(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    indices: usize,
    codebook: usize,
    upstream: usize,
    dst: usize,
    m: u32,
    n: u32,
    k_dim: u32,
    entry_dim: u32,
    num_entries: u32,
    dx: bool,
) {
    let d = entry_dim;
    let up = upstream as u64;
    let idx = indices as u64;
    let ds = dst as u64;
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, 8, &up as *const u64 as *const _);
    enc.set_bytes(2, 8, &idx as *const u64 as *const _);
    if dx {
        // buffer(3) = codebook; grid = (k, m).
        enc.set_compute_pipeline_state(&k.synth_bwd_dx);
        let cb = codebook as u64;
        enc.set_bytes(3, 8, &cb as *const u64 as *const _);
        enc.set_bytes(4, 8, &ds as *const u64 as *const _);
        enc.set_bytes(5, 4, &m as *const u32 as *const _);
        enc.set_bytes(6, 4, &n as *const u32 as *const _);
        enc.set_bytes(7, 4, &k_dim as *const u32 as *const _);
        enc.set_bytes(8, 4, &d as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: k_dim as u64,
            height: m as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: 16.min(k_dim as u64).max(1),
            height: 16,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        // buffer(3) = x; grid = (entry_dim, num_entries).
        enc.set_compute_pipeline_state(&k.synth_bwd_codebook);
        let xx = x as u64;
        enc.set_bytes(3, 8, &xx as *const u64 as *const _);
        enc.set_bytes(4, 8, &ds as *const u64 as *const _);
        enc.set_bytes(5, 4, &m as *const u32 as *const _);
        enc.set_bytes(6, 4, &n as *const u32 as *const _);
        enc.set_bytes(7, 4, &k_dim as *const u32 as *const _);
        enc.set_bytes(8, 4, &d as *const u32 as *const _);
        enc.set_bytes(9, 4, &num_entries as *const u32 as *const _);
        let grid = crate::mtl::MTLSize {
            width: d as u64,
            height: num_entries as u64,
            depth: 1,
        };
        let tg = crate::mtl::MTLSize {
            width: (d as u64).max(1),
            height: 64,
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    }
}

pub(crate) fn encode_iq2_xs_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq2_xs_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq3_xxs_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq3_xxs_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq2_s_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq2_s_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq3_s_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq3_s_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_iq1_s_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq1_s_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// [`iq4_xs_mv_f32_sg`](crate::kernels::Kernels::iq4_xs_mv_f32_sg): one row
/// per simdgroup, `IQ4XS_NSG` (4) rows per threadgroup; `k_dim % 256 == 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_iq4_xs_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    const NSG: u64 = 4;
    enc.set_compute_pipeline_state(&k.iq4_xs_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u) = (k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(NSG),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32 * NSG,
            height: 1,
            depth: 1,
        },
    );
}

/// [`bf16_mv_f32_sg`](crate::kernels::Kernels::bf16_mv_f32_sg): one row per
/// simdgroup, 4 per threadgroup, the weight read from `w_buffer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_bf16_mv_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    const NSG: u64 = 4;
    debug_assert!(k_dim.is_multiple_of(8) && w_q.is_multiple_of(16));
    enc.set_compute_pipeline_state(&k.bf16_mv_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (k_u, n_u) = (k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(w_buffer), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(NSG),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32 * NSG,
            height: 1,
            depth: 1,
        },
    );
}

/// [`bf16_mm_f32_sg`](crate::kernels::Kernels::bf16_mm_f32_sg): `m > 1` BF16
/// GEMM (8 rows of M per threadgroup, 4 simdgroups = 4 output columns), reading
/// weights from `w_buffer` with 64-bit offsets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_bf16_mm_f32_sg(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    const NSG: u64 = 4;
    const TM: u64 = 8;
    debug_assert!(k_dim.is_multiple_of(8) && w_q.is_multiple_of(16));
    enc.set_compute_pipeline_state(&k.bf16_mm_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    for (i, v) in [x as u64, w_q as u64, dst as u64].iter().enumerate() {
        enc.set_bytes(1 + i as u64, 8, v as *const u64 as *const _);
    }
    let (m_u, k_u, n_u) = (m_dim as u32, k_dim as u32, n_dim as u32);
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(7, Some(w_buffer), 0);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(NSG),
            height: (m_dim as u64).div_ceil(TM),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 32 * NSG,
            height: 1,
            depth: 1,
        },
    );
}

/// The `m == 1` GEMV of a GGUF `DequantMatMul` scheme that reads the packed
/// weight in place: the multiple `k` must be and the setting that turns it
/// off. Only schemes whose GEMV is taken from every buffer the weight can sit
/// in (BF16 and Q8_0 also from the shared weight buffer).
fn gguf_decode_gemv(scheme: rlx_ir::QuantScheme) -> Option<(usize, &'static str)> {
    use rlx_ir::QuantScheme as Q;
    Some(match scheme {
        Q::GgufQ2K => (256, "RLX_METAL_Q2K_FUSED_DISABLE"),
        Q::GgufQ3K => (256, "RLX_METAL_Q3K_FUSED_DISABLE"),
        Q::GgufQ4K => (256, "RLX_METAL_Q4K_FUSED_DISABLE"),
        Q::GgufQ5K => (256, "RLX_METAL_Q5K_FUSED_DISABLE"),
        Q::GgufQ6K => (256, "RLX_METAL_Q6K_FUSED_DISABLE"),
        Q::GgufQ8_0 => (32, "RLX_METAL_Q80_FUSED_DISABLE"),
        Q::GgufIQ4XS => (256, "RLX_METAL_IQ4XS_FUSED_DISABLE"),
        Q::GgufBF16 => (8, "RLX_METAL_BF16_MV_DISABLE"),
        _ => return None,
    })
}

/// Whether a GGUF `DequantMatMul` at `(m, k)` runs the decode GEMV of
/// [`gguf_decode_gemv`] and so needs no dequant scratch. The compile-time
/// scratch size and the run-time dispatch both ask this, so they cannot
/// disagree: before, every one of these GEMVs still reserved the `k · n` f32
/// slab of the dequant path it skips — an LM head's 1.85 GB in each of
/// Inkling-2's executables. BF16 also needs f32 input and output.
/// Output rows (weight rows) per tile of a GGUF dequant→MPS GEMM over a
/// `[n, k]` weight: the f32 tile stays within `RLX_METAL_DEQUANT_TILE_BYTES`
/// (default 64 MiB; 0 = the whole weight). Without it the one shared scratch
/// is sized for the widest weight — an LM head's `k · n` f32 (Qwen3-0.6B's
/// tied head: 622 MB) — for every prefill.
pub(crate) fn gguf_scratch_tile_rows(k: usize, n: usize) -> usize {
    let budget: usize = rlx_ir::env::parse_or("RLX_METAL_DEQUANT_TILE_BYTES", 64 << 20);
    if budget == 0 || k == 0 {
        return n;
    }
    (budget / (k * std::mem::size_of::<f32>())).clamp(1, n.max(1))
}

/// The `m > 1` cap of the fused K-quant / Q8_0 GEMMs: the encoder's
/// `q4k_gemm_max_m` (`RLX_METAL_Q4K_GEMM_MAX_M`, else 96 with the staged
/// kernels, 32 without).
pub(crate) fn gguf_fused_gemm_max_m() -> usize {
    match rlx_ir::env::var("RLX_METAL_Q4K_GEMM_MAX_M").and_then(|v| v.parse().ok()) {
        Some(v) => v,
        None if !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_XS_DISABLE") => 96,
        None => 32,
    }
}

/// Whether an `m > 1` GGUF matmul runs a fused GEMM that reads the packed
/// weight (`use_fused_q{4k,5k,6k}_mm`, `use_fused_q8_0_mm_xs`, `use_q8_0_mm_sg`
/// in the encoder), so it needs no f32 dequant scratch. Lockstep with those
/// gates: a run of `m ≤` the cap (raised through `RLX_METAL_Q4K_GEMM_MAX_M`)
/// over these schemes no longer reserves the widest weight's f32 slab.
pub(crate) fn gguf_fused_gemm_taken(scheme: rlx_ir::QuantScheme, m: usize, k: usize) -> bool {
    use rlx_ir::QuantScheme as Q;
    if m <= 1 || crate::runtime_config().dequant_gpu_disable {
        return false;
    }
    let capped = m <= gguf_fused_gemm_max_m() && k.is_multiple_of(256);
    match scheme {
        Q::GgufQ4K => capped && !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE"),
        Q::GgufQ5K => capped && !rlx_ir::env::flag("RLX_METAL_Q5K_GEMM_DISABLE"),
        Q::GgufQ6K => capped && !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE"),
        Q::GgufBF16 => {
            m > 1 && k.is_multiple_of(8) && !rlx_ir::env::flag("RLX_METAL_BF16_MV_DISABLE")
        }
        Q::GgufQ8_0 => {
            !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_DISABLE")
                && (capped
                    || (m >= 48
                        && k.is_multiple_of(32)
                        && !rlx_ir::env::flag("RLX_METAL_Q8_0_GEMM_SG_DISABLE")))
        }
        _ => false,
    }
}

pub(crate) fn gguf_decode_gemv_taken(
    scheme: rlx_ir::QuantScheme,
    m: usize,
    k: usize,
    f32_io: bool,
) -> bool {
    m == 1
        && !crate::runtime_config().dequant_gpu_disable
        && (f32_io || scheme != rlx_ir::QuantScheme::GgufBF16)
        && gguf_decode_gemv(scheme)
            .is_some_and(|(qk, off)| k.is_multiple_of(qk) && !rlx_ir::env::flag(off))
}

pub(crate) fn encode_iq1_m_mv_f32(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.iq1_m_mv_f32);
    enc.set_buffer(0, Some(buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(4, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(5, 4, &n_u as *const u32 as *const _);
    enc.set_buffer(6, Some(k.iq_grid_buffer()), 0);
    let grid = crate::mtl::MTLSize {
        width: n_dim as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(n_dim) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_dequant_gguf(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    w_q: usize,
    dst: usize,
    scheme: rlx_ir::quant::QuantScheme,
    k_dim: usize,
    n_dim: usize,
) {
    let block_elems = scheme.gguf_block_size() as usize;
    let total = k_dim * n_dim;
    let num_blocks = total / block_elems.max(1);
    let scheme_id = gguf_scheme_id(scheme);
    // 12B Q4 GGUF activations sit at arena offsets > 4 GB. u32 cast on a
    // ~14 GB byte offset silently truncates the high bits and the dequant
    // kernel reads garbage from a wrap-around pointer — producing Q4K output
    // with values up to 1.2e11 and sparse NaN (task #50). Pass offsets as u64.
    let dst_f32 = (dst / 4) as u64;
    let w_u = w_q as u64;
    enc.set_compute_pipeline_state(&k.dequant_gguf);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(1, 8, &w_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &dst_f32 as *const u64 as *const _);
    enc.set_bytes(3, 4, &scheme_id as *const u32 as *const _);
    let nb = num_blocks as u32;
    enc.set_bytes(4, 4, &nb as *const u32 as *const _);
    // buffer(5): IQ grid LUTs (KMASK | KSIGNS | KGRID_IQ2XXS | ... |
    // KGRID_IQ1S). Schemes 0..=11 ignore it. See `crate::kernels::iq_grid_buffer`.
    let lut = k.iq_grid_buffer();
    enc.set_buffer(5, Some(lut), 0);
    enc.set_buffer(6, Some(w_buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: num_blocks as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(num_blocks) as u64,
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// True when MoE grouped matmul can dispatch per-token fused kernels onto the
/// parent compute encoder (no host sort / pack / unpermute, no private cmd_buf).
pub(crate) fn dequant_grouped_can_encode_per_row(
    scheme: rlx_ir::quant::QuantScheme,
    k_dim: usize,
) -> bool {
    if rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE") {
        return false;
    }
    match scheme {
        rlx_ir::quant::QuantScheme::GgufQ4_0 | rlx_ir::quant::QuantScheme::GgufQ8_0 => {
            k_dim.is_multiple_of(32)
        }
        rlx_ir::quant::QuantScheme::GgufQ4K => {
            k_dim.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE")
        }
        rlx_ir::quant::QuantScheme::GgufQ6K => {
            k_dim.is_multiple_of(256) && !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")
        }
        // Reads the packed blocks directly instead of dequantizing each
        // routed expert to an f32 slab first. Off: RLX_METAL_NVFP4_MV_DISABLE.
        rlx_ir::quant::QuantScheme::GgufNVFP4 => {
            k_dim.is_multiple_of(64) && !rlx_ir::env::flag("RLX_METAL_NVFP4_MV_DISABLE")
        }
        _ => false,
    }
}

/// Per-token fused MoE GEMV/GEMM on an existing encoder. Writes `dst` in the
/// original token order so callers do not need host unpermute or a mid-pipeline
/// `wait_until_completed`. `expert_idx` must already be resident in `buffer`
/// (host-uploaded or previously synced).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_dequant_grouped_matmul_gguf_per_row(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    debug_assert!(dequant_grouped_can_encode_per_row(scheme, k_dim));
    bind_gguf_weight(enc, w_buffer);
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k_dim * n) / block_elems * block_bytes;
    let use_q4k_sg = matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
        && n.is_multiple_of(8)
        && !rlx_ir::env::flag("RLX_METAL_Q4K_SG_DISABLE");
    let base = buffer.contents() as *const u8;
    let idx_host =
        unsafe { std::slice::from_raw_parts(base.add(expert_idx).aligned_cast::<f32>(), m) };
    for row in 0..m {
        let e = idx_host[row] as usize;
        debug_assert!(e < num_experts, "expert_idx[{row}]={e} >= {num_experts}");
        let x_off = input + row * k_dim * 4;
        let y_off = dst + row * n * 4;
        let w_off = w_q + e * slab_bytes;
        match scheme {
            rlx_ir::quant::QuantScheme::GgufQ8_0 => {
                encode_q8_0_mv_f32_wb(enc, k, buffer, w_buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufNVFP4 => {
                encode_nvfp4_mv_f32_wb(enc, k, buffer, w_buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ4_0 => {
                encode_q4_0_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ4K if use_q4k_sg => {
                encode_q4k_mv_f32_sg(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ4K => {
                encode_q4k_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
            }
            rlx_ir::quant::QuantScheme::GgufQ6K => {
                encode_qk_mm_f32(enc, &k.q6k_mm_f32, buffer, x_off, w_off, y_off, 1, k_dim, n)
            }
            _ => unreachable!("per-row grouped scheme guard"),
        }
    }
}

pub(crate) fn encode_dequant_grouped_matmul_gguf(
    queue: &crate::mtl::CommandQueueRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    scratch_off: usize,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab_bytes = (k_dim * n) / block_elems * block_bytes;

    let base = buffer.contents() as *const u8;
    unsafe {
        let x_host = std::slice::from_raw_parts(base.add(input).aligned_cast::<f32>(), m * k_dim);
        let idx_host = std::slice::from_raw_parts(base.add(expert_idx).aligned_cast::<f32>(), m);
        let (packed_in, original_pos, offsets) =
            rlx_cpu::gguf_matmul::grouped_moe_sort_plan(x_host, idx_host, m, k_dim, num_experts);

        let dequant_off = scratch_off;
        let pack_in_off = scratch_off + k_dim * n * 4;
        let pack_out_off = scratch_off + (k_dim * n + m * k_dim) * 4;

        std::ptr::copy_nonoverlapping(
            packed_in.as_ptr(),
            base.add(pack_in_off).aligned_cast::<f32>().cast_mut(),
            packed_in.len(),
        );

        // Fast paths that skip full-slab f32 dequant + MPS sgemm:
        // - Singleton experts (typical MoE decode, m=top_k): fused GEMV for
        //   Q4_0 / Q8_0 / Q4_K, or Q6_K via the fused mm kernel at m=1.
        // - Multi-token expert groups (Q4_K / Q6_K): fused GEMM per expert.
        // Off-switch: RLX_METAL_GROUPED_GEMV_DISABLE=1 (falls back to MPS).
        let all_singleton = (0..num_experts).all(|e| {
            let c = offsets[e + 1] - offsets[e];
            c == 0 || c == 1
        });
        let fused_off = rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE");
        let use_fused_q40_gemv = !fused_off
            && all_singleton
            && k_dim.is_multiple_of(32)
            && matches!(
                scheme,
                rlx_ir::quant::QuantScheme::GgufQ4_0 | rlx_ir::quant::QuantScheme::GgufQ8_0
            );
        let use_fused_q4k_gemv = !fused_off
            && all_singleton
            && k_dim.is_multiple_of(256)
            && matches!(scheme, rlx_ir::quant::QuantScheme::GgufQ4K)
            && !rlx_ir::env::flag("RLX_METAL_Q4K_FUSED_DISABLE");
        let use_fused_qk_mm = !fused_off
            && k_dim.is_multiple_of(256)
            && match scheme {
                rlx_ir::quant::QuantScheme::GgufQ4K => {
                    !rlx_ir::env::flag("RLX_METAL_Q4K_GEMM_DISABLE")
                }
                rlx_ir::quant::QuantScheme::GgufQ6K => {
                    !rlx_ir::env::flag("RLX_METAL_Q6K_GEMM_DISABLE")
                }
                _ => false,
            };
        // Prefer Q4_K GEMV when every expert is a singleton; otherwise GEMM
        // (also covers Q6_K singletons — there is no dedicated q6k_mv).
        let use_fused_gemv = use_fused_q40_gemv || use_fused_q4k_gemv;
        let use_fused_mm = !use_fused_gemv && use_fused_qk_mm;

        let cmd_buf = queue.new_command_buffer();
        if use_fused_gemv {
            // Independent per-expert writes — one Concurrent encoder is enough.
            let enc = cmd_buf.compute_command_encoder_with_dispatch_type(
                crate::mtl::MTLDispatchType::Concurrent,
            );
            bind_gguf_weight(enc, w_buffer);
            let use_q4k_sg = use_fused_q4k_gemv
                && n.is_multiple_of(8)
                && !rlx_ir::env::flag("RLX_METAL_Q4K_SG_DISABLE");
            for e in 0..num_experts {
                let count = offsets[e + 1] - offsets[e];
                if count == 0 {
                    continue;
                }
                let x_off = pack_in_off + offsets[e] * k_dim * 4;
                let y_off = pack_out_off + offsets[e] * n * 4;
                let w_off = w_q + e * slab_bytes;
                match scheme {
                    rlx_ir::quant::QuantScheme::GgufQ8_0 => encode_q8_0_mv_f32_wb(
                        enc, k, buffer, w_buffer, x_off, w_off, y_off, k_dim, n,
                    ),
                    rlx_ir::quant::QuantScheme::GgufQ4_0 => {
                        encode_q4_0_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
                    }
                    rlx_ir::quant::QuantScheme::GgufQ4K if use_q4k_sg => {
                        encode_q4k_mv_f32_sg(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
                    }
                    rlx_ir::quant::QuantScheme::GgufQ4K => {
                        encode_q4k_mv_f32(enc, k, buffer, x_off, w_off, y_off, k_dim, n)
                    }
                    _ => unreachable!("fused grouped GEMV scheme guard"),
                }
            }
            enc.end_encoding();
        } else if use_fused_mm {
            let pipeline = match scheme {
                rlx_ir::quant::QuantScheme::GgufQ4K => &k.q4k_mm_f32,
                rlx_ir::quant::QuantScheme::GgufQ6K => &k.q6k_mm_f32,
                _ => unreachable!("fused grouped GEMM scheme guard"),
            };
            let enc = cmd_buf.compute_command_encoder_with_dispatch_type(
                crate::mtl::MTLDispatchType::Concurrent,
            );
            bind_gguf_weight(enc, w_buffer);
            for e in 0..num_experts {
                let count = offsets[e + 1] - offsets[e];
                if count == 0 {
                    continue;
                }
                let x_off = pack_in_off + offsets[e] * k_dim * 4;
                let y_off = pack_out_off + offsets[e] * n * 4;
                let w_off = w_q + e * slab_bytes;
                encode_qk_mm_f32(enc, pipeline, buffer, x_off, w_off, y_off, count, k_dim, n);
            }
            enc.end_encoding();
        } else {
            // Per expert: dequant the slab into `dequant_off` on a dedicated MSL
            // compute encoder, END that encoder, then MPS sgemm. The compute
            // encoder MUST be ended before the MPS call — MPS opens its own
            // encoder internally, and two live encoders on one command buffer is a
            // hard Metal abort (`A command encoder is already encoding...`).
            // Encoders execute serially in submission order, so expert e's sgemm
            // reads `dequant_off` before expert e+1's dequant overwrites it.
            for e in 0..num_experts {
                let count = offsets[e + 1] - offsets[e];
                if count == 0 {
                    continue;
                }
                let enc = cmd_buf.compute_command_encoder_with_dispatch_type(
                    crate::mtl::MTLDispatchType::Serial,
                );
                encode_dequant_gguf(
                    enc,
                    k,
                    buffer,
                    w_buffer,
                    w_q + e * slab_bytes,
                    dequant_off,
                    scheme,
                    k_dim,
                    n,
                );
                enc.end_encoding();
                let in_start = offsets[e];
                crate::mps_blas::encode_mps_sgemm_bt(
                    cmd_buf,
                    buffer,
                    pack_in_off + in_start * k_dim * 4,
                    dequant_off,
                    pack_out_off + in_start * n * 4,
                    count,
                    k_dim,
                    n,
                );
            }
        }
        // Sgemm/GEMV results must land before the host-side unpermute reads them.
        cmd_buf.commit();
        cmd_buf.wait_until_completed();

        let pack_out_host =
            std::slice::from_raw_parts(base.add(pack_out_off).aligned_cast::<f32>(), m * n);
        let mut out_host = vec![0f32; m * n];
        rlx_cpu::gguf_matmul::grouped_moe_unpermute_out(
            pack_out_host,
            &original_pos,
            &mut out_host,
            m,
            n,
        );
        std::ptr::copy_nonoverlapping(
            out_host.as_ptr(),
            base.add(dst).aligned_cast::<f32>().cast_mut(),
            out_host.len(),
        );
    }
}

pub(crate) fn gdn_ephemeral_state_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        match &node.op {
            Op::GatedDeltaNet {
                carry_state,
                state_size,
                ..
            } if !*carry_state => {
                let q_shape = &graph.node(node.inputs[0]).shape;
                let elems = q_shape.dim(0).unwrap_static()
                    * q_shape.dim(2).unwrap_static()
                    * state_size
                    * state_size;
                max = max.max(elems * std::mem::size_of::<f32>());
            }
            // The backward replays the scan and keeps the state entering every
            // timestep, plus one more n×n for the running dS — so
            // `(seq + 2) · n²` per (batch, head) rather than the forward's `n²`.
            // That is the memory price of not reconstructing states by dividing
            // out `exp(g) < 1`, which would amplify rounding without bound.
            Op::GatedDeltaNetBackward { state_size, .. } => {
                let q_shape = &graph.node(node.inputs[0]).shape;
                let (b, seq, heads) = (
                    q_shape.dim(0).unwrap_static(),
                    q_shape.dim(1).unwrap_static(),
                    q_shape.dim(2).unwrap_static(),
                );
                // `(seq + 2)·n²` for the state history plus the running dS, and
                // `seq·n` for the `v − m` the forward records so the reverse
                // need not re-read the state to recover it.
                let elems = b * heads * ((seq + 2) * state_size * state_size + seq * state_size);
                max = max.max(elems * std::mem::size_of::<f32>());
            }
            _ => {}
        }
    }
    max
}

pub(crate) fn encode_gated_delta_net(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    g: usize,
    beta: usize,
    state: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    state_size: u32,
    use_carry: bool,
    gate_per_channel: bool,
) {
    // ulong float indices — Fara arenas put GDN scratch past 16 GiB.
    let f32_idx = |byte_off: usize| -> u64 { (byte_off / 4) as u64 };
    // Simdgroup GDN (n == 128 and n == 64) is the default: the column-private kernel launches
    // only b*h threads (~48 for Qwen3.6-27B) and left ~99% of the GPU idle —
    // it was 70% of decode time. The simdgroup variant (one simdgroup per state
    // column) is ~1.5× faster on decode and ~6× on prefill, bit-identical.
    // Opt out with RLX_METAL_GDN_SG_DISABLE=1.
    let use_sg = matches!(state_size, 64 | 128) && !rlx_ir::env::flag("RLX_METAL_GDN_SG_DISABLE");
    enc.set_compute_pipeline_state(match (use_sg, state_size) {
        (true, 64) => &k.gated_delta_net_sg64,
        (true, _) => &k.gated_delta_net_sg,
        (false, _) => &k.gated_delta_net,
    });
    enc.set_buffer(0, Some(buffer), 0);
    let q_u = f32_idx(q);
    let k_u = f32_idx(k_off);
    let v_u = f32_idx(v);
    let g_u = f32_idx(g);
    let beta_u = f32_idx(beta);
    let state_u = f32_idx(state);
    let dst_u = f32_idx(dst);
    enc.set_bytes(1, 8, &q_u as *const u64 as *const _);
    enc.set_bytes(2, 8, &k_u as *const u64 as *const _);
    enc.set_bytes(3, 8, &v_u as *const u64 as *const _);
    enc.set_bytes(4, 8, &g_u as *const u64 as *const _);
    enc.set_bytes(5, 8, &beta_u as *const u64 as *const _);
    enc.set_bytes(6, 8, &state_u as *const u64 as *const _);
    enc.set_bytes(7, 8, &dst_u as *const u64 as *const _);
    let dims = [batch, seq, heads, state_size];
    enc.set_bytes(8, 16, dims.as_ptr() as *const _);
    let use_carry_u: u32 = if use_carry { 1 } else { 0 };
    enc.set_bytes(9, 4, &use_carry_u as *const u32 as *const _);
    let gpc_u: u32 = if gate_per_channel { 1 } else { 0 };
    enc.set_bytes(10, 4, &gpc_u as *const u32 as *const _);
    if use_sg {
        const NSG: u64 = 4;
        let grid = crate::mtl::MTLSize {
            width: (state_size as u64) / NSG,
            height: heads as u64,
            depth: batch as u64,
        };
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: NSG,
            depth: 1,
        };
        enc.dispatch_thread_groups(grid, tg);
    } else {
        // One thread per (batch, head) — matches selective_scan.
        let threads = (batch * heads).max(1) as u64;
        let tg_w = k.gated_delta_net.thread_execution_width().min(threads);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
    }
}

/// Native MSL gated-delta-net backward. One thread per `(batch, head)`,
/// matching the forward. `hist` is the ephemeral scratch holding this
/// dispatch's state history; the `d*` offsets locate each gradient inside the
/// packed bundle and come straight from `rlx_ir::GdnBackwardLayout`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gated_delta_net_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    q: usize,
    k_off: usize,
    v: usize,
    g: usize,
    beta: usize,
    state: usize,
    dy: usize,
    hist: usize,
    dq: usize,
    dk: usize,
    dv: usize,
    dg: usize,
    dbeta: usize,
    dstate: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    state_size: u32,
    use_carry: bool,
    gate_per_channel: bool,
) {
    let f32_idx = |byte_off: usize| -> u64 { (byte_off / 4) as u64 };
    enc.set_compute_pipeline_state(&k.gated_delta_net_backward);
    enc.set_buffer(0, Some(buffer), 0);
    let offs: [u64; 9] = [
        f32_idx(q),
        f32_idx(k_off),
        f32_idx(v),
        f32_idx(g),
        f32_idx(beta),
        f32_idx(state),
        f32_idx(dy),
        f32_idx(hist),
        0,
    ];
    for (i, o) in offs.iter().take(8).enumerate() {
        enc.set_bytes(i as u64 + 1, 8, o as *const u64 as *const _);
    }
    let dims = [batch, seq, heads, state_size];
    enc.set_bytes(9, 16, dims.as_ptr() as *const _);
    let use_carry_u: u32 = if use_carry { 1 } else { 0 };
    enc.set_bytes(10, 4, &use_carry_u as *const u32 as *const _);
    let gpc_u: u32 = if gate_per_channel { 1 } else { 0 };
    enc.set_bytes(11, 4, &gpc_u as *const u32 as *const _);
    let grads: [u64; 6] = [
        f32_idx(dq),
        f32_idx(dk),
        f32_idx(dv),
        f32_idx(dg),
        f32_idx(dbeta),
        f32_idx(dstate),
    ];
    for (i, o) in grads.iter().enumerate() {
        enc.set_bytes(i as u64 + 12, 8, o as *const u64 as *const _);
    }

    // One threadgroup per (batch, head), `state_size` threads inside it — the
    // scalar variant launched only `batch·heads` threads (256 for
    // Qwen3.5-0.8B at the lens's batch), which leaves the GPU almost entirely
    // idle. The same lesson the forward learned with `gated_delta_net_sg`.
    let groups = (batch * heads).max(1) as u64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: groups,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: state_size.max(1) as u64,
            height: 1,
            depth: 1,
        },
    );
}

/// Native MSL selective scan (f32, `state_size <= SSM_MAX_N = 128`). One
/// thread per `(batch, channel)`; each owns a private state vector and
/// scans sequentially over the seq axis. Matches `execute_selective_scan_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_selective_scan(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    delta: usize,
    a: usize,
    b: usize,
    c: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    hidden: u32,
    state_size: u32,
) {
    let f32_idx = |byte_off: usize| -> u32 { (byte_off / 4) as u32 };
    let p = &k.selective_scan;
    enc.set_compute_pipeline_state(p);
    enc.set_buffer(0, Some(buffer), 0);
    let offs = [
        f32_idx(x),
        f32_idx(delta),
        f32_idx(a),
        f32_idx(b),
        f32_idx(c),
        f32_idx(dst),
    ];
    for (i, off) in offs.iter().enumerate() {
        enc.set_bytes((i + 1) as u64, 4, off as *const u32 as *const _);
    }
    let dims = [batch, seq, hidden, state_size];
    enc.set_bytes(7, 16, dims.as_ptr() as *const _);
    let threads = (batch * hidden) as u64;
    let tg_w = p.thread_execution_width().min(threads.max(1));
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// Native MSL forward LSTM (f32, `hidden <= LSTM_MAX_H = 1024`). One
/// threadgroup per batch item, `hidden` threads each.
/// Native MSL LSTM (f32, any layers / dirs / carry, `hidden ≤ 1024`). Same
/// per-(layer, direction) loop / in-arena scratch as `encode_gru`; gate order
/// i,f,g,o with a single merged bias, `h0`+`c0` carry. Bit-for-bit mirror of
/// `execute_lstm_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lstm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: usize,
    x: usize,
    w_ih: usize,
    w_hh: usize,
    bias: usize,
    h0: usize,
    c0: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    input_size: u32,
    hidden: u32,
    num_layers: u32,
    bidirectional: bool,
    carry: bool,
) {
    let (b, s, h) = (batch as usize, seq as usize, hidden as usize);
    let dirs = if bidirectional { 2 } else { 1 };
    let four_h = 4 * h;
    let out_width = dirs * h;
    let layer_elems = b * s * out_width;
    let scratch_w = scratch / 4;
    // The input-projection table sits after the multi-layer ping-pong pair. Both
    // directions and all layers reuse the one `[batch, seq, 4H]` buffer, since
    // their dispatches are ordered by the barriers below.
    let proj_w = scratch_w + 2 * layer_elems;
    let proj_elems = b * s * four_h;

    let recurrence_grid = crate::mtl::MTLSize {
        width: batch as u64,
        height: 1,
        depth: 1,
    };
    // One thread per gate row (`4·hidden`), capped at the pipeline limit. The
    // caller already guarantees `hidden <= max_tg`, so this stays `>= hidden` and
    // every hidden unit still gets its own thread in the gate phase.
    let recurrence_tg_w = (four_h as u64).min(k.lstm.max_total_threads_per_threadgroup().max(1));
    let recurrence_tg = crate::mtl::MTLSize {
        width: recurrence_tg_w,
        height: 1,
        depth: 1,
    };
    // `z_sh`: the 4·hidden gate pre-activations, sized exactly rather than
    // statically reserved.
    let z_sh_bytes = (four_h * std::mem::size_of::<f32>()) as u64;
    // The projection is embarrassingly parallel — one thread per (batch, timestep,
    // gate row) — so it fills the GPU that the recurrence alone leaves idle.
    let proj_tg_w = k
        .lstm_input_proj
        .max_total_threads_per_threadgroup()
        .clamp(1, 256);
    let proj_grid = crate::mtl::MTLSize {
        width: (proj_elems as u64).div_ceil(proj_tg_w),
        height: 1,
        depth: 1,
    };
    let proj_tg = crate::mtl::MTLSize {
        width: proj_tg_w,
        height: 1,
        depth: 1,
    };

    let mut in_l = input_size as usize;
    let mut wih_cursor = 0usize;
    let mut in_off_w = x / 4;

    for l in 0..num_layers as usize {
        let last = l + 1 == num_layers as usize;
        let out_off_w = if last {
            dst / 4
        } else {
            scratch_w + (l % 2) * layer_elems
        };
        let wih_block = four_h * in_l;

        for dir in 0..dirs {
            let ld = l * dirs + dir;

            // Pass 1 — `bias + W_ih·x` for every timestep at once.
            enc.set_compute_pipeline_state(&k.lstm_input_proj);
            enc.set_buffer(0, Some(buffer), 0);
            let proj_offs: [u32; 4] = [
                in_off_w as u32,
                (w_ih / 4 + wih_cursor + dir * wih_block) as u32,
                (bias / 4 + ld * four_h) as u32,
                proj_w as u32,
            ];
            for (i, o) in proj_offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            let proj_dims = [batch, seq, in_l as u32, four_h as u32];
            enc.set_bytes(5, 16, proj_dims.as_ptr() as *const _);
            enc.dispatch_thread_groups(proj_grid, proj_tg);

            // Pass 2 reads what pass 1 just wrote. On a Concurrent encoder that
            // ordering is not implicit and has to be requested.
            intra_thunk_barrier(enc);

            // Pass 2 — the sequential recurrence, now only `W_hh · h_prev`.
            enc.set_compute_pipeline_state(&k.lstm);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_threadgroup_memory_length(0, z_sh_bytes);
            let offs: [u32; 3] = [
                proj_w as u32,
                (w_hh / 4 + ld * four_h * h) as u32,
                out_off_w as u32,
            ];
            for (i, o) in offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            // Slot 2 carries the `carry` flag (the recurrence kernel has no use
            // for `in_l`); it gates the in-place `hn`/`cn` writeback.
            let dims = [batch, seq, u32::from(carry), hidden];
            enc.set_bytes(4, 16, dims.as_ptr() as *const _);
            let h0_off = if carry { h0 / 4 + ld * b * h } else { 0 };
            let c0_off = if carry { c0 / 4 + ld * b * h } else { 0 };
            let more = [
                h0_off as u32,
                out_width as u32,
                (dir * h) as u32,
                u32::from(dir == 1),
            ];
            enc.set_bytes(5, 16, more.as_ptr() as *const _);
            let c0_u = c0_off as u32;
            enc.set_bytes(6, 4, &c0_u as *const u32 as *const _);
            enc.dispatch_thread_groups(recurrence_grid, recurrence_tg);

            // The next direction overwrites the projection table, and the next
            // layer reads this layer's output out of the ping-pong slot.
            intra_thunk_barrier(enc);
        }

        wih_cursor += dirs * wih_block;
        in_l = out_width;
        in_off_w = scratch_w + (l % 2) * layer_elems;
    }
}

/// Native MSL GRU (f32, any layers / dirs / carry, `hidden ≤ 1024`). Loops
/// (layer, direction) on one encoder — Metal's default serial dispatch orders
/// the launches — ping-ponging intermediate layer outputs through an in-arena
/// scratch region at `scratch` (byte offset; needed only when `num_layers > 1`).
/// `h0` is a byte offset when `carry`, else ignored. Bit-for-bit mirror of
/// `execute_gru_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gru(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: usize,
    x: usize,
    w_ih: usize,
    w_hh: usize,
    b_ih: usize,
    b_hh: usize,
    h0: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    input_size: u32,
    hidden: u32,
    num_layers: u32,
    bidirectional: bool,
    carry: bool,
) {
    let (b, s, h) = (batch as usize, seq as usize, hidden as usize);
    let dirs = if bidirectional { 2 } else { 1 };
    let three_h = 3 * h;
    let out_width = dirs * h;
    let layer_elems = b * s * out_width;
    let scratch_w = scratch / 4;

    enc.set_compute_pipeline_state(&k.gru);
    enc.set_buffer(0, Some(buffer), 0);
    let grid = crate::mtl::MTLSize {
        width: batch as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: hidden as u64,
        height: 1,
        depth: 1,
    };

    let mut in_l = input_size as usize;
    let mut wih_cursor = 0usize;
    let mut in_off_w = x / 4;

    for l in 0..num_layers as usize {
        let last = l + 1 == num_layers as usize;
        let out_off_w = if last {
            dst / 4
        } else {
            scratch_w + (l % 2) * layer_elems
        };
        let wih_block = three_h * in_l;

        for dir in 0..dirs {
            let ld = l * dirs + dir;
            let offs: [u32; 6] = [
                (in_off_w) as u32,
                (w_ih / 4 + wih_cursor + dir * wih_block) as u32,
                (w_hh / 4 + ld * three_h * h) as u32,
                (b_ih / 4 + ld * three_h) as u32,
                (b_hh / 4 + ld * three_h) as u32,
                (out_off_w) as u32,
            ];
            for (i, o) in offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            let dims = [batch, seq, in_l as u32, hidden];
            enc.set_bytes(7, 16, dims.as_ptr() as *const _);
            let h0_off = if carry { h0 / 4 + ld * b * h } else { 0 };
            let more = [
                h0_off as u32,
                out_width as u32,
                (dir * h) as u32,
                u32::from(dir == 1),
            ];
            enc.set_bytes(8, 16, more.as_ptr() as *const _);
            enc.dispatch_thread_groups(grid, tg);
        }

        // The next layer reads this layer's output out of the ping-pong slot; on a
        // Concurrent encoder that ordering has to be requested explicitly.
        intra_thunk_barrier(enc);
        wih_cursor += dirs * wih_block;
        in_l = out_width;
        in_off_w = scratch_w + (l % 2) * layer_elems;
    }
}

/// Native MSL Elman RNN (f32, any layers / dirs / carry, `hidden ≤ 1024`). Same
/// per-(layer, direction) loop / in-arena scratch as `encode_gru`; `relu`
/// selects ReLU vs tanh. Bit-for-bit mirror of `execute_rnn_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rnn(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    scratch: usize,
    x: usize,
    w_ih: usize,
    w_hh: usize,
    bias: usize,
    h0: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    input_size: u32,
    hidden: u32,
    num_layers: u32,
    bidirectional: bool,
    carry: bool,
    relu: bool,
) {
    let (b, s, h) = (batch as usize, seq as usize, hidden as usize);
    let dirs = if bidirectional { 2 } else { 1 };
    let out_width = dirs * h;
    let layer_elems = b * s * out_width;
    let scratch_w = scratch / 4;

    enc.set_compute_pipeline_state(&k.rnn);
    enc.set_buffer(0, Some(buffer), 0);
    let relu_u: u32 = if relu { 1 } else { 0 };
    let grid = crate::mtl::MTLSize {
        width: batch as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: hidden as u64,
        height: 1,
        depth: 1,
    };

    let mut in_l = input_size as usize;
    let mut wih_cursor = 0usize;
    let mut in_off_w = x / 4;

    for l in 0..num_layers as usize {
        let last = l + 1 == num_layers as usize;
        let out_off_w = if last {
            dst / 4
        } else {
            scratch_w + (l % 2) * layer_elems
        };
        let wih_block = h * in_l;

        for dir in 0..dirs {
            let ld = l * dirs + dir;
            let offs: [u32; 5] = [
                (in_off_w) as u32,
                (w_ih / 4 + wih_cursor + dir * wih_block) as u32,
                (w_hh / 4 + ld * h * h) as u32,
                (bias / 4 + ld * h) as u32,
                (out_off_w) as u32,
            ];
            for (i, o) in offs.iter().enumerate() {
                enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
            }
            let dims = [batch, seq, in_l as u32, hidden];
            enc.set_bytes(6, 16, dims.as_ptr() as *const _);
            enc.set_bytes(7, 4, &relu_u as *const u32 as *const _);
            let h0_off = if carry { h0 / 4 + ld * b * h } else { 0 };
            let more = [
                h0_off as u32,
                out_width as u32,
                (dir * h) as u32,
                u32::from(dir == 1),
            ];
            enc.set_bytes(8, 16, more.as_ptr() as *const _);
            enc.dispatch_thread_groups(grid, tg);
        }

        // The next layer reads this layer's output out of the ping-pong slot; on a
        // Concurrent encoder that ordering has to be requested explicitly.
        intra_thunk_barrier(enc);
        wih_cursor += dirs * wih_block;
        in_l = out_width;
        in_off_w = scratch_w + (l % 2) * layer_elems;
    }
}

/// Native MSL Mamba-2 SSD scan (f32, `state_size ≤ 128`). One thread per
/// `(batch, head, head_dim_pos)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mamba2(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dt: usize,
    a: usize,
    b: usize,
    c: usize,
    dst: usize,
    batch: u32,
    seq: u32,
    heads: u32,
    head_dim: u32,
    state_size: u32,
) {
    let f32_idx = |o: usize| -> u32 { (o / 4) as u32 };
    let p = &k.mamba2;
    enc.set_compute_pipeline_state(p);
    enc.set_buffer(0, Some(buffer), 0);
    let offs = [
        f32_idx(x),
        f32_idx(dt),
        f32_idx(a),
        f32_idx(b),
        f32_idx(c),
        f32_idx(dst),
    ];
    for (i, o) in offs.iter().enumerate() {
        enc.set_bytes((i + 1) as u64, 4, o as *const u32 as *const _);
    }
    // dims.w packs head_dim (high 16) | state_size (low 16).
    let packed = (head_dim << 16) | (state_size & 0xffff);
    let dims = [batch, seq, heads, packed];
    enc.set_bytes(7, 16, dims.as_ptr() as *const _);
    let threads = (batch * heads * head_dim) as u64;
    let tg_w = p.thread_execution_width().min(threads.max(1));
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn conv_bwd_scratch_bytes(graph: &Graph) -> usize {
    let mut max = 0usize;
    for node in graph.nodes() {
        if let Op::Conv2dBackwardWeight {
            kernel_size,
            groups,
            ..
        } = &node.op
        {
            let x_shape = &graph.node(node.inputs[0]).shape;
            let dy_shape = &graph.node(node.inputs[1]).shape;
            if x_shape.rank() != 4 || dy_shape.rank() != 4 {
                continue;
            }
            let c_in = x_shape.dim(1).unwrap_static();
            let h_out = dy_shape.dim(2).unwrap_static();
            let w_out = dy_shape.dim(3).unwrap_static();
            let kh = kernel_size.first().copied().unwrap_or(1);
            let kw = kernel_size.get(1).copied().unwrap_or(1);
            let groups = (*groups).max(1);
            let c_in_per_g = c_in / groups;
            let n_dim = c_in_per_g * kh * kw;
            let k_dim = h_out * w_out;
            // n==1 im2col path needs n_dim*k_dim f32; the batch-parallel
            // two-pass path needs N*C_out*c_in_per_g*kh*kw f32 partials.
            // Size the shared scratch for whichever is larger.
            let n_batch = x_shape.dim(0).unwrap_static();
            let c_out = dy_shape.dim(1).unwrap_static();
            let two_pass = n_batch * c_out * c_in_per_g * kh * kw;
            let need = (n_dim * k_dim).max(two_pass);
            max = max.max(need * std::mem::size_of::<f32>());
        }
    }
    max
}

/// Implicit im2col+GEMM only when explicitly enabled — materialized im2col + MPS/simd
/// sgemm wins on Voxtral-scale conv weight backward (see bench-encoder).
pub(crate) fn conv_bwd_weight_use_implicit_gemm(m: usize, k: usize, n: usize) -> bool {
    if !rlx_ir::env::var("RLX_METAL_CONV_BWD_IMPLICIT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return false;
    }
    if !k.is_multiple_of(8) || n < 8 || m < 1 {
        return false;
    }
    !matches!(
        crate::cost::hw_model().pick_sgemm(m, k, n),
        crate::cost::SgemmVariant::Mps
            | crate::cost::SgemmVariant::Tiled
            | crate::cost::SgemmVariant::Naive
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_bwd_weight_gemm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    kk: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    x: usize,
    dw: usize,
    m: usize,
    k: usize,
    n: usize,
    nchw: &[u32; 4],
    out_dims: &[u32; 4],
    kshape: &[u32; 4],
    padd: &[u32; 4],
) {
    let m_u = m as u32;
    let k_u = k as u32;
    let n_u = n as u32;
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), x as u64);
    enc.set_buffer(2, Some(buffer), dw as u64);
    enc.set_bytes(3, 4, &m_u as *const _ as *const _);
    enc.set_bytes(4, 4, &k_u as *const _ as *const _);
    enc.set_bytes(5, 4, &n_u as *const _ as *const _);
    enc.set_bytes(6, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(7, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(8, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(9, 16, padd.as_ptr() as *const _);

    let aligned_32 = m.is_multiple_of(32) && k.is_multiple_of(32) && n.is_multiple_of(32);
    if aligned_32 && m >= 32 && n >= 32 {
        enc.set_compute_pipeline_state(&kk.conv2d_bwd_weight_gemm_4x4);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: n.div_ceil(32) as u64,
                height: m.div_ceil(32) as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 512,
                height: 1,
                depth: 1,
            },
        );
    } else {
        enc.set_compute_pipeline_state(&kk.conv2d_bwd_weight_gemm);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: n.div_ceil(8) as u64,
                height: m.div_ceil(8) as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_im2col_group(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    col: usize,
    nchw: &[u32; 4],
    out_dims: &[u32; 4],
    kshape: &[u32; 4],
    padd: &[u32; 4],
    elems: u64,
) {
    let w1 = nchw[2] == 1 && out_dims[2] == 1;
    if w1 {
        enc.set_compute_pipeline_state(&k.im2col_group_w1);
    } else {
        enc.set_compute_pipeline_state(&k.im2col_group);
    }
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), col as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(3, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(4, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(5, 16, padd.as_ptr() as *const _);
    let tg_w = 512u64.min(elems).max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: elems,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_conv2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    dst: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let nch: [u32; 4] = [n, c_in, h, w];
    let out_dims: [u32; 4] = [c_out, h_out, w_out, groups];
    let kshape: [u32; 4] = [kh, kw, sh, sw];
    let padd: [u32; 4] = [ph, pw, dh, dw];
    let w1 = w == 1 && w_out == 1;
    // Implicit-GEMM path: ungrouped convs big enough to fill a 64×64 tile
    // somewhere. Off-switch: RLX_METAL_CONV2D_SG_DISABLE.
    if groups == 1
        && !w1
        && (c_out >= 16 && h_out * w_out >= 64)
        && !rlx_ir::env::flag("RLX_METAL_CONV2D_SG_DISABLE")
    {
        enc.set_compute_pipeline_state(&k.conv2d_sg);
        enc.set_buffer(0, Some(buffer), src as u64);
        enc.set_buffer(1, Some(buffer), weight as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 16, nch.as_ptr() as *const _);
        enc.set_bytes(4, 16, out_dims.as_ptr() as *const _);
        enc.set_bytes(5, 16, kshape.as_ptr() as *const _);
        enc.set_bytes(6, 16, padd.as_ptr() as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: (u64::from(h_out) * u64::from(w_out)).div_ceil(64),
                height: u64::from(c_out).div_ceil(64),
                depth: u64::from(n),
            },
            crate::mtl::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if w1 {
        enc.set_compute_pipeline_state(&k.conv2d_w1);
    } else {
        enc.set_compute_pipeline_state(&k.conv2d);
    }
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, nch.as_ptr() as *const _);
    enc.set_bytes(4, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(5, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(6, 16, padd.as_ptr() as *const _);
    let grid = if w1 {
        crate::mtl::MTLSize {
            width: 1,
            height: h_out as u64,
            depth: (n * c_out) as u64,
        }
    } else {
        crate::mtl::MTLSize {
            width: w_out as u64,
            height: h_out as u64,
            depth: (n * c_out) as u64,
        }
    };
    let tg = if w1 {
        crate::mtl::MTLSize {
            width: 1,
            height: 8.min(h_out as u64),
            depth: 1,
        }
    } else {
        crate::mtl::MTLSize {
            width: 8.min(w_out as u64),
            height: 8.min(h_out as u64),
            depth: 1,
        }
    };
    enc.dispatch_threads(grid, tg);
}

/// The split group norm: per-chunk statistics, a barrier, then merge, apply
/// and the folded activation (`act`, `alpha`; see `Thunk::GroupNorm`).
/// `stats` is the absolute arena byte offset of this node's scratch slice.
pub(crate) fn encode_group_norm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    num_groups: u32,
    eps: f32,
    dt: crate::thunk::HalfFlag,
    stats: usize,
    act: u32,
    alpha: f32,
) {
    let half = matches!(dt, crate::thunk::HalfFlag::F16);
    let nchw: [u32; 4] = [n, c, h, w];
    let count = (c / num_groups.max(1)) as usize * (h * w) as usize;
    let grid = crate::mtl::MTLSize {
        width: count.div_ceil(crate::thunk::GN_CHUNK).max(1) as u64,
        height: (n * num_groups) as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    enc.set_compute_pipeline_state(if half {
        &k.group_norm_stats_h
    } else {
        &k.group_norm_stats
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), stats as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(3, 4, &num_groups as *const u32 as *const _);
    enc.dispatch_thread_groups(grid, tg);
    intra_thunk_barrier(enc);
    enc.set_compute_pipeline_state(if half {
        &k.group_norm_apply_h
    } else {
        &k.group_norm_apply
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), b as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_buffer(4, Some(buffer), stats as u64);
    enc.set_bytes(5, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(6, 4, &num_groups as *const u32 as *const _);
    enc.set_bytes(7, 4, &eps as *const f32 as *const _);
    enc.set_bytes(8, 4, &act as *const u32 as *const _);
    enc.set_bytes(9, 4, &alpha as *const f32 as *const _);
    enc.dispatch_thread_groups(grid, tg);
}

pub(crate) fn encode_resize_nearest_2x(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    let w2 = w * 2;
    let h2 = h * 2;
    enc.set_compute_pipeline_state(&k.resize_nearest_2x);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w2 as u64,
        height: h2 as u64,
        depth: (n * c) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w2 as u64),
        height: 8.min(h2 as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_layer_norm2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    g: usize,
    b: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    eps: f32,
) {
    let nchw: [u32; 4] = [n, c, h, w];
    enc.set_compute_pipeline_state(&k.layer_norm2d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), b as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(5, 4, &eps as *const f32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: w as u64,
        height: h as u64,
        depth: n as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w as u64),
        height: 8.min(h as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_conv_transpose2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    dst: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let nch: [u32; 4] = [n, c_in, h, w];
    let out_dims: [u32; 4] = [c_out, h_out, w_out, groups];
    let kshape: [u32; 4] = [kh, kw, sh, sw];
    let padd: [u32; 4] = [ph, pw, dh, dw];
    enc.set_compute_pipeline_state(&k.conv_transpose2d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, nch.as_ptr() as *const _);
    enc.set_bytes(4, 16, out_dims.as_ptr() as *const _);
    enc.set_bytes(5, 16, kshape.as_ptr() as *const _);
    enc.set_bytes(6, 16, padd.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Smallest output-position count worth handing the tiled kernel. Tunable
/// from the environment so the threshold can be swept without a rebuild.
fn gemm_min_m() -> u32 {
    rlx_ir::env::parse_or("RLX_METAL_CONV3D_MIN_M", 8)
}

pub(crate) fn encode_conv3d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    bias: Option<usize>,
    leaky_alpha: Option<f32>,
    concat_src: Option<(usize, u32)>,
    upsample: Option<[u32; 3]>,
    dst: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw: u32,
    groups: u32,
    dt: crate::thunk::HalfFlag,
) {
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w, c_out, d_out, h_out];
    let c: [u32; 4] = [w_out, kd, kh, kw];
    let dparams: [u32; 4] = [sd, sh, sw, groups];
    let e: [u32; 4] = [pd, ph, pw, dd];
    // `f.z` tells the kernel whether buffer 9 holds a real bias. The buffer is
    // always bound — to arena offset 0 when there is none — rather than left
    // nil, so no kernel dereferences an unbound pointer.
    // `f.w` selects the store epilogue: 0 none, 1 LeakyReLU with `leaky_alpha`.
    let f: [u32; 4] = [
        dh,
        dw,
        u32::from(bias.is_some()),
        u32::from(leaky_alpha.is_some()),
    ];
    let alpha: f32 = leaky_alpha.unwrap_or(0.0);
    // With no concat the second source aliases the first and the split is the
    // full channel count, so the kernel's branch always takes the `src` side.
    let (src2, c_split) = concat_src.unwrap_or((src, c_in));
    // All ones when `src` is at the convolution's own resolution.
    let up: [u32; 4] = upsample.map_or([1, 1, 1, 0], |s| [s[0], s[1], s[2], 0]);
    // `RLX_METAL_CONV3D=naive` forces the scalar kernel. The two can then be
    // timed against each other inside one process: this machine's load moves
    // benchmarks by more than the difference being measured, so numbers from
    // two separate runs say nothing.
    let forced = rlx_ir::env::var("RLX_METAL_CONV3D").unwrap_or_default();
    // The implicit-GEMM kernels are the fast path. They assume ungrouped
    // convolution, and they only pay off once there is enough work to fill a
    // 32x32 tile — a 2^3 bottleneck volume has 8 output positions and would
    // waste three quarters of every tile.
    let gemm = groups <= 1
        && !forced.eq_ignore_ascii_case("naive")
        && (n * d_out * h_out * w_out) >= gemm_min_m()
        && c_out >= 8;
    // One input channel per K-tile, a larger filter than one tile's 32 taps
    // in 32-tap chunks. The general tiling (`RLX_METAL_CONV3D=gemm`) decodes
    // every K index: SynthSeg's 5^3 denoiser ran at 270 GFLOP/s on it,
    // 6-9x below a 3^3 filter here.
    let gemm_c = gemm && !forced.eq_ignore_ascii_case("gemm");
    // An f16 node's tensors are half (`AutoMixedPrecision::f16_conv3d`); the
    // `_h` kernels read and write half and accumulate in float.
    // `conv3d_gemm_c_h` tiles 64 positions, not 32 (see the kernel).
    let half = matches!(dt, crate::thunk::HalfFlag::F16);
    let bm64 = gemm_c && half;
    enc.set_compute_pipeline_state(match (gemm_c, gemm, half) {
        (true, _, false) => &k.conv3d_gemm_c,
        (true, _, true) => &k.conv3d_gemm_c_h,
        (false, true, false) => &k.conv3d_gemm,
        (false, true, true) => &k.conv3d_gemm_h,
        (false, false, false) => &k.conv3d,
        (false, false, true) => &k.conv3d_h,
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, c.as_ptr() as *const _);
    enc.set_bytes(6, 16, dparams.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 16, f.as_ptr() as *const _);
    enc.set_buffer(9, Some(buffer), bias.unwrap_or(0) as u64);
    enc.set_bytes(10, 4, (&alpha) as *const f32 as *const _);
    enc.set_buffer(11, Some(buffer), src2 as u64);
    enc.set_bytes(12, 4, (&c_split) as *const u32 as *const _);
    enc.set_bytes(13, 16, up.as_ptr() as *const _);
    if gemm {
        // One threadgroup of 128 threads per (32 positions x 32 channels) tile.
        let tiles_m = ((n * d_out * h_out * w_out) as u64).div_ceil(if bm64 { 64 } else { 32 });
        let tiles_n = (c_out as u64).div_ceil(32);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: tiles_m * 128,
                height: tiles_n,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    // Grid: (w_out, h_out, n * c_out * d_out). Kernel decodes
    // d_o = z % d_out, then (n, c_out) from z / d_out.
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c_out * d_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_conv_transpose3d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    weight: usize,
    dst: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw: u32,
    groups: u32,
    dt: crate::thunk::HalfFlag,
) {
    let half = matches!(dt, crate::thunk::HalfFlag::F16);
    // Kernel 2 = stride 2, unpadded, ungrouped, no output padding: the GEMM.
    // `RLX_METAL_CONV_TRANSPOSE3D=gather` forces the general kernel.
    let k2s2 = [kd, kh, kw, sd, sh, sw] == [2; 6]
        && [pd, ph, pw] == [0; 3]
        && [dd, dh, dw] == [1; 3]
        && groups <= 1
        && [d_out, h_out, w_out] == [2 * d, 2 * h, 2 * w]
        && !rlx_ir::env::var("RLX_METAL_CONV_TRANSPOSE3D")
            .is_some_and(|v| v.eq_ignore_ascii_case("gather"));
    if k2s2 {
        let a: [u32; 4] = [n, c_in, d, h];
        let b: [u32; 4] = [w, c_out, 0, 0];
        enc.set_compute_pipeline_state(if half {
            &k.conv_transpose3d_k2s2_h
        } else {
            &k.conv_transpose3d_k2s2
        });
        enc.set_buffer(0, Some(buffer), src as u64);
        enc.set_buffer(1, Some(buffer), weight as u64);
        enc.set_buffer(2, Some(buffer), dst as u64);
        enc.set_bytes(3, 16, a.as_ptr() as *const _);
        enc.set_bytes(4, 16, b.as_ptr() as *const _);
        let tiles_m = ((n * d * h * w) as u64).div_ceil(32);
        let tiles_n = ((c_out * 8) as u64).div_ceil(32);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: tiles_m * 128,
                height: tiles_n,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w, c_out, d_out, h_out];
    let c: [u32; 4] = [w_out, kd, kh, kw];
    let dparams: [u32; 4] = [sd, sh, sw, groups];
    let e: [u32; 4] = [pd, ph, pw, dd];
    let f: [u32; 4] = [dh, dw, 0, 0];
    enc.set_compute_pipeline_state(if half {
        &k.conv_transpose3d_h
    } else {
        &k.conv_transpose3d
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, c.as_ptr() as *const _);
    enc.set_bytes(6, 16, dparams.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 16, f.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c_out * d_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_pool2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    kind: rlx_ir::op::ReduceOp,
) {
    use rlx_ir::op::ReduceOp;
    let kind_u: u32 = match kind {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    };
    let nchw: [u32; 4] = [n, c, h, w];
    let hw_out: [u32; 2] = [h_out, w_out];
    let khsw: [u32; 4] = [kh, kw, sh, sw];
    let pad: [u32; 2] = [ph, pw];
    enc.set_compute_pipeline_state(&k.pool2d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 16, nchw.as_ptr() as *const _);
    enc.set_bytes(3, 8, hw_out.as_ptr() as *const _);
    enc.set_bytes(4, 16, khsw.as_ptr() as *const _);
    enc.set_bytes(5, 8, pad.as_ptr() as *const _);
    enc.set_bytes(6, 4, &kind_u as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Dispatch a 3-D pool. One thread per output element, with `n`, `c` and the
/// output depth folded into the grid's z so the dispatch stays 3-D.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pool3d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    c: u32,
    d: u32,
    h: u32,
    w: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    kind: rlx_ir::op::ReduceOp,
) {
    use rlx_ir::op::ReduceOp;
    let kind_u: u32 = match kind {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    };
    let ncdh: [u32; 4] = [n, c, d, h];
    let w_dhw_out: [u32; 4] = [w, d_out, h_out, w_out];
    let kdhw_sd: [u32; 4] = [kd, kh, kw, sd];
    let shw_pd: [u32; 4] = [sh, sw, pd, ph];
    let pw_kind: [u32; 2] = [pw, kind_u];
    enc.set_compute_pipeline_state(&k.pool3d);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 16, ncdh.as_ptr() as *const _);
    enc.set_bytes(3, 16, w_dhw_out.as_ptr() as *const _);
    enc.set_bytes(4, 16, kdhw_sd.as_ptr() as *const _);
    enc.set_bytes(5, 16, shw_pd.as_ptr() as *const _);
    enc.set_bytes(6, 8, pw_kind.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_out as u64,
        height: h_out as u64,
        depth: (n * c * d_out) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_out as u64),
        height: 8.min(h_out as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_maxpool2d_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    n: u32,
    c: u32,
    h: u32,
    w: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
) {
    let p0: [u32; 4] = [n, c, h, w];
    let p1: [u32; 4] = [h_out, w_out, kh, kw];
    let p2: [u32; 4] = [sh, sw, ph, pw];
    enc.set_compute_pipeline_state(&k.maxpool2d_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, p0.as_ptr() as *const _);
    enc.set_bytes(4, 16, p1.as_ptr() as *const _);
    enc.set_bytes(5, 16, p2.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w as u64,
        height: h as u64,
        depth: (n * c) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w as u64),
        height: 8.min(h as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_maxpool3d_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    n: u32,
    c: u32,
    d: u32,
    h: u32,
    w: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
) {
    let p0: [u32; 4] = [n, c, d, h];
    let p1: [u32; 4] = [w, d_out, h_out, w_out];
    let p2: [u32; 4] = [kd, kh, kw, sd];
    let p3: [u32; 4] = [sh, sw, pd, ph];
    enc.set_compute_pipeline_state(&k.maxpool3d_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, p0.as_ptr() as *const _);
    enc.set_bytes(4, 16, p1.as_ptr() as *const _);
    enc.set_bytes(5, 16, p2.as_ptr() as *const _);
    enc.set_bytes(6, 16, p3.as_ptr() as *const _);
    enc.set_bytes(7, 4, (&pw as *const u32) as *const _);
    let total = (n * c * d * h * w) as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv3d_backward_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    w: usize,
    dx: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w_in: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w_in, c_out, d_out, h_out];
    let cc: [u32; 4] = [w_out, kd, kh, kw];
    let dd_p: [u32; 4] = [sd, sh, sw, pd];
    let e: [u32; 4] = [ph, pw, dd, dh];
    let f: [u32; 2] = [dw, groups];
    enc.set_compute_pipeline_state(&k.conv3d_backward_input);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), w as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, dd_p.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 8, f.as_ptr() as *const _);
    let total = (n * c_in * d * h * w_in) as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv3d_backward_weight(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dw: usize,
    n: u32,
    c_in: u32,
    d: u32,
    h: u32,
    w: u32,
    c_out: u32,
    d_out: u32,
    h_out: u32,
    w_out: u32,
    kd: u32,
    kh: u32,
    kw: u32,
    sd: u32,
    sh: u32,
    sw: u32,
    pd: u32,
    ph: u32,
    pw: u32,
    dd: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, d, h];
    let b: [u32; 4] = [w, c_out, d_out, h_out];
    let cc: [u32; 4] = [w_out, kd, kh, kw];
    let dd_p: [u32; 4] = [sd, sh, sw, pd];
    let e: [u32; 4] = [ph, pw, dd, dh];
    let f: [u32; 2] = [dw_dil, groups];
    enc.set_compute_pipeline_state(&k.conv3d_backward_weight);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dw as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, dd_p.as_ptr() as *const _);
    enc.set_bytes(7, 16, e.as_ptr() as *const _);
    enc.set_bytes(8, 8, f.as_ptr() as *const _);
    let c_in_per_g = c_in / groups.max(1);
    let total = (c_out * c_in_per_g * kd * kh * kw) as u64;
    let grid = crate::mtl::MTLSize {
        width: total.max(1),
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 256.min(total.max(1)),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_backward_input(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dy: usize,
    w: usize,
    dx: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w_in: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, h, w_in];
    let b: [u32; 4] = [c_out, h_out, w_out, kh];
    let cc: [u32; 4] = [kw, sh, sw, ph];
    let d: [u32; 4] = [pw, dh, dw, groups];
    enc.set_compute_pipeline_state(&k.conv2d_backward_input);
    enc.set_buffer(0, Some(buffer), dy as u64);
    enc.set_buffer(1, Some(buffer), w as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, d.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: w_in as u64,
        height: h as u64,
        depth: (n * c_in) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(w_in as u64),
        height: 8.min(h as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_backward_weight(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dw: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, h, w];
    let b: [u32; 4] = [c_out, h_out, w_out, kh];
    let cc: [u32; 4] = [kw, sh, sw, ph];
    let d: [u32; 4] = [pw, dh, dw_dil, groups];
    let c_in_per_g = c_in / groups;
    enc.set_compute_pipeline_state(&k.conv2d_backward_weight);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dw as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, d.as_ptr() as *const _);
    let grid = crate::mtl::MTLSize {
        width: kw as u64,
        height: kh as u64,
        depth: (c_out * c_in_per_g) as u64,
    };
    let tg = crate::mtl::MTLSize {
        width: kw as u64,
        height: kh as u64,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

// Two-pass batch-parallel conv2d weight-grad. `part_off` is the conv-bwd
// scratch slot, sized (by conv_bwd_scratch_bytes) to hold N*C_out*c_in_per_g*
// kh*kw f32 partials. Pass 1 fills it (one thread per per-sample weight elem),
// pass 2 reduces over N. Both run in the same serial encoder, so pass 2 sees
// pass 1's writes with no explicit barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv2d_backward_weight_2pass(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    part_off: usize,
    x: usize,
    dy: usize,
    dw: usize,
    n: u32,
    c_in: u32,
    h: u32,
    w: u32,
    c_out: u32,
    h_out: u32,
    w_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    ph: u32,
    pw: u32,
    dh: u32,
    dw_dil: u32,
    groups: u32,
) {
    let a: [u32; 4] = [n, c_in, h, w];
    let b: [u32; 4] = [c_out, h_out, w_out, kh];
    let cc: [u32; 4] = [kw, sh, sw, ph];
    let d: [u32; 4] = [pw, dh, dw_dil, groups];
    let c_in_per_g = c_in / groups;
    let wsz = c_in_per_g * kh * kw; // per-(n,co) slab
    let wslab = c_out * wsz; // per-sample slab

    // Pass 1: per-sample partials → scratch.
    enc.set_compute_pipeline_state(&k.conv2d_backward_weight_partial);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), part_off as u64);
    enc.set_bytes(3, 16, a.as_ptr() as *const _);
    enc.set_bytes(4, 16, b.as_ptr() as *const _);
    enc.set_bytes(5, 16, cc.as_ptr() as *const _);
    enc.set_bytes(6, 16, d.as_ptr() as *const _);
    let grid1 = crate::mtl::MTLSize {
        width: wsz as u64,
        height: c_out as u64,
        depth: n as u64,
    };
    let tgw = 8.min(wsz as u64).max(1);
    let tg1 = crate::mtl::MTLSize {
        width: tgw,
        height: 8.min(c_out as u64).max(1),
        depth: 1,
    };
    enc.dispatch_threads(grid1, tg1);

    // Pass 2: reduce partials over the batch → dw.
    let dims: [u32; 2] = [n, wslab];
    enc.set_compute_pipeline_state(&k.conv2d_backward_weight_reduce);
    enc.set_buffer(0, Some(buffer), part_off as u64);
    enc.set_buffer(1, Some(buffer), dw as u64);
    enc.set_bytes(2, 8, dims.as_ptr() as *const _);
    let grid2 = crate::mtl::MTLSize {
        width: wslab as u64,
        height: 1,
        depth: 1,
    };
    let tg2 = crate::mtl::MTLSize {
        width: 64.min(wslab as u64).max(1),
        height: 1,
        depth: 1,
    };
    enc.dispatch_threads(grid2, tg2);
}

pub(crate) fn encode_gather_axis(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    table: usize,
    idx: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    num_idx: u32,
    trailing: u32,
) {
    enc.set_compute_pipeline_state(&k.gather_axis);
    enc.set_buffer(0, Some(buffer), table as u64);
    enc.set_buffer(1, Some(buffer), idx as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &outer as *const u32 as *const _);
    enc.set_bytes(4, 4, &axis_dim as *const u32 as *const _);
    enc.set_bytes(5, 4, &num_idx as *const u32 as *const _);
    enc.set_bytes(6, 4, &trailing as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: trailing as u64,
        height: num_idx as u64,
        depth: outer as u64,
    };
    // Apple simdgroups are 32 lanes. The previous 8×8 threadgroup left
    // 75% of each simdgroup idle when the gather had a single row
    // (num_idx == 1, the embedding-lookup hot path). Pick the largest
    // axis as the threadgroup-x dimension and pack to 32 — keeps the
    // 2-D case fast for general gathers while making the embed lookup
    // ~4× more parallel per simdgroup.
    let tg_x = 32.min(trailing as u64).max(1);
    let tg_y = (32 / tg_x).clamp(1, num_idx as u64).max(1);
    let tg = crate::mtl::MTLSize {
        width: tg_x,
        height: tg_y,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

/// Swap of the last two axes with dense leading batch dims → `(batch, rows, cols)`.
pub(crate) fn detect_last2_batched_swap(
    out_dims: &[u32],
    in_strides: &[u32],
) -> Option<(u32, u32, u32)> {
    let rank = out_dims.len();
    if rank < 3 || in_strides.len() < rank {
        return None;
    }
    let rows = out_dims[rank - 1];
    let cols = out_dims[rank - 2];
    if in_strides[rank - 2] != 1 || in_strides[rank - 1] != cols {
        return None;
    }
    let mut tail = cols.saturating_mul(rows);
    if rank >= 3 && in_strides[rank - 3] != tail {
        return None;
    }
    for i in (0..rank.saturating_sub(3)).rev() {
        let expected = tail.saturating_mul(out_dims[i + 1].max(1));
        if in_strides[i] != expected {
            return None;
        }
        tail = expected;
    }
    let mut batch_u64 = 1u64;
    for &d in &out_dims[..rank - 2] {
        batch_u64 = batch_u64.saturating_mul(d.max(1) as u64);
    }
    if batch_u64 == 0 || batch_u64 > u32::MAX as u64 {
        return None;
    }
    Some((batch_u64 as u32, rows, cols))
}

/// `[B, A, C, D] → [B, C, A, D]` (perm `[0, 2, 1, 3]`).
pub(crate) fn detect_swap12_batched_trailing(
    out_dims: &[u32],
    in_strides: &[u32],
) -> Option<(u32, u32, u32, u32)> {
    if out_dims.len() != 4 || in_strides.len() != 4 {
        return None;
    }
    let batch = out_dims[0];
    let rows = out_dims[1];
    let cols = out_dims[2];
    let trail = out_dims[3];
    if batch == 0 || rows == 0 || cols == 0 || trail == 0 {
        return None;
    }
    if in_strides[3] != 1 {
        return None;
    }
    if in_strides[1] != trail {
        return None;
    }
    if in_strides[2] != rows.saturating_mul(trail) {
        return None;
    }
    if in_strides[0] != cols.saturating_mul(rows).saturating_mul(trail) {
        return None;
    }
    Some((batch, rows, cols, trail))
}

pub(crate) fn encode_transpose_swap12_batched_trailing(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    batch: u32,
    rows: u32,
    cols: u32,
    trail: u32,
) {
    let use_tiled = rows >= 32 && cols >= 32;
    let depth = (batch as u64).saturating_mul(trail as u64);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &batch as *const u32 as *const _);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    enc.set_bytes(5, 4, &trail as *const u32 as *const _);
    // A contiguous trailing run of >= 4 floats: copy in output order.
    if trail >= 4 && !rlx_ir::env::flag("RLX_METAL_TRANSPOSE_TRAIL_3D") {
        enc.set_compute_pipeline_state(&k.transpose_swap12_trail_rows_f32);
        let total = (batch as u64) * (rows as u64) * (cols as u64) * (trail as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: total,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 256.min(total),
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    if use_tiled {
        enc.set_compute_pipeline_state(&k.transpose_swap12_batched_trail_tiled_f32);
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        let groups = crate::mtl::MTLSize {
            width: (rows as u64).div_ceil(32),
            height: (cols as u64).div_ceil(32),
            depth,
        };
        enc.dispatch_thread_groups(groups, tg);
        return;
    }
    enc.set_compute_pipeline_state(&k.transpose_swap12_batched_trail_f32);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: cols as u64,
            depth,
        },
        crate::mtl::MTLSize {
            width: 16.min(rows as u64),
            height: 16.min(cols as u64),
            depth: 1,
        },
    );
}

pub(crate) fn metal_host_slices_enabled() -> bool {
    matches!(
        rlx_ir::env::var("RLX_METAL_HOST_SLICE").as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// CPU unified-memory fallbacks for copy / elem / activation (debug only).
/// Default is GPU arena-base + u64 byte offsets (Task #50, >4 GiB arenas).
pub(crate) fn metal_host_fallback_enabled() -> bool {
    metal_host_slices_enabled() || rlx_ir::env::flag("RLX_METAL_HOST_FALLBACK")
}

/// Task #50: activations past 4 GiB need arena-base + u64 byte offsets.
pub(crate) const ARENA_LARGE_OFF: usize = 1usize << 32;

#[inline]
pub(crate) fn arena_off_large(off: usize) -> bool {
    use crate::thunk::{is_weight_off, raw_off};
    !is_weight_off(off) && raw_off(off) >= ARENA_LARGE_OFF
}

pub(crate) fn encode_transpose_2d(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
) {
    let use_tiled = rows >= 32 && cols >= 32;
    enc.set_compute_pipeline_state(if use_tiled {
        &k.transpose_2d_tiled_f32
    } else {
        &k.transpose_2d_f32
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &rows as *const u32 as *const _);
    enc.set_bytes(3, 4, &cols as *const u32 as *const _);
    if use_tiled {
        // 32x32 tile, threadgroup (32,8).
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        let groups = crate::mtl::MTLSize {
            width: (rows as u64).div_ceil(32),
            height: (cols as u64).div_ceil(32),
            depth: 1,
        };
        enc.dispatch_thread_groups(groups, tg);
    } else {
        let tg_w = k.transpose_2d_f32.thread_execution_width().min(cols as u64);
        let tg_h = (256 / tg_w.max(1)).min(rows as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: rows as u64,
                height: cols as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: tg_h,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_transpose_last2_batched(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let use_tiled = rows >= 32 && cols >= 32;
    enc.set_compute_pipeline_state(if use_tiled {
        &k.transpose_last2_batched_tiled_f32
    } else {
        &k.transpose_last2_batched_f32
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &batch as *const u32 as *const _);
    enc.set_bytes(3, 4, &rows as *const u32 as *const _);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    if use_tiled {
        let tg = crate::mtl::MTLSize {
            width: 32,
            height: 8,
            depth: 1,
        };
        let groups = crate::mtl::MTLSize {
            width: (rows as u64).div_ceil(32),
            height: (cols as u64).div_ceil(32),
            depth: batch as u64,
        };
        enc.dispatch_thread_groups(groups, tg);
    } else {
        let tg_w = k
            .transpose_last2_batched_f32
            .thread_execution_width()
            .min(rows as u64);
        let tg_h = (256 / tg_w.max(1)).min(cols as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: rows as u64,
                height: cols as u64,
                depth: batch as u64,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: tg_h,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_transpose(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    total: u32,
    out_dims: &[u32],
    in_strides: &[u32],
    half: bool,
) {
    let rank = out_dims.len() as u32;
    // Pack [out_dims..., in_strides...] into a single inline meta buffer.
    let mut meta: Vec<u32> = Vec::with_capacity(2 * out_dims.len());
    meta.extend_from_slice(out_dims);
    meta.extend_from_slice(in_strides);
    enc.set_compute_pipeline_state(if half {
        &k.transpose_nd_h
    } else {
        &k.transpose_nd
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &rank as *const u32 as *const _);
    enc.set_bytes(3, 4, &total as *const u32 as *const _);
    enc.set_bytes(4, (meta.len() * 4) as u64, meta.as_ptr() as *const _);
    let tg_w = k.transpose_nd.thread_execution_width().min(total as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: total as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_elementwise_region(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    len: u32,
    num_inputs: u32,
    num_steps: u32,
    dst: usize,
    input_offs: &[u32; 16],
    chain: &[u32; 128],
    scalar_input_mask: u32,
    input_modulus: &[u32; 16],
    prologue: u32,
    out_n: u32,
    out_c: u32,
    out_h: u32,
    out_w: u32,
    prologue_input: u32,
) {
    enc.set_compute_pipeline_state(&k.elementwise_region);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<u32>() as u64,
        &len as *const u32 as *const _,
    );
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &num_inputs as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &num_steps as *const u32 as *const _,
    );
    let dst_u32 = (dst / 4) as u32;
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &dst_u32 as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        (input_offs.len() * 4) as u64,
        input_offs.as_ptr() as *const _,
    );
    enc.set_bytes(6, (chain.len() * 4) as u64, chain.as_ptr() as *const _);
    enc.set_bytes(
        7,
        std::mem::size_of::<u32>() as u64,
        &scalar_input_mask as *const u32 as *const _,
    );
    enc.set_bytes(
        8,
        (input_modulus.len() * 4) as u64,
        input_modulus.as_ptr() as *const _,
    );
    enc.set_bytes(
        9,
        std::mem::size_of::<u32>() as u64,
        &prologue as *const u32 as *const _,
    );
    enc.set_bytes(
        10,
        std::mem::size_of::<u32>() as u64,
        &out_n as *const u32 as *const _,
    );
    enc.set_bytes(
        11,
        std::mem::size_of::<u32>() as u64,
        &out_c as *const u32 as *const _,
    );
    enc.set_bytes(
        12,
        std::mem::size_of::<u32>() as u64,
        &out_h as *const u32 as *const _,
    );
    enc.set_bytes(
        13,
        std::mem::size_of::<u32>() as u64,
        &out_w as *const u32 as *const _,
    );
    enc.set_bytes(
        14,
        std::mem::size_of::<u32>() as u64,
        &prologue_input as *const u32 as *const _,
    );
    if prologue != 0 && out_h > 0 && out_w > 0 {
        let grid = crate::mtl::MTLSize {
            width: out_w as u64,
            height: out_h as u64,
            depth: (out_n as u64) * (out_c as u64),
        };
        let tg = crate::mtl::MTLSize {
            width: 8.min(out_w as u64),
            height: 8.min(out_h as u64),
            depth: 1,
        };
        enc.dispatch_threads(grid, tg);
    } else {
        let tg_w = k
            .elementwise_region
            .thread_execution_width()
            .min(len as u64);
        enc.dispatch_threads(
            crate::mtl::MTLSize {
                width: len as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: tg_w,
                height: 1,
                depth: 1,
            },
        );
    }
}

pub(crate) fn encode_batch_elementwise_region(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    slice_len: u32,
    num_batch: u32,
    num_steps: u32,
    base_dst: usize,
    slice_elems: u32,
    batch_input_offs: &[u32; 64],
    chain: &[u32; 128],
    scalar_input_mask: u32,
    input_modulus: &[u32; 16],
) {
    enc.set_compute_pipeline_state(&k.batch_elementwise_region);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_bytes(
        1,
        std::mem::size_of::<u32>() as u64,
        &slice_len as *const u32 as *const _,
    );
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &num_batch as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &num_steps as *const u32 as *const _,
    );
    let base_dst_u32 = (base_dst / 4) as u32;
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &base_dst_u32 as *const u32 as *const _,
    );
    enc.set_bytes(
        5,
        std::mem::size_of::<u32>() as u64,
        &slice_elems as *const u32 as *const _,
    );
    enc.set_bytes(
        6,
        (batch_input_offs.len() * 4) as u64,
        batch_input_offs.as_ptr() as *const _,
    );
    enc.set_bytes(7, (chain.len() * 4) as u64, chain.as_ptr() as *const _);
    enc.set_bytes(
        8,
        std::mem::size_of::<u32>() as u64,
        &scalar_input_mask as *const u32 as *const _,
    );
    enc.set_bytes(
        9,
        (input_modulus.len() * 4) as u64,
        input_modulus.as_ptr() as *const _,
    );
    let tg_w = k
        .batch_elementwise_region
        .thread_execution_width()
        .min(slice_len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: slice_len as u64,
            height: 1,
            depth: num_batch as u64,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_scatter_add(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    updates: usize,
    indices: usize,
    dst: usize,
    num_updates: u32,
    out_dim: u32,
    trailing: u32,
) {
    // Phase 0: zero the output buffer (out_dim * trailing u32 atomics).
    let out_total = out_dim * trailing;
    enc.set_compute_pipeline_state(&k.scatter_add_zero);
    enc.set_buffer(0, Some(buffer), dst as u64);
    enc.set_bytes(1, 4, &out_total as *const u32 as *const _);
    let tg_w0 = k
        .scatter_add_zero
        .thread_execution_width()
        .min(out_total as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: out_total as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w0,
            height: 1,
            depth: 1,
        },
    );

    // Phase 1: atomic accumulate.
    enc.set_compute_pipeline_state(&k.scatter_add_accumulate);
    enc.set_buffer(0, Some(buffer), updates as u64);
    enc.set_buffer(1, Some(buffer), indices as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &trailing as *const u32 as *const _);
    enc.set_bytes(4, 4, &num_updates as *const u32 as *const _);
    enc.set_bytes(5, 4, &out_dim as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: trailing as u64,
        height: num_updates as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 8.min(trailing as u64),
        height: 8.min(num_updates as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_grouped_matmul(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    input: usize,
    weight: usize,
    expert_idx: usize,
    dst: usize,
    m: u32,
    k_dim: u32,
    n: u32,
    num_experts: u32,
    // `weight` is `[E, N, K]` with a folded-away transpose. Only ever true on
    // the `m <= 4` path, which the compiler enforces — the prefill kernel below
    // has no transposed variant and would read the bank in the wrong layout.
    w_transposed: bool,
) {
    // Decode (small m) has too little column parallelism for the one-thread-per-
    // output kernel; route it to the K-split GEMV instead. Prefill keeps the
    // simple kernel, where m*n threads is already plenty.
    assert!(
        !w_transposed || m <= 4,
        "rlx-metal: grouped matmul with a folded bank transpose reached the \
         prefill kernel (m = {m}), which reads `[E, K, N]`"
    );
    if m <= 4 {
        // The `_bt` variant swaps the threadgroup axes so its lanes span `k`,
        // which is the contiguous axis of `[E, N, K]` — same coalescing, other
        // layout. See the kernel for why the mapping has to move with it.
        enc.set_compute_pipeline_state(if w_transposed {
            &k.grouped_gemv_splitk_bt
        } else {
            &k.grouped_gemv_splitk
        });
        enc.set_buffer(0, Some(buffer), input as u64);
        enc.set_buffer(1, Some(buffer), weight as u64);
        enc.set_buffer(2, Some(buffer), expert_idx as u64);
        enc.set_buffer(3, Some(buffer), dst as u64);
        enc.set_bytes(4, 4, &k_dim as *const u32 as *const _);
        enc.set_bytes(5, 4, &n as *const u32 as *const _);
        enc.set_bytes(6, 4, &num_experts as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: n.div_ceil(32) as u64,
                height: m as u64,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 32,
                depth: 1,
            },
        );
        return;
    }
    enc.set_compute_pipeline_state(&k.grouped_matmul);
    enc.set_buffer(0, Some(buffer), input as u64);
    enc.set_buffer(1, Some(buffer), weight as u64);
    enc.set_buffer(2, Some(buffer), expert_idx as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &m as *const u32 as *const _);
    enc.set_bytes(5, 4, &k_dim as *const u32 as *const _);
    enc.set_bytes(6, 4, &n as *const u32 as *const _);
    enc.set_bytes(7, 4, &num_experts as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: n as u64,
        height: m as u64,
        depth: 1,
    };
    // Size the threadgroup off the pipeline instead of a fixed 8x8. MoE *decode*
    // runs this with m == 1, where 8x8 degenerates to an 8-thread threadgroup —
    // Metal issues in SIMD groups of 32, so 24 of every 32 lanes idled, on 368
    // dispatches per token. Putting the execution width along `n` (contiguous, so
    // the weight reads stay coalesced) and filling the rest with rows keeps every
    // lane busy for both decode (m=1) and prefill (m=seq).
    let ew = k.grouped_matmul.thread_execution_width().max(1);
    let max_t = k.grouped_matmul.max_total_threads_per_threadgroup().max(1);
    // Execution-width along `n` (contiguous, so weight reads stay coalesced) and
    // fill the rest with rows. Tried instead making this wide-and-shallow (one row
    // per threadgroup) so each threadgroup streams a single expert slab: MEASURED
    // WORSE for prefill, 146 -> 127 tok/s. Too few, too large threadgroups costs
    // more scheduling flexibility than the cache locality wins.
    let tg_w = ew.min(n as u64).max(1);
    let tg_h = (max_t / tg_w).min(m as u64).max(1);
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: tg_h,
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_topk(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    axis_dim: u32,
    k_val: u32,
) {
    enc.set_compute_pipeline_state(&k.topk_lastax);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &axis_dim as *const u32 as *const _);
    enc.set_bytes(3, 4, &k_val as *const u32 as *const _);
    // One 256-thread group per row (the kernel reduces in threadgroup memory
    // sized for 256).
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: outer as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_reduce_axes(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    outer: u32,
    reduced: u32,
    inner: u32,
    op: rlx_ir::op::ReduceOp,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    use rlx_ir::op::ReduceOp;
    let op_kind: u32 = match op {
        ReduceOp::Sum => 0,
        ReduceOp::Mean => 1,
        ReduceOp::Max => 2,
        ReduceOp::Min => 3,
        ReduceOp::Prod => 4,
    };
    // SIMD variant for Sum/Mean when the reduced axis is long and there are few
    // outputs (the bias/beta grad-sum pattern): one 32-wide threadgroup per
    // output parallelizes the reduction the scalar kernel serializes.
    let use_simd = matches!(dt, HalfFlag::F32)
        && matches!(op, ReduceOp::Sum | ReduceOp::Mean)
        && reduced >= 64
        && (inner as u64 * outer as u64) <= reduced as u64
        && rlx_ir::env::flag("RLX_METAL_REDUCE_SIMD");
    if use_simd {
        enc.set_compute_pipeline_state(&k.reduce_axes_sum_simd);
        enc.set_buffer(0, Some(buffer), src as u64);
        enc.set_buffer(1, Some(buffer), dst as u64);
        enc.set_bytes(2, 4, &reduced as *const u32 as *const _);
        enc.set_bytes(3, 4, &inner as *const u32 as *const _);
        enc.set_bytes(4, 4, &op_kind as *const u32 as *const _);
        enc.dispatch_thread_groups(
            crate::mtl::MTLSize {
                width: inner as u64 * outer as u64,
                height: 1,
                depth: 1,
            },
            crate::mtl::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        return;
    }
    let pipeline = match dt {
        HalfFlag::F32 => &k.reduce_axes,
        HalfFlag::F16 => &k.reduce_axes_h,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &reduced as *const u32 as *const _);
    enc.set_bytes(3, 4, &inner as *const u32 as *const _);
    enc.set_bytes(4, 4, &op_kind as *const u32 as *const _);
    let grid = crate::mtl::MTLSize {
        width: inner as u64,
        height: outer as u64,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: 16.min(inner as u64),
        height: 16.min(outer as u64),
        depth: 1,
    };
    enc.dispatch_threads(grid, tg);
}

pub(crate) fn encode_compare(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    lhs: usize,
    rhs: usize,
    dst: usize,
    len: u32,
    op: rlx_ir::op::CmpOp,
    lhs_scalar: bool,
    rhs_scalar: bool,
) {
    use rlx_ir::op::CmpOp;
    let op_kind: u32 = match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    };
    let bcast = lhs_scalar || rhs_scalar;
    let pipeline = if bcast {
        &k.elem_compare_bcast
    } else {
        &k.elem_compare
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), lhs as u64);
    enc.set_buffer(1, Some(buffer), rhs as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &op_kind as *const u32 as *const _);
    if bcast {
        let flags: u32 = u32::from(lhs_scalar) | (u32::from(rhs_scalar) << 1);
        enc.set_bytes(5, 4, &flags as *const u32 as *const _);
    }
    let tg_w = pipeline.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_where(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    cond: usize,
    on_true: usize,
    on_false: usize,
    dst: usize,
    len: u32,
    cond_scalar: bool,
    true_scalar: bool,
    false_scalar: bool,
) {
    let bcast = cond_scalar || true_scalar || false_scalar;
    let pipeline = if bcast {
        &k.elem_where_bcast
    } else {
        &k.elem_where
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), cond as u64);
    enc.set_buffer(1, Some(buffer), on_true as u64);
    enc.set_buffer(2, Some(buffer), on_false as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    if bcast {
        let flags: u32 =
            u32::from(cond_scalar) | (u32::from(true_scalar) << 1) | (u32::from(false_scalar) << 2);
        enc.set_bytes(5, 4, &flags as *const u32 as *const _);
    }
    let tg_w = pipeline.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fma(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    a: usize,
    b: usize,
    c: usize,
    dst: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.elem_fma);
    enc.set_buffer(0, Some(buffer), a as u64);
    enc.set_buffer(1, Some(buffer), b as u64);
    enc.set_buffer(2, Some(buffer), c as u64);
    enc.set_buffer(3, Some(buffer), dst as u64);
    enc.set_bytes(4, 4, &len as *const u32 as *const _);
    let tg_w = k.elem_fma.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_relu_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.relu_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    let tg_w = k.relu_backward.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_activation_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    x: usize,
    dy: usize,
    dx: usize,
    len: u32,
    op: u32,
) {
    enc.set_compute_pipeline_state(&k.activation_backward);
    enc.set_buffer(0, Some(buffer), x as u64);
    enc.set_buffer(1, Some(buffer), dy as u64);
    enc.set_buffer(2, Some(buffer), dx as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    enc.set_bytes(4, 4, &op as *const u32 as *const _);
    let tg_w = k
        .activation_backward
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_complex_norm_sq(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.complex_norm_sq);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    let tg_w = k.complex_norm_sq.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_complex_norm_sq_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    z: usize,
    g: usize,
    dz: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.complex_norm_sq_backward);
    enc.set_buffer(0, Some(buffer), z as u64);
    enc.set_buffer(1, Some(buffer), g as u64);
    enc.set_buffer(2, Some(buffer), dz as u64);
    enc.set_bytes(3, 4, &len as *const u32 as *const _);
    let tg_w = k
        .complex_norm_sq_backward
        .thread_execution_width()
        .min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_conjugate_c64(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    len: u32,
) {
    enc.set_compute_pipeline_state(&k.conjugate_c64);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(2, 4, &len as *const u32 as *const _);
    let tg_w = k.conjugate_c64.thread_execution_width().min(len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
struct FftButterflyStageParams {
    batch: u32,
    n_fft: u32,
    stage: u32,
    n_half: u32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fft_butterfly_stage(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    state: usize,
    out: usize,
    gate: usize,
    rev: usize,
    tw_re: usize,
    tw_im: usize,
    batch: u32,
    n_fft: u32,
    stage: u32,
) {
    let n_half = n_fft / 2;
    if batch == 0 || n_half == 0 {
        return;
    }
    let p = FftButterflyStageParams {
        batch,
        n_fft,
        stage,
        n_half,
    };
    enc.set_compute_pipeline_state(&k.fft_butterfly_stage);
    enc.set_buffer(0, Some(buffer), state as u64);
    enc.set_buffer(1, Some(buffer), out as u64);
    enc.set_buffer(2, Some(buffer), gate as u64);
    enc.set_buffer(3, Some(buffer), rev as u64);
    enc.set_buffer(4, Some(buffer), tw_re as u64);
    enc.set_buffer(5, Some(buffer), tw_im as u64);
    enc.set_bytes(
        6,
        std::mem::size_of::<FftButterflyStageParams>() as u64,
        &p as *const FftButterflyStageParams as *const _,
    );
    let tg_w = k
        .fft_butterfly_stage
        .thread_execution_width()
        .min(n_half as u64)
        .max(1);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n_half as u64,
            height: batch as u64,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
struct FakeQuantizeParams {
    n: u32,
    chan_dim: u32,
    inner: u32,
    q_max: f32,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fake_quantize_fixed(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    scale: usize,
    dst: usize,
    n: u32,
    chan_dim: u32,
    inner: u32,
    q_max: f32,
) {
    if n == 0 {
        return;
    }
    let p = FakeQuantizeParams {
        n,
        chan_dim,
        inner,
        q_max,
    };
    enc.set_compute_pipeline_state(&k.fake_quantize_fixed);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), scale as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<FakeQuantizeParams>() as u64,
        &p as *const FakeQuantizeParams as *const _,
    );
    let tg_w = k.fake_quantize_fixed.thread_execution_width().min(n as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: n as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_fake_quantize_perbatch(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n: u32,
    chan_dim: u32,
    inner: u32,
    q_max: f32,
) {
    if n == 0 || chan_dim == 0 {
        return;
    }
    let p = FakeQuantizeParams {
        n,
        chan_dim,
        inner,
        q_max,
    };
    enc.set_compute_pipeline_state(&k.fake_quantize_perbatch);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(
        2,
        std::mem::size_of::<FakeQuantizeParams>() as u64,
        &p as *const FakeQuantizeParams as *const _,
    );
    let tg_w = k
        .fake_quantize_perbatch
        .thread_execution_width()
        .min(chan_dim as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: chan_dim as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// Standalone softmax: one threadgroup per row, in-place exp+normalize.
/// Threadgroup size must be a power of 2 and ≤256 (the kernel's reduction
/// buffer). Picks the largest pow2 ≤ cols, capped at 256.
/// `Thunk::SoftmaxAdd`: one threadgroup a row, as `encode_softmax`.
pub(crate) fn encode_softmax_add(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    rows: u32,
    cols: u32,
    adds: &[Option<(usize, u32, u32)>; 2],
    dt: crate::thunk::HalfFlag,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(match dt {
        crate::thunk::HalfFlag::F16 => &k.softmax_lastax_add_h,
        crate::thunk::HalfFlag::F32 => &k.softmax_lastax_add,
    });
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_bytes(1, 4, &cols as *const u32 as *const _);
    enc.set_buffer(2, Some(buffer), dst as u64);
    for (slot, a) in adds.iter().enumerate() {
        // An absent addend is never read; bind the source so no buffer is nil.
        let (off, mid, post) = a.unwrap_or((src, 1, 1));
        let p: [u32; 4] = [u32::from(a.is_some()), mid, post, 0];
        enc.set_buffer(3 + slot as u64, Some(buffer), off as u64);
        enc.set_bytes(5 + slot as u64, 16, p.as_ptr() as *const _);
    }
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

pub(crate) fn encode_softmax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    data: usize,
    rows: u32,
    cols: u32,
    dt: crate::thunk::HalfFlag,
) {
    use crate::thunk::HalfFlag;
    let out_of_place = src != data;
    assert!(
        !out_of_place || dt == HalfFlag::F32,
        "out-of-place softmax is f32-only"
    );
    let pipeline = match dt {
        HalfFlag::F32 if out_of_place => &k.softmax_lastax_out,
        HalfFlag::F32 => &k.softmax_lastax,
        HalfFlag::F16 => &k.softmax_lastax_h,
    };
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    if rlx_ir::env::flag("RLX_METAL_SOFTMAX_TRACE") {
        eprintln!("[softmax-trace] rows={rows} cols={cols} tg_w={tg_w} dt={dt:?}");
    }
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    if out_of_place {
        enc.set_buffer(2, Some(buffer), data as u64);
    }
    enc.set_bytes(
        1,
        std::mem::size_of::<u32>() as u64,
        &cols as *const u32 as *const _,
    );
    // One threadgroup per row via dispatch_thread_groups. `dispatch_threads`
    // with a row-packed grid (width = tg_w * rows) is what this used to do,
    // matching the "pack rows along width, threadgroup_position_in_grid.x is
    // the row index" trick used elsewhere (encode_layer_norm, etc.) — but for
    // this specific one-threadgroup-per-row reduction shape it intermittently
    // corrupted a handful of output rows (observed as scattered NaNs in
    // Softmax rows immediately following a clean, NaN-free MatMul input;
    // reproduced in F5-TTS DiT attention on Apple Silicon Metal, ~15-20% of
    // dispatches). `dispatch_thread_groups` with an explicit threadgroup
    // count is the uniform/reliable dispatch form and is what every other
    // one-threadgroup-per-row reduction kernel here already uses
    // (encode_layer_norm, encode_rms_norm, encode_fused_residual_ln) — only
    // encode_softmax and the softmax_cross_entropy_* encoders still used the
    // buggy dispatch_threads form; all are fixed to match.
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

/// Fused dense softmax cross-entropy: one threadgroup per row, three
/// threadgroup reductions (row max, Σexp, Σtargets·logits). `cols` is
/// the class count C. Threadgroup width is the largest pow2 ≤ cols,
/// capped at 256 (the kernel's reduction buffer). f32 only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_softmax_cross_entropy_dense(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    logits: usize,
    targets: usize,
    dst: usize,
    rows: u32,
    cols: u32,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(&k.softmax_cross_entropy_dense);
    enc.set_buffer(0, Some(buffer), logits as u64);
    enc.set_buffer(1, Some(buffer), targets as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &cols as *const u32 as *const _,
    );
    // One threadgroup per row via dispatch_thread_groups (not
    // dispatch_threads with a row-packed grid — see encode_softmax).
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_softmax_cross_entropy_with_logits(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    logits: usize,
    labels: usize,
    dst: usize,
    rows: u32,
    cols: u32,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(&k.softmax_cross_entropy_with_logits);
    enc.set_buffer(0, Some(buffer), logits as u64);
    enc.set_buffer(1, Some(buffer), labels as u64);
    enc.set_buffer(2, Some(buffer), dst as u64);
    enc.set_bytes(3, 4, &cols as *const u32 as *const _);
    // One threadgroup per row via dispatch_thread_groups (see encode_softmax).
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_softmax_cross_entropy_backward(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    logits: usize,
    labels: usize,
    d_loss: usize,
    dlogits: usize,
    rows: u32,
    cols: u32,
) {
    let mut tg_w: u64 = 1;
    while tg_w * 2 <= cols as u64 && tg_w * 2 <= 256 {
        tg_w *= 2;
    }
    enc.set_compute_pipeline_state(&k.softmax_cross_entropy_backward);
    enc.set_buffer(0, Some(buffer), logits as u64);
    enc.set_buffer(1, Some(buffer), labels as u64);
    enc.set_buffer(2, Some(buffer), d_loss as u64);
    enc.set_buffer(3, Some(buffer), dlogits as u64);
    enc.set_bytes(4, 4, &cols as *const u32 as *const _);
    // One threadgroup per row via dispatch_thread_groups (see encode_softmax).
    let groups = crate::mtl::MTLSize {
        width: rows as u64,
        height: 1,
        depth: 1,
    };
    let tg = crate::mtl::MTLSize {
        width: tg_w,
        height: 1,
        depth: 1,
    };
    enc.dispatch_thread_groups(groups, tg);
}

pub(crate) fn metal_concat_multi_enabled() -> bool {
    !rlx_ir::env::flag("RLX_METAL_CONCAT_MULTI")
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ConcatSegGpu {
    // u64 because for ≥4 GB models the source byte offset exceeds u32 and
    // u32-truncation wrap-around made `repeat_kv` write to the wrong slot,
    // leaving K_rep / V_rep as zeros and SDPA output as zero (task #50).
    pub(crate) src: u64,
    pub(crate) dst_col: u32,
    pub(crate) len: u32,
}

/// Dispatch a concat-along-last-axis. Uses one multi-segment kernel when possible.
/// Mid-axis concat (inner > 1) encoded entirely into the live command buffer
/// — one 1D dispatch per input segment, NO commit/wait. Replaces the
/// per-concat `commit + wait_until_completed` host-copy fallback that
/// serialized a decode step into one GPU submission per concat (the dominant
/// Metal decode cost on KV caches). Offsets are element offsets within the
/// f32/f16 arena; the kernel takes ulong byte offsets so it is correct on
/// >4 GiB arenas (task #50). `dst`/`inputs` offsets are byte offsets into the
/// arena (as stored in the thunk).
pub(crate) fn encode_concat_midaxis(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dst: usize,
    outer: u32,
    dst_axis: u32,
    inner: u32,
    dt: crate::thunk::HalfFlag,
    inputs: &[(usize, u32)],
    input_dts: &[crate::thunk::HalfFlag],
) {
    use crate::thunk::HalfFlag;
    // `dst`/`src_off` are byte offsets into the arena (the kernel adds them to
    // a char* base, then indexes elements), so no element-size scaling here.
    let inner_e = inner as u64;
    let mut axis_off: u32 = 0;
    for (seg_i, &(src_off, src_axis)) in inputs.iter().enumerate() {
        let total = outer as u64 * src_axis as u64 * inner_e;
        if total == 0 {
            axis_off += src_axis;
            continue;
        }
        // Per-segment pipeline: when a source dtype differs from the output
        // (an F32 segment into an F16 concat — e.g. an F32 `k_rope` after a pass
        // dropped its cast), CONVERT (read f32, write half) instead of reading
        // f32 bytes as half (→ inf/NaN saturation).
        let src_dt = input_dts.get(seg_i).copied().unwrap_or(dt);
        // One outer row: the segment is a single contiguous block. Copy it
        // 16 bytes per thread instead of one element per index decode — the
        // same bytes whether they hold four floats or eight halves.
        let elem: u64 = if matches!(dt, HalfFlag::F16) { 2 } else { 4 };
        let dst_seg = dst as u64 + axis_off as u64 * inner_e * elem;
        let bytes = total * elem;
        if outer == 1
            && src_dt == dt
            && bytes.is_multiple_of(16)
            && dst_seg.is_multiple_of(16)
            && (src_off as u64).is_multiple_of(16)
            && bytes / 16 <= u32::MAX as u64
        {
            let n4 = (bytes / 16) as u32;
            let src_byte = src_off as u64;
            enc.set_compute_pipeline_state(&k.copy_f32x4);
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_bytes(1, 8, &dst_seg as *const u64 as *const _);
            enc.set_bytes(2, 8, &src_byte as *const u64 as *const _);
            enc.set_bytes(3, 4, &n4 as *const u32 as *const _);
            enc.dispatch_threads(
                crate::mtl::MTLSize {
                    width: n4 as u64,
                    height: 1,
                    depth: 1,
                },
                crate::mtl::MTLSize {
                    width: 256u64.min(n4 as u64).max(1),
                    height: 1,
                    depth: 1,
                },
            );
            axis_off += src_axis;
            continue;
        }
        let pipeline = match (src_dt, dt) {
            (HalfFlag::F32, HalfFlag::F16) => &k.concat_midaxis_seg_f32_to_f16,
            (HalfFlag::F16, HalfFlag::F32) => &k.concat_midaxis_seg_f16_to_f32,
            (HalfFlag::F16, HalfFlag::F16) => &k.concat_midaxis_seg_h,
            (HalfFlag::F32, HalfFlag::F32) => &k.concat_midaxis_seg,
        };
        enc.set_compute_pipeline_state(pipeline);
        enc.set_buffer(0, Some(buffer), 0);
        let dst_byte = dst as u64; // already a byte offset
        let src_byte = src_off as u64;
        enc.set_bytes(1, 8, &dst_byte as *const u64 as *const _);
        enc.set_bytes(2, 8, &src_byte as *const u64 as *const _);
        enc.set_bytes(3, 4, &outer as *const u32 as *const _);
        enc.set_bytes(4, 4, &dst_axis as *const u32 as *const _);
        enc.set_bytes(5, 4, &src_axis as *const u32 as *const _);
        enc.set_bytes(6, 4, &inner as *const u32 as *const _);
        enc.set_bytes(7, 4, &axis_off as *const u32 as *const _);
        let tg = 256u64.min(total);
        let grid = crate::mtl::MTLSize {
            width: total,
            height: 1,
            depth: 1,
        };
        let tgs = crate::mtl::MTLSize {
            width: tg.max(1),
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(grid, tgs);
        axis_off += src_axis;
    }
}

pub(crate) fn encode_concat_lastax(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    dst: usize,
    outer: u32,
    dst_axis: u32,
    dt: crate::thunk::HalfFlag,
    inputs: &[(usize, u32)],
) {
    use crate::thunk::HalfFlag;
    // Historically `concat_lastax_multi{,4}` was reported to mis-copy beyond 8
    // segments on Apple GPUs and we fell through to the per-segment kernels for
    // GQA `repeat_kv` (16 head slices). Per-segment fallback uses `set_buffer`
    // at large arena offsets which silently drops writes on ≥4 GB models
    // (task #50). The multi kernel takes byte offsets from `ConcatSeg` (now
    // u64) and binds `arena` at offset 0 — works at any offset.
    // The multi kernels copy 4-byte units. Half segments whose lengths are all
    // even are whole units too: the same bytes, lengths halved.
    let half_as_words = matches!(dt, HalfFlag::F16)
        && dst_axis.is_multiple_of(2)
        && inputs.iter().all(|&(_, len)| len.is_multiple_of(2));
    if inputs.len() >= 2
        && inputs.len() <= NARROW_BATCH_MAX
        && (matches!(dt, HalfFlag::F32) || half_as_words)
        && metal_concat_multi_enabled()
    {
        let unit = if half_as_words { 2 } else { 1 };
        let dst_axis = dst_axis / unit;
        let mut cum = 0u32;
        let segs: Vec<ConcatSegGpu> = inputs
            .iter()
            .map(|&(src_off, src_axis)| {
                let seg = ConcatSegGpu {
                    src: src_off as u64,
                    dst_col: cum,
                    len: src_axis / unit,
                };
                cum += src_axis / unit;
                seg
            })
            .collect();
        let num_seg = segs.len() as u32;
        let max_len = segs.iter().map(|s| s.len).max().unwrap_or(0);
        let use_vec4 = dst_axis.is_multiple_of(4)
            && cum == dst_axis
            && segs
                .iter()
                .all(|s| (s.dst_col % 4) == 0 && (s.len % 4) == 0 && s.len >= 4);
        if use_vec4 {
            let dst_axis4 = dst_axis / 4;
            let max_len4 = max_len / 4;
            enc.set_compute_pipeline_state(&k.concat_lastax_multi4);
            enc.set_buffer(0, Some(buffer), 0);
            let dst_u64 = dst as u64;
            enc.set_bytes(1, 8, &dst_u64 as *const u64 as *const _);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &dst_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
            enc.set_bytes(
                5,
                (segs.len() * std::mem::size_of::<ConcatSegGpu>()) as u64,
                segs.as_ptr() as *const _,
            );
            let grid = crate::mtl::MTLSize {
                width: max_len4 as u64,
                height: outer as u64,
                depth: num_seg as u64,
            };
            // Task #50: total threads per threadgroup must be ≤ 1024 on
            // Apple Silicon. Width×height×depth previously was 64×4×num_seg —
            // exceeds the cap once num_seg≥5 (GQA repeat_kv concats 16 head
            // slices). Metal silently fails the dispatch when over the cap,
            // leaving the destination buffer zero, which manifested as the
            // long-standing K_rep / V_rep zero bug on Gemma 4 12B SWA layers.
            let tg_depth = (1024u64 / (64 * 4)).min(num_seg as u64).max(1);
            let tg = crate::mtl::MTLSize {
                width: 64.min(max_len4 as u64),
                height: 4.min(outer as u64),
                depth: tg_depth,
            };
            enc.dispatch_threads(grid, tg);
            return;
        }
        enc.set_compute_pipeline_state(&k.concat_lastax_multi);
        enc.set_buffer(0, Some(buffer), 0);
        let dst_u64 = dst as u64;
        enc.set_bytes(1, 8, &dst_u64 as *const u64 as *const _);
        enc.set_bytes(2, 4, &outer as *const u32 as *const _);
        enc.set_bytes(3, 4, &dst_axis as *const u32 as *const _);
        enc.set_bytes(4, 4, &num_seg as *const u32 as *const _);
        enc.set_bytes(
            5,
            (segs.len() * std::mem::size_of::<ConcatSegGpu>()) as u64,
            segs.as_ptr() as *const _,
        );
        let grid = crate::mtl::MTLSize {
            width: max_len as u64,
            height: outer as u64,
            depth: num_seg as u64,
        };
        // Task #50: cap total threads per threadgroup at 1024.
        let tg_depth = (1024u64 / (32 * 8)).min(num_seg as u64).max(1);
        let tg = crate::mtl::MTLSize {
            width: 32.min(max_len as u64),
            height: 8.min(outer as u64),
            depth: tg_depth,
        };
        enc.dispatch_threads(grid, tg);
        return;
    }

    let pipeline = match dt {
        HalfFlag::F32 => &k.concat_segment_lastax,
        HalfFlag::F16 => &k.concat_segment_lastax_h,
    };
    let mut cum: u32 = 0;
    for &(src_off, src_axis) in inputs {
        let use_vec4 = matches!(dt, HalfFlag::F32)
            && (src_axis % 4) == 0
            && dst_axis.is_multiple_of(4)
            && cum.is_multiple_of(4)
            && src_axis >= 4;
        if use_vec4 {
            let src_axis4 = src_axis / 4;
            let dst_axis4 = dst_axis / 4;
            let dst_col4 = cum / 4;
            enc.set_compute_pipeline_state(&k.concat_segment_lastax4);
            // Large set_buffer offsets silently drop kernel writes on
            // M-series at offsets ≥ ~4 GB (task #50). Bind to arena base
            // and pass byte offsets as ulong constants in buffers 6/7.
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis4 as *const u32 as *const _);
            enc.set_bytes(4, 4, &dst_axis4 as *const u32 as *const _);
            enc.set_bytes(5, 4, &dst_col4 as *const u32 as *const _);
            let src_off_u64 = src_off as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_off_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: src_axis4 as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 64.min(src_axis4 as u64),
                height: 4.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        } else {
            enc.set_compute_pipeline_state(pipeline);
            // Task #50: same arena-base + ulong-offset workaround.
            enc.set_buffer(0, Some(buffer), 0);
            enc.set_buffer(1, Some(buffer), 0);
            enc.set_bytes(2, 4, &outer as *const u32 as *const _);
            enc.set_bytes(3, 4, &src_axis as *const u32 as *const _);
            enc.set_bytes(4, 4, &dst_axis as *const u32 as *const _);
            enc.set_bytes(5, 4, &cum as *const u32 as *const _);
            let src_off_u64 = src_off as u64;
            let dst_u64 = dst as u64;
            enc.set_bytes(6, 8, &src_off_u64 as *const u64 as *const _);
            enc.set_bytes(7, 8, &dst_u64 as *const u64 as *const _);
            let grid = crate::mtl::MTLSize {
                width: src_axis as u64,
                height: outer as u64,
                depth: 1,
            };
            let tg = crate::mtl::MTLSize {
                width: 16.min(src_axis as u64),
                height: 16.min(outer as u64),
                depth: 1,
            };
            enc.dispatch_threads(grid, tg);
        }
        cum += src_axis;
    }
}

/// Dispatch a FusedSwiGLU kernel. Picks the variant matching `(src_dt, dst_dt)`:
/// f32→f32, f16→f16, f32→f16 (cast), f16→f32 (cast).
pub(crate) fn encode_fused_swiglu(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    src: usize,
    dst: usize,
    n_half: u32,
    total: u32,
    src_dt: crate::thunk::HalfFlag,
    dst_dt: crate::thunk::HalfFlag,
    gate_first: bool,
) {
    use crate::thunk::HalfFlag;
    let gate_first_u32 = u32::from(gate_first);
    let pipeline = match (src_dt, dst_dt) {
        (HalfFlag::F32, HalfFlag::F32) => &k.fused_swiglu,
        (HalfFlag::F16, HalfFlag::F16) => &k.fused_swiglu_h,
        (HalfFlag::F32, HalfFlag::F16) => &k.fused_swiglu_cast_f32_to_f16,
        (HalfFlag::F16, HalfFlag::F32) => &k.fused_swiglu_cast_f16_to_f32,
    };
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), src as u64);
    enc.set_buffer(1, Some(buffer), dst as u64);
    enc.set_bytes(
        2,
        std::mem::size_of::<u32>() as u64,
        &n_half as *const u32 as *const _,
    );
    enc.set_bytes(
        3,
        std::mem::size_of::<u32>() as u64,
        &total as *const u32 as *const _,
    );
    enc.set_bytes(
        4,
        std::mem::size_of::<u32>() as u64,
        &gate_first_u32 as *const u32 as *const _,
    );
    let tg_w = pipeline.thread_execution_width().min(total as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: total as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

#[repr(C)]
struct RoundFmtParams {
    n: u32,
    last_dim: u32,
    block: u32,
    mode: u32,
    man_bits: i32,
    emin: i32,
    emax: i32,
    max_normal: f32,
}

/// `Op::RoundToFormat`: one thread per element, or per block in mode 2.
#[allow(clippy::too_many_arguments)]
///
/// Each operand comes as its resolved `(buffer, byte offset)`: a weight-tagged
/// offset lives in the separate weight buffer, not the activation arena.
pub(crate) fn encode_round_to_format(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    src: (&crate::mtl::Buffer, usize),
    amax: Option<(&crate::mtl::Buffer, usize)>,
    dst: (&crate::mtl::Buffer, usize),
    n: u32,
    last_dim: u32,
    block: u32,
    mode: u32,
    format: rlx_ir::FloatFormat,
) {
    let last_dim = last_dim.max(1);
    let p = RoundFmtParams {
        n,
        last_dim,
        block: block.max(1),
        mode,
        man_bits: format.man_bits as i32,
        emin: format.emin(),
        emax: format.emax(),
        max_normal: format.max_normal,
    };
    let threads = if mode >= 2 {
        (n / last_dim) * last_dim.div_ceil(p.block)
    } else {
        n
    };
    enc.set_compute_pipeline_state(&k.round_to_format);
    enc.set_buffer(0, Some(src.0), src.1 as u64);
    enc.set_buffer(1, Some(dst.0), dst.1 as u64);
    // Unused unless mode 1; bind something valid either way.
    let amax = amax.unwrap_or(src);
    enc.set_buffer(2, Some(amax.0), amax.1 as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<RoundFmtParams>() as u64,
        &p as *const RoundFmtParams as *const _,
    );
    let tg_w = k
        .round_to_format
        .thread_execution_width()
        .min(threads.max(1) as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: threads as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg_w,
            height: 1,
            depth: 1,
        },
    );
}

/// `DfParams` in `kernels::DF_MSL`.
#[repr(C)]
#[derive(Default)]
struct DfParams {
    len: u32,
    rank: u32,
    op: u32,
    k: u32,
    m: u32,
    n: u32,
    a_batch: u32,
    b_batch: u32,
    red_len: u32,
    kept_rank: u32,
    red_rank: u32,
    pad: u32,
    d0: [u32; 8],
    s0: [u32; 8],
    s1: [u32; 8],
    d1: [u32; 8],
    s2: [u32; 8],
}

/// `Op::DoubleSingle`: one thread per output pair.
pub(crate) fn encode_double_single(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    op: &rlx_ir::double_single::DfOp,
    plan: &rlx_ir::double_single::DfPlan,
    a: (&crate::mtl::Buffer, usize),
    b: (&crate::mtl::Buffer, usize),
    dst: (&crate::mtl::Buffer, usize),
) {
    use rlx_ir::double_single::DfPlan;
    let mut p = DfParams::default();
    let pipe = match plan {
        DfPlan::Elementwise {
            len,
            rank,
            out_dims,
            a_strides,
            b_strides,
        } => {
            p.len = *len as u32;
            p.rank = *rank as u32;
            p.op = op.code();
            p.d0 = *out_dims;
            p.s0 = *a_strides;
            p.s1 = *b_strides;
            &k.df_elementwise
        }
        DfPlan::MatMul {
            batch,
            m,
            k: kk,
            n,
            a_batch,
            b_batch,
        } => {
            p.len = (batch * m * n) as u32;
            p.m = *m as u32;
            p.k = *kk as u32;
            p.n = *n as u32;
            p.a_batch = *a_batch as u32;
            p.b_batch = *b_batch as u32;
            &k.df_matmul
        }
        DfPlan::Sum {
            out_len,
            red_len,
            kept_rank,
            kept_dims,
            kept_strides,
            red_rank,
            red_dims,
            red_strides,
        } => {
            p.len = *out_len as u32;
            p.op = op.code();
            p.red_len = *red_len as u32;
            p.kept_rank = *kept_rank as u32;
            p.red_rank = *red_rank as u32;
            p.d0 = *kept_dims;
            p.s0 = *kept_strides;
            p.d1 = *red_dims;
            p.s2 = *red_strides;
            &k.df_sum
        }
    };
    if p.len == 0 {
        return;
    }
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(a.0), a.1 as u64);
    enc.set_buffer(1, Some(b.0), b.1 as u64);
    enc.set_buffer(2, Some(dst.0), dst.1 as u64);
    enc.set_bytes(
        3,
        std::mem::size_of::<DfParams>() as u64,
        &p as *const DfParams as *const _,
    );
    let tg = pipe.thread_execution_width().min(p.len as u64);
    enc.dispatch_threads(
        crate::mtl::MTLSize {
            width: p.len as u64,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );
}

/// `RLX_METAL_NVFP4_MM_OFF=1`: keep NVFP4 matmuls on the dequant-to-f32
/// staging + MPS path instead of the native GEMMs.
pub(crate) fn nvfp4_mm_off() -> bool {
    rlx_ir::env::flag("RLX_METAL_NVFP4_MM_OFF")
}

/// `nvfp4_mm_f32_tm4` / `tm8`: `m` (2..=8) rows against one NVFP4 weight
/// matrix, the `_off` ABI (`0` arena, `1/2/3` x/w/dst byte offsets, `4/5/6`
/// m/k/n, `7` the weight buffer). Each row's dot is the plain GEMV's, so a row
/// is bit-identical to running it alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mm_f32_sm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    pipeline: &crate::mtl::ComputePipelineState,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(pipeline);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n_dim as u64).div_ceil(8),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
}

/// `nvfp4_mm_f32_sg`: the dense NVFP4 GEMM for `m > 8`, one 256-thread group
/// per 64×64 output tile, row tiles fastest. Same `_off` ABI as the small-M
/// pair. Must match `NVF_SG_T` in `dequant_gguf.msl`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_nvfp4_mm_f32_sg_wb(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    x: usize,
    w_q: usize,
    dst: usize,
    m_dim: usize,
    k_dim: usize,
    n_dim: usize,
) {
    enc.set_compute_pipeline_state(&k.nvfp4_mm_f32_sg);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(7, Some(w_buffer), 0);
    let x_u = x as u64;
    enc.set_bytes(1, 8, &x_u as *const u64 as *const _);
    let w_u = w_q as u64;
    enc.set_bytes(2, 8, &w_u as *const u64 as *const _);
    let d_u = dst as u64;
    enc.set_bytes(3, 8, &d_u as *const u64 as *const _);
    let m_u = m_dim as u32;
    enc.set_bytes(4, 4, &m_u as *const u32 as *const _);
    let k_u = k_dim as u32;
    enc.set_bytes(5, 4, &k_u as *const u32 as *const _);
    let n_u = n_dim as u32;
    enc.set_bytes(6, 4, &n_u as *const u32 as *const _);
    const T: u64 = 64;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m_dim as u64).div_ceil(T),
            height: (n_dim as u64).div_ceil(T),
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}

/// Rows the grouped-MoE route buffer sorts (`m = seq · topk` at prefill).
const MOE_ROUTE_ROWS_CAP: usize = 32768;
/// Experts the route buffer's counters cover.
const MOE_ROUTE_E_CAP: usize = 512;

/// Word offsets into the persistent route buffer, and its total length:
/// `counts[E+1] ‖ offsets[E+2] ‖ cursors[E+1] ‖ sorted_rows[ROWS]`.
///
/// The MSL kernels take these four as constants (`moe_route_count_u32` …
/// `*_mm_grouped_f32_sg`), so this is their single definition.
pub(crate) fn moe_route_layout() -> ([u32; 4], usize) {
    let counts_at = 0usize;
    let offsets_at = counts_at + MOE_ROUTE_E_CAP + 1;
    let cursors_at = offsets_at + MOE_ROUTE_E_CAP + 2;
    let sorted_at = cursors_at + MOE_ROUTE_E_CAP + 1;
    (
        [
            counts_at as u32,
            offsets_at as u32,
            cursors_at as u32,
            sorted_at as u32,
        ],
        sorted_at + MOE_ROUTE_ROWS_CAP,
    )
}

/// The one route buffer every grouped-GEMM dispatch shares. `StorageModePrivate`:
/// the host never reads it, and the three passes are ordered by encoder
/// barriers. Allocated once — a per-dispatch allocation would be a host call
/// inside the encode path.
pub(crate) fn moe_route_buffer() -> Result<&'static crate::mtl::Buffer, String> {
    static BUF: std::sync::LazyLock<Option<crate::mtl::Buffer>> = std::sync::LazyLock::new(|| {
        let dev = crate::device::metal_device()?;
        let (_, words) = moe_route_layout();
        Some(dev.device.new_buffer(
            (words * 4) as u64,
            crate::mtl::MTLResourceOptions::StorageModePrivate,
        ))
    });
    match &*BUF {
        Some(b) => Ok(b),
        None => Err("rlx-metal: grouped MoE GEMM has no metal device".to_string()),
    }
}

/// Whether the token-grouped MoE GEMM takes this shape
/// (`RLX_METAL_MOE_GEMM`, OFF by default: `=1` opts in).
///
/// It replaces the routed GEMV above 64 rows — where the GEMV re-reads every
/// expert's slab once per 8-row band — with three GPU passes over one route
/// buffer and no host read of the routing. Its k-dot association is 32-wide MMA
/// tiles rather than the GEMV's lane walk, so a token digest can move; the
/// exact-hash gates enable it only after a live confirmation.
pub fn moe_grouped_gemm_ok(
    scheme: rlx_ir::quant::QuantScheme,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
) -> bool {
    use rlx_ir::quant::QuantScheme as Q;
    if !rlx_ir::env::flag_or("RLX_METAL_MOE_GEMM", false)
        || rlx_ir::env::flag("RLX_METAL_GROUPED_GEMV_DISABLE")
        || crate::runtime_config().dequant_gpu_disable
    {
        return false;
    }
    if m <= 64
        || m > MOE_ROUTE_ROWS_CAP
        || n == 0
        || num_experts == 0
        || num_experts > MOE_ROUTE_E_CAP
    {
        return false;
    }
    match scheme {
        Q::GgufQ8_0 => k_dim.is_multiple_of(32),
        Q::GgufNVFP4 => k_dim.is_multiple_of(64),
        _ => false,
    }
}

/// The token-grouped MoE GEMM: route count → route scatter → one 64×64 tile per
/// (expert group, column band). Writes `dst` in original token order, so no
/// unpermute follows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_grouped_mm(
    enc: &crate::mtl::ComputeCommandEncoderRef,
    k: &crate::kernels::Kernels,
    buffer: &crate::mtl::Buffer,
    w_buffer: &crate::mtl::Buffer,
    input: usize,
    w_q: usize,
    expert_idx: usize,
    dst: usize,
    m: usize,
    k_dim: usize,
    n: usize,
    num_experts: usize,
    scheme: rlx_ir::quant::QuantScheme,
) {
    use rlx_ir::quant::QuantScheme as Q;
    let route = moe_route_buffer().expect("grouped MoE GEMM: route buffer");
    let ([counts_at, offsets_at, cursors_at, sorted_at], _) = moe_route_layout();
    let set32 = |i: u64, v: usize| {
        enc.set_bytes(i, 4, &(v as u32) as *const u32 as *const std::ffi::c_void)
    };
    let set64 = |i: u64, v: u64| enc.set_bytes(i, 8, &v as *const u64 as *const std::ffi::c_void);
    // 1. count + prefix sums (one threadgroup).
    enc.set_compute_pipeline_state(&k.moe_route_count_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, counts_at as usize);
    set32(6, offsets_at as usize);
    set32(7, cursors_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
    // 2. scatter each row's index into its expert's sorted band.
    enc.set_compute_pipeline_state(&k.moe_route_scatter_u32);
    enc.set_buffer(0, Some(buffer), 0);
    enc.set_buffer(1, Some(route), 0);
    set64(2, expert_idx as u64);
    set32(3, m);
    set32(4, num_experts);
    set32(5, offsets_at as usize);
    set32(6, cursors_at as usize);
    set32(7, sorted_at as usize);
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (m as u64).div_ceil(256),
            height: 1,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.memory_barrier_buffers();
    // 3. the GEMM itself.
    let block_elems = scheme.gguf_block_size() as usize;
    let block_bytes = scheme.gguf_block_bytes() as usize;
    let slab = ((k_dim * n) / block_elems * block_bytes) as u64;
    let pipe = match scheme {
        Q::GgufQ8_0 => &k.q8_0_mm_grouped_f32_sg,
        Q::GgufNVFP4 => &k.nvfp4_mm_grouped_f32_sg,
        _ => unreachable!("grouped MoE GEMM scheme guard"),
    };
    enc.set_compute_pipeline_state(pipe);
    enc.set_buffer(0, Some(buffer), 0);
    set64(1, input as u64);
    set64(2, w_q as u64);
    set64(3, dst as u64);
    set32(4, m);
    set32(5, k_dim);
    set32(6, n);
    set64(7, slab);
    set32(8, num_experts);
    enc.set_buffer(9, Some(w_buffer), 0);
    enc.set_buffer(10, Some(route), 0);
    set32(11, counts_at as usize);
    set32(12, offsets_at as usize);
    set32(13, cursors_at as usize);
    set32(14, sorted_at as usize);
    // Upper bound on tiles: each non-empty expert wastes at most one partial
    // 64-row tile, plus the junk bucket. The kernel returns when the walk runs
    // out, so the extra launches retire immediately.
    let max_tiles = (m as u64).div_ceil(64) + num_experts as u64 + 1;
    enc.dispatch_thread_groups(
        crate::mtl::MTLSize {
            width: (n as u64).div_ceil(64),
            height: max_tiles,
            depth: 1,
        },
        crate::mtl::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
}
