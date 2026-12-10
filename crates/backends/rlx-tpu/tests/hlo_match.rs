// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! HLO-byte structural matching tests.
//!
//! For each lowering family, we emit a small graph through
//! `lower::lower_graph` and grep the resulting `HloModuleProto` bytes
//! for the opcode strings we expect to see. HLO opcodes are encoded
//! as length-prefixed UTF-8 strings inside `HloInstructionProto`'s
//! field 2, so they appear verbatim in the wire-format bytes — a
//! plain `windows`-search is sufficient and doesn't pull in a
//! protobuf parser.
//!
//! These tests catch lowering regressions (e.g. silu losing its
//! `logistic` step, attention dropping the `iota` causal-mask
//! synthesis) without needing a live PJRT plugin. The Docker harness
//! goes further and round-trips the bytes through XLA's deserializer
//! for proto validity, but the pure-Rust path here runs on every
//! `cargo test -p rlx-tpu`.

use rlx_ir::op::{Activation, BinaryOp, CmpOp, MaskKind, ReduceOp};
use rlx_ir::{DType, Graph, Shape};

/// Returns true iff `needle` (an opcode string) appears as a
/// length-prefixed token inside `bytes`. Length prefix is varint —
/// a `(needle.len() as u8)` byte for short opcodes (which all of
/// ours are) — followed by the UTF-8 bytes themselves.
fn contains_opcode(bytes: &[u8], needle: &str) -> bool {
    let n = needle.len();
    assert!(n < 128, "opcode > 127 chars not supported by this scanner");
    // Look for the (varint-len, ascii) pair. To rule out coincidental
    // matches inside other strings (e.g. "add" inside "padded"), we
    // also confirm the byte BEFORE the needle is the wire tag for
    // string field 2 (`opcode`) on `HloInstructionProto`: tag = 0x12
    // (field 2, wire-type 2).
    //
    // Wire layout of an HloInstructionProto's `opcode` field:
    //     0x12  <varint length>  <utf8 bytes>
    // …but the surrounding HloInstructionProto is itself a length-
    // delimited field of a containing message, so we can't match the
    // outer 0x12. Match on the inner pattern: 0x12, varint(n), then
    // the bytes of the opcode.
    let needle_bytes = needle.as_bytes();
    let mut i = 0;
    while i + 2 + n <= bytes.len() {
        if bytes[i] == 0x12 && bytes[i + 1] == n as u8 && &bytes[i + 2..i + 2 + n] == needle_bytes {
            return true;
        }
        i += 1;
    }
    false
}

fn lower_to_bytes(g: &Graph) -> Vec<u8> {
    rlx_tpu::lower::lower_graph(g).bytes
}

#[test]
fn ew_add_emits_add_opcode() {
    let mut g = Graph::new("ew_add");
    let s = Shape::new(&[6], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.input("y", s.clone());
    let z = g.binary(BinaryOp::Add, x, y, s);
    g.set_outputs(vec![z]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "add"),
        "expected `add` opcode in element-wise add module"
    );
    assert!(
        contains_opcode(&b, "parameter"),
        "expected at least one `parameter` instruction"
    );
}

#[test]
fn matmul_emits_dot_opcode() {
    let mut g = Graph::new("mm");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[4, 3], f));
    let w = g.param("w", Shape::new(&[3, 5], f));
    let y = g.matmul(x, w, Shape::new(&[4, 5], f));
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "dot"),
        "matmul lowers to HLO `dot` with dot_dimension_numbers"
    );
}

#[test]
fn relu_emits_maximum_opcode() {
    // Relu(x) is decomposed as max(x, 0) in HLO — there's no relu
    // primitive opcode.
    let mut g = Graph::new("relu");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.activation(Activation::Relu, x, s);
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "maximum"),
        "Relu should lower to HLO `maximum`"
    );
    assert!(
        !contains_opcode(&b, "relu"),
        "should NOT contain a literal `relu` opcode (no such HLO)"
    );
}

#[test]
fn gelu_emits_erf_opcode() {
    // Exact GELU = 0.5 * x * (1 + erf(x / sqrt(2))).
    let mut g = Graph::new("gelu");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.activation(Activation::Gelu, x, s);
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "erf"),
        "exact-form GELU should emit HLO `erf`"
    );
}

#[test]
fn gelu_approx_emits_tanh_not_erf() {
    // tanh-form GELU: 0.5 * x * (1 + tanh(...)).
    let mut g = Graph::new("gelu_approx");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.activation(Activation::GeluApprox, x, s);
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "tanh"),
        "approx GELU should emit HLO `tanh` (not erf)"
    );
    assert!(
        !contains_opcode(&b, "erf"),
        "approx GELU must NOT emit erf — would defeat the approx form"
    );
}

#[test]
fn silu_emits_logistic_and_multiply() {
    // silu(x) = x * sigmoid(x); HLO sigmoid is `logistic`.
    let mut g = Graph::new("silu");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.activation(Activation::Silu, x, s);
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "logistic"),
        "silu uses HLO `logistic` for the sigmoid step"
    );
    assert!(
        contains_opcode(&b, "multiply"),
        "silu finishes with x * sigmoid(x)"
    );
}

#[test]
fn layernorm_decomposes_to_mean_var_rsqrt() {
    let mut g = Graph::new("ln");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 4], f));
    let gv = g.param("g", Shape::new(&[4], f));
    let bv = g.param("b", Shape::new(&[4], f));
    let y = g.layer_norm(x, gv, bv, -1, 1e-5, Shape::new(&[2, 4], f));
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    // mean → centered → variance → rsqrt → scale → bias.
    for op in ["reduce", "subtract", "multiply", "rsqrt", "add"] {
        assert!(
            contains_opcode(&b, op),
            "layernorm lowering missing `{op}` opcode"
        );
    }
}

#[test]
fn rmsnorm_uses_rsqrt_no_subtract() {
    // RMS norm: x / sqrt(mean(x^2) + eps) — no centering, so no
    // `subtract` should appear (vs LayerNorm which does center).
    let mut g = Graph::new("rms");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 4], f));
    let gv = g.param("g", Shape::new(&[4], f));
    let bv = g.param("b", Shape::new(&[4], f));
    let y = g.add_node(
        rlx_ir::Op::RmsNorm {
            axis: -1,
            eps: 1e-6,
        },
        vec![x, gv, bv],
        Shape::new(&[2, 4], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "rsqrt"));
    assert!(contains_opcode(&b, "reduce"));
    assert!(contains_opcode(&b, "multiply"));
    assert!(
        !contains_opcode(&b, "subtract"),
        "RMS norm doesn't center — no `subtract` should appear"
    );
}

#[test]
fn softmax_decomposes_to_max_sub_exp_sum_div() {
    let mut g = Graph::new("sm");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 5], f));
    let y = g.softmax(x, -1, Shape::new(&[2, 5], f));
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    for op in ["reduce", "subtract", "exponential", "divide"] {
        assert!(
            contains_opcode(&b, op),
            "softmax lowering missing `{op}` opcode"
        );
    }
}

#[test]
fn compare_lowers_to_compare_opcode() {
    let mut g = Graph::new("cmp");
    let f = DType::F32;
    let s = Shape::new(&[4], f);
    let a = g.input("a", s.clone());
    let bn = g.input("b", s.clone());
    let cond = g.add_node(
        rlx_ir::Op::Compare(CmpOp::Lt),
        vec![a, bn],
        Shape::new(&[4], DType::Bool),
    );
    g.set_outputs(vec![cond]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "compare"));
}

#[test]
fn where_lowers_to_select() {
    let mut g = Graph::new("wh");
    let f = DType::F32;
    let s = Shape::new(&[4], f);
    let a = g.input("a", s.clone());
    let bn = g.input("b", s.clone());
    let cond = g.add_node(
        rlx_ir::Op::Compare(CmpOp::Lt),
        vec![a, bn],
        Shape::new(&[4], DType::Bool),
    );
    let sel = g.add_node(rlx_ir::Op::Where, vec![cond, a, bn], s);
    g.set_outputs(vec![sel]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "select"),
        "Where should emit HLO `select`"
    );
}

#[test]
fn shape_ops_emit_reshape_transpose_slice() {
    let mut g = Graph::new("shape");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 6], f));
    let r = g.reshape(x, vec![2, 2, 3], Shape::new(&[2, 2, 3], f));
    let t = g.add_node(
        rlx_ir::Op::Transpose {
            perm: vec![0, 2, 1],
        },
        vec![r],
        Shape::new(&[2, 3, 2], f),
    );
    let n = g.add_node(
        rlx_ir::Op::Narrow {
            axis: 1,
            start: 0,
            len: 2,
        },
        vec![t],
        Shape::new(&[2, 2, 2], f),
    );
    g.set_outputs(vec![n]);
    let b = lower_to_bytes(&g);
    for op in ["reshape", "transpose", "slice"] {
        assert!(
            contains_opcode(&b, op),
            "shape lowering missing `{op}` opcode"
        );
    }
}

#[test]
fn gather_emits_gather_opcode() {
    let mut g = Graph::new("gather");
    let f = DType::F32;
    let table = g.param("table", Shape::new(&[16, 4], f));
    let idx = g.input("idx", Shape::new(&[3], DType::I32));
    let out = g.add_node(
        rlx_ir::Op::Gather { axis: 0 },
        vec![table, idx],
        Shape::new(&[3, 4], f),
    );
    g.set_outputs(vec![out]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "gather"));
}

#[test]
fn reduce_emits_reduce_opcode() {
    let mut g = Graph::new("red");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[3, 4], f));
    let y = g.add_node(
        rlx_ir::Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![1],
            keep_dim: false,
        },
        vec![x],
        Shape::new(&[3], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "reduce"),
        "Reduce should emit HLO `reduce`"
    );
}

#[test]
fn attention_causal_emits_iota_compare_select() {
    // Causal attention mask is synthesized via iota+compare+select
    // rather than materialized as a tensor on the host.
    let mut g = Graph::new("attn");
    let f = DType::F32;
    let q = g.input("q", Shape::new(&[1, 2, 4, 8], f));
    let k = g.input("k", Shape::new(&[1, 2, 4, 8], f));
    let v = g.input("v", Shape::new(&[1, 2, 4, 8], f));
    let out = g.attention_kind(
        q,
        k,
        v,
        2,
        8,
        MaskKind::Causal,
        Shape::new(&[1, 2, 4, 8], f),
    );
    g.set_outputs(vec![out]);
    let b = lower_to_bytes(&g);
    for op in ["dot", "iota", "compare", "select", "exponential"] {
        assert!(
            contains_opcode(&b, op),
            "causal attention lowering missing `{op}` opcode — \
                 mask synthesis broken?"
        );
    }
}

#[test]
fn attention_none_omits_iota_and_select() {
    // No mask kind: scaled QK^T → softmax → @V. No iota / compare /
    // select needed.
    let mut g = Graph::new("attn_none");
    let f = DType::F32;
    let q = g.input("q", Shape::new(&[1, 2, 4, 8], f));
    let k = g.input("k", Shape::new(&[1, 2, 4, 8], f));
    let v = g.input("v", Shape::new(&[1, 2, 4, 8], f));
    let out = g.attention_kind(q, k, v, 2, 8, MaskKind::None, Shape::new(&[1, 2, 4, 8], f));
    g.set_outputs(vec![out]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "dot"),
        "MaskKind::None still emits Q·K^T and probs·V via `dot`"
    );
    assert!(
        !contains_opcode(&b, "iota"),
        "MaskKind::None must NOT synthesize a mask (no iota)"
    );
    assert!(
        !contains_opcode(&b, "select"),
        "MaskKind::None has no mask to apply (no select)"
    );
}

#[test]
fn rope_emits_slice_concat_pair() {
    let mut g = Graph::new("rope");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 2, 4, 8], f));
    let cos = g.input("cos", Shape::new(&[4, 4], f));
    let sin = g.input("sin", Shape::new(&[4, 4], f));
    let out = g.add_node(
        rlx_ir::Op::Rope {
            head_dim: 8,
            n_rot: 8,
            style: rlx_ir::RopeStyle::NeoX,
        },
        vec![x, cos, sin],
        Shape::new(&[1, 2, 4, 8], f),
    );
    g.set_outputs(vec![out]);
    let b = lower_to_bytes(&g);
    for op in ["slice", "multiply", "concatenate"] {
        assert!(
            contains_opcode(&b, op),
            "rope lowering missing `{op}` opcode"
        );
    }
}

#[test]
fn cumsum_emits_reduce_window() {
    let mut g = Graph::new("csum");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[8], f));
    let y = g.add_node(
        rlx_ir::Op::Cumsum {
            axis: 0,
            exclusive: false,
        },
        vec![x],
        Shape::new(&[8], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "reduce-window"),
        "Cumsum should emit HLO `reduce-window`"
    );
}

#[test]
fn pool_emits_reduce_window() {
    // 2-D max pool.
    let mut g = Graph::new("pool");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 1, 4, 4], f));
    let y = g.add_node(
        rlx_ir::Op::Pool {
            kind: ReduceOp::Max,
            kernel_size: vec![2, 2],
            stride: vec![2, 2],
            padding: vec![0, 0],
        },
        vec![x],
        Shape::new(&[1, 1, 2, 2], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "reduce-window"));
}

#[test]
fn max_pool2d_backward_emits_select_and_scatter() {
    let mut g = Graph::new("maxpool_bwd");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 1, 4, 4], f));
    let dy = g.input("dy", Shape::new(&[1, 1, 2, 2], f));
    let dx = g.maxpool2d_backward(x, dy, vec![2, 2], vec![2, 2], vec![0, 0]);
    g.set_outputs(vec![dx]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "select-and-scatter"),
        "MaxPool2dBackward should emit HLO select-and-scatter"
    );
}

#[test]
fn attention_backward_expands_before_hlo() {
    use rlx_ir::op::AttentionBwdWrt;
    let mut g = Graph::new("attn_bwd");
    let f = DType::F32;
    let shape = Shape::new(&[1, 2, 4, 8], f);
    let q = g.input("q", shape.clone());
    let k = g.input("k", shape.clone());
    let v = g.input("v", shape.clone());
    let dy = g.input("dy", shape.clone());
    let dq = g.attention_backward(
        AttentionBwdWrt::Query,
        q,
        k,
        v,
        dy,
        2,
        8,
        MaskKind::None,
        None,
    );
    g.set_outputs(vec![dq]);
    let prepared = rlx_tpu::ir_passes::prepare_graph_for_hlo(g);
    assert!(
        !prepared
            .nodes()
            .iter()
            .any(|n| matches!(n.op, rlx_ir::Op::AttentionBackward { .. })),
        "AttentionBackward must expand before HLO"
    );
    let b = lower_to_bytes(&prepared);
    assert!(
        contains_opcode(&b, "dot") || contains_opcode(&b, "dot-general"),
        "expanded AttentionBackward should emit matmul/dot HLO"
    );
}

#[test]
fn conv_emits_convolution_opcode() {
    let mut g = Graph::new("conv");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 3, 8, 8], f));
    let w = g.param("w", Shape::new(&[6, 3, 3, 3], f));
    let y = g.add_node(
        rlx_ir::Op::Conv {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![x, w],
        Shape::new(&[1, 6, 8, 8], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "convolution"));
}

#[test]
fn conv2d_backward_input_emits_convolution() {
    let mut g = Graph::new("conv_bwd_in");
    let f = DType::F32;
    let dy = g.input("dy", Shape::new(&[1, 6, 8, 8], f));
    let w = g.param("w", Shape::new(&[6, 3, 3, 3], f));
    let dx = g.add_node(
        rlx_ir::Op::Conv2dBackwardInput {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![dy, w],
        Shape::new(&[1, 3, 8, 8], f),
    );
    g.set_outputs(vec![dx]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "convolution"),
        "Conv2dBackwardInput should emit HLO convolution"
    );
    assert!(
        contains_opcode(&b, "transpose"),
        "Conv2dBackwardInput flips feature dims via transpose"
    );
}

#[test]
fn conv2d_backward_weight_emits_convolution() {
    let mut g = Graph::new("conv_bwd_w");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 3, 8, 8], f));
    let dy = g.input("dy", Shape::new(&[1, 6, 8, 8], f));
    let dw = g.add_node(
        rlx_ir::Op::Conv2dBackwardWeight {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
        },
        vec![x, dy],
        Shape::new(&[6, 3, 3, 3], f),
    );
    g.set_outputs(vec![dw]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "convolution"),
        "Conv2dBackwardWeight should emit HLO convolution"
    );
}

#[test]
fn fused_conv_bias_act_unfuses_to_convolution() {
    use rlx_ir::op::Activation;
    let mut g = Graph::new("fcba");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[1, 1, 4, 4], f));
    let w = g.param("w", Shape::new(&[1, 1, 1, 1], f));
    let b = g.param("bias", Shape::new(&[1], f));
    let y = g.add_node(
        rlx_ir::Op::FusedConvBiasAct {
            kernel_size: vec![1, 1],
            stride: vec![1, 1],
            padding: vec![0, 0],
            dilation: vec![1, 1],
            groups: 1,
            activation: Some(Activation::Relu),
            has_residual: false,
        },
        vec![x, w, b],
        Shape::new(&[1, 1, 4, 4], f),
    );
    g.set_outputs(vec![y]);
    let prepared = rlx_tpu::ir_passes::prepare_graph_for_hlo(g);
    assert!(
        !prepared
            .nodes()
            .iter()
            .any(|n| matches!(n.op, rlx_ir::Op::FusedConvBiasAct { .. })),
        "FusedConvBiasAct must expand before HLO"
    );
    let b = lower_to_bytes(&prepared);
    assert!(contains_opcode(&b, "convolution"));
    assert!(contains_opcode(&b, "maximum"), "ReLU → maximum");
}

#[test]
fn cast_emits_convert_opcode() {
    let mut g = Graph::new("cast");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.add_node(
        rlx_ir::Op::Cast { to: DType::F16 },
        vec![x],
        Shape::new(&[4], DType::F16),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "convert"),
        "Cast should emit HLO `convert`"
    );
}

#[test]
fn cast_real_to_c64_emits_complex_opcode() {
    // real → C64 lowers to XLA `complex(real, imag=0)`, not `convert`
    // (XLA disallows real→complex via `convert`).
    let mut g = Graph::new("cast_c64");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.add_node(
        rlx_ir::Op::Cast { to: DType::C64 },
        vec![x],
        Shape::new(&[4], DType::C64),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "complex"),
        "real→C64 Cast should emit HLO `complex`"
    );
}

#[test]
fn cast_c64_to_real_emits_real_opcode() {
    // C64 → real takes the real part via XLA `real`.
    let mut g = Graph::new("cast_from_c64");
    let x = g.input("x", Shape::new(&[4], DType::C64));
    let y = g.add_node(
        rlx_ir::Op::Cast { to: DType::F32 },
        vec![x],
        Shape::new(&[4], DType::F32),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "real"),
        "C64→real Cast should emit HLO `real`"
    );
}

#[test]
fn cast_real_to_c128_emits_complex_opcode() {
    // real → C128 lowers to XLA `complex(real_f64, imag=0)` (native
    // complex128), not `convert`.
    let mut g = Graph::new("cast_c128");
    let x = g.input("x", Shape::new(&[4], DType::F32));
    let y = g.add_node(
        rlx_ir::Op::Cast { to: DType::C128 },
        vec![x],
        Shape::new(&[4], DType::C128),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "complex"),
        "real→C128 Cast should emit HLO `complex`"
    );
}

#[test]
fn cast_c128_to_real_emits_real_opcode() {
    // C128 → real takes the real part via XLA `real`.
    let mut g = Graph::new("cast_from_c128");
    let x = g.input("x", Shape::new(&[4], DType::C128));
    let y = g.add_node(
        rlx_ir::Op::Cast { to: DType::F64 },
        vec![x],
        Shape::new(&[4], DType::F64),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "real"),
        "C128→real Cast should emit HLO `real`"
    );
}

#[test]
fn constant_emits_constant_opcode() {
    let mut g = Graph::new("k");
    let bytes = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let c = g.add_node(
        rlx_ir::Op::Constant { data: bytes },
        vec![],
        Shape::new(&[4], DType::F32),
    );
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let z = g.binary(BinaryOp::Add, x, c, s);
    g.set_outputs(vec![z]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "constant"));
    assert!(contains_opcode(&b, "add"));
}

#[test]
fn output_tuple_emits_tuple_opcode() {
    // Multi-output entry computations wrap the outputs in a `tuple`.
    let mut g = Graph::new("two_outs");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.input("y", s.clone());
    let a = g.binary(BinaryOp::Add, x, y, s.clone());
    let m = g.binary(BinaryOp::Mul, x, y, s);
    g.set_outputs(vec![a, m]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "tuple"),
        "multiple outputs should be wrapped in HLO `tuple`"
    );
}

// ── Tier-3 op lowerings (parity with rlx-cuda / rlx-rocm) ──────────

#[test]
fn topk_emits_sort_and_slice() {
    let mut g = Graph::new("topk");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[2, 16], f));
    let y = g.add_node(rlx_ir::Op::TopK { k: 3 }, vec![x], Shape::new(&[2, 3], f));
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "sort"),
        "TopK should sort the last axis"
    );
    assert!(
        contains_opcode(&b, "slice"),
        "TopK should slice the leading k"
    );
    assert!(
        contains_opcode(&b, "iota"),
        "TopK should emit iota for the index column"
    );
    assert!(
        contains_opcode(&b, "get-tuple-element"),
        "TopK should project the indices out of sort's tuple"
    );
}

#[test]
fn grouped_matmul_emits_gather_and_dot() {
    let mut g = Graph::new("gemm");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[4, 8], f));
    let w = g.param("w", Shape::new(&[3, 8, 6], f));
    let e = g.input("e", Shape::new(&[4], f));
    let y = g.add_node(
        rlx_ir::Op::GroupedMatMul,
        vec![x, w, e],
        Shape::new(&[4, 6], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "gather"),
        "GroupedMatMul should gather per-token weights"
    );
    assert!(
        contains_opcode(&b, "dot"),
        "GroupedMatMul should dot the gathered weights"
    );
}

#[test]
fn dequant_matmul_emits_convert_and_dot() {
    let mut g = Graph::new("dq");
    let f = DType::F32;
    let i8t = DType::I8;
    let x = g.input("x", Shape::new(&[2, 8], f));
    let wq = g.param("wq", Shape::new(&[8, 4], i8t));
    let scale = g.param("scale", Shape::new(&[2, 4], f));
    let zp = g.param("zp", Shape::new(&[2, 4], f));
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: rlx_ir::quant::QuantScheme::Int8BlockAsym { block_size: 4 },
        },
        vec![x, wq, scale, zp],
        Shape::new(&[2, 4], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "convert"),
        "DequantMatMul should promote w_q to f32 via convert"
    );
    assert!(
        contains_opcode(&b, "subtract"),
        "DequantMatMul should subtract zero point"
    );
    assert!(
        contains_opcode(&b, "multiply"),
        "DequantMatMul should multiply by scale"
    );
    assert!(
        contains_opcode(&b, "dot"),
        "DequantMatMul should still emit a dot"
    );
}

/// `Int4Block` weights are a flat packed byte stream: the lowering unpacks
/// both nibbles (`and` / `shift-right-logical`), interleaves them
/// (`concatenate`), sign-extends (`xor`), and drops the odd trailing nibble
/// and the partial last scale block (`slice`). k = 33, n = 5 hits both.
#[test]
fn int4_block_dequant_matmul_unpacks_signed_nibbles() {
    let (m, k, n, block) = (2, 33, 5, 32);
    let mut g = Graph::new("dq_int4");
    let f = DType::F32;
    let x = g.input("x", Shape::new(&[m, k], f));
    let wq = g.param("wq", Shape::new(&[(k * n).div_ceil(2)], DType::U8));
    let scale = g.param("scale", Shape::new(&[k.div_ceil(block), n], f));
    let zp = g.param("zp", Shape::new(&[k.div_ceil(block), n], f));
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: rlx_ir::quant::QuantScheme::Int4Block {
                block_size: block as u32,
            },
        },
        vec![x, wq, scale, zp],
        Shape::new(&[m, n], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    for op in [
        "and",
        "shift-right-logical",
        "concatenate",
        "xor",
        "slice",
        "convert",
        "multiply",
        "dot",
    ] {
        assert!(
            contains_opcode(&b, op),
            "Int4Block lowering should emit `{op}`"
        );
    }
}

#[test]
fn gguf_dequant_matmul_constant_emits_baked_dot() {
    use rlx_ir::quant::QuantScheme;
    let k = 32usize;
    let n = 2usize;
    let w_f32: Vec<f32> = (0..k * n).map(|i| 0.03 * (i as f32).sin()).collect();
    let packed = rlx_gguf::quantize::quantize_q4_0(&w_f32).unwrap();
    let mut g = Graph::new("gguf_dq");
    let x = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.add_node(
        rlx_ir::Op::Constant { data: packed },
        vec![],
        Shape::new(&[n, k], DType::U8),
    );
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4_0,
        },
        vec![x, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "dot"),
        "GGUF Constant bake should emit dot_general"
    );
    assert!(
        contains_opcode(&b, "constant"),
        "GGUF Constant bake should embed f32 weights as constant"
    );
    assert!(
        !contains_opcode(&b, "convert"),
        "GGUF bake path should not emit per-op convert on packed weights"
    );
}

#[test]
fn gguf_dequant_matmul_param_with_compile_bytes_emits_baked_dot() {
    use rlx_ir::quant::QuantScheme;
    use rlx_tpu::lower::{LowerParamBytes, lower_graph_with_rng_and_params};
    let k = 32usize;
    let n = 2usize;
    let w_f32: Vec<f32> = (0..k * n).map(|i| 0.03 * (i as f32).sin()).collect();
    let packed = rlx_gguf::quantize::quantize_q4_0(&w_f32).unwrap();
    let mut g = Graph::new("gguf_dq_param");
    let x = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[n, k], DType::U8));
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4_0,
        },
        vec![x, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let mut param_bytes: LowerParamBytes = LowerParamBytes::new();
    param_bytes.insert("w".to_string(), packed);
    let b =
        lower_graph_with_rng_and_params(&g, rlx_ir::RngOptions::zero(), Some(&param_bytes)).bytes;
    assert!(
        contains_opcode(&b, "dot"),
        "GGUF Param bake should emit dot_general"
    );
    assert!(
        contains_opcode(&b, "constant"),
        "GGUF Param bake should embed f32 weights as constant"
    );
    assert!(
        !contains_opcode(&b, "convert"),
        "GGUF bake path should not emit per-op convert on packed weights"
    );
}

#[test]
fn gguf_dequant_matmul_deferred_param_emits_param_dot() {
    use rlx_ir::quant::QuantScheme;
    let k = 32usize;
    let n = 2usize;
    let mut g = Graph::new("gguf_dq_deferred");
    let x = g.input("x", Shape::new(&[1, k], DType::F32));
    let w = g.param("w", Shape::new(&[72], DType::U8));
    let y = g.add_node(
        rlx_ir::Op::DequantMatMul {
            scheme: QuantScheme::GgufQ4_0,
        },
        vec![x, w],
        Shape::new(&[1, n], DType::F32),
    );
    g.set_outputs(vec![y]);
    let module =
        rlx_tpu::lower::lower_graph_with_rng_and_params(&g, rlx_ir::RngOptions::zero(), None);
    assert!(
        module.gguf_deferred.contains_key("w"),
        "deferred GGUF param metadata"
    );
    let b = module.bytes;
    assert!(contains_opcode(&b, "dot"), "deferred GGUF should emit dot");
    assert!(
        contains_opcode(&b, "parameter"),
        "deferred GGUF should keep weight as HLO parameter"
    );
    assert!(
        !contains_opcode(&b, "constant"),
        "deferred GGUF should not bake weight constant at compile time"
    );
}

#[test]
fn qmatmul_emits_dot_and_clamp() {
    let mut g = Graph::new("qmm");
    let i8t = DType::I8;
    let i32t = DType::I32;
    let x = g.input("x", Shape::new(&[2, 8], i8t));
    let w = g.param("w", Shape::new(&[8, 4], i8t));
    let bias = g.param("bias", Shape::new(&[4], i32t));
    let y = g.add_node(
        rlx_ir::Op::QMatMul {
            x_zp: 0,
            w_zp: 0,
            out_zp: 0,
            mult: 0.5,
        },
        vec![x, w, bias],
        Shape::new(&[2, 4], i8t),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "dot"));
    assert!(contains_opcode(&b, "convert"));
    assert!(
        contains_opcode(&b, "round-nearest-even"),
        "QMatMul should round before requantizing"
    );
    assert!(contains_opcode(&b, "maximum"));
    assert!(contains_opcode(&b, "minimum"));
}

#[test]
fn qconv2d_emits_convolution_and_clamp() {
    let mut g = Graph::new("qcv");
    let i8t = DType::I8;
    let i32t = DType::I32;
    let x = g.input("x", Shape::new(&[1, 3, 8, 8], i8t));
    let w = g.param("w", Shape::new(&[6, 3, 3, 3], i8t));
    let bias = g.param("bias", Shape::new(&[6], i32t));
    let y = g.add_node(
        rlx_ir::Op::QConv2d {
            kernel_size: vec![3, 3],
            stride: vec![1, 1],
            padding: vec![1, 1],
            dilation: vec![1, 1],
            groups: 1,
            x_zp: 0,
            w_zp: 0,
            out_zp: 0,
            mult: 0.25,
        },
        vec![x, w, bias],
        Shape::new(&[1, 6, 8, 8], i8t),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(contains_opcode(&b, "convolution"));
    assert!(contains_opcode(&b, "round-nearest-even"));
    assert!(contains_opcode(&b, "maximum"));
    assert!(contains_opcode(&b, "minimum"));
}

#[test]
fn sample_greedy_emits_sort_no_rng() {
    let mut g = Graph::new("sample_greedy");
    let f = DType::F32;
    let logits = g.input("logits", Shape::new(&[2, 16], f));
    let y = g.add_node(
        rlx_ir::Op::Sample {
            top_k: 0,
            top_p: 1.0,
            temperature: 0.0,
            seed: 0,
        },
        vec![logits],
        Shape::new(&[2], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "sort"),
        "Greedy sample should argmax via sort"
    );
    assert!(
        !contains_opcode(&b, "rng"),
        "Greedy sample shouldn't draw random numbers"
    );
}

#[test]
fn sample_temperature_emits_rng_and_softmax() {
    let mut g = Graph::new("sample_t");
    let f = DType::F32;
    let logits = g.input("logits", Shape::new(&[2, 16], f));
    let y = g.add_node(
        rlx_ir::Op::Sample {
            top_k: 0,
            top_p: 1.0,
            temperature: 0.7,
            seed: 0,
        },
        vec![logits],
        Shape::new(&[2], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "rng"),
        "Temperature sampling should use HLO rng"
    );
    assert!(contains_opcode(&b, "exponential"));
    assert!(contains_opcode(&b, "divide"));
    assert!(
        contains_opcode(&b, "reduce-window"),
        "Multinomial uses cumsum (reduce-window)"
    );
}

#[test]
fn selective_scan_emits_while_and_dynamic_slice() {
    let mut g = Graph::new("ssm");
    let f = DType::F32;
    let bsz = 1;
    let l = 4;
    let d = 8;
    let n = 16;
    let x = g.input("x", Shape::new(&[bsz, l, d], f));
    let delta = g.input("delta", Shape::new(&[bsz, l, d], f));
    let a = g.param("a", Shape::new(&[d, n], f));
    let bb = g.input("b", Shape::new(&[bsz, l, n], f));
    let cc = g.input("c", Shape::new(&[bsz, l, n], f));
    let y = g.add_node(
        rlx_ir::Op::SelectiveScan { state_size: n },
        vec![x, delta, a, bb, cc],
        Shape::new(&[bsz, l, d], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "while"),
        "SelectiveScan should compile to an HLO while loop"
    );
    assert!(contains_opcode(&b, "dynamic-slice"));
    assert!(contains_opcode(&b, "dynamic-update-slice"));
    assert!(
        contains_opcode(&b, "exponential"),
        "Mamba decay = exp(delta * a)"
    );
}

#[test]
fn rng_normal_emits_hlo_rng() {
    let mut g = Graph::new("rng_normal");
    let f = DType::F32;
    let template = g.input("template", Shape::new(&[2, 3], f));
    let y = g.add_node(
        rlx_ir::Op::RngNormal {
            mean: 0.1,
            scale: 2.0,
            key: 1,
            op_seed: Some(7.0),
        },
        vec![template],
        Shape::new(&[2, 3], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "rng"),
        "RngNormal should lower to HLO rng"
    );
}

#[test]
fn rng_uniform_emits_hlo_rng() {
    let mut g = Graph::new("rng_uniform");
    let f = DType::F32;
    let y = g.add_node(
        rlx_ir::Op::RngUniform {
            low: 0.0,
            high: 1.0,
            key: 2,
            op_seed: None,
        },
        vec![],
        Shape::new(&[4], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "rng"),
        "RngUniform should lower to HLO rng"
    );
}

#[test]
fn rng_zero_backend_skips_hlo_rng() {
    use rlx_tpu::lower::lower_graph_with_rng;
    let mut g = Graph::new("rng_zero");
    let f = DType::F32;
    let y = g.add_node(
        rlx_ir::Op::RngNormal {
            mean: 0.1,
            scale: 2.0,
            key: 3,
            op_seed: None,
        },
        vec![],
        Shape::new(&[4], f),
    );
    g.set_outputs(vec![y]);
    let b = lower_graph_with_rng(&g, rlx_ir::RngOptions::zero()).bytes;
    assert!(
        !contains_opcode(&b, "rng"),
        "Zero backend should broadcast constants, not call rng"
    );
    assert!(contains_opcode(&b, "broadcast"));
}

#[test]
fn elementwise_region_decomposes_into_chain() {
    // ElementwiseRegion lowers by walking the chain inline, so the
    // emitted HLO has all the individual primitives — `add`, `multiply`,
    // `maximum` (relu) — but no `region` opcode (HLO has no such thing
    // anyway; this is a rlx-only IR concept).
    use rlx_ir::op::{ChainOperand, ChainStep};
    let mut g = Graph::new("ew_region");
    let s = Shape::new(&[4], DType::F32);
    let x = g.input("x", s.clone());
    let y = g.input("y", s.clone());
    let z = g.input("z", s.clone());

    let chain = vec![
        ChainStep::Binary(
            BinaryOp::Add,
            ChainOperand::Input(0),
            ChainOperand::Input(1),
        ),
        ChainStep::Binary(BinaryOp::Mul, ChainOperand::Step(0), ChainOperand::Input(2)),
        ChainStep::Activation(Activation::Relu, ChainOperand::Step(1)),
    ];
    let out = g.add_node(
        rlx_ir::Op::ElementwiseRegion {
            chain,
            num_inputs: 3,
            scalar_input_mask: 0,
            input_modulus: [0; 16],
            prologue: rlx_ir::RegionPrologue::None,
            prologue_input: 0,
        },
        vec![x, y, z],
        s,
    );
    g.set_outputs(vec![out]);
    let b = lower_to_bytes(&g);
    for op in ["add", "multiply", "maximum"] {
        assert!(
            contains_opcode(&b, op),
            "ElementwiseRegion lowering missing `{op}` opcode"
        );
    }
}

#[test]
fn batch_elementwise_region_lowers_to_concat_and_relu() {
    use rlx_ir::op::{ChainOperand, ChainStep, RegionPrologue};
    let mut g = Graph::new("batch_region");
    let batch_shape = Shape::new(&[2, 3, 4, 4], DType::F32);
    let slice_shape = Shape::new(&[1, 3, 4, 4], DType::F32);
    let s0 = g.input("s0", slice_shape.clone());
    let s1 = g.input("s1", slice_shape);
    let chain = vec![ChainStep::Activation(
        Activation::Relu,
        ChainOperand::Input(0),
    )];
    let out = g.add_node(
        rlx_ir::Op::BatchElementwiseRegion {
            chain,
            num_batch_inputs: 2,
            scalar_input_mask: 0,
            input_modulus: [0; 16],
            prologue: RegionPrologue::None,
            prologue_input: 0,
        },
        vec![s0, s1],
        batch_shape,
    );
    g.set_outputs(vec![out]);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "concatenate"),
        "BatchElementwiseRegion should emit concatenate"
    );
    assert!(
        contains_opcode(&b, "maximum"),
        "batch relu chain should emit maximum (relu)"
    );
}

#[test]
fn elementwise_region_resize_prologue_lowers_via_broadcast() {
    let g = rlx_fusion::fk_graphs::resize_relu_region_graph("resize_prologue", 1, 3, 4, 4);
    let b = lower_to_bytes(&g);
    assert!(
        contains_opcode(&b, "broadcast"),
        "resize prologue should use broadcast_in_dim"
    );
    assert!(
        contains_opcode(&b, "reshape"),
        "resize prologue should reshape before/after broadcast"
    );
    assert!(
        contains_opcode(&b, "maximum"),
        "relu chain should lower to maximum"
    );
}
