// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

use anyhow::Result;
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirMut;
use rlx_ir::op::MaskKind;
use rlx_ir::shape;

use std::sync::{Arc, Mutex};

use super::BlockStage;
use super::self_attn::repeat_kv;
use crate::context::FlowCtx;
use crate::value::FlowValue;

#[derive(Debug, Clone)]
pub struct Qwen3DecoderSpec {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub hidden_shape: rlx_ir::Shape,
    pub batch: usize,
    pub seq: usize,
    /// Per-head Q/K RMSNorm before RoPE (Qwen3); Qwen2 skips.
    pub qk_norm: bool,
    /// Explicit Q/K/V bias vectors (Qwen2); Qwen3 typically false.
    pub attention_bias: bool,
    /// Attention mask — `Causal` for standard Qwen3, `SlidingWindow(w)` for
    /// sliding-window models (Mistral / Gemma-style).
    pub mask: MaskKind,
    /// A sparse MoE MLP in place of the dense one (this layer's experts).
    pub moe: Option<super::moe::Qwen3Moe>,
}

#[derive(Debug, Clone)]
pub struct Qwen3DecoderStage {
    pub layer_prefix: String,
    pub spec: Qwen3DecoderSpec,
    pub kv_sink: Option<Arc<Mutex<Vec<rlx_ir::HirNodeId>>>>,
    /// Optional side tap: post-RoPE Q and GQA-expanded K per layer (AIF probe).
    pub qk_sink: Option<Arc<Mutex<Vec<rlx_ir::HirNodeId>>>>,
}

impl Qwen3DecoderStage {
    pub fn layer(layer_idx: usize, spec: Qwen3DecoderSpec) -> Self {
        Self {
            layer_prefix: format!("model.layers.{layer_idx}"),
            spec,
            kv_sink: None,
            qk_sink: None,
        }
    }

    pub fn layer_with_kv(
        layer_idx: usize,
        spec: Qwen3DecoderSpec,
        kv_sink: Arc<Mutex<Vec<rlx_ir::HirNodeId>>>,
    ) -> Self {
        Self {
            layer_prefix: format!("model.layers.{layer_idx}"),
            spec,
            kv_sink: Some(kv_sink),
            qk_sink: None,
        }
    }

    pub fn layer_with_kv_qk(
        layer_idx: usize,
        spec: Qwen3DecoderSpec,
        kv_sink: Arc<Mutex<Vec<rlx_ir::HirNodeId>>>,
        qk_sink: Arc<Mutex<Vec<rlx_ir::HirNodeId>>>,
    ) -> Self {
        Self {
            layer_prefix: format!("model.layers.{layer_idx}"),
            spec,
            kv_sink: Some(kv_sink),
            qk_sink: Some(qk_sink),
        }
    }
}

impl BlockStage for Qwen3DecoderStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>> {
        let lp = &self.layer_prefix;
        let spec = &self.spec;
        let nh = spec.num_heads;
        let nkv = spec.num_kv_heads;
        let dh = spec.head_dim;
        let group = nh / nkv;

        let zero_beta_h = ctx
            .state
            .zero_beta
            .ok_or_else(|| anyhow::anyhow!("Qwen3Decoder requires ZeroBeta"))?;
        let zero_beta_dh = ctx
            .state
            .named
            .get("zero_beta.head")
            .copied()
            .ok_or_else(|| anyhow::anyhow!("Qwen3Decoder requires zero_beta.head"))?;
        let cos = ctx
            .state
            .rope_cos
            .ok_or_else(|| anyhow::anyhow!("Qwen3Decoder requires RopeTables"))?;
        let sin = ctx
            .state
            .rope_sin
            .ok_or_else(|| anyhow::anyhow!("Qwen3Decoder requires RopeTables"))?;

        // Same opt-in `RLX_QWEN3_F16_WEIGHTS` as the decode block: F16-resident
        // projection weights halve the prefill weight-read bytes (M>1 routes to
        // Metal's `sgemm_simd_padded_f16w`). Matmuls still accumulate in f32, so
        // KV/hidden outputs stay f32 — token-identical to bf16. Norms/biases F32.
        let w_dt = if rlx_ir::env::flag("RLX_QWEN3_F16_WEIGHTS") {
            rlx_ir::DType::F16
        } else {
            rlx_ir::DType::F32
        };
        let in_ln_g = ctx.load_param(&format!("{lp}.input_layernorm.weight"), false)?;
        // Packed-aware projections (see the decode block): a K-quant GGUF source
        // emits a fused `DequantMatMul` over the U8 blob (packed prefill, no F32
        // residency); an F32 source falls back to a dense `mm` unchanged.
        let q_w = ctx.resolve_linear(&format!("{lp}.self_attn.q_proj.weight"), true, w_dt)?;
        let k_w = ctx.resolve_linear(&format!("{lp}.self_attn.k_proj.weight"), true, w_dt)?;
        let v_w = ctx.resolve_linear(&format!("{lp}.self_attn.v_proj.weight"), true, w_dt)?;
        let o_w = ctx.resolve_linear(&format!("{lp}.self_attn.o_proj.weight"), true, w_dt)?;
        let post_ln_g = ctx.load_param(&format!("{lp}.post_attention_layernorm.weight"), false)?;
        // The dense SwiGLU, or this layer's experts.
        let ffn = match &spec.moe {
            Some(moe) => {
                let hidden = spec
                    .hidden_shape
                    .dims()
                    .last()
                    .expect("a hidden dim")
                    .unwrap_static();
                super::moe::Mlp::Experts(super::moe::load_moe(ctx, lp.as_str(), moe, hidden)?)
            }
            None => super::moe::Mlp::Dense(
                ctx.resolve_linear(&format!("{lp}.mlp.gate_proj.weight"), true, w_dt)?,
                ctx.resolve_linear(&format!("{lp}.mlp.up_proj.weight"), true, w_dt)?,
                ctx.resolve_linear(&format!("{lp}.mlp.down_proj.weight"), true, w_dt)?,
            ),
        };
        let (q_bias, k_bias, v_bias) = if spec.attention_bias {
            (
                Some(ctx.load_param(&format!("{lp}.self_attn.q_proj.bias"), false)?),
                Some(ctx.load_param(&format!("{lp}.self_attn.k_proj.bias"), false)?),
                Some(ctx.load_param(&format!("{lp}.self_attn.v_proj.bias"), false)?),
            )
        } else {
            (None, None, None)
        };
        let (q_norm_g, k_norm_g) = if spec.qk_norm {
            (
                Some(ctx.load_param(&format!("{lp}.self_attn.q_norm.weight"), false)?),
                Some(ctx.load_param(&format!("{lp}.self_attn.k_norm.weight"), false)?),
            )
        } else {
            (None, None)
        };

        let mut gb = HirMut::new(ctx.hir());
        let skip = input.id;

        let normed_in = gb.rms_norm(skip, in_ln_g, zero_beta_h, spec.eps);
        let mut q = q_w.emit(&mut gb, normed_in);
        let mut k = k_w.emit(&mut gb, normed_in);
        let mut v = v_w.emit(&mut gb, normed_in);

        if let (Some(qb), Some(kb), Some(vb)) = (q_bias, k_bias, v_bias) {
            q = gb.add(q, qb);
            k = gb.add(k, kb);
            v = gb.add(v, vb);
        }

        let (q_rope_in, k_rope_in) = if let (Some(qng), Some(kng)) = (q_norm_g, k_norm_g) {
            let q_normed = per_head_rms(
                &mut gb,
                q,
                qng,
                zero_beta_dh,
                spec.batch,
                spec.seq,
                nh,
                dh,
                spec.eps,
            );
            let k_normed = per_head_rms(
                &mut gb,
                k,
                kng,
                zero_beta_dh,
                spec.batch,
                spec.seq,
                nkv,
                dh,
                spec.eps,
            );
            (q_normed, k_normed)
        } else {
            (q, k)
        };

        let q_rope = gb.rope(q_rope_in, cos, sin, dh);
        let k_rope = gb.rope(k_rope_in, cos, sin, dh);
        if let Some(ref sink) = self.kv_sink {
            sink.lock().expect("qwen3 kv sink").push(k_rope);
            sink.lock().expect("qwen3 kv sink").push(v);
        }
        // Attention that finds a query head's shared K/V head by itself needs no
        // repeated copy (see `Qwen3DecodeLayerStage`).
        let (k_attn, v_attn) = if rlx_ir::env::flag("RLX_QWEN3_GQA_NATIVE_PREFILL") {
            (k_rope, v)
        } else {
            (
                repeat_kv(&mut gb, k_rope, nkv, dh, group),
                repeat_kv(&mut gb, v, nkv, dh, group),
            )
        };
        if let Some(ref sink) = self.qk_sink {
            // One K row per query head, however attention reads them.
            let k_probe = if k_attn == k_rope {
                repeat_kv(&mut gb, k_rope, nkv, dh, group)
            } else {
                k_attn
            };
            sink.lock().expect("qwen3 qk sink").push(q_rope);
            sink.lock().expect("qwen3 qk sink").push(k_probe);
        }

        let attn_shape = shape::attention_shape(gb.shape(q_rope));
        let attn = gb.attention_kind(q_rope, k_attn, v_attn, nh, dh, spec.mask, attn_shape);
        let attn_out = o_w.emit(&mut gb, attn);
        let post_attn = gb.add(skip, attn_out);
        let normed_post = gb.rms_norm(post_attn, post_ln_g, zero_beta_h, spec.eps);

        let ffn_out = match &ffn {
            super::moe::Mlp::Dense(gate_w, up_w, down_w) => {
                let gate = gate_w.emit(&mut gb, normed_post);
                let up = up_w.emit(&mut gb, normed_post);
                let gate_act = gb.silu(gate);
                let swiglu = gb.mul(gate_act, up);
                down_w.emit(&mut gb, swiglu)
            }
            super::moe::Mlp::Experts(w) => super::moe::emit_moe(
                &mut gb,
                normed_post,
                w,
                spec.moe.as_ref().expect("experts"),
                &spec.hidden_shape,
            ),
        };
        let out = gb.add(post_attn, ffn_out);

        Ok(Some(ctx.wrap(out, spec.hidden_shape.clone())))
    }
}

pub(crate) fn per_head_rms(
    gb: &mut HirMut,
    x: rlx_ir::HirNodeId,
    gamma: rlx_ir::HirNodeId,
    beta: rlx_ir::HirNodeId,
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) -> rlx_ir::HirNodeId {
    let flat = (batch * seq * heads) as i64;
    let dh = head_dim as i64;
    let r = gb.reshape_(x, vec![flat, dh]);
    let n = gb.rms_norm(r, gamma, beta, eps);
    gb.reshape_(n, vec![batch as i64, seq as i64, (heads * head_dim) as i64])
}
