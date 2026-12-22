// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

use anyhow::Result;
use rlx_ir::HirGraphExt;
use rlx_ir::hir::HirMut;
use rlx_ir::op::MaskKind;
use rlx_ir::shape;
use rlx_ir::{DType, Shape};

use std::sync::{Arc, Mutex};

use super::kv_cache::append_kv_row;
use super::{BlockStage, GemmaLayerStyle, MoeFfnStage};
use crate::context::FlowCtx;
use crate::value::FlowValue;

#[derive(Debug, Clone)]
pub struct GemmaDecodeLayerSpec {
    pub style: GemmaLayerStyle,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub kv_group_size: usize,
    /// Number of leading per-head dims that get rotary-rotated. See
    /// the equivalent field on [`crate::blocks::SelfAttnPrefillSpec`]
    /// — used by Gemma 4 full-attention layers for partial RoPE.
    pub n_rot: usize,
    /// Optional named decode RoPE row (see
    /// `crate::blocks::NamedRopeTablesStage`). `None` ⇒ uses the
    /// default `decode.cos`/`decode.sin` bound by `BindDecodeInputs`.
    pub rope_table: Option<String>,
    /// Reuse the K projection as V (Gemma 4 `attention_k_eq_v`).
    pub k_eq_v: bool,
    pub eps: f32,
    pub use_custom_mask: bool,
    pub hidden_shape: rlx_ir::Shape,
    pub mask: MaskKind,
    pub score_scale: Option<f32>,
    pub attn_logit_softcap: Option<f32>,
    /// With `use_custom_mask`: the named value (`state.named`) this layer
    /// masks with instead of the step's mask, a sliding layer's windowed
    /// one. `None` ⇒ the step's.
    pub mask_input: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GemmaDecodeLayerStage {
    pub layer_prefix: String,
    pub spec: GemmaDecodeLayerSpec,
    pub layer_idx: usize,
    pub kv_out: Arc<Mutex<Vec<rlx_ir::HirNodeId>>>,
    /// Optional EAGLE3-style tap for the pre-attention-norm layer
    /// input. When set, `emit` pushes `input.id` here before doing
    /// any other work. Constructor leaves it `None`; opt in via
    /// `with_aux_input_tap`. Push order across layers follows the
    /// stage construction order — the caller drains in the same
    /// order they pushed.
    pub aux_in_out: Option<Arc<Mutex<Vec<rlx_ir::HirNodeId>>>>,
    /// Gemma 4 MoE layers: the FFN is [`MoeFfnStage`]'s dense + routed pair
    /// (which loads its own FFN norms) instead of the dense GeGLU.
    pub moe: Option<MoeFfnStage>,
}

impl GemmaDecodeLayerStage {
    pub fn layer(
        layer_idx: usize,
        spec: GemmaDecodeLayerSpec,
        kv_out: Arc<Mutex<Vec<rlx_ir::HirNodeId>>>,
    ) -> Self {
        Self {
            layer_prefix: format!("model.layers.{layer_idx}"),
            spec,
            layer_idx,
            kv_out,
            aux_in_out: None,
            moe: None,
        }
    }

    /// Run the FFN as Gemma 4's MoE block (see [`MoeFfnStage`]).
    pub fn with_moe(mut self, moe: MoeFfnStage) -> Self {
        self.moe = Some(moe);
        self
    }

    /// Tap the pre-attention-norm layer input into the given sink.
    /// Used by EAGLE3 to capture the hidden states the draft model
    /// expects from layers `eagle_aux_hidden_state_layer_ids`.
    pub fn with_aux_input_tap(mut self, sink: Arc<Mutex<Vec<rlx_ir::HirNodeId>>>) -> Self {
        self.aux_in_out = Some(sink);
        self
    }
}

impl BlockStage for GemmaDecodeLayerStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>> {
        if let Some(sink) = self.aux_in_out.as_ref() {
            sink.lock().expect("aux in out").push(input.id);
        }

        let decode = ctx
            .state
            .decode
            .clone()
            .ok_or_else(|| anyhow::anyhow!("GemmaDecodeLayer requires BindDecodeInputs"))?;
        let zero_beta = ctx
            .state
            .zero_beta
            .ok_or_else(|| anyhow::anyhow!("GemmaDecodeLayer requires ZeroBeta"))?;

        let lp = &self.layer_prefix;
        let spec = &self.spec;
        let style = spec.style;

        let in_ln_w = ctx.load_param(&format!("{lp}.input_layernorm.weight"), false)?;
        let in_ln_len = norm_len(ctx, in_ln_w)?;
        let in_ln_ones = ctx.synth_param(
            &format!("{lp}.input_layernorm.ones"),
            vec![1.0f32; in_ln_len],
            Shape::new(&[in_ln_len], DType::F32),
        );

        // Gemma 2/3/4 normalize the attention output before the residual add.
        let post_attn_norm = if style.sandwich_norms() {
            let key = format!("{lp}.post_attention_layernorm");
            let w = ctx.load_param(&format!("{key}.weight"), false)?;
            let len = norm_len(ctx, w)?;
            let ones = ctx.synth_param(
                &format!("{key}.ones"),
                vec![1.0f32; len],
                Shape::new(&[len], DType::F32),
            );
            Some((w, ones))
        } else {
            None
        };

        // The MoE FFN loads its own norms and projections.
        let dense = self.moe.is_none();
        let pre_ffn_key = if style.sandwich_norms() {
            format!("{lp}.pre_feedforward_layernorm")
        } else {
            format!("{lp}.post_attention_layernorm")
        };
        let pre_ffn = if dense {
            let w = ctx.load_param(&format!("{pre_ffn_key}.weight"), false)?;
            let len = norm_len(ctx, w)?;
            let ones = ctx.synth_param(
                &format!("{pre_ffn_key}.ones"),
                vec![1.0f32; len],
                Shape::new(&[len], DType::F32),
            );
            Some((w, ones))
        } else {
            None
        };

        let post_ffn = if dense && style.sandwich_norms() {
            let post_key = format!("{lp}.post_feedforward_layernorm");
            let w = ctx.load_param(&format!("{post_key}.weight"), false)?;
            let len = norm_len(ctx, w)?;
            let ones = ctx.synth_param(
                &format!("{post_key}.ones"),
                vec![1.0f32; len],
                Shape::new(&[len], DType::F32),
            );
            Some((w, ones))
        } else {
            None
        };

        let q_w = ctx.load_matrix(&format!("{lp}.self_attn.q_proj.weight"), true)?;
        let k_w = ctx.load_matrix(&format!("{lp}.self_attn.k_proj.weight"), true)?;
        let v_w = if spec.k_eq_v {
            None
        } else {
            Some(ctx.load_matrix(&format!("{lp}.self_attn.v_proj.weight"), true)?)
        };
        let o_w = ctx.load_matrix(&format!("{lp}.self_attn.o_proj.weight"), true)?;
        let mlp = if dense {
            Some((
                ctx.load_matrix(&format!("{lp}.mlp.gate_proj.weight"), true)?,
                ctx.load_matrix(&format!("{lp}.mlp.up_proj.weight"), true)?,
                ctx.load_matrix(&format!("{lp}.mlp.down_proj.weight"), true)?,
            ))
        } else {
            None
        };

        let head_norms = match style.head_norm(lp, spec.eps) {
            Some(n) => Some(super::self_attn::LoadedHeadNorms::load(
                ctx,
                &n,
                spec.head_dim,
            )?),
            None => None,
        };
        // See `gemma_prefill_layer_composed`: Gemma 4's per-layer output scalar.
        let layer_scalar = if style == GemmaLayerStyle::Gemma4 {
            ctx.load_param(&format!("{lp}.layer_scalar"), false).ok()
        } else {
            None
        };

        let past_k = decode.past_k[self.layer_idx];
        let past_v = decode.past_v[self.layer_idx];

        // Pick the rope row for this layer — secondary tables for
        // Gemma 4 full-attention layers live in `state.named`.
        let (decode_cos, decode_sin) = if let Some(slot) = spec.rope_table.as_deref() {
            let cos_key = format!("{slot}_cos");
            let sin_key = format!("{slot}_sin");
            let cos = ctx.state.named.get(&cos_key).copied().ok_or_else(|| {
                anyhow::anyhow!(
                    "Gemma decode layer requested rope table `{slot}` but `{cos_key}` missing"
                )
            })?;
            let sin = ctx.state.named.get(&sin_key).copied().ok_or_else(|| {
                anyhow::anyhow!(
                    "Gemma decode layer requested rope table `{slot}` but `{sin_key}` missing"
                )
            })?;
            (cos, sin)
        } else {
            (decode.cos, decode.sin)
        };

        // A layer's own mask (a sliding layer's windowed one), by name.
        let named_mask = match spec.mask_input.as_deref() {
            Some(name) => Some(ctx.state.named.get(name).copied().ok_or_else(|| {
                anyhow::anyhow!("Gemma decode layer masks with `{name}`, which is not bound")
            })?),
            None => None,
        };
        let mut gb = HirMut::new(ctx.hir());
        let in_gamma = gb.add(in_ln_ones, in_ln_w);
        let normed_in = gb.rms_norm(input.id, in_gamma, zero_beta, spec.eps);
        let q = gb.mm(normed_in, q_w);
        let k = gb.mm(normed_in, k_w);
        let v = match v_w {
            Some(w) => gb.mm(normed_in, w),
            None => k,
        };
        let (q, k, v) = match &head_norms {
            Some(n) => (n.q(&mut gb, q), n.k(&mut gb, k), n.v(&mut gb, v)),
            None => (q, k, v),
        };
        let q_rope = gb.rope_n(q, decode_cos, decode_sin, spec.head_dim, spec.n_rot);
        let k_rope = gb.rope_n(k, decode_cos, decode_sin, spec.head_dim, spec.n_rot);

        let new_k = append_kv_row(&mut gb, past_k, k_rope, 1, decode.past_len);
        let new_v = append_kv_row(&mut gb, past_v, v, 1, decode.past_len);
        self.kv_out.lock().expect("kv out").push(new_k);
        self.kv_out.lock().expect("kv out").push(new_v);

        let k_rep = super::self_attn::repeat_kv(
            &mut gb,
            new_k,
            spec.num_kv_heads,
            spec.head_dim,
            spec.kv_group_size,
        );
        let v_rep = super::self_attn::repeat_kv(
            &mut gb,
            new_v,
            spec.num_kv_heads,
            spec.head_dim,
            spec.kv_group_size,
        );

        let attn_shape = shape::attention_shape(gb.shape(q_rope));
        let attn = if spec.use_custom_mask {
            let mask = match named_mask {
                Some(m) => m,
                None => decode
                    .mask
                    .ok_or_else(|| anyhow::anyhow!("custom mask requested but not bound"))?,
            };
            if spec.score_scale.is_none() && spec.attn_logit_softcap.is_none() {
                gb.attention_(q_rope, k_rep, v_rep, mask, spec.num_heads, spec.head_dim)
            } else {
                // Gemma 2's `query_pre_attn_scalar` and logit soft-cap hold
                // under the caller's mask too.
                gb.0.mir(
                    rlx_ir::ops::attention::attention_kind_op(
                        spec.num_heads,
                        spec.head_dim,
                        None,
                        MaskKind::Custom,
                        spec.score_scale,
                        spec.attn_logit_softcap,
                    ),
                    vec![q_rope, k_rep, v_rep, mask],
                    attn_shape,
                )
            }
        } else {
            gb.attention_kind_opts(
                q_rope,
                k_rep,
                v_rep,
                spec.num_heads,
                spec.head_dim,
                spec.mask,
                attn_shape,
                spec.score_scale,
                spec.attn_logit_softcap,
            )
        };

        let mut attn_out = gb.mm(attn, o_w);
        if let Some((w, ones)) = post_attn_norm {
            let gamma = gb.add(ones, w);
            attn_out = gb.rms_norm(attn_out, gamma, zero_beta, spec.eps);
        }
        let post_attn = gb.add(input.id, attn_out);

        let h = match (&self.moe, pre_ffn, mlp) {
            (Some(moe), _, _) => moe.emit_gemma4_ffn(ctx, post_attn, &spec.hidden_shape)?,
            (None, Some((pre_w, pre_ones)), Some((gate_w, up_w, down_w))) => {
                let pre_gamma = gb.add(pre_ones, pre_w);
                let mut h = gb.rms_norm(post_attn, pre_gamma, zero_beta, spec.eps);
                let gate = gb.mm(h, gate_w);
                let up = gb.mm(h, up_w);
                let gate_act = gb.gelu_approx(gate);
                h = gb.mul(gate_act, up);
                h = gb.mm(h, down_w);
                if let Some((post_w, post_ones)) = post_ffn {
                    let post_gamma = gb.add(post_ones, post_w);
                    h = gb.rms_norm(h, post_gamma, zero_beta, spec.eps);
                }
                h
            }
            _ => unreachable!("the dense FFN weights are loaded exactly when there is no MoE"),
        };

        let mut gb = HirMut::new(ctx.hir());
        let mut out_id = gb.add(post_attn, h);
        if let Some(scalar) = layer_scalar {
            out_id = gb.mul(out_id, scalar);
        }
        Ok(Some(ctx.wrap(out_id, spec.hidden_shape.clone())))
    }
}

fn norm_len(ctx: &FlowCtx<'_>, weight: rlx_ir::HirNodeId) -> Result<usize> {
    match ctx.node_shape(weight)?.dims().last() {
        Some(rlx_ir::shape::Dim::Static(n)) => Ok(*n),
        _ => Ok(0),
    }
}
