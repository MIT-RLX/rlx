// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sparse MoE FFNs: Gemma 4's ([`MoeFfnStage`]) and the Qwen3 family's
//! ([`Qwen3Moe`]). Both run each token's `top_k` experts through
//! `GroupedMatMul` and share the bank loading and the expert loop; they
//! differ in the router and the activation.

use super::BlockStage;
use crate::context::FlowCtx;
use crate::value::FlowValue;
use anyhow::Result;
use rlx_ir::hir::HirMut;
use rlx_ir::{DType, HirGraphExt, HirNodeId, Shape};

/// The FFN half of a Gemma 4 MoE decoder layer (`enable_moe_block`, e.g.
/// Gemma 4 26B-A4B): the dense GeGLU `mlp` and the routed experts side by
/// side, as transformers' `Gemma4TextDecoderLayer` runs them.
///
/// ```text
/// h ─┬─ pre_feedforward_layernorm   → mlp     → post_feedforward_layernorm_1 ─┐
///    ├─ pre_feedforward_layernorm_2 → experts → post_feedforward_layernorm_2 ─┴─ + ─ post_feedforward_layernorm
///    └─ router (on h itself) ─────────┘
/// ```
///
/// Input is the post-attention residual `h`; output is the FFN result the
/// layer adds back to it. The router (`Gemma4TextRouter`) is not the Qwen3
/// gate: it RMS-normalizes `h` without a gain, multiplies by a learned
/// `router.scale` and `hidden^-0.5`, softmaxes, keeps the top `k`,
/// renormalizes them and multiplies each by its expert's
/// `router.per_expert_scale`. The experts' activation is `gelu_pytorch_tanh`.
///
/// Norm gains follow [`super::GemmaRmsNormStage`]: `rms(x) · (1 + w)`, the
/// loader publishing `w − 1` for Gemma 4's plain-`w` norms.
#[derive(Debug, Clone)]
pub struct MoeFfnStage {
    /// The layer prefix, `model.layers.{i}`.
    pub prefix: String,
    pub num_experts: usize,
    pub top_k: usize,
    pub n_embd: usize,
    /// Per-expert FFN width (`moe_intermediate_size`).
    pub n_ff: usize,
    pub eps: f32,
}

impl MoeFfnStage {
    pub fn hf(
        prefix: impl Into<String>,
        num_experts: usize,
        top_k: usize,
        n_embd: usize,
        n_ff: usize,
    ) -> Self {
        Self {
            prefix: prefix.into(),
            num_experts,
            top_k,
            n_embd,
            n_ff,
            eps: 1e-6,
        }
    }

    pub fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    /// `1 + w` for norm `key` (`{key}.weight`).
    fn gain(&self, ctx: &mut FlowCtx<'_>, key: &str) -> Result<HirNodeId> {
        let w = ctx.load_param(&format!("{key}.weight"), false)?;
        let ones = ctx.synth_param(
            &format!("{key}.weight.ones"),
            vec![1.0; self.n_embd],
            Shape::new(&[self.n_embd], DType::F32),
        );
        let mut gb = HirMut::new(ctx.hir());
        Ok(gb.add(ones, w))
    }

    /// The FFN result for post-attention residual `h` (`hidden_shape`,
    /// `[.., n_embd]`), before the layer's residual add.
    pub(crate) fn emit_gemma4_ffn(
        &self,
        ctx: &mut FlowCtx<'_>,
        h: HirNodeId,
        hidden_shape: &Shape,
    ) -> Result<HirNodeId> {
        let lp = &self.prefix;
        let (hidden, e, k, inter, eps) = (
            self.n_embd,
            self.num_experts,
            self.top_k.max(1),
            self.n_ff,
            self.eps,
        );
        let zero_beta = ctx
            .state
            .zero_beta
            .ok_or_else(|| anyhow::anyhow!("Gemma 4 MoE FFN requires ZeroBeta"))?;
        let dims: Vec<usize> = hidden_shape
            .dims()
            .iter()
            .map(|d| d.unwrap_static())
            .collect();
        anyhow::ensure!(
            dims.last() == Some(&hidden),
            "{lp}: MoE FFN input is {dims:?}, expected [.., {hidden}]"
        );
        let rows: usize = dims[..dims.len() - 1].iter().product();

        let pre = self.gain(ctx, &format!("{lp}.pre_feedforward_layernorm"))?;
        let post_1 = self.gain(ctx, &format!("{lp}.post_feedforward_layernorm_1"))?;
        let pre_2 = self.gain(ctx, &format!("{lp}.pre_feedforward_layernorm_2"))?;
        let post_2 = self.gain(ctx, &format!("{lp}.post_feedforward_layernorm_2"))?;
        let post = self.gain(ctx, &format!("{lp}.post_feedforward_layernorm"))?;
        let gate_w = ctx.load_matrix(&format!("{lp}.mlp.gate_proj.weight"), true)?;
        let up_w = ctx.load_matrix(&format!("{lp}.mlp.up_proj.weight"), true)?;
        let down_w = ctx.load_matrix(&format!("{lp}.mlp.down_proj.weight"), true)?;

        let proj = ctx.load_param(&format!("{lp}.router.proj.weight"), true)?; // [hidden, E]
        let scale = ctx.load_param(&format!("{lp}.router.scale"), false)?; // [hidden]
        let per_expert = ctx.load_param(&format!("{lp}.router.per_expert_scale"), false)?; // [E]
        let ones = ctx.synth_param(
            &format!("{lp}.router.norm.ones"),
            vec![1.0; hidden],
            Shape::new(&[hidden], DType::F32),
        );
        let root = ctx.synth_param(
            &format!("{lp}.router.root_scale"),
            vec![(hidden as f32).powf(-0.5)],
            Shape::new(&[1], DType::F32),
        );
        let (gate_up, down) = load_fused_banks(ctx, &format!("{lp}.experts"), e, inter, hidden)?
            .ok_or_else(|| anyhow::anyhow!("{lp}: no `experts.gate_up_proj` bank"))?;
        let banks = MoeWeights {
            router: proj,
            gate_up,
            down,
            packed: None,
        };

        let mut gb = HirMut::new(ctx.hir());
        // Dense branch.
        let x = gb.rms_norm(h, pre, zero_beta, eps);
        let g = gb.mm(x, gate_w);
        let u = gb.mm(x, up_w);
        let g = gb.gelu_approx(g);
        let m = gb.mul(g, u);
        let m = gb.mm(m, down_w);
        let dense = gb.rms_norm(m, post_1, zero_beta, eps);

        // Router, on the residual itself.
        let h2 = gb.reshape_(h, vec![rows as i64, hidden as i64]);
        let r = gb.rms_norm(h2, ones, zero_beta, eps);
        let scale_row = gb.reshape_(scale, vec![1, hidden as i64]);
        let r = gb.mul(r, scale_row);
        let r = gb.mul(r, root);
        let logits = gb.mm(r, banks.router);
        let probs = gb.sm(logits, -1);
        let f = |d: &[usize]| Shape::new(d, DType::F32);
        let top = gb.add_node(rlx_ir::Op::TopK { k }, vec![probs], f(&[rows, k]));
        let w = gb.add_node(
            rlx_ir::Op::GatherElements { axis: 1 },
            vec![probs, top],
            f(&[rows, k]),
        );
        let total = gb.sum(w, vec![1], true);
        let w = gb.div(w, total);
        let per_expert = gb.gather_(per_expert, top, 0);
        let w = gb.mul(w, per_expert);

        // Routed branch.
        let x2 = gb.rms_norm(h2, pre_2, zero_beta, eps);
        let routed = emit_expert_sum(
            &mut gb,
            x2,
            top,
            w,
            &banks,
            rows,
            k,
            inter,
            hidden,
            Act::GeluTanh,
        );
        let reshaped: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
        let routed = gb.reshape_(routed, reshaped);
        let routed = gb.rms_norm(routed, post_2, zero_beta, eps);

        let y = gb.add(dense, routed);
        Ok(gb.rms_norm(y, post, zero_beta, eps))
    }
}

impl BlockStage for MoeFfnStage {
    fn emit(&self, ctx: &mut FlowCtx<'_>, input: FlowValue) -> Result<Option<FlowValue>> {
        let y = self.emit_gemma4_ffn(ctx, input.id, &input.shape)?;
        Ok(Some(ctx.wrap(y, input.shape.clone())))
    }
}

/// An expert's activation, applied to the gate half.
#[derive(Clone, Copy)]
enum Act {
    Silu,
    GeluTanh,
}

/// `Σ_k w[:, k] · down_k(act(gate_k(x)) · up_k(x))` over flattened tokens
/// `x` (`[rows, hidden]`), with expert `top[:, k]` for slot `k`.
#[allow(clippy::too_many_arguments)]
fn emit_expert_sum(
    gb: &mut HirMut<'_>,
    x: HirNodeId,
    top: HirNodeId,
    weights: HirNodeId,
    w: &MoeWeights,
    rows: usize,
    k: usize,
    inter: usize,
    hidden: usize,
    act: Act,
) -> HirNodeId {
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let mut acc = None;
    for slot in 0..k {
        let idx = gb.narrow_(top, 1, slot, 1);
        let idx = gb.reshape_(idx, vec![rows as i64]);
        let wt = gb.narrow_(weights, 1, slot, 1);
        let grouped = match w.packed {
            Some(scheme) => rlx_ir::Op::DequantGroupedMatMul { scheme },
            None => rlx_ir::Op::GroupedMatMul,
        };
        let gu = gb.add_node(
            grouped.clone(),
            vec![x, w.gate_up, idx],
            f(&[rows, 2 * inter]),
        );
        let gate = gb.narrow_(gu, 1, 0, inter);
        let up = gb.narrow_(gu, 1, inter, inter);
        let gate = match act {
            Act::Silu => gb.silu(gate),
            Act::GeluTanh => gb.gelu_approx(gate),
        };
        let a = gb.mul(gate, up);
        let out = gb.add_node(grouped, vec![a, w.down, idx], f(&[rows, hidden]));
        let out = gb.mul(out, wt);
        acc = Some(match acc {
            None => out,
            Some(prev) => gb.add(prev, out),
        });
    }
    acc.expect("top_k >= 1")
}

/// A Qwen3-family sparse MoE MLP (Qwen3-30B-A3B, Qwen3-VL-MoE): a router
/// (`mlp.gate`, softmax over `num_experts`), the `top_k` experts each token
/// picks (weights renormalized to sum to 1 when `norm_topk_prob`), each a
/// SwiGLU of `intermediate` width, summed by weight.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen3Moe {
    pub num_experts: usize,
    pub top_k: usize,
    pub intermediate: usize,
    pub norm_topk_prob: bool,
}

/// A layer's MLP: the dense SwiGLU's three linears, or its experts.
pub(crate) enum Mlp<L> {
    Dense(L, L, L),
    Experts(MoeWeights),
}

/// A MoE layer's weights as graph params: the router `[hidden, experts]`,
/// the experts' gate-and-up `[experts, hidden, 2·intermediate]` (gate first)
/// and down `[experts, intermediate, hidden]` — `GroupedMatMul`'s layout.
/// With `packed`, gate-and-up and down are instead quant banks of `[out, in]`
/// slabs (`[2·intermediate, hidden]` and `[hidden, intermediate]` per expert)
/// for `DequantGroupedMatMul` in that scheme.
pub(crate) struct MoeWeights {
    router: rlx_ir::HirNodeId,
    gate_up: rlx_ir::HirNodeId,
    down: rlx_ir::HirNodeId,
    packed: Option<rlx_ir::quant::QuantScheme>,
}

/// The experts as packed banks, when the source hands their linears over
/// packed (an FP8 safetensors or K-quant checkpoint, one tensor per expert).
/// Each expert's gate and up rows are concatenated into one `[2I, H]` slab —
/// a packed row is whole blocks, so rows concatenate byte for byte. `None`
/// when expert 0's gate is not packed (or absent: a fused checkpoint), which
/// leaves every tensor for the f32 path.
fn load_moe_packed(
    ctx: &mut crate::context::FlowCtx<'_>,
    lp: &str,
    moe: &Qwen3Moe,
    hidden: usize,
) -> anyhow::Result<
    Option<(
        rlx_ir::HirNodeId,
        rlx_ir::HirNodeId,
        rlx_ir::quant::QuantScheme,
    )>,
> {
    use rlx_ir::{DType, Shape};
    let (e, i) = (moe.num_experts, moe.intermediate);
    let key = |x: usize, p: &str| format!("{lp}.mlp.experts.{x}.{p}_proj.weight");
    let Some(first) = ctx.weights.take_packed(&key(0, "gate")).ok().flatten() else {
        return Ok(None);
    };
    let scheme = first.scheme;
    let mut first = Some(first);
    let (mut gu, mut dn) = (Vec::new(), Vec::new());
    for x in 0..e {
        let mut take = |p: &str, out: usize, inp: usize| -> anyhow::Result<Vec<u8>> {
            let k = key(x, p);
            let w = match (p, x, first.take()) {
                ("gate", 0, Some(w)) => w,
                _ => ctx.weights.take_packed(&k)?.ok_or_else(|| {
                    anyhow::anyhow!("{k}: expert 0's gate is packed but this linear is not")
                })?,
            };
            if w.scheme != scheme || (w.out_dim, w.in_dim) != (out, inp) {
                anyhow::bail!(
                    "{k}: {} [{}, {}], expected {scheme} [{out}, {inp}]",
                    w.scheme,
                    w.out_dim,
                    w.in_dim
                );
            }
            Ok(w.w_q)
        };
        gu.extend(take("gate", i, hidden)?);
        gu.extend(take("up", i, hidden)?);
        dn.extend(take("down", hidden, i)?);
    }
    let mut param = |name: String, bytes: Vec<u8>| {
        let id = ctx
            .hir()
            .param(&name, Shape::new(&[bytes.len()], DType::U8));
        ctx.state.typed_params.push((name, bytes, DType::U8));
        id
    };
    let gate_up = param(format!("{lp}.mlp.experts.gate_up.packed"), gu);
    let down = param(format!("{lp}.mlp.experts.down.packed"), dn);
    Ok(Some((gate_up, down, scheme)))
}

/// `x` (`[e, a, b]`) with each `[a, b]` slab transposed to `[b, a]`.
fn transpose_slabs(x: &[f32], e: usize, a: usize, b: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for k in 0..e {
        let (src, dst) = (
            &x[k * a * b..(k + 1) * a * b],
            &mut out[k * a * b..(k + 1) * a * b],
        );
        for i in 0..a {
            for j in 0..b {
                dst[j * a + i] = src[i * b + j];
            }
        }
    }
    out
}

/// Experts `ep` (`{ep}.gate_up_proj` / `{ep}.down_proj`) as `GroupedMatMul`
/// banks `[E, H, 2I]` / `[E, I, H]`, from either fused layout: as the
/// original releases store them (taken as they are) or `[E, 2I, H]` /
/// `[E, H, I]` as transformers 5 saves them (transposed). `None` when the
/// checkpoint has no fused bank — taking it is the probe, since not every
/// weight source answers `has`.
pub(crate) fn load_fused_banks(
    ctx: &mut FlowCtx<'_>,
    ep: &str,
    e: usize,
    i: usize,
    hidden: usize,
) -> Result<Option<(HirNodeId, HirNodeId)>> {
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let gu_key = format!("{ep}.gate_up_proj");
    let Ok((gu, gs)) = ctx.weights.take(&gu_key, false) else {
        return Ok(None);
    };
    let dn_key = format!("{ep}.down_proj");
    let (dn, ds) = ctx.weights.take(&dn_key, false)?;
    let gate_up = match gs[..] {
        [ee, a, b] if ee == e && a == hidden && b == 2 * i => {
            ctx.synth_param(&gu_key, gu, f(&[e, hidden, 2 * i]))
        }
        [ee, a, b] if ee == e && a == 2 * i && b == hidden => ctx.synth_param(
            &format!("{gu_key}.t"),
            transpose_slabs(&gu, e, a, b),
            f(&[e, hidden, 2 * i]),
        ),
        _ => anyhow::bail!("{gu_key} is {gs:?}; {e} experts of {hidden}×{}", 2 * i),
    };
    let down = match ds[..] {
        [ee, a, b] if ee == e && a == i && b == hidden => {
            ctx.synth_param(&dn_key, dn, f(&[e, i, hidden]))
        }
        [ee, a, b] if ee == e && a == hidden && b == i => ctx.synth_param(
            &format!("{dn_key}.t"),
            transpose_slabs(&dn, e, a, b),
            f(&[e, i, hidden]),
        ),
        _ => anyhow::bail!("{dn_key} is {ds:?}; {e} experts of {i}×{hidden}"),
    };
    Ok(Some((gate_up, down)))
}

/// Layer `lp`'s MoE weights, in either checkpoint layout: fused
/// (`mlp.experts.gate_up_proj` / `down_proj`, `[E, H, 2I]` / `[E, I, H]` as
/// stored by the original releases — taken as they are — or `[E, 2I, H]` /
/// `[E, H, I]` as transformers 5 saves them, transposed), or one tensor per
/// expert (`mlp.experts.{e}.gate_proj.weight`, …), stacked.
pub(crate) fn load_moe(
    ctx: &mut crate::context::FlowCtx<'_>,
    lp: &str,
    moe: &Qwen3Moe,
    hidden: usize,
) -> anyhow::Result<MoeWeights> {
    use rlx_ir::{DType, Shape};
    let (e, i) = (moe.num_experts, moe.intermediate);
    let router = ctx.load_param(&format!("{lp}.mlp.gate.weight"), true)?;
    if let Some((gate_up, down, scheme)) = load_moe_packed(ctx, lp, moe, hidden)? {
        return Ok(MoeWeights {
            router,
            gate_up,
            down,
            packed: Some(scheme),
        });
    }
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let (gate_up, down) =
        if let Some(banks) = load_fused_banks(ctx, &format!("{lp}.mlp.experts"), e, i, hidden)? {
            banks
        } else {
            // One `[out, in]` linear per expert: gate and up side by side.
            let mut gu = vec![0f32; e * hidden * 2 * i];
            let mut dn = vec![0f32; e * i * hidden];
            for x in 0..e {
                let p = format!("{lp}.mlp.experts.{x}");
                let (g, _) = ctx.weights.take(&format!("{p}.gate_proj.weight"), false)?;
                let (u, _) = ctx.weights.take(&format!("{p}.up_proj.weight"), false)?;
                let (d, _) = ctx.weights.take(&format!("{p}.down_proj.weight"), false)?;
                let slab = &mut gu[x * hidden * 2 * i..(x + 1) * hidden * 2 * i];
                for k in 0..hidden {
                    for n in 0..i {
                        slab[k * 2 * i + n] = g[n * hidden + k];
                        slab[k * 2 * i + i + n] = u[n * hidden + k];
                    }
                }
                let slab = &mut dn[x * i * hidden..(x + 1) * i * hidden];
                for k in 0..i {
                    for n in 0..hidden {
                        slab[k * hidden + n] = d[n * i + k];
                    }
                }
            }
            (
                ctx.synth_param(
                    &format!("{lp}.mlp.experts.gate_up.stacked"),
                    gu,
                    f(&[e, hidden, 2 * i]),
                ),
                ctx.synth_param(
                    &format!("{lp}.mlp.experts.down.stacked"),
                    dn,
                    f(&[e, i, hidden]),
                ),
            )
        };
    Ok(MoeWeights {
        router,
        gate_up,
        down,
        packed: None,
    })
}

/// The MoE MLP of `x` (`hidden_shape`, `[.., hidden]`): each token's
/// `top_k` experts through `GroupedMatMul`, weighted and summed.
pub(crate) fn emit_moe(
    gb: &mut rlx_ir::hir::HirMut<'_>,
    x: rlx_ir::HirNodeId,
    w: &MoeWeights,
    moe: &Qwen3Moe,
    hidden_shape: &rlx_ir::Shape,
) -> rlx_ir::HirNodeId {
    use rlx_ir::HirGraphExt;
    use rlx_ir::{DType, Op, Shape};
    let dims: Vec<usize> = hidden_shape
        .dims()
        .iter()
        .map(|d| d.unwrap_static())
        .collect();
    let h = *dims.last().expect("a hidden dim");
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let (k, i) = (moe.top_k.max(1), moe.intermediate);
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let x2 = gb.reshape_(x, vec![rows as i64, h as i64]);
    let logits = gb.mm(x2, w.router);
    let probs = gb.sm(logits, -1);
    let top = gb.add_node(Op::TopK { k }, vec![probs], f(&[rows, k]));
    let mut weights = gb.add_node(
        Op::GatherElements { axis: 1 },
        vec![probs, top],
        f(&[rows, k]),
    );
    if moe.norm_topk_prob {
        let total = gb.sum(weights, vec![1], true);
        weights = gb.div(weights, total);
    }
    let acc = emit_expert_sum(gb, x2, top, weights, w, rows, k, i, h, Act::Silu);
    let reshaped: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
    gb.reshape_(acc, reshaped)
}
