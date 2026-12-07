// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Auto-rewriter — decompose unsupported ops into primitives the backend claims.
//!
//! When [`legalize_for_backend`] fails, this module applies structural lowers
//! and fused-op unfuse passes until the graph legalizes or no progress is made.

use std::collections::{HashMap, HashSet};

use rlx_fusion::control_flow::{LowerControlFlow, LowerScan};
use rlx_fusion::fusion::UnfuseElementwiseRegions;
use rlx_fusion::lower_attention::LowerAttention;
use rlx_fusion::lower_axial_rope2d::LowerAxialRope2d;
use rlx_fusion::lower_backward_ops::LowerBackwardOps;
use rlx_fusion::lower_conv_im2col::LowerConvIm2col;
use rlx_fusion::lower_conv_transpose2d::LowerConvTranspose2d;
use rlx_fusion::lower_cumulative::LowerCumulative;
use rlx_fusion::lower_dot_general::LowerDotGeneral;
use rlx_fusion::lower_dynamic_update_slice::LowerDynamicUpdateSlice;
use rlx_fusion::lower_fake_quantize::LowerFakeQuantize;
use rlx_fusion::lower_fma::LowerFma;
use rlx_fusion::lower_histogram::LowerHistogram;
use rlx_fusion::lower_kv_append::LowerKvAppend;
use rlx_fusion::lower_logical_kernels;
use rlx_fusion::lower_loss_ops::LowerSoftmaxCrossEntropy;
use rlx_fusion::lower_pad::LowerPad;
use rlx_fusion::lower_pocketfft::LowerPocketFft;
use rlx_fusion::lower_reduce_axes::LowerNonLastAxisReduce;
use rlx_fusion::lower_roll::LowerRoll;
use rlx_fusion::lower_scaled_grouped_matmul::LowerScaledGroupedMatMul;
use rlx_fusion::lower_scatter_add::LowerScatterAddAxis;
use rlx_fusion::lower_slice::LowerSlice;
use rlx_fusion::lower_softmax::LowerSoftmaxAxis;
use rlx_fusion::lower_spectral::LowerSpectral;
use rlx_fusion::lower_spline_activation::LowerSplineActivation;
use rlx_fusion::lower_spline_backward::LowerSplineActivationBackward;
use rlx_fusion::lower_structural::LowerStructural;
use rlx_fusion::lower_synth_matmul::LowerSynthMatMul;
use rlx_fusion::lower_synth_matmul_backward::LowerSynthMatMulBackward;
use rlx_fusion::lower_synth_reconstruct::LowerSynthReconstruct;
use rlx_fusion::lower_vae_ops::{LowerBatchNormInference, LowerGroupNorm, LowerResizeNearest2x};
use rlx_fusion::pass::Pass;
use rlx_fusion::unfuse::unfuse_fused_for_autodiff;
use rlx_ir::logical_kernel::{KernelDispatchConfig, KernelDispatchPolicy};
use rlx_ir::{Graph, LowerContext, Node, NodeId, Op, OpKind, Shape, lookup_op};

use crate::legalize::legalize_for_backend;

// Kinds that trigger the `unfuse` pass (which holds their decomposition arm).
// Not all are "fused" — `LoraMatMul`/`FakeQuantize`/`AxialRope2d` are plain ops
// whose decomposition lives in `unfuse` and would otherwise never fire on a
// backend that lacks a native kernel (the op would hard-fail at legalization).
//
// The membership itself lives in `rlx_ir::capability` as `OpCaps::FUSED`, so a
// new composite op is classified once, next to every other categorisation,
// rather than in a list here that nobody thinks to update.
fn needs_unfuse(kinds: &HashSet<OpKind>) -> bool {
    kinds.iter().any(|k| k.has(rlx_ir::OpCaps::FUSED))
}

fn unsupported_kinds(graph: &Graph, supported: &[OpKind]) -> HashSet<OpKind> {
    legalize_for_backend(graph, supported)
        .err()
        .map(|bad| bad.into_iter().map(|(_, k)| k).collect())
        .unwrap_or_default()
}

#[cfg(feature = "training")]
fn needs_backward_decompose(bad: &HashSet<OpKind>) -> bool {
    use OpKind::*;
    // Every `*Backward` kind that `rlx_autodiff::decompose_backward_ops_except`
    // can lower to primitives (mirror `contains_training_backward_except`).
    // This only ever fires for a kind the target backend does NOT claim (it's in
    // `bad`), so backends with a native kernel — which list the kind in their
    // `supported_ops()` and so keep it out of `bad` — are unaffected; for the
    // rest it turns an unsupported-op error into a working decomposition.
    bad.iter().any(|k| {
        matches!(
            k,
            Conv2dBackwardInput
                | Conv2dBackwardWeight
                | MaxPool2dBackward
                | LayerNormBackwardInput
                | LayerNormBackwardGamma
                | RmsNormBackwardInput
                | RmsNormBackwardGamma
                | RmsNormBackwardBeta
                | GroupNormBackwardInput
                | GroupNormBackwardGamma
                | GroupNormBackwardBeta
                | RopeBackward
                | AttentionBackward
                | CumsumBackward
                | GatherBackward
                | BatchNormInferenceBackwardInput
                | BatchNormInferenceBackwardGamma
                | BatchNormInferenceBackwardBeta
                | FakeQuantizeBackward
                | SoftmaxCrossEntropyBackward
                | ReluBackward
                | ActivationBackward
                | ScanBackward
                | ScanBackwardXs
                | AdaLayerNormBackward
                | GatedResidualBackward
                | GatedDeltaNetBackward
        )
    })
}

/// Run `pass` over `graph` in place, recording whether it *actually* rewrote
/// anything.
///
/// The decomposition loop below dispatches a lowering whenever the offending
/// `OpKind` is present, but presence does not guarantee progress: a pass can
/// decline every node it sees (wrong dtype, unsupported configuration, an
/// already-lowered form). Reporting `changed` from the dispatch decision
/// rather than the outcome meant such a case spun the loop to its 16-round
/// cap before giving up. [`Pass::run_with_status`] answers the real question,
/// so the loop now terminates on the first round that makes no progress —
/// same final graph, same legalization error, without the wasted rounds.
fn apply(graph: &mut Graph, changed: &mut bool, pass: &dyn Pass) {
    let taken = std::mem::replace(graph, Graph::new(""));
    // Fingerprint-based detection is worth its cost here specifically: a
    // spurious `changed` keeps this loop rebuilding the whole graph for up to
    // 16 rounds, which dwarfs two hashes.
    let result = pass.run_detecting_change(taken);
    *graph = result.graph;
    *changed |= result.ir_changed.changed();
}

/// [`apply`] for the lowerings that are plain functions rather than [`Pass`]
/// implementations.
fn apply_fn(graph: &mut Graph, changed: &mut bool, lower: impl FnOnce(Graph) -> Graph) {
    let taken = std::mem::replace(graph, Graph::new(""));
    let before = taken.fingerprint();
    let out = lower(taken);
    *changed |= out.fingerprint() != before;
    *graph = out;
}

/// Copy a node into `out`, preserving its debug `name` and `origin`.
fn copy_node(out: &mut Graph, node: &Node, inputs: Vec<NodeId>) -> NodeId {
    let id = out.add_node(node.op.clone(), inputs, node.shape.clone());
    let n = out.node_mut(id);
    n.name = node.name.clone();
    n.origin = node.origin.clone();
    id
}

/// Decompose registered custom ops that provide an
/// [`OpExtension::lower`](rlx_ir::OpExtension::lower) rule into primitive
/// subgraphs.
///
/// This is the middle extensibility tier for [`Op::Custom`]: an op with **no**
/// `lower` override stays opaque and is executed by its per-backend kernel (see
/// `rlx-cpu/src/op_registry.rs`); an op **with** a `lower` override becomes
/// primitives here, so it fuses and runs on **every** backend with no kernel and
/// no edit to the closed core `Op` enum. Registering `lower` is opt-in — an op
/// that ships a hand-tuned native kernel simply doesn't implement it.
///
/// Rebuilds the graph node-by-node (the standard `HashMap<NodeId, NodeId>`
/// remap); a no-op when the graph contains no custom ops. Runs early in the
/// backend rewrite so the decomposition is visible to fusion.
pub fn lower_custom_ops(graph: Graph) -> Graph {
    if !graph
        .nodes()
        .iter()
        .any(|n| matches!(n.op, Op::Custom { .. }))
    {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
    for node in graph.nodes() {
        let new_inputs: Vec<NodeId> = node.inputs.iter().map(|i| id_map[i]).collect();
        let new_id = match &node.op {
            Op::Custom { name, .. } => {
                // `lower` emits the decomposition directly into `out` against the
                // already-remapped inputs and returns its output node. `None`
                // (the trait default, or a decline) keeps the op opaque.
                let lowered = lookup_op(name).and_then(|ext| {
                    let mut ctx = LowerContext {
                        inputs: &new_inputs,
                        out: &mut out,
                    };
                    ext.lower(node, &mut ctx)
                });
                match lowered {
                    Some(id) => id,
                    None => copy_node(&mut out, node, new_inputs),
                }
            }
            _ => copy_node(&mut out, node, new_inputs),
        };
        id_map.insert(node.id, new_id);
    }
    out.set_outputs(graph.outputs.iter().map(|o| id_map[o]).collect());
    out
}

/// Rewrite `graph` toward `supported` op kinds. Idempotent when already legal.
pub fn rewrite_for_backend(graph: Graph, supported: &[OpKind]) -> Graph {
    rewrite_for_backend_with_config(graph, supported, KernelDispatchConfig::default())
}

/// Like [`rewrite_for_backend`] but applies logical-kernel common lowers first.
pub fn rewrite_for_backend_with_dispatch(
    graph: Graph,
    supported: &[OpKind],
    dispatch: KernelDispatchPolicy,
) -> Graph {
    rewrite_for_backend_with_config(graph, supported, KernelDispatchConfig::new(dispatch))
}

/// Full dispatch control (policy + per-`OpKind` overrides).
pub fn rewrite_for_backend_with_config(
    mut graph: Graph,
    supported: &[OpKind],
    config: KernelDispatchConfig,
) -> Graph {
    graph = merge_duplicate_params(graph);
    graph = rewrite_bodies(graph, supported, &config);
    graph = lower_logical_kernels(graph, supported, config);

    // Lower f32 SPD spectral ops (ReEig/LogEig) to the graph-primitive Jacobi
    // eigensolver on EVERY backend — a no-op unless an f32 spectral op is
    // present. f64 nodes are left for the native LAPACK / host-fallback path, so
    // this never regresses CPU or the f64 GPU host-fallback (see LowerSpectral).
    // Runs before the `supported.is_empty()` early-out because an f32 SPD op has
    // no native kernel anywhere and must always be decomposed.
    graph = LowerSpectral.run(graph);

    // Decompose registered custom ops that opt into a `lower` rule, on EVERY
    // backend (including empty-supported codegen targets below) — a no-op unless
    // the graph carries such an op. Runs before the `supported.is_empty()`
    // early-out so decomposition reaches the standalone/codegen paths too.
    graph = lower_custom_ops(graph);

    // Normalize `Op::ScatterAdd` to the axis-0, f32-index form every backend
    // kernel actually implements. This must run before the `supported`
    // early-outs: every backend *claims* `OpKind::ScatterAdd`, so the op never
    // appears in `bad` and the legalization loop below would never see it —
    // a graph with `axis: 2` would reach a kernel that scatters along axis 0
    // and silently produce the wrong tensor. Self-gating: one scan, and the
    // canonical case returns the graph untouched.
    graph = LowerScatterAddAxis.run(graph);

    // Same reasoning for Softmax: every backend claims it, so legalization
    // never fires, and every backend's kernel reduces contiguous runs — which
    // is the innermost axis and nothing else. Asked for any other axis the
    // kernel groups the wrong elements and returns a plausible tensor with no
    // error. Self-gating on the canonical form.
    graph = LowerSoftmaxAxis.run(graph);

    // Shape-driven, not capability-driven, so it runs BEFORE the early return
    // that fires when a backend supports everything: a `KvAppend` whose output
    // cannot alias the cache (anything before `axis` with extent > 1, i.e.
    // batch > 1) must go back to narrow + concat even on a backend with the
    // native row write, because the aliased prefix of a strided buffer is a
    // different tensor. Batch-1 decode is untouched — which is exactly why this
    // needs a shape guard rather than a capability one.
    graph = LowerKvAppend::NON_ALIASABLE.run(graph);

    if supported.is_empty() {
        return graph;
    }

    for _ in 0..16 {
        if legalize_for_backend(&graph, supported).is_ok() {
            return graph;
        }
        let bad = unsupported_kinds(&graph, supported);
        if bad.is_empty() {
            break;
        }

        let mut changed = false;

        if bad.contains(&OpKind::GroupNorm) {
            apply(&mut graph, &mut changed, &LowerGroupNorm);
        }
        if bad.contains(&OpKind::Attention) {
            // Backends without an attention kernel (WebGL2): matmul / softmax
            // / elementwise, matching the CPU kernel's masks and GQA.
            apply(&mut graph, &mut changed, &LowerAttention);
        }
        if bad.contains(&OpKind::BatchNormInference) {
            apply(&mut graph, &mut changed, &LowerBatchNormInference);
        }
        if bad.contains(&OpKind::ResizeNearest2x) {
            apply(&mut graph, &mut changed, &LowerResizeNearest2x);
        }
        if bad.contains(&OpKind::ConvTranspose2d) {
            // Only Metal and CUDA carry a native transposed-convolution kernel.
            // Without this every other backend rejects the op outright, which
            // made the whole Real-CUGAN family (four of them per model)
            // Metal/CUDA-only.
            apply(&mut graph, &mut changed, &LowerConvTranspose2d);
        }
        if bad.contains(&OpKind::Conv)
            && supported.contains(&OpKind::Im2Col)
            && supported.contains(&OpKind::MatMul)
        {
            // A GEMM engine with no convolution kernel (the XDNA NPU): a
            // convolution there is im2col → matmul (depthwise: im2col →
            // multiply → sum). Runs after `LowerConvTranspose2d`, which emits
            // `Conv`, so transposed convolutions reach the NPU too.
            apply(&mut graph, &mut changed, &LowerConvIm2col);
        }
        if bad.contains(&OpKind::Pad) {
            // Every backend except Metal/CUDA (which claim `OpKind::Pad`) lowers
            // pad to full/narrow/reverse/expand/concat here.
            apply(&mut graph, &mut changed, &LowerPad);
        }
        if bad.contains(&OpKind::Slice) {
            // Non-native backends lower strided slice to narrow/reverse/gather.
            apply(&mut graph, &mut changed, &LowerSlice);
        }
        if bad.contains(&OpKind::KvAppend) {
            // CPU/Metal/CUDA/ROCm/wgpu/Vulkan claim `OpKind::KvAppend` and keep
            // the O(1) single-row write; MLX (and any backend that does not
            // claim it) gets narrow + concat here.
            //
            // Without this the op was unusable by any portable model: a graph
            // containing it could not run on CPU at all, so model crates stayed
            // on `Concat` everywhere — including the three backends that have
            // the fast path. Carbon-500M decode on Metal spends 36.9% of its
            // GPU time in exactly that concat, as much as every matmul combined.
            apply(&mut graph, &mut changed, &LowerKvAppend::ALL);
        }
        if bad.contains(&OpKind::DynamicUpdateSlice) {
            // CPU and Metal write the rows in place; elsewhere a `ScatterNd`
            // (a copy of the operand) gives the same tensor.
            apply(&mut graph, &mut changed, &LowerDynamicUpdateSlice);
        }
        if bad.contains(&OpKind::Roll) {
            // No backend claims `OpKind::Roll`, so this always fires when a
            // graph contains one: cyclic shift becomes narrow + concat.
            apply(&mut graph, &mut changed, &LowerRoll);
        }
        if bad.contains(&OpKind::AxialRope2d) {
            // Non-native backends lower SAM2 axial 2-D RoPE to a constant-table
            // `gather` + `mul`/`add` (bit-exact vs the CPU kernel).
            apply(&mut graph, &mut changed, &LowerAxialRope2d);
        }
        if bad.contains(&OpKind::FakeQuantize) {
            // Non-native backends lower PerBatch fake-quant to
            // `round`/`clamp`/`mul` (one canonical `Round` → consistent ties).
            apply(&mut graph, &mut changed, &LowerFakeQuantize);
        }
        if bad.contains(&OpKind::Clamp)
            || bad.contains(&OpKind::Tile)
            || bad.contains(&OpKind::Trilu)
        {
            // Clamp/Tile/Trilu decompose to max/min, concat, mul-by-mask.
            apply(&mut graph, &mut changed, &LowerStructural);
        }
        if bad.contains(&OpKind::CumProd) || bad.contains(&OpKind::CumMax) {
            // CumProd/CumMax decompose to a masked reduce over an inserted
            // query axis (CPU/Metal/CUDA claim them natively).
            apply(&mut graph, &mut changed, &LowerCumulative);
        }
        if bad.contains(&OpKind::Histogram) {
            // Only CPU claims Histogram natively; everywhere else it decomposes
            // to Compare + mul + Reduce::Sum + Concat.
            apply(&mut graph, &mut changed, &LowerHistogram);
        }
        if bad.contains(&OpKind::DotGeneral) {
            apply(&mut graph, &mut changed, &LowerDotGeneral);
        }
        if bad.contains(&OpKind::ScaledGroupedMatMul) {
            // Backends without a native FP4-grouped kernel decompose to
            // ScaledDequantize (both operands) + Transpose + GroupedMatMul
            // (+ per-expert bias gather/add). Runs on every backend that
            // supports the portable GroupedMatMul segmented GEMM.
            apply(&mut graph, &mut changed, &LowerScaledGroupedMatMul);
        }
        if bad.contains(&OpKind::SynthMatMul) {
            // Backends without a native codebook-synthesis kernel decompose to
            // Cast + Reshape + Gather (reconstruct the dense weight) + Transpose
            // + MatMul. Runs on every backend with the portable MatMul.
            apply(&mut graph, &mut changed, &LowerSynthMatMul);
        }
        if bad.contains(&OpKind::SynthMatMulBackward) {
            // Backends without the fused synth-backward kernel decompose it to the
            // same primitives the generic VJP used to emit (Gather + MatMul +
            // Transpose + ScatterAdd) — bit-identical, runs everywhere.
            apply(&mut graph, &mut changed, &LowerSynthMatMulBackward);
        }
        if bad.contains(&OpKind::SynthReconstruct) {
            apply(&mut graph, &mut changed, &LowerSynthReconstruct);
        }
        if bad.contains(&OpKind::SplineActivation) {
            // Backends without a native KAN spline kernel decompose to the RBF
            // basis expansion (Reshape/Expand/Sub/Mul/Exp) + ReduceSum. All-f32,
            // so this runs on GPU backends too.
            apply(&mut graph, &mut changed, &LowerSplineActivation);
        }
        if bad.contains(&OpKind::SplineActivationBackwardX)
            || bad.contains(&OpKind::SplineActivationBackwardCoeff)
        {
            // Backends without the fused KAN spline-backward kernels decompose to
            // the same RBF basis + contraction the generic VJP used to emit.
            apply(&mut graph, &mut changed, &LowerSplineActivationBackward);
        }
        if bad.contains(&OpKind::FftPocketFft) {
            // Backends without the pocketfft row kernel (all but CPU) replay its
            // passes as elementwise ops — the same bits wherever `Binary`/`Fma`
            // round as IEEE does (Metal, MLX, wgpu: measured).
            apply(&mut graph, &mut changed, &LowerPocketFft);
        }
        if bad.contains(&OpKind::Fma) {
            // Backends without a native single-rounding FMA fall back to
            // mul+add (two roundings — loses the compensated-arithmetic benefit).
            apply(&mut graph, &mut changed, &LowerFma);
        }
        if bad.contains(&OpKind::If) || bad.contains(&OpKind::While) {
            apply(&mut graph, &mut changed, &LowerControlFlow);
        }
        if bad.contains(&OpKind::ReEig) || bad.contains(&OpKind::LogEig) {
            // A backend that doesn't even claim the f64 host-fallback for ReEig/
            // LogEig: lower f32 nodes to the Jacobi eigensolver (f64 nodes remain
            // and will surface as a clear legalize error — f64 SPD needs CPU).
            apply(&mut graph, &mut changed, &LowerSpectral);
        }
        if bad.contains(&OpKind::Scan) {
            // Backends without a native scan (HLO/codegen: TPU, QNN, Cerebras,
            // WebGL) get Op::Scan unrolled into inlined body replicas. Backends
            // that list `Scan` in their supported set keep it and host-fallback.
            apply(&mut graph, &mut changed, &LowerScan);
        }
        if bad.contains(&OpKind::ElementwiseRegion) {
            apply(&mut graph, &mut changed, &UnfuseElementwiseRegions::FOR_CPU);
        }
        if bad.contains(&OpKind::SoftmaxCrossEntropy)
            || bad.contains(&OpKind::SoftmaxCrossEntropyWithLogits)
            || bad.contains(&OpKind::SoftmaxCrossEntropyBackward)
        {
            apply(&mut graph, &mut changed, &LowerSoftmaxCrossEntropy);
        }
        #[cfg(feature = "training")]
        if needs_backward_decompose(&bad) {
            apply_fn(&mut graph, &mut changed, |g| {
                rlx_autodiff::decompose_backward_ops_except(g, supported)
            });
        }
        if bad.contains(&OpKind::ReluBackward)
            || bad.contains(&OpKind::ActivationBackward)
            || bad.contains(&OpKind::BatchNormInferenceBackwardInput)
            || bad.contains(&OpKind::BatchNormInferenceBackwardGamma)
            || bad.contains(&OpKind::BatchNormInferenceBackwardBeta)
        {
            apply(&mut graph, &mut changed, &LowerBackwardOps);
        }
        if bad.contains(&OpKind::Reduce)
            || graph.nodes().iter().any(|n| {
                matches!(&n.op, Op::Reduce { axes, .. } if {
                    let rank = graph.shape(n.inputs[0]).rank();
                    axes.len() > 1 || (rank > 0 && axes.as_slice() != [rank - 1])
                })
            })
        {
            apply(&mut graph, &mut changed, &LowerNonLastAxisReduce);
        }
        if needs_unfuse(&bad) {
            apply_fn(&mut graph, &mut changed, unfuse_fused_for_autodiff);
        }
        if bad.contains(&OpKind::GatedDeltaNet) {
            // `unfuse_fused_for_autodiff` keeps GDN fused unless asked (the
            // unrolled scan is ~32× slower where a kernel exists); a backend
            // with no kernel (WebGL) needs the expansion regardless.
            apply_fn(
                &mut graph,
                &mut changed,
                rlx_fusion::unfuse::unfuse_gated_delta_net_always,
            );
        }

        if !changed {
            break;
        }
    }
    graph
}

/// Legalize, rewriting unsupported ops first when possible.
pub fn legalize_or_rewrite_for_backend(
    graph: Graph,
    supported: &[OpKind],
) -> Result<Graph, Vec<(rlx_ir::NodeId, OpKind)>> {
    legalize_or_rewrite_for_backend_with_config(graph, supported, KernelDispatchConfig::default())
}

/// Legalize with explicit logical-kernel dispatch policy.
pub fn legalize_or_rewrite_for_backend_with_dispatch(
    graph: Graph,
    supported: &[OpKind],
    dispatch: KernelDispatchPolicy,
) -> Result<Graph, Vec<(rlx_ir::NodeId, OpKind)>> {
    legalize_or_rewrite_for_backend_with_config(
        graph,
        supported,
        KernelDispatchConfig::new(dispatch),
    )
}

/// Legalize with full [`KernelDispatchConfig`].
pub fn legalize_or_rewrite_for_backend_with_config(
    graph: Graph,
    supported: &[OpKind],
    config: KernelDispatchConfig,
) -> Result<Graph, Vec<(rlx_ir::NodeId, OpKind)>> {
    if supported.is_empty() {
        return Ok(graph);
    }
    let graph = rewrite_for_backend_with_config(graph, supported, config);
    legalize_for_backend(&graph, supported).map(|()| graph)
}

/// One `Op::Param` node per name: later nodes with the name (and the same shape) are
/// replaced by the first.
///
/// A param is bound by name (`set_param`), but each node got its own arena slot, so a
/// graph that declared the same weight twice — a builder reading it in several places —
/// had one slot filled and the others left zero, silently. Same-name params whose shapes
/// differ are left alone.
pub fn merge_duplicate_params(graph: Graph) -> Graph {
    let mut first: HashMap<&str, (NodeId, &Shape)> = HashMap::new();
    let mut dup: HashMap<NodeId, NodeId> = HashMap::new();
    for n in graph.nodes() {
        if let Op::Param { name } = &n.op {
            match first.get(name.as_str()) {
                Some(&(id, shape)) if *shape == n.shape => {
                    dup.insert(n.id, id);
                }
                Some(_) => {}
                None => {
                    first.insert(name, (n.id, &n.shape));
                }
            }
        }
    }
    if dup.is_empty() {
        return graph;
    }
    let mut out = Graph::new(&graph.name);
    let mut map: HashMap<NodeId, NodeId> = HashMap::new();
    for n in graph.nodes() {
        if let Some(keep) = dup.get(&n.id) {
            map.insert(n.id, map[keep]);
            continue;
        }
        let inputs: Vec<NodeId> = n.inputs.iter().map(|i| map[i]).collect();
        let id = out.add_node(n.op.clone(), inputs, n.shape.clone());
        let m = out.node_mut(id);
        m.name = n.name.clone();
        m.origin = n.origin.clone();
        map.insert(n.id, id);
    }
    let outputs: Vec<NodeId> = graph.outputs.iter().map(|o| map[o]).collect();
    out.set_outputs(outputs);
    out
}

/// Apply [`rewrite_for_backend_with_config`] inside every control-flow body the backend
/// runs (`Scan`, `While`, `If`, and the scan backward ops), recursively.
///
/// The passes only look at the outer graph's op kinds, so an op a backend has no kernel
/// for and gets by decomposition (`Clamp` → max/min, a strided `Slice` → narrow/gather, …)
/// used to reach the backend unlowered inside a body — on CPU, where a scan body is
/// compiled straight to thunks, it ran as nothing and read zeros.
fn rewrite_bodies(mut graph: Graph, supported: &[OpKind], config: &KernelDispatchConfig) -> Graph {
    // Recursive through `rewrite_for_backend_with_config`, which calls this first.
    let rw = |g: &mut Box<Graph>| {
        let inner = std::mem::replace(g.as_mut(), Graph::new(""));
        **g = rewrite_for_backend_with_config(inner, supported, *config);
    };
    for node in graph.nodes_mut() {
        match &mut node.op {
            Op::Scan { body, .. } => rw(body),
            Op::While { cond, body, .. } => {
                rw(cond);
                rw(body);
            }
            Op::If {
                then_branch,
                else_branch,
                ..
            } => {
                rw(then_branch);
                rw(else_branch);
            }
            Op::ScanBackward {
                body_vjp,
                forward_body,
                ..
            } => {
                rw(body_vjp);
                if let Some(f) = forward_body {
                    rw(f);
                }
            }
            Op::ScanBackwardXs {
                body_vjp,
                forward_body,
                ..
            } => {
                rw(body_vjp);
                if let Some(f) = forward_body {
                    rw(f);
                }
            }
            _ => {}
        }
    }
    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlx_ir::infer::GraphExt;
    use rlx_ir::*;

    #[test]
    fn lower_custom_op_decomposes_to_primitives_for_restricted_backend() {
        use rlx_ir::op::BinaryOp;
        use rlx_ir::{LowerContext, Node, NodeId, OpExtension, register_op};
        use std::sync::Arc;

        // A downstream-style custom op that opts into decomposition: `y = x + x`.
        struct DoubleOp;
        impl OpExtension for DoubleOp {
            fn name(&self) -> &str {
                "test_double_lower"
            }
            fn num_inputs(&self) -> usize {
                1
            }
            fn infer_shape(&self, inputs: &[&Shape], _: &[u8]) -> Shape {
                inputs[0].clone()
            }
            fn lower(&self, _node: &Node, ctx: &mut LowerContext) -> Option<NodeId> {
                let x = ctx.inputs[0];
                let shape = ctx.out.node(x).shape.clone();
                Some(
                    ctx.out
                        .add_node(Op::Binary(BinaryOp::Add), vec![x, x], shape),
                )
            }
        }
        register_op(Arc::new(DoubleOp));

        let f = DType::F32;
        let mut g = Graph::new("cust");
        let x = g.input("x", Shape::new(&[4], f));
        let y = g.custom_op("test_double_lower", vec![], vec![x]);
        g.set_outputs(vec![y]);

        // A restricted backend that does NOT claim `Custom` — before lowering the
        // graph is illegal for it; after, it decomposes to Input + Binary.
        let prims = &[OpKind::Input, OpKind::Binary];
        assert!(legalize_for_backend(&g, prims).is_err());

        let lowered = rewrite_for_backend(g, prims);
        assert!(
            legalize_for_backend(&lowered, prims).is_ok(),
            "custom op should legalize after lowering"
        );
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Custom { .. })),
            "the Op::Custom node must be gone"
        );
        assert!(
            lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Binary(BinaryOp::Add))),
            "expected the decomposed Add primitive"
        );
    }

    #[test]
    fn rewrite_lowers_ops_inside_scan_bodies() {
        let f = DType::F32;
        let mut body = Graph::new("body");
        let carry = body.input("carry", Shape::new(&[4], f));
        let x = body.input("x", Shape::new(&[4], f));
        let y = body.clamp_(x, -1.0, 2.0);
        let y = body.add(carry, y);
        body.set_outputs(vec![y]);
        let mut g = Graph::new("outer");
        let init = g.param("init", Shape::new(&[4], f));
        let xs = g.input("xs", Shape::new(&[3, 4], f));
        let s = g.add_node(
            Op::Scan {
                body: Box::new(body),
                length: 3,
                save_trajectory: false,
                num_bcast: 0,
                num_xs: 1,
                num_checkpoints: 0,
            },
            vec![init, xs],
            Shape::new(&[4], f),
        );
        g.set_outputs(vec![s]);
        let supported = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::Constant,
            OpKind::Binary,
            OpKind::Scan,
        ];
        let out = legalize_or_rewrite_for_backend(g, supported).expect("legal");
        let Op::Scan { body, .. } = &out.node(out.outputs[0]).op else {
            panic!("scan gone")
        };
        assert!(
            !body
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::Clamp { .. })),
            "the body's Clamp must be lowered"
        );
        let inputs: Vec<String> = body
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                Op::Input { name } => Some(name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(inputs, ["carry", "x"], "body inputs keep their order");
    }

    #[test]
    fn rewrite_lowers_sce_for_cuda_primitives() {
        let f = DType::F32;
        let mut g = Graph::new("sce");
        let logits = g.input("logits", Shape::new(&[4, 4], f));
        let labels = g.input("labels", Shape::new(&[4], f));
        let loss = g.softmax_cross_entropy_with_logits(logits, labels);
        g.set_outputs(vec![loss]);

        let cuda_like = &[
            OpKind::Input,
            OpKind::Constant,
            OpKind::Reduce,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Activation,
            OpKind::Reshape,
            OpKind::Compare,
            OpKind::Where,
            OpKind::Concat,
            OpKind::Softmax,
        ];
        assert!(legalize_for_backend(&g, cuda_like).is_err());
        let lowered = rewrite_for_backend(g, cuda_like);
        assert!(legalize_for_backend(&lowered, cuda_like).is_ok());
    }

    #[test]
    fn unfuses_fused_matmul_for_minimal_cpu_set() {
        let f = DType::F32;
        let mut g = Graph::new("fused");
        let x = g.input("x", Shape::new(&[2, 8], f));
        let w = g.param("w", Shape::new(&[8, 4], f));
        let b = g.param("b", Shape::new(&[4], f));
        let out = g.fused_matmul_bias_act(x, w, b, None, Shape::new(&[2, 4], f));
        g.set_outputs(vec![out]);

        let supported = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::MatMul,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Activation,
        ];
        assert!(legalize_for_backend(&g, supported).is_err());

        let rewritten = rewrite_for_backend(g, supported);
        assert!(legalize_for_backend(&rewritten, supported).is_ok());
        assert!(rewritten.nodes().iter().any(|n| matches!(n.op, Op::MatMul)));
        assert!(
            rewritten
                .nodes()
                .iter()
                .all(|n| !matches!(n.op, Op::FusedMatMulBiasAct { .. }))
        );
    }

    #[test]
    fn rewrite_lowers_group_norm_for_minimal_set() {
        let f = DType::F32;
        let mut g = Graph::new("gn");
        let x = g.input("x", Shape::new(&[1, 4, 2, 2], f));
        let gamma = g.param("g", Shape::new(&[4], f));
        let beta = g.param("b", Shape::new(&[4], f));
        let out = g.add_node(
            Op::GroupNorm {
                num_groups: 2,
                eps: 1e-6,
            },
            vec![x, gamma, beta],
            Shape::new(&[1, 4, 2, 2], f),
        );
        g.set_outputs(vec![out]);

        let supported = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::Constant,
            OpKind::Reshape,
            OpKind::Reduce,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Activation,
            OpKind::Concat,
        ];
        let rewritten = rewrite_for_backend(g, supported);
        assert!(legalize_for_backend(&rewritten, supported).is_ok());
        assert!(
            !rewritten
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GroupNorm { .. }))
        );
    }

    #[test]
    fn rewrite_lowers_relu_backward_for_metal_primitives() {
        use rlx_ir::{DType, Graph, Shape};

        let f = DType::F32;
        let mut g = Graph::new("rb");
        let x = g.input("x", Shape::new(&[4], f));
        let dy = g.input("dy", Shape::new(&[4], f));
        let dx = g.relu_backward(x, dy);
        g.set_outputs(vec![dx]);

        let metal_supported = &[
            OpKind::Input,
            OpKind::Constant,
            OpKind::Expand,
            OpKind::Compare,
            OpKind::Where,
            OpKind::Binary,
            OpKind::Activation,
        ];
        assert!(legalize_for_backend(&g, metal_supported).is_err());
        let lowered = rewrite_for_backend(g, metal_supported);
        assert!(legalize_for_backend(&lowered, metal_supported).is_ok());
    }

    #[test]
    fn legalize_or_rewrite_returns_graph_on_success() {
        let g = {
            let f = DType::F32;
            let mut g = Graph::new("ok");
            let x = g.input("x", Shape::new(&[2], f));
            let y = g.input("y", Shape::new(&[2], f));
            let s = g.add(x, y);
            g.set_outputs(vec![s]);
            g
        };
        let supported = &[OpKind::Input, OpKind::Binary];
        let out = legalize_or_rewrite_for_backend(g, supported).expect("legal");
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn logical_kernel_lowers_gaussian_splat_when_not_supported() {
        use rlx_ir::ops::splat::{GaussianSplatInputs, GaussianSplatRenderParams};

        let f = DType::F32;
        let mut g = Graph::new("splat");
        let n = 2usize;
        let positions = g.input("pos", Shape::new(&[n * 3], f));
        let scales = g.input("sc", Shape::new(&[n * 3], f));
        let rotations = g.input("rot", Shape::new(&[n * 4], f));
        let opacities = g.input("op", Shape::new(&[n], f));
        let colors = g.input("col", Shape::new(&[n * 3], f));
        let sh = g.input("sh", Shape::new(&[n * 3], f));
        let meta = g.input("meta", Shape::new(&[23], f));
        let out = g.gaussian_splat_render(
            GaussianSplatInputs {
                positions,
                scales,
                rotations,
                opacities,
                colors,
                sh_coeffs: sh,
                meta,
            },
            GaussianSplatRenderParams {
                width: 4,
                height: 4,
                ..Default::default()
            },
        );
        g.set_outputs(vec![out]);

        let primitive = &[
            OpKind::Input,
            OpKind::Param,
            OpKind::Constant,
            OpKind::Reshape,
            OpKind::Reduce,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Concat,
        ];
        let rewritten = rewrite_for_backend_with_config(
            g,
            primitive,
            KernelDispatchConfig::new(KernelDispatchPolicy::PreferNative),
        );
        assert!(legalize_for_backend(&rewritten, primitive).is_ok());
        assert!(
            !rewritten
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GaussianSplatRender { .. }))
        );
    }

    #[test]
    fn logical_kernel_lowers_gaussian_splat_backward_when_not_supported() {
        use rlx_ir::ops::splat::{
            GaussianSplatBackwardParams, GaussianSplatInputs, GaussianSplatRenderParams,
        };

        let f = DType::F32;
        let mut g = Graph::new("splat_bwd");
        let n = 2usize;
        let positions = g.input("pos", Shape::new(&[n * 3], f));
        let scales = g.input("sc", Shape::new(&[n * 3], f));
        let rotations = g.input("rot", Shape::new(&[n * 4], f));
        let opacities = g.input("op", Shape::new(&[n], f));
        let colors = g.input("col", Shape::new(&[n * 3], f));
        let sh = g.input("sh", Shape::new(&[n * 3], f));
        let meta = g.input("meta", Shape::new(&[23], f));
        let d_loss = g.input("dloss", Shape::new(&[16 * 4], f));
        let inputs = GaussianSplatInputs {
            positions,
            scales,
            rotations,
            opacities,
            colors,
            sh_coeffs: sh,
            meta,
        };
        let bwd = GaussianSplatBackwardParams {
            render: GaussianSplatRenderParams {
                width: 4,
                height: 4,
                ..Default::default()
            },
            ..Default::default()
        };
        let packed = g.gaussian_splat_render_backward(inputs, d_loss, bwd);
        g.set_outputs(vec![packed]);

        let primitive = &[
            OpKind::Input,
            OpKind::Constant,
            OpKind::Reshape,
            OpKind::Reduce,
            OpKind::Binary,
            OpKind::Expand,
            OpKind::Concat,
            OpKind::Narrow,
        ];
        let rewritten = rewrite_for_backend_with_config(
            g,
            primitive,
            KernelDispatchConfig::new(KernelDispatchPolicy::PreferNative),
        );
        assert!(legalize_for_backend(&rewritten, primitive).is_ok());
        assert!(
            !rewritten
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GaussianSplatRenderBackward { .. }))
        );
    }

    #[test]
    fn force_common_kinds_overrides_full_supported_set() {
        use rlx_ir::ops::splat::{GaussianSplatInputs, GaussianSplatRenderParams};

        let f = DType::F32;
        let mut g = Graph::new("force_common");
        let n = 1usize;
        let positions = g.input("pos", Shape::new(&[n * 3], f));
        let scales = g.input("sc", Shape::new(&[n * 3], f));
        let rotations = g.input("rot", Shape::new(&[n * 4], f));
        let opacities = g.input("op", Shape::new(&[n], f));
        let colors = g.input("col", Shape::new(&[n * 3], f));
        let sh = g.input("sh", Shape::new(&[n * 3], f));
        let meta = g.input("meta", Shape::new(&[23], f));
        let out = g.gaussian_splat_render(
            GaussianSplatInputs {
                positions,
                scales,
                rotations,
                opacities,
                colors,
                sh_coeffs: sh,
                meta,
            },
            GaussianSplatRenderParams {
                width: 2,
                height: 2,
                ..Default::default()
            },
        );
        g.set_outputs(vec![out]);

        let full = &[
            OpKind::GaussianSplatRender,
            OpKind::Input,
            OpKind::Reshape,
            OpKind::Reduce,
        ];
        let config = KernelDispatchConfig {
            policy: KernelDispatchPolicy::PreferNative,
            force_common_kinds: &[OpKind::GaussianSplatRender],
            force_native_kinds: &[],
        };
        let rewritten = rewrite_for_backend_with_config(g, full, config);
        assert!(
            !rewritten
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GaussianSplatRender { .. }))
        );
    }

    #[test]
    fn compile_pipeline_lowers_splat_with_force_common_kinds() {
        use crate::compiler::CompilePipeline;
        use crate::fusion_pipeline::FusionTarget;
        use rlx_ir::logical_kernel::{KernelDispatchConfig, KernelDispatchPolicy};
        use rlx_ir::ops::splat::{GaussianSplatInputs, GaussianSplatRenderParams};
        use rlx_ir::{Graph, MirModule};

        let f = DType::F32;
        let mut g = Graph::new("pipe");
        let n = 2usize;
        let positions = g.input("pos", Shape::new(&[n * 3], f));
        let scales = g.input("sc", Shape::new(&[n * 3], f));
        let rotations = g.input("rot", Shape::new(&[n * 4], f));
        let opacities = g.input("op", Shape::new(&[n], f));
        let colors = g.input("col", Shape::new(&[n * 3], f));
        let sh = g.input("sh", Shape::new(&[n * 3], f));
        let meta = g.input("meta", Shape::new(&[23], f));
        let out = g.gaussian_splat_render(
            GaussianSplatInputs {
                positions,
                scales,
                rotations,
                opacities,
                colors,
                sh_coeffs: sh,
                meta,
            },
            GaussianSplatRenderParams {
                width: 4,
                height: 4,
                ..Default::default()
            },
        );
        g.set_outputs(vec![out]);

        let mut pipe = CompilePipeline::new(FusionTarget::Cpu);
        pipe.kernel_dispatch = KernelDispatchConfig {
            policy: KernelDispatchPolicy::PreferNative,
            force_common_kinds: &[OpKind::GaussianSplatRender],
            force_native_kinds: &[],
        };
        let config = KernelDispatchConfig {
            policy: KernelDispatchPolicy::PreferNative,
            force_common_kinds: &[OpKind::GaussianSplatRender],
            force_native_kinds: &[],
        };
        let lowered = rewrite_for_backend_with_config(g.clone(), &[], config);
        assert!(
            !lowered
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GaussianSplatRender { .. })),
            "empty supported + force_common: {:?}",
            lowered
                .nodes()
                .iter()
                .map(|n| format!("{:?}", n.op.kind()))
                .collect::<Vec<_>>()
        );
        let lowered_full = rewrite_for_backend_with_config(
            g,
            &[
                OpKind::GaussianSplatRender,
                OpKind::Input,
                OpKind::Reshape,
                OpKind::Reduce,
            ],
            config,
        );
        assert!(
            !lowered_full
                .nodes()
                .iter()
                .any(|n| matches!(n.op, Op::GaussianSplatRender { .. }))
        );

        let (mir, _) = pipe.optimize_with_report(MirModule::from_graph(lowered));
        assert!(!mir.as_graph().nodes().iter().any(|n| {
            matches!(
                n.op,
                Op::GaussianSplatRender { .. } | Op::GaussianSplatRenderBackward { .. }
            )
        }));
    }
}
