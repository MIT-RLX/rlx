// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `MlxExecutable` — the per-graph runtime that lower.rs feeds.
//!
//! We keep the compiled graph + a name→f32 map of params/inputs.
//! Every `run()` rebuilds the MLX-side graph fresh (see lower.rs for
//! why). Mode (Eager vs Lazy) is set at compile time via
//! `MlxExecutable::compile_with_mode`.

use std::collections::HashMap;
use std::sync::Arc;

use rlx_ir::{DType, Graph, NodeId, Op};

use crate::array::{Array, MlxError, synchronize};
use crate::compiled::CompiledFn;
use crate::lower::{self, LeafKey, MlxMode};

pub struct MlxExecutable {
    graph: Graph,
    mode: MlxMode,
    params: HashMap<String, Vec<f32>>,
    /// Persistent inputs (handles) — survive across run() calls and
    /// act as defaults when run() is called without an explicit input
    /// of the same name. `Arc` so each run can borrow them without a deep copy.
    handles: HashMap<String, Arc<[f32]>>,
    /// GPU-resident inputs — reused across `run()` without host upload.
    gpu_handles: HashMap<String, Array>,
    /// Device-resident param arrays, materialized once and reused across
    /// `run()` (compiled path) so multi-GB weights aren't rebuilt from the host
    /// `params` map on every call. Invalidated per-name on
    /// `set_param`/`set_param_typed`/`copy_params_from`.
    gpu_params: HashMap<String, Array>,
    /// Device-resident constant arrays (`Op::Constant`), materialized once and
    /// reused across `run_compiled` calls so large autodiff constant tensors are
    /// not re-decoded from bytes and re-uploaded every step.
    gpu_constants: HashMap<NodeId, Array>,
    /// After each `run`, copy `outputs[idx]` into the named GPU handle.
    gpu_handle_feeds: HashMap<String, usize>,
    /// Row feeds for resident KV: [`feed_kv_row`] copies one output row into the handle.
    kv_row_feeds: HashMap<String, usize>,
    /// Last run outputs — used by [`feed_kv_row`] before readback.
    last_outputs: Vec<Array>,
    /// (byte_offset, num_elements) per output. Slots are ordered to
    /// match `graph.outputs`. Filled at compile time from output
    /// shapes; the offsets are stable across `run_slots` calls so the
    /// caller can `arena_ptr().add(offset)` once.
    output_slots: Vec<(usize, usize)>,
    /// Synthesized arena that backs `arena_ptr()` for the slot path.
    /// Outputs are copied into this buffer at the end of `run_slots`.
    arena: Vec<u8>,
    output_names: Vec<NodeId>,
    /// Names of inputs in the order `run_slots` expects them.
    /// Captured at compile time so we can dispatch positional inputs
    /// to the right name without a per-call lookup.
    input_names: Vec<String>,
    /// In-flight outputs from `commit_no_wait`. Held until
    /// `sync_pending` to keep the array refs alive across the async
    /// eval and let later code force their materialization on demand.
    pending: Vec<Array>,
    /// Lazily-built compiled function for `MlxMode::Compiled`. We
    /// can't construct it at compile_with_mode time because the
    /// graph would be moved into both the CompiledFn (for replay)
    /// and the executable's metadata fields. Built on first run().
    compiled: Option<CompiledFn>,
    /// Typed parameters keyed by name — stored separately from
    /// `params` so callers can mix the f32 set_param API with the
    /// typed set_param_typed API without conflicts.
    params_typed: HashMap<String, (Vec<u8>, DType)>,
    /// Params resident only in `gpu_params` (host bytes dropped by
    /// `share_params_from` or the `release-host-params` feature), with the
    /// host layout they had. Read back by [`Self::restore_host_params`] before
    /// any path that builds leaves from the host maps.
    released: HashMap<String, ParamLayout>,
    /// Content fingerprints of bound params, memoized on first use by the
    /// name-keyed weight caches in lowering. Every setter drops the entry.
    param_fps: crate::lower::ParamFingerprints,
    /// Typed inputs from `run_typed` calls (transient: filled per
    /// call, not persistent like handles). Kept on the executable
    /// just so the compiled-mode code path can read it.
    inputs_typed: HashMap<String, (Vec<u8>, DType)>,
    /// Output dtypes captured at compile time so `run_typed` can
    /// report the correct dtype for each output without a separate
    /// FFI call.
    output_dtypes: Vec<DType>,
    /// PLAN L1 active-extent hint (`Some((actual, upper))`). When set
    /// AND the graph is in `lower::is_safe_for_active_extent`'s safe
    /// set, lowering slices each input leaf along axis 0 from `upper`
    /// to `actual` before composition; MLX's lazy eval propagates the
    /// smaller shapes through the rest of the trace. Falls back to the
    /// full extent when unset OR the graph contains an unsafe op (e.g.
    /// `Reshape`/`Expand` with a hardcoded `upper` dim, axis-0
    /// `Reduce`/`Cumsum`/`Concat`/`Narrow`).
    active_extent: Option<(usize, usize)>,
    /// Set once `CompiledFn::compile` refuses the graph (host-eval op
    /// detected). Subsequent `run` calls take the Lazy path instead of
    /// re-attempting compile every step.
    compile_disabled: Option<String>,
    /// Largest graph (in nodes) run as Compiled; `None` = no limit. Starts
    /// at the process default ([`compile_max_nodes_from_env`]); a caller
    /// that knows its graph compiles quickly lifts it with
    /// [`Self::set_compile_max_nodes`].
    compile_max_nodes: Option<usize>,
    /// Runtime-mutable RNG policy for in-graph random ops.
    rng: std::sync::Arc<std::sync::RwLock<rlx_ir::RngOptions>>,
}

/// Host layout of a bound param: element count for the f32 map (`dtype`
/// `None`) or byte count for the typed map. Two executables can share a
/// param only when the layouts are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParamLayout {
    len: usize,
    dtype: Option<DType>,
}

// RLX_MLX_PROFILE: when set, dump the per-op-kind wall-time breakdown once,
// when the (typically sole) executable is dropped at the end of the run.
impl Drop for MlxExecutable {
    fn drop(&mut self) {
        static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if rlx_ir::env::var_os("RLX_MLX_PROFILE").is_some()
            && !REPORTED.swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            crate::lower::mlx_profile_report();
        }
    }
}

/// Widen host bytes to the dtype the graph declares for that leaf.
///
/// `prepare_f32_exec_graph` rewrites low-precision leaves to F32, so a caller
/// handing over the dtype it actually holds (ONNX-f16 weights, a BF16
/// checkpoint) would otherwise mismatch the rewritten graph. Widening at the
/// boundary keeps `set_param_typed` / `run_typed` callers from having to track
/// which leaves MLX rewrote.
///
/// Returns the bytes unchanged when no widening applies, so a genuine
/// mismatch still reaches the leaf builder's dtype check and errors there.
fn widen_host_bytes_to_graph_dtype(data: &[u8], dt: DType, graph_dt: DType) -> (Vec<u8>, DType) {
    match (dt, graph_dt) {
        (DType::F16, DType::F32) => {
            let f: Vec<f32> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            (f.iter().flat_map(|v| v.to_le_bytes()).collect(), DType::F32)
        }
        (DType::BF16, DType::F32) => {
            let f: Vec<f32> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            (f.iter().flat_map(|v| v.to_le_bytes()).collect(), DType::F32)
        }
        // Metal/CPU widen I64 activations to F32; MLX graphs after
        // prepare_f32 may still declare I64 inputs while some leaves
        // were rewritten — also accept I64/I32 host bytes for F32 slots.
        (DType::I64, DType::F32) => {
            let f: Vec<f32> = data
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as f32)
                .collect();
            (f.iter().flat_map(|v| v.to_le_bytes()).collect(), DType::F32)
        }
        (DType::I32, DType::F32) => {
            let f: Vec<f32> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect();
            (f.iter().flat_map(|v| v.to_le_bytes()).collect(), DType::F32)
        }
        _ => (data.to_vec(), dt),
    }
}

impl MlxExecutable {
    fn current_rng(&self) -> rlx_ir::RngOptions {
        *self.rng.read().expect("rng lock")
    }

    /// Override RNG policy for in-graph random ops without recompiling.
    pub fn set_rng(&mut self, rng: rlx_ir::RngOptions) {
        *self.rng.write().expect("rng lock") = rng;
    }

    /// Current RNG compile/execute policy.
    pub fn rng(&self) -> rlx_ir::RngOptions {
        self.current_rng()
    }
}

impl MlxExecutable {
    pub fn compile(graph: Graph) -> Self {
        Self::compile_with_mode(graph, mode_from_env())
    }

    pub fn compile_with_mode(graph: Graph, mode: MlxMode) -> Self {
        Self::compile_from_fused(graph, mode)
    }

    /// Compile a graph that already went through the fusion pipeline
    /// (e.g. from [`rlx_ir::LirModule`]). Does not re-run fusion passes.
    pub fn compile_from_fused(graph: Graph, mode: MlxMode) -> Self {
        Self::compile_from_fused_with_rng(graph, mode, rlx_ir::RngOptions::default())
    }

    pub fn compile_from_fused_with_rng(
        graph: Graph,
        mode: MlxMode,
        rng: rlx_ir::RngOptions,
    ) -> Self {
        crate::array::apply_cache_limit_from_env();
        // MLX's attention reshapes K / V to `num_heads` heads: repeat shared
        // ones first.
        let graph = {
            use rlx_opt::pass::Pass as _;
            let graph = rlx_opt::rlx_fusion::expand_shared_kv::ExpandSharedKvHeads.run(graph);
            // MLX's fused SDPA has no logit soft-cap: attention that carries
            // one (Gemma 2) runs as matmul / tanh / softmax instead.
            rlx_opt::rlx_fusion::lower_attention::LowerSoftcappedAttention.run(graph)
        };
        let output_names = graph.outputs.clone();

        // Pre-resolve output slot layout. We pack outputs end-to-end
        // in the synthetic arena; offsets are bumped by element-size
        // (always 4 here — slot path is f32-typed since the trait
        // method returns Vec<u8>-as-f32 via arena_ptr).
        let mut output_slots: Vec<(usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        for &out_id in &output_names {
            let shape = &graph.node(out_id).shape;
            let elems = shape.num_elements().unwrap_or(0);
            output_slots.push((cursor, elems));
            cursor += elems * 4; // f32 bytes
        }
        let arena = vec![0u8; cursor];

        // Capture input names in declaration order so run_slots can
        // map positional inputs to the right name without per-call
        // bookkeeping.
        let mut input_names = Vec::new();
        for node in graph.nodes() {
            if let rlx_ir::Op::Input { name } = &node.op {
                input_names.push(name.clone());
            }
        }

        // Capture output dtypes at compile time so run_typed can
        // report them without a per-call FFI roundtrip.
        let output_dtypes: Vec<DType> = output_names
            .iter()
            .map(|&id| graph.node(id).shape.dtype())
            .collect();

        Self {
            graph,
            mode,
            params: HashMap::new(),
            handles: HashMap::new(),
            gpu_handles: HashMap::new(),
            gpu_params: HashMap::new(),
            gpu_constants: HashMap::new(),
            gpu_handle_feeds: HashMap::new(),
            kv_row_feeds: HashMap::new(),
            last_outputs: Vec::new(),
            output_slots,
            arena,
            output_names,
            input_names,
            pending: Vec::new(),
            compiled: None,
            params_typed: HashMap::new(),
            released: HashMap::new(),
            param_fps: Default::default(),
            inputs_typed: HashMap::new(),
            output_dtypes,
            active_extent: None,
            compile_disabled: None,
            compile_max_nodes: compile_max_nodes_from_env(),
            rng: std::sync::Arc::new(std::sync::RwLock::new(rng)),
        }
    }

    /// PLAN L1 — hint the next `run` to compute only the first `actual`
    /// rows along the bucket (outermost) axis (out of `upper`, the
    /// compile extent). Honored when every Op in the graph passes
    /// `lower::is_safe_for_active_extent`; otherwise the lowering path
    /// silently falls back to the full extent. Pass `None` to clear.
    pub fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.active_extent = extent;
    }

    /// Eagerly build the compiled fn (otherwise it's lazy on first
    /// run). Useful when callers want to pay the trace cost up front.
    /// No-op for non-Compiled modes.
    pub fn warm_compile(&mut self) -> Result<(), MlxError> {
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        self.maybe_disable_compile_for_graph_size();
        if self.mode != MlxMode::Compiled
            || self.compiled.is_some()
            || self.compile_disabled.is_some()
        {
            return Ok(());
        }
        match CompiledFn::compile(self.graph.clone()) {
            Ok(c) => {
                self.compiled = Some(c);
                Ok(())
            }
            Err(e) => {
                self.note_compile_disabled(e.to_string());
                Ok(())
            }
        }
    }

    /// Override the node limit above which this graph runs Lazy instead of
    /// Compiled: `None` = no limit. Call before the first run or
    /// [`Self::warm_compile`]; a graph already moved to Lazy stays there.
    pub fn set_compile_max_nodes(&mut self, limit: Option<usize>) {
        self.compile_max_nodes = limit;
    }

    /// Skip `mlx::compile` for oversized graphs. First `invoke` runs
    /// `compile_simplify`, which has hung on large TTS/vocoder IR (the
    /// Kokoro decoder, ~2400 nodes, before it gained a host-evaluated op
    /// that keeps it Lazy anyway). Lazy finishes in seconds.
    fn maybe_disable_compile_for_graph_size(&mut self) {
        if self.mode != MlxMode::Compiled || self.compile_disabled.is_some() {
            return;
        }
        let Some(limit) = self.compile_max_nodes else {
            return;
        };
        let n = self.graph.nodes().len();
        if n > limit {
            self.note_compile_disabled(format!(
                "graph has {n} nodes (limit {limit}); mlx::compile_simplify is unbounded on \
                 large TTS/vocoder graphs — set RLX_MLX_COMPILE_MAX_NODES=0 to force Compiled"
            ));
        }
    }

    /// True if this executable has fallen back from Compiled → Lazy
    /// because the graph contains a host-eval op.
    pub fn compile_disabled_reason(&self) -> Option<&str> {
        self.compile_disabled.as_deref()
    }

    fn note_compile_disabled(&mut self, reason: String) {
        // Warn at most once per distinct reason per process. Many models build
        // several executables that share the same host-eval op (e.g. one deform
        // module per encoder layer), so a per-executable warning floods the log
        // with identical lines. The fallback itself is correctness-neutral —
        // Lazy mode runs the host-eval op fine; it only forgoes compile-trace
        // caching, which mainly benefits repeated-decode loops, not one-shot
        // graphs. Set `RLX_MLX_WARN_LAZY=all` to restore per-executable warnings.
        if self.compile_disabled.is_none() {
            use std::collections::HashSet;
            use std::sync::{Mutex, OnceLock};
            static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
            let warn_all = rlx_ir::env::var("RLX_MLX_WARN_LAZY")
                .map(|v| v.eq_ignore_ascii_case("all"))
                .unwrap_or(false);
            let first = {
                let mut seen = SEEN
                    .get_or_init(|| Mutex::new(HashSet::new()))
                    .lock()
                    .unwrap();
                seen.insert(reason.clone())
            };
            if warn_all || first {
                eprintln!(
                    "rlx-mlx: falling back to MlxMode::Lazy — compile mode unsupported for this \
                     graph: {reason}"
                );
            }
        }
        self.compile_disabled = Some(reason);
    }

    fn use_compiled(&self) -> bool {
        // `active_extent` is a per-call shape hint for Lazy lowering
        // (PLAN L1 bucket trimming); the compiled trace is built once
        // at a fixed shape, so honoring it requires Lazy.
        self.mode == MlxMode::Compiled
            && self.compile_disabled.is_none()
            && self.active_extent.is_none()
    }

    pub fn set_param(&mut self, name: &str, data: &[f32]) {
        // A param the graph declares F16 / BF16 (a weight under a half
        // `WeightStorage`) is kept at that width: holding the f32 values here
        // as well would cost 4 B/elem on top of the 2-B array MLX builds.
        let graph_dt = self
            .graph
            .nodes()
            .iter()
            .find(|n| matches!(&n.op, Op::Param { name: nme } if nme == name))
            .map(|n| n.shape.dtype());
        if let Some(dt @ (DType::F16 | DType::BF16)) = graph_dt {
            let bytes: Vec<u8> = if dt == DType::F16 {
                data.iter()
                    .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                    .collect()
            } else {
                data.iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                    .collect()
            };
            self.params.remove(name);
            self.params_typed.insert(name.to_string(), (bytes, dt));
            self.gpu_params.remove(name);
            self.released.remove(name);
            self.forget_param_fp(name);
            return;
        }
        // Mutate the existing Vec in place when possible so the
        // backing buffer's address stays stable across calls. This
        // lets `build_leaf_for` construct a zero-copy MLX Array view
        // over the persistent buffer instead of copying through MLX's
        // float-iterator constructor on every step. Realloc only on
        // first set (or if the caller hands us a different length).
        match self.params.get_mut(name) {
            Some(existing) if existing.len() == data.len() => {
                existing.copy_from_slice(data);
            }
            _ => {
                self.params.insert(name.to_string(), data.to_vec());
            }
        }
        // Drop any typed override so subsequent runs see the f32 data.
        self.params_typed.remove(name);
        // Invalidate the device-resident cache so the new data is re-materialized.
        self.gpu_params.remove(name);
        self.released.remove(name);
        self.forget_param_fp(name);
    }

    /// Bind a parameter from raw bytes in the given dtype. No f32
    /// widen/narrow round-trip — the bytes feed straight into
    /// Array::from_bytes during lowering.
    pub fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: DType) {
        // Widen to the dtype the graph declares, exactly as `run_typed` already
        // does for typed INPUTS. The two channels disagreed: a BF16 param
        // against a graph `prepare_f32_exec_graph` had rewritten to F32 reached
        // the leaf builder's dtype check and was rejected outright, while the
        // identical bytes through the untyped `set_param` path converted fine.
        // A `low_precision` corpus family (`bf16_mlp`) found it.
        let graph_dt = self
            .graph
            .nodes()
            .iter()
            .find(|n| matches!(&n.op, Op::Param { name: nme } if nme == name))
            .map(|n| n.shape.dtype())
            .unwrap_or(dtype);
        let (bytes, stored_dt) = widen_host_bytes_to_graph_dtype(data, dtype, graph_dt);
        self.params_typed
            .insert(name.to_string(), (bytes, stored_dt));
        // Drop any f32 override so subsequent runs see the typed data.
        self.params.remove(name);
        self.gpu_params.remove(name);
        self.released.remove(name);
        self.forget_param_fp(name);
    }

    fn forget_param_fp(&self, name: &str) {
        if let Ok(mut m) = self.param_fps.lock() {
            m.remove(name);
        }
    }

    /// Bytes of param data held on the host (f32 and typed maps). Released
    /// params live only on device and are not counted.
    pub fn host_param_bytes(&self) -> usize {
        let typed: usize = self.params_typed.values().map(|(b, _)| b.len()).sum();
        let f32s: usize = self.params.values().map(|d| d.len() * 4).sum();
        typed + f32s
    }

    /// Host layout of `name`, whether its bytes are held or released.
    fn param_layout(&self, name: &str) -> Option<ParamLayout> {
        if let Some((bytes, dt)) = self.params_typed.get(name) {
            return Some(ParamLayout {
                len: bytes.len(),
                dtype: Some(*dt),
            });
        }
        if let Some(data) = self.params.get(name) {
            return Some(ParamLayout {
                len: data.len(),
                dtype: None,
            });
        }
        self.released.get(name).copied()
    }

    /// Every bound param with its host layout, held or released.
    fn param_layouts(&self) -> impl Iterator<Item = (&String, ParamLayout)> {
        let typed = self.params_typed.iter().map(|(n, (b, dt))| {
            (
                n,
                ParamLayout {
                    len: b.len(),
                    dtype: Some(*dt),
                },
            )
        });
        let f32s = self.params.iter().map(|(n, d)| {
            (
                n,
                ParamLayout {
                    len: d.len(),
                    dtype: None,
                },
            )
        });
        typed
            .chain(f32s)
            .chain(self.released.iter().map(|(n, l)| (n, *l)))
    }

    /// Drop the host copy of a param that is now resident in `gpu_params`
    /// (`release-host-params`). Skipped when the device array is not a plain
    /// same-size copy of the host bytes: a `RLX_MLX_PARAM_VIEW` view aliases
    /// the host `Vec`, a broadcast leaf has a different element count, and
    /// complex leaves are rebuilt by dedicated decoders.
    #[cfg(feature = "release-host-params")]
    fn release_host_param(&mut self, name: &str, id: NodeId) {
        let shape = &self.graph.node(id).shape;
        let Some(numel) = shape.num_elements() else {
            return;
        };
        let dt = shape.dtype();
        if matches!(dt, DType::C64 | DType::C128) {
            return;
        }
        let layout = match self.param_layout(name) {
            Some(l @ ParamLayout { dtype: None, len }) => {
                if len != numel || rlx_ir::env::var("RLX_MLX_PARAM_VIEW").as_deref() == Some("1") {
                    return;
                }
                l
            }
            Some(
                l @ ParamLayout {
                    dtype: Some(pdt),
                    len,
                },
            ) => {
                if pdt != dt || len != numel * dt.size_bytes() {
                    return;
                }
                l
            }
            None => return,
        };
        self.params.remove(name);
        self.params_typed.remove(name);
        self.released.insert(name.to_string(), layout);
    }

    /// Read released params back from `gpu_params` into the host maps. Every
    /// path that builds param leaves from the host maps (Lazy, eager, and the
    /// compiled path's fallback) calls this first. No-op when nothing was
    /// released.
    fn restore_host_params(&mut self) -> Result<(), MlxError> {
        if self.released.is_empty() {
            return Ok(());
        }
        let names: Vec<String> = self.released.keys().cloned().collect();
        for name in names {
            let layout = self.released[&name];
            let arr = self.gpu_params.get(&name).ok_or_else(|| {
                MlxError(format!(
                    "param '{name}': host bytes released but no device copy"
                ))
            })?;
            match layout.dtype {
                Some(dt) => {
                    let mut bytes = arr.to_bytes()?;
                    if bytes.len() != layout.len {
                        return Err(MlxError(format!(
                            "param '{name}': read back {} bytes, expected {}",
                            bytes.len(),
                            layout.len
                        )));
                    }
                    // `to_bytes` over-allocates for the widest dtype.
                    bytes.shrink_to_fit();
                    self.params_typed.insert(name.clone(), (bytes, dt));
                }
                None => {
                    self.params.insert(name.clone(), arr.to_f32()?);
                }
            }
            self.released.remove(&name);
        }
        Ok(())
    }

    /// Share another executable's device-resident weights instead of uploading
    /// our own.
    ///
    /// MLX arrays are refcounted, so handing over cloned handles costs a
    /// refcount bump and leaves one device buffer backing both graphs. That
    /// matters because a transformer keeps several graphs alive at once — a
    /// prefill graph per prompt length, a decode graph per KV bucket — and each
    /// would otherwise hold a full private copy of the weights, host and device.
    ///
    /// Only valid when both graphs expect the same parameters: same names, same
    /// byte lengths, same dtypes. Returns false otherwise, and the caller must
    /// bind normally.
    pub fn share_params_from(&mut self, other: &Self) -> bool {
        if other.gpu_params.is_empty() {
            return false; // nothing materialized yet — nothing to share
        }
        // The source must already cover every param this graph needs, in the
        // same layout. Comparing layouts (held or released on either side)
        // catches a shape or dtype mismatch before we alias a buffer of the
        // wrong size.
        let layouts: Vec<(String, ParamLayout)> =
            self.param_layouts().map(|(n, l)| (n.clone(), l)).collect();
        for (name, layout) in &layouts {
            if other.param_layout(name) != Some(*layout) {
                return false;
            }
        }
        let mut shared: HashMap<String, Array> = HashMap::with_capacity(other.gpu_params.len());
        for (name, arr) in &other.gpu_params {
            match arr.clone_handle() {
                Ok(h) => {
                    shared.insert(name.clone(), h);
                }
                // Partial sharing would leave some params aliased and others
                // stale, so give up wholesale and let the caller bind.
                Err(_) => return false,
            }
        }
        self.gpu_params = shared;
        // Same bytes as `other`, so its fingerprints apply — they are what let
        // the name-keyed weight caches keep sharing once our host bytes go.
        let other_fps = other
            .param_fps
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        if let Ok(mut m) = self.param_fps.lock() {
            *m = other_fps;
        }
        // The host bytes are now dead weight: every param is resident, so no
        // leaf is ever rebuilt from them. Dropping them is most of the saving.
        // Their layouts are kept so a Lazy fallback can read them back.
        self.params_typed.clear();
        self.params.clear();
        self.released = layouts.into_iter().collect();
        true
    }

    /// Copy named params from another executable (decode bucket weight sharing).
    pub fn copy_params_from(&mut self, other: &Self) -> bool {
        // Same names, same layouts — checked up front (held or released on
        // either side) so a mismatch never leaves a partial copy.
        if self.param_layouts().count() != other.param_layouts().count()
            || self
                .param_layouts()
                .any(|(name, l)| other.param_layout(name) != Some(l))
        {
            return false;
        }
        // A released source param has no host bytes; its device array is the
        // value. MLX arrays are immutable, so retaining the handle is a copy.
        let mut retained: Vec<(String, Array)> = Vec::with_capacity(other.released.len());
        for name in other.released.keys() {
            match other.gpu_params.get(name).map(|a| a.clone_handle()) {
                Some(Ok(h)) => retained.push((name.clone(), h)),
                _ => return false,
            }
        }
        if let Ok(mut m) = self.param_fps.lock() {
            m.clear();
        }
        for (name, data) in &other.params {
            match self.params.get_mut(name) {
                Some(dst) => dst.copy_from_slice(data),
                None => {
                    self.released.remove(name);
                    self.params.insert(name.clone(), data.clone());
                }
            }
        }
        for (name, (data, dtype)) in &other.params_typed {
            match self.params_typed.get_mut(name) {
                Some((dst, _)) => dst.copy_from_slice(data),
                None => {
                    self.released.remove(name);
                    self.params_typed
                        .insert(name.clone(), (data.clone(), *dtype));
                }
            }
        }
        // Mutated in place → drop any device-resident cache for these params.
        self.gpu_params.clear();
        for (name, arr) in retained {
            self.params.remove(&name);
            self.params_typed.remove(&name);
            self.released.insert(name.clone(), other.released[&name]);
            self.gpu_params.insert(name, arr);
        }
        let other_fps = other
            .param_fps
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default();
        if let Ok(mut m) = self.param_fps.lock() {
            *m = other_fps;
        }
        true
    }

    pub fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        let out = self
            .run_read_outputs(inputs, None)
            .unwrap_or_else(|e| panic!("MLX backend run failed: {e}"));
        if rlx_ir::env::flag("RLX_MLX_MEM_TRACE") {
            let (active, cache, peak) = crate::array::memory_stats();
            eprintln!(
                "[rlx-mlx] after run: active {:.2} GB, cache {:.2} GB, peak {:.2} GB, \
                 host param copies {:.2} GB",
                active as f64 / 1e9,
                cache as f64 / 1e9,
                peak as f64 / 1e9,
                self.host_param_bytes() as f64 / 1e9
            );
        }
        out
    }

    /// Run the graph and read back only the listed output indices (e.g. `[0]` for logits-only).
    /// GPU handle feeds still run for every output. Pass `None` to read all outputs.
    pub fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Result<Vec<Vec<f32>>, MlxError> {
        match self.run_read_outputs_inner(inputs, read_indices) {
            Ok(o) => Ok(o),
            // A compiled kernel can fail lazily when its output is materialized —
            // e.g. an over-fused elementwise region (grid_sample) exhausts Metal's
            // argument buffers. Disable compile and retry in Lazy, which caps
            // fusion depth with eval barriers. Only retry once (compile now off).
            Err(e) if self.compile_disabled.is_none() => {
                self.note_compile_disabled(e.to_string());
                self.compiled = None;
                self.run_read_outputs_inner(inputs, read_indices)
            }
            Err(e) => Err(e),
        }
    }

    fn run_read_outputs_inner(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Result<Vec<Vec<f32>>, MlxError> {
        // Hold across `to_f32` as well: `run_arrays`' guard would otherwise
        // drop before the shim's eval-on-read, racing parallel test threads /
        // cargo-test binaries (SIGTRAP / SIGSEGV). Reentrant with the nested
        // guard inside `run_arrays`.
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        let outs = self.run_arrays(inputs)?;
        let indices: Vec<usize> = match read_indices {
            None => (0..outs.len()).collect(),
            Some(ix) => ix.to_vec(),
        };
        let f32_outs: Vec<Vec<f32>> = indices
            .iter()
            .map(|&i| {
                outs.get(i)
                    .ok_or_else(|| MlxError(format!("output index {i} missing")))?
                    .to_f32()
            })
            .collect::<Result<Vec<_>, _>>()?;
        // NaN/Inf output-boundary scan (RLX_DEBUG_NANS). MLX execution is
        // delegated to its C++ runtime with no per-op host boundary, so we scan
        // the outputs; for internal localization replay on the CPU backend.
        let scanner = rlx_ir::numeric_check::DebugScanner::from_env("mlx");
        if scanner.enabled() {
            for (&i, buf) in indices.iter().zip(&f32_outs) {
                if let Some(&id) = self.graph.outputs.get(i) {
                    scanner.check(&self.graph, id, buf, &[]);
                }
            }
        }
        Ok(f32_outs)
    }

    /// Execute and return MLX output arrays (after GPU handle refresh).
    fn run_arrays(&mut self, inputs: &[(&str, &[f32])]) -> Result<Vec<Array>, MlxError> {
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        self.sync_pending_inner();
        self.maybe_disable_compile_for_graph_size();
        // Refcount bumps only: `input_map` borrows these while `self` stays
        // mutable for the run.
        let handles = self.handles.clone();
        let mut input_map: HashMap<String, &[f32]> =
            HashMap::with_capacity(handles.len() + inputs.len());
        for (name, data) in &handles {
            input_map.insert(name.clone(), &data[..]);
        }
        for &(name, data) in inputs {
            input_map.insert(name.to_string(), data);
        }

        // `Op::Lstm { carry }` overwrites `h0`/`c0` in place on the arena
        // backends. MLX holds `params` by shared reference for the whole walk,
        // so the new state comes back here and is applied after the borrow ends.
        let mut state_writeback = Vec::new();
        let outs = if self.use_compiled() {
            self.run_compiled(&input_map)?
        } else {
            self.restore_host_params()?;
            lower::lower_and_run_typed_with_extent_writeback(
                &self.graph,
                &self.params,
                &self.params_typed,
                &input_map,
                &self.inputs_typed,
                if self.compile_disabled.is_some() {
                    MlxMode::Lazy
                } else {
                    self.mode
                },
                self.active_extent,
                Some(&self.gpu_handles),
                self.current_rng(),
                &mut state_writeback,
            )?
        };
        for (name, data) in state_writeback {
            self.set_param(&name, &data);
        }

        self.refresh_gpu_handles_from_outputs(&outs)?;
        // A row feed copies out of the output's buffer, so a fed output that is
        // a strided view (a transpose) is laid out row-major first; one that
        // already is costs nothing.
        self.last_outputs = outs
            .iter()
            .enumerate()
            .map(|(i, a)| match self.kv_row_feeds.values().any(|&o| o == i) {
                true => crate::ops::contiguous(a),
                false => a.clone_handle(),
            })
            .collect::<Result<_, _>>()?;
        Ok(outs)
    }

    /// Run with typed inputs and read outputs back as raw bytes in
    /// each output's native dtype. Combines with `set_param_typed`
    /// for a true zero-widen path through the backend.
    pub fn run_typed(&mut self, inputs: &[(&str, &[u8], DType)]) -> Vec<(Vec<u8>, DType)> {
        match self.run_typed_inner(inputs) {
            Ok(o) => o,
            // As `run_read_outputs`: a compiled kernel can fail only when its
            // output is materialized (Metal's argument buffers exhausted by an
            // over-fused region — a prime-length PocketFFT lowering). The
            // readback used to swallow that and return empty bytes; disable
            // compile and retry once in Lazy instead.
            Err(e) if self.compile_disabled.is_none() => {
                self.note_compile_disabled(e.to_string());
                self.compiled = None;
                self.run_typed_inner(inputs)
                    .unwrap_or_else(|e| panic!("MLX run_typed failed: {e}"))
            }
            Err(e) => panic!("MLX run_typed failed: {e}"),
        }
    }

    fn run_typed_inner(
        &mut self,
        inputs: &[(&str, &[u8], DType)],
    ) -> Result<Vec<(Vec<u8>, DType)>, MlxError> {
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        self.sync_pending_inner();
        self.maybe_disable_compile_for_graph_size();

        // Stash typed inputs so run_compiled / lower_and_run_typed
        // can read them. Cleared at the end so the executable doesn't
        // hold onto user buffers longer than needed.
        //
        // F5 (and other ONNX-f16 models) often feed F16 host bytes while
        // `prepare_f32_exec_graph` rewrote Input shapes to F32. Widen at
        // the boundary instead of requiring callers to match exactly.
        self.inputs_typed.clear();
        for (name, data, dt) in inputs {
            let graph_dt = self
                .graph
                .nodes()
                .iter()
                .find(|n| matches!(&n.op, Op::Input { name: nme } if nme == name))
                .map(|n| n.shape.dtype())
                .unwrap_or(*dt);
            let (bytes, stored_dt) = widen_host_bytes_to_graph_dtype(data, *dt, graph_dt);
            self.inputs_typed
                .insert(name.to_string(), (bytes, stored_dt));
        }

        let outs = if self.use_compiled() {
            match self.run_compiled(&HashMap::new()) {
                Ok(o) => o,
                Err(e) => {
                    self.note_compile_disabled(e.to_string());
                    let lower_mode = MlxMode::Lazy;
                    if let Err(e2) = self.restore_host_params() {
                        panic!("MLX run_typed failed: {e2}");
                    }
                    lower::lower_and_run_typed_with_extent(
                        &self.graph,
                        &self.params,
                        &self.params_typed,
                        &HashMap::new(),
                        &self.inputs_typed,
                        lower_mode,
                        self.active_extent,
                        Some(&self.gpu_handles),
                        self.current_rng(),
                    )
                    .unwrap_or_else(|e2| panic!("MLX run_typed failed: {e2}"))
                }
            }
        } else {
            let lower_mode = if self.compile_disabled.is_some() {
                MlxMode::Lazy
            } else {
                self.mode
            };
            if let Err(e) = self.restore_host_params() {
                panic!("MLX run_typed failed: {e}");
            }
            match lower::lower_and_run_typed_with_extent(
                &self.graph,
                &self.params,
                &self.params_typed,
                &HashMap::new(),
                &self.inputs_typed,
                lower_mode,
                self.active_extent,
                Some(&self.gpu_handles),
                self.current_rng(),
            ) {
                Ok(o) => o,
                Err(e) => panic!("MLX run_typed failed: {e}"),
            }
        };

        self.inputs_typed.clear();

        // Read back as native bytes. A lazily failing kernel surfaces here.
        outs.iter()
            .enumerate()
            .map(|(i, a)| {
                let dt = *self.output_dtypes.get(i).unwrap_or(&DType::F32);
                Ok((a.to_bytes()?, dt))
            })
            .collect()
    }

    /// Compiled-mode dispatch. Builds leaf arrays from current host
    /// data in the order the compiled fn expects and invokes the
    /// compiled trace. Returns symbolic outputs — caller chooses
    /// `eval` (sync) or `async_eval` (no wait) before readback.
    fn run_compiled(
        &mut self,
        input_map: &HashMap<String, &[f32]>,
    ) -> Result<Vec<Array>, MlxError> {
        if self.compiled.is_none() {
            match CompiledFn::compile(self.graph.clone()) {
                Ok(c) => self.compiled = Some(c),
                Err(e) => {
                    self.note_compile_disabled(e.to_string());
                    self.restore_host_params()?;
                    return lower::lower_and_run_typed_with_extent(
                        &self.graph,
                        &self.params,
                        &self.params_typed,
                        input_map,
                        &self.inputs_typed,
                        MlxMode::Lazy,
                        self.active_extent,
                        Some(&self.gpu_handles),
                        self.current_rng(),
                    );
                }
            }
        }
        // Clone the leaf order so the immutable borrow of `compiled` ends before
        // we mutate `self.gpu_params` below.
        let order: Vec<(NodeId, LeafKey)> = self.compiled.as_ref().unwrap().leaf_order().to_vec();

        // Build leaves in the exact order the compiled fn expects. Params are
        // materialized on device once and cached, so multi-GB weights aren't
        // rebuilt from the host `params` map on every run (that copy was the
        // dominant cost for weight-heavy models).
        let mut leaves: Vec<Array> = Vec::with_capacity(order.len());
        for (id, key) in &order {
            let leaf = match key {
                // Already resident: either this graph materialized it on an
                // earlier run, or `share_params_from` aliased another graph's
                // buffer. Either way there is nothing to upload, and the host
                // bytes may well be gone.
                LeafKey::Param(name) if self.gpu_params.contains_key(name) => self
                    .gpu_params
                    .get(name)
                    .expect("checked by the guard")
                    .clone_handle()?,
                // Typed params count too: quantized weights are bound through
                // `set_param_typed`, so excluding them meant every packed tensor
                // was rebuilt from host bytes on every run — the exact copy this
                // cache exists to avoid, and for a 4-bit model that is most of
                // the weights. Both setters and `copy_params_from` drop the
                // cached handle, so a rebind is still seen.
                LeafKey::Param(name)
                    if self.params_typed.contains_key(name) || self.params.contains_key(name) =>
                {
                    {
                        let a = lower::build_leaf_for(
                            &self.graph,
                            *id,
                            &self.params,
                            input_map,
                            &self.params_typed,
                            &self.inputs_typed,
                            Some(&self.gpu_handles),
                        )?;
                        crate::array::eval(&[&a])?; // force device materialization
                        self.gpu_params.insert(name.clone(), a.clone_handle()?);
                        #[cfg(feature = "release-host-params")]
                        self.release_host_param(name, *id);
                        a
                    }
                }
                LeafKey::Constant if self.gpu_constants.contains_key(id) => self
                    .gpu_constants
                    .get(id)
                    .expect("checked by the guard")
                    .clone_handle()?,
                LeafKey::Constant => {
                    let a = lower::build_leaf_for(
                        &self.graph,
                        *id,
                        &self.params,
                        input_map,
                        &self.params_typed,
                        &self.inputs_typed,
                        Some(&self.gpu_handles),
                    )?;
                    crate::array::eval(&[&a])?;
                    self.gpu_constants.insert(*id, a.clone_handle()?);
                    a
                }
                LeafKey::Input(_) | LeafKey::Param(_) => lower::build_leaf_for(
                    &self.graph,
                    *id,
                    &self.params,
                    input_map,
                    &self.params_typed,
                    &self.inputs_typed,
                    Some(&self.gpu_handles),
                )?,
            };
            leaves.push(leaf);
        }

        // A compiled kernel can still fail at *invoke* time — e.g. a very deep
        // fused elementwise region (grid_sample decomposition) exhausts Metal's
        // argument buffers. Lazy lowering caps fusion depth, so fall back to it.
        let compiled = self.compiled.as_ref().unwrap();
        match compiled.invoke(&leaves) {
            Ok(o) => Ok(o),
            Err(e) => {
                self.note_compile_disabled(e.to_string());
                self.compiled = None;
                self.restore_host_params()?;
                lower::lower_and_run_typed_with_extent(
                    &self.graph,
                    &self.params,
                    &self.params_typed,
                    input_map,
                    &self.inputs_typed,
                    MlxMode::Lazy,
                    self.active_extent,
                    Some(&self.gpu_handles),
                    self.current_rng(),
                )
            }
        }
    }

    pub fn arena_ptr(&self) -> *const u8 {
        self.arena.as_ptr()
    }

    /// Fast positional path for users who know their inputs by index.
    /// Same lowering as `run()`, but skips name-based lookups and
    /// copies outputs into the synthetic arena so callers can read
    /// them via `arena_ptr().add(offset)` without per-output
    /// allocations.
    pub fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        self.sync_pending_inner();
        self.maybe_disable_compile_for_graph_size();

        // Build a name→data map by zipping positional inputs against
        // the captured input_names. Anything beyond what was supplied
        // falls through to handles.
        // Refcount bumps only: `input_map` borrows these while `self` stays
        // mutable for the run.
        let handles = self.handles.clone();
        let mut input_map: HashMap<String, &[f32]> =
            HashMap::with_capacity(handles.len() + inputs.len());
        for (name, data) in &handles {
            input_map.insert(name.clone(), &data[..]);
        }
        for (i, &data) in inputs.iter().enumerate() {
            if let Some(name) = self.input_names.get(i) {
                input_map.insert(name.clone(), data);
            }
        }

        let lowered = if self.use_compiled() {
            self.run_compiled(&input_map)
        } else if let Err(e) = self.restore_host_params() {
            Err(e)
        } else {
            lower::lower_and_run_typed(
                &self.graph,
                &self.params,
                &self.params_typed,
                &input_map,
                &self.inputs_typed,
                if self.compile_disabled.is_some() {
                    MlxMode::Lazy
                } else {
                    self.mode
                },
            )
        };
        match lowered {
            Ok(outs) => {
                // Copy each output into its slot in the synthetic arena.
                for (i, arr) in outs.iter().enumerate() {
                    let (off, n) = self.output_slots[i];
                    let v = match arr.to_f32() {
                        Ok(v) => v,
                        Err(e) => panic!("MLX run_slots readback failed: {e}"),
                    };
                    let want_bytes = n * 4;
                    let end = off + want_bytes;
                    if end <= self.arena.len() && v.len() == n {
                        // SAFETY: we own self.arena, the destination is
                        // 4-byte aligned by construction (Vec<u8>'s
                        // start + 4-byte-stride offsets), and we've
                        // bounds-checked end. The source is a valid
                        // contiguous f32 slice.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                v.as_ptr() as *const u8,
                                self.arena.as_mut_ptr().add(off),
                                want_bytes,
                            );
                        }
                    }
                }
                &self.output_slots
            }
            Err(e) => panic!("MLX run_slots failed: {e}"),
        }
    }

    pub fn commit_no_wait(&mut self, inputs: &[(&str, &[f32])]) {
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        // Drain any prior in-flight work so we don't accumulate.
        self.sync_pending_inner();
        // Refcount bumps only: `input_map` borrows these while `self` stays
        // mutable for the run.
        let handles = self.handles.clone();
        let mut input_map: HashMap<String, &[f32]> =
            HashMap::with_capacity(handles.len() + inputs.len());
        for (name, data) in &handles {
            input_map.insert(name.clone(), &data[..]);
        }
        for &(name, data) in inputs {
            input_map.insert(name.to_string(), data);
        }

        if self.use_compiled() {
            // Compiled-mode async: invoke the compiled fn (replays the
            // optimized trace), then async_eval its outputs without
            // waiting. sync_pending later drains.
            match self.run_compiled(&input_map) {
                Ok(outs) => {
                    let refs: Vec<&Array> = outs.iter().collect();
                    if let Err(e) = crate::array::async_eval(&refs) {
                        panic!("MLX compiled commit_no_wait async_eval failed: {e}");
                    }
                    self.pending = outs;
                }
                Err(e) => panic!("MLX compiled commit_no_wait failed: {e}"),
            }
            return;
        }

        if let Err(e) = self.restore_host_params() {
            panic!("MLX commit_no_wait failed: {e}");
        }
        match lower::lower_and_run_typed(
            &self.graph,
            &self.params,
            &self.params_typed,
            &input_map,
            &self.inputs_typed,
            MlxMode::AsyncCommit,
        ) {
            Ok(outs) => self.pending = outs,
            Err(e) => panic!("MLX commit_no_wait failed: {e}"),
        }
    }

    pub fn sync_pending(&mut self) {
        let _guard = crate::sync::runtime_guard();
        let _param_fps = crate::lower::param_fp_scope(&self.param_fps);
        self.sync_pending_inner();
    }

    fn sync_pending_inner(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        // Wait for the in-flight async eval to finish.
        if let Err(e) = synchronize() {
            panic!("MLX sync_pending failed: {e}");
        }
        self.pending.clear();
    }

    pub fn run_pipelined(&mut self, input_sets: &[Vec<(&str, &[f32])>]) -> Vec<Vec<Vec<f32>>> {
        input_sets
            .iter()
            .map(|inputs| {
                let refs: Vec<(&str, &[f32])> = inputs.iter().map(|(n, d)| (*n, *d)).collect();
                self.run(&refs)
            })
            .collect()
    }

    pub fn bind_handle(&mut self, name: &str, data: &[f32]) -> bool {
        self.handles.insert(name.to_string(), Arc::from(data));
        true
    }

    pub fn read_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.handles.get(name).map(|v| v.to_vec())
    }

    /// Upload `data` once and keep the MLX array as a graph input across runs.
    pub fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> Result<(), MlxError> {
        // Resolve the input's shape, inferring a single dynamic dim (e.g. the KV
        // cache seq extent in a dynamic-past decode graph) from the bound data
        // length so a GPU-resident K/V handle can bind without a static seq.
        let shape = self.input_shape_resolved(name, data.len())?;
        let data = lower::broadcast_leaf_data(name, data, &shape, true)?;
        let arr = Array::from_f32_slice(data.as_ref(), &shape, DType::F32)?;
        self.gpu_handles.insert(name.to_string(), arr);
        // A carried state (`GatedDeltaNet { carry_state }`) is updated in place
        // in its bound input buffer on the arena backends. MLX arrays are
        // immutable: the carry hands the new state to the input's node, which
        // the graph also lists as an output, so feed that output back into the
        // handle after every run for the same result.
        if let Some(idx) = self.carried_output_index(name) {
            self.set_gpu_handle_feed(name, idx);
        }
        Ok(())
    }

    /// The graph output index of input `name` when it is the state a carry op
    /// updates (and the graph returns it), else `None`.
    fn carried_output_index(&self, name: &str) -> Option<usize> {
        let id = self
            .graph
            .nodes()
            .iter()
            .find(|n| matches!(&n.op, rlx_ir::Op::Input { name: nme } if nme == name))?
            .id;
        let carried = self.graph.nodes().iter().any(|n| {
            matches!(
                n.op,
                rlx_ir::Op::GatedDeltaNet {
                    carry_state: true,
                    ..
                }
            ) && n.inputs.get(5) == Some(&id)
        });
        if !carried {
            return None;
        }
        self.graph.outputs.iter().position(|&o| o == id)
    }

    pub fn has_gpu_handle(&self, name: &str) -> bool {
        self.gpu_handles.contains_key(name)
    }

    /// After each [`Self::run`] / [`Self::run_feed_gpu`], copy `outputs[out_idx]` into `handle_name`.
    pub fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) {
        self.gpu_handle_feeds
            .insert(handle_name.to_string(), output_index);
    }

    /// Read a GPU-resident handle back to host `f32` (eval + sync).
    pub fn read_gpu_handle(&self, name: &str) -> Result<Vec<f32>, MlxError> {
        let arr = self
            .gpu_handles
            .get(name)
            .ok_or_else(|| MlxError(format!("no gpu handle '{name}'")))?;
        arr.to_f32()
    }

    /// Run with host inputs, refresh GPU handle feeds, optional readback of `out_idx`.
    pub fn run_feed_gpu(
        &mut self,
        inputs: &[(&str, &[f32])],
        handle_name: &str,
        output_index: usize,
    ) -> Result<Vec<f32>, MlxError> {
        self.set_gpu_handle_feed(handle_name, output_index);
        let outs = self.run_internal(inputs, true)?;
        outs.into_iter()
            .nth(output_index)
            .ok_or_else(|| MlxError(format!("output index {output_index} missing")))
    }

    /// Resolves a graph input's shape, deriving a single Dynamic dim from
    /// `data_len` (the product of the static dims must divide it; the quotient is
    /// the dynamic extent). Lets dynamic-past decode graphs bind a GPU-resident
    /// K/V handle whose seq dim is only known at run time. Fully static shapes
    /// resolve directly.
    fn input_shape_resolved(&self, name: &str, data_len: usize) -> Result<Vec<usize>, MlxError> {
        for node in self.graph.nodes() {
            if let rlx_ir::Op::Input { name: n } = &node.op {
                if n == name {
                    let dims = node.shape.dims();
                    let mut static_prod: usize = 1;
                    let mut dyn_count = 0usize;
                    for d in dims {
                        if d.is_static() {
                            static_prod = static_prod.saturating_mul(d.unwrap_static());
                        } else {
                            dyn_count += 1;
                        }
                    }
                    if dyn_count == 0 {
                        return Ok(dims.iter().map(|d| d.unwrap_static()).collect());
                    }
                    if dyn_count == 1 && static_prod > 0 && data_len.is_multiple_of(static_prod) {
                        let dyn_val = data_len / static_prod;
                        return Ok(dims
                            .iter()
                            .map(|d| {
                                if d.is_static() {
                                    d.unwrap_static()
                                } else {
                                    dyn_val
                                }
                            })
                            .collect());
                    }
                    return Err(MlxError(format!(
                        "cannot resolve dynamic shape for gpu handle '{name}' \
                         (dyn_dims={dyn_count}, static_prod={static_prod}, data_len={data_len})"
                    )));
                }
            }
        }
        Err(MlxError(format!("input '{name}' not in graph")))
    }

    fn refresh_gpu_handles_from_outputs(&mut self, outs: &[Array]) -> Result<(), MlxError> {
        for (name, &idx) in &self.gpu_handle_feeds {
            if self.kv_row_feeds.contains_key(name) {
                continue;
            }
            let arr = outs
                .get(idx)
                .ok_or_else(|| MlxError(format!("gpu feed output {idx} missing")))?;
            self.gpu_handles.insert(name.clone(), arr.clone_handle()?);
        }
        Ok(())
    }

    /// Register a resident-KV row feed: [`Self::feed_kv_row`] copies one output row into the handle.
    pub fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) {
        self.kv_row_feeds
            .insert(handle_name.to_string(), output_index);
        self.gpu_handle_feeds.remove(handle_name);
    }

    /// Fold the new-token K/V row from the last run into resident GPU handles.
    pub fn feed_kv_row(
        &mut self,
        src_row: usize,
        dst_row: usize,
        row_elems: usize,
    ) -> Result<(), MlxError> {
        if self.kv_row_feeds.is_empty() || self.last_outputs.is_empty() {
            return Ok(());
        }
        let feeds: Vec<(String, usize)> = self
            .kv_row_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in feeds {
            let out_arr = self
                .last_outputs
                .get(out_idx)
                .ok_or_else(|| MlxError(format!("kv row feed output {out_idx} missing")))?;
            let mut handle = self
                .gpu_handles
                .get(&name)
                .ok_or_else(|| MlxError(format!("no gpu handle '{name}'")))?
                .clone_handle()?;
            // One row, written straight into the handle's buffer.
            //
            // This used to read the WHOLE output and the WHOLE cache back to
            // the host as f32 (`to_f32`), memcpy one row between them, and
            // rebuild the cache with `from_f32_slice(.., DType::F32)`. Three
            // things were wrong with that, and the middle one is the reason
            // "GPU-resident KV" was a misnomer on MLX:
            //
            //   1. it was O(cache capacity) per handle per token, twice over,
            //      through the host — the exact O(context) traffic the
            //      resident path exists to avoid, and worse than the `concat`
            //      it replaced;
            //   2. every other backend does this as a single-row device write
            //      (rlx-cuda / rlx-rocm D2D, rlx-metal / rlx-vulkan in-arena
            //      memcpy), so MLX was the one backend paying it;
            //   3. the rebuild hard-coded `DType::F32`. Latent rather than
            //      live — `bind_gpu_handle` only builds F32 handles today, so
            //      nothing could observe it — but it made the dtype of a
            //      resident cache a property of this function rather than of
            //      the cache, which is a trap for the first non-F32 handle.
            //
            // Measured on an M4 Pro, 4096x1024 F32 cache (Qwen3-0.6B-shaped
            // per-layer KV), both arms warmed before timing:
            // 751us/feed -> 11.3us/feed, ~60x (57-67x across runs; the spread
            // is all in the old arm, which moved ~33MB of host traffic per
            // feed and is therefore sensitive to memory pressure).
            //
            // `copy_row_inplace` takes ELEMENT offsets and scales by the
            // array's own itemsize, so (3) cannot recur by construction.
            let out_elems = out_arr.num_elements()?;
            let handle_elems = handle.num_elements()?;
            let src_start = src_row * row_elems;
            let dst_start = dst_row * row_elems;
            if src_start + row_elems > out_elems || dst_start + row_elems > handle_elems {
                return Err(MlxError(format!(
                    "feed_kv_row {name}: src_row={src_row} dst_row={dst_row} row_elems={row_elems} \
                     out_len={out_elems} handle_len={handle_elems}"
                )));
            }
            handle.copy_row_inplace(dst_start, out_arr, src_start, row_elems)?;
            self.gpu_handles.insert(name, handle);
        }
        Ok(())
    }

    /// Read one `row_inner`-wide row from output `out_idx` of the last run. Used
    /// by GPU-resident KV decode to advance the host mirror one token at a time
    /// (the new K/V row) without a full-tensor readback path. Returns `None` if the
    /// output or row is out of range.
    pub fn read_output_row(
        &self,
        out_idx: usize,
        row: usize,
        row_inner: usize,
    ) -> Option<Vec<f32>> {
        let arr = self.last_outputs.get(out_idx)?;
        let data = arr.to_f32().ok()?;
        let start = row * row_inner;
        let end = start + row_inner;
        if end > data.len() {
            return None;
        }
        Some(data[start..end].to_vec())
    }

    /// Batch-major past `[B, seq_cap, row_elems]` ← new `[B, 1, row_elems]`.
    pub fn feed_kv_batch_major(
        &mut self,
        dst_row: usize,
        batch: usize,
        seq_cap: usize,
        row_elems: usize,
    ) -> Result<(), MlxError> {
        if batch <= 1 {
            return self.feed_kv_row(0, dst_row, row_elems);
        }
        if self.kv_row_feeds.is_empty() || self.last_outputs.is_empty() {
            return Ok(());
        }
        let feeds: Vec<(String, usize)> = self
            .kv_row_feeds
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        for (name, out_idx) in feeds {
            let out_arr = self
                .last_outputs
                .get(out_idx)
                .ok_or_else(|| MlxError(format!("kv row feed output {out_idx} missing")))?;
            let mut handle = self
                .gpu_handles
                .get(&name)
                .ok_or_else(|| MlxError(format!("no gpu handle '{name}'")))?
                .clone_handle()?;
            let handle_shape = handle.shape()?;
            let out_data = out_arr.to_f32()?;
            let mut handle_data = handle.to_f32()?;
            for b in 0..batch {
                let src_start = b * row_elems;
                let dst_start = b * seq_cap * row_elems + dst_row * row_elems;
                let src_end = src_start + row_elems;
                let dst_end = dst_start + row_elems;
                if src_end > out_data.len() || dst_end > handle_data.len() {
                    return Err(MlxError(format!(
                        "feed_kv_batch_major {name}: b={b} dst_row={dst_row} batch={batch} \
                         seq_cap={seq_cap} row_elems={row_elems} out_len={} handle_len={}",
                        out_data.len(),
                        handle_data.len()
                    )));
                }
                handle_data[dst_start..dst_end].copy_from_slice(&out_data[src_start..src_end]);
            }
            handle = Array::from_f32_slice(&handle_data, &handle_shape, DType::F32)?;
            self.gpu_handles.insert(name, handle);
        }
        Ok(())
    }

    fn run_internal(
        &mut self,
        inputs: &[(&str, &[f32])],
        readback_outputs: bool,
    ) -> Result<Vec<Vec<f32>>, MlxError> {
        let read = if readback_outputs {
            None
        } else {
            Some(&[][..])
        };
        self.run_read_outputs(inputs, read)
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    pub fn mode(&self) -> MlxMode {
        self.mode
    }
    pub fn output_ids(&self) -> &[NodeId] {
        &self.output_names
    }

    /// Clone into an independent executable (recompiles from the stored graph).
    pub fn clone_for_cache(&self) -> Self {
        let gpu_snap: Vec<(String, Vec<f32>)> = self
            .gpu_handles
            .keys()
            .filter_map(|k| self.read_gpu_handle(k).ok().map(|v| (k.clone(), v)))
            .collect();
        let mut exe =
            Self::compile_from_fused_with_rng(self.graph.clone(), self.mode, self.current_rng());
        exe.compile_max_nodes = self.compile_max_nodes;
        for (k, v) in &self.params {
            exe.set_param(k, v);
        }
        // Handles are immutable once bound (rebinding replaces the `Arc`), so the
        // clone can share them.
        for (k, v) in &self.handles {
            exe.handles.insert(k.clone(), Arc::clone(v));
        }
        for (k, (bytes, dtype)) in &self.params_typed {
            exe.set_param_typed(k, bytes, *dtype);
        }
        // Retain the device-resident params (refcount bump, one shared buffer).
        // After `share_params_from` the host maps above are empty, so these
        // handles are the only copy of the weights.
        for (k, arr) in &self.gpu_params {
            if let Ok(h) = arr.clone_handle() {
                exe.gpu_params.insert(k.clone(), h);
            }
        }
        exe.released = self.released.clone();
        if let (Ok(src), Ok(mut dst)) = (self.param_fps.lock(), exe.param_fps.lock()) {
            *dst = src.clone();
        }
        for (k, &idx) in &self.gpu_handle_feeds {
            exe.set_gpu_handle_feed(k, idx);
        }
        for (k, &idx) in &self.kv_row_feeds {
            exe.register_kv_row_feed(k, idx);
        }
        for (k, v) in gpu_snap {
            let _ = exe.bind_gpu_handle(&k, &v);
        }
        exe.set_active_extent(self.active_extent);
        exe
    }
}

/// Read `RLX_MLX_MODE=eager|lazy|compiled` (case-insensitive) and
/// pick a default. `compiled` (default) enables persistent
/// `mlx::compile` trace caching; `eager` evals after every op
/// (debug-friendly); `lazy` evals once per run without compile.
/// Compiled-mode graphs that contain host-eval ops (e.g. GGUF
/// DequantMatMul) auto-fall back to Lazy on first run with a
/// warning — see `MlxExecutable::compile_disabled_reason`.
/// Oversized graphs also fall back via [`compile_max_nodes_from_env`].
fn mode_from_env() -> MlxMode {
    crate::config::runtime_config().mode
}

/// `RLX_MLX_COMPILE_MAX_NODES`: max nodes for Compiled (default
/// [`crate::config::DEFAULT_COMPILE_MAX_NODES`]).
/// `0` disables the limit (force Compiled even on huge graphs).
fn compile_max_nodes_from_env() -> Option<usize> {
    crate::config::runtime_config().compile_max_nodes
}
