// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use rlx_cpu::{arena::Arena, thunk};
use rlx_ir::bytes::AlignedCast;
use rlx_ir::{DType, NodeId, Op};
use rlx_opt::memory::{self, MemoryPlan};
// Arena typed read/write helpers live in `crate::arena` so every
// backend (CPU, Metal, future CUDA/wgpu/WASM) shares one implementation.
use rlx_driver::arena::{read_typed_to_f32, write_typed_from_f32};

// `madvise(2)` — used by `release_scratch_pages` to return idle scratch pages to
// the OS without pulling in the whole `libc` crate.
#[cfg(unix)]
unsafe extern "C" {
    fn madvise(
        addr: *mut core::ffi::c_void,
        len: usize,
        advice: core::ffi::c_int,
    ) -> core::ffi::c_int;
}

pub struct CpuBackend;

impl Backend for CpuBackend {
    fn supported_ops(&self) -> &'static [rlx_ir::OpKind] {
        rlx_cpu::SUPPORTED_OPS
    }

    fn compile(&self, graph: Graph, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        use rlx_opt::pass::Pass as _;
        static ONNX_KERNELS: std::sync::Once = std::sync::Once::new();
        ONNX_KERNELS.call_once(rlx_cpu::onnx_ref::register_onnx_reference_kernels);
        // Claimed `Op::If` → primitives before legalize; `Op::While` stays, a
        // loop at run time (`Thunk::While`). Also runs again in the fusion
        // pipeline; no-op when no `If` is present.
        let graph = rlx_opt::LowerIf.run(graph);
        // Lower f32 SPD-manifold ops (ReEig/LogEig/BiMap/SpdBatchNorm) to the
        // graph-primitive Jacobi eigensolver BEFORE legalize — like If/While,
        // the CPU backend has no f32 SPD kernel (the native ones are f64
        // LAPACK). No-op unless an f32 SPD op is present; f64 SPD nodes are
        // left untouched for the native LAPACK path.
        let graph = rlx_opt::LowerSpectral.run(graph);
        // PLAN L4: legalize against the backend's claimed op set
        // BEFORE running fusion (so the diagnostic points at the
        // user's IR, not at a fused-away node).
        if let Err(errors) = rlx_opt::legalize_for_backend(&graph, rlx_cpu::SUPPORTED_OPS) {
            panic!("{}", rlx_opt::format_legalize_error("cpu", &errors));
        }
        let policy = options.policy.clone();
        let _precision = options.precision;
        let cfg = rlx_cpu::config::RuntimeConfig::global();

        let graph = crate::precompile::precompile_cleanup(graph, options);

        // Run fusion pipeline (HIR/MIR/LIR ideology — fusion is first-class).
        let mut compile_opts = options.clone();
        compile_opts.arena_alignment = cfg.arena_alignment;
        let compile_result = crate::stages::compile_graph_stages_for_backend(
            rlx_driver::Device::Cpu,
            graph,
            &compile_opts,
            rlx_cpu::SUPPORTED_OPS,
        );
        crate::stages::maybe_log_fusion(&compile_result.fusion);
        let fused = compile_result.lir.into_graph();
        // FusedConvBiasAct / PartitionedConv / FusedTransformerLayer /
        // TransformRegion / BatchElementwiseRegion may survive fusion now
        // that they are claimed — expand to primitives the thunk path runs.
        let fused = rlx_cpu::prepare_graph_for_thunks(fused);

        // Apply precision policy AFTER fusion — Cast nodes don't disrupt
        // the now-flattened fused ops.
        let fused = match policy {
            Some(p) => rlx_opt::AutoMixedPrecision::new(p).run(fused),
            None => fused,
        };

        let io_manifest = cpu_low_precision::IoDtypeManifest::from_graph(&fused);
        let exec_graph = if cpu_low_precision::needs_f32_exec(&fused) {
            cpu_low_precision::promote_to_f32_keeping_half_weights(fused)
        } else {
            fused
        };

        // Re-plan after precision rewrites (may change dtypes / sizes).
        // CPU runs the schedule strictly in-order, so it does NOT need the
        // conservative `pin_output_ancestors` guard (which pins the whole output
        // ancestor DAG to the last step and destroys slot reuse on deep
        // feed-forward graphs — the supertonic vector_estimator/vocoder arenas
        // ballooned to 1.36 GB / 1.17 GB from it). `plan_memory_native` keeps the
        // same Native dtype widths but only pins when the graph has host indexing
        // (Scatter/Gather), so ordinary graphs get full liveness-based reuse.
        //
        // `_in_order` additionally drops the `dequant_host_fallback` pin for the
        // same in-order reason: that guard protects GPU backends whose dequant
        // matmuls flush on a DEFERRED host path, which CPU never takes (it runs
        // `Thunk::DequantMatMulGguf` inline). Left on, its chain-walk pins nearly
        // every activation of a packed K-quant prefill to the graph end — the
        // difference between a ~4 GB reused arena and a 60 GB pinned one on a
        // 30B-class GGUF.
        let plan = memory::plan_memory_native_in_order(&exec_graph, cfg.arena_alignment);
        if rlx_ir::env::flag("RLX_CPU_ARENA_REPORT") {
            eprint!("[rlx-arena-report]\n{}", plan.report());
        }
        if cfg.verbose >= 1 {
            eprintln!(
                "[rlx] arena: {} bytes, {} buffers, alignment: {}",
                plan.arena_size,
                plan.assignments.len(),
                cfg.arena_alignment
            );
        }
        Box::new(build_cpu_executable(
            exec_graph,
            plan,
            io_manifest,
            options.rng,
            cfg.arena_alignment,
        ))
    }

    fn compile_lir(&self, lir: LirModule, options: &CompileOptions) -> Box<dyn ExecutableGraph> {
        // `Instant` is unimplemented on wasm32 — never touch it there.
        #[cfg(not(target_family = "wasm"))]
        let prof = rlx_ir::env::var_os("RLX_PROFILE_COMPILE").is_some();
        #[cfg(not(target_family = "wasm"))]
        let tt = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let alignment = lir.buffers.alignment.max(options.arena_alignment);
        let mut graph = lir.into_graph();
        // Session path: fusion may leave claimed fused/region ops in LIR;
        // expand before broadcast legalize + arena plan + thunks.
        graph = rlx_cpu::prepare_graph_for_thunks(graph);
        // `BinaryFull` broadcasts static shapes by strides, so only dynamic
        // operands need the materialising `Expand` (see `run_static_strided`).
        graph = rlx_opt::legalize_broadcast::run_static_strided(graph);
        if let Some(p) = options.policy.clone() {
            use rlx_opt::pass::Pass;
            graph = rlx_opt::AutoMixedPrecision::new(p).run(graph);
        }
        let io_manifest = cpu_low_precision::IoDtypeManifest::from_graph(&graph);
        let promote = cpu_low_precision::needs_f32_exec(&graph);
        let exec_graph = if promote {
            cpu_low_precision::promote_to_f32_keeping_half_weights(graph)
        } else {
            graph
        };
        #[cfg(not(target_family = "wasm"))]
        let t_prep = tt.map(|t| t.elapsed());
        #[cfg(not(target_family = "wasm"))]
        let t1 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        // Broadcast legalization may insert Expand nodes — must replan; the
        // embedded LIR buffer map is from before legalization. In-order CPU
        // executor → `plan_memory_native_in_order` (unpinned unless host
        // indexing, and no deferred-host dequant pin) for full liveness slot
        // reuse; see the note at the other plan site above.
        let plan = memory::plan_memory_native_in_order(&exec_graph, alignment);
        #[cfg(not(target_family = "wasm"))]
        let t_plan = t1.map(|t| t.elapsed());
        #[cfg(not(target_family = "wasm"))]
        if prof {
            eprintln!(
                "[compile_lir] {} nodes: into_graph+passes={:?} plan_memory={:?}",
                exec_graph.nodes().len(),
                t_prep.unwrap(),
                t_plan.unwrap(),
            );
        }
        let cfg = rlx_cpu::config::RuntimeConfig::global();
        if cfg.verbose >= 1 {
            eprintln!(
                "[rlx] compile_lir: arena {} bytes ({} buffers, alignment {})",
                plan.arena_size,
                plan.assignments.len(),
                alignment,
            );
        }
        #[cfg(not(target_family = "wasm"))]
        let t2 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let exe = build_cpu_executable(exec_graph, plan, io_manifest, options.rng, alignment);
        #[cfg(not(target_family = "wasm"))]
        if let Some(t2) = t2 {
            eprintln!("[compile_lir] build_thunks={:?}", t2.elapsed());
        }
        Box::new(exe)
    }
}

fn build_cpu_executable(
    graph: Graph,
    plan: MemoryPlan,
    io_manifest: cpu_low_precision::IoDtypeManifest,
    rng: rlx_ir::RngOptions,
    alignment: usize,
) -> CpuExecutable {
    // Under a param-sharing scope, large weights live on pages shared with the
    // scope's other executables; otherwise the plan's own arena.
    let mut shared_present = std::collections::HashSet::new();
    let shared = rlx_cpu::shared_params::scope()
        .filter(|_| rlx_cpu::shared_params::SUPPORTED)
        .and_then(|scope| {
            let (plan, slots) = shared_weight_plan(&graph, &plan, alignment)?;
            let keys: Vec<(String, u8, usize, usize)> = slots
                .iter()
                .map(|(name, nbytes, off)| (name.clone(), 0, *nbytes, *off))
                .collect();
            let (arena, present) = Arena::from_plan_shared(plan, &scope, &keys)?;
            for ((name, _, _), here) in slots.iter().zip(present) {
                if here {
                    shared_present.insert(param_of_key(name).to_string());
                }
            }
            if rlx_ir::env::flag("RLX_VERBOSE") {
                eprintln!(
                    "[rlx-cpu] shared weights: {} of {} mapped from another executable",
                    shared_present.len(),
                    slots.len()
                );
            }
            Some(arena)
        });
    let mut arena = match shared {
        Some(a) => a,
        None => Arena::from_plan(plan),
    };
    let mut input_ids = HashMap::new();
    let mut param_ids = HashMap::new();
    let mut node_dtypes: HashMap<NodeId, DType> = HashMap::new();
    for node in graph.nodes() {
        node_dtypes.insert(node.id, node.shape.dtype());
        match &node.op {
            Op::Input { name } => {
                input_ids.insert(name.clone(), node.id);
            }
            Op::Param { name } => {
                param_ids.insert(name.clone(), node.id);
            }
            _ => {}
        }
    }

    let schedule = thunk::compile_thunks_with_rng(&graph, &arena, rng);

    let mut input_slots = Vec::new();
    for node in graph.nodes() {
        if let Op::Input { name } = &node.op {
            let off = arena.byte_offset(node.id);
            let len = node.shape.num_elements().unwrap_or(0);
            input_slots.push((name.clone(), off, len, node.shape.dtype()));
        }
    }

    let output_slots: Vec<(usize, usize)> = graph
        .outputs
        .iter()
        .map(|&id| {
            let off = arena.byte_offset(id);
            let len = graph.node(id).shape.num_elements().unwrap_or(0);
            (off, len)
        })
        .collect();

    for node in graph.nodes() {
        if let Op::Constant { data } = &node.op
            && arena.has_buffer(node.id)
            && !data.is_empty()
        {
            match node.shape.dtype() {
                // True-width dtypes (their arena slot is sized to the real
                // element width, not f32): copy the raw bytes. I64/I32/U32
                // constants were previously caught by the f32-reinterpret
                // branch below, which read them in 4-byte chunks as f32 —
                // corrupting e.g. the VITS sequence-mask `arange` constant
                // (i64 [0..T-1]) so the downstream i64 `Compare` read garbage.
                // Bool/U8/I8 must also raw-copy: a 1-byte `ConstantOfShape(true)`
                // has `data.len()/4 == 0` in the f32 branch, so the slot stayed
                // zero and Soprano's causal `And(ones, mask)` collapsed → Softmax NaN.
                DType::F64
                | DType::F16
                | DType::BF16
                | DType::I64
                | DType::I32
                | DType::U32
                | DType::Bool
                | DType::U8
                | DType::I8 => {
                    let off = arena.byte_offset(node.id);
                    let buf = arena.raw_buf_mut();
                    let n = buf.len().saturating_sub(off).min(data.len());
                    buf[off..off + n].copy_from_slice(&data[..n]);
                }
                _ => {
                    let buf = arena.slice_mut(node.id);
                    let n_floats = data.len() / 4;
                    let n = buf.len().min(n_floats);
                    for i in 0..n {
                        let bytes = [
                            data[i * 4],
                            data[i * 4 + 1],
                            data[i * 4 + 2],
                            data[i * 4 + 3],
                        ];
                        buf[i] = f32::from_le_bytes(bytes);
                    }
                }
            }
        }
    }

    CpuExecutable {
        graph,
        arena,
        input_ids,
        param_ids,
        node_dtypes,
        io_manifest,
        schedule,
        input_slots,
        output_slots,
        handles: HashMap::new(),
        arena_handles: std::collections::HashSet::new(),
        kv_row_feeds: Vec::new(),
        handle_feeds: Vec::new(),
        active_extent: None,
        moe_resident: None,
        moe_resident_layers: None,
        moe_topk_capture: None,
        baseline_written: false,
        keep_ranges: None,
        shared_present,
    }
}

/// Smallest weight worth a shared slot (each is rounded up to whole pages).
const SHARED_WEIGHT_MIN: usize = 256 * 1024;

/// Ops that only read their weight operand, so a weight they share across
/// executables is never written through another's arena.
fn reads_weight_only(op: &Op) -> bool {
    // The fused linears matter most: fusion has rewritten every
    // `MatMul → Add (→ act)` by the time a graph reaches here, and without
    // them no weight of a fused linear was ever shared.
    matches!(
        op,
        Op::MatMul
            | Op::FusedMatMulBiasAct { .. }
            | Op::FusedMatMulResidual
            | Op::DotGeneral { .. }
            | Op::Gather { .. }
            | Op::DequantMatMul { .. }
            | Op::DequantGroupedMatMul { .. }
            | Op::GroupedMatMul
            | Op::Transpose { .. }
    )
}

/// The registry key of a shared weight: its name and dtype.
fn shared_key(name: &str, dtype: DType) -> String {
    format!("{name}\u{1f}{dtype:?}")
}

fn param_of_key(key: &str) -> &str {
    key.split('\u{1f}').next().unwrap_or(key)
}

/// Re-lay `full` (a plan with params) for a shared-weight arena: activations
/// planned without params, then the small params, then each large read-only
/// weight on its own page-aligned slot. Returns the plan and the shared slots
/// as `(key, bytes, offset)`, or `None` when there is nothing to share.
fn shared_weight_plan(
    graph: &Graph,
    full: &MemoryPlan,
    alignment: usize,
) -> Option<(MemoryPlan, Vec<(String, usize, usize)>)> {
    let views = memory::collect_view_aliases(graph);
    // Every reader of a param, looking through views of it.
    // A view that writes its root's slot in place (`KvAppend`,
    // `DynamicUpdateSlice`) disqualifies the root like any other writer.
    let mut readers_ok: HashMap<NodeId, bool> = HashMap::new();
    for node in graph.nodes() {
        if let Some(&(root, _)) = views.get(&node.id) {
            if matches!(node.op, Op::KvAppend { .. } | Op::DynamicUpdateSlice { .. }) {
                readers_ok.insert(root, false);
            }
            continue;
        }
        for &i in &node.inputs {
            let root = views.get(&i).map_or(i, |&(r, _)| r);
            if matches!(graph.node(root).op, Op::Param { .. }) {
                *readers_ok.entry(root).or_insert(true) &= reads_weight_only(&node.op);
            }
        }
    }
    let is_output = |id: NodeId| {
        graph
            .outputs
            .iter()
            .any(|&o| views.get(&o).map_or(o, |&(r, _)| r) == id)
    };
    let shared: Vec<&rlx_ir::Node> = graph
        .nodes()
        .iter()
        .filter(|n| matches!(n.op, Op::Param { .. }))
        .filter(|n| {
            full.assignments
                .get(&n.id)
                .is_some_and(|s| s.size >= SHARED_WEIGHT_MIN)
        })
        .filter(|n| readers_ok.get(&n.id).copied().unwrap_or(false) && !is_output(n.id))
        .collect();
    if shared.is_empty() {
        return None;
    }
    // The shared weights go first, in name order, so every executable of the
    // scope holding the same weights holds them at the same offsets. Kernels
    // that key per-weight state on the arena offset (the dequant cache's f32
    // copies of packed weights) then share it too, instead of keeping one per
    // executable.
    let mut shared = shared;
    shared.sort_by(|a, b| match (&a.op, &b.op) {
        (Op::Param { name: x }, Op::Param { name: y }) => x.cmp(y),
        _ => std::cmp::Ordering::Equal,
    });
    let page = rlx_cpu::shared_params::page_size();
    let mut plan = memory::plan_memory_native_in_order_params(graph, alignment, false);
    let mut slots = Vec::with_capacity(shared.len());
    let mut weights_end = 0usize;
    let mut placed = HashMap::new();
    for node in &shared {
        let size = full.assignments[&node.id].size;
        let Op::Param { name } = &node.op else {
            unreachable!()
        };
        slots.push((shared_key(name, node.shape.dtype()), size, weights_end));
        placed.insert(
            node.id,
            memory::BufferSlot {
                offset: weights_end,
                size,
            },
        );
        weights_end += size.next_multiple_of(page);
    }
    // Activations after them (a whole number of pages, so alignment holds).
    for slot in plan.assignments.values_mut() {
        slot.offset += weights_end;
    }
    plan.assignments.extend(placed);
    let shared_ids: std::collections::HashSet<NodeId> = shared.iter().map(|n| n.id).collect();
    let align = alignment.max(64);
    let mut tail = plan.arena_size + weights_end;
    for node in graph.nodes() {
        if !matches!(node.op, Op::Param { .. }) || shared_ids.contains(&node.id) {
            continue;
        }
        if let Some(slot) = full.assignments.get(&node.id) {
            tail = tail.next_multiple_of(align);
            plan.assignments.insert(
                node.id,
                memory::BufferSlot {
                    offset: tail,
                    size: slot.size,
                },
            );
            tail += slot.size;
        }
    }
    // Views of a param borrow its (moved) slot.
    for (&view, &(root, off)) in &views {
        if matches!(graph.node(root).op, Op::Param { .. })
            && let (Some(r), Some(v)) = (plan.assignments.get(&root), full.assignments.get(&view))
        {
            let slot = memory::BufferSlot {
                offset: r.offset + off,
                size: v.size,
            };
            plan.assignments.insert(view, slot);
        }
    }
    plan.arena_size = tail;
    Some((plan, slots))
}

#[derive(Clone)]
struct CpuExecutable {
    graph: Graph,
    arena: Arena,
    input_ids: HashMap<String, NodeId>,
    param_ids: HashMap<String, NodeId>,
    /// Per-node arena dtype. Lets set_param/run cast f32 ↔ F16/BF16
    /// when AutoMixedPrecision has rewritten the graph.
    node_dtypes: HashMap<NodeId, DType>,
    /// User-facing boundary dtypes (before f32 promotion for CPU exec).
    io_manifest: cpu_low_precision::IoDtypeManifest,
    schedule: thunk::ThunkSchedule,
    // Pre-resolved: ordered list of (input_name, arena_byte_offset, max_elems, dtype)
    input_slots: Vec<(String, usize, usize, DType)>,
    /// Output (byte_offset, num_elements). dtype is in node_dtypes.
    output_slots: Vec<(usize, usize)>,
    /// Persistent buffer handles (KV-cache, optimizer state, etc.).
    /// Lives outside the arena and survives across run() calls.
    /// On run(): if a handle's name matches a graph input, the
    /// handle's data is used as the input.
    handles: HashMap<String, Vec<f32>>,
    /// Resident handles (`bind_gpu_handle`) whose graph-input slot in the
    /// arena is kept up to date in place: written once at bind, one row per
    /// `feed_kv_row`, and left alone by the per-run zeroing. Rewriting a
    /// padded KV cache into the arena every run cost O(bucket) per decoded
    /// token. The planner keeps Input slots live for the whole run, so nothing
    /// else writes them.
    arena_handles: std::collections::HashSet<String>,
    /// Resident KV row feeds: `(handle, output index)`. After a run,
    /// [`ExecutableGraph::feed_kv_row`] copies one row of each output into its
    /// handle, so a decode step moves the new token's K/V row instead of
    /// round-tripping the whole cache through the host.
    kv_row_feeds: Vec<(String, usize)>,
    /// Whole-tensor handle feeds (`set_gpu_handle_feed`): after each run,
    /// output `index` becomes handle `name` (and its resident input slot), so
    /// a training loop's state stays in the executable between steps.
    handle_feeds: Vec<(String, usize)>,
    /// Active-extent hint (`Some((actual, upper))`) for L1 bucketed
    /// dispatch. When set AND every thunk in the schedule is in
    /// `Thunk::safe_for_active_extent`, the executor processes only
    /// `actual / upper` of each kernel's work. Otherwise (or when
    /// `None`) runs at the full compiled extent. See PLAN L1.
    active_extent: Option<(usize, usize)>,
    moe_resident: Option<std::sync::Arc<[bool]>>,
    moe_resident_layers: Option<std::sync::Arc<Vec<std::sync::Arc<[bool]>>>>,
    moe_topk_capture: Option<std::sync::Arc<rlx_cpu::moe_topk_capture::MoeTopkCapture>>,
    /// Whether params + constants are already resident in the arena. While
    /// `true`, `restore_arena_baseline` zeros only the scratch buffers instead
    /// of re-zeroing + rewriting every param each run (which is O(params) and
    /// allocates a full params clone — catastrophic for multi-GB models).
    /// `set_param`/`set_param_typed` reset it to `false`.
    baseline_written: bool,
    /// The persistent byte ranges `restore_arena_baseline` keeps, sorted. They
    /// follow from the compiled layout and the persistent set alone, so they
    /// are computed on the first run instead of every run (a scan of every
    /// graph node plus a sort, per training step); cleared whenever
    /// `arena_handles` changes, which is the only part of the set that can.
    keep_ranges: Option<Vec<(usize, usize)>>,
    /// Params whose shared pages another executable had already filled
    /// ([`rlx_cpu::shared_params`]), so binding them again is redundant.
    shared_present: std::collections::HashSet<String>,
}

unsafe impl Send for CpuExecutable {}

impl CpuExecutable {
    /// `RLX_CPU_ARENA_REPORT=1`: attribute the arena's resident bytes to nodes,
    /// split persistent (Param/Input/Constant — live the whole run) vs scratch,
    /// so a bloated footprint can be traced to specific buffers.
    fn arena_report_if_requested(&self) {
        if !rlx_ir::env::flag("RLX_CPU_ARENA_REPORT") {
            return;
        }
        let mut rows: Vec<(usize, NodeId, bool)> = Vec::new();
        for node in self.graph.nodes() {
            if !self.arena.has_buffer(node.id) {
                continue;
            }
            let dt = self
                .node_dtypes
                .get(&node.id)
                .copied()
                .unwrap_or(DType::F32);
            let bytes = node.shape.num_elements().unwrap_or(0) * dt.size_bytes();
            let persistent = matches!(
                node.op,
                Op::Param { .. } | Op::Input { .. } | Op::Constant { .. }
            );
            rows.push((bytes, node.id, persistent));
        }
        rows.sort_by_key(|b| std::cmp::Reverse(b.0));
        let persist: usize = rows.iter().filter(|r| r.2).map(|r| r.0).sum();
        let scratch: usize = rows.iter().filter(|r| !r.2).map(|r| r.0).sum();
        eprintln!(
            "[arena-report] {} buffers, persistent={}MB scratch={}MB",
            rows.len(),
            persist >> 20,
            scratch >> 20
        );
        for (b, id, p) in rows.iter().take(15) {
            eprintln!("  {:>6}MB  node {:>5}  persistent={}", b >> 20, id, p);
        }
    }

    /// Per-node dump (mirror of rlx-wgpu's `RLX_WGPU_DUMP_NODES`) for
    /// cross-backend divergence bisection: each F32 node's max|x| + nonzero
    /// count in topo order. Diff against the wgpu dump to find the first
    /// diverging node. `RLX_CPU_DUMP_FLAT=<i>` also prints that flat element.
    fn dump_nodes_if_requested(&self) {
        self.arena_report_if_requested();
        if !rlx_ir::env::flag("RLX_CPU_DUMP_NODES") {
            return;
        }
        let limit = rlx_ir::env::parse_or("RLX_CPU_DUMP_NODES_LIMIT", 2000usize);
        let flat_probe = rlx_ir::env::parse_or::<usize>("RLX_CPU_DUMP_FLAT", usize::MAX);
        eprintln!("[rlx-cpu-dump] per-node max |x| (topo order, limit={limit})");
        let buf = self.arena.raw_buf();
        // `RLX_CPU_DUMP_NODE_DATA=<id>[,<id>...]` writes each node's raw f32
        // buffer to `$RLX_CPU_DUMP_DIR/node_<id>.f32`. Unlike the summary loop
        // below this does not skip Param/Reshape, so a matmul's weights can be
        // pulled out and the op recomputed in f64 to decide which backend is
        // right when two disagree.
        if let Some(spec) = rlx_ir::env::var("RLX_CPU_DUMP_NODE_DATA") {
            let dir = rlx_ir::env::var("RLX_CPU_DUMP_DIR").unwrap_or_else(|| "/tmp".into());
            for want in spec.split(',').filter_map(|t| t.trim().parse::<u32>().ok()) {
                let Some(node) = self.graph.nodes().iter().find(|n| n.id.0 == want) else {
                    continue;
                };
                if !self.arena.has_buffer(node.id) {
                    continue;
                }
                let off = self.arena.byte_offset(node.id);
                let n = node.shape.num_elements().unwrap_or(0);
                let data: &[f32] = unsafe {
                    std::slice::from_raw_parts(buf.as_ptr().add(off).aligned_cast::<f32>(), n)
                };
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let path = format!("{dir}/node_{want}.f32");
                match std::fs::write(&path, &bytes) {
                    Ok(()) => eprintln!(
                        "[rlx-cpu-dump] wrote {path} ({n} f32) byte_range=[{off}, {})",
                        off + n * 4
                    ),
                    Err(e) => eprintln!("[rlx-cpu-dump] {path}: {e}"),
                }
            }
        }
        let mut shown = 0usize;
        let (mut no_buf, mut skipped_op, mut not_f32) = (0usize, 0usize, 0usize);
        for (i, node) in self.graph.nodes().iter().enumerate() {
            if !self.arena.has_buffer(node.id) {
                no_buf += 1;
                continue;
            }
            if matches!(
                node.op,
                rlx_ir::Op::Input { .. }
                    | rlx_ir::Op::Param { .. }
                    | rlx_ir::Op::Constant { .. }
                    | rlx_ir::Op::Reshape { .. }
                    | rlx_ir::Op::Cast { .. }
            ) {
                skipped_op += 1;
                continue;
            }
            if self
                .node_dtypes
                .get(&node.id)
                .copied()
                .unwrap_or(DType::F32)
                != DType::F32
            {
                not_f32 += 1;
                continue;
            }
            let off = self.arena.byte_offset(node.id);
            let n = node.shape.num_elements().unwrap_or(0);
            let data: &[f32] = unsafe {
                std::slice::from_raw_parts(buf.as_ptr().add(off).aligned_cast::<f32>(), n)
            };
            let max = data.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let nz = data.iter().filter(|&&v| v != 0.0).count();
            // f64 sum: max/tail are single-element summaries and two tensors can
            // share both while differing elsewhere, which hides the real first
            // divergence. A whole-tensor sum does not.
            let sum: f64 = data.iter().map(|&v| v as f64).sum();
            // Max over the LAST row (final index of the second-to-last axis).
            // Cross-backend divergences often sit in the tail token only, where
            // the whole-tensor max is dominated by other rows and matches.
            let row = node
                .shape
                .dims()
                .last()
                .and_then(|d| match d {
                    rlx_ir::Dim::Static(n) => Some(*n),
                    rlx_ir::Dim::Dynamic(_) => None,
                })
                .unwrap_or(data.len())
                .max(1);
            let tail = data
                .len()
                .checked_sub(row)
                .map(|o| data[o..].iter().fold(0f32, |m, &v| m.max(v.abs())))
                .unwrap_or(max);
            // Sum of |v| over the tail row. A LayerNorm row sums to ~0, so a
            // plain sum cancels and hides real differences; this does not.
            let tabs: f64 = data
                .len()
                .checked_sub(row)
                .map(|o| data[o..].iter().map(|&v| v.abs() as f64).sum())
                .unwrap_or(0.0);
            let flat_s = if flat_probe < data.len() {
                format!(" flat[{flat_probe}]={:.6}", data[flat_probe])
            } else {
                String::new()
            };
            eprintln!(
                "  [{i:>3}] in={:?} id={:?} name={:?} {:?} shape={:?} max={max:.6} tail={tail:.6} sum={sum:.6} tabs={tabs:.6} nonzero={nz}/{}{flat_s}",
                node.inputs.iter().map(|n| n.0).collect::<Vec<_>>(),
                node.id,
                node.name,
                node.op,
                node.shape.dims(),
                data.len()
            );
            // `RLX_CPU_ROW_TABS=<node_id>`: per-row sum of |v| for one node.
            // Lets a GPU tail row be searched for among ALL the reference rows —
            // if it matches a different row exactly, the kernel is indexing
            // wrong rather than computing wrong.
            if rlx_ir::env::parse_or::<u32>("RLX_CPU_ROW_TABS", u32::MAX) == node.id.0 {
                for (r, chunk) in data.chunks(row).enumerate() {
                    let t: f64 = chunk.iter().map(|&v| v.abs() as f64).sum();
                    eprintln!("  rowtabs node={} row={r} tabs={t:.6}", node.id.0);
                }
            }
            shown += 1;
            if shown >= limit {
                break;
            }
        }
        eprintln!(
            "[rlx-cpu-dump] nodes={} shown={shown} no_buffer={no_buf} skipped_op={skipped_op} not_f32={not_f32}",
            self.graph.nodes().len()
        );
    }

    /// Write a f32 input slice into the arena, casting to the node's dtype.
    /// How a node is actually *stored*, which is not always its declared dtype.
    ///
    /// The lane rule the fused regions already follow
    /// (`thunk::types::LaneKind::resolve`): a slot's width is what the memory
    /// plan assigned, and a 4-byte slot holding an `F16`/`BF16`-typed node
    /// contains a widened `f32`. `plan_memory_native_in_order` widens half
    /// *activations* to f32 (`ArenaWidthPolicy::NativeHalfWidened`) because the
    /// thunks compute in f32; half *params* stay packed at 2 B.
    ///
    /// Reading the declared dtype instead — which these two used to do — writes
    /// 2 B/elem into a 4 B/elem slot and reads it back as pairs of halves:
    ///
    /// ```text
    /// [1,2,3,4] into a BF16 input, + 0  ->  [2.0038757, 4.007843, 0.0, 0.0]
    /// ```
    fn storage_dtype(&self, id: NodeId) -> DType {
        let declared = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
        if !matches!(declared, DType::F16 | DType::BF16) {
            return declared;
        }
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        if n_elems == 0 {
            return declared;
        }
        match self.arena.byte_size(id) / n_elems {
            2 => declared,   // packed at its true width
            _ => DType::F32, // widened by the plan
        }
    }

    fn write_input(&mut self, id: NodeId, data: &[f32]) {
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id);
        let buf = self.arena.raw_buf_mut();
        let elem_size = dtype.size_bytes();
        let max_elems = (buf.len() - off) / elem_size;
        unsafe {
            write_f32_as(buf.as_mut_ptr().add(off), dtype, data, max_elems);
        }
    }

    /// Write `data` into a node's arena buffer starting at element `start`
    /// (cast to its storage dtype). Ignored past the end of the tensor.
    fn write_input_elems(&mut self, id: NodeId, start: usize, data: &[f32]) {
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        if start + data.len() > n_elems {
            return;
        }
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id) + start * dtype.size_bytes();
        let buf = self.arena.raw_buf_mut();
        unsafe {
            write_f32_as(buf.as_mut_ptr().add(off), dtype, data, data.len());
        }
    }

    /// Read a node's arena bytes back as Vec<f32>, casting from how it is
    /// *stored* (see [`Self::storage_dtype`]), not from what it is declared.
    fn read_output(&self, id: NodeId) -> Vec<f32> {
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        if let Some(v) = self.read_byte_slot(id, 0, n_elems) {
            return v;
        }
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id);
        let buf = self.arena.raw_buf();
        unsafe { read_as_f32(buf.as_ptr().add(off), dtype, n_elems) }
    }

    /// A Bool / U8 / I8 node whose slot is one byte per element (the kernel
    /// wrote codes, e.g. `Compare` into its Bool output): `len` elements from
    /// `start` as numbers. `None` for a widened slot, which the f32 read
    /// covers. Reading such a slot as f32 strode four elements per value — an
    /// x86 `Eq` mask of 64 came back with 23 wrong entries, read past its end.
    fn read_byte_slot(&self, id: NodeId, start: usize, len: usize) -> Option<Vec<f32>> {
        let dt = self.node_dtypes.get(&id).copied()?;
        if !matches!(dt, DType::Bool | DType::U8 | DType::I8) {
            return None;
        }
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        if n_elems == 0 || self.arena.byte_size(id) >= n_elems * 4 {
            return None;
        }
        let off = self.arena.byte_offset(id) + start;
        let bytes = self.arena.raw_buf().get(off..off + len)?;
        Some(
            bytes
                .iter()
                .map(|&b| match dt {
                    DType::Bool => f32::from(u8::from(b != 0)),
                    DType::I8 => b as i8 as f32,
                    _ => b as f32,
                })
                .collect(),
        )
    }

    /// `len` elements of a node's arena buffer starting at element `start`,
    /// cast from their storage dtype. `None` past the end of the tensor.
    fn read_node_elems(&self, id: NodeId, start: usize, len: usize) -> Option<Vec<f32>> {
        let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
        if start.checked_add(len)? > n_elems {
            return None;
        }
        if let Some(v) = self.read_byte_slot(id, start, len) {
            return Some(v);
        }
        let dtype = self.storage_dtype(id);
        let off = self.arena.byte_offset(id) + start * dtype.size_bytes();
        let buf = self.arena.raw_buf();
        Some(unsafe { read_as_f32(buf.as_ptr().add(off), dtype, len) })
    }

    /// The input slot that holds resident handle `name` (see `arena_handles`).
    fn in_place_handle(&self, name: &str) -> Option<NodeId> {
        self.arena_handles
            .contains(name)
            .then(|| self.input_ids.get(name).copied())
            .flatten()
    }

    /// Write inputs and execute: persistent handles first (they act as default
    /// inputs), then the explicit `inputs`, which override handles of the same
    /// name. Then sync any handle named after an output (`out{idx}`).
    fn execute(&mut self, inputs: &[(&str, &[f32])]) {
        self.restore_arena_baseline();
        // 1. Handles. Taken out of the map while written so a resident KV
        //    cache is copied into the arena once per run, not cloned first.
        let handle_names: Vec<String> = self
            .handles
            .keys()
            .filter(|n| !self.arena_handles.contains(*n))
            .cloned()
            .collect();
        for name in handle_names {
            if let Some(&id) = self.input_ids.get(&name)
                && self.arena.has_buffer(id)
                && let Some(data) = self.handles.remove(&name)
            {
                self.write_input(id, &data);
                self.handles.insert(name, data);
            }
        }
        // 2. Explicit per-call inputs override handles. An in-place handle
        //    whose slot this overwrites goes back to being rewritten per run.
        for &(name, data) in inputs {
            if let Some(&id) = self.input_ids.get(name)
                && self.arena.has_buffer(id)
            {
                if self.arena_handles.remove(name) {
                    self.keep_ranges = None;
                    let held = self.read_output(id);
                    self.handles.insert(name.to_string(), held);
                }
                self.write_input(id, data);
            }
        }

        // Active-extent fast-path (PLAN L1): if hinted AND every thunk
        // in the schedule supports it, run scaled. Otherwise fall back
        // to full-extent dispatch — preserves correctness when the
        // schedule contains a thunk that hasn't yet been wired in.
        let active_used = if let Some((actual, upper)) = self.active_extent {
            thunk::execute_thunks_active(&self.schedule, self.arena.raw_buf_mut(), actual, upper)
        } else {
            false
        };
        if !active_used {
            // Execute via pre-compiled thunks (zero per-node dispatch overhead)
            thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        }

        self.dump_nodes_if_requested();

        // 3. Sync any handle whose name matches a graph OUTPUT —
        //    KV-cache pattern: outputs flow back into the same-named
        //    handle for the next iteration.
        for (idx, &out_id) in self.graph.outputs.iter().enumerate() {
            let name = format!("out{idx}");
            if self.handles.contains_key(&name) {
                let v = self.read_output(out_id);
                self.handles.insert(name, v);
            }
        }
        // 4. Fed handles: the whole output becomes the handle and, for a
        //    resident one, its input slot (the next run reads it in place).
        //    Read every output first: a fed output may sit in an input slot.
        let fed: Vec<(String, Vec<f32>)> = self
            .handle_feeds
            .iter()
            .filter_map(|(name, idx)| {
                let &out_id = self.graph.outputs.get(*idx)?;
                Some((name.clone(), self.read_output(out_id)))
            })
            .collect();
        for (name, v) in fed {
            match self.in_place_handle(&name) {
                Some(id) => self.write_input(id, &v),
                None => {
                    self.handles.insert(name, v);
                }
            }
        }
    }
}

impl ExecutableGraph for CpuExecutable {
    fn param_already_set(&self, name: &str) -> bool {
        self.shared_present.contains(name)
    }

    fn has_param(&self, name: &str) -> Option<bool> {
        // Where `set_param` writes: the param's arena slot.
        Some(self.param_ids.get(name).is_some_and(|&id| self.arena.has_buffer(id)))
    }

    fn capabilities(&self) -> crate::ExecutableCapabilities {
        crate::ExecutableCapabilities {
            clone: true,
            moe: true,
            // `bind_handle` / `read_handle` are implemented below and return
            // real data; the flag said otherwise.
            persistent_handles: true,
            // Resident KV: handles live in the executable and the row feed
            // folds one output row into them per step (see below).
            gpu_handles: true,
            kv_resident: true,
            typed_io: true,
            active_extent: true,
            ..crate::ExecutableCapabilities::NONE
        }
    }

    fn clone_box(&self) -> Box<dyn ExecutableGraph> {
        Box::new(self.clone())
    }
    fn set_param(&mut self, name: &str, data: &[f32]) {
        // Params live solely in the arena (dedicated, never-aliased slots, see
        // the memory planner) — no redundant CPU-side copy is kept, which would
        // double the weight footprint for multi-GB models.
        // Cast f32 → arena dtype when the param has been rewritten to F16/BF16.
        if let Some(&id) = self.param_ids.get(name)
            && self.arena.has_buffer(id)
        {
            let dtype = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
            let off = self.arena.byte_offset(id);
            let buf = self.arena.raw_buf_mut();
            let elem_size = dtype.size_bytes();
            let max_elems = (buf.len() - off) / elem_size;
            unsafe {
                write_typed_from_f32(buf.as_mut_ptr().add(off), dtype, data, max_elems);
            }
        }
    }

    fn set_param_range(&mut self, name: &str, byte_offset: usize, data: &[u8]) -> bool {
        // Paged-MoE residency: rewrite ONE expert slot of a large bank instead
        // of re-uploading the bank. Without this the caller has to assemble the
        // whole gathered bank in a Vec and hand it over, copying every active
        // byte twice — at GLM-5.3-Flash scale ~2 GB of redundant memcpy per
        // token, and CPU is the backend the cluster planner assigns paged
        // stages to most often.
        let Some(&id) = self.param_ids.get(name) else {
            return false;
        };
        if !self.arena.has_buffer(id) {
            return false;
        }
        // The bytes go in verbatim, and the signature carries no dtype to check
        // them against. A param that AMP rewrote to F16/BF16 would be silently
        // corrupted by F32 bytes, so refuse anything but F32 storage and let
        // the caller take the whole-buffer path, which does convert. U8 is the
        // exception: a packed quant blob is stored byte for byte, so a slot
        // write of packed expert bytes (paged GGUF MoE) is exact.
        if !matches!(
            self.node_dtypes.get(&id).copied().unwrap_or(DType::F32),
            DType::F32 | DType::U8
        ) {
            return false;
        }
        // Bound to the PARAM, not to the arena: params sit in a shared buffer,
        // so an over-long write does not fault — it lands in whichever tensor
        // is next and corrupts it silently.
        let size = self.arena.byte_size(id);
        let Some(end) = byte_offset.checked_add(data.len()) else {
            return false;
        };
        if end > size {
            return false;
        }
        let off = self.arena.byte_offset(id);
        self.arena.raw_buf_mut()[off + byte_offset..off + end].copy_from_slice(data);
        true
    }

    fn run(&mut self, inputs: &[(&str, &[f32])]) -> Vec<Vec<f32>> {
        self.execute(inputs);
        self.graph
            .outputs
            .iter()
            .map(|&out_id| self.read_output(out_id))
            .collect()
    }

    /// Read back only `read_indices` (compacted, like the default): a resident
    /// decode step reads the logits and leaves the K/V outputs in the arena
    /// for `feed_kv_row` / `read_output_row`.
    fn run_read_outputs(
        &mut self,
        inputs: &[(&str, &[f32])],
        read_indices: Option<&[usize]>,
    ) -> Vec<Vec<f32>> {
        let Some(ix) = read_indices else {
            return self.run(inputs);
        };
        self.execute(inputs);
        ix.iter()
            .filter_map(|&i| self.graph.outputs.get(i).map(|&id| self.read_output(id)))
            .collect()
    }

    fn run_raw(&mut self, inputs: &[(&str, &[f32])]) -> Vec<(*const f32, usize)> {
        self.restore_arena_baseline();
        // Copy inputs by name (HashMap lookup), casting to arena dtype.
        for &(name, data) in inputs {
            if let Some(&id) = self.input_ids.get(name)
                && self.arena.has_buffer(id)
            {
                self.write_input(id, data);
            }
        }
        thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        // Note: pointers are raw arena bytes — for F16 outputs, callers
        // must read 2 bytes/elem, not 4. run() is the safe path for
        // mixed precision; run_raw() is only meaningful for F32.
        self.graph
            .outputs
            .iter()
            .map(|&out_id| {
                let (ptr, len) = self.arena.raw_ptr(out_id);
                (ptr as *const f32, len)
            })
            .collect()
    }

    /// Fastest path: inputs by index (matching input_slots order), zero-copy output.
    /// No HashMap, no name matching, no Vec allocation. Casts f32 input
    /// to F16/BF16 if the input slot's dtype was rewritten.
    fn run_slots(&mut self, inputs: &[&[f32]]) -> &[(usize, usize)] {
        self.restore_arena_baseline();
        let buf = self.arena.raw_buf_mut();
        for (i, &data) in inputs.iter().enumerate() {
            if i < self.input_slots.len() {
                let (_, off, max_len, dtype) = &self.input_slots[i];
                unsafe {
                    write_typed_from_f32(buf.as_mut_ptr().add(*off), *dtype, data, *max_len);
                }
            }
        }
        thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        &self.output_slots
    }

    fn arena_ptr(&self) -> *const u8 {
        self.arena.raw_buf_mut_ptr()
    }

    fn bind_handle(&mut self, name: &str, data: &[f32]) -> bool {
        // Persistent buffer: stored separately from arena, survives run().
        // If the name matches a graph input, run() will use this data
        // as the input. If the graph also writes back to this name (via
        // an output binding pattern), read_handle returns the latest.
        self.handles.insert(name.to_string(), data.to_vec());
        if self.arena_handles.remove(name) {
            self.keep_ranges = None;
        }
        true
    }

    fn read_handle(&self, name: &str) -> Option<Vec<f32>> {
        match self.in_place_handle(name) {
            Some(id) => Some(self.read_output(id)),
            None => self.handles.get(name).cloned(),
        }
    }

    // ── Resident KV ─────────────────────────────────────────────────────
    // On the CPU the arena IS host memory, so "resident" means the cache
    // lives in the executable (a persistent handle) instead of being padded,
    // passed in and read back whole by the caller every step.

    fn bind_gpu_handle(&mut self, name: &str, data: &[f32]) -> bool {
        let Some(&id) = self
            .input_ids
            .get(name)
            .filter(|id| self.arena.has_buffer(**id))
        else {
            return self.bind_handle(name, data);
        };
        self.write_input(id, data);
        // The slot is the handle: a second copy would double a long cache.
        self.handles.insert(name.to_string(), Vec::new());
        if self.arena_handles.insert(name.to_string()) {
            self.keep_ranges = None;
        }
        true
    }

    fn has_gpu_handle(&self, name: &str) -> bool {
        self.handles.contains_key(name)
    }

    fn set_gpu_handle_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        if output_index >= self.graph.outputs.len() {
            return false;
        }
        self.handle_feeds.retain(|(h, _)| h != handle_name);
        self.handle_feeds
            .push((handle_name.to_string(), output_index));
        true
    }

    fn read_gpu_handle(&self, name: &str) -> Option<Vec<f32>> {
        self.read_handle(name)
    }

    fn read_gpu_handle_row(&self, name: &str, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        let start = row.checked_mul(row_inner)?;
        if let Some(id) = self.in_place_handle(name) {
            return self.read_node_elems(id, start, row_inner);
        }
        let h = self.handles.get(name)?;
        h.get(start..start.checked_add(row_inner)?)
            .map(<[f32]>::to_vec)
    }

    fn update_gpu_handle_slice(&mut self, name: &str, offset: usize, data: &[f32]) -> bool {
        let Some(end) = offset.checked_add(data.len()) else {
            return false;
        };
        if let Some(id) = self.in_place_handle(name) {
            let fits = self.graph.node(id).shape.num_elements() >= Some(end);
            self.write_input_elems(id, offset, data);
            return fits;
        }
        match self
            .handles
            .get_mut(name)
            .and_then(|h| h.get_mut(offset..end))
        {
            Some(slot) => slot.copy_from_slice(data),
            None => return false,
        }
        true
    }

    fn register_kv_row_feed(&mut self, handle_name: &str, output_index: usize) -> bool {
        self.kv_row_feeds.retain(|(h, _)| h != handle_name);
        self.kv_row_feeds
            .push((handle_name.to_string(), output_index));
        true
    }

    /// Copy row `src_row` of each fed output into its handle at `dst_row`. A
    /// `dst_row` past the handle (the step that fills a bucket) is skipped:
    /// the caller rebinds from its host mirror on the bucket change.
    fn feed_kv_row(&mut self, src_row: usize, dst_row: usize, row_elems: usize) -> bool {
        let feeds = std::mem::take(&mut self.kv_row_feeds);
        for (handle, out_idx) in &feeds {
            let Some(&out_id) = self.graph.outputs.get(*out_idx) else {
                continue;
            };
            let Some(row) = self.read_node_elems(out_id, src_row * row_elems, row_elems) else {
                continue;
            };
            self.update_gpu_handle_slice(handle, dst_row * row_elems, &row);
        }
        self.kv_row_feeds = feeds;
        true
    }

    fn read_output_row(&self, out_idx: usize, row: usize, row_inner: usize) -> Option<Vec<f32>> {
        let &out_id = self.graph.outputs.get(out_idx)?;
        self.read_node_elems(out_id, row.checked_mul(row_inner)?, row_inner)
    }

    fn set_active_extent(&mut self, extent: Option<(usize, usize)>) {
        self.active_extent = extent;
    }

    fn release_scratch(&mut self) {
        self.release_scratch_pages();
    }

    fn set_rng(&mut self, rng: rlx_ir::RngOptions) {
        *self.schedule.rng.write().unwrap() = rng;
    }

    fn rng(&self) -> rlx_ir::RngOptions {
        *self.schedule.rng.read().unwrap()
    }

    fn set_moe_resident_experts(&mut self, mask: &[bool]) {
        self.moe_resident_layers = None;
        self.schedule.moe_resident_layers = None;
        self.moe_resident = Some(Arc::from(mask));
        self.schedule.moe_resident = self.moe_resident.clone();
    }

    fn set_moe_resident_experts_per_layer(&mut self, masks: &[&[bool]]) {
        self.moe_resident = None;
        self.schedule.moe_resident = None;
        let layers: Vec<Arc<[bool]>> = masks.iter().map(|m| Arc::from(*m)).collect();
        let arc = Arc::new(layers);
        self.moe_resident_layers = Some(arc.clone());
        self.schedule.moe_resident_layers = Some(arc);
    }

    fn enable_moe_topk_capture(&mut self, num_experts: usize) -> bool {
        let cap = rlx_cpu::moe_topk_capture::MoeTopkCapture::new(num_experts);
        self.moe_topk_capture = Some(cap.clone());
        self.schedule.moe_topk_capture = Some(cap);
        true
    }

    fn take_moe_topk_capture(&mut self) -> Option<Vec<Vec<u32>>> {
        let cap = self.moe_topk_capture.as_ref()?;
        let layers = cap.take_layers();
        if layers.is_empty() {
            None
        } else {
            Some(layers)
        }
    }

    fn take_moe_residency_stats(&mut self) -> Option<crate::MoeResidencyStats> {
        rlx_cpu::moe_residency::take_last_forward_stats()
    }

    /// Typed param upload. F32 / F16 / BF16 go through the existing
    /// widen-to-f32 path (the CPU arena is historically f32 with
    /// optional half-precision rewrite). F64 (and any future
    /// non-widenable dtype) lands directly in the arena as bytes —
    /// the f32 path would lose precision.
    fn set_param_typed(&mut self, name: &str, data: &[u8], dtype: rlx_ir::DType) {
        if matches!(dtype, DType::F64 | DType::I64 | DType::I32 | DType::U32) {
            self.set_param_bytes(name, data, dtype);
            return;
        }
        // U8 / I8 raw byte tensors: opaque storage for the GGUF
        // K-quant `Op::DequantMatMul` path (weights stay packed
        // in the arena). One arena byte = one element.
        if matches!(dtype, DType::U8 | DType::I8) {
            self.set_param_bytes(name, data, dtype);
            return;
        }
        // Weights kept in half precision go in as they are, without being
        // widened and narrowed again.
        let stored = self.param_ids.get(name).copied();
        let same = stored.is_some_and(|id| {
            self.node_dtypes.get(&id) == Some(&dtype)
                && self.arena.has_buffer(id)
                && self.arena.byte_size(id) >= data.len()
        });
        if same && matches!(dtype, DType::F16 | DType::BF16) {
            self.set_param_bytes(name, data, dtype);
        } else if dtype == DType::F32 {
            let s = rlx_ir::bytes::decode_le::<f32>(data);
            self.set_param(name, s.as_ref());
        } else {
            let f32_buf = super::widen_bytes_to_f32(data, dtype);
            self.set_param(name, &f32_buf);
        }
    }

    /// Typed run with mixed-dtype inputs/outputs.
    ///
    /// For each input: if its declared graph dtype matches the
    /// caller's bytes, we write directly into the arena (zero
    /// precision loss — F64 stays F64). For F32 with a half-precision
    /// arena rewrite, we widen as before. F16/BF16 callers go
    /// through the existing widen path.
    ///
    /// Outputs are read straight from the arena in the graph node's
    /// declared dtype — F64 outputs come back as 8 bytes/element,
    /// F32 as 4, etc.
    fn run_typed(
        &mut self,
        inputs: &[(&str, &[u8], rlx_ir::DType)],
    ) -> Vec<(Vec<u8>, rlx_ir::DType)> {
        // Decide: are *all* inputs F64? If so, use the direct-byte
        // path for everything and skip the f32 widening machinery
        // entirely. Mixed dtype graphs (F32 + F64) take the
        // per-input dispatch route below.
        let all_f64 = !inputs.is_empty() && inputs.iter().all(|(_, _, dt)| *dt == DType::F64);

        if all_f64 {
            for (name, data, _) in inputs {
                if let Some(&id) = self.input_ids.get(*name) {
                    if !self.arena.has_buffer(id) {
                        continue;
                    }
                    let off = self.arena.byte_offset(id);
                    let buf = self.arena.raw_buf_mut();
                    let n = data.len();
                    debug_assert!(
                        off + n <= buf.len(),
                        "run_typed: input '{name}' overflows arena slot"
                    );
                    buf[off..off + n].copy_from_slice(data);
                }
            }
            thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
        } else {
            // Mixed-dtype path: dtypes that survive untouched
            // through the f32-aliased arena (F64, I32, I64, U32)
            // go in as bytes; F32 routes through widen-to-f32 + run.
            let mut f32_owned: Vec<(String, Vec<f32>)> = Vec::new();
            for (name, data, dt) in inputs {
                let direct = matches!(
                    *dt,
                    DType::F64 | DType::I32 | DType::I64 | DType::U32 | DType::C64 | DType::C128
                );
                if direct {
                    if let Some(&id) = self.input_ids.get(*name) {
                        if !self.arena.has_buffer(id) {
                            continue;
                        }
                        let off = self.arena.byte_offset(id);
                        let buf = self.arena.raw_buf_mut();
                        buf[off..off + data.len()].copy_from_slice(data);
                    }
                } else {
                    let v = super::widen_bytes_to_f32(data, *dt);
                    f32_owned.push((name.to_string(), v));
                }
            }
            for (name, data) in &f32_owned {
                if let Some(&id) = self.input_ids.get(name.as_str()) {
                    if self.arena.has_buffer(id) {
                        self.write_input(id, data);
                    }
                }
            }
            let active_used = if let Some((actual, upper)) = self.active_extent {
                thunk::execute_thunks_active(
                    &self.schedule,
                    self.arena.raw_buf_mut(),
                    actual,
                    upper,
                )
            } else {
                false
            };
            if !active_used {
                thunk::execute_thunks(&self.schedule, self.arena.raw_buf_mut());
            }
        }

        self.dump_nodes_if_requested();

        // Read outputs in declared boundary dtypes.
        self.graph
            .outputs
            .iter()
            .enumerate()
            .map(|(idx, &id)| {
                let exec_dtype = self.graph.node(id).shape.dtype();
                let declared = self.io_manifest.output_dtype(idx, exec_dtype);
                // F16/BF16 are deliberately absent: under
                // `ArenaWidthPolicy::NativeHalfWidened` a half *activation*
                // occupies f32 width and holds f32 bits, because that is what
                // the thunks compute in. Reading `n_elems * 2` raw bytes here
                // would take half the buffer and call it the answer. They fall
                // through to the f32 read + `narrow_f32_to_bytes` below, which
                // emits the declared boundary dtype.
                // Every other dtype sits in the arena at its own width
                // (U8 / Bool / I8 / I16 included: read through the f32 view
                // they came back as f32 bytes labelled U8).
                if !matches!(exec_dtype, DType::F32 | DType::F16 | DType::BF16) {
                    let n_elems = self.graph.node(id).shape.num_elements().unwrap_or(0);
                    let n_bytes = n_elems * exec_dtype.size_bytes();
                    let off = self.arena.byte_offset(id);
                    let bytes = self.arena.raw_buf()[off..off + n_bytes].to_vec();
                    return (bytes, declared);
                }
                let f32_vals = self.read_output(id);
                if declared != exec_dtype || matches!(declared, DType::F16 | DType::BF16) {
                    return (super::narrow_f32_to_bytes(&f32_vals, declared), declared);
                }
                let bytes = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                (bytes, declared)
            })
            .collect()
    }
}

impl CpuExecutable {
    /// Clear ephemeral (scratch) arena slots before each `run()`. Params are
    /// written into their dedicated, never-aliased arena slots by `set_param`
    /// and live for the whole execution, so they are NOT re-zeroed/rewritten
    /// here — only the intermediate buffers (which carry stale data from the
    /// previous pass) are zeroed. Compile-time constants are written once.
    ///
    /// This keeps the per-run cost O(scratch) instead of O(params): a previous
    /// version cloned + rewrote the entire (multi-GB) weight region every run,
    /// which made large models swap-thrash.
    /// Nodes whose arena bytes survive between runs: params, constants, and
    /// the inputs of resident handles kept in place (see `arena_handles`).
    fn persistent_ids(&self) -> std::collections::HashSet<NodeId> {
        let mut s: std::collections::HashSet<NodeId> = self.param_ids.values().copied().collect();
        for node in self.graph.nodes() {
            if matches!(node.op, Op::Constant { .. }) {
                s.insert(node.id);
            }
        }
        s.extend(
            self.arena_handles
                .iter()
                .filter_map(|name| self.input_ids.get(name).copied()),
        );
        s
    }

    /// Sorted, merged persistent (param + constant) byte ranges in the arena.
    /// These live for the whole execution; everything else is ephemeral scratch.
    /// Used by `release_scratch_pages` (returns the complement's pages to the
    /// OS), which is `cfg(unix)` — hence the same gate here.
    #[cfg(unix)]
    fn persistent_keep_ranges(&self) -> Vec<(usize, usize)> {
        let persistent = self.persistent_ids();
        let mut keep: Vec<(usize, usize)> = self
            .graph
            .nodes()
            .iter()
            .filter_map(|node| {
                let id = node.id;
                if !persistent.contains(&id) || !self.arena.has_buffer(id) {
                    return None;
                }
                let dtype = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
                let nbytes = node.shape.num_elements().unwrap_or(0) * dtype.size_bytes();
                let off = self.arena.byte_offset(id);
                Some((off, off + nbytes))
            })
            .collect();
        keep.sort_unstable();
        keep
    }

    /// Return the ephemeral (scratch) pages of the arena to the OS via
    /// `madvise(MADV_FREE)`, dropping resident RSS while this cached graph sits
    /// idle between pipeline stages. The arena's virtual allocation and its param
    /// bytes stay intact; only whole pages that fall ENTIRELY inside the scratch
    /// complement of the param ranges are advised, so weight bytes are never
    /// touched. The next run's `restore_arena_baseline` re-zeros scratch, so this
    /// is purely advisory and cannot affect correctness. Call it only when the
    /// graph won't run again immediately (e.g. a TTS pipeline finished with a
    /// subgraph) — never between the steps of a hot loop, or the pages just fault
    /// back in. No-op on non-unix.
    #[allow(unused_variables)]
    fn release_scratch_pages(&self) {
        #[cfg(unix)]
        {
            // 16 KiB covers Apple-silicon pages and is a multiple of 4 KiB, so
            // rounding to it yields valid page-aligned spans on 4 KiB hosts too.
            const PAGE: usize = 16 * 1024;
            let keep = self.persistent_keep_ranges();
            let base = self.arena.raw_buf_mut_ptr() as usize;
            let total = self.arena.size();
            // Walk the complement of `keep` = the scratch spans.
            let mut cursor = 0usize;
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for &(s, e) in &keep {
                let s = s.min(total);
                if cursor < s {
                    spans.push((cursor, s));
                }
                cursor = cursor.max(e.min(total));
            }
            if cursor < total {
                spans.push((cursor, total));
            }
            for (s, e) in spans {
                let a = (base + s).div_ceil(PAGE) * PAGE;
                let b = (base + e) / PAGE * PAGE;
                if b > a {
                    // macOS MADV_FREE (5) is lazy — it flags pages freeable but does
                    // NOT drop them from the physical footprint until memory
                    // pressure. MADV_FREE_REUSABLE (7) returns them to the OS now and
                    // decrements phys_footprint (the next access refaults). Linux
                    // MADV_DONTNEED (4) drops anonymous pages immediately and
                    // zero-fills on refault. Override with RLX_MADV to trade footprint
                    // for refault latency (e.g. RLX_MADV=5 for lazy/pressure-only).
                    #[cfg(target_os = "macos")]
                    const ADVICE: i32 = 7;
                    #[cfg(not(target_os = "macos"))]
                    const ADVICE: i32 = 4;
                    let advice = rlx_ir::env::var("RLX_MADV")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(ADVICE);
                    unsafe { madvise(a as *mut core::ffi::c_void, b - a, advice) };
                }
            }
        }
    }

    fn restore_arena_baseline(&mut self) {
        // Write compile-time constants into the arena once (a fresh arena is
        // zero-initialized; params are already resident via set_param).
        if !self.baseline_written {
            let constants: Vec<(NodeId, DType, Vec<u8>)> = self
                .graph
                .nodes()
                .iter()
                .filter_map(|node| {
                    if let Op::Constant { data } = &node.op
                        && self.arena.has_buffer(node.id)
                        && !data.is_empty()
                    {
                        Some((node.id, node.shape.dtype(), data.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            for (id, dtype, data) in constants {
                self.write_constant_to_arena(id, dtype, &data);
            }
            self.baseline_written = true;
        }

        // Zero everything EXCEPT the persistent (param + constant) byte ranges.
        //
        // We zero the *complement* of the persistent ranges rather than each
        // scratch node's exact byte span. That covers inter-slot padding and
        // arena gaps too — a kernel that over-reads its input into adjacent
        // alignment padding (common in SIMD reductions) would otherwise pick up
        // stale bytes from a previous run, since per-node zeroing only clears
        // `num_elements` and leaves the padding dirty. The cost stays O(arena −
        // params): for a 7B the params dominate the arena and are skipped, so
        // the swept region is tiny.
        if self.keep_ranges.is_none() {
            // Persistent slots (params + constants) — never zeroed.
            let persistent = self.persistent_ids();
            let mut keep: Vec<(usize, usize)> = self
                .graph
                .nodes()
                .iter()
                .filter_map(|node| {
                    let id = node.id;
                    if !persistent.contains(&id) || !self.arena.has_buffer(id) {
                        return None;
                    }
                    let dtype = self.node_dtypes.get(&id).copied().unwrap_or(DType::F32);
                    let nbytes = node.shape.num_elements().unwrap_or(0) * dtype.size_bytes();
                    let off = self.arena.byte_offset(id);
                    Some((off, off + nbytes))
                })
                .collect();
            keep.sort_unstable();
            self.keep_ranges = Some(keep);
        }
        let keep = self.keep_ranges.as_deref().unwrap_or_default();

        // `RLX_POISON_ARENA=1`: scratch starts as 0xFF (NaN) instead of zero,
        // so an output nothing wrote — a host-fallback no-op, say — reads NaN.
        let fill = if rlx_ir::env::flag("RLX_POISON_ARENA") {
            0xFF
        } else {
            0
        };
        let buf = self.arena.raw_buf_mut();
        let len = buf.len();
        let mut cursor = 0usize;
        for &(start, end) in keep {
            let start = start.min(len);
            if cursor < start {
                buf[cursor..start].fill(fill);
            }
            cursor = cursor.max(end.min(len));
        }
        if cursor < len {
            buf[cursor..len].fill(fill);
        }
    }

    fn write_constant_to_arena(&mut self, id: NodeId, dtype: DType, data: &[u8]) {
        match dtype {
            DType::F64
            | DType::F16
            | DType::BF16
            | DType::U8
            | DType::I8
            | DType::Bool
            | DType::I64
            | DType::I32
            | DType::U32 => {
                let off = self.arena.byte_offset(id);
                let buf = self.arena.raw_buf_mut();
                let n = buf.len().saturating_sub(off).min(data.len());
                buf[off..off + n].copy_from_slice(&data[..n]);
            }
            _ => {
                let buf = self.arena.slice_mut(id);
                let n_floats = data.len() / 4;
                let n = buf.len().min(n_floats);
                for i in 0..n {
                    let bytes = [
                        data[i * 4],
                        data[i * 4 + 1],
                        data[i * 4 + 2],
                        data[i * 4 + 3],
                    ];
                    buf[i] = f32::from_le_bytes(bytes);
                }
            }
        }
    }

    /// Direct-byte param upload — copies caller's bytes into the
    /// arena slot for the named param without any dtype conversion.
    /// Used by `set_param_typed` for dtypes that f32-widening would
    /// corrupt (F64). Caller is responsible for matching the param's
    /// declared graph dtype.
    fn set_param_bytes(&mut self, name: &str, data: &[u8], _dtype: rlx_ir::DType) {
        // Byte-backed params also live solely in the arena (no CPU-side copy).
        self.write_param_bytes_to_arena(name, data);
    }

    fn write_param_bytes_to_arena(&mut self, name: &str, data: &[u8]) {
        if let Some(&id) = self.param_ids.get(name)
            && self.arena.has_buffer(id)
        {
            let off = self.arena.byte_offset(id);
            let buf = self.arena.raw_buf_mut();
            debug_assert!(
                off + data.len() <= buf.len(),
                "set_param_bytes: '{name}' would overflow arena slot"
            );
            buf[off..off + data.len()].copy_from_slice(data);
        }
    }
}

/// `src` written into a slot of `dtype`. On this backend an I32 / U32 / I64
/// tensor holds its integers as integers (`rlx_cpu::int_storage`), so f32
/// values for one are converted, not written as f32 bits; every other dtype
/// is as `write_typed_from_f32`.
///
/// # Safety
/// `dst` must have room for `max_elems` elements of `dtype`.
unsafe fn write_f32_as(dst: *mut u8, dtype: DType, src: &[f32], max_elems: usize) {
    let n = src.len().min(max_elems);
    match dtype {
        DType::I32 => {
            let d = dst.aligned_cast::<i32>();
            for (i, v) in src[..n].iter().enumerate() {
                unsafe { d.add(i).write_unaligned(*v as i32) };
            }
        }
        DType::U32 => {
            let d = dst.aligned_cast::<u32>();
            for (i, v) in src[..n].iter().enumerate() {
                unsafe { d.add(i).write_unaligned(*v as u32) };
            }
        }
        // An I64 slot is 8 bytes: an f32 there was half a value.
        DType::I64 => {
            let d = dst.aligned_cast::<i64>();
            for (i, v) in src[..n].iter().enumerate() {
                unsafe { d.add(i).write_unaligned(*v as i64) };
            }
        }
        _ => unsafe { write_typed_from_f32(dst, dtype, src, max_elems) },
    }
}

/// `n` elements of a `dtype` slot as f32; the inverse of [`write_f32_as`].
///
/// # Safety
/// `src` must hold `n` elements of `dtype`.
unsafe fn read_as_f32(src: *const u8, dtype: DType, n: usize) -> Vec<f32> {
    match dtype {
        DType::I32 => (0..n)
            .map(|i| unsafe { src.add(i * size_of::<i32>()).cast::<i32>().read_unaligned() } as f32)
            .collect(),
        DType::U32 => (0..n)
            .map(|i| unsafe { src.add(i * size_of::<u32>()).cast::<u32>().read_unaligned() } as f32)
            .collect(),
        DType::I64 => (0..n)
            .map(|i| unsafe { src.add(i * size_of::<i64>()).cast::<i64>().read_unaligned() } as f32)
            .collect(),
        _ => unsafe { read_typed_to_f32(src, dtype, n) },
    }
}
