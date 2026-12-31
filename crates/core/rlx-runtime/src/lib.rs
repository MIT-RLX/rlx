// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! RLX Runtime — the user-facing API.
//!
//! Provides a unified [`Session`] that compiles and executes IR graphs
//! on the selected backend. Backend selection is via Cargo features:
//!
//! ```toml
//! [dependencies]
//! rlx-runtime = { version = "0.1", features = ["cpu"] }                # CPU (default)
//! rlx-runtime = { version = "0.1", features = ["blas-accelerate"] }    # CPU + Apple Accelerate
//! rlx-runtime = { version = "0.1", features = ["blas-mkl"] }           # CPU + Intel MKL
//! # rlx-runtime = { version = "0.1", features = ["gpu"] }             # GPU via wgpu
//! # rlx-runtime = { version = "0.1", features = ["cuda"] }            # GPU via CUDA
//! ```
//!
//! # Example
//! ```rust,no_run
//! use rlx_runtime::*;
//! use rlx_ir::*;
//!
//! // Build a graph
//! let mut g = Graph::new("example");
//! let x = g.input("x", Shape::new(&[2, 4], DType::F32));
//! let w = g.param("w", Shape::new(&[4, 3], DType::F32));
//! let b = g.param("b", Shape::new(&[3], DType::F32));
//! let mm = g.matmul(x, w, Shape::new(&[2, 3], DType::F32));
//! let out = g.binary(op::BinaryOp::Add, mm, b, Shape::new(&[2, 3], DType::F32));
//! g.set_outputs(vec![out]);
//!
//! // Compile and execute
//! let session = Session::new(Device::Cpu);
//! let mut compiled = session.compile(g);
//! compiled.set_param("w", &[1.0f32; 12]);
//! compiled.set_param("b", &[0.0f32; 3]);
//! let result = compiled.run(&[("x", &[1.0f32; 8])]);
//! ```

// Driver-layer concerns (device, arena, handle, stream, buffer)
// live in rlx-driver as of plan #58; re-exported below so
// existing callers compile unchanged.
/// Declare which compiles belong to the same model, for backends that can share
/// parameter storage between executables.
///
/// A model that compiles several graphs (a prefill graph plus decode buckets)
/// otherwise re-uploads every weight per graph. Sharing that storage means
/// skipping the re-upload, which is only sound when the same parameter name and
/// size really is the same tensor — and nothing in a graph establishes that,
/// since parameter *content* arrives later via `set_param`. So the caller
/// declares it: pass a stable label per model (a weights path works well).
///
/// No-op unless a backend that supports sharing is compiled in. Today that is
/// CUDA, additionally gated behind `RLX_CUDA_SHARED_PARAMS=1`.
pub fn set_param_sharing_scope(label: &str) {
    #[cfg(feature = "cuda")]
    rlx_cuda::vmem::set_scope_from_label(label);
    #[cfg(not(feature = "cuda"))]
    let _ = label;
}

/// Let go of the device weights shared under `label` ([`with_param_sharing_scope`]).
///
/// CUDA and ROCm hold them for later compiles, so a model that is dropped keeps
/// its weights on the device until this is called. Executables still alive keep
/// theirs; the next compile under `label` uploads them again. No-op elsewhere:
/// CPU and Metal free shared weights with their last executable.
pub fn release_param_sharing_scope(label: &str) {
    #[cfg(feature = "cuda")]
    rlx_cuda::vmem::release_scope_label(label);
    #[cfg(feature = "rocm")]
    rlx_rocm::vmem::release_scope_label(label);
    let _ = label;
}

/// Keep at most `bytes` of the weights shared under `label` in `device`'s own
/// memory and the rest in host memory its kernels read over the bus: slower per
/// byte moved out, but a model a little too large still runs. `None` lifts the
/// limit. Call it before the first compile under `label`; it lasts across
/// [`release_param_sharing_scope`]. False, changing nothing, where the backend
/// cannot do it: anything but CUDA (12.2 or later, with
/// `RLX_CUDA_SHARED_PARAMS`).
pub fn set_param_sharing_device_limit(device: Device, label: &str, bytes: Option<usize>) -> bool {
    #[cfg(feature = "cuda")]
    if device == Device::Cuda {
        return rlx_cuda::set_shared_param_device_limit(label, bytes);
    }
    let _ = (device, label, bytes);
    false
}

/// A process-wide lock around scoped compiles, reentrant per thread.
mod scope_section {
    use std::cell::Cell;
    use std::sync::{Condvar, Mutex};
    use std::thread::ThreadId;

    static OWNER: Mutex<Option<ThreadId>> = Mutex::new(None);
    static FREE: Condvar = Condvar::new();

    thread_local! {
        static DEPTH: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) struct Section;

    pub(super) fn enter() -> Section {
        if DEPTH.with(Cell::get) == 0 {
            let me = std::thread::current().id();
            let mut owner = OWNER.lock().unwrap_or_else(|e| e.into_inner());
            while owner.is_some() {
                owner = FREE.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = Some(me);
        }
        DEPTH.with(|d| d.set(d.get() + 1));
        Section
    }

    impl Drop for Section {
        fn drop(&mut self) {
            let left = DEPTH.with(|d| {
                d.set(d.get() - 1);
                d.get()
            });
            if left == 0 {
                *OWNER.lock().unwrap_or_else(|e| e.into_inner()) = None;
                FREE.notify_all();
            }
        }
    }
}

/// Whether, on the CPU, a decode step of several tokens gives each the bits a
/// step of its own gives (`rlx_cpu::gguf_matmul::few_rows_match_one`: packed
/// GGUF weights, no BLAS, AVX-512).
pub fn cpu_few_rows_match_one() -> bool {
    #[cfg(feature = "cpu")]
    return rlx_cpu::gguf_matmul::few_rows_match_one();
    #[cfg(not(feature = "cpu"))]
    false
}

/// `f` with [`set_param_sharing_scope`]`(label)` in force, the scope before
/// it restored after: for a model that compiles its graphs at different times
/// (a package's prompt function and decode step), alongside other models
/// with their own scopes. The scope is process-wide, so compiles on other
/// threads during `f` see it too — which is why scoped sections are
/// serialized: two threads each running `f` under its own label would
/// otherwise compile under each other's label, and a weight is matched by
/// name, dtype and size alone, so one model would silently map the other's
/// weights. Nested calls on one thread do not wait on themselves.
pub fn with_param_sharing_scope<R>(label: &str, f: impl FnOnce() -> R) -> R {
    let _section = scope_section::enter();
    // CPU: large read-only weights on pages shared by the scope's executables
    // (`rlx_cpu::shared_params`); `RLX_CPU_SHARED_WEIGHTS=0` keeps a copy each.
    #[cfg(feature = "cpu")]
    let cpu_before = rlx_ir::env::var_result("RLX_CPU_SHARED_WEIGHTS")
        .map_or(true, |v| v != "0")
        .then(|| {
            let before = rlx_cpu::shared_params::scope();
            rlx_cpu::shared_params::set_scope(Some(label.to_string()));
            before
        });
    // Metal: one copy of each weight across the scope's executables, on
    // unified memory (`rlx_metal::shared_weights`); `RLX_METAL_SHARED_WEIGHTS=0`
    // keeps a copy per executable.
    #[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
    let metal_before = rlx_ir::env::var_result("RLX_METAL_SHARED_WEIGHTS")
        .map_or(true, |v| v != "0")
        .then(|| {
            let before = rlx_metal::shared_weights::scope();
            rlx_metal::shared_weights::set_scope(Some(label.to_string()));
            before
        });
    #[cfg(feature = "rocm")]
    let rocm_before = rlx_ir::env::var_result("RLX_ROCM_SHARED_PARAMS")
        .map_or(true, |v| v != "0")
        .then(|| {
            let before = rlx_rocm::vmem::scope();
            rlx_rocm::vmem::set_scope_from_label(label);
            before
        });
    #[cfg(feature = "cuda")]
    let out = {
        let before = rlx_cuda::vmem::scope();
        rlx_cuda::vmem::set_scope_from_label(label);
        let out = f();
        rlx_cuda::vmem::set_scope(before);
        out
    };
    #[cfg(not(feature = "cuda"))]
    let out = {
        let _ = label;
        f()
    };
    #[cfg(feature = "rocm")]
    if let Some(before) = rocm_before {
        rlx_rocm::vmem::set_scope(before);
    }
    #[cfg(all(feature = "metal", target_vendor = "apple", not(target_os = "watchos")))]
    if let Some(before) = metal_before {
        rlx_metal::shared_weights::set_scope(before);
    }
    #[cfg(feature = "cpu")]
    if let Some(before) = cpu_before {
        rlx_cpu::shared_params::set_scope(before);
    }
    out
}

/// Run `f` with strict f32 matmuls where a backend's default trades precision
/// for speed: CUDA's TF32 tensor cores (as `RLX_CUDA_NO_TF32=1` would, for
/// `f`'s duration). For a computation whose result is a discrete decision on
/// near-equal scores, such as a codec's nearest-codebook search, where TF32
/// moves enough values to change the codes. Elsewhere `f` runs as is.
///
/// Process-wide, like [`with_param_sharing_scope`]: work on other threads
/// during `f` runs strict too.
pub fn with_strict_f32<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "cuda")]
    {
        struct Restore(rlx_cuda::CudaRuntimeConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                rlx_cuda::install_runtime_config(self.0.clone());
            }
        }
        let before = rlx_cuda::runtime_config();
        if !before.matmul_parity_mode() {
            let mut strict = before.clone();
            strict.no_tf32 = true;
            rlx_cuda::install_runtime_config(strict);
            let _restore = Restore(before);
            return f();
        }
    }
    f()
}

// Host I/O writes tensors with `to_le_bytes` (and `.rlxp`/GGUF are
// little-endian on disk), while backend arenas read them in native order. That
// agreement only holds on little-endian hosts, so refuse to build elsewhere
// rather than compute on byte-swapped weights. `rlx_ir::bytes` itself is
// endian-correct; this is the runtime's assumption, not the decoder's.
#[cfg(target_endian = "big")]
compile_error!("rlx-runtime requires a little-endian target");

mod large_alloc;
pub use large_alloc::LargeUnmapAlloc;
pub mod aot_cache;
pub mod attn_mask;
pub mod backend;
pub mod backends_manifest;
pub mod browser;
pub mod browser_support;
pub mod capabilities;
pub mod check;
pub mod compile_cache;
pub mod compile_config;
pub mod compiled;
pub mod debug;
pub mod io_check;
pub mod job_slots;
pub use io_check::{IoError, TensorInfo};
pub mod try_compile;
pub use try_compile::CompileError;
// On-device (ANE) gradient-based training + MLUpdateTask eligibility probe.
#[cfg(all(feature = "coreml", feature = "training"))]
pub mod coreml_training;
pub mod cost;
mod cpu_low_precision;
mod deferred;
pub mod device_bench;
pub mod device_collectives;
pub mod device_ext;
pub mod device_parse;
pub mod device_policy;
/// Ship-graph distributed execution (build the worker once, run any model).
pub mod dist;
pub mod doctor;
pub mod expert_pool;
pub mod export;
pub mod graph_io;
pub mod hnsw;
pub mod hot_expert_cache;
#[cfg(feature = "hwprofile")]
pub mod hwprofile_select;
// Depends on `hwprofile_select::device_vram_bytes`, so it carries the same gate.
#[cfg(feature = "hwprofile")]
pub mod arena_budget;
pub mod binding_limit;
#[cfg(feature = "opengl")]
pub use binding_limit::webgl_texture_side;
pub use binding_limit::{
    binding_arena_bytes, binding_largest_tensor_bytes, device_binding_limit, device_stripe_reserve,
};
pub mod jacfwd;
pub mod kernel_trace;
pub mod kv_cache;
#[cfg(feature = "mmap-kv")]
pub mod kv_context_store;
pub mod kv_metrics;
pub mod kv_retention;
pub mod lora_scheduler;
pub mod memory_estimate;
pub mod model;
pub mod model_pipeline;
pub mod moe_expert_store;
// Pure `tracing` facade (no backend dependency) — always present so
// `crate::obs::event` resolves in every feature configuration; it compiles
// to a no-op unless the `tracing` feature is on.
pub mod obs;
pub mod onnx_active;
pub mod op_registry;
pub mod options;
pub mod paged_kv;
#[cfg(feature = "rlxp")]
pub mod pkg;
pub mod placement;
pub mod precision;
pub mod precompile;
pub mod quantized_kv;
pub mod record_replay;
pub mod reflect;
pub mod registry;
pub mod resource_budget;
pub mod router;
pub mod samplers;
pub mod session;
pub mod shard_placement;
pub mod stages;
pub mod subgraph;
pub mod taps;
pub mod trace;
/// Device-resident training: the optimizer update fused into the graph.
#[cfg(feature = "training")]
pub mod train;
pub mod weight_registry;
pub mod weights;
pub mod worker_pool;
/// PLAN L3 — Perfetto / chrome-trace JSON tracing. Lives in `rlx-ir`
/// (alongside the `Tick` cycle counter it depends on) so every backend
/// can instrument per-thunk without crate-dep gymnastics. Re-exported
/// here so callers see one consistent `rlx_runtime::perfetto::TraceSpan`.
pub use rlx_ir::perfetto;
pub mod custom_ops;
pub mod device_router;
pub mod flexible_session;
pub mod graph_devices;
pub mod hetero;
pub mod hwinfo;
pub mod lm;
/// Host sequence search: argmax/top-k, beam search, CTC, forced alignment.
pub use rlx_search as search;
pub mod logit_verify;
pub mod nan_check;
pub mod phase;
pub mod spec_decode;
pub mod telemetry;
pub mod validators;
pub mod vector_index;

// Always-available now that serde is a non-optional dep + #32
// router consumes the OpenAI-shaped structs unconditionally.
pub mod mock_requests;

// Driver-layer types — re-exported from rlx-driver (plan #58).
pub use rlx_driver::{Buffer, BufferHandle, CommandStream, Device, DeviceArena, SyncStream};
// Symmetric-memory primitives (plan #49) — foundation for #12.
pub use rlx_driver::{
    CollectiveError, LocalTransport, Rank, SymmetricBuffer, SymmetricHeap, SymmetricTransport,
};
// Collective ops (plan #12).
pub use aot_cache::{AotCache, AotCacheError};
#[cfg(feature = "hwprofile")]
pub use arena_budget::{
    WGPU_32BIT_ARENA_LIMIT, arena_budget, device_arena_limit, fit_batch, fit_batch_within,
    plan_arena_bytes,
};
pub use backend::{Backend, ExecutableGraph, MemoryStats, compile_hir, compile_module};
pub use backends_manifest::BackendsManifest;
pub use browser::{
    BrowserCompiledGraph, BrowserError, BrowserSession, browser_block_reason, init_webgpu,
    supports_browser_graph, webgpu_lost,
};
pub use browser_support::{
    collective_block_reason, passes_browser_preflight, select_browser_device_for_graph,
};
pub use capabilities::ExecutableCapabilities;
pub use compile_cache::{
    BucketedCompileCache, CacheRunInput, CompileCache, DynamicDimCompileCache, pad_rows, slice_rows,
};
pub use compile_config::{
    COMPILE_OUTPUT_CAP_ENV, COMPILE_OUTPUT_CAP_ENV_MLX, DEFAULT_COMPILE_OUTPUT_CAP,
    compile_output_cap, device_has_compile_output_cap, reset_compile_output_cap,
    set_compile_output_cap,
};
pub use compiled::CompiledGraph;
#[cfg(all(feature = "coreml", feature = "training"))]
pub use coreml_training::{
    CoremlTrainingSession, MlUpdateEligibility, Optimizer, StepReport, TrainConfig, UpdatePath,
};
pub use cost::fastest_device_for;
pub use device_bench::{DeviceBenchResult, benchmark_devices, warm_all};
#[cfg(feature = "apple")]
pub use device_ext::available_apple_devices;
pub use device_ext::{
    BROWSER_DEVICE_PRIORITY, available_browser_devices, available_devices,
    detected_unavailable_devices, device_memory, devices_for, dispatch_report_for_device,
    dispatch_report_for_device_with_options, fastest_device, feature_compiled,
    first_unsupported_op, first_unsupported_op_with_options, full_name, is_available,
    legalize_graph_for_device, legalize_graph_for_device_with_options,
    legalize_graph_for_device_with_report, preferred_browser_device, supports, supports_graph,
    supports_graph_with_options, supports_run_slots, trim_accelerator_arena_pool,
};
pub use device_parse::{ParseDeviceError, device_label, parse_device, parse_device_list};
pub use device_policy::{
    DeviceCandidate, DeviceFallbackError, DevicePickStrategy, DevicePolicy, advisory_capabilities,
    device_chain_from_env, device_chain_from_env_key, device_from_env, device_from_env_key,
    device_report, devices_for_with_policy, resolve_device, resolve_device_chain,
    run_with_fallback, training_devices,
};
pub use device_router::DeviceRouter;
pub use expert_pool::{
    ExpertPool, ExpertPoolConfig, ExpertPoolStats, ExpertRefreshPolicy, ExpertRefreshResult,
    HysteresisConfig, MoEExecMode, gpu_expert_budget_from_vram,
};
pub use export::{ExportOptions, ExportTarget, ExportedArtifacts, export_graph};
#[cfg(feature = "fpga")]
pub use export::{ExportSession, export_tinyconv_mnist};
pub use flexible_session::FlexibleSession;
pub use graph_devices::{GraphDevices, graph_param_names};
pub use hetero::{DeviceMap, HeteroExecutable};
pub use hot_expert_cache::{HotExpertCache, SlotLoad, SlotRoute, reconcile_layers};
pub use hwinfo::{
    GpuThermal, HwSnapshot, ThermalError, ThermalState, all_gpu_thermal, device_thermal,
    device_thermal_count, power_cap_range, reset_fan, reset_locked_clocks, set_fan_percent,
    set_locked_clocks, set_power_cap,
};
#[cfg(feature = "hwprofile")]
pub use hwprofile_select::{device_vram_bytes, fastest_device_with_vram};
pub use kv_cache::LayerKvCache;
pub use lm::{
    ConfigSource, HostDriven, LmRunner, LmRunnerBuilder, MirostatMode, ModelRegistration,
    PACKED_GGUF_AUTO_THRESHOLD_BYTES, SampleOpts, WeightFormat, auto_runner_name,
    registered_models,
};
pub use memory_estimate::{
    DEFAULT_SOFT_MEMORY_FRACTION, MoeOffloadEstimate, available_unified_memory,
    estimate_moe_offload, llama_decode_bucket_compile_peak_bytes,
    llama_decode_bucket_resident_bytes, llama_decode_oneshot_compile_peak_bytes,
    memory_headroom_bytes, process_rss_bytes, soft_memory_budget_bytes, soft_memory_fraction,
    would_exceed_soft_budget,
};
pub use model_pipeline::ModelCompilePipeline;
pub use options::{CompileOptions, HalfCasts};
pub use precision::{Precision, precision_honored};
pub use reflect::{ModelReflection, load_hir_template_with_extensions, specialize_entry};
pub use registry::{BackendFactory, backend_for, register_backend, registered_devices};
/// Native low-precision GEMM config for [`CompileOptions::scaled_quant`].
pub use rlx_opt::rlx_compile::scaled_quant_insert::ScaledQuantConfig;

/// Alias for [`COMPILE_OUTPUT_CAP_ENV`].
pub const MLX_COMPILE_OUTPUT_CAP_ENV: &str = COMPILE_OUTPUT_CAP_ENV;

/// Alias for [`DEFAULT_COMPILE_OUTPUT_CAP`].
pub const DEFAULT_MLX_COMPILE_OUTPUT_CAP: usize = DEFAULT_COMPILE_OUTPUT_CAP;

/// Alias for [`compile_output_cap`].
#[inline]
pub fn mlx_compile_output_cap() -> usize {
    compile_output_cap()
}

/// Alias for [`set_compile_output_cap`].
#[inline]
pub fn set_mlx_compile_output_cap(cap: usize) {
    set_compile_output_cap(cap);
}

/// Alias for [`reset_compile_output_cap`].
#[inline]
pub fn reset_mlx_compile_output_cap() {
    reset_compile_output_cap();
}

#[cfg(feature = "cpu")]
pub use rlx_cpu::moe_residency::MoeResidencyStats;
/// Stub for builds without the `cpu` backend feature (e.g. downstream crates that
/// bring their own `rlx-cpu` and set `default-features = false`). The MoE-residency
/// backend trait methods reference `crate::MoeResidencyStats` unconditionally but only
/// ever return `None` off the CPU path, so an empty type keeps the API compiling.
#[cfg(not(feature = "cpu"))]
#[derive(Debug, Clone, Default)]
pub struct MoeResidencyStats;
#[cfg(feature = "rlxp")]
pub use pkg::{
    compile_rlxp, compile_rlxp_bind_params, compile_rlxp_with, load_rlxp_graph,
    load_rlxp_placement, open_rlxp, tensors_for_rank, weight_names_for_rank,
};
#[cfg(feature = "cpu")]
pub use rlx_cpu::moe_topk_capture::MoeTopkCapture;
pub use rlx_driver::{
    DEFAULT_HEAP_BYTES, NetTransport, ProcessGroup, TcpTransport, ThunderboltTransport, Transport,
};
pub use rlx_driver::{
    ReduceKind, ReduceMode, all_gather, all_reduce, env_reduce_mode, reduce_scatter,
};
pub use rlx_ir::env::{self, RlxEnv, RuntimeOverrides};
pub use rlx_ir::{EnvVarDoc, format_env_catalog, public_catalog_docs as ENV_CATALOG};
/// `.rlxp` package types — re-exported so `open_rlxp`’s return type is nameable
/// without a direct `rlx-pkg` dependency.
#[cfg(feature = "rlxp")]
pub use rlx_pkg::{MaterializeMode, Package, Placement};
pub use session::Session;
pub use stages::{
    compile_graph_stages, compile_graph_stages_for_backend, compile_hir_stages,
    compile_module_stages, fusion_target_for, graph_from_lir, maybe_log_fusion,
    options_with_supported_ops, pipeline_for,
};
pub use subgraph::{SubgraphCache, run_if, run_while};

pub use expert_pool::{merged_resident_mask, per_layer_resident_masks};
pub use moe_expert_store::{ExpertStackF32, LayerMoeWeights, MoeExpertStore};
pub use weight_registry::{WeightEntry, WeightHandle, WeightKind, WeightRegistry};
pub use weights::{BytesWeightLoader, WeightLoader};

// Cycle-accurate timing primitive lives in rlx-ir (lowest crate); re-export
// here so `rlx_runtime::Tick` works without forcing callers to add the IR
// crate as a direct dep.
pub use rlx_ir::{AsyncCopy, BarrierToken, DoubleBuffer, SyncCopy};
pub use rlx_ir::{CacheBuster, Tick, time_ns};

// Re-export precision policy from rlx-opt for convenience
pub use rlx_ir::{
    inspect_graph, inspect_hir, inspect_hir_stats, inspect_lir, inspect_mir, inspect_mir_stats,
};
// `CompileOptions::fusion_opts` takes a `FusionOptions`, so a downstream
// crate has to be able to name one.
pub use rlx_opt::FusionOptions;
pub use rlx_opt::{OpKind, PrecisionPolicy};
pub use rlx_opt::{PipelineInspect, inspect_pipeline};

// Re-export IR types for convenience
pub use rlx_ir::logical_kernel::{KernelDispatchConfig, KernelDispatchPolicy};
pub use rlx_ir::op;
pub use rlx_ir::vram_sysfs;
pub use rlx_ir::{
    BindingManifest, CompilationMode, DType, Graph, HirExtensionFn, HirReflection, IoBindingEntry,
    ManifestDiff, ModelComponent, ModelPhase, ModelVariant, Node, NodeId, Op, RngBackend,
    RngOptions, Shape, WeightBlock, apply_hir_extensions, register_hir_extension,
    registered_hir_extensions,
};
/// Number formats for [`CompileOptions::number_format`].
pub use rlx_ir::{FloatFormat, FormatScaling, NumberFormat};
/// The graph rewrite behind [`CompileOptions::number_format`], for callers that
/// apply it to part of a graph themselves (a training forward before autodiff).
pub use rlx_opt::rlx_compile::emulate_format;

// Re-export proc macro
pub use rlx_macros::pipeline_schedule;
pub use rlx_macros::rlx_model;

/// Opt the wgpu backend (`Device::Gpu`, including the browser's WebGPU) into
/// fast arithmetic: native WGSL `/`, `sqrt` and `1/sqrt` instead of the
/// correctly-rounded forms, so GPU results are no longer bit-identical to the
/// CPU (within about 1 ULP on Metal). Exact is the default. Call before the
/// first GPU compile; see `rlx_wgpu::set_fast_math`. Without the `gpu`
/// feature this does nothing.
pub fn set_gpu_fast_math(on: bool) {
    #[cfg(feature = "gpu")]
    rlx_wgpu::set_fast_math(on);
    #[cfg(not(feature = "gpu"))]
    let _ = on;
}
