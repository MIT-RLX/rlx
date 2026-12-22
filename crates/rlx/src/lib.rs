// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! # RLX
//!
//! A small ML compiler + runtime for transformer inference and training,
//! with a JAX-shaped IR + autodiff + transforms (`jvp`, `hvp`, `vmap`)
//! on top of CPU / Apple Silicon (Metal / MLX) / NVIDIA (CUDA) / AMD
//! (ROCm) / Google TPU / cross-platform GPU (wgpu) / FPGA / Cortex-M
//! backends.
//!
//! This is the **prelude crate** — pulls in the framework-level
//! workspace members and re-exports the common types so a one-line
//! `use rlx::prelude::*;` covers most usage.
//!
//! ## Three usage patterns
//!
//! ### 1. Build + run a graph by hand
//!
//! ```ignore
//! use rlx::prelude::*;
//!
//! let mut g = Graph::new("hello");
//! let x = g.input("x", Shape::new(&[1, 4], DType::F32));
//! let w = g.param("w", Shape::new(&[4, 2], DType::F32));
//! let y = g.matmul(x, w, Shape::new(&[1, 2], DType::F32));
//! let scaled = g.mul(x, g.constant(2.0, DType::F32)); // GraphExt literal
//! g.set_outputs(vec![y, scaled]);
//!
//! let mut compiled = Session::new(Device::Cpu).compile(g);
//! compiled.set_param("w", &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
//! let out = compiled.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
//! ```
//!
//! ## Module map
//!
//! Every workspace crate is reachable as a module on `rlx`:
//!
//! | path            | crate           | what                                                                            |
//! |-----------------|-----------------|---------------------------------------------------------------------------------|
//! | `rlx::ir`       | `rlx-ir`        | IR types, ops, graph builder                                                    |
//! | `rlx::opt`      | `rlx-opt`       | facade: `rlx-fusion` + `rlx-autodiff` + `rlx-compile`                           |
//! | `rlx::driver`   | `rlx-driver`    | `Device` enum, registries                                                       |
//! | `rlx::runtime`  | `rlx-runtime`   | `Session`, `CompiledGraph`                                                      |
//! | `rlx::macros`   | `rlx-macros`    | `#[rlx_model]` proc macro                                                       |
//! | `rlx::collectives` | `rlx-collectives` | in-graph collective ops + mesh/planner *(feature `distributed`)*             |
//! | `rlx::gguf`     | `rlx-gguf`      | GGUF parser + dequant *(feature `gguf`)*                                        |
//! | `rlx::onnx`     | `rlx-onnx`      | ONNX Runtime `.onnx` inference *(feature `onnx`)*                               |
//! | `rlx::bench`    | `rlx-bench`     | benchmark harness *(feature `bench`)*                                           |
//! | `rlx::sparse`   | `rlx-sparse`    | downstream: sparse linalg *(feature `sparse`)*                                  |
//! | `rlx::linalg`   | `rlx-linalg`    | downstream: dense linalg via LAPACK *(feature `linalg`)*                        |
//! | `rlx::geo`      | `rlx-geo`       | exact 2D Delaunay / Voronoi custom ops *(feature `geo`)*                        |
//! | `rlx::splat`    | `rlx-ir`+`rlx-cpu` | 3D Gaussian splat opcodes, layouts + executor registry *(feature `splat`)*   |
//! | `rlx::peft`     | `rlx-peft`      | LoRA / IA3 / AdaLoRA / DoRA / OFT adapters *(feature `peft`)*                   |
//! | `rlx::rng`      | `rlx-rng`       | bit-exact numpy / PyTorch random streams *(feature `rng`)*                      |
//! | `rlx::cortexm`  | `rlx-cortexm`   | INT8 ARMv7E-M kernels *(feature `cortexm`)* — no `Backend` impl, kernels only   |
//! | `rlx::fpga`     | `rlx-fpga`      | IR → SystemVerilog export *(feature `fpga`)* — target-agnostic RTL; no `Backend` |
//!
//! ## Convenience namespaces
//!
//! Grouped re-exports for related concerns — use these when you want
//! one focused subset without star-importing the whole prelude:
//!
//! | namespace            | what                                                                          |
//! |----------------------|-------------------------------------------------------------------------------|
//! | `rlx::quant`       | `QuantScheme`, `QuantMap` (IR quantization metadata)                          |
//! | `rlx::ops`         | `Activation`, `BinaryOp`, `CmpOp`, `MaskKind`, `ReduceOp`, `InterpMode`, `FftNorm`, … |
//! | `rlx::autodiff`    | `grad`, `grad_with_loss`, `jvp`, `hvp`, `vmap`, `nth_order_grad`, …           |
//! | `rlx::pkg`         | `.rlxp` open / compile / bind — `Package`, `open_rlxp`, `compile_rlxp`, …    |
//! | `rlx::compile`     | `CompileOptions`, `Precision`, `PrecisionPolicy`, fusion / pass helpers      |
//! | `rlx::distributed`   | transports + in-graph collectives + ship-graph train/infer *(feature `distributed`)* |
//! | `rlx::prelude`     | star-import: graph + Session + CompileOptions + quant + autodiff + pkg       |
//!
//! ## Backend feature gates
//!
//! Pick the ones that match your hardware. Multiple backends can be
//! enabled at once; the runtime picks one per `Session`.
//!
//! | feature             | backend                              | platform                  |
//! |---------------------|--------------------------------------|---------------------------|
//! | `cpu` *(default)*   | NEON / AVX + Accelerate / OpenBLAS   | every host                |
//! | `metal`             | Metal Performance Shaders + MSL      | macOS (Apple Silicon)     |
//! | `mlx`               | Apple MLX (vendored)                 | macOS (Apple Silicon)     |
//! | `gpu`               | wgpu (Vulkan / DX12 / WebGPU / Metal)| cross-platform            |
//! | `cuda`              | cuBLAS / cuDNN / NVRTC               | Linux / Windows + NVIDIA  |
//! | `rocm`              | hipBLAS / MIOpen                     | Linux + AMD               |
//! | `tpu`               | libtpu PJRT plugin                   | Linux + GCP TPU           |
//! | `blas-accelerate`   | macOS Accelerate                     | macOS                     |
//! | `blas-mkl`          | Intel MKL                            | Intel / AMD CPUs          |
//! | `blas-openblas`     | OpenBLAS                             | cross-platform CPU        |
//!
//! ## Convenience aggregates
//!
//! Single-flag setups for common platforms. Each composes the
//! fragments most users want for that target.
//!
//! | feature           | expands to                                  |
//! |-------------------|---------------------------------------------|
//! | `apple-silicon`   | `cpu` + `metal` + `blas-accelerate`         |
//! | `nvidia`          | `cpu` + `cuda`                              |
//! | `edge`            | `cpu` + `cortexm`                           |
//! | `all-cpu`         | `cpu` + `gguf` + `linalg`                   |
//!
//! `mlx` and `rocm` aren't in any aggregate because their crates
//! aren't on crates.io (vendor-bundled submodule / workspace-
//! relative kernel sources). To opt in, depend on the workspace via
//! git and add the feature explicitly:
//!
//! ```toml
//! rlx = { git = "https://github.com/MIT-RLX/rlx", features = ["apple-silicon", "mlx"] }
//! ```

#![doc(html_root_url = "https://docs.rs/rlx/0.2.16")]

// ── Module re-exports ───────────────────────────────────────────

/// Tensor IR — types, shapes, ops, graph builder.
/// See [`rlx-ir`](https://crates.io/crates/rlx-ir).
pub use rlx_ir as ir;

/// Symbolic tensor DSL — operator-overloaded graph building.
/// Available with the `tensor` feature (on by default).
#[cfg(feature = "tensor")]
pub use rlx_tensor as tensor;

/// `rlx! { … }` — declarative graph DSL (a compact little language for
/// declaring a [`Graph`]). Available with the `tensor` feature (on by default).
#[cfg(feature = "tensor")]
pub use rlx_tensor::rlx;

/// Graph rewrites + autodiff + vmap.
/// See [`rlx-opt`](https://crates.io/crates/rlx-opt).
pub use rlx_opt as opt;

/// Device enum + cross-cutting types.
/// See [`rlx-driver`](https://crates.io/crates/rlx-driver).
pub use rlx_driver as driver;

/// User-facing `Session` / `CompiledGraph`.
/// See [`rlx-runtime`](https://crates.io/crates/rlx-runtime).
pub use rlx_runtime as runtime;

/// Procedural macros (`#[rlx_model]`, `pipeline_schedule!`).
/// See [`rlx-macros`](https://crates.io/crates/rlx-macros).
pub use rlx_macros as macros;

#[cfg(feature = "gguf")]
/// GGUF v1 / v2 / v3 parser + dequant + quant encoders + writer.
/// See [`rlx-gguf`](https://crates.io/crates/rlx-gguf).
pub use rlx_gguf as gguf;

#[cfg(feature = "gguf-convert")]
/// safetensors / ONNX → GGUF conversion with per-tensor quantization.
/// Useful at first inference load to shrink memory + disk footprint.
/// See [`rlx-gguf-convert`](https://crates.io/crates/rlx-gguf-convert).
pub use rlx_gguf_convert as gguf_convert;

#[cfg(feature = "bench")]
/// Uniform benchmark harness.
/// See [`rlx-bench`](https://crates.io/crates/rlx-bench).
pub use rlx_bench as bench;

#[cfg(feature = "sparse")]
/// Downstream: sparse linear algebra (custom-op scaffold).
/// See [`rlx-sparse`](https://crates.io/crates/rlx-sparse).
pub use rlx_sparse as sparse;

#[cfg(feature = "linalg")]
/// Downstream: dense linalg via LAPACK (custom-op scaffold).
/// See [`rlx-linalg`](https://crates.io/crates/rlx-linalg).
pub use rlx_linalg as linalg;

#[cfg(feature = "umap")]
/// Downstream: UMAP / fast-umap custom ops (k-NN from pairwise distances).
pub use rlx_umap as umap;

#[cfg(feature = "geo")]
/// Exact-integer 2D Delaunay triangulation + discrete Voronoi (JFA) custom ops
/// (`geo.delaunay` / `geo.voronoi_grid`). Call [`geo::register`] once before
/// compiling graphs that reference them.
/// See [`rlx-geo`](https://crates.io/crates/rlx-geo).
pub use rlx_geo as geo;

#[cfg(feature = "peft")]
/// Parameter-efficient adaptation: LoRA, IA3, AdaLoRA, DoRA and OFT, matching
/// HuggingFace PEFT's definitions. Both the host arithmetic and the equivalent
/// graph builders (`peft::graph`), so an adapter can be checked on the host and
/// then run on whichever backend is enabled.
/// See [`rlx-peft`](https://crates.io/crates/rlx-peft).
pub use rlx_peft as peft;

#[cfg(feature = "rng")]
/// Bit-exact reproductions of the numpy and PyTorch random streams
/// (`RandomState`/MT19937, `Generator`/PCG64, `torch.randperm`). For porting a
/// seeded Python reference, where matching the distribution is not enough —
/// a different-but-valid draw moves every number downstream.
/// See [`rlx-rng`](https://crates.io/crates/rlx-rng).
pub use rlx_rng as rng;

#[cfg(feature = "optim")]
/// Training-step optimizers (Adam, AdamW, NAdamW, RAdam, QHAdamW,
/// LAMB, Adafactor, Lion, SOAP, Kron-PSGD, Muon, Sophia, MARS). See
/// [`rlx-optim`](https://crates.io/crates/rlx-optim).
pub use rlx_optim as optim;

#[cfg(feature = "cortexm")]
/// `no_std` ARMv7E-M INT8 kernels (Cortex-M4F / M7). Doesn't
/// implement `Backend` — call the kernels (`dense`, `conv2d`,
/// `maxpool`, `relu`, `argmax`) directly.
/// See [`rlx-cortexm`](https://crates.io/crates/rlx-cortexm).
pub use rlx_cortexm as cortexm;

#[cfg(feature = "fpga")]
/// IR → SystemVerilog datapath synthesis + runtime [`export`](rlx_runtime::export).
///
/// Prefer the prelude when the `fpga` feature is on:
///
/// ```ignore
/// use rlx::prelude::*;
///
/// let arts = ExportSession::fpga("hw/out")
///     .hw_target(HwTarget::Generic)
///     .export_model(&tinyconv_mnist_from_cortexm())?;
/// ```
///
/// Entry via module path: `rlx::fpga::export_graph` / `emit_with_config`.
/// Soft-port RTL by default (`HwTarget::Generic`); optional ECP5/iCE40/Xilinx7
/// synth scripts. See [`rlx-fpga`](https://crates.io/crates/rlx-fpga).
pub use rlx_fpga as fpga;

#[cfg(feature = "nvrm")]
/// NVIDIA direct (Linux): a userspace driver over the nvidia.ko resource-manager
/// ioctls, with no `libcuda` — device objects (`nvrm::rm`), a UVM VA space
/// with VRAM/sysmem buffers (`nvrm::mem`), and GPFIFO compute channels
/// (`nvrm::channel`). Doesn't implement `Backend` yet.
/// See [`rlx-nvrm`](https://crates.io/crates/rlx-nvrm).
pub use rlx_nvrm as nvrm;

#[cfg(feature = "onnx")]
/// ONNX Runtime inference for `.onnx` files on RLX [`Device`] backends.
/// See [`rlx-onnx`](https://crates.io/crates/rlx-onnx).
pub use rlx_onnx as onnx;

#[cfg(feature = "distributed")]
/// In-graph collective ops (`collective.all_reduce`, all-gather, reduce-scatter,
/// broadcast, all-to-all, ppermute, send/recv, the Megatron `f`/`g` operators),
/// the group registry, and the device-mesh / placement planner. The unified
/// [`rlx::distributed`](crate::distributed) namespace folds this together with
/// the `rlx-driver` transports and the `rlx-runtime::dist` ship-graph API.
/// See [`rlx-collectives`](https://crates.io/crates/rlx-collectives).
pub use rlx_collectives as collectives;

// ── Error types ─────────────────────────────────────────────────
//
// The whole stack returns `anyhow::Result<T>` — `rlx::Result` /
// `rlx::Error` make that the obvious choice for downstream code
// without forcing an explicit `anyhow` dep at the call site.

/// Crate-wide result type — alias of `anyhow::Result<T>`. Use this
/// in `main()` and library boundaries.
pub type Result<T, E = anyhow::Error> = std::result::Result<T, E>;

/// Crate-wide error type — alias of `anyhow::Error`.
pub type Error = anyhow::Error;

// ── Flat re-exports for the most-common types ───────────────────
//
// These cover ~90% of user code: build a graph with rlx_ir types,
// compile + run it through Session, then read back outputs. Less
// common types stay reachable via the module re-exports above.

pub use rlx_driver::Device;
#[cfg(feature = "fpga")]
pub use rlx_fpga::{
    ExportQuantMode, FpgaExportConfig, GraphIoBind, HwTarget, InputIface, IoConfig, OutputIface,
    OutputKind, PortNames, SidebandSpec, tinyconv_mnist_from_cortexm,
};
pub use rlx_ir::fft::FftNorm;
pub use rlx_ir::op::ReduceOp;
pub use rlx_ir::ops::upsample::InterpMode;
pub use rlx_ir::quant::QuantScheme;
pub use rlx_ir::{
    DType, Dim, Element, FusionPolicy, Graph, GraphExt, GraphModule, GraphStage, HirModule, HirOp,
    LirModule, MirModule, Node, NodeId, Op, OpKind, Shape, Tick, VerifyError,
    scalar_constant_bytes, verify, verify_all, verify_shapes,
};
pub use rlx_ir::{
    NodeOrigin, inspect_graph, inspect_graph_diff, inspect_hir, inspect_hir_stats, inspect_lir,
    inspect_mir, inspect_mir_diff, inspect_mir_stats, node_label,
};
/// Proc macros — also available as `rlx::macros::{rlx_model, pipeline_schedule}`.
pub use rlx_macros::{pipeline_schedule, rlx_model};
pub use rlx_opt::{
    AutodiffError, CalibrationRecord, CompilePipeline, CompileResult, FusionOptions, FusionReport,
    FusionTarget, GradWithLossOptions, HigherOrderOptions, MissReason, MissedFusion, Pass,
    PipelineInspect, PrecisionPolicy, fusion_passes, fusion_passes_for_supported, grad,
    grad_with_loss, grad_with_loss_opts, hvp, inspect_pipeline, jvp, maybe_dump_pipeline,
    nth_order_grad, prepare_graph_for_ad, supported_for_target, supports_op, vmap,
};
pub use rlx_runtime::{
    BackendsManifest, BytesWeightLoader, CompileError, CompileOptions, CompiledGraph,
    DeviceBenchResult, DeviceCandidate, DeviceFallbackError, DevicePickStrategy, DevicePolicy,
    DeviceRouter, FlexibleSession, GraphDevices, IoError, MaterializeMode, Package,
    ParseDeviceError, Placement, Precision, Session, TensorInfo, WeightLoader, available_devices,
    benchmark_devices, compile_rlxp, compile_rlxp_bind_params, compile_rlxp_with,
    device_chain_from_env, device_from_env, device_label, device_report, devices_for,
    devices_for_with_policy, fastest_device, fastest_device_for, graph_param_names, is_available,
    load_rlxp_graph, load_rlxp_placement, open_rlxp, parse_device, parse_device_list,
    resolve_device, resolve_device_chain, run_with_fallback, tensors_for_rank,
    weight_names_for_rank,
};
#[cfg(feature = "fpga")]
pub use rlx_runtime::{
    ExportOptions, ExportSession, ExportTarget, ExportedArtifacts, export_graph,
    export_tinyconv_mnist,
};

// ── Grouped namespaces ──────────────────────────────────────────

/// Quantization metadata — schemes the IR carries per-tensor, plus
/// the `QuantMap` graph-level annotation. Use these when wiring
/// `Op::DequantMatMul` or attaching quant info to your own ops.
///
/// ```ignore
/// use rlx::quant::QuantScheme;
///
/// let scheme = QuantScheme::GgufQ4K;   // GGUF Q4_K super-block
/// assert!(scheme.is_gguf());
/// assert_eq!(scheme.gguf_block_bytes(), 144);
/// ```
pub mod quant {
    pub use rlx_ir::quant::{QuantMap, QuantScheme};
}

/// Op-builder helper enums — the variants the graph builder methods
/// (`g.binary`, `g.compare`, `g.activation`, `g.attention_kind`, …)
/// take as their first argument, plus FFT norm and the fused-chain
/// primitives used by `Op::ElementwiseRegion`.
///
/// ```ignore
/// use rlx::{Graph, GraphExt, Shape, DType};
/// use rlx::ops::{Activation, BinaryOp, ReduceOp, FftNorm};
/// ```
pub mod ops {
    pub use rlx_ir::fft::FftNorm;
    pub use rlx_ir::op::{
        Activation, BinaryOp, ChainOperand, ChainStep, CmpOp, MaskKind, ReduceOp,
    };
    pub use rlx_ir::ops::upsample::InterpMode;
}

/// Autodiff + transforms — reverse-mode `grad` / `grad_with_loss`,
/// forward-mode `jvp`, Hessian-vector `hvp`, `vmap`, and higher-order
/// helpers. Prefer these over digging into `rlx_opt` / `rlx_autodiff`.
///
/// ```ignore
/// use rlx::autodiff::{grad_with_loss, jvp, vmap};
/// ```
pub mod autodiff {
    pub use rlx_opt::{
        AutodiffError, GradWithLossOptions, HigherOrderOptions, grad, grad_with_loss,
        grad_with_loss_opts, hvp, jvp, nth_order_grad, prepare_graph_for_ad, vmap,
    };
}

/// Compile + precision policy — the options you pass to
/// [`Session::compile_with`](crate::Session::compile_with) / inspect after.
///
/// ```ignore
/// use rlx::compile::{CompileOptions, Precision, PrecisionPolicy};
///
/// let opts = CompileOptions::default().precision(Precision::F16);
/// ```
///
/// Note: [`Precision`] here is the **runtime** session
/// precision. The pass-level rewrite enum lives at
/// [`rlx::opt::Precision`](crate::opt::Precision) / `PassPrecision`.
pub mod compile {
    pub use crate::{
        CalibrationRecord, CompileOptions, CompilePipeline, CompileResult, FusionOptions,
        FusionPolicy, FusionReport, FusionTarget, MissReason, MissedFusion, Pass, PipelineInspect,
        Precision, PrecisionPolicy, fusion_passes, fusion_passes_for_supported, inspect_pipeline,
        maybe_dump_pipeline, supported_for_target, supports_op,
    };
    /// Pass-level numeric precision (AutoMixedPrecision rewrite). Distinct
    /// from the session [`Precision`] on [`CompileOptions`].
    pub use rlx_opt::Precision as PassPrecision;
}

/// `.rlxp` packages — open, materialize graph, compile, bind packed weights.
///
/// ```ignore
/// use rlx::pkg::{open_rlxp, compile_rlxp, Package};
///
/// let pack: Package = open_rlxp("model.rlxp")?;
/// let mut compiled = compile_rlxp(&Session::new(Device::Cpu), "model.rlxp")?;
/// ```
pub mod pkg {
    pub use crate::{
        MaterializeMode, Package, Placement, compile_rlxp, compile_rlxp_bind_params,
        compile_rlxp_with, load_rlxp_graph, load_rlxp_placement, open_rlxp, tensors_for_rank,
        weight_names_for_rank,
    };
}

/// Distributed training + inference — the single front door over all three
/// layers, which otherwise live in separate crates: the transport layer
/// (`rlx-driver`: `ProcessGroup`, transports, `Node` discovery, `ReduceMode`),
/// the in-graph collective op builders + placement planner (`rlx-collectives`),
/// and the ship-graph worker/coordinator + heterogeneous placement
/// (`rlx-runtime::dist` / `::hetero`). Feature `distributed`.
///
/// ```ignore
/// use rlx::distributed::*;
///
/// register(); // install the in-graph collective kernel once
/// // reproducible + precise cross-rank gradient reduce, baked into the graph:
/// let g = all_reduce_op_mode(&mut bwd, grad, gid, ReduceKind::Mean, ReduceMode::Deterministic);
/// // ship-graph data-parallel training on a heterogeneous cluster:
/// run_train(&group, rank, &spec, resolve, reduce)?;
/// // one-machine-vs-cluster divergence diagnostic:
/// let d = backend_divergence(&graph, &inputs)?;
/// ```
///
/// The collective ops and mesh/planner are also reachable directly on
/// [`rlx::collectives`](crate::collectives); the ship-graph API on
/// [`rlx::runtime::dist`](crate::runtime) (always present, no feature).
#[cfg(feature = "distributed")]
pub mod distributed {
    // Transport + in-graph collective ops + device mesh / planner
    // (rlx-driver + rlx-collectives), via the collectives prelude.
    pub use rlx_collectives::prelude::*;
    // Ship-graph inference / training / diagnostics (rlx-runtime::dist).
    pub use crate::runtime::dist::{
        BackendDivergence, DataRef, StageSpec, TrainMetrics, TrainSpec, WeightCache, WeightRef,
        WorkerStage, backend_divergence, pull_shards, push_shards, recv_activation, recv_stage,
        recv_train, report_backend_divergence, resolve_weight_bytes, resolve_weight_uri, run_train,
        send_activation, serve_stage, serve_stage_uri, ship_stage, ship_train, uri_resolver,
    };
    // Heterogeneous multi-backend placement (rlx-runtime::hetero).
    pub use crate::runtime::{DeviceMap, HeteroExecutable};
    // Node driver — join a mesh from a non-desktop shell (iOS / Android / an
    // embedded host driving an FPGA). `NodeConfig` is fully programmatic, so a
    // platform with no shell environment can still configure a rank.
    pub use crate::runtime::dist::node::{
        FixedFunction, FixedFunctionDevice, LoopbackFixedFunction, NodeCaps, NodeConfig,
        NodeControl, NodeReport, NodeRole, NodeStopHandle, PeerSource, TrainReport, collect_caps,
        mean_reduce, platform_tag, send_caps, serve_fixed_function_n, serve_trainer,
        serve_trainer_here, serve_worker, serve_worker_n,
    };
}

/// 3D Gaussian splatting — the half that lives in this workspace.
///
/// The renderer is not here. `rlx-splat` is a separate repo that depends on
/// rlx, so the dependency points inward and this module is what it builds
/// against: rlx-ir owns the opcodes and the packed buffer layouts, rlx-cpu owns
/// dispatch, and the renderer supplies the six executor bodies at startup.
///
/// A downstream renderer registers itself like this:
///
/// ```ignore
/// rlx::splat::register_splat_executors(
///     Box::new(|a: rlx::splat::ArenaRenderArgs| { /* … */ }),
///     Box::new(|a: rlx::splat::ArenaRenderBwdArgs| { /* … */ }),
///     Box::new(|a: rlx::splat::ArenaPrepareArgs| { /* … */ }),
///     Box::new(|a: rlx::splat::ArenaRasterizeArgs| { /* … */ }),
///     Box::new(|a: rlx::splat::HostRenderArgs| -> Vec<f32> { /* … */ }),
///     Box::new(|a: rlx::splat::HostBackwardArgs| -> Vec<f32> { /* … */ }),
/// );
/// ```
///
/// The layout helpers are shared on purpose: a renderer that computes its own
/// tile count or packed length instead of calling
/// [`gaussian_splat_tile_count`](rlx_ir::ops::splat::gaussian_splat_tile_count) /
/// [`gaussian_splat_prep_packed_len`](rlx_ir::ops::splat::gaussian_splat_prep_packed_len)
/// can disagree with the buffers rlx allocated, which is a silent wrong-pixels
/// bug rather than an error.
#[cfg(feature = "splat")]
pub mod splat {
    // Opcode payloads + packed buffer layout (rlx-ir, backend-free).
    pub use rlx_ir::ops::splat::{
        GAUSSIAN_SPLAT_PREP_RASTER_PARAMS_FLOATS, GaussianSplatBackwardParams, GaussianSplatInputs,
        GaussianSplatRenderParams, gaussian_splat_packed_grad_len, gaussian_splat_prep_packed_len,
        gaussian_splat_tile_count, unpack_gaussian_splat_packed_grads,
    };
    // The executor registry the downstream renderer plugs into (rlx-cpu).
    pub use rlx_cpu::splat::{
        ArenaPrepareArgs, ArenaRasterizeArgs, ArenaRenderArgs, ArenaRenderBwdArgs,
        HostBackwardArgs, HostBackwardExec, HostRenderArgs, HostRenderExec, PrepareExec,
        RasterizeExec, RenderBwdExec, RenderExec, backward_host_slices, register_splat_executors,
        render_host_slices,
    };
}

// ── Prelude — single `use rlx::prelude::*;` for the 95% case ────
//
// Graph building, Session / multi-device run, compile options, common
// IR enums, quant schemes, and autodiff entry points. Specialty crates
// (GGUF, FPGA, splat, …) stay behind features / module paths.

/// The workspace README's Rust examples, compiled and run as doctests:
/// `cargo test -p rlx --doc --features cpu,tensor,optim`. Keeps the first
/// code a reader copies from going stale.
#[cfg(all(doctest, feature = "cpu", feature = "tensor", feature = "optim"))]
#[doc = include_str!("../../../README.md")]
pub struct ReadmeDoctests;

/// One `use rlx::prelude::*;` for the everyday path: build a graph, compile
/// it, run it, train it, ship it as a package.
///
/// ```
/// use rlx::prelude::*;
///
/// // Build: `GraphExt` builders infer output shapes.
/// let mut g = Graph::new("mlp");
/// let x = g.input("x", Shape::new(&[1, 4], DType::F32));
/// let w = g.param("w", Shape::new(&[4, 2], DType::F32));
/// let h = g.mm(x, w);
/// let y = g.relu(h);
/// g.set_outputs(vec![y]);
/// assert!(verify(&g).is_empty());
///
/// // `rlx::Result` is `anyhow::Result` and keeps std's two-parameter form.
/// fn parse(s: &str) -> Result<Device> {
///     Ok(parse_device(s)?)
/// }
/// let _: std::result::Result<(), Box<dyn std::error::Error>> = Ok(());
/// assert_eq!(parse("cpu")?, Device::Cpu);
/// # Ok::<(), Error>(())
/// ```
///
/// With a backend feature (`cpu`, `metal`, …) the same graph compiles and
/// runs; `TensorInfo` describes what a compiled graph takes and returns:
///
/// ```no_run
/// # use rlx::prelude::*;
/// # let mut g = Graph::new("mlp");
/// # let x = g.input("x", Shape::new(&[1, 4], DType::F32));
/// # let w = g.param("w", Shape::new(&[4, 2], DType::F32));
/// # let y = g.mm(x, w);
/// # g.set_outputs(vec![y]);
/// let opts = CompileOptions::default().precision(Precision::F16);
/// let mut net = Session::new(Device::Cpu).compile_with(g, &opts);
/// let inputs: Vec<TensorInfo> = net.inputs();
/// assert_eq!(inputs[0].name, "x");
/// net.set_param("w", &[0.5; 8]);
/// let out = net.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
/// assert_eq!(out[0].len(), 2);
///
/// // Packages
/// let pack: Package = open_rlxp("model.rlxp")?;
/// let _ = compile_rlxp(&Session::new(Device::Cpu), "model.rlxp")?;
/// # Ok::<(), Error>(())
/// ```
///
/// Settings go through [`env`] (`env::var("RLX_…")`, `env::flag`, …): the
/// prelude exports the module, not its functions, so names as common as
/// `var` and `set` never collide with yours or another crate's glob import.
///
/// For focused imports without the full star set, prefer [`crate::ops`],
/// [`crate::autodiff`], [`crate::quant`], [`crate::pkg`], [`crate::compile`].
pub mod prelude {
    // Tensor DSL (expression-style graph building) — feature `tensor`.
    #[cfg(feature = "tensor")]
    pub use crate::tensor::{
        GraphScope, Tensor, ax, graph, graph_with, ix, rg, rlx, s, shape, tail,
    };

    // Core graph + runtime
    pub use crate::{
        BackendsManifest, BytesWeightLoader, CompileError, CompileOptions, CompiledGraph, DType,
        Device, DeviceBenchResult, DeviceCandidate, DeviceFallbackError, DevicePickStrategy,
        DevicePolicy, DeviceRouter, Dim, Element, Error, FlexibleSession, FusionPolicy, Graph,
        GraphDevices, GraphExt, GraphModule, GraphStage, IoError, Node, NodeId, Op, OpKind,
        ParseDeviceError, Result, Session, Shape, TensorInfo, Tick, VerifyError, WeightLoader,
        available_devices, benchmark_devices, device_chain_from_env, device_from_env, device_label,
        device_report, devices_for, devices_for_with_policy, fastest_device, fastest_device_for,
        graph_param_names, is_available, parse_device, parse_device_list, pipeline_schedule,
        resolve_device, resolve_device_chain, rlx_model, run_with_fallback, scalar_constant_bytes,
        verify, verify_all, verify_shapes,
    };

    // IR builder helpers
    pub use crate::ops::{
        Activation, BinaryOp, ChainOperand, ChainStep, CmpOp, FftNorm, InterpMode, MaskKind,
        ReduceOp,
    };

    // Quant metadata
    pub use crate::quant::{QuantMap, QuantScheme};

    // Autodiff + transforms
    pub use crate::autodiff::{
        AutodiffError, GradWithLossOptions, HigherOrderOptions, grad, grad_with_loss,
        grad_with_loss_opts, hvp, jvp, nth_order_grad, prepare_graph_for_ad, vmap,
    };

    // `.rlxp` packages
    pub use crate::pkg::{
        MaterializeMode, Package, Placement, compile_rlxp, compile_rlxp_bind_params,
        compile_rlxp_with, load_rlxp_graph, load_rlxp_placement, open_rlxp, tensors_for_rank,
        weight_names_for_rank,
    };

    // Settings: the module and its types, not `var` / `set` / `flag` /
    // `unset` themselves — names that generic would collide with the
    // caller's own and with any other glob import.
    pub use crate::ir::env::{self, RlxEnv, RuntimeOverrides};

    // Optimizer / compile-pass types
    pub use crate::{CalibrationRecord, Pass, Precision, PrecisionPolicy};

    // Training-step optimizers (feature `optim`)
    #[cfg(feature = "optim")]
    pub use crate::optim::{
        Adafactor, Adam, AdamW, Chain, Groups, KronPsgd, Lamb, Lion, Mars, Muon, MuonAdamW, NAdamW,
        Optimizer, Piece, QHAdamW, RAdam, Sgd, Soap, Sophia, Stiefel, global_grad_clip_scale,
        l2_norm,
    };

    // FPGA / ASIC SystemVerilog export (feature `fpga`)
    #[cfg(feature = "fpga")]
    pub use crate::{
        ExportOptions, ExportQuantMode, ExportSession, ExportTarget, ExportedArtifacts,
        FpgaExportConfig, GraphIoBind, HwTarget, InputIface, IoConfig, OutputIface, OutputKind,
        PortNames, SidebandSpec, export_graph, export_tinyconv_mnist, tinyconv_mnist_from_cortexm,
    };

    // 3D Gaussian splatting IR surface. The renderer itself lives in the
    // out-of-tree `rlx-splat`; `splat` is a no-op feature here, so only the
    // shape/layout types that stayed in rlx-ir are re-exported.
    #[cfg(feature = "splat")]
    pub use rlx_ir::ops::splat::{
        GaussianSplatInputs, GaussianSplatRenderParams, gaussian_splat_prep_packed_len,
        gaussian_splat_tile_count,
    };
}

/// Register optional custom backends and companion custom-op crates.
///
/// Builtins (CPU, Metal, CUDA, …) register automatically on first
/// [`Session`] use. Call this at process startup when you ship extra
/// backends or custom-op libraries:
///
/// ```ignore
/// rlx::register_backends! {
///     sparse => rlx::sparse::register,
///     geo => rlx::geo::register,
/// }
/// ```
#[macro_export]
macro_rules! register_backends {
    () => {};
    ( $( $name:ident => $register:path ),* $(,)? ) => {
        $( $register(); )*
    };
}
