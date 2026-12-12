# RLX documentation

| Document | Contents |
|----------|----------|
| [extending.md](extending.md) | **Extending rlx from downstream** (no core edit): the four seams — `LayerStage` blocks (`ModelFlow::layer_stage` + `FlowCtx` primitive builders + side outputs), custom ops (`OpExtension` + `register_op` + `lower`/kernel/`custom_fn`), backends (`register_backend`), codegen targets (consume `rlx_ir::Graph`); the `rlx-extend` prelude + `just link-local` dev loop |
| [releasing-bindings.md](releasing-bindings.md) | **Standalone binding releases**: one workspace version stamped into every binding manifest, prebuilt `librlx_capi` bundled under `native/<os>-<arch>/`, the tag-triggered draft GitHub Release, and the manual publish step per registry |
| [graph-compose.md](graph-compose.md) | **Combining and splitting graphs** (`rlx_ir::compose`): `Graph::splice` / `parallel` / `sequential` with name-shared or prefixed leaves; `extract`, `components`, `partition` / `split_at` with named boundaries and `Partition::merge` |
| [fk-fusion.md](fk-fusion.md) | FKL-style region fusion: prologue, batch regions, env/session toggles, kernel tuning |
| [backend-selection.md](backend-selection.md) | Multi-backend runtime: `DevicePolicy`, `GraphDevices`, `DeviceRouter`, env vars, Python API, calibration |
| [agent-optimizer.md](agent-optimizer.md) | **A coding agent rewriting the optimizer while the model trains** (OPAL's protocol over `Trainer::step_with`): programs (`updater.json` / `updater.py`, `analysis.json`), trial windows and reverts, what the agent sees (validation, shown values, code, notes), waiting and cost, agent CLIs through `rlx-agent`, the mailbox broker, run records and `rlx-agent-opt`; data-parallel runs; the `Trainer`'s schedules, gradient accumulation, loss scaling and evaluation loop |
| [distributed.md](distributed.md) | **Distributed computing**: the layers (Transport→ProcessGroup→Node), collectives, node discovery (static/mDNS/rendezvous), the `dist_job` + `dist_node` examples, and the `rlx_runtime::dist` ship-graph worker |
| [iroh-transport.md](iroh-transport.md) | **NAT-traversing distributed** (`IrohTransport`, feature `iroh`): QUIC + n0 relays + pkarr/DNS discovery — reach peers by `EndpointId` (no `ip:port`/port-forwarding), the per-edge FIFO wire protocol, `connect_discovered` / `process_group_from_env`, the `TOPOLOGY=iroh` launcher topology + `RLX_DEVICE` / `RLX_DETERMINISTIC_REDUCE`, and hybrid GPU+CPU run recipes |
| [ir-design-principles.md](ir-design-principles.md) | **What an `Op` or IR change is checked against** — the principles adapted from CAKE Appendix B.1, each naming the *mechanical gate* that enforces it (or marked explicitly as a review convention with no gate) |
| [status.md](status.md) | **Status by area** — maturity of each backend and subsystem, beside the generated per-op matrix |
| [kernel-dispatch.md](kernel-dispatch.md) | **Native vs portable kernels** — `supported_ops` claims, common-IR lowering, `RLX_KERNEL_DISPATCH` / `CompileOptions` overrides, `RLX_DISPATCH_REPORT` and the static dispatch probe |
| [workspace-layout.md](workspace-layout.md) | **Workspace layout** — every first-party crate by area (core / backends / io / numerics / tooling / bindings) and the generated example folders |
| [op-coverage.md](op-coverage.md) | **Single source of truth** for every IR op: descriptions, per-backend coverage matrix (CPU/Metal/MLX/WGPU/ANE/CUDA/ROCm/TPU, plus Vulkan/oneAPI as EXTRA backends — **161–179 of 187 `OpKind`s**, generated from each backend's `SUPPORTED_OPS`), and op variations (Activation/Binary/Quant schemes/…) |
| [gguf-backend-paths.md](gguf-backend-paths.md) | **GGUF / `DequantMatMul` execution paths** — shared scheme ids, per-backend GPU/host/ANE/TPU lowering, Metal fused IQ GEMV, pyrlx convert/load, env toggles, P0–P5 + backlog code map |
| [mlx-weights.md](mlx-weights.md) | **MLX weight layouts** — mlx-community dirs, `.npz`/`.npy`, affine/mxfp dequant, `import-mlx`, `QuantScheme::Mlx*` |
| [dduf.md](dduf.md) | **DDUF (`.dduf`)** — HF ZIP of nested safetensors; `import-dduf`, qualified tensor names |
| [scaled-matmul-fp8.md](scaled-matmul-fp8.md) | **Native low-precision GEMM (`Op::ScaledMatMul`)** — FP8/FP6/FP4 + the parameterized `fNeXmY` minifloat family (all 28 formats), the `ScaledFormat` API/DX, specifying a format across compose-ops / Tensor DSL / `CompileOptions` / pyrlx, per-backend status (CPU/CUDA/ROCm/Metal/Vulkan) + hardware validation |
| [synth-matmul-kan.md](synth-matmul-kan.md) | **SynthMatMul & KAN — weights/activations as *functions*** — codebook weight-synthesis matmul (`Op::SynthMatMul`) + KAN Gaussian-RBF spline (`Op::SplineActivation`): the "functions not data" idea + on-chip reconstruction, the honest roofline (decode split-K **3–4×**, prefill reconstruct→MPS **6.5×**, what didn't work), fp8/fp4/nvf4/custom codebooks (`synth_matmul_qcodebook`), VJP + Muon, and the **zero-copy GPU-resident training loop** (`optimizer_step_resident`) |
| [nan-debugging.md](nan-debugging.md) | **Localizing NaN/Inf** at the compiler/IR level — static lint (`RLX_LINT_NUMERICS`) for provable constant blow-ups + runtime localizer (`RLX_DEBUG_NANS`) that names the culprit op vs a propagator, with provenance and a fix hint; where it lives and how to extend it to a backend |
| [weight-compute-caching.md](weight-compute-caching.md) | **Computing weight-derived tensors once, not every forward** — compile-time fold (`param_bindings` / offline [`rlx-bake`](../crates/io/rlx-bake/) → `*.rlx`), and runtime hoist (`cache_param_invariant` / `RLX_CACHE_PARAM_INVARIANT`) |
| [rlx-bake.md](rlx-bake.md) | **`rlx-bake` walkthrough** — what bake is (vs model+weights), pipeline, format / encrypt, `.rlxp` export, full MNIST train→bake→encrypt→run steps and how to read the stats |
| [rlxp.md](rlxp.md) | **`.rlxp` package format** — flat mmap (default) + hybrid hot/warm/cold, optional ZIP/dir, optional executable MIR graph, sidecars, dist placement, GGUF/ONNX import |
| [rlx-env-vars.md](rlx-env-vars.md) | **Exhaustive `RLX_*` inventory** — every env / option identifier in the tree, grouped by backend/area, with curated-catalog and code-read marks (`just gen-rlx-env-vars`) |
| [egpu.md](egpu.md) | **External GPU over USB4/Thunderbolt** (`Device::Egpu`) — what macOS withholds (a class-0x03 driver, not the bus), building `rlx-egpu`, the signed-firmware manifest + `pull_gpu_firmware.sh`, ahead-of-time kernel packs (compile on a ROCm/CUDA host, read with no toolchain), and **how to build the DriverKit extension**: entitlement, IOKit personality, user-client contract, helper wire protocol, signing/notarizing, and pointing rlx at it with `DextConfig` |
| [../DOCTOR.md](../DOCTOR.md) | **`cargo rlx doctor`** — what runs on this machine, what is missing and the fix; known issues, settings, toolchain discovery, tested versions, XDNA setup, the version matrix |
| [troubleshooting.md](troubleshooting.md) | **Start here when something is wrong** — run/compile errors by message, wrong numbers on one device (`cargo rlx debug`), NaN/Inf, slowness, backend-only test failures |
| [development.md](development.md) | Dev workflow: `just` recipes, pyrlx, tests, dispatch probes, `Op::Scan` unroll / host contract |
| [adr/](adr/README.md) | **Architecture decision records** — why the prelude is empty, why optimizations are opt-in, what belongs in core vs downstream, why models live out of tree, known failures as data |
| [rlx-circuit](../crates/tooling/rlx-circuit/README.md) | **Exact integer arithmetic beside a language model** — what it answers, accuracy and cost per device, how the circuit is built, where the base model computes a sum |
| [rlx-stablehlo](../crates/io/rlx-stablehlo/README.md) | **StableHLO / IREE export** — graph → StableHLO MLIR via the shared rlx-tpu lowering; NCHW kept via `dimension_numbers`; IREE round-trip parity test |
| [fpga-export.md](fpga-export.md) | **FPGA / SystemVerilog export**: `ExportTarget`, `FpgaExportConfig`, target-agnostic RTL, `HwTarget` matrix |
| [bitnet-fpga.md](bitnet-fpga.md) | **Ternary (BitNet b1.58) → FPGA**: absmean PTQ, QAT graph rewrite, `ExportQuantMode::Ternary`, openXC7 bitstream + UART run |
| [kv-retention.md](kv-retention.md) | **Selective KV retention + retrieval** — extending effective context past a fixed resident budget without per-step cost growing with total context: `Full`/`Sinks`/`HeavyHitter`/`Retrieval`/`Auto` policies, `RLX_QWEN3_RETENTION`, and the small-LM retrieval-quality findings |
| [metal-qwen3-decode-perf.md](metal-qwen3-decode-perf.md) | **Metal batch-1 decode, measured** — how qwen3-0.6B went 24 → 82 tok/s token-identically on an M4 Pro, and which "obvious" optimizations measured neutral or negative |
| [reference-parity-and-occupancy.md](reference-parity-and-occupancy.md) | **Rig-gated workstreams** — parity against a *reference* implementation (llama.cpp / NeMo) rather than cross-backend only, and kernel-occupancy profiling; both need hardware a dev box doesn't have, so this is the turnkey harness plan |
| [dual-encoder-retrieval-plan.md](dual-encoder-retrieval-plan.md) | *(design plan, not implemented)* Dual-encoder retrieval for the KV context store — why Q·K / K·K / lexical scoring all hit a ceiling, and the proposed seam |
| [apple-feedback-mpsgraph-crash.md](apple-feedback-mpsgraph-crash.md) | Feedback Assistant draft for the `MPSGraphExecutable` null dereference inside MetalPerformanceShadersGraph, with reproduction and `.ips` triage notes |
| [benchmarks/higher-order-ad.md](benchmarks/higher-order-ad.md) | Higher-order autodiff benchmarks |
| [benchmarks/mlx-linux.md](benchmarks/mlx-linux.md) | MLX on Linux/WSL: compile, CPU vs CUDA, vs `rlx-cpu` matmul benches |
| [benchmarks/coreml-training.md](benchmarks/coreml-training.md) | CoreML on-device training: RLX vs native `MLUpdateTask`, compute-unit sweep, overhead- vs compute-bound regimes (why `cpu`≥`ane`, and why the result flips with model size) |
| [benchmarks/frameworks-and-backends.md](benchmarks/frameworks-and-backends.md) | MNIST-training comparison **matrix**: every framework × backend, verified/rig/candidate status, `torch.compile`/Keras/MPSGraph/ORT runners, and the CUDA runbook |

Release notes: [`CHANGELOG.md`](../CHANGELOG.md) (workspace **0.2.20**).

Related repo docs:

- [`llms.txt`](../llms.txt) — workspace map for agents
- [`crates/bindings/pyrlx/README.md`](../crates/bindings/pyrlx/README.md) — Python install and quickstart
- [`crates/bindings/pyrlx/docs/dsl.md`](../crates/bindings/pyrlx/docs/dsl.md) — `graph()` / `Node` DSL, scalar literals, operators
- [`crates/bindings/pyrlx/docs/quickstart.md`](../crates/bindings/pyrlx/docs/quickstart.md) — explicit vs DSL builders
- [`crates/bindings/pyrlx/docs/backends.md`](../crates/bindings/pyrlx/docs/backends.md) — maturin feature matrix
- [`crates/bindings/pyrlx/examples/dsl_quickstart.py`](../crates/bindings/pyrlx/examples/dsl_quickstart.py) — runnable DSL demo
## License

MIT OR Apache-2.0.
