# Workspace layout

The umbrella `rlx` crate is a prelude that re-exports the framework; the
first-party workspace is 85 crates under
`crates/{core,backends,io,numerics,tooling,bindings}/`, each with its own
`README.md`.

```text
rlx                  umbrella prelude — re-exports the framework + common types

core/  — IR, compiler, autodiff, runtime
  rlx-ir             tensor IR: types, shapes, Op enum, verifier, serialization (leaf; no_std core)
  rlx-tensor         NumPy-style symbolic Tensor DSL (lazy: trace → fuse → any backend)
  rlx-flow           block assembly-line API for model builders (fusion-first)
  rlx-autodiff       JAX-shaped transforms on the MIR — grad / jvp / hvp / vmap
  rlx-fusion         MIR fusion passes + fused-op decomposition
  rlx-unfuse         shared IR unfuse/decompose pass for the GPU-family backends
  rlx-compile        HIR → MIR → LIR pipeline (legalize, memory plan, precision)
  rlx-opt            facade — re-exports fusion + autodiff + compile
  rlx-optim          training-step optimizers (Adam / Lion / Muon / SOAP / Sophia / …)
  rlx-driver         Device enum + driver layer (handles, arenas, buffers, streams)
  rlx-runtime        user-facing Session / CompiledGraph; feature-gated backends
  rlx-macros         proc macros — #[rlx_model] AOT model compilation
  rlx-extend         one prelude for extending rlx downstream (custom ops / blocks / DSL)
  rlx-collectives    in-graph collectives (all-reduce, WideEP moe_dispatch/combine, EPLB)
  rlx-distributed    multi-node pipeline parallel — partition + shard + transport, pool RAM

backends/  — one crate per hardware target
  rlx-cpu            CPU: SIMD (NEON/AVX) + BLAS dispatch + threaded arena executor
  rlx-metal          Apple Metal (custom MSL + MPSGraph + indirect command buffers)
  rlx-mlx            Apple MLX via hand-rolled C++ shim (eager + lazy)
  rlx-mlx-sys        low-level MLX C++ build + C-ABI shim (vendored mlx)
  rlx-coreml         Apple CoreML / Neural Engine — IR → MIL ML Program (Device::Ane)
  rlx-cuda           NVIDIA CUDA — cuBLAS + cuDNN + NVRTC kernels (opt. NCCL) via cudarc
  rlx-rocm           AMD ROCm/HIP — shares rlx-cuda's .cu sources, dispatched via HIP
  rlx-xdna           AMD XDNA / Ryzen AI NPU — Device::Xdna detection + AIE execution
  rlx-oneapi         Intel oneAPI Level Zero (Arc / Data Center Max) + SPIR-V kernels
  rlx-tpu            Google TPU via libtpu's PJRT plugin
  rlx-vulkan         native Vulkan compute (raw ash + embedded SPIR-V)
  rlx-wgpu           cross-platform GPU via wgpu (Metal / Vulkan / DX12 / WebGPU)
  rlx-webgl          WebGL2 GPGPU — render-to-texture graph execution in-browser
  rlx-qnn            Qualcomm Hexagon NPU — IR → QNN model (Device::Hexagon)
  rlx-cortexm        Cortex-M INT8 kernels for ARMv7E-M microcontrollers (no_std)
  rlx-fpga           FPGA — per-graph datapath synthesis (IR → Verilog → bitstream; no_std)
  rlx-cerebras       Cerebras Wafer-Scale Engine — IR → CSL → fabric simulator
  rlx-egpu           external GPU over USB4/Thunderbolt — IOKit PCI discovery + DriverKit
  rlx-gpu-host       backend-agnostic host-fallback kernels (D2H → CPU → H2D)
  rlx-gpu-kernels    shared CUDA/HIP C++ kernel sources (NVRTC / hipRTC)
  rlx-gpu-dispatch   shape-keyed kernel-variant dispatch table shared by all GPU backends
  rlx-cortexm-trainer  native fp32 trainer that emits rlx-cortexm's INT8 weights
  rlx-mcu            no_std int8/int4 kernels + in-place model files for speech models on MCUs

io/  — model + weight loading, conversion, packaging
  rlx-gguf           standalone GGUF v1/2/3 parser + dequant (every llama.cpp scheme)
  rlx-gguf-convert   safetensors / ONNX → GGUF with per-tensor quantization
  rlx-onnx           ONNX inference — native compile by default, optional ORT fallback
  rlx-onnx-import    ONNX → RLX HIR import (protobuf + op lowering)
  rlx-onnx-proto     vendored pure-Rust ONNX protobuf types (protoc-free)
  rlx-onnx-conformance   ONNX op-level conformance tests (ORT vs RLX)
  rlx-torch-import   PyTorch (torch.export) → RLX HIR (aten→rlx registry + gen crate)
  rlx-torch-ckpt     native PyTorch checkpoint reader (.pt / .pth / .bin) — no libtorch
  rlx-nemo           native loader for NVIDIA NeMo .nemo files
  rlx-dduf           HuggingFace DDUF (.dduf) package loader
  rlx-mlx-io         MLX weight layouts (mlx-community safetensors / .npz / affine+mxfp)
  rlx-hub            HuggingFace shard-aware download + verify (resumable, layer→shard)
  rlx-pkg            RLX package format (.rlxp) — flat hybrid mmap packs
  rlx-bake           offline bake: graph + weights → optimized *.rlx (optional encrypt)
  rlx-stablehlo      graph → StableHLO MLIR for IREE / MLIR toolchains (+ parameter files)
  rlx-program        package host logic as WebAssembly (tokenize, decode loops) — guest SDK
  rlx-text           tokenizers, chat templates, sampling for downstream LM apps

numerics/  — downstream domain packages (register against the custom-op scaffold)
  rlx-linalg         dense linear algebra via LAPACK (eigh / svd / qr / cholesky / solve)
  rlx-sparse         sparse linear algebra — CSR LU, mat-vec, conjugate gradient
  rlx-vq             fused vector-quantization kernel (nearest-codebook assignment)
  rlx-umap           parametric UMAP (fit / transform + k-NN)
  rlx-fdm            force density method — pin-jointed form-finding
  rlx-fem            nonlinear scalar P1 FEM on triangles (Poisson family)
  rlx-geo            exact integer Delaunay + discrete Voronoi custom ops
  rlx-lbm            moment-encoded lattice Boltzmann (HOME-LBM) — D2Q9 / D3Q27
  rlx-bbo            black-box optimization + FMQ/QGBS search
  rlx-bounded-es     gradient-free sampling from a model's values (bounded extremum seeking)
  rlx-rl             flow-map generative policies (FMQ / QGBS)
  rlx-peft           parameter-efficient adaptation — LoRA / IA3 / AdaLoRA / DoRA / OFT
  rlx-rng            bit-exact numpy + PyTorch random streams (MT19937 / PCG64 / randperm)
  rlx-numpy          numpy host numerics bit-for-bit (pairwise sum, half-even round, …)
  rlx-search         decode-side search: argmax / top-k, beam, CTC, forced alignment

tooling/
  rlx-check          device-free static graph checker (shape / dispatch / fusion / NaN)
  rlx-bench          benchmark harness + `rlx-gpu` GPU telemetry/control CLI
  rlx-hwprofile      host hardware profiler — GPU/VRAM detection for device selection
  rlx-corpus         named kernel corpus every compiler change must clear, by family
  rlx-opscope        data-pattern recorder — inject stat taps, sweep, mine exploitable structure
  rlx-megakernel     standalone study: how far MoE composes toward one device program
  rlxsl              scalar-expr manifest → per-language activation kernels (WGSL/CUDA/MSL/…)
  rlx-bindgen        generates the C header, C glue, Swift and `.pyi` from rlx-bind's tables

bindings/            (one API in every language — see crates/bindings/README.md)
  rlx-bind           the language-neutral core: op table + runtime API table (api.idl)
  pyrlx              Python bindings (PyO3) — run RLX graphs + HF models on any backend
  rlx-js             JavaScript bindings — an embedded QuickJS runtime with `rlx.*`
  rlx-capi           C ABI (generated `rlx.h`) — the hub for Swift and any FFI language
  rlx-swift          Swift package on the C ABI — iOS / macOS, `RLX.xcframework`
  rlx-go, rlx-java, rlx-csharp, rlx-ruby, rlx-julia, rlx-zig
                     generated bindings on the C ABI, one package per language
  rlx-ffi            C ABI for the distributed node — Apple xcframework + embedded hosts
  rlx-micro          C ABI for the Cortex-M kernels — no_std, no heap (MCU firmware)
  rlx-model-plugin   reference model plugin (a provider in a shared library)
  rlx-web            WebAssembly entry point — run models in-browser (CPU; WebGPU bring-up)
```

Each crate carries its own `README.md` covering public surface, build
commands, and internal gotchas. Model crates (`rlx-qwen3`, `rlx-nomic`, …)
and `rlx-splat` (3D Gaussian splatting) live in sibling repos, keeping RLX
core model-agnostic.

## Generated example folders

`./examples/` holds assembled, deployable demos — currently
`examples/tab-cluster/`, built by `just build-cluster-site` from
`crates/bindings/rlx-web/web/`. The page sources are committed so the folder is
browsable; its `pkg/` wasm bundle is gitignored as an 8.4 MB build artifact, so
rebuild it before deploying from a fresh clone.

## License

MIT OR Apache-2.0.
