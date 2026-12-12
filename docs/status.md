# Status by area

Maturity of each backend and subsystem. Per-op, per-backend support is generated
from each backend's `SUPPORTED_OPS` in [`op-coverage.md`](op-coverage.md); this
table summarizes it and adds what a coverage count can't show.

| Area                         | State                                         |
|------------------------------|-----------------------------------------------|
| CPU forward + backward       | Mature; the reference surface — **176/187** `OpKind`s claimed (fused/control expand before thunks) |
| Apple Metal forward          | Mature; widest claim of any backend (**179/187**); native fused Gru/Rnn/Mamba2 + training bwd |
| Apple MLX forward + backward | Mature; **168/187**; tier-1/2/3 backward parity |
| NVIDIA CUDA                  | **173/187**; shared `.cu` training/QAT/RNN/I8 depth; DenseSolve via cuSOLVER; optional NCCL (`--features nccl`); less field mileage than Metal |
| AMD ROCm                     | **171/187** — sister-crate parity to CUDA (shared kernels + hipSOLVER DenseSolve/Eigh) |
| TPU                          | **163/187**; HLO compose for norms/QAT/conv-bwd/MaxPool/Attention bwd; host for DenseSolve/SPD/`FftButterflyStage`; MiniLM-L6 E2E via PJRT |
| WGPU                         | **170/187**; coop-matrix paths under test; on-device C64 + native Gru/Rnn/Mamba2 / FftButterfly / act bwd |
| Apple CoreML / ANE (`Device::Ane`) | **164/187**; transformer block on-device (IR → MIL); Complex*/FftButterfly MIL; backward + on-device gradient training behind the `training` feature |
| Native Vulkan (`Device::Vulkan`) | **170/187**; broad SPIR-V set (norms/fused/RNN/vision-bwd/I8 quant/FFT butterfly) + host/unfuse for specialty ops; C64 arithmetic; parity on MoltenVK / lavapipe |
| Intel oneAPI (`Device::OneApi`) | **161/187**; OpenCL-C SPIR-V kernel set mirrors Vulkan depth when `RLX_ONEAPI_BUILD_KERNELS=1`; else CPU reference; DenseSolve stays HostOpDesc→LAPACK |
| Qualcomm Hexagon (QNN)       | Codegen + FFI runtime (`Device::Hexagon`): on-device INT8/INT4 `QMatMul`, `DequantMatMul`, `FusedAttentionBlock`, persistent session + context-binary save/load; x86 HTP functional sim (`just qnn-htp-sim`) |
| Cortex-M (INT8)              | Production: 96.6% MNIST on nRF52840 hardware  |
| FPGA                         | First-class SystemVerilog / bitstream export (`rlx_runtime::export`, `pyrlx.export_fpga`); Int8/Int4/Fp4, soft-port RTL + ECP5 / iCE40 / Xilinx7 synth |
| Reverse-mode AD              | Phase 1–9 complete; SelectiveScan, FusedTL    |
| Forward-mode AD (`jvp`/`hvp`)| Functional; thin public API                   |
| `vmap`                       | MVP — leading-axis batching                   |
| QAT (PTQ + STE + LSQ)        | Complete: EMA, Fixed, PerBatch, propagation; native FakeQuantize/LSQ on CUDA/ROCm/Vulkan/Metal/wgpu |
| OpKind coverage matrix       | **187** `OpKind`s; per-backend claims run **161–179**, generated from each backend's `SUPPORTED_OPS` — [`docs/op-coverage.md`](op-coverage.md) (`just gen-op-coverage`, gated by `just check-op-coverage`) |
| Qwen3 LM (safetensors + GGUF)| End-to-end on Metal: 100% top-1 parity vs HF; matches/beats Python MPS on most prefill shapes. Q4_K_M GGUF loads + runs |
| Op::DequantMatMul GGUF schemes | All llama.cpp schemes (incl. Q4_1, Q5_0, Q5_1, IQ/TQ/MX). GPU dequant on Metal/CUDA/ROCm/WGPU (shared scheme ids 0–23); **Metal fused GEMV** for Q4_K, Q4_0/1, Q8_0, IQ4NL, IQ2/3/1 families (`m=1` prefill); WGPU grouped MoE GPU when scratch fits; ANE MIL constexpr for K/IQ/TQ/MX; TPU compile-time + runtime Param bake. **pyrlx:** `quantize`, `load_gguf`, `convert_to_gguf`. See [docs/gguf-backend-paths.md](gguf-backend-paths.md). |
| Sampler chain                  | `SamplerChain` in `rlx-runtime::samplers`: Temperature, DynamicTemperature, TopK, TopP, TopNSigma, TypicalP, Mirostat v1/v2, XTC, DRY, RepetitionPenalty. Wired into `SampleOpts::into_chain()`; classic top-k/top-p stay on the fast path via `is_classic()`. |
| Quantized KV cache             | Per-layer K/V stored as q4_0 / q5_0 / q8_0 / f16 blocks via `rlx-runtime::quantized_kv`. Optional `mmap-kv` feature spills to a file-backed mapping for long contexts. |
| DiT modulation (`AdaLayerNorm` / `GatedResidual`) | First-class fused ops on every backend; fused **forward + backward** (packed reverse kernels), exact JVP + `vmap`; ONNX adaLN import fuses after param specialization. See [`docs/op-coverage.md`](op-coverage.md). |
| Eigendecomposition (`Op::Eigh` / `EighBatch`) | Differentiable symmetric eigensolver on all backends: CPU-native (LAPACK `dsyevd` f64), native on-device CUDA/ROCm batched Jacobi (cuSOLVER / hipSOLVER `SsyevjBatched`, `n ≤ 32`), f64 host-fallback elsewhere. Full reverse mode (`EighBackward`). |
| SPD-manifold Riemannian primitives | `SpdKarcherMeanWeighted` / `SpdLogMap` / `SpdExpMap` / `SpdParallelTransport` / `SpdMatrixFnBatch` as first-class ops on all backends, fully differentiable (analytic Riemannian VJPs, incl. the base point). |
| StableHLO / IREE export         | `rlx-stablehlo` / `ExportTarget::StableHlo`: shared rlx-tpu lowering printed as StableHLO; NCHW kept; weights as args or a safetensors parameter file; int8 weights as `i8`; multi-length specializations. IREE round trip (llvm-cpu) matches CPU on MLP, conv, Llama and BERT layers. |
| Run / compile errors            | `CompiledGraph::try_run`, `Session::try_compile` / `try_new` return `IoError` / `CompileError` that name the input, node, or device; `run` panics with the same messages. See [`docs/troubleshooting.md`](troubleshooting.md). |
| Static graph checker            | `rlx_runtime::check` folds shape/dtype verify + backend dispatch + missed-fusion hints + provable-NaN/Inf lint into one `CheckReport`; `cargo rlx check` (`--json`) and `#[rlx_model(check)]` (`RLX_CHECK`). |
| Weight-compute caching          | Compile-time `CompileOptions::param_bindings` (bake + broadcasting `ConstantFolding`) and run-time `cache_param_invariant` / `RLX_CACHE_PARAM_INVARIANT=1` (split prepare graph) compute weight-derived tensors once, not every forward. Validated CPU + CUDA. |
| Offline bake (`rlx-bake`)       | Merge graph + weights into a deployable `*.rlx` (skip-zero / ternary TQ2_0 / opt-in Q8_0, optional encrypt). CLI + crate; walkthrough [`docs/rlx-bake.md`](rlx-bake.md). |
| Complex dtypes (`C64` / `C128`) | `DType::C64` arithmetic (add/sub/mul/div) + cast matrix on CPU and on-device CUDA / ROCm / Vulkan / wgpu / oneAPI; `DType::C128` cast plumbing (arithmetic remains C64-only). Parity tests per backend. |
| WideEP MoE + NCCL               | Host `moe_dispatch` / `moe_combine` + EPLB (`rlx-collectives::{moe_ep,eplb}`); CUDA NCCL scaffold for device-resident `all_reduce` / `all_to_all` (`rlx-cuda --features nccl`). Toy: `wide_ep_toy` / `nccl_all_reduce_toy`. See [`docs/distributed.md`](distributed.md). |

## License

MIT OR Apache-2.0.
