# GGUF backend execution paths

How `Op::DequantMatMul { scheme }` and grouped GGUF matmul reach each RLX
backend (current tree). For the full op matrix see
[op-coverage.md](op-coverage.md); for scheme definitions see
[`crates/core/rlx-ir/src/quant.rs`](../crates/core/rlx-ir/src/quant.rs).

## IR contract

| Input layout | Schemes |
|--------------|---------|
| 4 inputs: `x`, `w_q`, `scale`, `zp` | `Int8Block`, `Int8BlockAsym`, `Int4Block`, `Fp8E4m3`, `Fp8E5m2`, `Nvfp4Block` |
| 2 inputs: `x`, `packed_w` | All `Gguf*` variants (`scheme.is_gguf()`) |

GGUF schemes embed scales, mins, and sub-block metadata inside the packed
weight bytes — no separate scale/zp tensors.

## Shared GPU scheme ids

Metal, CUDA, ROCm, and WGPU use the same integer ids in `dequant_gguf`
kernels. Canonical helpers live in `rlx-gpu-host`
(`gguf_scheme_id` / `scheme_from_id`); each backend's `gguf_host` (or Metal's
`gguf_scheme_id` helper) re-exports them:

| id | `QuantScheme` | Block (elements) | Block (bytes) |
|----|---------------|------------------|---------------|
| 0 | `GgufQ4K` | 256 | 144 |
| 1 | `GgufQ5K` | 256 | 176 |
| 2 | `GgufQ6K` | 256 | 210 |
| 3 | `GgufQ8K` | 256 | 292 |
| 4 | `GgufQ2K` | 256 | 84 |
| 5 | `GgufQ3K` | 256 | 110 |
| 6 | `GgufIQ4NL` | 32 | 18 |
| 7 | `GgufIQ4XS` | 256 | 136 |
| 8 | `GgufTQ1_0` | 256 | 54 |
| 9 | `GgufTQ2_0` | 256 | 66 |
| 10 | `GgufMXFP4` | 32 | 17 |
| 11 | `GgufNVFP4` | 16 | 9 |
| 12–18 | IQ2 / IQ3 / IQ1 family | 256 | varies |
| 19 | `GgufQ4_0` | 32 | 18 |
| 20 | `GgufQ8_0` | 32 | 34 |
| 21 | `GgufQ4_1` | 32 | 20 |
| 22 | `GgufQ5_0` | 32 | 22 |
| 23 | `GgufQ5_1` | 32 | 24 |
| 24 | `GgufQ1_0` | 128 | 18 |
| 25 | `GgufQ2_0` | 128 | 34 |
| 26 | `GgufFV5` | 256 | 104 |
| 27 | `GgufFV5B` | 256 | 260 |
| 28 | `GgufG8_0` | 32 | 16 |
| 29 | `GgufPtq1_0` | 128 | 28 |
| 30 | `Fp8E4m3B128` | 128 | 132 |
| 31 | `Fp8E5m2B128` | 128 | 132 |

`Fp8E4m3B128` / `Fp8E5m2B128` are not GGML types: they are the HF `fp8` /
DeepSeek-V3 block layout (FP8 E4M3 / E5M2 codes, one f32 scale per 128 along K) packed into
self-contained `f32 scale | 128 codes` blocks so it rides this path.
`rlx_flow::formats::SafetensorsSource::fp8_packed` produces it from a
safetensors checkpoint; the codec is `rlx_ir::lowp_codec::fp8_b128`.

On Metal these are the only packed schemes that may live in the external
weight buffer by default, so one copy serves every executable of a sharing
scope (`rlx_runtime::with_param_sharing_scope`): both of their encode paths —
`fp8b128_mv_f32_sg` and `dequant_gguf` — take the weight as its own buffer
binding (`resolve_off`), and requiring GPU dequant rules out the host
fallback, which reads the activation arena. See `is_shareable_fp8_weight` in
`rlx-metal/src/backend/compile.rs`; another scheme can join once every path it
takes binds the weight the same way.

⚠️ **Adding a scheme takes two edits per backend, not one.** Each
`dequant_gguf` kernel opens with a guard that routes everything *except* an
explicit list of small-block ids into a 256-element branch:

```c
if (scheme_id != 6u && ... && scheme_id != 30u && scheme_id != 31u) { /* 256-elem */ }
```

A new sub-256 scheme needs its id added to that exclusion list as well as its
own branch — three copies, in
`rlx-metal/src/dequant_gguf.msl`, `rlx-gpu-kernels/kernels/dequant_gguf.cu`
(shared with ROCm) and `rlx-wgpu/src/kernels/dequant_gguf.wgsl`. Miss the
guard and the branch is unreachable: the weights decode through the wrong
block geometry and the model degrades silently. Vulkan has no `dequant_gguf`
path and needs neither. wgpu has a third edit: `gguf_gpu::kernel_supports_scheme`
lists the branched ids, and an id outside it quietly takes the host
dequant (correct, but D2H/H2D per call); `tests/gguf_kernel_scheme_coverage.rs`
checks the list against the WGSL branches.

Note also that backends treat "has an id" as "has an on-device branch" —
`rlx_metal::has_metal_dequant_kernel` is literally
`gpu_dequant_scheme_id().is_some()`, and `rlx_gpu_host::gguf_scheme_id`
*panics* for a scheme without one. So the id row and the kernel branches have
to land together; omitting the id to "just host-route" crashes instead.

Map GGUF file dtypes to IR: [`rlx_cpu::quant_scheme_for_ggml`](../crates/backends/rlx-cpu/src/gguf_scheme.rs)
(`GgmlType` → `QuantScheme` for loader / graph builders).

GPU backends must **not** hand-roll this table: encode/decode via
`QuantScheme::gpu_dequant_scheme_id` / `from_gpu_dequant_scheme_id`
(defined once by `define_gguf_gpu_dequant_ids!` in `rlx-ir`).
`rlx-gpu-host::{gguf_scheme_id,scheme_from_id}` (re-exported from each
backend `gguf_host`) only delegates.

IQ-family kernels take a ~33 KB grid LUT (see `rlx_gguf::iq_grids`); staged
once per device context on Metal/CUDA/ROCm/WGPU.

## Per-backend summary

| Backend | GPU dequant | Fused GEMV (`m = 1`) | On-device constexpr (ANE) | Host / compile fallback |
|---------|-------------|----------------------|----------------------------|-------------------------|
| **CPU** | — | block-wise fused matmul in `rlx-cpu::gguf_matmul`; f32 activations unless opted in (routing: `rlx-cpu::gguf_route`, see the [rlx-cpu README](../crates/backends/rlx-cpu/README.md#gguf-matmul-routing)) | — | always available |
| **Metal** | `dequant_gguf.msl` → MPS sgemm | Q4_K, Q4_0, Q4_1, Q8_0, IQ4NL, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M (2–4 rows: the GEMV per row) | MIL `mul`+`sub` for K/IQ/TQ/MX (see ANE) | `RLX_METAL_DEQUANT_GPU_DISABLE=1` |
| **CUDA / ROCm** | `dequant_gguf.cu` → BLAS | Q8_0, Q4_K, Q5_K, Q6_K (`dequant_matmul_gguf_gemv_elem`; 2–4 rows, a verify step's, `dequant_matmul_gguf_gemv_rows`, each row as at `m = 1`); CUDA also Q1_0, Q2_0, G8_0 | — | same disable pattern |
| **WGPU** | `dequant_gguf.wgsl` → `matmul_bt`; grouped MoE GPU | — | — | `gguf_host` when scratch exceeds limits |
| **ANE (CoreML)** | hybrid host segments | — | MIL `mul` + optional `sub` | `RLX_COREML_HOST_DEQUANT=1` |
| **TPU** | — | — | — | host dequant at HLO emit (`Constant`, `quant_param_bindings`, or runtime `set_param_typed` on deferred Param) |
| **MLX** | Q1_0 on-device (`dequant_q1_0.metal`); other GGUF host dequant + cache | — | — | `RLX_MLX_GGUF_HOST_FALLBACK=1` / `RLX_MLX_Q1_HOST=1` |
| **QNN (Hexagon)** | — | — | — | host dequant → f32 MatMul (`rlx_qnn::dequant`, `set_param_typed` U8) |

Non-GGUF FP8 / NVFP4 block matmul on Metal uses `dequant_matmul_fp8` /
`dequant_matmul_nvfp4` MSL when no deferred host ops are pending.

## MLX schemes (`MlxAffine` / `MlxMxfp4` / `MlxMxfp8`)

Separate from GGUF: weights are `[n, k]` packed along K (mlx-lm Linear).
IR still uses 4 inputs (`x`, `w_q`, `scale`, `zp`); mxfp ignores `zp`.

| Backend | Path |
|---------|------|
| **CPU** | `Thunk::DequantMatMulMlx` (`rlx-mlx-io`) |
| **Metal** | MSL GEMV (`m=1`) / tiled GEMM (`m>1`); `scheme.mlx_gpu_launch()` |
| **CUDA / ROCm** | `dequant_matmul_mlx.cu` (`_gemv` / `_gemm`) |
| **WGPU** | `dequant_matmul_mlx.wgsl` (tiled TM=8) |
| **Vulkan** | `dequant_matmul_mlx.comp` — 1-D `gid` (MoltenVK-safe) |
| **TPU** | Host dequant at HLO emit → `dot_general` |
| **MLX** | Affine → `quantized_matmul`; mxfp host-dequant + **dequant cache** then on-device `matmul` |
| **CoreML** | Host-bake `MlxAffine` / `MlxMxfp*` → f32 matmul (same as GGUF off-path) |
| **QNN** | Host-dequant when w/scale/bias are Constants; Param weights → explicit error |

Disable on-device: `RLX_MLX_DEQUANT_GPU_DISABLE` (or `RLX_METAL_DEQUANT_GPU_DISABLE`).
See [mlx-weights.md](mlx-weights.md) for loaders / `import-mlx --keep-packed`.

## P0–P5 deliverables

| Id | What | Primary files |
|----|------|-----------------|
| **P0** | ANE on-device Q2/Q3/Q6_K (+ per-element `[nb,32]` scales) | `rlx-coreml/src/mil/helpers.rs`, `mod.rs` (`bake_ondevice_weight`) |
| **P1** | WGPU GPU dequant path | `rlx-wgpu/src/kernels/dequant_gguf.wgsl`, `gguf_gpu.rs`, `backend.rs` |
| **P2** | Metal FP8 / NVFP4 GPU dequant matmul | `rlx-metal/src/kernels.rs` (`dequant_matmul_fp8`, `dequant_matmul_nvfp4`) |
| **P3** | `GgufQ4_1` IR scheme + kernel id 21 | `rlx-ir/src/quant.rs`, all `gguf_host.rs`, MSL/CUDA/WGSL |
| **P4** | TPU compile-time GGUF → f32 HLO dot | `rlx-tpu/src/lower/lower.rs` (`lower_dequant_matmul_gguf`) |
| **P5** | Metal fused decode GEMV (Q4_K, Q4_0, Q4_1, Q8_0, IQ4NL, IQ2/3/1 family) | `rlx-metal/src/dequant_gguf.msl`, `backend.rs`, `tests/iq_mv_parity.rs` |

## Backlog follow-up — landed

| Item | What | Primary files |
|------|------|-----------------|
| **B1** | MLX + `dequant_cache` Q4_1 / Q5_0 / Q5_1 | `rlx-mlx/src/lower/` (`helpers` dequant cache), `rlx-cpu/src/dequant_cache.rs` |
| **B2** | WGPU + Metal dequant parity; Metal fused GEMV tests | `rlx-wgpu/tests/gguf_dequant_parity.rs`, `rlx-metal/tests/iq4_dequant_parity.rs`, `iq_mv_parity.rs`, `q40_q80_mv_parity.rs` |
| **B3** | CoreML MIL on-device IQ/TQ/MX + K-quants | `rlx-coreml/tests/mil_p15.rs`, `mil/helpers.rs` |
| **B4** | WGPU grouped MoE GPU path | `rlx-wgpu/src/gguf_gpu.rs` |
| **B5** | `GgufQ5_0` / `GgufQ5_1` IR + kernel ids 22 / 23; `quant_scheme_for_ggml` | `rlx-ir`, MSL/CUDA/WGSL, `rlx-cpu/src/gguf_scheme.rs` |

**Kernel routing note:** legacy 32-element schemes (ids 19–23) must be excluded
from the 256-element K-quant branch guard at the top of `dequant_gguf` (MSL/CUDA/WGSL).
Otherwise Q4_1+ fall through with wrong block stride.

## Metal

**Default path:** `encode_dequant_gguf` writes f32 `[n,k]` scratch, then
`encode_mps_sgemm_bt`.

**Fused GEMV** (skips scratch; decode-only, `m == 1`):

| Scheme | Constraint | Disable env |
|--------|------------|-------------|
| Q4_K | `k % 256 == 0` | `RLX_METAL_Q4K_FUSED_DISABLE=1` |
| Q4_K simdgroup | above + `n % 8 == 0` | `RLX_METAL_Q4K_SG_DISABLE=1` |
| Q4_0 | `k % 32 == 0` | `RLX_METAL_Q40_FUSED_DISABLE=1` |
| Q4_1 | `k % 32 == 0` | `RLX_METAL_Q41_FUSED_DISABLE=1` |
| Q8_0 | `k % 32 == 0` | `RLX_METAL_Q80_FUSED_DISABLE=1` |
| IQ4_NL | `k % 32 == 0` | `RLX_METAL_IQ4NL_FUSED_DISABLE=1` |
| IQ2_XXS | `k % 256 == 0` | `RLX_METAL_IQ2XXS_FUSED_DISABLE=1` |
| IQ2_XS | `k % 256 == 0` | `RLX_METAL_IQ2XS_FUSED_DISABLE=1` |
| IQ2_S | `k % 256 == 0` | `RLX_METAL_IQ2S_FUSED_DISABLE=1` |
| IQ3_XXS | `k % 256 == 0` | `RLX_METAL_IQ3XXS_FUSED_DISABLE=1` |
| IQ3_S | `k % 256 == 0` | `RLX_METAL_IQ3S_FUSED_DISABLE=1` |
| IQ1_S | `k % 256 == 0` | `RLX_METAL_IQ1S_FUSED_DISABLE=1` |
| IQ1_M | `k % 256 == 0` | `RLX_METAL_IQ1M_FUSED_DISABLE=1` |

**Query coverage:** [`has_metal_dequant_kernel`](../crates/backends/rlx-metal/src/backend/encode/ops.rs) (re-exported from `rlx_metal`).

## WGPU

1. Arena planner reserves `dequant_gguf_scratch_bytes(graph)` tail space.
2. If scratch fits `max_buffer_size`, dispatch `dequant_gguf` then `matmul_bt`
   (or grouped MoE GPU path below).
3. Otherwise fall back to `gguf_host` (CPU dequant + wgpu matmul).

**Grouped MoE (`DequantGroupedMatmulGguf`):** when scratch fits, CUDA-style GPU
path — host sort/unpermute, per-expert `dequant_gguf` + `matmul_bt` on sorted
token batches (`run_dequant_grouped_matmul_gguf_gpu` in `gguf_gpu.rs`).

**Limits:**

- Byte offsets in kernels are `u32` (arenas ≥ 4 GB need the host path).
- IQ branches mirror Metal/CUDA; WGPU parity tests cover Q4_0 / Q8_0 / Q4_1
  (`gguf_dequant_parity.rs`); Q5_0 / Q5_1 use the same kernel ids as Metal.
- Grouped MoE IQ/TQ integration: `rlx-runtime/tests/dequant_grouped_matmul_gguf.rs`
  (IQ2/IQ3 XXS+S, TQ2_0, IQ1_S × CPU / Metal / WGPU / CUDA). Run with
  `--test-threads=1` when multiple GPU backends are enabled in one binary.

## ANE (CoreML)

On-device constexpr (`LowerOptions::ondevice_dequant`) uses MIL `mul` and
optional `sub`:

| Schemes | Scale / offset tensor shape |
|---------|----------------------------|
| Q4_0, Q8_0, Q4_1, Q5_0, Q5_1, IQ4NL, IQ4XS, TQ1_0, TQ2_0, MXFP4, Q4_K, Q5_K, Q8_K, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_S | `[nb, 1]` broadcast over 32 quants |
| NVFP4, IQ2_XS, IQ2_S, IQ1_M | `[nb, 32]` per-element (two NVFP4 halves or sub-group scales within a chunk) |
| Q2_K, Q3_K, Q6_K | `[nb, 32]` per-element (sub-block scales vary within a chunk) |

IQ1_S / IQ1_M use MIL `sub` for the δ nudge (`offset = scale × δ`).

Schemes without a MIL lowering host-dequant at bake time via hybrid segments
or `RLX_COREML_HOST_DEQUANT=1`.

**Compute units:** unset `RLX_COREML_UNITS` → fp32 graphs use CoreML **CPU+GPU**
(avoids Neural-Engine `bnns::GraphCompile` SIGSEGVs on large programs); f16 /
`RLX_COREML_UNITS=ane` target the ANE. See `rlx_coreml::default_compute_units`.

## TPU

GGUF `DequantMatMul` is **not** lowered to on-device dequant HLO. Three paths:

**Compile-time bake** (`Constant` or `CompileOptions::quant_param_bindings` / `LowerParamBytes`):

1. Read packed bytes from `Op::Constant { data }` or the param-bytes map.
2. Host-dequant via `rlx_gguf` (`dequant_gguf_bytes` in `lower.rs`).
3. Embed f32 weights as an HLO constant → `dot_general`.

**Runtime Param** (no compile-time bytes):

1. Lower weight as an f32 HLO parameter `[k, n]` (`HloModule::gguf_deferred`).
2. `set_param_typed(name, packed_u8, U8)` host-dequants before PJRT upload.
3. `dot_general` uses the uploaded f32 slab.

Non-GGUF schemes still use the in-HLO `convert + scale/zp tile + dot` path.

## Environment variables

| Variable | Backend | Effect |
|----------|---------|--------|
| `RLX_METAL_DEQUANT_GPU_DISABLE=1` | Metal | Force CPU GGUF dequant |
| `RLX_GGUF_GEMV_ELEM=0` | CUDA / ROCm | Q4_K / Q6_K decode GEMV on the older block-strided kernels, Q5_K on dequant + matmul (Q8_0 keeps the element-strided kernel) |
| `RLX_METAL_Q4K_FUSED_DISABLE=1` | Metal | Disable Q4_K fused GEMV |
| `RLX_METAL_Q4K_SG_DISABLE=1` | Metal | Disable simdgroup Q4_K GEMV |
| `RLX_METAL_Q40_FUSED_DISABLE=1` | Metal | Disable Q4_0 fused GEMV |
| `RLX_METAL_Q41_FUSED_DISABLE=1` | Metal | Disable Q4_1 fused GEMV |
| `RLX_METAL_Q80_FUSED_DISABLE=1` | Metal | Disable Q8_0 fused GEMV |
| `RLX_METAL_IQ4NL_FUSED_DISABLE=1` | Metal | Disable IQ4_NL fused GEMV |
| `RLX_METAL_IQ2XXS_FUSED_DISABLE=1` | Metal | Disable IQ2_XXS fused GEMV |
| `RLX_METAL_IQ2XS_FUSED_DISABLE=1` | Metal | Disable IQ2_XS fused GEMV |
| `RLX_METAL_IQ3XXS_FUSED_DISABLE=1` | Metal | Disable IQ3_XXS fused GEMV |
| `RLX_METAL_IQ2S_FUSED_DISABLE=1` | Metal | Disable IQ2_S fused GEMV |
| `RLX_METAL_IQ3S_FUSED_DISABLE=1` | Metal | Disable IQ3_S fused GEMV |
| `RLX_METAL_IQ1S_FUSED_DISABLE=1` | Metal | Disable IQ1_S fused GEMV |
| `RLX_METAL_IQ1M_FUSED_DISABLE=1` | Metal | Disable IQ1_M fused GEMV |
| `RLX_COREML_HOST_DEQUANT=1` | ANE | Bake full f32 weights at compile |
| `RLX_COREML_UNITS` | ANE | `cpu`/`gpu`/`all`/`ane`; unset → fp32 CPU+GPU, f16 CPU+ANE |
| (arena planning) | WGPU | Auto host fallback when scratch does not fit |

## Code map

| Concern | Location |
|---------|----------|
| IR schemes | `crates/core/rlx-ir/src/quant.rs` |
| CPU reference + MoE | `crates/backends/rlx-cpu/src/gguf_matmul.rs` |
| Parse / dequant | `crates/io/rlx-gguf/src/lib.rs` |
| GgmlType → IR | `crates/backends/rlx-cpu/src/gguf_scheme.rs` |
| Dequant cache | `crates/backends/rlx-cpu/src/dequant_cache.rs` |
| Metal MSL + encode | `crates/backends/rlx-metal/src/dequant_gguf.msl`, `backend.rs` |
| CUDA / ROCm | `crates/backends/rlx-gpu-kernels/kernels/dequant_gguf.cu`, `rlx-cuda/src/gguf_gpu.rs` |
| WGPU | `crates/backends/rlx-wgpu/src/kernels/dequant_gguf.wgsl`, `gguf_gpu.rs` |
| ANE MIL | `crates/backends/rlx-coreml/src/mil/helpers.rs`, `mod.rs` |
| TPU HLO | `crates/backends/rlx-tpu/src/lower/lower.rs` |
| Python bindings | `crates/bindings/pyrlx/src/gguf.rs`, `gguf_convert.rs` |
| Convert CLI / lib | `crates/io/rlx-gguf-convert/` |

## Maintenance

When adding a GGUF scheme:

1. `QuantScheme` variant + `gguf_block_size` / `gguf_block_bytes` in `rlx-ir`.
2. `dequant_*` in `rlx-gguf`.
3. Branch in MSL, CUDA, and WGPU `dequant_gguf` (next scheme id).
4. `gguf_scheme_id` / `scheme_from_id` in every backend `gguf_host`.
5. CPU `gguf_matmul::dequant_block`, `dequant_cache`, MLX `dequant_gguf_weight`.
6. CoreML: host and/or on-device split in `mil/helpers.rs` if ANE-targeted.
7. Python: `pyrlx.convert_to_gguf` (safetensors → GGUF), `pyrlx.load_gguf` /
   `pyrlx.write_gguf` for direct file I/O.

## Python (`pyrlx`)

No backend required for pack/unpack or file I/O:

```python
import pyrlx as rlx

packed = rlx.quantize(weights_f32, dtype="IQ2_XXS")
back = rlx.dequant(packed, dtype="IQ2_XXS", num_elements=len(weights_f32))

rlx.convert_to_gguf("model.safetensors", "model.q4_k.gguf", "Q4_K", architecture="llama")
f = rlx.load_gguf("model.q4_k.gguf")
w = f.dequant_tensor("token_embd.weight")
```

Build with `maturin develop --features cpu,gguf-convert` (default). Optional
`gguf-onnx` / `gguf-pt` cargo features for ONNX / PyTorch checkpoints.
Tests: `crates/bindings/pyrlx/tests/test_gguf_*.py`; `just test-pyrlx`.
7. Parity test (Metal / WGPU / runtime integration as appropriate).
8. Refresh this doc and [op-coverage.md](op-coverage.md).
## License

MIT OR Apache-2.0.
