# RLX

![status](https://img.shields.io/badge/status-0.2.20-blue)
![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-green)
![rust](https://img.shields.io/badge/rust-edition%202024-orange)
[![repo](https://img.shields.io/badge/github-MIT--RLX%2Frlx-black)](https://github.com/MIT-RLX/rlx)
[![site](https://img.shields.io/badge/site-docs%20%C2%B7%20demos-a31f34)](https://mit-rlx.github.io/rlx/)
[![IEEE HPEC 2026](https://img.shields.io/badge/IEEE-HPEC%202026-00629B)](https://ieeexplore.ieee.org/document/11802156)
[![arXiv](https://img.shields.io/badge/arXiv-2609.37916-b31b1b)](https://arxiv.org/abs/2609.37916)

**RLX is a machine-learning compiler and runtime for inference and training,
written in Rust.** A small, serializable tensor IR with JAX-shaped transforms
(`grad`, `jvp`, `hvp`, `vmap`) is legalized, fused and memory-planned
(HIR → MIR → LIR), then run through native kernels on CPUs, Apple Silicon,
NVIDIA, AMD, Intel, Google TPU, Qualcomm Hexagon, cross-platform GPU and the
browser, microcontrollers, FPGAs and the Cerebras WSE.

The design, IR and cross-backend benchmarks are described in
[*RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in
Rust*](https://ieeexplore.ieee.org/document/11802156), IEEE High Performance
Extreme Computing Conference (HPEC) 2026
([preprint: arXiv:2609.37916](https://arxiv.org/abs/2609.37916)).

[Highlights](#highlights) · [Hardware](#supported-hardware) ·
[Install](#installation) · [Quickstart](#quickstart) · [Examples](#examples) ·
[Models](#models) · [Bindings](#language-bindings) ·
[Architecture](#architecture) · [Docs](#documentation) ·
[Contributing](#contributing) · [Citation](#citation)

## Highlights

- **One IR, every backend.** Native kernels per target, with a portable
  fallback for any op a backend has not wired yet — and a report of which is
  which ([kernel dispatch](docs/kernel-dispatch.md)).
- **Training, not only inference.** Reverse- and forward-mode autodiff, `vmap`,
  optimizers from Adam to Muon and SOAP, quantization-aware training, and
  data / tensor / expert-parallel training across machines.
- **Bring your model.** Import from PyTorch (`torch.export`), ONNX, GGUF and
  safetensors; every llama.cpp quantization scheme, FP8 / FP6 / FP4 GEMM and
  INT8 / INT4.
- **Deploy anywhere.** Offline bake to a single `*.rlx`, `.rlxp` packages,
  StableHLO / IREE export, SystemVerilog for FPGAs, `no_std` for MCUs, and
  WebAssembly for the browser.
- **Every language.** The same API in Python, JavaScript, Swift and 20+ more,
  generated from one source.
- **Model-agnostic core.** Model definitions live in the sibling
  [`rlx-models`](https://github.com/MIT-RLX/rlx-models) workspace.

**Scope.** RLX is inference- and edge-first: the aim is the fastest, most
precise path on *each* backend × hardware pair for running, fine-tuning and
training-in-the-loop of transformer- and vision-scale models — not
frontier-scale pretraining.

## Supported hardware

| Feature | Backend | Platforms |
|---------|---------|-----------|
| `cpu` *(default)* | NEON / AVX + Accelerate / OpenBLAS / MKL | every host |
| `metal` | Metal Performance Shaders + MSL | macOS, iOS, tvOS, visionOS |
| `mlx` | Apple MLX (vendored) | macOS, iOS, tvOS, visionOS |
| `coreml` | CoreML / Neural Engine (`Device::Ane`) | macOS, iOS, tvOS, visionOS |
| `cuda` | cuBLAS / cuDNN / NVRTC (optional NCCL) | Linux, Windows + NVIDIA |
| `rocm` | hipBLAS / MIOpen | Linux + AMD |
| `mlx-cuda` | Apple MLX's CUDA backend | Linux + NVIDIA |
| `oneapi` | Intel oneAPI Level Zero (SPIR-V) | Linux + Intel GPU |
| `tpu` | libtpu PJRT plugin | Linux + Google Cloud TPU |
| `vulkan` | native Vulkan compute (`ash` + SPIR-V) | Linux, Windows (+ MoltenVK) |
| `gpu` | wgpu (Vulkan / DX12 / Metal / WebGPU) | cross-platform, browser |
| `egpu` | external GPU over USB4 / Thunderbolt | macOS |

Per-backend support runs **161–179 of 187** op kinds, generated from each
backend's claim set — see [`docs/op-coverage.md`](docs/op-coverage.md) and
[`docs/status.md`](docs/status.md). Targets outside the `Backend` model are
standalone crates: `rlx-cortexm` and `rlx-mcu` (`no_std` INT8 / INT4 for
microcontrollers), `rlx-fpga` (IR → SystemVerilog → bitstream), `rlx-qnn`
(Qualcomm Hexagon, `rlx-runtime`'s `qnn` feature), `rlx-xdna` (AMD Ryzen AI
NPU), `rlx-webgl` (WebGL2) and `rlx-cerebras` (IR → CSL).

**Apple platforms.** macOS, iOS, tvOS and visionOS carry CPU + Metal +
CoreML/ANE + MLX; watchOS is CPU/Accelerate only. On an iPad Pro all four
GPU-class backends match the CPU reference at `max|Δ| = 1.49e-8`; see
[`ios/README.md`](ios/README.md).

## Installation

```toml
[dependencies]
rlx = { version = "0.2", features = ["cpu"] }            # CPU
# rlx = { version = "0.2", features = ["cpu", "metal"] } # + Apple GPU
```

`mlx` and `rocm` build from the git tree (they need submodule and kernel-source
paths a crates.io package can't carry):

```toml
rlx = { git = "https://github.com/MIT-RLX/rlx", features = ["mlx"] }
```

Aggregates: `apple-silicon` (`cpu` + `metal` + `blas-accelerate`), `nvidia`
(`cpu` + `cuda`), `edge` (`cpu` + `cortexm` + `fpga`), `all-cpu` (`cpu` +
`gguf` + `linalg`). BLAS: `blas-accelerate`, `blas-mkl`, `blas-openblas`.

<details>
<summary>Optional components (off by default)</summary>

| Feature | Adds |
|---------|------|
| `tensor` | NumPy-style lazy `Tensor` DSL and the `rlx!` graph language (`rlx::tensor`) |
| `optim` | training-step optimizers — Adam / Lion / Muon / … (`rlx::optim`) |
| `distributed` | in-graph collectives and the `rlx::distributed` front door |
| `onnx` | run `.onnx` models — native compile, optional ORT fallback |
| `gguf` / `gguf-convert` | GGUF v1–v3 parse + dequant; safetensors / ONNX → GGUF |
| `peft` | LoRA / IA3 / AdaLoRA / DoRA / OFT adapters (`rlx::peft`) |
| `linalg` / `sparse` | dense LAPACK and sparse linear algebra |
| `rng` | bit-exact NumPy / PyTorch random streams (`rlx::rng`) |
| `umap`, `geo`, `splat`, `bench` | UMAP, Delaunay / Voronoi, Gaussian-splat opcodes, benchmark harness |

</details>

**From source.**

```sh
git clone --recurse-submodules https://github.com/MIT-RLX/rlx   # MLX is a shallow submodule
cargo build --release                                           # CPU
cargo build --release --features metal,mlx                      # Apple GPU
```

## Quickstart

`use rlx::prelude::*;` brings in graph types, `Session`, `Device`, ops and
`Result`.

```rust
use rlx::prelude::*;

let mut g = Graph::new("hello");
let x = g.input("x", Shape::new(&[1, 4], DType::F32));
let w = g.param("w", Shape::new(&[4, 2], DType::F32));
let y = g.mm(x, w); // GraphExt builders infer the output shape
let y = g.relu(y);
g.set_outputs(vec![y]);

let mut compiled = Session::new(Device::Cpu).compile(g);
compiled.set_param("w", &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]);
let out = compiled.run(&[("x", &[1.0, 2.0, 3.0, 4.0])]);
assert_eq!(out[0], vec![4.0, 6.0]); // `run` returns one Vec<f32> per graph output
```

Mistakes are reported by name — ``the graph has no input `X` (did you mean
`x`?)`` — as a panic from `run`, or an `IoError` from `try_run` /
`try_compile`.

The same IR can be written as NumPy-style lazy tensors (feature `tensor`),
which trace, fuse and run on the fastest backend built in:

```rust
use rlx::prelude::*; // features `cpu` + `tensor`

let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], [3]);
let c = (&a + &Tensor::ones([3])).relu();
assert_eq!(c.to_vec(), vec![2.0, 3.0, 4.0]); // runs on the fastest backend built in
```

…or in the `rlx!` graph language, where `@` is matmul and shapes are inferred:

```rust
use rlx::prelude::*; // feature `tensor`

let g = rlx! {
    graph "mlp";
    input x: [?, 784];              // `?` = dynamic batch
    param w1: [784, 256];  param b1: [256];
    param w2: [256, 10];   param b2: [10];

    let h = gelu(x @ w1 + b1);
    let y = h @ w2 + b2;
    out y;                          // → rlx_ir::Graph
};
assert_eq!(g.outputs.len(), 1);
```

Every workspace crate is also reachable as a module (`rlx::ir`, `rlx::opt`,
`rlx::runtime`, …), or can be depended on directly for the smallest dep tree.

## Examples

Runnable versions live in each crate's `examples/` (e.g.
`cargo run -p rlx-runtime --example int8_qat_train --features cpu`).

### Training

`grad_with_loss` builds a backward graph whose outputs are
`[loss, ∂loss/∂param…]`; optimizers come from
[`rlx-optim`](crates/core/rlx-optim).

```rust
use rlx::prelude::*; // feature `optim` for the optimizers

// Fit y = x·w to targets made with w* = [2, -3]: loss = Σ (x·w − y)².
let mut f = Graph::new("linreg");
let x = f.input("x", Shape::new(&[4, 2], DType::F32));
let y = f.input("target", Shape::new(&[4, 1], DType::F32));
let w = f.param("w", Shape::new(&[2, 1], DType::F32));
let pred = f.mm(x, w);
let err = f.sub(pred, y);
let sq = f.mul(err, err);
let loss = f.sum(sq, vec![0, 1], false);
f.set_outputs(vec![loss]);

let backward = grad_with_loss(&f, &[w]);          // outputs: [loss, ∂loss/∂w]
let mut c = Session::new(Device::Cpu).try_compile(backward).expect("compiles");

let xs = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0];
let ys = [2.0f32, -3.0, -1.0, 7.0];
let mut wv = vec![0.0f32; 2];
let mut opt = Adam::new(0.1);
let mut last = f32::MAX;
for step in 0..300 {
    c.set_param("w", &wv);                             // upload the current weights
    let out = c.run(&[("x", &xs), ("target", &ys), ("d_output", &[1.0])]); // seed ∂loss/∂loss = 1
    last = out[0][0];
    opt.step("w", &[2, 1], &mut wv, &out[1]);          // in-place Adam update
    opt.end_iteration();
    if step % 100 == 0 { println!("step {step}: loss {last:.5}"); }
}
assert!(last < 1e-3 && (wv[0] - 2.0).abs() < 0.05 && (wv[1] + 3.0).abs() < 0.05);
```

Beyond the step itself, `Trainer` provides learning-rate schedules, gradient
accumulation, dynamic loss scaling, data-parallel replicas and evaluation /
early stopping / checkpoints; QAT covers PTQ, straight-through estimators and
LSQ. `RLX_DEBUG_NANS` names the op that produced a NaN
([`docs/nan-debugging.md`](docs/nan-debugging.md)).

### Autodiff on the fastest device

```rust
use rlx::prelude::*;

// f(x) = Σ tanh(x)², and its gradient ∂f/∂x = 2·tanh(x)·(1 − tanh(x)²).
let mut f = Graph::new("f");
let x = f.input("x", Shape::new(&[4], DType::F32));
let t = f.tanh(x);
let sq = f.mul(t, t);
let s = f.sum(sq, vec![0], false);
f.set_outputs(vec![s]);

let df = grad(&f, &[x]);                       // reverse mode; outputs [∂f/∂x]
let device = fastest_device();                 // Metal / CUDA / wgpu / … else CPU
let mut c = Session::new(device).try_compile(df).expect("compiles");
let xs = [0.5f32, -1.0, 2.0, 0.0];
let g = c.run(&[("x", &xs), ("d_output", &[1.0])]); // `d_output`: the seed ∂f/∂f
for (gi, xi) in g[0].iter().zip(xs) {
    let th = xi.tanh();
    assert!((gi - 2.0 * th * (1.0 - th * th)).abs() < 1e-4);
}
```

Mixed precision, compile caching and per-op dispatch overrides go through
[`CompileOptions`](crates/core/rlx-runtime/src/options.rs).

### Distributed training

Data-parallel across machines, one process per box. With `TOPOLOGY=iroh`,
relays and pkarr discovery traverse NAT and firewalls — no `ip:port` wiring:

```bash
# rank 0 — e.g. a Mac on Metal
RANK=0 WORLD=2 TOPOLOGY=iroh RLX_IROH_SEED=cafe1234 RLX_DEVICE=metal \
  cargo run -p rlx-vision-bench --features iroh -- --model cnn --epochs 5

# rank 1 — e.g. a Linux CUDA box, even behind an inbound-blocking firewall
RANK=1 WORLD=2 TOPOLOGY=iroh RLX_IROH_SEED=cafe1234 RLX_DEVICE=cuda \
  cargo run -p rlx-vision-bench --features iroh -- --model cnn --epochs 5
```

In-graph collectives, WideEP expert-parallel MoE with EPLB, and an optional
NCCL path are covered in [`docs/distributed.md`](docs/distributed.md) and
[`docs/iroh-transport.md`](docs/iroh-transport.md). The same training runs in
the browser, one data-parallel rank per tab or device:
`just build-cluster-site && just serve-web --open cluster.html`
([`rlx-web`](crates/bindings/rlx-web/README.md)).

### Extending RLX

Add an architecture block without editing core: implement
[`LayerStage`](crates/core/rlx-flow), composing primitives through `FlowCtx`.
It lowers to ordinary primitives, so it stays visible to fusion on every
backend.

```rust
use rlx_extend::prelude::*;

struct GatedMlp { gate: String, up: String, down: String }

impl LayerStage for GatedMlp {
    fn name(&self) -> &str { "gated_mlp" }

    fn emit_layer(&self, ctx: &mut FlowCtx<'_>, x: FlowValue)
        -> anyhow::Result<(FlowValue, StageArtifacts)>
    {
        let g = ctx.linear(&x, &self.gate, false)?;  // curated primitive builders
        let g = ctx.silu(&g);
        let u = ctx.linear(&x, &self.up, false)?;
        let h = ctx.mul(&g, &u);
        let out = ctx.linear(&h, &self.down, false)?;
        Ok((out.clone(), StageArtifacts::hidden_only(out.shape().clone())))
    }
}

let flow = ModelFlow::new("my_model")
    .input("x", Shape::new(&[1, 16], DType::F32))
    .layer_stage(GatedMlp { gate: "gate".into(), up: "up".into(), down: "down".into() });
```

New ops implement [`OpExtension`](crates/core/rlx-ir) + `register_op`;
`cargo rlx new-op` / `new-model` scaffold either seam. All four extension seams:
[`docs/extending.md`](docs/extending.md).

## Models

### Import from PyTorch

[`rlx-torch-import`](crates/io/rlx-torch-import/README.md) runs
`torch.export`, maps each ATen op onto RLX ops, and emits a runnable bundle
(graph + weights) and/or a standalone RLX crate — then checks parity against
PyTorch. No ONNX in the loop.

```python
import pyrlx, torch
from torchvision.models import resnet18

model = resnet18(weights="DEFAULT").eval()
pyrlx.from_torch(model, (torch.randn(1, 3, 224, 224),), out_dir="out/", verify=True)
# → out/bundle/            runnable HIR graph + weights   (parity: cosine 1.000000)
#   out/rlx-resnet18/      standalone RLX crate you can ship / edit
```

```bash
rlx-torch-import model.py -o out/ --emit bundle,crate --verify --device cuda
```

Verified at cosine 1.000000 on CPU and CUDA across MLP, encoder-decoder, CNN,
LLaMA (rotary + GQA), DINO / ViT and the FLUX MMDiT; HuggingFace models keep
their canonical weight names. Per-model examples:
[`pyrlx/examples/`](crates/bindings/pyrlx/examples/README.md). `torch.export`
captures the forward graph; train it with RLX's own autodiff.

### Pretrained models

Model definitions — Qwen3 / Qwen3.5, BERT / Nomic embeddings, SAM and more —
live in [`rlx-models`](https://github.com/MIT-RLX/rlx-models), with turnkey
runners and the `rlx-run` CLI:

```bash
rlx-run qwen3   --weights qwen3-0.6b.gguf --prompt "hello"   # GGUF or safetensors
rlx-run inspect --weights model.gguf                         # tensors + metadata
```

Quantized weights work from Python too:

```python
import pyrlx
gguf = pyrlx.load_gguf("qwen3-0.6b-Q4_K_M.gguf")        # inspect tensors + metadata
pyrlx.convert_to_gguf("model.safetensors", "out.gguf", quant="Q4_K_M")
```

Qwen3 runs end-to-end on Metal at 100% top-1 parity with HuggingFace
([`docs/gguf-backend-paths.md`](docs/gguf-backend-paths.md)).

## Language bindings

The same graph builders and runtime in every language, generated from one
source ([`rlx-bind`](crates/bindings/rlx-bind)) and tested one-to-one against
it; each package ships the same six examples printing the same numbers.

[Python](crates/bindings/pyrlx) ·
[JavaScript](crates/bindings/rlx-js) ·
[Swift](crates/bindings/rlx-swift) ·
[C](crates/bindings/rlx-capi) ·
[C++](crates/bindings/rlx-cpp/README.md) ·
[Go](crates/bindings/rlx-go/README.md) ·
[Java](crates/bindings/rlx-java/README.md) ·
[Kotlin](crates/bindings/rlx-kotlin/README.md) ·
[C#](crates/bindings/rlx-csharp/README.md) ·
[Node.js / TypeScript](crates/bindings/rlx-node/README.md) ·
[Browser (wasm)](crates/bindings/rlx-web) ·
[Dart](crates/bindings/rlx-dart/README.md) ·
[Ruby](crates/bindings/rlx-ruby/README.md) ·
[Julia](crates/bindings/rlx-julia/README.md) ·
[R](crates/bindings/rlx-r/README.md) ·
[MATLAB / Octave](crates/bindings/rlx-matlab/README.md) ·
[Zig](crates/bindings/rlx-zig/README.md) ·
[Lua](crates/bindings/rlx-lua/README.md) ·
[PHP](crates/bindings/rlx-php/README.md) ·
[Nim](crates/bindings/rlx-nim/README.md) ·
[D](crates/bindings/rlx-d/README.md) ·
[V](crates/bindings/rlx-v/README.md) ·
[Haskell](crates/bindings/rlx-haskell/README.md) ·
[OCaml](crates/bindings/rlx-ocaml/README.md) ·
[Elixir](crates/bindings/rlx-elixir/README.md) ·
[Odin](crates/bindings/rlx-odin/README.md)

Build commands and a side-by-side snippet per language:
[`crates/bindings/README.md`](crates/bindings/README.md). Name mapping:
[`docs/bindings-api.md`](docs/bindings-api.md); adding an op or a language:
[`docs/bindings.md`](docs/bindings.md).

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <img alt="RLX architecture: model sources feed the compiler (HIR, MIR, LIR), which feeds the runtime; the runtime dispatches to CPU, Apple, NVIDIA, AMD, Intel, Google TPU, portable GPU and edge backends. Language bindings drive the runtime; compiled graphs export to deployable formats." src="docs/assets/architecture-light.svg" width="100%">
  </picture>
</p>

| Layer | Crates |
|-------|--------|
| IR and front ends | `rlx-ir`, `rlx-tensor`, `rlx-flow`, `rlx-macros`, `rlx-extend` |
| Optimize | `rlx-autodiff`, `rlx-fusion`, `rlx-compile`, `rlx-opt`, `rlx-optim` |
| Execute | `rlx-runtime`, `rlx-driver`, one crate per backend under `crates/backends/` |
| Distributed | `rlx-collectives`, `rlx-distributed` |
| Model I/O | `rlx-gguf`, `rlx-onnx`, `rlx-torch-import`, `rlx-pkg`, `rlx-bake`, `rlx-stablehlo`, `rlx-hub`, `rlx-text` |
| Numerics | `rlx-linalg`, `rlx-sparse`, `rlx-peft`, `rlx-rng`, `rlx-search`, … |
| Tooling | `rlx-check`, `rlx-bench`, `rlx-corpus`, `rlxsl`, `rlx-bindgen` |

The umbrella `rlx` crate re-exports the framework; the workspace is 85 crates,
each with its own `README.md`. Full inventory:
[`docs/workspace-layout.md`](docs/workspace-layout.md).

Every op runs **natively** when the backend claims it, is **lowered** to
portable primitives when it doesn't, or fails compile with a diagnostic.
`RLX_DISPATCH_REPORT=1` prints which path each op kind took —
[`docs/kernel-dispatch.md`](docs/kernel-dispatch.md).

## Documentation

Topic guides live in [`docs/`](docs/README.md). Good starting points:

| Doc | Covers |
|-----|--------|
| [`troubleshooting.md`](docs/troubleshooting.md) | **start here when something is wrong** — errors, wrong numbers on one device, NaN, slowness |
| [`status.md`](docs/status.md) | maturity of each backend and subsystem |
| [`op-coverage.md`](docs/op-coverage.md) | per-op × per-backend support matrix (single source of truth) |
| [`backend-selection.md`](docs/backend-selection.md) | runtime device switching — `GraphDevices`, `DeviceRouter`, cost-based picking |
| [`kernel-dispatch.md`](docs/kernel-dispatch.md) | native vs portable kernels, dispatch reports and overrides |
| [`gguf-backend-paths.md`](docs/gguf-backend-paths.md) | GGUF quant schemes and each backend's dequant / fused-GEMV path |
| [`scaled-matmul-fp8.md`](docs/scaled-matmul-fp8.md) | native FP8 / FP6 / FP4 GEMM + `fNeXmY` minifloats |
| [`weight-compute-caching.md`](docs/weight-compute-caching.md) | computing weight-derived tensors once, not every forward |
| [`rlx-bake.md`](docs/rlx-bake.md) | offline bake: graph + weights → optimized / encrypted `*.rlx` |
| [`distributed.md`](docs/distributed.md) / [`iroh-transport.md`](docs/iroh-transport.md) | data / tensor / expert-parallel training + NAT-traversing transport |
| [`fpga-export.md`](docs/fpga-export.md) | IR → SystemVerilog → bitstream export |
| [`extending.md`](docs/extending.md) | extension seams for downstream crates |
| [`development.md`](docs/development.md) | contributor workflow, gates and conventions |
| [`adr/`](docs/adr/README.md) | architecture decision records |
| [`CHANGELOG.md`](CHANGELOG.md) | every landed op, backend and fusion, per release |

## Contributing

PRs are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/development.md`](docs/development.md).

```sh
git clone --recurse-submodules https://github.com/MIT-RLX/rlx
just install-git-hooks     # pre-commit: rustfmt + clippy
just ci                    # build · test · fmt-check · lint · wasm · pyrlx — the gate every PR must pass
```

A PR is ready when `just ci` is green, new behavior has a test — kernels get a
**CPU-parity test**, since the CPU path is the reference every backend is
checked against — and [`CHANGELOG.md`](CHANGELOG.md)'s `[Unreleased]` section
has an entry. A new `Op` lands on *every* backend, not just one; custom ops,
blocks and models usually need no core change at all
([`rlx-extend`](crates/core/rlx-extend)). Performance changes record their
before/after (benchmarks: [`rlx-bench`](crates/tooling/rlx-bench); run
`just throttle` first).

Security issues: follow [`SECURITY.md`](SECURITY.md) rather than opening a
public issue.

## Citation

If you use RLX in academic work, please cite the
[IEEE HPEC 2026 paper](https://ieeexplore.ieee.org/document/11802156):

```bibtex
@inproceedings{rlx2026,
  title     = {RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in Rust},
  author    = {Hauptmann, Eugene and Kosmyna, Nataliya},
  booktitle = {2026 IEEE High Performance Extreme Computing Conference (HPEC)},
  year      = {2026},
  pages     = {1--6},
  doi       = {10.1109/HPEC72120.2026.11802156},
  url       = {https://ieeexplore.ieee.org/document/11802156}
}
```

The preprint is on arXiv
([arXiv:2609.37916](https://arxiv.org/abs/2609.37916)):

```bibtex
@misc{rlx2026arxiv,
  title         = {RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in Rust},
  author        = {Hauptmann, Eugene and Kosmyna, Nataliya},
  year          = {2026},
  eprint        = {2609.37916},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2609.37916}
}
```

To cite a specific version of the implementation, use
[`CITATION.cff`](CITATION.cff). RLX is developed by Eugene Hauptmann and
Nataliya Kosmyna ([MIT-RLX](https://github.com/MIT-RLX)) and
[the RLX contributors](https://github.com/MIT-RLX/rlx/graphs/contributors).

## License

Licensed under either of [Apache License, Version 2.0](./LICENSE-APACHE) or
[MIT license](./LICENSE-MIT) at your option. Unless you explicitly state
otherwise, any contribution intentionally submitted for inclusion in the work
by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.
