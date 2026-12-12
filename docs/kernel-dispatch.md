# Kernel dispatch and transparency

RLX keeps **native fast paths** as the default while still allowing
**transparent fallback** when a backend has not wired an op yet.

| Path | When | Effect |
|------|------|--------|
| **Native** | `OpKind` is in the backend's `supported_ops` claim | Backend thunk (MSL, CUDA, CPU ref, …) |
| **Common IR** | Registered logical kernel, not in `supported_ops` | Lowered to primitive MIR (`MatMul`, `Reduce`, …) — portable, often slower |
| **Rewritten** | Structural unfuse / lower (e.g. fused matmul → primitives) | Same semantics, different graph shape |
| **Unsupported** | Still illegal after rewrite | Compile fails with a diagnostic report |

Policy (default `PreferNative`): native if claimed, else common IR.
Override globally with `RLX_KERNEL_DISPATCH=common|native`, or per compile
via [`CompileOptions::kernel_dispatch`](../crates/core/rlx-runtime/src/options.rs) and
`force_common_kinds` / `force_native_kinds`.

**See what a compile will do** — set `RLX_DISPATCH_REPORT=1` or
`RLX_VERBOSE=1` before `Session::compile`; the runtime prints a per-kind
summary (native / common-ir / rewritten / missing). On failure, the error
includes both legalization details and the dispatch report.

```rust
use rlx::prelude::*;
use rlx::opt::format_dispatch_report;
use rlx::runtime::{dispatch_report_for_device, legalize_graph_for_device_with_report};

let mut g = Graph::new("probe");
let x = g.input("x", Shape::new(&[2, 8], DType::F32));
let w = g.param("w", Shape::new(&[8, 8], DType::F32));
let h = g.mm(x, w);
let y = g.gelu(h);
g.set_outputs(vec![y]);

// Static probe: which op kinds run natively, lower to common IR, or are missing.
let report = dispatch_report_for_device(&g, Device::Cpu).expect("cpu is built in");
eprintln!("{}", format_dispatch_report(&report));

// The full rewrite + legalize path `compile` takes, without compiling.
let (_legal, report) =
    legalize_graph_for_device_with_report(g, Device::Cpu).expect("legal on cpu");
assert!(report.compile_ready);
```

[`supports_graph`](../crates/core/rlx-runtime/src/device_ext.rs) uses the backend
`supported_ops` claim set when a backend is registered, so device
picking stays aligned with compile rather than hand-maintained op tables.

More detail: [`rlx-ir/README-logical-kernels.md`](../crates/core/rlx-ir/README-logical-kernels.md)
(registered logical kernels, splat example, API table).

To speed up a workload: implement the native thunk, add the `OpKind` to
that backend's `supported_ops`, and re-run with `RLX_DISPATCH_REPORT=1`
until the kind moves from **common-ir** to **native**.

## License

MIT OR Apache-2.0.
