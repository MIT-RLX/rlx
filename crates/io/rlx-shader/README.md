# rlx-shader

Export an RLX forward graph and its weights as a standalone WGSL compute
shader: train in RLX, then run the network in a renderer, a browser or
anything else with WebGPU, with no RLX at run time.

```rust
use rlx_shader::{ExportOptions, WeightStorage, export_wgsl};

let m = export_wgsl(&graph, &[("enc0", &w0), ("enc1", &w1)], &ExportOptions::default())?;
std::fs::write("net.wgsl", &m.wgsl)?;
std::fs::write("net.json", m.manifest_json())?;   // passes, workgroups, offsets
std::fs::write("net.weights", m.weights_le_bytes())?;
```

One compute entry point per op, dispatched in the manifest's order, over two
storage buffers: the weights (binding 0) and an arena for inputs,
intermediates and outputs (binding 1), shared by lifetime.
`WeightStorage::Inline` puts the weights in the source instead, for one
self-contained file. `dynamic_size` reads the image height and width from a
uniform (binding 2), so one export runs at every size up to the one it was
exported at.

Same-size convolutions are tiled (`tiled_conv`, on by default): a
workgroup stages an 8-channel slab of its input tile in workgroup memory,
and each invocation computes two neighbouring pixels for every output
channel, held in unrolled scalars — on Apple GPUs an array indexed by a
loop variable lives in stack memory and runs ten times slower. A bias and
an activation after a convolution are fused into it; `Concat` and
`ResizeNearest2x` are read in place by their consumers; arena space is
freed after each tensor's last read. `f16` runs the tiled convolutions in
16-bit floats where the device has `shader-f16` (measured slower on an M4
Pro). Time an export pass by pass:

```sh
cargo run --release -p rlx-shader --example bench_module -- net 960 540
```

Activations and binary ops come from `rlxsl`, the source of every GPU
backend's kernels; `tests/parity.rs` runs each exported op on the GPU against
the CPU backend.

Covered: `Conv` (2-D, stride, padding, dilation, groups, bias),
`ConvTranspose2d`, 2-D `Pool` (max, mean, sum), `ResizeNearest2x`,
`Activation`, broadcasting `Binary`, `Clamp`, `Concat`, `Transpose`,
`Reshape`, `StopGradient`, inputs, parameters and constants, with static
`f32` shapes. Anything else is an `ExportError::Unsupported` naming the node.
## License

MIT OR Apache-2.0.
