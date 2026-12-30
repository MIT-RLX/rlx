# rlx-bounded-es

Sampling from a model through its values alone, with no gradient: stochastic
bounded extremum seeking, from A. Scheinker, *Gradient-Free Sampling from
Generative Models via Stochastic Bounded Extremum Seeking*
([arXiv:2610.04568](https://arxiv.org/abs/2610.04568)). A port of the
MIT-licensed [NumPy reference](https://github.com/alexscheinker/gradient-free-sampling).

Each coordinate is dithered at its own fast frequency, and the model's value
shifts the phase of the dither:

```text
dx_i = [ f_i + g √(α ω_i) cos(ω_i t + k J(x, t)) ] dt + g dW_i
   →   dx = [ f − (k α / 2) g² ∇J ] dt + g dW        as ω → ∞
```

One evaluation of `J` per chain and step, whatever the dimension.

## Host: any closure, f64

```rust
use rlx_bounded_es::{BoundedEs, Sde};

// J = ½‖x‖²: Langevin sampling of a standard normal, 500 chains in 2-D.
let x0 = vec![3.0; 1000];
let run = BoundedEs::new(0.0, 5.0, 1000.0).sample(&x0, 2, &Sde::langevin(), |x, _t, j| {
    for (x, j) in x.chunks_exact(2).zip(j) {
        *j = 0.5 * (x[0] * x[0] + x[1] * x[1]);
    }
});
assert_eq!(run.steps, 13927);
```

- `Sde::new(g).with_drift(f)` sets the diffusion `g(t)` and a base drift. For
  the reverse-time SDE of a diffusion model use `J = −log p` at forward time
  `T − τ`, minus the forward drift, and gains `k = 1`, `α = 2`.
- `sample_averaged` integrates the limit equation from a gradient, with the
  same noise for the same seed. Use it to check a choice of `ω`.
- `log_density_from_score` makes a scalar for a model that returns a score.

## Device: the model as an rlx graph (feature `device`)

`DeviceSampler` splices `unroll` steps around a value graph (input `x`
`[n, d]`, optional scalar input `t`, everything else params; output `[n]`) and
an optional drift graph. Chains stay in GPU handles: a step uploads about `2 d`
schedule floats, plus its noise under `Noise::Host`, and reads nothing back.
`Noise::Host` is the host sampler's stream, so a run gives the same chains on
every backend up to f32; `Noise::Device` draws in the graph. By default the
sampler takes whichever was faster on a small model: `Device` on CUDA (3×) and
Vulkan, `Host` elsewhere. A small model costs little but dispatch overhead on a
GPU, so it may run fastest on the CPU; many chains or a costly `J` turn that
around.

```rust,ignore
let mut s = DeviceSampler::new(Device::Metal, &value, None, 1.0, DeviceConfig::default())?;
s.set_param("w", &weights);
let x = s.sample(&BoundedEs::new(0.0, 5.0, 1000.0), &x0, |_| 2f64.sqrt());
```

`value_graph_from_score` turns a score graph into a value graph. Backends are
features: `cpu`, `metal`, `mlx`, `gpu`, `vulkan`, `cuda`, `rocm`.

## Limits

- Where a gradient is available (`rlx-autodiff`), Langevin on it needs far
  fewer steps. This is for models that cannot be differentiated.
- The gap to the limit closes like `ω^{-1/2}`; the step count grows like `ω`,
  and the `ω` needed grows at least in proportion to the dimension.
- One dither swing, about `g √(α/ω)` per coordinate, should change `k J` by
  less than about a radian. The final chains carry that swing as an offset,
  in phase across chains.
- On the device `k J` is f32: a `J` in the tens of thousands leaves the phase
  only a few digits. Subtract a constant; it does not change the samples.

## Checks

`tests/reference.rs` matches the NumPy code step for step (< 1e-11; the
reference's generator is swapped for `RandomState`, whose stream `rlx-rng`
reproduces) and checks the `ω^{-1/2}` law. `tests/device.rs` runs the graph on
every available backend against the host sampler.

```sh
cargo test -p rlx-bounded-es
cargo test -p rlx-bounded-es --release --features cpu,metal,mlx,gpu
cargo run -p rlx-bounded-es --release --example four_modes --features metal,cpu
```
