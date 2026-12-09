# rlx-quantc

A quantization compiler for RLX graphs, ported from
[LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant) (MIT).

A uniform format gives every tensor the same code. This crate measures how much
each weight costs the model's output when it alone is compressed, then picks a
code per weight so the whole model fits a budget with the least summed damage.

1. **Items:** `item::discover(&graph, min_weights)` finds every 2-D param read
   through `MatMul` or `Gather`. `Item::buckets` splits one into row buckets
   (an embedding table ranked by token frequency, for example).
   `item::tie_identical` merges params holding the same matrix (a tied output
   head stored as its own transposed param), so they are coded and counted
   once.
2. **Measure:** `Measurer::measure` quantizes one item at one code and leaves
   the rest exact. It records the mean per-position KL of the output logits
   from the original's on calibration batches. The graph is compiled once;
   each measurement re-uploads one param.
   Any network works through the `Model` trait (logits per batch, put one
   item's values in place): `Scorer` turns it into KL, `GraphModel` is an RLX
   graph with f32 params. `Measurements::predict` fills unmeasured options
   (KL at an anchor code × the median ratio of the item's group), and
   `Measurements::keep` makes a tensor's stored code free.
3. **Price:** a `Target` turns stored bits and decode operations into a cost:
   `disk` (file size) or `npu` (decode ops charged).
4. **Allocate:** `Plan::allocate` solves the multiple-choice knapsack exactly
   by dynamic programming over the cost. Costs round up, so the plan never
   exceeds the budget.
5. **Apply:** `Plan::apply` gives fake-quantized f32 params. Score them with
   `Measurer::kl_with` to check that damage adds up. `Plan::pack` and
   `Plan::write_gguf` give the packed GGUF bytes.

The menu is the GGUF tensor types `rlx-gguf` encodes (`Code::DEFAULT_MENU`:
Q2_K … Q8_0, F16), so a plan runs through `Op::DequantMatMul` on every backend.

```rust
let items = rlx_quantc::item::tie_identical(rlx_quantc::item::discover(&graph, 0), &params)?;
let mut m = Measurer::new(&Session::new(Device::Cpu), graph, params.clone(), batches, 0)?;
let sens = m.measure(&items, &Code::default_menu(), |r| eprintln!("{} {} {:.5}", r.item, r.code, r.kl))?;
let plan = Plan::allocate(&items, &sens, &Target::disk(), Budget::Match("Q4_K".parse()?))?;
let kl = m.kl_with(&plan.apply(&params)?)?;
```

Around that core:

- `imatrix`: an importance matrix from a graph tap (as `llama-imatrix`)
  weights the encoders, as `llama-quantize --imatrix`.
- `cache`: the KV cache's widths as items (a graph rewrite simulates the cache
  on every attention; `Target::laptop` / `server` price it).
- `ldlq` (feature `ldlq`): GPTQ / LDLQ error feedback through the input
  Hessian for any GGUF code; the bytes stay a plain GGUF tensor.
- `distill` (feature `distill`): fine-tune a plan's quantized weights toward
  the original's outputs, codes unchanged.
- `moe`: a code per group of experts in one bank, as a graph rewrite every
  backend runs (one grouped matmul per group).
- `trellis`: bitshift trellis codes (QTIP) for measurement; RLX has no
  trellis decode kernel yet, so they are not written to files.

`rlx-models` has the LM drivers (`rlx-quantc-lm`: bins `quantc-qwen3` and
`quantc-inkling2`): text calibration windows, stock mixes as equal-size
references, and held-out scoring.
## License

MIT OR Apache-2.0.
