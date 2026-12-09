# rlx-circuit

Exact `+`, `-`, `*` on signed integers of up to 6 digits, as graph nodes beside
a language model. When the token window ends in `A op B =` (plus any part of the
answer already written), the circuit forces the next answer token. Otherwise
the logits pass through unchanged. Model weights are not touched.

```rust,ignore
let spec = Spec::new(6, Grouping::Right)?;
let table = TokenTable::from_strings(&decoded_vocab)?;
let ids = g.input("window", Shape::new(&[batch, spec.window()], DType::F32));
let out = rlx_circuit::insert(&mut g, ids, logits, &spec, &table, "alu")?;
g.set_outputs(vec![out.logits]);      // opt in; existing outputs stay put
// compiled.set_param(name, data) for each of out.params
```

`next_token` makes the same decision on the host and is the reference for the
parity tests (`cargo test -p rlx-circuit --features metal,mlx,gpu`).

It abstains on chains (`1+2+3=`), decimals, thousands separators, `$`, `(`, `/`,
leading zeros, double spaces, oversized operands, and any partial answer that
disagrees with the exact one.

## In an `.rlxp` language model (feature `package`)

```rust,ignore
let strings = package::byte_level_strings(&std::fs::read("tokenizer.json")?, vocab)?;
let table = TokenTable::from_strings(&strings)?;
package::add_circuit(input, output, &spec, &table, "alu")?;   // input is not changed
```

The token history becomes one more `rows` cache with the K/V caches' shape and
dtype, so prompt functions, growth, rewinds, batches, continuous batching,
speculative checks and snapshots carry it (beams should too; untested). It uses no new package feature, and
costs one cache's memory and an in-place write a step.

Refused: steps that do not write their caches in place (bucketed `append` steps,
recurrent state as the first state, such as Qwen3.5's hybrid), media prompts,
draft heads / `verify`, prompt functions without `last`, adapters, and packages
with several entries.

Numbers must be tokens of their own (Qwen, Llama 3, Granite; not `" 12"`).

## What may precede an expression

Only the start of the text, a blank line, `=`, `.`, `:`, `?`, a special token, a
few words (` is`, ` equals`, …), or a line break after one of those or a number.
Other words may be part of the expression: in `4 \times 125 - 2 =`,
`half of 10 + 4 =` and `4 *` / `125 - 2 =` over two lines, the last two numbers
alone give a wrong answer. `+-`, `--` and `*-` in one token are an operator and
a sign, touching its number.

`Spec::closing(true)` (off by default) suppresses digit tokens right after a
complete answer; without it a model may append digits (`31181` → `311811`).
`Spec::whole(true)` (off by default) also keeps digits off a `,` or `.` after one
(`-100,000`, `8.0`); it refuses `1+1=2,3+3=6` too.

## Qwen3-0.6B (f16 weights, Metal)

`examples/lm_eval.rs`; operands of 1 to 6 digits, 100 problems a format, first
integer of the greedy completion:

| format | base | circuit | circuit, closing |
|---|---:|---:|---:|
| `a + b =` | 12 | 72 | 100 |
| `a+b=` | 2 | 61 | 100 |
| after a sentence | 42 | 88 | 100 |
| question, then `a + b =` | 67 | 90 | 100 |

The column "circuit" was measured before line breaks and joint operators.
GSM8K (first 100, chat, 320 tokens): 61 base, 61 closing, the same items; the
circuit does not help there: in 60 of the base model's solutions it would
answer at 19 of 325 `=`, each as the model did, and of 114 equations a script
could check the model had 2 wrong (decimals). It is for prompts that state
equations. The GSM8K run predates line breaks and joint operators. Where it abstains, 156 of 156 positions had
bit-identical logits. A step cost 5% more when the machine was mostly idle (16.4 →
17.2 ms) and 10-13% under heavy load.

On other devices (same 400 problems; "strict" also wants no decimals after the
integer):

| device | weights | base | circuit, closing | strict |
|---|---|---:|---:|---:|
| Metal (M-series) | f16 | 123 | 400 | 394 |
| CUDA (RTX 3080 Ti Laptop) | f16, `RLX_STATIC_WEIGHT_PACK=0` to fit 16 GiB | 124 | 400 | 394 |
| CUDA (RTX 3080 Ti Laptop) | f32 | 123 | 400 | 394 |

A step on CUDA f16 cost 9.5% more on an idle machine (12.08 → 13.23 ms). On 100
other problems CUDA f32 scored 28 base and 99 closing. The miss is `517-617=`:
the model wrote the right `-100`, then `,000…`; with `whole` it is 100 of 100, all
strict. On the 400 problems `whole` takes strict from 394 to 400 (CUDA f32). The parity and package tests pass on CPU and CUDA, and on
ROCm (Radeon 780M, gfx1103); the model has not been run on ROCm.

## Memory

Qwen3-0.6B (151,936 tokens), 6 digits, `closing`, batch 1. No trained weight is
added: the parameters are lookup tables.

| what | bytes |
|---|---:|
| token table, `(vocab + 1) × 16` f32 | 9,723,968 |
| all token ids, `vocab` f32 | 607,744 |
| digit mask, `vocab` f32 (`closing` only) | 607,744 |
| digit chunk ids, 3,000 f32 | 12,000 |
| **parameters** | **10,951,456** |
| constants | 72,636 |
| scratch (ROCm planner, peak) | 3,053,796 |
| **each compiled function** | **14,077,888** |

Plus the token history, one K/V cache among 56: 1.8% more cache, 4 KiB a token
in f32 (2 KiB in f16). Each compiled function (step, prompt, check) holds its own
tables unless the backend shares parameters. The package grows 11.9 MB on disk.

Against 1.5 GB of f16 weights that is under 1% for one function. Planned sizes,
not a reading of a running process. The tables are f32 although most entries are
0 or 1; packing them would shrink them about fourfold and has not been done.

## How it is built

`insert` adds 954 nodes (276 of them constants) after the logits, for 6 digits
and one digit a token:

| stage | what it holds |
|---|---|
| lex | per token of a 50-token window: space, operator, `=`, digits, start |
| pack | the 17 tokens nearest the last `=`, spaces dropped |
| parse | operands, signs, operator; `valid`, 1 where all of it holds |
| columns | signed digit columns: `±a ± b`, or the sums of `aᵢ·bⱼ` |
| carries | 15 rounds of `floor((x + 1/2) / 10)`, moved one column up |
| answer | the answer's token ids, in order |
| choose | `Where(fire, forced, logits)` |

Choices, and why:

- **After the logits, not in the weights.** The model's weights and activations
  are the same with and without it, and an abstaining position passes its logits
  through bit for bit. The paper hides its circuit in pretrained weights because
  it cannot edit the graph; here the graph is ours.
- **Exact in f32.** Values are integers, thresholds at halves, and a carry's 0.1
  kept 1/20 away from a step. In the traced examples below no value outside the
  vocabulary-wide nodes passed 2,048 (f32 is exact to 2²⁴).
- **A fixed number of rounds.** No loop and no data-dependent control flow, so
  every backend runs it. The examples below settle in 6 of 15 rounds at most;
  fewer rounds need a worst-case argument first.
- **An allow-list before the expression.** A wrong answer costs more than an
  abstention.
- **History as one more cache**, so nothing in the runtime changes.

Columns, least significant first:

| expression | columns | after carries | rounds that change them |
|---|---|---|---:|
| `123*456=` | 18 27 28 13 4 | 8 8 0 6 5 | 2 |
| `999999+1=` | 10 9 9 9 9 9 | 0 0 0 0 0 0 1 | 6 |
| `100000-1=` | -1 0 0 0 0 1 | 9 9 9 9 9 0 | 5 |
| `999999*999999=` | 81 162 … 486 … 162 81 | 1 0 0 0 0 0 8 9 9 9 9 9 | 6 |

## Where Qwen3-0.6B computes a sum itself

The base model, without the circuit: 45 problems (`a + b = `, non-negative
answers), 223 answer digits with the earlier ones given. Each layer's residual
through the final norm and the output head; the share of digits ranked first.
From a separate numpy forward of the safetensors, not from RLX, and not kept in
the repository. A small sample: read the shape, not the points.

| layer | residual RMS | attention RMS | MLP RMS | `+` | `-` | `*` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.22 | 0.18 | 0.11 | 0% | 0% | 0% |
| 10 | 0.86 | 0.22 | 0.30 | 1% | 3% | 1% |
| 20 | 4.04 | 1.18 | 1.49 | 6% | 0% | 5% |
| 21 | 5.44 | 1.90 | 2.30 | 11% | 3% | 7% |
| 22 | 6.64 | 1.13 | 2.73 | 49% | 32% | 19% |
| 24 | 8.76 | 1.76 | 2.52 | 54% | 50% | 27% |
| 26 | 16.20 | 2.77 | 5.01 | 51% | 59% | 44% |
| 28 | 27.94 | 3.46 | 12.00 | 56% | 65% | 49% |

The digit first shows at layer 22 and levels off; 11 of 45 answers have every
digit right.
## License

MIT OR Apache-2.0.
