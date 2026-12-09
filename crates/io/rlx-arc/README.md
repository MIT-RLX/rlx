# rlx-arc

Agentic reasoning caching for RLX ([arXiv:2611.09891](https://arxiv.org/abs/2611.09891)):
a problem a large model reasoned through once is kept as an **entry** — a
template of the problem class, a JSON Schema of its parameters, and the
package program that solves it. A new query of that class is answered
without the large model:

1. a small LM **extracts** the parameters, decoding kept to the entry's schema
   (`response_format: {"type": "json_schema", ...}` in `rlx-runtime`);
2. the value is **checked** against the schema; a value that fails is a miss
   (hand the query to the large model), not a wrong answer;
3. the entry's program runs on the parameters.

```rust
use rlx_arc::{Entry, Extracted, extract};

let entry: Entry = serde_json::from_str(&std::fs::read_to_string("entry.json")?)?;
entry.validate()?;
match extract(model.as_mut(), &entry, "convert 5 km to mi", &serde_json::json!({}))? {
    Extracted::Params(p) => { /* run entry.program with p */ }
    Extracted::Miss { reason, .. } => { /* fall back to the large model */ }
}
```

Routing a query across many entries — embed it, take the nearest entries
over the bar, extract and check each, run the first that checks:

```rust
use rlx_arc::{CacheRouter, Routed, RouterConfig};

let mut router = CacheRouter::new(RouterConfig::default()); // cosine ≥ 0.75, 2 candidates
for entry in entries {
    router.add(entry, embedder.as_mut())?; // template + example queries embedded
}
let mut solver = |entry: &Entry, params: &serde_json::Value| run_program(&entry.program, params);
match router.route(query, embedder.as_mut(), extractor.as_mut(), &mut solver)? {
    Routed::Hit { answer, .. } => answer,
    Routed::Miss { attempts, .. } => large_model(query)?, // `attempts` says why each entry missed
}
// Keep it: entries + index bytes; `CacheRouter::from_parts` loads without re-embedding.
let (entries, index) = router.to_parts();
```

Before an entry is trusted, `verify` runs a suite of cases through it — the
program on known parameters, extraction on reworded and re-parameterized
queries, routing end to end, and queries outside its class that it must not
answer — and reports pass rates per stage and per case kind, plus where a
`min_score` would separate the class's queries from the rest.

Programs run from an `.rlxp` package with `PackageSolver` (feature
`program`): each entry's `program` names a package entry of kind `program`
answering `solve` (`rlx_program`: body `{params, options}` → `{answer}`).

The cache itself is kept in `.rlxp` sections — in a model's own flat package
or a section file beside it:

```rust
router.save_sections("model.rlxp")?;            // only new/changed entries are appended
let router = CacheRouter::load_sections("model.rlxp", RouterConfig::default())?; // no re-embedding
```

`arc/manifest` (entry order, key width, a hash per entry), `arc/entry/<id>`
(JSON) and `arc/keys/<id>` (an `f32` array read in place).

### Extraction options and entry checks

An entry's `checks` are conditions its schema cannot state, in a small
language (`rlx_arc::check`): comparisons (`k <= n`, `op != "arrange" or not
has(k)`), `numbers_used` (every number in the query is a value, or a value
as a percentage) and `numbers_grounded` (every value's number is in the
query — catches a value copied from an example or computed). A parse failing
one is a **miss**, not a confident wrong answer: on the benchmark below,
checks turned 4 of 5 wrong answers into misses.

An entry's `aliases` say how queries write its string choices (`"ft":
["feet", "foot"]`): queries find the entry by those words, and a choice
listed there holds only when the query names it. Decoding keeps to the choices
the query names, so a choice it does not name is not written and then refused.

An entry's `measured` pairs a number with the choice that is its unit
(`{"amount": "from"}`). When the query writes one right after the other ("98
days, in weeks"), decoding keeps to that choice and another unit for the number
is a miss; a query with several such numbers settles nothing.

An entry's `joined` tells two parameters of the same choices apart by what the
query writes between them (`{"first": "numerator", "then": "denominator",
"by": ["/", "over"]}`). Decoding keeps to the order and the other is a miss.
The joining words must stand directly between the two (words in `skip` aside);
pairs that disagree, or a word in `unless` ("inverse"), settle nothing.
`joined` may also name two numbers, the smaller first ("12-16", "from 12 to
16"). An entry's `says` gives names that settle a choice without being needed,
unlike `aliases`: the longest one in the query decides, and any other choice is
a miss.

`RouterConfig::intent` takes an `IntentModel`, fitted on confirmed queries (each
with its entry's id) and on queries that ask no entry (`none`): it decides which
entries are tried, in place of the words and the embedding, while it knows every
entry the router holds. It is off by default and not used with `accept`. An
entry scoring under `intent_min` (0.2) is not tried. From `intent_sure` (0.5) the
extractor is not offered `null`; above 1 it always is. Three things to know:

- It learns wording, not meaning. Queries in new words are where it errs, most
  for entries with few queries, so vary the wording and split a test by
  phrasing: random rows of one author overstate it.
- A `none` query that an entry does answer teaches it to reject that entry's
  queries. Check the list again when entries are added.
- A query near an entry that asks something else of the same parameters ("the
  maximum" for "the mean") can score as high as a real one. Leave `null` offered
  (`intent_sure` above 1) only with a model shown to refuse such queries and
  not valid ones, with `abstain_min` set to keep the valid ones.

`extract` options, besides the model's sampling ones:

- `candidates` (1): when a parse fails a check, decode more (seeded samples)
  and take the first that checks;
- `chat` (false): instructions and examples as chat turns through the
  model's template, `chat_prefix` after it (Qwen3: `"<think>\n\n</think>\n\n"`);
- `abstain` (false; through a router, `RouterConfig::abstain`, on): the model may write `null`, "the query asks something
  else", which is a miss; for a model trained on refusals (below);
- `abstain_min` (0): a `null` less likely than this under the prompt is not
  taken, and the query is decoded again without it (not with `chat`). A
  model trained on refusals can write `null` for many valid queries at low
  probability: choose the value on held-out valid queries;
- `settle_named` (false): when the query's names leave every parameter one
  choice (`Entry::only_value`; numbers never), take it without the model. It
  then neither writes nor refuses it: measured, a refusal-trained model kept
  more off-topic queries out than this let valid ones in;
- `max_examples`: show only the nearest examples (by word overlap; by
  embedding through `RouterConfig::max_examples`);
- an entry's `params` may carry `x-order` to fix the order parameters are
  written in. There is no default: on Qwen3-0.6B, writing the numbers before
  the choice they decide beat deciding first.

`extract_batch` extracts one query for several entries: decoded freely in one
`Model::generate_batch`, text the schema would have written itself settled by
the checks, any other entry extracted on its own. `chat` and sampling options
turn the batch off. It suits a fine-tuned extractor, which mostly writes the
schema unaided and stops after it; a base model writes on to `max_tokens`.

A prompt longer than the model package's largest prefill bucket is stepped a
token at a time past it, and an entry with many choices makes a long prompt
(its schema is in it): export with buckets that cover the longest (`rlx-export
--prefill …,1024,2048`). On one set of 1,065-token prompts that took p95 from
41 s to 5.6 s, with the same answers.

Measured (`examples/extraction_bench.rs`, 55 queries over 10 classes,
Metal): Qwen3-0.6B 90.9% exact with checks (92.7% with `chat` + 3
candidates), Qwen3-1.7B 94.5% (96.4%); free decoding of the same prompts
47%.

### Routing by tiers

`CacheRouter::rank` tries the cheapest signal first, each one able to pass
on a query it is unsure of: the query's **shape** (its words, numbers
masked) answered before; its **words** (BM25 over each entry's template and
examples) when one entry is clearly ahead; its **embedding**, when an
embedder is given and one entry is clearly nearest; then, for a close
call, the candidates **verified**: each extracted, those whose parameters
pass the schema, the entry's checks and its program kept — one is the
answer, several go to the extractor to choose among by letter, none is a
rejection (`verify_pick`; off, the extractor chooses first). A shape is
remembered only when the words or the embedding decided it, and forgotten
when its entry stops answering. A leader by words gets `leader_retries` more
parses when its first fails; a runner-up then answers only if the words also
find it and it takes all the query's numbers; failing that, the embedder is
asked. Parameters that take nothing from the query, or fill two values from
one written number, are never an answer. Set `min_score` for the embedder. `Routed` says which `Tier` decided. `route_with(query, None, …)` and
`add_unembedded` route with no embedder at all; `RouterConfig::tiers =
false` is the embedding alone.

### One accept score

The rules above differ by tier. `RouterConfig::accept` replaces them with one:
every candidate the words or the embedding put forward is extracted and
solved, and the best is the answer only if its `AcceptModel` score reaches the
threshold. The score is a logistic over nine `Signals`: the entry's BM25 score
and cosine, each with its lead over the next entry; the share of the query's
numbers the parameters use, and how many it has; the parameters'
log-probability given the query, and its gain over no query
(`Model::text_logprob`); and the cosine of the query and the template filled
with the parameters (`Entry::fill`). A signal with nothing to read it from is
0. A candidate at `sure` ends the search, and only such an answer's shape is
remembered.

```rust
// Candidates of labelled queries, from `CacheRouter::verified`.
let accept = AcceptModel::fit(&labelled, 0.02)?; // at most 2% of the wrong ones accepted
let router = CacheRouter::new(RouterConfig { accept: Some(accept), ..Default::default() });
```

Fit it with the extractor and embedder it will route with. Measured with
Qwen3-0.6B Q4_K_M extractors and bge-small on 180 queries written apart from
those it was fitted to (120 of the entries' classes, 60 not); exact is the
right entry and parameters, wrong any other answer given:

| extractor | router | exact | wrong answers | off topic rejected | p50 / p95 |
|---|---|---|---|---|---|
| QAT | rules | 112/120 | 25 | 42/60 | 1.0 / 5.2 s |
| QAT | accept score | 109/120 | 4 | 60/60 | 2.6 / 11.5 s |
| QAT, hard negatives, `abstain` | rules | 109/120 | 5 | 58/60 | 0.8 / 2.0 s |
| QAT, hard negatives, `abstain` | accept score | 110/120 | 4 | 59/60 | 1.7 / 3.2 s |

The score or the refusals alone stop most wrong answers; together they add
little, so the third row is the default: the benchmark's model and the router's
`abstain`. Set `RouterConfig::abstain` off for an extractor not trained on
refusals. Both reject a few queries the rules answer. Times are from a loaded
machine. The score is fitted to the right entry, not the right parameters, and
cross-validation on the fitting queries was too hopeful.

### Extracting candidates together

`RouterConfig::batch` (off) gives candidates that are all to be verified to
`extract_batch_with`: a close call's, or with `accept` those after the first
(which may end the search). Shape hits and candidates tried in order are
extracted one by one. Measured on the Q4_K_M extractor with the accept score
(144 queries, two runs each way on a loaded machine), it gave the same entries
and was slower: p95 11-16 s off and 34-41 s on, the median about the same, the
cost in rejected queries. The batch gives up the drafting that constrained
decoding does, and what it does not settle is decoded again. Left off unless
it measures faster for an extractor.

### Growing from verified traffic

- `CacheRouter::learn` keeps a query confirmed to ask an entry (by a person, a
  larger model or a second program, never by the route alone) as a text the
  entry is found by. One whose shape is another entry's is
  `Learned::Conflict`; parameters the entry does not admit are refused.
- `grow::mine_aliases` finds the words confirmed queries write for a choice
  they do not name, as candidates for `Entry::aliases`.

### Queries of several steps

`compose::route_composed` has the extractor write a query as steps ("double 4",
"subtract 3 from {answer}"), each routed on its own with the answer before it
written in. A plan must keep the query's numbers and add none, every step
after the first must take an answer, and a step that misses is the whole
query's miss. At most four steps, and an answer passed on is one number.

`learn`, `mine_aliases` and `route_composed` have unit tests only; none has
been measured with a real model.

### Fine-tuning the extractor (`sft`, feature `training`)

Each verified hit is a training pair (`SftExample::of_hit`; `save_jsonl` /
`load_jsonl` between runs). `sft::fine_tune` trains a LoRA on a package
exported with a training function (`rlx-export --family qwen3 --train`),
the loss on the completion's tokens only, an epoch at a time; it holds out
every 5th pair, saves the adapter whenever the held-out loss is the best
yet, and stops after `patience` (3) epochs with no better. The adapter
opens as the base with the update merged. `SftConfig::device` trains on
the CPU, Metal or another GPU (the trainer's `device` option).

`sft::hard_negatives` pairs each query with the wrong entry its words find
first, the completion `null` (`SftExample::refusal`): what a model needs to
see before `abstain` is of use. `sft::balanced_negatives` spreads them: each
entry refuses at most a share of as many queries as it answers, and only ones
it could be tried on (`Entry::can_take`). Balancing is no cure for a model that
refuses its own entry's queries: on one set it refused more of them after than
before, an entry given no refusals among them. Measure refusals of valid queries
apart from the held-out loss, which is an average over the completion's tokens
and hides the one that refuses.

Refusals learned from one author's near misses do not carry to another's: on
one set, near misses held out from the training author were refused 83% of the
time, another author's 45%. Have several authors write them, and write the
valid queries too, matched in length and form: if near misses are sentences and
valid queries notes, the model learns the form. With near misses of two authors
and valid queries of three, and `abstain_min` chosen to keep 99% of one more
author's valid queries, a fresh set by that author kept 99.4% and refused 56%
of its near misses; routed, it took 3 more valid queries than without refusals
and let 20 near misses through instead of 71.

Domain-agnostic: entries are data, programs are package entries.
## License

MIT OR Apache-2.0.
