// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The circuit inside an `.rlxp` language model.
//!
//! A decode step sees one token, so the token history has to be decode state.
//! It becomes one more cache of kind `rows`, shaped like the model's K/V
//! caches and written by the same op: whatever the runtime does to those (keep
//! them on the device, rewind, reorder beams, batch, move to a longer step) it
//! does to the history. A row holds its token's id in three base-256 digits,
//! which bf16 holds exactly; the rest of the row is zero.
//!
//! The result uses only package features that already exist.

use crate::{Inserted, Spec, TokenTable, insert};
use rlx_ir::infer::GraphExt;
use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::{DType, Dim, Graph, NodeId, Op, Shape};
use rlx_runtime::model::Tensor;
use rlx_runtime::model::rlxp;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// Id digits per row: 256^3 = 2^24 ids.
const PLACES: usize = 3;

/// Write `input`'s language model to `output` with the circuit in its step,
/// prompt and check functions. `input` is not changed. Weights `input` refers
/// to stay referenced, their paths rebased.
///
/// The step must keep its state itself (`rlx_ir::stateful`). Entries this
/// cannot cover entirely (media prompts, draft heads, several entries,
/// adapters) are refused rather than covered in part.
pub fn add_circuit(
    input: &Path,
    output: &Path,
    spec: &Spec,
    table: &TokenTable,
    prefix: &str,
) -> Result<(), String> {
    if same_file(input, output) {
        return Err("the output package must be another file than the input".into());
    }
    let pack = rlx_runtime::pkg::open_rlxp(input).map_err(|e| e.to_string())?;
    let mut module = pack
        .module_with(rlx_pkg::MaterializeMode::HotOnly)
        .map_err(|e| e.to_string())?;
    let mut model = module
        .model
        .clone()
        .ok_or("the package has no model block")?;
    let history = format!("{prefix}.history");
    let mut params = Vec::new();
    rewrite(&mut module.graphs, &mut model, |graph, part| {
        let added = part.apply(graph, spec, table, prefix, &history)?;
        params = added.params;
        Ok(())
    })?;

    let mut held: Vec<Tensor> = Vec::new();
    for (name, bytes, dtype) in pack.typed_weight_bindings().map_err(|e| e.to_string())? {
        if name.starts_with(&format!("{prefix}.")) {
            return Err(format!("the package already holds '{name}'"));
        }
        let shape = vec![bytes.len() / dtype.size_bytes().max(1)];
        held.push(Tensor::new(name, dtype, shape, bytes));
    }
    for (name, data) in &params {
        held.push(Tensor::f32(name, vec![data.len()], data));
    }
    rlx_pkg::build::rebase_weight_uris(&mut model, input, output);
    if let Some(m) = model.as_object_mut() {
        // Written again from the entries.
        m.remove("features");
    }
    module.model = Some(model);
    let sidecars = pack
        .sidecar_ids()
        .into_iter()
        .filter(|(id, _)| id != "model.json")
        .map(|(id, media)| {
            let bytes = pack.sidecar(&id).map_err(|e| e.to_string())?;
            let media = media.unwrap_or_else(|| "application/octet-stream".into());
            Ok((id, media, bytes))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let sidecars: Vec<(&str, &str, Vec<u8>)> = sidecars
        .iter()
        .map(|(i, m, b)| (i.as_str(), m.as_str(), b.clone()))
        .collect();
    rlxp::save_package_module(output, &module, &held, &sidecars).map_err(|e| format!("{e:#}"))
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// What a function of the entry is, and where its parts are.
enum Part {
    Step {
        token: String,
        position: String,
        starts: Option<String>,
        logits: usize,
        /// A state output, whose update op the history copies.
        like: usize,
        vars: bool,
    },
    Prompt {
        tokens: String,
        last: String,
        logits: usize,
        width: usize,
    },
}

/// Apply `f` to every function of the `generate` entry, and declare the
/// history in `model`.
fn rewrite(
    graphs: &mut [Graph],
    model: &mut Value,
    mut f: impl FnMut(&mut Graph, &Part) -> Result<(), String>,
) -> Result<(), String> {
    if model.get("adapter").is_some() {
        return Err("add the circuit to the adapter's base package".into());
    }
    let entries = rlxp::entries_of(model);
    let [(name, kind, entry)] = entries.as_slice() else {
        return Err(format!("{} entries; expected one", entries.len()));
    };
    if kind != "generate" {
        return Err(format!("entry '{name}' is '{kind}', not generate"));
    }
    for key in ["media", "draft_logits", "verify"] {
        if entry.get(key).is_some_and(|v| !v.is_null()) {
            return Err(format!(
                "entries.{name}.{key}: the circuit does not cover it"
            ));
        }
    }
    let mut entry = entry.clone();
    let named = |graphs: &[Graph], f: &str| {
        graphs
            .iter()
            .position(|g| g.name == f)
            .ok_or_else(|| format!("no function '{f}'"))
    };
    let strings = |v: Option<&Value>| -> Vec<String> {
        v.and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(String::from))
            .collect()
    };
    let feed = |inputs: Option<&Value>, what: &[&str]| -> Option<String> {
        inputs?
            .as_object()?
            .iter()
            .find(|(_, v)| v.as_str().is_some_and(|v| what.contains(&v)))
            .map(|(k, _)| k.clone())
    };
    let index = |v: Option<&Value>| v.and_then(Value::as_u64).unwrap_or(0) as usize;

    // The step.
    let functions = strings(entry.get("functions"));
    if functions.is_empty() {
        return Err("the entry has no decode step".into());
    }
    let step = |graph: &Graph, at: &Value, like: Option<usize>, vars| -> Result<Part, String> {
        let inputs = at.get("inputs");
        let first = graph.vars().first().map(|(_, out)| *out);
        Ok(Part::Step {
            token: feed(inputs, &["token", "tokens"]).ok_or("no input is fed the token")?,
            position: feed(inputs, &["position"]).ok_or(
                "the step takes no position: make it keep its own state (rlx_ir::stateful)",
            )?,
            starts: feed(inputs, &["starts"]),
            logits: index(at.get("logits")),
            like: like.or(first).ok_or("the step has no state")?,
            vars,
        })
    };
    let pairs = entry.get("state").and_then(Value::as_array).cloned();
    let like = match &pairs {
        None => None,
        Some(p) => Some(
            p.first()
                .and_then(|p| p.get(1))
                .and_then(Value::as_u64)
                .ok_or("the entry's `state` lists no cache")? as usize,
        ),
    };
    let mut history_out = None;
    let mut width = 0;
    let mut cache_name = String::new();
    for name in &functions {
        let i = named(graphs, name)?;
        let vars = !graphs[i].vars().is_empty() || pairs.is_none();
        let part = step(&graphs[i], &entry, like, vars)?;
        let out = graphs[i].outputs.len();
        if *history_out.get_or_insert(out) != out {
            return Err("the decode functions differ in their outputs".into());
        }
        let Part::Step { like, .. } = &part else {
            unreachable!()
        };
        let (_, _, w) = cache_of(&graphs[i], *like)?;
        width = w;
        f(&mut graphs[i], &part)?;
        cache_name = input_name(&graphs[i], graphs[i].outputs[out])?;
    }
    if let (Some(mut p), Some(out)) = (pairs, history_out) {
        p.push(json!([cache_name, out, "rows"]));
        entry["state"] = Value::Array(p);
    } else if let Some(k) = entry.get_mut("state_kinds").and_then(Value::as_object_mut) {
        k.insert(cache_name.clone(), json!("rows"));
    }

    // The prompt functions: each state output seeds a cache, in state order.
    if let Some(p) = entry.get("prefill").filter(|p| !p.is_null()).cloned() {
        let mut names = strings(p.get("functions"));
        names.extend(p.get("function").and_then(Value::as_str).map(String::from));
        for b in p
            .get("batches")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            names.extend(b.get("function").and_then(Value::as_str).map(String::from));
        }
        let mut seed = None;
        for name in &names {
            let i = named(graphs, name)?;
            let part = Part::Prompt {
                tokens: feed(p.get("inputs"), &["tokens"])
                    .ok_or("no prefill input is the tokens")?,
                last: feed(p.get("inputs"), &["last"]).ok_or("the prefill takes no `last`")?,
                logits: index(p.get("logits")),
                width,
            };
            let out = graphs[i].outputs.len();
            if *seed.get_or_insert(out) != out {
                return Err("the prompt functions differ in their outputs".into());
            }
            f(&mut graphs[i], &part)?;
        }
        let mut states = p
            .get("state")
            .and_then(Value::as_array)
            .cloned()
            .ok_or("entries.generate.prefill.state")?;
        states.push(json!(seed.ok_or("the prefill names no function")?));
        entry["prefill"]["state"] = Value::Array(states);
    }

    // The check: its caches are its variables.
    if let Some(c) = entry.get("check").filter(|c| !c.is_null()).cloned() {
        let name = c
            .get("function")
            .and_then(Value::as_str)
            .ok_or("entries.generate.check.function")?;
        let i = named(graphs, name)?;
        let part = step(&graphs[i], &c, None, true)?;
        f(&mut graphs[i], &part)?;
    }
    model["entries"][name.as_str()] = entry;
    Ok(())
}

/// The cache behind state output `out`: its update node, the cache input, and
/// its row width.
fn cache_of(g: &Graph, out: usize) -> Result<(NodeId, NodeId, usize), String> {
    let id = *g.outputs.get(out).ok_or("a state names no output")?;
    let node = g.node(id);
    if !matches!(node.op, Op::DynamicUpdateSlice { axis: 1 }) {
        return Err(format!(
            "'{}' does not write its cache in place (output {out}): make it keep its own state \
             (rlx_ir::stateful)",
            g.name
        ));
    }
    let cache = node.inputs[0];
    match g.shape(cache).dims() {
        [_, _, Dim::Static(w)] if *w >= PLACES => Ok((id, cache, *w)),
        _ => Err(format!(
            "a cache of '{}' is {}, not [batch, rows, width]",
            g.name,
            g.shape(cache)
        )),
    }
}

/// The name of the cache input an update node writes.
fn input_name(g: &Graph, update: NodeId) -> Result<String, String> {
    match &g.node(g.node(update).inputs[0]).op {
        Op::Input { name } => Ok(name.clone()),
        _ => Err("a cache is not a graph input".into()),
    }
}

fn find_input(g: &Graph, want: &str) -> Result<NodeId, String> {
    g.nodes()
        .iter()
        .find(|n| matches!(&n.op, Op::Input { name } if name == want))
        .map(|n| n.id)
        .ok_or_else(|| format!("'{}' has no input '{want}'", g.name))
}

fn konst(g: &mut Graph, dims: &[usize], data: &[f32]) -> NodeId {
    let data = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    g.add_node(Op::Constant { data }, vec![], Shape::new(dims, DType::F32))
}

fn cast_to(g: &mut Graph, x: NodeId, dtype: DType) -> NodeId {
    if g.shape(x).dtype() == dtype {
        return x;
    }
    g.cast(x, dtype)
}

fn reshape(g: &mut Graph, x: NodeId, dims: &[Dim]) -> NodeId {
    let target = dims
        .iter()
        .map(|d| match d {
            Dim::Static(n) => *n as i64,
            Dim::Dynamic(_) => -1,
        })
        .collect();
    let dtype = g.shape(x).dtype();
    g.reshape(x, target, Shape::from_dims(dims, dtype))
}

/// Ids (any float or integer dtype) as `[batch, n, width]` history rows.
fn rows_of_ids(g: &mut Graph, ids: NodeId, batch: Dim, n: Dim, width: usize) -> NodeId {
    let ids = cast_to(g, ids, DType::F32);
    let mut rest = reshape(g, ids, &[batch, n, Dim::Static(1)]);
    let mut places = Vec::new();
    for _ in 0..PLACES {
        let k = konst(g, &[1, 1, 1], &[1.0 / 256.0]);
        let up = g.mul(rest, k);
        let s = g.shape(up).clone();
        let up = g.activation(Activation::Floor, up, s);
        let k = konst(g, &[1, 1, 1], &[256.0]);
        let low = g.mul(up, k);
        places.push(g.sub(rest, low));
        rest = up;
    }
    let digits = g.concat_(places, 2);
    let mut spread = vec![0f32; PLACES * width];
    for p in 0..PLACES {
        spread[p * width + p] = 1.0;
    }
    let spread = konst(g, &[PLACES, width], &spread);
    g.mm(digits, spread)
}

impl Part {
    fn apply(
        &self,
        g: &mut Graph,
        spec: &Spec,
        table: &TokenTable,
        prefix: &str,
        history: &str,
    ) -> Result<Inserted, String> {
        match self {
            Part::Step {
                token,
                position,
                starts,
                logits,
                like,
                vars,
            } => {
                let (update, cache, width) = cache_of(g, *like)?;
                let shape = g.shape(cache).clone();
                let batch = shape.dim(0);
                let write_at = g.node(update).inputs[2];
                let token = find_input(g, token)?;
                let tokens = count_per_batch(g, token, batch)?;
                let rows = rows_of_ids(g, token, batch, Dim::Static(tokens), width);
                let rows = cast_to(g, rows, shape.dtype());
                let before = g.input(history, shape.clone());
                // Read the history after the write: nothing may read the
                // cache input once it is written.
                let after = g.add_node(
                    Op::DynamicUpdateSlice { axis: 1 },
                    vec![before, rows, write_at],
                    shape,
                );
                g.node_mut(after).name = Some(format!("{history}.next"));

                let w = spec.window();
                let position = find_input(g, position)?;
                let position = cast_to(g, position, DType::F32);
                let position = reshape(g, position, &[Dim::Static(1)]);
                // Window of token `j`: rows `position + j - w + 1 ..= position + j`.
                let offsets: Vec<f32> = (0..tokens)
                    .flat_map(|j| (0..w).map(move |i| (j + i) as f32 - (w - 1) as f32))
                    .collect();
                let offsets = konst(g, &[tokens * w], &offsets);
                let at = g.add(offsets, position);
                let starts = match starts {
                    None => None,
                    Some(s) => {
                        let s = find_input(g, s)?;
                        let s = cast_to(g, s, DType::F32);
                        Some(reshape(g, s, &[batch, Dim::Static(1)]))
                    }
                };
                let ids = read_ids(g, after, at, tokens * w, batch, starts, table, true)?;
                // Several tokens: one circuit row each.
                let (circuits, ids) = match (tokens, batch) {
                    (1, b) => (b, ids),
                    (n, Dim::Static(1)) => {
                        let d = [Dim::Static(n), Dim::Static(w)];
                        (Dim::Static(n), reshape(g, ids, &d))
                    }
                    _ => return Err("a batched step of several tokens".into()),
                };
                let added = choose(g, *logits, ids, circuits, spec, table, prefix)?;
                let out = g.outputs.len();
                let mut outputs = g.outputs.clone();
                outputs.push(after);
                g.set_outputs(outputs);
                if *vars {
                    let mut v = g.vars().to_vec();
                    v.push((before, out));
                    g.set_vars(v);
                }
                Ok(added)
            }
            Part::Prompt {
                tokens,
                last,
                logits,
                width,
            } => {
                let tokens = find_input(g, tokens)?;
                let [batch, seq] = *g.shape(tokens).dims() else {
                    return Err(format!(
                        "'{}' takes tokens {}, not [batch, seq]",
                        g.name,
                        g.shape(tokens)
                    ));
                };
                let rows = rows_of_ids(g, tokens, batch, seq, *width);
                let last = find_input(g, last)?;
                let last = cast_to(g, last, DType::F32);
                let last = reshape(g, last, &[Dim::Static(1)]);
                let w = spec.window();
                let offsets: Vec<f32> = (0..w).map(|i| i as f32 - (w - 1) as f32).collect();
                let offsets = konst(g, &[w], &offsets);
                let at = g.add(offsets, last);
                let ids = cast_to(g, tokens, DType::F32);
                let ids = read_ids(g, ids, at, w, batch, None, table, false)?;
                let added = choose(g, *logits, ids, batch, spec, table, prefix)?;
                let mut outputs = g.outputs.clone();
                outputs.push(rows);
                g.set_outputs(outputs);
                Ok(added)
            }
        }
    }
}

/// Tokens each sequence feeds a run.
fn count_per_batch(g: &Graph, token: NodeId, batch: Dim) -> Result<usize, String> {
    let mut n = 1;
    let mut seen = false;
    for d in g.shape(token).dims() {
        match d {
            d if !seen && *d == batch => seen = true,
            Dim::Static(k) => n *= k,
            Dim::Dynamic(_) => return Err("the token input has a symbolic length".into()),
        }
    }
    Ok(n)
}

/// `[batch, n]` ids at the rows `at` (`[n]`), the padding id where a row is
/// before the sequence's start. `digits`: `from` is the history, else ids.
#[allow(clippy::too_many_arguments)]
fn read_ids(
    g: &mut Graph,
    from: NodeId,
    at: NodeId,
    n: usize,
    batch: Dim,
    starts: Option<NodeId>,
    table: &TokenTable,
    digits: bool,
) -> Result<NodeId, String> {
    let zero = konst(g, &[1], &[0.0]);
    let s = g.shape(at).clone();
    let row = g.binary(BinaryOp::Max, at, zero, s);
    let got = g.gather_(from, row, 1);
    let ids = if digits {
        let got = cast_to(g, got, DType::F32);
        let low = g.narrow_(got, 2, 0, PLACES);
        let place: Vec<f32> = (0..PLACES).map(|p| 256f32.powi(p as i32)).collect();
        let place = konst(g, &[PLACES, 1], &place);
        let ids = g.mm(low, place);
        reshape(g, ids, &[batch, Dim::Static(n)])
    } else {
        got
    };
    // Rows before the start (`at - start < 0`) hold another request's tokens,
    // or none.
    let mut at = reshape(g, at, &[Dim::Static(1), Dim::Static(n)]);
    if let Some(starts) = starts {
        at = g.sub(at, starts);
    }
    let edge = konst(g, &[1, 1], &[-0.5]);
    let present = g.sub(at, edge);
    let zero = konst(g, &[1, 1], &[0.0]);
    let absent = g.lt(present, zero);
    let absent = g.cast(absent, DType::F32);
    let pad = konst(g, &[1, 1], &[table.padding_id() as f32]);
    let one = konst(g, &[1, 1], &[1.0]);
    let present = g.sub(one, absent);
    let kept = g.mul(ids, present);
    let pad = g.mul(absent, pad);
    Ok(g.add(kept, pad))
}

/// Put the circuit on output `logits`, which keeps its shape.
fn choose(
    g: &mut Graph,
    logits: usize,
    ids: NodeId,
    batch: Dim,
    spec: &Spec,
    table: &TokenTable,
    prefix: &str,
) -> Result<Inserted, String> {
    let old = *g.outputs.get(logits).ok_or("no logits output")?;
    let shape = g.shape(old).clone();
    let dims = shape.dims();
    let vocab = Dim::Static(table.vocab());
    let mut lead: Vec<Dim> = dims[..dims.len().saturating_sub(1)].to_vec();
    if let Some(i) = lead.iter().position(|d| *d == batch) {
        lead.remove(i);
    } else if batch != Dim::Static(1) {
        return Err(format!("logits {shape} have no {batch} positions"));
    }
    if dims.last() != Some(&vocab) || lead.iter().any(|d| *d != Dim::Static(1)) {
        return Err(format!("logits are {shape}, not [{batch}, {vocab}]"));
    }
    let flat = [batch, vocab];
    let two = dims == flat;
    let x = if two { old } else { reshape(g, old, &flat) };
    let mut added = insert(g, ids, x, spec, table, prefix)?;
    if !two {
        added.logits = reshape(g, added.logits, dims_of(&shape).as_slice());
    }
    let mut outputs = g.outputs.clone();
    outputs[logits] = added.logits;
    g.set_outputs(outputs);
    Ok(added)
}

fn dims_of(s: &Shape) -> Vec<Dim> {
    s.dims().to_vec()
}

/// Decoded vocabulary strings of a Hugging Face `tokenizer.json` whose model
/// is byte-level BPE (GPT-2's byte alphabet): id → text, `None` for special
/// tokens and byte sequences that are not UTF-8. `vocab` is the model's
/// logit count, which may exceed the tokenizer's.
pub fn byte_level_strings(tokenizer: &[u8], vocab: usize) -> Result<Vec<Option<String>>, String> {
    let t: Value = serde_json::from_slice(tokenizer).map_err(|e| e.to_string())?;
    let byte_level = |v: &Value| v.to_string().contains("\"ByteLevel\"");
    if !t.get("decoder").is_some_and(byte_level) {
        return Err("the tokenizer is not byte-level BPE".into());
    }
    // GPT-2's alphabet: printable bytes are themselves, the rest 256, 257, ….
    let mut of_char: BTreeMap<char, u8> = BTreeMap::new();
    let mut extra = 256u32;
    for b in 0..=255u8 {
        let printable = matches!(b, 33..=126 | 161..=172 | 174..=255);
        let c = if printable {
            char::from(b)
        } else {
            extra += 1;
            char::from_u32(extra - 1).expect("below the surrogates")
        };
        of_char.insert(c, b);
    }
    let mut out: Vec<Option<String>> = vec![None; vocab];
    let entries = t
        .pointer("/model/vocab")
        .and_then(Value::as_object)
        .ok_or("no /model/vocab")?;
    for (text, id) in entries {
        let Some(slot) = id.as_u64().and_then(|i| out.get_mut(i as usize)) else {
            continue;
        };
        let bytes: Option<Vec<u8>> = text.chars().map(|c| of_char.get(&c).copied()).collect();
        *slot = bytes.and_then(|b| String::from_utf8(b).ok());
        // Part of a character: no boundary an expression may follow.
        if slot.is_none() {
            *slot = Some("\u{fffd}".into());
        }
    }
    for a in t
        .get("added_tokens")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let id = a.get("id").and_then(Value::as_u64);
        if let Some(slot) = id.and_then(|i| out.get_mut(i as usize)) {
            *slot = None;
        }
    }
    Ok(out)
}
