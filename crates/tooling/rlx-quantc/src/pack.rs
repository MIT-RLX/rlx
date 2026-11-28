// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Run a plan as it would ship: its weights packed, never widened to f32.
//!
//! [`packed_graph`] rewrites a graph for a plan: every `MatMul(x, W)` over a
//! plan item (and its tied params) becomes an `Op::DequantMatMul` over the
//! item's GGUF bytes, and every `Gather` from an item becomes a graph input
//! fed with rows decoded on the host from those bytes ([`host_rows`]), as a
//! GGUF runtime keeps its embedding packed. [`write_gguf`] stores the packed
//! items and the remaining (small) f32 params in one file; [`load`] binds a
//! file's tensors to a compiled packed graph — the packed bytes as they are.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use serde::{Deserialize, Serialize};

use crate::code::Code;
use crate::item::Layout;
use crate::plan::Plan;

/// One packed tensor of a plan: an item's bytes, bound to every param the
/// item writes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackedItem {
    /// The GGUF tensor name (the item's own param).
    pub name: String,
    pub code: Code,
    /// `[rows, cols]` of the quantization layout.
    pub dims: [usize; 2],
    /// Params of the graph reading these bytes through a `DequantMatMul`.
    pub matmul_params: Vec<String>,
    /// A param read through a `Gather` (the embedding): its graph input.
    pub gather_input: Option<String>,
}

/// What a packed graph needs besides its file.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Manifest {
    pub items: Vec<PackedItem>,
    /// Graph input carrying a gather's index → the gathered item.
    pub gather_index: BTreeMap<String, String>,
}

fn param_node(g: &Graph, name: &str) -> Option<NodeId> {
    g.nodes()
        .iter()
        .find(|n| matches!(&n.op, Op::Param { name: p } if p == name))
        .map(|n| n.id)
}

/// `graph` rewritten for `plan`: weight matmuls over plan items read packed
/// bytes, gathers from items read host-decoded rows. Items whose code has no
/// packed scheme (F16 / F32) stay f32 params.
pub fn packed_graph(graph: &Graph, plan: &Plan) -> Result<(Graph, Manifest)> {
    let mut g = graph.clone();
    let mut man = Manifest::default();
    for c in &plan.choices {
        let item = &c.item;
        ensure!(item.is_whole(), "pack: item {} is a row bucket", item.name);
        let Some(scheme) = rlx_gguf::quant_scheme(c.code.ggml()) else {
            continue;
        };
        let (rows, cols) = item.quant_dims();
        let nbytes = rlx_gguf::bytes_for_public(c.code.ggml(), rows * cols)
            .with_context(|| format!("pack: {} at {}", item.name, c.code))?;
        let mut packed = PackedItem {
            name: item.param.clone(),
            code: c.code,
            dims: [rows, cols],
            matmul_params: Vec::new(),
            gather_input: None,
        };
        // Every param holding this matrix, with its layout.
        let mut params = vec![(item.param.clone(), item.layout)];
        params.extend(item.tied.iter().map(|t| (t.param.clone(), t.layout)));
        for (p, layout) in params {
            let Some(pid) = param_node(&g, &p) else {
                bail!("pack: no param {p}");
            };
            let readers: Vec<NodeId> = g
                .nodes()
                .iter()
                .filter(|n| n.inputs.contains(&pid))
                .map(|n| n.id)
                .collect();
            let mut read_as_matmul = false;
            for r in readers {
                let node = g.node(r).clone();
                match (&node.op, layout) {
                    (Op::MatMul, Layout::Transposed) if node.inputs[1] == pid => {
                        g.node_mut(r).op = Op::DequantMatMul { scheme };
                        g.set_inputs(r, vec![node.inputs[0], pid]);
                        read_as_matmul = true;
                    }
                    (Op::Gather { axis: 0 }, Layout::Rows) if node.inputs[0] == pid => {
                        // The rows come in from the host, decoded from the bytes.
                        let input = format!("{p}.rows");
                        let idx = node.inputs[1];
                        let idx_name = match &g.node(idx).op {
                            Op::Input { name } => name.clone(),
                            _ => bail!("pack: gather from {p} indexed by a computed node"),
                        };
                        g.node_mut(r).op = Op::Input {
                            name: input.clone(),
                        };
                        g.set_inputs(r, vec![]);
                        man.gather_index.insert(idx_name, p.clone());
                        packed.gather_input = Some(input);
                    }
                    _ => bail!(
                        "pack: {p} is read by {:?}, not a weight matmul or gather",
                        node.op
                    ),
                }
            }
            if read_as_matmul {
                g.node_mut(pid).shape = Shape::new(&[nbytes], DType::U8);
                packed.matmul_params.push(p);
            } else {
                // Only gathered: the param is no longer read; keep it tiny.
                g.node_mut(pid).shape = Shape::new(&[1], DType::F32);
            }
        }
        man.items.push(packed);
    }
    Ok((g, man))
}

/// The plan's packed bytes per item (by tensor name), encoded once.
pub fn packed_weights(
    plan: &Plan,
    man: &Manifest,
    params: &HashMap<String, Vec<f32>>,
) -> Result<HashMap<String, Vec<u8>>> {
    let mut out = HashMap::new();
    for p in &man.items {
        let c = plan
            .choices
            .iter()
            .find(|c| c.item.param == p.name)
            .with_context(|| format!("pack: no choice for {}", p.name))?;
        let w = params
            .get(&p.name)
            .with_context(|| format!("pack: no param {}", p.name))?;
        out.insert(p.name.clone(), c.code.encode(&c.item.gather(w))?);
    }
    Ok(out)
}

/// Write the packed items and every other f32 param `graph` still reads as
/// one GGUF file (tensor names = param names).
pub fn write_gguf(
    path: &Path,
    graph: &Graph,
    man: &Manifest,
    packed: &HashMap<String, Vec<u8>>,
    params: &HashMap<String, Vec<f32>>,
) -> Result<()> {
    let mut w = rlx_gguf::GgufWriter::new();
    w.set_arch("rlx-quantc");
    let packed_names: Vec<&str> = man.items.iter().map(|p| p.name.as_str()).collect();
    for p in &man.items {
        let bytes = packed[&p.name].clone();
        w.add_tensor_bytes(
            p.name.clone(),
            vec![p.dims[1], p.dims[0]],
            p.code.ggml(),
            bytes,
        )?;
    }
    let tied: Vec<&str> = man
        .items
        .iter()
        .flat_map(|p| p.matmul_params.iter().map(String::as_str))
        .collect();
    let mut names: Vec<&String> = params.keys().collect();
    names.sort();
    for name in names {
        if packed_names.contains(&name.as_str()) || tied.contains(&name.as_str()) {
            continue;
        }
        let Some(id) = param_node(graph, name) else {
            continue;
        };
        let v = &params[name];
        // A param the packed graph no longer reads at its size (a gathered
        // table, shrunk to one element) is not stored.
        if graph.shape(id).dtype() != DType::F32 || graph.shape(id).num_elements() != Some(v.len())
        {
            continue;
        }
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        w.add_tensor_bytes(name.clone(), vec![v.len()], rlx_gguf::GgmlType::F32, bytes)?;
    }
    w.write_to_path(path)
}

/// Bind `file`'s tensors to `exec` (compiled from the packed graph): packed
/// items as their bytes to every param reading them, f32 tensors as they are.
pub fn load(
    exec: &mut rlx_runtime::CompiledGraph,
    file: &rlx_gguf::GgufFile,
    man: &Manifest,
) -> Result<()> {
    for p in &man.items {
        let t = file
            .get(&p.name)
            .with_context(|| format!("pack: no tensor {}", p.name))?;
        let bytes = file.tensor_bytes(t)?;
        for param in &p.matmul_params {
            exec.set_param_typed(param, bytes, DType::U8);
        }
    }
    let packed: Vec<&str> = man.items.iter().map(|p| p.name.as_str()).collect();
    for (name, t) in &file.tensors {
        if packed.contains(&name.as_str()) {
            continue;
        }
        ensure!(
            t.dtype == rlx_gguf::GgmlType::F32,
            "pack: {name} is {}",
            t.dtype
        );
        let b = file.tensor_bytes(t)?;
        let v: Vec<f32> = b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        exec.set_param(name, &v);
    }
    Ok(())
}

/// Rows `ids` of a packed item, decoded (its quantization layout's rows).
pub fn host_rows(file: &rlx_gguf::GgufFile, item: &PackedItem, ids: &[f32]) -> Result<Vec<f32>> {
    let t = file
        .get(&item.name)
        .with_context(|| format!("pack: no tensor {}", item.name))?;
    let bytes = file.tensor_bytes(t)?;
    let [rows, cols] = item.dims;
    let row_bytes = bytes.len() / rows;
    let mut out = Vec::with_capacity(ids.len() * cols);
    for &id in ids {
        let r = id as usize;
        ensure!(r < rows, "pack: row {r} of {rows}");
        out.extend(
            item.code
                .decode(&bytes[r * row_bytes..(r + 1) * row_bytes], cols)?,
        );
    }
    Ok(out)
}

/// A packed item's rows read from its file on demand (positioned reads):
/// once the weights are bound, the file can be unmapped and the gathered
/// table (an LM's embedding) stays on disk instead of resident.
pub struct RowReader {
    file: std::fs::File,
    start: u64,
    row_bytes: usize,
    rows: usize,
    cols: usize,
    code: Code,
}

impl RowReader {
    /// `item`'s rows in `path` (`gguf`, its parsed header).
    pub fn new(path: &Path, gguf: &rlx_gguf::GgufFile, item: &PackedItem) -> Result<Self> {
        let t = gguf
            .get(&item.name)
            .with_context(|| format!("pack: no tensor {}", item.name))?;
        let [rows, cols] = item.dims;
        let bytes = gguf.tensor_bytes(t)?.len();
        Ok(Self {
            file: std::fs::File::open(path)?,
            start: gguf.data_offset() + t.offset,
            row_bytes: bytes / rows,
            rows,
            cols,
            code: item.code,
        })
    }

    /// Rows `ids`, decoded.
    pub fn rows(&self, ids: &[f32]) -> Result<Vec<f32>> {
        let mut buf = vec![0u8; self.row_bytes];
        let mut out = Vec::with_capacity(ids.len() * self.cols);
        for &id in ids {
            let r = id as usize;
            ensure!(r < self.rows, "pack: row {r} of {}", self.rows);
            read_at(
                &self.file,
                &mut buf,
                self.start + (r * self.row_bytes) as u64,
            )?;
            out.extend(self.code.decode(&buf, self.cols)?);
        }
        Ok(out)
    }
}

#[cfg(unix)]
fn read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, buf, off)
}

#[cfg(windows)]
fn read_at(f: &std::fs::File, mut buf: &mut [u8], mut off: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = f.seek_read(buf, off)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n..];
        off += n as u64;
    }
    Ok(())
}

/// The process's memory footprint in bytes (macOS `footprint`, which counts
/// the GPU's unified memory); `None` where the tool is missing.
pub fn footprint_bytes() -> Option<u64> {
    let out = std::process::Command::new("footprint")
        .arg("-p")
        .arg(std::process::id().to_string())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().find(|l| l.contains("Footprint:"))?;
    let after = line.split("Footprint:").nth(1)?.trim();
    let mut it = after.split_whitespace();
    let v: f64 = it.next()?.parse().ok()?;
    let unit = it.next()?;
    let mul = match unit {
        "B" => 1.0,
        "KB" => 1024.0,
        "MB" => 1024.0 * 1024.0,
        "GB" => 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    Some((v * mul) as u64)
}
