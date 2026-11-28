// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Importance matrix: per weight, the mean square of each input column over
//! calibration tokens — what `llama-imatrix` collects and what weighted
//! encoders (`rlx_gguf::quantize_iq_weighted`) take, one value per column.
//!
//! [`ImatrixTap`] is an [`rlx_runtime::taps::GraphTap`]: every graph compiled
//! in its scope gets the input of each `MatMul` / `DequantMatMul` /
//! `DequantGroupedMatMul` that reads a weight param appended as an output (and
//! the expert ids of a grouped one), and each run accumulates `x²` per column
//! on the host — per expert for a grouped matmul, over the tokens routed to
//! it. A weight read several times (a looped block) sums over every read.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rlx_ir::{DType, Dim, Graph, NodeId, Op};
use rlx_runtime::taps::GraphTap;

/// One weight's sums: per expert (one for a plain matmul), `x²` per column
/// and the number of rows that went in.
#[derive(Clone, Debug, Default)]
struct Sums {
    cols: usize,
    sq: Vec<Vec<f64>>,
    n: Vec<u64>,
}

impl Sums {
    fn add(&mut self, expert: usize, row: &[f32]) {
        if self.sq.len() <= expert {
            self.sq.resize(expert + 1, Vec::new());
            self.n.resize(expert + 1, 0);
        }
        let s = &mut self.sq[expert];
        if s.is_empty() {
            s.resize(self.cols, 0.0);
        }
        for (a, &x) in s.iter_mut().zip(row) {
            *a += x as f64 * x as f64;
        }
        self.n[expert] += 1;
    }
}

/// What one appended output feeds.
#[derive(Clone, Debug)]
struct Probe {
    param: String,
    cols: usize,
    /// Index (among the appended outputs) of the expert ids, if grouped.
    experts_at: Option<usize>,
}

/// Collects an [`Imatrix`] from the graphs compiled and run in its scope.
#[derive(Default)]
pub struct ImatrixTap {
    probes: RefCell<Vec<Probe>>,
    sums: RefCell<HashMap<String, Sums>>,
}

impl ImatrixTap {
    pub fn new() -> Self {
        Self::default()
    }

    /// The mean `x²` per column of every weight seen so far.
    pub fn imatrix(&self) -> Imatrix {
        let mut out = HashMap::new();
        for (name, s) in self.sums.borrow().iter() {
            let rows =
                s.sq.iter()
                    .zip(&s.n)
                    .map(|(sq, &n)| {
                        if n == 0 || sq.is_empty() {
                            Vec::new()
                        } else {
                            sq.iter().map(|v| (v / n as f64) as f32).collect()
                        }
                    })
                    .collect();
            out.insert(
                name.clone(),
                Importance {
                    cols: s.cols,
                    experts: rows,
                },
            );
        }
        Imatrix { weights: out }
    }
}

fn param_name(g: &Graph, id: NodeId) -> Option<String> {
    match &g.node(id).op {
        Op::Param { name } => Some(name.clone()),
        _ => None,
    }
}

fn last_dim(g: &Graph, id: NodeId) -> Option<usize> {
    match g.shape(id).dims().last() {
        Some(Dim::Static(d)) => Some(*d),
        _ => None,
    }
}

impl GraphTap for ImatrixTap {
    fn on_compile(&self, mut graph: Graph) -> (Graph, usize) {
        let mut probes = Vec::new();
        let mut extra: Vec<NodeId> = Vec::new();
        let nodes: Vec<(Op, Vec<NodeId>)> = graph
            .nodes()
            .iter()
            .map(|n| (n.op.clone(), n.inputs.clone()))
            .collect();
        for (op, inputs) in nodes {
            let grouped = matches!(op, Op::DequantGroupedMatMul { .. } | Op::GroupedMatMul);
            let reads_weight = matches!(op, Op::MatMul | Op::DequantMatMul { .. }) || grouped;
            if !reads_weight || inputs.len() < 2 {
                continue;
            }
            let (Some(param), Some(cols)) =
                (param_name(&graph, inputs[1]), last_dim(&graph, inputs[0]))
            else {
                continue;
            };
            if graph.shape(inputs[0]).dtype() != DType::F32 {
                continue;
            }
            extra.push(inputs[0]);
            let experts_at = if grouped {
                let Some(&idx) = inputs.get(2) else { continue };
                extra.push(idx);
                Some(extra.len() - 1)
            } else {
                None
            };
            probes.push(Probe {
                param,
                cols,
                experts_at,
            });
        }
        let n = extra.len();
        let mut outs = graph.outputs.clone();
        outs.extend(extra);
        graph.set_outputs(outs);
        *self.probes.borrow_mut() = probes;
        (graph, n)
    }

    fn on_outputs(&self, extra: Vec<(Vec<u8>, DType)>) {
        let probes = self.probes.borrow();
        let mut sums = self.sums.borrow_mut();
        let mut at = 0;
        for p in probes.iter() {
            let x = rlx_runtime::taps::to_f32(&extra[at].0, extra[at].1);
            at += 1;
            let s = sums.entry(p.param.clone()).or_insert_with(|| Sums {
                cols: p.cols,
                ..Default::default()
            });
            match p.experts_at {
                None => x.chunks_exact(p.cols).for_each(|r| s.add(0, r)),
                Some(i) => {
                    let ids = rlx_runtime::taps::to_f32(&extra[i].0, extra[i].1);
                    at += 1;
                    for (r, &e) in x.chunks_exact(p.cols).zip(&ids) {
                        s.add(e as usize, r);
                    }
                }
            }
        }
    }
}

/// One weight's importance: per expert, one value per input column (empty
/// for an expert no calibration token reached).
#[derive(Clone, Debug, PartialEq)]
pub struct Importance {
    pub cols: usize,
    pub experts: Vec<Vec<f32>>,
}

impl Importance {
    /// Weights for `groups` consecutive row groups of `cols` columns (a
    /// bank's experts; 1 for a plain matmul), flattened: an expert never
    /// reached gets ones, as llama.cpp's encoders treat a missing imatrix.
    pub fn flat(&self, groups: usize) -> Vec<f32> {
        (0..groups)
            .flat_map(|g| match self.experts.get(g) {
                Some(v) if !v.is_empty() => v.clone(),
                _ => vec![1.0; self.cols],
            })
            .collect()
    }
}

/// Importance per weight param name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Imatrix {
    pub weights: HashMap<String, Importance>,
}

const MAGIC: &[u8; 8] = b"RLXIMAT1";

impl Imatrix {
    pub fn get(&self, param: &str) -> Option<&Importance> {
        self.weights.get(param)
    }

    /// Binary: magic, count, then per weight `name`, `cols`, `experts`, and
    /// per expert a length (0 or `cols`) and that many f32 (all little-endian).
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut w = std::io::BufWriter::new(std::fs::File::create(path.as_ref())?);
        w.write_all(MAGIC)?;
        let mut names: Vec<&String> = self.weights.keys().collect();
        names.sort();
        w.write_all(&(names.len() as u64).to_le_bytes())?;
        for name in names {
            let imp = &self.weights[name];
            w.write_all(&(name.len() as u64).to_le_bytes())?;
            w.write_all(name.as_bytes())?;
            w.write_all(&(imp.cols as u64).to_le_bytes())?;
            w.write_all(&(imp.experts.len() as u64).to_le_bytes())?;
            for e in &imp.experts {
                w.write_all(&(e.len() as u64).to_le_bytes())?;
                for v in e {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
        }
        w.flush()?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut r = std::io::BufReader::new(
            std::fs::File::open(path).with_context(|| path.display().to_string())?,
        );
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(&magic == MAGIC, "{}: not an rlx imatrix", path.display());
        let mut weights = HashMap::new();
        for _ in 0..read_u64(&mut r)? {
            let mut name = vec![0u8; read_u64(&mut r)? as usize];
            r.read_exact(&mut name)?;
            let name = String::from_utf8(name).context("imatrix weight name")?;
            let cols = read_u64(&mut r)? as usize;
            let mut experts = Vec::new();
            for _ in 0..read_u64(&mut r)? {
                let len = read_u64(&mut r)? as usize;
                if len != 0 && len != cols {
                    bail!("{name}: an expert of {len} values, {cols} columns");
                }
                let mut b = vec![0u8; len * 4];
                r.read_exact(&mut b)?;
                experts.push(
                    b.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                );
            }
            weights.insert(name, Importance { cols, experts });
        }
        Ok(Self { weights })
    }
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
