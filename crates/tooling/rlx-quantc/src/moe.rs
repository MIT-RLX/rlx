// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A code per group of experts in one MoE bank (LookAtMyQuant's expert
//! buckets), on every backend as it is.
//!
//! `Op::DequantGroupedMatMul` reads one bank in one scheme. [`split_bank`]
//! rewrites each such matmul over a bank into one per expert group, each
//! over its own bank (the group's experts, in one scheme, plus an all-zero
//! expert), with the expert ids remapped by a constant table: a row routed
//! to another group's expert reads the zero expert. The groups' outputs add
//! up to the original's. The cost is one grouped matmul per group over all
//! rows — the bytes shrink, the expert compute grows with the group count.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use rlx_ir::quant::QuantScheme;
use rlx_ir::{DType, Graph, GraphExt, Node, NodeId, Op, Shape};

use crate::code::Code;

/// One group of a split bank.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertGroup {
    pub code: Code,
    /// Experts of the original bank in this group (each in exactly one).
    pub experts: Vec<usize>,
}

/// The param holding group `i` of bank `param`.
pub fn group_param(param: &str, i: usize) -> String {
    format!("{param}.g{i}")
}

/// `graph` with every `DequantGroupedMatMul` over param `param` (a bank of
/// `num_experts`) split into one per group of `groups`. Each group's bank
/// is the param [`group_param`]`(param, i)`, U8, laid out as
/// [`group_bytes`] writes it.
pub fn split_bank(
    graph: &Graph,
    param: &str,
    num_experts: usize,
    groups: &[ExpertGroup],
) -> Result<Graph> {
    let mut seen = vec![false; num_experts];
    for g in groups {
        for &e in &g.experts {
            ensure!(
                e < num_experts && !seen[e],
                "expert {e} out of range or in two groups"
            );
            seen[e] = true;
        }
    }
    ensure!(seen.iter().all(|&s| s), "every expert needs a group");
    let bank = graph
        .nodes()
        .iter()
        .find(|n| matches!(&n.op, Op::Param { name } if name == param))
        .map(|n| n.id);
    let Some(bank) = bank else {
        bail!("no param {param}");
    };
    let targets: Vec<NodeId> = graph
        .nodes()
        .iter()
        .filter(|n| {
            matches!(n.op, Op::DequantGroupedMatMul { .. }) && n.inputs.get(1) == Some(&bank)
        })
        .map(|n| n.id)
        .collect();
    ensure!(!targets.is_empty(), "no grouped matmul reads {param}");
    if graph
        .nodes()
        .iter()
        .any(|n| n.inputs.contains(&bank) && !targets.contains(&n.id))
    {
        bail!("{param} has readers other than grouped matmuls");
    }

    let mut out = Graph::new(graph.name.clone());
    let mut map: Vec<NodeId> = Vec::with_capacity(graph.nodes().len());
    let mut real: Vec<NodeId> = Vec::with_capacity(graph.nodes().len());
    let mut group_params: Vec<Option<NodeId>> = vec![None; groups.len()];
    for n in graph.nodes() {
        if n.id == bank {
            // Dropped: the groups' banks replace it. Never read (checked).
            map.push(NodeId(u32::MAX));
            real.push(NodeId(u32::MAX));
            continue;
        }
        let inputs: Vec<NodeId> = n.inputs.iter().map(|i| map[i.0 as usize]).collect();
        if !targets.contains(&n.id) {
            let id = out.add_node(n.op.clone(), inputs.clone(), n.shape.clone());
            *out.node_mut(id) = Node {
                id,
                inputs,
                ..n.clone()
            };
            map.push(id);
            real.push(id);
            continue;
        }
        let (x, idx) = (inputs[0], inputs[2]);
        let idx_i = out.cast(idx, DType::I32);
        let mut sum: Option<NodeId> = None;
        for (i, g) in groups.iter().enumerate() {
            let scheme: QuantScheme = rlx_gguf_scheme(g.code)?;
            let p = match group_params[i] {
                Some(p) => p,
                None => {
                    let in_dim = out
                        .shape(x)
                        .dims()
                        .last()
                        .map(|d| d.unwrap_static())
                        .unwrap_or(0);
                    let out_dim = n
                        .shape
                        .dims()
                        .last()
                        .map(|d| d.unwrap_static())
                        .unwrap_or(0);
                    let slab = rlx_gguf::bytes_for_public(g.code.ggml(), out_dim * in_dim)
                        .ok_or_else(|| anyhow::anyhow!("{}: {out_dim}×{in_dim} experts", g.code))?;
                    let len = slab * (g.experts.len() + 1);
                    let p = out.param(group_param(param, i), Shape::new(&[len], DType::U8));
                    group_params[i] = Some(p);
                    p
                }
            };
            // Local id per expert; others read the zero expert at the end.
            let mut table = vec![g.experts.len() as f32; num_experts];
            for (local, &e) in g.experts.iter().enumerate() {
                table[e] = local as f32;
            }
            let data: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            let t = out.add_node(
                Op::Constant { data },
                vec![],
                Shape::new(&[num_experts], DType::F32),
            );
            let local = out.gather_(t, idx_i, 0);
            let y = out.add_node(
                Op::DequantGroupedMatMul { scheme },
                vec![x, p, local],
                n.shape.clone(),
            );
            sum = Some(match sum {
                None => y,
                Some(s) => out.add(s, y),
            });
        }
        let id = sum.expect("at least one group");
        map.push(id);
        real.push(id);
    }
    out.outputs = graph.outputs.iter().map(|o| map[o.0 as usize]).collect();
    out.set_output_names(graph.output_names().to_vec());
    out.set_vars(
        graph
            .vars()
            .iter()
            .map(|(v, k)| (real[v.0 as usize], *k))
            .collect(),
    );
    out.set_sym_defs(graph.sym_defs().to_vec());
    Ok(out)
}

fn rlx_gguf_scheme(code: Code) -> Result<QuantScheme> {
    rlx_gguf::quant_scheme(code.ggml())
        .ok_or_else(|| anyhow::anyhow!("{code}: no packed scheme for grouped matmuls"))
}

/// Group `g`'s bank: its experts' slabs (each `out × in`, from `bank`, the
/// `[E, out, in]` f32 values) encoded at its code, then an all-zero slab.
/// `qw` (per-expert importance, `E × in`) weights the encoder.
pub fn group_bytes(
    bank: &[f32],
    out_dim: usize,
    in_dim: usize,
    g: &ExpertGroup,
    qw: Option<&[f32]>,
) -> Result<Vec<u8>> {
    let slab = out_dim * in_dim;
    let mut bytes = Vec::new();
    for &e in &g.experts {
        let w = qw.map(|q| &q[e * in_dim..(e + 1) * in_dim]);
        bytes.extend(
            g.code
                .encode_weighted(&bank[e * slab..(e + 1) * slab], in_dim, w)?,
        );
    }
    bytes.extend(g.code.encode(&vec![0.0; slab])?);
    Ok(bytes)
}

/// The groups' params for [`split_bank`]: `{param}.g{i}` → bytes.
pub fn group_params(
    param: &str,
    bank: &[f32],
    out_dim: usize,
    in_dim: usize,
    groups: &[ExpertGroup],
    qw: Option<&[f32]>,
) -> Result<HashMap<String, Vec<u8>>> {
    groups
        .iter()
        .enumerate()
        .map(|(i, g)| {
            Ok((
                group_param(param, i),
                group_bytes(bank, out_dim, in_dim, g, qw)?,
            ))
        })
        .collect()
}
