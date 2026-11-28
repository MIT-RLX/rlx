// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code)]

use rlx_bispectrum::{Bispectrum, CnOnCn, DnOnDn, OctaOnOcta, So2OnDisk, So3OnS2, TorusOnTorus};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, NodeId, Op, Shape};
use serde_json::Value;

/// One `tests/data/reference.json` case (see `scripts/gen_reference.py`).
pub struct Case {
    pub label: String,
    pub module: Box<dyn Bispectrum>,
    pub input: Vec<f64>,
    pub output: Vec<f64>,
}

pub fn flat(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
        .collect()
}

/// The raw JSON cases.
pub fn raw_cases() -> Vec<Value> {
    let text = include_str!("../data/reference.json");
    let root: Value = serde_json::from_str(text).unwrap();
    root["cases"].as_array().unwrap().clone()
}

pub fn reference_cases() -> Vec<Case> {
    raw_cases()
        .iter()
        .map(|c| {
            let p = &c["params"];
            let kind = c["kind"].as_str().unwrap();
            let sel = p["selective"].as_bool().unwrap_or(true);
            let module: Box<dyn Bispectrum> = match kind {
                "cn" => Box::new(CnOnCn::new(p["n"].as_u64().unwrap() as usize, sel).unwrap()),
                "torus" => {
                    let ns: Vec<usize> = p["ns"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap() as usize)
                        .collect();
                    Box::new(TorusOnTorus::new(&ns, sel).unwrap())
                }
                "dn" => Box::new(DnOnDn::new(p["n"].as_u64().unwrap() as usize, true).unwrap()),
                "octa" => Box::new(OctaOnOcta::new(true).unwrap()),
                "disk" => Box::new(
                    So2OnDisk::new(
                        p["L"].as_u64().unwrap() as usize,
                        p["bandlimit"].as_f64(),
                        true,
                    )
                    .unwrap(),
                ),
                "so3" => {
                    let u = |k: &str| p[k].as_u64().unwrap() as usize;
                    let m = So3OnS2::new(u("lmax"), u("nlat"), u("nlon"), sel).unwrap();
                    let triples = |k: &str| -> Vec<(usize, usize, usize)> {
                        c[k].as_array()
                            .unwrap()
                            .iter()
                            .map(|t| {
                                let t: Vec<usize> = t
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .map(|v| v.as_u64().unwrap() as usize)
                                    .collect();
                                (t[0], t[1], t[2])
                            })
                            .collect()
                    };
                    // Python's `index_map` is bispectral entries then power entries.
                    let ours: Vec<_> = m
                        .index_map()
                        .iter()
                        .chain(m.cg_power_map())
                        .copied()
                        .collect();
                    assert_eq!(ours, triples("index_map"), "so3 {p}: index map");
                    assert_eq!(
                        m.cg_power_map(),
                        triples("cg_power_map").as_slice(),
                        "so3 {p}: power map"
                    );
                    Box::new(m)
                }
                other => panic!("unknown case kind {other}"),
            };
            Case {
                label: format!("{kind} {p}"),
                module,
                input: flat(&c["input"]),
                output: flat(&c["output"]),
            }
        })
        .collect()
}

/// Max |a − b| relative to max |b| (bispectra are cubic, so magnitudes vary
/// by orders across coefficients; a per-row scale is the meaningful one).
pub fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
        / scale
}

/// Deterministic standard-normal-ish samples (sum of uniforms), no rng dep.
pub fn signal(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..len)
        .map(|_| (0..12).map(|_| next()).sum::<f64>() - 6.0)
        .collect()
}

pub fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn bytes_f64(b: &[u8]) -> Vec<f64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

/// `L(f) = Σ_o w_o β_o(f)` on one row of `dtype` (F32 or F64); returns the
/// graph (output: the scalar loss) and its input node `"f"`.
pub fn weighted_loss_graph(bsp: &dyn Bispectrum, w: &[f64], dtype: DType) -> (Graph, NodeId) {
    let mut g = Graph::new("bispectrum_loss");
    let f = g.input("f", Shape::new(&[1, bsp.input_len()], dtype));
    let beta = bsp.build(&mut g, f);
    let data: Vec<u8> = match dtype {
        DType::F64 => f64_bytes(w),
        _ => w.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect(),
    };
    let wn = g.add_node(
        Op::Constant { data },
        vec![],
        Shape::new(&[1, bsp.output_len()], dtype),
    );
    let weighted = g.mul(beta, wn);
    let loss = g.sum(weighted, vec![0, 1], false);
    g.set_outputs(vec![loss]);
    (g, f)
}
