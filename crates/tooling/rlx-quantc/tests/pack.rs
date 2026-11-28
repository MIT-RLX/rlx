// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A plan run packed from its GGUF file (through `.rlxmodel` text) computes
//! what its simulated (f32) values compute, with no f32 copy of a packed
//! weight anywhere.

use std::collections::HashMap;

use rlx_ir::{DType, Graph, GraphExt, Op, Shape};
use rlx_quantc::{Code, Measurer, Plan, Target, item, pack};
use rlx_runtime::{Device, Session};

fn rand(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
        })
        .collect()
}

const S: usize = 16;
const D: usize = 256;
const F: usize = 512;
const V: usize = 256;

/// `tied`: the head is a separate `[D, V]` param equal to the table's
/// transpose (one item after `tie_identical`).
fn lm(tied: bool) -> (Graph, HashMap<String, Vec<f32>>) {
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("lm");
    let t = g.input("tokens", Shape::new(&[S], DType::I32));
    let gamma = g.param("gamma", f32s(&[D]));
    let emb = g.param("embed", f32s(&[V, D]));
    let x = g.gather_(emb, t, 0);
    let x = g.mul(x, gamma);
    let up = g.param("up", f32s(&[D, F]));
    let h = g.mm(x, up);
    let h = g.gelu(h);
    let down = g.param("down", f32s(&[F, D]));
    let h = g.mm(h, down);
    let x = g.add(x, h);
    let head = g.param("head", f32s(&[D, V]));
    let y = g.mm(x, head);
    g.set_outputs(vec![y]);
    let e = rand(V * D, 1, 2.0);
    let hd = if tied {
        (0..D * V).map(|i| e[(i % V) * D + i / V]).collect()
    } else {
        rand(D * V, 4, 0.4)
    };
    let params = HashMap::from([
        (
            "gamma".to_string(),
            rand(D, 9, 0.2).iter().map(|v| 1.0 + v).collect(),
        ),
        ("embed".to_string(), e),
        ("up".to_string(), rand(D * F, 2, 0.3)),
        ("down".to_string(), rand(F * D, 3, 0.3)),
        ("head".to_string(), hd),
    ]);
    (g, params)
}

fn run_packed(tied: bool, code: &str) {
    let (g, params) = lm(tied);
    let items = item::tie_identical(item::discover(&g, 0), &params).unwrap();
    assert_eq!(items.len(), if tied { 3 } else { 4 });
    let tokens: Vec<f32> = rand(S, 7, 1.0)
        .iter()
        .map(|v| ((v + 0.5) * V as f32).floor().clamp(0.0, (V - 1) as f32))
        .collect();
    let batch = vec![("tokens".to_string(), tokens.clone())];
    let session = Session::new(Device::Cpu);
    let mut m = Measurer::new(&session, g.clone(), params.clone(), vec![batch], 0).unwrap();
    let menu = Code::parse_menu(code).unwrap();
    let sens = m.measure(&items, &menu, |_| {}).unwrap();
    let plan = Plan::uniform(&items, &sens, &Target::disk(), code.parse().unwrap()).unwrap();

    // The simulated run: dequantized values in the f32 graph.
    let mut sim = session.compile(g.clone());
    for (n, v) in plan
        .apply(&params)
        .unwrap()
        .iter()
        .chain(params.iter().filter(|(k, _)| *k == "gamma"))
    {
        sim.set_param(n, v);
    }
    let want = sim.run(&[("tokens", &tokens)]).remove(0);

    // The packed run, from files only.
    let (pg, man) = pack::packed_graph(&g, &plan).unwrap();
    for n in pg.nodes() {
        if let Op::Param { name } = &n.op {
            let packed = man
                .items
                .iter()
                .any(|p| p.matmul_params.contains(name) || p.name == *name);
            if packed {
                assert!(
                    n.shape.dtype() == DType::U8 || n.shape.num_elements() == Some(1),
                    "{name} still f32"
                );
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("rlx-pack-{}-{tied}-{code}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bytes = pack::packed_weights(&plan, &man, &params).unwrap();
    pack::write_gguf(&dir.join("m.gguf"), &pg, &man, &bytes, &params).unwrap();
    std::fs::write(
        dir.join("m.rlxmodel"),
        rlx_ir::rlxmodel::to_text(&pg).unwrap(),
    )
    .unwrap();
    let file_size = std::fs::metadata(dir.join("m.gguf")).unwrap().len();
    assert!(
        file_size < plan.bits() / 8 + (D * 4) as u64 + 4096,
        "file {file_size} vs plan {}",
        plan.bits() / 8
    );

    let g2 = rlx_ir::rlxmodel::from_text(&std::fs::read_to_string(dir.join("m.rlxmodel")).unwrap())
        .unwrap();
    let file = rlx_gguf::GgufFile::from_path_mmap(dir.join("m.gguf")).unwrap();
    let mut exec = session.compile(g2);
    pack::load(&mut exec, &file, &man).unwrap();
    let emb = man.items.iter().find(|p| p.gather_input.is_some()).unwrap();
    let rows = pack::host_rows(&file, emb, &tokens).unwrap();
    let got = exec
        .run(&[
            ("tokens", &tokens),
            (emb.gather_input.as_deref().unwrap(), &rows),
        ])
        .remove(0);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
    assert!(
        err <= 1e-3 * scale,
        "tied={tied} {code}: max |Δ| {err} of {scale}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn packed_plan_matches_its_simulation() {
    run_packed(false, "Q4_K");
    run_packed(true, "Q4_K");
    run_packed(true, "Q2_K");
}
