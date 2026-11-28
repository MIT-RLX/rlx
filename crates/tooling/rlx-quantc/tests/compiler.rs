// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The compiler end to end on a small LM graph: measure → allocate → apply,
//! against uniform plans at the same size; and the knapsack against brute
//! force.

use std::collections::HashMap;

use rlx_gguf::GgmlType;
use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_quantc::{Budget, Code, Item, Layout, Measurer, Plan, Target, item, knapsack};
use rlx_runtime::{Device, Session};

const S: usize = 32; // positions per batch
const D: usize = 256;
const F: usize = 512;
const V: usize = 256;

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

/// tokens → embed → 2 residual GELU MLPs → head → logits `[S, V]`.
fn lm() -> (Graph, HashMap<String, Vec<f32>>) {
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("quantc_lm");
    let tokens = g.input("tokens", Shape::new(&[S], DType::I32));
    let embed = g.param("embed", f32s(&[V, D]));
    let mut x = g.gather_(embed, tokens, 0);
    let mut params = HashMap::from([("embed".to_string(), rand(V * D, 1, 2.0))]);
    for l in 0..2 {
        let up = g.param(format!("{l}.up"), f32s(&[D, F]));
        let down = g.param(format!("{l}.down"), f32s(&[F, D]));
        let h = g.mm(x, up);
        let h = g.gelu(h);
        let h = g.mm(h, down);
        x = g.add(x, h);
        // Layer 1's MLP is the sensitive one: larger weights, more output share.
        let s = if l == 1 { 0.35 } else { 0.12 };
        params.insert(format!("{l}.up"), rand(D * F, 10 + l as u64, s));
        params.insert(format!("{l}.down"), rand(F * D, 20 + l as u64, s));
    }
    let head = g.param("head", f32s(&[D, V]));
    let logits = g.mm(x, head);
    g.set_outputs(vec![logits]);
    params.insert("head".into(), rand(D * V, 30, 0.4));
    (g, params)
}

fn batches(n: usize, seed: u64) -> Vec<rlx_quantc::measure::Batch> {
    (0..n)
        .map(|b| {
            let t: Vec<f32> = rand(S, seed + b as u64, 1.0)
                .iter()
                .map(|v| ((v + 0.5) * V as f32).floor().clamp(0.0, (V - 1) as f32))
                .collect();
            vec![("tokens".to_string(), t)]
        })
        .collect()
}

#[test]
fn discovers_matmul_and_gather_params_with_their_layouts() {
    let (g, _) = lm();
    let items = item::discover(&g, 0);
    let by: HashMap<_, _> = items.iter().map(|i| (i.name.as_str(), i)).collect();
    assert_eq!(items.len(), 6);
    assert_eq!(by["embed"].layout, Layout::Rows);
    assert_eq!(by["embed"].quant_dims(), (V, D));
    assert_eq!(by["0.up"].layout, Layout::Transposed);
    assert_eq!(by["0.up"].quant_dims(), (F, D));
    assert_eq!(by["head"].quant_dims(), (V, D));
}

#[test]
fn transposed_items_quantize_along_the_input_axis() {
    // A [in, out] rhs quantized as its [out, in] transpose: the same values a
    // GGUF [out, in] tensor of the transpose decodes to.
    let (k, n) = (256, 8);
    let w = rand(k * n, 7, 1.0);
    let item = Item::whole("w", [k, n], Layout::Transposed);
    let mut got = w.clone();
    item.apply(Code(GgmlType::Q4K), &mut got).unwrap();
    let wt: Vec<f32> = (0..n * k).map(|i| w[(i % k) * n + i / k]).collect();
    let qt = Code(GgmlType::Q4K).round_trip(&wt).unwrap();
    let want: Vec<f32> = (0..k * n).map(|i| qt[(i % n) * k + i / n]).collect();
    assert_eq!(got, want);
}

#[test]
fn row_buckets_cover_the_param_and_apply_independently() {
    let w = rand(V * D, 3, 1.0);
    let whole = Item::whole("embed", [V, D], Layout::Rows);
    let order: Vec<u32> = (0..V as u32).rev().collect();
    let b = whole.buckets(&order, &[16, 48, 192]).unwrap();
    assert_eq!(b.iter().map(|i| i.weights()).sum::<u64>(), whole.weights());
    let mut got = w.clone();
    b[0].apply(Code(GgmlType::F16), &mut got).unwrap();
    b[1].apply(Code(GgmlType::Q8_0), &mut got).unwrap();
    b[2].apply(Code(GgmlType::Q2K), &mut got).unwrap();
    // Row V-1 is in the F16 bucket; row 0 in the Q2_K one.
    let row = |v: &[f32], r: usize| v[r * D..(r + 1) * D].to_vec();
    let f16 = Code(GgmlType::F16).round_trip(&row(&w, V - 1)).unwrap();
    let q2 = Code(GgmlType::Q2K).round_trip(&row(&w, 0)).unwrap();
    assert_eq!(row(&got, V - 1), f16);
    assert_eq!(row(&got, 0), q2);
}

#[test]
fn knapsack_matches_brute_force() {
    for seed in 0..40u64 {
        let r = rand(64, 100 + seed, 1.0);
        let mut it = r.iter().map(|v| v + 0.5);
        let groups: Vec<Vec<(f64, f64)>> = (0..4)
            .map(|_| {
                (0..3)
                    .map(|_| {
                        let c = it.next().unwrap() as f64 * 10.0;
                        (c.round(), it.next().unwrap() as f64)
                    })
                    .collect()
            })
            .collect();
        let lo: f64 = groups
            .iter()
            .map(|g| g.iter().map(|o| o.0).fold(f64::MAX, f64::min))
            .sum();
        let budget = lo + 6.0;
        let mut best = f64::INFINITY;
        for code in 0..81usize {
            let pick: Vec<usize> = (0..4).map(|i| code / 3usize.pow(i as u32) % 3).collect();
            let (c, v) = pick.iter().enumerate().fold((0.0, 0.0), |(c, v), (i, &o)| {
                (c + groups[i][o].0, v + groups[i][o].1)
            });
            if c <= budget {
                best = best.min(v);
            }
        }
        // Integer costs: the DP is exact once a cell is at most one cost unit.
        let pick = knapsack::solve(&groups, budget, 600).unwrap();
        let (c, v) = pick.iter().enumerate().fold((0.0, 0.0), |(c, v), (i, &o)| {
            (c + groups[i][o].0, v + groups[i][o].1)
        });
        assert!(c <= budget + 1e-9, "seed {seed}: cost {c} over {budget}");
        assert!(
            (v - best).abs() < 1e-9,
            "seed {seed}: loss {v} vs best {best}"
        );
    }
}

#[test]
fn knapsack_rejects_a_budget_below_the_cheapest_plan() {
    let groups = vec![vec![(5.0, 1.0), (3.0, 2.0)]];
    assert!(knapsack::solve(&groups, 2.0, 100).is_err());
}

#[test]
fn compiled_plan_beats_uniform_at_the_same_size() {
    let (g, params) = lm();
    let items = item::discover(&g, 0);
    let menu = Code::parse_menu("Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,Q8_0,F16").unwrap();
    let session = Session::new(Device::Cpu);
    let mut m = Measurer::new(&session, g, params.clone(), batches(4, 500), 0).unwrap();
    let sens = m.measure(&items, &menu, |_| {}).unwrap();
    assert_eq!(sens.records.len(), items.len() * menu.len());

    // KL falls with every added bit, item by item.
    for it in &items {
        let kls: Vec<f64> = sens.options(&it.name).iter().map(|r| r.kl).collect();
        assert!(
            kls.windows(2).all(|w| w[1] <= w[0] * 1.05 + 1e-7),
            "{}: {kls:?}",
            it.name
        );
        assert!(kls[0] > 0.0);
    }

    let disk = Target::disk();
    for code in ["Q3_K", "Q4_K"] {
        let code: Code = code.parse().unwrap();
        let uni = Plan::uniform(&items, &sens, &disk, code).unwrap();
        let plan = Plan::allocate(&items, &sens, &disk, Budget::Match(code)).unwrap();
        assert!(plan.cost <= uni.cost + 1e-6, "{code}: over budget");
        // Uniform is feasible, so the optimum's summed KL is at most its.
        assert!(plan.predicted_kl <= uni.predicted_kl + 1e-12);

        let kl_uni = m.kl_with(&uni.apply(&params).unwrap()).unwrap();
        let kl_plan = m.kl_with(&plan.apply(&params).unwrap()).unwrap();
        eprintln!(
            "{code}: uniform {:.3} bpw KL {kl_uni:.5} (pred {:.5}) | plan {:.3} bpw KL {kl_plan:.5} (pred {:.5}) {:?}",
            uni.bits_per_weight(),
            uni.predicted_kl,
            plan.bits_per_weight(),
            plan.predicted_kl,
            plan.choices
                .iter()
                .map(|c| format!("{}={}", c.item.name, c.code))
                .collect::<Vec<_>>()
        );
        assert!(
            kl_plan < kl_uni,
            "{code}: plan KL {kl_plan} not below uniform {kl_uni}"
        );
        // Damage roughly adds up on this graph.
        let ratio = kl_plan / plan.predicted_kl;
        assert!(
            (0.5..2.0).contains(&ratio),
            "{code}: measured/predicted {ratio}"
        );
    }
}

#[test]
fn plan_round_trips_json_and_packs_to_gguf() {
    let (g, params) = lm();
    let items = item::discover(&g, 0);
    let menu = Code::parse_menu("Q4_K,Q8_0").unwrap();
    let session = Session::new(Device::Cpu);
    let mut m = Measurer::new(&session, g, params.clone(), batches(1, 900), 0).unwrap();
    let sens = m.measure(&items, &menu, |_| {}).unwrap();
    let sens = rlx_quantc::Measurements::from_json(&sens.to_json()).unwrap();
    let plan = Plan::allocate(&items, &sens, &Target::disk(), Budget::BitsPerWeight(6.0)).unwrap();
    assert!(plan.bits_per_weight() <= 6.0 + 1e-9);
    let back = Plan::from_json(&plan.to_json()).unwrap();
    assert_eq!(back, plan);

    // Packed bytes decode to exactly what `apply` computes with.
    let applied = plan.apply(&params).unwrap();
    let packed = plan.pack(&params).unwrap();
    assert_eq!(
        packed.iter().map(|t| t.bytes.len() as u64 * 8).sum::<u64>(),
        plan.bits()
    );
    for (t, c) in packed.iter().zip(&plan.choices) {
        let n = t.shape[0] * t.shape[1];
        let dec = rlx_gguf::dequant_typed(t.code.ggml(), &t.bytes, n, &t.name).unwrap();
        assert_eq!(dec, c.item.gather(&applied[&t.name]), "{}", t.name);
    }
    let dir = std::env::temp_dir().join(format!("rlx-quantc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("plan.gguf");
    plan.write_gguf(&params, &path).unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() >= plan.bits() / 8);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn tied_copies_are_one_item_written_to_both_params() {
    // A tied head stored as its own [D, V] param: the transpose of the table.
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("quantc_tied");
    let tokens = g.input("tokens", Shape::new(&[S], DType::I32));
    let embed = g.param("embed", f32s(&[V, D]));
    let head = g.param("head_t", f32s(&[D, V]));
    let x = g.gather_(embed, tokens, 0);
    let logits = g.mm(x, head);
    g.set_outputs(vec![logits]);
    let e = rand(V * D, 41, 1.0);
    let ht: Vec<f32> = (0..D * V).map(|i| e[(i % V) * D + i / V]).collect();
    let params = HashMap::from([("embed".to_string(), e), ("head_t".to_string(), ht)]);

    let items = item::tie_identical(item::discover(&g, 0), &params).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].params().collect::<Vec<_>>(), ["embed", "head_t"]);

    let menu = Code::parse_menu("Q4_K,F16").unwrap();
    let mut m = Measurer::new(
        &Session::new(Device::Cpu),
        g,
        params.clone(),
        batches(1, 7),
        0,
    )
    .unwrap();
    let sens = m.measure(&items, &menu, |_| {}).unwrap();
    let plan = Plan::uniform(&items, &sens, &Target::disk(), "Q4_K".parse().unwrap()).unwrap();
    // Stored once.
    assert_eq!(plan.bits(), items[0].bits("Q4_K".parse().unwrap()).unwrap());
    let q = plan.apply(&params).unwrap();
    let qt: Vec<f32> = (0..D * V)
        .map(|i| q["embed"][(i % V) * D + i / V])
        .collect();
    assert_eq!(q["head_t"], qt);
    assert_ne!(q["embed"], params["embed"]);
    assert_eq!(plan.pack(&params).unwrap().len(), 1);
    assert!((m.kl_with(&q).unwrap() - sens.records[0].kl).abs() < 1e-9);
}

#[test]
fn predicted_options_track_measured_ones() {
    let (g, params) = lm();
    let items = item::discover(&g, 0);
    let menu = Code::parse_menu("Q2_K,Q3_K,Q4_K,Q6_K").unwrap();
    let anchor: Code = "Q3_K".parse().unwrap();
    let mut m = Measurer::new(&Session::new(Device::Cpu), g, params, batches(2, 77), 0).unwrap();
    let full = m.measure(&items, &menu, |_| {}).unwrap();

    // Every item at the anchor; the full menu on the two MLP `up`s only.
    let mut part = rlx_quantc::Measurements::default();
    for r in &full.records {
        if r.code == anchor || r.item.ends_with(".up") {
            part.records.push(r.clone());
        }
    }
    let role = |i: &Item| i.name.rsplit('.').next().unwrap().to_string();
    let n = part.predict(&items, &menu, anchor, role);
    assert_eq!(n, 4 * 3); // embed, 2 downs, head × 3 codes
    for r in part.records.iter().filter(|r| r.predicted) {
        let real = full.get(&r.item, r.code).unwrap().kl;
        let ratio = r.kl / real;
        assert!(
            (0.33..3.0).contains(&ratio),
            "{} {}: predicted {} measured {real}",
            r.item,
            r.code,
            r.kl
        );
    }
    // A stored code is free.
    part.keep(&items[0], "F16".parse().unwrap()).unwrap();
    assert_eq!(
        part.get(&items[0].name, "F16".parse().unwrap()).unwrap().kl,
        0.0
    );
}

#[test]
fn parallel_encode_matches_serial() {
    let w = rand(3 << 20, 5, 1.0);
    for name in ["Q4_K", "Q8_0", "Q2_K", "F16"] {
        let c: Code = name.parse().unwrap();
        let serial = rlx_gguf::quantize(&w, c.ggml()).unwrap();
        assert_eq!(c.encode(&w).unwrap(), serial, "{name}");
        let dec = rlx_gguf::dequant_typed(c.ggml(), &serial, w.len(), name).unwrap();
        assert_eq!(c.round_trip(&w).unwrap(), dec, "{name}");
    }
}

#[test]
fn imatrix_tap_collects_mean_squares_per_column_and_expert() {
    use rlx_quantc::ImatrixTap;
    use std::rc::Rc;
    // y = x @ w, and a grouped matmul routing each row to expert idx[i].
    let (m, k, n, e) = (6usize, 32usize, 8usize, 3usize);
    let f32s = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("imatrix");
    let x = g.input("x", f32s(&[m, k]));
    let idx = g.input("idx", f32s(&[m]));
    let w = g.param("w", f32s(&[k, n]));
    let wg = g.param("wg", f32s(&[e, k, n]));
    let y = g.mm(x, w);
    let yg = g.add_node(rlx_ir::Op::GroupedMatMul, vec![x, wg, idx], f32s(&[m, n]));
    let s = g.add(y, yg);
    g.set_outputs(vec![s]);
    let xs = rand(m * k, 3, 2.0);
    let ids = [0.0f32, 2.0, 2.0, 0.0, 2.0, 0.0];
    let tap = Rc::new(ImatrixTap::new());
    let out = rlx_runtime::taps::with_tap(tap.clone(), || {
        let mut c = Session::new(Device::Cpu).compile(g);
        c.set_param("w", &rand(k * n, 4, 1.0));
        c.set_param("wg", &rand(e * k * n, 5, 1.0));
        c.run(&[("x", &xs), ("idx", &ids)])
    });
    assert_eq!(out.len(), 1, "the tap's outputs are stripped");
    let im = tap.imatrix();
    let mean_sq = |rows: &[usize]| -> Vec<f32> {
        (0..k)
            .map(|j| {
                let s: f64 = rows.iter().map(|&r| (xs[r * k + j] as f64).powi(2)).sum();
                (s / rows.len() as f64) as f32
            })
            .collect()
    };
    let plain = im.get("w").unwrap();
    assert_eq!(plain.experts.len(), 1);
    let want = mean_sq(&[0, 1, 2, 3, 4, 5]);
    for (a, b) in plain.experts[0].iter().zip(&want) {
        assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0));
    }
    let grouped = im.get("wg").unwrap();
    assert!(grouped.experts[1].is_empty(), "expert 1 got no rows");
    for (ex, rows) in [(0usize, vec![0, 3, 5]), (2, vec![1, 2, 4])] {
        for (a, b) in grouped.experts[ex].iter().zip(&mean_sq(&rows)) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "expert {ex}");
        }
    }
    // An unreached expert weighs as ones; save / load round-trips.
    let flat = grouped.flat(3);
    assert_eq!(&flat[k..2 * k], &vec![1.0; k][..]);
    let path = std::env::temp_dir().join(format!("rlx-imatrix-{}.bin", std::process::id()));
    im.save(&path).unwrap();
    assert_eq!(rlx_quantc::Imatrix::load(&path).unwrap(), im);
    std::fs::remove_file(&path).ok();
}

#[test]
fn importance_lowers_weighted_error_of_iq_codes() {
    // Columns with large importance get coded more finely: the
    // importance-weighted error drops against the unweighted encoding.
    let cols = 256;
    let w = rand(64 * cols, 9, 1.0);
    let qw: Vec<f32> = (0..cols)
        .map(|j| if j % 16 == 0 { 50.0 } else { 0.1 })
        .collect();
    let err = |q: &[f32]| -> f64 {
        w.iter()
            .zip(q)
            .enumerate()
            .map(|(i, (a, b))| qw[i % cols] as f64 * ((a - b) as f64).powi(2))
            .sum()
    };
    for name in ["IQ2_XXS", "IQ3_S", "IQ1_S", "Q2_K", "Q4_K", "IQ4_XS"] {
        let c: Code = name.parse().unwrap();
        let plain = err(&c.round_trip(&w).unwrap());
        let weighted = err(&c.round_trip_weighted(&w, cols, Some(&qw)).unwrap());
        assert!(
            weighted < 0.8 * plain,
            "{name}: weighted {weighted} vs plain {plain}"
        );
    }
    // A code without a weighted encoder ignores the weights.
    let q8: Code = "Q8_0".parse().unwrap();
    assert_eq!(
        q8.round_trip_weighted(&w, cols, Some(&qw)).unwrap(),
        q8.round_trip(&w).unwrap()
    );
}
