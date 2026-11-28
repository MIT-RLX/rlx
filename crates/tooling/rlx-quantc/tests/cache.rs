// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! KV-cache sites: the rewrite's numerics against a host computation, its
//! no-op at 16 bits, measurement, and the joint weight + cache allocation.

use std::collections::HashMap;

use rlx_ir::op::MaskKind;
use rlx_ir::{DType, Graph, GraphExt, Shape};
use rlx_quantc::cache::{self, CACHE_MENU, Kv};
use rlx_quantc::{Code, Measurer, Plan, Target, item};
use rlx_runtime::{Device, Session};

const S: usize = 16;
const H: usize = 2;
const D: usize = 32;
const E: usize = H * D;
const V: usize = 64;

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

fn f32s(d: &[usize]) -> Shape {
    Shape::new(d, DType::F32)
}

/// Host version of the simulated cache on one `[1, S, H, D]` tensor.
fn simulate_host(x: &[f32], bits: u8) -> Vec<f32> {
    let p = cache::params(
        &cache::CacheSite {
            name: "s".into(),
            kv: Kv::K,
            head_dim: D,
            per_token: D,
        },
        bits,
    )
    .unwrap();
    let (step, lo, hi) = (p["s.step"][0], p["s.lo"][0], p["s.hi"][0]);
    let s = 1.0 / (D as f32).sqrt();
    let h = |i: usize, j: usize| {
        if (i & j).count_ones().is_multiple_of(2) {
            s
        } else {
            -s
        }
    };
    let mut out = Vec::with_capacity(x.len());
    for (vi, v) in x.as_chunks::<D>().0.iter().enumerate() {
        // `[1, S, H, D]`: the first H vectors are position 0, kept exact.
        if vi < H {
            out.extend_from_slice(v);
            continue;
        }
        let r: Vec<f32> = (0..D)
            .map(|j| (0..D).map(|i| v[i] * h(i, j)).sum())
            .collect();
        let rms = (r.iter().map(|a| a * a).sum::<f32>() / D as f32 + 1e-12).sqrt();
        let q: Vec<f32> = r
            .iter()
            .map(|&a| ((a / rms / step).floor().clamp(lo, hi) + 0.5) * step * rms)
            .collect();
        out.extend((0..D).map(|j| (0..D).map(|i| q[i] * h(i, j)).sum::<f32>()));
    }
    out
}

#[test]
fn simulated_cache_matches_the_host_computation() {
    // The graph's output is the K input itself, so the instrumented graph
    // returns the simulated K.
    let mut g = Graph::new("kv");
    let x = g.input("x", f32s(&[1, S, H, D]));
    let a = g.attention_kind(x, x, x, H, D, MaskKind::Causal, f32s(&[1, S, H, D]));
    g.set_outputs(vec![x, a]);
    let (g2, sites, mut params) = cache::instrument(&g).unwrap();
    assert_eq!(sites.len(), 1, "K and V read the same node: one site");
    assert_eq!(sites[0].per_token, H * D);
    let xs = rand(S * H * D, 3, 2.0);
    for bits in [2u8, 4, 8, 16] {
        params.extend(cache::params(&sites[0], bits).unwrap());
        let mut c = Session::new(Device::Cpu).compile(g2.clone());
        for (n, v) in &params {
            c.set_param(n, v);
        }
        let got = c.run(&[("x", &xs)]).remove(0);
        let want = if bits == 16 {
            xs.clone()
        } else {
            simulate_host(&xs, bits)
        };
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err < 1e-4, "{bits} bits: max |Δ| {err}");
    }
}

/// tokens → embed → q/k/v → causal attention → o → head.
fn attn_lm() -> (Graph, HashMap<String, Vec<f32>>) {
    let mut g = Graph::new("attn_lm");
    let t = g.input("tokens", Shape::new(&[S], DType::I32));
    let emb = g.param("embed", f32s(&[V, E]));
    let x = g.gather_(emb, t, 0);
    let mut params = HashMap::from([("embed".to_string(), rand(V * E, 1, 2.0))]);
    let mut heads = |g: &mut Graph, name: &str, seed: u64| {
        let w = g.param(name, f32s(&[E, E]));
        params.insert(name.to_string(), rand(E * E, seed, 0.4));
        let y = g.mm(x, w);
        g.reshape_(y, vec![1, S as i64, H as i64, D as i64])
    };
    let q = heads(&mut g, "wq", 2);
    let k = heads(&mut g, "wk", 3);
    let v = heads(&mut g, "wv", 4);
    let a = g.attention_kind(q, k, v, H, D, MaskKind::Causal, f32s(&[1, S, H, D]));
    let a = g.reshape_(a, vec![S as i64, E as i64]);
    let wo = g.param("wo", f32s(&[E, E]));
    params.insert("wo".into(), rand(E * E, 5, 0.4));
    let o = g.mm(a, wo);
    let h = g.add(x, o);
    let head = g.param("head", f32s(&[E, V]));
    params.insert("head".into(), rand(E * V, 6, 0.4));
    let logits = g.mm(h, head);
    g.set_outputs(vec![logits]);
    (g, params)
}

fn batches() -> Vec<rlx_quantc::measure::Batch> {
    (0..2)
        .map(|b| {
            let t: Vec<f32> = rand(S, 40 + b, 1.0)
                .iter()
                .map(|v| ((v + 0.5) * V as f32).floor().clamp(0.0, (V - 1) as f32))
                .collect();
            vec![("tokens".to_string(), t)]
        })
        .collect()
}

#[test]
fn cache_widths_are_measured_and_priced_with_the_weights() {
    let (g, params) = attn_lm();
    let (g2, sites, cparams) = cache::instrument(&g).unwrap();
    assert_eq!(
        sites.iter().map(|s| s.kv).collect::<Vec<_>>(),
        [Kv::K, Kv::V]
    );
    let mut all = params.clone();
    all.extend(cparams);
    let session = Session::new(Device::Cpu);

    // At 16 bits the rewrite is the identity.
    let mut plain = Measurer::new(&session, g.clone(), params.clone(), batches(), 0).unwrap();
    let mut m = Measurer::new(&session, g2.clone(), all.clone(), batches(), 0).unwrap();
    assert!(plain.kl_with(&HashMap::new()).unwrap() < 1e-9);
    assert!(m.kl_with(&HashMap::new()).unwrap() < 1e-9);

    let recs = cache::measure(&mut m, &sites, &CACHE_MENU, |_| {}).unwrap();
    for s in &sites {
        let kl: Vec<f64> = recs
            .iter()
            .filter(|r| r.site.name == s.name)
            .map(|r| r.kl)
            .collect();
        assert!(
            kl.windows(2).all(|w| w[1] <= w[0] + 1e-9),
            "{}: {kl:?}",
            s.name
        );
        // Near-uniform attention in a random model barely reads K; V more.
        assert!(kl[0] > 1e-6, "{}: 2 bits should cost something", s.name);
    }

    let mut items = item::discover(&g2, 1024);
    assert!(items.iter().any(|i| cache::is_cache_param(&i.param)));
    items.retain(|i| !cache::is_cache_param(&i.param));
    assert_eq!(items.len(), item::discover(&g, 1024).len());
    let menu = Code::parse_menu("Q4_0,Q8_0,F16").unwrap();
    let sens = m.measure(&items, &menu, |_| {}).unwrap();
    // Disk: the cache is free, so it stays exact.
    let disk = Plan::allocate_with_cache(&items, &sens, &recs, &Target::disk(), {
        Plan::uniform(&items, &sens, &Target::disk(), "Q4_0".parse().unwrap())
            .unwrap()
            .cost
    })
    .unwrap();
    assert!(disk.cache.iter().all(|c| c.bits == 16));
    // Laptop, at the cost of uniform Q8_0 weights + an 8-bit cache: the cache
    // is priced, and the plan's summed KL is no worse than that reference.
    let laptop = Target::laptop();
    let reference =
        Plan::uniform_with_cache(&items, &sens, &recs, &laptop, "Q8_0".parse().unwrap(), 8)
            .unwrap();
    let plan = Plan::allocate_with_cache(&items, &sens, &recs, &laptop, reference.cost).unwrap();
    assert!(plan.cost <= reference.cost + 1e-6);
    assert!(plan.predicted_kl <= reference.predicted_kl + 1e-12);
    assert!(plan.cache.iter().any(|c| c.bits < 16), "{:?}", plan.cache);
    // The applied plan (weights + cache params) scores near its prediction.
    let mut over = plan.apply(&all).unwrap();
    over.extend(plan.cache_params().unwrap());
    let kl = m.kl_with(&over).unwrap();
    assert!(
        kl < 3.0 * plan.predicted_kl + 1e-6,
        "measured {kl}, predicted {}",
        plan.predicted_kl
    );
}
