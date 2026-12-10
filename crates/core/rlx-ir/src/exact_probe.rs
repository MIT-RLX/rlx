// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-tolerance exact operator probes, derived bounds, shrinker, and JSON replay.

use crate::number_format::FloatFormat;
use crate::op::MaskKind;
use crate::quant::QuantScheme;
use crate::{DType, Graph, GraphExt, NodeId, Op, Shape};

/// Deterministic SplitMix64 PRNG.
#[derive(Debug, Clone, Copy)]
pub struct ProbeRng(u64);

impl ProbeRng {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn next_i64(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % ((hi - lo) as u64 + 1)) as i64
    }
    fn sign(&mut self) -> f32 {
        [-1.0, 1.0][(self.next_u64() & 1) as usize]
    }
    pub fn shuffle<T>(&mut self, s: &mut [T]) {
        for i in (1..s.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            s.swap(i, j);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum ProbeDType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    F64 = 3,
}

impl ProbeDType {
    pub const fn name(self) -> &'static str {
        ["f32", "f16", "bf16", "f64"][self as usize]
    }
    pub const fn mantissa_bits(self) -> u8 {
        [24, 11, 8, 53][self as usize]
    }
    pub fn quantize_f64(self, x: f64) -> f64 {
        match self {
            Self::F64 => x,
            Self::F32 => (x as f32) as f64,
            Self::F16 => FloatFormat::F16.round(x as f32) as f64,
            Self::BF16 => FloatFormat::BF16.round(x as f32) as f64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExactGemmCase {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub expected: Vec<f64>,
    pub max_partial_sum: u64,
}

fn build_gemm(m: usize, k: usize, n: usize, dt: ProbeDType, sd: u64, cov: bool) -> ExactGemmCase {
    let mut rng = ProbeRng::new(if cov { sd ^ 0x517c_c1b7 } else { sd });
    let bnd = if !cov && matches!(dt, ProbeDType::F32 | ProbeDType::F64) && k <= 128 {
        3
    } else {
        1
    };
    let mut a: Vec<f32> = (0..m * k).map(|_| rng.next_i64(-bnd, bnd) as f32).collect();
    let mut b: Vec<f32> = (0..k * n).map(|_| rng.next_i64(-bnd, bnd) as f32).collect();
    if cov && k > 0 {
        (0..m).for_each(|i| a[i * k + k - 1] = 2.0);
        (0..n).for_each(|j| b[(k - 1) * n + j] = 1.0);
    }
    let expected = (0..m * n)
        .map(|ij| {
            (0..k)
                .map(|p| a[(ij / n) * k + p] as f64 * b[p * n + (ij % n)] as f64)
                .sum()
        })
        .collect();
    let ms = if cov {
        k as u64 + 1
    } else {
        k as u64 * (bnd as u64).pow(2)
    };
    ExactGemmCase {
        a,
        b,
        expected,
        max_partial_sum: ms.max(1),
    }
}

pub fn exact_gemm_case(m: usize, k: usize, n: usize, d: ProbeDType, s: u64) -> ExactGemmCase {
    build_gemm(m, k, n, d, s, false)
}
pub fn matmul_coverage_case(m: usize, k: usize, n: usize, d: ProbeDType, s: u64) -> ExactGemmCase {
    build_gemm(m, k, n, d, s, true)
}

pub fn check_exact_outputs(dt: ProbeDType, max_sum: u64, exp: &[f64]) -> Result<(), String> {
    let acc = 64u8.saturating_sub(max_sum.max(1).leading_zeros() as u8);
    if acc > dt.mantissa_bits()
        || exp
            .iter()
            .any(|&v| !v.is_finite() || dt.quantize_f64(v) != v)
    {
        return Err(format!("inexact {}", dt.name()));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ExactInt4MatmulCase {
    pub k: usize,
    pub n: usize,
    pub group_size: usize,
    pub x: Vec<f32>,
    pub packed_kn_signed: Vec<u8>,
    pub scales_gn: Vec<f32>,
    pub expected_matmul_mn: Vec<f64>,
}

impl ExactInt4MatmulCase {
    fn s_at(&self, p: usize, j: usize) -> i32 {
        let e = p * self.n + j;
        let nib = ((self.packed_kn_signed[e / 2] >> ((e & 1) * 4)) & 0x0f) as i32;
        if nib >= 8 { nib - 16 } else { nib }
    }
    pub fn to_gguf_q4_0_nk_bytes(&self) -> Vec<u8> {
        assert!(self.k.is_multiple_of(32));
        let (nb, mut out) = (self.k / 32, Vec::with_capacity(self.n * (self.k / 32) * 18));
        for jb in 0..self.n * nb {
            let (j, b) = (jb / nb, jb % nb);
            let d = self.scales_gn[((b * 32) / self.group_size) * self.n + j].to_bits();
            let f16 = (((d >> 16) & 0x8000) as u16)
                | ((((d >> 23) & 0xff) as i32 - 112) as u16) << 10
                | ((d >> 13) & 0x03ff) as u16;
            out.extend_from_slice(&f16.to_le_bytes());
            for l in 0..16 {
                out.push(
                    ((self.s_at(b * 32 + l, j) + 8) as u8 & 0x0f)
                        | (((self.s_at(b * 32 + 16 + l, j) + 8) as u8 & 0x0f) << 4),
                );
            }
        }
        out
    }
    pub fn to_mlx_affine4_inputs(&self) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        assert!(self.k.is_multiple_of(self.group_size));
        let (ng, mut w) = (self.k / self.group_size, vec![0u8; self.n * self.k / 2]);
        let (mut sc, mut bi) = (vec![0.0; self.n * ng], vec![0.0; self.n * ng]);
        for j in 0..self.n {
            for g in 0..ng {
                sc[j * ng + g] = self.scales_gn[g * self.n + j];
                bi[j * ng + g] = -8.0 * sc[j * ng + g];
            }
            for p in 0..self.k {
                let idx = j * self.k + p;
                w[idx / 2] |= (((self.s_at(p, j) + 8) as u8) & 0x0f) << ((idx & 1) * 4);
            }
        }
        (w, sc, bi)
    }
}

pub fn exact_int4_dequant_matmul_case(
    m: usize,
    k: usize,
    n: usize,
    gs: usize,
    sd: u64,
) -> ExactInt4MatmulCase {
    let (group_size, mut rng) = (gs.max(1), ProbeRng::new(sd));
    let x: Vec<f32> = (0..m * k).map(|_| rng.sign()).collect();
    let mut codes: Vec<i8> = (0..k * n).map(|_| rng.next_i64(-8, 7) as i8).collect();
    for (i, &e) in [-8i8, 0, 7].iter().enumerate().take(codes.len()) {
        codes[i] = e;
    }
    let lut = [0.25f32, 0.5, 1.0, 2.0];
    let scales_gn: Vec<f32> = (0..k.div_ceil(group_size) * n)
        .map(|_| lut[(rng.next_u64() & 3) as usize])
        .collect();
    let mut packed_kn_signed = vec![0u8; (k * n).div_ceil(2)];
    for (e, &c) in codes.iter().enumerate() {
        packed_kn_signed[e / 2] |= ((c as i32 & 0x0f) as u8) << ((e & 1) * 4);
    }
    let mut expected_matmul_mn = vec![0.0f64; m * n];
    for (ij, out) in expected_matmul_mn.iter_mut().enumerate() {
        let (i, j) = (ij / n, ij % n);
        *out = (0..k)
            .map(|p| {
                x[i * k + p] as f64
                    * codes[p * n + j] as f64
                    * scales_gn[(p / group_size) * n + j] as f64
            })
            .sum();
    }
    ExactInt4MatmulCase {
        k,
        n,
        group_size,
        x,
        packed_kn_signed,
        scales_gn,
        expected_matmul_mn,
    }
}

#[derive(Debug, Clone)]
pub struct ExactMoeCase {
    pub tokens_act: Vec<f32>,
    pub weights: Vec<f32>,
    pub routes: Vec<usize>,
    pub expected_grouped: Vec<f64>,
    pub expected_weighted: Vec<f64>,
}

pub fn exact_moe_grouped_gemm_case(
    tokens: usize,
    experts: usize,
    top_k: usize,
    hidden: usize,
    out: usize,
    sd: u64,
) -> ExactMoeCase {
    let mut rng = ProbeRng::new(sd);
    let tokens_act: Vec<f32> = (0..tokens * hidden).map(|_| rng.sign()).collect();
    let weights: Vec<f32> = (0..experts * hidden * out)
        .map(|i| rng.sign() * ((i / (hidden * out)) % 3 + 1) as f32)
        .collect();
    let mut perm: Vec<usize> = (0..experts).collect();
    rng.shuffle(&mut perm);
    let routes: Vec<usize> = (0..tokens * top_k)
        .map(|i| perm[i % experts.saturating_sub(1).max(1)])
        .collect();
    let (mut exp_g, mut exp_w) = (
        vec![0.0f64; tokens * top_k * out],
        vec![0.0f64; tokens * out],
    );
    let w = 1.0
        / (if top_k == 1 {
            1
        } else {
            top_k.next_power_of_two()
        }) as f64;
    for ts in 0..tokens * top_k {
        let (t, e) = (ts / top_k, routes[ts]);
        for o in 0..out {
            let acc: f64 = (0..hidden)
                .map(|h| {
                    tokens_act[t * hidden + h] as f64
                        * weights[e * hidden * out + h * out + o] as f64
                })
                .sum();
            exp_g[ts * out + o] = acc;
            exp_w[t * out + o] += w * acc;
        }
    }
    ExactMoeCase {
        tokens_act,
        weights,
        routes,
        expected_grouped: exp_g,
        expected_weighted: exp_w,
    }
}

#[derive(Debug, Clone)]
pub struct ExactSwaPagedKvCase {
    pub q: Vec<f32>,
    pub paged_k: Vec<f32>,
    pub paged_v: Vec<f32>,
    pub gather_indices_f32: Vec<f32>,
    pub expected_attn: Vec<f64>,
}

pub fn exact_swa_and_paged_kv_case(
    seq_q: usize,
    seq_kv: usize,
    win: usize,
    hd: usize,
    ps: usize,
    seed: u64,
) -> ExactSwaPagedKvCase {
    assert!(seq_q > 0 && seq_kv >= seq_q && hd >= 2 && ps > 0);
    let mut rng = ProbeRng::new(seed);
    let n_log = seq_kv.div_ceil(ps);
    let mut pt: Vec<usize> = (1..=n_log).collect();
    rng.shuffle(&mut pt);
    let n_rows = (n_log + 1) * ps * hd;
    let mut q = vec![0.0; seq_q * hd];
    let (mut pk, mut pv) = (vec![-127.0; n_rows], vec![-127.0; n_rows]);
    let (mut gidx, scale_up) = (
        Vec::with_capacity(seq_kv),
        4096.0 * (hd as f32).sqrt().ceil(),
    );
    let (period, uniform) = ((win + 1).min(hd), win == 1);
    let sgn = |t: usize| if uniform && t % 2 == 1 { -1.0 } else { 1.0 };
    for pos in 0..seq_kv {
        let row = pt[pos / ps] * ps + (pos % ps);
        gidx.push(row as f32);
        for d in 0..hd {
            pk[row * hd + d] = if uniform {
                rng.sign()
            } else {
                (d == pos % period) as u8 as f32 * sgn(pos)
            };
            pv[row * hd + d] = (rng.next_i64(-16, 16) * 2) as f32;
        }
    }
    let (q_off, mut expected_attn) = (seq_kv - seq_q, vec![0.0f64; seq_q * hd]);
    if q_off > win {
        pv[gidx[q_off - win - 1] as usize * hd] = -999.0;
    }
    for qi in 0..seq_q {
        let (aq, lo) = (q_off + qi, (q_off + qi).saturating_sub(win));
        if uniform {
            for d in 0..hd {
                let s: f64 = (lo..=aq)
                    .map(|k| pv[gidx[k] as usize * hd + d] as f64)
                    .sum();
                expected_attn[qi * hd + d] = s / (aq - lo + 1) as f64;
            }
            continue;
        }
        q[qi * hd + (aq % period)] = sgn(aq) * scale_up;
        (0..hd).for_each(|d| expected_attn[qi * hd + d] = pv[gidx[aq] as usize * hd + d] as f64);
    }
    ExactSwaPagedKvCase {
        q,
        paged_k: pk,
        paged_v: pv,
        gather_indices_f32: gidx,
        expected_attn,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormElemOp {
    RmsNorm(f32),
    Softmax,
    Silu,
    Rope(usize, usize),
}

pub fn bounded_norm_and_elem_check(
    op: NormElemOp,
    dt: ProbeDType,
    ins: &[&[f32]],
    actual: &[f32],
    shape: &[usize],
) -> Result<(), Box<ExactProbeFailure>> {
    let total: usize = shape.iter().product();
    let inner = *shape.last().unwrap_or(&1);
    let n_rows = total / inner.max(1);
    let mut rv = vec![0.0f64; total];
    let (op_name, factor): (&'static str, f64) = match op {
        NormElemOp::Silu => {
            for (d, &x) in rv.iter_mut().zip(ins[0]) {
                *d = x as f64 / (1.0 + (-x as f64).exp());
            }
            ("silu", 8.0)
        }
        NormElemOp::Softmax => {
            for r in 0..n_rows {
                let s = &ins[0][r * inner..][..inner];
                let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let z: f64 = s.iter().map(|&v| (v as f64 - mx).exp()).sum();
                for (c, &v) in s.iter().enumerate() {
                    rv[r * inner + c] = (v as f64 - mx).exp() / z;
                }
            }
            ("softmax", inner as f64 + 8.0)
        }
        NormElemOp::RmsNorm(eps) => {
            for r in 0..n_rows {
                let b = r * inner;
                let ss: f64 = ins[0][b..b + inner]
                    .iter()
                    .map(|&v| (v as f64).powi(2))
                    .sum();
                let inv = 1.0 / (ss / inner as f64 + eps as f64).sqrt();
                for c in 0..inner {
                    let bt = ins.get(2).map_or(0.0, |v| v[c] as f64);
                    rv[b + c] = ins[0][b + c] as f64 * inv * ins[1][c] as f64 + bt;
                }
            }
            ("rms_norm", inner as f64 + 8.0)
        }
        NormElemOp::Rope(hd, n_rot) => {
            let (x, cos, sin) = (ins[0], ins[1], ins[2]);
            let seq = shape.get(shape.len().wrapping_sub(2)).copied().unwrap_or(1);
            let (half, stride, nh) = (n_rot / 2, cos.len() / seq.max(1), inner / hd);
            for (d, &v) in rv.iter_mut().zip(x) {
                *d = v as f64;
            }
            for oh in 0..n_rows * nh {
                let (b, o) = (oh * hd, oh / nh);
                for i in 0..half {
                    let k = (o % seq) * stride + i;
                    let (c, s) = (cos[k] as f64, sin[k] as f64);
                    rv[b + i] = x[b + i] as f64 * c - x[b + half + i] as f64 * s;
                    rv[b + half + i] = x[b + half + i] as f64 * c + x[b + i] as f64 * s;
                }
            }
            ("rope", 8.0)
        }
    };
    let err = |i, ep, ac, tg| Err(fail((op_name, 0, dt, shape), i, ep, ac, tg));
    if actual.len() != total {
        return err(0, total as f64, actual.len() as f32, "len");
    }
    let mx = rv.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
    let bound = factor * 2.0f64.powi(-(dt.mantissa_bits() as i32)) * mx + f32::MIN_POSITIVE as f64;
    let (mut max_err, mut worst) = (0.0f64, 0usize);
    for (idx, (&act, &exp)) in actual.iter().zip(&rv).enumerate() {
        if !(act as f64).is_finite() {
            return err(idx, exp, act, "nan");
        }
        let e = ((act as f64) - exp).abs();
        if e > max_err {
            (max_err, worst) = (e, idx);
        }
    }
    if max_err > bound {
        return err(worst, rv[worst], actual[worst], "bound");
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExactProbeFailure {
    pub operator: String,
    pub seed: u64,
    pub dtype: String,
    pub initial_shape: Vec<usize>,
    pub shrunk_shape: Vec<usize>,
    pub coord: Vec<usize>,
    pub expected: f64,
    pub actual: f64,
    pub reason: String,
}

fn fail(
    meta: (&str, u64, ProbeDType, &[usize]),
    idx: usize,
    exp: f64,
    act: f32,
    tag: &str,
) -> Box<ExactProbeFailure> {
    let (op, seed, dt, sh) = meta;
    let (mut coord, mut f) = (vec![0usize; sh.len().max(1)], idx);
    for i in (0..sh.len()).rev() {
        (coord[i], f) = (f % sh[i].max(1), f / sh[i].max(1));
    }
    let (eb, ab) = ((exp as f32).to_bits(), act.to_bits());
    let reason = format!("{tag} at {coord:?}: exp={exp} (0x{eb:08x}) got={act} (0x{ab:08x})");
    Box::new(ExactProbeFailure {
        operator: op.into(),
        seed,
        dtype: dt.name().into(),
        initial_shape: sh.to_vec(),
        shrunk_shape: sh.to_vec(),
        coord,
        expected: exp,
        actual: act as f64,
        reason,
    })
}

fn jval<'a>(s: &'a str, k: &str) -> Result<&'a str, String> {
    let p = s
        .find(&format!("\"{k}\":"))
        .ok_or_else(|| format!("missing {k}"))?;
    let r = s[p + k.len() + 3..].trim_start();
    let e = match r.as_bytes().first() {
        Some(b'[') => r.find(']').map(|i| i + 1),
        Some(b'"') => r[1..].find('"').map(|i| i + 2),
        _ => r.find([',', '}']),
    };
    e.map(|n| r[..n].trim()).ok_or_else(|| format!("bad {k}"))
}

impl ExactProbeFailure {
    pub fn to_json(&self) -> String {
        let fv = |v: &[usize]| v.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        format!(
            "{{\"operator\":\"{}\",\"seed\":{},\"dtype\":\"{}\",\"initial_shape\":[{}],\"shrunk_shape\":[{}],\"coord\":[{}],\"expected\":{},\"actual\":{},\"reason\":\"{}\"}}",
            self.operator,
            self.seed,
            self.dtype,
            fv(&self.initial_shape),
            fv(&self.shrunk_shape),
            fv(&self.coord),
            self.expected,
            self.actual,
            self.reason
        )
    }
    pub fn from_json(s: &str) -> Result<Self, String> {
        let gs = |k| Ok::<_, String>(jval(s, k)?.trim_matches('"').into());
        let gv = |k| -> Result<Vec<usize>, String> {
            let t = jval(s, k)?.trim_matches(&['[', ']'][..]);
            t.split(',')
                .filter(|x| !x.is_empty())
                .map(|x| x.parse().map_err(|e| format!("{e}")))
                .collect()
        };
        let gn = |k| jval(s, k)?.parse().map_err(|e| format!("{e}"));
        Ok(Self {
            operator: gs("operator")?,
            seed: jval(s, "seed")?.parse().map_err(|e| format!("{e}"))?,
            dtype: gs("dtype")?,
            initial_shape: gv("initial_shape")?,
            shrunk_shape: gv("shrunk_shape")?,
            coord: gv("coord")?,
            expected: gn("expected")?,
            actual: gn("actual")?,
            reason: gs("reason")?,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExactProbeReport {
    pub exit_code: i32,
    pub device: String,
    pub gpu_uuid: Option<String>,
    pub cases_passed: usize,
    pub failures: Vec<ExactProbeFailure>,
    pub timings_us: Vec<(String, f64)>,
}

impl ExactProbeReport {
    pub fn new(device: impl Into<String>, gpu_uuid: Option<String>) -> Self {
        Self {
            device: device.into(),
            gpu_uuid,
            ..Default::default()
        }
    }
    pub fn record_pass(&mut self, label: impl Into<String>, us: f64) {
        self.cases_passed += 1;
        self.timings_us.push((label.into(), us));
    }
    pub fn record_failure(&mut self, f: ExactProbeFailure) {
        self.failures.push(f);
        self.exit_code = 1;
    }
    pub fn mark_incomplete(&mut self) {
        if self.exit_code == 0 {
            self.exit_code = 2;
        }
    }
}

pub type ProbeRes = Result<(), Box<ExactProbeFailure>>;

pub fn compare_exact_f32(
    op: &str,
    sh: &[usize],
    sd: u64,
    dt: ProbeDType,
    exp: &[f64],
    act: &[f32],
) -> ProbeRes {
    let m = (op, sd, dt, sh);
    if exp.len() != act.len() {
        return Err(fail(m, 0, exp.len() as f64, act.len() as f32, "len"));
    }
    for (idx, (&e, &a)) in exp.iter().zip(act).enumerate() {
        if !(a as f64).is_finite() || (a as f64) != e {
            return Err(fail(m, idx, e, a, "0-ULP mismatch"));
        }
    }
    Ok(())
}

pub fn shrink_failing_shape(
    init: &[usize],
    min: &[usize],
    mut fails: impl FnMut(&[usize]) -> bool,
) -> Vec<usize> {
    let mut cur = init.to_vec();
    if !fails(&cur) {
        return cur;
    }
    for ax in 0..cur.len() {
        let (mut lo, mut hi) = (min[ax].min(cur[ax]), cur[ax]);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            cur[ax] = mid;
            if fails(&cur) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        cur[ax] = lo;
    }
    cur
}

pub fn replay_failure(
    bundle: &ExactProbeFailure,
    mut eval: impl FnMut(&ExactProbeFailure) -> ProbeRes,
) -> ExactProbeReport {
    let mut rep = ExactProbeReport::new("replay", None);
    match eval(bundle) {
        Ok(()) => rep.record_pass(&bundle.operator, 0.0),
        Err(f) => rep.record_failure(*f),
    }
    rep
}

pub fn probe_dequant_matmul_graph(
    m: usize,
    k: usize,
    n: usize,
    sc: QuantScheme,
    wb: usize,
    ng: usize,
) -> (Graph, NodeId) {
    let sh = if matches!(sc, QuantScheme::MlxAffine { .. }) {
        [n, ng]
    } else {
        [ng, n]
    };
    let mut g = Graph::new("exact_dq");
    let x = g.input("x", Shape::new(&[m, k], DType::F32));
    let w = g.param("w", Shape::new(&[wb], DType::U8));
    let out = Shape::new(&[m, n], DType::F32);
    let y = if sc.is_gguf() {
        g.dequant_matmul_packed(x, w, sc, out)
    } else {
        let s = g.param("s", Shape::new(&sh, DType::F32));
        let z = g.param("z", Shape::new(&sh, DType::F32));
        g.dequant_matmul(x, w, s, z, sc, out)
    };
    g.set_outputs(vec![y]);
    (g, y)
}

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn run_int4block_probe(
    s: &[usize],
    sd: u64,
    mut run: impl FnMut(&Graph, &[(&str, &[f32])], &[(&str, &[u8], DType)]) -> (Vec<Vec<f32>>, f64),
) -> (ProbeRes, f64) {
    let (m, k, n) = (s[0], s[1], s[2]);
    let c = exact_int4_dequant_matmul_case(m, k, n, 32, sd);
    let (wb, ng) = (c.packed_kn_signed.len(), k.div_ceil(32));
    let (sc, zp) = (f32b(&c.scales_gn), vec![0u8; ng * n * 4]);
    let sc4 = QuantScheme::Int4Block { block_size: 32 };
    let g = probe_dequant_matmul_graph(m, k, n, sc4, wb, ng).0;
    let (w, u, f) = (&c.packed_kn_signed[..], DType::U8, DType::F32);
    let pi = [("w", w, u), ("s", &sc, f), ("z", &zp, f)];
    let (o, us) = run(&g, &[("x", &c.x)], &pi);
    let (dt, exp, out) = (ProbeDType::F32, &c.expected_matmul_mn, &o[0]);
    (compare_exact_f32("int4blk", &[m, n], sd, dt, exp, out), us)
}

pub fn run_standard_probe_suite(
    device: &str,
    gpu_uuid: Option<String>,
    include_int4block: bool,
    mut run: impl FnMut(&Graph, &[(&str, &[f32])], &[(&str, &[u8], DType)]) -> (Vec<Vec<f32>>, f64),
) -> ExactProbeReport {
    let mut rep = ExactProbeReport::new(device, gpu_uuid);
    let dt = ProbeDType::F32;
    let cmp = compare_exact_f32;
    let bn = bounded_norm_and_elem_check;
    let s32 = |sh: &[usize]| Shape::new(sh, DType::F32);
    let (u, f) = (DType::U8, DType::F32);
    let gm_sh = [
        (false, 1, 1, 1),
        (false, 2, 33, 5),
        (false, 3, 128, 4),
        (true, 1, 33, 4),
        (true, 2, 128, 3),
    ];
    for &(cov, m, k, n) in &gm_sh {
        for sd in [7u64, 17] {
            let c = if cov {
                matmul_coverage_case(m, k, n, dt, sd)
            } else {
                exact_gemm_case(m, k, n, dt, sd)
            };
            let op = if cov { "matmul_coverage" } else { "exact_gemm" };
            let mut g = Graph::new("mm");
            let (a, b) = (g.input("a", s32(&[m, k])), g.input("b", s32(&[k, n])));
            let y = g.add_node(Op::MatMul, vec![a, b], s32(&[m, n]));
            g.set_outputs(vec![y]);
            let (o, us) = run(&g, &[("a", &c.a), ("b", &c.b)], &[]);
            cmp(op, &[m, k, n], sd, dt, &c.expected, &o[0]).unwrap();
            rep.record_pass(format!("{op}_{m}x{k}x{n}_s{sd}"), us);
        }
    }
    for (m, k, n) in [(1, 32, 4), (2, 64, 8)] {
        for sd in [7u64, 17] {
            let c = exact_int4_dequant_matmul_case(m, k, n, 32, sd);
            let mut dq = |pfx, sc, pi: &[(&str, &[u8], DType)], ng| {
                let g = probe_dequant_matmul_graph(m, k, n, sc, pi[0].1.len(), ng).0;
                let (o, us) = run(&g, &[("x", &c.x)], pi);
                cmp(pfx, &[m, k, n], sd, dt, &c.expected_matmul_mn, &o[0]).unwrap();
                rep.record_pass(format!("{pfx}_{m}x{k}x{n}_s{sd}"), us);
            };
            let q4 = c.to_gguf_q4_0_nk_bytes();
            dq("q4_0", QuantScheme::GgufQ4_0, &[("w", &q4, u)], 1);
            let (mw, ms, mb) = c.to_mlx_affine4_inputs();
            let (sb, bb) = (f32b(&ms), f32b(&mb));
            let s1 = QuantScheme::MlxAffine {
                bits: 4,
                group_size: 32,
            };
            let p1 = [("w", &mw[..], u), ("s", &sb, f), ("z", &bb, f)];
            dq("mlx_q4", s1, &p1, k / 32);
            if include_int4block {
                let (res, us) = run_int4block_probe(&[m, k, n], sd, &mut run);
                res.unwrap();
                rep.record_pass(format!("int4blk_{m}x{k}x{n}_s{sd}"), us);
            }
        }
    }
    for (tk, hd) in [(1, 8), (5, 33), (9, 16)] {
        let c = exact_moe_grouped_gemm_case(tk, 4, 1, hd, 6, 7);
        let rf: Vec<f32> = c.routes.iter().map(|&e| e as f32).collect();
        let wb = f32b(&c.weights);
        let mut g = Graph::new("moe");
        let (x, ix) = (g.input("x", s32(&[tk, hd])), g.input("idx", s32(&[tk])));
        let w = g.param("w", s32(&[4, hd, 6]));
        let y = g.add_node(Op::GroupedMatMul, vec![x, w, ix], s32(&[tk, 6]));
        g.set_outputs(vec![y]);
        let (o, us) = run(&g, &[("x", &c.tokens_act), ("idx", &rf)], &[("w", &wb, f)]);
        cmp("moe", &[tk, 6], 7, dt, &c.expected_grouped, &o[0]).unwrap();
        rep.record_pass(format!("moe_{tk}x{hd}"), us);
    }
    for (sq, sk, win) in [(5, 5, 1), (4, 9, 2), (1, 9, 2)] {
        let c = exact_swa_and_paged_kv_case(sq, sk, win, 8, 4, 17);
        let mut g = Graph::new("swa");
        let q = g.input("q", s32(&[1, sq, 8]));
        let kp = g.input("kp", s32(&[c.paged_k.len() / 8, 8]));
        let vp = g.input("vp", s32(&[c.paged_v.len() / 8, 8]));
        let ix = g.input("idx", s32(&[sk]));
        let (gk, gv) = (g.gather_(kp, ix, 0), g.gather_(vp, ix, 0));
        let sh3 = vec![1, sk as i64, 8];
        let (kg, vg) = (g.reshape_(gk, sh3.clone()), g.reshape_(gv, sh3));
        let (mk, os) = (MaskKind::SlidingWindow(win), s32(&[1, sq, 8]));
        let y = g.attention_kind(q, kg, vg, 1, 8, mk, os);
        g.set_outputs(vec![y]);
        let (qp, kp2) = (&c.q[..], &c.paged_k[..]);
        let (vp2, ip) = (&c.paged_v[..], &c.gather_indices_f32[..]);
        let si = [("q", qp), ("kp", kp2), ("vp", vp2), ("idx", ip)];
        let (o, us) = run(&g, &si, &[]);
        cmp("swa", &[sq, 8], 17, dt, &c.expected_attn, &o[0]).unwrap();
        rep.record_pass(format!("swa_{sq}x{sk}_w{win}"), us);
    }
    let xv: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
    let (gm, bt, cs, sn) = (vec![1.25; 8], vec![0.0; 8], vec![0.8; 8], vec![0.6; 8]);
    let (gb, bb) = (f32b(&gm), f32b(&bt));
    let mut gs = Graph::new("ne");
    let xr = gs.input("x", s32(&[2, 8]));
    let (gp, bp) = (gs.param("g", s32(&[8])), gs.param("b", s32(&[8])));
    let (cp, sp) = (gs.input("c", s32(&[2, 4])), gs.input("s", s32(&[2, 4])));
    let (rn, xr3) = (
        gs.rms_norm(xr, gp, bp, 1e-5),
        gs.reshape_(xr, vec![1, 2, 8]),
    );
    let (sm, sl, rp) = (gs.sm(xr, -1), gs.silu(xr), gs.rope(xr3, cp, sp, 8));
    gs.set_outputs(vec![rn, sm, sl, rp]);
    let fi = [("x", &xv[..]), ("c", &cs[..]), ("s", &sn[..])];
    let (ob, ub) = run(&gs, &fi, &[("g", &gb, f), ("b", &bb, f)]);
    let (n_rn, n_rp) = (NormElemOp::RmsNorm(1e-5), NormElemOp::Rope(8, 8));
    bn(n_rn, dt, &[&xv, &gm, &bt], &ob[0], &[2, 8]).unwrap();
    bn(NormElemOp::Softmax, dt, &[&xv], &ob[1], &[2, 8]).unwrap();
    bn(NormElemOp::Silu, dt, &[&xv], &ob[2], &[2, 8]).unwrap();
    bn(n_rp, dt, &[&xv, &cs, &sn], &ob[3], &[1, 2, 8]).unwrap();
    rep.record_pass("bounded_rms_softmax_silu_rope", ub);
    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cmp(op: &str, sh: &[usize], sd: u64, e: &[f64], o: &[f32]) -> ProbeRes {
        compare_exact_f32(op, sh, sd, ProbeDType::F32, e, o)
    }
    fn assert_mut(init: &[usize], min: &[usize], mut run_at: impl FnMut(&[usize]) -> ProbeRes) {
        let mut f = *run_at(init).expect_err("mutation must fail");
        f.shrunk_shape = shrink_failing_shape(init, min, |s| run_at(s).is_err());
        let p = ExactProbeFailure::from_json(&f.to_json()).unwrap();
        assert_eq!(p, f);
        assert_eq!(replay_failure(&p, |b| run_at(&b.shrunk_shape)).exit_code, 1);
    }

    #[test]
    fn clean_probes_pass_0ulp() {
        let g = exact_gemm_case(4, 33, 5, ProbeDType::F32, 7);
        check_exact_outputs(ProbeDType::F32, g.max_partial_sum, &g.expected).unwrap();
        let i4 = exact_int4_dequant_matmul_case(2, 64, 8, 32, 17);
        assert_eq!(i4.to_gguf_q4_0_nk_bytes().len(), 288);
        assert_eq!(i4.to_mlx_affine4_inputs().0.len(), 256);
        let moe = exact_moe_grouped_gemm_case(5, 4, 2, 16, 6, 7);
        assert_eq!(moe.expected_weighted.len(), 30);
        let swa = exact_swa_and_paged_kv_case(4, 8, 1, 8, 4, 17);
        assert_eq!(swa.expected_attn.len(), 32);
    }

    #[test]
    fn mutation_a_dropped_final_k_term() {
        assert_mut(&[4, 33, 5], &[1, 1, 1], |s| {
            let c = matmul_coverage_case(s[0], s[1], s[2], ProbeDType::F32, 7);
            let dot = |ij| {
                (0..s[1] - 1)
                    .map(|p| c.a[(ij / s[2]) * s[1] + p] * c.b[p * s[2] + ij % s[2]])
                    .sum()
            };
            let out: Vec<f32> = (0..s[0] * s[2]).map(dot).collect();
            cmp("matmul_coverage", s, 7, &c.expected, &out)
        });
    }

    #[test]
    fn mutation_b_one_in_16384_quantized_code() {
        assert_mut(&[1, 128, 128], &[1, 1, 1], |s| {
            let c = exact_int4_dequant_matmul_case(s[0], s[1], s[2], 32, 17);
            let mut out = vec![0.0f32; s[0] * c.n];
            for e in 0..c.k * c.n {
                let (p, j) = (e / c.n, e % c.n);
                let nib = ((c.packed_kn_signed[e / 2] >> ((e & 1) * 4)) & 0x0f)
                    ^ u8::from(e + 1 == c.k * c.n);
                let dq = ((nib as i32) - ((nib >> 3) as i32 * 16)) as f32
                    * c.scales_gn[(p / c.group_size) * c.n + j];
                (0..s[0]).for_each(|i| out[i * c.n + j] += c.x[i * c.k + p] * dq);
            }
            cmp("int4_dq", &[s[0], c.n], 17, &c.expected_matmul_mn, &out)
        });
    }

    #[test]
    fn mutation_c_swa_off_by_one_window() {
        assert_mut(&[6, 8, 1], &[1, 3, 1], |s| {
            let (sq, sk, hd) = (s[0], s[1].max(s[0]), 4);
            let c = exact_swa_and_paged_kv_case(sq, sk, s[2], hd, 4, 17);
            let (q_off, mut out) = (sk - sq, vec![0.0f32; sq * hd]);
            for qi in 0..sq {
                let (lo, aq) = ((q_off + qi).saturating_sub(s[2] + 1), q_off + qi);
                for d in 0..hd {
                    let gv = |k| c.paged_v[c.gather_indices_f32[k] as usize * hd + d] as f64;
                    out[qi * hd + d] =
                        ((lo..=aq).map(gv).sum::<f64>() / (aq - lo + 1) as f64) as f32;
                }
            }
            cmp("swa_paged_kv", &[sq, hd], 17, &c.expected_attn, &out)
        });
    }

    #[test]
    fn mutation_d_moe_swapped_expert_offset() {
        assert_mut(&[6, 4, 8], &[1, 2, 1], |s| {
            let c = exact_moe_grouped_gemm_case(s[0], s[1], 1, s[2], 4, 7);
            let mut out = vec![0.0f32; s[0] * 4];
            for t in 0..s[0] {
                let w = &c.weights[(((c.routes[t] + 1) % s[1]) * s[2] * 4)..];
                (0..4).for_each(|o| {
                    out[t * 4 + o] = (0..s[2])
                        .map(|h| c.tokens_act[t * s[2] + h] * w[h * 4 + o])
                        .sum()
                });
            }
            cmp("moe_grouped_gemm", &[s[0], 4], 7, &c.expected_grouped, &out)
        });
    }
}
