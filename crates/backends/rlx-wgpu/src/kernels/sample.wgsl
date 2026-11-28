// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Multinomial sampling kernel with optional top-k / top-p / temperature.
// One thread per batch row; serial inside each row (vocab N typically
// 32k–50k — fast enough on a single SIMD lane for batch=1 inference).
//
// Algorithm:
//   1. Scale logits by 1/temperature in place; track row max.
//   2. Convert to probabilities (exp(x - max) / sum_exp). Probs land in
//      the input slot — we clobber it. Sample's input is consumed.
//   3. If top_k > 0 OR top_p < 1: do a serial selection-sort of the
//      probabilities; for each pick mark as "selected" by storing the
//      probability as a negative value. Stop when we've collected k
//      tokens *and* cumulative ≥ top_p.
//   4. Renormalize the selected set; zero the rest.
//   5. Sample by cumsum + uniform-threshold using a per-row LCG seeded
//      by `seed XOR row`.

struct Params {
    outer: u32,
    inner: u32,        // vocab
    in_off: u32,
    out_off: u32,
    top_k: u32,
    top_p_bits: u32,   // bitcast<f32>
    temp_bits: u32,    // bitcast<f32>
    seed_lo: u32,
    seed_hi: u32,
    _p0: u32, _p1: u32, _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>              params: Params;

const NEG_INF: f32 = -3.4e38;
const SENTINEL_EPS: f32 = 1e-30;

// ── Threefry-2×32-20 ─────────────────────────────────────────────
//
// Counter-based PRNG, same family MLX (and JAX) use. Stateless: feed
// in (counter, key), get out two 32-bit words. 20 rounds with key
// injections every 4 rounds.
//
// Reference: Salmon et al. "Parallel random numbers: as easy as 1, 2, 3"
// (Random123 paper, 2011). Rotation constants R_2x32 verbatim from
// the spec; KS_PARITY is the 32-bit Skein parity word.

fn rotl32(x: u32, n: u32) -> u32 {
    return (x << n) | (x >> (32u - n));
}

fn threefry2x32_20(c_in: vec2<u32>, k_in: vec2<u32>) -> vec2<u32> {
    let KS_PARITY: u32 = 0x1BD11BDAu;
    let ks0 = k_in.x;
    let ks1 = k_in.y;
    let ks2 = ks0 ^ ks1 ^ KS_PARITY;

    var x0 = c_in.x + ks0;
    var x1 = c_in.y + ks1;

    // Rotation schedule: 8 constants, cycled across the 20 rounds.
    // The macro below interleaves (ks-extend round + injection) so
    // we don't need an `if` branch each round.

    // Rounds 1-4
    x0 = x0 + x1; x1 = rotl32(x1, 13u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 15u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 26u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1,  6u); x1 = x1 ^ x0;
    // Inject 1
    x0 = x0 + ks1; x1 = x1 + ks2; x1 = x1 + 1u;

    // Rounds 5-8
    x0 = x0 + x1; x1 = rotl32(x1, 17u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 29u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 16u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 24u); x1 = x1 ^ x0;
    // Inject 2
    x0 = x0 + ks2; x1 = x1 + ks0; x1 = x1 + 2u;

    // Rounds 9-12
    x0 = x0 + x1; x1 = rotl32(x1, 13u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 15u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 26u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1,  6u); x1 = x1 ^ x0;
    // Inject 3
    x0 = x0 + ks0; x1 = x1 + ks1; x1 = x1 + 3u;

    // Rounds 13-16
    x0 = x0 + x1; x1 = rotl32(x1, 17u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 29u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 16u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 24u); x1 = x1 ^ x0;
    // Inject 4
    x0 = x0 + ks1; x1 = x1 + ks2; x1 = x1 + 4u;

    // Rounds 17-20
    x0 = x0 + x1; x1 = rotl32(x1, 13u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 15u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1, 26u); x1 = x1 ^ x0;
    x0 = x0 + x1; x1 = rotl32(x1,  6u); x1 = x1 ^ x0;
    // Inject 5
    x0 = x0 + ks2; x1 = x1 + ks0; x1 = x1 + 5u;

    return vec2<u32>(x0, x1);
}

@compute @workgroup_size(64)
fn sample(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ngs: vec3<u32>) {
    let row = gid.x + gid.y * ngs.x * 64u;
    if (row >= params.outer) { return; }
    let base = params.in_off + row * params.inner;
    let temp = bitcast<f32>(params.temp_bits);
    let top_p = bitcast<f32>(params.top_p_bits);
    let inv_temp = rlx_div_rn(1.0, max(temp, 1e-6));

    // 1. Apply temperature; track row max.
    var m: f32 = NEG_INF;
    for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
        let v = arena[base + i] * inv_temp;
        arena[base + i] = v;
        m = max(m, v);
    }
    // 2. exp / sum → probabilities.
    var sum_e: f32 = 0.0;
    for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
        let e = rlx_exp(arena[base + i] - m);
        arena[base + i] = e;
        sum_e = sum_e + e;
    }
    let inv_sum = rlx_div_rn(1.0, sum_e);
    for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
        arena[base + i] = arena[base + i] * inv_sum;
    }

    // 3. Top-K / Top-P filter via selection.
    let need_filter = (params.top_k > 0u) || (top_p < 1.0 && top_p > 0.0);
    if (need_filter) {
        var cum: f32 = 0.0;
        var picked_count: u32 = 0u;
        let k_limit = select(params.inner, params.top_k, params.top_k > 0u);
        loop {
            if (picked_count >= k_limit) { break; }
            // Find the largest still-positive probability.
            var best_v: f32 = -1.0;
            var best_i: u32 = 0u;
            var found: bool = false;
            for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
                let v = arena[base + i];
                if (v >= 0.0 && v > best_v) {
                    best_v = v;
                    best_i = i;
                    found = true;
                }
            }
            if (!found) { break; }
            // Mark as selected by negating + sentinel offset.
            arena[base + best_i] = -best_v - SENTINEL_EPS;
            cum = cum + best_v;
            picked_count = picked_count + 1u;
            // Stop early if top-p satisfied AND we picked at least 1.
            if (top_p < 1.0 && cum >= top_p) { break; }
        }
        // Restore selected; zero unselected; sum for renormalization.
        var new_sum: f32 = 0.0;
        for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
            let v = arena[base + i];
            if (v < 0.0) {
                let restored = -v - SENTINEL_EPS;
                arena[base + i] = restored;
                new_sum = new_sum + restored;
            } else {
                arena[base + i] = 0.0;
            }
        }
        let inv_new = rlx_div_rn(1.0, max(new_sum, 1e-12));
        for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
            arena[base + i] = arena[base + i] * inv_new;
        }
    }

    // 4. Multinomial sample via Gumbel-max: argmax(log(p) + g) where
    //    g_i = -log(-log(u_i)) is Gumbel(0, 1) noise. Equivalent to
    //    softmax-then-categorical but a single argmax pass — and
    //    matches MLX's `categorical` algorithm so picks are bit-
    //    equivalent given the same uniform stream + seed convention.
    //
    //    JAX-style seed → key derivation: rather than feed the raw
    //    u64 seed into per-cell Threefry, we first split the seed
    //    once (Threefry on counter=(0,0) with the raw seed as key) and
    //    use *that* output as the working key. Matches the protocol
    //    JAX/MLX use to turn a `PRNGKey(seed)` into the key the
    //    categorical sampler actually consumes — a no-op statistically
    //    but the bit pattern of u_i shifts to match.
    let raw_key = vec2<u32>(params.seed_lo, params.seed_hi);
    let key = threefry2x32_20(vec2<u32>(0u, 0u), raw_key);
    var best_score: f32 = NEG_INF;
    var picked: u32 = 0u;
    for (var i: u32 = 0u; i < params.inner; i = i + 1u) {
        let p = arena[base + i];
        if (p <= 0.0) { continue; }   // filtered by top_k / top_p
        let ctr = vec2<u32>(row, i);
        let rng2 = threefry2x32_20(ctr, key);
        // Two-word concat → 53-bit-ish double-equivalent uniform on [0, 1).
        // Then -log(-log(u)) = Gumbel(0, 1).
        let u: f32 = f32(rng2.x >> 8u) / 16777216.0;
        // Avoid log(0) = -inf if u rolled exactly 0.
        let u_safe: f32 = max(u, 1e-30);
        let g: f32 = -rlx_log(-rlx_log(u_safe));
        let score: f32 = rlx_log(p) + g;
        if (score > best_score) {
            best_score = score;
            picked = i;
        }
    }
    arena[params.out_off + row] = f32(picked);
}

// `sample` with a 256-thread workgroup per row (rlx-cuda's `sample_row`).
// The serial kernel's top-k / top-p loop rescans the row once per kept
// token; here the kept set — the m largest probabilities, ties by index, as
// the serial picks — comes from a binary search over the (non-negative, so
// monotone) f32 bit patterns, each probe one workgroup-wide count or sum.
// Same temperature, softmax, Threefry key and Gumbel-max draw (ties to the
// lower index). Reduction results are read with `workgroupUniformLoad`, so
// the search loops stay in uniform control flow.
var<workgroup> sr_f: array<f32, 256>;
var<workgroup> sr_u: array<u32, 256>;
var<workgroup> sr_res_f: f32;
var<workgroup> sr_res_u: u32;

fn sr_sum(v: f32, t: u32) -> f32 {
    sr_f[t] = v;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (t < h) { sr_f[t] = sr_f[t] + sr_f[t + h]; }
        workgroupBarrier();
    }
    if (t == 0u) { sr_res_f = sr_f[0]; }
    return workgroupUniformLoad(&sr_res_f);
}

fn sr_max(v: f32, t: u32) -> f32 {
    sr_f[t] = v;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (t < h) { sr_f[t] = max(sr_f[t], sr_f[t + h]); }
        workgroupBarrier();
    }
    if (t == 0u) { sr_res_f = sr_f[0]; }
    return workgroupUniformLoad(&sr_res_f);
}

fn sr_count(v: u32, t: u32) -> u32 {
    sr_u[t] = v;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (t < h) { sr_u[t] = sr_u[t] + sr_u[t + h]; }
        workgroupBarrier();
    }
    if (t == 0u) { sr_res_u = sr_u[0]; }
    return workgroupUniformLoad(&sr_res_u);
}

fn sr_count_ge(base: u32, x: u32, t: u32) -> u32 {
    var c = 0u;
    for (var i = t; i < params.inner; i += 256u) {
        c += select(0u, 1u, bitcast<u32>(arena[base + i]) >= x);
    }
    return sr_count(c, t);
}

fn sr_sum_ge(base: u32, x: u32, t: u32) -> f32 {
    var s = 0.0;
    for (var i = t; i < params.inner; i += 256u) {
        let p = arena[base + i];
        if (bitcast<u32>(p) >= x) { s += p; }
    }
    return sr_sum(s, t);
}

@compute @workgroup_size(256)
fn sample_row(
    @builtin(local_invocation_index) t: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let inner = params.inner;
    let base = params.in_off + row * inner;
    let temp = bitcast<f32>(params.temp_bits);
    let top_p = bitcast<f32>(params.top_p_bits);
    let inv_temp = rlx_div_rn(1.0, max(temp, 1e-6));

    var m: f32 = NEG_INF;
    for (var i = t; i < inner; i += 256u) {
        let v = arena[base + i] * inv_temp;
        arena[base + i] = v;
        m = max(m, v);
    }
    m = sr_max(m, t);
    var se: f32 = 0.0;
    for (var i = t; i < inner; i += 256u) {
        let e = rlx_exp(arena[base + i] - m);
        arena[base + i] = e;
        se += e;
    }
    let inv_sum = rlx_div_rn(1.0, sr_sum(se, t));
    for (var i = t; i < inner; i += 256u) {
        arena[base + i] = arena[base + i] * inv_sum;
    }
    storageBarrier();

    let need_filter = (params.top_k > 0u) || (top_p < 1.0 && top_p > 0.0);
    if (need_filter) {
        var mm = select(inner, params.top_k, params.top_k > 0u && params.top_k < inner);
        if (top_p < 1.0 && top_p > 0.0) {
            if (sr_sum_ge(base, 0u, t) >= top_p) {
                var lo = 0u;
                var hi = 0x7f800000u;
                loop {
                    if (hi - lo <= 1u) { break; }
                    let mid = lo + (hi - lo) / 2u;
                    if (sr_sum_ge(base, mid, t) >= top_p) { lo = mid; } else { hi = mid; }
                }
                let above = sr_sum_ge(base, lo + 1u, t);
                let c_above = sr_count_ge(base, lo + 1u, t);
                let c_eq = sr_count_ge(base, lo, t) - c_above;
                let val = bitcast<f32>(lo);
                var need = c_eq;
                if (val > 0.0) {
                    let r = ceil((top_p - above) / val);
                    need = select(select(u32(r), c_eq, r > f32(c_eq)), 1u, r < 1.0);
                }
                mm = min(mm, c_above + need);
            }
        }
        var lo = 0u;
        var hi = 0x7f800000u;
        loop {
            if (hi - lo <= 1u) { break; }
            let mid = lo + (hi - lo) / 2u;
            if (sr_count_ge(base, mid, t) >= mm) { lo = mid; } else { hi = mid; }
        }
        let c_above = sr_count_ge(base, lo + 1u, t);
        let ties_kept = mm - c_above;
        var kept: f32 = 0.0;
        var tie_base = 0u;
        for (var start = 0u; start < inner; start += 256u) {
            let i = start + t;
            var v: f32 = 0.0;
            if (i < inner) { v = arena[base + i]; }
            let b = bitcast<u32>(v);
            let is_tie = select(0u, 1u, i < inner && b == lo);
            sr_u[t] = is_tie;
            workgroupBarrier();
            for (var d = 1u; d < 256u; d <<= 1u) {
                var x = 0u;
                if (t >= d) { x = sr_u[t - d]; }
                workgroupBarrier();
                sr_u[t] = sr_u[t] + x;
                workgroupBarrier();
            }
            let rank = tie_base + sr_u[t] - is_tie;
            if (t == 255u) { sr_res_u = sr_u[255]; }
            let chunk_ties = workgroupUniformLoad(&sr_res_u);
            if (i < inner) {
                if (b > lo || (is_tie == 1u && rank < ties_kept)) {
                    kept += v;
                } else {
                    arena[base + i] = 0.0;
                }
            }
            tie_base += chunk_ties;
        }
        let inv_new = rlx_div_rn(1.0, max(sr_sum(kept, t), 1e-12));
        for (var i = t; i < inner; i += 256u) {
            arena[base + i] = arena[base + i] * inv_new;
        }
        storageBarrier();
    }

    let key = threefry2x32_20(vec2<u32>(0u, 0u), vec2<u32>(params.seed_lo, params.seed_hi));
    var best: f32 = NEG_INF;
    var pick = 0u;
    for (var i = t; i < inner; i += 256u) {
        let p = arena[base + i];
        if (p <= 0.0) { continue; }
        let rng2 = threefry2x32_20(vec2<u32>(row, i), key);
        let u: f32 = f32(rng2.x >> 8u) / 16777216.0;
        let g: f32 = -rlx_log(-rlx_log(max(u, 1e-30)));
        let score: f32 = rlx_log(p) + g;
        if (score > best) { best = score; pick = i; }
    }
    // Workgroup argmax, ties to the lower index (the serial scan's first max).
    sr_f[t] = best;
    sr_u[t] = pick;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h >>= 1u) {
        if (t < h) {
            let a = sr_f[t];
            let c = sr_f[t + h];
            if (c > a || (c == a && sr_u[t + h] < sr_u[t])) {
                sr_f[t] = c;
                sr_u[t] = sr_u[t + h];
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) { arena[params.out_off + row] = f32(sr_u[0]); }
}
