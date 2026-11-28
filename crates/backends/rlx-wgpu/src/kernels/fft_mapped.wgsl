// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// `fft_radix2_full` (power-of-two n ≤ 1024, one 256-thread workgroup per row)
// reading and writing through per-element offset maps (`rlx_opt::fft_fold`):
// the Transposes before and after the FFT fold away. Element e of the FFT's
// [outer, 2n] real-block view (row r: reals at r·2n + k, imaginaries at
// r·2n + n + k) is read from src + maps[in_map + e] and written to
// dst + maps[out_map + e]; a map offset of 0xFFFFFFFF is the identity.
// `norm_scale` is the FftNorm output scale times any scalar factor folded in
// from before the input.

struct Params {
    src: u32,
    dst: u32,
    n: u32,
    log2n: u32,
    inverse: u32,
    norm_scale: f32,
    outer: u32,
    in_map: u32,
    out_map: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>              params: Params;
@group(0) @binding(2) var<storage, read>        maps: array<u32>;

const NONE: u32 = 0xFFFFFFFFu;

fn at_in(e: u32) -> u32 {
    if (params.in_map == NONE) { return e; }
    return maps[params.in_map + e];
}

fn at_out(e: u32) -> u32 {
    if (params.out_map == NONE) { return e; }
    return maps[params.out_map + e];
}

var<workgroup> sre: array<f32, 1024>;
var<workgroup> sim: array<f32, 1024>;

@compute @workgroup_size(256)
fn fft_mapped(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) ngs: vec3<u32>,
) {
    let n = params.n;
    let log2n = params.log2n;
    let row = wgid.y + wgid.z * ngs.y;
    if (row >= params.outer) { return; }
    let base = row * 2u * n;
    let tid = lid.x;

    var k: u32 = tid;
    loop {
        if (k >= n) { break; }
        let rev = reverseBits(k) >> (32u - log2n);
        sre[rev] = arena[params.src + at_in(base + k)];
        sim[rev] = arena[params.src + at_in(base + n + k)];
        k = k + 256u;
    }
    workgroupBarrier();

    let sign = select(-1.0, 1.0, params.inverse != 0u);
    let two_pi = 6.28318530717958647692;
    var len: u32 = 2u;
    loop {
        if (len > n) { break; }
        let h2 = len >> 1u;
        let theta_base = rlx_div_rn(sign * two_pi, f32(len));
        var b: u32 = tid;
        loop {
            if (b >= n / 2u) { break; }
            let group = b / h2;
            let k_in = b % h2;
            let i_lo = group * len + k_in;
            let i_hi = i_lo + h2;
            let theta = theta_base * f32(k_in);
            let wre = rlx_cos(theta);
            let wim = rlx_sin(theta);
            let t_re = fma(wre, sre[i_hi], -(wim * sim[i_hi]));
            let t_im = fma(wre, sim[i_hi], wim * sre[i_hi]);
            let u_re = sre[i_lo];
            let u_im = sim[i_lo];
            sre[i_lo] = u_re + t_re;
            sim[i_lo] = u_im + t_im;
            sre[i_hi] = u_re - t_re;
            sim[i_hi] = u_im - t_im;
            b = b + 256u;
        }
        workgroupBarrier();
        len = len << 1u;
    }

    k = tid;
    loop {
        if (k >= n) { break; }
        arena[params.dst + at_out(base + k)] = sre[k] * params.norm_scale;
        arena[params.dst + at_out(base + n + k)] = sim[k] * params.norm_scale;
        k = k + 256u;
    }
}
