// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Leading-axis Gathers fused with what reads them (`rlx_opt::gather_fold`;
// rlx-cuda's `gather_binary`, rlx-vulkan's `gather_fused.comp`). Parameter
// words, packed four to a vec4 in the uniform:
//   0 n_out  1 dim  2 mode  3 op  4 op2  5 s1  6 s2  7 op3  8 c_first
//   9 k (contraction length, 0: none)  10 coef offset  11 out offset
//   12-14 index offsets of A, B, C  15 split
//   16 + 17·t  table t: rows, flags (bit j: segment j negated; bit 8 + j:
//              read transposed, from a [dim, segment rows] source), ends[7],
//              offsets[8]
//   67 offset in `maps` of a map placing output element o at out + map[o]
//      (the Transpose written through), 0xFFFFFFFF for none
// A table is up to eight row segments (an axis-0 Concat read in place):
// segment j holds rows [ends[j-1], ends[j]) at offsets[j], negated when bit j
// of the mask is set; unused ends are `rows`. Ops are the IR binary opcodes
// (0 add, 1 sub, 2 mul, 3 div). Output row i, by mode:
//   0  A[ia[i]]
//   1  op(A[ia[i]], B[ib[i]])
//   2  op2(v(s1 + i), v(s2 + i)), v(r) = op(A[ia[r]], B[ib[r]])  (half-sum)
//   3  op3(v(i), C[ic[i]]), or op3(C[ic[i]], v(i)) when c_first
// With k > 0 (modes 0, 1, 3) row i is Σ_s coef[i·k + s] · value(i·k + s).
// split > 1 (with k): one workgroup per output row, `split` lanes of `dim`
// threads each summing every split-th term, reduced in workgroup memory.

struct Params {
    w: array<vec4<u32>, 17>,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>              params: Params;
@group(0) @binding(2) var<storage, read>        maps: array<u32>;

var<workgroup> red: array<f32, 256>;

fn word(i: u32) -> u32 {
    return params.w[i / 4u][i % 4u];
}

fn seg_row(t: u32, idx_f: f32, d: u32, dim: u32) -> f32 {
    let base = 16u + 17u * t;
    let rows = word(base);
    var r = u32(max(idx_f, 0.0));
    if (r >= rows) { r = rows - 1u; }
    var j = 0u;
    var lo = 0u;
    var off = word(base + 9u);
    for (var s = 0u; s < 7u; s++) {
        let e = word(base + 2u + s);
        if (r < e) { break; }
        j = s + 1u;
        lo = e;
        off = word(base + 10u + s);
    }
    let flags = word(base + 1u);
    // Read transposed (bit 8 + j): the segment's source is [dim, rows].
    var at = (r - lo) * dim + d;
    if (((flags >> (8u + j)) & 1u) != 0u) {
        let end = select(rows, word(base + 2u + j), j < 7u);
        at = d * (end - lo) + (r - lo);
    }
    let v = arena[off + at];
    if (((flags >> j) & 1u) != 0u) { return -v; }
    return v;
}

fn bin_op(op: u32, x: f32, y: f32) -> f32 {
    if (op == 0u) { return x + y; }
    if (op == 1u) { return x - y; }
    if (op == 2u) { return x * y; }
    return x / y;
}

fn at(t: u32, ix: u32, r: u32, d: u32, dim: u32) -> f32 {
    return seg_row(t, arena[ix + r], d, dim);
}

// The fused value at row r of the gathered operands (modes 0, 1, 3).
fn base_value(r: u32, d: u32, dim: u32, mode: u32) -> f32 {
    if (mode == 0u) { return at(0u, word(12u), r, d, dim); }
    let ab = bin_op(word(3u), at(0u, word(12u), r, d, dim), at(1u, word(13u), r, d, dim));
    if (mode != 3u) { return ab; }
    let c = at(2u, word(14u), r, d, dim);
    if (word(8u) != 0u) { return bin_op(word(7u), c, ab); }
    return bin_op(word(7u), ab, c);
}

@compute @workgroup_size(256)
fn gather_fused(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let n_out = word(0u);
    let dim = word(1u);
    let mode = word(2u);
    let k = word(9u);
    let split = word(15u);
    let wg = wid.x + wid.y * nwg.x;
    var o: u32;
    var d: u32;
    var i: u32;
    var lane = 0u;
    if (split > 1u) {
        i = wg;
        d = lid % dim;
        lane = lid / dim;
        o = i * dim + d;
    } else {
        o = wg * 256u + lid;
        d = o % dim;
        i = o / dim;
    }
    let live = o < n_out && lane < max(split, 1u);
    var v = 0.0;
    if (live) {
        if (mode == 2u) {
            let op = word(3u);
            let ia = word(12u);
            let ib = word(13u);
            let r1 = word(5u) + i;
            let r2 = word(6u) + i;
            let v1 = bin_op(op, at(0u, ia, r1, d, dim), at(1u, ib, r1, d, dim));
            let v2 = bin_op(op, at(0u, ia, r2, d, dim), at(1u, ib, r2, d, dim));
            v = bin_op(word(4u), v1, v2);
        } else if (k > 0u) {
            let coef = word(10u);
            let stride = max(split, 1u);
            for (var s = lane; s < k; s += stride) {
                let r = i * k + s;
                v += arena[coef + r] * base_value(r, d, dim, mode);
            }
        } else {
            v = base_value(i, d, dim, mode);
        }
    }
    if (split > 1u) {
        // Every invocation of the workgroup reaches each barrier.
        red[lid] = v;
        workgroupBarrier();
        for (var h = split / 2u; h > 0u; h >>= 1u) {
            if (lane < h && lid + h * dim < 256u) {
                red[lid] += red[lid + h * dim];
            }
            workgroupBarrier();
        }
        if (lane != 0u || !live) { return; }
        v = red[lid];
    } else if (!live) {
        return;
    }
    let map = word(67u);
    var at = o;
    if (map != 0xFFFFFFFFu) { at = maps[map + o]; }
    arena[word(11u) + at] = v;
}
