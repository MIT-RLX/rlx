// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Numeric `Op::Cast` on the f32-uniform arena. Every tensor is stored as
// f32, so a cast is a per-element re-encode of the already-f32 value:
//
//   mode 0 = identity      — int→float / float→float / same-kind / Bool→num.
//                            The stored f32 already holds the correct value.
//   mode 1 = float → int   — truncate toward zero, then SATURATE to
//                            [lo, hi] (the destination int range). NaN → 0.
//                            Matches rlx-cpu (`x as iN`, which saturates).
//                            The int-valued result is stored back as f32.
//   mode 2 = → Bool        — store `1.0` when `value != 0`, else `0.0`.
//   mode 3 = packed i8 → f32 — the input is an I8 param stored as raw bytes (the
//                            arena keeps int8 params packed for the quantized
//                            kernels): byte `i` of the words at `in_off`,
//                            sign-extended.
//   mode 4 = packed u8 → f32 — the same, zero-extended.
//
// lo_bits / hi_bits carry the f32 clamp bounds for mode 1 (bit-reinterpreted
// so the host can pass exact endpoints such as i32::MIN).

struct Params {
    n: u32,
    in_off: u32,
    out_off: u32,
    mode: u32,
    lo_bits: u32,
    hi_bits: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform>              params: Params;

@compute @workgroup_size(64)
fn cast_main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ngs: vec3<u32>) {
    let i = gid.x + gid.y * ngs.x * 64u;
    if (i >= params.n) { return; }
    if (params.mode >= 3u) {
        let word = bitcast<u32>(arena[params.in_off + i / 4u]);
        let b = (word >> ((i % 4u) * 8u)) & 0xffu;
        var v: f32 = f32(b);
        if (params.mode == 3u) {
            v = f32(bitcast<i32>(b << 24u) >> 24u);
        }
        arena[params.out_off + i] = v;
        return;
    }
    let x = arena[params.in_off + i];
    var y: f32 = x;
    if (params.mode == 1u) {
        let lo = bitcast<f32>(params.lo_bits);
        let hi = bitcast<f32>(params.hi_bits);
        let t = clamp(trunc(x), lo, hi);
        y = select(t, 0.0, x != x); // NaN → 0
    } else if (params.mode == 2u) {
        y = select(0.0, 1.0, x != 0.0);
    }
    arena[params.out_off + i] = y;
}
