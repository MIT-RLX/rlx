// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

// Concat along an axis. Caller emits one `concat` dispatch per input
// tensor — same convention rlx-wgpu uses. Each dispatch copies
// `total = outer * axis_in_size * inner` elements into the output
// at output-axis offset `start`.

extern "C" __global__ void concat(
    float* arena,
    unsigned int total,
    unsigned int outer,
    unsigned int inner,
    unsigned int axis_in_size,
    unsigned int axis_out_size,
    unsigned int start,
    unsigned int in_off,
    unsigned int out_off
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int in_innermost = i % inner;
    unsigned int q1 = i / inner;
    unsigned int axis_idx = q1 % axis_in_size;
    unsigned int outer_idx = q1 / axis_in_size;
    unsigned int dst_axis = start + axis_idx;
    unsigned int dst = (outer_idx * axis_out_size + dst_axis) * inner + in_innermost;
    arena[out_off + dst] = arena[in_off + i];
}

// Up to four consecutive inputs of one concat in a single dispatch. The
// group covers output-axis positions [start, start + span); input j holds
// group positions [e_{j-1}, e_j) (e_{-1} = 0, the last one ends at `span`;
// unused ends are `span`). `total = outer * span * inner`. Bit j of
// `neg_mask` negates input j (a folded `Neg`, e.g. rotate-half's `-x2`).
extern "C" __global__ void concat_group(
    float* arena,
    unsigned int total,
    unsigned int inner,
    unsigned int span,
    unsigned int axis_out_size,
    unsigned int start,
    unsigned int e0,
    unsigned int e1,
    unsigned int e2,
    unsigned int off0,
    unsigned int off1,
    unsigned int off2,
    unsigned int off3,
    unsigned int out_off,
    unsigned int neg_mask
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    unsigned int in_innermost = i % inner;
    unsigned int q = i / inner;
    unsigned int a = q % span;
    unsigned int outer_idx = q / span;
    unsigned int j = (a >= e0) + (a >= e1) + (a >= e2);
    unsigned int lo = j == 0 ? 0 : j == 1 ? e0 : j == 2 ? e1 : e2;
    unsigned int hi = j == 0 ? e0 : j == 1 ? e1 : j == 2 ? e2 : span;
    unsigned int off = j == 0 ? off0 : j == 1 ? off1 : j == 2 ? off2 : off3;
    unsigned int src = (outer_idx * (hi - lo) + (a - lo)) * inner + in_innermost;
    unsigned int dst = (outer_idx * axis_out_size + start + a) * inner + in_innermost;
    float v = arena[off + src];
    arena[out_off + dst] = (neg_mask >> j) & 1u ? -v : v;
}
