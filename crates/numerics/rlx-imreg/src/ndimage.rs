// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `scipy.ndimage` (SciPy 1.18.1) as dipy.align calls it: `gaussian_filter` on a float64
//! volume, `mode="reflect"`, `truncate=4.0`.

use crate::Shape;
use crate::vfields::Voxel;

/// `_gaussian_kernel1d(sigma, 0, radius)`: `exp(-0.5 / sigma² · x²)` over `x = -radius..=radius`,
/// normalised by its (numpy pairwise) sum.
pub fn gaussian_kernel1d(sigma: f64, radius: usize) -> Vec<f64> {
    let c = -0.5 / (sigma * sigma);
    let r = radius as i64;
    let phi: Vec<f64> = (-r..=r)
        .map(|x| rlx_libm::reference::exp(c * (x * x) as f64))
        .collect();
    let s = rlx_numpy::pairwise_sum(&phi);
    phi.iter().map(|v| v / s).collect()
}

/// `NI_ExtendLine(..., NI_EXTEND_REFLECT)`: `line` holds `before` slots, the data, then
/// `after` slots; the pads are filled as the C does (`d c b a | a b c d | d c b a`, and
/// past one reflection reading on through what it has already written).
fn extend_reflect(line: &mut [f64], before: usize, len: usize, after: usize) {
    let first = before;
    let last = before + len;
    // before the line
    let (mut src, mut dst) = (first as isize, first as isize - 1);
    let mut size_before = before;
    while size_before > 0 && src < last as isize {
        line[dst as usize] = line[src as usize];
        dst -= 1;
        src += 1;
        size_before -= 1;
    }
    src = last as isize - 1;
    while size_before > 0 {
        line[dst as usize] = line[src as usize];
        dst -= 1;
        src -= 1;
        size_before -= 1;
    }
    // after the line
    let (mut src, mut dst) = (last as isize - 1, last as isize);
    let mut size_after = after;
    while size_after > 0 && src >= first as isize {
        line[dst as usize] = line[src as usize];
        dst += 1;
        src -= 1;
        size_after -= 1;
    }
    src = first as isize;
    while size_after > 0 {
        line[dst as usize] = line[src as usize];
        dst += 1;
        src += 1;
        size_after -= 1;
    }
}

/// `correlate1d(input, weights, axis, output, mode="reflect", cval=0, origin=0)` in place on
/// a float64 volume, for an odd-length weight vector (`NI_Correlate1D`; a symmetric kernel
/// takes its folded loop).
pub fn correlate1d_reflect<T: Voxel>(data: &mut [T], shape: Shape, axis: usize, weights: &[f64]) {
    let filter_size = weights.len();
    let size1 = filter_size / 2;
    let size2 = filter_size - size1 - 1;
    let mut symmetric = 0i32;
    if filter_size & 1 == 1 {
        symmetric = 1;
        for ii in 1..=filter_size / 2 {
            if (weights[ii + size1] - weights[size1 - ii]).abs() > f64::EPSILON {
                symmetric = 0;
                break;
            }
        }
        if symmetric == 0 {
            symmetric = -1;
            for ii in 1..=filter_size / 2 {
                if (weights[size1 + ii] + weights[size1 - ii]).abs() > f64::EPSILON {
                    symmetric = 0;
                    break;
                }
            }
        }
    }
    let length = shape[axis];
    let stride: usize = shape[axis + 1..].iter().product();
    let n_lines = data.len() / length.max(1);
    let fw = |j: isize| weights[(size1 as isize + j) as usize];
    // the macOS arm64 wheel is clang-contracted; the Linux x86-64 one is an SSE2 gcc build
    // without FMA, whose loops add each product in source order
    let fused = crate::fused();
    let fma = |a: f64, b: f64, c: f64| if fused { a.mul_add(b, c) } else { a * b + c };
    // the l-th line along `axis` (C order over the other axes) starts here
    let base = |l: usize| (l / stride) * length * stride + l % stride;
    // lines are independent: filter them in parallel, then write them back
    use rayon::prelude::*;
    let src: &[T] = data;
    let lines: Vec<Vec<f64>> = (0..n_lines)
        .into_par_iter()
        .map(|l| {
            let base = base(l);
            let mut line = vec![0.0f64; size1 + length + size2];
            let mut out = vec![0.0f64; length];
            for t in 0..length {
                line[size1 + t] = src[base + t * stride].f();
            }
            extend_reflect(&mut line, size1, length, size2);
            for (ll, o) in out.iter_mut().enumerate() {
                let c = size1 + ll; // iline[0]
                let at = |j: isize| line[(c as isize + j) as usize];
                let mut acc;
                if symmetric > 0 {
                    // SciPy's arm64 build vectorises this loop when `size1 >= 10`: the first
                    // `size1 & !7` taps (outermost first) as plain 2-lane products added in
                    // order, the rest as scalar `fmadd`; a shorter kernel is all `fmadd`
                    acc = at(0) * fw(0);
                    let plain = if !fused {
                        size1
                    } else if size1 >= 10 {
                        size1 & !7
                    } else {
                        0
                    };
                    for (k, jj) in (-(size1 as isize)..0).enumerate() {
                        let pair = at(jj) + at(-jj);
                        acc = if k < plain {
                            acc + pair * fw(jj)
                        } else {
                            fma(pair, fw(jj), acc)
                        };
                    }
                } else if symmetric < 0 {
                    acc = at(0) * fw(0);
                    for jj in -(size1 as isize)..0 {
                        acc = fma(at(jj) - at(-jj), fw(jj), acc);
                    }
                } else {
                    acc = at(size2 as isize) * fw(size2 as isize);
                    for jj in -(size1 as isize)..size2 as isize {
                        acc = fma(at(jj), fw(jj), acc);
                    }
                }
                *o = acc;
            }
            out
        })
        .collect();
    for (l, out) in lines.into_iter().enumerate() {
        let base = base(l);
        for (t, v) in out.into_iter().enumerate() {
            data[base + t * stride] = T::of(v);
        }
    }
}

/// `gaussian_filter(input, sigma)` (`mode="reflect"`, `truncate=4.0`): each axis with
/// `sigma > 1e-15`, in order, through [`correlate1d_reflect`]; the output has the input's
/// type, so a float32 volume is rounded after every pass.
pub fn gaussian_filter<T: Voxel>(input: &[T], shape: Shape, sigma: [f64; 3]) -> Vec<T> {
    let mut out = input.to_vec();
    for (axis, &s) in sigma.iter().enumerate() {
        if s <= 1e-15 {
            continue;
        }
        let lw = (4.0 * s + 0.5) as usize;
        let mut w = gaussian_kernel1d(s, lw);
        w.reverse();
        correlate1d_reflect(&mut out, shape, axis, &w);
    }
    out
}
