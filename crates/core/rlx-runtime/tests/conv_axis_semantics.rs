// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `Op::Conv` means the same on every backend: `kernel_size[i]` applies to
//! spatial axis `i`, whatever the input's shape (`rlx_ir::conv_layout`).
//!
//! - A `[k, 1]` kernel over a one-row input `[N, C, 1, W]` convolves the
//!   size-1 H axis. rlx-cpu, Metal, MLX and CoreML once read that shape as a
//!   1-D conv along W, which gave a genuine conv of it (an audio fingerprinter
//!   whose mel axis had shrunk to one row) wrong answers.
//! - A graph in the legacy 1-D layout, migrated with
//!   `migrate_legacy_conv1d`, computes the 1-D conv along W it used to mean.

#![cfg(feature = "cpu")]

use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::Session;

mod common;

struct Conv {
    n: usize,
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    k: [usize; 2],
    stride: [usize; 2],
    pad: [usize; 2],
    dil: [usize; 2],
    groups: usize,
}

impl Conv {
    fn out(&self) -> [usize; 2] {
        let o = |i: usize, len: usize| {
            (len + 2 * self.pad[i] - self.dil[i] * (self.k[i] - 1) - 1) / self.stride[i] + 1
        };
        [o(0, self.h), o(1, self.w)]
    }

    /// Direct NCHW conv on the host: the meaning of `Op::Conv`.
    fn reference(&self, x: &[f32], wt: &[f32]) -> Vec<f32> {
        let [oh, ow] = self.out();
        let (cig, cog) = (self.c_in / self.groups, self.c_out / self.groups);
        let mut y = vec![0f32; self.n * self.c_out * oh * ow];
        for n in 0..self.n {
            for o in 0..self.c_out {
                let g = o / cog;
                for yy in 0..oh {
                    for xx in 0..ow {
                        let mut s = 0f32;
                        for ci in 0..cig {
                            let c = g * cig + ci;
                            for ky in 0..self.k[0] {
                                for kx in 0..self.k[1] {
                                    let iy = (yy * self.stride[0] + ky * self.dil[0]) as isize
                                        - self.pad[0] as isize;
                                    let ix = (xx * self.stride[1] + kx * self.dil[1]) as isize
                                        - self.pad[1] as isize;
                                    if iy < 0
                                        || ix < 0
                                        || iy as usize >= self.h
                                        || ix as usize >= self.w
                                    {
                                        continue;
                                    }
                                    s += x[((n * self.c_in + c) * self.h + iy as usize) * self.w
                                        + ix as usize]
                                        * wt[((o * cig + ci) * self.k[0] + ky) * self.k[1] + kx];
                                }
                            }
                        }
                        y[((n * self.c_out + o) * oh + yy) * ow + xx] = s;
                    }
                }
            }
        }
        y
    }

    fn graph(
        &self,
        kernel: [usize; 2],
        stride: [usize; 2],
        pad: [usize; 2],
        dil: [usize; 2],
        w_shape: [usize; 4],
        out: [usize; 2],
    ) -> Graph {
        let mut g = Graph::new("conv");
        let x = g.input(
            "x",
            Shape::new(&[self.n, self.c_in, self.h, self.w], DType::F32),
        );
        let w = g.param("w".to_string(), Shape::new(&w_shape, DType::F32));
        let y = g.add_node(
            Op::Conv {
                kernel_size: kernel.to_vec(),
                stride: stride.to_vec(),
                padding: pad.to_vec(),
                dilation: dil.to_vec(),
                groups: self.groups,
            },
            vec![x, w],
            Shape::new(&[self.n, self.c_out, out[0], out[1]], DType::F32),
        );
        g.set_outputs(vec![y]);
        g
    }
}

fn data(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn run_everywhere(
    g: &Graph,
    x: &[f32],
    w: &[f32],
    want: &[f32],
    label: &str,
    failed: &mut Vec<String>,
) {
    for dev in rlx_runtime::available_devices() {
        let mut c = Session::new(dev).compile(g.clone());
        c.set_param("w", w);
        let got = c.run(&[("x", x)]).pop().unwrap();
        let d = if got.len() == want.len() {
            got.iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
        } else {
            f32::INFINITY
        };
        // f32 sums of at most 2·5 products; fp16 backends (ANE) would need more.
        if d.is_nan() || d >= 1e-4 {
            eprintln!(
                "{dev:?} {label}: max |diff| {d:e} ({} vs {} values)",
                got.len(),
                want.len()
            );
            failed.push(format!("{dev:?} {label}"));
        }
    }
}

#[test]
fn one_row_input_with_a_k_by_1_kernel_convolves_h() {
    let _gpu = common::serialize_gpu();
    let mut failed = Vec::new();
    for (k, pad, groups) in [(3, 1, 1), (5, 2, 4)] {
        let c = Conv {
            n: 1,
            c_in: 4,
            c_out: 4,
            h: 1,
            w: 37,
            k: [k, 1],
            stride: [1, 1],
            pad: [pad, 0],
            dil: [1, 1],
            groups,
        };
        let x = data(c.c_in * c.w, 1);
        let wt = data(c.c_out * (c.c_in / groups) * k, 2);
        let want = c.reference(&x, &wt);
        let g = c.graph(
            c.k,
            c.stride,
            c.pad,
            c.dil,
            [c.c_out, c.c_in / groups, k, 1],
            c.out(),
        );
        run_everywhere(
            &g,
            &x,
            &wt,
            &want,
            &format!("[1,4,1,37] kernel [{k},1] groups {groups}"),
            &mut failed,
        );
    }
    assert!(failed.is_empty(), "one-row 2-D conv wrong on {failed:?}");
}

#[test]
fn migrated_legacy_layout_is_a_conv_along_w() {
    let _gpu = common::serialize_gpu();
    let mut failed = Vec::new();
    for (k, stride, pad, dil, groups) in [(3, 1, 1, 1, 1), (5, 2, 2, 3, 1), (3, 1, 1, 1, 4)] {
        // What the legacy layout meant: a 1-D conv along W with the index-0
        // params — i.e. this plain conv with them moved to index 1.
        let meant = Conv {
            n: 2,
            c_in: 4,
            c_out: 4,
            h: 1,
            w: 41,
            k: [1, k],
            stride: [1, stride],
            pad: [0, pad],
            dil: [1, dil],
            groups,
        };
        let x = data(meant.n * meant.c_in * meant.w, 3);
        let wt = data(meant.c_out * (meant.c_in / groups) * k, 4);
        let want = meant.reference(&x, &wt);
        // The legacy spelling of it.
        let mut g = meant.graph(
            [k, 1],
            [stride, 1],
            [pad, 0],
            [dil, 1],
            [meant.c_out, meant.c_in / groups, k, 1],
            meant.out(),
        );
        assert_eq!(
            rlx_ir::conv_layout::migrate_legacy_conv1d(&mut g).unwrap(),
            1
        );
        run_everywhere(
            &g,
            &x,
            &wt,
            &want,
            &format!("legacy k {k} s {stride} p {pad} d {dil} g {groups}"),
            &mut failed,
        );
    }
    assert!(
        failed.is_empty(),
        "migrated legacy conv wrong on {failed:?}"
    );
}
