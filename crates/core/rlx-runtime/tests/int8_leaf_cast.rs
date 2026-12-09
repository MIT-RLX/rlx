// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An I8/U8 param or input read through a `Cast` to F32 gives its integer
//! values on every backend. Vulkan stores I8/U8 leaves as packed codes for its
//! quantized kernels, while a `Cast` there is a copy of f32 lanes, so the cast
//! read four code bytes as one float (`-109` came back as `-3.7e-24`) — what
//! `LowerDynQuantMatMul`'s `Cast(w, F32)` hit.

mod common;

use rlx_ir::{DType, Graph, Op, Shape};
use rlx_runtime::{Device, Session};

const N: usize = 37;

fn graph(dtype: DType, as_param: bool) -> Graph {
    let mut g = Graph::new("int_leaf_cast");
    let shape = Shape::new(&[N], dtype);
    let x = if as_param {
        g.param("x", shape)
    } else {
        g.input("x", shape)
    };
    let y = g.add_node(
        Op::Cast { to: DType::F32 },
        vec![x],
        Shape::new(&[N], DType::F32),
    );
    g.set_outputs(vec![y]);
    g
}

#[test]
fn int_leaves_cast_to_their_values() {
    let _gpu = common::serialize_gpu();
    let mut failed = vec![];
    for dtype in [DType::I8, DType::U8] {
        let bytes: Vec<u8> = (0..N).map(|i| (i * 7 + 156) as u8).collect();
        let want: Vec<f32> = bytes
            .iter()
            .map(|&b| {
                if dtype == DType::I8 {
                    b as i8 as f32
                } else {
                    b as f32
                }
            })
            .collect();
        for as_param in [true, false] {
            for dev in rlx_runtime::available_devices() {
                if dev == Device::Xdna {
                    continue;
                }
                let mut c = Session::new(dev).compile(graph(dtype, as_param));
                let got = if as_param {
                    c.set_param_typed("x", &bytes, dtype);
                    c.run(&[]).remove(0)
                } else {
                    let out = c.run_typed(&[("x", &bytes, dtype)]).remove(0).0;
                    rlx_ir::bytes::decode_le_vec::<f32>(&out)
                };
                if got != want {
                    let leaf = if as_param { "param" } else { "input" };
                    failed.push(format!("{dev:?} {dtype:?} {leaf}: {:?}", &got[..4]));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}
