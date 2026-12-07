// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! An `I8` / `U8` param cast to f32 on wgpu reads its values. The arena keeps such params
//! as raw bytes (packed for the quantized kernels); the cast used to read them as f32s.
#![cfg(feature = "gpu")]

mod common;

use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Shape};
use rlx_runtime::{Device, Session};

fn cast_param(device: Device, dtype: DType, bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len();
    let mut g = Graph::new("cast");
    let w = g.param("w", Shape::new(&[n], dtype));
    let y = g.cast(w, DType::F32);
    let x = g.input("x", Shape::new(&[n], DType::F32));
    let y = g.add(y, x);
    g.set_outputs(vec![y]);
    let mut c = Session::new(device).compile(g);
    c.set_param_typed("w", bytes, dtype);
    c.run(&[("x", &vec![0.5; n])]).remove(0)
}

#[test]
fn int8_and_uint8_params_cast_to_their_values() {
    let _gpu = common::serialize_gpu();
    if common::skip_unless(Device::Gpu) {
        return;
    }
    // Odd length: the last word is partly used.
    let q: Vec<i8> = vec![-128, -1, 0, 1, 2, 64, 127, -7, 33];
    let bytes: Vec<u8> = q.iter().map(|&v| v as u8).collect();
    let want: Vec<f32> = q.iter().map(|&v| f32::from(v) + 0.5).collect();
    assert_eq!(cast_param(Device::Gpu, DType::I8, &bytes), want);
    let want: Vec<f32> = bytes.iter().map(|&v| f32::from(v) + 0.5).collect();
    assert_eq!(cast_param(Device::Gpu, DType::U8, &bytes), want);
}
