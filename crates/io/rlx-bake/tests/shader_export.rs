// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `rlx-bake shader`: a baked `*.rlx` becomes a WGSL module, its manifest
//! and its weights — through the binary, as a user runs it.

use rlx_bake::{BakeOptions, bake, write_rlx};
use rlx_ir::op::{Activation, BinaryOp};
use rlx_ir::{DType, Graph, Shape};
use std::collections::HashMap;
use std::process::Command;

fn net() -> (Graph, HashMap<String, Vec<f32>>) {
    let f = |d: &[usize]| Shape::new(d, DType::F32);
    let mut g = Graph::new("tiny_conv");
    let x = g.input("x", f(&[1, 3, 8, 8]));
    let w = g.param("w", f(&[4, 3, 3, 3]));
    let b = g.param("b", f(&[1, 4, 1, 1]));
    let c = g.conv2d(x, w, [3, 3], [1, 1], [1, 1], [1, 1], 1);
    let y = g.binary(BinaryOp::Add, c, b, f(&[1, 4, 8, 8]));
    let y = g.activation(Activation::Relu, y, f(&[1, 4, 8, 8]));
    g.set_outputs(vec![y]);
    let mut weights = HashMap::new();
    weights.insert(
        "w".into(),
        (0..108).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect(),
    );
    weights.insert("b".into(), vec![0.1, -0.2, 0.3, 0.0]);
    (g, weights)
}

#[test]
fn a_baked_network_exports_as_a_shader() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rlx_bake_shader");
    std::fs::create_dir_all(&dir).unwrap();
    let (g, weights) = net();
    let (file, _) = bake(&g, &weights, &BakeOptions::default());
    let rlx = dir.join("tiny.rlx");
    write_rlx(&rlx, &file).unwrap();

    let prefix = dir.join("tiny");
    let out = Command::new(env!("CARGO_BIN_EXE_rlx-bake"))
        .args([
            "shader",
            rlx.to_str().unwrap(),
            "-o",
            prefix.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let wgsl = std::fs::read_to_string(dir.join("tiny.wgsl")).unwrap();
    let manifest = std::fs::read_to_string(dir.join("tiny.json")).unwrap();
    let weight_bytes = std::fs::read(dir.join("tiny.weights")).unwrap();
    // Every weight the network has, and nothing else, as f32.
    assert_eq!(weight_bytes.len(), (108 + 4) * 4);
    assert!(
        manifest.contains("\"name\":\"x\"") && manifest.contains("\"shape\":[1, 4, 8, 8]"),
        "{manifest}"
    );
    // Each pass the manifest names is an entry point in the module.
    let entries: Vec<&str> = manifest
        .split("\"entry\":\"")
        .skip(1)
        .map(|s| s.split('"').next().unwrap())
        .collect();
    assert!(!entries.is_empty());
    for e in entries {
        assert!(wgsl.contains(&format!("fn {e}(")), "{e} in the module");
    }

    // Inline: one self-contained file, no weights file beside it.
    let inline = dir.join("inline");
    let out = Command::new(env!("CARGO_BIN_EXE_rlx-bake"))
        .args([
            "shader",
            rlx.to_str().unwrap(),
            "-o",
            inline.to_str().unwrap(),
            "--inline",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        std::fs::read_to_string(dir.join("inline.wgsl"))
            .unwrap()
            .contains("const rlx_weights")
    );
    assert!(!dir.join("inline.weights").exists());
}
