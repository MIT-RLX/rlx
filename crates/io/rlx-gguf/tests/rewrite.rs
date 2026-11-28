// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `rewrite_gguf` keeps everything but the retyped tensors, byte for byte.

use std::collections::HashMap;

use rlx_gguf::{GgmlType, GgufFile, GgufWriter, MetaValue, quantize, rewrite_gguf};

#[test]
fn rewrite_retypes_only_the_named_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let (src_path, dst_path) = (dir.path().join("a.gguf"), dir.path().join("b.gguf"));
    let a: Vec<f32> = (0..512).map(|i| (i as f32 * 0.37).sin()).collect();
    let b: Vec<f32> = (0..256).map(|i| i as f32 * 0.01).collect();
    let mut w = GgufWriter::new().with_alignment(64);
    w.set_arch("test");
    w.set_meta("test.n", MetaValue::U32(7));
    w.add_tensor_bytes("a", vec![256, 2], GgmlType::F32, bytemuck_f32(&a))
        .unwrap();
    w.add_tensor_bytes(
        "b",
        vec![256],
        GgmlType::F16,
        quantize(&b, GgmlType::F16).unwrap(),
    )
    .unwrap();
    w.write_to_path(&src_path).unwrap();

    let src = GgufFile::from_path_mmap(&src_path).unwrap();
    let retype = HashMap::from([("a".to_string(), GgmlType::Q8_0)]);
    rewrite_gguf(&src, &dst_path, &retype, |t, dt| {
        let (v, _) = src.dequant_f32(&t.name).unwrap();
        Ok(quantize(&v, dt).unwrap())
    })
    .unwrap();

    let dst = GgufFile::from_path_mmap(&dst_path).unwrap();
    assert_eq!(dst.alignment, 64);
    assert_eq!(dst.metadata.len(), src.metadata.len());
    assert!(matches!(
        dst.metadata.get("test.n"),
        Some(MetaValue::U32(7))
    ));
    let ta = dst.get("a").unwrap();
    assert_eq!((ta.dtype, ta.shape.clone()), (GgmlType::Q8_0, vec![256, 2]));
    assert_eq!(
        dst.tensor_bytes(ta).unwrap(),
        quantize(&a, GgmlType::Q8_0).unwrap()
    );
    let (sb, db) = (src.get("b").unwrap(), dst.get("b").unwrap());
    assert_eq!(src.tensor_bytes(sb).unwrap(), dst.tensor_bytes(db).unwrap());
    assert!(
        rewrite_gguf(
            &src,
            dir.path().join("c.gguf"),
            &HashMap::from([("zz".into(), GgmlType::Q8_0)]),
            |_, _| Ok(vec![])
        )
        .is_err()
    );
}

fn bytemuck_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn deferred_tensors_write_the_same_file() {
    let a: Vec<f32> = (0..512).map(|i| (i as f32 * 0.11).cos()).collect();
    let qa = quantize(&a, GgmlType::Q4K).unwrap();
    let eager = {
        let mut w = GgufWriter::new();
        w.set_arch("test");
        w.add_tensor_bytes("a", vec![256, 2], GgmlType::Q4K, qa.clone())
            .unwrap();
        w.add_tensor_bytes(
            "b",
            vec![4],
            GgmlType::F32,
            bytemuck_f32(&[1.0, 2.0, 3.0, 4.0]),
        )
        .unwrap();
        let mut c = std::io::Cursor::new(Vec::new());
        w.write(&mut c).unwrap();
        c.into_inner()
    };
    let mut w = GgufWriter::new();
    w.set_arch("test");
    w.add_tensor_later("a", vec![256, 2], GgmlType::Q4K)
        .unwrap();
    w.add_tensor_bytes(
        "b",
        vec![4],
        GgmlType::F32,
        bytemuck_f32(&[1.0, 2.0, 3.0, 4.0]),
    )
    .unwrap();
    let mut c = std::io::Cursor::new(Vec::new());
    w.write_with(&mut c, |t| {
        assert_eq!(t.name, "a");
        Ok(quantize(&a, t.dtype).unwrap())
    })
    .unwrap();
    assert_eq!(c.into_inner(), eager);

    // No producer, or the wrong size, is an error.
    let mut c = std::io::Cursor::new(Vec::new());
    assert!(w.write(&mut c).is_err());
    let mut c = std::io::Cursor::new(Vec::new());
    assert!(w.write_with(&mut c, |_| Ok(vec![0u8; 3])).is_err());
    assert!(w.add_tensor_later("odd", vec![100], GgmlType::Q4K).is_err());
}
