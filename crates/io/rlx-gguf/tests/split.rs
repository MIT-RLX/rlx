// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `GgufFile::from_split_paths` maps each part rather than reading and copying
//! them all into one buffer. Whatever the backing, a tensor read through the
//! merged file must be the bytes its own part holds, with the parts' data
//! segments placed at unaligned positions in the merged offset space.

use rlx_gguf::{GgmlType, GgufFile, GgufWriter, MetaValue};

/// `(name, f32 values)` per part. Odd lengths so no segment ends aligned.
fn parts() -> Vec<Vec<(&'static str, Vec<f32>)>> {
    let vals = |n: usize, k: f32| (0..n).map(|i| i as f32 * k - 3.0).collect::<Vec<_>>();
    vec![
        vec![("a", vals(37, 0.5)), ("b", vals(5, -1.25))],
        vec![("c", vals(101, 0.125))],
        vec![("d", vals(3, 7.0)), ("e", vals(64, 0.01))],
    ]
}

fn write_parts(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let parts = parts();
    let count = parts.len();
    parts
        .into_iter()
        .enumerate()
        .map(|(i, tensors)| {
            let mut w = GgufWriter::new();
            w.set_arch("llama");
            w.set_meta("split.no", MetaValue::U16(i as u16));
            w.set_meta("split.count", MetaValue::U16(count as u16));
            for (name, v) in tensors {
                let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                w.add_tensor_bytes(name, vec![v.len()], GgmlType::F32, bytes)
                    .unwrap();
            }
            let path = dir.join(format!("m-{:05}-of-{count:05}.gguf", i + 1));
            w.write_to_path(&path).unwrap();
            path
        })
        .collect()
}

#[test]
fn merged_tensors_are_each_parts_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_parts(dir.path());
    let merged = GgufFile::from_split_paths(&paths).unwrap();

    assert_eq!(merged.tensors.len(), 5);
    assert_eq!(
        merged
            .metadata
            .get("split.count")
            .and_then(MetaValue::as_u32),
        Some(1)
    );
    assert!(!merged.metadata.contains_key("split.no"));

    for (path, tensors) in paths.iter().zip(parts()) {
        let own = GgufFile::from_path(path).unwrap();
        for (name, values) in tensors {
            let (m, o) = (merged.get(name).unwrap(), own.get(name).unwrap());
            assert_eq!(
                merged.tensor_bytes(m).unwrap(),
                own.tensor_bytes(o).unwrap(),
                "{name}: bytes"
            );
            let (deq, shape) = merged.dequant_f32(name).unwrap();
            assert_eq!(shape, vec![values.len()]);
            assert_eq!(deq, values, "{name}: values");
        }
    }
}

/// The parts' data segments must not overlap in the merged offset space.
#[test]
fn rebased_offsets_do_not_overlap() {
    let dir = tempfile::tempdir().unwrap();
    let merged = GgufFile::from_split_paths(&write_parts(dir.path())).unwrap();
    let mut spans: Vec<(u64, u64)> = merged
        .tensors
        .values()
        .map(|t| (t.offset, t.offset + 4 * t.n_elements() as u64))
        .collect();
    spans.sort();
    for w in spans.windows(2) {
        assert!(w[0].1 <= w[1].0, "{:?} overlaps {:?}", w[0], w[1]);
    }
}
