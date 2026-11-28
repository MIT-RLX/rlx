// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sections appended to a real flat package: the package reads exactly as
//! before (graph, every tensor tier, sidecars — what a reader that knows
//! nothing of sections sees), the sections read through
//! `Package::sections`, and compaction leaves both whole.

#![cfg(feature = "write")]
use rlx_ir::op::BinaryOp;
use rlx_ir::{DType, Graph, Shape};
use rlx_pkg::{
    ContainerKind, FLAG_SECTIONS, Package, PackedWeight, SectionCodec, SectionWrite, StorageTier,
    TableWrite, WriteOptions, append_sections, compact_sections, write_package,
};

fn graph() -> Graph {
    let s = Shape::new(&[4], DType::F32);
    let mut g = Graph::new("sections");
    let x = g.input("x", s.clone());
    let w = g.param("w", s.clone());
    let y = g.binary(BinaryOp::Mul, x, w, s);
    g.set_outputs(vec![y]);
    g
}

fn weight(name: &str, data: Vec<u8>, tier: StorageTier) -> PackedWeight {
    PackedWeight {
        name: name.into(),
        shape: vec![data.len()],
        scheme: "f32".into(),
        layout: "row_major".into(),
        data,
        rank: None,
        tier,
    }
}

/// What a package reads as, through the API every reader already uses.
fn contents(p: &Package) -> (Vec<u8>, Vec<u8>, Vec<u8>, String) {
    (
        p.tensor_bytes("w").unwrap(),
        p.tensor_bytes("warm").unwrap(),
        p.sidecar("notes").unwrap(),
        format!("{:?}", p.graph().unwrap()),
    )
}

#[test]
fn a_flat_package_grows_sections_and_reads_as_before() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.rlxp");
    let hot: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let warm: Vec<u8> = (0..48 * 1024).map(|i| (i % 13) as u8).collect();
    let mut opts = WriteOptions {
        container: ContainerKind::Flat,
        warm_block_size: 16 * 1024,
        ..WriteOptions::default()
    };
    opts.sidecars
        .push(("notes".into(), "text/plain".into(), b"card".to_vec()));
    write_package(
        &path,
        &graph(),
        &[
            weight("w", hot.clone(), StorageTier::Hot),
            weight("warm", warm, StorageTier::Warm),
        ],
        &opts,
    )
    .unwrap();
    let before = contents(&Package::open(&path).unwrap());
    let original = std::fs::read(&path).unwrap();
    assert!(Package::open(&path).unwrap().sections().unwrap().is_none());

    let emb: Vec<u8> = (0..1024u32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let table = TableWrite::new("suite")
        .text("query", &["convert 5 km to mi", "convert 3 m to km"])
        .unwrap()
        .column(
            "expected",
            "f32",
            [8.04672f32, 0.003]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        )
        .unwrap();
    let mut writes = vec![
        SectionWrite::array("arc/keys", "f32", vec![256, 4], emb.clone())
            .unwrap()
            .align(16 * 1024)
            .group("arc"),
        SectionWrite::index("arc/index", "application/x-rlx-vector-index", vec![9; 4000])
            .codec(SectionCodec::Lz4)
            .group("arc"),
        SectionWrite::state("decode/kv", vec![1; 64 * 1024]).codec(SectionCodec::Lz4Blocks),
    ];
    writes.extend(table.into_sections().unwrap());
    append_sections(&path, &writes).unwrap();
    append_sections(
        &path,
        &[SectionWrite::state("decode/kv", vec![2; 64 * 1024]).codec(SectionCodec::Lz4Blocks)],
    )
    .unwrap();

    // The package's own bytes are untouched but for the header flag.
    let grown = std::fs::read(&path).unwrap();
    assert_eq!(grown[..12], original[..12]);
    let flags = u32::from_le_bytes(grown[12..16].try_into().unwrap());
    assert_eq!(
        flags & FLAG_SECTIONS,
        FLAG_SECTIONS,
        "the header says sections follow"
    );
    assert_eq!(grown[16..original.len()], original[16..]);
    // And reads exactly as before, from disk and from bytes.
    let p = Package::open(&path).unwrap();
    assert_eq!(contents(&p), before);
    assert_eq!(contents(&Package::from_bytes(grown).unwrap()), before);
    assert_eq!(p.tensor_mmap("w").unwrap(), &hot[..]);

    let s = p.sections().unwrap().unwrap();
    assert_eq!(s.generation(), 2);
    let keys = s.get("arc/keys").unwrap().unwrap();
    assert_eq!(keys.offset % (16 * 1024), 0, "16 KiB-aligned in the file");
    let k = s.array::<f32>("arc/keys").unwrap();
    assert!(matches!(k, std::borrow::Cow::Borrowed(_)));
    assert_eq!(k[1023], 1023.0);
    assert_eq!(s.read("arc/index").unwrap().len(), 4000);
    assert_eq!(s.read("decode/kv").unwrap()[0], 2);
    let t = s.table("suite").unwrap();
    assert_eq!(
        t.text("query").unwrap().get(1).unwrap(),
        "convert 3 m to km"
    );
    assert_eq!(t.column::<f32>("expected").unwrap()[0], 8.04672);
    assert_eq!(s.prefetch(Some("arc")).unwrap(), 2);
    s.verify().unwrap();
    drop(s);
    drop(p);

    let c = compact_sections(&path).unwrap();
    assert!(c.bytes_after < c.bytes_before);
    let p = Package::open(&path).unwrap();
    assert_eq!(contents(&p), before);
    let s = p.sections().unwrap().unwrap();
    assert_eq!(s.read("decode/kv").unwrap()[0], 2);
    assert_eq!(s.get("arc/keys").unwrap().unwrap().offset % (16 * 1024), 0);
    // arc/keys, arc/index, decode/kv, the table and its three column sections.
    assert_eq!(s.names().unwrap().len(), 7, "{:?}", s.names().unwrap());
    s.verify().unwrap();
}

/// Read speed per codec and open/lookup cost at 100k sections. Ignored:
/// `cargo test -p rlx-pkg --release --test sections -- --ignored --nocapture`
/// (after `just throttle`).
#[test]
#[ignore]
fn section_read_throughput() {
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("speed.rlxs");
    // f16-like weights: noisy low bits, structured high bits.
    let mut x = 0x9E37_79B9u32;
    let raw: Vec<u8> = (0..64 << 20)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if i % 2 == 0 {
                x as u8
            } else {
                0x3C | (x as u8 & 1)
            }
        })
        .collect();
    let codecs = [
        SectionCodec::None,
        SectionCodec::Lz4,
        SectionCodec::Lz4Blocks,
        SectionCodec::Zstd,
        SectionCodec::ZstdBlocks,
    ];
    let writes: Vec<SectionWrite> = codecs
        .iter()
        .map(|&c| SectionWrite::state(format!("{c:?}"), raw.clone()).codec(c))
        .collect();
    append_sections(&path, &writes).unwrap();
    let f = rlx_pkg::SectionFile::open(&path).unwrap();
    let s = f.sections().unwrap().unwrap();
    let mb = raw.len() as f64 / (1 << 20) as f64;
    for c in codecs {
        let sec = s.get(&format!("{c:?}")).unwrap().unwrap();
        let t = Instant::now();
        let mut sum = 0u64;
        for _ in 0..3 {
            let b = s.bytes(&sec).unwrap();
            sum += b[b.len() / 2] as u64;
        }
        let secs = t.elapsed().as_secs_f64() / 3.0;
        println!(
            "{c:?} (stored {:?}): ratio {:.2}, read {:.0} MiB/s ({sum})",
            sec.codec,
            raw.len() as f64 / sec.length as f64,
            mb / secs.max(1e-9)
        );
    }
    let many = dir.path().join("many.rlxs");
    let writes: Vec<SectionWrite> = (0..100_000u32)
        .map(|i| SectionWrite::state(format!("k{i:06}"), i.to_le_bytes().to_vec()).no_checksum())
        .collect();
    append_sections(&many, &writes).unwrap();
    let t = Instant::now();
    let f = rlx_pkg::SectionFile::open(&many).unwrap();
    let s = f.sections().unwrap().unwrap();
    let open = t.elapsed();
    let t = Instant::now();
    for i in (0..100_000u32).step_by(97) {
        assert!(s.get(&format!("k{i:06}")).unwrap().is_some());
    }
    let per = t.elapsed() / (100_000 / 97 + 1);
    println!("100k sections: open {open:?}, lookup {per:?}");
}

/// Directory and ZIP packages keep sections in a section file (inside the
/// directory; beside the ZIP, whose own bytes stay as they were), and
/// `Package::sections` reads them all the same.
#[test]
fn directory_and_zip_packages_keep_sections_beside_them() {
    let dir = tempfile::tempdir().unwrap();
    let hot: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    for (container, name, file) in [
        (ContainerKind::Zip, "p.zip", "p.zip.rlxs"),
        (ContainerKind::Dir, "p.dir", "p.dir/sections.rlxs"),
    ] {
        let path = dir.path().join(name);
        let opts = WriteOptions {
            container,
            ..WriteOptions::default()
        };
        write_package(
            &path,
            &graph(),
            &[weight("w", hot.clone(), StorageTier::Hot)],
            &opts,
        )
        .unwrap();
        assert_eq!(
            rlx_pkg::section_target(&path),
            dir.path().join(file),
            "{name}"
        );
        let zip_before = path.is_file().then(|| std::fs::read(&path).unwrap());
        assert!(Package::open(&path).unwrap().sections().unwrap().is_none());
        append_sections(&path, &[SectionWrite::state("s", vec![5; 300])]).unwrap();
        append_sections(&path, &[SectionWrite::state("s", vec![6; 300])]).unwrap();
        if let Some(before) = zip_before {
            assert_eq!(
                std::fs::read(&path).unwrap(),
                before,
                "the ZIP is untouched"
            );
        }
        let p = Package::open(&path).unwrap();
        assert_eq!(p.tensor_bytes("w").unwrap(), hot, "{name}");
        let s = p.sections().unwrap().unwrap();
        assert_eq!(s.read("s").unwrap()[0], 6, "{name}");
        drop(s);
        drop(p);
        compact_sections(&path).unwrap();
        let p = Package::open(&path).unwrap();
        assert_eq!(p.sections().unwrap().unwrap().generation(), 2, "{name}");
    }
}

/// A part behind a URL, fetched by range: a local HTTP server stands for
/// the remote host, serving only the bytes each Range asks for.
#[cfg(feature = "remote")]
#[test]
fn http_parts_are_fetched_by_range() {
    use std::io::{BufRead, BufReader, Write};
    let body: Vec<u8> = (0..20_000u32).map(|i| (i * 31 % 253) as u8).collect();
    let coded = {
        let mut b = vec![0u8; 777];
        b.extend_from_slice(&body);
        b
    };
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let served = coded.clone();
    let ranges = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = ranges.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut range = None;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(r) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                    let (a, b) = r.trim().split_once('-').unwrap();
                    range = Some((a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()));
                }
            }
            let (a, b) = range.expect("a Range request");
            seen.lock().unwrap().push((a, b));
            let part = &served[a..=b.min(served.len() - 1)];
            let mut out = stream;
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {a}-{b}/{}\r\nConnection: close\r\n\r\n",
                part.len(),
                served.len()
            );
            out.write_all(head.as_bytes()).unwrap();
            out.write_all(part).unwrap();
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("remote.rlxs");
    let url = format!("http://{addr}/weights.bin");
    append_sections(
        &path,
        &[SectionWrite::external(
            "remote/w",
            rlx_pkg::SectionKind::Array,
            rlx_pkg::ExternalPart {
                uri: url.clone(),
                offset: 777,
                length: body.len() as u64,
                raw_length: None,
                checksum: Some(xxhash_rust::xxh3::xxh3_64(&body)),
            },
        )],
    )
    .unwrap();
    let f = rlx_pkg::SectionFile::open(&path).unwrap();
    let s = f.sections().unwrap().unwrap();
    assert_eq!(&s.read("remote/w").unwrap()[..], &body[..]);
    assert_eq!(s.verify().unwrap(), 1);
    let asked = ranges.lock().unwrap().clone();
    assert_eq!(
        asked[0],
        (777, 777 + body.len() - 1),
        "only the part's bytes"
    );
}

/// `rlx-pkg sections …`: add, list, get, remove, verify, compact.
#[cfg(feature = "convert")]
#[test]
fn the_cli_manages_sections() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("c.rlxs");
    let data = dir.path().join("in.bin");
    std::fs::write(
        &data,
        (0..4096u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let run = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_rlx-pkg"))
            .arg("sections")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    let p = pkg.to_str().unwrap();
    let d = data.to_str().unwrap();
    run(&[
        "add", p, "emb", d, "--kind", "array", "--dtype", "f32", "--shape", "64,64", "--align",
        "4096", "--group", "arc",
    ]);
    run(&["add", p, "notes", d, "--codec", "zstd-blocks"]);
    let list = run(&["list", p]);
    assert!(
        list.contains("emb") && list.contains("f32[64, 64]") && list.contains("[arc]"),
        "{list}"
    );
    assert!(list.contains("ZstdBlocks"), "{list}");
    let got = dir.path().join("out.bin");
    run(&["get", p, "notes", "-o", got.to_str().unwrap()]);
    assert_eq!(std::fs::read(&got).unwrap(), std::fs::read(&data).unwrap());
    run(&["rm", p, "notes"]);
    assert!(!run(&["list", p]).contains("notes"));
    assert!(run(&["verify", p]).contains("sections 1 checked"));
    // Versioning: tag, history, release, lineage, rollback.
    assert!(run(&["tag", p, "base", "-m", "first emb"]).contains("as base"));
    run(&["add", p, "emb2", d]);
    let history = run(&["history", p]);
    assert!(history.contains("[tag base]"), "{history}");
    assert!(run(&["tags", p]).contains("first emb"));
    let release = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_rlx-pkg"))
            .arg("release")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    assert!(release(&["create", p, "1.0.0", "-m", "first"]).contains("released 1.0.0"));
    assert!(release(&["list", p]).contains("1.0.0"));
    assert!(release(&["verify", p, "1.0.0"]).contains("ok: release 1.0.0 (2 sections)"));
    assert!(run(&["lineage", p, "notes"]).contains("Tombstone"));
    assert!(run(&["rollback", p, "base"]).contains("rolled back"));
    assert!(!run(&["list", p]).contains("emb2"));
    assert!(
        release(&["verify", p, "1.0.0"]).contains("ok"),
        "a release survives rollback"
    );
    let c = run(&["compact", p]);
    assert!(c.contains("1 live"), "{c}");
    if cfg!(feature = "keygen") {
        let key = dir.path().join("release.key");
        let k = key.to_str().unwrap();
        let pk = release(&["keygen", "-o", k]).trim().to_string();
        assert_eq!(pk.len(), 64, "{pk}");
        assert_eq!(release(&["public-key", "--key-file", k]).trim(), pk);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&key).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "the key file is owner-only");
        }
        assert!(release(&["create", p, "1.1.0", "--key-file", k]).contains("signed by"));
        assert!(
            release(&["verify", p, "1.1.0", "--public-key", &pk]).contains("signature verified")
        );
    }
    let format = std::process::Command::new(env!("CARGO_BIN_EXE_rlx-pkg"))
        .arg("format")
        .output()
        .unwrap();
    let format = String::from_utf8(format.stdout).unwrap();
    assert!(
        format.contains("revision 3") && format.contains("section_lz4"),
        "{format}"
    );
}

mod versioning {
    use rlx_pkg::{
        FORMAT_REVISION, SectionFile, SectionKind, SectionWrite, append_sections, compact_sections,
        create_release, rollback_sections, tag_sections, untag_sections, verify_release,
    };

    fn sections_of(path: &std::path::Path, f: impl FnOnce(&rlx_pkg::Sections<'_>)) {
        let file = SectionFile::open(path).unwrap();
        f(&file.sections().unwrap().unwrap());
    }

    /// Each write of a name is its next version with its parent; a
    /// compare-and-swap write fails, writing nothing, once another writer
    /// has moved the section on.
    #[test]
    fn sections_carry_versions_lineage_and_compare_and_swap() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.rlxs");
        append_sections(&path, &[SectionWrite::state("kv", vec![1])]).unwrap();
        append_sections(
            &path,
            &[SectionWrite::state("kv", vec![2]).expect_version(1)],
        )
        .unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let e = append_sections(
            &path,
            &[SectionWrite::state("kv", vec![9]).expect_version(1)],
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("at version 2, not 1"), "{e}");
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            size,
            "nothing written"
        );
        append_sections(&path, &[SectionWrite::tombstone("kv")]).unwrap();
        append_sections(
            &path,
            &[SectionWrite::state("kv", vec![3]).expect_version(0)],
        )
        .unwrap();
        sections_of(&path, |s| {
            let kv = s.get("kv").unwrap().unwrap();
            assert_eq!(kv.version, 4);
            let parent = kv.info.parent.clone().unwrap();
            assert_eq!((parent.generation, parent.version), (3, 3));
            let lineage: Vec<(u32, SectionKind)> = s
                .lineage("kv")
                .unwrap()
                .iter()
                .map(|r| (r.version, r.kind))
                .collect();
            assert_eq!(
                lineage,
                [
                    (4, SectionKind::State),
                    (3, SectionKind::Tombstone),
                    (2, SectionKind::State),
                    (1, SectionKind::State),
                ]
            );
            let v2 = s.get_version("kv", 2).unwrap().unwrap();
            assert_eq!(&s.bytes(&v2).unwrap()[..], [2]);
            // Every segment says who wrote it and what it uses.
            let f = s.format().unwrap().unwrap();
            assert_eq!(f.written_by.revision, FORMAT_REVISION);
            assert!(f.uses.contains(&"section_versions".to_string()));
            assert!(f.requires.is_empty(), "{f:?}");
        });
        assert!(append_sections(&path, &[SectionWrite::state(".rlxp/x", vec![])]).is_err());
    }

    /// Tags name generations; the file reads as of any held one; rollback
    /// restores one as a new generation without copying bytes; compaction
    /// keeps tagged generations and drops the rest.
    #[test]
    fn tags_history_rollback_and_history_keeping_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("h.rlxs");
        append_sections(
            &path,
            &[
                SectionWrite::state("w", vec![1; 4000]),
                SectionWrite::state("a", vec![7]),
            ],
        )
        .unwrap();
        let t = tag_sections(&path, "v1", "first weights").unwrap();
        assert_eq!(t.generation, 1);
        assert!(tag_sections(&path, "v1", "again").is_err());
        append_sections(&path, &[SectionWrite::state("w", vec![2; 4000])]).unwrap();
        append_sections(
            &path,
            &[
                SectionWrite::state("w", vec![3; 4000]),
                SectionWrite::state("b", vec![8]),
                SectionWrite::tombstone("a"),
            ],
        )
        .unwrap();
        sections_of(&path, |s| {
            assert_eq!(s.read("w").unwrap()[0], 3);
            let v1 = s.at_tag("v1").unwrap();
            assert_eq!(v1.read("w").unwrap()[0], 1);
            assert_eq!(v1.names().unwrap(), ["a", "w"]);
            assert_eq!(s.as_of(3).unwrap().read("w").unwrap()[0], 2);
            assert!(s.as_of(0).unwrap().names().unwrap().is_empty());
            let h = s.history().unwrap();
            // 1 the weights, 2 the tag, 3 and 4 two more appends.
            assert_eq!(h.len(), 4);
            assert_eq!(h[0].tags, ["v1"]);
            assert_eq!(h[0].written, ["a", "w"]);
            assert_eq!(h[3].written, ["a", "b", "w"]);
        });
        let before = std::fs::metadata(&path).unwrap().len();
        let r = rollback_sections(&path, 1).unwrap();
        assert!(r.bytes_written < 1000, "rollback copies no payloads: {r:?}");
        assert!(std::fs::metadata(&path).unwrap().len() - before < 1000);
        sections_of(&path, |s| {
            assert_eq!(s.names().unwrap(), ["a", "w"]);
            assert_eq!(s.read("w").unwrap()[0], 1);
            assert_eq!(s.read("a").unwrap()[0], 7);
            assert_eq!(s.get("w").unwrap().unwrap().version, 4);
            assert_eq!(s.tags().unwrap().len(), 1, "rollback keeps tags");
        });
        // The rollback is generation 5; 2–4 are untagged: dropped.
        let c = compact_sections(&path).unwrap();
        assert_eq!(c.kept, [1, 5]);
        sections_of(&path, |s| {
            assert_eq!(s.generations(), [1, 5]);
            assert_eq!(s.at_tag("v1").unwrap().read("w").unwrap()[0], 1);
            assert_eq!(s.read("w").unwrap()[0], 1);
            assert!(s.as_of(3).is_err());
            // The rollback's parent (generation 4) was dropped: marked so.
            let parent = s.get("w").unwrap().unwrap().info.parent.unwrap();
            assert_eq!(
                (parent.generation, parent.version, parent.compacted),
                (4, 3, true)
            );
            let first = s.at_tag("v1").unwrap().get("w").unwrap().unwrap();
            assert!(first.info.parent.is_none(), "the first version has none");
            s.verify().unwrap();
        });
        untag_sections(&path, "v1").unwrap();
        assert!(untag_sections(&path, "v1").is_err());
        // Untagged (generation 6), only the newest is kept.
        assert_eq!(compact_sections(&path).unwrap().kept, [6]);
    }

    /// A release covers a generation; later appends leave it verifying,
    /// changed bytes it covers fail it; signed releases check their key.
    #[test]
    fn releases_cover_a_generation_and_detect_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.rlxs");
        append_sections(&path, &[SectionWrite::state("w", vec![5; 300])]).unwrap();
        let r1 = create_release(&path, "1.0.0", "first", None).unwrap();
        assert_eq!((r1.generation, r1.contents.sections.len()), (1, 1));
        assert!(create_release(&path, "0.9.0", "older", None).is_err());
        assert!(create_release(&path, "1.0", "not semver", None).is_err());
        append_sections(&path, &[SectionWrite::state("w", vec![6; 300])]).unwrap();
        let r2 = create_release(&path, "1.1.0-rc.1", "second", None).unwrap();
        assert_eq!(r2.previous.as_deref(), Some("1.0.0"));
        assert_eq!(r2.previous_digest, Some(r1.digest.clone()));
        verify_release(&path, "1.0.0", &[]).unwrap();
        verify_release(&path, "1.1.0-rc.1", &[]).unwrap();
        sections_of(&path, |s| {
            let v: Vec<String> = s
                .releases()
                .unwrap()
                .into_iter()
                .map(|r| r.version)
                .collect();
            assert_eq!(v, ["1.0.0", "1.1.0-rc.1"]);
        });
        // Compaction keeps released generations; both still verify.
        assert_eq!(compact_sections(&path).unwrap().kept, [1, 3, 4]);
        verify_release(&path, "1.0.0", &[]).unwrap();
        // Flip a byte of the released payload.
        let mut bytes = std::fs::read(&path).unwrap();
        let at = {
            let f = SectionFile::open(&path).unwrap();
            let s = f.sections().unwrap().unwrap();
            s.as_of(1).unwrap().get("w").unwrap().unwrap().offset as usize
        };
        bytes[at] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        let e = verify_release(&path, "1.0.0", &[]).unwrap_err().to_string();
        assert!(e.contains("does not match") && e.contains("\"w\""), "{e}");
    }

    #[cfg(feature = "keygen")]
    #[test]
    fn signed_releases_verify_against_their_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s.rlxs");
        append_sections(&path, &[SectionWrite::state("w", vec![1; 64])]).unwrap();
        let key = rlx_pkg::releases::generate_signing_key().unwrap();
        assert_ne!(key, rlx_pkg::releases::generate_signing_key().unwrap());
        let pk = rlx_pkg::releases::public_key_of(&key);
        let r = create_release(&path, "2.0.0", "signed", Some(&key)).unwrap();
        assert_eq!(r.signature.as_ref().unwrap().public_key, pk);
        verify_release(&path, "2.0.0", &[&pk]).unwrap();
        let other = rlx_pkg::releases::public_key_of(&[8u8; 32]);
        let e = verify_release(&path, "2.0.0", &[&other])
            .unwrap_err()
            .to_string();
        assert!(e.contains("not a trusted key"), "{e}");
        // Key rotation: a release by the new key, the old one still trusted.
        let new_key = rlx_pkg::releases::generate_signing_key().unwrap();
        let new_pk = rlx_pkg::releases::public_key_of(&new_key);
        create_release(&path, "2.1.0", "rotated", Some(&new_key)).unwrap();
        for v in ["2.0.0", "2.1.0"] {
            verify_release(&path, v, &[&new_pk, &pk]).unwrap();
        }
        assert!(verify_release(&path, "2.0.0", &[&new_pk]).is_err());
        create_release(&path, "2.1.1", "unsigned", None).unwrap();
        assert!(verify_release(&path, "2.1.1", &[&pk]).is_err());
        verify_release(&path, "2.1.1", &[]).unwrap();
        sections_of(&path, |s| {
            let uses = s
                .history()
                .unwrap()
                .iter()
                .flat_map(|g| g.format.clone().unwrap().uses)
                .collect::<Vec<_>>();
            assert!(uses.contains(&"release_signature".to_string()));
        });
    }

    /// A file needing a format feature this reader does not know is
    /// refused by name, both a package's `requires` and a segment's.
    #[test]
    fn unknown_required_features_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.rlxs");
        append_sections(&path, &[SectionWrite::state("w", vec![1])]).unwrap();
        // Rewrite the segment's format record as a newer writer would have
        // written it, requiring a feature this reader does not know (padded
        // to the same length, so offsets hold).
        let mut bytes = std::fs::read(&path).unwrap();
        let start = bytes
            .windows(13)
            .position(|w| w == br#"{"written_by""#)
            .unwrap();
        let mut it =
            serde_json::Deserializer::from_slice(&bytes[start..]).into_iter::<serde_json::Value>();
        let old = it.next().unwrap().unwrap();
        let len = it.byte_offset();
        let mut newer = serde_json::to_string(&serde_json::json!({
            "written_by": {"rlx_pkg": "9.0.0", "revision": 9},
            "uses": [],
            "requires": ["holographic_tiers"],
        }))
        .unwrap();
        assert!(newer.len() <= len, "{old}");
        newer.insert_str(newer.len() - 1, &" ".repeat(len - newer.len()));
        bytes[start..start + len].copy_from_slice(newer.as_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let file = SectionFile::open(&path).unwrap();
        let e = file.sections().unwrap_err().to_string();
        assert!(
            e.contains("`holographic_tiers`") && e.contains("newer rlx-pkg"),
            "{e}"
        );
        // A package requiring an unknown feature: refused by name.
        let mut m = rlx_pkg::Manifest::new_v1("future");
        m.requires = vec!["holographic_tiers".into()];
        let e = m.validate().unwrap_err().to_string();
        assert!(
            e.contains("`holographic_tiers`") && e.contains("newer rlx-pkg"),
            "{e}"
        );
        assert_eq!(m.written_by.unwrap().revision, FORMAT_REVISION);
    }
}

/// Windows will not replace a file another handle has mapped: compaction
/// fails naming the compacted file it left, the original reads as before,
/// and once the map is gone compaction goes through.
#[cfg(windows)]
#[test]
fn compaction_while_mapped_on_windows_keeps_its_work() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("w.rlxs");
    append_sections(&path, &[SectionWrite::state("s", vec![1; 5000])]).unwrap();
    append_sections(&path, &[SectionWrite::state("s", vec![2; 5000])]).unwrap();
    let held = rlx_pkg::SectionFile::open(&path).unwrap();
    match compact_sections(&path) {
        Err(e) => {
            let e = format!("{e:#}");
            assert!(e.contains("compacted file is"), "{e}");
            assert!(path.with_extension("compacting").is_file());
            let s = held.sections().unwrap().unwrap();
            assert_eq!(s.read("s").unwrap()[0], 2);
        }
        // Some Windows setups allow it; then it must have worked.
        Ok(r) => assert!(r.bytes_after < r.bytes_before),
    }
    drop(held);
    let r = compact_sections(&path).unwrap();
    assert_eq!(r.live, 1);
    let f = rlx_pkg::SectionFile::open(&path).unwrap();
    assert_eq!(f.sections().unwrap().unwrap().read("s").unwrap()[0], 2);
}
