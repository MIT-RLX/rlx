// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `rlx-pkg` — inspect / re-tier / verify / import GGUF into `.rlxp`.
//!
//! ```text
//! rlx-pkg inspect <path.rlxp|dir|zip>
//! rlx-pkg verify <path>
//! rlx-pkg tier <path> -o <out.rlxp> [--warm SUBSTR...] [--hot NAME...]
//! rlx-pkg import-gguf <model.gguf> -o <out.rlxp> [--no-graph] [--no-auto-tier]
//! rlx-pkg import-mlx <dir|file> -o <out.rlxp> [--no-graph] [--no-auto-tier]
//! rlx-pkg import-dduf <model.dduf> -o <out.rlxp> [--no-graph] [--no-auto-tier]
//! rlx-pkg import-nemo <model.nemo> -o <out.rlxp> [--no-graph] [--no-auto-tier]
//! rlx-pkg import-pt <model.pt|pth|bin> -o <out.rlxp> [--no-graph] [--no-auto-tier]
//! rlx-pkg convert <in> -o <out> [--container flat|zip|dir]
//! rlx-pkg build <in.rlxp> -o <out.rlxp> --target metal [--target cpu]… [--weights f16|bf16|f32] [--no-gqa]
//! rlx-pkg sections list|verify|compact <path>
//! rlx-pkg sections add <path> <name> <file> [--kind blob|state|index|array] [--codec C] [--align N] …
//! rlx-pkg sections get <path> <name> -o <file>
//! rlx-pkg sections rm <path> <name>…
//! rlx-pkg sections history|tags <path> · tag <path> <name> [-m MSG] · untag <path> <name>
//! rlx-pkg sections rollback <path> <generation|tag> · lineage <path> <name>
//! rlx-pkg release create <path> <semver> [-m NOTES] [--key-file HEX] · list <path>
//! rlx-pkg release verify <path> <semver> [--public-key HEX]
//! rlx-pkg format
//! ```
//!
//! ONNX → RLXP (optional executable graph) lives on `rlx-bake --features onnx`.

use anyhow::{Context, Result, bail};
use rlx_pkg::{
    AutoTierOptions, ContainerKind, Package, PackedWeight, StorageTier, WriteOptions,
    apply_auto_tier, dduf_to_rlxp, gguf_to_rlxp, infer_container, mlx_to_rlxp, nemo_to_rlxp,
    pt_to_rlxp, verify_package, write_package,
};
use rlx_pkg::{
    DdufImportOptions, GgufImportOptions, MaterializeMode, MlxImportOptions, NemoImportOptions,
    PtImportOptions,
};
use rlx_pkg::{
    SectionCodec, SectionFile, SectionWrite, append_sections, compact_sections, create_release,
    rollback_sections, section_target, tag_sections, untag_sections, verify_release,
};
use std::collections::HashSet;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn usage(argv0: &str) -> String {
    format!(
        "usage:
  {argv0} inspect <path.rlxp|dir|.zip>
  {argv0} verify <path>
  {argv0} tier <path> -o <out> [--warm SUB]... [--hot NAME]... [--warm-min-mib N]
  {argv0} import-gguf <model.gguf> -o <out.rlxp> [--no-graph] [--no-auto-tier] [--container flat|zip|dir]
  {argv0} import-mlx <dir|safetensors|npz|npy> -o <out.rlxp> [--no-graph] [--no-auto-tier] [--keep-packed] [--container flat|zip|dir]
  {argv0} import-dduf <model.dduf> -o <out.rlxp> [--no-graph] [--no-auto-tier] [--container flat|zip|dir]
  {argv0} import-nemo <model.nemo> -o <out.rlxp> [--no-graph] [--no-auto-tier] [--container flat|zip|dir]
  {argv0} import-pt <model.pt|pth|bin> -o <out.rlxp> [--no-graph] [--no-auto-tier] [--container flat|zip|dir]
  {argv0} convert <in> -o <out> [--container flat|zip|dir]
  {argv0} build <in.rlxp> -o <out.rlxp> --target metal|cpu [--target …] [--weights f16|bf16|f32] [--no-gqa]
  {argv0} sections list|verify|compact <path>
  {argv0} sections add <path> <name> <file> [--kind blob|state|index|array] [--dtype D --shape N,M]
        [--codec none|zstd|lz4|zstd-blocks|lz4-blocks] [--align BYTES] [--group G] [--media-type T]
  {argv0} sections get <path> <name> -o <file>
  {argv0} sections rm <path> <name>...
  {argv0} sections history|tags <path>
  {argv0} sections tag <path> <name> [-m MESSAGE] | untag <path> <name>
  {argv0} sections rollback <path> <generation|tag>
  {argv0} sections lineage <path> <name>
  {argv0} release create <path> <semver> [-m NOTES] [--key-file <32-byte hex key file>]
  {argv0} release list <path>
  {argv0} release verify <path> <semver> [--public-key HEX]...   (any one trusted key)
  {argv0} release keygen -o <key file>    (prints its public key; `sign` feature)
  {argv0} release public-key --key-file <key file>
  {argv0} format        (format revisions and features this rlx-pkg knows)

ONNX → RLXP (optional graph): rlx-bake --features onnx -- import-onnx …
"
    )
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let mut args: Vec<String> = env::args().collect();
    let argv0 = args.first().cloned().unwrap_or_else(|| "rlx-pkg".into());
    if args.len() < 2 {
        eprint!("{}", usage(&argv0));
        bail!("missing command");
    }
    // Drop argv0 as well as the subcommand: every handler below indexes `args` from its
    // own first operand, so leaving the program path in would shift all of them by one.
    args.remove(0);
    let cmd = args.remove(0);
    match cmd.as_str() {
        "inspect" => cmd_inspect(&args)?,
        "verify" => cmd_verify(&args)?,
        "tier" => cmd_tier(&args)?,
        "import-gguf" => cmd_import_gguf(&args)?,
        "import-mlx" => cmd_import_mlx(&args)?,
        "import-dduf" => cmd_import_dduf(&args)?,
        "import-nemo" => cmd_import_nemo(&args)?,
        "import-pt" => cmd_import_pt(&args)?,
        "convert" => cmd_convert(&args)?,
        "build" => cmd_build(&args)?,
        "sections" => cmd_sections(&args)?,
        "release" => cmd_release(&args)?,
        "format" => cmd_format(),
        "-h" | "--help" | "help" => print!("{}", usage(&argv0)),
        other => bail!("unknown command {other}\n{}", usage(&argv0)),
    }
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<()> {
    let path = args.first().context("inspect <path>")?;
    let pack = Package::open(path)?;
    let m = pack.manifest();
    println!("name: {}", m.name);
    println!(
        "format: {} v{} (compat {})",
        m.format, m.format_version, m.compat_version
    );
    println!("producer: {}", m.producer.as_deref().unwrap_or("-"));
    match &m.written_by {
        Some(w) => println!(
            "written by: rlx-pkg {} (format revision {})",
            w.rlx_pkg, w.revision
        ),
        None => println!("written by: - (before format revision 3)"),
    }
    println!("features: {}", m.features.join(", "));
    if !m.requires.is_empty() {
        println!("requires: {}", m.requires.join(", "));
    }
    if let Some(s) = pack.sections()? {
        println!(
            "sections: {} live, generation {}, {} tag(s), {} release(s)",
            s.live()?.len(),
            s.generation(),
            s.tags()?.len(),
            s.releases()?.len()
        );
    }
    println!("graph: {} ({})", m.graph.path, m.graph.encoding);
    if let Some(idx) = pack.weights_index() {
        println!("tensors: {}", idx.tensors.len());
        let mut hot = 0usize;
        let mut warm = 0usize;
        let mut cold = 0usize;
        let mut stored = 0u64;
        let mut raw = 0u64;
        for t in &idx.tensors {
            match t.tier {
                StorageTier::Hot => hot += 1,
                StorageTier::Warm => warm += 1,
                StorageTier::Cold => cold += 1,
            }
            stored += t.length;
            raw += t.raw_length.unwrap_or(t.length);
        }
        println!("  hot={hot} warm={warm} cold={cold}");
        println!("  stored_bytes={stored} raw_bytes={raw}");
        for t in idx.tensors.iter().take(32) {
            println!(
                "  - {}  {:?} {:?}  stored={} raw={}",
                t.name,
                t.tier,
                t.codec,
                t.length,
                t.raw_length.unwrap_or(t.length)
            );
        }
        if idx.tensors.len() > 32 {
            println!("  … {} more", idx.tensors.len() - 32);
        }
    } else {
        println!("tensors: (none)");
    }
    println!("sidecars: {}", m.sidecars.len());
    for s in &m.sidecars {
        println!("  - {} ({:?})", s.id, s.media_type);
    }
    if m.graph.encoding == "rlxmodel_v1" {
        print_module(&pack.module()?);
    }
    Ok(())
}

/// A `.rlxmodel` module as `inspect` shows it: who wrote it and who may
/// read it, its symbols, each function's inputs and outputs, the model
/// block's entries, and where the weights it does not hold come from.
fn print_module(module: &rlx_ir::rlxmodel::Module) {
    use rlx_ir::Op;
    use serde_json::Value;
    let versions = [
        module.rlx.as_ref().map(|v| format!("written by rlx {v}")),
        module
            .requires
            .as_ref()
            .map(|v| format!("needs rlx >= {v}")),
    ];
    let versions: Vec<String> = versions.into_iter().flatten().collect();
    if !versions.is_empty() {
        println!("rlxmodel: {}", versions.join(", "));
    }
    let model = module.model.clone().unwrap_or(Value::Null);
    let s = |k: &str| model.get(k).and_then(Value::as_str).unwrap_or("-");
    if !model.is_null() {
        println!(
            "model: {} {} (family {}, task {}, license {})",
            s("name"),
            s("version"),
            s("family"),
            s("task"),
            model.get("license").map_or("-".into(), |l| match l {
                Value::String(l) => l.clone(),
                other => other.to_string(),
            })
        );
    }
    if !module.dims.is_empty() {
        let dims: Vec<String> = module
            .dims
            .iter()
            .map(|(n, i)| format!("{n}={i}"))
            .collect();
        println!("dims: {}", dims.join(", "));
    }
    // A symbolic dim by the name the module gives it (`?0` → `cap`), the
    // longest ids first so `?1` does not eat `?10`.
    let mut names = module.dims.clone();
    names.sort_by_key(|(_, i)| std::cmp::Reverse(*i));
    let shape = |sh: &rlx_ir::Shape| {
        let mut t = sh.to_string();
        for (n, i) in &names {
            t = t.replace(&format!("?{i}"), n);
        }
        t
    };
    println!("functions: {}", module.graphs.len());
    for g in &module.graphs {
        let ins: Vec<String> = g
            .nodes()
            .iter()
            .filter_map(|n| match &n.op {
                Op::Input { name } => Some(format!("{name} {}", shape(&n.shape))),
                _ => None,
            })
            .collect();
        let outs: Vec<String> = g
            .outputs
            .iter()
            .enumerate()
            .map(|(i, &o)| {
                let n = g.node(o);
                let label = n.name.clone().unwrap_or_else(|| i.to_string());
                format!("{label} {}", shape(&n.shape))
            })
            .collect();
        let params = g
            .nodes()
            .iter()
            .filter(|n| matches!(n.op, Op::Param { .. }))
            .count();
        let vars = if g.vars().is_empty() {
            String::new()
        } else {
            format!(", {} variables", g.vars().len())
        };
        println!(
            "  - {} ({} nodes, {params} params{vars})",
            g.name,
            g.nodes().len()
        );
        println!("      in:  {}", ins.join(", "));
        println!("      out: {}", outs.join(", "));
    }
    if let Some(entries) = model.get("entries").and_then(Value::as_object) {
        for (name, e) in entries {
            // Named apart from its kind: `image (pipeline)`.
            let kind = match e.get("kind").and_then(Value::as_str) {
                Some(k) if k != name => format!("{name} ({k})"),
                _ => name.clone(),
            };
            let mut parts = Vec::new();
            for key in ["functions", "function"] {
                if let Some(f) = e.get(key) {
                    parts.push(format!("{key} {f}"));
                }
            }
            if let Some(sizes) = e.get("sizes").and_then(Value::as_array) {
                parts.push(format!("{} sizes", sizes.len()));
            }
            for key in ["prefill", "check", "media", "batch", "decoder", "stages"] {
                if e.get(key).is_some_and(|v| !v.is_null()) {
                    parts.push(key.to_string());
                }
            }
            if let Some(c) = e.get("max_context") {
                parts.push(format!("context {c}"));
            }
            println!("entry {kind}: {}", parts.join(", "));
        }
    }
    if let Some(sources) = model.get("weights").and_then(Value::as_array) {
        println!("weight sources: {}", sources.len());
        for w in sources {
            let mapped = w
                .get("map")
                .and_then(Value::as_object)
                .map_or(0, |m| m.len());
            println!(
                "  - {} ({} params renamed or transposed, {} bytes)",
                w.get("uri").and_then(Value::as_str).unwrap_or("-"),
                mapped,
                w.get("size").and_then(Value::as_u64).unwrap_or(0)
            );
        }
    }
}

fn cmd_verify(args: &[String]) -> Result<()> {
    let path = args.first().context("verify <path>")?;
    let pack = Package::open(path)?;
    let report = verify_package(&pack)?;
    println!(
        "ok: tensors {}/{} (unchecked {}) sidecars {}",
        report.tensors_ok, report.tensors_checked, report.tensors_unchecked, report.sidecars_ok
    );
    if let Some(s) = pack.sections()? {
        println!("ok: sections {} checked", s.verify()?);
    }
    Ok(())
}

fn parse_codec(s: &str) -> Result<SectionCodec> {
    Ok(match s {
        "none" => SectionCodec::None,
        "zstd" => SectionCodec::Zstd,
        "lz4" => SectionCodec::Lz4,
        "zstd-blocks" => SectionCodec::ZstdBlocks,
        "lz4-blocks" => SectionCodec::Lz4Blocks,
        other => bail!("unknown codec {other}"),
    })
}

/// A package's sections: list, add, get, remove, compact, verify.
fn cmd_sections(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let last = |v: Vec<String>| v.into_iter().next_back();
    let kind = last(take_flag_values(&mut args, "--kind"));
    let dtype = last(take_flag_values(&mut args, "--dtype"));
    let shape = last(take_flag_values(&mut args, "--shape"));
    let codec = last(take_flag_values(&mut args, "--codec"));
    let align = last(take_flag_values(&mut args, "--align"));
    let group = last(take_flag_values(&mut args, "--group"));
    let media = last(take_flag_values(&mut args, "--media-type"));
    let out = last(take_flag_values(&mut args, "-o"));
    let message = last(take_flag_values(&mut args, "-m")).unwrap_or_default();
    let (Some(sub), Some(path)) = (args.first(), args.get(1)) else {
        bail!("sections list|verify|compact|add|get|rm <path> …");
    };
    let path = PathBuf::from(path);
    let open = || -> Result<SectionFile> { SectionFile::open(section_target(&path)) };
    match sub.as_str() {
        "list" => {
            let file = open()?;
            let Some(s) = file.sections()? else {
                println!("no sections");
                return Ok(());
            };
            println!("generation {}", s.generation());
            for sec in s.live()? {
                let what = match (&sec.info.dtype, &sec.info.shape) {
                    (Some(d), Some(sh)) => format!(" {d}{sh:?}"),
                    _ => sec
                        .info
                        .media_type
                        .as_ref()
                        .map(|m| format!(" {m}"))
                        .unwrap_or_default(),
                };
                println!(
                    "{:<40} {:?}{what} {:?} {} → {} B{}{}",
                    sec.name,
                    sec.kind,
                    sec.codec,
                    sec.raw_length,
                    sec.length,
                    sec.group.map(|g| format!(" [{g}]")).unwrap_or_default(),
                    sec.info.uri.map(|u| format!(" @ {u}")).unwrap_or_default(),
                );
            }
        }
        "verify" => {
            let file = open()?;
            let n = match file.sections()? {
                Some(s) => s.verify()?,
                None => 0,
            };
            println!("ok: sections {n} checked");
        }
        "compact" => {
            let r = compact_sections(&path)?;
            println!(
                "compacted: {} live, {} → {} bytes",
                r.live, r.bytes_before, r.bytes_after
            );
        }
        "add" => {
            let (Some(name), Some(file)) = (args.get(2), args.get(3)) else {
                bail!("sections add <path> <name> <file>");
            };
            let data = std::fs::read(file).with_context(|| format!("reading {file}"))?;
            let media = media.as_deref().unwrap_or("application/octet-stream");
            let mut w = match kind.as_deref().unwrap_or("blob") {
                "blob" => SectionWrite::blob(name, media, data),
                "state" => SectionWrite::state(name, data),
                "index" => SectionWrite::index(name, media, data),
                "array" => {
                    let dtype = dtype.as_deref().context("--kind array needs --dtype")?;
                    let shape = shape
                        .as_deref()
                        .context("--kind array needs --shape")?
                        .split(',')
                        .map(|d| d.trim().parse::<usize>().context("--shape N,M,…"))
                        .collect::<Result<Vec<_>>>()?;
                    SectionWrite::array(name, dtype, shape, data)?
                }
                other => bail!("unknown section kind {other}"),
            };
            if let Some(c) = codec {
                w = w.codec(parse_codec(&c)?);
            }
            if let Some(a) = align {
                w = w.align(a.parse().context("--align BYTES")?);
            }
            if let Some(g) = group {
                w = w.group(g);
            }
            let r = append_sections(&path, &[w])?;
            println!(
                "added {name}: generation {}, {} bytes",
                r.generation, r.bytes_written
            );
        }
        "get" => {
            let name = args
                .get(2)
                .context("sections get <path> <name> -o <file>")?;
            let out = out.context("sections get … -o <file>")?;
            let file = open()?;
            let s = file.sections()?.context("no sections")?;
            std::fs::write(&out, s.read(name)?).with_context(|| format!("writing {out}"))?;
        }
        "rm" => {
            let names = &args[2..];
            if names.is_empty() {
                bail!("sections rm <path> <name>...");
            }
            let w: Vec<SectionWrite> = names.iter().map(SectionWrite::tombstone).collect();
            let r = append_sections(&path, &w)?;
            println!("removed {}: generation {}", names.len(), r.generation);
        }
        "history" => {
            let file = open()?;
            let Some(s) = file.sections()? else {
                println!("no sections");
                return Ok(());
            };
            for g in s.history()? {
                let by = g
                    .format
                    .as_ref()
                    .map(|f| format!(" (rlx-pkg {})", f.written_by.rlx_pkg))
                    .unwrap_or_default();
                let marks: Vec<String> = g
                    .tags
                    .iter()
                    .map(|t| format!("tag {t}"))
                    .chain(g.releases.iter().map(|r| format!("release {r}")))
                    .collect();
                println!(
                    "{:>5}  {:>10} B{by}{}  {}",
                    g.generation,
                    g.bytes,
                    if marks.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", marks.join(", "))
                    },
                    g.written.join(" ")
                );
            }
        }
        "tags" => {
            let file = open()?;
            for t in file
                .sections()?
                .map(|s| s.tags())
                .transpose()?
                .unwrap_or_default()
            {
                println!(
                    "{:<24} generation {:<6} {}",
                    t.name, t.generation, t.message
                );
            }
        }
        "tag" => {
            let name = args
                .get(2)
                .context("sections tag <path> <name> [-m MESSAGE]")?;
            let t = tag_sections(&path, name, &message)?;
            println!("tagged generation {} as {}", t.generation, t.name);
        }
        "untag" => {
            let name = args.get(2).context("sections untag <path> <name>")?;
            untag_sections(&path, name)?;
            println!("untagged {name}");
        }
        "rollback" => {
            let to = args
                .get(2)
                .context("sections rollback <path> <generation|tag>")?;
            let generation = match to.parse::<u64>() {
                Ok(g) => g,
                Err(_) => {
                    let file = open()?;
                    let s = file.sections()?.context("no sections")?;
                    s.tags()?
                        .into_iter()
                        .find(|t| &t.name == to)
                        .with_context(|| format!("no tag `{to}`"))?
                        .generation
                }
            };
            let r = rollback_sections(&path, generation)?;
            println!(
                "rolled back to generation {generation}: now generation {}",
                r.generation
            );
        }
        "lineage" => {
            let name = args.get(2).context("sections lineage <path> <name>")?;
            let file = open()?;
            let s = file.sections()?.context("no sections")?;
            for r in s.lineage(name)? {
                println!(
                    "version {:<4} generation {:<6} {:?} {} B{}",
                    r.version,
                    r.generation,
                    r.kind,
                    r.raw_length,
                    r.checksum
                        .map(|c| format!(" xxh3 {c:016x}"))
                        .unwrap_or_default()
                );
            }
        }
        other => bail!("unknown sections command {other}"),
    }
    Ok(())
}

/// Releases: create, list, verify; signing keys.
fn cmd_release(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let notes = take_flag_values(&mut args, "-m").pop().unwrap_or_default();
    let key_file = take_flag_values(&mut args, "--key-file").pop();
    let trusted = take_flag_values(&mut args, "--public-key");
    let out = take_flag_values(&mut args, "-o").pop();
    let read_key = |f: String| -> Result<[u8; 32]> {
        let text = std::fs::read_to_string(&f).with_context(|| format!("reading {f}"))?;
        let t = text.trim();
        anyhow::ensure!(t.len() == 64, "{f}: a signing key is 64 hex digits");
        let mut k = [0u8; 32];
        for (i, b) in k.iter_mut().enumerate() {
            *b = u8::from_str_radix(&t[2 * i..2 * i + 2], 16).context("not hex")?;
        }
        Ok(k)
    };
    match args.first().map(String::as_str) {
        Some("keygen") => return release_keygen(out),
        Some("public-key") => {
            let f = key_file.context("release public-key --key-file <key file>")?;
            println!("{}", public_key_of(&read_key(f)?)?);
            return Ok(());
        }
        _ => {}
    }
    let (Some(sub), Some(path)) = (args.first(), args.get(1)) else {
        bail!(
            "release create|list|verify <path> … | keygen -o <file> | public-key --key-file <file>"
        );
    };
    match sub.as_str() {
        "create" => {
            let version = args.get(2).context("release create <path> <semver>")?;
            let key = key_file.map(read_key).transpose()?;
            let r = create_release(path, version, &notes, key.as_ref())?;
            println!(
                "released {} at generation {}: digest {}{}",
                r.version,
                r.generation,
                r.digest,
                r.signature
                    .map(|s| format!(", signed by {}", s.public_key))
                    .unwrap_or_default()
            );
        }
        "list" => {
            let file = SectionFile::open(section_target(std::path::Path::new(path)))?;
            for r in file
                .sections()?
                .map(|s| s.releases())
                .transpose()?
                .unwrap_or_default()
            {
                println!(
                    "{:<16} generation {:<6} {}{}  {}",
                    r.version,
                    r.generation,
                    &r.digest[..16],
                    if r.signature.is_some() { " signed" } else { "" },
                    r.notes
                );
            }
        }
        "verify" => {
            let version = args.get(2).context("release verify <path> <semver>")?;
            let keys: Vec<&str> = trusted.iter().map(String::as_str).collect();
            let r = verify_release(path, version, &keys)?;
            println!(
                "ok: release {} ({} sections){}",
                r.version,
                r.contents.sections.len(),
                if r.signature.is_some() {
                    ", signature verified"
                } else {
                    ""
                }
            );
        }
        other => bail!("unknown release command {other}"),
    }
    Ok(())
}

/// A new signing key in `out` (created, owner-only), its public key printed.
#[cfg(feature = "keygen")]
fn release_keygen(out: Option<String>) -> Result<()> {
    use std::io::Write;
    let out = out.context("release keygen -o <key file>")?;
    let key = rlx_pkg::releases::generate_signing_key()?;
    let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
    let mut f = std::fs::OpenOptions::new();
    f.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut f, 0o600);
    f.open(&out)
        .with_context(|| format!("creating {out} (it must not exist)"))?
        .write_all(format!("{hex}\n").as_bytes())?;
    println!("{}", rlx_pkg::releases::public_key_of(&key));
    Ok(())
}

#[cfg(not(feature = "keygen"))]
fn release_keygen(_out: Option<String>) -> Result<()> {
    bail!("making signing keys needs rlx-pkg built with the `keygen` feature")
}

#[cfg(feature = "sign")]
fn public_key_of(key: &[u8; 32]) -> Result<String> {
    Ok(rlx_pkg::releases::public_key_of(key))
}

#[cfg(not(feature = "sign"))]
fn public_key_of(_key: &[u8; 32]) -> Result<String> {
    bail!("signing keys need rlx-pkg built with the `sign` feature")
}

/// The format revisions and features this rlx-pkg knows.
fn cmd_format() {
    println!(
        "rlx-pkg {} reads and writes .rlxp format revision {}",
        env!("CARGO_PKG_VERSION"),
        rlx_pkg::FORMAT_REVISION
    );
    for r in rlx_pkg::format::REVISIONS {
        println!("  revision {}: {}", r.revision, r.summary);
    }
    println!("features (r = a reader must know it):");
    for f in rlx_pkg::format::FEATURES {
        let need = match f.need {
            rlx_pkg::format::Need::Required => "r",
            rlx_pkg::format::Need::Optional => " ",
        };
        println!("  {need} {:<18} rev {}  {}", f.name, f.revision, f.summary);
    }
}

/// Each portable function also built for every `--target`, the device's
/// recipe adjusted by `--weights` / `--no-gqa`.
fn cmd_build(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let targets = take_flag_values(&mut args, "--target");
    let out = take_flag_values(&mut args, "-o")
        .pop()
        .context("build <in.rlxp> -o <out.rlxp> --target <device>")?;
    let weights = take_flag_values(&mut args, "--weights").pop();
    let no_gqa = args.iter().any(|a| a == "--no-gqa");
    args.retain(|a| a != "--no-gqa");
    let input = args
        .first()
        .context("build <in.rlxp> -o <out.rlxp> --target <device>")?;
    if targets.is_empty() {
        bail!("build needs --target (metal, cpu)");
    }
    let mut recipes = Vec::new();
    for t in &targets {
        let mut r = rlx_pkg::build::TargetRecipe::for_target(t)
            .with_context(|| format!("no build recipe for target '{t}' (metal, cpu)"))?;
        match weights.as_deref() {
            None => {}
            Some("f16") => r.weight_dtype = Some(rlx_ir::DType::F16),
            Some("bf16") => r.weight_dtype = Some(rlx_ir::DType::BF16),
            Some("f32") => r.weight_dtype = None,
            Some(other) => bail!("--weights {other}: f16, bf16 or f32"),
        }
        if no_gqa {
            r.gqa_native = false;
        }
        recipes.push((t.as_str(), r));
    }
    let report = rlx_pkg::build::build_for_targets(
        std::path::Path::new(input),
        std::path::Path::new(&out),
        &recipes,
    )?;
    println!(
        "built {} ({} matmul weights narrowed, {} attentions on shared K/V heads) -> {out}",
        if report.built.is_empty() {
            "nothing".to_string()
        } else {
            report.built.join(", ")
        },
        report.weights_narrowed,
        report.attention_rewired
    );
    Ok(())
}

fn take_flag_values(args: &mut Vec<String>, flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            out.push(args[i + 1].clone());
            args.remove(i);
            args.remove(i);
            continue;
        }
        i += 1;
    }
    out
}

fn take_opt(args: &mut Vec<String>, flag: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            let v = args[i + 1].clone();
            args.remove(i);
            args.remove(i);
            return Some(v);
        }
        i += 1;
    }
    None
}

fn take_bool(args: &mut Vec<String>, flag: &str) -> bool {
    if let Some(pos) = args.iter().position(|a| a == flag) {
        args.remove(pos);
        true
    } else {
        false
    }
}

fn parse_container(s: &str) -> Result<ContainerKind> {
    Ok(match s {
        "flat" => ContainerKind::Flat,
        "zip" => ContainerKind::Zip,
        "dir" => ContainerKind::Dir,
        other => bail!("unknown container {other}"),
    })
}

fn cmd_tier(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("tier requires -o <out>")?;
    let warm_subs = take_flag_values(&mut args, "--warm");
    let hot_names = take_flag_values(&mut args, "--hot");
    let warm_min = take_opt(&mut args, "--warm-min-mib")
        .map(|s| s.parse::<usize>().unwrap_or(16) << 20)
        .unwrap_or(16 << 20);
    let path = args.first().context("tier <path>")?;
    let pack = Package::open(path)?;
    let graph = if pack.has_graph() {
        pack.graph_with(MaterializeMode::All)?
    } else {
        rlx_ir::Graph::new(pack.manifest().name.as_str())
    };
    let idx = pack.weights_index().context("no weights")?;
    let mut weights = Vec::new();
    for t in &idx.tensors {
        let data = pack.tensor_bytes(&t.name)?;
        weights.push(PackedWeight {
            name: t.name.clone(),
            shape: t.shape.clone(),
            scheme: t.scheme.clone(),
            layout: t.layout.clone(),
            data,
            rank: t.rank,
            tier: StorageTier::Hot,
        });
    }
    let mut auto = AutoTierOptions {
        hot_names: hot_names.into_iter().collect::<HashSet<_>>(),
        warm_substrings: if warm_subs.is_empty() {
            AutoTierOptions::default().warm_substrings
        } else {
            warm_subs
        },
        warm_min_bytes: warm_min,
    };
    // keep CLI-forced hot names
    let _ = &mut auto;
    apply_auto_tier(&mut weights, &auto);
    let opts = WriteOptions {
        name: pack.manifest().name.clone(),
        producer: Some("rlx-pkg/tier".into()),
        container: infer_container(std::path::Path::new(&out), None)?,
        include_graph: pack.has_graph(),
        ..WriteOptions::default()
    };
    write_package(&out, &graph, &weights, &opts)?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_import_gguf(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("import-gguf requires -o")?;
    let no_graph = take_bool(&mut args, "--no-graph");
    let no_auto = take_bool(&mut args, "--no-auto-tier");
    let container = take_opt(&mut args, "--container")
        .map(|s| parse_container(&s))
        .transpose()?
        .unwrap_or(ContainerKind::Flat);
    let gguf = args.first().context("import-gguf <model.gguf>")?;
    let opts = GgufImportOptions {
        container,
        include_graph: !no_graph,
        compress_sidecars: true,
        auto_tier: !no_auto,
    };
    gguf_to_rlxp(gguf, &out, &opts)?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_import_mlx(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("import-mlx requires -o")?;
    let no_graph = take_bool(&mut args, "--no-graph");
    let no_auto = take_bool(&mut args, "--no-auto-tier");
    let keep_packed = take_bool(&mut args, "--keep-packed");
    let container = take_opt(&mut args, "--container")
        .map(|s| parse_container(&s))
        .transpose()?
        .unwrap_or(ContainerKind::Flat);
    let path = args.first().context("import-mlx <dir|file>")?;
    let opts = MlxImportOptions {
        container,
        include_graph: !no_graph,
        compress_sidecars: true,
        auto_tier: !no_auto,
        dequant_to_f32: !keep_packed,
        ..Default::default()
    };
    mlx_to_rlxp(path, &out, &opts)?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_import_dduf(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("import-dduf requires -o")?;
    let no_graph = take_bool(&mut args, "--no-graph");
    let no_auto = take_bool(&mut args, "--no-auto-tier");
    let container = take_opt(&mut args, "--container")
        .map(|s| parse_container(&s))
        .transpose()?
        .unwrap_or(ContainerKind::Flat);
    let path = args.first().context("import-dduf <model.dduf>")?;
    let opts = DdufImportOptions {
        container,
        include_graph: !no_graph,
        compress_sidecars: true,
        auto_tier: !no_auto,
    };
    dduf_to_rlxp(path, &out, &opts)?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_import_nemo(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("import-nemo requires -o")?;
    let no_graph = take_bool(&mut args, "--no-graph");
    let no_auto = take_bool(&mut args, "--no-auto-tier");
    let container = take_opt(&mut args, "--container")
        .map(|s| parse_container(&s))
        .transpose()?
        .unwrap_or(ContainerKind::Flat);
    let path = args.first().context("import-nemo <model.nemo>")?;
    let opts = NemoImportOptions {
        container,
        include_graph: !no_graph,
        compress_sidecars: true,
        auto_tier: !no_auto,
    };
    nemo_to_rlxp(path, &out, &opts)?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_import_pt(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("import-pt requires -o")?;
    let no_graph = take_bool(&mut args, "--no-graph");
    let no_auto = take_bool(&mut args, "--no-auto-tier");
    let container = take_opt(&mut args, "--container")
        .map(|s| parse_container(&s))
        .transpose()?
        .unwrap_or(ContainerKind::Flat);
    let path = args.first().context("import-pt <model.pt|pth|bin>")?;
    let opts = PtImportOptions {
        container,
        include_graph: !no_graph,
        compress_sidecars: true,
        auto_tier: !no_auto,
    };
    pt_to_rlxp(path, &out, &opts)?;
    println!("wrote {out}");
    Ok(())
}

fn cmd_convert(args: &[String]) -> Result<()> {
    let mut args = args.to_vec();
    let out = take_opt(&mut args, "-o").context("convert requires -o")?;
    let container = take_opt(&mut args, "--container")
        .map(|s| parse_container(&s))
        .transpose()?
        .unwrap_or_else(|| {
            infer_container(std::path::Path::new(&out), None).unwrap_or(ContainerKind::Flat)
        });
    let path = args.first().context("convert <in>")?;
    let pack = Package::open(path)?;
    let graph = if pack.has_graph() {
        pack.graph_with(MaterializeMode::All)?
    } else {
        rlx_ir::Graph::new(pack.manifest().name.as_str())
    };
    let mut weights = Vec::new();
    if let Some(idx) = pack.weights_index() {
        for t in &idx.tensors {
            weights.push(PackedWeight {
                name: t.name.clone(),
                shape: t.shape.clone(),
                scheme: t.scheme.clone(),
                layout: t.layout.clone(),
                data: pack.tensor_bytes(&t.name)?,
                rank: t.rank,
                tier: t.tier,
            });
        }
    }
    let mut opts = WriteOptions {
        name: pack.manifest().name.clone(),
        producer: Some("rlx-pkg/convert".into()),
        container,
        include_graph: pack.has_graph(),
        ..WriteOptions::default()
    };
    for sc in &pack.manifest().sidecars {
        opts.sidecars.push((
            sc.id.clone(),
            sc.media_type.clone().unwrap_or_default(),
            pack.sidecar(&sc.id)?,
        ));
    }
    if let Some(pl) = pack.placement() {
        opts.placement = Some(pl.clone());
    }
    write_package(PathBuf::from(&out), &graph, &weights, &opts)?;
    println!("wrote {out}");
    Ok(())
}
