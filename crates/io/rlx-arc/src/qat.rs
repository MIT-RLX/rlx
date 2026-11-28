// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Quantization-aware fine-tuning of a GGUF-quantized extractor, kept
//! quantized: train on the package exported from the GGUF widened
//! (`rlx-export --no-pack --train`: its f32 weights are the quantized
//! values), each LoRA'd weight read through its own grid ([`qat_setup`]:
//! the GGUF blocks' scales, frozen; see `rlx_runtime::model::trainer`'s
//! `qat`), then store the best epoch's update back in the GGUF's own types
//! ([`qat_requantize`]: each changed tensor's codes rewritten on its grid,
//! every other byte copied). Export that GGUF packed as usual: the model
//! it runs is the one trained, at the same size and speed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use rlx_gguf::grid::{grid, has_grid, recode};
use rlx_runtime::model::rlxp::LoraUpdate;
use serde_json::{Map, Value, json};

use crate::Entry;
use crate::sft::{Epoch, SftConfig, SftExample, SftReport, sft_loop};

/// What QAT needs of a package and its GGUF.
pub struct QatSetup {
    pub gguf: PathBuf,
    /// Each trained param: its GGUF tensor, and whether the package reads
    /// it transposed.
    pub tensors: HashMap<String, (String, bool)>,
    /// The trainer's `qat` option: `{params: {name: {lo, hi}}}`.
    pub option: Value,
    /// The grids, `qat.<param>.scale` / `.offset`, in the matmul's layout.
    pub extra: HashMap<String, Vec<f32>>,
}

fn glob(p: &str, s: &str) -> bool {
    match p.split_once('*') {
        None => p == s,
        Some((a, rest)) => {
            s.starts_with(a) && {
                let s = &s[a.len()..];
                (0..=s.len()).any(|i| glob(rest, &s[i..]))
            }
        }
    }
}

/// The grids of `package`'s params matching `targets` (its LoRA targets)
/// that its GGUF source stores with a grid type.
pub fn qat_setup(package: &Path, targets: &[String]) -> Result<QatSetup> {
    let model = rlx_runtime::model::rlxp::package_model(package)?;
    let sources = model
        .get("weights")
        .and_then(Value::as_array)
        .context("the package references no weights")?;
    let src = sources
        .iter()
        .find(|s| s["uri"].as_str().is_some_and(|u| u.starts_with("gguf://")))
        .context("the package's weights are not a GGUF")?;
    let rel = src["uri"].as_str().unwrap().trim_start_matches("gguf://");
    let gguf = package.parent().unwrap_or(Path::new(".")).join(rel);
    let file = rlx_gguf::GgufFile::from_reader(&mut std::io::BufReader::new(
        std::fs::File::open(&gguf).with_context(|| format!("{}", gguf.display()))?,
    ))?;
    let map = src["map"]
        .as_object()
        .context("the GGUF source has no map")?;
    let (mut tensors, mut params, mut extra) = (HashMap::new(), Map::new(), HashMap::new());
    for (param, to) in map {
        if !targets.iter().any(|t| glob(t, param)) {
            continue;
        }
        let (tensor, transpose) = match to {
            Value::String(t) => (t.clone(), false),
            v => (
                v["tensor"]
                    .as_str()
                    .context("a map entry names its tensor")?
                    .to_string(),
                v["transpose"].as_bool().unwrap_or(false),
            ),
        };
        let t = file
            .get(&tensor)
            .with_context(|| format!("the GGUF has no {tensor}"))?;
        if !has_grid(t.dtype) {
            continue;
        }
        ensure!(t.shape.len() == 2, "{tensor} is not a matrix");
        // GGML order: ne0 (in) fastest; row-major [out][in].
        let (cols, rows) = (t.shape[0], t.shape[1]);
        let g = grid(t.dtype, file.tensor_bytes(t)?, rows * cols)?;
        // To the matmul's [in, out]: the stored tensor transposed when the
        // package reads it so, as stored otherwise.
        let lay = |v: &[f32]| -> Vec<f32> {
            let v: Vec<f32> = v
                .iter()
                .map(|&x| if x == 0.0 { 1e-30 } else { x })
                .collect();
            if !transpose {
                return v;
            }
            let mut out = vec![0f32; v.len()];
            for r in 0..rows {
                for c in 0..cols {
                    out[c * rows + r] = v[r * cols + c];
                }
            }
            out
        };
        extra.insert(format!("qat.{param}.scale"), lay(&g.scale));
        // Offsets may be 0: kept as they are.
        let mut off = g.offset.clone();
        if transpose {
            let mut o = vec![0f32; off.len()];
            for r in 0..rows {
                for c in 0..cols {
                    o[c * rows + r] = off[r * cols + c];
                }
            }
            off = o;
        }
        extra.insert(format!("qat.{param}.offset"), off);
        params.insert(param.clone(), json!({"lo": g.lo, "hi": g.hi}));
        tensors.insert(param.clone(), (tensor, transpose));
    }
    if params.is_empty() {
        bail!("no LoRA target of the package is stored with a grid type (Q8_0, Q4_K, Q5_K, Q6_K)");
    }
    Ok(QatSetup {
        gguf,
        tensors,
        option: json!({"params": params}),
        extra,
    })
}

/// SFT with each LoRA'd weight on its grid; the best epoch's update too.
#[allow(clippy::too_many_arguments)]
pub fn qat_fine_tune(
    package: &Path,
    setup: &QatSetup,
    entries: &[Entry],
    data: &[SftExample],
    tokenize: &mut dyn FnMut(&str) -> Result<Vec<u32>>,
    config: &SftConfig,
    out: &Path,
    progress: impl FnMut(&Epoch),
) -> Result<(SftReport, Vec<LoraUpdate>)> {
    let (report, best) = sft_loop(
        package,
        entries,
        data,
        tokenize,
        config,
        out,
        progress,
        Some((&setup.extra, setup.option.clone())),
    )?;
    Ok((report, best.unwrap_or_default()))
}

/// The GGUF with `updates` merged into their tensors, each recoded onto
/// its grid (its type and scales kept), written to `out`. Returns how many
/// tensors changed.
pub fn qat_requantize(setup: &QatSetup, updates: &[LoraUpdate], out: &Path) -> Result<usize> {
    let file = rlx_gguf::GgufFile::from_reader(&mut std::io::BufReader::new(std::fs::File::open(
        &setup.gguf,
    )?))?;
    let by_tensor: HashMap<&str, &LoraUpdate> =
        updates.iter().map(|u| (u.tensor.as_str(), u)).collect();
    let mut retype = HashMap::new();
    for (tensor, _) in setup.tensors.values() {
        if by_tensor.contains_key(tensor.as_str()) {
            retype.insert(
                tensor.clone(),
                file.get(tensor).context("a tensor of the setup")?.dtype,
            );
        }
    }
    let changed = retype.len();
    rlx_gguf::writer::rewrite_gguf(&file, out, &retype, |t, dtype| {
        let (cols, rows) = (t.shape[0], t.shape[1]);
        let bytes = file.tensor_bytes(t)?;
        let mut v = rlx_gguf::dequant_typed(dtype, bytes, rows * cols, &t.name)?;
        let up = by_tensor[t.name.as_str()];
        let r = up.rank;
        let (b_rows, a_cols) = (up.b.len() / r, up.a.len() / r);
        // The update laid out as the tensor is stored ([out][in]), or its
        // transpose.
        let direct = (b_rows, a_cols) == (rows, cols);
        ensure!(
            direct || (a_cols, b_rows) == (rows, cols),
            "{}: update [{b_rows}, {a_cols}], tensor [{rows}, {cols}]",
            t.name
        );
        for i in 0..b_rows {
            for j in 0..a_cols {
                let d: f32 = (0..r).map(|k| up.b[i * r + k] * up.a[k * a_cols + j]).sum();
                let at = if direct { i * cols + j } else { j * cols + i };
                v[at] += up.scale * d;
            }
        }
        recode(dtype, bytes, &v)
    })?;
    Ok(changed)
}
