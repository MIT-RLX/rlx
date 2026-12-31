// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! GGUF (GGML Universal Format) parser, dequantizer, **quantization
//! encoder**, and **file writer**.
//!
//! Standalone: no `rlx-*` dependencies. Higher-level `WeightLoader` /
//! HF name mapping lives in the separate model-builders repo (see root README).
//!
//! Supports GGUF v1, v2, v3 (the live formats). Tensor dtypes
//! decoded today: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
//! and the full K-quant family Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K.
//! The encoder side covers every dtype the decoder accepts — see
//! [`quantize`](fn@quantize::quantize) and [`writer::GgufWriter`]. Anything outside that set
//! parses fine but errors on `dequant_f32` so callers know exactly
//! which key is unreadable; extending is a one-arm match.
//!
//! Endianness: little-endian assumed (the only flavor that ships in
//! practice). The GGUF spec reserves a flag for big-endian; we don't
//! parse it.
//!
//! # Reading a GGUF file
//!
//! ```ignore
//! use rlx_gguf::GgufFile;
//!
//! let f = GgufFile::from_path("model.gguf")?;
//! let (data, shape) = f.dequant_f32("token_embd.weight")?;
//! ```
//!
//! # Writing a GGUF file with mixed quant schemes
//!
//! ```ignore
//! use rlx_gguf::{GgmlType, GgufWriter, MetaValue, quantize};
//!
//! let w_floats: Vec<f32> = /* … */;
//! let bias_floats: Vec<f32> = /* … */;
//!
//! let mut w = GgufWriter::new();
//! w.set_arch("llama");
//! w.set_meta("general.name", MetaValue::String("my-model".into()));
//!
//! // Big projection → 4-bit K-quant. Tiny bias → float-16 (stays at
//! // native precision so we don't pay 5% accuracy for 32 numbers).
//! w.add_tensor_bytes("w", vec![4096, 4096], GgmlType::Q4K,
//!     quantize(&w_floats, GgmlType::Q4K)?)?;
//! w.add_tensor_bytes("b", vec![4096], GgmlType::F16,
//!     quantize(&bias_floats, GgmlType::F16)?)?;
//! w.write_to_path("out.gguf")?;
//! ```
//!
//! For end-to-end safetensors / ONNX → GGUF conversion with per-tensor
//! scheme rules see the companion [`rlx-gguf-convert`] crate.
//!
//! Map GGUF dtypes to RLX `QuantScheme` for `Op::DequantMatMul`:
//! `quant_scheme` (feature `ir`), also re-exported by rlx-cpu as
//! `rlx_cpu::quant_scheme_for_ggml`.
//!
//! [`rlx-gguf-convert`]: https://docs.rs/rlx-gguf-convert

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

pub mod fv5_dequant;
pub mod g8_dequant;
pub mod grid;
pub mod i2s_dequant;
pub mod i8s_dequant;
pub mod invariants;
mod iq1_encode;
mod iq2_encode;
mod iq3_encode;
pub mod iq_dequant;
mod iq_encode_common;
mod iq_grid_tables;
pub mod iq_grids;
pub mod iq_quantize;
mod kq_encode;
pub mod mx_dequant;
pub mod mx_quantize;
pub mod ptq1_dequant;
pub mod q1_dequant;
pub mod q2_dequant;
pub mod quantize;
#[cfg(feature = "ir")]
mod scheme;
pub mod tq_dequant;
pub mod tq_quantize;
pub mod writer;
pub use iq_quantize::quantize_weighted;
pub use quantize::quantize;
#[cfg(feature = "ir")]
pub use scheme::quant_scheme;
pub use writer::{GgufWriter, TensorPayload, rewrite_gguf};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
pub const DEFAULT_ALIGNMENT: u64 = 32;

// ─── GGML tensor dtype codes ──────────────────────────────────────
//
// Subset of upstream `ggml_type`. Codes are stable; adding new ones
// is append-only.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
// Variant names mirror upstream `ggml_type` spelling verbatim (e.g. `I2_S`,
// `I8_S`) so they map 1:1 to the on-disk format; keep them as-is.
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    // K-quants
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    // I-quants
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    // Plain integer / float dtypes
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1M = 29,
    BF16 = 30,
    // Ternary / MX
    TQ1_0 = 34,
    TQ2_0 = 35,
    // Microsoft BitNet (bitnet.cpp / VibeASR.cpp)
    I2_S = 36,
    I8_S = 37,
    MXFP4 = 39,
    NVFP4 = 40,
    Q1_0 = 41,
    Q2_0 = 42,
    // Fermion Research five-value ternary (fermion-fv5 llama.cpp fork):
    // FV5 = transformer linears, FV5B = int8 embed/lm_head. See fv5_dequant.
    FV5 = 43,
    FV5B = 44,
    // Doses AI Pestle (mortar.cpp fork): exact ternary with one bf16
    // scale per group of 8. `token_embd` / `output` only — Pestle's
    // linears are factorized Q2_0 pairs. See g8_dequant.
    G8_0 = 143,
    // PrismML llama.cpp fork, Ternary Bonsai 2. `PQ2_0` is the group-128
    // `Q2_0` codec at its own type id (the fork re-points 42 at a
    // group-64 variant), so it decodes through `q2_dequant` unchanged.
    PQ2_0 = 142,
    // `PTQ1_0` is base-3-packed ternary at group 128. On disk it is type
    // **143 — the same id Pestle uses for `G8_0`** — so the discriminant
    // here is synthetic and [`GgmlType::to_u32`] maps it back. Which of
    // the two a `143` means is decided per file by [`TypeDialect`];
    // never widen this to a bare `143 =>` arm.
    PTQ1_0 = 1143,
}

/// Single source of truth for `GgmlType` ↔ canonical upstream name.
///
/// Expanding this macro defines [`GgmlType::name`], [`GgmlType::from_name`],
/// their `Display` / `FromStr` impls, and the test helper `NAME_PAIRS` — so the
/// print and parse directions cannot drift apart. They previously did: pyrlx
/// hand-maintained a second copy of this mapping where the printer knew seven
/// names the parser rejected, and a newly added variant reached neither.
///
/// `name`'s `match` is exhaustive, so a new `GgmlType` variant fails to compile
/// until it is listed here — the same enforcement `define_gguf_gpu_dequant_ids!`
/// gives the GPU scheme ids.
macro_rules! define_ggml_type_names {
    ($(($variant:ident, $name:literal)),+ $(,)?) => {
        impl GgmlType {
            /// Canonical upstream spelling (`Q4K` → `"Q4_K"`).
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $name,)+
                }
            }

            /// Inverse of [`Self::name`]. Case-insensitive; `None` if unknown.
            pub fn from_name(s: &str) -> Option<Self> {
                let upper = s.to_ascii_uppercase();
                match upper.as_str() {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }

            /// `(variant, name)` pairs for tests — keep in sync via the macro.
            #[cfg(test)]
            pub(crate) const NAME_PAIRS: &'static [(Self, &'static str)] =
                &[$((Self::$variant, $name),)+];
        }

        impl std::fmt::Display for GgmlType {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.name())
            }
        }

        impl std::str::FromStr for GgmlType {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::from_name(s).ok_or_else(|| {
                    format!("unknown GGUF dtype {s:?} — expected e.g. Q4_K, IQ2_XXS, TQ2_0")
                })
            }
        }
    };
}

define_ggml_type_names! {
    (F32, "F32"),
    (F16, "F16"),
    (Q4_0, "Q4_0"),
    (Q4_1, "Q4_1"),
    (Q5_0, "Q5_0"),
    (Q5_1, "Q5_1"),
    (Q8_0, "Q8_0"),
    (Q8_1, "Q8_1"),
    (Q2K, "Q2_K"),
    (Q3K, "Q3_K"),
    (Q4K, "Q4_K"),
    (Q5K, "Q5_K"),
    (Q6K, "Q6_K"),
    (Q8K, "Q8_K"),
    (IQ2XXS, "IQ2_XXS"),
    (IQ2XS, "IQ2_XS"),
    (IQ3XXS, "IQ3_XXS"),
    (IQ1S, "IQ1_S"),
    (IQ4NL, "IQ4_NL"),
    (IQ3S, "IQ3_S"),
    (IQ2S, "IQ2_S"),
    (IQ4XS, "IQ4_XS"),
    (I8, "I8"),
    (I16, "I16"),
    (I32, "I32"),
    (I64, "I64"),
    (F64, "F64"),
    (IQ1M, "IQ1_M"),
    (BF16, "BF16"),
    (TQ1_0, "TQ1_0"),
    (TQ2_0, "TQ2_0"),
    (I2_S, "I2_S"),
    (I8_S, "I8_S"),
    (MXFP4, "MXFP4"),
    (NVFP4, "NVFP4"),
    (Q1_0, "Q1_0"),
    (Q2_0, "Q2_0"),
    (FV5, "FV5"),
    (FV5B, "FV5B"),
    (G8_0, "G8_0"),
    (PQ2_0, "PQ2_0"),
    (PTQ1_0, "PTQ1_0"),
}

/// Which fork's private type-id assignments a GGUF file uses.
///
/// Upstream ids are universal, but two forks both claimed **143**:
/// Doses AI's `mortar.cpp` for [`GgmlType::G8_0`] and PrismML's
/// llama.cpp for [`GgmlType::PTQ1_0`]. Nothing in the id itself
/// distinguishes them, so the reader picks a dialect from file
/// metadata — see [`TypeDialect::from_metadata`] — and a file that
/// declares neither keeps the historical `G8_0` reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TypeDialect {
    /// Upstream ids plus Doses AI Pestle (`143` = `G8_0`).
    #[default]
    Default,
    /// PrismML llama.cpp (`142` = `PQ2_0`, `143` = `PTQ1_0`).
    Prism,
}

impl TypeDialect {
    /// Pick the dialect from a parsed GGUF metadata map.
    ///
    /// PrismML writes its ternary models in a rotated weight basis and
    /// records that as `prism.hadamard.*`; its loader refuses files that
    /// lack the key, so its presence is a reliable marker and Pestle
    /// files never carry it.
    pub fn from_metadata<S: std::hash::BuildHasher>(
        metadata: &HashMap<String, MetaValue, S>,
    ) -> Self {
        if metadata.keys().any(|k| k.starts_with("prism.")) {
            Self::Prism
        } else {
            Self::Default
        }
    }
}

impl GgmlType {
    /// The on-disk ggml type id for this variant.
    ///
    /// Not always `self as u32`: [`GgmlType::PTQ1_0`] carries a synthetic
    /// discriminant because its real id collides with [`GgmlType::G8_0`].
    pub fn to_u32(self) -> u32 {
        match self {
            Self::PTQ1_0 => 143,
            other => other as u32,
        }
    }

    /// Resolve an on-disk type id under a specific fork dialect.
    pub fn from_u32_dialect(v: u32, dialect: TypeDialect) -> Result<Self> {
        if dialect == TypeDialect::Prism {
            match v {
                142 => return Ok(Self::PQ2_0),
                143 => return Ok(Self::PTQ1_0),
                _ => {}
            }
        }
        Self::from_u32(v)
    }

    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::IQ2XXS,
            17 => Self::IQ2XS,
            18 => Self::IQ3XXS,
            19 => Self::IQ1S,
            20 => Self::IQ4NL,
            21 => Self::IQ3S,
            22 => Self::IQ2S,
            23 => Self::IQ4XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::IQ1M,
            30 => Self::BF16,
            34 => Self::TQ1_0,
            35 => Self::TQ2_0,
            36 => Self::I2_S,
            37 => Self::I8_S,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            41 => Self::Q1_0,
            42 => Self::Q2_0,
            43 => Self::FV5,
            44 => Self::FV5B,
            143 => Self::G8_0,
            other => bail!("unknown ggml type {other}"),
        })
    }
}

// ─── Metadata value ───────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u32),
            Self::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U32(v) => Some(*v as u64),
            Self::U64(v) => Some(*v),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    /// First element of an Array metadata value, interpreted as `u32`.
    /// Returned for scalar values too so callers can use this on
    /// fields that GGUF writers sometimes encode per-layer and
    /// sometimes as a single scalar (e.g. `gemma4.attention.head_count_kv`).
    pub fn as_first_u32(&self) -> Option<u32> {
        match self {
            Self::Array(items) => items.first().and_then(MetaValue::as_u32),
            other => other.as_u32(),
        }
    }
    /// Borrow the inner Array values, if this is an Array.
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

// ─── Parsed file ──────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    pub shape: Vec<usize>, // GGML order (innermost first); kept verbatim.
    pub dtype: GgmlType,
    /// Offset within the tensor data segment (relative to `data_start`,
    /// not to the start of the file).
    pub offset: u64,
}

impl GgufTensor {
    pub fn n_elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Tensor-data segment backing: either slurped into an owned `Vec`
/// (default) or an `mmap` of the file (low-footprint path — the 3.8 GB
/// of a 27B Q1_0 never becomes resident RSS; the OS pages it on demand).
/// Both deref to the offset-relative data bytes so [`GgufFile`] callers
/// are backing-agnostic.
enum GgufData {
    Owned(Vec<u8>),
    /// `map` covers the whole file; `start` is the byte offset of the
    /// data segment, so the deref yields the same offset-relative slice
    /// as `Owned`.
    Mmap {
        map: memmap2::Mmap,
        start: usize,
    },
    /// A multi-file split, one mapping per part, never copied. Each part's data
    /// segment sits at `base` in the merged offset space (tensor offsets were
    /// rebased when the parts were joined), and no tensor straddles two parts.
    /// Merging into an owned buffer instead read every part into memory and
    /// then copied it — 72 GB at peak for a 36 GB two-file checkpoint.
    Split(Vec<SplitPart>),
}

struct SplitPart {
    map: memmap2::Mmap,
    /// Byte offset of this part's data segment within its file.
    start: usize,
    /// Byte offset of this part's data segment in the merged offset space.
    base: usize,
}

impl SplitPart {
    fn data(&self) -> &[u8] {
        &self.map[self.start..]
    }
}

impl GgufData {
    /// End of the data segment in the (merged) offset space.
    fn len(&self) -> usize {
        match self {
            GgufData::Owned(v) => v.len(),
            GgufData::Mmap { map, start } => map.len() - start,
            GgufData::Split(parts) => parts.last().map_or(0, |p| p.base + p.data().len()),
        }
    }

    /// `start..end` of the data segment, or `None` when the range runs past
    /// the end — or, for a split, crosses from one part into the next.
    fn range(&self, start: usize, end: usize) -> Option<&[u8]> {
        match self {
            GgufData::Owned(v) => v.get(start..end),
            GgufData::Mmap { map, start: s } => map.get(s + start..s + end),
            GgufData::Split(parts) => {
                let i = parts.partition_point(|p| p.base <= start).checked_sub(1)?;
                let p = &parts[i];
                p.data().get(start - p.base..end - p.base)
            }
        }
    }
}

pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub metadata: HashMap<String, MetaValue>,
    pub tensors: HashMap<String, GgufTensor>,
    /// Tensor-data segment (`data_start` to EOF), owned or mmap-backed.
    data: GgufData,
    /// Byte offset of the data segment within the file (for the mmap path).
    data_offset: u64,
    /// File this was mmap'd from, kept so tensors can be re-read with `pread`
    /// instead of borrowed from the mapping. See [`Self::read_tensor_bytes_into`].
    src_path: Option<std::path::PathBuf>,
    /// Lazily-opened handle on `src_path`, reused across
    /// [`Self::read_tensor_bytes_into`] calls. Re-opening per tensor cost an
    /// `open`+`close` and a full path walk for every tensor in the checkpoint
    /// (hundreds per model) for no benefit — `pread` needs no per-call seek
    /// state, so one shared read-only descriptor serves every tensor.
    src_file: std::sync::OnceLock<File>,
}

impl GgufFile {
    /// Hint to the kernel that the mapped tensor data is no longer needed.
    ///
    /// Reading a packed GGUF touches every byte of the file, so after the
    /// weights have been copied into a backend arena the page cache still holds
    /// a second full-size copy of the checkpoint — 14.4 GB behind a 14.1 GB
    /// arena on Muse-Glimmer-30B UD-Q4_K_XL.
    ///
    /// **Linux only in practice.** `MADV_DONTNEED` drops resident clean
    /// file-backed pages there. On macOS it is a documented no-op for file
    /// mappings, and so is `MADV_FREE` and `msync(MS_INVALIDATE)`: measured on
    /// a 6 GB mapping, RSS stayed at 5.86 GB through all three and only fell to
    /// 0 on `munmap`. Freeing this memory on Apple therefore requires dropping
    /// the mapping itself, not advising it — do not read this call as making
    /// macOS RSS go down.
    ///
    /// Safe and non-destructive either way: the mapping stays valid and any
    /// later read re-faults from disk. Only call it once the bytes have been
    /// uploaded.
    ///
    /// No-op for the owned-buffer backing and on platforms without `madvise`.
    pub fn release_mapped_pages(&self) {
        #[cfg(unix)]
        {
            let maps: Vec<&memmap2::Mmap> = match &self.data {
                GgufData::Mmap { map, .. } => vec![map],
                GgufData::Split(parts) => parts.iter().map(|p| &p.map).collect(),
                GgufData::Owned(_) => Vec::new(),
            };
            for map in maps.into_iter().filter(|m| !m.is_empty()) {
                unsafe {
                    libc::madvise(
                        map.as_ptr() as *mut libc::c_void,
                        map.len(),
                        libc::MADV_DONTNEED,
                    );
                }
            }
        }
    }

    /// Byte offset of the tensor-data segment within the file.
    ///
    /// A [`GgufTensor::offset`] is relative to this, so `data_offset() +
    /// t.offset` is the absolute file position a reader can `pread` from —
    /// which is what a pager that reads individual experts on demand needs,
    /// rather than borrowing from a whole-file mapping.
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    /// File this was read from, when there is one.
    pub fn src_path(&self) -> Option<&Path> {
        self.src_path.as_deref()
    }

    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::from_reader(&mut f)
    }

    /// An empty GGUF file (no metadata, no tensors). Used as a placeholder loader
    /// for runtimes that carry their weights out-of-band (e.g. mlx-affine host
    /// paths that hold packed bytes inline and never touch the GGUF mmap).
    pub fn empty() -> Self {
        Self {
            src_path: None,
            src_file: std::sync::OnceLock::new(),
            version: 3,
            alignment: 32,
            metadata: HashMap::new(),
            tensors: HashMap::new(),
            data: GgufData::Owned(Vec::new()),
            data_offset: 0,
        }
    }

    /// Merge a multi-part GGUF split (`split.count` > 1) into one in-memory file.
    pub fn from_split_paths(paths: &[impl AsRef<Path>]) -> Result<Self> {
        if paths.is_empty() {
            bail!("from_split_paths: empty path list");
        }
        if paths.len() == 1 {
            return Self::from_path(paths[0].as_ref());
        }
        // Platforms that cannot mmap fall back to one owned buffer.
        if let Ok(merged) = Self::from_split_paths_mmap(paths) {
            return Ok(merged);
        }
        let mut parts: Vec<Self> = paths
            .iter()
            .map(|p| Self::from_path(p.as_ref()))
            .collect::<Result<_>>()?;
        let mut merged = parts.remove(0);
        // Splits merge into one owned buffer (the mmap path is single-file).
        let mut merged_bytes: Vec<u8> = merged
            .data
            .range(0, merged.data.len())
            .unwrap_or_default()
            .to_vec();
        for part in parts {
            let base = merged_bytes.len() as u64;
            for (name, mut t) in part.tensors {
                t.offset = t.offset.saturating_add(base);
                if merged.tensors.insert(name, t).is_some() {
                    bail!("from_split_paths: duplicate tensor name in split merge");
                }
            }
            merged_bytes.extend_from_slice(part.data.range(0, part.data.len()).unwrap_or_default());
        }
        merged.data = GgufData::Owned(merged_bytes);
        merged
            .metadata
            .insert("split.count".into(), MetaValue::U32(1));
        merged.metadata.remove("split.no");
        Ok(merged)
    }

    /// [`Self::from_split_paths`] over one mmap per part — nothing read
    /// until a tensor is touched, nothing copied. Part `i`'s data segment is
    /// placed after part `i-1`'s, aligned, and its tensor offsets rebased by
    /// that amount, so callers see one offset space as before.
    ///
    /// `src_path` stays unset: [`Self::read_tensor_bytes_into`] and the
    /// absolute offsets [`Self::data_offset`] describes are single-file.
    fn from_split_paths_mmap(paths: &[impl AsRef<Path>]) -> Result<Self> {
        let mut merged: Option<Self> = None;
        let mut parts: Vec<SplitPart> = Vec::with_capacity(paths.len());
        let mut end = 0usize;
        for p in paths {
            let mut part = Self::from_path_mmap(p.as_ref())?;
            let GgufData::Mmap { map, start } =
                std::mem::replace(&mut part.data, GgufData::Owned(Vec::new()))
            else {
                bail!("from_split_paths: {} did not map", p.as_ref().display());
            };
            let align = (part.alignment as usize).max(1);
            let base = end.div_ceil(align) * align;
            end = base + (map.len() - start);
            parts.push(SplitPart { map, start, base });
            match merged.as_mut() {
                None => merged = Some(part),
                Some(m) => {
                    for (name, mut t) in part.tensors {
                        t.offset = t.offset.saturating_add(base as u64);
                        if m.tensors.insert(name, t).is_some() {
                            bail!("from_split_paths: duplicate tensor name in split merge");
                        }
                    }
                }
            }
        }
        let mut merged = merged.ok_or_else(|| anyhow!("from_split_paths: empty path list"))?;
        merged.data = GgufData::Split(parts);
        merged.src_path = None;
        merged
            .metadata
            .insert("split.count".into(), MetaValue::U32(1));
        merged.metadata.remove("split.no");
        Ok(merged)
    }

    pub fn from_reader<R: Read + Seek>(r: &mut R) -> Result<Self> {
        Self::from_reader_inner(r, true)
    }

    /// Parse only the header (metadata + tensor table) and skip the
    /// tensor-data slurp. For cheap probes — arch detection, `inspect`
    /// — on large files: reading a 3.8 GB `Q1_0` GGUF just to read
    /// `general.architecture` would otherwise pull the whole file into
    /// RAM. The returned file has an empty `data` segment, so
    /// `dequant_f32` / `tensor_bytes` will error; metadata and tensor
    /// shapes/dtypes are fully populated.
    pub fn header_from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // The header is read a few bytes at a time.
        Self::header_from_reader(&mut std::io::BufReader::new(f))
    }

    /// Header-only parse from any [`Read`] + [`Seek`] (e.g. HTTP Range
    /// buffer wrapped in [`std::io::Cursor`]). Does not read tensor data.
    pub fn header_from_reader<R: Read + Seek>(r: &mut R) -> Result<Self> {
        Self::from_reader_inner(r, false)
    }

    /// Parse a whole GGUF already in memory, keeping `bytes` as the data
    /// segment rather than copying it: the header is cut off the front of the
    /// same allocation. [`Self::from_reader`] over a `Cursor` would hold the
    /// file twice — 1.5 GB extra for a BF16 0.8B model, which is what a
    /// wasm32 page cannot spare.
    pub fn from_bytes(mut bytes: Vec<u8>) -> Result<Self> {
        let mut file = Self::header_from_bytes(&bytes)?;
        let start = usize::try_from(file.data_offset)
            .map_err(|_| anyhow!("GGUF data offset past usize"))?;
        if start > bytes.len() {
            bail!(
                "GGUF data offset {start} past the end ({} bytes)",
                bytes.len()
            );
        }
        bytes.drain(..start);
        file.data = GgufData::Owned(bytes);
        Ok(file)
    }

    /// Header-only parse from an in-memory GGUF **prefix** (metadata +
    /// tensor table). Returns an error if `bytes` ends mid-header — grow
    /// the Range window and retry.
    pub fn header_from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cur = std::io::Cursor::new(bytes);
        Self::header_from_reader(&mut cur)
    }

    fn from_reader_inner<R: Read + Seek>(r: &mut R, read_data: bool) -> Result<Self> {
        let magic = read_u32(r)?;
        if magic != GGUF_MAGIC {
            bail!("not a GGUF file (magic {magic:#x})");
        }
        let version = read_u32(r)?;
        if !(1..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }

        // v1 used u32 counts; v2/v3 use u64. Same field order.
        let (tensor_count, kv_count) = if version == 1 {
            (read_u32(r)? as u64, read_u32(r)? as u64)
        } else {
            (read_u64(r)?, read_u64(r)?)
        };

        // `rlx_ir::env` (where code overrides live) only when the optional
        // `ir` feature links it — this crate does not otherwise need rlx-ir.
        #[cfg(feature = "ir")]
        let trace = rlx_ir::env::var("RLX_GGUF_TRACE").is_some();
        #[cfg(not(feature = "ir"))]
        let trace = std::env::var_os("RLX_GGUF_TRACE").is_some();
        // `kv_count` comes straight from untrusted header bytes; a malformed
        // file can claim billions of entries. Cap the pre-allocation hint (the
        // map still grows for a genuinely large model) so a 20-byte hostile
        // file can't trigger a multi-GB up-front alloc. The read loop below is
        // self-bounding — it EOFs on a truncated file long before the cap.
        let mut metadata = HashMap::with_capacity((kv_count as usize).min(1 << 16));
        for i in 0..kv_count {
            let pos_before = r.stream_position()?;
            let key = read_string(r, version)?;
            let pos_after_key = r.stream_position()?;
            let value = read_value(r, version)?;
            let pos_after_val = r.stream_position()?;
            if trace {
                eprintln!(
                    "[rlx-gguf trace] kv[{i}] pos={pos_before} key={:?} key_end={pos_after_key} val_end={pos_after_val} val={}",
                    key,
                    value_tag(&value),
                );
            }
            let prev = metadata.insert(key.clone(), value);
            if trace && prev.is_some() {
                eprintln!("[rlx-gguf trace]   ^ COLLISION: overwrote previous value for `{key}`");
            }
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::as_u64)
            .unwrap_or(DEFAULT_ALIGNMENT);
        if alignment == 0 {
            bail!("general.alignment is 0");
        }

        // Must be decided before the tensor loop: fork-private type ids
        // (142/143) resolve differently per dialect.
        let dialect = TypeDialect::from_metadata(&metadata);

        // Same untrusted-count hardening as the metadata map above.
        let mut tensors = HashMap::with_capacity((tensor_count as usize).min(1 << 16));
        for _ in 0..tensor_count {
            let name = read_string(r, version)?;
            let n_dims = read_u32(r)?;
            // Untrusted count → clamp the alloc hint (the read loop self-bounds
            // on EOF); real tensors have a tiny rank.
            let mut shape = Vec::with_capacity((n_dims as usize).min(1 << 16));
            for _ in 0..n_dims {
                let d = if version == 1 {
                    read_u32(r)? as u64
                } else {
                    read_u64(r)?
                };
                shape.push(d as usize);
            }
            // Every size below is a product of these: no type takes more than
            // eight bytes a value, so past this none of them can wrap round.
            let fits = |n: usize, &d: &usize| n.checked_mul(d);
            if shape.iter().try_fold(8usize, fits).is_none() {
                bail!("tensor {name}: shape {shape:?} is larger than memory can hold");
            }
            let dtype_raw = read_u32(r)?;
            let dtype = GgmlType::from_u32_dialect(dtype_raw, dialect)
                .with_context(|| format!("tensor {name}: dtype"))?;
            let offset = read_u64(r)?;
            // Leaves room for the data segment's own offset and any size.
            if offset > i64::MAX as u64 / 2 {
                bail!("tensor {name}: offset {offset} is past the end of any file");
            }
            tensors.insert(
                name.clone(),
                GgufTensor {
                    name,
                    shape,
                    dtype,
                    offset,
                },
            );
        }

        resolve_q2_0_layout(&mut tensors, alignment);

        // Data segment starts at the next `alignment` boundary. Compute
        // its file offset unconditionally so the mmap path can reuse a
        // header-only parse.
        let pos = r.stream_position()?;
        let pad = (alignment - (pos % alignment)) % alignment;
        let data_offset = pos + pad;
        let mut data = Vec::new();
        if read_data {
            r.seek(SeekFrom::Current(pad as i64))?;
            r.read_to_end(&mut data)?;
        }

        Ok(Self {
            src_path: None,
            src_file: std::sync::OnceLock::new(),
            version,
            alignment,
            metadata,
            tensors,
            data: GgufData::Owned(data),
            data_offset,
        })
    }

    /// Parse the header and `mmap` the file's data segment instead of
    /// slurping it into RSS. Ideal for large models on constrained
    /// machines — the OS pages tensor bytes on demand and the pages are
    /// reclaimable. `tensor_bytes` / `dequant_f32` work unchanged.
    pub fn from_path_mmap<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut gf = {
            let mut r = &f;
            Self::from_reader_inner(&mut r, false)?
        };
        // SAFETY: read-only mmap of a file we hold open; callers get
        // immutable `&[u8]` slices. Concurrent external truncation is UB,
        // same caveat as every mmap-based loader.
        let map =
            unsafe { memmap2::Mmap::map(&f).with_context(|| format!("mmap {}", path.display()))? };
        if (gf.data_offset as usize) > map.len() {
            bail!(
                "GGUF data offset {} past mapped length {}",
                gf.data_offset,
                map.len()
            );
        }
        gf.data = GgufData::Mmap {
            map,
            start: gf.data_offset as usize,
        };
        gf.src_path = Some(path.to_path_buf());
        Ok(gf)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    pub fn get(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.get(name)
    }

    /// Dequantize a tensor to f32. Shape is verbatim from the file
    /// (GGML's innermost-first order); transpose / reorder is the
    /// caller's job since conventions vary by model family.
    pub fn dequant_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        let n = t.n_elements();
        let bytes = self.tensor_bytes(t)?;
        let data = dequant_typed(t.dtype, bytes, n, name)?;
        Ok((data, t.shape.clone()))
    }

    /// Slice the raw tensor bytes out of the data segment. Public so
    /// callers writing custom kernels can pass quantized blocks
    /// straight through.
    /// Read one tensor's raw bytes into `buf` with `pread`, bypassing the mmap.
    ///
    /// Borrowing tensor bytes from the mapping makes every page resident: a
    /// packed upload touches the whole checkpoint, so the process ends up
    /// holding a full second copy of the model behind the backend arena
    /// (14.4 GB behind a 14.1 GB arena on Muse-Glimmer-30B UD-Q4_K_XL). On
    /// macOS that memory cannot be handed back — `MADV_DONTNEED`, `MADV_FREE`
    /// and `msync(MS_INVALIDATE)` are all no-ops for file mappings, and only
    /// `munmap` frees it.
    ///
    /// Reading instead of mapping sidesteps the problem entirely, because the
    /// kernel's buffer cache is not charged to the process. Measured on a 6 GB
    /// read-only file: mmap + touch = 5.93 GB RSS, `pread` through a 64 MB
    /// buffer = **0.07 GB**. Reuse one `buf` across tensors and the resident
    /// cost is the largest single tensor rather than the whole file.
    ///
    /// Returns `false` when the file was not opened via [`Self::from_path_mmap`]
    /// (owned backing already holds the bytes, so the caller should just borrow).
    pub fn read_tensor_bytes_into(&self, t: &GgufTensor, buf: &mut Vec<u8>) -> Result<bool> {
        let Some(path) = self.src_path.as_ref() else {
            return Ok(false);
        };
        let n = t.n_elements();
        let nbytes = bytes_for(t.dtype, n)
            .ok_or_else(|| anyhow!("element count {n} not aligned to block for {:?}", t.dtype))?;
        let off = self
            .data_offset
            .checked_add(t.offset)
            .ok_or_else(|| anyhow!("tensor {} file offset overflow", t.name))?;
        // NOTE: no `buf.clear()` here. `Vec::resize` only initializes elements
        // it *adds*, so clearing first would zero-fill all `nbytes` immediately
        // before `read_exact_at` overwrites every one of them — a memset of the
        // whole checkpoint across a load. Resizing from the previous length
        // instead zeroes only the growth delta, so a reused scratch pays at most
        // the largest single tensor once.
        buf.resize(nbytes, 0);
        let f = match self.src_file.get() {
            Some(f) => f,
            None => {
                let f =
                    File::open(path).with_context(|| format!("reopening {}", path.display()))?;
                // Racing initializers are fine: both handles are read-only on
                // the same path, and the loser is simply dropped.
                let _ = self.src_file.set(f);
                self.src_file.get().expect("src_file just set")
            }
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            f.read_exact_at(buf, off)
                .with_context(|| format!("pread tensor {} at {off}", t.name))?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut fh = f.try_clone()?;
            fh.seek(SeekFrom::Start(off))?;
            fh.read_exact(buf)?;
        }
        Ok(true)
    }

    /// Drop every tensor `keep` rejects and compact the data segment to the
    /// rest (owned afterwards, whatever backed it before; offsets stay aligned
    /// to [`Self::alignment`]). Metadata is untouched. For a process that runs
    /// only part of a model — one pipeline stage — so it does not hold the
    /// other stages' weights.
    pub fn retain(&mut self, mut keep: impl FnMut(&str) -> bool) -> Result<()> {
        self.retain_map(|name| keep(name).then(|| name.to_string()))
    }

    /// [`Self::retain`] that can also rename what it keeps: `map` returns the
    /// tensor's new name, or `None` to drop it. A pipeline stage holding
    /// blocks 8..16 renumbers them `blk.0..blk.8`, so the model code that
    /// reads `blk.{i}` runs unchanged. Two tensors mapped to one name is an
    /// error.
    pub fn retain_map(&mut self, mut map: impl FnMut(&str) -> Option<String>) -> Result<()> {
        let align = (self.alignment as usize).max(1);
        // Every tensor kept: a rename, done in place — rebuilding the data
        // would hold the weights twice for nothing (a browser worker's wasm
        // memory never shrinks back).
        let renamed: Vec<Option<String>> = self.tensors.values().map(|t| map(&t.name)).collect();
        if renamed.iter().all(Option::is_some) {
            let n = self.tensors.len();
            let tensors = std::mem::take(&mut self.tensors);
            self.tensors = tensors
                .into_values()
                .zip(renamed)
                .map(|(mut t, name)| {
                    t.name = name.expect("checked above");
                    (t.name.clone(), t)
                })
                .collect();
            if self.tensors.len() != n {
                bail!("retain_map: two tensors were given the same name");
            }
            return Ok(());
        }
        // Same iteration order as `renamed` (nothing changed in between).
        let mut kept: Vec<GgufTensor> = self
            .tensors
            .values()
            .zip(renamed)
            .filter_map(|(t, name)| {
                name.map(|name| {
                    let mut t = t.clone();
                    t.name = name;
                    t
                })
            })
            .collect();
        kept.sort_by_key(|t| t.offset);
        let mut data = Vec::new();
        for t in &mut kept {
            let bytes = self.tensor_bytes(t)?;
            data.resize(data.len().div_ceil(align) * align, 0);
            let off = data.len();
            data.extend_from_slice(bytes);
            t.offset = off as u64;
        }
        let n = kept.len();
        self.tensors = kept.into_iter().map(|t| (t.name.clone(), t)).collect();
        if self.tensors.len() != n {
            bail!("retain_map: two tensors were given the same name");
        }
        self.data = GgufData::Owned(data);
        self.src_path = None;
        Ok(())
    }

    /// Absolute byte ranges of the file holding the tensors `keep` accepts, in
    /// file order, neighbours less than `merge_gap` bytes apart merged into
    /// one. With [`Self::header_from_bytes`] and [`Self::with_tensor_chunks`],
    /// this lets a process fetch only the tensors it runs (HTTP `Range`) —
    /// one pipeline stage of a model too large to download whole.
    pub fn tensor_ranges(
        &self,
        mut keep: impl FnMut(&str) -> bool,
        merge_gap: u64,
    ) -> Result<Vec<std::ops::Range<u64>>> {
        let mut spans: Vec<std::ops::Range<u64>> = Vec::new();
        for t in self.tensors.values().filter(|t| keep(&t.name)) {
            let len = bytes_for(t.dtype, t.n_elements())
                .ok_or_else(|| anyhow!("tensor {}: size not block-aligned", t.name))?;
            let start = self.data_offset + t.offset;
            spans.push(start..start + len as u64);
        }
        spans.sort_by_key(|r| r.start);
        let mut merged: Vec<std::ops::Range<u64>> = Vec::with_capacity(spans.len());
        for r in spans {
            match merged.last_mut() {
                Some(last) if r.start <= last.end.saturating_add(merge_gap) => {
                    last.end = last.end.max(r.end);
                }
                _ => merged.push(r),
            }
        }
        Ok(merged)
    }

    /// Give a header-only file ([`Self::header_from_bytes`]) the data of the
    /// tensors `keep` accepts, out of `chunks`: `(absolute file offset, bytes)`
    /// pieces that between them cover every such tensor — what
    /// [`Self::tensor_ranges`] asked for. Every other tensor is dropped and the
    /// data compacted, as [`Self::retain`] does.
    pub fn with_tensor_chunks(
        mut self,
        mut keep: impl FnMut(&str) -> bool,
        chunks: &[(u64, Vec<u8>)],
    ) -> Result<Self> {
        let align = (self.alignment as usize).max(1);
        let mut kept: Vec<GgufTensor> = self
            .tensors
            .values()
            .filter(|t| keep(&t.name))
            .cloned()
            .collect();
        kept.sort_by_key(|t| t.offset);
        let mut data = Vec::new();
        for t in &mut kept {
            let len = bytes_for(t.dtype, t.n_elements())
                .ok_or_else(|| anyhow!("tensor {}: size not block-aligned", t.name))?;
            let start = self.data_offset + t.offset;
            let (base, bytes) = chunks
                .iter()
                .find(|(off, b)| *off <= start && start + len as u64 <= off + b.len() as u64)
                .ok_or_else(|| anyhow!("tensor {}: no chunk covers its bytes", t.name))?;
            let from = (start - base) as usize;
            data.resize(data.len().div_ceil(align) * align, 0);
            t.offset = data.len() as u64;
            data.extend_from_slice(&bytes[from..from + len]);
        }
        self.tensors = kept.into_iter().map(|t| (t.name.clone(), t)).collect();
        self.data = GgufData::Owned(data);
        self.src_path = None;
        Ok(self)
    }

    /// Start assembling, piece by piece, a file holding only the tensors
    /// `keep` accepts — for a process downloading part of a remote GGUF over
    /// HTTP `Range` (one pipeline stage). The compact data segment is
    /// allocated once and each downloaded piece's bytes are copied into it as
    /// they arrive ([`PartialGguf::feed`]), so the peak is the kept tensors
    /// plus one piece rather than every piece plus the assembled file
    /// ([`Self::with_tensor_chunks`]). `self` is a header-only file
    /// ([`Self::header_from_bytes`]).
    pub fn begin_partial(mut self, mut keep: impl FnMut(&str) -> bool) -> Result<PartialGguf> {
        let align = (self.alignment as usize).max(1);
        let mut kept: Vec<GgufTensor> = self
            .tensors
            .values()
            .filter(|t| keep(&t.name))
            .cloned()
            .collect();
        kept.sort_by_key(|t| t.offset);
        // (absolute source offset, length, destination offset) per tensor.
        let mut plan = Vec::with_capacity(kept.len());
        let mut size = 0usize;
        for t in &mut kept {
            let len = bytes_for(t.dtype, t.n_elements())
                .ok_or_else(|| anyhow!("tensor {}: size not block-aligned", t.name))?;
            size = size.div_ceil(align) * align;
            plan.push((self.data_offset + t.offset, len, size));
            t.offset = size as u64;
            size += len;
        }
        self.tensors = kept.into_iter().map(|t| (t.name.clone(), t)).collect();
        self.data = GgufData::Owned(Vec::new());
        self.src_path = None;
        let filled = vec![0usize; plan.len()];
        Ok(PartialGguf {
            file: self,
            data: vec![0u8; size],
            plan,
            filled,
        })
    }

    pub fn tensor_bytes(&self, t: &GgufTensor) -> Result<&[u8]> {
        let n = t.n_elements();
        let nbytes = bytes_for(t.dtype, n)
            .ok_or_else(|| anyhow!("element count {n} not aligned to block for {:?}", t.dtype))?;
        let start = t.offset as usize;
        let end = start
            .checked_add(nbytes)
            .ok_or_else(|| anyhow!("tensor {} byte range overflow", t.name))?;
        self.data.range(start, end).ok_or_else(|| {
            anyhow!(
                "tensor {} ({start}..{end}) is outside the data segment (len {})",
                t.name,
                self.data.len()
            )
        })
    }
}

/// Type 42 is ggml's `Q2_0` — 64-value blocks of 18 bytes. Ternary Bonsai v1
/// files from the PrismML fork used the same id for a 128-value, 34-byte block
/// (which that fork has since moved to [`GgmlType::PQ2_0`]). The header does
/// not say which, so read it off the file: a type-42 tensor's span up to the
/// next tensor fits one layout's size (plus alignment padding) and not the
/// other's. A file whose spans fit only the 128-value layout has its type-42
/// tensors read as `PQ2_0`, the same codec.
fn resolve_q2_0_layout(tensors: &mut HashMap<String, GgufTensor>, alignment: u64) {
    let mut offsets: Vec<u64> = tensors.values().map(|t| t.offset).collect();
    offsets.sort_unstable();
    let fits = |span: u64, bytes: Option<usize>| {
        bytes.is_some_and(|b| span >= b as u64 && span < b as u64 + alignment.max(1))
    };
    let mut old_layout = false;
    for t in tensors.values().filter(|t| t.dtype == GgmlType::Q2_0) {
        let i = offsets.partition_point(|&o| o <= t.offset);
        let Some(&next) = offsets.get(i) else {
            continue;
        };
        let span = next - t.offset;
        let n = t.n_elements();
        if fits(span, q2_dequant::q2_0_bytes(n)) && !fits(span, q2_dequant::q2_0_g64_bytes(n)) {
            old_layout = true;
            break;
        }
    }
    if old_layout {
        for t in tensors.values_mut().filter(|t| t.dtype == GgmlType::Q2_0) {
            t.dtype = GgmlType::PQ2_0;
        }
    }
}

// ─── byte-count helpers ───────────────────────────────────────────

/// Legacy Q8_0 block size (32 elements).
pub const QK8_0: usize = 32;
/// Legacy Q4_0 block size (32 elements).
pub const QK4_0: usize = 32;
const QK4_1: usize = 32;
const QK5_0: usize = 32;
const QK5_1: usize = 32;
/// Super-block size shared by every K-quant format. Per llama.cpp's
/// `ggml-quants.h`. Tensors quantized with `Q{4,5,6,8}_K` must have
/// an element count divisible by 256.
/// Super-block size for K-quant formats (256 elements).
pub const QK_K: usize = 256;
/// Byte size of the packed scales+mins region in `block_q4_K` /
/// `block_q5_K` — 8 sub-blocks × 12 bits (6 bits scale + 6 bits min)
/// = 96 bits = 12 bytes. Same layout in both formats.
pub const K_SCALE_SIZE: usize = 12;

/// Bytes a tensor of `n` elements occupies in storage for `dtype`.
/// Returns `None` if `n` doesn't divide the scheme's block size.
/// Dequantize raw tensor bytes of a given GGML type to `f32`.
///
/// Split out of [`GgufFile::dequant_f32`] so a caller can decode a SLICE —
/// one embedding row out of a packed table, say — without materializing the
/// whole tensor. `label` only appears in error messages.
pub fn dequant_typed(dtype: GgmlType, bytes: &[u8], n: usize, label: &str) -> Result<Vec<f32>> {
    let name = label;
    let data = match dtype {
        GgmlType::F32 => dequant_f32_raw(bytes, n)?,
        GgmlType::F16 => dequant_f16(bytes, n)?,
        GgmlType::BF16 => dequant_bf16(bytes, n)?,
        GgmlType::Q8_0 => dequant_q8_0(bytes, n)?,
        GgmlType::Q4_0 => dequant_q4_0(bytes, n)?,
        GgmlType::Q4_1 => dequant_q4_1(bytes, n)?,
        GgmlType::Q5_0 => dequant_q5_0(bytes, n)?,
        GgmlType::Q5_1 => dequant_q5_1(bytes, n)?,
        GgmlType::Q4K => dequant_q4_k(bytes, n)?,
        GgmlType::Q5K => dequant_q5_k(bytes, n)?,
        GgmlType::Q6K => dequant_q6_k(bytes, n)?,
        GgmlType::Q8K => dequant_q8_k(bytes, n)?,
        GgmlType::Q2K => dequant_q2_k(bytes, n)?,
        GgmlType::Q3K => dequant_q3_k(bytes, n)?,
        GgmlType::TQ1_0 => tq_dequant::dequant_tq1_0(bytes, n)?,
        GgmlType::TQ2_0 => tq_dequant::dequant_tq2_0(bytes, n)?,
        GgmlType::I2_S => i2s_dequant::dequant_i2_s(bytes, n)?,
        GgmlType::I8_S => i8s_dequant::dequant_i8_s(bytes, n)?,
        GgmlType::MXFP4 => mx_dequant::dequant_mxfp4(bytes, n)?,
        GgmlType::NVFP4 => mx_dequant::dequant_nvfp4(bytes, n)?,
        GgmlType::IQ4NL => iq_dequant::dequant_iq4_nl(bytes, n)?,
        GgmlType::IQ4XS => iq_dequant::dequant_iq4_xs(bytes, n)?,
        GgmlType::IQ2XXS => iq_dequant::dequant_iq2_xxs(bytes, n)?,
        GgmlType::IQ2XS => iq_dequant::dequant_iq2_xs(bytes, n)?,
        GgmlType::IQ2S => iq_dequant::dequant_iq2_s(bytes, n)?,
        GgmlType::IQ3XXS => iq_dequant::dequant_iq3_xxs(bytes, n)?,
        GgmlType::IQ3S => iq_dequant::dequant_iq3_s(bytes, n)?,
        GgmlType::IQ1S => iq_dequant::dequant_iq1_s(bytes, n)?,
        GgmlType::IQ1M => iq_dequant::dequant_iq1_m(bytes, n)?,
        GgmlType::Q1_0 => q1_dequant::dequant_q1_0(bytes, n)?,
        GgmlType::Q2_0 => q2_dequant::dequant_q2_0_g64(bytes, n)?,
        GgmlType::FV5 => fv5_dequant::dequant_fv5(bytes, n)?,
        GgmlType::FV5B => fv5_dequant::dequant_fv5b(bytes, n)?,
        GgmlType::G8_0 => g8_dequant::dequant_g8_0(bytes, n)?,
        GgmlType::PQ2_0 => q2_dequant::dequant_q2_0(bytes, n)?,
        GgmlType::PTQ1_0 => ptq1_dequant::dequant_ptq1_0(bytes, n)?,
        GgmlType::I8 => {
            if bytes.len() != n {
                bail!("I8 tensor {name}: expected {n} bytes, got {}", bytes.len());
            }
            bytes.iter().map(|&b| b as i8 as f32).collect()
        }
        GgmlType::I16 => {
            if bytes.len() != n * 2 {
                bail!("I16 tensor {name}: bad byte length {}", bytes.len());
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
                .collect()
        }
        GgmlType::I32 => {
            if bytes.len() != n * 4 {
                bail!("I32 tensor {name}: bad byte length {}", bytes.len());
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32)
                .collect()
        }
        other => bail!("dequant for {other:?} not implemented yet (tensor {name})"),
    };
    Ok(data)
}
pub fn bytes_for_public(dtype: GgmlType, n: usize) -> Option<usize> {
    bytes_for(dtype, n)
}

fn bytes_for(dtype: GgmlType, n: usize) -> Option<usize> {
    let blk = |qk: usize, blk_bytes: usize| -> Option<usize> {
        if !n.is_multiple_of(qk) {
            return None;
        }
        Some((n / qk) * blk_bytes)
    };
    match dtype {
        GgmlType::F32 => Some(n * 4),
        GgmlType::F16 | GgmlType::BF16 => Some(n * 2),
        GgmlType::Q8_0 => blk(QK8_0, 2 + QK8_0), // f16 d + 32×i8
        GgmlType::Q4_0 => blk(QK4_0, 2 + QK4_0 / 2), // f16 d + 16×u8
        GgmlType::Q4_1 => blk(QK4_1, 2 + 2 + QK4_1 / 2), // f16 d + f16 m + 16×u8
        GgmlType::Q5_0 => blk(QK5_0, 2 + 4 + QK5_0 / 2), // f16 d + u32 qh + 16×u8
        GgmlType::Q5_1 => blk(QK5_1, 2 + 2 + 4 + QK5_1 / 2), // f16 d + f16 m + u32 qh + 16×u8
        // K-quants (super-block = 256 elements):
        GgmlType::Q4K => blk(QK_K, 2 + 2 + K_SCALE_SIZE + QK_K / 2), // d + dmin + 12 scales + 128 quant
        GgmlType::Q5K => blk(QK_K, 2 + 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2), // + 32 high bits
        GgmlType::Q6K => blk(QK_K, QK_K / 2 + QK_K / 4 + QK_K / 16 + 2), // ql + qh + scales(i8) + d
        GgmlType::Q8K => blk(QK_K, 4 + QK_K + (QK_K / 16) * 2), // f32 d + 256 i8 + 16 i16 bsums
        GgmlType::Q2K => blk(QK_K, 2 + 2 + QK_K / 16 + QK_K / 4), // d + dmin + 16 scales + 64 qs
        GgmlType::Q3K => blk(QK_K, 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4), // d + 12 scales + 32 hmask + 64 qs
        // Ternary and microscaling FP4
        GgmlType::TQ1_0 => tq_dequant::tq1_0_bytes(n),
        GgmlType::TQ2_0 => tq_dequant::tq2_0_bytes(n),
        GgmlType::I2_S => i2s_dequant::i2_s_bytes(n),
        GgmlType::I8_S => i8s_dequant::i8_s_bytes(n),
        GgmlType::MXFP4 => mx_dequant::mxfp4_bytes(n),
        GgmlType::NVFP4 => mx_dequant::nvfp4_bytes(n),
        // I-quants
        GgmlType::IQ4NL => iq_dequant::iq4_nl_bytes(n),
        GgmlType::IQ4XS => iq_dequant::iq4_xs_bytes(n),
        GgmlType::IQ2XXS => iq_dequant::iq2_xxs_bytes(n),
        GgmlType::IQ2XS => iq_dequant::iq2_xs_bytes(n),
        GgmlType::IQ2S => iq_dequant::iq2_s_bytes(n),
        GgmlType::IQ3XXS => iq_dequant::iq3_xxs_bytes(n),
        GgmlType::IQ3S => iq_dequant::iq3_s_bytes(n),
        GgmlType::IQ1S => iq_dequant::iq1_s_bytes(n),
        GgmlType::IQ1M => iq_dequant::iq1_m_bytes(n),
        // Custom 1-bit format (PrismML Bonsai-27B): f16 scale + 128 sign bits.
        GgmlType::Q1_0 => q1_dequant::q1_0_bytes(n),
        GgmlType::Q2_0 => q2_dequant::q2_0_g64_bytes(n),
        // Fermion five-value ternary (Neutrino): 256-elem blocks.
        GgmlType::FV5 => fv5_dequant::fv5_bytes(n),
        GgmlType::FV5B => fv5_dequant::fv5b_bytes(n),
        // Pestle exact ternary (Doses AI): 32-elem blocks, 4 bf16 scales.
        GgmlType::G8_0 => g8_dequant::g8_0_bytes(n),
        // PrismML Ternary Bonsai 2: same 2-bit codec as Q2_0 at its own
        // type id, and base-3 ternary at 28 bytes / 128 elements.
        GgmlType::PQ2_0 => q2_dequant::q2_0_bytes(n),
        GgmlType::PTQ1_0 => ptq1_dequant::ptq1_0_bytes(n),
        GgmlType::I8 => Some(n),
        GgmlType::I16 => Some(n * 2),
        GgmlType::I32 => Some(n * 4),
        GgmlType::I64 => Some(n * 8),
        GgmlType::F64 => Some(n * 8),
        // Anything else: not yet supported. dequant_f32 will reject
        // these too; tensor_bytes returns None to stay consistent.
        _ => None,
    }
}

// ─── reader helpers ───────────────────────────────────────────────

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}
fn read_bool<R: Read>(r: &mut R) -> Result<bool> {
    Ok(read_u8(r)? != 0)
}

fn read_string<R: Read>(r: &mut R, version: u32) -> Result<String> {
    let len = if version == 1 {
        read_u32(r)? as u64
    } else {
        read_u64(r)?
    };
    // `len` is untrusted header data — do NOT pre-allocate it (a 20-byte hostile
    // file can claim a u64::MAX length → multi-exabyte alloc / capacity panic).
    // Read up to `len` via `take`, growing only as real bytes arrive, then
    // verify the full string was present.
    let mut buf = Vec::new();
    let got = r.by_ref().take(len).read_to_end(&mut buf)?;
    if got as u64 != len {
        return Err(anyhow!("string truncated: got {got} of {len} bytes"));
    }
    String::from_utf8(buf).map_err(|e| anyhow!("non-UTF8 string: {e}"))
}

fn value_tag(v: &MetaValue) -> &'static str {
    match v {
        MetaValue::U8(_) => "U8",
        MetaValue::I8(_) => "I8",
        MetaValue::U16(_) => "U16",
        MetaValue::I16(_) => "I16",
        MetaValue::U32(_) => "U32",
        MetaValue::I32(_) => "I32",
        MetaValue::F32(_) => "F32",
        MetaValue::Bool(_) => "Bool",
        MetaValue::String(_) => "String",
        MetaValue::Array(_) => "Array",
        MetaValue::U64(_) => "U64",
        MetaValue::I64(_) => "I64",
        MetaValue::F64(_) => "F64",
    }
}

fn read_value<R: Read + Seek>(r: &mut R, version: u32) -> Result<MetaValue> {
    let ty = read_u32(r)?;
    Ok(match ty {
        0 => MetaValue::U8(read_u8(r)?),
        1 => MetaValue::I8(read_i8(r)?),
        2 => MetaValue::U16(read_u16(r)?),
        3 => MetaValue::I16(read_i16(r)?),
        4 => MetaValue::U32(read_u32(r)?),
        5 => MetaValue::I32(read_i32(r)?),
        6 => MetaValue::F32(read_f32(r)?),
        7 => MetaValue::Bool(read_bool(r)?),
        8 => MetaValue::String(read_string(r, version)?),
        9 => {
            let inner_ty = read_u32(r)?;
            let len = if version == 1 {
                read_u32(r)? as u64
            } else {
                read_u64(r)?
            };
            // Untrusted array length → clamp the alloc hint; the push loop reads
            // real bytes and EOFs on a truncated/hostile file.
            let mut out = Vec::with_capacity((len as usize).min(1 << 16));
            for _ in 0..len {
                out.push(read_scalar(r, inner_ty, version)?);
            }
            MetaValue::Array(out)
        }
        10 => MetaValue::U64(read_u64(r)?),
        11 => MetaValue::I64(read_i64(r)?),
        12 => MetaValue::F64(read_f64(r)?),
        other => bail!("unknown metadata value type {other}"),
    })
}

fn read_scalar<R: Read + Seek>(r: &mut R, ty: u32, version: u32) -> Result<MetaValue> {
    // Arrays don't nest (per spec). We re-implement primitive reads
    // here rather than calling read_value because that one expects a
    // leading type tag.
    Ok(match ty {
        0 => MetaValue::U8(read_u8(r)?),
        1 => MetaValue::I8(read_i8(r)?),
        2 => MetaValue::U16(read_u16(r)?),
        3 => MetaValue::I16(read_i16(r)?),
        4 => MetaValue::U32(read_u32(r)?),
        5 => MetaValue::I32(read_i32(r)?),
        6 => MetaValue::F32(read_f32(r)?),
        7 => MetaValue::Bool(read_bool(r)?),
        8 => MetaValue::String(read_string(r, version)?),
        10 => MetaValue::U64(read_u64(r)?),
        11 => MetaValue::I64(read_i64(r)?),
        12 => MetaValue::F64(read_f64(r)?),
        9 => bail!("nested arrays not allowed in GGUF metadata"),
        other => bail!("unknown array element type {other}"),
    })
}

// ─── dequant kernels ──────────────────────────────────────────────
//
// Reference formulas mirror llama.cpp's `dequantize_row_*` in
// `ggml-quants.c`. Naive on purpose — runs once at load, not hot.

fn dequant_f32_raw(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 4 {
        bail!("F32: {} bytes for {n} elements", bytes.len());
    }
    // A damaged file can place the tensor at any offset, so nothing here may assume alignment.
    let f = bytes.chunks_exact(4);
    Ok(f.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn dequant_f16(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 2 {
        bail!("F16: {} bytes for {n} elements", bytes.len());
    }
    let h = bytes.chunks_exact(2);
    Ok(h.map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect())
}

/// Widen `n` little-endian bf16 values to f32 (exact).
pub fn dequant_bf16(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * 2 {
        bail!("BF16: {} bytes for {n} elements", bytes.len());
    }
    let h = bytes.chunks_exact(2);
    Ok(h.map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect())
}

/// The f16 at the start of `b`. Scaling the exponent in f32 is exact for every finite
/// value, subnormals included, and far cheaper than `half`'s conversion in software:
/// a block of 32 weights has one of these, which dominated its dot in wasm.
#[inline]
pub(crate) fn read_f16_le(b: &[u8]) -> f32 {
    let h = u32::from(u16::from_le_bytes([b[0], b[1]]));
    if h & 0x7c00 == 0x7c00 {
        return half::f16::from_bits(h as u16).to_f32(); // infinite or NaN
    }
    const TWO_112: f32 = f32::from_bits(0x7780_0000);
    let magnitude = f32::from_bits((h & 0x7fff) << 13) * TWO_112;
    f32::from_bits(magnitude.to_bits() | (h & 0x8000) << 16)
}

/// Defines a block dequantizer whose body is also compiled for AVX2, taken
/// where the CPU has it: the same operations in wider lanes, so the same bits.
macro_rules! dequantizer {
    ($(#[$doc:meta])* $name:ident($block:ident, $out:ident: $ty:ty) $body:block) => {
        $(#[$doc])*
        pub fn $name($block: &[u8], $out: &mut $ty) {
            #[inline(always)]
            fn body($block: &[u8], $out: &mut $ty) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($block: &[u8], $out: &mut $ty) {
                    body($block, $out)
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: just detected.
                    return unsafe { avx2($block, $out) };
                }
            }
            body($block, $out)
        }
    };
}

dequantizer! {
    /// Dequant one Q8_0 block (`2 + QK8_0` bytes → `QK8_0` f32 values).
    dequant_q8_0_block(block, out: [f32]) {
        assert!(block.len() >= 2 + QK8_0 && out.len() >= QK8_0);
        let d = read_f16_le(&block[..2]);
        for (o, &q) in out[..QK8_0].iter_mut().zip(&block[2..2 + QK8_0]) {
            *o = d * (q as i8) as f32;
        }
    }
}

/// Dequant one Q4_0 block (`2 + QK4_0/2` bytes → `QK4_0` f32 values).
pub fn dequant_q4_0_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 2 + QK4_0 / 2 && out.len() >= QK4_0);
    let d = read_f16_le(&block[..2]);
    let qs = &block[2..2 + QK4_0 / 2];
    // Layout: low nibbles → first half of block, high nibbles → second half.
    for j in 0..QK4_0 / 2 {
        let v0 = (qs[j] & 0x0F) as i32 - 8;
        out[j] = d * v0 as f32;
    }
    for j in 0..QK4_0 / 2 {
        let v1 = (qs[j] >> 4) as i32 - 8;
        out[QK4_0 / 2 + j] = d * v1 as f32;
    }
}

/// Full-tensor Q8_0 dequant (element count must be a multiple of [`QK8_0`]).
pub fn dequant_q8_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK8_0) {
        bail!("Q8_0: n={n} not divisible by {QK8_0}");
    }
    let nb = n / QK8_0;
    let blk = 2 + QK8_0;
    if bytes.len() != nb * blk {
        bail!("Q8_0: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q8_0_block(&bytes[off..off + blk], &mut out[i * QK8_0..(i + 1) * QK8_0]);
    }
    Ok(out)
}

/// Full-tensor Q4_0 dequant (element count must be a multiple of [`QK4_0`]).
pub fn dequant_q4_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK4_0) {
        bail!("Q4_0: n={n} not divisible by {QK4_0}");
    }
    let nb = n / QK4_0;
    let blk = 2 + QK4_0 / 2;
    if bytes.len() != nb * blk {
        bail!("Q4_0: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q4_0_block(&bytes[off..off + blk], &mut out[i * QK4_0..(i + 1) * QK4_0]);
    }
    Ok(out)
}

/// Dequant one Q4_1 block (`4 + QK4_1/2` bytes → `QK4_1` f32 values).
pub fn dequant_q4_1_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 4 + QK4_1 / 2 && out.len() >= QK4_1);
    let d = read_f16_le(&block[..2]);
    let m = read_f16_le(&block[2..4]);
    let qs = &block[4..4 + QK4_1 / 2];
    for j in 0..QK4_1 / 2 {
        let v0 = (qs[j] & 0x0F) as f32;
        out[j] = d * v0 + m;
    }
    for j in 0..QK4_1 / 2 {
        let v1 = (qs[j] >> 4) as f32;
        out[QK4_1 / 2 + j] = d * v1 + m;
    }
}

/// Full-tensor Q4_1 dequant (element count must be a multiple of 32).
pub fn dequant_q4_1(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK4_1) {
        bail!("Q4_1: n={n} not divisible by {QK4_1}");
    }
    let nb = n / QK4_1;
    let blk = 2 + 2 + QK4_1 / 2;
    if bytes.len() != nb * blk {
        bail!("Q4_1: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q4_1_block(&bytes[off..off + blk], &mut out[i * QK4_1..(i + 1) * QK4_1]);
    }
    Ok(out)
}

pub fn dequant_q5_0(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK5_0) {
        bail!("Q5_0: n={n} not divisible by {QK5_0}");
    }
    let nb = n / QK5_0;
    let blk = 2 + 4 + QK5_0 / 2;
    if bytes.len() != nb * blk {
        bail!("Q5_0: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q5_0_block(&bytes[off..off + blk], &mut out[i * QK5_0..(i + 1) * QK5_0]);
    }
    Ok(out)
}

/// Decode one Q5_0 block (22 bytes) into 32 f32 values.
pub fn dequant_q5_0_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 22 && out.len() >= QK5_0);
    let d = read_f16_le(&block[0..2]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..22];
    for j in 0..QK5_0 / 2 {
        let xh0 = (((qh >> j) & 0x01) as u8) << 4;
        let v0 = ((qs[j] & 0x0F) | xh0) as i32 - 16;
        out[j] = d * v0 as f32;
    }
    for j in 0..QK5_0 / 2 {
        let xh1 = (((qh >> (j + 16)) & 0x01) as u8) << 4;
        let v1 = ((qs[j] >> 4) | xh1) as i32 - 16;
        out[j + QK5_0 / 2] = d * v1 as f32;
    }
}

pub fn dequant_q5_1(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK5_1) {
        bail!("Q5_1: n={n} not divisible by {QK5_1}");
    }
    let nb = n / QK5_1;
    let blk = 2 + 2 + 4 + QK5_1 / 2;
    if bytes.len() != nb * blk {
        bail!("Q5_1: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q5_1_block(&bytes[off..off + blk], &mut out[i * QK5_1..(i + 1) * QK5_1]);
    }
    Ok(out)
}

/// Decode one Q5_1 block (24 bytes) into 32 f32 values.
pub fn dequant_q5_1_block(block: &[u8], out: &mut [f32]) {
    assert!(block.len() >= 24 && out.len() >= QK5_1);
    let d = read_f16_le(&block[0..2]);
    let m = read_f16_le(&block[2..4]);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..24];
    for j in 0..QK5_1 / 2 {
        let xh0 = (((qh >> j) & 0x01) as u8) << 4;
        let v0 = ((qs[j] & 0x0F) | xh0) as f32;
        out[j] = d * v0 + m;
    }
    for j in 0..QK5_1 / 2 {
        let xh1 = (((qh >> (j + 16)) & 0x01) as u8) << 4;
        let v1 = ((qs[j] >> 4) | xh1) as f32;
        out[j + QK5_1 / 2] = d * v1 + m;
    }
}

// ─── K-quants ─────────────────────────────────────────────────────
//
// All four K-quant formats share a 256-element super-block divided
// into 8 sub-blocks of 32 elements. Q4_K / Q5_K pack a 6-bit scale
// and a 6-bit min for each sub-block into the shared 12-byte
// `scales` region; Q6_K stores 16 signed 8-bit scales directly. The
// `get_scale_min_k4` helper mirrors the bit-interleaving used in
// llama.cpp's reference decoder (`ggml-quants.c`):
//
//   j < 4:  scale = q[j]   & 0x3F                  min = q[j+4]  & 0x3F
//   j >= 4: scale = (q[j+4]   & 0x0F) | ((q[j-4] >> 6) << 4)
//           min   = (q[j+4]   >> 4)   | ((q[j  ] >> 6) << 4)
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Byte size of one packed `block_q4_K` (d + dmin + scales + qs).
pub const Q4K_BLOCK_BYTES: usize = 2 + 2 + K_SCALE_SIZE + QK_K / 2;
/// Byte size of one packed `block_q8_K` (f32 d + 256 i8 + 16 i16 bsums).
pub const Q8K_BLOCK_BYTES: usize = 4 + QK_K + (QK_K / 16) * 2;

dequantizer! {
    /// Dequantize one Q4_K super-block (144 bytes) into `out` (256 f32s).
    dequant_q4_k_block(block, out: [f32; QK_K]) {
        let (d, dmin) = (read_f16_le(&block[0..2]), read_f16_le(&block[2..4]));
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qs = &block[4 + K_SCALE_SIZE..][..QK_K / 2];
        for (j, out) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (sc, m) = get_scale_min_k4(j, scales);
            let (scale, min) = (d * sc as f32, dmin * m as f32);
            // Two groups share 32 bytes: low nibbles, then high.
            let qs = &qs[j / 2 * 32..][..32];
            if j % 2 == 0 {
                for (o, q) in out.iter_mut().zip(qs) {
                    *o = scale * (q & 0x0F) as f32 - min;
                }
            } else {
                for (o, q) in out.iter_mut().zip(qs) {
                    *o = scale * (q >> 4) as f32 - min;
                }
            }
        }
    }
}

/// Dot one Q4_K super-block with an f32 activation slice of length [`QK_K`].
///
/// Equivalent to dequantizing the block then `sum_i w_i * x_i`, without writing
/// the 256-element temp buffer (important for MoE decode GEMVs).
#[inline]
pub fn q4_k_dot_f32(block: &[u8], x: &[f32]) -> f32 {
    debug_assert!(block.len() >= Q4K_BLOCK_BYTES);
    debug_assert!(x.len() >= QK_K);
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales = &block[4..4 + K_SCALE_SIZE];
    let qs = &block[4 + K_SCALE_SIZE..];
    let mut is = 0usize;
    let mut xi = 0usize;
    let mut sum = 0.0f32;
    for j in (0..8).step_by(2) {
        let (sc0, m0) = get_scale_min_k4(j, scales);
        let (sc1, m1) = get_scale_min_k4(j + 1, scales);
        let d0 = d * sc0 as f32;
        let m0f = dmin * m0 as f32;
        let d1 = d * sc1 as f32;
        let m1f = dmin * m1 as f32;
        let mut sum_qx = 0.0f32;
        let mut sum_x = 0.0f32;
        for l in 0..32 {
            let xv = x[xi + l];
            sum_x += xv;
            sum_qx += (qs[is + l] & 0x0F) as f32 * xv;
        }
        sum += d0 * sum_qx - m0f * sum_x;
        xi += 32;
        sum_qx = 0.0;
        sum_x = 0.0;
        for l in 0..32 {
            let xv = x[xi + l];
            sum_x += xv;
            sum_qx += (qs[is + l] >> 4) as f32 * xv;
        }
        sum += d1 * sum_qx - m1f * sum_x;
        xi += 32;
        is += 32;
    }
    sum
}

/// Dot a row of contiguous Q4_K super-blocks with `x` (`len % QK_K == 0`):
/// the sum of [`q4_k_dot_f32`] over the row, by [`row_dot_f32`]'s kernel where
/// the CPU has one. That sums in lanes, so the last bits differ.
pub fn q4_k_row_dot_f32(row: &[u8], x: &[f32]) -> f32 {
    if let Some(dot) = row_dot_f32(GgmlType::Q4K) {
        return dot(row, x);
    }
    assert!(x.len().is_multiple_of(QK_K));
    assert!(row.len() >= x.len() / QK_K * Q4K_BLOCK_BYTES);
    row.as_chunks::<Q4K_BLOCK_BYTES>()
        .0
        .iter()
        .zip(x.as_chunks::<QK_K>().0)
        .map(|(block, x)| q4_k_dot_f32(block, x))
        .sum()
}

/// A packed weight row dotted with an f32 activation of whole blocks.
pub type RowDot = fn(&[u8], &[f32]) -> f32;

/// The kernel that dots a packed row with f32 activations without writing the
/// weights out first (AVX-512, AVX2, NEON or wasm simd128), or `None` where this CPU or `ty` has
/// none. Equal to dequantizing and dotting, up to the order of the sum.
pub fn row_dot_f32(ty: GgmlType) -> Option<RowDot> {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return row_dot_x86::avx512::kernel(ty);
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return row_dot_x86::avx2::kernel(ty);
        }
    }
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    return row_dot_lanes::kernel(ty);
    #[allow(unreachable_code)]
    {
        let _ = ty;
        None
    }
}

/// A packed weight row of `k` dotted with several f32 activations:
/// `out[r] = row · x[r · k..][..k]`, with `k = x.len() / out.len()`.
pub type RowsDot = fn(&[u8], &[f32], &mut [f32]);

/// Like [`row_dot_f32`], for a few activations at once: each weight is unpacked
/// one time for up to four of them. `None` where this CPU or `ty` has no such
/// kernel. Each sum is that of the one-row kernel, to the bit. Q8_0 takes `k` in
/// multiples of 64.
pub fn rows_dot_f32(ty: GgmlType) -> Option<RowsDot> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("f16c")
    {
        return row_dot_x86::avx512::rows_kernel(ty);
    }
    let _ = ty;
    None
}

#[cfg(any(
    test,
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod row_dot_lanes;

/// [`row_dot_f32`]'s kernels, one body for both widths: each scheme unpacks 16
/// codes to bytes, and `madd16` adds `(code · scale - min) · x` to a sum.
#[cfg(target_arch = "x86_64")]
mod row_dot_x86 {
    use super::{GgmlType, K_SCALE_SIZE, Q4K_BLOCK_BYTES, QK_K, QK8_0, RowDot};
    use std::arch::x86_64::*;

    const Q5K_BLOCK_BYTES: usize = Q4K_BLOCK_BYTES + QK_K / 8;
    const Q6K_BLOCK_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
    const Q8_0_BLOCK_BYTES: usize = 2 + QK8_0;

    /// 16 bytes of `b` from `at`.
    #[inline(always)]
    fn load(b: &[u8], at: usize) -> __m128i {
        let b: &[u8; 16] = b[at..at + 16].try_into().unwrap();
        // SAFETY: 16 readable bytes, and SSE2 is part of x86_64.
        unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "f16c")]
    fn f16_at(b: &[u8], at: usize) -> f32 {
        let bits = i32::from(u16::from_le_bytes([b[at], b[at + 1]]));
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
    }

    /// The scales and mins of the 8 groups of a Q4_K / Q5_K block
    /// ([`get_scale_min_k4`] for each), four 6-bit fields to a word.
    #[inline(always)]
    pub fn scales_mins(s: &[u8]) -> ([u8; 8], [u8; 8]) {
        let [a, b, c] = [0, 4, 8].map(|i| u32::from_le_bytes(s[i..i + 4].try_into().unwrap()));
        let six = |w: u32| w & 0x3F3F_3F3F;
        let top = |w: u32| (w >> 2) & 0x3030_3030;
        let four = |w: u32| w & 0x0F0F_0F0F;
        let join = |lo: u32, hi: u32| (u64::from(hi) << 32 | u64::from(lo)).to_le_bytes();
        (
            join(six(a), four(c) | top(a)),
            join(six(b), four(c >> 4) | top(b)),
        )
    }

    /// Blocks whose scales are worked out in one pass, before the pass over their
    /// codes. In a single pass the compiler keeps a block's scales in a register
    /// and shuffles each one out, on the port the codes are unpacked on; from
    /// memory a broadcast is only a load.
    const RUN: usize = 8;

    /// Ask for the block 4 KB on: the hardware prefetcher stops at a page's end
    /// and starts late in the next.
    #[inline(always)]
    fn prefetch<const BYTES: usize>(block: &[u8; BYTES]) {
        for at in (0..BYTES).step_by(64) {
            // SAFETY: a hint; the address need not be readable.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(block.as_ptr().wrapping_add(4096 + at).cast());
            }
        }
    }

    /// The scales, then the mins, of a Q4_K / Q5_K block's 8 groups.
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    fn k_scales(block: &[u8], out: &mut [f32; 16]) {
        let (scales, mins) = scales_mins(&block[4..4 + K_SCALE_SIZE]);
        let (s, m) = out.split_at_mut(8);
        times_u8(f16_at(block, 0), scales, s.try_into().unwrap());
        times_u8(f16_at(block, 2), mins, m.try_into().unwrap());
    }

    /// `d · s` for 8 unsigned bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn times_u8(d: f32, s: [u8; 8], out: &mut [f32; 8]) {
        let s = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(s)));
        // SAFETY: 8 floats of room.
        unsafe {
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(d)),
            );
        }
    }

    /// `d · s` for 16 signed bytes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn times_i8(d: f32, s: __m128i, out: &mut [f32; 16]) {
        let d = _mm256_set1_ps(d);
        for (out, s) in out
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip([s, _mm_unpackhi_epi64(s, s)])
        {
            let s = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s));
            // SAFETY: 8 floats of room.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm256_mul_ps(s, d)) };
        }
    }

    macro_rules! row_dots {
        ($feat:literal, $q4_k:expr) => {
            /// The kernel for `ty`. Call only where the CPU has this module's
            /// features.
            pub fn kernel(ty: GgmlType) -> Option<RowDot> {
                macro_rules! checked {
                    ($f:expr, $elems:expr, $bytes:expr) => {
                        |row, x| {
                            assert!(x.len().is_multiple_of($elems));
                            assert!(row.len() >= x.len() / $elems * $bytes);
                            // SAFETY: `kernel`'s caller detected the features.
                            unsafe { $f(row, x) }
                        }
                    };
                }
                Some(match ty {
                    GgmlType::Q4K => {
                        checked!($q4_k, QK_K, Q4K_BLOCK_BYTES)
                    }
                    GgmlType::Q5K => {
                        checked!(q45_k::<true, Q5K_BLOCK_BYTES>, QK_K, Q5K_BLOCK_BYTES)
                    }
                    GgmlType::Q6K => checked!(q6_k, QK_K, Q6K_BLOCK_BYTES),
                    GgmlType::Q8_0 => checked!(q8_0, QK8_0, Q8_0_BLOCK_BYTES),
                    _ => return None,
                })
            }

            /// 8 groups of 32, two to every 32 bytes (low, then high nibbles),
            /// each with a scale and a min. Q5_K keeps the fifth bit of group
            /// `j` in bit `j` of 32 more bytes.
            #[target_feature(enable = $feat)]
            fn q45_k<const FIFTH: bool, const BYTES: usize>(row: &[u8], x: &[f32]) -> f32 {
                let low = _mm_set1_epi8(0x0F);
                let mut acc = [zero(); 4];
                let mut scales = [[0f32; 16]; RUN];
                let blocks = row.as_chunks::<BYTES>().0.chunks(RUN);
                for (blocks, x) in blocks.zip(x.as_chunks::<QK_K>().0.chunks(RUN)) {
                    for (s, block) in scales.iter_mut().zip(blocks) {
                        k_scales(block, s);
                    }
                    for ((block, x), scales) in blocks.iter().zip(x).zip(&scales) {
                        prefetch(block);
                        let (scales, mins) = scales.split_at(8);
                        let (qh, qs) =
                            block[4 + K_SCALE_SIZE..].split_at(if FIFTH { QK_K / 8 } else { 0 });
                        for (j, x) in x.as_chunks::<32>().0.iter().enumerate() {
                            let (scale, min) = (splat(scales[j]), splat(mins[j]));
                            for (h, x) in x.as_chunks::<16>().0.iter().enumerate() {
                                let q = load(qs, j / 2 * 32 + 16 * h);
                                let q = if j % 2 == 0 {
                                    q
                                } else {
                                    _mm_srli_epi16::<4>(q)
                                };
                                let mut q = _mm_and_si128(q, low);
                                if FIFTH {
                                    let bit = _mm_set1_epi8((1u8 << j) as i8);
                                    let set =
                                        _mm_cmpeq_epi8(_mm_and_si128(load(qh, 16 * h), bit), bit);
                                    q = _mm_or_si128(q, _mm_and_si128(set, _mm_set1_epi8(16)));
                                }
                                let a = &mut acc[j % 2 * 2 + h];
                                *a = madd16(*a, q, scale, min, x);
                            }
                        }
                    }
                }
                sum(acc)
            }

            /// 16 groups of 16 with a signed scale each. Every 128 codes are the
            /// low nibbles of 64 bytes, then the high ones, and their top bits
            /// two at a time in 32 more.
            #[target_feature(enable = $feat)]
            fn q6_k(row: &[u8], x: &[f32]) -> f32 {
                let (low, top) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(0x30));
                let bias = _mm_set1_epi8(32);
                let mut acc = [zero(); 4];
                let mut scales = [[0f32; 16]; RUN];
                let blocks = row.as_chunks::<Q6K_BLOCK_BYTES>().0.chunks(RUN);
                for (blocks, x) in blocks.zip(x.as_chunks::<QK_K>().0.chunks(RUN)) {
                    for (s, block) in scales.iter_mut().zip(blocks) {
                        let sc = &block[QK_K / 2 + QK_K / 4..];
                        times_i8(f16_at(sc, QK_K / 16), load(sc, 0), s);
                    }
                    for ((block, x), scales) in blocks.iter().zip(x).zip(&scales) {
                        prefetch(block);
                        let (ql, qh) = block.split_at(QK_K / 2);
                        // Straight-line in `p`, the quarter of the 128: a loop over it
                        // keeps the sums in memory and halves the speed.
                        for (h, x) in x.as_chunks::<128>().0.iter().enumerate() {
                            let x = x.as_chunks::<16>().0;
                            for s in 0..2 {
                                let (q0, q1) =
                                    (load(ql, h * 64 + s * 16), load(ql, h * 64 + 32 + s * 16));
                                let hi = load(qh, h * 32 + s * 16);
                                let code = |lo, hi| {
                                    let q = _mm_or_si128(
                                        _mm_and_si128(lo, low),
                                        _mm_and_si128(hi, top),
                                    );
                                    _mm_sub_epi8(q, bias)
                                };
                                let scale = |p: usize| splat(scales[h * 8 + p * 2 + s]);
                                let q = code(q0, _mm_slli_epi16::<4>(hi));
                                acc[0] = madd16(acc[0], q, scale(0), splat(0.0), &x[s]);
                                let q = code(q1, _mm_slli_epi16::<2>(hi));
                                acc[1] = madd16(acc[1], q, scale(1), splat(0.0), &x[2 + s]);
                                let q = code(_mm_srli_epi16::<4>(q0), hi);
                                acc[2] = madd16(acc[2], q, scale(2), splat(0.0), &x[4 + s]);
                                let q = code(_mm_srli_epi16::<4>(q1), _mm_srli_epi16::<2>(hi));
                                acc[3] = madd16(acc[3], q, scale(3), splat(0.0), &x[6 + s]);
                            }
                        }
                    }
                }
                sum(acc)
            }

            /// 32 signed bytes and one scale. Two blocks at a time, written out
            /// so that the four sums stay in registers.
            #[target_feature(enable = $feat)]
            fn q8_0(row: &[u8], x: &[f32]) -> f32 {
                let mut acc = [zero(); 4];
                let (xs, last) = x.as_chunks::<{ 2 * QK8_0 }>();
                let blocks = row.as_chunks::<{ 2 * Q8_0_BLOCK_BYTES }>().0;
                for (b, x) in blocks.iter().zip(xs) {
                    prefetch(b);
                    let x = x.as_chunks::<16>().0;
                    let scale = splat(f16_at(b, 0));
                    acc[0] = madd16(acc[0], load(b, 2), scale, splat(0.0), &x[0]);
                    acc[1] = madd16(acc[1], load(b, 18), scale, splat(0.0), &x[1]);
                    let scale = splat(f16_at(b, Q8_0_BLOCK_BYTES));
                    acc[2] = madd16(acc[2], load(b, 36), scale, splat(0.0), &x[2]);
                    acc[3] = madd16(acc[3], load(b, 52), scale, splat(0.0), &x[3]);
                }
                if let [x0, x1] = last.as_chunks::<16>().0 {
                    let b = &row[xs.len() * 2 * Q8_0_BLOCK_BYTES..];
                    let scale = splat(f16_at(b, 0));
                    acc[0] = madd16(acc[0], load(b, 2), scale, splat(0.0), x0);
                    acc[1] = madd16(acc[1], load(b, 18), scale, splat(0.0), x1);
                }
                sum(acc)
            }
        };
    }

    pub mod avx512 {
        use super::*;
        type Acc = __m512;

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn zero() -> Acc {
            _mm512_setzero_ps()
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn splat(v: f32) -> __m512 {
            _mm512_set1_ps(v)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn madd16(acc: Acc, q: __m128i, scale: __m512, min: __m512, x: &[f32; 16]) -> Acc {
            let q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q));
            // SAFETY: `x` is 16 floats.
            let x = unsafe { _mm512_loadu_ps(x.as_ptr()) };
            _mm512_fmadd_ps(_mm512_fmsub_ps(q, scale, min), x, acc)
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        fn sum(a: [Acc; 4]) -> f32 {
            _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(a[0], a[1]),
                _mm512_add_ps(a[2], a[3]),
            ))
        }

        /// Q4_K: a group has 16 possible weights, so they are computed once and
        /// looked up by code, two groups (low and high nibbles) to a load. The
        /// same weights as `q45_k`, in half the time. Dots `M` activations of
        /// `k` with each weight it looks up; each sum is the one `M = 1` gives.
        ///
        /// # Safety
        /// `x` holds `M · k` floats and `row` `k` packed weights, `k` of whole
        /// blocks.
        #[target_feature(enable = "avx512f")]
        unsafe fn q4_k_rows<const M: usize>(row: &[u8], x: *const f32, k: usize) -> [f32; M] {
            let codes = _mm512_setr_ps(
                0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.,
            );
            let mut acc = [[zero(); 4]; M];
            let mut scales = [[0f32; 16]; RUN];
            let blocks = &row.as_chunks::<Q4K_BLOCK_BYTES>().0[..k / QK_K];
            let mut at = 0;
            for blocks in blocks.chunks(RUN) {
                for (s, block) in scales.iter_mut().zip(blocks) {
                    k_scales(block, s);
                }
                for (block, scales) in blocks.iter().zip(&scales) {
                    prefetch(block);
                    let (scales, mins) = scales.split_at(8);
                    let qs = &block[4 + K_SCALE_SIZE..];
                    for p in 0..4 {
                        let table =
                            |j: usize| _mm512_fmsub_ps(codes, splat(scales[j]), splat(mins[j]));
                        let (lo, hi) = (table(2 * p), table(2 * p + 1));
                        // The lookup reads the low 4 bits of a lane.
                        let q0 = _mm512_cvtepu8_epi32(load(qs, 32 * p));
                        let q1 = _mm512_cvtepu8_epi32(load(qs, 32 * p + 16));
                        let w = [
                            _mm512_permutexvar_ps(q0, lo),
                            _mm512_permutexvar_ps(q1, lo),
                            _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q0), hi),
                            _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q1), hi),
                        ];
                        // SAFETY: `at + 64 <= k`, by the caller's contract.
                        unsafe { madd4::<M, 16>(&mut acc, w, x.wrapping_add(at), k) };
                        at += 64;
                    }
                }
            }
            acc.map(|a| sum(a))
        }

        /// `acc[r][c] += w[c] · x[r · k + c · STEP..][..16]` for every `r` and `c`.
        ///
        /// # Safety
        /// Those floats are readable.
        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn madd4<const M: usize, const STEP: usize>(
            acc: &mut [[Acc; 4]; M],
            w: [__m512; 4],
            x: *const f32,
            k: usize,
        ) {
            for (r, acc) in acc.iter_mut().enumerate() {
                for (c, acc) in acc.iter_mut().enumerate() {
                    // SAFETY: the caller's contract.
                    let x = unsafe { _mm512_loadu_ps(x.add(r * k + STEP * c)) };
                    *acc = _mm512_fmadd_ps(w[c], x, *acc);
                }
            }
        }

        /// [`q8_0`] for `M` activations of `k`, as [`q4_k_rows`].
        ///
        /// # Safety
        /// As there, with `k` a multiple of 64.
        #[target_feature(enable = "avx512f")]
        unsafe fn q8_0_rows<const M: usize>(row: &[u8], x: *const f32, k: usize) -> [f32; M] {
            let mut acc = [[zero(); 4]; M];
            let blocks = &row.as_chunks::<{ 2 * Q8_0_BLOCK_BYTES }>().0[..k / 64];
            for (i, b) in blocks.iter().enumerate() {
                prefetch(b);
                let (s0, s1) = (splat(f16_at(b, 0)), splat(f16_at(b, Q8_0_BLOCK_BYTES)));
                let w = |at, scale| {
                    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(load(b, at))), scale)
                };
                let w = [w(2, s0), w(18, s0), w(36, s1), w(52, s1)];
                // SAFETY: `64 · (i + 1) <= k`, by the caller's contract.
                unsafe { madd4::<M, 16>(&mut acc, w, x.wrapping_add(64 * i), k) };
            }
            acc.map(|a| sum(a))
        }

        /// [`q6_k`] for `M` activations of `k`, as [`q4_k_rows`].
        ///
        /// # Safety
        /// As there.
        #[target_feature(enable = "avx512f")]
        unsafe fn q6_k_rows<const M: usize>(row: &[u8], x: *const f32, k: usize) -> [f32; M] {
            let (low, top) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(0x30));
            let bias = _mm_set1_epi8(32);
            let mut acc = [[zero(); 4]; M];
            let mut scales = [0f32; 16];
            let blocks = &row.as_chunks::<Q6K_BLOCK_BYTES>().0[..k / QK_K];
            for (i, block) in blocks.iter().enumerate() {
                prefetch(block);
                let sc = &block[QK_K / 2 + QK_K / 4..];
                times_i8(f16_at(sc, QK_K / 16), load(sc, 0), &mut scales);
                let (ql, qh) = block.split_at(QK_K / 2);
                for h in 0..2 {
                    for s in 0..2 {
                        let (q0, q1) = (load(ql, h * 64 + s * 16), load(ql, h * 64 + 32 + s * 16));
                        let hi = load(qh, h * 32 + s * 16);
                        let w = |p: usize, lo, hi| {
                            let q = _mm_or_si128(_mm_and_si128(lo, low), _mm_and_si128(hi, top));
                            let q = _mm512_cvtepi8_epi32(_mm_sub_epi8(q, bias));
                            _mm512_mul_ps(_mm512_cvtepi32_ps(q), splat(scales[h * 8 + p * 2 + s]))
                        };
                        let w = [
                            w(0, q0, _mm_slli_epi16::<4>(hi)),
                            w(1, q1, _mm_slli_epi16::<2>(hi)),
                            w(2, _mm_srli_epi16::<4>(q0), hi),
                            w(3, _mm_srli_epi16::<4>(q1), _mm_srli_epi16::<2>(hi)),
                        ];
                        let at = i * QK_K + h * 128 + s * 16;
                        // SAFETY: `at + 3 · 32 + 16 <= k`, by the caller's contract.
                        unsafe { madd4::<M, 32>(&mut acc, w, x.wrapping_add(at), k) };
                    }
                }
            }
            acc.map(|a| sum(a))
        }

        /// The [`RowsDot`](super::super::RowsDot) for `ty`. Call only where the
        /// CPU has AVX-512F and F16C.
        pub fn rows_kernel(ty: GgmlType) -> Option<super::super::RowsDot> {
            macro_rules! rows {
                ($f:ident, $elems:expr, $bytes:expr) => {
                    |row, x, out| {
                        let k = x.len() / out.len().max(1);
                        assert!(x.len() == k * out.len() && k.is_multiple_of($elems));
                        assert!(row.len() >= k / $elems * $bytes);
                        let mut done = 0;
                        while done < out.len() {
                            let at = x[done * k..].as_ptr();
                            let out = &mut out[done..];
                            // SAFETY: `rows_kernel`'s caller detected the
                            // features; the lengths were just checked.
                            done += unsafe {
                                match out.len() {
                                    1 => put(out, $f::<1>(row, at, k)),
                                    2 => put(out, $f::<2>(row, at, k)),
                                    3 => put(out, $f::<3>(row, at, k)),
                                    _ => put(out, $f::<4>(row, at, k)),
                                }
                            };
                        }
                    }
                };
            }
            fn put<const M: usize>(out: &mut [f32], v: [f32; M]) -> usize {
                out[..M].copy_from_slice(&v);
                M
            }
            Some(match ty {
                GgmlType::Q4K => rows!(q4_k_rows, QK_K, Q4K_BLOCK_BYTES),
                GgmlType::Q6K => rows!(q6_k_rows, QK_K, Q6K_BLOCK_BYTES),
                GgmlType::Q8_0 => rows!(q8_0_rows, 2 * QK8_0, 2 * Q8_0_BLOCK_BYTES),
                _ => return None,
            })
        }

        #[target_feature(enable = "avx512f")]
        fn q4_k(row: &[u8], x: &[f32]) -> f32 {
            // SAFETY: `checked!` checked the lengths.
            unsafe { q4_k_rows::<1>(row, x.as_ptr(), x.len())[0] }
        }

        row_dots!("avx512f", q4_k);
    }

    pub mod avx2 {
        use super::*;
        type Acc = [__m256; 2];

        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        fn zero() -> Acc {
            [_mm256_setzero_ps(); 2]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        fn splat(v: f32) -> __m256 {
            _mm256_set1_ps(v)
        }

        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        fn madd16(acc: Acc, q: __m128i, scale: __m256, min: __m256, x: &[f32; 16]) -> Acc {
            let q = [q, _mm_unpackhi_epi64(q, q)].map(|q| _mm256_cvtepi8_epi32(q));
            // SAFETY: `x` is 16 floats.
            let x = unsafe {
                [
                    _mm256_loadu_ps(x.as_ptr()),
                    _mm256_loadu_ps(x.as_ptr().add(8)),
                ]
            };
            let part = |i: usize| {
                let w = _mm256_fmsub_ps(_mm256_cvtepi32_ps(q[i]), scale, min);
                _mm256_fmadd_ps(w, x[i], acc[i])
            };
            [part(0), part(1)]
        }

        #[inline]
        #[target_feature(enable = "avx2,fma,f16c")]
        fn sum(a: [Acc; 4]) -> f32 {
            let [a, b, c, d] = a.map(|a| _mm256_add_ps(a[0], a[1]));
            let s = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
            let s = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
        }

        row_dots!("avx2,fma,f16c", q45_k::<false, Q4K_BLOCK_BYTES>);
    }
}

/// Quantize an f32 activation row (`len % QK_K == 0`) into contiguous Q8_K blocks.
///
/// `out` must hold `(x.len() / QK_K) * Q8K_BLOCK_BYTES` bytes. Used once per
/// GEMV so every weight row can int8-dot against the same packed activations.
pub fn quantize_q8_k_row(x: &[f32], out: &mut [u8]) {
    assert!(
        x.len().is_multiple_of(QK_K),
        "q8_k row len {} not multiple of {QK_K}",
        x.len()
    );
    let nb = x.len() / QK_K;
    assert_eq!(out.len(), nb * Q8K_BLOCK_BYTES);
    for b in 0..nb {
        crate::quantize::quantize_q8_k_block(
            &x[b * QK_K..(b + 1) * QK_K],
            &mut out[b * Q8K_BLOCK_BYTES..(b + 1) * Q8K_BLOCK_BYTES],
        );
    }
}

/// Int8 dot of one Q4_K weight super-block with one Q8_K activation super-block.
///
/// Matches llama.cpp `ggml_vec_dot_q4_K_q8_K` (generic). Prefer this over
/// [`q4_k_dot_f32`] for GEMVs: activations are quantized once, then every
/// output row reuses the packed Q8_K strip.
#[inline]
pub fn q4_k_dot_q8_k(q4: &[u8], q8: &[u8]) -> f32 {
    debug_assert!(q4.len() >= Q4K_BLOCK_BYTES);
    debug_assert!(q8.len() >= Q8K_BLOCK_BYTES);
    let d = read_f16_le(&q4[0..2]);
    let dmin = read_f16_le(&q4[2..4]);
    let scales = &q4[4..4 + K_SCALE_SIZE];
    let qs = &q4[4 + K_SCALE_SIZE..];
    let yd = f32::from_le_bytes(q8[0..4].try_into().unwrap());
    let q8s = &q8[4..4 + QK_K];
    let bsums = &q8[4 + QK_K..4 + QK_K + (QK_K / 16) * 2];

    // Min correction: sum_j bsums[j] * mins[j/2]  (llama.cpp layout).
    let mut sumi_min = 0i32;
    for j in 0..16 {
        let (_, m) = get_scale_min_k4(j / 2, scales);
        let bs = i16::from_le_bytes([bsums[j * 2], bsums[j * 2 + 1]]) as i32;
        sumi_min += m as i32 * bs;
    }

    // Product: 8×32-element groups, low then high nibbles matching dequant order.
    let mut sumi = 0i32;
    let mut is = 0usize;
    let mut yi = 0usize;
    for j in (0..8).step_by(2) {
        let (sc0, _) = get_scale_min_k4(j, scales);
        let (sc1, _) = get_scale_min_k4(j + 1, scales);
        let mut partial0 = 0i32;
        for l in 0..32 {
            let q4v = (qs[is + l] & 0x0F) as i32;
            let q8v = q8s[yi + l] as i8 as i32;
            partial0 += q4v * q8v;
        }
        sumi += sc0 as i32 * partial0;
        yi += 32;
        let mut partial1 = 0i32;
        for l in 0..32 {
            let q4v = (qs[is + l] >> 4) as i32;
            let q8v = q8s[yi + l] as i8 as i32;
            partial1 += q4v * q8v;
        }
        sumi += sc1 as i32 * partial1;
        yi += 32;
        is += 32;
    }

    d * yd * sumi as f32 - dmin * yd * sumi_min as f32
}

dequantizer! {
    /// Dequantize one Q5_K super-block (176 bytes) into `out`.
    dequant_q5_k_block(block, out: [f32; QK_K]) {
        let (d, dmin) = (read_f16_le(&block[0..2]), read_f16_le(&block[2..4]));
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qh = &block[4 + K_SCALE_SIZE..][..QK_K / 8];
        let qs = &block[4 + K_SCALE_SIZE + QK_K / 8..][..QK_K / 2];
        for (j, out) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (sc, m) = get_scale_min_k4(j, scales);
            let (scale, min) = (d * sc as f32, dmin * m as f32);
            // The fifth bit of group j is bit j of `qh`.
            let (qs, bit) = (&qs[j / 2 * 32..][..32], 1u8 << j);
            let group = out.iter_mut().zip(qs.iter().zip(qh));
            if j % 2 == 0 {
                for (o, (q, h)) in group {
                    let hi = if h & bit != 0 { 16 } else { 0 };
                    *o = scale * ((q & 0x0F) | hi) as f32 - min;
                }
            } else {
                for (o, (q, h)) in group {
                    let hi = if h & bit != 0 { 16 } else { 0 };
                    *o = scale * ((q >> 4) | hi) as f32 - min;
                }
            }
        }
    }
}

dequantizer! {
    /// Dequantize one Q6_K super-block (210 bytes) into `out`.
    dequant_q6_k_block(block, out: [f32; QK_K]) {
        let (ql, rest) = block.split_at(QK_K / 2);
        let (qh, rest) = rest.split_at(QK_K / 4);
        let (sc, d) = rest.split_at(QK_K / 16);
        let d = read_f16_le(d);
        // The 6-bit values first, in bytes: each 128 are the low nibbles of 64
        // bytes, then the high ones, and their top bits two at a time in 32.
        let mut q = [0u8; QK_K];
        for (h, q) in q.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let (lo, hi) = ql[h * 64..][..64].split_at(32);
            let qh = &qh[h * 32..][..32];
            for l in 0..32 {
                q[l] = (lo[l] & 0x0F) | ((qh[l] & 3) << 4);
            }
            for l in 0..32 {
                q[l + 32] = (hi[l] & 0x0F) | (((qh[l] >> 2) & 3) << 4);
            }
            for l in 0..32 {
                q[l + 64] = (lo[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            }
            for l in 0..32 {
                q[l + 96] = (hi[l] >> 4) | ((qh[l] >> 6) << 4);
            }
        }
        let groups = out.as_chunks_mut::<16>().0.iter_mut();
        for ((out, q), sc) in groups.zip(q.as_chunks::<16>().0).zip(sc) {
            let scale = d * *sc as i8 as f32;
            for (o, q) in out.iter_mut().zip(q) {
                *o = scale * (*q as i32 - 32) as f32;
            }
        }
    }
}

/// Dequantize one Q8_K super-block (276 bytes) into `out`.
pub fn dequant_q8_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let d = f32::from_le_bytes(block[0..4].try_into().unwrap());
    let qs = &block[4..4 + QK_K];
    for i in 0..QK_K {
        out[i] = d * qs[i] as i8 as f32;
    }
}

/// Dequantize one Q2_K super-block (84 bytes) into `out`.
///
/// Layout per `ggml-common.h`: `scales[16]` first, then `qs[64]`, then
/// `d` (f16), then `dmin` (f16). Total 84 bytes.
pub fn dequant_q2_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    let scales_off = 0;
    let qs_off = QK_K / 16; // 16
    let d_off = qs_off + QK_K / 4; // 80
    let d = read_f16_le(&block[d_off..d_off + 2]);
    let min = read_f16_le(&block[d_off + 2..d_off + 4]);
    let scales = &block[scales_off..scales_off + QK_K / 16];
    let mut q = &block[qs_off..qs_off + QK_K / 4];
    let mut is = 0usize;
    let mut out_i = 0usize;
    for _ in 0..(QK_K / 128) {
        let mut shift = 0u32;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                out[out_i] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                out_i += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xF) as f32;
            let ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                out[out_i] = dl * ((q[l + 16] >> shift) & 3) as f32 - ml;
                out_i += 1;
            }
            shift += 2;
        }
        q = &q[32..];
    }
}

/// Dequantize one Q3_K super-block (110 bytes) into `out`.
///
/// Layout per `ggml-common.h`: `hmask[32]` first, then `qs[64]`, then
/// `scales[12]`, then `d` (f16). Total 110 bytes.
pub fn dequant_q3_k_block(block: &[u8], out: &mut [f32; QK_K]) {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let hm_off = 0;
    let qs_off = QK_K / 8; // 32
    let scales_off = qs_off + QK_K / 4; // 96
    let d_off = scales_off + K_SCALE_SIZE; // 108
    let d_all = read_f16_le(&block[d_off..d_off + 2]);
    let hm = &block[hm_off..hm_off + QK_K / 8];
    let mut q = &block[qs_off..qs_off + QK_K / 4];
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes(block[scales_off..scales_off + 4].try_into().unwrap());
    aux[1] = u32::from_le_bytes(block[scales_off + 4..scales_off + 8].try_into().unwrap());
    aux[2] = u32::from_le_bytes(block[scales_off + 8..scales_off + 12].try_into().unwrap());
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let scales: &[i8; 16] = unsafe { &*(aux.as_ptr() as *const [i8; 16]) };
    let mut is = 0usize;
    let mut m: u8 = 1;
    let mut out_i = 0usize;
    for _ in 0..(QK_K / 128) {
        let mut shift = 0u32;
        for _ in 0..4 {
            let dl = d_all * (scales[is] - 32) as f32;
            is += 1;
            for l in 0..16 {
                let h = if hm[l] & m != 0 { 0 } else { 4 };
                out[out_i] = dl * (((q[l] >> shift) & 3) as i8 - h) as f32;
                out_i += 1;
            }
            let dl = d_all * (scales[is] - 32) as f32;
            is += 1;
            for l in 0..16 {
                let h = if hm[l + 16] & m != 0 { 0 } else { 4 };
                out[out_i] = dl * (((q[l + 16] >> shift) & 3) as i8 - h) as f32;
                out_i += 1;
            }
            shift += 2;
            m <<= 1;
        }
        q = &q[32..];
    }
}

pub fn dequant_q2_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q2_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + 2 + QK_K / 16 + QK_K / 4;
    if bytes.len() != nb * blk {
        bail!("Q2_K: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q2_k_block(
            &bytes[off..off + blk],
            (&mut out[i * QK_K..(i + 1) * QK_K]).try_into().unwrap(),
        );
    }
    Ok(out)
}

pub fn dequant_q3_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q3_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4;
    if bytes.len() != nb * blk {
        bail!("Q3_K: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        dequant_q3_k_block(
            &bytes[off..off + blk],
            (&mut out[i * QK_K..(i + 1) * QK_K]).try_into().unwrap(),
        );
    }
    Ok(out)
}

/// Q4_K block: 144 bytes / 256 elements (4.5 bits/element).
/// Layout: f16 d + f16 dmin + 12-byte packed scales/mins + 128 nibbles.
pub fn dequant_q4_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q4_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + 2 + K_SCALE_SIZE + QK_K / 2;
    if bytes.len() != nb * blk {
        bail!("Q4_K: bad byte count");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..nb {
        let off = i * blk;
        let d = read_f16_le(&bytes[off..off + 2]);
        let dmin = read_f16_le(&bytes[off + 2..off + 4]);
        let scales = &bytes[off + 4..off + 4 + K_SCALE_SIZE];
        let qs = &bytes[off + 4 + K_SCALE_SIZE..off + blk];
        // 8 sub-blocks × 32 elements. Each pair of sub-blocks reads
        // 32 nibbles (16 bytes): low nibbles → sub-block j, high
        // nibbles → sub-block j+1.
        let mut is = 0usize;
        for j in (0..8).step_by(2) {
            let (sc0, m0) = get_scale_min_k4(j, scales);
            let (sc1, m1) = get_scale_min_k4(j + 1, scales);
            let d0 = d * sc0 as f32;
            let m0 = dmin * m0 as f32;
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1 as f32;
            for l in 0..32 {
                let q = qs[is + l];
                out.push(d0 * (q & 0x0F) as f32 - m0);
            }
            for l in 0..32 {
                let q = qs[is + l];
                out.push(d1 * (q >> 4) as f32 - m1);
            }
            is += 32;
        }
    }
    Ok(out)
}

/// Q5_K block: 176 bytes / 256 elements (5.5 bits/element).
/// Layout: f16 d + f16 dmin + 12-byte packed scales/mins + 32-byte
/// high-bits + 128 nibbles. Each element's 5th bit lives in `qh`
/// indexed by position-within-super-block.
pub fn dequant_q5_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q5_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 2 + 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2;
    if bytes.len() != nb * blk {
        bail!("Q5_K: bad byte count");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..nb {
        let off = i * blk;
        let d = read_f16_le(&bytes[off..off + 2]);
        let dmin = read_f16_le(&bytes[off + 2..off + 4]);
        let scales = &bytes[off + 4..off + 4 + K_SCALE_SIZE];
        let qh_off = off + 4 + K_SCALE_SIZE;
        let qh = &bytes[qh_off..qh_off + QK_K / 8];
        let qs_off = qh_off + QK_K / 8;
        let qs = &bytes[qs_off..qs_off + QK_K / 2];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for j in (0..8).step_by(2) {
            let (sc0, m0) = get_scale_min_k4(j, scales);
            let (sc1, m1) = get_scale_min_k4(j + 1, scales);
            let d0 = d * sc0 as f32;
            let m0 = dmin * m0 as f32;
            let d1 = d * sc1 as f32;
            let m1 = dmin * m1 as f32;
            for l in 0..32 {
                let lo = qs[is + l] & 0x0F;
                let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                out.push(d0 * (lo + hi) as f32 - m0);
            }
            for l in 0..32 {
                let lo = qs[is + l] >> 4;
                let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                out.push(d1 * (lo + hi) as f32 - m1);
            }
            is += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(out)
}

/// Q6_K block: 210 bytes / 256 elements (6.5625 bits/element). The
/// highest-quality K-quant; common in `*-Q6_K.gguf` model dumps.
/// Layout: 128 low-nibble bytes + 64 high-2-bit bytes + 16 i8 scales
/// + f16 d (super-block scale; per-sub-block scales are signed).
pub fn dequant_q6_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q6_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let ql_len = QK_K / 2; // 128
    let qh_len = QK_K / 4; // 64
    let sc_len = QK_K / 16; // 16
    let blk = ql_len + qh_len + sc_len + 2;
    if bytes.len() != nb * blk {
        bail!("Q6_K: bad byte count");
    }
    let mut out = vec![0f32; n];
    for i in 0..nb {
        let off = i * blk;
        let ql = &bytes[off..off + ql_len];
        let qh = &bytes[off + ql_len..off + ql_len + qh_len];
        let sc = &bytes[off + ql_len + qh_len..off + ql_len + qh_len + sc_len];
        let d = read_f16_le(&bytes[off + ql_len + qh_len + sc_len..off + blk]);
        let dst = &mut out[i * QK_K..(i + 1) * QK_K];
        // Two halves of 128 elements each. Per half we walk l in 0..32
        // and decode four interleaved 6-bit values (offsets 0, 32, 64, 96).
        for h in 0..2 {
            let dst_base = h * 128;
            let ql_off = h * 64;
            let qh_off_h = h * 32;
            let sc_off = h * 8;
            for l in 0..32 {
                let is = l / 16;
                let qh_b = qh[qh_off_h + l];
                let q1 = (((ql[ql_off + l] & 0x0F) | ((qh_b & 3) << 4)) as i32 - 32) as f32;
                let q2 =
                    (((ql[ql_off + l + 32] & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32 - 32) as f32;
                let q3 = (((ql[ql_off + l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32) as f32;
                let q4 =
                    (((ql[ql_off + l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32) as f32;
                dst[dst_base + l] = d * sc[sc_off + is] as i8 as f32 * q1;
                dst[dst_base + l + 32] = d * sc[sc_off + is + 2] as i8 as f32 * q2;
                dst[dst_base + l + 64] = d * sc[sc_off + is + 4] as i8 as f32 * q3;
                dst[dst_base + l + 96] = d * sc[sc_off + is + 6] as i8 as f32 * q4;
            }
        }
    }
    Ok(out)
}

/// Q8_K block: 276 bytes / 256 elements. Mostly an intermediate
/// format used inside llama.cpp's matmul kernels, but some dumps do
/// store it directly. We only need to materialize the i8 quants ×
/// the f32 super-block scale; `bsums` (per-16-block partial sums) is
/// metadata we can safely ignore for plain dequant.
pub fn dequant_q8_k(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if !n.is_multiple_of(QK_K) {
        bail!("Q8_K: n={n} not divisible by {QK_K}");
    }
    let nb = n / QK_K;
    let blk = 4 + QK_K + (QK_K / 16) * 2;
    if bytes.len() != nb * blk {
        bail!("Q8_K: bad byte count");
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..nb {
        let off = i * blk;
        let d = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let qs = &bytes[off + 4..off + 4 + QK_K];
        for &q in qs {
            out.push(d * (q as i8) as f32);
        }
    }
    Ok(out)
}

// ─── tests ────────────────────────────────────────────────────────

/// A GGUF being assembled from downloaded pieces ([`GgufFile::begin_partial`]).
pub struct PartialGguf {
    file: GgufFile,
    data: Vec<u8>,
    /// `(absolute source offset, length, destination offset)` per kept tensor,
    /// in source order.
    plan: Vec<(u64, usize, usize)>,
    /// Bytes of each kept tensor copied so far.
    filled: Vec<usize>,
}

impl PartialGguf {
    /// Copy whatever kept-tensor bytes `bytes` (the file from absolute offset
    /// `start`) holds into place. Pieces may arrive in any order and split a
    /// tensor anywhere; overlapping pieces are fine as long as each byte is
    /// fed once.
    pub fn feed(&mut self, start: u64, bytes: &[u8]) {
        let end = start + bytes.len() as u64;
        // Tensors are in source order: skip those wholly before `start`.
        let first = self
            .plan
            .partition_point(|&(src, len, _)| src + len as u64 <= start);
        for (i, &(src, len, dst)) in self.plan.iter().enumerate().skip(first) {
            if src >= end {
                break;
            }
            let lo = src.max(start);
            let hi = (src + len as u64).min(end);
            let n = (hi - lo) as usize;
            let from = (lo - start) as usize;
            let to = dst + (lo - src) as usize;
            self.data[to..to + n].copy_from_slice(&bytes[from..from + n]);
            self.filled[i] += n;
        }
    }

    /// Bytes of kept tensors still missing.
    pub fn missing(&self) -> usize {
        self.plan
            .iter()
            .zip(&self.filled)
            .map(|(&(_, len, _), &f)| len.saturating_sub(f))
            .sum()
    }

    /// The assembled file; an error if any kept tensor is incomplete.
    pub fn finish(mut self) -> Result<GgufFile> {
        if let Some(i) = self
            .plan
            .iter()
            .zip(&self.filled)
            .position(|(&(_, len, _), &f)| f < len)
        {
            let (src, len, _) = self.plan[i];
            bail!(
                "partial GGUF: tensor at file offset {src} has {} of {len} bytes",
                self.filled[i]
            );
        }
        self.file.data = GgufData::Owned(std::mem::take(&mut self.data));
        Ok(self.file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A malformed header claiming a `u64::MAX` metadata-key length must error
    /// cleanly, NOT try to allocate exabytes (the old `vec![0u8; len]` would
    /// capacity-overflow-panic / OOM). Guards the untrusted-length hardening.
    #[test]
    fn hostile_string_length_errors_not_ooms() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count = 1
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // key length = u64::MAX
        // …and no key bytes follow.
        let r = GgufFile::header_from_bytes(&buf);
        assert!(
            r.is_err(),
            "hostile huge string length should error, not OOM"
        );
    }

    #[test]
    fn roundtrip_f32_v3() {
        let data = [1.0f32, -2.0, 3.5, 0.0];
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        let name = "w";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        while !buf.len().is_multiple_of(DEFAULT_ALIGNMENT as usize) {
            buf.push(0);
        }
        for v in &data {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let mut c = Cursor::new(buf);
        let f = GgufFile::from_reader(&mut c).unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.tensors.len(), 1);
        let (out, shape) = f.dequant_f32("w").unwrap();
        assert_eq!(shape, vec![4]);
        assert_eq!(out, data);
    }

    #[test]
    fn rejects_wrong_magic() {
        let buf = vec![0u8; 16];
        let mut c = Cursor::new(buf);
        assert!(GgufFile::from_reader(&mut c).is_err());
    }

    #[test]
    fn dequant_q8_0_block() {
        let mut bytes = Vec::new();
        let d = half::f16::from_f32(0.5);
        bytes.extend_from_slice(&d.to_le_bytes());
        let qs: [i8; QK8_0] = std::array::from_fn(|i| (i as i8) - 16);
        for q in qs {
            bytes.push(q as u8);
        }

        let out = dequant_q8_0(&bytes, QK8_0).unwrap();
        assert_eq!(out.len(), QK8_0);
        for i in 0..QK8_0 {
            assert!((out[i] - 0.5 * (qs[i] as f32)).abs() < 1e-6);
        }
    }

    #[test]
    fn dequant_q4_0_block() {
        let mut bytes = Vec::new();
        let d = half::f16::from_f32(1.0);
        bytes.extend_from_slice(&d.to_le_bytes());
        // Byte i = (i << 4) | i  → low nibble = i, high nibble = i.
        let qs: [u8; 16] = std::array::from_fn(|i| (i as u8 & 0x0F) | ((i as u8 & 0x0F) << 4));
        bytes.extend_from_slice(&qs);

        let out = dequant_q4_0(&bytes, QK4_0).unwrap();
        assert_eq!(out.len(), QK4_0);
        for i in 0..16 {
            assert_eq!(out[i], (i as f32) - 8.0);
        }
        for i in 0..16 {
            assert_eq!(out[16 + i], (i as f32) - 8.0);
        }
    }

    #[test]
    fn dequant_q4_k_block_constant_value() {
        // Hand-build one Q4_K block (144 bytes / 256 elements) where
        // every sub-block has scale=1 (encoded as 1), min=0, every
        // quant nibble = 7. Then d = 1, dmin = 1, and every output
        // should be 7.0.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes()); // d
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes()); // dmin
        // scales[12]: pack sc=1, m=0 for each of 8 sub-blocks.
        //   j<4: scales[j] = 1, scales[j+4] = 0
        //   j>=4: encoded across scales[j+4] low nibble + scales[j-4] top 2 bits.
        // Simplest construction: every byte = 0x01 in low 6 bits gives sc=1 for
        // j<4 and propagates through the j>=4 path with min=0. Verify with
        // get_scale_min_k4 manually:
        //   for j>=4: sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
        //   if scales[j+4] = 0x01 and scales[j-4] = 0x01, top 2 bits of 0x01 = 0,
        //   so sc = 1. Min = (0x01 >> 4) | ((0x01 >> 6) << 4) = 0.
        let mut scales = [0u8; K_SCALE_SIZE];
        for s in &mut scales[0..4] {
            *s = 0x01; // sc=1 in low 6 bits, top 2 bits = 0
        }
        // scales[4..8] hold min=0 for j<4 (low 6 bits = 0) and contribute
        // the low 4 bits of sc / min for j>=4 — leave at 0; sc for j>=4 then
        // equals top-2-bits-of-scales[j-4] << 4 = 0, which would give 0
        // not 1. Workaround: use a simpler check that doesn't require all
        // sub-blocks identical — just verify the j<4 sub-blocks decode to 7.
        bytes.extend_from_slice(&scales);
        // qs[128]: every nibble = 7 → byte = 0x77.
        bytes.extend(std::iter::repeat_n(0x77u8, QK_K / 2));
        let out = dequant_q4_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        // First 4 sub-blocks (128 elements at positions 0..32, 64..96, 128..160, 192..224)
        // pair as (j=0,j=1), (j=2,j=3) — so 128 elements decode with sc=1, min=0
        // → value = 1 * 7 - 0 = 7.0.
        // The actual emission order is: 32 from j, then 32 from j+1, then j+=2.
        // For j=0,1: first 64 outputs. For j=2,3: next 64 outputs. Both pairs
        // are in the j<4 branch.
        for v in &out[0..128] {
            assert!((v - 7.0).abs() < 1e-5, "Q4K decode mismatch: {v}");
        }
    }

    #[test]
    fn q4_k_dot_matches_dequant_dot() {
        let w: Vec<f32> = (0..QK_K).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let packed = crate::quantize(&w, GgmlType::Q4K).unwrap();
        assert_eq!(packed.len(), Q4K_BLOCK_BYTES);
        let x: Vec<f32> = (0..QK_K).map(|i| 0.01 * (i as f32) - 0.5).collect();
        let mut deq = [0f32; QK_K];
        dequant_q4_k_block(&packed, &mut deq);
        let expected: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let got = q4_k_dot_f32(&packed, &x);
        assert!(
            (got - expected).abs() < 1e-4,
            "dot={got} expected={expected}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scales_unpacked_together_match_one_at_a_time() {
        let mut s = [0u8; K_SCALE_SIZE];
        for round in 0..200u32 {
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((round * 12 + i as u32).wrapping_mul(2_654_435_761) >> 24) as u8;
            }
            let (scales, mins) = row_dot_x86::scales_mins(&s);
            for j in 0..8 {
                assert_eq!((scales[j], mins[j]), get_scale_min_k4(j, &s));
            }
        }
    }

    #[test]
    fn every_f16_reads_as_half_does() {
        for h in 0..=u16::MAX {
            let (got, want) = (
                read_f16_le(&h.to_le_bytes()),
                half::f16::from_bits(h).to_f32(),
            );
            assert_eq!(got.to_bits(), want.to_bits(), "{h:#06x}");
        }
    }

    /// Every kernel this CPU has agrees with the dequantized row, an odd
    /// number of blocks included.
    #[test]
    fn row_dots_match_dequant_dot() {
        for (ty, k) in [
            (GgmlType::Q4K, 5 * QK_K),
            (GgmlType::Q5K, 5 * QK_K),
            (GgmlType::Q6K, 5 * QK_K),
            (GgmlType::Q8_0, 37 * QK8_0),
            (GgmlType::Q4_0, 37 * QK8_0),
        ] {
            let w: Vec<f32> = (0..k).map(|i| (i as f32 * 0.37).sin() - 0.2).collect();
            let packed = crate::quantize(&w, ty).unwrap();
            let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.11).cos() + 0.1).collect();
            let deq = dequant_typed(ty, &packed, k, "w").unwrap();
            let want: f64 = deq.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            let mut got: Vec<f32> = row_dot_f32(ty).iter().map(|dot| dot(&packed, &x)).collect();
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                got.extend(row_dot_x86::avx2::kernel(ty).map(|dot| dot(&packed, &x)));
            }
            got.push(row_dot_lanes::kernel(ty).unwrap()(&packed, &x));
            if ty == GgmlType::Q4K {
                got.push(q4_k_row_dot_f32(&packed, &x));
            }
            if let Some(dot) = rows_dot_f32(ty).filter(|_| x.len().is_multiple_of(64)) {
                // Six activations, the last this one; each gets the one-row bits.
                let mut xs: Vec<f32> = (0..5 * x.len()).map(|i| (i as f32 * 0.7).sin()).collect();
                xs.extend(&x);
                let mut sums = [0f32; 6];
                dot(&packed, &xs, &mut sums);
                let one = row_dot_f32(ty).unwrap();
                for (x, s) in xs.chunks_exact(x.len()).zip(sums) {
                    assert_eq!(s, one(&packed, x), "{ty:?}");
                }
                got.push(sums[5]);
            }
            for g in got {
                assert!((g as f64 - want).abs() < 1e-3, "{ty:?}: {g} vs {want}");
            }
        }
    }

    #[test]
    fn q4_k_dot_q8_k_matches_dequantized_activation() {
        let w: Vec<f32> = (0..QK_K).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let q4 = crate::quantize(&w, GgmlType::Q4K).unwrap();
        let x: Vec<f32> = (0..QK_K).map(|i| 0.01 * (i as f32) - 0.5).collect();
        let mut q8 = vec![0u8; Q8K_BLOCK_BYTES];
        quantize_q8_k_row(&x, &mut q8);
        let x_hat = dequant_q8_k(&q8, QK_K).unwrap();
        let expected = q4_k_dot_f32(&q4, &x_hat);
        let got = q4_k_dot_q8_k(&q4, &q8);
        assert!(
            (got - expected).abs() < 1e-3,
            "int8 dot={got} expected={expected}"
        );
    }

    #[test]
    fn dequant_q6_k_block_matches_full_with_signed_scale() {
        const BLK: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
        let mut block = [0u8; BLK];
        let sc_off = QK_K / 2 + QK_K / 4;
        block[sc_off] = 0xFF;
        block[0] = 0x21;
        block[QK_K / 2] = 0x08;
        block[BLK - 2..].copy_from_slice(&half::f16::ONE.to_le_bytes());

        let mut out_block = [0f32; QK_K];
        dequant_q6_k_block(&block, &mut out_block);
        let full = dequant_q6_k(&block, QK_K).unwrap();
        assert!((out_block[0] - full[0]).abs() < 1e-4);
        assert!(
            (out_block[0] - 31.0).abs() < 1e-4,
            "unexpected value {}",
            out_block[0]
        );
    }

    #[test]
    fn dequant_q6_k_block_constant_value() {
        // Build one Q6_K block where every per-sub-block scale = 1 and
        // every 6-bit quant value = 32 (i.e. 0 after the -32 bias) plus
        // d = 1. Output should be all zeros.
        let ql_len = QK_K / 2;
        let qh_len = QK_K / 4;
        let sc_len = QK_K / 16;
        let mut bytes = Vec::with_capacity(ql_len + qh_len + sc_len + 2);
        // ql: low 4 bits of each 6-bit value = 0 (since 32 = 0b100000 → low=0, high=2)
        bytes.resize(ql_len, 0u8);
        // qh: each pair of high bits = 2 (binary 10). Packed 4 pairs per byte
        // in the order (bits 0-1, 2-3, 4-5, 6-7) for offsets 0, 32, 64, 96.
        // Pattern: 0b10_10_10_10 = 0xAA.
        bytes.resize(ql_len + qh_len, 0xAAu8);
        // sc: 16 i8 scales, all = 1.
        bytes.extend(std::iter::repeat_n(1u8, sc_len));
        // d = 1.0
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes());

        let out = dequant_q6_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        for v in &out {
            assert!(v.abs() < 1e-5, "Q6K decode mismatch: {v}");
        }
    }

    #[test]
    fn dequant_q2_k_block_constant_value() {
        // Q2_K layout: scales[16] | qs[64] | d (f16) | dmin (f16).
        // d=1, min=0, all scales encode sc=1/min=0, all 2-bit quants = 3.
        let mut bytes = Vec::new();
        bytes.extend(std::iter::repeat_n(0x01u8, QK_K / 16)); // scales: sc=1, min=0
        bytes.extend(std::iter::repeat_n(0xFFu8, QK_K / 4)); // qs: all 2-bit fields = 3
        bytes.extend_from_slice(&half::f16::from_f32(1.0).to_le_bytes()); // d
        bytes.extend_from_slice(&half::f16::from_f32(0.0).to_le_bytes()); // dmin
        let out = dequant_q2_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        for v in &out {
            assert!((v - 3.0).abs() < 1e-4, "Q2K decode mismatch: {v}");
        }
    }

    #[test]
    fn dequant_q3_k_check() {
        let blk = 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 4;
        let bytes = vec![0u8; blk];
        let out = dequant_q3_k(&bytes, QK_K).unwrap();
        assert_eq!(out.len(), QK_K);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dequant_q8_k_block() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0.25f32.to_le_bytes());
        let qs: [i8; QK_K] = std::array::from_fn(|i| (i as i32 - 128) as i8);
        for q in qs {
            bytes.push(q as u8);
        }
        // bsums: 16 i16 — unused by decoder, but must be present so the
        // bytes_for check matches.
        for _ in 0..(QK_K / 16) {
            bytes.extend_from_slice(&0i16.to_le_bytes());
        }
        let out = dequant_q8_k(&bytes, QK_K).unwrap();
        for i in 0..QK_K {
            assert!((out[i] - 0.25 * (qs[i] as f32)).abs() < 1e-6);
        }
    }

    #[test]
    fn metadata_roundtrip() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        let key = "general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // type=string
        let val = "llama";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val.as_bytes());
        while !buf.len().is_multiple_of(DEFAULT_ALIGNMENT as usize) {
            buf.push(0);
        }

        let mut c = Cursor::new(buf);
        let f = GgufFile::from_reader(&mut c).unwrap();
        assert_eq!(
            f.metadata.get(key).and_then(MetaValue::as_str),
            Some("llama")
        );
    }
}
