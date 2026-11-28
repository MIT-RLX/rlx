// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The menu: one [`Code`] per GGUF tensor type `rlx-gguf` encodes.

use anyhow::{Context, Result, anyhow, ensure};
use rlx_gguf::GgmlType;
use serde::{Deserialize, Serialize};

/// A storage code for one item — a GGUF tensor type.
///
/// Blocks run along a row of the item's quantization layout
/// ([`crate::item::Layout`]), so a row decodes on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(into = "String", try_from = "String")]
pub struct Code(pub GgmlType);

impl Code {
    /// The llama.cpp route's menu, cheapest first (LookAtMyQuant's
    /// `gguf_compiler.py`, with F16 for its BF16).
    pub const DEFAULT_MENU: &'static [GgmlType] = &[
        GgmlType::Q2K,
        GgmlType::IQ3XXS,
        GgmlType::Q3K,
        GgmlType::IQ4XS,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::F16,
    ];

    /// [`Self::DEFAULT_MENU`] as codes.
    pub fn default_menu() -> Vec<Code> {
        Self::DEFAULT_MENU.iter().map(|&t| Code(t)).collect()
    }

    /// Parse a comma-separated list of GGUF type names (`"Q4_K,Q6_K,F16"`).
    pub fn parse_menu(s: &str) -> Result<Vec<Code>> {
        s.split(',')
            .map(|t| t.trim().parse())
            .collect::<Result<Vec<_>>>()
    }

    pub fn ggml(self) -> GgmlType {
        self.0
    }

    pub fn name(self) -> &'static str {
        self.0.name()
    }

    /// Stored bits for one row of `cols` elements, or `None` when the code's
    /// block does not divide the row.
    pub fn row_bits(self, cols: usize) -> Option<u64> {
        rlx_gguf::bytes_for_public(self.0, cols).map(|b| b as u64 * 8)
    }

    /// Decode operations per weight, as the reference compiler assumes them
    /// (not measured with kernels): 1 for a plain float, 3 for a
    /// codebook (I-quant) lookup, 2 for a scalar block code.
    pub fn decode_ops(self) -> f64 {
        match self.0 {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 1.0,
            t if t.name().starts_with("IQ") => 3.0,
            _ => 2.0,
        }
    }

    /// Encode `src` (whole rows, row-major) at this code, then decode it: the
    /// values the model computes with when the item is stored this way.
    pub fn round_trip(self, src: &[f32]) -> Result<Vec<f32>> {
        if self.0 == GgmlType::F32 {
            return Ok(src.to_vec());
        }
        let bytes = self.encode(src)?;
        self.decode(&bytes, src.len())
    }

    /// The packed bytes for `src` (whole rows, row-major). Long inputs are
    /// encoded in block-aligned chunks across threads; blocks are
    /// independent, so the bytes are the same.
    pub fn encode(self, src: &[f32]) -> Result<Vec<u8>> {
        let parts = par_chunks(src.len(), |lo, hi| {
            rlx_gguf::quantize(&src[lo..hi], self.0)
                .with_context(|| format!("encode {}", self.name()))
        })?;
        Ok(parts.concat())
    }

    /// Whether llama.cpp's encoder for this type takes importance weights
    /// (`llama-quantize --imatrix`): the K-quants, the IQ codes and the legacy
    /// 4/5-bit codes.
    pub fn takes_importance(self) -> bool {
        use GgmlType as T;
        matches!(
            self.0,
            T::IQ1S
                | T::IQ1M
                | T::IQ2XXS
                | T::IQ2XS
                | T::IQ2S
                | T::IQ3XXS
                | T::IQ3S
                | T::IQ4NL
                | T::IQ4XS
                | T::Q2K
                | T::Q3K
                | T::Q4K
                | T::Q5K
                | T::Q6K
                | T::Q4_0
                | T::Q4_1
                | T::Q5_0
                | T::Q5_1
        )
    }

    /// [`Self::encode`] with importance weights: `qw` holds `cols` values per
    /// group of consecutive rows (one group for a matrix, one per expert for
    /// a bank). Codes without a weighted encoder ignore it.
    pub fn encode_weighted(self, src: &[f32], cols: usize, qw: Option<&[f32]>) -> Result<Vec<u8>> {
        let Some(qw) = qw.filter(|_| self.takes_importance()) else {
            return self.encode(src);
        };
        ensure!(
            cols > 0 && qw.len().is_multiple_of(cols) && !qw.is_empty(),
            "{} importance values for rows of {cols}",
            qw.len()
        );
        let groups = qw.len() / cols;
        ensure!(
            src.len().is_multiple_of(groups * cols),
            "{} values do not split into {groups} groups of rows of {cols}",
            src.len()
        );
        let per = src.len() / groups;
        let mut out = Vec::new();
        for g in 0..groups {
            out.extend(
                rlx_gguf::quantize_weighted(
                    &src[g * per..(g + 1) * per],
                    self.0,
                    cols,
                    &qw[g * cols..(g + 1) * cols],
                )
                .with_context(|| format!("encode {}", self.name()))?,
            );
        }
        Ok(out)
    }

    /// [`Self::round_trip`] through [`Self::encode_weighted`].
    pub fn round_trip_weighted(
        self,
        src: &[f32],
        cols: usize,
        qw: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        if self.0 == GgmlType::F32 {
            return Ok(src.to_vec());
        }
        let bytes = self.encode_weighted(src, cols, qw)?;
        self.decode(&bytes, src.len())
    }

    /// Decode `n` values from `bytes` (as [`Self::encode`] writes them).
    pub fn decode(self, bytes: &[u8], n: usize) -> Result<Vec<f32>> {
        let per = |m: usize| rlx_gguf::bytes_for_public(self.0, m).unwrap_or(0);
        let parts = par_chunks(n, |lo, hi| {
            let b = &bytes[per(lo)..per(hi)];
            rlx_gguf::dequant_typed(self.0, b, hi - lo, self.name())
                .with_context(|| format!("decode {}", self.name()))
        })?;
        Ok(parts.concat())
    }
}

/// Elements per parallel chunk: a multiple of every GGUF block (32, 64, 256).
const CHUNK: usize = 1 << 20;

/// `f(lo, hi)` over `[0, n)` in chunks of [`CHUNK`] across threads, in order.
/// One chunk (serial) when `n` is short or not a multiple of 256.
fn par_chunks<T: Send>(n: usize, f: impl Fn(usize, usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    if n <= CHUNK || !n.is_multiple_of(256) {
        return Ok(vec![f(0, n)?]);
    }
    let chunks = n.div_ceil(CHUNK);
    let threads = std::thread::available_parallelism()
        .map_or(4, |t| t.get())
        .min(chunks);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<Option<Result<T>>> = (0..chunks).map(|_| None).collect();
    let slots = std::sync::Mutex::new(&mut out);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= chunks {
                        break;
                    }
                    let r = f(k * CHUNK, ((k + 1) * CHUNK).min(n));
                    slots.lock().unwrap()[k] = Some(r);
                }
            });
        }
    });
    out.into_iter()
        .map(|r| r.expect("every chunk ran"))
        .collect()
}

impl std::fmt::Display for Code {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for Code {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        GgmlType::from_name(s)
            .map(Code)
            .ok_or_else(|| anyhow!("unknown GGUF type {s:?}"))
    }
}

impl From<Code> for String {
    fn from(c: Code) -> String {
        c.name().to_string()
    }
}

impl TryFrom<String> for Code {
    type Error = anyhow::Error;
    fn try_from(s: String) -> Result<Self> {
        s.parse()
    }
}
