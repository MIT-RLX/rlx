// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Sections**: named, typed storage appended to a flat `.rlxp` (or kept in
//! a section file of its own, `RLXSECT1`) — arrays, tables, state snapshots,
//! indexes, blobs, and parts that live in other files or behind a URL.
//!
//! A package is written once; sections are added after it. Each append is a
//! **segment**: the payloads, then a binary index, then a fixed footer at the
//! end of the file pointing at the index and at the footer before it. Old
//! bytes never move, so maps stay valid while a package grows, and an append
//! costs its own bytes, not a rewrite. A newer segment's section shadows an
//! older one of the same name (a state snapshot is just written again); a
//! tombstone removes one. [`compact_sections`] rewrites the file with only
//! the live sections.
//!
//! Readers that know nothing of sections read the package as before: its
//! header TOC never points past the original data. A flat package's header
//! gets [`FLAG_SECTIONS`] once its first segment is durable, so a reader
//! looks for sections only where some were written.
//!
//! For speed and I/O:
//!
//! - payloads are placed at an alignment of their own (64 B up to 2 MiB,
//!   absolute in the file), so a page- or huge-page-aligned section maps
//!   straight into `O_DIRECT`, GPU direct-storage or huge-page reads;
//! - a raw section is a borrowed slice of the map (no copy, no decode), and
//!   a typed array is a borrowed `&[T]` where its bytes allow;
//! - codecs: none, zstd, LZ4 (several GB/s to inflate), and block variants
//!   of both whose block table lets any block be inflated alone;
//! - the index is fixed 64-byte records sorted by name, read in place: open
//!   costs a footer and a sortedness check, a lookup a binary search per
//!   segment, and nothing is parsed or allocated for sections not asked for;
//! - sections carry an access group and hint, prefetched together
//!   (`madvise`), and many can be decoded at once ([`Sections::read_many`],
//!   on rayon with `parallel`).
//!
//! Layout (all little-endian):
//!
//! ```text
//! segment  = payload* index footer
//! index    = "RLXSIDX1" u32 version u32 n u64 strings_len  record[n]  strings
//! record   = u32 name_off u32 name_len u32 meta_off u32 meta_len
//!            u32 group_off u32 group_len  u8 kind u8 codec u8 log2(align)
//!            u8 flags(1 external, 2 checksum)  u32 0
//!            u64 offset u64 length u64 raw_length u64 xxh3(raw)
//! footer   = "RLXSFOOT" u32 version u32 0 u64 segment_start u64 index_offset
//!            u64 index_len u64 prev_footer (MAX: none) u64 generation
//!            u64 xxh3(index) u64 0 u64 xxh3(footer[..72])           (80 B)
//! blocks   = "SBLK" u8 codec u8[3] u32 block_size u32 n u64 raw_len
//!            u32 stored_len[n]  frame*
//! ```
//!
//! An append is durable once its footer is synced. One torn mid-write (a
//! crash) leaves a tail with no valid footer: readers step back to the last
//! valid one, and the next append cuts the tail off.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rlx_ir::bytes::{ByteReader, BytesError, LeBytes, decode_le};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use xxhash_rust::xxh3::xxh3_64;

use crate::flat::{FLAT_MAGIC, FlatHeader};

/// Magic of a file holding only sections.
pub const SECTION_FILE_MAGIC: &[u8; 8] = b"RLXSECT1";
const FOOTER_MAGIC: &[u8; 8] = b"RLXSFOOT";
const INDEX_MAGIC: &[u8; 8] = b"RLXSIDX1";
const BLOCKS_MAGIC: &[u8; 4] = b"SBLK";
/// Section layout version. Additions that old readers skip safely (the
/// record's version field, reserved sections) are format features
/// ([`crate::format`]), not a new layout version.
pub const SECTIONS_VERSION: u32 = 1;
/// Names under this prefix are the format's own: each segment's
/// `.rlxp/format`, tags (`.rlxp/tag/<name>`), releases
/// (`.rlxp/release/<version>`). Writers refuse them in user sections.
pub const RESERVED_PREFIX: &str = ".rlxp/";
pub const FORMAT_SECTION: &str = ".rlxp/format";
pub const TAG_PREFIX: &str = ".rlxp/tag/";
pub const RELEASE_PREFIX: &str = ".rlxp/release/";

/// Whether `name` is the format's own (under [`RESERVED_PREFIX`]).
pub fn is_reserved(name: &str) -> bool {
    name.starts_with(RESERVED_PREFIX)
}
/// Flat header flag: sections follow the package's data.
pub const FLAG_SECTIONS: u32 = 4;
const FOOTER_SIZE: usize = 80;
const RECORD_SIZE: usize = 64;
const INDEX_HEADER: usize = 24;
/// Least and most alignment of a section's payload.
pub const MIN_ALIGN: u64 = 64;
pub const MAX_ALIGN: u64 = 1 << 21;
/// Raw bytes per block of a block codec, unless a section says otherwise.
pub const DEFAULT_BLOCK_SIZE: u32 = 1 << 20;
const NO_PREV: u64 = u64::MAX;

/// What a section holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionKind {
    /// Bytes of a media type.
    Blob,
    /// A typed array: `dtype` and `shape`.
    Array,
    /// A table: `rows` and `columns`, each column an array section.
    Table,
    /// A state snapshot (caches, optimizer state, slots): written again to
    /// update.
    State,
    /// An index (a vector index's bytes, say) of a media type.
    Index,
    /// Removes the section of its name.
    Tombstone,
}

impl SectionKind {
    #[cfg(feature = "write")]
    fn code(self) -> u8 {
        match self {
            Self::Blob => 0,
            Self::Array => 1,
            Self::Table => 2,
            Self::State => 3,
            Self::Index => 4,
            Self::Tombstone => 255,
        }
    }

    fn of(code: u8) -> Result<Self> {
        Ok(match code {
            0 => Self::Blob,
            1 => Self::Array,
            2 => Self::Table,
            3 => Self::State,
            4 => Self::Index,
            255 => Self::Tombstone,
            c => bail!("unknown section kind {c}"),
        })
    }
}

/// How a section's payload is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionCodec {
    /// Raw: read in place.
    #[default]
    None,
    /// One zstd frame: smallest, slowest to inflate.
    Zstd,
    /// One LZ4 block: fast to inflate.
    Lz4,
    /// zstd per block, any block inflated alone.
    ZstdBlocks,
    /// LZ4 per block, any block inflated alone.
    Lz4Blocks,
}

impl SectionCodec {
    #[cfg(feature = "write")]
    fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Zstd => 1,
            Self::Lz4 => 2,
            Self::ZstdBlocks => 3,
            Self::Lz4Blocks => 4,
        }
    }

    fn of(code: u8) -> Result<Self> {
        Ok(match code {
            0 => Self::None,
            1 => Self::Zstd,
            2 => Self::Lz4,
            3 => Self::ZstdBlocks,
            4 => Self::Lz4Blocks,
            c => bail!("unknown section codec {c}"),
        })
    }

    fn is_blocks(self) -> bool {
        matches!(self, Self::ZstdBlocks | Self::Lz4Blocks)
    }
}

/// How a section is read, for the OS's readahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Access {
    Sequential,
    Random,
    /// Read once, soon: fetched ahead.
    Once,
}

/// A table's column: its name, dtype (`utf8` for text), and the array
/// section holding it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Column {
    pub name: String,
    pub dtype: String,
    pub section: String,
}

/// What a section says of itself (its index record's JSON, read only when
/// the section is).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SectionInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub columns: Vec<Column>,
    /// Where an external part lives: a path (relative: beside the file) or
    /// an `http(s)://` URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access: Option<Access>,
    /// Anything else the writer keeps with it.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub attrs: Value,
    /// The version of the section this one replaced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<Parent>,
}

/// The record a section version replaced: its segment, version and raw
/// checksum (xxh3-64, hex).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Parent {
    pub generation: u64,
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checksum: Option<String>,
    /// Compaction dropped the parent's generation: the version and checksum
    /// are its record, the bytes are gone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compacted: bool,
}

/// A named generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tag {
    pub name: String,
    pub generation: u64,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub created_unix: u64,
}

/// One segment, as history has it.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    pub generation: u64,
    pub segment_start: u64,
    pub bytes: u64,
    /// User sections written (tombstones included), sorted.
    pub written: Vec<String>,
    pub tags: Vec<String>,
    pub releases: Vec<String>,
    pub format: Option<crate::format::FormatInfo>,
}

/// One live section, as its record has it.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub name: String,
    pub kind: SectionKind,
    pub codec: SectionCodec,
    pub align: u64,
    pub group: Option<String>,
    /// Absolute offset in this file, or in the external part.
    pub offset: u64,
    /// Stored bytes.
    pub length: u64,
    /// Bytes once decoded.
    pub raw_length: u64,
    /// xxh3-64 of the raw bytes.
    pub checksum: Option<u64>,
    pub external: bool,
    pub info: SectionInfo,
    /// The segment it was written in.
    pub generation: u64,
    /// 1 for the first of its name, one more for each that replaced it
    /// (tombstones counted); 0 when written before versions were kept.
    pub version: u32,
}

/// Size in bytes of one element of `dtype` (`None` for `utf8` and unknown).
pub fn dtype_size(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "u8" | "i8" | "bool" => 1,
        "u16" | "i16" | "f16" | "bf16" => 2,
        "u32" | "i32" | "f32" => 4,
        "u64" | "i64" | "f64" => 8,
        _ => return None,
    })
}

#[cfg(feature = "write")]
fn align_up(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Footer {
    segment_start: u64,
    index_offset: u64,
    index_len: u64,
    prev: u64,
    generation: u64,
    index_hash: u64,
}

impl Footer {
    #[cfg(feature = "write")]
    fn encode(&self) -> [u8; FOOTER_SIZE] {
        let mut b = [0u8; FOOTER_SIZE];
        b[..8].copy_from_slice(FOOTER_MAGIC);
        b[8..12].copy_from_slice(&SECTIONS_VERSION.to_le_bytes());
        for (at, v) in [
            (16, self.segment_start),
            (24, self.index_offset),
            (32, self.index_len),
            (40, self.prev),
            (48, self.generation),
            (56, self.index_hash),
        ] {
            b[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        let h = xxh3_64(&b[..72]);
        b[72..80].copy_from_slice(&h.to_le_bytes());
        b
    }

    /// The footer at `at`, when it is one and its index is whole.
    fn read(bytes: &[u8], at: usize) -> Option<Self> {
        let b = bytes.get(at..at + FOOTER_SIZE)?;
        // Fields in file order; the layout is the mirror of `encode`.
        let parse = || -> Result<Option<Self>, BytesError> {
            let mut r = ByteReader::new(b);
            let magic: [u8; 8] = r.read()?;
            let version: u32 = r.read()?;
            r.skip(4)?; // reserved
            let f = Self {
                segment_start: r.read()?,
                index_offset: r.read()?,
                index_len: r.read()?,
                prev: r.read()?,
                generation: r.read()?,
                index_hash: r.read()?,
            };
            r.skip(8)?; // reserved
            let hash: u64 = r.read()?;
            let ok =
                &magic == FOOTER_MAGIC && version <= SECTIONS_VERSION && hash == xxh3_64(&b[..72]);
            Ok(ok.then_some(f))
        };
        let f = parse().ok()??;
        let end = f.index_offset.checked_add(f.index_len)?;
        if f.segment_start > f.index_offset || end > at as u64 {
            return None;
        }
        let index = bytes.get(f.index_offset as usize..end as usize)?;
        (xxh3_64(index) == f.index_hash).then_some(f)
    }
}

/// The last valid footer's offset: at the very end, or — when `scan` — the
/// nearest one before a torn tail.
fn last_footer(bytes: &[u8], scan: bool) -> Option<(usize, Footer)> {
    let n = bytes.len();
    if n < FOOTER_SIZE {
        return None;
    }
    let end = n - FOOTER_SIZE;
    if let Some(f) = Footer::read(bytes, end) {
        return Some((end, f));
    }
    if !scan {
        return None;
    }
    // Footers sit at multiples of 8.
    let mut at = end & !7;
    loop {
        if &bytes[at..at + 8] == FOOTER_MAGIC
            && let Some(f) = Footer::read(bytes, at)
        {
            return Some((at, f));
        }
        if at < 8 {
            return None;
        }
        at -= 8;
    }
}

/// Whether sections may follow `bytes`' data, and where the file's own
/// header ends.
fn holds_sections(bytes: &[u8]) -> Option<bool> {
    if bytes.starts_with(SECTION_FILE_MAGIC) {
        return Some(true);
    }
    if bytes.starts_with(FLAT_MAGIC) {
        let h = FlatHeader::decode(bytes).ok()?;
        return Some(h.flags & FLAG_SECTIONS != 0);
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct Segment {
    footer_at: usize,
    footer: Footer,
    records: usize,
    n: usize,
    strings: usize,
    strings_len: usize,
}

/// The sections of a file: its segments' indexes, read in place.
#[derive(Debug, Clone)]
pub struct Sections<'a> {
    bytes: &'a [u8],
    /// Newest first.
    segments: Vec<Segment>,
    /// Where the first segment starts.
    base_end: u64,
    base: Option<PathBuf>,
    #[cfg(unix)]
    map: Option<&'a memmap2::Mmap>,
}

impl<'a> Sections<'a> {
    /// The sections in `bytes` (a flat package's or a section file's whole
    /// contents); none when it holds none.
    pub fn parse(bytes: &'a [u8]) -> Result<Option<Self>> {
        let scan = match holds_sections(bytes) {
            Some(false) => return Ok(None),
            Some(true) => true,
            None => false,
        };
        let Some((mut at, mut footer)) = last_footer(bytes, scan) else {
            return Ok(None);
        };
        let mut segments = Vec::new();
        loop {
            segments.push(Self::segment(bytes, at, footer)?);
            if footer.prev == NO_PREV {
                break;
            }
            let prev = footer.prev as usize;
            let older = Footer::read(bytes, prev)
                .with_context(|| format!("the section footer at {prev} is not whole"))?;
            ensure!(
                older.generation < footer.generation && prev < at,
                "section footers out of order at {prev}"
            );
            (at, footer) = (prev, older);
        }
        let base_end = segments.last().expect("one segment").footer.segment_start;
        let sections = Self {
            bytes,
            segments,
            base_end,
            base: None,
            #[cfg(unix)]
            map: None,
        };
        // Each segment says which format features reading it needs.
        for s in 0..sections.segments.len() {
            if let Some(info) = sections.segment_format(s)? {
                info.check(&format!(
                    "section generation {}",
                    sections.segments[s].footer.generation
                ))?;
            }
        }
        Ok(Some(sections))
    }

    /// Segment `s`'s own format record.
    fn segment_format(&self, s: usize) -> Result<Option<crate::format::FormatInfo>> {
        let Some(i) = self.find_in(s, FORMAT_SECTION)? else {
            return Ok(None);
        };
        let sec = self.section_at(s, i)?;
        let raw = self.bytes(&sec)?;
        Ok(Some(
            serde_json::from_slice(&raw).context("a segment's format record")?,
        ))
    }

    fn segment(bytes: &'a [u8], footer_at: usize, footer: Footer) -> Result<Segment> {
        let at = footer.index_offset as usize;
        let ix = &bytes[at..at + footer.index_len as usize];
        ensure!(
            ix.len() >= INDEX_HEADER && &ix[..8] == INDEX_MAGIC,
            "no section index at {at}"
        );
        let mut r = ByteReader::at(ix, 8)?;
        let version: u32 = r.read()?;
        ensure!(
            version <= SECTIONS_VERSION,
            "section index version {version} is newer than this reader"
        );
        let n = r.read::<u32>()? as usize;
        let strings_len = r.read::<u64>()? as usize;
        // Checked: `strings_len` comes from the file and must not wrap the sum
        // into a plausible size.
        ensure!(
            n.checked_mul(RECORD_SIZE)
                .and_then(|recs| recs.checked_add(strings_len))
                == Some(r.remaining()),
            "the section index at {at} is not its stated size"
        );
        let seg = Segment {
            footer_at,
            footer,
            records: at + INDEX_HEADER,
            n,
            strings: at + INDEX_HEADER + n * RECORD_SIZE,
            strings_len,
        };
        // Names in bounds and strictly sorted: lookups binary-search them.
        let mut last: Option<&[u8]> = None;
        for i in 0..n {
            let name = Self::field(bytes, &seg, i, 0)?;
            ensure!(
                last.is_none_or(|l| l < name),
                "section index at {at} is not sorted"
            );
            last = Some(name);
        }
        Ok(seg)
    }

    /// Record `i`'s string field at `at` (0 name, 8 meta, 16 group).
    fn field(bytes: &'a [u8], seg: &Segment, i: usize, at: usize) -> Result<&'a [u8]> {
        let mut r = ByteReader::at(bytes, seg.records + i * RECORD_SIZE + at)?;
        let (off, len) = (r.read::<u32>()? as usize, r.read::<u32>()? as usize);
        let Some(end) = off.checked_add(len).filter(|&end| end <= seg.strings_len) else {
            bail!("section record {i} points past its strings");
        };
        Ok(&bytes[seg.strings + off..seg.strings + end])
    }

    /// Resolve external parts relative to `dir` (the file's directory).
    pub fn with_base(mut self, dir: impl Into<PathBuf>) -> Self {
        self.base = Some(dir.into());
        self
    }

    #[cfg(unix)]
    pub(crate) fn with_map(mut self, map: Option<&'a memmap2::Mmap>) -> Self {
        self.map = map;
        self
    }

    /// The newest generation (0 for a view before any segment).
    pub fn generation(&self) -> u64 {
        self.segments.first().map_or(0, |s| s.footer.generation)
    }

    /// Every generation held, oldest first.
    pub fn generations(&self) -> Vec<u64> {
        self.segments
            .iter()
            .rev()
            .map(|s| s.footer.generation)
            .collect()
    }

    /// Where the first segment starts: the end of what came before.
    pub fn base_end(&self) -> u64 {
        self.base_end
    }

    /// The sections as they were after `generation` (0: before any). A
    /// generation compaction dropped is an error naming those kept.
    pub fn as_of(&self, generation: u64) -> Result<Self> {
        ensure!(
            generation == 0 || self.generations().contains(&generation),
            "generation {generation} is not held (held: {:?})",
            self.generations()
        );
        let mut view = self.clone();
        view.segments.retain(|s| s.footer.generation <= generation);
        Ok(view)
    }

    /// The sections at tag `name`.
    pub fn at_tag(&self, name: &str) -> Result<Self> {
        let tag = self
            .tags()?
            .into_iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow!("no tag `{name}`"))?;
        self.as_of(tag.generation)
    }

    /// Record `name` in segment `s` only.
    fn find_in(&self, s: usize, name: &str) -> Result<Option<usize>> {
        let seg = &self.segments[s];
        let (mut lo, mut hi) = (0, seg.n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            match Self::field(self.bytes, seg, mid, 0)?.cmp(name.as_bytes()) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(Some(mid)),
            }
        }
        Ok(None)
    }

    /// The newest record named `name`: segment, index.
    fn find(&self, name: &str) -> Result<Option<(usize, usize)>> {
        for s in 0..self.segments.len() {
            if let Some(i) = self.find_in(s, name)? {
                return Ok(Some((s, i)));
            }
        }
        Ok(None)
    }

    /// Every record of `name`, newest first, tombstones included: its
    /// versions.
    pub fn lineage(&self, name: &str) -> Result<Vec<Section>> {
        let mut out = Vec::new();
        for s in 0..self.segments.len() {
            if let Some(i) = self.find_in(s, name)? {
                out.push(self.section_at(s, i)?);
            }
        }
        Ok(out)
    }

    /// Version `version` of section `name`, while its segment is held.
    pub fn get_version(&self, name: &str, version: u32) -> Result<Option<Section>> {
        Ok(self
            .lineage(name)?
            .into_iter()
            .find(|s| s.version == version && s.kind != SectionKind::Tombstone))
    }

    /// The newest record of every name (tombstones included), the format
    /// record excepted.
    pub(crate) fn newest_all(&self) -> Result<std::collections::BTreeMap<String, Section>> {
        let mut seen = std::collections::BTreeMap::new();
        for s in 0..self.segments.len() {
            for i in 0..self.segments[s].n {
                let name = Self::field(self.bytes, &self.segments[s], i, 0)?;
                if !seen.contains_key(name) {
                    seen.insert(name, (s, i));
                }
            }
        }
        let mut out = std::collections::BTreeMap::new();
        for (name, (s, i)) in seen {
            if name == FORMAT_SECTION.as_bytes() {
                continue;
            }
            let sec = self.section_at(s, i)?;
            out.insert(sec.name.clone(), sec);
        }
        Ok(out)
    }

    /// The newest segment's format record: who wrote it, which features.
    pub fn format(&self) -> Result<Option<crate::format::FormatInfo>> {
        if self.segments.is_empty() {
            return Ok(None);
        }
        self.segment_format(0)
    }

    /// Every tag, by generation.
    pub fn tags(&self) -> Result<Vec<Tag>> {
        let mut out = Vec::new();
        for sec in self.live_all()? {
            if let Some(name) = sec.name.strip_prefix(TAG_PREFIX) {
                let mut t: Tag =
                    serde_json::from_slice(&self.bytes(&sec)?).context("a tag record")?;
                t.name = name.to_string();
                out.push(t);
            }
        }
        out.sort_by_key(|t| t.generation);
        Ok(out)
    }

    /// Every release, oldest version first.
    pub fn releases(&self) -> Result<Vec<crate::releases::Release>> {
        let mut out = Vec::new();
        for sec in self.live_all()? {
            if sec.name.starts_with(RELEASE_PREFIX) {
                out.push(
                    serde_json::from_slice::<crate::releases::Release>(&self.bytes(&sec)?)
                        .context("a release record")?,
                );
            }
        }
        out.sort_by(|a, b| crate::releases::semver_cmp(&a.version, &b.version));
        Ok(out)
    }

    /// Each held segment, oldest first: what it wrote, its tags and
    /// releases, its format record.
    pub fn history(&self) -> Result<Vec<Generation>> {
        let tags = self.tags()?;
        let releases = self.releases()?;
        let mut out = Vec::new();
        for s in (0..self.segments.len()).rev() {
            let seg = self.segments[s];
            let mut written = Vec::new();
            for i in 0..seg.n {
                let name = std::str::from_utf8(Self::field(self.bytes, &seg, i, 0)?)
                    .context("a section name is not UTF-8")?;
                if !is_reserved(name) {
                    written.push(name.to_string());
                }
            }
            let g = seg.footer.generation;
            out.push(Generation {
                generation: g,
                segment_start: seg.footer.segment_start,
                bytes: (seg.footer_at + FOOTER_SIZE) as u64 - seg.footer.segment_start,
                written,
                tags: tags
                    .iter()
                    .filter(|t| t.generation == g)
                    .map(|t| t.name.clone())
                    .collect(),
                releases: releases
                    .iter()
                    .filter(|r| r.generation == g)
                    .map(|r| r.version.clone())
                    .collect(),
                format: self.segment_format(s)?,
            });
        }
        Ok(out)
    }

    fn section_at(&self, s: usize, i: usize) -> Result<Section> {
        let seg = &self.segments[s];
        let r = &self.bytes[seg.records + i * RECORD_SIZE..seg.records + (i + 1) * RECORD_SIZE];
        let text = |at| -> Result<String> {
            Ok(std::str::from_utf8(Self::field(self.bytes, seg, i, at)?)
                .context("a section string is not UTF-8")?
                .to_string())
        };
        let meta = Self::field(self.bytes, seg, i, 8)?;
        let info = if meta.is_empty() {
            SectionInfo::default()
        } else {
            serde_json::from_slice(meta).context("a section's info")?
        };
        let group = text(16)?;
        let mut rd = ByteReader::at(r, 24)?;
        let [kind, codec, align_log2, flags]: [u8; 4] = rd.read()?;
        let version: u32 = rd.read()?;
        let (offset, length, raw_length, checksum): (u64, u64, u64, u64) =
            (rd.read()?, rd.read()?, rd.read()?, rd.read()?);
        Ok(Section {
            name: text(0)?,
            kind: SectionKind::of(kind)?,
            codec: SectionCodec::of(codec)?,
            align: 1u64.checked_shl(align_log2 as u32).unwrap_or(0),
            group: (!group.is_empty()).then_some(group),
            offset,
            length,
            raw_length,
            checksum: (flags & 2 != 0).then_some(checksum),
            external: flags & 1 != 0,
            info,
            generation: seg.footer.generation,
            version,
        })
    }

    /// Section `name`, if live.
    pub fn get(&self, name: &str) -> Result<Option<Section>> {
        let Some((s, i)) = self.find(name)? else {
            return Ok(None);
        };
        let sec = self.section_at(s, i)?;
        Ok((sec.kind != SectionKind::Tombstone).then_some(sec))
    }

    fn require(&self, name: &str) -> Result<Section> {
        self.get(name)?
            .ok_or_else(|| anyhow!("no section `{name}`"))
    }

    /// Every live section's name, sorted.
    pub fn names(&self) -> Result<Vec<String>> {
        Ok(self.live()?.into_iter().map(|s| s.name).collect())
    }

    /// Every live user section (none of the format's own), sorted by name.
    pub fn live(&self) -> Result<Vec<Section>> {
        Ok(self
            .live_all()?
            .into_iter()
            .filter(|s| !is_reserved(&s.name))
            .collect())
    }

    /// Every live section, the format's own (tags, releases) included.
    pub fn live_all(&self) -> Result<Vec<Section>> {
        Ok(self
            .newest_all()?
            .into_values()
            .filter(|s| s.kind != SectionKind::Tombstone)
            .collect())
    }

    /// The section's stored bytes: in place, or fetched from its part.
    pub fn stored(&self, sec: &Section) -> Result<Cow<'a, [u8]>> {
        if !sec.external {
            let end = sec.offset.checked_add(sec.length).context("section size")?;
            ensure!(
                end as usize <= self.bytes.len(),
                "section `{}` runs past the file",
                sec.name
            );
            return Ok(Cow::Borrowed(
                &self.bytes[sec.offset as usize..end as usize],
            ));
        }
        let uri = sec
            .info
            .uri
            .as_deref()
            .with_context(|| format!("external section `{}` names no uri", sec.name))?;
        Ok(Cow::Owned(fetch_part(
            self.base.as_deref(),
            uri,
            sec.offset,
            sec.length,
        )?))
    }

    /// The section's raw bytes: a borrowed slice of the file for a raw
    /// section, else decoded.
    pub fn bytes(&self, sec: &Section) -> Result<Cow<'a, [u8]>> {
        let stored = self.stored(sec)?;
        if sec.codec == SectionCodec::None {
            return Ok(stored);
        }
        let raw = decode(sec.codec, &stored, sec.raw_length)?;
        Ok(Cow::Owned(raw))
    }

    /// [`Self::bytes`] of section `name`.
    pub fn read(&self, name: &str) -> Result<Cow<'a, [u8]>> {
        self.bytes(&self.require(name)?)
    }

    /// Block `index` of a block-coded section, inflated alone.
    pub fn block(&self, sec: &Section, index: usize) -> Result<Vec<u8>> {
        ensure!(
            sec.codec.is_blocks(),
            "section `{}` is not block-coded",
            sec.name
        );
        let stored = self.stored(sec)?;
        let blocks = Blocks::parse(&stored)?;
        blocks.decode_one(&stored, index)
    }

    /// Array section `name` as `T`s: borrowed where its bytes are raw and
    /// aligned, else copied.
    pub fn array<T: LeBytes>(&self, name: &str) -> Result<Cow<'a, [T]>> {
        let sec = self.require(name)?;
        let dtype = sec.info.dtype.as_deref().unwrap_or("u8");
        ensure!(
            dtype_size(dtype) == Some(std::mem::size_of::<T>()),
            "section `{name}` is {dtype}, not {}-byte elements",
            std::mem::size_of::<T>()
        );
        Ok(match self.bytes(&sec)? {
            Cow::Borrowed(b) => decode_le::<T>(b),
            Cow::Owned(v) => Cow::Owned(rlx_ir::bytes::decode_le_vec::<T>(&v)),
        })
    }

    /// Table section `name`.
    pub fn table(&self, name: &str) -> Result<Table<'_, 'a>> {
        let sec = self.require(name)?;
        ensure!(
            sec.kind == SectionKind::Table,
            "section `{name}` is not a table"
        );
        Ok(Table {
            sections: self,
            rows: sec.info.rows.unwrap_or(0) as usize,
            columns: sec.info.columns,
        })
    }

    /// The raw bytes of each of `names`, decoded at once (on rayon with
    /// `parallel`).
    pub fn read_many(&self, names: &[&str]) -> Result<Vec<Cow<'a, [u8]>>> {
        let secs = names
            .iter()
            .map(|n| self.require(n))
            .collect::<Result<Vec<_>>>()?;
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            secs.par_iter().map(|s| self.bytes(s)).collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            secs.iter().map(|s| self.bytes(s)).collect()
        }
    }

    /// Ask the OS to read ahead every in-file section of `group` (all, for
    /// `None`), with each one's access hint. Best-effort; a no-op off Unix
    /// or on owned bytes.
    pub fn prefetch(&self, group: Option<&str>) -> Result<usize> {
        let mut n = 0;
        for sec in self.live()? {
            if sec.external || (group.is_some() && sec.group.as_deref() != group) {
                continue;
            }
            n += 1;
            #[cfg(unix)]
            if let Some(map) = self.map {
                use memmap2::Advice;
                let (at, len) = (sec.offset as usize, sec.length as usize);
                if len > 0 {
                    match sec.info.access {
                        Some(Access::Sequential) => {
                            let _ = map.advise_range(Advice::Sequential, at, len);
                        }
                        Some(Access::Random) => {
                            let _ = map.advise_range(Advice::Random, at, len);
                        }
                        _ => {}
                    }
                    let _ = map.advise_range(Advice::WillNeed, at, len);
                }
            }
        }
        Ok(n)
    }

    /// Check every live section's raw bytes against its checksum; how many
    /// carried one.
    pub fn verify(&self) -> Result<usize> {
        let mut checked = 0;
        for sec in self.live_all()? {
            if let Some(want) = sec.checksum {
                let raw = self.bytes(&sec)?;
                ensure!(
                    raw.len() as u64 == sec.raw_length,
                    "section `{}` decodes to {} bytes, not {}",
                    sec.name,
                    raw.len(),
                    sec.raw_length
                );
                ensure!(
                    xxh3_64(&raw) == want,
                    "section `{}` fails its checksum",
                    sec.name
                );
                checked += 1;
            }
        }
        Ok(checked)
    }
}

/// A table section's columns.
#[derive(Debug)]
pub struct Table<'s, 'a> {
    sections: &'s Sections<'a>,
    pub rows: usize,
    pub columns: Vec<Column>,
}

impl<'a> Table<'_, 'a> {
    fn column_of(&self, name: &str) -> Result<&Column> {
        self.columns
            .iter()
            .find(|c| c.name == name)
            .ok_or_else(|| anyhow!("no column `{name}`"))
    }

    /// Fixed-width column `name` as `T`s.
    pub fn column<T: LeBytes>(&self, name: &str) -> Result<Cow<'a, [T]>> {
        let c = self.column_of(name)?;
        let v = self.sections.array::<T>(&c.section)?;
        ensure!(
            v.len() == self.rows,
            "column `{name}` has {} values for {} rows",
            v.len(),
            self.rows
        );
        Ok(v)
    }

    /// Text column `name`.
    pub fn text(&self, name: &str) -> Result<TextColumn<'a>> {
        let c = self.column_of(name)?;
        ensure!(
            c.dtype == "utf8",
            "column `{name}` is {}, not utf8",
            c.dtype
        );
        let offsets = self
            .sections
            .array::<u64>(&format!("{}.offsets", c.section))?;
        let data = self.sections.read(&c.section)?;
        ensure!(
            offsets.len() == self.rows + 1
                && offsets.windows(2).all(|w| w[0] <= w[1])
                && offsets.last().copied() == Some(data.len() as u64),
            "column `{name}`'s offsets do not frame its text"
        );
        Ok(TextColumn { offsets, data })
    }
}

/// A text column: row `i` is `data[offsets[i]..offsets[i + 1]]`.
#[derive(Debug)]
pub struct TextColumn<'a> {
    offsets: Cow<'a, [u64]>,
    data: Cow<'a, [u8]>,
}

impl TextColumn<'_> {
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, i: usize) -> Result<&str> {
        let (a, b) = (self.offsets[i] as usize, self.offsets[i + 1] as usize);
        std::str::from_utf8(&self.data[a..b]).context("text column row is not UTF-8")
    }
}

/// An external part's bytes `offset..offset + length`.
fn fetch_part(base: Option<&Path>, uri: &str, offset: u64, length: u64) -> Result<Vec<u8>> {
    if uri.starts_with("http://") || uri.starts_with("https://") {
        #[cfg(feature = "remote")]
        {
            if length == 0 {
                return Ok(Vec::new());
            }
            let mut b = crate::remote::http_range(uri, offset, offset + length - 1)?;
            ensure!(
                b.len() as u64 >= length,
                "{uri} gave {} of {length} bytes",
                b.len()
            );
            b.truncate(length as usize);
            return Ok(b);
        }
        #[cfg(not(feature = "remote"))]
        bail!("section part {uri}: rlx-pkg was built without `remote`");
    }
    let path = Path::new(uri.strip_prefix("file://").unwrap_or(uri));
    let path = match base {
        Some(dir) if path.is_relative() => dir.join(path),
        _ => path.to_path_buf(),
    };
    use std::io::{Read, Seek, SeekFrom};
    let mut f =
        std::fs::File::open(&path).with_context(|| format!("section part {}", path.display()))?;
    f.seek(SeekFrom::Start(offset))?;
    let mut b = vec![0u8; length as usize];
    f.read_exact(&mut b).with_context(|| {
        format!(
            "section part {}: {length} bytes at {offset}",
            path.display()
        )
    })?;
    Ok(b)
}

/// A block-coded payload's header and block table.
struct Blocks {
    codec: SectionCodec,
    block_size: usize,
    raw_len: usize,
    /// Each block's stored range.
    ranges: Vec<(usize, usize)>,
}

impl Blocks {
    fn parse(b: &[u8]) -> Result<Self> {
        ensure!(
            b.len() >= 24 && &b[..4] == BLOCKS_MAGIC,
            "not a block-coded payload"
        );
        // Header (24 bytes), then the block-length table, then the blocks.
        let mut r = ByteReader::at(b, 4)?;
        let codec = match r.read::<u8>()? {
            1 => SectionCodec::Zstd,
            2 => SectionCodec::Lz4,
            c => bail!("unknown block codec {c}"),
        };
        r.skip(3)?;
        let block_size = r.read::<u32>()? as usize;
        let n = r.read::<u32>()? as usize;
        let raw_len = r.read::<u64>()? as usize;
        ensure!(block_size > 0, "block size 0");
        ensure!(
            n == raw_len.div_ceil(block_size),
            "{n} blocks for {raw_len} bytes of {block_size}"
        );
        let lens = r
            .slice::<u32>(n)
            .context("block table runs past the payload")?;
        let mut at = r.position();
        let mut ranges = Vec::with_capacity(n);
        for (i, &len) in lens.iter().enumerate() {
            let len = len as usize;
            ensure!(at + len <= b.len(), "block {i} runs past the payload");
            ranges.push((at, at + len));
            at += len;
        }
        Ok(Self {
            codec,
            block_size,
            raw_len,
            ranges,
        })
    }

    fn raw_of(&self, i: usize) -> usize {
        (self.raw_len - i * self.block_size).min(self.block_size)
    }

    fn decode_one(&self, b: &[u8], i: usize) -> Result<Vec<u8>> {
        let &(a, e) = self
            .ranges
            .get(i)
            .with_context(|| format!("no block {i} of {}", self.ranges.len()))?;
        decode(self.codec, &b[a..e], self.raw_of(i) as u64)
    }

    fn decode_all(&self, b: &[u8]) -> Result<Vec<u8>> {
        let one = |i| self.decode_one(b, i);
        #[cfg(feature = "parallel")]
        let parts: Vec<Vec<u8>> = {
            use rayon::prelude::*;
            (0..self.ranges.len())
                .into_par_iter()
                .map(one)
                .collect::<Result<_>>()?
        };
        #[cfg(not(feature = "parallel"))]
        let parts: Vec<Vec<u8>> = (0..self.ranges.len()).map(one).collect::<Result<_>>()?;
        Ok(parts.concat())
    }
}

/// `stored` decoded by `codec` to exactly `raw_len` bytes.
fn decode(codec: SectionCodec, stored: &[u8], raw_len: u64) -> Result<Vec<u8>> {
    let raw = match codec {
        SectionCodec::None => stored.to_vec(),
        SectionCodec::Zstd => crate::tier::decode_zstd(stored)?,
        SectionCodec::Lz4 => lz4_flex::block::decompress(stored, raw_len as usize)
            .map_err(|e| anyhow!("lz4: {e}"))?,
        SectionCodec::ZstdBlocks | SectionCodec::Lz4Blocks => {
            let blocks = Blocks::parse(stored)?;
            let want = match codec {
                SectionCodec::ZstdBlocks => SectionCodec::Zstd,
                _ => SectionCodec::Lz4,
            };
            ensure!(
                blocks.codec == want,
                "block codec does not match the record"
            );
            blocks.decode_all(stored)?
        }
    };
    ensure!(
        raw.len() as u64 == raw_len,
        "decoded {} bytes, not {raw_len}",
        raw.len()
    );
    Ok(raw)
}

/// Where the sections of the package at `path` are: a flat package or a
/// section file holds its own; a directory package keeps them in its
/// `sections.rlxs`, a ZIP package (whose directory is at its end, so
/// nothing can follow it) in `<file>.rlxs` beside it.
pub fn section_target(path: &Path) -> PathBuf {
    if path.is_dir() {
        return path.join("sections.rlxs");
    }
    let is_zip = std::fs::File::open(path)
        .and_then(|mut f| {
            use std::io::Read;
            let mut head = [0u8; 2];
            f.read_exact(&mut head).map(|_| head == *b"PK")
        })
        .unwrap_or(false);
    if is_zip {
        let mut name = path.as_os_str().to_owned();
        name.push(".rlxs");
        return PathBuf::from(name);
    }
    path.to_path_buf()
}

/// A file of sections, mapped: a flat package or a section file.
#[derive(Debug)]
pub struct SectionFile {
    path: PathBuf,
    bytes: crate::Bytes,
}

impl SectionFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let bytes = crate::Bytes::of_file(&path)?;
        Ok(Self { path, bytes })
    }

    /// The file's bytes, as mapped.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Its sections (none when it holds none).
    pub fn sections(&self) -> Result<Option<Sections<'_>>> {
        let Some(s) = Sections::parse(&self.bytes)? else {
            return Ok(None);
        };
        let s = match self.path.parent() {
            Some(dir) => s.with_base(dir),
            None => s,
        };
        #[cfg(unix)]
        let s = s.with_map(match &self.bytes {
            crate::Bytes::Mapped(m) => Some(m),
            crate::Bytes::Owned(_) => None,
        });
        Ok(Some(s))
    }
}

#[cfg(feature = "write")]
pub use write::*;

#[cfg(feature = "write")]
mod write {
    use std::collections::HashMap;
    use std::io::{Seek, SeekFrom, Write};

    use super::*;

    /// A section file's header: its magic and version, padded.
    const FILE_HEADER: u64 = 64;
    /// LZ4's block format holds at most this much in one frame.
    const LZ4_MAX: u64 = 0x7E00_0000;

    /// Where an external section's bytes are.
    #[derive(Debug, Clone, PartialEq)]
    pub struct ExternalPart {
        /// A path (relative: beside the file) or an `http(s)://` URL.
        pub uri: String,
        pub offset: u64,
        pub length: u64,
        /// The raw length when the part is coded (`length` when not).
        pub raw_length: Option<u64>,
        pub checksum: Option<u64>,
    }

    /// One section to append.
    #[derive(Debug, Clone)]
    pub struct SectionWrite {
        pub name: String,
        pub kind: SectionKind,
        /// Raw bytes (empty for a table, a tombstone, an external part).
        pub data: Vec<u8>,
        /// How to store it; a codec that would save nothing is dropped and
        /// the bytes kept raw (read in place).
        pub codec: SectionCodec,
        pub align: u64,
        pub group: Option<String>,
        pub info: SectionInfo,
        /// Keep an xxh3 of the raw bytes (on by default).
        pub checksum: bool,
        pub block_size: u32,
        pub external: Option<ExternalPart>,
        /// Write only if the section is now at this version (0: absent) —
        /// a compare-and-swap against concurrent writers.
        pub expect: Option<u32>,
        /// A record pointing at bytes already in the file (rollback).
        pub(crate) reuse: Option<Section>,
    }

    impl SectionWrite {
        fn new(name: impl Into<String>, kind: SectionKind, data: Vec<u8>) -> Self {
            Self {
                name: name.into(),
                kind,
                data,
                codec: SectionCodec::None,
                align: MIN_ALIGN,
                group: None,
                info: SectionInfo::default(),
                checksum: true,
                block_size: DEFAULT_BLOCK_SIZE,
                external: None,
                expect: None,
                reuse: None,
            }
        }

        /// The record of `sec` again, its bytes where they are.
        pub(crate) fn reuse_of(sec: &Section) -> Self {
            let mut s = Self::new(sec.name.clone(), sec.kind, Vec::new());
            s.codec = sec.codec;
            s.align = sec.align.max(MIN_ALIGN);
            s.group = sec.group.clone();
            s.info = sec.info.clone();
            s.reuse = Some(sec.clone());
            s
        }

        pub fn blob(name: impl Into<String>, media_type: &str, data: Vec<u8>) -> Self {
            let mut s = Self::new(name, SectionKind::Blob, data);
            s.info.media_type = Some(media_type.into());
            s
        }

        /// A `dtype` array of `shape`; its bytes must be that many elements.
        pub fn array(
            name: impl Into<String>,
            dtype: &str,
            shape: Vec<usize>,
            data: Vec<u8>,
        ) -> Result<Self> {
            let name = name.into();
            let size = dtype_size(dtype)
                .with_context(|| format!("array `{name}`: unknown dtype {dtype}"))?;
            let want = shape.iter().product::<usize>() * size;
            ensure!(
                data.len() == want,
                "array `{name}`: {} bytes for {shape:?} of {dtype} ({want})",
                data.len()
            );
            let mut s = Self::new(name, SectionKind::Array, data);
            s.info.dtype = Some(dtype.into());
            s.info.shape = Some(shape);
            Ok(s)
        }

        pub fn state(name: impl Into<String>, data: Vec<u8>) -> Self {
            Self::new(name, SectionKind::State, data)
        }

        pub fn index(name: impl Into<String>, media_type: &str, data: Vec<u8>) -> Self {
            let mut s = Self::new(name, SectionKind::Index, data);
            s.info.media_type = Some(media_type.into());
            s
        }

        pub fn tombstone(name: impl Into<String>) -> Self {
            let mut s = Self::new(name, SectionKind::Tombstone, Vec::new());
            s.checksum = false;
            s
        }

        /// A section whose bytes stay in `part`.
        pub fn external(name: impl Into<String>, kind: SectionKind, part: ExternalPart) -> Self {
            let mut s = Self::new(name, kind, Vec::new());
            s.info.uri = Some(part.uri.clone());
            s.external = Some(part);
            s
        }

        pub fn codec(mut self, codec: SectionCodec) -> Self {
            self.codec = codec;
            self
        }

        /// A power of two from [`MIN_ALIGN`] to [`MAX_ALIGN`].
        pub fn align(mut self, align: u64) -> Self {
            self.align = align;
            self
        }

        pub fn group(mut self, group: impl Into<String>) -> Self {
            self.group = Some(group.into());
            self
        }

        pub fn access(mut self, access: Access) -> Self {
            self.info.access = Some(access);
            self
        }

        pub fn block_size(mut self, block_size: u32) -> Self {
            self.block_size = block_size;
            self
        }

        pub fn attrs(mut self, attrs: Value) -> Self {
            self.info.attrs = attrs;
            self
        }

        pub fn no_checksum(mut self) -> Self {
            self.checksum = false;
            self
        }

        /// Write only if the section is at `version` now (0: absent).
        pub fn expect_version(mut self, version: u32) -> Self {
            self.expect = Some(version);
            self
        }
    }

    /// A table to append: equal-length columns, fixed-width or text.
    #[derive(Debug, Clone)]
    pub struct TableWrite {
        name: String,
        rows: Option<usize>,
        columns: Vec<(String, String, Vec<u8>, Option<Vec<u64>>)>,
        codec: SectionCodec,
    }

    impl TableWrite {
        pub fn new(name: impl Into<String>) -> Self {
            Self {
                name: name.into(),
                rows: None,
                columns: Vec::new(),
                codec: SectionCodec::None,
            }
        }

        /// Store the columns with `codec`.
        pub fn codec(mut self, codec: SectionCodec) -> Self {
            self.codec = codec;
            self
        }

        fn rows(&mut self, name: &str, n: usize) -> Result<()> {
            match self.rows {
                Some(r) => ensure!(r == n, "column `{name}` has {n} rows, the table {r}"),
                None => self.rows = Some(n),
            }
            Ok(())
        }

        /// A fixed-width column of `dtype` from its little-endian bytes.
        pub fn column(mut self, name: &str, dtype: &str, data: Vec<u8>) -> Result<Self> {
            let size =
                dtype_size(dtype).with_context(|| format!("column `{name}`: dtype {dtype}"))?;
            ensure!(
                data.len().is_multiple_of(size),
                "column `{name}`: {} bytes of {dtype}",
                data.len()
            );
            self.rows(name, data.len() / size)?;
            self.columns.push((name.into(), dtype.into(), data, None));
            Ok(self)
        }

        pub fn text(mut self, name: &str, values: &[&str]) -> Result<Self> {
            self.rows(name, values.len())?;
            let mut offsets = Vec::with_capacity(values.len() + 1);
            let mut data = Vec::new();
            offsets.push(0u64);
            for v in values {
                data.extend_from_slice(v.as_bytes());
                offsets.push(data.len() as u64);
            }
            self.columns
                .push((name.into(), "utf8".into(), data, Some(offsets)));
            Ok(self)
        }

        /// The table's sections: itself, then one (two for text) per column.
        pub fn into_sections(self) -> Result<Vec<SectionWrite>> {
            let mut out = Vec::new();
            let mut cols = Vec::new();
            for (name, dtype, data, offsets) in self.columns {
                let section = format!("{}/{name}", self.name);
                if let Some(off) = offsets {
                    let bytes = off.iter().flat_map(|o| o.to_le_bytes()).collect();
                    let n = off.len();
                    out.push(
                        SectionWrite::array(format!("{section}.offsets"), "u64", vec![n], bytes)?
                            .codec(self.codec),
                    );
                    out.push(SectionWrite::blob(&section, "text/plain", data).codec(self.codec));
                } else {
                    let n = data.len() / dtype_size(&dtype).expect("checked");
                    out.push(
                        SectionWrite::array(&section, &dtype, vec![n], data)?.codec(self.codec),
                    );
                }
                cols.push(Column {
                    name,
                    dtype,
                    section,
                });
            }
            let mut t = SectionWrite::new(self.name, SectionKind::Table, Vec::new());
            t.info.rows = Some(self.rows.unwrap_or(0) as u64);
            t.info.columns = cols;
            t.checksum = false;
            out.push(t);
            Ok(out)
        }
    }

    /// What an append wrote.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct AppendReport {
        pub generation: u64,
        /// Where the segment starts.
        pub segment_start: u64,
        pub bytes_written: u64,
        pub sections: usize,
        /// Bytes of a torn earlier append cut off first.
        pub truncated: u64,
    }

    /// `raw` stored by `codec`.
    fn encode(codec: SectionCodec, raw: &[u8], block_size: u32) -> Result<Vec<u8>> {
        Ok(match codec {
            SectionCodec::None => raw.to_vec(),
            SectionCodec::Zstd => crate::tier::encode_zstd(raw)?,
            SectionCodec::Lz4 => {
                ensure!(
                    raw.len() as u64 <= LZ4_MAX,
                    "{} bytes is past one LZ4 block; use lz4_blocks",
                    raw.len()
                );
                lz4_flex::block::compress(raw)
            }
            SectionCodec::ZstdBlocks | SectionCodec::Lz4Blocks => {
                ensure!(
                    block_size > 0 && block_size as u64 <= LZ4_MAX,
                    "block size {block_size}"
                );
                let one = match codec {
                    SectionCodec::ZstdBlocks => SectionCodec::Zstd,
                    _ => SectionCodec::Lz4,
                };
                let chunks: Vec<&[u8]> = raw.chunks(block_size as usize).collect();
                #[cfg(feature = "parallel")]
                let frames: Vec<Vec<u8>> = {
                    use rayon::prelude::*;
                    chunks
                        .par_iter()
                        .map(|c| encode(one, c, block_size))
                        .collect::<Result<_>>()?
                };
                #[cfg(not(feature = "parallel"))]
                let frames: Vec<Vec<u8>> = chunks
                    .iter()
                    .map(|c| encode(one, c, block_size))
                    .collect::<Result<_>>()?;
                let mut b = Vec::with_capacity(24 + 4 * frames.len());
                b.extend_from_slice(BLOCKS_MAGIC);
                b.extend_from_slice(&[one.code(), 0, 0, 0]);
                b.extend_from_slice(&block_size.to_le_bytes());
                b.extend_from_slice(&(frames.len() as u32).to_le_bytes());
                b.extend_from_slice(&(raw.len() as u64).to_le_bytes());
                for f in &frames {
                    b.extend_from_slice(&u32::try_from(f.len())?.to_le_bytes());
                }
                for f in frames {
                    b.extend_from_slice(&f);
                }
                b
            }
        })
    }

    /// A record ready for the index.
    struct Rec {
        name: String,
        meta: Vec<u8>,
        group: String,
        kind: SectionKind,
        codec: SectionCodec,
        align: u64,
        external: bool,
        offset: u64,
        length: u64,
        raw_length: u64,
        checksum: Option<u64>,
        version: u32,
    }

    impl Rec {
        /// `sec`'s record again, its stored bytes at `offset`.
        fn of(sec: &Section, offset: u64) -> Result<Self> {
            Ok(Self {
                name: sec.name.clone(),
                meta: meta_bytes(&sec.info)?,
                group: sec.group.clone().unwrap_or_default(),
                kind: sec.kind,
                codec: sec.codec,
                align: sec.align.max(MIN_ALIGN),
                external: sec.external,
                offset,
                length: sec.length,
                raw_length: sec.raw_length,
                checksum: sec.checksum,
                version: sec.version,
            })
        }
    }

    fn meta_bytes(info: &SectionInfo) -> Result<Vec<u8>> {
        Ok(if *info == SectionInfo::default() {
            Vec::new()
        } else {
            serde_json::to_vec(info)?
        })
    }

    fn index_bytes(mut recs: Vec<Rec>) -> Result<Vec<u8>> {
        recs.sort_by(|a, b| a.name.cmp(&b.name));
        let mut strings = Vec::new();
        let mut put = |s: &[u8]| -> Result<(u32, u32)> {
            let at = u32::try_from(strings.len()).context("section strings past 4 GiB")?;
            strings.extend_from_slice(s);
            Ok((at, u32::try_from(s.len())?))
        };
        let mut records = Vec::with_capacity(recs.len() * RECORD_SIZE);
        for r in &recs {
            let fields = [
                put(r.name.as_bytes())?,
                put(&r.meta)?,
                put(r.group.as_bytes())?,
            ];
            for (off, len) in fields {
                records.extend_from_slice(&off.to_le_bytes());
                records.extend_from_slice(&len.to_le_bytes());
            }
            let flags = r.external as u8 | (r.checksum.is_some() as u8) << 1;
            records.extend_from_slice(&[
                r.kind.code(),
                r.codec.code(),
                r.align.trailing_zeros() as u8,
                flags,
            ]);
            records.extend_from_slice(&r.version.to_le_bytes());
            for v in [r.offset, r.length, r.raw_length, r.checksum.unwrap_or(0)] {
                records.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut b = Vec::with_capacity(INDEX_HEADER + records.len() + strings.len());
        b.extend_from_slice(INDEX_MAGIC);
        b.extend_from_slice(&SECTIONS_VERSION.to_le_bytes());
        b.extend_from_slice(&u32::try_from(recs.len())?.to_le_bytes());
        b.extend_from_slice(&(strings.len() as u64).to_le_bytes());
        b.extend_from_slice(&records);
        b.extend_from_slice(&strings);
        Ok(b)
    }

    /// Writes padding and payloads from `pos` on, tracking the position.
    struct Out<'f> {
        file: std::io::BufWriter<&'f std::fs::File>,
        pos: u64,
    }

    impl Out<'_> {
        fn pad_to(&mut self, align: u64) -> Result<()> {
            let to = align_up(self.pos, align);
            let zeros = [0u8; 4096];
            while self.pos < to {
                let n = (to - self.pos).min(zeros.len() as u64) as usize;
                self.file.write_all(&zeros[..n])?;
                self.pos += n as u64;
            }
            Ok(())
        }

        fn put(&mut self, b: &[u8]) -> Result<()> {
            self.file.write_all(b)?;
            self.pos += b.len() as u64;
            Ok(())
        }
    }

    /// What a file is, for appending.
    enum Host {
        Flat { flags: u32 },
        SectionFile,
    }

    fn host_of(head: &[u8]) -> Result<Host> {
        if head.starts_with(FLAT_MAGIC) {
            return Ok(Host::Flat {
                flags: FlatHeader::decode(head)?.flags,
            });
        }
        if head.starts_with(SECTION_FILE_MAGIC) {
            return Ok(Host::SectionFile);
        }
        bail!("sections are appended to a flat .rlxp or a section file, not this file")
    }

    fn section_file_header() -> Vec<u8> {
        let mut h = vec![0u8; FILE_HEADER as usize];
        h[..8].copy_from_slice(SECTION_FILE_MAGIC);
        h[8..12].copy_from_slice(&SECTIONS_VERSION.to_le_bytes());
        h
    }

    fn validate(writes: &[SectionWrite], internal: bool) -> Result<()> {
        let mut names = std::collections::HashSet::new();
        for w in writes {
            ensure!(!w.name.is_empty(), "a section has no name");
            ensure!(
                internal || !is_reserved(&w.name),
                "`{}`: names under {RESERVED_PREFIX} are the format's own",
                w.name
            );
            ensure!(
                names.insert(w.name.as_str()),
                "section `{}` twice in one append",
                w.name
            );
            ensure!(
                w.align.is_power_of_two() && (MIN_ALIGN..=MAX_ALIGN).contains(&w.align),
                "section `{}`: alignment {} is not a power of two in {MIN_ALIGN}..={MAX_ALIGN}",
                w.name,
                w.align
            );
        }
        Ok(())
    }

    /// The format features a segment of `recs` uses.
    fn features_of(recs: &[Rec]) -> Vec<&'static str> {
        let mut uses = vec!["sections", "section_versions"];
        for r in recs {
            match r.codec {
                SectionCodec::None => {}
                SectionCodec::Zstd => uses.push("section_zstd"),
                SectionCodec::Lz4 => uses.push("section_lz4"),
                SectionCodec::ZstdBlocks => uses.extend(["section_blocks", "section_zstd"]),
                SectionCodec::Lz4Blocks => uses.extend(["section_blocks", "section_lz4"]),
            }
            if r.external {
                uses.push("section_external");
            }
            if r.name.starts_with(TAG_PREFIX) {
                uses.push("section_tags");
            }
            if r.name.starts_with(RELEASE_PREFIX) {
                uses.push("releases");
            }
        }
        uses
    }

    /// Finish a segment whose payloads are written: its format record, its
    /// index and its footer. The footer's offset.
    fn finish_segment(
        out: &mut Out<'_>,
        mut recs: Vec<Rec>,
        extra: &[&str],
        segment_start: u64,
        prev: u64,
        generation: u64,
    ) -> Result<u64> {
        let mut uses = features_of(&recs);
        uses.extend_from_slice(extra);
        let info = serde_json::to_vec(&crate::format::FormatInfo::now(&uses))?;
        out.pad_to(MIN_ALIGN)?;
        let at = out.pos;
        out.put(&info)?;
        recs.push(Rec {
            name: FORMAT_SECTION.into(),
            meta: Vec::new(),
            group: String::new(),
            kind: SectionKind::State,
            codec: SectionCodec::None,
            align: MIN_ALIGN,
            external: false,
            offset: at,
            length: info.len() as u64,
            raw_length: info.len() as u64,
            checksum: Some(xxh3_64(&info)),
            version: 0,
        });
        let index = index_bytes(recs)?;
        out.pad_to(8)?;
        let index_offset = out.pos;
        out.put(&index)?;
        out.pad_to(8)?;
        let footer_at = out.pos;
        let footer = Footer {
            segment_start,
            index_offset,
            index_len: index.len() as u64,
            prev,
            generation,
            index_hash: xxh3_64(&index),
        };
        out.put(&footer.encode())?;
        Ok(footer_at)
    }

    /// Hold the file's advisory lock while appending or compacting, so
    /// writers take turns (a no-op where the platform has none).
    fn lock(file: &std::fs::File) -> Result<()> {
        match file.lock() {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::Unsupported => Ok(()),
            Err(e) => Err(e).context("locking the section file"),
        }
    }

    /// Append `writes` as one segment to the flat package or section file
    /// at `path` (a new section file when there is none). Durable on
    /// return.
    ///
    /// A directory or ZIP package's sections go to its section file
    /// ([`section_target`]). Each section gets the next version of its
    /// name, and its parent (the version it replaced); a write with
    /// [`SectionWrite::expect_version`] fails, writing nothing, when the
    /// section has moved on. Concurrent appends take turns on the file's
    /// lock.
    pub fn append_sections(
        path: impl AsRef<Path>,
        writes: &[SectionWrite],
    ) -> Result<AppendReport> {
        append_inner(path.as_ref(), writes, false, &[])
    }

    pub(crate) fn append_inner(
        path: &Path,
        writes: &[SectionWrite],
        internal: bool,
        extra: &[&str],
    ) -> Result<AppendReport> {
        let target = section_target(path);
        let path = target.as_path();
        validate(writes, internal)?;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        lock(&file)?;
        if file.metadata()?.len() == 0 {
            (&file).write_all(&section_file_header())?;
        }
        // Where the last good segment ends, what it was, and each written
        // name's newest record there (for versions and compare-and-swap).
        let (host, end, prev, before) = {
            let bytes = crate::Bytes::of_file(path)?;
            let host = host_of(&bytes)?;
            let scan = matches!(host, Host::SectionFile)
                || matches!(host, Host::Flat { flags } if flags & FLAG_SECTIONS != 0);
            let (end, prev) = match last_footer(&bytes, scan) {
                Some((at, f)) => ((at + FOOTER_SIZE) as u64, Some((at as u64, f))),
                None if matches!(host, Host::SectionFile) => (FILE_HEADER, None),
                None => (bytes.len() as u64, None),
            };
            let mut before: Vec<Option<Section>> = vec![None; writes.len()];
            if prev.is_some()
                && let Some(existing) = Sections::parse(&bytes[..end as usize])?
            {
                for (b, w) in before.iter_mut().zip(writes) {
                    *b = existing
                        .find(&w.name)?
                        .map(|(s, i)| existing.section_at(s, i))
                        .transpose()?;
                }
            }
            (host, end, prev, before)
        };
        for (w, b) in writes.iter().zip(&before) {
            if let Some(want) = w.expect {
                let now = b
                    .as_ref()
                    .filter(|s| s.kind != SectionKind::Tombstone)
                    .map_or(0, |s| s.version);
                ensure!(
                    now == want,
                    "section `{}` is at version {now}, not {want}: nothing written",
                    w.name
                );
            }
        }
        let had = file.metadata()?.len();
        let truncated = had - end;
        if truncated > 0 {
            file.set_len(end)?;
        }
        let generation = prev.map_or(1, |(_, f)| f.generation + 1);
        (&file).seek(SeekFrom::Start(end))?;
        let mut out = Out {
            file: std::io::BufWriter::with_capacity(1 << 20, &file),
            pos: end,
        };
        let mut recs = Vec::with_capacity(writes.len() + 1);
        for (w, b) in writes.iter().zip(&before) {
            let mut meta = w.info.clone();
            meta.parent = b.as_ref().map(|p| Parent {
                generation: p.generation,
                version: p.version,
                checksum: p.checksum.map(|c| format!("{c:016x}")),
                compacted: false,
            });
            let version = b.as_ref().map_or(1, |p| p.version + 1);
            let mut codec = match w.kind {
                SectionKind::Tombstone | SectionKind::Table if w.external.is_none() => {
                    SectionCodec::None
                }
                _ => w.codec,
            };
            let mut external = w.external.is_some();
            let (offset, length, raw_length, checksum) = if let Some(r) = &w.reuse {
                codec = r.codec;
                external = r.external;
                (r.offset, r.length, r.raw_length, r.checksum)
            } else if let Some(p) = &w.external {
                meta.uri = Some(p.uri.clone());
                (
                    p.offset,
                    p.length,
                    p.raw_length.unwrap_or(p.length),
                    p.checksum,
                )
            } else if matches!(w.kind, SectionKind::Tombstone | SectionKind::Table) {
                (0, 0, 0, None)
            } else {
                let mut stored = encode(codec, &w.data, w.block_size)?;
                // A codec that saves nothing only costs a decode: store the
                // bytes raw, read in place.
                if codec != SectionCodec::None && stored.len() >= w.data.len() {
                    codec = SectionCodec::None;
                    stored = w.data.clone();
                }
                out.pad_to(w.align)?;
                let at = out.pos;
                out.put(&stored)?;
                let sum = w.checksum.then(|| xxh3_64(&w.data));
                (at, stored.len() as u64, w.data.len() as u64, sum)
            };
            recs.push(Rec {
                name: w.name.clone(),
                meta: meta_bytes(&meta)?,
                group: w.group.clone().unwrap_or_default(),
                kind: w.kind,
                codec,
                align: w.align,
                external,
                offset,
                length,
                raw_length,
                checksum,
                version,
            });
        }
        let prev_at = prev.map_or(NO_PREV, |(at, _)| at);
        finish_segment(&mut out, recs, extra, end, prev_at, generation)?;
        let written = out.pos - end;
        out.file.flush()?;
        drop(out);
        file.sync_data()?;
        // Readers look for sections once the first is durable.
        if let Host::Flat { flags } = host
            && flags & FLAG_SECTIONS == 0
        {
            (&file).seek(SeekFrom::Start(12))?;
            (&file).write_all(&(flags | FLAG_SECTIONS).to_le_bytes())?;
            file.sync_data()?;
        }
        Ok(AppendReport {
            generation,
            segment_start: end,
            bytes_written: written,
            sections: writes.len(),
            truncated,
        })
    }

    fn now_unix() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }

    /// The sections of the file at `path` (resolved), read whole, if any.
    fn with_sections<T>(
        path: &Path,
        f: impl FnOnce(Option<&Sections<'_>>) -> Result<T>,
    ) -> Result<T> {
        let target = section_target(path);
        if !target.exists() {
            return f(None);
        }
        let file = SectionFile::open(&target)?;
        let sections = file.sections()?;
        f(sections.as_ref())
    }

    /// Name the generation the file is at now `tag` (refused if the tag
    /// exists: [`untag_sections`] first). Compaction keeps tagged
    /// generations.
    pub fn tag_sections(path: impl AsRef<Path>, tag: &str, message: &str) -> Result<Tag> {
        let path = path.as_ref();
        ensure!(
            !tag.is_empty() && !tag.contains(['/', '\n']),
            "tag `{tag}`: a tag is a non-empty name without `/`"
        );
        let generation = with_sections(path, |s| {
            if let Some(s) = s {
                ensure!(
                    s.tags()?.iter().all(|t| t.name != tag),
                    "tag `{tag}` exists"
                );
            }
            Ok(s.map_or(0, Sections::generation))
        })?;
        let t = Tag {
            name: tag.into(),
            generation,
            message: message.into(),
            created_unix: now_unix(),
        };
        let w = SectionWrite::state(format!("{TAG_PREFIX}{tag}"), serde_json::to_vec(&t)?)
            .expect_version(0);
        append_inner(path, &[w], true, &[])?;
        Ok(t)
    }

    /// Remove tag `tag` (its generation may then be compacted away).
    pub fn untag_sections(path: impl AsRef<Path>, tag: &str) -> Result<()> {
        let path = path.as_ref();
        let name = format!("{TAG_PREFIX}{tag}");
        let version = with_sections(path, |s| {
            s.and_then(|s| s.get(&name).transpose())
                .transpose()?
                .map(|t| t.version)
                .ok_or_else(|| anyhow!("no tag `{tag}`"))
        })?;
        append_inner(
            path,
            &[SectionWrite::tombstone(name).expect_version(version)],
            true,
            &[],
        )?;
        Ok(())
    }

    /// Make the user sections what they were after `generation` (0: none),
    /// as a new generation: a section changed since is pointed back at its
    /// old bytes (nothing is copied), one added since is removed. Tags and
    /// releases are history, not content: they stay.
    pub fn rollback_sections(path: impl AsRef<Path>, generation: u64) -> Result<AppendReport> {
        let path = path.as_ref();
        let writes = with_sections(path, |s| {
            let s = s.context("no sections to roll back")?;
            let then = s.as_of(generation)?.newest_all()?;
            let mut writes = Vec::new();
            for (name, now) in s.newest_all()? {
                if is_reserved(&name) {
                    continue;
                }
                match then.get(&name) {
                    Some(old) if old.kind != SectionKind::Tombstone => {
                        if *old != now {
                            writes.push(SectionWrite::reuse_of(old));
                        }
                    }
                    _ if now.kind != SectionKind::Tombstone => {
                        writes.push(SectionWrite::tombstone(name));
                    }
                    _ => {}
                }
            }
            Ok(writes)
        })?;
        append_inner(path, &writes, false, &[])
    }

    /// What compaction did.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct CompactReport {
        pub live: usize,
        pub bytes_before: u64,
        pub bytes_after: u64,
        /// Generations kept: tagged and released ones, and the newest.
        pub kept: Vec<u64>,
    }

    /// Rewrite the file at `path` keeping only what history needs: the
    /// generations tags and releases name, and the newest, each as one
    /// segment of what changed since the one before (generation numbers
    /// kept), each payload copied once. Generations in between, and the
    /// bytes only they reached, are dropped.
    ///
    /// The file is replaced whole (written beside it, then renamed over
    /// it): on Unix, maps of the old one stay valid. On Windows a file
    /// mapped by another process cannot be replaced; the rename then fails,
    /// naming the compacted file it leaves beside it.
    pub fn compact_sections(path: impl AsRef<Path>) -> Result<CompactReport> {
        let target = section_target(path.as_ref());
        let path = target.as_path();
        let lock_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)?;
        lock(&lock_file)?;
        let file = SectionFile::open(path)?;
        let bytes: &[u8] = &file.bytes;
        let before = bytes.len() as u64;
        let Some(sections) = file.sections()? else {
            return Ok(CompactReport {
                live: 0,
                bytes_before: before,
                bytes_after: before,
                kept: Vec::new(),
            });
        };
        let base_end = sections.base_end() as usize;
        let held = sections.generations();
        let mut kept: Vec<u64> = sections
            .tags()?
            .iter()
            .map(|t| t.generation)
            .chain(sections.releases()?.iter().map(|r| r.generation))
            .chain([sections.generation()])
            .filter(|g| held.contains(g))
            .collect();
        kept.sort_unstable();
        kept.dedup();
        let live = sections.live()?.len();
        let tmp = path.with_extension("compacting");
        let out_file = std::fs::File::create(&tmp)?;
        let mut head = bytes[..base_end].to_vec();
        let newest = sections.newest_all()?;
        let anything = !newest.is_empty();
        if !anything && head.starts_with(FLAT_MAGIC) {
            let flags = ByteReader::at(&head, 12)?.read::<u32>()? & !FLAG_SECTIONS;
            head[12..16].copy_from_slice(&flags.to_le_bytes());
        }
        let mut out = Out {
            file: std::io::BufWriter::with_capacity(1 << 20, &out_file),
            pos: 0,
        };
        out.put(&head)?;
        if anything {
            let mut copied: HashMap<(u64, u64), u64> = HashMap::new();
            let mut was: std::collections::BTreeMap<String, Section> = Default::default();
            let mut prev = NO_PREV;
            for &k in &kept {
                let now = sections.as_of(k)?.newest_all()?;
                let segment_start = out.pos;
                let mut recs = Vec::new();
                for (name, sec) in &now {
                    if was.get(name) == Some(sec)
                        || (sec.kind == SectionKind::Tombstone && !was.contains_key(name))
                    {
                        continue;
                    }
                    let offset = if !sec.external && sec.length > 0 {
                        match copied.get(&(sec.offset, sec.length)) {
                            Some(&at) => at,
                            None => {
                                out.pad_to(sec.align.max(MIN_ALIGN))?;
                                let at = out.pos;
                                out.put(&sections.stored(sec)?)?;
                                copied.insert((sec.offset, sec.length), at);
                                at
                            }
                        }
                    } else {
                        sec.offset
                    };
                    // A parent whose generation is dropped is marked so.
                    let mut sec = sec.clone();
                    if let Some(p) = &mut sec.info.parent
                        && !kept.contains(&p.generation)
                    {
                        p.compacted = true;
                    }
                    recs.push(Rec::of(&sec, offset)?);
                }
                prev = finish_segment(&mut out, recs, &[], segment_start, prev, k)?;
                was = now;
            }
        }
        let after = out.pos;
        out.file.flush()?;
        drop(out);
        out_file.sync_all()?;
        drop(sections);
        drop(file);
        // Windows will not replace a file another process has mapped: the
        // compacted file is kept, and named, rather than lost.
        std::fs::rename(&tmp, path).with_context(|| {
            format!(
                "replacing {} (mapped by another process? it cannot be replaced while \
                 mapped on Windows); the compacted file is {}",
                path.display(),
                tmp.display()
            )
        })?;
        drop(lock_file);
        #[cfg(unix)]
        if let Some(dir) = path.parent()
            && let Ok(d) = std::fs::File::open(if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            })
        {
            let _ = d.sync_all();
        }
        Ok(CompactReport {
            live,
            bytes_before: before,
            bytes_after: after,
            kept: if anything { kept } else { Vec::new() },
        })
    }
}

#[cfg(all(test, feature = "write"))]
mod tests {
    use super::*;

    fn scratch() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Compressible, not constant.
    fn pattern(n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| ((i * 7) % 251) as u8 ^ (i / 4096) as u8)
            .collect()
    }

    #[test]
    fn a_section_file_holds_typed_sections_read_in_place() {
        let dir = scratch();
        let path = dir.path().join("cache.rlxs");
        let r = append_sections(
            &path,
            &[
                SectionWrite::blob("notes", "text/plain", b"hello".to_vec()),
                SectionWrite::array("emb", "f32", vec![2, 3], f32s(&[1., 2., 3., 4., 5., 6.]))
                    .unwrap()
                    .align(4096),
                SectionWrite::index("ix", "application/x-rlx-vector-index", vec![7; 100]),
                SectionWrite::state("step", 42u64.to_le_bytes().to_vec()),
            ],
        )
        .unwrap();
        assert_eq!((r.generation, r.sections, r.truncated), (1, 4, 0));
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        assert_eq!(s.names().unwrap(), ["emb", "ix", "notes", "step"]);
        let emb = s.get("emb").unwrap().unwrap();
        assert_eq!(emb.offset % 4096, 0);
        assert_eq!(emb.info.shape, Some(vec![2, 3]));
        // Raw and aligned: the map itself, no copy.
        let v = s.array::<f32>("emb").unwrap();
        assert!(matches!(v, Cow::Borrowed(_)));
        assert_eq!(&v[..], &[1., 2., 3., 4., 5., 6.]);
        assert!(matches!(s.read("notes").unwrap(), Cow::Borrowed(b"hello")));
        assert!(s.array::<u64>("emb").is_err());
        assert_eq!(s.verify().unwrap(), 4);
        assert!(s.get("nothing").unwrap().is_none());
    }

    #[test]
    fn every_codec_round_trips_and_blocks_inflate_alone() {
        let dir = scratch();
        let path = dir.path().join("codecs.rlxs");
        let raw = pattern(300_000);
        let codecs = [
            SectionCodec::None,
            SectionCodec::Zstd,
            SectionCodec::Lz4,
            SectionCodec::ZstdBlocks,
            SectionCodec::Lz4Blocks,
        ];
        let writes: Vec<SectionWrite> = codecs
            .iter()
            .map(|&c| {
                SectionWrite::blob(format!("{c:?}"), "application/octet-stream", raw.clone())
                    .codec(c)
                    .block_size(64 * 1024)
            })
            .collect();
        append_sections(&path, &writes).unwrap();
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        for c in codecs {
            let sec = s.get(&format!("{c:?}")).unwrap().unwrap();
            assert_eq!(sec.codec, c);
            assert_eq!(&s.bytes(&sec).unwrap()[..], &raw[..], "{c:?}");
            if c != SectionCodec::None {
                assert!(sec.length < raw.len() as u64, "{c:?} did not shrink");
            }
            if c.is_blocks() {
                assert_eq!(s.block(&sec, 2).unwrap(), &raw[128 * 1024..192 * 1024]);
                let last = s.block(&sec, 4).unwrap();
                assert_eq!(last, &raw[256 * 1024..]);
                assert!(s.block(&sec, 5).is_err());
            }
        }
        // Incompressible bytes stay raw whatever codec was asked.
        let mut x = 0x2545_F491u32;
        let noise: Vec<u8> = (0..50_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect();
        let noisy = dir.path().join("noise.rlxs");
        append_sections(
            &noisy,
            &[SectionWrite::state("n", noise.clone()).codec(SectionCodec::Lz4)],
        )
        .unwrap();
        let nf = SectionFile::open(&noisy).unwrap();
        let ns = nf.sections().unwrap().unwrap();
        assert_eq!(ns.get("n").unwrap().unwrap().codec, SectionCodec::None);
        assert!(matches!(ns.read("n").unwrap(), Cow::Borrowed(b) if b == &noise[..]));
        let names: Vec<String> = codecs.iter().map(|c| format!("{c:?}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        for b in s.read_many(&names).unwrap() {
            assert_eq!(&b[..], &raw[..]);
        }
        assert_eq!(s.verify().unwrap(), 5);
    }

    /// Later appends shadow earlier sections and tombstones remove them;
    /// compaction keeps exactly what is live and shrinks the file.
    #[test]
    fn appends_update_and_compaction_keeps_the_live() {
        let dir = scratch();
        let path = dir.path().join("state.rlxs");
        append_sections(
            &path,
            &[
                SectionWrite::state("kv", vec![1; 50_000]),
                SectionWrite::blob("old", "text/plain", b"gone soon".to_vec()),
                SectionWrite::blob("keep", "text/plain", b"kept".to_vec()),
            ],
        )
        .unwrap();
        let r = append_sections(
            &path,
            &[
                SectionWrite::state("kv", vec![2; 50_000]).codec(SectionCodec::Lz4),
                SectionWrite::tombstone("old"),
            ],
        )
        .unwrap();
        assert_eq!(r.generation, 2);
        {
            let f = SectionFile::open(&path).unwrap();
            let s = f.sections().unwrap().unwrap();
            assert_eq!(s.names().unwrap(), ["keep", "kv"]);
            let kv = s.get("kv").unwrap().unwrap();
            assert_eq!((kv.generation, kv.codec), (2, SectionCodec::Lz4));
            assert_eq!(s.read("kv").unwrap()[0], 2);
            assert!(s.get("old").unwrap().is_none());
        }
        let c = compact_sections(&path).unwrap();
        assert_eq!(c.live, 2);
        assert!(c.bytes_after < c.bytes_before - 40_000, "{c:?}");
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        assert_eq!(s.names().unwrap(), ["keep", "kv"]);
        // Compaction keeps the newest generation's number.
        assert_eq!((s.generation(), c.kept.clone()), (2, vec![2]));
        assert_eq!(&s.read("keep").unwrap()[..], b"kept");
        assert_eq!(s.read("kv").unwrap()[49_999], 2);
        assert_eq!(s.verify().unwrap(), 2);
    }

    /// A crash mid-append leaves a tail with no footer: readers see the
    /// last whole segment, and the next append cuts the tail off. A
    /// corrupt newest index reads as the segment before it.
    #[test]
    fn a_torn_append_falls_back_to_the_last_whole_segment() {
        use std::io::Write;
        let dir = scratch();
        let path = dir.path().join("torn.rlxs");
        append_sections(&path, &[SectionWrite::state("s", vec![1; 1000])]).unwrap();
        let good = std::fs::metadata(&path).unwrap().len();
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        f.write_all(&vec![0xAB; 5000]).unwrap();
        drop(f);
        {
            let f = SectionFile::open(&path).unwrap();
            let s = f.sections().unwrap().unwrap();
            assert_eq!(s.read("s").unwrap()[0], 1);
        }
        let r = append_sections(&path, &[SectionWrite::state("s", vec![2; 1000])]).unwrap();
        assert_eq!(r.truncated, 5000);
        assert_eq!(r.segment_start, good);
        // Flip a byte of the newest index: its footer no longer checks.
        let mut bytes = std::fs::read(&path).unwrap();
        let n = bytes.len();
        bytes[n - FOOTER_SIZE - 10] ^= 0xFF;
        let s = Sections::parse(&bytes).unwrap().unwrap();
        assert_eq!(s.generation(), 1);
        assert_eq!(s.read("s").unwrap()[0], 1);
    }

    #[test]
    fn tables_hold_fixed_and_text_columns() {
        let dir = scratch();
        let path = dir.path().join("table.rlxs");
        let t = TableWrite::new("cases")
            .column(
                "id",
                "u32",
                [3u32, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            )
            .unwrap()
            .column("score", "f32", f32s(&[0.5, 0.25, 1.0]))
            .unwrap()
            .text("query", &["convert 5 km to mi", "", "naïve ✓"])
            .unwrap()
            .codec(SectionCodec::Lz4);
        assert!(
            TableWrite::new("bad")
                .column("a", "u8", vec![1, 2])
                .unwrap()
                .text("b", &["x"])
                .is_err()
        );
        append_sections(&path, &t.into_sections().unwrap()).unwrap();
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        let t = s.table("cases").unwrap();
        assert_eq!(t.rows, 3);
        assert_eq!(&t.column::<u32>("id").unwrap()[..], &[3, 1, 2]);
        assert_eq!(&t.column::<f32>("score").unwrap()[..], &[0.5, 0.25, 1.0]);
        let q = t.text("query").unwrap();
        assert_eq!(q.len(), 3);
        assert_eq!(
            (q.get(0).unwrap(), q.get(1).unwrap(), q.get(2).unwrap()),
            ("convert 5 km to mi", "", "naïve ✓")
        );
        assert!(t.column::<u32>("query").is_err());
        assert!(s.table("cases/id").is_err());
    }

    /// A part kept in another file, by relative path, coded or not.
    #[test]
    fn external_parts_are_read_where_they_live() {
        let dir = scratch();
        let raw = pattern(10_000);
        let coded = lz4_flex::block::compress(&raw);
        let mut shard = vec![0u8; 100];
        shard.extend_from_slice(&raw);
        let coded_at = shard.len() as u64;
        shard.extend_from_slice(&coded);
        std::fs::write(dir.path().join("shard.bin"), &shard).unwrap();
        let path = dir.path().join("ext.rlxs");
        let part = |offset, length, raw_length| ExternalPart {
            uri: "shard.bin".into(),
            offset,
            length,
            raw_length,
            checksum: Some(xxh3_64(&raw)),
        };
        append_sections(
            &path,
            &[
                SectionWrite::external("plain", SectionKind::Blob, part(100, 10_000, None)),
                SectionWrite::external(
                    "coded",
                    SectionKind::Blob,
                    part(coded_at, coded.len() as u64, Some(10_000)),
                )
                .codec(SectionCodec::Lz4),
            ],
        )
        .unwrap();
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        assert!(s.get("plain").unwrap().unwrap().external);
        assert_eq!(&s.read("plain").unwrap()[..], &raw[..]);
        assert_eq!(&s.read("coded").unwrap()[..], &raw[..]);
        assert_eq!(s.verify().unwrap(), 2);
        // External parts are kept as references through compaction.
        compact_sections(&path).unwrap();
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        assert_eq!(&s.read("coded").unwrap()[..], &raw[..]);
    }

    /// Many sections: every one found by binary search across segments.
    #[test]
    fn lookups_scale_across_many_sections_and_segments() {
        let dir = scratch();
        let path = dir.path().join("many.rlxs");
        for seg in 0..3u32 {
            let writes: Vec<SectionWrite> = (0..2000u32)
                .map(|i| {
                    SectionWrite::state(
                        format!("s{:05}", i * 3 + seg),
                        (i + seg).to_le_bytes().to_vec(),
                    )
                    .no_checksum()
                })
                .collect();
            append_sections(&path, &writes).unwrap();
        }
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        assert_eq!(s.names().unwrap().len(), 6000);
        for k in [0u32, 1, 2, 2999, 5998, 5999] {
            let (i, seg) = (k / 3, k % 3);
            let b = s.read(&format!("s{k:05}")).unwrap();
            assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()), i + seg);
        }
        assert_eq!(s.prefetch(None).unwrap(), 6000);
    }

    #[test]
    fn bad_writes_are_refused_before_anything_is_written() {
        let dir = scratch();
        let path = dir.path().join("bad.rlxs");
        let a = || SectionWrite::state("a", vec![1]);
        assert!(append_sections(&path, &[a(), a()]).is_err());
        assert!(append_sections(&path, &[a().align(100)]).is_err());
        assert!(append_sections(&path, &[a().align(32)]).is_err());
        assert!(SectionWrite::array("x", "f32", vec![3], vec![0; 8]).is_err());
        assert!(SectionWrite::array("x", "q4", vec![1], vec![0; 1]).is_err());
        // A ZIP takes its sections beside it, its own bytes untouched.
        let zip = dir.path().join("p.zip");
        std::fs::write(&zip, b"PK\x03\x04 not ours").unwrap();
        append_sections(&zip, &[a()]).unwrap();
        assert_eq!(std::fs::read(&zip).unwrap(), b"PK\x03\x04 not ours");
        assert!(dir.path().join("p.zip.rlxs").is_file());
        // Anything else is neither a package nor a section file.
        let text = dir.path().join("notes.txt");
        std::fs::write(&text, b"plain text").unwrap();
        assert!(append_sections(&text, &[a()]).is_err());
        assert_eq!(std::fs::read(&text).unwrap(), b"plain text");
    }
}
