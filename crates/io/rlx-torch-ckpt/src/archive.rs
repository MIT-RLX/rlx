// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Self-contained, seek-based readers for the two container formats that
//! wrap PyTorch weights:
//!
//!   * a **ZIP** archive with STORED (method 0) entries — exactly what
//!     `torch.save` emits, and
//!   * an (uncompressed) **TAR** archive — the outer wrapper used by
//!     formats that bundle a checkpoint with sidecar files, such as `.nemo`.
//!
//! Both operate directly on a [`std::fs::File`] with `seek`/`read` so we
//! never have to slurp a multi-gigabyte checkpoint into RAM; callers pull
//! out only the few members / tensor storages they actually need. The ZIP
//! readers take any `Read + Seek`, so a checkpoint already in memory (a
//! `Cursor` over bytes fetched in a browser, where there is no file system)
//! goes through the same code.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};

// ─────────────────────────────────────────────────────────────────────
// gzip handling — tar wrappers such as `.nemo` may be gzip-compressed
// ─────────────────────────────────────────────────────────────────────

/// A container made seekable: either the file itself (plain tar / ZIP) or
/// a temporary decompressed copy (gzip tar), removed on drop.
pub enum Seekable {
    Direct(PathBuf),
    Temp(TempFile),
}

impl Seekable {
    pub fn path(&self) -> &Path {
        match self {
            Seekable::Direct(p) => p,
            Seekable::Temp(t) => &t.path,
        }
    }
}

/// A temp file deleted when dropped.
pub struct TempFile {
    pub path: PathBuf,
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Return a seekable handle for `path`: if it is gzip-compressed (magic
/// `1f 8b`), stream-decompress it to a temp file once; otherwise use it
/// directly. Decompression streams, so a multi-GB checkpoint never lands
/// in RAM all at once.
pub fn prepare_seekable(path: &Path) -> Result<Seekable> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    if f.read(&mut magic)? < 2 || magic != [0x1f, 0x8b] {
        return Ok(Seekable::Direct(path.to_path_buf()));
    }
    f.seek(SeekFrom::Start(0))?;
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("ckpt");
    let tmp = std::env::temp_dir().join(format!(
        "rlx-torch-ckpt-{}-{}.tar",
        std::process::id(),
        stem
    ));
    // MultiGzDecoder also handles the common single-stream case.
    let mut dec = flate2::read::MultiGzDecoder::new(BufReader::new(f));
    let mut out = File::create(&tmp).map_err(|e| anyhow!("create temp {}: {e}", tmp.display()))?;
    std::io::copy(&mut dec, &mut out)
        .map_err(|e| anyhow!("decompress {} -> {}: {e}", path.display(), tmp.display()))?;
    Ok(Seekable::Temp(TempFile { path: tmp }))
}

// ─────────────────────────────────────────────────────────────────────
// TAR
// ─────────────────────────────────────────────────────────────────────

/// A regular-file member located inside a tar archive: where its data
/// starts (absolute byte offset in the file) and how many bytes it is.
#[derive(Debug, Clone)]
pub struct TarMember {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

#[inline]
fn round_up_512(n: u64) -> u64 {
    // Saturate: `n` is an untrusted tar size field, so `* 512` could otherwise
    // overflow/wrap and drive the archive walker's position backwards.
    n.div_ceil(512).saturating_mul(512)
}

fn parse_cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Parse a base-8 numeric tar header field (NUL/space padded).
fn parse_octal(buf: &[u8]) -> Result<u64> {
    // GNU base-256 extension: high bit of first byte set.
    if buf.first().is_some_and(|&b| b & 0x80 != 0) {
        let mut v: u64 = u64::from(buf[0] & 0x7f);
        for &b in &buf[1..] {
            v = (v << 8) | u64::from(b);
        }
        return Ok(v);
    }
    let s: String = buf
        .iter()
        .map(|&b| b as char)
        .filter(|c| ('0'..='7').contains(c))
        .collect();
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(&s, 8).map_err(|e| anyhow!("bad octal tar field {s:?}: {e}"))
}

/// Pax extended-header records are `"<len> key=value\n"`. Pull out `path`.
fn parse_pax_path(buf: &[u8]) -> Option<String> {
    let mut p = 0usize;
    while p < buf.len() {
        // record length runs up to the first space.
        let sp = buf[p..].iter().position(|&b| b == b' ')? + p;
        let len: usize = std::str::from_utf8(&buf[p..sp]).ok()?.trim().parse().ok()?;
        if len == 0 || p + len > buf.len() {
            break;
        }
        let record = &buf[sp + 1..p + len];
        if let Some(eq) = record.iter().position(|&b| b == b'=') {
            let key = &record[..eq];
            if key == b"path" {
                let mut val = &record[eq + 1..];
                if val.last() == Some(&b'\n') {
                    val = &val[..val.len() - 1];
                }
                return Some(String::from_utf8_lossy(val).into_owned());
            }
        }
        p += len;
    }
    None
}

/// Allocate and read exactly `len` bytes, but first reject a `len` that
/// exceeds `avail` (the bytes that can possibly still remain in the file). A
/// corrupt or hostile container header can otherwise declare a huge size and
/// force a multi-GB speculative allocation before the (absent) backing bytes
/// are ever read — a cheap denial-of-service.
fn read_exact_bounded<R: Read>(file: &mut R, len: u64, avail: u64, what: &str) -> Result<Vec<u8>> {
    if len > avail {
        bail!("{what}: declared length {len} exceeds {avail} available byte(s)");
    }
    let mut buf = vec![0u8; len as usize];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// A reader's total length (a file's size, a cursor's buffer).
fn stream_len<R: Seek>(r: &mut R) -> Result<u64> {
    Ok(r.seek(SeekFrom::End(0))?)
}

/// List every regular-file member of an uncompressed tar archive.
///
/// Handles the `ustar` `prefix` field, GNU long names (`L`), and pax
/// extended headers (`x`) so NeMo's `././@PaxHeader`-prefixed entries
/// resolve to clean names like `model_weights.ckpt`.
pub fn list_tar(file: &mut File) -> Result<Vec<TarMember>> {
    let total = file.metadata()?.len();
    let mut members = Vec::new();
    let mut pos: u64 = 0;
    let mut pax_path: Option<String> = None;
    let mut gnu_longname: Option<String> = None;

    // `pos.checked_add(512)` guards against an untrusted-size-driven advance
    // wrapping `pos` around u64 and re-entering the loop forever.
    while pos.checked_add(512).is_some_and(|p| p <= total) {
        file.seek(SeekFrom::Start(pos))?;
        let mut hdr = [0u8; 512];
        file.read_exact(&mut hdr)?;

        // A run of zero blocks marks the end of the archive.
        if hdr.iter().all(|&b| b == 0) {
            break;
        }

        let size = parse_octal(&hdr[124..136])?;
        let typeflag = hdr[156];
        let data_off = pos + 512;

        match typeflag {
            b'x' | b'X' => {
                // `size` is an untrusted tar header field; bound it to the
                // bytes actually left in the file before allocating.
                file.seek(SeekFrom::Start(data_off))?;
                let data = read_exact_bounded(file, size, total - data_off, "tar pax header")?;
                pax_path = parse_pax_path(&data);
                pos = data_off.saturating_add(round_up_512(size));
                continue;
            }
            b'L' => {
                file.seek(SeekFrom::Start(data_off))?;
                let data = read_exact_bounded(file, size, total - data_off, "tar GNU long name")?;
                gnu_longname = Some(parse_cstr(&data));
                pos = data_off.saturating_add(round_up_512(size));
                continue;
            }
            b'g' => {
                // Global pax header — not relevant to a single checkpoint.
                pos = data_off.saturating_add(round_up_512(size));
                continue;
            }
            _ => {}
        }

        let name = parse_cstr(&hdr[0..100]);
        let prefix = parse_cstr(&hdr[345..500]);
        let mut full = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if let Some(p) = pax_path.take() {
            full = p;
        }
        if let Some(p) = gnu_longname.take() {
            full = p;
        }
        let norm = full.trim_start_matches("./").to_string();

        // typeflag '0' or NUL == regular file.
        if typeflag == b'0' || typeflag == 0 {
            members.push(TarMember {
                name: norm,
                offset: data_off,
                size,
            });
        }
        pos = data_off.saturating_add(round_up_512(size));
    }
    Ok(members)
}

/// Read a small tar member fully into memory (config / tokenizer files).
pub fn read_member(file: &mut File, m: &TarMember) -> Result<Vec<u8>> {
    // `m.size`/`m.offset` come from the untrusted tar header; bound the read
    // to the bytes actually present so a bogus size can't trigger a giant
    // up-front allocation.
    let total = stream_len(file)?;
    let avail = total
        .checked_sub(m.offset)
        .ok_or_else(|| anyhow!("tar member {} starts past EOF", m.name))?;
    file.seek(SeekFrom::Start(m.offset))?;
    read_exact_bounded(file, m.size, avail, "tar member")
}

// ─────────────────────────────────────────────────────────────────────
// ZIP (STORED entries only — what torch.save writes)
// ─────────────────────────────────────────────────────────────────────

/// A single entry of the inner `.ckpt` zip, with the **absolute** byte
/// offset of its payload within the enclosing container file.
#[derive(Debug, Clone)]
pub struct ZipEntry {
    pub name: String,
    pub data_offset: u64,
    pub size: u64,
    pub method: u16,
}

const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
const CDH_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
const EOCD64_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x06];
const EOCD64_LOC_SIG: [u8; 4] = [0x50, 0x4b, 0x06, 0x07];

/// The payload of the ZIP64 extended-information extra field (header id 1).
fn zip64_extra(mut extra: &[u8]) -> Option<&[u8]> {
    while extra.len() >= 4 {
        let id = u16::from_le_bytes([extra[0], extra[1]]);
        let len = u16::from_le_bytes([extra[2], extra[3]]) as usize;
        let body = extra.get(4..4 + len)?;
        if id == 1 {
            return Some(body);
        }
        extra = &extra[4 + len..];
    }
    None
}

/// List the entries of a zip archive embedded in `file` at absolute byte
/// range `[zip_start, zip_start + zip_size)`. Parses the central
/// directory; offsets are resolved to absolute file positions.
pub fn list_zip<R: Read + Seek>(
    file: &mut R,
    zip_start: u64,
    zip_size: u64,
) -> Result<Vec<ZipEntry>> {
    if zip_size < 22 {
        bail!("zip region too small ({zip_size} bytes)");
    }
    // The declared zip region comes from an untrusted outer container (a
    // outer tar header). Reject a region that runs past EOF up front: this
    // both avoids u64 overflow in the offset math below and keeps every
    // subsequent length (tail scan, central directory) bounded by real bytes.
    let file_len = stream_len(file)?;
    let zip_end = zip_start
        .checked_add(zip_size)
        .ok_or_else(|| anyhow!("zip: region offset overflow"))?;
    if zip_end > file_len {
        bail!("zip: region [{zip_start}..{zip_end}) exceeds file length {file_len}");
    }
    // Scan backwards for the End Of Central Directory record. Its max
    // distance from EOF is 22 (fixed part) + 65535 (max comment).
    let max_back = (22 + 65535u64).min(zip_size);
    let scan_start = zip_start + zip_size - max_back;
    let mut tail = vec![0u8; max_back as usize];
    file.seek(SeekFrom::Start(scan_start))?;
    file.read_exact(&mut tail)?;

    let eocd = (0..=tail.len() - 4)
        .rev()
        .find(|&i| tail[i..i + 4] == EOCD_SIG)
        .ok_or_else(|| anyhow!("zip: End Of Central Directory not found"))?;
    let e = &tail[eocd..];
    if e.len() < 22 {
        bail!("zip: truncated EOCD");
    }
    let mut cd_count = u16::from_le_bytes([e[10], e[11]]) as usize;
    let mut cd_offset_rel = u32::from_le_bytes([e[16], e[17], e[18], e[19]]) as u64;
    // The central directory runs from cd_abs up to the EOCD record (or, for
    // ZIP64, up to the ZIP64 EOCD record).
    let mut cd_end = scan_start + eocd as u64;
    if cd_offset_rel == 0xFFFF_FFFF || cd_count == 0xFFFF {
        // ZIP64 (archives past 4 GiB, e.g. an 11 GB `torch.save`): a locator
        // sits just before the EOCD and points at the ZIP64 EOCD record.
        if eocd < 20 || tail[eocd - 20..eocd - 16] != EOCD64_LOC_SIG {
            bail!("zip: ZIP64 End Of Central Directory locator not found");
        }
        let loc = &tail[eocd - 20..eocd];
        let rec_rel = u64::from_le_bytes(loc[8..16].try_into().unwrap());
        let rec_abs = zip_start
            .checked_add(rec_rel)
            .filter(|&a| a.checked_add(56).is_some_and(|end| end <= zip_end))
            .ok_or_else(|| anyhow!("zip: ZIP64 EOCD record out of range"))?;
        let mut rec = [0u8; 56];
        file.seek(SeekFrom::Start(rec_abs))?;
        file.read_exact(&mut rec)?;
        if rec[0..4] != EOCD64_SIG {
            bail!("zip: bad ZIP64 End Of Central Directory record");
        }
        let count = u64::from_le_bytes(rec[32..40].try_into().unwrap());
        cd_count = usize::try_from(count).map_err(|_| anyhow!("zip: ZIP64 entry count"))?;
        cd_offset_rel = u64::from_le_bytes(rec[48..56].try_into().unwrap());
        cd_end = rec_abs;
    }

    let cd_abs = zip_start
        .checked_add(cd_offset_rel)
        .ok_or_else(|| anyhow!("zip: central directory offset overflow"))?;
    let cd_len = cd_end
        .checked_sub(cd_abs)
        .ok_or_else(|| anyhow!("zip: central directory offset past EOCD"))?;
    let mut cd = vec![0u8; cd_len as usize];
    file.seek(SeekFrom::Start(cd_abs))?;
    file.read_exact(&mut cd)?;

    // `cd_count` is an untrusted u16; each central-directory header is at
    // least 46 bytes, so the real entry count can't exceed `cd.len() / 46`.
    // Clamp the capacity hint to that so a tiny directory claiming 65535
    // entries can't force a multi-MB speculative allocation (the loop below
    // still self-bounds by bailing on the first malformed header).
    let mut entries = Vec::with_capacity(cd_count.min(cd.len() / 46 + 1));
    let mut p = 0usize;
    for _ in 0..cd_count {
        if p + 46 > cd.len() || cd[p..p + 4] != CDH_SIG {
            bail!("zip: malformed central directory header at {p}");
        }
        let method = u16::from_le_bytes([cd[p + 10], cd[p + 11]]);
        let mut comp_size =
            u32::from_le_bytes([cd[p + 20], cd[p + 21], cd[p + 22], cd[p + 23]]) as u64;
        let uncomp_size =
            u32::from_le_bytes([cd[p + 24], cd[p + 25], cd[p + 26], cd[p + 27]]) as u64;
        let name_len = u16::from_le_bytes([cd[p + 28], cd[p + 29]]) as usize;
        let extra_len = u16::from_le_bytes([cd[p + 30], cd[p + 31]]) as usize;
        let comment_len = u16::from_le_bytes([cd[p + 32], cd[p + 33]]) as usize;
        let mut lh_off_rel =
            u32::from_le_bytes([cd[p + 42], cd[p + 43], cd[p + 44], cd[p + 45]]) as u64;
        if p + 46 + name_len + extra_len > cd.len() {
            bail!("zip: central directory header at {p} runs past the directory");
        }
        let name = String::from_utf8_lossy(&cd[p + 46..p + 46 + name_len]).into_owned();
        if comp_size == 0xFFFF_FFFF || uncomp_size == 0xFFFF_FFFF || lh_off_rel == 0xFFFF_FFFF {
            // The ZIP64 extra field (id 1) carries the saturated values, in
            // order, only for the fields that are saturated.
            let extra = &cd[p + 46 + name_len..p + 46 + name_len + extra_len];
            let z64 = zip64_extra(extra)
                .ok_or_else(|| anyhow!("zip: {name}: ZIP64 extra field missing"))?;
            let mut vals = z64
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b));
            let mut next = |what: &str| {
                vals.next()
                    .ok_or_else(|| anyhow!("zip: {name}: ZIP64 extra field lacks {what}"))
            };
            if uncomp_size == 0xFFFF_FFFF {
                next("the uncompressed size")?;
            }
            if comp_size == 0xFFFF_FFFF {
                comp_size = next("the compressed size")?;
            }
            if lh_off_rel == 0xFFFF_FFFF {
                lh_off_rel = next("the local header offset")?;
            }
        }

        // The local header's name/extra lengths can differ from the
        // central directory's, so read it to find the real data offset.
        let lh_abs = zip_start
            .checked_add(lh_off_rel)
            .ok_or_else(|| anyhow!("zip: {name}: local header offset overflow"))?;
        let mut lh = [0u8; 30];
        file.seek(SeekFrom::Start(lh_abs))?;
        file.read_exact(&mut lh)?;
        if lh[0..4] != [0x50, 0x4b, 0x03, 0x04] {
            bail!("zip: bad local file header for {name}");
        }
        let lh_name_len = u16::from_le_bytes([lh[26], lh[27]]) as u64;
        let lh_extra_len = u16::from_le_bytes([lh[28], lh[29]]) as u64;
        let data_offset = lh_abs + 30 + lh_name_len + lh_extra_len;

        entries.push(ZipEntry {
            name,
            data_offset,
            size: comp_size,
            method,
        });
        p += 46 + name_len + extra_len + comment_len;
    }
    Ok(entries)
}

/// Read a STORED zip entry's raw bytes.
pub fn read_zip_entry<R: Read + Seek>(file: &mut R, entry: &ZipEntry) -> Result<Vec<u8>> {
    if entry.method != 0 {
        bail!(
            "zip entry {} uses compression method {} (only STORED/0 is supported; \
             torch.save writes STORED)",
            entry.name,
            entry.method
        );
    }
    // `entry.size` is the central-directory-declared length (untrusted);
    // bound it to the bytes actually present before allocating.
    let total = stream_len(file)?;
    let avail = total
        .checked_sub(entry.data_offset)
        .ok_or_else(|| anyhow!("zip entry {} starts past EOF", entry.name))?;
    file.seek(SeekFrom::Start(entry.data_offset))?;
    read_exact_bounded(file, entry.size, avail, "zip entry")
}

/// Bytes `[start, start + len)` of a STORED zip entry, read straight into
/// `out` (which is `len` bytes). Bounds are checked against both the entry's
/// declared size and the bytes actually present.
pub fn read_zip_range_into<R: Read + Seek>(
    file: &mut R,
    entry: &ZipEntry,
    start: u64,
    out: &mut [u8],
) -> Result<()> {
    if entry.method != 0 {
        bail!(
            "zip entry {} uses compression method {} (only STORED/0 is supported)",
            entry.name,
            entry.method
        );
    }
    let len = out.len() as u64;
    let end = start
        .checked_add(len)
        .filter(|&e| e <= entry.size)
        .ok_or_else(|| {
            anyhow!(
                "zip entry {}: range {start}+{len} exceeds its {} byte(s)",
                entry.name,
                entry.size
            )
        })?;
    let total = stream_len(file)?;
    if entry.data_offset.checked_add(end).is_none_or(|e| e > total) {
        bail!("zip entry {}: range runs past EOF", entry.name);
    }
    file.seek(SeekFrom::Start(entry.data_offset + start))?;
    file.read_exact(out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-entry ZIP64 archive with every 32-bit field saturated, as large
    /// `torch.save` files are written: sizes and the local header offset in
    /// the extra field, the directory located through the ZIP64 EOCD.
    fn zip64_archive(name: &str, data: &[u8]) -> Vec<u8> {
        let mut z = Vec::new();
        // Local header (sizes in its own ZIP64 extra field).
        z.extend([
            0x50, 0x4b, 0x03, 0x04, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        z.extend(u32::MAX.to_le_bytes());
        z.extend(u32::MAX.to_le_bytes());
        z.extend((name.len() as u16).to_le_bytes());
        z.extend(20u16.to_le_bytes());
        z.extend(name.as_bytes());
        z.extend([1, 0, 16, 0]);
        z.extend((data.len() as u64).to_le_bytes());
        z.extend((data.len() as u64).to_le_bytes());
        z.extend(data);
        let cd_start = z.len() as u64;
        z.extend([
            0x50, 0x4b, 0x01, 0x02, 45, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        z.extend(u32::MAX.to_le_bytes()); // compressed
        z.extend(u32::MAX.to_le_bytes()); // uncompressed
        z.extend((name.len() as u16).to_le_bytes());
        z.extend(28u16.to_le_bytes()); // extra
        z.extend([0u8; 10]); // comment, disk, internal and external attributes
        z.extend(u32::MAX.to_le_bytes()); // local header offset
        z.extend(name.as_bytes());
        z.extend([1, 0, 24, 0]);
        z.extend((data.len() as u64).to_le_bytes());
        z.extend((data.len() as u64).to_le_bytes());
        z.extend(0u64.to_le_bytes());
        let cd_len = z.len() as u64 - cd_start;
        let rec = z.len() as u64;
        z.extend(EOCD64_SIG);
        z.extend(44u64.to_le_bytes());
        z.extend([45, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        z.extend(1u64.to_le_bytes());
        z.extend(1u64.to_le_bytes());
        z.extend(cd_len.to_le_bytes());
        z.extend(cd_start.to_le_bytes());
        z.extend(EOCD64_LOC_SIG);
        z.extend(0u32.to_le_bytes());
        z.extend(rec.to_le_bytes());
        z.extend(1u32.to_le_bytes());
        z.extend(EOCD_SIG);
        z.extend([0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
        z.extend(u32::MAX.to_le_bytes());
        z.extend(u32::MAX.to_le_bytes());
        z.extend([0, 0]);
        z
    }

    #[test]
    fn zip64_central_directory() {
        let data: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        // Behind a prefix, so offsets are relative to the zip region.
        let mut file = vec![7u8; 13];
        let z = zip64_archive("archive/data/0", &data);
        file.extend(&z);
        let mut cur = std::io::Cursor::new(file);
        let entries = list_zip(&mut cur, 13, z.len() as u64).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "archive/data/0");
        assert_eq!(entries[0].size, 1000);
        assert_eq!(read_zip_entry(&mut cur, &entries[0]).unwrap(), data);
    }

    #[test]
    fn octal_parsing() {
        assert_eq!(parse_octal(b"0000644 \0").unwrap(), 0o644);
        assert_eq!(parse_octal(b"00000001750\0").unwrap(), 0o1750);
        // base-256 GNU extension: 0x80 marker + big-endian value.
        assert_eq!(
            parse_octal(&[0x80, 0, 0, 0, 0, 0, 0x01, 0x00]).unwrap(),
            256
        );
    }

    #[test]
    fn pax_path_record() {
        // The length prefix counts the entire record including itself,
        // the space and the trailing newline: "27 path=...\n" == 27 bytes.
        let rec = b"27 path=model_weights.ckpt\n13 foo=barbaz\n";
        assert_eq!(parse_pax_path(rec).as_deref(), Some("model_weights.ckpt"));
    }
}
