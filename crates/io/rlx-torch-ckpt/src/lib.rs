// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native reader for PyTorch **`torch.save`** checkpoints — `.pt`, `.pth`,
//! `pytorch_model.bin`, and the `model_weights.ckpt` embedded in a `.nemo`.
//!
//! A `torch.save` file (PyTorch ≥ 1.6, the default since 2020) is a ZIP
//! holding a pickled object graph in `data.pkl` plus one raw storage blob
//! per tensor under `data/<key>`. This crate indexes that container without
//! decompressing or copying the weight blob, unpickles the state dict into a
//! flat name → [`TensorMeta`] table, and materializes individual tensors on
//! demand as contiguous, row-major `f32` regardless of their on-disk dtype
//! (fp32 / fp16 / bf16 / int).
//!
//! The **legacy** pre-1.6 container — five concatenated pickles followed by a
//! flat storage stream, with no ZIP around it — is read too, dispatched on the
//! file header. Much of the community back-catalogue predates the 2020 switch
//! and is still in daily use, so rejecting it would lock out a large share of
//! real checkpoints for a format difference the caller never chose.
//!
//! There is no libtorch, no Python, and no protobuf here — only a ZIP reader,
//! a pickle VM restricted to what `torch.save` emits, and dtype decoders.
//!
//! ```no_run
//! use rlx_torch_ckpt::PtModel;
//! let m = PtModel::open(std::path::Path::new("4x_model.pth"))?;
//! for name in m.names() {
//!     let t = m.tensor(&name)?; // -> PtTensor (f32)
//!     println!("{name}: {:?}", t.shape);
//! }
//! # anyhow::Ok(())
//! ```
//!
//! # Relationship to the other torch crates
//!
//! * `rlx-torch-ckpt` (this crate) reads **weights** — a saved `state_dict`.
//! * `rlx-torch-import` reads **programs** — a `torch.export`ed graph, which
//!   it lowers to RLX HIR.
//! * `rlx-nemo` wraps this crate with the `.nemo` tar + YAML config layer.
//!
//! # Archive helpers
//!
//! [`archive`] is public because `.nemo` (tar-wrapping-ZIP) and other
//! container formats need the same seek/list/read primitives; it is a thin
//! layer, not a general-purpose archive library.
//!
//! [`pickle`] is public for the same reason: some checkpoints save a plain
//! dict whose tensors are only part of the payload, and the scalars beside
//! them (a fitted temperature, a base model id) are not recoverable from
//! [`PtModel`], which indexes tensors only. See [`read_torch_pickle_root`].

pub mod archive;
mod dtype;
mod legacy;
pub mod pickle;
mod pt;
pub(crate) mod storage;
mod torch;

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};

pub use archive::{Seekable, TarMember, ZipEntry};
pub use dtype::DType;
pub use pickle::TensorMeta;
pub use pt::{PtModel, PtTensor};

use archive::read_zip_entry;

/// Index a `torch.save` ZIP: unpickle its `data.pkl` into a flat tensor
/// table and map each storage key to its `data/<key>` ZIP entry.
///
/// `entries` must be the ZIP's entry list with **absolute** file offsets, so
/// the same routine serves a bare `.pth` (ZIP at offset 0) and a checkpoint
/// nested inside another container such as a `.nemo` tar.
pub fn index_torch_zip<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    entries: &[ZipEntry],
) -> Result<(BTreeMap<String, TensorMeta>, HashMap<String, ZipEntry>)> {
    // Locate `<archive>/data.pkl` and the `<archive>/data/<key>` storages.
    let pkl_entry = entries
        .iter()
        .find(|e| e.name.ends_with("data.pkl"))
        .ok_or_else(|| anyhow!("no data.pkl in checkpoint zip"))?;
    let archive_prefix = pkl_entry
        .name
        .strip_suffix("data.pkl")
        .unwrap_or("")
        .to_string();
    let data_prefix = format!("{archive_prefix}data/");

    let mut storages = HashMap::new();
    for e in entries {
        if let Some(key) = e.name.strip_prefix(&data_prefix) {
            if !key.is_empty() {
                storages.insert(key.to_string(), e.clone());
            }
        }
    }

    let pkl_bytes = read_zip_entry(file, pkl_entry)?;
    let root = pickle::unpickle(&pkl_bytes).context("unpickling data.pkl")?;
    let tensors = torch::collect_state_dict(&root)?;
    Ok((tensors, storages))
}

/// Unpickle a `torch.save` archive's `data.pkl` and return the root object.
///
/// [`PtModel`] flattens a checkpoint to its tensors, which is all a
/// `state_dict` holds. A checkpoint that saved a plain dict also carries
/// scalars — and those are only reachable from the pickle root, so this
/// returns it verbatim rather than trying to guess a schema.
///
/// Reads only `data.pkl`, not the tensor storages, so it stays cheap on a
/// multi-gigabyte checkpoint.
pub fn read_torch_pickle_root(path: &Path) -> Result<pickle::Value> {
    let source =
        archive::prepare_seekable(path).with_context(|| format!("preparing {}", path.display()))?;
    let read_path = source.path().to_path_buf();
    let mut file =
        File::open(&read_path).with_context(|| format!("opening {}", read_path.display()))?;
    let len = file.metadata()?.len();
    let entries = archive::list_zip(&mut file, 0, len)
        .with_context(|| format!("reading {} as a torch.save zip", path.display()))?;
    let pkl_entry = entries
        .iter()
        .find(|e| e.name.ends_with("data.pkl"))
        .ok_or_else(|| anyhow!("no data.pkl in {}", path.display()))?;
    let bytes = read_zip_entry(&mut file, pkl_entry)?;
    pickle::unpickle(&bytes).with_context(|| format!("unpickling {}", path.display()))
}

/// Materialize one tensor's storage view as a contiguous, row-major `f32`
/// vector, given the container path and the storage-key → ZIP-entry map.
pub fn read_torch_tensor(
    path: &Path,
    meta: &TensorMeta,
    storages: &HashMap<String, ZipEntry>,
) -> Result<Vec<f32>> {
    read_torch_tensor_from(&mut File::open(path)?, meta, storages)
}

/// [`read_torch_tensor`] from any `Read + Seek` holding the archive — a
/// `Cursor` over a checkpoint already in memory.
pub fn read_torch_tensor_from<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    meta: &TensorMeta,
    storages: &HashMap<String, ZipEntry>,
) -> Result<Vec<f32>> {
    let entry = storages
        .get(&meta.storage_key)
        .ok_or_else(|| anyhow!("missing storage {:?}", meta.storage_key))?;
    let expected = meta.dtype.size() as u64;
    if entry.size % expected != 0 {
        bail!(
            "storage {:?}: {} bytes not a multiple of dtype width {}",
            meta.storage_key,
            entry.size,
            expected
        );
    }
    if let Some(out) = read_contiguous_view(reader, meta, entry)? {
        return Ok(out);
    }
    let raw = read_zip_entry(reader, entry)?;
    let storage_f32 = meta.dtype.decode_f32(&raw);
    storage::gather(meta, &storage_f32)
}

/// Rows `rows` of a contiguous row-major 2-D tensor, as f32, each read as
/// just its byte range — for embedding tables too large to load whole.
/// Needs a STORED (uncompressed) storage entry, which `torch.save` writes.
pub fn read_torch_rows_from<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    meta: &TensorMeta,
    storages: &HashMap<String, ZipEntry>,
    rows: &[usize],
) -> Result<Vec<f32>> {
    let entry = storages
        .get(&meta.storage_key)
        .ok_or_else(|| anyhow!("missing storage {:?}", meta.storage_key))?;
    let [n, cols] = meta.shape[..] else {
        bail!("row reads need a 2-D tensor, got shape {:?}", meta.shape);
    };
    if !storage::is_contiguous(&meta.shape, &meta.stride) {
        bail!(
            "row reads need a contiguous tensor (stride {:?})",
            meta.stride
        );
    }
    let w = meta.dtype.size();
    let mut raw = vec![0u8; cols * w];
    let mut out = Vec::with_capacity(rows.len() * cols);
    for &r in rows {
        if r >= n {
            bail!("row {r} past the tensor's {n} rows");
        }
        let start = (meta.offset + r * cols) * w;
        archive::read_zip_range_into(reader, entry, start as u64, &mut raw)?;
        out.extend(meta.dtype.decode_f32(&raw));
    }
    Ok(out)
}

/// The common case — a contiguous row-major view of a STORED storage — read
/// as just the view's byte range, in one copy: an f32 view on a little-endian
/// host is read straight into the output, any other dtype decoded from the
/// exact range. The general path reads the whole storage, decodes it, then
/// copies the view out — three full passes and allocations, which dominated
/// loading multi-GB checkpoints. `None` when the view is strided or the entry
/// is compressed; the caller falls back to that path.
fn read_contiguous_view<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    meta: &TensorMeta,
    entry: &ZipEntry,
) -> Result<Option<Vec<f32>>> {
    if entry.method != 0 || meta.shape.len() != meta.stride.len() {
        return Ok(None);
    }
    // Checked before `is_contiguous`, whose running product of an untrusted
    // shape would otherwise overflow.
    let w = meta.dtype.size();
    let span = meta
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .and_then(|numel| Some((numel, numel.checked_mul(w)?, meta.offset.checked_mul(w)?)));
    let Some((numel, nbytes, start)) = span else {
        bail!(
            "tensor {:?}: shape {:?} at offset {} overflows",
            meta.storage_key,
            meta.shape,
            meta.offset
        );
    };
    if !storage::is_contiguous(&meta.shape, &meta.stride) {
        return Ok(None);
    }
    if cfg!(target_endian = "little") && meta.dtype == DType::F32 {
        let mut out = vec![0f32; numel];
        // SAFETY: `out` owns `numel` f32s = `nbytes` initialized bytes, u8
        // has alignment 1, and every bit pattern is a valid f32.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nbytes) };
        archive::read_zip_range_into(reader, entry, start as u64, bytes)?;
        return Ok(Some(out));
    }
    let mut raw = vec![0u8; nbytes];
    archive::read_zip_range_into(reader, entry, start as u64, &mut raw)?;
    Ok(Some(meta.dtype.decode_f32(&raw)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A 3×4 f32 storage at byte 7 of a buffer (a STORED zip entry's data
    /// need not be aligned) and the reader / entry map for it.
    fn storage(dtype: DType, values: &[f32]) -> (Vec<u8>, HashMap<String, ZipEntry>) {
        let mut buf = vec![0xAAu8; 7];
        for &v in values {
            match dtype {
                DType::F32 => buf.extend_from_slice(&v.to_le_bytes()),
                DType::F16 => buf.extend_from_slice(&half::f16::from_f32(v).to_le_bytes()),
                _ => unreachable!(),
            }
        }
        let size = (buf.len() - 7) as u64;
        buf.extend_from_slice(&[0xBB; 5]);
        let entry = ZipEntry {
            name: "archive/data/0".into(),
            data_offset: 7,
            size,
            method: 0,
        };
        (buf, HashMap::from([("0".to_string(), entry)]))
    }

    fn meta(dtype: DType, shape: &[usize], stride: &[usize], offset: usize) -> TensorMeta {
        TensorMeta {
            storage_key: "0".into(),
            dtype,
            shape: shape.to_vec(),
            stride: stride.to_vec(),
            offset,
        }
    }

    /// The one-copy range read must equal the whole-storage decode + gather
    /// it short-cuts, for offset views, half dtypes and (falling back) strided
    /// views alike.
    #[test]
    fn contiguous_range_read_matches_gather() {
        let vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        for dtype in [DType::F32, DType::F16] {
            let (buf, entries) = storage(dtype, &vals);
            let full = dtype.decode_f32(&buf[7..buf.len() - 5]);
            let cases = [
                meta(dtype, &[3, 4], &[4, 1], 0), // whole storage
                meta(dtype, &[2, 4], &[4, 1], 4), // rows 1..3, offset view
                meta(dtype, &[1, 3], &[9, 1], 5), // size-1 dim, any stride
                meta(dtype, &[4, 3], &[1, 4], 0), // transposed: general path
            ];
            for m in &cases {
                let got = read_torch_tensor_from(&mut Cursor::new(&buf), m, &entries).unwrap();
                assert_eq!(got, storage::gather(m, &full).unwrap(), "{dtype:?} {m:?}");
            }
        }
    }

    #[test]
    fn contiguous_range_read_rejects_views_past_the_storage() {
        let (buf, entries) = storage(DType::F32, &[1.0; 12]);
        let m = meta(DType::F32, &[2, 4], &[4, 1], 6); // needs 14 of 12
        assert!(read_torch_tensor_from(&mut Cursor::new(&buf), &m, &entries).is_err());
        let huge = meta(DType::F32, &[usize::MAX, 2], &[2, 1], 0);
        assert!(read_torch_tensor_from(&mut Cursor::new(&buf), &huge, &entries).is_err());
    }

    /// Row reads equal the matching rows of a whole read, offset views and
    /// half dtypes included; a row past the end and a transposed view are
    /// refused rather than read wrong.
    #[test]
    fn row_reads_match_whole_reads() {
        let vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        for dtype in [DType::F32, DType::F16] {
            let (buf, entries) = storage(dtype, &vals);
            for m in [
                meta(dtype, &[3, 4], &[4, 1], 0),
                meta(dtype, &[2, 4], &[4, 1], 4),
            ] {
                let whole = read_torch_tensor_from(&mut Cursor::new(&buf), &m, &entries).unwrap();
                let rows = [m.shape[0] - 1, 0];
                let got =
                    read_torch_rows_from(&mut Cursor::new(&buf), &m, &entries, &rows).unwrap();
                let want: Vec<f32> = rows
                    .iter()
                    .flat_map(|&r| whole[r * 4..r * 4 + 4].to_vec())
                    .collect();
                assert_eq!(got, want, "{dtype:?} {m:?}");
                assert!(
                    read_torch_rows_from(&mut Cursor::new(&buf), &m, &entries, &[m.shape[0]])
                        .is_err()
                );
            }
            let t = meta(dtype, &[4, 3], &[1, 4], 0);
            assert!(read_torch_rows_from(&mut Cursor::new(&buf), &t, &entries, &[0]).is_err());
        }
    }
}
