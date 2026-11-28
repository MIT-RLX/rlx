// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A cache kept in `.rlxp` sections ([`rlx_pkg::sections`]): in a flat
//! package itself, or in a section file beside it (or a directory or ZIP
//! package's own, [`rlx_pkg::section_target`]).
//!
//! - `arc/manifest`: the entries in order (the index is rebuilt in it, so
//!   the same one), the keys' width and metric, and a hash per entry;
//! - `arc/entry/<id>`: the entry, as JSON;
//! - `arc/keys/<id>`: its keys' vectors, an `f32` array `[keys, dim]`,
//!   read in place.
//!
//! Saving is incremental: an entry already stored as it is costs nothing,
//! a new or changed one its own two sections, a dropped one two
//! tombstones. Loading embeds nothing.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use rlx_pkg::{SectionCodec, SectionFile, SectionWrite, append_sections};
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_64;

use crate::{CacheRouter, Entry, RouterConfig};

const MANIFEST: &str = "arc/manifest";
const FORMAT: &str = "rlx-arc";
const VERSION: u32 = 1;

fn entry_section(id: &str) -> String {
    format!("arc/entry/{id}")
}

fn keys_section(id: &str) -> String {
    format!("arc/keys/{id}")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Stored {
    id: String,
    version: u32,
    /// xxh3 of the entry's JSON and its keys' bytes.
    hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Manifest {
    format: String,
    version: u32,
    dim: usize,
    metric: String,
    entries: Vec<Stored>,
}

/// What a save wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveReport {
    /// Entries written (new or changed).
    pub written: usize,
    /// Entries already stored as they are.
    pub unchanged: usize,
    /// Entries stored before and dropped now.
    pub removed: usize,
    /// The sections' generation after the save (unchanged when nothing
    /// changed).
    pub generation: Option<u64>,
}

fn little_endian(vectors: &[&[f32]]) -> Vec<u8> {
    vectors
        .iter()
        .flat_map(|v| v.iter().flat_map(|x| x.to_le_bytes()))
        .collect()
}

/// The stored manifest at `path`, if any.
fn manifest_at(path: &Path) -> Result<Option<(Manifest, u64)>> {
    if !path.exists() {
        return Ok(None);
    }
    let file = SectionFile::open(path)?;
    let Some(sections) = file.sections()? else {
        return Ok(None);
    };
    if sections.get(MANIFEST)?.is_none() {
        return Ok(None);
    }
    let m: Manifest =
        serde_json::from_slice(&sections.read(MANIFEST)?).context("the ARC manifest")?;
    ensure!(
        m.format == FORMAT && m.version <= VERSION,
        "the ARC manifest is {} v{}, not {FORMAT} ≤ v{VERSION}",
        m.format,
        m.version
    );
    Ok(Some((m, sections.generation())))
}

impl CacheRouter {
    /// Keep the cache in sections at `path` (a flat package, a section
    /// file, or a directory / ZIP package, whose section file is beside
    /// it): only what changed since the last save is written.
    pub fn save_sections(&self, path: impl AsRef<Path>) -> Result<SaveReport> {
        let path = rlx_pkg::section_target(path.as_ref());
        let before = manifest_at(&path)?;
        let stored: HashMap<String, String> = before
            .as_ref()
            .map(|(m, _)| {
                m.entries
                    .iter()
                    .map(|s| (s.id.clone(), s.hash.clone()))
                    .collect()
            })
            .unwrap_or_default();
        let (dim, metric) = match self.index() {
            Some(ix) => (ix.dim(), "cosine"),
            None => (0, "cosine"),
        };
        let mut writes = Vec::new();
        let mut entries = Vec::new();
        let (mut written, mut unchanged) = (0, 0);
        for entry in self.entries() {
            let json = serde_json::to_vec(entry)?;
            let vectors = self.key_vectors(&entry.id);
            let bytes = little_endian(&vectors);
            let hash = format!("{:016x}", xxh3_64(&[json.as_slice(), &bytes].concat()));
            if stored.get(&entry.id) == Some(&hash) {
                unchanged += 1;
            } else {
                written += 1;
                writes.push(
                    SectionWrite::blob(entry_section(&entry.id), "application/json", json)
                        .codec(SectionCodec::Lz4)
                        .group("arc"),
                );
                writes.push(
                    SectionWrite::array(
                        keys_section(&entry.id),
                        "f32",
                        vec![vectors.len(), dim],
                        bytes,
                    )?
                    .group("arc"),
                );
            }
            entries.push(Stored {
                id: entry.id.clone(),
                version: entry.version,
                hash,
            });
        }
        let mut removed = 0;
        for id in stored.keys() {
            if self.entry(id).is_none() {
                removed += 1;
                writes.push(SectionWrite::tombstone(entry_section(id)));
                writes.push(SectionWrite::tombstone(keys_section(id)));
            }
        }
        let manifest = Manifest {
            format: FORMAT.into(),
            version: VERSION,
            dim,
            metric: metric.into(),
            entries,
        };
        if before.as_ref().is_some_and(|(m, _)| *m == manifest) {
            return Ok(SaveReport {
                written,
                unchanged,
                removed,
                generation: before.map(|(_, g)| g),
            });
        }
        writes.push(SectionWrite::state(MANIFEST, serde_json::to_vec(&manifest)?).group("arc"));
        let r = append_sections(&path, &writes)?;
        Ok(SaveReport {
            written,
            unchanged,
            removed,
            generation: Some(r.generation),
        })
    }

    /// The cache kept at `path` by [`Self::save_sections`], with `config`:
    /// every entry validated, its keys checked against it, the index
    /// rebuilt in the stored order.
    pub fn load_sections(path: impl AsRef<Path>, config: RouterConfig) -> Result<Self> {
        let path = rlx_pkg::section_target(path.as_ref());
        let file = SectionFile::open(&path)?;
        let sections = file
            .sections()?
            .with_context(|| format!("{} holds no sections", path.display()))?;
        let m: Manifest = serde_json::from_slice(
            &sections
                .read(MANIFEST)
                .with_context(|| format!("{} holds no ARC cache", path.display()))?,
        )
        .context("the ARC manifest")?;
        ensure!(
            m.format == FORMAT && m.version <= VERSION,
            "the ARC manifest is {} v{}",
            m.format,
            m.version
        );
        ensure!(
            m.metric == "cosine",
            "keys scored by {}, not cosine",
            m.metric
        );
        let mut router = CacheRouter::new(config);
        for s in &m.entries {
            let entry: Entry = serde_json::from_slice(&sections.read(&entry_section(&s.id))?)
                .with_context(|| format!("entry `{}`", s.id))?;
            ensure!(
                entry.id == s.id,
                "section of `{}` holds `{}`",
                s.id,
                entry.id
            );
            let keys = sections.array::<f32>(&keys_section(&s.id))?;
            let n = CacheRouter::keys(&entry).len();
            ensure!(
                keys.len() == n * m.dim,
                "entry `{}`: {} key values, not {n} × {}",
                s.id,
                keys.len(),
                m.dim
            );
            let hash = {
                let json = serde_json::to_vec(&entry)?;
                let bytes: Vec<u8> = keys.iter().flat_map(|x| x.to_le_bytes()).collect();
                format!("{:016x}", xxh3_64(&[json.as_slice(), &bytes].concat()))
            };
            ensure!(hash == s.hash, "entry `{}` does not match its hash", s.id);
            let vectors = keys.chunks(m.dim.max(1)).map(<[f32]>::to_vec).collect();
            router
                .add_embedded(entry, vectors)
                .map_err(|e| anyhow!("entry `{}`: {e:#}", s.id))?;
        }
        Ok(router)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;
    use crate::Routed;
    use crate::testing::{BagOfWords, answering, entries};

    fn config() -> RouterConfig {
        RouterConfig {
            min_score: 0.5,
            candidates: 1,
            ..RouterConfig::default()
        }
    }

    fn router() -> CacheRouter {
        let mut r = CacheRouter::new(config());
        for e in entries() {
            r.add(e, &mut BagOfWords).unwrap();
        }
        r
    }

    fn echo(entry: &Entry, params: &Value) -> Result<Value> {
        Ok(json!({"program": entry.program, "params": params}))
    }

    fn routed(r: &CacheRouter) -> Routed {
        let q = "convert 12 mi to km";
        let a = r#"{"value": 12, "from": "mi", "to": "km"}"#;
        r.route(
            q,
            &mut BagOfWords,
            answering(&[("convert", q, a)]).as_mut(),
            &mut echo,
        )
        .unwrap()
    }

    #[test]
    fn a_saved_cache_loads_and_routes_the_same_without_embedding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cache.rlxs");
        let r = router();
        let rep = r.save_sections(&path).unwrap();
        assert_eq!((rep.written, rep.unchanged, rep.removed), (2, 0, 0));
        let back = CacheRouter::load_sections(&path, config()).unwrap();
        assert_eq!(back.entries().len(), 2);
        assert_eq!(r.to_parts().1, back.to_parts().1, "the same index");
        // Once each: a second route of the same query is its shape's.
        let first = routed(&back);
        assert!(first.is_hit());
        assert_eq!(routed(&r), first);
        // Keys are a raw f32 array, read in place.
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        let k = s.get("arc/keys/units.length").unwrap().unwrap();
        assert_eq!(k.codec, SectionCodec::None);
        assert_eq!(k.info.shape, Some(vec![2, crate::testing::DIM]));
    }

    /// Only what changed is written: nothing when nothing did, one entry
    /// when one is added or edited, tombstones when one is dropped.
    #[test]
    fn saves_are_incremental() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cache.rlxs");
        let mut r = router();
        r.save_sections(&path).unwrap();
        let size = std::fs::metadata(&path).unwrap().len();
        let again = r.save_sections(&path).unwrap();
        assert_eq!((again.written, again.unchanged), (0, 2));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), size, "no append");

        let mut third = entries().remove(0);
        third.id = "units.mass".into();
        third.template = "convert {value} {from} to {to} of mass".into();
        third.program = "convert_mass".into();
        r.add(third, &mut BagOfWords).unwrap();
        let rep = r.save_sections(&path).unwrap();
        assert_eq!((rep.written, rep.unchanged, rep.removed), (1, 2, 0));
        assert_eq!(rep.generation, Some(2));
        let grew = std::fs::metadata(&path).unwrap().len() - size;
        assert!(grew < size, "appended {grew} bytes onto {size}");

        // An edited entry (same id) is written again; a dropped one removed.
        let mut edited = CacheRouter::new(config());
        let mut units = entries().remove(0);
        units.examples[0].query = "convert 5 km into mi".into();
        edited.add(units, &mut BagOfWords).unwrap();
        let rep = edited.save_sections(&path).unwrap();
        assert_eq!((rep.written, rep.unchanged, rep.removed), (1, 0, 2));
        let back = CacheRouter::load_sections(&path, config()).unwrap();
        assert_eq!(back.entries().len(), 1);
        assert_eq!(back.entries()[0].examples[0].query, "convert 5 km into mi");
        let f = SectionFile::open(&path).unwrap();
        let s = f.sections().unwrap().unwrap();
        assert!(s.get("arc/entry/stats.sample_size").unwrap().is_none());
    }

    /// The cache inside a model's own flat package: the package reads as
    /// before, the cache loads from it.
    #[test]
    fn a_cache_lives_in_a_flat_package() {
        use rlx_ir::{DType, Graph, GraphExt, Shape};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.rlxp");
        let mut g = Graph::new("id");
        let x = g.input("x", Shape::new(&[2], DType::F32));
        let w = g.param("w", Shape::new(&[2], DType::F32));
        let y = g.mul(x, w);
        g.set_outputs(vec![y]);
        let w = rlx_pkg::PackedWeight::hot("w", vec![2], "f32", "row_major", vec![0; 8]);
        rlx_pkg::write_package(&path, &g, &[w], &rlx_pkg::WriteOptions::default()).unwrap();
        router().save_sections(&path).unwrap();
        let p = rlx_pkg::Package::open(&path).unwrap();
        assert_eq!(p.tensor_bytes("w").unwrap(), vec![0; 8]);
        let back = CacheRouter::load_sections(&path, config()).unwrap();
        assert!(routed(&back).is_hit());
    }

    #[test]
    fn a_tampered_cache_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cache.rlxs");
        router().save_sections(&path).unwrap();
        // Keys of the wrong count for the entry, written over the good ones.
        append_sections(
            &path,
            &[
                SectionWrite::array("arc/keys/units.length", "f32", vec![1, 2], vec![0; 8])
                    .unwrap(),
            ],
        )
        .unwrap();
        let e = CacheRouter::load_sections(&path, config()).unwrap_err();
        assert!(format!("{e:#}").contains("units.length"), "{e:#}");
        assert!(CacheRouter::load_sections(dir.path().join("none.rlxs"), config()).is_err());
    }
}
