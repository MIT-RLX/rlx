// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The `.rlxp` format's own version: its **revisions**, the **features**
//! each one added, and what a reader must understand to read a file.
//!
//! The format grows by features, not by flag days. A file lists the
//! features it uses; the ones a reader cannot skip safely are also listed
//! as **required** (a package's `requires`, a section segment's
//! `.rlxp/format`). A reader refuses a file needing a feature it does not
//! know, naming the feature and the revision that added it, instead of
//! misreading it. A feature a reader can skip (tags, say) is only listed.
//!
//! Files also say who wrote them ([`WrittenBy`]): the rlx-pkg version and
//! the format revision. `compat_version` stays the hammer for a change old
//! readers cannot even detect; it has not been needed since revision 1.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// The format revision this rlx-pkg reads and writes.
pub const FORMAT_REVISION: u32 = 3;

/// One revision of the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Revision {
    pub revision: u32,
    pub summary: &'static str,
}

/// Every revision, oldest first.
pub const REVISIONS: &[Revision] = &[
    Revision {
        revision: 1,
        summary: "flat / ZIP / directory containers, JSON TOC, MIR graph, hot tensors, sidecars",
    },
    Revision {
        revision: 2,
        summary: "hybrid tiers (warm zstd blocks, cold zstd), bincode TOC, string table, \
                  weight-only packages, .rlxmodel graphs",
    },
    Revision {
        revision: 3,
        summary: "sections: appendable typed storage, LZ4 and block codecs, external parts; \
                  per-section versions, tags and history, releases",
    },
];

/// Whether a reader that does not know a feature may still read the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// Reading without it would misread: listed in `requires`.
    Required,
    /// Safe to skip: only listed.
    Optional,
}

/// One format feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Feature {
    pub name: &'static str,
    /// The revision that added it.
    pub revision: u32,
    pub need: Need,
    pub summary: &'static str,
}

const fn f(name: &'static str, revision: u32, need: Need, summary: &'static str) -> Feature {
    Feature {
        name,
        revision,
        need,
        summary,
    }
}

/// Every feature this rlx-pkg knows.
pub const FEATURES: &[Feature] = &[
    f(
        "weight_only",
        2,
        Need::Optional,
        "no executable graph (graph.encoding none)",
    ),
    f(
        "hybrid_storage",
        2,
        Need::Required,
        "tensors and sidecars on warm / cold tiers",
    ),
    f(
        "zstd_blocks_warm",
        2,
        Need::Required,
        "warm tensors as ZBLK zstd blocks",
    ),
    f(
        "zstd_cold",
        2,
        Need::Required,
        "cold blobs as one zstd frame",
    ),
    f(
        "toc_string_table",
        2,
        Need::Required,
        "tensor names interned in the TOC",
    ),
    f("toc_bincode", 2, Need::Required, "the TOC in bincode"),
    f(
        "sections",
        3,
        Need::Optional,
        "segments appended after the data (the package reads without them)",
    ),
    f(
        "section_zstd",
        3,
        Need::Required,
        "sections stored as one zstd frame",
    ),
    f("section_lz4", 3, Need::Required, "sections stored as LZ4"),
    f(
        "section_blocks",
        3,
        Need::Required,
        "sections in SBLK blocks (zstd or LZ4)",
    ),
    f(
        "section_external",
        3,
        Need::Required,
        "sections whose bytes live in another file or behind a URL",
    ),
    f(
        "section_versions",
        3,
        Need::Optional,
        "per-section version numbers and parents",
    ),
    f(
        "section_tags",
        3,
        Need::Optional,
        "named tags of generations",
    ),
    f(
        "releases",
        3,
        Need::Optional,
        "semver releases with content digests",
    ),
    f(
        "release_signature",
        3,
        Need::Optional,
        "ed25519-signed releases",
    ),
];

/// Feature `name`, if this rlx-pkg knows it.
pub fn feature(name: &str) -> Option<&'static Feature> {
    FEATURES.iter().find(|f| f.name == name)
}

/// Those of `features` a reader cannot skip, sorted.
pub fn required_of<S: AsRef<str>>(features: &[S]) -> Vec<String> {
    let mut out: Vec<String> = features
        .iter()
        .map(AsRef::as_ref)
        .filter(|n| feature(n).is_some_and(|f| f.need == Need::Required))
        .map(String::from)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Refuse `what` when it requires a feature this reader does not know.
pub fn check_requires<S: AsRef<str>>(requires: &[S], what: &str) -> Result<()> {
    for r in requires {
        let r = r.as_ref();
        if feature(r).is_none() {
            bail!(
                "{what} requires the format feature `{r}`, which this rlx-pkg ({}, format \
                 revision {FORMAT_REVISION}) does not know: it needs a newer rlx-pkg",
                env!("CARGO_PKG_VERSION")
            );
        }
    }
    Ok(())
}

/// Who wrote a file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenBy {
    pub rlx_pkg: String,
    pub revision: u32,
}

impl WrittenBy {
    /// This rlx-pkg.
    pub fn current() -> Self {
        Self {
            rlx_pkg: env!("CARGO_PKG_VERSION").into(),
            revision: FORMAT_REVISION,
        }
    }
}

/// What a file (or one section segment) says of its format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatInfo {
    pub written_by: WrittenBy,
    /// Every feature it uses.
    #[serde(default)]
    pub uses: Vec<String>,
    /// Those a reader must know.
    #[serde(default)]
    pub requires: Vec<String>,
}

impl FormatInfo {
    /// Written now, using `uses`.
    pub fn now<S: AsRef<str>>(uses: &[S]) -> Self {
        let mut all: Vec<String> = uses.iter().map(|s| s.as_ref().to_string()).collect();
        all.sort();
        all.dedup();
        Self {
            written_by: WrittenBy::current(),
            requires: required_of(&all),
            uses: all,
        }
    }

    pub fn check(&self, what: &str) -> Result<()> {
        check_requires(&self.requires, what)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_registry_is_consistent() {
        let revs: Vec<u32> = REVISIONS.iter().map(|r| r.revision).collect();
        assert_eq!(revs, (1..=FORMAT_REVISION).collect::<Vec<_>>());
        let mut names = std::collections::HashSet::new();
        for f in FEATURES {
            assert!(names.insert(f.name), "{} twice", f.name);
            assert!((1..=FORMAT_REVISION).contains(&f.revision), "{}", f.name);
        }
    }

    #[test]
    fn unknown_required_features_are_refused_by_name() {
        check_requires(&["hybrid_storage", "section_lz4"], "p").unwrap();
        let e = check_requires(&["section_lz4", "quantum_tiers"], "this package")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("`quantum_tiers`") && e.contains("newer rlx-pkg"),
            "{e}"
        );
        let info = FormatInfo::now(&["section_tags", "section_lz4", "section_lz4"]);
        assert_eq!(info.uses, ["section_lz4", "section_tags"]);
        assert_eq!(info.requires, ["section_lz4"]);
        assert_eq!(info.written_by.revision, FORMAT_REVISION);
    }
}
