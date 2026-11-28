// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Releases** of a package: a semver version naming one generation of
//! its sections, with notes, a SHA-256 digest of everything in it (the
//! package's own bytes and each user section's raw bytes), the digest of
//! the release before, and — with the `sign` feature — an ed25519
//! signature of the digest.
//!
//! A release is a record under `.rlxp/release/<version>`; compaction keeps
//! its generation. [`verify_release`] recomputes the digest from the file
//! as of that generation, so any later change to what it covers, or to the
//! bytes themselves, fails it.

use std::cmp::Ordering;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::sections::{FLAG_SECTIONS, SectionFile, Sections, section_target};

/// One user section in a release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleasedSection {
    pub name: String,
    pub version: u32,
    /// SHA-256 of its raw bytes, hex.
    pub sha256: String,
}

/// What a release covers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseContents {
    /// SHA-256 of the file before its first segment (a flat package's
    /// header flag for sections left out), hex.
    pub base_sha256: String,
    pub sections: Vec<ReleasedSection>,
}

/// An ed25519 signature of a release's digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseSignature {
    /// Hex of the 32-byte public key.
    pub public_key: String,
    /// Hex of the 64-byte signature.
    pub signature: String,
}

/// A release record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Release {
    pub version: String,
    #[serde(default)]
    pub notes: String,
    pub generation: u64,
    #[serde(default)]
    pub created_unix: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_digest: Option<String>,
    pub contents: ReleaseContents,
    /// SHA-256 over the version, notes, generation, previous digest and
    /// contents, hex.
    pub digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<ReleaseSignature>,
}

/// What [`Release::digest`] is taken over, in this field order.
#[derive(Serialize)]
struct Digested<'a> {
    format: &'static str,
    version: &'a str,
    notes: &'a str,
    generation: u64,
    previous_digest: Option<&'a str>,
    contents: &'a ReleaseContents,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(feature = "sign")]
fn unhex(s: &str) -> Result<Vec<u8>> {
    ensure!(s.len().is_multiple_of(2), "odd hex");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).context("not hex"))
        .collect()
}

fn digest_of(r: &Release) -> Result<String> {
    let d = Digested {
        format: "rlxp-release-1",
        version: &r.version,
        notes: &r.notes,
        generation: r.generation,
        previous_digest: r.previous_digest.as_deref(),
        contents: &r.contents,
    };
    Ok(hex(&Sha256::digest(serde_json::to_vec(&d)?)))
}

/// A semver version: major, minor, patch, pre-release identifiers.
type Semver<'a> = (u64, u64, u64, Vec<&'a str>);

/// `version` as semver (`1.2.3`, `1.2.3-rc.1`; build metadata after `+`
/// ignored).
pub fn parse_semver(version: &str) -> Result<Semver<'_>> {
    let core = version.split('+').next().unwrap_or("");
    let (nums, pre) = match core.split_once('-') {
        Some((n, p)) => (n, p.split('.').collect::<Vec<_>>()),
        None => (core, Vec::new()),
    };
    let parts: Vec<&str> = nums.split('.').collect();
    let num = |p: &str| -> Result<u64> {
        ensure!(
            !p.is_empty()
                && p.bytes().all(|b| b.is_ascii_digit())
                && (p == "0" || !p.starts_with('0')),
            "`{version}` is not semver (MAJOR.MINOR.PATCH)"
        );
        Ok(p.parse()?)
    };
    ensure!(
        parts.len() == 3,
        "`{version}` is not semver (MAJOR.MINOR.PATCH)"
    );
    ensure!(
        pre.iter().all(|p| !p.is_empty()),
        "`{version}`: empty pre-release identifier"
    );
    Ok((num(parts[0])?, num(parts[1])?, num(parts[2])?, pre))
}

/// Semver precedence (a pre-release before its release; numeric
/// identifiers numerically, before alphanumeric ones). Unparsable versions
/// sort last, by text.
pub fn semver_cmp(a: &str, b: &str) -> Ordering {
    match (parse_semver(a), parse_semver(b)) {
        (Ok(x), Ok(y)) => {
            let core = (x.0, x.1, x.2).cmp(&(y.0, y.1, y.2));
            if core != Ordering::Equal {
                return core;
            }
            match (x.3.is_empty(), y.3.is_empty()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => {
                    for (p, q) in x.3.iter().zip(&y.3) {
                        let o = match (p.parse::<u64>(), q.parse::<u64>()) {
                            (Ok(m), Ok(n)) => m.cmp(&n),
                            (Ok(_), Err(_)) => Ordering::Less,
                            (Err(_), Ok(_)) => Ordering::Greater,
                            _ => p.cmp(q),
                        };
                        if o != Ordering::Equal {
                            return o;
                        }
                    }
                    x.3.len().cmp(&y.3.len())
                }
            }
        }
        (Ok(_), Err(_)) => Ordering::Less,
        (Err(_), Ok(_)) => Ordering::Greater,
        _ => a.cmp(b),
    }
}

/// What a release would cover in `bytes` (the whole file) as of
/// `generation`.
fn contents_of(
    bytes: &[u8],
    sections: Option<&Sections<'_>>,
    generation: u64,
) -> Result<ReleaseContents> {
    let base_end = match sections {
        Some(s) => s.base_end() as usize,
        None if bytes.starts_with(crate::sections::SECTION_FILE_MAGIC) => 64,
        None => bytes.len(),
    };
    let mut base = Sha256::new();
    if bytes.starts_with(crate::FLAT_MAGIC) && base_end >= 16 {
        let mut flags: [u8; 4] = bytes[12..16].try_into().expect("4 bytes");
        let f = u32::from_le_bytes(flags) & !FLAG_SECTIONS;
        flags = f.to_le_bytes();
        base.update(&bytes[..12]);
        base.update(flags);
        base.update(&bytes[16..base_end]);
    } else {
        base.update(&bytes[..base_end]);
    }
    let mut released = Vec::new();
    if let Some(s) = sections {
        let view = s.as_of(generation)?;
        for sec in view.live()? {
            let raw = view.bytes(&sec)?;
            released.push(ReleasedSection {
                name: sec.name.clone(),
                version: sec.version,
                sha256: hex(&Sha256::digest(&raw)),
            });
        }
    }
    Ok(ReleaseContents {
        base_sha256: hex(&base.finalize()),
        sections: released,
    })
}

/// Release `version` of the package at `path` (or its section file), as
/// of the generation it is at now: newer than every release before it,
/// signed with the 32-byte ed25519 `signing_key` when one is given
/// (feature `sign`).
#[cfg(feature = "write")]
pub fn create_release(
    path: impl AsRef<Path>,
    version: &str,
    notes: &str,
    signing_key: Option<&[u8; 32]>,
) -> Result<Release> {
    parse_semver(version)?;
    let target = section_target(path.as_ref());
    ensure!(
        target.exists(),
        "{} does not exist: nothing to release",
        target.display()
    );
    let mut release = {
        let file = SectionFile::open(&target)?;
        let sections = file.sections()?;
        let earlier = match &sections {
            Some(s) => s.releases()?,
            None => Vec::new(),
        };
        if let Some(last) = earlier.last() {
            ensure!(
                semver_cmp(version, &last.version) == Ordering::Greater,
                "release {version} is not newer than {}",
                last.version
            );
        }
        let generation = sections.as_ref().map_or(0, Sections::generation);
        Release {
            version: version.into(),
            notes: notes.into(),
            generation,
            created_unix: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            previous: earlier.last().map(|r| r.version.clone()),
            previous_digest: earlier.last().map(|r| r.digest.clone()),
            contents: contents_of(file.bytes(), sections.as_ref(), generation)?,
            digest: String::new(),
            signature: None,
        }
    };
    release.digest = digest_of(&release)?;
    let mut extra = Vec::new();
    if let Some(key) = signing_key {
        release.signature = Some(sign(key, &release.digest)?);
        extra.push("release_signature");
    }
    let w = crate::SectionWrite::state(
        format!("{}{version}", crate::sections::RELEASE_PREFIX),
        serde_json::to_vec(&release)?,
    )
    .expect_version(0);
    crate::sections::append_inner(&target, &[w], true, &extra)
        .with_context(|| format!("recording release {version}"))?;
    Ok(release)
}

#[cfg(all(feature = "sign", feature = "write"))]
fn sign(key: &[u8; 32], digest: &str) -> Result<ReleaseSignature> {
    use ed25519_dalek::Signer;
    let sk = ed25519_dalek::SigningKey::from_bytes(key);
    let sig = sk.sign(digest.as_bytes());
    Ok(ReleaseSignature {
        public_key: hex(sk.verifying_key().as_bytes()),
        signature: hex(&sig.to_bytes()),
    })
}

#[cfg(all(not(feature = "sign"), feature = "write"))]
fn sign(_key: &[u8; 32], _digest: &str) -> Result<ReleaseSignature> {
    bail!("signing releases needs rlx-pkg's `sign` feature")
}

/// A new 32-byte ed25519 signing key from the OS's randomness (feature
/// `keygen`). Keep it secret; [`public_key_of`] is what to publish.
#[cfg(feature = "keygen")]
pub fn generate_signing_key() -> Result<[u8; 32]> {
    use rand_core::{OsRng, RngCore};
    let mut key = [0u8; 32];
    OsRng
        .try_fill_bytes(&mut key)
        .map_err(|e| anyhow!("the OS gave no randomness: {e}"))?;
    Ok(key)
}

/// The ed25519 public key of a 32-byte signing key, hex (feature `sign`).
#[cfg(feature = "sign")]
pub fn public_key_of(signing_key: &[u8; 32]) -> String {
    hex(ed25519_dalek::SigningKey::from_bytes(signing_key)
        .verifying_key()
        .as_bytes())
}

#[cfg(feature = "sign")]
fn check_signature(sig: &ReleaseSignature, digest: &str) -> Result<()> {
    let pk: [u8; 32] = unhex(&sig.public_key)?
        .try_into()
        .map_err(|_| anyhow!("a public key is 32 bytes"))?;
    let s: [u8; 64] = unhex(&sig.signature)?
        .try_into()
        .map_err(|_| anyhow!("a signature is 64 bytes"))?;
    let vk = ed25519_dalek::VerifyingKey::from_bytes(&pk).context("the release's public key")?;
    vk.verify_strict(digest.as_bytes(), &ed25519_dalek::Signature::from_bytes(&s))
        .map_err(|_| anyhow!("the release's signature does not verify"))
}

#[cfg(not(feature = "sign"))]
fn check_signature(_sig: &ReleaseSignature, _digest: &str) -> Result<()> {
    bail!("checking a signed release needs rlx-pkg's `sign` feature")
}

/// Check release `version` of the package at `path`: its digest against
/// the file as of its generation, its signature when it has one, and —
/// given `trusted` public keys (hex; any one will do, so a key can be
/// rotated while releases signed by the old one still check) — that it is
/// signed by one of them.
pub fn verify_release(path: impl AsRef<Path>, version: &str, trusted: &[&str]) -> Result<Release> {
    let target = section_target(path.as_ref());
    let file = SectionFile::open(&target)?;
    let sections = file
        .sections()?
        .with_context(|| format!("{} holds no releases", target.display()))?;
    let release = sections
        .releases()?
        .into_iter()
        .find(|r| r.version == version)
        .ok_or_else(|| anyhow!("no release {version}"))?;
    let contents = contents_of(file.bytes(), Some(&sections), release.generation)?;
    if contents != release.contents {
        let changed: Vec<&str> = contents
            .sections
            .iter()
            .filter(|s| !release.contents.sections.contains(s))
            .map(|s| s.name.as_str())
            .chain(
                release
                    .contents
                    .sections
                    .iter()
                    .filter(|s| !contents.sections.iter().any(|c| c.name == s.name))
                    .map(|s| s.name.as_str()),
            )
            .collect();
        let base = if contents.base_sha256 != release.contents.base_sha256 {
            " (the package's own bytes changed)"
        } else {
            ""
        };
        bail!("release {version} does not match the file{base}: {changed:?}");
    }
    ensure!(
        digest_of(&release)? == release.digest,
        "release {version}'s digest does not match its record"
    );
    match &release.signature {
        Some(sig) => {
            check_signature(sig, &release.digest)?;
            ensure!(
                trusted.is_empty()
                    || trusted
                        .iter()
                        .any(|k| sig.public_key.eq_ignore_ascii_case(k)),
                "release {version} is signed by {}, which is not a trusted key",
                sig.public_key
            );
        }
        None => ensure!(trusted.is_empty(), "release {version} is not signed"),
    }
    Ok(release)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_orders_by_precedence() {
        let mut v = vec![
            "1.0.0",
            "1.0.0-rc.1",
            "1.0.0-alpha",
            "0.9.12",
            "1.0.0-rc.10",
            "2.0.0",
            "1.0.0-alpha.1",
        ];
        v.sort_by(|a, b| semver_cmp(a, b));
        assert_eq!(
            v,
            [
                "0.9.12",
                "1.0.0-alpha",
                "1.0.0-alpha.1",
                "1.0.0-rc.1",
                "1.0.0-rc.10",
                "1.0.0",
                "2.0.0"
            ]
        );
        for bad in ["1.0", "1.0.0.0", "01.0.0", "1.a.0", "1.0.0-", ""] {
            assert!(parse_semver(bad).is_err(), "{bad}");
        }
        assert!(parse_semver("1.2.3+build.5").is_ok());
    }
}
