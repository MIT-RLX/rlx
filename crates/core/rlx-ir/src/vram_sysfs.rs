// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Dependency-free AMD/ROCm sysfs physical VRAM reader (`mem_info_vram_{total,used}`).
//!
//! On AMD RDNA4 cards such as the Radeon AI PRO R9700, KFD over-admits past
//! physical VRAM and evicts into system GTT memory instead of failing, while
//! `hipMemGetInfo` can under-report free physical VRAM (Paiton `r2.2`
//! `paiton_q4_vram_cap.py`). Reading `/sys/bus/pci/devices/<bdf>/mem_info_vram_total`
//! and `mem_info_vram_used` yields the card's true physical VRAM usage and
//! remaining free headroom directly from `amdgpu` sysfs.
//!
//! Host-accessible in `rlx-ir` (`std`) so both `rlx-rocm` and `rlx-runtime` /
//! `rlx-models-core` can consume it without extra crate dependencies.

use std::fmt;
use std::fs;
use std::path::Path;
use std::str::FromStr;

/// Standard Linux sysfs PCI devices root.
pub const DEFAULT_SYSFS_PCI_DEVICES: &str = "/sys/bus/pci/devices";

/// Physical VRAM snapshot read from `amdgpu` sysfs (`mem_info_vram_{total,used}`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SysfsVramInfo {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}

impl SysfsVramInfo {
    /// Construct from raw `total_bytes` and `used_bytes`, saturating `free_bytes`
    /// at `0` if `used_bytes > total_bytes`.
    pub const fn from_total_used(total_bytes: u64, used_bytes: u64) -> Self {
        Self {
            total_bytes,
            used_bytes,
            free_bytes: total_bytes.saturating_sub(used_bytes),
        }
    }

    pub const fn total_mib(self) -> u64 {
        self.total_bytes >> 20
    }

    pub const fn used_mib(self) -> u64 {
        self.used_bytes >> 20
    }

    pub const fn free_mib(self) -> u64 {
        self.free_bytes >> 20
    }
}

/// Canonical PCI Bus:Device.Function address (e.g. `0000:c1:00.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PciBdf {
    pub domain: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl PciBdf {
    /// Construct a function-0 PCI BDF.
    pub const fn new(domain: u16, bus: u8, device: u8) -> Self {
        Self {
            domain,
            bus,
            device,
            function: 0,
        }
    }

    /// Construct a PCI BDF with an explicit function (`0..=7`).
    pub const fn with_function(domain: u16, bus: u8, device: u8, function: u8) -> Self {
        Self {
            domain,
            bus,
            device,
            function,
        }
    }
}

impl fmt::Display for PciBdf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

impl FromStr for PciBdf {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        let parts: Vec<&str> = s.split(':').collect();
        let (domain, bus_str, dev_fn_str) = match parts.as_slice() {
            [dom, bus, df] => (
                u16::from_str_radix(dom, 16).map_err(|_| "bad domain")?,
                *bus,
                *df,
            ),
            [bus, df] => (0, *bus, *df),
            _ => return Err("expected [domain:]bus:device.function"),
        };
        let bus = u8::from_str_radix(bus_str, 16).map_err(|_| "bad bus")?;
        let (dev_str, fn_str) = dev_fn_str.split_once('.').ok_or("missing .function")?;
        let device = u8::from_str_radix(dev_str, 16).map_err(|_| "bad device")?;
        let function = u8::from_str_radix(fn_str, 16).map_err(|_| "bad function")?;
        if device > 31 || function > 7 {
            return Err("device/function out of PCI range");
        }
        Ok(Self {
            domain,
            bus,
            device,
            function,
        })
    }
}

fn read_u64_sysfs(path: &Path) -> Option<u64> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn is_safe_bdf_component(bdf: &str) -> bool {
    !bdf.is_empty()
        && !bdf.contains('/')
        && !bdf.contains('\\')
        && !bdf.contains("..")
        && bdf
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
}

/// Read `mem_info_vram_total` and `mem_info_vram_used` inside a single PCI
/// device sysfs directory. Returns `None` if either file is missing, unreadable,
/// non-numeric, or reports `total == 0`.
pub fn read_vram_at_dir(device_dir: &Path) -> Option<SysfsVramInfo> {
    let total = read_u64_sysfs(&device_dir.join("mem_info_vram_total"))?;
    if total == 0 {
        return None;
    }
    let used = read_u64_sysfs(&device_dir.join("mem_info_vram_used"))?;
    Some(SysfsVramInfo::from_total_used(total, used))
}

/// Read physical VRAM info for `bdf` (e.g. `"0000:c1:00.0"`) under `sysfs_root`.
pub fn read_vram_for_bdf(sysfs_root: &Path, bdf: &str) -> Option<SysfsVramInfo> {
    let bdf = bdf.trim();
    if !is_safe_bdf_component(bdf) {
        return None;
    }
    read_vram_at_dir(&sysfs_root.join(bdf))
}

/// Read physical VRAM info for `(domain, bus, device)` function `0` from the
/// host's `/sys/bus/pci/devices`.
pub fn read_vram_for_pci(domain: u16, bus: u8, device: u8) -> Option<SysfsVramInfo> {
    let bdf = PciBdf::new(domain, bus, device).to_string();
    read_vram_for_bdf(Path::new(DEFAULT_SYSFS_PCI_DEVICES), &bdf)
}

/// Physical free VRAM in bytes (`total - used`) for `bdf` under `sysfs_root`.
pub fn physical_free_bytes(sysfs_root: &Path, bdf: &str) -> Option<u64> {
    read_vram_for_bdf(sysfs_root, bdf).map(|info| info.free_bytes)
}

/// Compute the per-process VRAM cap fraction after warm-up (Paiton `r2.2`
/// `cap_fraction`): keeps `headroom_bytes` unallocated so allocations fail
/// cleanly instead of silently spilling to GTT.
///
/// Returns `None` when `headroom_bytes == 0`, `total_bytes == 0`, or
/// `free_bytes <= headroom_bytes` (capping below what is already reserved would
/// turn cached blocks into request-time OOMs).
pub fn compute_vram_cap_fraction(
    headroom_bytes: u64,
    reserved_bytes: u64,
    free_bytes: u64,
    total_bytes: u64,
) -> Option<f64> {
    if headroom_bytes == 0 || total_bytes == 0 || free_bytes <= headroom_bytes {
        return None;
    }
    let budget = reserved_bytes.saturating_add(free_bytes - headroom_bytes);
    Some(((budget as f64) / (total_bytes as f64)).min(1.0))
}

/// Compute the usable VRAM byte budget (`min(total, reserved + free - headroom)`)
/// directly from `sysfs_root/<bdf>/mem_info_vram_{total,used}`.
pub fn compute_vram_budget_bytes(
    sysfs_root: &Path,
    bdf: &str,
    reserved_bytes: u64,
    headroom_bytes: u64,
) -> Option<u64> {
    let info = read_vram_for_bdf(sysfs_root, bdf)?;
    if headroom_bytes == 0 || info.free_bytes <= headroom_bytes {
        return None;
    }
    Some(
        reserved_bytes
            .saturating_add(info.free_bytes - headroom_bytes)
            .min(info.total_bytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    const GIB: u64 = 1 << 30;
    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempSysfs {
        root: PathBuf,
    }

    impl TempSysfs {
        fn new() -> Self {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "rlx_vram_sysfs_test_{}_{}",
                std::process::id(),
                n
            ));
            fs::create_dir_all(&root).unwrap();
            Self { root }
        }

        fn write_bdf(&self, bdf: &str, total: Option<&str>, used: Option<&str>) {
            let dir = self.root.join(bdf);
            fs::create_dir_all(&dir).unwrap();
            if let Some(t) = total {
                fs::write(dir.join("mem_info_vram_total"), t).unwrap();
            }
            if let Some(u) = used {
                fs::write(dir.join("mem_info_vram_used"), u).unwrap();
            }
        }
    }

    impl Drop for TempSysfs {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn reads_r9700_vram_and_computes_cap_and_budget() {
        let sysfs = TempSysfs::new();
        let total = 32 * GIB;
        let used = 22 * GIB;
        sysfs.write_bdf(
            "0000:c1:00.0",
            Some(&format!("{total}\n")),
            Some(&format!("  {used}\n")),
        );

        let info = read_vram_for_bdf(&sysfs.root, "0000:c1:00.0").unwrap();
        assert_eq!(info.total_bytes, 32 * GIB);
        assert_eq!(info.used_bytes, 22 * GIB);
        assert_eq!(info.free_bytes, 10 * GIB);
        assert_eq!(info.total_mib(), 32 * 1024);
        assert_eq!(info.free_mib(), 10 * 1024);
        assert_eq!(
            physical_free_bytes(&sysfs.root, "0000:c1:00.0"),
            Some(10 * GIB)
        );

        let frac =
            compute_vram_cap_fraction(GIB, 20 * GIB, info.free_bytes, info.total_bytes).unwrap();
        assert!((frac - (29.0 / 32.0)).abs() < 1e-12);

        let budget = compute_vram_budget_bytes(&sysfs.root, "0000:c1:00.0", 20 * GIB, GIB).unwrap();
        assert_eq!(budget, 29 * GIB);
    }

    #[test]
    fn handles_missing_and_malformed_sysfs_gracefully() {
        let sysfs = TempSysfs::new();
        // Missing BDF directory.
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:01:00.0"), None);
        // Missing used file.
        sysfs.write_bdf("0000:02:00.0", Some("34359738368\n"), None);
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:02:00.0"), None);
        // Missing total file.
        sysfs.write_bdf("0000:03:00.0", None, Some("1024\n"));
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:03:00.0"), None);
        // Malformed non-numeric values.
        sysfs.write_bdf("0000:04:00.0", Some("not-a-number\n"), Some("1024\n"));
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:04:00.0"), None);
        sysfs.write_bdf("0000:05:00.0", Some("34359738368\n"), Some("-5\n"));
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:05:00.0"), None);
        // Empty file.
        sysfs.write_bdf("0000:06:00.0", Some("   \n"), Some("0\n"));
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:06:00.0"), None);
        // Zero total VRAM.
        sysfs.write_bdf("0000:07:00.0", Some("0\n"), Some("0\n"));
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:07:00.0"), None);
        // Path traversal / invalid BDF rejection.
        assert_eq!(read_vram_for_bdf(&sysfs.root, "../etc"), None);
        assert_eq!(read_vram_for_bdf(&sysfs.root, "0000:c1:00.0/foo"), None);
        assert_eq!(read_vram_for_bdf(&sysfs.root, ""), None);
    }

    #[test]
    fn saturates_used_above_total_and_enforces_headroom() {
        let sysfs = TempSysfs::new();
        sysfs.write_bdf("0000:c2:00.0", Some("1073741824\n"), Some("2147483648\n"));
        let info = read_vram_for_bdf(&sysfs.root, "0000:c2:00.0").unwrap();
        assert_eq!(info.free_bytes, 0);
        assert_eq!(
            compute_vram_budget_bytes(&sysfs.root, "0000:c2:00.0", 512 << 20, 64 << 20),
            None
        );

        assert_eq!(
            compute_vram_cap_fraction(0, 20 * GIB, 10 * GIB, 32 * GIB),
            None
        );
        assert_eq!(
            compute_vram_cap_fraction(GIB, 20 * GIB, GIB, 32 * GIB),
            None
        );
        assert_eq!(compute_vram_cap_fraction(GIB, 20 * GIB, 10 * GIB, 0), None);
        // Reserved + free - headroom > total clamps cleanly to 1.0.
        assert_eq!(
            compute_vram_cap_fraction(GIB, 25 * GIB, 10 * GIB, 32 * GIB),
            Some(1.0)
        );
    }

    #[test]
    fn pci_bdf_format_and_parse() {
        let bdf = PciBdf::new(0, 0xc1, 0);
        assert_eq!(bdf.to_string(), "0000:c1:00.0");
        assert_eq!("0000:c1:00.0".parse::<PciBdf>().unwrap(), bdf);
        assert_eq!("c1:00.0".parse::<PciBdf>().unwrap(), bdf);
        assert!("0000:c1:20.0".parse::<PciBdf>().is_err());
        assert!("0000:c1:00.8".parse::<PciBdf>().is_err());
        assert!("bad".parse::<PciBdf>().is_err());
    }
}
