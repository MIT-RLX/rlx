// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Whether rocSOLVER, which hipSOLVER and hipBLAS's LU call, has kernels for
//! this GPU.
//!
//! A library that loads and answers every query may still hold no code for the
//! device, and then its first launch is a SIGSEGV inside HIP, not an error:
//! Ubuntu's rocSOLVER 7.1 on a Radeon 780M (gfx1103). Its bundles are
//! compressed, so the names in the file do not tell. HIP does: loading one of
//! them as a module fails cleanly where nothing in it fits.

use std::sync::OnceLock;

use crate::device::rocm_context;
use crate::hip::HipModule;

/// `hipErrorInvalidImage` and `hipErrorNoBinaryForGpu`: what loading a bundle
/// without code for the device returns.
const NO_CODE: [i32; 2] = [200, 209];

/// False only where HIP says the loaded rocSOLVER has no code for this device.
/// Ask once the library that links it is loaded.
pub(crate) fn runs_here() -> bool {
    static RUNS: OnceLock<bool> = OnceLock::new();
    if let Some(&runs) = RUNS.get() {
        return runs;
    }
    let (Some(ctx), Some(bundle)) = (rocm_context(), mapped_bundle("librocsolver.so")) else {
        return true;
    };
    *RUNS.get_or_init(|| {
        let rt = &ctx.runtime;
        let mut module: HipModule = std::ptr::null_mut();
        let status = unsafe { (rt.hip_module_load_data)(&mut module, bundle as *const _) };
        if status.ok().is_ok() {
            unsafe {
                let _ = (rt.hip_module_unload)(module);
            }
        }
        let runs = !NO_CODE.contains(&status.0);
        if !runs {
            eprintln!(
                "rlx-rocm: rocSOLVER has no kernels for this GPU, so dense solves and \
                 eigendecompositions run on the host. A rocSOLVER built for it, or \
                 HSA_OVERRIDE_GFX_VERSION naming one it has (11.0.0 on gfx1103), changes that."
            );
        }
        runs
    })
}

/// Address of the first code bundle in the mapped library whose file name
/// starts with `name`.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn mapped_bundle(name: &str) -> Option<usize> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let (base, path) = maps.lines().find_map(|l| {
        // start-end perms offset dev inode path
        let path = &l[l.find('/')?..];
        let mut f = l.split_ascii_whitespace();
        let (range, offset) = (f.next()?, f.nth(1)?);
        let named = path.rsplit('/').next()?.starts_with(name);
        let first = usize::from_str_radix(offset, 16) == Ok(0);
        let base = usize::from_str_radix(range.split('-').next()?, 16).ok()?;
        (named && first).then_some((base, path))
    })?;
    Some(base + fatbin_address(path)?)
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn mapped_bundle(_name: &str) -> Option<usize> {
    None
}

/// `sh_addr` of the `.hip_fatbin` section of a little-endian ELF64 file.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn fatbin_address(path: &str) -> Option<usize> {
    use std::os::unix::fs::FileExt;

    let file = std::fs::File::open(path).ok()?;
    let read = |at: u64, n: usize| -> Option<Vec<u8>> {
        let mut bytes = vec![0; n];
        file.read_exact_at(&mut bytes, at).ok()?;
        Some(bytes)
    };
    let uint = |b: &[u8], at: usize, n: usize| -> Option<u64> {
        let mut le = [0; 8];
        le[..n].copy_from_slice(b.get(at..at + n)?);
        Some(u64::from_le_bytes(le))
    };
    let head = read(0, 64)?;
    // 64-bit, little-endian.
    if head[..6] != *b"\x7fELF\x02\x01" {
        return None;
    }
    let table = uint(&head, 0x28, 8)?;
    let (size, count) = (uint(&head, 0x3a, 2)?, uint(&head, 0x3c, 2)?);
    let names = uint(&head, 0x3e, 2)?;
    let section = |i: u64| read(table + i * size, 64);
    let strings = section(names)?;
    let strings = read(uint(&strings, 0x18, 8)?, uint(&strings, 0x20, 8)? as usize)?;
    (0..count).find_map(|i| {
        let s = section(i)?;
        let name = strings.get(uint(&s, 0, 4)? as usize..)?;
        name.starts_with(b".hip_fatbin\0")
            .then(|| uint(&s, 0x10, 8).map(|a| a as usize))?
    })
}

#[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
mod tests {
    use super::*;

    #[test]
    fn what_holds_no_bundle_has_none() {
        assert_eq!(mapped_bundle("libno-such-library.so"), None);
        // Mapped, and an ELF file, but not HIP's.
        assert_eq!(mapped_bundle("libc.so"), None);
        let exe = std::env::current_exe().unwrap();
        assert_eq!(fatbin_address(exe.to_str().unwrap()), None);
    }
}
