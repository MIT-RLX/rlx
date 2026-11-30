// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Chip / Neural Engine introspection. On Apple platforms these probe
// `sysctl`; everywhere else they report "no ANE".

/// Identity of the host SoC and OS, plus whether a Neural Engine is
/// present. Returned by [`chip_info`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChipInfo {
    /// CPU brand string, e.g. `"Apple M4 Pro"`.
    pub brand: String,
    /// Hardware model id, e.g. `"Mac16,11"`.
    pub model: String,
    /// OS version, e.g. `"26.4.1"`.
    pub os_version: String,
    /// Whether a Neural Engine is available for CoreML to target.
    pub ane: bool,
}

#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
mod sys {
    use std::ffi::{CStr, c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    /// The `sysctl` value `name` as a string (empty when there is none).
    pub fn string(name: &CStr) -> String {
        let mut buf = vec![0u8; 256];
        let mut len = buf.len();
        // SAFETY: `buf` is `len` bytes; the kernel writes at most that.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return String::new();
        }
        buf.truncate(len.min(buf.len()));
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        buf.truncate(end);
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// The `sysctl` integer `name`, if it has one.
    pub fn int(name: &CStr) -> Option<c_int> {
        let mut v: c_int = 0;
        let mut len = size_of::<c_int>();
        // SAFETY: `v` is `len` bytes.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut v).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(v)
    }

    pub fn os_version() -> String {
        let v = objc2_foundation::NSProcessInfo::processInfo().operatingSystemVersion();
        format!("{}.{}.{}", v.majorVersion, v.minorVersion, v.patchVersion)
    }
}

/// Whether the CoreML backend can run on this host at all.
///
/// True on Apple platforms with a Neural Engine present. Note that even
/// when this is `false` for the ANE specifically, CoreML can still run on
/// CPU/GPU — see [`ane_available`] for the narrower ANE check.
pub fn is_available() -> bool {
    cfg!(all(target_vendor = "apple", not(target_os = "watchos")))
}

/// Whether a Neural Engine is present and targetable by CoreML.
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
pub fn ane_available() -> bool {
    match sys::int(c"hw.optional.neuralengine") {
        Some(has) => has != 0,
        // macOS 26 / Darwin 25 stopped reporting that sysctl on some SKUs;
        // fall back to the CPU brand string (every Apple-silicon SoC ships
        // an ANE).
        None => sys::string(c"machdep.cpu.brand_string").contains("Apple"),
    }
}

/// Whether a Neural Engine is present and targetable by CoreML.
#[cfg(not(all(target_vendor = "apple", not(target_os = "watchos"))))]
pub fn ane_available() -> bool {
    false
}

/// Probe the host SoC, OS, and ANE presence.
#[cfg(all(target_vendor = "apple", not(target_os = "watchos")))]
pub fn chip_info() -> ChipInfo {
    ChipInfo {
        brand: sys::string(c"machdep.cpu.brand_string"),
        model: sys::string(c"hw.model"),
        os_version: sys::os_version(),
        ane: ane_available(),
    }
}

/// Probe the host SoC, OS, and ANE presence.
#[cfg(not(all(target_vendor = "apple", not(target_os = "watchos"))))]
pub fn chip_info() -> ChipInfo {
    ChipInfo {
        brand: "unknown".into(),
        model: "unknown".into(),
        os_version: "unknown".into(),
        ane: false,
    }
}
