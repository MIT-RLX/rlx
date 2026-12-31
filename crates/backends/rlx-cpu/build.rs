// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Whether `configure` linked a vendor BLAS.
static BLAS_LINKED: AtomicBool = AtomicBool::new(false);

fn link_a_blas() {
    println!("cargo:rustc-cfg=rlx_cpu_blas");
    BLAS_LINKED.store(true, Relaxed);
}

fn main() {
    configure();
    // Without a BLAS the GEMM runs the `gemm` crate's blocked kernels. `blas`
    // turns `portable-gemm` on for the hosts where none is found; with one
    // linked nothing changes. A wasm build keeps its own simd128 kernel
    // (`wasm_gemm`) unless it asked for `pure-rust`.
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_blocked_gemm)");
    if !BLAS_LINKED.load(Relaxed)
        && std::env::var_os("CARGO_FEATURE_PORTABLE_GEMM").is_some()
        && (std::env::var("CARGO_CFG_TARGET_FAMILY").as_deref() != Ok("wasm")
            || std::env::var_os("CARGO_FEATURE_PURE_RUST").is_some())
    {
        println!("cargo:rustc-cfg=rlx_cpu_blocked_gemm");
    }
}

fn configure() {
    // `rlx_cpu_blas` is set by THIS script exactly when a real BLAS is linked,
    // and gates the FFI + BLAS code paths in src/blas.rs / src/gguf_matmul.rs.
    // When unset the kernels use the portable SIMD/scalar gemm. Declaring it
    // keeps `#[cfg(rlx_cpu_blas)]` free of unexpected-cfg warnings even on the
    // targets where we deliberately don't set it (aarch64 Linux, wasm).
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_blas)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_blas_accelerate)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_sparse_lu)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_blas_openblas)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_blas_mkl)");

    // Apple AMX / SME matrix-coprocessor fast paths (see Cargo.toml). Each
    // `amx-*` cargo feature lights the matching `rlx_cpu_amx_*` cfg — but ONLY
    // on `target_vendor = "apple"`, since the underlying hardware (AMX / SME)
    // exists nowhere else. Enabling the feature on a non-Apple target compiles
    // cleanly and the path is simply never taken (the cfg stays unset). Runtime
    // sysctl probes gate the actual dispatch on top of these compile cfgs.
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_amx_bnns)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_amx_dense)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_amx_sme)");
    {
        let is_apple = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default() == "apple";
        for (feat, cfg) in [
            ("CARGO_FEATURE_AMX_BNNS", "rlx_cpu_amx_bnns"),
            ("CARGO_FEATURE_AMX_DENSE", "rlx_cpu_amx_dense"),
            ("CARGO_FEATURE_AMX_SME", "rlx_cpu_amx_sme"),
        ] {
            println!("cargo:rerun-if-env-changed={feat}");
            if is_apple && std::env::var_os(feat).is_some() {
                println!("cargo:rustc-cfg={cfg}");
            }
        }
    }

    // The `blas` feature is the top-level switch; `--no-default-features`
    // (or a target with no BLAS) falls back to the portable gemm.
    // `portable`: the arithmetic of the wasm build on every target, so a run
    // rounds the same on macOS, Linux and in the browser. aarch64 leaves its
    // NEON kernels (`rlx_cpu_neon` unset) for the arms wasm takes, x86-64
    // its AVX kernels and thresholds (`rlx_cpu_x86` unset), and no
    // vendor BLAS is linked (its blocking order is the vendor's).
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_neon)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_portable)");
    println!("cargo:rustc-check-cfg=cfg(rlx_cpu_x86)");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_PORTABLE");
    let portable = std::env::var_os("CARGO_FEATURE_PORTABLE").is_some();
    if portable {
        println!("cargo:rustc-cfg=rlx_cpu_portable");
    } else if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
        println!("cargo:rustc-cfg=rlx_cpu_neon");
    } else if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        // likewise x86-64's AVX kernels and its own thresholds
        println!("cargo:rustc-cfg=rlx_cpu_x86");
    }
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_BLAS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_PURE_RUST");
    // `pure-rust` wins over `blas` (features unify additively, so it must be
    // the one that switches the native library off): no Accelerate /
    // OpenBLAS / MKL, the portable gemm instead.
    if std::env::var_os("CARGO_FEATURE_BLAS").is_none()
        || std::env::var_os("CARGO_FEATURE_PURE_RUST").is_some()
        || portable
    {
        return;
    }

    let target_vendor = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    // Cross-compiling wasm from macOS still reports host `cfg(target_os = "macos")`
    // in build.rs; no native BLAS there.
    if target_arch == "wasm32" {
        return;
    }

    // Every Apple platform (macOS, iOS, tvOS, watchOS, visionOS): the
    // Accelerate framework provides cblas_sgemm and the LAPACK symbols, and
    // routes GEMM through the AMX coprocessor on Apple Silicon — the fastest
    // CPU matmul path on every Apple device. Accelerate ships on all of them.
    if target_vendor == "apple" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
        link_a_blas();
        println!("cargo:rustc-cfg=rlx_cpu_blas_accelerate");
        // Accelerate's sparse LU (`sparse_lu`, macOS 15.5+) through a C shim:
        // its API is overloaded inlines
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            build_sparse_lu_shim();
        }
        return;
    }

    // Windows / Linux. `CARGO_FEATURE_BLAS_MKL` redirects the link from
    // OpenBLAS to Intel MKL (mkl_rt) — same `cblas_sgemm` ABI, but the MKL
    // dispatcher picks AVX-512 / VNNI kernels at runtime. `mkl_rt` is the
    // single-DLL "smart" router. Honours `MKL_ROOT` for non-system installs.
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_BLAS_MKL");
    if std::env::var_os("CARGO_FEATURE_BLAS_MKL").is_some() {
        println!("cargo:rerun-if-env-changed=MKL_ROOT");
        if let Ok(root) = std::env::var("MKL_ROOT") {
            println!("cargo:rustc-link-search=native={root}/lib/intel64");
            println!("cargo:rustc-link-search=native={root}/lib");
            println!("cargo:rustc-link-search=native={root}/redist/intel64");
        }
        println!("cargo:rustc-link-lib=mkl_rt");
        link_a_blas();
        println!("cargo:rustc-cfg=rlx_cpu_blas_mkl");
        return;
    }

    // BLAS/LAPACK link (non-Apple). rlx-cpu needs BOTH a CBLAS interface
    // (`cblas_sgemm`) AND LAPACK (`dgesv` / `dsyevd` / …); OpenBLAS ships both
    // in a single library and is the auto-detected default. Resolution order:
    //   1. `RLX_BLAS_LINK` — escape hatch for ANY other provider that supplies
    //      cblas + LAPACK (BLIS + LAPACK, ATLAS, a vendored/tuned build) or to
    //      link a BLAS for a CROSS build. Space-separated library names, e.g.
    //      `RLX_BLAS_LINK="blis lapack"`; searched in `RLX_BLAS_SEARCH` /
    //      `OPENBLAS_LIB_DIR` then the system paths. The caller asserts the set
    //      provides both interfaces. Only the umbrella `rlx_cpu_blas` cfg is
    //      set (not the OpenBLAS sub-cfg, unless the spec names openblas), so no vendor-specific thread-control
    //      symbol is referenced — the alt BLAS self-manages threads.
    //   2. `OPENBLAS_LIB_DIR` / `OPENBLAS_DIR` pins.
    //   3. Auto-probe for a distro OpenBLAS on a NATIVE build.
    // If NONE is found the crate still WORKS with no BLAS linked: matmul uses
    // the auto-vectorized portable gemm and the linalg ops (Cholesky / eigh /
    // QR / SVD / logdet / pinv / solve_triangular) use the dependency-free
    // pure-Rust fallbacks in `blas.rs`. A tuned BLAS is only faster, never
    // required. (Note: the reference `libblas3` is NOT a valid target — it has
    // no CBLAS or LAPACK — which is why detection is OpenBLAS-specific.)
    println!("cargo:rerun-if-env-changed=OPENBLAS_DIR");
    println!("cargo:rerun-if-env-changed=OPENBLAS_LIB_DIR");
    println!("cargo:rerun-if-env-changed=RLX_BLAS_LINK");
    println!("cargo:rerun-if-env-changed=RLX_BLAS_SEARCH");

    // (1) Explicit escape hatch. `rustc-link-lib` / `-search` both propagate to
    // downstream binaries, so BLIS/ATLAS/etc. resolve at the final link.
    if let Some(spec) = std::env::var("RLX_BLAS_LINK")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
        for dir in [
            std::env::var("RLX_BLAS_SEARCH").ok(),
            std::env::var("OPENBLAS_LIB_DIR").ok(),
        ]
        .into_iter()
        .flatten()
        {
            println!("cargo:rustc-link-search=native={dir}");
        }
        for name in spec.split_whitespace() {
            println!("cargo:rustc-link-lib={name}");
        }
        link_a_blas(); // generic cblas+lapack ABI
        // A spec naming OpenBLAS itself (`openblas`, `static=openblas`, …), e.g. a static
        // link for a cross build, is OpenBLAS: enable its thread control, or its pthread
        // pool (all cores by default) runs under Rayon's. Measured on a Raspberry Pi CM4
        // (Whisper-small encoder): 29.5 s oversubscribed, 20.9 s with OpenBLAS at 1 thread.
        let is_openblas = |name: &str| {
            let lib = name.rsplit('=').next().unwrap_or(name);
            lib == "openblas" || lib.starts_with("openblasp") || lib.starts_with("openblas64")
        };
        if spec.split_whitespace().any(is_openblas) {
            println!("cargo:rustc-cfg=rlx_cpu_blas_openblas");
        }
        return;
    }

    let openblas_lib_dir = std::env::var("OPENBLAS_LIB_DIR").ok();
    let openblas_dir = std::env::var("OPENBLAS_DIR").ok();
    let pinned = openblas_lib_dir.is_some() || openblas_dir.is_some();
    // (3) Auto-probe on a NATIVE non-x86_64 Linux build (aarch64 Pi / Ampere /
    // Graviton). Cross-compiling must not pick up the host's OpenBLAS (wrong
    // arch → link error, worse than the fallback) — use `RLX_BLAS_LINK` or
    // `OPENBLAS_LIB_DIR` for cross. The Debian multiarch dir isn't derivable
    // from `target_arch` (32-bit Pi is arch `arm`, dir `arm-linux-gnueabihf`),
    // so `openblas_search_dirs` enumerates them plus the `openblas-*` variant
    // subdirs Debian installs the real library into.
    let host = std::env::var("HOST").unwrap_or_default();
    let target = std::env::var("TARGET").unwrap_or_default();
    let native = !host.is_empty() && host == target;
    let probed_lib_dir = if !pinned && target_os == "linux" && native {
        openblas_search_dirs()
            .into_iter()
            .find(|d| std::path::Path::new(&format!("{d}/libopenblas.so")).exists())
    } else {
        None
    };
    if let Some(dir) = &probed_lib_dir {
        println!("cargo:rustc-link-search=native={dir}");
    } else if target_os != "windows" && !pinned && !openblas_links_by_default(native) {
        // Nothing found and the linker can't resolve it either. x86_64 Linux
        // used to skip this check and emit a bare `-lopenblas` regardless,
        // which turned "no OpenBLAS installed" into a hard link error on the
        // one target where it is most likely to be missing — a container, a
        // minimal distro, a cross build — while every other target degraded
        // to the portable gemm. A missing *optional* dependency should never
        // fail the build.
        println!(
            "cargo:warning=rlx-cpu: no OpenBLAS for {target_arch}-{target_os}; using the \
             pure-Rust fallback (correct but slower — install libopenblas-dev, or set \
             RLX_BLAS_LINK=\"<libs>\" / OPENBLAS_LIB_DIR to link a tuned BLAS)"
        );
        return; // leave rlx_cpu_blas unset → pure-Rust fallback
    }
    // Windows x86_64: only link when an import lib is findable. Fresh VMs
    // and CI images often lack OpenBLAS; LNK1181 is worse than the portable
    // gemm fallback. Official OpenBLAS MSVC zips ship `libopenblas.lib`
    // (not `openblas.lib`).
    let win_lib = if target_os == "windows" {
        match find_windows_openblas_lib(openblas_lib_dir.as_deref(), openblas_dir.as_deref()) {
            Some(hit) => Some(hit),
            None if pinned => None, // user pinned a dir; still try generic link below
            None => {
                println!(
                    "cargo:warning=rlx-cpu: openblas.lib/libopenblas.lib not found; using the \
                     portable SIMD gemm (set OPENBLAS_LIB_DIR or install OpenBLAS under \
                     C:\\OpenBLAS)"
                );
                return;
            }
        }
    } else {
        None
    };

    if let Some((lib_dir, link_name)) = win_lib {
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib={link_name}");
    } else if let Some(dir) = openblas_lib_dir {
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=openblas");
    } else if let Some(root) = openblas_dir {
        println!("cargo:rustc-link-search=native={root}/lib");
        println!("cargo:rustc-link-lib=openblas");
    } else {
        println!("cargo:rustc-link-lib=openblas");
    }
    link_a_blas();
    println!("cargo:rustc-cfg=rlx_cpu_blas_openblas");
}

/// Ask the C compiler whether `-lopenblas` resolves from the linker's DEFAULT
/// search path.
///
/// Insurance against a false negative from `openblas_search_dirs`, which
/// enumerates the Debian/Ubuntu layout and so misses Fedora/RHEL's `/usr/lib64`,
/// a Nix/Homebrew prefix, or anything added via `ld.so.conf`. Getting this
/// wrong is silent and expensive in both directions: claim it is absent and a
/// host with a tuned BLAS quietly drops to the portable gemm, claim it is
/// present and the final link fails. Asking the linker is the only answer that
/// is actually about the machine being built for.
///
/// Only meaningful on a native build — for a cross build `cc` is the host
/// compiler and would answer about the wrong target, so this returns false and
/// the caller falls back (`RLX_BLAS_LINK` / `OPENBLAS_LIB_DIR` are the
/// documented cross escape hatches).
fn openblas_links_by_default(native: bool) -> bool {
    if !native {
        return false;
    }
    let Ok(out_dir) = std::env::var("OUT_DIR") else {
        return false;
    };
    let src = std::path::Path::new(&out_dir).join("openblas_probe.c");
    if std::fs::write(&src, "int main(void){return 0;}").is_err() {
        return false;
    }
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    println!("cargo:rerun-if-env-changed=CC");
    let probe = std::process::Command::new(cc)
        .arg(&src)
        .arg("-lopenblas")
        .arg("-o")
        .arg(std::path::Path::new(&out_dir).join("openblas_probe"))
        .output();
    matches!(probe, Ok(o) if o.status.success())
}

/// Library dirs to probe for a distro OpenBLAS on Linux, most-generic first.
/// Enumerates the Debian/Ubuntu multiarch dirs (the triple isn't derivable
/// from `target_arch` — 32-bit Pi is arch `arm`, dir `arm-linux-gnueabihf`),
/// plus the `openblas-{pthread,openmp,serial}` variant subdirs Debian installs
/// the real `libopenblas.so*` into.
fn openblas_search_dirs() -> Vec<String> {
    // `lib64` covers the Fedora/RHEL/SUSE layout, on x86_64 and aarch64 alike.
    let mut base = vec![
        "/usr/lib".to_string(),
        "/usr/local/lib".to_string(),
        "/usr/lib64".to_string(),
        "/usr/local/lib64".to_string(),
    ];
    if let Ok(rd) = std::fs::read_dir("/usr/lib") {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.contains("-linux-"))
            {
                base.push(p.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = Vec::with_capacity(base.len() * 4);
    for d in base {
        for variant in [
            "",
            "/openblas-pthread",
            "/openblas-openmp",
            "/openblas-serial",
        ] {
            out.push(format!("{d}{variant}"));
        }
    }
    out
}

/// `(lib_dir, rustc_link_lib_name)` for a Windows OpenBLAS install.
fn find_windows_openblas_lib(
    openblas_lib_dir: Option<&str>,
    openblas_dir: Option<&str>,
) -> Option<(String, &'static str)> {
    use std::path::PathBuf;
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = openblas_lib_dir {
        dirs.push(PathBuf::from(dir));
    }
    if let Some(root) = openblas_dir {
        dirs.push(PathBuf::from(root).join("lib"));
    }
    if let Ok(lib) = std::env::var("LIB") {
        dirs.extend(lib.split(';').filter(|s| !s.is_empty()).map(PathBuf::from));
    }
    for cand in [
        r"C:\OpenBLAS\lib",
        r"C:\openblas\lib",
        r"C:\vcpkg\installed\x64-windows\lib",
        r"C:\Program Files\OpenBLAS\lib",
    ] {
        dirs.push(PathBuf::from(cand));
    }
    for d in dirs {
        // Prefer the official MSVC zip name, then the bare `openblas.lib`.
        if d.join("libopenblas.lib").is_file() {
            return Some((d.to_string_lossy().into_owned(), "libopenblas"));
        }
        if d.join("openblas.lib").is_file() {
            return Some((d.to_string_lossy().into_owned(), "openblas"));
        }
    }
    None
}

/// `csrc/sparse_lu.c` into a static library (the compiler `$CC`, else
/// `clang`); on success `rlx_cpu_sparse_lu` for `src/sparse_lu.rs`
fn build_sparse_lu_shim() {
    println!("cargo:rerun-if-changed=csrc/sparse_lu.c");
    println!("cargo:rerun-if-env-changed=CC");
    let out = std::env::var("OUT_DIR").unwrap();
    let cc = std::env::var("CC").unwrap_or_else(|_| "clang".into());
    let obj = format!("{out}/rlx_sparse_lu.o");
    let ok = std::process::Command::new(&cc)
        .args([
            "-O2",
            "-Wno-unguarded-availability-new",
            "-c",
            "csrc/sparse_lu.c",
            "-o",
            &obj,
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
        && std::process::Command::new("ar")
            .args(["crs", &format!("{out}/librlx_sparse_lu.a"), &obj])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
    if ok {
        println!("cargo:rustc-link-search=native={out}");
        println!("cargo:rustc-link-lib=static=rlx_sparse_lu");
        println!("cargo:rustc-cfg=rlx_cpu_sparse_lu");
    } else {
        println!(
            "cargo:warning=rlx-cpu: the sparse LU shim did not build ({cc}); `sparse_lu` is off"
        );
    }
}
