// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Platform gating (`rlx_metal_host`, `rlx_mps_graph_host`) + AOT `.metallib`
//! compilation for `src/dequant_gguf.msl` (with macOS 27.2+ cryptex fallback).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cryptex_metal_compiler() -> Option<PathBuf> {
    let cryptex_mnt = Path::new("/var/run/com.apple.security.cryptexd/mnt");
    let entries = fs::read_dir(cryptex_mnt).ok()?;
    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with("com.apple.MobileAsset.MetalToolchain-")
        {
            let candidate = entry.path().join("Metal.xctoolchain/usr/bin/metal");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn compile_metal_aot(src: &Path, out: &Path) -> bool {
    let src_s = src.to_str().unwrap_or_default();
    let out_s = out.to_str().unwrap_or_default();
    if Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-O2", src_s, "-o", out_s])
        .status()
        .ok()
        .is_some_and(|s| s.success())
        && out.is_file()
    {
        return true;
    }
    if let Some(metal_bin) = find_cryptex_metal_compiler() {
        return Command::new(metal_bin)
            .args(["-O2", src_s, "-o", out_s])
            .status()
            .ok()
            .is_some_and(|s| s.success())
            && out.is_file();
    }
    false
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(rlx_metal_host)");
    println!("cargo::rustc-check-cfg=cfg(rlx_mps_graph_host)");
    println!("cargo::rustc-check-cfg=cfg(has_aot_dequant_metallib)");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_vendor = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let metal_host = target_vendor == "apple" && target_os != "watchos";
    if metal_host {
        println!("cargo:rustc-cfg=rlx_metal_host");
    }
    if metal_host && !(target_os == "tvos" && target_env == "sim") {
        println!("cargo:rustc-cfg=rlx_mps_graph_host");
    }

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/dequant_gguf.msl");

    if metal_host && target_os == "macos" {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        let manifest_dir =
            PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let msl_path = manifest_dir.join("src/dequant_gguf.msl");
        let raw_msl = fs::read_to_string(&msl_path).expect("read src/dequant_gguf.msl");
        let standalone_src = out_dir.join("dequant_gguf_aot.metal");
        let metallib_out = out_dir.join("dequant_gguf.metallib");
        let full = format!("#include <metal_stdlib>\nusing namespace metal;\n{raw_msl}\n");
        fs::write(&standalone_src, full).expect("write dequant_gguf_aot.metal");

        if compile_metal_aot(&standalone_src, &metallib_out) {
            println!("cargo:rustc-cfg=has_aot_dequant_metallib");
        } else {
            println!(
                "cargo:warning=rlx-metal: AOT metal compile failed; falling back to runtime MSL"
            );
        }
    }
}
