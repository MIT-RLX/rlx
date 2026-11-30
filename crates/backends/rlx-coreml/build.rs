// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Build script for `rlx-coreml`.
//!
//! Compiles the focused CoreML protobuf schema (`proto/coreml.proto`) into
//! Rust types via prost-build. `protoc` is supplied by the
//! `protoc-bin-vendored` crate — no system install required. (CoreML itself
//! is reached through objc2, in `src/ffi.rs`: nothing to compile here.)

fn main() {
    // --- protobuf -> Rust -------------------------------------------------
    let protoc = protoc_bin_vendored::protoc_bin_path()
        .expect("protoc-bin-vendored: no binary for this target");
    // SAFETY: single-threaded build script; the path is absolute.
    unsafe {
        std::env::set_var("PROTOC", protoc);
    }
    // Ordered maps: prost encodes a HashMap field in its (per-process random)
    // iteration order, so the same model serialised to different bytes in
    // every process and the compiled-model cache, keyed by those bytes,
    // never hit.
    prost_build::Config::new()
        .btree_map(["."])
        .compile_protos(&["proto/coreml.proto"], &["proto"])
        .expect("prost-build: compile_protos failed");
    println!("cargo:rerun-if-changed=proto/coreml.proto");
}
