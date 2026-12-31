// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compile the GLSL compute shaders under `shaders/*.comp` to SPIR-V at
//! build time using `naga` (pure Rust). The resulting `.spv` blobs are
//! written to `OUT_DIR` and a generated `shaders_generated.rs` embeds them
//! via `include_bytes!`. No external toolchain (glslang / shaderc / Vulkan
//! SDK) is required, and there is no runtime shader compilation.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let shader_dir = Path::new(&manifest_dir).join("shaders");
    let out_dir = std::env::var("OUT_DIR").unwrap();

    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=shaders/arena_f32.inc");
    println!("cargo:rerun-if-changed=shaders/arena_u32.inc");
    println!("cargo:rerun-if-changed=shaders/lowp_codec.inc");
    println!("cargo:rerun-if-changed=build.rs");

    let mut entries: Vec<String> = Vec::new(); // shader names (sorted)

    let mut files: Vec<_> = fs::read_dir(&shader_dir)
        .unwrap_or_else(|e| panic!("rlx-vulkan: cannot read {}: {e}", shader_dir.display()))
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "comp").unwrap_or(false))
        .collect();
    files.sort();

    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let src = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("rlx-vulkan: read {}: {e}", path.display()));

        let words = compile_glsl_to_spirv(&name, &src, &shader_dir);

        // Write SPIR-V words as little-endian bytes.
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let spv_path = Path::new(&out_dir).join(format!("{name}.spv"));
        fs::write(&spv_path, &bytes)
            .unwrap_or_else(|e| panic!("rlx-vulkan: write {}: {e}", spv_path.display()));
        entries.push(name);
    }

    // The `unary` kernel is assembled, not auto-discovered: its activation
    // dispatch (`rlx_activation_apply`, op 0..28) is @generated from the shared
    // rlxsl manifest using Vulkan's gelu-first opcode ids, inserted right after
    // `#version 450` (before the arena include), then compiled like any other
    // shader. `templates/unary_main.comp` (a subdir, so the loop above skips it)
    // owns the plumbing + cast selectors.
    {
        println!("cargo:rerun-if-changed=shaders/templates/unary_main.comp");
        let main_src = fs::read_to_string(shader_dir.join("templates/unary_main.comp"))
            .expect("rlx-vulkan: read shaders/templates/unary_main.comp");
        let activation = rlxsl::glsl_activation_module(rlxsl::OpcodeScheme::GeluFirst);
        let combined = main_src.replacen(
            "#version 450\n",
            &format!("#version 450\n{activation}\n"),
            1,
        );
        let words = compile_glsl_to_spirv("unary", &combined, &shader_dir);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(Path::new(&out_dir).join("unary.spv"), &bytes)
            .expect("rlx-vulkan: write unary.spv");
        entries.push("unary".to_string());
    }

    // `matmul_rows` (few-row matmul with a bias + activation epilogue) takes
    // the forward activation dispatch the same way `unary` does.
    {
        println!("cargo:rerun-if-changed=shaders/templates/matmul_rows_main.comp");
        let main_src = fs::read_to_string(shader_dir.join("templates/matmul_rows_main.comp"))
            .expect("rlx-vulkan: read shaders/templates/matmul_rows_main.comp");
        let activation = rlxsl::glsl_activation_module(rlxsl::OpcodeScheme::GeluFirst);
        let combined = main_src.replacen(
            "#version 450\n",
            &format!("#version 450\n{activation}\n"),
            1,
        );
        let words = compile_glsl_to_spirv("matmul_rows", &combined, &shader_dir);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(Path::new(&out_dir).join("matmul_rows.spv"), &bytes)
            .expect("rlx-vulkan: write matmul_rows.spv");
        entries.push("matmul_rows".to_string());
    }

    // Same assembly for the activation-backward kernel: `rlx_activation_backward`
    // (op 0..17, always relu-first) is auto-differentiated from the forward
    // manifest and prepended to `templates/activation_backward_main.comp`.
    {
        println!("cargo:rerun-if-changed=shaders/templates/activation_backward_main.comp");
        let main_src =
            fs::read_to_string(shader_dir.join("templates/activation_backward_main.comp"))
                .expect("rlx-vulkan: read shaders/templates/activation_backward_main.comp");
        let bwd = rlxsl::glsl_activation_backward_module();
        let combined = main_src.replacen("#version 450\n", &format!("#version 450\n{bwd}\n"), 1);
        let words = compile_glsl_to_spirv("activation_backward", &combined, &shader_dir);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(Path::new(&out_dir).join("activation_backward.spv"), &bytes)
            .expect("rlx-vulkan: write activation_backward.spv");
        entries.push("activation_backward".to_string());
    }

    // Same assembly for the standalone `binary` kernel: `rlx_binary_apply`
    // (op 0..13) is @generated from the shared rlxsl manifest and prepended to
    // `templates/binary_main.comp` (which the auto-discovery loop skips).
    {
        println!("cargo:rerun-if-changed=shaders/templates/binary_main.comp");
        let main_src = fs::read_to_string(shader_dir.join("templates/binary_main.comp"))
            .expect("rlx-vulkan: read shaders/templates/binary_main.comp");
        let bin = rlxsl::binary::glsl_binary_module();
        let combined = main_src.replacen("#version 450\n", &format!("#version 450\n{bin}\n"), 1);
        let words = compile_glsl_to_spirv("binary", &combined, &shader_dir);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(Path::new(&out_dir).join("binary.spv"), &bytes)
            .expect("rlx-vulkan: write binary.spv");
        entries.push("binary".to_string());
    }

    // Same assembly for the standalone `compare` kernel: `rlx_compare_apply`
    // (op 0..5) is @generated from the shared rlxsl manifest and prepended to
    // `templates/compare_main.comp` (which the auto-discovery loop skips).
    {
        println!("cargo:rerun-if-changed=shaders/templates/compare_main.comp");
        let main_src = fs::read_to_string(shader_dir.join("templates/compare_main.comp"))
            .expect("rlx-vulkan: read shaders/templates/compare_main.comp");
        let cmp = rlxsl::compare::glsl_compare_module();
        let combined = main_src.replacen("#version 450\n", &format!("#version 450\n{cmp}\n"), 1);
        let words = compile_glsl_to_spirv("compare", &combined, &shader_dir);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(Path::new(&out_dir).join("compare.spv"), &bytes)
            .expect("rlx-vulkan: write compare.spv");
        entries.push("compare".to_string());
    }

    // Double-single: the fast-math-guarded `rlxsl::dw` GLSL library goes in
    // at the template's marker, after the push constants `dw_zero()` reads.
    {
        println!("cargo:rerun-if-changed=shaders/templates/double_single_main.comp");
        let main_src = fs::read_to_string(shader_dir.join("templates/double_single_main.comp"))
            .expect("rlx-vulkan: read shaders/templates/double_single_main.comp");
        let combined =
            main_src.replacen("// @DW_PRELUDE\n", &rlxsl::dw::glsl_fast_math_guarded(), 1);
        let words = compile_glsl_to_spirv("double_single", &combined, &shader_dir);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in &words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(Path::new(&out_dir).join("double_single.spv"), &bytes)
            .expect("rlx-vulkan: write double_single.spv");
        entries.push("double_single".to_string());
    }

    // Pre-compiled SPIR-V kernels under `shaders/precompiled/*.spv` — kernels
    // naga can't build from GLSL (cooperative matrix / f16). The `.comp` source
    // lives beside each `.spv` for reference, but the committed `.spv` is the
    // build input (no glslang/SDK needed here). Copy into OUT_DIR so they embed
    // with the same `include_bytes!` pattern as the naga-compiled kernels.
    let precompiled_dir = shader_dir.join("precompiled");
    if precompiled_dir.is_dir() {
        let mut spvs: Vec<_> = fs::read_dir(&precompiled_dir)
            .unwrap_or_else(|e| {
                panic!("rlx-vulkan: cannot read {}: {e}", precompiled_dir.display())
            })
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().map(|x| x == "spv").unwrap_or(false))
            .collect();
        spvs.sort();
        for path in &spvs {
            println!("cargo:rerun-if-changed={}", path.display());
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            let bytes = fs::read(path)
                .unwrap_or_else(|e| panic!("rlx-vulkan: read {}: {e}", path.display()));
            let spv_path = Path::new(&out_dir).join(format!("{name}.spv"));
            fs::write(&spv_path, &bytes)
                .unwrap_or_else(|e| panic!("rlx-vulkan: write {}: {e}", spv_path.display()));
            entries.push(name);
        }
    }

    // Emit the registry source. Reference the `.spv` blobs RELATIVE to OUT_DIR
    // (resolved by `env!("OUT_DIR")` at the crate's compile time) rather than
    // baking absolute paths — so the embed survives a moved/relocated target
    // dir (e.g. a Docker volume mounted at a different path).
    let mut out_src = String::new();
    out_src.push_str("// @generated by build.rs — GLSL→SPIR-V compute kernels.\n");
    out_src.push_str("/// (kernel name, SPIR-V byte blob) for every shader under `shaders/`.\n");
    out_src.push_str("pub static SHADER_BLOBS: &[(&str, &[u8])] = &[\n");
    for name in &entries {
        writeln!(
            out_src,
            "    ({name:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.spv\"))),"
        )
        .unwrap();
    }
    out_src.push_str("];\n");
    let gen_path = Path::new(&out_dir).join("shaders_generated.rs");
    fs::write(&gen_path, out_src).unwrap();
}

fn compile_glsl_to_spirv(name: &str, src: &str, shader_dir: &Path) -> Vec<u32> {
    use naga::ShaderStage;
    use naga::back::spv;
    use naga::front::glsl::{Frontend, Options};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    // Packed-byte / GGUF kernels need the uint+i8 arena helpers (not float-only).
    let u32_arena = name.starts_with("dequant")
        || name.starts_with("quantize")
        || name.starts_with("scaled_grouped")
        // General low-precision codec kernels: packed code / scale bytes.
        || name.starts_with("scaled_lowp")
        || name.starts_with("q_matmul")
        || name.starts_with("q_conv")
        // Packed-bf16 matmul: reads the weight as u32 words (unpacks bf16→f32).
        || name == "matmul_bf16"
        // Fused gathers: reads its u32 parameter block from the arena.
        || name == "gather_fused"
        // Mapped FFT: reads its u32 offset maps from the arena.
        || name == "fft_mapped";
    let inc_name = if u32_arena {
        "arena_u32.inc"
    } else {
        "arena_f32.inc"
    };
    let mut inc = fs::read_to_string(shader_dir.join(inc_name))
        .unwrap_or_else(|e| panic!("rlx-vulkan: read {inc_name}: {e}"));
    // The low-precision codec is shared by four entry points, and each entry
    // point is its own SPIR-V module here — so it is injected rather than
    // copied, for the same reason `arena_*.inc` is.
    if name.starts_with("scaled_lowp") {
        let codec = fs::read_to_string(shader_dir.join("lowp_codec.inc"))
            .unwrap_or_else(|e| panic!("rlx-vulkan: read lowp_codec.inc: {e}"));
        inc.push('\n');
        inc.push_str(rlxsl::binary::glsl_div_rn());
        inc.push_str(&codec);
    }
    let src = inject_arena_include(src, &inc);

    let options = Options::from(ShaderStage::Compute);
    let mut module = Frontend::default()
        .parse(&options, &src)
        .unwrap_or_else(|e| panic!("rlx-vulkan: GLSL parse error in {name}.comp: {e:?}"));
    workgroup_barriers(&mut module);

    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("rlx-vulkan: validation error in {name}.comp: {e:?}"));

    // GLSL leaves `shared` variables undefined at entry, and every kernel here
    // writes them before it reads them. naga's default (WebGPU's rule) stores
    // zero to each at the top of every workgroup, which drivers expand into one
    // store per element: RADV took minutes to compile `attention_tiled`.
    let spv_opts = spv::Options {
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        ..Default::default()
    };
    let pipe_opts = spv::PipelineOptions {
        shader_stage: ShaderStage::Compute,
        entry_point: "main".to_string(),
    };
    spv::write_vec(&module, &info, &spv_opts, Some(&pipe_opts))
        .unwrap_or_else(|e| panic!("rlx-vulkan: SPIR-V emit error in {name}.comp: {e:?}"))
}

/// GLSL `barrier()` synchronizes the whole workgroup. naga's GLSL front end
/// parses it as a barrier with *every* flag, sub-group included, and its
/// SPIR-V writer then takes a sub-group flag to mean a sub-group *execution*
/// scope: each 32-wide warp waited only for itself before reading shared
/// tiles the other warps were still writing. NVIDIA schedules warps
/// independently, so `scaled_lowp_matmul` read half-written tiles from row
/// 8 on (cosine 0.87 against the CPU on an RTX 3080 Ti); MoltenVK happened
/// to keep them in step. Dropping the sub-group flag leaves the workgroup
/// execution scope `barrier()` means, with workgroup and storage memory.
fn workgroup_barriers(module: &mut naga::Module) {
    fn block(b: &mut naga::Block) {
        use naga::{Barrier, Statement};
        for s in b.iter_mut() {
            match s {
                Statement::ControlBarrier(flags) if flags.contains(Barrier::WORK_GROUP) => {
                    flags.remove(Barrier::SUB_GROUP);
                }
                Statement::Block(inner) => block(inner),
                Statement::If { accept, reject, .. } => {
                    block(accept);
                    block(reject);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        block(&mut c.body);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    block(body);
                    block(continuing);
                }
                _ => {}
            }
        }
    }
    for (_, f) in module.functions.iter_mut() {
        block(&mut f.body);
    }
    for ep in &mut module.entry_points {
        block(&mut ep.function.body);
    }
}

/// Insert dual-buffer arena helpers immediately after `#version 450`.
fn inject_arena_include(src: &str, inc: &str) -> String {
    const VER: &str = "#version 450";
    if let Some(rest) = src.strip_prefix(VER) {
        format!("{VER}\n{inc}{rest}")
    } else {
        format!("{VER}\n{inc}\n{src}")
    }
}
