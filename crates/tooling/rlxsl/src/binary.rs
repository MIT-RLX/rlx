// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! **Binary elementwise op manifest** — one definition per [`BinaryOp`], many
//! backends. Sibling of the unary-activation manifest in the crate root: the
//! standalone `binary` kernel historically re-expressed the same per-op scalar
//! math by hand in WGSL, CUDA C, MSL, GLSL and OpenCL-C, and they had *drifted*:
//!
//! * **Pow.** The CPU oracle is Rust `f32::powf`, which returns a signed result
//!   for a negative base with an integer exponent (`(-2)³ = -8`) and `NaN` only
//!   for a negative base with a genuinely fractional exponent. CUDA `powf` and
//!   OpenCL `pow` already match that. WGSL/GLSL/MSL `pow` is `exp(b·log(a))`,
//!   which is `NaN` for *any* negative base — so bare `pow(a,b)` there was wrong
//!   (e.g. `x³` on signed x in VITS/GELU). Only rlx-vulkan had the fix; wgpu and
//!   Metal shipped the bug. This manifest emits the native primitive where it is
//!   correct and the sign-corrected form where it is not.
//! * **Bitwise / shift width.** The CPU oracle casts through `i64`; CUDA matched
//!   (`long long`) but oneAPI/wgpu/Vulkan used 32-bit. This manifest uses 64-bit
//!   where the language has it (CUDA/OpenCL/MSL) and 32-bit on WGSL/GLSL, which
//!   have no 64-bit integer — the one unavoidable narrowing, and it only bites
//!   values that don't fit in `i32`.
//!
//! [`eval_binary`] is the interpreter oracle (checked against the CPU backend in
//! `rlx-runtime`), and the per-language [`Lang`] emitters render the same op set.

use crate::Lang;
use rlx_ir::op::BinaryOp;

/// Evaluate `op(a, b)` with the semantics the CPU backend defines (Rust
/// `powf`/`%`/`atan2`, `i64` bitwise) — the oracle the emitted kernels target.
pub fn eval_binary(op: BinaryOp, a: f32, b: f32) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        BinaryOp::Max => a.max(b),
        BinaryOp::Min => a.min(b),
        BinaryOp::Pow => a.powf(b),
        BinaryOp::Mod => a % b, // Rust `%` == C `fmod` (sign of dividend)
        BinaryOp::BitAnd => ((a as i64) & (b as i64)) as f32,
        BinaryOp::BitOr => ((a as i64) | (b as i64)) as f32,
        BinaryOp::BitXor => ((a as i64) ^ (b as i64)) as f32,
        BinaryOp::Shl => ((a as i64) << (b as i64)) as f32,
        BinaryOp::Shr => ((a as i64) >> (b as i64)) as f32,
        BinaryOp::Atan2 => a.atan2(b),
    }
}

// ── Per-language spellings ───────────────────────────────────────────────────

/// The widest signed integer the language has, for bitwise/shift reinterpret.
/// CUDA/OpenCL/MSL get 64-bit (matches the CPU oracle); WGSL/GLSL have only 32.
fn int_cast(e: &str, lang: Lang) -> String {
    match lang {
        Lang::Cuda => format!("(long long)({e})"),
        Lang::OpenCl => format!("(long)({e})"),
        Lang::Msl => format!("long({e})"),
        Lang::Wgsl => format!("i32({e})"),
        Lang::Glsl => format!("int({e})"),
    }
}

/// Cast an integer expression back to `float`.
fn float_cast(e: &str, lang: Lang) -> String {
    match lang {
        Lang::Cuda | Lang::OpenCl => format!("(float)({e})"),
        Lang::Msl => format!("float({e})"),
        Lang::Wgsl => format!("f32({e})"),
        Lang::Glsl => format!("float({e})"),
    }
}

/// The shift-amount operand. WGSL requires an unsigned RHS for `<<`/`>>`.
fn shift_amt(e: &str, lang: Lang) -> String {
    match lang {
        Lang::Wgsl => format!("u32({e})"),
        _ => int_cast(e, lang),
    }
}

fn fmax_name(lang: Lang) -> &'static str {
    match lang {
        Lang::Cuda => "fmaxf",
        Lang::Msl | Lang::OpenCl => "fmax",
        Lang::Wgsl | Lang::Glsl => "max",
    }
}
fn fmin_name(lang: Lang) -> &'static str {
    match lang {
        Lang::Cuda => "fminf",
        Lang::Msl | Lang::OpenCl => "fmin",
        Lang::Wgsl | Lang::Glsl => "min",
    }
}
fn atan2_name(lang: Lang) -> &'static str {
    match lang {
        Lang::Cuda => "atan2f",
        Lang::Glsl => "atan", // GLSL's 2-arg `atan` is atan2
        Lang::Wgsl | Lang::Msl | Lang::OpenCl => "atan2",
    }
}

/// `fmod(a, b)` — C `fmod` semantics (sign of dividend, == Rust `%`).
fn mod_expr(lang: Lang) -> String {
    match lang {
        Lang::Cuda => "fmodf(a, b)".to_string(),
        Lang::Msl | Lang::OpenCl => "fmod(a, b)".to_string(),
        // No `fmod` builtin; see `WGSL_FMOD` / `GLSL_FMOD`.
        Lang::Wgsl | Lang::Glsl => "rlx_fmod(a, b)".to_string(),
    }
}

/// `a / b` as the CPU oracle's IEEE divide: WGSL and GLSL call the
/// correctly-rounded helper ([`crate::exact`]'s `rlx_div_rn`; GLSL's twin is
/// [`GLSL_DIV_RN`]).
fn div_expr(lang: Lang) -> (Vec<String>, String) {
    match lang {
        Lang::Wgsl | Lang::Glsl => (Vec::new(), "rlx_div_rn(a, b)".to_string()),
        _ => (Vec::new(), "a / b".to_string()),
    }
}

/// Exact `fmod` for WGSL, which has none. `a - b * trunc(a / b)` is wrong
/// once the quotient outgrows 24 bits — `-42166.227 % 0.000107623026` came out
/// `3.0e-3` against the oracle's `-9.6e-5`, sign and all. This is C's
/// shift-subtract: take off the largest `|b|·2^k` not above the remainder
/// until it is below `|b|`. `t` is `|b|`'s mantissa under the remainder's
/// exponent field, halved if that overshoots — no `frexp`/`ldexp`, which
/// naga's GLSL frontend lacks. Each `t ≤ x < 2t`, so every subtraction is
/// exact (Sterbenz), and the loop runs at most once per binade (≤ 277).
/// NaN, infinite and zero operands are found from the bits: under MoltenVK a
/// float test like `!(y > 0.0)` let `2 % NaN` through as `2`. An infinite
/// divisor needs no case: the loop never runs and `a` comes back. The NaN is
/// built from a runtime value: a constant NaN is a shader-creation error in
/// Chrome (Tint), though naga accepts it.
const WGSL_FMOD: &str = "\
fn rlx_fmod(a: f32, b: f32) -> f32 {
    let y = abs(b);
    var x = abs(a);
    let ua = bitcast<u32>(x);
    let ub = bitcast<u32>(y);
    if (ua >= 0x7f800000u || ub > 0x7f800000u || ub == 0u) { return bitcast<f32>((ua & 0u) | 0x7fc00000u); }
    for (var i = 0u; i < 280u && x >= y; i++) {
        var t = bitcast<f32>((bitcast<u32>(y) & 0x007fffffu) | (bitcast<u32>(x) & 0x7f800000u));
        if (t > x) { t = t * 0.5; }
        x = x - t;
    }
    return select(x, -x, (bitcast<u32>(a) & 0x80000000u) != 0u);
}
";

/// [`WGSL_FMOD`] in GLSL, declared ahead of `rlx_binary_apply` (GLSL needs a
/// function defined before its first call).
const GLSL_FMOD: &str = "\
float rlx_fmod(float a, float b) {
    float y = abs(b);
    float x = abs(a);
    uint ua = floatBitsToUint(x);
    uint ub = floatBitsToUint(y);
    if (ua >= 0x7f800000u || ub > 0x7f800000u || ub == 0u) { return uintBitsToFloat(0x7fc00000u); }
    for (uint i = 0u; i < 280u && x >= y; i++) {
        float t = uintBitsToFloat((floatBitsToUint(y) & 0x007fffffu) | (floatBitsToUint(x) & 0x7f800000u));
        if (t > x) { t = t * 0.5; }
        x = x - t;
    }
    return (floatBitsToUint(a) & 0x80000000u) != 0u ? -x : x;
}
";

/// WGSL's `rlx_div_rn` (`src/wgsl/numeric_helpers.wgsl`) in GLSL: divide
/// the significands, one correction step, then the midpoint test. The step
/// alone — what GLSL ran before — rounds its correction first, so near a
/// midpoint it kept the first quotient's rounding: `1 / 1.9999999` came out
/// `0.5` on Vulkan where the IEEE quotient is `0.50000006`. `frexp` is
/// spelled from the bits (a subnormal scaled by 2^64 first) and nothing is
/// `precise`-qualified: naga's GLSL front end accepts neither, and both
/// operands are finite and nonzero here.
const GLSL_DIV_RN: &str = "\
float rlx_frexp(float v, out int e) {
    float s = v;
    int bias = 126;
    if ((floatBitsToUint(v) & 0x7f800000u) == 0u) {
        s = v * 18446744073709551616.0;
        bias = 190;
    }
    uint u = floatBitsToUint(s);
    e = int((u >> 23) & 0xffu) - bias;
    return uintBitsToFloat((u & 0x807fffffu) | 0x3f000000u);
}
float rlx_div_rn(float a, float b) {
    float q0 = a / b;
    uint bq = floatBitsToUint(q0) & 0x7fffffffu;
    if (bq == 0u || bq >= 0x7f800000u) { return q0; }
    int ea;
    int eb;
    float x = rlx_frexp(a, ea);
    float y = rlx_frexp(b, eb);
    float q = x / y;
    float c = q + fma(-y, q, x) / y;
    float r = fma(-y, c, x);
    if (r != 0.0) {
        bool up = (r > 0.0) == (y > 0.0);
        uint cb = floatBitsToUint(c);
        uint nb = (up == (c > 0.0)) ? cb + 1u : cb - 1u;
        float n = uintBitsToFloat(nb);
        float t = fma(-y, (n - c) * 0.5, r);
        if ((t != 0.0 && ((t > 0.0) == (y > 0.0)) == up) || (t == 0.0 && (nb & 1u) == 0u)) { c = n; }
    }
    int e = ea - eb;
    if (e < -100) { return ldexp(c, e + 64) * 5.421010862427522e-20; }
    return ldexp(c, e);
}
";

/// `pow(a, b)` matching Rust `f32::powf`. CUDA/OpenCL have a native primitive
/// with the right negative-base semantics; WGSL/MSL/GLSL `pow` is `NaN` for a
/// negative base, so emit the sign-corrected form (`(stmts, "_pw")`).
fn pow_expr(lang: Lang) -> (Vec<String>, String) {
    match lang {
        Lang::Cuda => (Vec::new(), "powf(a, b)".to_string()),
        Lang::OpenCl => (Vec::new(), "pow(a, b)".to_string()),
        Lang::Wgsl => (
            vec![
                "var _pw: f32;".to_string(),
                "let _rb = round(b);".to_string(),
                "if (a >= 0.0 || abs(b - _rb) >= 1e-4) { _pw = pow(a, b); }".to_string(),
                "else { let _pm = pow(abs(a), _rb); _pw = select(_pm, -_pm, (i32(_rb) & 1) != 0); }"
                    .to_string(),
            ],
            "_pw".to_string(),
        ),
        // MSL / GLSL: same algorithm with C-family syntax + ternary.
        Lang::Msl | Lang::Glsl => (
            vec![
                "float _pw;".to_string(),
                "float _rb = round(b);".to_string(),
                "if (a >= 0.0 || abs(b - _rb) >= 1e-4) { _pw = pow(a, b); }".to_string(),
                "else { float _pm = pow(abs(a), _rb); _pw = ((int(_rb) & 1) != 0) ? -_pm : _pm; }"
                    .to_string(),
            ],
            "_pw".to_string(),
        ),
    }
}

/// The scalar math for `op` in `lang` as `(statements, expr)` — the building
/// block for the `rlx_binary_apply` switch. `statements` are `let`/`float`
/// temporaries (only Pow needs them, on WGSL/MSL/GLSL); `expr` is the value.
pub fn emit_binary(op: BinaryOp, lang: Lang) -> (Vec<String>, String) {
    let simple = |e: String| (Vec::new(), e);
    let bit = |sym: &str| {
        float_cast(
            &format!("{} {sym} {}", int_cast("a", lang), int_cast("b", lang)),
            lang,
        )
    };
    match op {
        BinaryOp::Add => simple("a + b".to_string()),
        BinaryOp::Sub => simple("a - b".to_string()),
        BinaryOp::Mul => simple("a * b".to_string()),
        BinaryOp::Div => div_expr(lang),
        BinaryOp::Max => simple(format!("{}(a, b)", fmax_name(lang))),
        BinaryOp::Min => simple(format!("{}(a, b)", fmin_name(lang))),
        BinaryOp::Pow => pow_expr(lang),
        BinaryOp::Mod => simple(mod_expr(lang)),
        BinaryOp::BitAnd => simple(bit("&")),
        BinaryOp::BitOr => simple(bit("|")),
        BinaryOp::BitXor => simple(bit("^")),
        BinaryOp::Shl => simple(float_cast(
            &format!("{} << {}", int_cast("a", lang), shift_amt("b", lang)),
            lang,
        )),
        BinaryOp::Shr => simple(float_cast(
            &format!("{} >> {}", int_cast("a", lang), shift_amt("b", lang)),
            lang,
        )),
        BinaryOp::Atan2 => simple(format!("{}(a, b)", atan2_name(lang))),
    }
}

// ── Emitters ─────────────────────────────────────────────────────────────────

/// Shared body of the `*_binary_module` emitters: a `switch (op)` over every
/// [`BinaryOp`] in opcode order, each `case` returning the op's value.
fn binary_switch(lang: Lang, signature: &str, default_close: &str) -> String {
    let mut s = String::from(
        "// @generated by rlxsl::binary — do not edit by hand.\n\
         // Binary-op math is defined once in rlxsl::binary::emit_binary.\n",
    );
    s.push_str(signature);
    for op in BinaryOp::ALL {
        let id = op.opcode();
        let (stmts, expr) = emit_binary(op, lang);
        let pre = if stmts.is_empty() {
            String::new()
        } else {
            format!("{} ", stmts.join(" "))
        };
        s.push_str(&format!(
            "        case {id}u: {{ {pre}return {expr}; }} // {op:?}\n"
        ));
    }
    s.push_str(default_close);
    s
}

/// WGSL `rlx_binary_apply(op, a, b)` — single source for wgpu's `binary` kernel.
pub fn wgsl_binary_module() -> String {
    let switch = binary_switch(
        Lang::Wgsl,
        "fn rlx_binary_apply(op: u32, a: f32, b: f32) -> f32 {\n    switch op {\n",
        "        default: { return 0.0; }\n    }\n}\n",
    );
    format!("{switch}{WGSL_FMOD}")
}

/// CUDA `__device__` binary dispatch generated from the manifest.
pub fn cuda_binary_module() -> String {
    binary_switch(
        Lang::Cuda,
        "__device__ __forceinline__ float rlx_binary_apply(unsigned int op, float a, float b) {\n    switch (op) {\n",
        "        default: return 0.0f;\n    }\n}\n",
    )
}

/// MSL binary dispatch generated from the manifest.
pub fn msl_binary_module() -> String {
    binary_switch(
        Lang::Msl,
        "inline float rlx_binary_apply(uint op, float a, float b) {\n    switch (op) {\n",
        "        default: return 0.0f;\n    }\n}\n",
    )
}

/// The GLSL `rlx_div_rn` (and its `rlx_frexp`) on its own, for shaders that
/// divide outside the binary dispatch — rlx-vulkan's low-precision codec.
pub fn glsl_div_rn() -> &'static str {
    GLSL_DIV_RN
}

/// GLSL (native Vulkan) binary dispatch generated from the manifest.
pub fn glsl_binary_module() -> String {
    let switch = binary_switch(
        Lang::Glsl,
        "float rlx_binary_apply(uint op, float a, float b) {\n    switch (op) {\n",
        "        default: return 0.0;\n    }\n}\n",
    );
    format!("{GLSL_FMOD}{GLSL_DIV_RN}{switch}")
}

/// OpenCL-C (Intel oneAPI) binary dispatch generated from the manifest.
pub fn opencl_binary_module() -> String {
    binary_switch(
        Lang::OpenCl,
        "inline float rlx_binary_apply(uint op, float a, float b) {\n    switch (op) {\n",
        "        default: return 0.0f;\n    }\n}\n",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent Rust reference (the CPU-backend semantics), restated so the
    /// interpreter is checked against something other than itself.
    fn reference(op: BinaryOp, a: f32, b: f32) -> f32 {
        match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            BinaryOp::Max => a.max(b),
            BinaryOp::Min => a.min(b),
            BinaryOp::Pow => a.powf(b),
            BinaryOp::Mod => a % b,
            BinaryOp::BitAnd => ((a as i64) & (b as i64)) as f32,
            BinaryOp::BitOr => ((a as i64) | (b as i64)) as f32,
            BinaryOp::BitXor => ((a as i64) ^ (b as i64)) as f32,
            BinaryOp::Shl => ((a as i64) << (b as i64)) as f32,
            BinaryOp::Shr => ((a as i64) >> (b as i64)) as f32,
            BinaryOp::Atan2 => a.atan2(b),
        }
    }

    #[test]
    fn eval_matches_reference_including_negative_base_pow() {
        // Operand ranges chosen per op so the *oracle itself* is well-defined:
        // shifts need a non-negative, < 63 amount (Rust panics otherwise, as
        // would the CPU backend); the arithmetic ops span sign and fraction.
        let arith = [-3.0f32, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0, 4.0];
        let ints = [-8.0f32, -3.0, -1.0, 0.0, 1.0, 3.0, 7.0, 255.0];
        let shifts = [0.0f32, 1.0, 2.0, 3.0, 5.0, 8.0];
        for &op in &BinaryOp::ALL {
            let (avs, bvs): (&[f32], &[f32]) = match op {
                BinaryOp::Shl | BinaryOp::Shr => (&ints, &shifts),
                BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => (&ints, &ints),
                _ => (&arith, &arith),
            };
            for &a in avs {
                for &b in bvs {
                    let got = eval_binary(op, a, b);
                    let want = reference(op, a, b);
                    if got.is_nan() {
                        assert!(want.is_nan(), "{op:?}({a},{b}): eval NaN but ref {want}");
                    } else {
                        let err = (got - want).abs() / want.abs().max(1.0);
                        assert!(err < 1e-6, "{op:?}({a},{b}): eval={got} ref={want}");
                    }
                }
            }
        }
        // The headline drift: negative base, integer exponent stays signed/real.
        assert_eq!(eval_binary(BinaryOp::Pow, -2.0, 2.0), 4.0);
        assert_eq!(eval_binary(BinaryOp::Pow, -2.0, 3.0), -8.0);
        assert!(eval_binary(BinaryOp::Pow, -2.0, 2.5).is_nan());
    }

    #[test]
    fn every_language_emits_all_ops() {
        for lang in [Lang::Wgsl, Lang::Cuda, Lang::Msl, Lang::Glsl, Lang::OpenCl] {
            let m = match lang {
                Lang::Wgsl => wgsl_binary_module(),
                Lang::Cuda => cuda_binary_module(),
                Lang::Msl => msl_binary_module(),
                Lang::Glsl => glsl_binary_module(),
                Lang::OpenCl => opencl_binary_module(),
            };
            assert_eq!(
                m.matches("case ").count(),
                BinaryOp::ALL.len(),
                "{lang:?} case count"
            );
            assert!(m.contains("rlx_binary_apply") && m.contains("default"));
        }
        // Native pow where correct; sign-corrected form where `pow` NaNs.
        assert!(cuda_binary_module().contains("powf(a, b)"));
        assert!(opencl_binary_module().contains("pow(a, b)"));
        assert!(wgsl_binary_module().contains("select(_pm, -_pm"));
        assert!(msl_binary_module().contains("? -_pm : _pm"));
        // 64-bit bitwise where available; 32-bit only on WGSL/GLSL.
        assert!(cuda_binary_module().contains("(long long)"));
        assert!(opencl_binary_module().contains("(long)"));
        assert!(wgsl_binary_module().contains("i32(a)"));
    }
}
