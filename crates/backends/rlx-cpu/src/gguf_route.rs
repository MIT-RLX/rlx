// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Which kernel a packed GGUF matmul runs on, and whether it may round its
//! activation — decided here and nowhere else.
//!
//! The kernels in [`crate::gguf_matmul`] come in two numerical kinds. The f32
//! ones (cached dequant + BLAS, or packed blocks dequantized on the fly and
//! dotted against the f32 activation) reproduce what prefill and every other
//! backend compute. The int8 ones quantize the activation per block first
//! (Q8_K / Q8_0, llama.cpp-style): faster, and off by ~1e-3 relative per
//! matmul, which compounds over a decode.
//!
//! The rule is that an int8 kernel runs only where someone asked for it.
//! Before this module the choice was spread over the dispatch and the kernels,
//! and one fallback — a decode GEMV diverted to the packed kernel because the
//! f32 dequant cache was thrashing — quietly reached the Q8_K arm. Qwen4-35B-A3B
//! on a 64 GB machine drifted from 1e-6 to 3e-2 of the transformers reference
//! within a few dozen tokens, starting at a step that depended on how full the
//! cache was.
//!
//! So now:
//!
//! * [`plan`] is a pure function of the matmul's shape, its scheme and a
//!   [`RouteInputs`] snapshot of every run-time setting that matters (cache
//!   state included), so its tests can enumerate all of them.
//! * An int8 kernel needs an [`Int8Grant`], which only this module can make.
//!   A new int8 route therefore has to be added to [`plan`] (or
//!   [`packed_activations`]), where the tests below check it against the
//!   opt-ins listed here.
//!
//! The opt-ins, all explicit:
//!
//! | route | asked for by |
//! |---|---|
//! | Q4_K decode GEMV with `n ≥ RLX_Q4K_FUSED_MIN_N` | setting `RLX_Q4K_FUSED_MIN_N` (unset by default); `RLX_Q4K_EXACT_GEMV=1` takes it back |
//! | x86 int8 GEMV for the schemes `int8_gemv` covers, Q4_K excepted | building with the `int8-gemv` feature |
//! | Q2_0 decode GEMV | always: Q2_0 checkpoints are ternary, the format exists for this kernel (documented default) |

use rlx_gguf::QK_K;
use rlx_gguf::q2_dequant::QK2_0;
use rlx_ir::quant::QuantScheme;

/// Permission for a kernel to quantize its activation. Its field is private:
/// outside this module the only way to hold one is to be handed it by
/// [`plan`] or [`packed_activations`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Int8Grant(());

/// How a kernel treats the activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activations {
    /// Kept in f32 — the result prefill and the other backends give.
    F32,
    /// Quantized per block to int8 before the dot.
    Int8(Int8Grant),
}

impl Activations {
    pub(crate) fn is_int8(self) -> bool {
        matches!(self, Activations::Int8(_))
    }
}

/// Where the matmul runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    /// Dequantize once into the process-wide f32 cache, then BLAS.
    CachedBlas,
    /// Read the packed bytes in place ([`crate::gguf_matmul`]'s fused kernels).
    Packed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub path: Path,
    pub activations: Activations,
}

/// Every run-time input [`plan`] reads. [`RouteInputs::current`] takes them
/// from the environment and the cache; tests build them by hand.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RouteInputs {
    /// `RLX_GGUF_MATMUL_LEGACY=1`: always the packed kernel.
    pub legacy: bool,
    /// Reproducible runs: one path whatever the memory budget.
    pub reproducible: bool,
    /// The f32 dequant cache is evicting slabs before they are reused.
    pub thrashing: bool,
    /// The pool has more than one thread.
    pub multi_thread: bool,
    /// `RLX_Q4K_FUSED_MIN_N`; `usize::MAX` when unset (the opt-in is off).
    pub q4k_fused_min_n: usize,
    /// `RLX_Q4K_EXACT_GEMV=1`.
    pub q4k_exact: bool,
    /// Built with the `int8-gemv` feature on x86_64.
    pub int8_gemv: bool,
    /// [`crate::q4k_simd`] runs here.
    pub q4k_simd: bool,
}

impl RouteInputs {
    pub(crate) fn current() -> Self {
        RouteInputs {
            legacy: crate::gguf_matmul::gguf_matmul_use_legacy(),
            reproducible: rlx_ir::reproducible::reproducible(),
            thrashing: crate::dequant_cache::cache_thrashing(),
            multi_thread: crate::pool::num_threads() > 1,
            q4k_fused_min_n: rlx_ir::env::var("RLX_Q4K_FUSED_MIN_N")
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            q4k_exact: rlx_ir::env::flag("RLX_Q4K_EXACT_GEMV"),
            int8_gemv: cfg!(all(feature = "int8-gemv", target_arch = "x86_64")),
            q4k_simd: crate::q4k_simd::available(),
        }
    }
}

/// Minimum `k*n` for cached dequant + BLAS (tiny tiles stay on the packed path).
const CACHED_BLAS_MIN_WEIGHT_ELEMS: usize = 32 * 32;

/// Route `C[m,n] = A[m,k] @ B^T` with `B` packed in `scheme`.
pub(crate) fn plan(m: usize, k: usize, n: usize, scheme: QuantScheme, inp: &RouteInputs) -> Plan {
    let int8 = Plan {
        path: Path::Packed,
        activations: Activations::Int8(Int8Grant(())),
    };
    // Q2_0 decode GEMV: the int8 VNNI/NEON dot beats dequant→f32→BLAS and
    // stays on the int path even for large `k*n`. The documented default.
    if m == 1 && scheme == QuantScheme::GgufQ2_0 && k.is_multiple_of(QK2_0) {
        return int8;
    }
    // Opt-in Q4_K crossover: the parallel Q8_K-dot kernel beats
    // cached-f32-BLAS (single-thread AMX) once `n` is big — ~3× at n≈128k,
    // ~tie at n≈3k, BLAS ahead below.
    if m == 1
        && scheme == QuantScheme::GgufQ4K
        && k.is_multiple_of(QK_K)
        && n >= inp.q4k_fused_min_n
        && inp.multi_thread
        && !inp.reproducible
    {
        return if inp.q4k_exact {
            Plan {
                path: Path::Packed,
                activations: Activations::F32,
            }
        } else {
            int8
        };
    }
    if scheme == QuantScheme::GgufQ4K && k.is_multiple_of(QK_K) && packed_simd_wins(m, k, n, inp) {
        return Plan {
            path: Path::Packed,
            activations: Activations::F32,
        };
    }
    if prefer_cached_blas(m, k, n, inp) {
        Plan {
            path: Path::CachedBlas,
            activations: Activations::F32,
        }
    } else {
        Plan {
            path: Path::Packed,
            activations: packed_activations(m, scheme, inp),
        }
    }
}

/// Whether [`crate::q4k_simd`] beats BLAS over cached f32 weights, which are
/// 7 times the bytes. It does once a matrix's f32 form is past the caches; and
/// a model of such matrices then never fills the dequant cache.
///
/// 12 matrices of 6144 x 6144, ms (i9-12900H with OpenBLAS; a loaded Apple
/// M-series with Accelerate, only good for the order of the two):
///
/// | rows of `x` | i9 packed | i9 cached | M packed | M cached |
/// |---|---|---|---|---|
/// | 1 | 4.6 | 28 | 19 | 36 |
/// | 8 | 13 | 41 | 65 | 92 |
/// | 32 | 38 | 67 | 223 | 87 |
/// | 128 | 142 | 191 | 850 | 157 |
///
/// 24 of 1024 x 1024: 2.1 against 1.4 at one row (i9), so small ones stay
/// cached.
fn packed_simd_wins(m: usize, k: usize, n: usize, inp: &RouteInputs) -> bool {
    const MIN_ELEMS: usize = 1 << 22;
    /// Past this Apple's matrix unit wins.
    const MAX_ROWS: usize = if cfg!(target_arch = "x86_64") {
        usize::MAX
    } else {
        8
    };
    inp.q4k_simd && !inp.reproducible && m <= MAX_ROWS && k.saturating_mul(n) >= MIN_ELEMS
}

/// Cached BLAS or the packed kernel.
///
/// A decode GEMV against a THRASHING dequant cache is the worst case for the
/// cache: the slab is evicted before it is reused, so every token
/// re-dequantizes the whole model and churns allocations, while the packed
/// kernel reads the bytes in place (Muse-Glimmer-30B UD-Q4_K_XL, ~111 GB of
/// f32 against a 15 GB budget: 43.1 s/token cached vs 0.76 s packed). The
/// same holds for `m > 1` with the row-parallel packed GEMM: both do the same
/// dequant work, only the packed one skips the cache bookkeeping. A model whose
/// f32 form fits never evicts, so this only ever moves work onto the packed
/// kernel — never onto int8 activations, which [`plan`] decides separately.
fn prefer_cached_blas(m: usize, k: usize, n: usize, inp: &RouteInputs) -> bool {
    if inp.legacy {
        return false;
    }
    // The host's memory budget must not change a reproducible run's numerics.
    if inp.reproducible {
        return true;
    }
    if inp.thrashing {
        return false;
    }
    m > 1 || k.saturating_mul(n) >= CACHED_BLAS_MIN_WEIGHT_ELEMS
}

/// Activations for a matmul that runs on the packed kernel without an opt-in
/// of its own — [`plan`]'s fallback, and what the public `gguf_matmul_bt`
/// entries (MoE experts, other backends' host fallbacks) use.
pub(crate) fn packed_activations(m: usize, scheme: QuantScheme, inp: &RouteInputs) -> Activations {
    if m == 1 && inp.int8_gemv && scheme != QuantScheme::GgufQ4K {
        Activations::Int8(Int8Grant(()))
    } else {
        Activations::F32
    }
}

/// An [`Int8Grant`] for kernel tests that measure the int8 arms directly.
#[cfg(test)]
pub(crate) fn int8_for_tests() -> Activations {
    Activations::Int8(Int8Grant(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHEMES: &[QuantScheme] = &[
        QuantScheme::GgufQ4K,
        QuantScheme::GgufQ5K,
        QuantScheme::GgufQ6K,
        QuantScheme::GgufQ8_0,
        QuantScheme::GgufQ4_0,
        QuantScheme::GgufIQ4XS,
        QuantScheme::GgufIQ3XXS,
        QuantScheme::GgufIQ2XXS,
        QuantScheme::GgufQ2_0,
    ];

    /// Every combination of the run-time state nobody opts in with: cache
    /// thrashing or not, reproducible or not, legacy or not, one thread or many.
    fn ambient_states() -> impl Iterator<Item = RouteInputs> {
        (0..32u8).map(|b| RouteInputs {
            legacy: b & 1 != 0,
            reproducible: b & 2 != 0,
            thrashing: b & 4 != 0,
            multi_thread: b & 8 != 0,
            q4k_fused_min_n: usize::MAX,
            q4k_exact: false,
            int8_gemv: false,
            q4k_simd: b & 16 != 0,
        })
    }

    fn shapes() -> impl Iterator<Item = (usize, usize, usize)> {
        [1usize, 4].into_iter().flat_map(|m| {
            [(256usize, 64usize), (2048, 512), (4096, 248_320)].map(|(k, n)| (m, k, n))
        })
    }

    /// Nothing opted in: whatever the cache, thread count or mode, only the
    /// documented Q2_0 decode GEMV may round its activation.
    #[test]
    fn without_an_opt_in_only_q2_0_decode_rounds_activations() {
        for inp in ambient_states() {
            for &scheme in SCHEMES {
                for (m, k, n) in shapes() {
                    let p = plan(m, k, n, scheme, &inp);
                    let allowed = m == 1 && scheme == QuantScheme::GgufQ2_0;
                    assert!(
                        !p.activations.is_int8() || allowed,
                        "{scheme:?} m={m} k={k} n={n} {inp:?} → {p:?}: int8 activations nobody asked for"
                    );
                }
            }
        }
    }

    /// The Qwen4-35B-A3B regression: a thrashing cache moves Q4_K decode onto
    /// the packed kernel, and the packed kernel must then stay f32.
    #[test]
    fn a_thrashing_cache_moves_q4k_decode_to_packed_f32() {
        let inp = RouteInputs {
            legacy: false,
            reproducible: false,
            thrashing: true,
            multi_thread: true,
            q4k_fused_min_n: usize::MAX,
            q4k_exact: false,
            int8_gemv: false,
            q4k_simd: false,
        };
        assert_eq!(
            plan(1, 2048, 512, QuantScheme::GgufQ4K, &inp),
            Plan {
                path: Path::Packed,
                activations: Activations::F32
            }
        );
    }

    /// Each opt-in turns on exactly its own route.
    #[test]
    fn opt_ins_reach_only_their_own_routes() {
        for base in ambient_states() {
            // RLX_Q4K_FUSED_MIN_N: Q4_K decode at or past the crossover only.
            let inp = RouteInputs {
                q4k_fused_min_n: 4096,
                ..base
            };
            for &scheme in SCHEMES {
                for (m, k, n) in shapes() {
                    let int8 = plan(m, k, n, scheme, &inp).activations.is_int8();
                    let crossover = scheme == QuantScheme::GgufQ4K
                        && m == 1
                        && n >= 4096
                        && inp.multi_thread
                        && !inp.reproducible;
                    let q2_0 = scheme == QuantScheme::GgufQ2_0 && m == 1;
                    assert_eq!(int8, crossover || q2_0, "{scheme:?} m={m} n={n} {inp:?}");
                }
            }
            // ... and RLX_Q4K_EXACT_GEMV takes it back.
            let exact = RouteInputs {
                q4k_exact: true,
                ..inp
            };
            assert!(
                !plan(1, 4096, 248_320, QuantScheme::GgufQ4K, &exact)
                    .activations
                    .is_int8()
            );

            // int8-gemv: packed decode only, never Q4_K, never cached BLAS.
            let inp = RouteInputs {
                int8_gemv: true,
                ..base
            };
            for &scheme in SCHEMES {
                for (m, k, n) in shapes() {
                    let p = plan(m, k, n, scheme, &inp);
                    if p.activations.is_int8() {
                        assert_eq!(p.path, Path::Packed);
                        assert_eq!(m, 1);
                        assert_ne!(scheme, QuantScheme::GgufQ4K, "{inp:?}");
                    }
                }
            }
        }
    }

    /// Large Q4_K matrices stay packed, in f32, whatever the cache holds;
    /// small ones, other schemes and reproducible runs keep the cache.
    #[test]
    fn large_q4k_matrices_never_reach_the_cache() {
        for inp in ambient_states().filter(|i| !i.legacy && !i.thrashing) {
            let path = |k, n, scheme| plan(1, k, n, scheme, &inp).path;
            let packed = inp.q4k_simd && !inp.reproducible;
            let q4k = QuantScheme::GgufQ4K;
            assert_eq!(path(4096, 4096, q4k) == Path::Packed, packed, "{inp:?}");
            assert_eq!(path(1024, 1024, q4k), Path::CachedBlas);
            assert_eq!(path(4096, 4096, QuantScheme::GgufQ6K), Path::CachedBlas);
            assert!(!plan(1, 4096, 4096, q4k, &inp).activations.is_int8());
        }
    }

    #[test]
    fn cached_blas_always_keeps_f32_activations() {
        for inp in ambient_states() {
            for &scheme in SCHEMES {
                for (m, k, n) in shapes() {
                    let p = plan(m, k, n, scheme, &inp);
                    if p.path == Path::CachedBlas {
                        assert_eq!(p.activations, Activations::F32);
                    }
                }
            }
        }
    }
}
