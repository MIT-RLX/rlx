# rlx-imreg

dipy's volume registration reproduced **bit-for-bit**, in pure Rust.

`mne.transforms.compute_volume_registration` runs dipy 1.12's `affine_registration`
(centre of mass, then translation, rigid and affine fits that maximise Parzen-window
mutual information with SciPy's L-BFGS-B over a Gaussian scale space) and its
`SymmetricDiffeomorphicRegistration` (cross-correlation metric). This crate is that
pipeline, translated from dipy's Cython and the SciPy 1.18.1 `ndimage` C it calls, and
matched against the compiled extensions both ship for macOS arm64 (the rounding was
read off their disassembly where the source leaves it open: which products clang fuses,
where `NI_Correlate1D`'s vectorised taps stop, which sums are pairwise or compensated).

| module | dipy / SciPy |
|---|---|
| `ndimage::gaussian_filter` | `scipy.ndimage.gaussian_filter` (`mode="reflect"`), `f32` and `f64` |
| `imaffine::affine_registration` | `dipy.align.affine_registration` (pipeline of `Step`s) |
| `metric::MiMetric`, `parzen` | `MutualInformationMetric`, `ParzenJointHistogram` |
| `imwarp::Sdr` | `SymmetricDiffeomorphicRegistration` + `CCMetric` → `DiffeomorphicMap` |
| `vfields` | `dipy.align.vector_fields` (resample, gradient, compose, invert, warp) |
| `crosscorr` | `dipy.align.crosscorr` |

Volumes are C-ordered `[nslices][nrows][ncols]` flat slices with a `Shape`; affines are
`[[f64; 4]; 4]`. A singular grid-to-world affine (where dipy raises `LinAlgError`) is
`Err(Error::Singular(..))`.

```rust
use rlx_imreg::imaffine::{affine_registration, Step, Volume};
use rlx_imreg::imwarp::Sdr;

let pipeline = [Step::CenterOfMass, Step::Translation, Step::Rigid, Step::Affine];
let (affine, moved) = affine_registration(&moving, &stat, &pipeline, None, 32,
                                          &[100, 100, 10], &[3.0, 1.0, 0.0], &[4, 2, 1])?;
let sdr = Sdr { sigma_diff: 2.0, radius: 4, level_iters: vec![10, 10, 5] };
let map = sdr.optimize(&stat.data, stat.shape, &moved, stat.shape, &stat.affine, &stat.affine)?;
```

The per-voxel loops (resampling, gradients, field composition and inversion, the
cross-correlation step, the Gaussian lines) run on rayon. Each output voxel is computed
alone and every reduction keeps dipy's voxel order, so threads change nothing but the
time. The Parzen histograms are sums, so they split by histogram row instead: every bin
is its own chain, each row's chains run on one thread over that row's voxels in voxel
order, and the one chain that spans everything (`total_sum`) runs alongside them. The
gradient pass leaves out voxels whose image gradient is exactly zero — a brain's
background, which would otherwise serialise one row — since `fma(−v, ±0, acc)` is `acc`
for every chain (they start at +0 and never reach −0). MNE's TT_N27 → MNI152
registration went from ~127 s to ~50 s on a busy 14-core M4 Pro, bit-identical; what
remains is mostly `total_sum` (one serial chain) and the already-parallel resampling.

Two builds are reproduced, chosen by `rlx_libm::platform` (the switch the other rlx ports
use): the macOS arm64 wheels by default on macOS — clang-contracted, Accelerate's BLAS,
Apple's libm — and the Linux x86-64 wheels on Linux, in wasm, or after
`use_linux_reference()`: SSE2 builds with no FMA anywhere, glibc's `exp` / `log` /
`sincos`, numpy's OpenBLAS 0.3.34 and SciPy's bundled 0.3.31 (whose `dtrtrs` threads even
a 2-column solve, which decides how its `dgemm` kernel accumulates). That makes the Linux
results specific to the reference machine's thread count, `rlx_linux_ref::openblas::
REFERENCE_THREADS` (20, msi): the same wheel on another core count rounds its affine
registration differently.

`tests/parity.rs` (macOS arm64) and `tests/parity_linux.rs` (any host) check every stage
against vectors from dipy 1.12.1 / SciPy 1.18.1 generated on each platform
(`tools/gen_vectors.py`; the Linux set on msi) — the same nine cases, in
`tests/common/cases.rs`.
## License

MIT OR Apache-2.0.
