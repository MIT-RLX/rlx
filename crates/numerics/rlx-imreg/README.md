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
time: MNE's TT_N27 → MNI152 registration takes ~64 s instead of ~127 s, with an identical
result. The Parzen histogram passes stay serial (they are memory-bound; parallelising
them measured no faster).

`tests/parity.rs` checks each stage against vectors from dipy 1.12.1 / SciPy 1.18.1
(`tools/gen_vectors.py`); it runs on macOS arm64, the platform those vectors come from.
