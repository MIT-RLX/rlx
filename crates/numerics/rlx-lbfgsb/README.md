# rlx-lbfgsb

`scipy.optimize.minimize(method="L-BFGS-B")` reproduced **bit-for-bit**, in pure Rust.

SciPy 1.15 replaced the Fortran L-BFGS-B with a C translation (`scipy/optimize/src/lbfgsb.c`)
driven by `_minimize_lbfgsb`. This crate is that code, operation for operation. Parity rests
on three things:

* **the same arithmetic**: clang builds the C with `-ffp-contract=on`, which fuses only a
  product written inside one source expression (`x + a*b`, the left of two products). Those
  sites, and only those, are `mul_add`;
* **the same BLAS / LAPACK**: SciPy calls Accelerate's `ddot`, `daxpy`, `dnrm2`, `dscal`,
  `dpotrf`, `dtrtrs`, whose rounding is the vendor's (`rlx_cpu::scipy_blas`). Accelerate's
  `ddot` even sums differently by the 16-byte alignment of its second vector, so the work
  array keeps SciPy's offsets;
* **the same platform**: the arithmetic and BLAS above are the macOS arm64 wheel's. Under
  `rlx_libm::platform::use_linux_reference()` (and on Linux / wasm) the Linux x86-64
  wheel's instead: no FMA (an SSE2 build) and its bundled OpenBLAS 0.3.31 Haswell kernels
  (`rlx-linux-ref`), including the threaded `dtrtrs` `formk` calls (split over the reference
  machine's 20 threads — immaterial up to `maxcor = 11`, where `formk`'s triangles stay
  below the 12 rows at which the split changes the rounding);
* **the same control flow**: `setulb`'s reverse-communication tasks, the driver's
  `maxiter` / `maxfun` stops and `ScalarFunction`'s evaluation cache (`nfev` matches).

```rust
use rlx_lbfgsb::{minimize, Options};

// fun(x) -> (f, gradient), as with jac=True
let res = minimize(|x| (f(x), grad(x)), &x0, Some(&bounds), &Options::default());
println!("{:?} after {} iterations ({})", res.x, res.nit, res.message);
```

`Options` mirrors the method's options (`maxcor`, `ftol`, `gtol`, `maxfun`, `maxiter`,
`maxls`) with SciPy's defaults; `bounds` are per variable, `±inf` for none. The result
carries `x`, `fun`, `jac`, `nit`, `nfev`, `status` (`warnflag`) and `message`.

`tests/scipy_parity.rs` (macOS arm64) and `tests/scipy_parity_linux.rs` (any host, the Linux
wheel's results) each compare 300 generated problems (`tests/vectors/`) (bounded and unbounded, converged and
stopped by `maxiter`, three `maxcor`s) with SciPy's output: `x`, `fun`, `nit`, `nfev` and
`status` all identical. The fixture comes from `parity/models/scipy/lbfgsb_fixture.py` in exg.
## License

MIT OR Apache-2.0.
