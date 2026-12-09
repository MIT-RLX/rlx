# rlx-zlinalg

Dense complex linear algebra in pure Rust, with no dependencies: the
complex (`z`) LAPACK routines NumPy and SciPy rely on, implemented with the
same algorithms.

| function | algorithm (LAPACK) | NumPy / SciPy counterpart |
|---|---|---|
| `lu`, `solve`, `inv`, `det` | partial pivoting by `\|re\| + \|im\|` (`zgetrf`, `zgetrs`) | `linalg.inv`, `linalg.solve`, `linalg.det` |
| `svd`, `singular_values`, `cond` | Householder bidiagonalization, implicit-shift QR (`zgebrd`, `zbdsqr`) | `linalg.svd`, `linalg.cond` |
| `schur`, `eig`, `eigvals` | Hessenberg reduction, shifted QR, back substitution (`zgehrd`, `zhseqr`, `ztrevc`) | `linalg.eig`, `scipy.linalg.schur` |
| `pinv`, `lstsq` | through the svd with a relative cutoff | `linalg.pinv`, `linalg.lstsq` |
| `matrix_power`, `fractional_matrix_power` | NumPy's multiplication order; principal branch | `linalg.matrix_power`, `scipy.linalg.fractional_matrix_power` |

```rust
use rlx_zlinalg::{inv, svd, ZMat, C64};

let a = ZMat::from_row_major(2, 2, vec![
    C64::new(1.0, 2.0), C64::new(0.5, 0.0),
    C64::new(0.0, -1.0), C64::new(3.0, 1.0),
]);
let ai = inv(&a).unwrap();
let s = svd(&a, false).unwrap();
assert!(s.s[0] >= s.s[1]);
```

Results agree with NumPy to rounding (about 1e-15 relative for well
conditioned matrices), checked against NumPy references in
`tests/numpy_reference.rs`; they are not bit-for-bit.
## License

MIT OR Apache-2.0.
