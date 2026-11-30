// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Matrix powers.

use crate::{C64, LinalgError, ZMat, eig, inv};

/// Integer matrix power, multiplied in the order `numpy.linalg.matrix_power`
/// uses (negative powers invert first).
pub fn matrix_power(a: &ZMat, n: i64) -> Result<ZMat, LinalgError> {
    if !a.is_square() {
        return Err(LinalgError::NotSquare);
    }
    let a = if n < 0 { inv(a)? } else { a.clone() };
    let mut n = n.unsigned_abs();
    match n {
        0 => return Ok(ZMat::identity(a.rows())),
        1 => return Ok(a),
        2 => return Ok(a.matmul(&a)),
        3 => return Ok(a.matmul(&a).matmul(&a)),
        _ => {}
    }
    let mut z: Option<ZMat> = None;
    let mut result: Option<ZMat> = None;
    while n > 0 {
        let zz = match z.take() {
            None => a.clone(),
            Some(z) => z.matmul(&z),
        };
        let bit = n % 2;
        n /= 2;
        if bit == 1 {
            result = Some(match result.take() {
                None => zz.clone(),
                Some(r) => r.matmul(&zz),
            });
        }
        z = Some(zz);
    }
    Ok(result.unwrap())
}

/// Principal matrix power `A^p` (the power of each eigenvalue takes the
/// principal branch), as `scipy.linalg.fractional_matrix_power` defines it.
///
/// Integer powers are exact products; others use the eigendecomposition,
/// so the matrix must be diagonalizable with well-separated eigenvalues.
pub fn fractional_matrix_power(a: &ZMat, p: f64) -> Result<ZMat, LinalgError> {
    if p == p.trunc() && p.abs() < 9.0e15 {
        return matrix_power(a, p as i64);
    }
    let e = eig(a)?;
    let vinv = inv(&e.vectors)?;
    let lp: Vec<C64> = e.values.iter().map(|l| l.powf(p)).collect();
    let out = e.vectors.matmul(&ZMat::diag(&lp)).matmul(&vinv);
    if out.is_finite() {
        Ok(out)
    } else {
        Err(LinalgError::NotFinite)
    }
}
