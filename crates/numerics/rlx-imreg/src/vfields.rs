// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.vector_fields` / `dipy.core.interpolation` (dipy 1.12.1): trilinear
//! resampling under an affine and the physical-space image gradient, with the rounding of
//! dipy's compiled extensions.

use crate::Shape;

/// A 4×4 homogeneous transform, row-major.
pub type Affine = [[f64; 4]; 4];

/// A volume's voxel type (`floating`: float32 or float64).
pub trait Voxel: Copy + Default + Send + Sync + 'static {
    fn f(self) -> f64;
    fn of(x: f64) -> Self;
}
impl Voxel for f64 {
    fn f(self) -> f64 {
        self
    }
    fn of(x: f64) -> Self {
        x
    }
}
impl Voxel for f32 {
    fn f(self) -> f64 {
        f64::from(self)
    }
    fn of(x: f64) -> Self {
        x as f32
    }
}

/// `_apply_affine_3d_x0/x1/x2`: `aff[i][0]*x0 + aff[i][1]*x1 + aff[i][2]*x2 + h*aff[i][3]`,
/// clang-contracted from the left.
#[inline(always)]
pub fn apply_affine(a: &Affine, x0: f64, x1: f64, x2: f64, h: f64) -> [f64; 3] {
    std::array::from_fn(|i| {
        let t = a[i][0].mul_add(x0, a[i][1] * x1);
        let t = a[i][2].mul_add(x2, t);
        h.mul_add(a[i][3], t)
    })
}

/// `_interpolate_scalar_3d(volume, dkk, dii, djj, &out)`: `(value, inside)`; the eight
/// corners in dipy's order, each `out += w * v` accumulated in the volume's type.
#[inline]
pub fn interpolate_scalar<T: Voxel>(vol: &[T], shape: Shape, dkk: f64, dii: f64, djj: f64) -> (T, bool) {
    let (ns, nr, nc) = (shape[0] as i64, shape[1] as i64, shape[2] as i64);
    if !(-1.0 < dkk && dkk < ns as f64 && -1.0 < dii && dii < nr as f64 && -1.0 < djj && djj < nc as f64) {
        return (T::of(0.0), false);
    }
    let mut kk = dkk.floor() as i32 as i64;
    let mut ii = dii.floor() as i32 as i64;
    let mut jj = djj.floor() as i32 as i64;
    let cgamma = dkk - kk as f64;
    let calpha = dii - ii as f64;
    let cbeta = djj - jj as f64;
    let alpha = 1.0 - calpha;
    let beta = 1.0 - cbeta;
    let gamma = 1.0 - cgamma;
    let at = |k: i64, i: i64, j: i64| vol[((k * nr + i) * nc + j) as usize].f();
    let mut inside = 0;
    let mut out;
    // `out += w * v`: the product fused into the sum, in double, then stored in T
    let add = |out: T, w: f64, v: f64| T::of(w.mul_add(v, out.f()));
    if ii >= 0 && jj >= 0 && kk >= 0 {
        out = T::of(alpha * beta * gamma * at(kk, ii, jj));
        inside += 1;
    } else {
        out = T::of(0.0);
    }
    jj += 1;
    if ii >= 0 && jj < nc && kk >= 0 {
        out = add(out, alpha * cbeta * gamma, at(kk, ii, jj));
        inside += 1;
    }
    ii += 1;
    if ii < nr && jj < nc && kk >= 0 {
        out = add(out, calpha * cbeta * gamma, at(kk, ii, jj));
        inside += 1;
    }
    jj -= 1;
    if ii < nr && jj >= 0 && kk >= 0 {
        out = add(out, calpha * beta * gamma, at(kk, ii, jj));
        inside += 1;
    }
    kk += 1;
    if kk < ns {
        ii -= 1;
        if ii >= 0 && jj >= 0 {
            out = add(out, alpha * beta * cgamma, at(kk, ii, jj));
            inside += 1;
        }
        jj += 1;
        if ii >= 0 && jj < nc {
            out = add(out, alpha * cbeta * cgamma, at(kk, ii, jj));
            inside += 1;
        }
        ii += 1;
        if ii < nr && jj < nc {
            out = add(out, calpha * cbeta * cgamma, at(kk, ii, jj));
            inside += 1;
        }
        jj -= 1;
        if ii < nr && jj >= 0 {
            out = add(out, calpha * beta * cgamma, at(kk, ii, jj));
            inside += 1;
        }
    }
    (out, inside == 8)
}

/// `transform_3d_affine(volume, ref_shape, affine)`: the volume sampled at `affine · (k, i, j, 1)`
/// over `ref_shape`.
pub fn transform_affine<T: Voxel>(vol: &[T], shape: Shape, ref_shape: Shape, affine: &Affine) -> Vec<T> {
    let mut out = Vec::with_capacity(ref_shape.iter().product());
    for k in 0..ref_shape[0] {
        for i in 0..ref_shape[1] {
            for j in 0..ref_shape[2] {
                let p = apply_affine(affine, k as f64, i as f64, j as f64, 1.0);
                out.push(interpolate_scalar(vol, shape, p[0], p[1], p[2]).0);
            }
        }
    }
    out
}

/// `gradient(img, img_world2grid, img_spacing, out_shape, out_grid2world)` (`_gradient_3d`):
/// central differences at ±half a voxel in physical space, `[.., 3]` in the image's type,
/// and the inside flags.
pub fn gradient<T: Voxel>(img: &[T], shape: Shape, world2grid: &Affine, spacing: [f64; 3], out_shape: Shape, grid2world: &Affine) -> (Vec<T>, Vec<i32>) {
    let n = out_shape.iter().product::<usize>();
    let mut out = vec![T::of(0.0); 3 * n];
    let mut inside = vec![0i32; n];
    let h = spacing.map(|s| 0.5 * s);
    let mut idx = 0;
    for k in 0..out_shape[0] {
        for i in 0..out_shape[1] {
            for j in 0..out_shape[2] {
                inside[idx] = 1;
                let x = apply_affine(grid2world, k as f64, i as f64, j as f64, 1.0);
                let mut dx = x;
                for p in 0..3 {
                    dx[p] = x[p] - h[p];
                    let q = apply_affine(world2grid, dx[0], dx[1], dx[2], 1.0);
                    let (lo, ok) = interpolate_scalar(img, shape, q[0], q[1], q[2]);
                    out[3 * idx + p] = lo;
                    if !ok {
                        out[3 * idx + p] = T::of(0.0);
                        inside[idx] = 0;
                        // dipy `continue`s here without restoring dx[p]
                        continue;
                    }
                    let tmp = lo.f();
                    dx[p] = x[p] + h[p];
                    let q = apply_affine(world2grid, dx[0], dx[1], dx[2], 1.0);
                    let (hi, ok) = interpolate_scalar(img, shape, q[0], q[1], q[2]);
                    out[3 * idx + p] = hi;
                    if !ok {
                        out[3 * idx + p] = T::of(0.0);
                        inside[idx] = 0;
                        continue;
                    }
                    out[3 * idx + p] = T::of((hi.f() - tmp) / spacing[p]);
                    dx[p] = x[p];
                }
                idx += 1;
            }
        }
    }
    (out, inside)
}

/// `_interpolate_vector_3d(field, dkk, dii, djj, out)`: trilinear interpolation of a
/// `[.., 3]` field, the corners in dipy's order, each component accumulated in `T` with the
/// product fused into the sum; `(value, inside)`.
#[inline]
pub fn interpolate_vector<T: Voxel>(field: &[T], shape: Shape, dkk: f64, dii: f64, djj: f64) -> ([T; 3], bool) {
    let (ns, nr, nc) = (shape[0] as i64, shape[1] as i64, shape[2] as i64);
    let zero = [T::of(0.0); 3];
    if !(-1.0 < dkk && dkk < ns as f64 && -1.0 < dii && dii < nr as f64 && -1.0 < djj && djj < nc as f64) {
        return (zero, false);
    }
    let mut kk = dkk.floor() as i32 as i64;
    let mut ii = dii.floor() as i32 as i64;
    let mut jj = djj.floor() as i32 as i64;
    let cgamma = dkk - kk as f64;
    let calpha = dii - ii as f64;
    let cbeta = djj - jj as f64;
    let alpha = 1.0 - calpha;
    let beta = 1.0 - cbeta;
    let gamma = 1.0 - cgamma;
    let at = |k: i64, i: i64, j: i64, t: usize| field[(((k * nr + i) * nc + j) * 3) as usize + t].f();
    let mut inside = 0;
    let mut out = zero;
    let set = |out: &mut [T; 3], w: f64, k: i64, i: i64, j: i64| {
        for (t, o) in out.iter_mut().enumerate() {
            *o = T::of(w * at(k, i, j, t));
        }
    };
    let add = |out: &mut [T; 3], w: f64, k: i64, i: i64, j: i64| {
        for (t, o) in out.iter_mut().enumerate() {
            *o = T::of(w.mul_add(at(k, i, j, t), o.f()));
        }
    };
    if ii >= 0 && jj >= 0 && kk >= 0 {
        set(&mut out, alpha * beta * gamma, kk, ii, jj);
        inside += 1;
    }
    jj += 1;
    if ii >= 0 && jj < nc && kk >= 0 {
        add(&mut out, alpha * cbeta * gamma, kk, ii, jj);
        inside += 1;
    }
    ii += 1;
    if ii < nr && jj < nc && kk >= 0 {
        add(&mut out, calpha * cbeta * gamma, kk, ii, jj);
        inside += 1;
    }
    jj -= 1;
    if ii < nr && jj >= 0 && kk >= 0 {
        add(&mut out, calpha * beta * gamma, kk, ii, jj);
        inside += 1;
    }
    kk += 1;
    if kk < ns {
        ii -= 1;
        if ii >= 0 && jj >= 0 {
            add(&mut out, alpha * beta * cgamma, kk, ii, jj);
            inside += 1;
        }
        jj += 1;
        if ii >= 0 && jj < nc {
            add(&mut out, alpha * cbeta * cgamma, kk, ii, jj);
            inside += 1;
        }
        ii += 1;
        if ii < nr && jj < nc {
            add(&mut out, calpha * cbeta * cgamma, kk, ii, jj);
            inside += 1;
        }
        jj -= 1;
        if ii < nr && jj >= 0 {
            add(&mut out, calpha * beta * cgamma, kk, ii, jj);
            inside += 1;
        }
    }
    (out, inside == 8)
}

/// `compose_vector_fields_3d(d1, d2, premult_index=None, premult_disp, t, comp)`: written
/// into `comp` (which may be `d1` itself, as `update()` calls it; pass `None` for that).
pub fn compose<T: Voxel>(d1: &mut [T], shape1: Shape, d2: &[T], shape2: Shape, premult_disp: Option<&Affine>, t: f64, comp: Option<&mut [T]>) {
    let Some(comp) = comp else {
        // in place over d1
        return compose_into_self(d1, shape1, d2, shape2, premult_disp, t);
    };
    let mut idx = 0;
    for k in 0..shape1[0] {
        for i in 0..shape1[1] {
            for j in 0..shape1[2] {
                let (dkk, dii, djj) = (d1[3 * idx].f(), d1[3 * idx + 1].f(), d1[3 * idx + 2].f());
                let d = match premult_disp {
                    Some(m) => apply_affine(m, dkk, dii, djj, 0.0),
                    None => [dkk, dii, djj],
                };
                let (v, inside) = interpolate_vector(d2, shape2, k as f64 + d[0], i as f64 + d[1], j as f64 + d[2]);
                if inside {
                    comp[3 * idx] = T::of(t.mul_add(v[0].f(), dkk));
                    comp[3 * idx + 1] = T::of(t.mul_add(v[1].f(), dii));
                    comp[3 * idx + 2] = T::of(t.mul_add(v[2].f(), djj));
                } else {
                    comp[3 * idx..3 * idx + 3].copy_from_slice(&[T::of(0.0); 3]);
                }
                idx += 1;
            }
        }
    }
}

fn compose_into_self<T: Voxel>(d1: &mut [T], shape1: Shape, d2: &[T], shape2: Shape, premult_disp: Option<&Affine>, t: f64) {
    let mut idx = 0;
    for k in 0..shape1[0] {
        for i in 0..shape1[1] {
            for j in 0..shape1[2] {
                let (dkk, dii, djj) = (d1[3 * idx].f(), d1[3 * idx + 1].f(), d1[3 * idx + 2].f());
                let d = match premult_disp {
                    Some(m) => apply_affine(m, dkk, dii, djj, 0.0),
                    None => [dkk, dii, djj],
                };
                let (v, inside) = interpolate_vector(d2, shape2, k as f64 + d[0], i as f64 + d[1], j as f64 + d[2]);
                if inside {
                    d1[3 * idx] = T::of(t.mul_add(v[0].f(), dkk));
                    d1[3 * idx + 1] = T::of(t.mul_add(v[1].f(), dii));
                    d1[3 * idx + 2] = T::of(t.mul_add(v[2].f(), djj));
                } else {
                    d1[3 * idx..3 * idx + 3].copy_from_slice(&[T::of(0.0); 3]);
                }
                idx += 1;
            }
        }
    }
}

/// `invert_vector_field_fixed_point_3d(d, d_world2grid, spacing, max_iter, tol, start)`.
pub fn invert_fixed_point<T: Voxel>(d: &[T], shape: Shape, d_world2grid: &Affine, spacing: [f64; 3], max_iter: usize, tol: f64, start: Option<&[T]>) -> Vec<T> {
    let n = shape.iter().product::<usize>();
    let mut p = match start {
        Some(s) => s.to_vec(),
        None => vec![T::of(0.0); 3 * n],
    };
    let mut q = vec![T::of(0.0); 3 * n];
    let mut norms = vec![0.0f64; n];
    let (ss, sr, sc) = (spacing[0], spacing[1], spacing[2]);
    let mut iter = 0;
    let mut difmag = 1.0;
    let mut error = 1.0 + tol;
    while 0.1 < difmag && iter < max_iter && tol < error {
        let epsilon = if iter == 0 { 0.75 } else { 0.5 };
        compose(&mut p, shape, d, shape, Some(d_world2grid), 1.0, Some(&mut q));
        difmag = 0.0;
        error = 0.0;
        for v in 0..n {
            let (a, b, c) = (q[3 * v].f() / ss, q[3 * v + 1].f() / sr, q[3 * v + 2].f() / sc);
            let mag = (a * a + b * b + c * c).sqrt();
            norms[v] = mag;
            error += mag;
            if difmag < mag {
                difmag = mag;
            }
        }
        let maxlen = difmag * epsilon;
        for v in 0..n {
            let step = if norms[v] > maxlen { epsilon * maxlen / norms[v] } else { epsilon };
            for t in 0..3 {
                p[3 * v + t] = T::of((-step).mul_add(q[3 * v + t].f(), p[3 * v + t].f()));
            }
        }
        error /= n as f64;
        iter += 1;
    }
    p
}

/// `warp_3d(volume, d1, affine_idx_in, affine_idx_out, affine_disp, out_shape)` with all three
/// affines given.
pub fn warp<T: Voxel>(vol: &[T], vshape: Shape, d1: &[T], dshape: Shape, idx_in: &Affine, idx_out: &Affine, disp: &Affine, out_shape: Shape) -> Vec<T> {
    let mut out = Vec::with_capacity(out_shape.iter().product());
    for k in 0..out_shape[0] {
        for i in 0..out_shape[1] {
            for j in 0..out_shape[2] {
                let p = apply_affine(idx_in, k as f64, i as f64, j as f64, 1.0);
                let (v, _) = interpolate_vector(d1, dshape, p[0], p[1], p[2]);
                let d = apply_affine(disp, v[0].f(), v[1].f(), v[2].f(), 0.0);
                let o = apply_affine(idx_out, k as f64, i as f64, j as f64, 1.0);
                out.push(interpolate_scalar(vol, vshape, d[0] + o[0], d[1] + o[1], d[2] + o[2]).0);
            }
        }
    }
    out
}

/// `resample_displacement_field_3d(field, factors, out_shape)`.
pub fn resample_field<T: Voxel>(field: &[T], shape: Shape, factors: [f64; 3], out_shape: Shape) -> Vec<T> {
    let mut out = Vec::with_capacity(3 * out_shape.iter().product::<usize>());
    for k in 0..out_shape[0] {
        for i in 0..out_shape[1] {
            for j in 0..out_shape[2] {
                let (v, _) = interpolate_vector(field, shape, k as f64 * factors[0], i as f64 * factors[1], j as f64 * factors[2]);
                out.extend_from_slice(&v);
            }
        }
    }
    out
}

/// `reorient_vector_field_3d(d, affine)` in place.
pub fn reorient<T: Voxel>(d: &mut [T], affine: &Affine) {
    for v in d.as_chunks_mut::<3>().0 {
        let r = apply_affine(affine, v[0].f(), v[1].f(), v[2].f(), 0.0);
        for t in 0..3 {
            v[t] = T::of(r[t]);
        }
    }
}

/// `warp_coordinates_3d(points, d1, in2world, world2out, field_world2grid)` with `in2world`
/// optional and the others given: each point moved by the field, in world coordinates.
pub fn warp_coordinates<T: Voxel>(points: &[[f64; 3]], d1: &[T], dshape: Shape, in2world: Option<&Affine>, world2out: Option<&Affine>, field_world2grid: &Affine) -> Vec<[f64; 3]> {
    let in2grid = match in2world {
        Some(a) => crate::linalg::dot(field_world2grid, a),
        None => *field_world2grid,
    };
    points
        .iter()
        .map(|&[x, y, z]| {
            let w = match in2world {
                Some(a) => apply_affine(a, x, y, z, 1.0),
                None => [x, y, z],
            };
            let g = apply_affine(&in2grid, x, y, z, 1.0);
            let (v, _) = interpolate_vector(d1, dshape, g[0], g[1], g[2]);
            let w = [w[0] + v[0].f(), w[1] + v[1].f(), w[2] + v[2].f()];
            match world2out {
                Some(a) => apply_affine(a, w[0], w[1], w[2], 1.0),
                None => w,
            }
        })
        .collect()
}
