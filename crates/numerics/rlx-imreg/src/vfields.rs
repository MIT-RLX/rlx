// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.vector_fields` / `dipy.core.interpolation` (dipy 1.12.1): trilinear
//! resampling under an affine and the physical-space image gradient, with the rounding of
//! dipy's compiled extensions.

use rayon::prelude::*;

use crate::Shape;

/// `(k, i, j)` of flat voxel `v`.
#[inline]
fn kij(v: usize, shape: Shape) -> (usize, usize, usize) {
    (
        v / (shape[1] * shape[2]),
        (v / shape[2]) % shape[1],
        v % shape[2],
    )
}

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
pub fn interpolate_scalar<T: Voxel>(
    vol: &[T],
    shape: Shape,
    dkk: f64,
    dii: f64,
    djj: f64,
) -> (T, bool) {
    let (ns, nr, nc) = (shape[0] as i64, shape[1] as i64, shape[2] as i64);
    if !(-1.0 < dkk
        && dkk < ns as f64
        && -1.0 < dii
        && dii < nr as f64
        && -1.0 < djj
        && djj < nc as f64)
    {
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
pub fn transform_affine<T: Voxel>(
    vol: &[T],
    shape: Shape,
    ref_shape: Shape,
    affine: &Affine,
) -> Vec<T> {
    (0..ref_shape.iter().product::<usize>())
        .into_par_iter()
        .map(|v| {
            let (k, i, j) = kij(v, ref_shape);
            let p = apply_affine(affine, k as f64, i as f64, j as f64, 1.0);
            interpolate_scalar(vol, shape, p[0], p[1], p[2]).0
        })
        .collect()
}

/// `gradient(img, img_world2grid, img_spacing, out_shape, out_grid2world)` (`_gradient_3d`):
/// central differences at ±half a voxel in physical space, `[.., 3]` in the image's type,
/// and the inside flags.
pub fn gradient<T: Voxel>(
    img: &[T],
    shape: Shape,
    world2grid: &Affine,
    spacing: [f64; 3],
    out_shape: Shape,
    grid2world: &Affine,
) -> (Vec<T>, Vec<i32>) {
    let n = out_shape.iter().product::<usize>();
    let mut out = vec![T::of(0.0); 3 * n];
    let mut inside = vec![0i32; n];
    let h = spacing.map(|s| 0.5 * s);
    out.par_chunks_mut(3)
        .zip(inside.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (o, ins))| {
            let (k, i, j) = kij(idx, out_shape);
            *ins = 1;
            let x = apply_affine(grid2world, k as f64, i as f64, j as f64, 1.0);
            let mut dx = x;
            for p in 0..3 {
                dx[p] = x[p] - h[p];
                let q = apply_affine(world2grid, dx[0], dx[1], dx[2], 1.0);
                let (lo, ok) = interpolate_scalar(img, shape, q[0], q[1], q[2]);
                o[p] = lo;
                if !ok {
                    o[p] = T::of(0.0);
                    *ins = 0;
                    // dipy `continue`s here without restoring dx[p]
                    continue;
                }
                let tmp = lo.f();
                dx[p] = x[p] + h[p];
                let q = apply_affine(world2grid, dx[0], dx[1], dx[2], 1.0);
                let (hi, ok) = interpolate_scalar(img, shape, q[0], q[1], q[2]);
                o[p] = hi;
                if !ok {
                    o[p] = T::of(0.0);
                    *ins = 0;
                    continue;
                }
                o[p] = T::of((hi.f() - tmp) / spacing[p]);
                dx[p] = x[p];
            }
        });
    (out, inside)
}

/// `_interpolate_vector_3d(field, dkk, dii, djj, out)`: trilinear interpolation of a
/// `[.., 3]` field, the corners in dipy's order, each component accumulated in `T` with the
/// product fused into the sum; `(value, inside)`.
#[inline]
pub fn interpolate_vector<T: Voxel>(
    field: &[T],
    shape: Shape,
    dkk: f64,
    dii: f64,
    djj: f64,
) -> ([T; 3], bool) {
    let (ns, nr, nc) = (shape[0] as i64, shape[1] as i64, shape[2] as i64);
    let zero = [T::of(0.0); 3];
    if !(-1.0 < dkk
        && dkk < ns as f64
        && -1.0 < dii
        && dii < nr as f64
        && -1.0 < djj
        && djj < nc as f64)
    {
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
    let at =
        |k: i64, i: i64, j: i64, t: usize| field[(((k * nr + i) * nc + j) * 3) as usize + t].f();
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

/// One voxel of `_compose_vector_fields_3d`: `d1[v]` moved through `d2`, scaled by `t`.
#[inline]
fn compose_one<T: Voxel>(
    d: [T; 3],
    v: usize,
    shape1: Shape,
    d2: &[T],
    shape2: Shape,
    premult_disp: Option<&Affine>,
    t: f64,
) -> [T; 3] {
    let (k, i, j) = kij(v, shape1);
    let (dkk, dii, djj) = (d[0].f(), d[1].f(), d[2].f());
    let m = match premult_disp {
        Some(a) => apply_affine(a, dkk, dii, djj, 0.0),
        None => [dkk, dii, djj],
    };
    let (w, inside) = interpolate_vector(
        d2,
        shape2,
        k as f64 + m[0],
        i as f64 + m[1],
        j as f64 + m[2],
    );
    if inside {
        [
            T::of(t.mul_add(w[0].f(), dkk)),
            T::of(t.mul_add(w[1].f(), dii)),
            T::of(t.mul_add(w[2].f(), djj)),
        ]
    } else {
        [T::of(0.0); 3]
    }
}

/// `compose_vector_fields_3d(d1, d2, premult_index=None, premult_disp, t, comp)`: written
/// into `comp`, or over `d1` itself (as `update()` calls it) when `comp` is `None` — each
/// voxel reads only its own `d1` entry, so either is safe voxel by voxel.
pub fn compose<T: Voxel>(
    d1: &mut [T],
    shape1: Shape,
    d2: &[T],
    shape2: Shape,
    premult_disp: Option<&Affine>,
    t: f64,
    comp: Option<&mut [T]>,
) {
    match comp {
        Some(c) => c
            .par_chunks_mut(3)
            .zip(d1.par_chunks(3))
            .enumerate()
            .for_each(|(v, (o, d))| {
                o.copy_from_slice(&compose_one(
                    [d[0], d[1], d[2]],
                    v,
                    shape1,
                    d2,
                    shape2,
                    premult_disp,
                    t,
                ));
            }),
        None => d1.par_chunks_mut(3).enumerate().for_each(|(v, o)| {
            let r = compose_one([o[0], o[1], o[2]], v, shape1, d2, shape2, premult_disp, t);
            o.copy_from_slice(&r);
        }),
    }
}

/// `invert_vector_field_fixed_point_3d(d, d_world2grid, spacing, max_iter, tol, start)`.
pub fn invert_fixed_point<T: Voxel>(
    d: &[T],
    shape: Shape,
    d_world2grid: &Affine,
    spacing: [f64; 3],
    max_iter: usize,
    tol: f64,
    start: Option<&[T]>,
) -> Vec<T> {
    let n = shape.iter().product::<usize>();
    let mut p = match start {
        Some(s) => s.to_vec(),
        None => vec![T::of(0.0); 3 * n],
    };
    let mut q = vec![T::of(0.0); 3 * n];
    let (ss, sr, sc) = (spacing[0], spacing[1], spacing[2]);
    let mut iter = 0;
    let mut difmag = 1.0;
    let mut error = 1.0 + tol;
    while 0.1 < difmag && iter < max_iter && tol < error {
        let epsilon = if iter == 0 { 0.75 } else { 0.5 };
        compose(
            &mut p,
            shape,
            d,
            shape,
            Some(d_world2grid),
            1.0,
            Some(&mut q),
        );
        // the norms in parallel; their running sum and maximum in voxel order
        let norms: Vec<f64> = q
            .par_chunks(3)
            .map(|v| {
                let (a, b, c) = (v[0].f() / ss, v[1].f() / sr, v[2].f() / sc);
                (a * a + b * b + c * c).sqrt()
            })
            .collect();
        difmag = 0.0;
        error = 0.0;
        for &mag in &norms {
            error += mag;
            if difmag < mag {
                difmag = mag;
            }
        }
        let maxlen = difmag * epsilon;
        p.par_chunks_mut(3)
            .zip(q.par_chunks(3))
            .zip(norms.par_iter())
            .for_each(|((pv, qv), &norm)| {
                let step = if norm > maxlen {
                    epsilon * maxlen / norm
                } else {
                    epsilon
                };
                for t in 0..3 {
                    pv[t] = T::of((-step).mul_add(qv[t].f(), pv[t].f()));
                }
            });
        error /= n as f64;
        iter += 1;
    }
    p
}

/// `warp_3d(volume, d1, affine_idx_in, affine_idx_out, affine_disp, out_shape)` with all three
/// affines given.
pub fn warp<T: Voxel>(
    vol: &[T],
    vshape: Shape,
    d1: &[T],
    dshape: Shape,
    idx_in: &Affine,
    idx_out: &Affine,
    disp: &Affine,
    out_shape: Shape,
) -> Vec<T> {
    (0..out_shape.iter().product::<usize>())
        .into_par_iter()
        .map(|v| {
            let (k, i, j) = kij(v, out_shape);
            let p = apply_affine(idx_in, k as f64, i as f64, j as f64, 1.0);
            let (w, _) = interpolate_vector(d1, dshape, p[0], p[1], p[2]);
            let d = apply_affine(disp, w[0].f(), w[1].f(), w[2].f(), 0.0);
            let o = apply_affine(idx_out, k as f64, i as f64, j as f64, 1.0);
            interpolate_scalar(vol, vshape, d[0] + o[0], d[1] + o[1], d[2] + o[2]).0
        })
        .collect()
}

/// `resample_displacement_field_3d(field, factors, out_shape)`.
pub fn resample_field<T: Voxel>(
    field: &[T],
    shape: Shape,
    factors: [f64; 3],
    out_shape: Shape,
) -> Vec<T> {
    let mut out = vec![T::of(0.0); 3 * out_shape.iter().product::<usize>()];
    out.par_chunks_mut(3).enumerate().for_each(|(v, o)| {
        let (k, i, j) = kij(v, out_shape);
        let (w, _) = interpolate_vector(
            field,
            shape,
            k as f64 * factors[0],
            i as f64 * factors[1],
            j as f64 * factors[2],
        );
        o.copy_from_slice(&w);
    });
    out
}

/// `reorient_vector_field_3d(d, affine)` in place.
pub fn reorient<T: Voxel>(d: &mut [T], affine: &Affine) {
    d.par_chunks_mut(3).for_each(|v| {
        let r = apply_affine(affine, v[0].f(), v[1].f(), v[2].f(), 0.0);
        for t in 0..3 {
            v[t] = T::of(r[t]);
        }
    });
}

/// `warp_coordinates_3d(points, d1, in2world, world2out, field_world2grid)` with `in2world`
/// optional and the others given: each point moved by the field, in world coordinates.
pub fn warp_coordinates<T: Voxel>(
    points: &[[f64; 3]],
    d1: &[T],
    dshape: Shape,
    in2world: Option<&Affine>,
    world2out: Option<&Affine>,
    field_world2grid: &Affine,
) -> Vec<[f64; 3]> {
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
