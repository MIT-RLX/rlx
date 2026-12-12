// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.imaffine` / `dipy.align._public.affine_registration`: centre-of-mass
//! initialisation, then translation / rigid / affine fits of Parzen mutual information over
//! an isotropic Gaussian scale space, each level by SciPy's L-BFGS-B.

use crate::Shape;
use crate::linalg::{dot, inv_or, spacings};
use crate::metric::MiMetric;
use crate::ndimage::gaussian_filter;
use crate::transforms::Transform;
use crate::vfields::{Affine, transform_affine};

/// A float64 volume (`data[(i * shape[1] + j) * shape[2] + k]` holds `[i, j, k]`) and its
/// grid-to-world affine. `fortran`: the numpy array behind it is Fortran-ordered (as
/// nibabel returns NIfTI data), which decides the order numpy sums it in.
#[derive(Clone, Debug)]
pub struct Volume {
    pub data: Vec<f64>,
    pub shape: Shape,
    pub affine: Affine,
    pub fortran: bool,
}

fn min_max(v: &[f64]) -> (f64, f64) {
    v.iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        })
}

/// `(x - min) / (max - min)` elementwise.
fn normalize(v: &[f64]) -> Vec<f64> {
    let (lo, hi) = min_max(v);
    v.iter().map(|x| (x - lo) / (hi - lo)).collect()
}

/// `IsotropicScaleSpace(image, factors, sigmas, image_grid2world, input_spacing)`: per level
/// the (float32) smoothed, normalised image at full resolution, its sampling grid shape and
/// grid-to-world affine.
pub struct ScaleSpace {
    pub images: Vec<Vec<f32>>,
    pub shapes: Vec<Shape>,
    pub affines: Vec<Affine>,
}

impl ScaleSpace {
    pub fn new(
        image: &[f64],
        shape: Shape,
        factors: &[usize],
        sigmas: &[f64],
        g2w: &Affine,
        spacing: [f64; 3],
    ) -> Self {
        let levels = factors.len();
        let to32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
        let mut ss = ScaleSpace {
            images: vec![to32(normalize(image))],
            shapes: vec![shape],
            affines: vec![*g2w],
        };
        // np.argmin(input_spacing): the first smallest
        let min_index = (0..3).fold(0, |m, k| if spacing[k] < spacing[m] { k } else { m });
        for i in 1..levels {
            let factor = factors[levels - 1 - i];
            let mut shrink = [0.0f64; 3];
            let mut new_spacing = [0.0f64; 3];
            shrink[min_index] = factor as f64;
            new_spacing[min_index] = spacing[min_index] * factor as f64;
            for j in 0..3 {
                if j == min_index {
                    continue;
                }
                shrink[j] = factor as f64;
                new_spacing[j] = spacing[j] * factor as f64;
                let mut min_diff = (new_spacing[j] - new_spacing[min_index]).abs();
                for f in 1..factor {
                    let diff = (spacing[j] * f as f64 - new_spacing[min_index]).abs();
                    if diff < min_diff {
                        shrink[j] = f as f64;
                        new_spacing[j] = spacing[j] * f as f64;
                        min_diff = diff;
                    }
                }
            }
            let ext: Affine = [
                [shrink[0], 0.0, 0.0, 0.0],
                [0.0, shrink[1], 0.0, 0.0],
                [0.0, 0.0, shrink[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let affine = dot(g2w, &ext);
            // (input_size / shrink_factors).astype(int32)
            let out_shape: Shape =
                std::array::from_fn(|k| (shape[k] as f64 / shrink[k]) as i32 as usize);
            let s = sigmas[levels - i - 1];
            let filtered = gaussian_filter(image, shape, [s; 3]);
            ss.images.push(to32(normalize(&filtered)));
            ss.shapes.push(out_shape);
            ss.affines.push(affine);
        }
        ss
    }
}

/// `scipy.ndimage.center_of_mass(input)`: numpy pairwise sums over the array in memory order
/// (Fortran order for a `fortran` volume).
pub fn center_of_mass(v: &[f64], shape: Shape, fortran: bool) -> [f64; 3] {
    let strides = [shape[1] * shape[2], shape[2], 1];
    // voxel indices in memory order
    let order: Vec<usize> = if fortran {
        let mut o = Vec::with_capacity(v.len());
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    o.push(i * strides[0] + j * strides[1] + k);
                }
            }
        }
        o
    } else {
        (0..v.len()).collect()
    };
    let total = rlx_numpy::pairwise_sum(&order.iter().map(|&i| v[i]).collect::<Vec<f64>>());
    std::array::from_fn(|d| {
        let w: Vec<f64> = order
            .iter()
            .map(|&i| v[i] * ((i / strides[d]) % shape[d]) as f64)
            .collect();
        rlx_numpy::pairwise_sum(&w) / total
    })
}

/// `np.dot(A, v)` of a 4×4 matrix and a 4-vector.
pub fn dot_mv(a: &Affine, v: [f64; 4]) -> [f64; 4] {
    if !crate::fused() {
        let a: [f64; 16] = std::array::from_fn(|k| a[k / 4][k % 4]);
        let mut y = [0.0f64; 4];
        assert!(rlx_cpu::numpy_openblas::dgemv(
            101, 111, 4, 4, &a, 4, &v, 1, &mut y, 1
        ));
        return y;
    }
    std::array::from_fn(|i| {
        let even = a[i][2].mul_add(v[2], a[i][0] * v[0]);
        let odd = a[i][3].mul_add(v[3], a[i][1] * v[1]);
        even + odd
    })
}

/// `transform_centers_of_mass(static, static_grid2world, moving, moving_grid2world).affine`.
pub fn centers_of_mass(stat: &Volume, moving: &Volume) -> Affine {
    let cs = center_of_mass(&stat.data, stat.shape, stat.fortran);
    let cm = center_of_mass(&moving.data, moving.shape, moving.fortran);
    let cs = dot_mv(&stat.affine, [cs[0], cs[1], cs[2], 1.0]);
    let cm = dot_mv(&moving.affine, [cm[0], cm[1], cm[2], 1.0]);
    let mut t = crate::linalg::EYE;
    for d in 0..3 {
        t[d][3] = cm[d] - cs[d];
    }
    t
}

/// What one `AffineRegistration.optimize` call found.
#[derive(Clone, Debug)]
pub struct Fit {
    pub affine: Affine,
    pub xopt: Vec<f64>,
    pub fopt: f64,
}

/// `AffineRegistration(MutualInformationMetric(nbins), level_iters, sigmas, factors)
/// .optimize(static, moving, transform, None, static_grid2world, moving_grid2world,
/// starting_affine)`.
pub fn optimize(
    stat: &Volume,
    moving: &Volume,
    transform: Transform,
    starting: Affine,
    nbins: usize,
    level_iters: &[usize],
    sigmas: &[f64],
    factors: &[usize],
) -> crate::Result<Fit> {
    let levels = level_iters.len();
    let (s_lo, s_hi) = min_max(&stat.data);
    let sn: Vec<f64> = stat
        .data
        .iter()
        .map(|x| (x - s_lo) / (s_hi - s_lo))
        .collect();
    let (m_lo, m_hi) = min_max(&moving.data);
    let mn: Vec<f64> = moving
        .data
        .iter()
        .map(|x| (x - m_lo) / (m_hi - m_lo))
        .collect();
    let moving_ss = ScaleSpace::new(
        &mn,
        moving.shape,
        factors,
        sigmas,
        &moving.affine,
        spacings(&moving.affine),
    );
    let static_ss = ScaleSpace::new(
        &sn,
        stat.shape,
        factors,
        sigmas,
        &stat.affine,
        spacings(&stat.affine),
    );
    let (orig_shape, orig_g2w) = (static_ss.shapes[0], static_ss.affines[0]);
    let orig_w2g = inv_or(&orig_g2w, "static grid2world")?;
    let mut starting = starting;
    let mut params0 = transform.identity();
    let mut last = Fit {
        affine: starting,
        xopt: params0.clone(),
        fopt: f64::NAN,
    };
    for level in (0..levels).rev() {
        let max_iter = level_iters[levels - 1 - level];
        let smooth: Vec<f64> = static_ss.images[level]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let cur_shape = static_ss.shapes[level];
        let cur_g2w = static_ss.affines[level];
        // AffineMap(None, cur grid -> original grid).transform(smooth_static)
        let comp = dot(&orig_w2g, &cur_g2w);
        let cur_static = transform_affine(&smooth, orig_shape, cur_shape, &comp);
        let cur_moving: Vec<f64> = moving_ss.images[level]
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        let mut metric = MiMetric::new(
            nbins,
            transform,
            cur_static,
            cur_shape,
            cur_moving,
            moving.shape,
            cur_g2w,
            moving_ss.affines[0],
            Some(starting),
        )?;
        let opts = rlx_lbfgsb::Options {
            gtol: 1e-4,
            maxfun: max_iter,
            ..Default::default()
        };
        let res = rlx_lbfgsb::minimize(|p| metric.distance_and_gradient(p), &params0, None, &opts);
        let t = transform.matrix(&res.x);
        starting = dot(&t, &starting);
        params0 = transform.identity();
        last = Fit {
            affine: starting,
            xopt: res.x,
            fopt: res.fun,
        };
    }
    Ok(last)
}

/// One step of `affine_registration`'s pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    CenterOfMass,
    Translation,
    Rigid,
    Affine,
}

/// `affine_registration(moving, static, moving_affine, static_affine, nbins, metric="MI",
/// pipeline, level_iters, sigmas, factors, starting_affine)`: the final affine and the
/// moving image resampled onto the static grid.
pub fn affine_registration(
    moving: &Volume,
    stat: &Volume,
    pipeline: &[Step],
    starting: Option<Affine>,
    nbins: usize,
    level_iters: &[usize],
    sigmas: &[f64],
    factors: &[usize],
) -> crate::Result<(Affine, Vec<f64>)> {
    let mut start = starting;
    for step in pipeline {
        start = Some(match step {
            Step::CenterOfMass => centers_of_mass(stat, moving),
            Step::Translation => {
                optimize(
                    stat,
                    moving,
                    Transform::Translation,
                    start.unwrap_or(crate::linalg::EYE),
                    nbins,
                    level_iters,
                    sigmas,
                    factors,
                )?
                .affine
            }
            Step::Rigid => {
                optimize(
                    stat,
                    moving,
                    Transform::Rigid,
                    start.unwrap_or(crate::linalg::EYE),
                    nbins,
                    level_iters,
                    sigmas,
                    factors,
                )?
                .affine
            }
            Step::Affine => {
                optimize(
                    stat,
                    moving,
                    Transform::Affine,
                    start.unwrap_or(crate::linalg::EYE),
                    nbins,
                    level_iters,
                    sigmas,
                    factors,
                )?
                .affine
            }
        });
    }
    let fin = start.unwrap_or(crate::linalg::EYE);
    // AffineMap(final, static grid, moving grid).transform(moving)
    let comp = dot(
        &inv_or(&moving.affine, "moving grid2world")?,
        &dot(&fin, &stat.affine),
    );
    let resampled = transform_affine(&moving.data, moving.shape, stat.shape, &comp);
    Ok((fin, resampled))
}
