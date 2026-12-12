// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.imwarp.SymmetricDiffeomorphicRegistration` with `CCMetric` (3-D, float32),
//! and the `DiffeomorphicMap` it returns.

use crate::Shape;
use crate::crosscorr::{cc_step_energy, np_gradient, precompute_factors};
use crate::linalg::{EYE, dot, inv_or, spacings};
use crate::ndimage::gaussian_filter;
use crate::vfields::{
    Affine, compose, invert_fixed_point, reorient, resample_field, warp, warp_coordinates,
};

/// `ScaleSpace(image, num_levels, image_grid2world, input_spacing, sigma_factor)` of a float32
/// image.
pub struct ScaleSpace {
    pub images: Vec<Vec<f32>>,
    pub shapes: Vec<Shape>,
    pub spacings: Vec<[f64; 3]>,
    pub affines: Vec<Affine>,
    pub affine_invs: Vec<Affine>,
}

fn normalize32(v: &[f32]) -> Vec<f32> {
    let (lo, hi) = v
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    v.iter().map(|x| (x - lo) / (hi - lo)).collect()
}

impl ScaleSpace {
    pub fn new(
        image: &[f32],
        shape: Shape,
        levels: usize,
        g2w: &Affine,
        spacing: [f64; 3],
        sigma_factor: f64,
    ) -> crate::Result<Self> {
        let mut ss = ScaleSpace {
            images: vec![normalize32(image)],
            shapes: vec![shape],
            spacings: vec![spacing],
            affines: vec![*g2w],
            affine_invs: vec![inv_or(g2w, "grid2world")?],
        };
        let min_spacing = spacing.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        for i in 1..levels {
            let sf = (1u64 << i) as f64;
            let scaling: [f64; 3] = std::array::from_fn(|k| sf * min_spacing / spacing[k]);
            let out_spacing: [f64; 3] = std::array::from_fn(|k| spacing[k] * scaling[k]);
            let ext: Affine = [
                [scaling[0], 0.0, 0.0, 0.0],
                [0.0, scaling[1], 0.0, 0.0],
                [0.0, 0.0, scaling[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let affine = dot(g2w, &ext);
            let out_shape: Shape = std::array::from_fn(|k| {
                (shape[k] as f64 * (spacing[k] / out_spacing[k]) + 0.5) as i32 as usize
            });
            let sigmas: [f64; 3] =
                std::array::from_fn(|k| sigma_factor * (out_spacing[k] / spacing[k] - 1.0));
            let filtered = gaussian_filter(image, shape, sigmas);
            ss.images.push(normalize32(&filtered));
            ss.shapes.push(out_shape);
            ss.spacings.push(out_spacing);
            ss.affines.push(affine);
            ss.affine_invs
                .push(inv_or(&affine, "scale-space level affine")?);
        }
        Ok(ss)
    }

    /// `get_expand_factors(from_level, to_level)`.
    pub fn expand_factors(&self, from: usize, to: usize) -> [f64; 3] {
        std::array::from_fn(|k| self.spacings[to][k] / self.spacings[from][k])
    }
}

/// A `DiffeomorphicMap` (no prealignment): displacement fields on their grid, and the
/// domain / codomain sampling.
#[derive(Clone, Debug)]
pub struct DiffeomorphicMap {
    pub disp_shape: Shape,
    pub disp_grid2world: Affine,
    pub disp_world2grid: Affine,
    pub domain_shape: Shape,
    pub domain_grid2world: Affine,
    pub domain_world2grid: Affine,
    pub codomain_shape: Shape,
    pub codomain_grid2world: Affine,
    pub forward: Vec<f32>,
    pub backward: Vec<f32>,
    pub is_inverse: bool,
}

impl DiffeomorphicMap {
    fn new(
        disp_shape: Shape,
        disp_g2w: Affine,
        domain_shape: Shape,
        domain_g2w: Affine,
        codomain_shape: Shape,
        codomain_g2w: Affine,
    ) -> crate::Result<Self> {
        let n = 3 * disp_shape.iter().product::<usize>();
        Ok(DiffeomorphicMap {
            disp_shape,
            disp_grid2world: disp_g2w,
            disp_world2grid: inv_or(&disp_g2w, "displacement grid")?,
            domain_shape,
            domain_grid2world: domain_g2w,
            domain_world2grid: inv_or(&domain_g2w, "domain grid")?,
            codomain_shape,
            codomain_grid2world: codomain_g2w,
            forward: vec![0.0; n],
            backward: vec![0.0; n],
            is_inverse: false,
        })
    }

    /// `transform_inverse(image, out_shape, out_grid2world)` of a map that is not itself an
    /// inverse (`_warp_backward`, linear).
    fn warp_backward(
        &self,
        image: &[f32],
        ishape: Shape,
        out_shape: Shape,
        out_g2w: &Affine,
    ) -> Vec<f32> {
        let w = self.domain_world2grid;
        let idx_in = dot(&self.disp_world2grid, out_g2w);
        let idx_out = dot(&w, out_g2w);
        warp(
            image,
            ishape,
            &self.backward,
            self.disp_shape,
            &idx_in,
            &idx_out,
            &w,
            out_shape,
        )
    }

    /// `expand_fields(expand_factors, new_shape)`.
    fn expand(&mut self, factors: [f64; 3], new_shape: Shape) -> crate::Result<()> {
        self.forward = resample_field(&self.forward, self.disp_shape, factors, new_shape);
        self.backward = resample_field(&self.backward, self.disp_shape, factors, new_shape);
        let ext: Affine = [
            [factors[0], 0.0, 0.0, 0.0],
            [0.0, factors[1], 0.0, 0.0],
            [0.0, 0.0, factors[2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        self.disp_grid2world = dot(&self.disp_grid2world, &ext);
        self.disp_world2grid = inv_or(&self.disp_grid2world, "displacement grid")?;
        self.disp_shape = new_shape;
        Ok(())
    }

    /// `transform_points_inverse(points)` (no `coord2world` / `world2coord`): world
    /// positions through the map's inverse.
    pub fn transform_points_inverse(&self, points: &[[f64; 3]]) -> Vec<[f64; 3]> {
        // `_transform_coordinates(inverse=not is_inverse)`
        let field = if self.is_inverse {
            &self.forward
        } else {
            &self.backward
        };
        warp_coordinates(
            points,
            field,
            self.disp_shape,
            None,
            None,
            &self.disp_world2grid,
        )
    }
}

const ENERGY_WINDOW: usize = 12;
const OPT_TOL: f64 = 1e-5;

/// Python's `sum()` of floats (CPython ≥ 3.12): Neumaier-compensated, the correction added
/// at the end when it is nonzero and finite.
fn py_sum(v: &[f64]) -> f64 {
    let Some((&first, rest)) = v.split_first() else {
        return 0.0;
    };
    // the int start: 0 + v[0]
    let mut f = 0.0 + first;
    let mut c = 0.0;
    for &x in rest {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// `_get_energy_derivative`: the last `ENERGY_WINDOW` energies over minus their (Python,
/// compensated) sum's magnitude, fitted by least squares with a quadratic (`npl.solve` of the normal
/// equations, `X.dot(y)` a `dgemv`), its slope at the window's middle.
pub fn energy_derivative(energy: &[f64]) -> f64 {
    let n = energy.len();
    let mut y: Vec<f64> = energy[n - ENERGY_WINDOW..].to_vec();
    let mut ss = py_sum(&y);
    if ss != 0.0 {
        if ss > 0.0 {
            ss = -ss;
        }
        y.iter_mut().for_each(|v| *v /= ss);
    }
    // X = [x², x, 1] over x = 0..12 (int64; its Gram matrix is exact)
    let w = ENERGY_WINDOW;
    let x: Vec<[f64; 3]> = (0..w).map(|i| [(i * i) as f64, i as f64, 1.0]).collect();
    let xt: Vec<f64> = (0..3)
        .flat_map(|r| x.iter().map(move |row| row[r]))
        .collect();
    let xt_ref = &xt;
    let xx: Vec<f64> = (0..3)
        .flat_map(|r| {
            (0..3).map(move |c| {
                (0..w)
                    .map(|i| (xt_ref[r * w + i] as i64) * (xt_ref[c * w + i] as i64))
                    .sum::<i64>() as f64
            })
        })
        .collect();
    let beta = if crate::fused() {
        let b = rlx_linalg::numpy::dot_mv(rlx_linalg::numpy::View::c(&xt, 3, w), &y, 1);
        let Ok(beta) = rlx_cpu::numpy_blas::dgesv_numpy(&xx, &b, 3) else {
            return f64::NAN;
        };
        beta
    } else {
        // the Linux wheels: OpenBLAS's `dgemv` and one-right-hand-side `dgesv`
        let mut b = vec![0.0f64; 3];
        assert!(rlx_cpu::numpy_openblas::dgemv(
            101, 111, 3, w, &xt, w, &y, 1, &mut b, 1
        ));
        let mut a_col: Vec<f64> = (0..9).map(|k| xx[(k % 3) * 3 + k / 3]).collect();
        if rlx_cpu::numpy_openblas::dgesv(3, &mut a_col, &mut b) != Some(0) {
            return f64::NAN;
        }
        b
    };
    let x0 = 0.5 * w as f64;
    2.0 * beta[0] * x0 + beta[1]
}

/// `CCMetric(3, sigma_diff, radius)` and `SymmetricDiffeomorphicRegistration(metric,
/// level_iters)` with dipy's other defaults (`step_length=0.25`, `ss_sigma_factor=0.2`,
/// `inv_iter=20`, `inv_tol=1e-3`, `opt_tol=1e-5`, energy window 12).
pub struct Sdr {
    pub sigma_diff: f64,
    pub radius: usize,
    pub level_iters: Vec<usize>,
}

impl Sdr {
    /// `optimize(static, moving, static_grid2world, moving_grid2world, prealign=None)` of two
    /// float64 volumes (cast to float32): the static-to-moving map.
    pub fn optimize(
        &self,
        stat: &[f64],
        sshape: Shape,
        moving: &[f64],
        mshape: Shape,
        static_g2w: &Affine,
        moving_g2w: &Affine,
    ) -> crate::Result<DiffeomorphicMap> {
        Ok(self
            .optimize_profiled(stat, sshape, moving, mshape, static_g2w, moving_g2w)?
            .0)
    }

    /// [`Self::optimize`] and `full_energy_profile` (each iteration's energy, levels in turn).
    pub fn optimize_profiled(
        &self,
        stat: &[f64],
        sshape: Shape,
        moving: &[f64],
        mshape: Shape,
        static_g2w: &Affine,
        moving_g2w: &Affine,
    ) -> crate::Result<(DiffeomorphicMap, Vec<f64>)> {
        let mut profile = Vec::new();
        let levels = self.level_iters.len();
        let (step_length, ss_sigma_factor, inv_iter, inv_tol) = (0.25, 0.2, 20, 1e-3);
        let s32: Vec<f32> = stat.iter().map(|&x| x as f32).collect();
        let m32: Vec<f32> = moving.iter().map(|&x| x as f32).collect();
        let static_spacing = spacings(static_g2w);
        let moving_spacing = spacings(moving_g2w);
        // static_direction: the grid2world's 3×3 block over its voxel sizes
        let mut direction = EYE;
        for i in 0..3 {
            for j in 0..3 {
                direction[i][j] = static_g2w[i][j] * (1.0 / static_spacing[j]);
            }
        }
        let moving_ss = ScaleSpace::new(
            &m32,
            mshape,
            levels,
            moving_g2w,
            moving_spacing,
            ss_sigma_factor,
        )?;
        let static_ss = ScaleSpace::new(
            &s32,
            sshape,
            levels,
            static_g2w,
            static_spacing,
            ss_sigma_factor,
        )?;
        let (disp_shape, disp_g2w) = (static_ss.shapes[levels - 1], static_ss.affines[levels - 1]);
        let mut static_to_ref = DiffeomorphicMap::new(
            disp_shape,
            disp_g2w,
            sshape,
            *static_g2w,
            sshape,
            *static_g2w,
        )?;
        let mut moving_to_ref = DiffeomorphicMap::new(
            disp_shape,
            disp_g2w,
            mshape,
            *moving_g2w,
            sshape,
            *static_g2w,
        )?;
        for level in (0..levels).rev() {
            if level < levels - 1 {
                let f = static_ss.expand_factors(level + 1, level);
                let ns = static_ss.shapes[level];
                static_to_ref.expand(f, ns)?;
                moving_to_ref.expand(f, ns)?;
            }
            let mut energy_list: Vec<f64> = Vec::new();
            let mut derivative = f64::INFINITY;
            let mut niter = 0;
            while niter < self.level_iters[levels - 1 - level] && OPT_TOL < derivative {
                niter += 1;
                let cur_shape = static_ss.shapes[level];
                let cur_g2w = static_ss.affines[level];
                let cur_w2g = static_ss.affine_invs[level];
                let cur_sp = static_ss.spacings[level];
                let wstatic = static_to_ref.warp_backward(
                    &static_ss.images[level],
                    sshape,
                    cur_shape,
                    &cur_g2w,
                );
                let wmoving = moving_to_ref.warp_backward(
                    &moving_ss.images[level],
                    mshape,
                    cur_shape,
                    &cur_g2w,
                );
                // CCMetric.initialize_iteration
                let factors = precompute_factors(&wstatic, &wmoving, cur_shape, self.radius);
                let grad = |img: &[f32]| -> Vec<f32> {
                    let mut g = np_gradient(img, cur_shape);
                    for v in g.as_chunks_mut::<3>().0 {
                        for t in 0..3 {
                            v[t] = (f64::from(v[t]) / cur_sp[t]) as f32;
                        }
                    }
                    reorient(&mut g, &direction);
                    g
                };
                let grad_moving = grad(&wmoving);
                let grad_static = grad(&wstatic);
                let step = |g: &[f32], forward: bool| -> (Vec<f32>, f64) {
                    let (mut d, energy) =
                        cc_step_energy(g, &factors, cur_shape, self.radius, forward);
                    for t in 0..3 {
                        let comp: Vec<f32> = d.iter().skip(t).step_by(3).copied().collect();
                        let sm = gaussian_filter(&comp, cur_shape, [self.sigma_diff; 3]);
                        for (v, x) in sm.into_iter().enumerate() {
                            d[3 * v + t] = x;
                        }
                    }
                    // __set_no_boundary_displacement
                    let [ns, nr, nc] = cur_shape;
                    for s in 0..ns {
                        for r in 0..nr {
                            for c in 0..nc {
                                if s == 0
                                    || s == ns - 1
                                    || r == 0
                                    || r == nr - 1
                                    || c == 0
                                    || c == nc - 1
                                {
                                    let v = (s * nr + r) * nc + c;
                                    d[3 * v..3 * v + 3].copy_from_slice(&[0.0; 3]);
                                }
                            }
                        }
                    }
                    // nrm = sqrt(sum((step / spacing) ** 2, -1)).max()
                    let mut nrm = f64::NEG_INFINITY;
                    for v in d.as_chunks::<3>().0 {
                        let sq: [f64; 3] = std::array::from_fn(|t| {
                            let x = f64::from(v[t]) / cur_sp[t];
                            x * x
                        });
                        let m = (sq[0] + sq[1] + sq[2]).sqrt();
                        if m > nrm || m.is_nan() {
                            nrm = m;
                        }
                    }
                    if nrm > 0.0 {
                        d.iter_mut().for_each(|x| *x = (f64::from(*x) / nrm) as f32);
                    }
                    (d, energy)
                };
                let (fw, fw_energy) = step(&grad_static, true);
                compose(
                    &mut static_to_ref.forward,
                    cur_shape,
                    &fw,
                    cur_shape,
                    Some(&cur_w2g),
                    step_length,
                    None,
                );
                // compute_backward keeps its energy local: get_energy() is the forward one again
                let (bw, _) = step(&grad_moving, false);
                let bw_energy = fw_energy;
                compose(
                    &mut moving_to_ref.forward,
                    cur_shape,
                    &bw,
                    cur_shape,
                    Some(&cur_w2g),
                    step_length,
                    None,
                );
                derivative = f64::INFINITY;
                if energy_list.len() >= ENERGY_WINDOW {
                    derivative = energy_derivative(&energy_list);
                }
                energy_list.push(fw_energy + bw_energy);
                // __invert_models
                static_to_ref.backward = invert_fixed_point(
                    &static_to_ref.forward,
                    cur_shape,
                    &cur_w2g,
                    cur_sp,
                    inv_iter,
                    inv_tol,
                    Some(&static_to_ref.backward),
                );
                moving_to_ref.backward = invert_fixed_point(
                    &moving_to_ref.forward,
                    cur_shape,
                    &cur_w2g,
                    cur_sp,
                    inv_iter,
                    inv_tol,
                    Some(&moving_to_ref.backward),
                );
                static_to_ref.forward = invert_fixed_point(
                    &static_to_ref.backward,
                    cur_shape,
                    &cur_w2g,
                    cur_sp,
                    inv_iter,
                    inv_tol,
                    Some(&static_to_ref.forward),
                );
                moving_to_ref.forward = invert_fixed_point(
                    &moving_to_ref.backward,
                    cur_shape,
                    &cur_w2g,
                    cur_sp,
                    inv_iter,
                    inv_tol,
                    Some(&moving_to_ref.forward),
                );
            }
            profile.extend(energy_list);
        }
        // moving_to_ref.warp_endomorphism(static_to_ref.inverse()).inverse()
        let shape = moving_to_ref.disp_shape;
        let w2g = moving_to_ref.disp_world2grid;
        let mut fwd = vec![0.0f32; moving_to_ref.forward.len()];
        let mut d1 = moving_to_ref.forward.clone();
        compose(
            &mut d1,
            shape,
            &static_to_ref.backward,
            shape,
            Some(&w2g),
            1.0,
            Some(&mut fwd),
        );
        let mut bwd = vec![0.0f32; moving_to_ref.forward.len()];
        let mut d2i = static_to_ref.forward.clone();
        compose(
            &mut d2i,
            shape,
            &moving_to_ref.backward,
            shape,
            Some(&w2g),
            1.0,
            Some(&mut bwd),
        );
        let mut out = moving_to_ref;
        out.forward = fwd;
        out.backward = bwd;
        out.is_inverse = true;
        Ok((out, profile))
    }
}
