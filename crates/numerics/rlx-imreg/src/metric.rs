// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! `dipy.align.imaffine.MutualInformationMetric` (dense sampling, no masks).

use crate::Shape;
use crate::linalg::{dot, inv, inv_or, spacings};
use crate::parzen::{Parzen, parzen_mi};
use crate::transforms::Transform;
use crate::vfields::{Affine, gradient, transform_affine};

pub struct MiMetric {
    pub transform: Transform,
    stat: Vec<f64>,
    sshape: Shape,
    moving: Vec<f64>,
    mshape: Shape,
    static_g2w: Affine,
    moving_w2g: Affine,
    moving_spacing: [f64; 3],
    starting: Option<Affine>,
    pub hist: Parzen,
}

impl MiMetric {
    /// `MutualInformationMetric(nbins).setup(transform, static, moving, static_grid2world,
    /// moving_grid2world, starting_affine)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nbins: usize,
        transform: Transform,
        stat: Vec<f64>,
        sshape: Shape,
        moving: Vec<f64>,
        mshape: Shape,
        static_g2w: Affine,
        moving_g2w: Affine,
        starting: Option<Affine>,
    ) -> crate::Result<Self> {
        let hist = Parzen::new(nbins, &stat, &moving);
        let moving_w2g = inv_or(&moving_g2w, "moving grid2world")?;
        Ok(MiMetric {
            transform,
            stat,
            sshape,
            moving,
            mshape,
            static_g2w,
            moving_w2g,
            moving_spacing: spacings(&moving_g2w),
            starting,
            hist,
        })
    }

    /// `distance_and_gradient(params)`: `-MI` and `-∇MI` (`inf` and zeros where the affine
    /// is not finite or not invertible).
    pub fn distance_and_gradient(&mut self, params: &[f64]) -> (f64, Vec<f64>) {
        let n = params.len();
        let mut current = self.transform.matrix(params);
        let mut s2p = self.static_g2w;
        if let Some(st) = &self.starting {
            current = dot(&current, st);
            s2p = dot(st, &self.static_g2w);
        }
        // AffineMap.set_affine: finite, and invertible
        if !current.iter().flatten().all(|v| v.is_finite()) || inv(&current).is_none() {
            return (f64::INFINITY, vec![0.0; n]);
        }
        let comp = dot(&self.moving_w2g, &dot(&current, &self.static_g2w));
        let moved = transform_affine(&self.moving, self.mshape, self.sshape, &comp);
        self.hist.update_pdfs(&self.stat, &moved);
        let g2w = dot(&current, &self.static_g2w);
        let (mgrad, _) = gradient(
            &self.moving,
            self.mshape,
            &self.moving_w2g,
            self.moving_spacing,
            self.sshape,
            &g2w,
        );
        self.hist.update_gradient(
            params,
            self.transform,
            &self.stat,
            &moved,
            self.sshape,
            &s2p,
            &mgrad,
        );
        let mut grad = vec![0.0; n];
        let mi = parzen_mi(&self.hist, Some(&mut grad));
        (-mi, grad.iter().map(|g| -g).collect())
    }
}
