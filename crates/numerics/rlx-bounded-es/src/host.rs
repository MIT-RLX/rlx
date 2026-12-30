// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The host sampler: f64, any closure as the model.

use rlx_rng::numpy::RandomState;

/// Settings of a bounded extremum seeking run (Algorithm 1 of the paper).
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedEs {
    /// Start time.
    pub t0: f64,
    /// End time.
    pub t1: f64,
    /// Base dither frequency; coordinate `i` is dithered at `omega * ratios[i]`.
    pub omega: f64,
    /// Gain on `J` inside the phase.
    pub k: f64,
    /// Dither power. `k * alpha` sets the strength of the emerging drift.
    pub alpha: f64,
    /// One distinct positive number per coordinate; `None` spaces them evenly
    /// over `[1, 1.75]`.
    pub ratios: Option<Vec<f64>>,
    /// Time steps per period of the fastest dither (10 or more).
    pub steps_per_period: usize,
    /// Noise seed. The host samplers draw `np.random.RandomState(seed)`'s
    /// stream; `DeviceSampler` seeds its in-graph noise from it.
    pub seed: u32,
    /// Also keep the chains every so many steps (host samplers only).
    pub record_every: Option<usize>,
}

/// Dither frequencies and time grid of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule {
    /// One frequency per coordinate.
    pub omega: Vec<f64>,
    /// Time step.
    pub dt: f64,
    /// Number of steps, each one evaluation of `J` per chain.
    pub steps: usize,
}

type DriftFn<'a> = dyn Fn(&[f64], f64, &mut [f64]) + 'a;

/// The equation around the model: base drift `f(x, t)` and diffusion `g(t)`.
pub struct Sde<'a> {
    drift: Option<Box<DriftFn<'a>>>,
    diffusion: Box<dyn Fn(f64) -> f64 + 'a>,
}

impl<'a> Sde<'a> {
    /// No base drift, `g = √2`: with `k = α = 1` the chains sample `e^{-J}`.
    pub fn langevin() -> Self {
        Self::new(|_| std::f64::consts::SQRT_2)
    }

    /// No base drift and the diffusion coefficient `g(t)`.
    pub fn new(diffusion: impl Fn(f64) -> f64 + 'a) -> Self {
        Self {
            drift: None,
            diffusion: Box::new(diffusion),
        }
    }

    /// Add a base drift: `f(x, t, out)` writes one value per element of `x`
    /// (`[n, d]`, row-major) into `out`.
    pub fn with_drift(mut self, f: impl Fn(&[f64], f64, &mut [f64]) + 'a) -> Self {
        self.drift = Some(Box::new(f));
        self
    }
}

/// What a host run returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    /// The chains at `t1`, `[n, d]` row-major.
    pub x: Vec<f64>,
    /// Steps taken, each one evaluation of the model per chain.
    pub steps: usize,
    /// Time step.
    pub dt: f64,
    /// Recorded times; the last is `t1`.
    pub times: Vec<f64>,
    /// The chains at each recorded time.
    pub path: Vec<Vec<f64>>,
}

impl BoundedEs {
    /// A run over `[t0, t1]` at base frequency `omega`, with `k = α = 1`, ten
    /// steps per period and seed 0.
    pub fn new(t0: f64, t1: f64, omega: f64) -> Self {
        Self {
            t0,
            t1,
            omega,
            k: 1.0,
            alpha: 1.0,
            ratios: None,
            steps_per_period: 10,
            seed: 0,
            record_every: None,
        }
    }

    /// Set the gains `k` and `alpha`.
    pub fn gains(mut self, k: f64, alpha: f64) -> Self {
        self.k = k;
        self.alpha = alpha;
        self
    }

    /// Set the noise seed.
    pub fn seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Frequencies and time grid for `d` coordinates.
    ///
    /// # Panics
    /// On settings that describe no run: an empty or reversed time span, a
    /// non-positive frequency, a negative `alpha`, fewer than 3 steps per
    /// period, or `ratios` that are not `d` distinct positive numbers (equal
    /// frequencies mix the gradients of their coordinates).
    pub fn schedule(&self, d: usize) -> Schedule {
        assert!(d > 0, "bounded ES: chains need at least one coordinate");
        assert!(
            self.t1 > self.t0 && (self.t1 - self.t0).is_finite(),
            "bounded ES: need t0 < t1, got {} and {}",
            self.t0,
            self.t1
        );
        assert!(
            self.omega > 0.0 && self.omega.is_finite(),
            "bounded ES: omega must be positive, got {}",
            self.omega
        );
        assert!(
            self.alpha >= 0.0 && self.alpha.is_finite() && self.k.is_finite(),
            "bounded ES: need finite k and alpha >= 0"
        );
        assert!(
            self.steps_per_period >= 3,
            "bounded ES: {} steps per period cannot resolve the dither",
            self.steps_per_period
        );
        let omega: Vec<f64> = match &self.ratios {
            Some(r) => {
                assert_eq!(r.len(), d, "bounded ES: one ratio per coordinate");
                let mut sorted = r.clone();
                sorted.sort_by(f64::total_cmp);
                assert!(
                    sorted[0] > 0.0
                        && sorted[d - 1].is_finite()
                        && sorted.windows(2).all(|w| w[0] < w[1]),
                    "bounded ES: ratios must be distinct positive numbers"
                );
                r.iter().map(|r| self.omega * r).collect()
            }
            None => {
                let step = 0.75 / (d.max(2) - 1) as f64;
                (0..d)
                    .map(|i| self.omega * (1.0 + i as f64 * step))
                    .collect()
            }
        };
        let fastest = omega.iter().copied().fold(0.0, f64::max);
        let span = self.t1 - self.t0;
        let steps = (span * self.steps_per_period as f64 * fastest / std::f64::consts::TAU).ceil();
        Schedule {
            omega,
            dt: span / steps,
            steps: steps as usize,
        }
    }

    /// Run the sampler from `x0` (`[n, d]`, row-major).
    ///
    /// `value(x, t, out)` writes `J` of each of the `n` chains into `out`. It
    /// is called once per step and is the only contact with the model; an
    /// additive constant in `J` does not change what is sampled.
    pub fn sample(
        &self,
        x0: &[f64],
        d: usize,
        sde: &Sde,
        mut value: impl FnMut(&[f64], f64, &mut [f64]),
    ) -> Run {
        let s = self.schedule(d);
        let mut j = vec![0.0; x0.len() / d];
        self.integrate(x0, d, &s, sde, |x, t, g, drift| {
            value(x, t, &mut j);
            for (row, &j) in drift.chunks_exact_mut(d).zip(&j) {
                for (out, &w) in row.iter_mut().zip(&s.omega) {
                    *out = g * (self.alpha * w).sqrt() * (w * t + self.k * j).cos();
                }
            }
        })
    }

    /// Integrate the `ω → ∞` limit, `dx = [f − (kα/2) g² ∇J] dt + g dW`, on
    /// the same time grid and, for the same seed, with the same noise as
    /// [`sample`](Self::sample). `grad(x, t, out)` writes `∇J`, `[n, d]`.
    pub fn sample_averaged(
        &self,
        x0: &[f64],
        d: usize,
        sde: &Sde,
        mut grad: impl FnMut(&[f64], f64, &mut [f64]),
    ) -> Run {
        let s = self.schedule(d);
        let gain = -(self.k * self.alpha / 2.0);
        self.integrate(x0, d, &s, sde, |x, t, g, drift| {
            grad(x, t, drift);
            for v in drift {
                *v *= gain * g * g;
            }
        })
    }

    /// Euler–Maruyama; `model_drift(x, t, g, out)` overwrites `out`.
    fn integrate(
        &self,
        x0: &[f64],
        d: usize,
        s: &Schedule,
        sde: &Sde,
        mut model_drift: impl FnMut(&[f64], f64, f64, &mut [f64]),
    ) -> Run {
        assert_eq!(x0.len() % d, 0, "bounded ES: x0 must be [n, d]");
        assert_ne!(self.record_every, Some(0), "bounded ES: record_every is 0");
        let mut x = x0.to_vec();
        let mut drift = vec![0.0; x.len()];
        let mut base = vec![0.0; x.len()];
        let mut rng = RandomState::new(self.seed);
        let (mut times, mut path) = (Vec::new(), Vec::new());
        let sqrt_dt = s.dt.sqrt();
        for m in 0..s.steps {
            let t = self.t0 + m as f64 * s.dt;
            if self.record_every.is_some_and(|r| m.is_multiple_of(r)) {
                times.push(t);
                path.push(x.clone());
            }
            let g = (sde.diffusion)(t);
            model_drift(&x, t, g, &mut drift);
            if let Some(f) = &sde.drift {
                f(&x, t, &mut base);
                for (v, b) in drift.iter_mut().zip(&base) {
                    *v += b;
                }
            }
            for (x, v) in x.iter_mut().zip(&drift) {
                *x += v * s.dt + g * sqrt_dt * rng.standard_normal();
            }
        }
        times.push(self.t1);
        path.push(x.clone());
        Run {
            x,
            steps: s.steps,
            dt: s.dt,
            times,
            path,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_matches_the_readme_run() {
        let s = BoundedEs::new(0.0, 5.0, 1000.0).schedule(2);
        assert_eq!(s.omega, [1000.0, 1750.0]);
        assert_eq!(s.steps, 13927);
    }

    #[test]
    #[should_panic(expected = "distinct")]
    fn equal_frequencies_are_rejected() {
        let mut es = BoundedEs::new(0.0, 1.0, 100.0);
        es.ratios = Some(vec![1.0, 1.0]);
        es.schedule(2);
    }
}
