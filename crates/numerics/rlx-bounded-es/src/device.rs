// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device-resident sampler over [`step_graph`].

use rlx_ir::{Graph, RngOptions};
use rlx_rng::numpy::RandomState;
use rlx_rng::splitmix64;
use rlx_runtime::{CompileOptions, CompiledGraph, Device, Session};

use crate::graph::{EsGraph, GraphError, Noise, io, step_graph};
use crate::{BoundedEs, Schedule};

/// How a [`DeviceSampler`] is compiled.
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    /// Sampler steps per run of the compiled graph. More steps per run mean
    /// fewer submissions, and `unroll` copies of the model to compile.
    pub unroll: usize,
    /// Where the noise is drawn; `None` takes the faster on the device as
    /// measured on a small model: in the graph on CUDA and Vulkan, uploaded
    /// elsewhere. [`Noise::Host`] gives the same chains on every backend.
    pub noise: Option<Noise>,
    /// Compile options for the step graph.
    pub options: CompileOptions,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            unroll: 16,
            noise: None,
            options: CompileOptions::new(),
        }
    }
}

/// Bounded extremum seeking with the model and the chains on a device, in f32.
///
/// Where the backend has GPU handles the chains stay resident: a run uploads
/// the schedule of its `unroll` steps (`≈ 2 d` floats a step) and, with
/// [`Noise::Host`], their noise; it reads nothing back until the end. Elsewhere the chains pass in and out per run.
pub struct DeviceSampler {
    compiled: CompiledGraph,
    n: usize,
    d: usize,
    unroll: usize,
    noise: Noise,
    k: f64,
    has_drift: bool,
    has_time: bool,
    resident: bool,
}

impl DeviceSampler {
    /// Compile the sampler around `value` and an optional `drift` graph (see
    /// [`step_graph`] for what they must look like). `k` is fixed here; every
    /// other setting is chosen per [`sample`](Self::sample).
    pub fn new(
        device: Device,
        value: &Graph,
        drift: Option<&Graph>,
        k: f64,
        config: DeviceConfig,
    ) -> Result<Self, GraphError> {
        let noise = config.noise.unwrap_or(match device {
            Device::Cuda | Device::Vulkan => Noise::Device,
            _ => Noise::Host,
        });
        let EsGraph {
            graph,
            n,
            d,
            unroll,
        } = step_graph(value, drift, k, config.unroll, noise)?;
        let has_time = graph.input_id(io::TIME).is_some();
        Ok(Self {
            compiled: Session::new(device).compile_with(graph, &config.options),
            n,
            d,
            unroll,
            noise,
            k,
            has_drift: drift.is_some(),
            has_time,
            resident: false,
        })
    }

    /// Load a param of the value or drift graph.
    pub fn set_param(&mut self, name: &str, data: &[f32]) {
        self.compiled.set_param(name, data);
    }

    /// Whether the last run kept the chains on the device.
    pub fn resident(&self) -> bool {
        self.resident
    }

    /// Run `es` from `x0` (`[n, d]`) with diffusion coefficient `g(t)`;
    /// returns the chains at `es.t1`.
    ///
    /// # Panics
    /// If `es.k` is not the gain the sampler was compiled for, if
    /// `es.record_every` is set, or on the settings [`BoundedEs::schedule`]
    /// rejects.
    pub fn sample(&mut self, es: &BoundedEs, x0: &[f32], g: impl Fn(f64) -> f64) -> Vec<f32> {
        assert_eq!(es.k, self.k, "bounded ES: compiled for another gain k");
        assert!(
            es.record_every.is_none(),
            "bounded ES: the device sampler records no path"
        );
        assert_eq!(
            x0.len(),
            self.n * self.d,
            "bounded ES: x0 must be [{}, {}]",
            self.n,
            self.d
        );
        let schedule = es.schedule(self.d);
        self.resident = self.compiled.capabilities().gpu_handles
            && self.compiled.bind_gpu_handle(io::CHAINS, x0)
            && self.compiled.set_gpu_handle_feed(io::CHAINS, 0);
        let mut x = if self.resident {
            Vec::new()
        } else {
            x0.to_vec()
        };
        let mut host_rng = RandomState::new(es.seed);
        let mut device_seed = u64::from(es.seed);
        let mut rows = Rows::default();
        for first in (0..schedule.steps).step_by(self.unroll) {
            rows.fill(es, &schedule, &g, first, self.unroll);
            let mut inputs: Vec<(&str, &[f32])> = vec![
                (io::PHASE, &rows.phase),
                (io::DITHER, &rows.dither),
                (io::SIGMA, &rows.sigma),
            ];
            if self.has_drift {
                inputs.push((io::DT, &rows.dt));
            }
            if self.has_time {
                inputs.push((io::TIME, &rows.time));
            }
            let noise: Vec<f32>;
            match self.noise {
                Noise::Host => {
                    noise = (0..self.unroll * x0.len())
                        .map(|_| host_rng.standard_normal() as f32)
                        .collect();
                    inputs.push((io::NOISE, &noise));
                }
                // The step graph's nodes differ by key only, so each run
                // needs a seed of its own; hashed, so that runs of nearby
                // user seeds do not share streams.
                Noise::Device => self
                    .compiled
                    .set_rng(RngOptions::philox(splitmix64(&mut device_seed))),
            }
            if self.resident {
                self.compiled.run_read_outputs(&inputs, Some(&[]));
            } else {
                inputs.push((io::CHAINS, &x));
                let out = self.compiled.run(&inputs).swap_remove(0);
                x = out;
            }
        }
        if self.resident {
            x = self
                .compiled
                .read_gpu_handle(io::CHAINS)
                .expect("bounded ES: backend lost the resident chains");
        }
        x
    }
}

/// The per-step inputs of one run.
#[derive(Default)]
struct Rows {
    phase: Vec<f32>,
    dither: Vec<f32>,
    sigma: Vec<f32>,
    dt: Vec<f32>,
    time: Vec<f32>,
}

impl Rows {
    /// Steps `first..first + unroll`. Rows past the end of the run have zero
    /// amplitudes, which leaves the chains where they are.
    fn fill(
        &mut self,
        es: &BoundedEs,
        s: &Schedule,
        g: &impl Fn(f64) -> f64,
        first: usize,
        unroll: usize,
    ) {
        for v in [
            &mut self.phase,
            &mut self.dither,
            &mut self.sigma,
            &mut self.dt,
            &mut self.time,
        ] {
            v.clear();
        }
        for m in first..first + unroll {
            let live = m < s.steps;
            let t = es.t0 + m.min(s.steps - 1) as f64 * s.dt;
            let (g, dt) = if live { (g(t), s.dt) } else { (0.0, 0.0) };
            for &w in &s.omega {
                self.phase
                    .push((w * t).rem_euclid(std::f64::consts::TAU) as f32);
                self.dither.push((g * (es.alpha * w).sqrt() * dt) as f32);
            }
            self.sigma.push((g * dt.sqrt()) as f32);
            self.dt.push(dt as f32);
            self.time.push(t as f32);
        }
    }
}
