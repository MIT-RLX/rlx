// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Forward latency of the paper's benchmark configurations (batch 16, F32)
//! on every enabled device: `min / median` ms over `ITERS` calls, plus a
//! one-matmul graph as the per-call runtime floor. The minimum is the
//! figure least disturbed by other load on the machine.
//!
//! `just throttle && cargo run --release -p rlx-bispectrum --features metal,mlx,gpu --example bispectrum_bench [filter]`
//!
//! An optional argument restricts the modules to names containing it; each
//! result is also printed as `csv,<module>,<device>,<min_ms>,<median_ms>`.
//! On CUDA a `Cuda-resident` row times the same graph with its input kept on
//! the device and its result left there, as PyTorch's GPU benchmark runs.

use rlx_bispectrum::{Bispectrum, CnOnCn, DnOnDn, OctaOnOcta, So2OnDisk, So3OnS2, TorusOnTorus};
use rlx_ir::infer::GraphExt;
use rlx_ir::{DType, Graph, Shape, Tick};
use rlx_runtime::{Device, Session};

const BATCH: usize = 16;
const ITERS: usize = 300;

/// `(min, median)` ms of `ITERS` timed runs after a warm-up.
fn time(graph: Graph, device: Device, f: &[f32]) -> (f64, f64) {
    let mut s = Session::new(device).compile(graph);
    for _ in 0..20 {
        let _ = s.run(&[("f", f)]);
    }
    let mut ms: Vec<f64> = (0..ITERS)
        .map(|_| {
            let t = Tick::now();
            let _ = s.run(&[("f", f)]);
            Tick::now().elapsed_ns(t) as f64 / 1e6
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    (ms[0], ms[ITERS / 2])
}

/// [`time`] with the input kept on the device and the result left there, as
/// PyTorch's GPU tensors are: no host↔device copies, one sync per call.
/// CUDA only: it is the backend whose run waits for the device even when no
/// output is read (wgpu returns once the work is submitted, so a timing there
/// would leave the GPU time out). Panics if the resident result differs from
/// a plain run's.
fn time_resident(graph: Graph, device: Device, f: &[f32]) -> Option<(f64, f64)> {
    let mut s = Session::new(device).compile(graph);
    let want = s.run(&[("f", f)]);
    if !s.bind_gpu_handle("f", f)
        || !s.stage_bound_gpu_handles_to_arena()
        || !s.prepare_resident_gpu_handle("f")
    {
        return None;
    }
    for _ in 0..20 {
        let _ = s.run_read_outputs(&[], Some(&[]));
    }
    let mut ms: Vec<f64> = (0..ITERS)
        .map(|_| {
            let t = Tick::now();
            let _ = s.run_read_outputs(&[], Some(&[]));
            Tick::now().elapsed_ns(t) as f64 / 1e6
        })
        .collect();
    assert_eq!(
        s.run_read_outputs(&[], None),
        want,
        "{device:?}: resident result"
    );
    ms.sort_by(f64::total_cmp);
    Some((ms[0], ms[ITERS / 2]))
}

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let modules: Vec<(&str, Box<dyn Fn() -> Box<dyn Bispectrum>>)> = vec![
        (
            "CnonCn C_128",
            Box::new(|| Box::new(CnOnCn::new(128, true).unwrap())),
        ),
        (
            "TorusOnTorus 32x32",
            Box::new(|| Box::new(TorusOnTorus::new(&[32, 32], true).unwrap())),
        ),
        (
            "DnonDn D_32",
            Box::new(|| Box::new(DnOnDn::new(32, true).unwrap())),
        ),
        (
            "SO2onDisk L=16",
            Box::new(|| Box::new(So2OnDisk::new(16, None, true).unwrap())),
        ),
        (
            "SO3onS2 L=16 64x128",
            Box::new(|| Box::new(So3OnS2::new(16, 64, 128, true).unwrap())),
        ),
        (
            "OctaonOcta",
            Box::new(|| Box::new(OctaOnOcta::new(true).unwrap())),
        ),
    ];
    let devices: Vec<Device> = [
        (true, Device::Cpu),
        (cfg!(feature = "metal"), Device::Metal),
        (cfg!(feature = "mlx"), Device::Mlx),
        (cfg!(feature = "gpu"), Device::Gpu),
        (cfg!(feature = "vulkan"), Device::Vulkan),
        (cfg!(feature = "cuda"), Device::Cuda),
    ]
    .into_iter()
    .filter(|&(on, d)| on && rlx_runtime::is_available(d))
    .map(|(_, d)| d)
    .collect();

    println!(
        "{:<22} {:>6} {:>6}  min / median ms per device",
        "module", "coefs", "input"
    );
    let mut row = format!("{:<22} {:>6} {:>6} ", "floor: [16,128]@[128,128]", "-", 128);
    for &device in &devices {
        let mut g = Graph::new("floor");
        let x = g.input("f", Shape::new(&[BATCH, 128], DType::F32));
        let w = g.full(&[128, 128], 0.5, DType::F32);
        let y = g.mm(x, w);
        g.set_outputs(vec![y]);
        let (lo, med) = time(g, device, &vec![0.1; BATCH * 128]);
        row += &format!(" {device:?}={lo:.3}/{med:.3}");
        println!("csv,floor,{device:?},{lo:.4},{med:.4}");
    }
    println!("{row}");

    for (name, make) in &modules {
        if !name.contains(filter.as_str()) {
            continue;
        }
        let bsp = make();
        let f: Vec<f32> = (0..BATCH * bsp.input_len())
            .map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let mut row = format!(
            "{name:<22} {:>6} {:>6} ",
            bsp.output_size(),
            bsp.input_len()
        );
        for &device in &devices {
            let (lo, med) = time(bsp.graph(BATCH, DType::F32), device, &f);
            row += &format!(" {device:?}={lo:.3}/{med:.3}");
            println!("csv,{name},{device:?},{lo:.4},{med:.4}");
            if device == Device::Cuda
                && let Some((lo, med)) = time_resident(bsp.graph(BATCH, DType::F32), device, &f)
            {
                row += &format!(" {device:?}-resident={lo:.3}/{med:.3}");
                println!("csv,{name},{device:?}-resident,{lo:.4},{med:.4}");
            }
        }
        println!("{row}");
    }
}
