// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Every enabled non-CPU backend vs the host f64 reference (forward) and vs
//! the CPU backend (reverse-mode gradient), F32.
//!
//! `cargo test -p rlx-bispectrum --features metal,mlx,gpu --test backends`

mod common;

use common::{rel_err, signal};
use rlx_bispectrum::{
    Bispectrum, CnOnCn, DnOnDn, FourierPath, OctaOnOcta, So2OnDisk, So3OnS2, TorusOnTorus,
};
use rlx_ir::DType;
use rlx_runtime::{Device, Session};

fn devices() -> Vec<Device> {
    [
        (cfg!(feature = "metal"), Device::Metal),
        (cfg!(feature = "mlx"), Device::Mlx),
        (cfg!(feature = "gpu"), Device::Gpu),
        (cfg!(feature = "vulkan"), Device::Vulkan),
        (cfg!(feature = "cuda"), Device::Cuda),
    ]
    .into_iter()
    .filter(|&(enabled, d)| enabled && rlx_runtime::is_available(d))
    .map(|(_, d)| d)
    .collect()
}

fn modules() -> Vec<(&'static str, Box<dyn Bispectrum>)> {
    vec![
        ("C16", Box::new(CnOnCn::new(16, true).unwrap())),
        ("C6 full", Box::new(CnOnCn::new(6, false).unwrap())),
        ("T8x8", Box::new(TorusOnTorus::new(&[8, 8], true).unwrap())),
        (
            "T4x8 fft",
            Box::new(
                TorusOnTorus::new(&[4, 8], true)
                    .unwrap()
                    .with_fourier(FourierPath::Fft)
                    .unwrap(),
            ),
        ),
        (
            "T2x4x8 fft",
            Box::new(
                TorusOnTorus::new(&[2, 4, 8], true)
                    .unwrap()
                    .with_fourier(FourierPath::Fft)
                    .unwrap(),
            ),
        ),
        (
            "C32 full fft",
            Box::new(
                CnOnCn::new(32, false)
                    .unwrap()
                    .with_fourier(FourierPath::Fft)
                    .unwrap(),
            ),
        ),
        (
            "T2x3x4",
            Box::new(TorusOnTorus::new(&[2, 3, 4], true).unwrap()),
        ),
        (
            "T3x5 full",
            Box::new(TorusOnTorus::new(&[3, 5], false).unwrap()),
        ),
        ("D8", Box::new(DnOnDn::new(8, true).unwrap())),
        ("O", Box::new(OctaOnOcta::new(true).unwrap())),
        ("D6 full", Box::new(DnOnDn::new(6, false).unwrap())),
        ("O full", Box::new(OctaOnOcta::new(false).unwrap())),
        (
            "Disk L=10 full",
            Box::new(So2OnDisk::new(10, None, false).unwrap()),
        ),
        (
            "Disk L=16",
            Box::new(So2OnDisk::new(16, None, true).unwrap()),
        ),
        ("SO3 L=6", Box::new(So3OnS2::new(6, 16, 32, true).unwrap())),
        (
            "SO3 L=5 8x8",
            Box::new(So3OnS2::new(5, 8, 8, true).unwrap()),
        ),
        (
            "SO3 full L=4",
            Box::new(So3OnS2::new(4, 12, 16, false).unwrap()),
        ),
    ]
}

fn loss_grad(bsp: &dyn Bispectrum, device: Device, f: &[f32], w: &[f64]) -> Vec<f32> {
    let (g, f_in) = common::weighted_loss_graph(bsp, w, DType::F32);
    let bwd = rlx_autodiff::grad_with_loss(&g, &[f_in]);
    let mut s = Session::new(device).compile(bwd);
    s.run(&[("f", f), ("d_output", &[1.0])]).swap_remove(1)
}

#[test]
fn backends_match_host_reference() {
    let devs = devices();
    if devs.is_empty() {
        eprintln!("no non-CPU backend enabled+available; enable --features metal/mlx/gpu/...");
        return;
    }
    const BATCH: usize = 4;
    for device in devs {
        for (name, bsp) in modules() {
            let n = bsp.output_len();
            let f = signal(BATCH * bsp.input_len(), 13);
            let want = bsp.eval(&f);
            let f32s: Vec<f32> = f.iter().map(|&v| v as f32).collect();
            let mut s = Session::new(device).compile(bsp.graph(BATCH, DType::F32));
            let got: Vec<f64> = s.run(&[("f", &f32s)])[0]
                .iter()
                .map(|&v| v as f64)
                .collect();
            for b in 0..BATCH {
                let r = b * n..(b + 1) * n;
                let e = rel_err(&got[r.clone()], &want[r]);
                assert!(e < 1e-4, "{device:?} {name} row {b}: rel err {e:.3e}");
            }

            let f1: Vec<f32> = f32s[..bsp.input_len()].to_vec();
            let w = signal(n, 17);
            let g_dev: Vec<f64> = loss_grad(bsp.as_ref(), device, &f1, &w)
                .iter()
                .map(|&v| v as f64)
                .collect();
            let g_cpu: Vec<f64> = loss_grad(bsp.as_ref(), Device::Cpu, &f1, &w)
                .iter()
                .map(|&v| v as f64)
                .collect();
            let e = rel_err(&g_dev, &g_cpu);
            assert!(
                e < 1e-4,
                "{device:?} {name}: gradient rel err vs CPU {e:.3e}"
            );
            eprintln!("{device:?} {name}: ok");
        }
    }
}
