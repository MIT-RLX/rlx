// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device / subdevice lifecycle against a live nvidia.ko. Returns early on
//! hosts without `/dev/nvidiactl`.

#![cfg(target_os = "linux")]

use rlx_nvrm::abi::{
    COMPUTE_CLASSES, NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE,
    Nv0080GpuGetClasslistV2,
};
use rlx_nvrm::rm::Ctl;

fn ctl() -> Option<Ctl> {
    if !std::path::Path::new("/dev/nvidiactl").exists() {
        eprintln!("no /dev/nvidiactl — skipping");
        return None;
    }
    Some(Ctl::open().expect("nvidiactl present but RM handshake failed"))
}

#[test]
fn device_objects_free_and_reallocate() {
    let Some(ctl) = ctl() else { return };
    let client = ctl.client().unwrap();
    let ids = client.probed_gpu_ids().unwrap();
    ctl.attach_gpus(&ids).unwrap();
    let cards = ctl.card_info().unwrap();

    for card in cards.iter().filter(|c| ids.contains(&c.gpu_id)) {
        let inst = client.id_info(card.gpu_id).unwrap().device_instance;

        // Free explicitly so a failed free surfaces here instead of being
        // discarded by `Drop`. RM answers NV_OK to freeing an unknown handle,
        // so release is checked by a control on the freed device, which must
        // be refused.
        let gpu = client.open_gpu(card.minor_number, inst).unwrap();
        let device = gpu.device();
        gpu.close().unwrap();
        let mut p = Nv0080GpuGetClasslistV2 {
            num_classes: 0,
            class_list: [0; NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE],
        };
        assert!(
            ctl.control(
                client.handle(),
                device,
                NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2,
                &mut p
            )
            .is_err()
        );

        // A fresh open still answers controls.
        let gpu = client.open_gpu(card.minor_number, inst).unwrap();
        assert!(!gpu.name().unwrap().is_empty());
        let compute = gpu.compute_class().unwrap();
        assert!(
            compute.is_some_and(|c| COMPUTE_CLASSES.contains(&c)),
            "no known compute class in {:x?}",
            gpu.classes().unwrap()
        );
    }
}
