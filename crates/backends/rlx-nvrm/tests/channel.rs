// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! A compute channel executes a pushbuffer: the host engine and the compute
//! engine each release a semaphore into CPU-visible memory. Returns early on
//! hosts without nvidia.ko + nvidia-uvm.

#![cfg(target_os = "linux")]

use std::time::{Duration, Instant};

use rlx_nvrm::abi::*;
use rlx_nvrm::channel::{Channel, method};
use rlx_nvrm::mem::{Buffer, Location, VaSpace};
use rlx_nvrm::rm::Ctl;

fn word(buf: &Buffer<'_>, offset: u64) -> u32 {
    let mut b = [0; 4];
    buf.read(offset, &mut b).unwrap();
    u32::from_le_bytes(b)
}

fn wait_for(buf: &Buffer<'_>, offset: u64, value: u32) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if word(buf, offset) == value {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    false
}

/// Host semaphore release of `payload` at `va`, then a compute-engine report
/// semaphore of `payload ^ !0` at `va + 16`.
fn semaphore_pushbuffer(compute_class: u32, va: u64, payload: u32) -> Vec<u32> {
    let compute_va = va + 16;
    vec![
        method(1, NVC7C0_SET_OBJECT, 1),
        compute_class,
        method(1, NVC7C0_SET_REPORT_SEMAPHORE_A, 4),
        (compute_va >> 32) as u32,
        compute_va as u32,
        payload ^ !0,
        NVC7C0_SET_REPORT_SEMAPHORE_D_OPERATION_RELEASE
            | NVC7C0_SET_REPORT_SEMAPHORE_D_STRUCTURE_SIZE_ONE_WORD,
        method(0, NVC56F_SEM_ADDR_LO, 5),
        va as u32,
        (va >> 32) as u32,
        payload,
        0,
        NVC56F_SEM_EXECUTE_OPERATION_RELEASE | NVC56F_SEM_EXECUTE_RELEASE_WFI_EN,
    ]
}

#[test]
fn gpu_executes_pushbuffers() {
    for dev in ["/dev/nvidiactl", "/dev/nvidia-uvm"] {
        if !std::path::Path::new(dev).exists() {
            eprintln!("no {dev} — skipping");
            return;
        }
    }
    let ctl = Ctl::open().unwrap();
    let client = ctl.client().unwrap();
    let ids = client.probed_gpu_ids().unwrap();
    ctl.attach_gpus(&ids).unwrap();
    let card = ctl
        .card_info()
        .unwrap()
        .into_iter()
        .find(|c| ids.contains(&c.gpu_id))
        .expect("an attached GPU");
    let inst = client.id_info(card.gpu_id).unwrap().device_instance;
    let gpu = client.open_gpu(card.minor_number, inst).unwrap();
    let space = VaSpace::new(&gpu).unwrap();
    let mut ch = Channel::new(&space).unwrap();

    let sem = space.alloc(4096, Location::Sysmem, true).unwrap();
    let cmd = space.alloc(4096, Location::Sysmem, true).unwrap();
    sem.write(0, &[0; 64]).unwrap();

    // Two rounds through the same channel: the second shows GPPut/GPGet
    // advance and the channel stays live after its first work.
    for (round, payload) in [(0u64, 0x1234_5678u32), (1, 0x9abc_def0)] {
        let pb = semaphore_pushbuffer(ch.compute_class(), sem.va() + round * 32, payload);
        let bytes: Vec<u8> = pb.iter().flat_map(|w| w.to_le_bytes()).collect();
        let off = round * 1024;
        cmd.write(off, &bytes).unwrap();
        ch.submit(cmd.va() + off, pb.len() as u32).unwrap();

        let host = round * 32;
        assert!(
            wait_for(&sem, host, payload),
            "round {round}: host semaphore = {:#x}, gp_get {} gp_put {}",
            word(&sem, host),
            ch.gp_get(),
            ch.gp_put()
        );
        assert!(
            wait_for(&sem, host + 16, payload ^ !0),
            "round {round}: compute semaphore = {:#x}",
            word(&sem, host + 16)
        );
        assert_eq!(
            ch.gp_get(),
            ch.gp_put(),
            "round {round}: GPFIFO not drained"
        );
    }
}
