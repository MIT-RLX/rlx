// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! UVM VA space + VRAM/sysmem buffers against a live nvidia.ko and
//! nvidia-uvm. Returns early on hosts without them.

#![cfg(target_os = "linux")]

use rlx_nvrm::mem::{Location, VaSpace};
use rlx_nvrm::rm::Ctl;

const MIB: u64 = 1 << 20;

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

#[test]
fn buffers_round_trip_and_release() {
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

    // UVM must refuse to free a range it never created, or the release check
    // at the end would prove nothing.
    assert!(space.uvm_free(0x7e00_0000_0000).is_err());

    for (location, page) in [(Location::Vram, 2 * MIB), (Location::Sysmem, 4096)] {
        let buf = space.alloc(3 * MIB, location, true).unwrap();
        assert!(buf.is_cpu_mapped());
        assert_eq!(buf.size(), (3 * MIB).next_multiple_of(page));
        assert_eq!(buf.va() % page, 0, "{location:?} VA not page aligned");

        // Distinct patterns at the start, an unaligned middle, and flush with
        // the end, so a mapping that aliases or truncates shows up.
        let chunks = [
            (0u64, pattern(64 << 10, 1)),
            (MIB + 13, pattern(300_001, 2)),
            (buf.size() - 4096, pattern(4096, 3)),
        ];
        for (off, data) in &chunks {
            buf.write(*off, data).unwrap();
        }
        for (off, data) in &chunks {
            let mut back = vec![0; data.len()];
            buf.read(*off, &mut back).unwrap();
            assert!(back == *data, "{location:?} mismatch at {off:#x}");
        }
        assert!(buf.write(buf.size() - 1, &[0, 0]).is_err());

        let va = buf.va();
        drop(buf);
        assert!(
            space.uvm_free(va).is_err(),
            "{location:?} UVM range still present after drop"
        );
    }

    // GPU-only VRAM: mapped for the GPU, no CPU access, and distinct from a
    // CPU-visible buffer allocated alongside it.
    let gpu_only = space.alloc(64 * MIB, Location::Vram, false).unwrap();
    assert!(!gpu_only.is_cpu_mapped());
    assert!(gpu_only.write(0, &[1]).is_err());
    let host = space.alloc(MIB, Location::Sysmem, true).unwrap();
    let (a, b) = (gpu_only.va(), host.va());
    assert!(
        a + gpu_only.size() <= b || b + host.size() <= a,
        "buffers overlap"
    );
}
