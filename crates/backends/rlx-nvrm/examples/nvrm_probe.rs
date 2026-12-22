// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Talk to nvidia.ko without libcuda: version handshake, card table, root
//! client, attached GPU ids, then device + subdevice per GPU (name, compute
//! class).
//!
//! ```sh
//! cargo run -p rlx-nvrm --example nvrm_probe
//! ```

#[cfg(target_os = "linux")]
fn main() {
    match rlx_nvrm::probe() {
        Ok(p) => {
            println!("nvidia.ko {}", p.driver_version);
            for g in &p.gpus {
                println!(
                    "{}  compute class {}",
                    g.name.as_deref().unwrap_or("(not attached)"),
                    g.compute_class
                        .map_or_else(|| "none".to_owned(), |c| format!("{c:#06x}")),
                );
                println!(
                    "  gpu {:#x}  /dev/nvidia{}  {:04x}:{:02x}:{:02x}.{}  {:04x}:{:04x}  \
                     bar0 {:#x}+{:#x}  bar1 {:#x}+{:#x}  device_instance {:?}",
                    g.gpu_id,
                    g.minor,
                    g.pci_domain,
                    g.pci_bus,
                    g.pci_slot,
                    g.pci_function,
                    g.vendor_id,
                    g.device_id,
                    g.reg_address,
                    g.reg_size,
                    g.fb_address,
                    g.fb_size,
                    g.device_instance,
                );
            }
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rlx-nvrm drives nvidia.ko and runs on Linux only");
}
