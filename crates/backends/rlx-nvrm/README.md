# rlx-nvrm

NVIDIA direct: a userspace driver over the nvidia.ko resource-manager (RM)
ioctls, with no `libcuda`.

## Why

`rlx-cuda` goes through the CUDA driver library, which owns memory, queues and
launches and adds host work to every kernel. This crate talks to the kernel
module directly, on the same interface `libcuda` uses, so allocation, GPFIFO
submission and QMD launch descriptors are ours. Kernels stay CUDA C → PTX →
SASS (NVRTC + `ptxas`). The kernel module stays loaded, so `rlx-cuda` runs
alongside for parity.

## State

| Stage | State |
|-------|-------|
| Control device, version handshake, card table, root client, GPU ids | complete — `probe()` |
| Device / subdevice objects, `/dev/nvidia<N>` register-fd | complete — `rm::Client::open_gpu` |
| UVM VA space, VRAM + sysmem allocation, unified CPU/GPU mappings | complete — `mem::VaSpace` |
| Compute channel (GPFIFO, doorbell), semaphores | complete — `channel::Channel` |
| Cubin load + QMD launch (Ampere / Ada) | not started |
| Graph executor on `rlx-gpu-kernels` | not started |

`SUPPORTED_OPS` is empty until the executor exists.

## Run

```sh
cargo test -p rlx-nvrm                       # ABI layout checks, any host
cargo run  -p rlx-nvrm --example nvrm_probe  # Linux + nvidia.ko
```

## ABI

The RM ioctl interface is not public or stable. Layouts follow NVIDIA's
open-gpu-kernel-modules headers; `src/abi.rs` pins every structure size in
tests, and the probe prints the module version it ran against.
