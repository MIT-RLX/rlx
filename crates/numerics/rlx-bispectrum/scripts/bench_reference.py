# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0
"""PyTorch `bispectrum` latency on the configurations of `examples/bispectrum_bench.rs`.

    PYTHONPATH=<bispectrum>/src python bench_reference.py [--threads N] [--filter S]

Batch 16, float32, selective forward under `torch.inference_mode()` (on
CUDA the library replays a captured CUDA graph there); prints
`csv,<module>,<device>,<min_ms>,<median_ms>` like the Rust example (300
timed calls after 20 warm-up calls; GPU work is synchronized around each
call).
"""

import argparse
import time

import torch
from bispectrum import CnonCn, DnonDn, OctaonOcta, SO2onDisk, SO3onS2, TorusOnTorus

BATCH = 16
ITERS = 300
MODULES = [
    ('CnonCn C_128', lambda: CnonCn(128), (128,)),
    ('TorusOnTorus 32x32', lambda: TorusOnTorus((32, 32)), (32, 32)),
    ('DnonDn D_32', lambda: DnonDn(32), (64,)),
    ('SO2onDisk L=16', lambda: SO2onDisk(16), (16, 16)),
    ('SO3onS2 L=16 64x128', lambda: SO3onS2(lmax=16, nlat=64, nlon=128), (64, 128)),
    ('OctaonOcta', lambda: OctaonOcta(), (24,)),
]


def sync(device: str) -> None:
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


def bench(module, shape, device: str) -> tuple[float, float]:
    module = module.to(device=device, dtype=torch.float32)
    f = torch.randn(BATCH, *shape, device=device, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(20):
            module(f)
        sync(device)
        ms = []
        for _ in range(ITERS):
            t = time.perf_counter_ns()
            module(f)
            sync(device)
            ms.append((time.perf_counter_ns() - t) / 1e6)
    ms.sort()
    return ms[0], ms[ITERS // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--filter', default='')
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    devices = ['cpu']
    devices += ['mps'] if torch.backends.mps.is_available() else []
    devices += ['cuda'] if torch.cuda.is_available() else []
    print(f'torch {torch.__version__}, cpu threads {torch.get_num_threads()}')
    for name, make, shape in MODULES:
        if args.filter not in name:
            continue
        for device in devices:
            lo, med = bench(make(), shape, device)
            print(f'csv,{name},{device},{lo:.4f},{med:.4f}', flush=True)


if __name__ == '__main__':
    main()
