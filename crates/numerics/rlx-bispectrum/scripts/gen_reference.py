# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Regenerate tests/data/reference.json from the `bispectrum` PyTorch library.

    PYTHONPATH=<bispectrum>/src python gen_reference.py

SO3onS2 needs `torch_harmonics` (see the bispectrum README for building it
from source on macOS).
Inputs are float64 standard normals; complex outputs are stored real-block
(all real parts, then all imaginary parts) per row, matching rlx.
"""

import json
from pathlib import Path

import torch
from bispectrum import CnonCn, DnonDn, OctaonOcta, SO2onDisk, SO3onS2, TorusOnTorus

BATCH = 2


def rows(t: torch.Tensor) -> list[list[float]]:
    t = t.detach()
    if t.is_complex():
        t = torch.cat([t.real, t.imag], dim=-1)
    return t.reshape(t.shape[0], -1).tolist()


def case(
    kind: str,
    params: dict,
    module,
    in_shape: tuple[int, ...],
    real_out: bool = False,
    inverse: bool = False,
):
    f = torch.randn(BATCH, *in_shape, dtype=torch.float64)
    beta = module(f)
    out = {'kind': kind, 'params': params, 'input': rows(f)}
    if inverse:
        # Consumes no randomness, so later cases keep their inputs.
        out['inverse'] = rows(module.invert(beta))
    if real_out and beta.is_complex():
        beta = beta.real
    out['output'] = rows(beta)
    return out


def main() -> None:
    torch.manual_seed(20261125)
    cases = []
    for n, sel in [(2, True), (7, True), (8, True), (6, False)]:
        cases.append(case('cn', {'n': n, 'selective': sel}, CnonCn(n, sel), (n,)))
    for ns, sel in [((4, 6), True), ((3, 4), False), ((2, 3, 4), True)]:
        mod = TorusOnTorus(ns, sel)
        cases.append(case('torus', {'ns': list(ns), 'selective': sel}, mod, ns))
    for n in [3, 4, 5, 6, 7, 8]:
        cases.append(case('dn', {'n': n}, DnonDn(n).double(), (2 * n,), inverse=True))
    cases.append(case('octa', {}, OctaonOcta().double(), (24,), real_out=True))
    for L, bl in [(8, None), (16, None), (12, 10.0)]:
        mod = SO2onDisk(L, bandlimit=bl).double()
        cases.append(case('disk', {'L': L, 'bandlimit': bl}, mod, (L, L), inverse=True))
    for lmax, nlat, nlon, sel in [
        (0, 4, 8, True),
        (4, 16, 32, True),
        (6, 24, 48, True),
        (8, 32, 64, True),
        (3, 12, 24, False),
        (5, 8, 8, True),
    ]:
        mod = SO3onS2(lmax=lmax, nlat=nlat, nlon=nlon, selective=sel).double()
        c = case(
            'so3',
            {'lmax': lmax, 'nlat': nlat, 'nlon': nlon, 'selective': sel},
            mod,
            (nlat, nlon),
        )
        c['index_map'] = [list(t) for t in mod.index_map]
        c['cg_power_map'] = [list(t) for t in mod.cg_power_map]
        cases.append(c)
    out = Path(__file__).resolve().parent.parent / 'tests' / 'data' / 'reference.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'cases': cases}))
    print(f'wrote {len(cases)} cases to {out}')


if __name__ == '__main__':
    main()
