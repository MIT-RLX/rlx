# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Reference vectors for `rlx_pocketfft::ducc`: scipy.fft of SciPy 1.18.1 (ducc0's FFT) on
macOS arm64 (and, run on msi, Linux x86-64), each output as an FNV-1a hash of its f64 bit patterns. Inputs: the LCG of
tools/gen_vectors.py. Lengths cover every planner branch: 1..1300 (Bluestein passes for
prime factors >= 110 / 135 inside multi-factor plans, complexified even real lengths > 1000)
and long ones (complex lengths > 10000 split into two packets).

    /Users/Shared/universal-brain-ref/venv/bin/python -I tools/gen_vectors_ducc.py
    msi: ~/universal-brain-ref/venv/bin/python -I gen_vectors_ducc.py  (from a copy of this tree)
"""
import pathlib, sys
import numpy as np, scipy, scipy.fft as F
assert scipy.__version__ == "1.18.1", scipy.__version__
# The Linux x86-64 wheel is an SSE2 build (no AVX: no 4-lane vector pass, no FMA): its
# vectors go to tests/vectors/linux-x86_64/ (run on msi).

def lcg(n, seed):
    k = np.arange(n, dtype=np.uint64)
    return ((k * np.uint64(2654435761) + np.uint64(seed)) % np.uint64(2**32)).astype(np.float64) / 2**32 - 0.5
def fnv(a):
    h = 0xcbf29ce484222325
    for b in np.ascontiguousarray(np.asarray(a).ravel().view(np.float64)).tobytes():
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x %d" % (h, np.asarray(a).ravel().view(np.float64).size)

sizes = list(range(1, 1301)) + [1536, 2048, 2049, 2500, 4096, 5000, 6000, 7500, 9999, 10000, 10001, 10002,
                                10007, 12000, 20000, 20002, 20014, 30000, 37500, 40000, 75000, 100000]
lines = []
for n in sizes:
    x = lcg(n, n)
    z = lcg(2 * n, 7 * n).view(np.complex128)
    for norm in ([None, "ortho", "forward"] if n % 97 == 0 or n in (1009, 5000) else [None]):
        nn = norm or "backward"
        X = F.rfft(x, norm=norm)
        lines.append(f"rfft {n} {nn} {fnv(X)}")
        lines.append(f"irfft {n} {nn} {fnv(F.irfft(X, n=n, norm=norm))}")  # input: this rfft
        lines.append(f"fft {n} {nn} {fnv(F.fft(z, norm=norm))}")
        lines.append(f"ifft {n} {nn} {fnv(F.ifft(z, norm=norm))}")
sub = () if sys.platform == "darwin" else ("linux-x86_64",)
out = pathlib.Path(__file__).resolve().parent.parent.joinpath("tests", "vectors", *sub, "scipy118_ducc.txt")
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("wrote", out, out.stat().st_size, "bytes,", len(lines), "lines")
