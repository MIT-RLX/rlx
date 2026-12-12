# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0

# Reference for tests/fixtures/openblas_scipy_lapack.txt: run on the Linux reference (msi:
# SciPy 1.18.1, whose wheel bundles OpenBLAS 0.3.31.dev Haswell, 20 threads; NumPy 2.5.5 on
# OpenBLAS 0.3.34): python -I tools/openblas_ref_scipy_lapack.py out.txt
# What SciPy's own extensions call (L-BFGS-B: daxpy, dpotrf, dtrtrs with one and with several
# right-hand sides) through scipy.linalg.blas / lapack, and np.linalg.inv at n = 1, 2, 4. Inputs
# are built element by element from the xorshift stream (no BLAS), so a port rebuilds them
# exactly. One line per case: "axpy n <y' hex…>", "potrf n info <upper triangle>",
# "trtrs n trans nrhs <x>", "inv n <row-major inverse>" (over 64 values: fnv of the bits).
import numpy as np, struct, sys
import scipy, scipy.linalg.blas as B, scipy.linalg.lapack as LA
assert scipy.__version__ == "1.18.1", scipy.__version__
M = (1 << 64) - 1
def stream(seed, n):
    s = seed; out = []
    for _ in range(n):
        s ^= (s << 13) & M; s ^= s >> 7; s ^= (s << 17) & M
        out.append((s >> 11) / float(1 << 53) * 2.0 - 1.0)
    return np.array(out)
def hx(v): return "%016x" % struct.unpack("<Q", struct.pack("<d", float(v)))[0]
def bits(vals):
    vals = [float(v) for v in vals]
    if len(vals) <= 64: return " ".join(hx(v) for v in vals)
    h = 0xcbf29ce484222325
    for v in vals:
        for b in struct.pack("<d", v): h = ((h ^ b) * 0x100000001b3) & M
    return "fnv:%016x" % h
def spd(n):
    # symmetric, diagonally dominant: s_ij = s_ji from the stream, s_ii = n + 1 + |u_i|
    u = stream(0x7070 + n, n * n)
    s = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            s[i, j] = u[min(i, j) * n + max(i, j)]
        s[i, i] = n + 1.0 + abs(u[i * n + i])
    return s
def upper(n):
    u = stream(0x5a5a + n, n * n).reshape(n, n, order="F")
    t = np.triu(u)
    for i in range(n): t[i, i] = u[i, i] + 3.0
    return t
L = []
for n in list(range(1, 41)) + [63, 64, 100]:
    x, y = stream(0x3131 + n, n), stream(0x4141 + n, n)
    L.append(f"axpy {n} " + bits(B.daxpy(x, y.copy(), a=-0.75)))
for n in range(1, 33):
    c, info = LA.dpotrf(spd(n), lower=0, clean=0)
    c = np.asarray(c)
    L.append(f"potrf {n} {int(info)} " + bits([c[i, j] for j in range(n) for i in range(j + 1)]))
for n in range(1, 31):
    u = upper(n)
    for nrhs in sorted({1, 2, 3, 5, 7, 8, 9, 13, 20, 21, 25, n}):
        b = stream(0x6b6b + n * 37 + nrhs, n * nrhs).reshape(n, nrhs, order="F")
        for trans in ((0, 1) if nrhs == 1 else (1,)):
            x, info = LA.dtrtrs(u, np.asfortranarray(b), lower=0, trans=trans)
            assert info == 0
            L.append(f"trtrs {n} {trans} {nrhs} " + bits(np.asarray(x).ravel(order="F")))
for n in (1, 2, 4):
    for seed in range(40):
        a = stream(0x1d1d + 97 * seed + n, n * n).reshape(n, n)
        for i in range(n): a[i, i] += 3.0
        L.append(f"inv {n} {seed} " + bits(np.linalg.inv(a).ravel()))
open(sys.argv[1], "w").write("\n".join(L) + "\n")
print(len(L), "cases")
