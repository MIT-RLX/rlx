# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Writes numpy_reference.txt: NumPy / SciPy results for rlx-zlinalg's tests.

usage: python gen_numpy_reference.py  (needs numpy and scipy)

Each line is `<kind> <case> <values...>`; complex values are written as
real and imaginary parts.
"""
import numpy as np
import scipy.linalg

rng = np.random.RandomState(20261129)
cases = []
for n in range(1, 13):
    cases.append(('square%d' % n, rng.randn(n, n) + 1j * rng.randn(n, n)))
for m, n in [(5, 3), (3, 5), (8, 2), (1, 4), (6, 6)]:
    cases.append(('rect%dx%d' % (m, n), rng.randn(m, n) + 1j * rng.randn(m, n)))
# ill conditioned: singular values spanning 1 to 1e-12
q1, _ = np.linalg.qr(rng.randn(6, 6) + 1j * rng.randn(6, 6))
q2, _ = np.linalg.qr(rng.randn(6, 6) + 1j * rng.randn(6, 6))
cases.append(('illcond', q1 @ np.diag(np.logspace(0, -12, 6)) @ q2.conj().T))
# exactly singular
s = rng.randn(4, 4) + 1j * rng.randn(4, 4)
s[3] = s[0] + s[1]
s[:, 2] = 0
cases.append(('singular', s))
# cascading (T) matrix of a lossy line section, as used for fractional powers
g = 0.01 + 0.3j
rho = 0.1 + 0.02j
cases.append(('tline', np.array([[np.exp(g), rho * np.exp(-g)], [-rho * np.exp(g), np.exp(-g)]]) / (1 - rho * rho)))
cases.append(('real', rng.randn(5, 5) + 0j))
# defective (a Jordan block), nearly defective (eigenvalues clustered at one,
# as for the cascading matrix of parallel copies of a two port), a nearly
# equal eigenvalue pair, and upper triangular
cases.append(('jordan', np.array([[1.0, 1.0], [0.0, 1.0]]) + 0j))
q, _ = np.linalg.qr(rng.randn(4, 4) + 1j * rng.randn(4, 4))
n4 = np.triu(rng.randn(4, 4) + 1j * rng.randn(4, 4), 1)
n4[1, 2] = 1e-8
cases.append(('cluster', q @ (np.diag([1 + 1e-9, 1 - 1e-9, 1 + 4e-16, 1 - 1e-16]) + n4) @ q.conj().T))
cases.append(('nearpair', np.array([[2.0, 3.0], [0.0, 2.0 + 1e-13]]) + 0j))
cases.append(('triangular', np.triu(rng.randn(4, 4) + 1j * rng.randn(4, 4)) + 2 * np.eye(4)))


def cplx(a):
    return ' '.join('%.17g %.17g' % (v.real, v.imag) for v in np.ravel(a))


with open('numpy_reference.txt', 'w') as f:
    for name, a in cases:
        m, n = a.shape
        f.write('matrix %s %d %d %s\n' % (name, m, n, cplx(a)))
        f.write('svals %s %s\n' % (name, ' '.join('%.17g' % v for v in np.linalg.svd(a, compute_uv=False))))
        f.write('cond %s %.17g\n' % (name, np.linalg.cond(a)))
        f.write('pinv %s %s\n' % (name, cplx(np.linalg.pinv(a))))
        b = np.arange(m * 2).reshape(m, 2) * (0.5 - 0.25j) + 1
        f.write('rhs %s %d %s\n' % (name, 2, cplx(b)))
        f.write('lstsq %s %s\n' % (name, cplx(np.linalg.lstsq(a, b, rcond=1e-3)[0])))
        if m == n:
            try:
                f.write('inv %s %s\n' % (name, cplx(np.linalg.inv(a))))
            except np.linalg.LinAlgError:
                f.write('inv %s singular\n' % name)
            d = np.linalg.det(a)
            f.write('det %s %.17g %.17g\n' % (name, d.real, d.imag))
            f.write('eigvals %s %s\n' % (name, cplx(np.linalg.eigvals(a))))
            for p in (3, 7, -2):
                try:
                    f.write('power %s %d %s\n' % (name, p, cplx(np.linalg.matrix_power(a, p))))
                except np.linalg.LinAlgError:
                    pass
            if name in ('tline', 'square2', 'square3', 'jordan', 'cluster', 'nearpair', 'triangular'):
                for p in (0.5, 2.7, 13.25, -0.5, 2.5):
                    f.write('fpower %s %.17g %s\n' % (name, p, cplx(scipy.linalg.fractional_matrix_power(a, p))))
