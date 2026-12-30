"""Regenerate tests/vectors/reference.txt from the paper's NumPy code.

    python3 scripts/reference_vectors.py path/to/bounded_es.py > tests/vectors/reference.txt

`bounded_es.py` is from https://github.com/alexscheinker/gradient-free-sampling.
Its `np.random.default_rng` is replaced by `np.random.RandomState`, whose stream
rlx-rng reproduces, so the runs compare step for step. The models are the ones
in tests/reference.rs. Each line is a case name and its numbers.
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("bounded_es", sys.argv[1])
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
np.random.default_rng = np.random.RandomState


def emit(name, a):
    print(name, *(repr(float(v)) for v in np.asarray(a).ravel()))


def start(n, d):
    i = np.arange(n * d, dtype=float).reshape(n, d)
    return 1.5 * np.sin(1.3 * i + 0.2)


def quartic(x, t):
    return (0.25 * x**4 - 0.5 * x**2).sum(axis=1) + 0.3 * x[:, 0] * x[:, -1]


def quartic_grad(x, t):
    g = x**3 - x
    g[:, 0] += 0.3 * x[:, -1]
    g[:, -1] += 0.3 * x[:, 0]
    return g


def moving(x, t):
    return 2.0 * ((x - np.sin(t)) ** 2).sum(axis=1)


def drift(x, t):
    return -0.5 * x * (1.0 + t)


def g(t):
    return 0.4 + 0.3 * t


x, info = ref.bounded_es(quartic, start(4, 3), 0.0, 0.5, 200, seed=7, record_every=50)
emit("langevin_x", x)
emit("langevin_t", info["t"])
emit("langevin_path", info["path"])
x, _ = ref.averaged_sde(quartic_grad, start(4, 3), 0.0, 0.5, 200, seed=7)
emit("averaged_x", x)
x, _ = ref.bounded_es(moving, start(5, 2), 0.25, 1.0, 150, k=1.5, alpha=2.0, f=drift,
                      g=g, ratios=[1.3, 0.8], steps_per_period=14, seed=3)
emit("driven_x", x)
x, _ = ref.bounded_es(moving, start(3, 1), 0.0, 0.5, 100, seed=1)
emit("one_dim_x", x)
log_p = ref.log_density_from_score(lambda x, t: -quartic_grad(x, t) * (1 + t), n_nodes=5,
                                   base=[0.1, -0.2, 0.3])
emit("line_integral", log_p(start(4, 3), 0.5))
