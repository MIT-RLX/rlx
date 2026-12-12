# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Reference vectors for rlx-imreg: scipy.ndimage (SciPy 1.18.1) and dipy.align (1.12.1)
outputs on macOS arm64, each as an FNV-1a hash of its float bit patterns (plus a few values
in hex for diagnosis). Inputs come from the LCG of rlx-pocketfft's generator.

    /Users/Shared/universal-brain-ref/venv/bin/python -I tools/gen_vectors.py
    msi (Linux x86-64, dipy beside the venv, not in it):
    PYTHONPATH=~/dipy-overlay ~/universal-brain-ref/venv/bin/python gen_vectors.py
"""
import json, pathlib, sys
import numpy as np, scipy, scipy.ndimage as ndi
assert scipy.__version__ == "1.18.1", scipy.__version__

def lcg(n, seed):
    k = np.arange(n, dtype=np.uint64)
    return ((k * np.uint64(2654435761) + np.uint64(seed)) % np.uint64(2**32)).astype(np.float64) / 2**32 - 0.5
def fnv(a):
    a = np.ascontiguousarray(a)
    h = 0xcbf29ce484222325
    for b in a.tobytes():
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h
def head(a, k=6):
    return [float(v).hex() for v in np.asarray(a, dtype=np.float64).ravel()[:k]]

out = {"gaussian_filter": []}
for shape, sigma in [((5, 7, 9), (3.0, 3.0, 3.0)), ((20, 18, 16), (0.75, 1.0, 3.0)),
                     ((30, 25, 22), (1 / 1.2, 3 / 1.2, 0.0)), ((12, 40, 6), (2.5, 0.4, 1.7)),
                     ((33, 31, 29), (3.0, 3.0, 3.0)),
                     # the vectorised-loop threshold: size1 = int(4 sigma + 0.5) = 8, 9, 10, 18, 16
                     ((40, 41, 42), (2.0, 2.2, 2.4)), ((45, 44, 43), (4.5, 4.0, 1.0))]:
    n = int(np.prod(shape))
    x = lcg(n, n).reshape(shape)
    y = ndi.gaussian_filter(x, sigma)
    out["gaussian_filter"].append({"shape": shape, "sigma": sigma, "seed": n, "fnv": fnv(y), "head": head(y)})
# dipy.align.vector_fields: trilinear resampling under an affine, and the image gradient
from dipy.align import vector_fields as vf
rng = np.random.default_rng(7)
def affine(scale):
    a = np.eye(4)
    a[:3, :3] += rng.normal(0, scale, (3, 3))
    a[:3, 3] = rng.normal(0, 3, 3)
    return a
out["transform_3d_affine"] = []
out["gradient"] = []
for shape, ref, dtype in [((17, 19, 23), (20, 18, 21), "float64"), ((17, 19, 23), (16, 20, 22), "float32"),
                          ((30, 28, 26), (31, 27, 25), "float64")]:
    n = int(np.prod(shape))
    vol = lcg(n, n + 1).reshape(shape).astype(dtype)
    for k in range(3):
        a = affine(0.15)
        y = vf.transform_3d_affine(vol, np.array(ref, dtype=np.int32), a)
        out["transform_3d_affine"].append({"shape": shape, "ref": ref, "dtype": dtype, "seed": n + 1,
                                           "affine": [float(v).hex() for v in a.ravel()], "fnv": fnv(y), "head": head(y)})
        w2g = affine(0.1)
        spacing = rng.uniform(0.8, 1.5, 3)
        g2w = affine(0.1)
        g, inside = vf.gradient(vol, w2g, spacing, np.array(ref, dtype=np.int32), g2w)
        out["gradient"].append({"shape": shape, "ref": ref, "dtype": dtype, "seed": n + 1,
                                "world2grid": [float(v).hex() for v in w2g.ravel()], "spacing": [float(v).hex() for v in spacing],
                                "grid2world": [float(v).hex() for v in g2w.ravel()],
                                "fnv": fnv(g), "fnv_inside": fnv(inside.astype(np.int32)), "head": head(g)})
# imaffine.MutualInformationMetric: -MI and its gradient for each transform
from dipy.align.imaffine import MutualInformationMetric
from dipy.align.transforms import TranslationTransform3D, RigidTransform3D, AffineTransform3D
out["mi"] = []
sshape, mshape = (18, 20, 17), (21, 19, 16)
svol = ndi.gaussian_filter(lcg(int(np.prod(sshape)), 11).reshape(sshape), 1.5)
mvol = ndi.gaussian_filter(lcg(int(np.prod(mshape)), 13).reshape(mshape), 1.5)
sg2w, mg2w, start = affine(0.05), affine(0.05), affine(0.04)
sg2w[:3, :3] *= 1.3
for name, tr, params in [("translation", TranslationTransform3D(), [[0.0, 0.0, 0.0], [0.7, -1.1, 0.4]]),
                         ("rigid", RigidTransform3D(), [[0.0] * 6, [0.05, -0.08, 0.03, 0.6, -0.4, 1.1],
                                                          # angles where Apple's __sincos_stret and separate sin / cos differ
                                                          [float.fromhex("0x1.317c5c604e63dp-2"), float.fromhex("0x1.cf2cd5ee3f30cp-3"),
                                                           float.fromhex("-0x1.0753994d9adbfp-2"), 0.2, -0.3, 0.5]]),
                         ("affine", AffineTransform3D(), [list(np.eye(4)[:3].ravel()), list((np.eye(4)[:3] + rng.normal(0, 0.03, (3, 4))).ravel())])]:
    for p in params:
        for st in (None, start):
            m = MutualInformationMetric(nbins=32)
            m.setup(tr, svol, mvol, static_grid2world=sg2w, moving_grid2world=mg2w, starting_affine=st)
            val, grad = m.distance_and_gradient(np.array(p, dtype=np.float64))
            out["mi"].append({"transform": name, "params": [float(v).hex() for v in p], "starting": None if st is None else [float(v).hex() for v in st.ravel()],
                              "value": float(val).hex(), "grad": [float(v).hex() for v in grad], "fnv_joint": fnv(m.histogram.joint)})
out["mi_setup"] = {"sshape": sshape, "mshape": mshape, "sseed": 11, "mseed": 13,
                   "sg2w": [float(v).hex() for v in sg2w.ravel()], "mg2w": [float(v).hex() for v in mg2w.ravel()]}
# affine_registration as mne.transforms.compute_volume_registration steps it (translation
# with centre of mass, then rigid, then affine, each from the last), on synthetic volumes
from dipy.align import affine_registration, center_of_mass, translation, rigid
from dipy.align import affine as affine_step
def phantom(shape, c, r, seed):
    k, i, j = np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij")
    q = ((k - c[0]) / r[0]) ** 2 + ((i - c[1]) / r[1]) ** 2 + ((j - c[2]) / r[2]) ** 2
    noise = ndi.gaussian_filter(lcg(int(np.prod(shape)), seed).reshape(shape), 2.0)
    v = np.maximum(0.0, 1.0 - q) + 0.3 * noise
    return v / v.max()
reg_cases = []
for sshape, mshape, sz, mz, it in [((36, 40, 34), (38, 36, 35), (1.3, 1.0, 1.1), (1.0, 1.2, 1.0), [30, 15, 5])]:
    sv = phantom(sshape, (17.0, 20.5, 16.0), (12.0, 15.0, 11.0), 21)
    mv = phantom(mshape, (19.5, 17.0, 18.0), (14.5, 12.0, 13.0), 22)
    sa, ma = np.diag(list(sz) + [1.0]), np.diag(list(mz) + [1.0])
    sa[:3, 3], ma[:3, 3] = [-20.0, -21.0, -18.5], [-19.0, -22.5, -17.0]
    ma[:3, :3] += np.array([[0.0, 0.05, 0.0], [-0.04, 0.0, 0.02], [0.0, -0.03, 0.0]])
    zoom = float(np.mean(mz))
    sigmas = list(np.array([3.0, 1.0, 0.0]) / zoom)
    reg, steps = None, []
    for name, pipe in [("translation", [center_of_mass, translation]), ("rigid", [rigid]), ("affine", [affine_step])]:
        moved, reg = affine_registration(mv, sv, moving_affine=ma, static_affine=sa, nbins=32, metric="MI",
                                         pipeline=pipe, level_iters=it, sigmas=sigmas, factors=[4, 2, 1], starting_affine=reg)
        steps.append({"step": name, "affine": [float(v).hex() for v in reg.ravel()], "fnv_moved": fnv(moved)})
    reg_cases.append({"sshape": sshape, "mshape": mshape, "sz": sz, "mz": mz,
                      "s_affine": [float(v).hex() for v in sa.ravel()], "m_affine": [float(v).hex() for v in ma.ravel()],
                      "level_iters": it, "sigmas": [float(v).hex() for v in sigmas], "steps": steps,
                      "fnv_static": fnv(sv), "fnv_moving": fnv(mv)})
out["affine_registration"] = reg_cases
# the SDR kernels on float32 fields
from dipy.align import crosscorr as cc
fshape = (14, 16, 13)
nf = int(np.prod(fshape))
def field(seed, amp):
    f = np.stack([ndi.gaussian_filter(lcg(nf, seed + t).reshape(fshape), 1.5) for t in range(3)], -1)
    return (amp * f).astype(np.float32)
def img32(seed):
    return ndi.gaussian_filter(lcg(nf, seed).reshape(fshape), 1.2).astype(np.float32)
d1, d2, start = field(31, 20.0), field(41, 20.0), field(51, 5.0)
w2g = affine(0.05)
sp = np.array([1.1, 0.9, 1.3])
k = {}
k["gaussian_f32"] = fnv(ndi.gaussian_filter(img32(61), [0.2, 0.6, 1.4]))
k["resample"] = fnv(vf.resample_displacement_field_3d(d1, np.array([0.5, 0.75, 0.6]), np.array([25, 20, 20], dtype=np.int32)))
k["compose"] = fnv(vf.compose_vector_fields_3d(d1, d2, None, w2g, 0.25, None)[0])
inplace = d1.copy(); vf.compose_vector_fields_3d(inplace, d2, None, w2g, 0.25, inplace)
k["compose_inplace"] = fnv(inplace)
k["invert"] = fnv(vf.invert_vector_field_fixed_point_3d(d1, w2g, sp, 20, 1e-3, start=start))
k["invert_nostart"] = fnv(vf.invert_vector_field_fixed_point_3d(d2, w2g, sp, 20, 1e-3))
a_in, a_out, a_disp = affine(0.05), affine(0.05), affine(0.05)
k["warp"] = fnv(vf.warp_3d(img32(71), d1, a_in, a_out, a_disp, np.array([12, 15, 14], dtype=np.int32)))
ro = d2.copy(); vf.reorient_vector_field_3d(ro, a_disp); k["reorient"] = fnv(ro)
ro = (d2 * np.float32(0)).copy(); ro[::2] = -0.0; vf.reorient_vector_field_3d(ro, np.eye(4)); k["reorient_eye_zeros"] = fnv(ro)
pts = lcg(60, 81).reshape(20, 3) * 30.0
k["warp_coordinates"] = fnv(vf.warp_coordinates_3d(pts, d1, a_in, a_out, w2g))
k["warp_coordinates_none"] = fnv(vf.warp_coordinates_3d(pts, d1, None, None, w2g))
g = np.empty(fshape + (3,), dtype=np.float32)
for t, gr in enumerate(np.gradient(img32(91))):
    g[..., t] = gr
k["np_gradient"] = fnv(g)
fac = np.array(cc.precompute_cc_factors_3d(img32(101), img32(111), 3))
k["cc_factors"] = fnv(fac)
k["cc_forward"] = fnv(np.array(cc.compute_cc_forward_step_3d(g, fac, 3)[0]))
k["cc_backward"] = fnv(np.array(cc.compute_cc_backward_step_3d(g, fac, 3)[0]))
out["sdr_kernels"] = {"fshape": fshape, "w2g": [float(v).hex() for v in w2g.ravel()], "a_in": [float(v).hex() for v in a_in.ravel()],
                      "a_out": [float(v).hex() for v in a_out.ravel()], "a_disp": [float(v).hex() for v in a_disp.ravel()], "fnv": k}
# SymmetricDiffeomorphicRegistration(CCMetric) as MNE runs it: the moving volume first
# resampled through the affine, both on the static grid
from dipy.align.imwarp import SymmetricDiffeomorphicRegistration
from dipy.align.metrics import CCMetric
from dipy.align.imaffine import AffineMap
c0 = reg_cases[0]
sv = phantom(tuple(c0["sshape"]), (17.0, 20.5, 16.0), (12.0, 15.0, 11.0), 21)
mv = phantom(tuple(c0["mshape"]), (19.5, 17.0, 18.0), (14.5, 12.0, 13.0), 22)
sa = np.array([float.fromhex(v) for v in c0["s_affine"]]).reshape(4, 4)
ma = np.array([float.fromhex(v) for v in c0["m_affine"]]).reshape(4, 4)
reg = np.array([float.fromhex(v) for v in c0["steps"][-1]["affine"]]).reshape(4, 4)
mv_on_s = AffineMap(reg, domain_grid_shape=sv.shape, domain_grid2world=sa, codomain_grid_shape=mv.shape, codomain_grid2world=ma).transform(mv)
sdr_cases = []
for sigma_diff, radius, iters in [(1.5, 3, [3, 3, 2]), (1.0, 2, [4, 2, 3])]:
    sdr = SymmetricDiffeomorphicRegistration(CCMetric(3, sigma_diff=sigma_diff, radius=radius), level_iters=iters)
    m = sdr.optimize(sv, mv_on_s, static_grid2world=sa, moving_grid2world=sa)
    pts = lcg(30, 99).reshape(10, 3) * 30.0
    sdr_cases.append({"sigma_diff": sigma_diff, "radius": radius, "level_iters": iters,
                      "fnv_forward": fnv(m.forward), "fnv_backward": fnv(m.backward), "is_inverse": bool(m.is_inverse),
                      "disp_world2grid": [float(v).hex() for v in m.disp_world2grid.ravel()], "disp_shape": [int(v) for v in m.disp_shape],
                      "points_inverse": [float(v).hex() for v in m.transform_points_inverse(pts).ravel()]})
# long levels: the energy derivative (window 12) stops them before their limit
sdr = SymmetricDiffeomorphicRegistration(CCMetric(3, sigma_diff=1.5, radius=3), level_iters=[40, 30, 20])
m = sdr.optimize(sv, mv_on_s, static_grid2world=sa, moving_grid2world=sa)
ran = len(sdr.full_energy_profile)
assert 3 * 12 < ran < 90, f"{ran} iterations: the derivative stopping never ran or never stopped"
pts = lcg(30, 99).reshape(10, 3) * 30.0
sdr_cases.append({"sigma_diff": 1.5, "radius": 3, "level_iters": [40, 30, 20], "iterations": ran,
                  "fnv_forward": fnv(m.forward), "fnv_backward": fnv(m.backward), "is_inverse": bool(m.is_inverse),
                  "disp_world2grid": [float(v).hex() for v in m.disp_world2grid.ravel()], "disp_shape": [int(v) for v in m.disp_shape],
                  "points_inverse": [float(v).hex() for v in m.transform_points_inverse(pts).ravel()]})
prof = list(sdr.full_energy_profile)
sdr_cases[-1]["energy_profile"] = [float(v).hex() for v in prof]
# dipy's own derivative of each 12-window, with positive-sum windows too (the sign flip)
wins = [prof[i:i + 12] for i in range(0, len(prof) - 11, 5)] + [[abs(v) for v in prof[:12]]]
def deriv(y):
    ss = sum(y)
    if not ss == 0:
        ss = -ss if ss > 0 else ss
        y = [v / ss for v in y]
    return sdr._approximate_derivative_direct(range(12), y)
out["energy_derivative"] = [{"energies": [float(v).hex() for v in w], "derivative": float(deriv(w)).hex()} for w in wins]
print("long-level SDR ran", ran, "iterations of 90")
# an oblique grid: the scale space's inverse level affines and the maps' own expanded
# world-to-grid matrices then round apart
sa_obl = sa.copy()
sa_obl[:3, :3] += np.array([[0.0, 0.07, -0.03], [-0.05, 0.0, 0.04], [0.02, -0.06, 0.0]])
sdr = SymmetricDiffeomorphicRegistration(CCMetric(3, sigma_diff=1.5, radius=3), level_iters=[3, 3, 2])
m = sdr.optimize(sv, mv_on_s, static_grid2world=sa_obl, moving_grid2world=sa_obl)
pts = lcg(30, 99).reshape(10, 3) * 30.0
sdr_cases.append({"sigma_diff": 1.5, "radius": 3, "level_iters": [3, 3, 2], "grid2world": [float(v).hex() for v in sa_obl.ravel()],
                  "fnv_forward": fnv(m.forward), "fnv_backward": fnv(m.backward), "is_inverse": bool(m.is_inverse),
                  "disp_world2grid": [float(v).hex() for v in m.disp_world2grid.ravel()], "disp_shape": [int(v) for v in m.disp_shape],
                  "points_inverse": [float(v).hex() for v in m.transform_points_inverse(pts).ravel()]})
out["sdr"] = {"fnv_moving_on_static": fnv(mv_on_s), "cases": sdr_cases}
sub = () if sys.platform == "darwin" else ("linux-x86_64",)
dst = pathlib.Path(__file__).resolve().parent.parent.joinpath("tests", "vectors", *sub, "vectors.json")
dst.parent.mkdir(exist_ok=True)
dst.write_text(json.dumps(out, indent=1))
print("wrote", dst)
