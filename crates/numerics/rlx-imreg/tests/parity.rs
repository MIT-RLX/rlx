// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-exact parity against scipy.ndimage 1.18.1 / dipy 1.12.1 on macOS arm64
//! (`tests/vectors/vectors.json` from `tools/gen_vectors.py`).
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use rlx_imreg::ndimage;
use serde_json::Value;

fn vectors() -> Value {
    serde_json::from_str(include_str!("vectors/vectors.json")).unwrap()
}
fn lcg(n: usize, seed: u64) -> Vec<f64> {
    (0..n as u64)
        .map(|k| {
            ((k.wrapping_mul(2654435761).wrapping_add(seed)) % (1u64 << 32)) as f64 / 4294967296.0
                - 0.5
        })
        .collect()
}
fn fnv_bytes(bytes: impl Iterator<Item = u8>) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
fn fnv64(v: &[f64]) -> String {
    fnv_bytes(v.iter().flat_map(|x| x.to_bits().to_le_bytes()))
}
fn shape3(v: &Value) -> [usize; 3] {
    std::array::from_fn(|k| v[k].as_u64().unwrap() as usize)
}

#[test]
fn gaussian_filter_matches_scipy() {
    let mut fails = Vec::new();
    for c in vectors()["gaussian_filter"].as_array().unwrap() {
        let shape = shape3(&c["shape"]);
        let sigma: [f64; 3] = std::array::from_fn(|k| c["sigma"][k].as_f64().unwrap());
        let n = shape.iter().product();
        let y = ndimage::gaussian_filter(&lcg(n, c["seed"].as_u64().unwrap()), shape, sigma);
        if fnv64(&y) != c["fnv"].as_str().unwrap() {
            fails.push(format!(
                "{shape:?} {sigma:?}: head {:?} vs {:?}",
                &y[..3],
                &c["head"].as_array().unwrap()[..3]
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

fn hexf(v: &Value) -> f64 {
    let s = v.as_str().unwrap();
    let neg = s.starts_with('-');
    let s = s.trim_start_matches('-').trim_start_matches("0x");
    let (m, e) = s.split_once('p').unwrap();
    let (a, b) = m.split_once('.').unwrap_or((m, ""));
    let mant = u64::from_str_radix(&format!("{a}{b}"), 16).unwrap() as f64;
    let v = mant * 2f64.powi(e.parse::<i32>().unwrap() - 4 * b.len() as i32);
    if neg { -v } else { v }
}
fn affine(v: &Value) -> rlx_imreg::vfields::Affine {
    let a = v.as_array().unwrap();
    std::array::from_fn(|i| std::array::from_fn(|j| hexf(&a[4 * i + j])))
}
fn fnv32(v: &[f32]) -> String {
    fnv_bytes(v.iter().flat_map(|x| x.to_bits().to_le_bytes()))
}

#[test]
fn transform_3d_affine_matches_dipy() {
    use rlx_imreg::vfields::transform_affine;
    let mut fails = Vec::new();
    for c in vectors()["transform_3d_affine"].as_array().unwrap() {
        let (shape, rs) = (shape3(&c["shape"]), shape3(&c["ref"]));
        let x = lcg(shape.iter().product(), c["seed"].as_u64().unwrap());
        let a = affine(&c["affine"]);
        let got = if c["dtype"] == "float32" {
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            fnv32(&transform_affine(&x32, shape, rs, &a))
        } else {
            fnv64(&transform_affine(&x, shape, rs, &a))
        };
        if got != c["fnv"].as_str().unwrap() {
            fails.push(format!("{shape:?} {}", c["dtype"]));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn gradient_matches_dipy() {
    use rlx_imreg::vfields::gradient;
    let mut fails = Vec::new();
    for c in vectors()["gradient"].as_array().unwrap() {
        let (shape, rs) = (shape3(&c["shape"]), shape3(&c["ref"]));
        let x = lcg(shape.iter().product(), c["seed"].as_u64().unwrap());
        let (w2g, g2w) = (affine(&c["world2grid"]), affine(&c["grid2world"]));
        let sp: [f64; 3] = std::array::from_fn(|k| hexf(&c["spacing"][k]));
        let (g, inside) = if c["dtype"] == "float32" {
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let (g, i) = gradient(&x32, shape, &w2g, sp, rs, &g2w);
            (fnv32(&g), i)
        } else {
            let (g, i) = gradient(&x, shape, &w2g, sp, rs, &g2w);
            (fnv64(&g), i)
        };
        let fi = fnv_bytes(inside.iter().flat_map(|v| v.to_le_bytes()));
        if g != c["fnv"].as_str().unwrap() || fi != c["fnv_inside"].as_str().unwrap() {
            fails.push(format!(
                "{shape:?} {} grad {} inside {}",
                c["dtype"],
                g == c["fnv"].as_str().unwrap(),
                fi == c["fnv_inside"].as_str().unwrap()
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn mutual_information_matches_dipy() {
    use rlx_imreg::metric::MiMetric;
    use rlx_imreg::transforms::Transform;
    let v = vectors();
    let s = &v["mi_setup"];
    let (ss, ms) = (shape3(&s["sshape"]), shape3(&s["mshape"]));
    let svol = ndimage::gaussian_filter(&lcg(ss.iter().product(), 11), ss, [1.5; 3]);
    let mvol = ndimage::gaussian_filter(&lcg(ms.iter().product(), 13), ms, [1.5; 3]);
    let (sg2w, mg2w) = (affine(&s["sg2w"]), affine(&s["mg2w"]));
    let mut fails = Vec::new();
    for c in v["mi"].as_array().unwrap() {
        let tr = match c["transform"].as_str().unwrap() {
            "translation" => Transform::Translation,
            "rigid" => Transform::Rigid,
            _ => Transform::Affine,
        };
        let params: Vec<f64> = c["params"].as_array().unwrap().iter().map(hexf).collect();
        let st = (!c["starting"].is_null()).then(|| affine(&c["starting"]));
        let mut m =
            MiMetric::new(32, tr, svol.clone(), ss, mvol.clone(), ms, sg2w, mg2w, st).unwrap();
        let (val, grad) = m.distance_and_gradient(&params);
        let want_g: Vec<f64> = c["grad"].as_array().unwrap().iter().map(hexf).collect();
        let joint_ok = fnv64(&m.hist.joint) == c["fnv_joint"].as_str().unwrap();
        let ok = val.to_bits() == hexf(&c["value"]).to_bits()
            && grad
                .iter()
                .zip(&want_g)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !ok {
            fails.push(format!(
                "{tr:?} start={} joint_ok={joint_ok} value {val:e} vs {:e}; grad[0] {:e} vs {:e}",
                st.is_some(),
                hexf(&c["value"]),
                grad[0],
                want_g[0]
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// The generator's `phantom`: an ellipsoid plus smoothed noise, divided by its maximum.
fn phantom(shape: [usize; 3], c: [f64; 3], r: [f64; 3], seed: u64) -> Vec<f64> {
    let noise = ndimage::gaussian_filter(&lcg(shape.iter().product(), seed), shape, [2.0; 3]);
    let mut v = Vec::with_capacity(noise.len());
    for k in 0..shape[0] {
        for i in 0..shape[1] {
            for j in 0..shape[2] {
                let sq = |x: f64, c: f64, r: f64| {
                    let t = (x - c) / r;
                    t * t
                };
                let q =
                    sq(k as f64, c[0], r[0]) + sq(i as f64, c[1], r[1]) + sq(j as f64, c[2], r[2]);
                let idx = v.len();
                v.push((1.0 - q).max(0.0) + 0.3 * noise[idx]);
            }
        }
    }
    let m = v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    v.iter().map(|x| x / m).collect()
}

#[test]
fn affine_registration_matches_dipy() {
    use rlx_imreg::imaffine::{Step, Volume, affine_registration};
    for c in vectors()["affine_registration"].as_array().unwrap() {
        let (ss, ms) = (shape3(&c["sshape"]), shape3(&c["mshape"]));
        let sv = phantom(ss, [17.0, 20.5, 16.0], [12.0, 15.0, 11.0], 21);
        let mv = phantom(ms, [19.5, 17.0, 18.0], [14.5, 12.0, 13.0], 22);
        assert_eq!(
            fnv64(&sv),
            c["fnv_static"].as_str().unwrap(),
            "static phantom"
        );
        assert_eq!(
            fnv64(&mv),
            c["fnv_moving"].as_str().unwrap(),
            "moving phantom"
        );
        let stat = Volume {
            data: sv,
            shape: ss,
            affine: affine(&c["s_affine"]),
            fortran: false,
        };
        let moving = Volume {
            data: mv,
            shape: ms,
            affine: affine(&c["m_affine"]),
            fortran: false,
        };
        let iters: Vec<usize> = c["level_iters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let sigmas: Vec<f64> = c["sigmas"].as_array().unwrap().iter().map(hexf).collect();
        let mut reg = None;
        for (step, pipe) in c["steps"].as_array().unwrap().iter().zip([
            vec![Step::CenterOfMass, Step::Translation],
            vec![Step::Rigid],
            vec![Step::Affine],
        ]) {
            let (got, moved) =
                affine_registration(&moving, &stat, &pipe, reg, 32, &iters, &sigmas, &[4, 2, 1])
                    .unwrap();
            let want = affine(&step["affine"]);
            let same = got
                .iter()
                .flatten()
                .zip(want.iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{}: {got:?}\n vs {want:?}", step["step"]);
            assert_eq!(
                fnv64(&moved),
                step["fnv_moved"].as_str().unwrap(),
                "{}: resampled",
                step["step"]
            );
            reg = Some(got);
        }
    }
}

#[test]
fn sdr_kernels_match_dipy() {
    use rlx_imreg::{crosscorr, vfields};
    let v = vectors();
    let k = &v["sdr_kernels"];
    let fs = shape3(&k["fshape"]);
    let nf: usize = fs.iter().product();
    let field = |seed: u64, amp: f64| -> Vec<f32> {
        let comps: Vec<Vec<f64>> = (0..3)
            .map(|t| ndimage::gaussian_filter(&lcg(nf, seed + t), fs, [1.5; 3]))
            .collect();
        (0..nf)
            .flat_map(|i| (0..3).map(move |t| (i, t)))
            .map(|(i, t)| (amp * comps[t][i]) as f32)
            .collect()
    };
    let img32 = |seed: u64, sig: f64| -> Vec<f32> {
        ndimage::gaussian_filter(&lcg(nf, seed), fs, [sig; 3])
            .iter()
            .map(|&x| x as f32)
            .collect()
    };
    let (d1, d2, start) = (field(31, 20.0), field(41, 20.0), field(51, 5.0));
    let (w2g, a_in, a_out, a_disp) = (
        affine(&k["w2g"]),
        affine(&k["a_in"]),
        affine(&k["a_out"]),
        affine(&k["a_disp"]),
    );
    let sp = [1.1, 0.9, 1.3];
    let want = |name: &str| k["fnv"][name].as_str().unwrap().to_string();
    let mut fails = Vec::new();
    let mut check = |name: &str, got: String| {
        if got != want(name) {
            fails.push(name.to_string())
        }
    };
    check(
        "gaussian_f32",
        fnv32(&ndimage::gaussian_filter(
            &img32(61, 1.2),
            fs,
            [0.2, 0.6, 1.4],
        )),
    );
    check(
        "resample",
        fnv32(&vfields::resample_field(
            &d1,
            fs,
            [0.5, 0.75, 0.6],
            [25, 20, 20],
        )),
    );
    let mut comp = vec![0.0f32; d1.len()];
    let mut d1c = d1.clone();
    vfields::compose(&mut d1c, fs, &d2, fs, Some(&w2g), 0.25, Some(&mut comp));
    check("compose", fnv32(&comp));
    let mut inplace = d1.clone();
    vfields::compose(&mut inplace, fs, &d2, fs, Some(&w2g), 0.25, None);
    check("compose_inplace", fnv32(&inplace));
    check(
        "invert",
        fnv32(&vfields::invert_fixed_point(
            &d1,
            fs,
            &w2g,
            sp,
            20,
            1e-3,
            Some(&start),
        )),
    );
    check(
        "invert_nostart",
        fnv32(&vfields::invert_fixed_point(
            &d2, fs, &w2g, sp, 20, 1e-3, None,
        )),
    );
    check(
        "warp",
        fnv32(&vfields::warp(
            &img32(71, 1.2),
            fs,
            &d1,
            fs,
            &a_in,
            &a_out,
            &a_disp,
            [12, 15, 14],
        )),
    );
    let mut ro = d2.clone();
    vfields::reorient(&mut ro, &a_disp);
    check("reorient", fnv32(&ro));
    let mut ro: Vec<f32> = vec![0.0; d2.len()];
    // ro[::2] = -0.0 over the first axis: every other slice
    let slice = fs[1] * fs[2] * 3;
    for s in (0..fs[0]).step_by(2) {
        ro[s * slice..(s + 1) * slice]
            .iter_mut()
            .for_each(|x| *x = -0.0);
    }
    let eye = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    vfields::reorient(&mut ro, &eye);
    check("reorient_eye_zeros", fnv32(&ro));
    let pts: Vec<[f64; 3]> = lcg(60, 81)
        .chunks(3)
        .map(|c| [c[0] * 30.0, c[1] * 30.0, c[2] * 30.0])
        .collect();
    let flat = |p: Vec<[f64; 3]>| -> Vec<f64> { p.into_iter().flatten().collect() };
    check(
        "warp_coordinates",
        fnv64(&flat(vfields::warp_coordinates(
            &pts,
            &d1,
            fs,
            Some(&a_in),
            Some(&a_out),
            &w2g,
        ))),
    );
    check(
        "warp_coordinates_none",
        fnv64(&flat(vfields::warp_coordinates(
            &pts, &d1, fs, None, None, &w2g,
        ))),
    );
    let g = crosscorr::np_gradient(&img32(91, 1.2), fs);
    check("np_gradient", fnv32(&g));
    let fac = crosscorr::precompute_factors(&img32(101, 1.2), &img32(111, 1.2), fs, 3);
    check("cc_factors", fnv32(&fac));
    check(
        "cc_forward",
        fnv32(&crosscorr::cc_step(&g, &fac, fs, 3, true)),
    );
    check(
        "cc_backward",
        fnv32(&crosscorr::cc_step(&g, &fac, fs, 3, false)),
    );
    assert!(fails.is_empty(), "differ: {fails:?}");
}

#[test]
fn sdr_matches_dipy() {
    use rlx_imreg::imwarp::Sdr;
    use rlx_imreg::vfields::transform_affine;
    let v = vectors();
    let c0 = &v["affine_registration"][0];
    let (ss, ms) = (shape3(&c0["sshape"]), shape3(&c0["mshape"]));
    let sv = phantom(ss, [17.0, 20.5, 16.0], [12.0, 15.0, 11.0], 21);
    let mv = phantom(ms, [19.5, 17.0, 18.0], [14.5, 12.0, 13.0], 22);
    let (sa, ma) = (affine(&c0["s_affine"]), affine(&c0["m_affine"]));
    let reg = affine(&c0["steps"][2]["affine"]);
    let comp = rlx_imreg::linalg::dot(
        &rlx_imreg::linalg::inv(&ma).unwrap(),
        &rlx_imreg::linalg::dot(&reg, &sa),
    );
    let mv_on_s = transform_affine(&mv, ms, ss, &comp);
    assert_eq!(
        fnv64(&mv_on_s),
        v["sdr"]["fnv_moving_on_static"].as_str().unwrap(),
        "moving resampled onto static"
    );
    for c in v["sdr"]["cases"].as_array().unwrap() {
        let sdr = Sdr {
            sigma_diff: c["sigma_diff"].as_f64().unwrap(),
            radius: c["radius"].as_u64().unwrap() as usize,
            level_iters: c["level_iters"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect(),
        };
        let g2w = if c["grid2world"].is_null() {
            sa
        } else {
            affine(&c["grid2world"])
        };
        let (m, profile) = sdr
            .optimize_profiled(&sv, ss, &mv_on_s, ss, &g2w, &g2w)
            .unwrap();
        if !c["energy_profile"].is_null() {
            let want: Vec<f64> = c["energy_profile"]
                .as_array()
                .unwrap()
                .iter()
                .map(hexf)
                .collect();
            assert_eq!(profile.len(), want.len(), "iterations run");
            assert!(
                profile
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "energy profile"
            );
        }
        let tag = format!("sigma {} radius {}", sdr.sigma_diff, sdr.radius);
        assert_eq!(
            m.is_inverse,
            c["is_inverse"].as_bool().unwrap(),
            "{tag}: is_inverse"
        );
        let w = affine(&c["disp_world2grid"]);
        assert!(
            m.disp_world2grid
                .iter()
                .flatten()
                .zip(w.iter().flatten())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{tag}: disp_world2grid"
        );
        assert_eq!(
            fnv32(&m.forward),
            c["fnv_forward"].as_str().unwrap(),
            "{tag}: forward"
        );
        assert_eq!(
            fnv32(&m.backward),
            c["fnv_backward"].as_str().unwrap(),
            "{tag}: backward"
        );
        let pts: Vec<[f64; 3]> = lcg(30, 99)
            .chunks(3)
            .map(|p| [p[0] * 30.0, p[1] * 30.0, p[2] * 30.0])
            .collect();
        let got: Vec<f64> = m
            .transform_points_inverse(&pts)
            .into_iter()
            .flatten()
            .collect();
        let want: Vec<f64> = c["points_inverse"]
            .as_array()
            .unwrap()
            .iter()
            .map(hexf)
            .collect();
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{tag}: transform_points_inverse"
        );
    }
}

#[test]
fn sdr_energy_derivative_matches_dipy() {
    let mut fails = Vec::new();
    for (k, c) in vectors()["energy_derivative"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e: Vec<f64> = c["energies"].as_array().unwrap().iter().map(hexf).collect();
        let got = rlx_imreg::imwarp::energy_derivative(&e);
        if got.to_bits() != hexf(&c["derivative"]).to_bits() {
            fails.push(format!(
                "window {k}: {got:e} vs {:e}",
                hexf(&c["derivative"])
            ));
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn a_singular_grid_is_an_error() {
    use rlx_imreg::imwarp::Sdr;
    let flat = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let v = vec![0.5; 8 * 8 * 8];
    let sdr = Sdr {
        sigma_diff: 1.0,
        radius: 1,
        level_iters: vec![1],
    };
    let e = sdr
        .optimize(&v, [8, 8, 8], &v, [8, 8, 8], &flat, &flat)
        .unwrap_err();
    assert_eq!(e, rlx_imreg::Error::Singular("grid2world"));
}
