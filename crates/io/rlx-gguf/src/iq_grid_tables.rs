// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The search tables of the IQ2 / IQ3 encoders, as llama.cpp's
//! `iq2xs_init_impl` / `iq3xs_init_impl` build them (ggml, MIT).
//!
//! A grid entry is `G` levels `l`; the encoder works with positions `2l + 1`.
//! `map` takes a packed level vector (`BITS` per level) to its grid index, or
//! to `-(offset + 1)` into `neighbours` when it is not on the grid: there,
//! `neighbours[offset]` is a count `n` and the next `n` entries are the grid
//! indices nearest to it, over the `nwant` smallest distinct distances.
//!
//! The levels come from the dequant grids (`iq_grids`), whose bytes are the
//! decoded magnitudes in level order; a magnitude's rank is its level.

pub(crate) struct GridTables<const G: usize> {
    /// `2l + 1` per level, `G` per entry.
    pub pos: Vec<[i8; G]>,
    pub map: Vec<i32>,
    pub neighbours: Vec<u16>,
}

impl<const G: usize> GridTables<G> {
    /// `bytes[k]` are entry `k`'s decoded magnitudes; `bits` per level in
    /// the packed index; `nwant` distinct distances of neighbours.
    pub fn build(bytes: &[[u8; G]], bits: u32, map_size: usize, nwant: usize) -> Self {
        let mut levels: Vec<u8> = bytes.iter().flatten().copied().collect();
        levels.sort_unstable();
        levels.dedup();
        assert!(
            levels.len() <= 1 << bits,
            "{} magnitudes for {bits}-bit levels",
            levels.len()
        );
        let pos: Vec<[i8; G]> = bytes
            .iter()
            .map(|e| {
                std::array::from_fn(|i| {
                    let l = levels.binary_search(&e[i]).unwrap() as i8;
                    2 * l + 1
                })
            })
            .collect();
        let mask = (1usize << bits) - 1;
        let mut map = vec![-1i32; map_size];
        for (k, p) in pos.iter().enumerate() {
            let mut index = 0usize;
            for (i, &v) in p.iter().enumerate() {
                index |= (((v - 1) / 2) as usize) << (bits as usize * i);
            }
            map[index] = k as i32;
        }
        // Scoped threads, not rayon: the tables are built inside a `OnceLock`
        // that rayon workers reach first, and a rayon job waiting on them
        // would deadlock the pool.
        let near = |i: usize| -> Option<Vec<u16>> {
            if map[i] >= 0 {
                return None;
            }
            let at: [i32; G] =
                std::array::from_fn(|k| 2 * ((i >> (bits as usize * k)) & mask) as i32 + 1);
            let mut dist: Vec<(i32, u16)> = pos
                .iter()
                .enumerate()
                .map(|(j, p)| {
                    let d2: i32 = (0..G).map(|k| (p[k] as i32 - at[k]).pow(2)).sum();
                    (d2, j as u16)
                })
                .collect();
            dist.sort_unstable();
            let mut out = Vec::new();
            let (mut d2, mut nhave) = (dist[0].0, 1);
            for &(d, j) in &dist {
                if d > d2 {
                    if nhave == nwant {
                        break;
                    }
                    d2 = d;
                    nhave += 1;
                }
                out.push(j);
            }
            Some(out)
        };
        let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
        let chunk = map_size.div_ceil(threads);
        let lists: Vec<Option<Vec<u16>>> = std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|t| {
                    let near = &near;
                    s.spawn(move || {
                        (t * chunk..((t + 1) * chunk).min(map_size))
                            .map(near)
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            parts.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut neighbours = Vec::new();
        for (i, l) in lists.into_iter().enumerate() {
            if let Some(l) = l {
                map[i] = -(neighbours.len() as i32 + 1);
                neighbours.push(l.len() as u16);
                neighbours.extend(l);
            }
        }
        Self {
            pos,
            map,
            neighbours,
        }
    }

    /// The neighbours of an off-grid packed index (`map[u] < 0`).
    pub fn neighbours_of(&self, u: usize) -> &[u16] {
        let at = (-self.map[u] - 1) as usize;
        let n = self.neighbours[at] as usize;
        &self.neighbours[at + 1..at + 1 + n]
    }

    /// llama.cpp's `iq2_find_best_neighbour` / `iq3_find_best_neighbour`:
    /// the neighbour with the least weighted error at `scale`; writes its
    /// levels to `l`.
    pub fn best_neighbour(
        &self,
        u: usize,
        xval: &[f32],
        weight: &[f32],
        scale: f32,
        l: &mut [i8],
    ) -> usize {
        let mut best_d2 = f32::MAX;
        let mut best = usize::MAX;
        for &j in self.neighbours_of(u) {
            let p = &self.pos[j as usize];
            let mut d2 = 0f32;
            for i in 0..G {
                let diff = scale * p[i] as f32 - xval[i];
                d2 += weight[i] * diff * diff;
            }
            if d2 < best_d2 {
                best_d2 = d2;
                best = j as usize;
            }
        }
        assert!(best != usize::MAX, "no neighbour for index {u}");
        for i in 0..G {
            l[i] = (self.pos[best][i] - 1) / 2;
        }
        best
    }
}

/// ggml's `nearest_int`: round half to even through the 1.5·2²³ trick.
#[inline]
pub(crate) fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0;
    (val.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

/// ggml's `make_qp_quants` (non-negative `x`, levels `0..=nmax`); returns the
/// scale and writes the levels to `l`.
pub(crate) fn make_qp_quants(nmax: i32, x: &[f32], l: &mut [i8], w: &[f32]) -> f32 {
    let n = x.len();
    let max = x.iter().copied().fold(0f32, f32::max);
    if max < 1e-15 {
        l[..n].fill(0);
        return 0.0;
    }
    let mut iscale = nmax as f32 / max;
    for i in 0..n {
        l[i] = nearest_int(iscale * x[i]) as i8;
    }
    let scale = 1.0 / iscale;
    let mut best_mse = 0f32;
    for i in 0..n {
        let diff = x[i] - scale * l[i] as f32;
        best_mse += w[i] * diff * diff;
    }
    for is in -4..=4 {
        if is == 0 {
            continue;
        }
        let iscale_is = (0.1 * is as f32 + nmax as f32) / max;
        let scale_is = 1.0 / iscale_is;
        let mut mse = 0f32;
        for i in 0..n {
            let li = nearest_int(iscale_is * x[i]).min(nmax);
            let diff = x[i] - scale_is * li as f32;
            mse += w[i] * diff * diff;
        }
        if mse < best_mse {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    let (mut sumlx, mut suml2) = (0f32, 0f32);
    for i in 0..n {
        let li = nearest_int(iscale * x[i]).min(nmax);
        l[i] = li as i8;
        sumlx += w[i] * x[i] * li as f32;
        suml2 += w[i] * li as f32 * li as f32;
    }
    for _ in 0..5 {
        let mut changed = 0;
        for i in 0..n {
            let li = l[i] as i32;
            let mut slx = sumlx - w[i] * x[i] * li as f32;
            let mut sl2 = suml2 - w[i] * li as f32 * li as f32;
            if slx > 0.0 && sl2 > 0.0 {
                let new_l = nearest_int(x[i] * sl2 / slx).min(nmax);
                if new_l != li {
                    slx += w[i] * x[i] * new_l as f32;
                    sl2 += w[i] * new_l as f32 * new_l as f32;
                    if slx * slx * suml2 > sumlx * sumlx * sl2 {
                        l[i] = new_l as i8;
                        sumlx = slx;
                        suml2 = sl2;
                        changed += 1;
                    }
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
    if suml2 > 0.0 { sumlx / suml2 } else { 0.0 }
}
