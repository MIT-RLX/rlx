//! # `scipy.fft` from SciPy 1.18 on: ducc0's 1-D FFT
//!
//! SciPy 1.18 replaced its pocketfft (the [`crate::engine`] port, SciPy ≤ 1.17) with
//! [ducc0](https://gitlab.mpcdf.mpg.de/mtr/ducc)'s FFT (`scipy.fft._duccfft`, the
//! `subprojects/duccfft` SciPy 1.18.1 vendors). The butterflies are pocketfft's — the same
//! kernels run here — but the planner is not, and three of its choices round differently:
//!
//! - a prime factor ≥ 110 (complex) / ≥ 135 (real) becomes a Bluestein **pass** inside a
//!   multi-factor plan, its chirp taken from the parent's root table when that length is a
//!   multiple of `2p` (pocketfft only runs Bluestein over the whole length, by cost);
//! - an even real length > 1000 that has a factor > 5, is a multiple of 8, or exceeds 10000
//!   is "complexified": a complex FFT of half the length and a twiddled split;
//! - a complex length > 10000 is cut into two packets whose inner passes run on the
//!   2-lane NEON vector type — whose operators are separate functions, so clang does not
//!   contract them ([`NoFma`]) — joined by fused scalar twiddles.
//!
//! Root tables (`UnityRoots`) are [`SinCos2PiByN`] (the same code), always fused. The entry
//! points mirror [`crate::rfft`] & co. Measured against SciPy 1.18.1 on macOS arm64.

use std::sync::Arc;

use crate::engine::{self as e, good_size_cmplx, Cx, NoFma, Real, SinCos2PiByN, Twiddles};
use crate::{fct, fix, Norm, C64};

/// The two arithmetics a pass runs in: scalar `f64` (contracted) or a NEON lane
/// (`NoFma<f64>`, every product rounded).
pub(crate) trait Lane: Real {
    const SCALAR: bool;
    fn f(self) -> f64;
}
impl Lane for f64 {
    const SCALAR: bool = true;
    fn f(self) -> f64 {
        self
    }
}
impl Lane for NoFma<f64> {
    const SCALAR: bool = false;
    fn f(self) -> f64 {
        self.0
    }
}

/// `UnityRoots<double, Cmplx<double>>`.
struct Roots {
    n: usize,
    t: SinCos2PiByN,
}

impl Roots {
    fn new(n: usize) -> Arc<Roots> {
        Arc::new(Roots { n, t: SinCos2PiByN::new(n, Twiddles::Platform) })
    }
    fn at(&self, idx: usize) -> Cx<f64> {
        self.t.get::<f64>(idx)
    }
    /// `roots->size()/N`, which ducc0 asserts exact.
    fn rfct(&self, n: usize) -> usize {
        assert!(self.n.is_multiple_of(n), "roots of {} for a pass of {n}", self.n);
        self.n / n
    }
}

fn lane<T: Lane>(c: Cx<f64>) -> Cx<T> {
    Cx::new(T::of(c.r), T::of(c.i))
}

/// `Cmplx<double> * Cmplx<double>` in scalar code: each part one contracted expression.
fn cmul(a: Cx<f64>, b: Cx<f64>) -> Cx<f64> {
    Cx::new(a.r.mul_add(b.r, -(a.i * b.i)), a.r.mul_add(b.i, a.i * b.r))
}

/// `cfftpass::factorize`: 8s, 4s, a 2 moved to the front, then odd factors.
fn cfactorize(mut n: usize) -> Vec<usize> {
    let mut f = Vec::new();
    while n & 7 == 0 {
        f.push(8);
        n >>= 3;
    }
    while n & 3 == 0 {
        f.push(4);
        n >>= 2;
    }
    if n & 1 == 0 {
        n >>= 1;
        f.push(2);
        let last = f.len() - 1;
        f.swap(0, last);
    }
    odd_factors(n, &mut f);
    f
}

/// `rfftpass::factorize`: 4s, a 2 moved to the front, then odd factors.
fn rfactorize(mut n: usize) -> Vec<usize> {
    let mut f = Vec::new();
    while n & 3 == 0 {
        f.push(4);
        n >>= 2;
    }
    if n & 1 == 0 {
        n >>= 1;
        f.push(2);
        let last = f.len() - 1;
        f.swap(0, last);
    }
    odd_factors(n, &mut f);
    f
}

fn odd_factors(mut n: usize, f: &mut Vec<usize>) {
    let mut d = 3;
    while d * d <= n {
        while n.is_multiple_of(d) {
            f.push(d);
            n /= d;
        }
        d += 2;
    }
    if n > 1 {
        f.push(n);
    }
}

/// `util1d::prime_factors`.
fn prime_factors(mut n: usize) -> Vec<usize> {
    let mut f = Vec::new();
    while n & 1 == 0 {
        n >>= 1;
        f.push(2);
    }
    odd_factors(n, &mut f);
    f
}

// ── complex passes ────────────────────────────────────────────────────────────

enum CPass<T> {
    /// `cfftp1`.
    One,
    /// `cfftp{2,3,4,5,7,8,11}` and `cfftpg` (a prime < 110; `tws` its `csarr`).
    K { ip: usize, l1: usize, ido: usize, tw: Vec<Cx<T>>, tws: Vec<Cx<T>> },
    Blue(Box<CBlue<T>>),
    /// `cfft_multipass` with `l1 == ido == 1`: the passes in turn.
    Seq(Vec<CPass<T>>),
    /// `cfft_multipass` inside a packet split: its passes on NEON lanes.
    Nested(Box<Nested>),
}

/// `cfftpblue`.
struct CBlue<T> {
    l1: usize,
    ido: usize,
    ip: usize,
    ip2: usize,
    sub: CPass<T>,
    wa: Vec<Cx<f64>>,
    bk: Vec<Cx<f64>>,
    bkf: Vec<Cx<T>>,
}

struct Nested {
    l1: usize,
    ido: usize,
    ip: usize,
    passes: Vec<CPass<NoFma<f64>>>,
    rfct: usize,
    roots: Arc<Roots>,
}

/// `cfftpass::make_pass(ip, vectorize)`: a length's own roots.
fn cplan<T: Lane>(n: usize) -> CPass<T> {
    make_cpass(1, 1, n, &Roots::new(n))
}

/// `cfftpass::make_pass(l1, ido, ip, roots)` (no 4-lane vector pass: NEON has 2 doubles).
fn make_cpass<T: Lane>(l1: usize, ido: usize, ip: usize, roots: &Arc<Roots>) -> CPass<T> {
    if ip == 1 {
        return CPass::One;
    }
    let factors = cfactorize(ip);
    if factors.len() > 1 {
        return cmultipass(l1, ido, ip, roots);
    }
    if ip >= 110 {
        return CPass::Blue(Box::new(CBlue::new(l1, ido, ip, roots)));
    }
    let rfct = roots.rfct(ip * l1 * ido);
    let mut tw = vec![Cx::new(T::ZERO, T::ZERO); (ip - 1) * (ido - 1)];
    for j in 1..ip {
        for i in 1..ido {
            tw[(j - 1) * (ido - 1) + i - 1] = lane(roots.at(rfct * j * l1 * i));
        }
    }
    let tws = if ip > 11 { (0..ip).map(|i| lane(roots.at(rfct * ido * l1 * i))).collect() } else { Vec::new() };
    CPass::K { ip, l1, ido, tw, tws }
}

/// `cfft_multipass(l1, ido, ip, roots)`.
fn cmultipass<T: Lane>(l1: usize, ido: usize, ip: usize, roots: &Arc<Roots>) -> CPass<T> {
    let sizes: Vec<usize> = if ip <= 10000 {
        cfactorize(ip)
    } else {
        // two packets, the prime factors dealt largest first to the smaller
        let mut packets = [1usize, 1];
        let mut f = prime_factors(ip);
        f.sort_by(|a, b| b.cmp(a));
        for p in f {
            if packets[0] > packets[1] { packets[1] *= p } else { packets[0] *= p }
        }
        packets.to_vec()
    };
    let rfct = roots.rfct(ip * l1 * ido);
    if l1 == 1 && ido == 1 {
        let mut l1l = 1;
        CPass::Seq(sizes.iter().map(|&f| { let p = make_cpass(l1l, ip / (f * l1l), f, roots); l1l *= f; p }).collect())
    } else {
        let mut l1l = 1;
        let passes = sizes.iter().map(|&f| { let p = make_cpass(l1l, ip / (f * l1l), f, roots); l1l *= f; p }).collect();
        CPass::Nested(Box::new(Nested { l1, ido, ip, passes, rfct, roots: roots.clone() }))
    }
}

impl<T: Lane> CBlue<T> {
    fn new(l1: usize, ido: usize, ip: usize, roots: &Arc<Roots>) -> Self {
        let ip2 = good_size_cmplx(ip * 2 - 1);
        let rfct = roots.rfct(ip * l1 * ido);
        let mut wa = vec![Cx::new(0.0, 0.0); (ip - 1) * (ido - 1)];
        for j in 1..ip {
            for i in 1..ido {
                wa[(j - 1) * (ido - 1) + i - 1] = roots.at(rfct * j * l1 * i);
            }
        }
        // the chirp: the parent's roots when they divide into 2·ip, else a 2·ip table
        let roots2 = if roots.n.is_multiple_of(2 * ip) { roots.clone() } else { Roots::new(2 * ip) };
        let rfct2 = roots2.n / (2 * ip);
        let mut bk = vec![Cx::new(1.0, 0.0); ip];
        let mut coeff = 0;
        for (m, b) in bk.iter_mut().enumerate().skip(1) {
            coeff += 2 * m - 1;
            if coeff >= 2 * ip {
                coeff -= 2 * ip;
            }
            *b = roots2.at(coeff * rfct2);
        }
        // its zero-padded transform, normalised, in scalar code
        let xn2 = 1.0 / ip2 as f64;
        let mut tbkf = vec![Cx::new(0.0, 0.0); ip2];
        tbkf[0] = bk[0].scale(xn2);
        for m in 1..ip {
            let v = bk[m].scale(xn2);
            tbkf[m] = v;
            tbkf[ip2 - m] = v;
        }
        let res = exec_c(&cplan::<f64>(ip2), true, tbkf);
        let bkf = res[..ip2 / 2 + 1].iter().map(|&c| lane(c)).collect();
        CBlue { l1, ido, ip, ip2, sub: cplan(ip2), wa, bk, bkf }
    }

    /// Returns whether the result is in `ch` (`l1 > 1`) or back in `cc`.
    fn run(&self, fwd: bool, cc: &mut [Cx<T>], ch: &mut [Cx<T>]) -> bool {
        let (l1, ido, ip, ip2) = (self.l1, self.ido, self.ip, self.ip2);
        for k in 0..l1 {
            for i in 0..ido {
                let mut akf = vec![Cx::new(T::ZERO, T::ZERO); ip2];
                for m in 0..ip {
                    akf[m] = e::smul(fwd, cc[i + ido * (m + ip * k)], lane(self.bk[m]));
                }
                let zero = akf[0].scale(T::ZERO);
                for v in &mut akf[ip..] {
                    *v = zero;
                }
                let mut res = exec_c(&self.sub, true, akf);
                res[0] = e::smul(!fwd, res[0], self.bkf[0]);
                for m in 1..ip2.div_ceil(2) {
                    res[m] = e::smul(!fwd, res[m], self.bkf[m]);
                    res[ip2 - m] = e::smul(!fwd, res[ip2 - m], self.bkf[m]);
                }
                if ip2 & 1 == 0 {
                    res[ip2 / 2] = e::smul(!fwd, res[ip2 / 2], self.bkf[ip2 / 2]);
                }
                let res = exec_c(&self.sub, false, res);
                for m in 0..ip {
                    let v = if i == 0 || m == 0 {
                        e::smul(fwd, res[m], lane(self.bk[m]))
                    } else {
                        e::smul(fwd, res[m], lane(cmul(self.bk[m], self.wa[i - 1 + (m - 1) * (ido - 1)])))
                    };
                    if l1 > 1 {
                        ch[i + ido * (k + l1 * m)] = v;
                    } else {
                        cc[i + ido * m] = v;
                    }
                }
            }
        }
        l1 > 1
    }
}

impl Nested {
    /// `cfft_multipass::exec_` with `l1 > 1` or `ido > 1`: each column through the passes
    /// on NEON lanes; an `l1 == 1` packet then applies its twiddles in scalar code.
    fn run(&self, fwd: bool, cc: &mut [Cx<f64>], ch: &mut [Cx<f64>]) -> bool {
        let (l1, ido, ip) = (self.l1, self.ido, self.ip);
        let through = |x: Vec<Cx<NoFma<f64>>>| -> Vec<Cx<f64>> {
            let mut a = x;
            let mut b = vec![Cx::new(NoFma(0.0), NoFma(0.0)); ip];
            let in_b = run_seq(&self.passes, fwd, &mut a, &mut b);
            let r = if in_b { b } else { a };
            r.into_iter().map(|c| Cx::new(c.r.0, c.i.0)).collect()
        };
        if ido == 1 {
            for k in 0..l1 {
                let y = through((0..ip).map(|m| lane(cc[m + ip * k])).collect());
                for (m, v) in y.into_iter().enumerate() {
                    ch[k + l1 * m] = v;
                }
            }
            true
        } else {
            assert_eq!(l1, 1, "ducc0: cfft_multipass with l1 > 1 and ido > 1");
            for i in 0..ido {
                let y = through((0..ip).map(|m| lane(cc[i + ido * m])).collect());
                for (m, v) in y.into_iter().enumerate() {
                    cc[i + ido * m] = if i == 0 || m == 0 { v } else { e::smul(fwd, v, self.roots.at(self.rfct * m * i)) };
                }
            }
            false
        }
    }
}

/// Passes in turn over `cc` / `ch`; whether the result ends in `ch`.
fn run_seq<T: Lane>(passes: &[CPass<T>], fwd: bool, cc: &mut [Cx<T>], ch: &mut [Cx<T>]) -> bool {
    let mut in_ch = false;
    for p in passes {
        let moved = if in_ch { p.run(fwd, ch, cc) } else { p.run(fwd, cc, ch) };
        if moved {
            in_ch = !in_ch;
        }
    }
    in_ch
}

impl<T: Lane> CPass<T> {
    /// One pass from `cc`; whether its result is in `ch`.
    fn run(&self, fwd: bool, cc: &mut [Cx<T>], ch: &mut [Cx<T>]) -> bool {
        match self {
            CPass::One => false,
            CPass::K { ip, l1, ido, tw, tws } => {
                let (ip, l1, ido) = (*ip, *l1, *ido);
                match ip {
                    2 => e::pass2(fwd, ido, l1, cc, ch, tw),
                    3 => e::pass3(fwd, ido, l1, cc, ch, tw),
                    4 => e::pass4(fwd, ido, l1, cc, ch, tw),
                    5 => e::pass5(fwd, ido, l1, cc, ch, tw),
                    7 => e::pass7(fwd, ido, l1, cc, ch, tw),
                    8 => e::pass8(fwd, ido, l1, cc, ch, tw),
                    11 => e::pass11(fwd, ido, l1, cc, ch, tw),
                    _ => {
                        e::passg(fwd, ido, ip, l1, cc, ch, tw, tws);
                        return false;
                    }
                }
                true
            }
            CPass::Blue(b) => b.run(fwd, cc, ch),
            CPass::Seq(p) => run_seq(p, fwd, cc, ch),
            CPass::Nested(n) => {
                assert!(T::SCALAR, "ducc0: a packet split inside a vector pass is not ported");
                // T is f64 here: reinterpret through the lane conversions
                let mut a: Vec<Cx<f64>> = cc.iter().map(|c| Cx::new(c.r.f(), c.i.f())).collect();
                let mut b: Vec<Cx<f64>> = vec![Cx::new(0.0, 0.0); a.len()];
                let in_b = n.run(fwd, &mut a, &mut b);
                let src = if in_b { &b } else { &a };
                let dst = if in_b { &mut *ch } else { &mut *cc };
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = lane(*s);
                }
                in_b
            }
        }
    }
}

/// A whole plan over `v` (its own length).
fn exec_c<T: Lane>(p: &CPass<T>, fwd: bool, mut v: Vec<Cx<T>>) -> Vec<Cx<T>> {
    let mut ch = vec![Cx::new(T::ZERO, T::ZERO); v.len()];
    if p.run(fwd, &mut v, &mut ch) { ch } else { v }
}

// ── real passes ───────────────────────────────────────────────────────────────

enum RPass {
    One,
    /// `rfftp{2,3,4,5}` and `rfftpg` (a prime < 135; `tws` its `csarr`).
    K { ip: usize, l1: usize, ido: usize, tw: Vec<f64>, tws: Vec<f64> },
    Blue(Box<RBlue>),
    /// `rfft_multipass` (`l1 == ido == 1`).
    Seq(Vec<RPass>),
    Complexify(Box<Complexify>),
}

/// `rfftpblue`: an odd prime factor through a complex plan of its length.
struct RBlue {
    l1: usize,
    ido: usize,
    ip: usize,
    wa: Vec<f64>,
    cplan: CPass<f64>,
}

/// `rfftp_complexify`: a complex FFT of `n/2` and a twiddled split.
struct Complexify {
    n: usize,
    roots: Arc<Roots>,
    rfct: usize,
    pass: CPass<f64>,
}

/// `rfftpass::make_pass(l1, ido, ip, roots, vectorize)`.
fn make_rpass(l1: usize, ido: usize, ip: usize, roots: &Arc<Roots>, vectorize: bool) -> RPass {
    if ip == 1 {
        return RPass::One;
    }
    let factors = rfactorize(ip);
    if ip > 1000 && ip & 1 == 0 {
        let doit = (vectorize && ip & 7 == 0) || ip > 10000 || factors.iter().any(|&f| f > 5);
        if doit {
            return RPass::Complexify(Box::new(Complexify { n: ip, roots: roots.clone(), rfct: roots.rfct(ip), pass: cplan(ip / 2) }));
        }
    }
    if factors.len() > 1 {
        assert!(l1 == 1 && ido == 1, "ducc0: rfft_multipass with l1/ido is not supported");
        let mut l1l = 1;
        return RPass::Seq(factors.iter().map(|&f| { let p = make_rpass(l1l, ip / (f * l1l), f, roots, false); l1l *= f; p }).collect());
    }
    let n = ip * l1 * ido;
    let rfct = roots.rfct(n);
    let mut tw = vec![0.0; (ip - 1) * (ido - 1)];
    for j in 1..ip {
        for i in 1..=(ido - 1) / 2 {
            let v = roots.at(rfct * j * l1 * i);
            tw[(j - 1) * (ido - 1) + 2 * i - 2] = v.r;
            tw[(j - 1) * (ido - 1) + 2 * i - 1] = v.i;
        }
    }
    if ip >= 135 {
        return RPass::Blue(Box::new(RBlue { l1, ido, ip, wa: tw, cplan: make_cpass(1, 1, ip, roots) }));
    }
    let mut tws = Vec::new();
    if ip > 5 {
        tws = vec![0.0; 2 * ip];
        tws[0] = 1.0;
        let (mut i, mut ic) = (2, 2 * ip - 2);
        while i <= ic {
            let v = roots.at(i / 2 * rfct * (n / ip));
            tws[i] = v.r;
            tws[i + 1] = v.i;
            tws[ic] = v.r;
            tws[ic + 1] = -v.i;
            i += 2;
            ic = ic.wrapping_sub(2);
        }
    }
    RPass::K { ip, l1, ido, tw, tws }
}

impl RBlue {
    fn run(&self, fwd: bool, cc: &mut [f64], ch: &mut [f64]) -> bool {
        let (l1, ido, ip) = (self.l1, self.ido, self.ip);
        let wa = |x: usize, i: usize| self.wa[i + x * (ido - 1)];
        let mut cc2 = vec![Cx::new(0.0, 0.0); ip];
        if fwd {
            let cci = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
            let chi = |a: usize, b: usize, c: usize| a + ido * (b + ip * c);
            for k in 0..l1 {
                for m in 0..ip {
                    cc2[m] = Cx::new(cc[cci(0, k, m)], 0.0);
                }
                let res = exec_c(&self.cplan, true, cc2.clone());
                ch[chi(0, 0, k)] = res[0].r;
                for m in 1..=ip / 2 {
                    ch[chi(ido - 1, 2 * m - 1, k)] = res[m].r;
                    ch[chi(0, 2 * m, k)] = res[m].i;
                }
            }
            if ido == 1 {
                return true;
            }
            let ipph = ip.div_ceil(2);
            for k in 0..l1 {
                let (mut i, mut ic) = (2, ido - 2);
                while i < ido {
                    cc2[0] = Cx::new(cc[cci(i - 1, k, 0)], cc[cci(i, k, 0)]);
                    for m in 1..ipph {
                        let (a, b) = e::mulpm(wa(m - 1, i - 2), wa(m - 1, i - 1), cc[cci(i - 1, k, m)], cc[cci(i, k, m)]);
                        cc2[m] = Cx::new(a, b);
                        let (a, b) = e::mulpm(wa(ip - m - 1, i - 2), wa(ip - m - 1, i - 1), cc[cci(i - 1, k, ip - m)], cc[cci(i, k, ip - m)]);
                        cc2[ip - m] = Cx::new(a, b);
                    }
                    let res = exec_c(&self.cplan, true, cc2.clone());
                    ch[chi(i - 1, 0, k)] = res[0].r;
                    ch[chi(i, 0, k)] = res[0].i;
                    for m in 1..ipph {
                        ch[chi(i - 1, 2 * m, k)] = res[m].r;
                        ch[chi(ic - 1, 2 * m - 1, k)] = res[ip - m].r;
                        ch[chi(i, 2 * m, k)] = res[m].i;
                        ch[chi(ic, 2 * m - 1, k)] = -res[ip - m].i;
                    }
                    i += 2;
                    ic = ic.wrapping_sub(2);
                }
            }
        } else {
            let cci = |a: usize, b: usize, c: usize| a + ido * (b + ip * c);
            let chi = |a: usize, b: usize, c: usize| a + ido * (b + l1 * c);
            for k in 0..l1 {
                cc2[0] = Cx::new(cc[cci(0, 0, k)], 0.0);
                for m in 1..=ip / 2 {
                    cc2[m] = Cx::new(cc[cci(ido - 1, 2 * m - 1, k)], cc[cci(0, 2 * m, k)]);
                    cc2[ip - m] = Cx::new(cc[cci(ido - 1, 2 * m - 1, k)], -cc[cci(0, 2 * m, k)]);
                }
                let res = exec_c(&self.cplan, false, cc2.clone());
                for m in 0..ip {
                    ch[chi(0, k, m)] = res[m].r;
                }
            }
            if ido == 1 {
                return true;
            }
            for k in 0..l1 {
                let (mut i, mut ic) = (2, ido - 2);
                while i < ido {
                    cc2[0] = Cx::new(cc[cci(i - 1, 0, k)], cc[cci(i, 0, k)]);
                    for m in 1..=ip / 2 {
                        cc2[m] = Cx::new(cc[cci(i - 1, 2 * m, k)], cc[cci(i, 2 * m, k)]);
                        cc2[ip - m] = Cx::new(cc[cci(ic - 1, 2 * m - 1, k)], -cc[cci(ic, 2 * m - 1, k)]);
                    }
                    let res = exec_c(&self.cplan, false, cc2.clone());
                    ch[chi(i - 1, k, 0)] = res[0].r;
                    ch[chi(i, k, 0)] = res[0].i;
                    for m in 1..ip {
                        let (a, b) = e::mulpm(wa(m - 1, i - 2), -wa(m - 1, i - 1), res[m].r, res[m].i);
                        ch[chi(i - 1, k, m)] = a;
                        ch[chi(i, k, m)] = b;
                        let (a, b) = e::mulpm(wa(ip - m - 1, i - 2), -wa(ip - m - 1, i - 1), res[ip - m].r, res[ip - m].i);
                        ch[chi(i - 1, k, ip - m)] = a;
                        ch[chi(i, k, ip - m)] = b;
                    }
                    i += 2;
                    ic = ic.wrapping_sub(2);
                }
            }
        }
        true
    }
}

impl Complexify {
    /// The packed real result, written over `cc`.
    fn run(&self, fwd: bool, cc: &mut [f64]) {
        let n = self.n;
        let root = |i: usize| self.roots.at(self.rfct * i);
        if fwd {
            let res = exec_c(&self.pass, true, (0..n / 2).map(|k| Cx::new(cc[2 * k], cc[2 * k + 1])).collect());
            cc[0] = res[0].r + res[0].i;
            let (mut i, mut xi) = (1, n / 2 - 1);
            while i <= xi {
                let xe = Cx::new(res[i].r + res[xi].r, res[i].i + -res[xi].i);
                let t = Cx::new(res[i].i + res[xi].i, res[xi].r - res[i].r);
                let w = root(i);
                let (wr, wi) = (w.r, -w.i);
                let xo = Cx::new(t.r.mul_add(wr, -(t.i * wi)), t.r.mul_add(wi, t.i * wr));
                cc[2 * i - 1] = 0.5 * (xe.r + xo.r);
                cc[2 * i] = 0.5 * (xe.i + xo.i);
                cc[2 * xi - 1] = 0.5 * (xe.r - xo.r);
                cc[2 * xi] = 0.5 * (xo.i - xe.i);
                i += 1;
                xi -= 1;
            }
            cc[n - 1] = res[0].r - res[0].i;
        } else {
            let mut cch = vec![Cx::new(0.0, 0.0); n / 2];
            cch[0] = Cx::new(cc[0] + cc[n - 1], cc[0] - cc[n - 1]);
            let (mut i, mut xi) = (1, n / 2 - 1);
            while i <= xi {
                let t1 = Cx::new(cc[2 * i - 1], cc[2 * i]);
                let t2 = Cx::new(cc[2 * xi - 1], -cc[2 * xi]);
                let xe = t1.add(t2);
                let d = t1.sub(t2);
                let xo = cmul(d, root(i));
                cch[i] = xe.add(Cx::new(-xo.i, xo.r));
                cch[xi] = Cx::new(xe.r, -xe.i).add(Cx::new(xo.i, xo.r));
                i += 1;
                xi -= 1;
            }
            let res = exec_c(&self.pass, false, cch);
            for (k, c) in res.iter().enumerate() {
                cc[2 * k] = c.r;
                cc[2 * k + 1] = c.i;
            }
        }
    }
}

impl RPass {
    /// One pass from `cc`; whether its result is in `ch`.
    fn run(&self, fwd: bool, cc: &mut [f64], ch: &mut [f64]) -> bool {
        match self {
            RPass::One => false,
            RPass::K { ip, l1, ido, tw, tws } => {
                let (ip, l1, ido) = (*ip, *l1, *ido);
                if fwd {
                    match ip {
                        2 => e::radf2(ido, l1, cc, ch, tw),
                        3 => e::radf3(ido, l1, cc, ch, tw),
                        4 => e::radf4(ido, l1, cc, ch, tw),
                        5 => e::radf5(ido, l1, cc, ch, tw),
                        _ => {
                            e::radfg(ido, ip, l1, cc, ch, tw, tws);
                            return false;
                        }
                    }
                } else {
                    match ip {
                        2 => e::radb2(ido, l1, cc, ch, tw),
                        3 => e::radb3(ido, l1, cc, ch, tw),
                        4 => e::radb4(ido, l1, cc, ch, tw),
                        5 => e::radb5(ido, l1, cc, ch, tw),
                        _ => e::radbg(ido, ip, l1, cc, ch, tw, tws),
                    }
                }
                true
            }
            RPass::Blue(b) => b.run(fwd, cc, ch),
            RPass::Seq(passes) => {
                // forward runs the factors last to first
                let order: Vec<&RPass> = if fwd { passes.iter().rev().collect() } else { passes.iter().collect() };
                let mut in_ch = false;
                for p in order {
                    let moved = if in_ch { p.run(fwd, ch, cc) } else { p.run(fwd, cc, ch) };
                    if moved {
                        in_ch = !in_ch;
                    }
                }
                in_ch
            }
            RPass::Complexify(c) => {
                c.run(fwd, cc);
                false
            }
        }
    }
}

/// `pocketfft_r<double>(n, vectorize = true).exec(c, fct, fwd)` (a 1-D transform).
fn exec_r(c: &mut Vec<f64>, fct: f64, fwd: bool) {
    let n = c.len();
    let plan = make_rpass(1, 1, n, &Roots::new(n), true);
    let mut ch = vec![0.0; n];
    if plan.run(fwd, c, &mut ch) {
        std::mem::swap(c, &mut ch);
    }
    if fct != 1.0 {
        for v in c.iter_mut() {
            *v *= fct;
        }
    }
}

/// `scipy.fft.rfft(x, n, norm)` (SciPy ≥ 1.18).
pub fn rfft(x: &[f64], n: Option<usize>, norm: Norm) -> Vec<C64> {
    let n = n.unwrap_or(x.len());
    assert!(n > 0, "invalid number of data points (0) specified");
    let mut t = fix(x, n);
    exec_r(&mut t, fct(norm, false, n), true);
    let mut out = Vec::with_capacity(n / 2 + 1);
    out.push([t[0], 0.0]);
    let mut i = 1;
    while i + 1 < n {
        out.push([t[i], t[i + 1]]);
        i += 2;
    }
    if i < n {
        out.push([t[i], 0.0]);
    }
    out
}

/// `scipy.fft.irfft(x, n, norm)` (SciPy ≥ 1.18).
pub fn irfft(x: &[C64], n: Option<usize>, norm: Norm) -> Vec<f64> {
    let n = n.unwrap_or(2 * x.len().saturating_sub(1));
    assert!(n > 0, "Invalid number of data points (0) specified");
    let x = fix(x, n / 2 + 1);
    let mut t = vec![0.0; n];
    t[0] = x[0][0];
    let (mut i, mut ii) = (1, 1);
    while i + 1 < n {
        t[i] = x[ii][0];
        t[i + 1] = x[ii][1];
        i += 2;
        ii += 1;
    }
    if i < n {
        t[i] = x[ii][0];
    }
    exec_r(&mut t, fct(norm, true, n), false);
    t
}

fn c2c(x: &[C64], n: Option<usize>, norm: Norm, inverse: bool) -> Vec<C64> {
    let n = n.unwrap_or(x.len());
    assert!(n > 0, "invalid number of data points (0) specified");
    let v: Vec<Cx<f64>> = fix(x, n).iter().map(|c| Cx::new(c[0], c[1])).collect();
    let plan = cplan::<f64>(n);
    let mut r = exec_c(&plan, !inverse, v);
    let f = fct(norm, inverse, n);
    if f != 1.0 {
        for c in &mut r {
            *c = c.scale(f);
        }
    }
    r.into_iter().map(|c| [c.r, c.i]).collect()
}

/// `scipy.fft.fft(x, n, norm)` (SciPy ≥ 1.18).
pub fn fft(x: &[C64], n: Option<usize>, norm: Norm) -> Vec<C64> {
    c2c(x, n, norm, false)
}

/// `scipy.fft.ifft(x, n, norm)` (SciPy ≥ 1.18).
pub fn ifft(x: &[C64], n: Option<usize>, norm: Norm) -> Vec<C64> {
    c2c(x, n, norm, true)
}
