// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 The RLX Contributors.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SciPy's L-BFGS-B — `scipy.optimize.minimize(method="L-BFGS-B")` as SciPy 1.15+ runs it:
//! the C translation `scipy/optimize/src/lbfgsb.c` driven by `_minimize_lbfgsb`.
//!
//! Bit parity rests on three things:
//! * **the same arithmetic**: clang compiles the C with `-ffp-contract=on`, which fuses only a
//!   product written *in the source expression* (`x + a*b`, `x - a*b`, the left of two
//!   products). Those sites, and only those, are `mul_add` here (`fma` below);
//! * **the same BLAS / LAPACK**: SciPy calls Accelerate's `…$NEWLAPACK` `ddot`, `daxpy`,
//!   `dnrm2`, `dscal`, `dpotrf`, `dtrtrs`, whose rounding is the vendor's
//!   ([`rlx_cpu::scipy_blas`]);
//! * **the same control flow**: the reverse-communication tasks of `setulb`, and the driver's
//!   `maxiter` / `maxfun` stops and `ScalarFunction` cache.
//!
//! Arrays keep the C's column-major layout and 0-based indices.

use rlx_cpu::scipy_blas as blas;

const EPSMACH: f64 = f64::EPSILON;

/// A work region of `setulb`'s `wa` at the same 8-byte parity it has there: SciPy's `wa`
/// is one NumPy array (16-byte aligned) cut at fixed offsets, and Accelerate's `ddot` (at
/// least) sums differently when its second vector is not 16-byte aligned.
struct Buf {
    v: Vec<f64>,
    off: usize,
    len: usize,
}

impl Buf {
    /// `len` elements starting at element `c_offset` of a 16-byte-aligned array.
    fn new(len: usize, c_offset: usize) -> Self {
        let v = vec![0.0f64; len + 2];
        let base = v.as_ptr() as usize;
        // the first index whose address has the parity element `c_offset` has in the C
        let want = (c_offset % 2) * 8;
        let off = (0..2)
            .find(|&o| (base + o * 8) % 16 == want)
            .expect("an 8-byte-aligned allocation");
        Buf { v, off, len }
    }
}

impl std::ops::Deref for Buf {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.v[self.off..self.off + self.len]
    }
}

impl std::ops::DerefMut for Buf {
    fn deref_mut(&mut self) -> &mut [f64] {
        &mut self.v[self.off..self.off + self.len]
    }
}

/// `a*b + c` where clang contracts it in the macOS arm64 build (`fmuladd`); the Linux
/// x86-64 wheel is SSE2 without FMA, so there it rounds twice (selected by
/// [`rlx_libm::platform::apple_reference`], as the BLAS calls are).
#[inline]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if rlx_libm::platform::apple_reference() {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Task {
    Start,
    NewX,
    Fg,
    Convergence,
    Stop,
    Warning,
    Error,
    Abnormal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Msg {
    None,
    FgStart,
    FgLnsrch,
    ConvGrad,
    ConvF,
    StopIter,
    StopIterc,
    WarnRound,
    WarnStpmax,
    WarnStpmin,
    WarnXtol,
    Other,
}

/// The outcome, as `OptimizeResult` carries it.
#[derive(Debug, Clone)]
pub struct Result {
    pub x: Vec<f64>,
    pub fun: f64,
    pub jac: Vec<f64>,
    pub nit: usize,
    pub nfev: usize,
    /// `0` converged, `1` iteration / evaluation limit, `2` otherwise (`warnflag`).
    pub status: i32,
    pub message: String,
}

/// `minimize(..., method="L-BFGS-B", options=…)`.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub maxcor: usize,
    pub ftol: f64,
    pub gtol: f64,
    pub maxfun: usize,
    pub maxiter: usize,
    pub maxls: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            maxcor: 10,
            ftol: 2.220_446_049_250_313e-9,
            gtol: 1e-5,
            maxfun: 15000,
            maxiter: 15000,
            maxls: 20,
        }
    }
}

/// `dcsrch`'s saved variables.
#[derive(Default, Clone, Copy)]
struct Search {
    brackt: bool,
    stage: i32,
    ginit: f64,
    gtest: f64,
    gx: f64,
    gy: f64,
    finit: f64,
    fx: f64,
    fy: f64,
    stx: f64,
    sty: f64,
    stmin: f64,
    stmax: f64,
    width: f64,
    width1: f64,
}

/// The state `setulb` keeps between calls (its `wa`, `iwa`, `lsave`, `isave`, `dsave`).
struct Lbfgsb {
    n: usize,
    m: usize,
    l: Vec<f64>,
    u: Vec<f64>,
    nbd: Vec<i32>,
    factr: f64,
    pgtol: f64,
    maxls: usize,
    ws: Buf,
    wy: Buf,
    sy: Buf,
    ss: Buf,
    wt: Buf,
    wn: Buf,
    snd: Buf,
    z: Buf,
    r: Buf,
    d: Buf,
    t: Buf,
    xp: Buf,
    wa: Buf,
    index: Vec<usize>,
    iwhere: Vec<i32>,
    indx2: Vec<usize>,
    task: Task,
    msg: Msg,
    // mainlb's saved locals
    prjctd: bool,
    cnstnd: bool,
    boxed: bool,
    updatd: bool,
    nintol: i64,
    iback: usize,
    nskip: i64,
    head: usize,
    col: usize,
    itail: usize,
    iter: usize,
    iupdat: usize,
    nseg: i64,
    nfgv: i64,
    info: i32,
    ifun: usize,
    iword: i32,
    nfree: usize,
    nact: usize,
    ileave: usize,
    nenter: usize,
    theta: f64,
    fold: f64,
    tol: f64,
    dnorm: f64,
    gd: f64,
    stpmx: f64,
    sbgnrm: f64,
    stp: f64,
    gdold: f64,
    dtd: f64,
    xstep: f64,
    ln_task: Task,
    ln_msg: Msg,
    search: Search,
}

impl Lbfgsb {
    fn new(
        n: usize,
        m: usize,
        l: Vec<f64>,
        u: Vec<f64>,
        nbd: Vec<i32>,
        factr: f64,
        pgtol: f64,
        maxls: usize,
    ) -> Self {
        Lbfgsb {
            n,
            m,
            l,
            u,
            nbd,
            factr,
            pgtol,
            maxls,
            // setulb's offsets: ws, wy, sy, ss, wt, wn, snd, z, r, d, t, xp, wa
            ws: Buf::new(m * n, 0),
            wy: Buf::new(m * n, m * n),
            sy: Buf::new(m * m, 2 * m * n),
            ss: Buf::new(m * m, 2 * m * n + m * m),
            wt: Buf::new(m * m, 2 * m * n + 2 * m * m),
            wn: Buf::new(4 * m * m, 2 * m * n + 3 * m * m),
            snd: Buf::new(4 * m * m, 2 * m * n + 7 * m * m),
            z: Buf::new(n, 2 * m * n + 11 * m * m),
            r: Buf::new(n, 2 * m * n + 11 * m * m + n),
            d: Buf::new(n, 2 * m * n + 11 * m * m + 2 * n),
            t: Buf::new(n, 2 * m * n + 11 * m * m + 3 * n),
            xp: Buf::new(n, 2 * m * n + 11 * m * m + 4 * n),
            wa: Buf::new(8 * m, 2 * m * n + 11 * m * m + 5 * n),
            index: vec![0; n],
            iwhere: vec![0; n],
            indx2: vec![0; n],
            task: Task::Start,
            msg: Msg::None,
            prjctd: false,
            cnstnd: false,
            boxed: false,
            updatd: false,
            nintol: 0,
            iback: 0,
            nskip: 0,
            head: 0,
            col: 0,
            itail: 0,
            iter: 0,
            iupdat: 0,
            nseg: 0,
            nfgv: 0,
            info: 0,
            ifun: 0,
            iword: 0,
            nfree: n,
            nact: 0,
            ileave: 0,
            nenter: 0,
            theta: 1.0,
            fold: 0.0,
            tol: 0.0,
            dnorm: 0.0,
            gd: 0.0,
            stpmx: 0.0,
            sbgnrm: 0.0,
            stp: 0.0,
            gdold: 0.0,
            dtd: 0.0,
            xstep: 0.0,
            ln_task: Task::Start,
            ln_msg: Msg::None,
            search: Search::default(),
        }
    }

    fn reset_memory(&mut self) {
        self.info = 0;
        self.col = 0;
        self.head = 0;
        self.theta = 1.0;
        self.iupdat = 0;
        self.updatd = false;
    }

    /// `mainlb` (one `setulb` call).
    fn mainlb(&mut self, x: &mut [f64], f: &mut f64, g: &mut [f64]) {
        let n = self.n;
        // where to resume inside the loop
        #[derive(PartialEq)]
        enum At {
            Top,
            Line666,
            Line777,
        }
        let mut at;
        if self.task == Task::Start {
            self.col = 0;
            self.head = 0;
            self.theta = 1.0;
            self.iupdat = 0;
            self.updatd = false;
            self.iback = 0;
            self.itail = 0;
            self.iword = 0;
            self.nact = 0;
            self.ileave = 0;
            self.nenter = 0;
            self.fold = 0.0;
            self.dnorm = 0.0;
            self.gd = 0.0;
            self.sbgnrm = 0.0;
            self.stp = 0.0;
            self.gdold = 0.0;
            self.dtd = 0.0;
            self.iter = 0;
            self.nfgv = 0;
            self.nseg = 0;
            self.nintol = 0;
            self.nskip = 0;
            self.nfree = n;
            self.ifun = 0;
            self.stpmx = 0.0;
            self.tol = self.factr * EPSMACH;
            self.info = 0;
            if self.errclb() {
                return;
            }
            self.active(x);
            self.task = Task::Fg;
            self.msg = Msg::FgStart;
            return;
        }
        match (self.task, self.msg) {
            (Task::Fg, Msg::FgLnsrch) => at = At::Line666,
            (Task::NewX, _) => at = At::Line777,
            (Task::Fg, Msg::FgStart) => {
                // LINE111
                self.nfgv = 1;
                self.sbgnrm = projgr(n, &self.l, &self.u, &self.nbd, x, g);
                if self.sbgnrm <= self.pgtol {
                    self.task = Task::Convergence;
                    self.msg = Msg::ConvGrad;
                    return;
                }
                at = At::Top;
            }
            (Task::Stop, _) => return,
            _ => return,
        }
        loop {
            if at == At::Top {
                self.iword = -1;
                let wrk;
                if self.cnstnd || self.col == 0 {
                    let info = self.cauchy(x, g);
                    if info != 0 {
                        self.reset_memory();
                        continue;
                    }
                    self.nintol += self.nseg;
                    wrk = self.freev();
                    self.nact = n - self.nfree;
                } else {
                    self.z.copy_from_slice(x);
                    wrk = self.updatd;
                    self.nseg = 0;
                }
                if self.nfree != 0 && self.col != 0 {
                    if wrk {
                        self.info = self.formk();
                    }
                    if self.info != 0 {
                        self.reset_memory();
                        continue;
                    }
                    self.info = self.cmprlb(x, g);
                    if self.info == 0 {
                        self.info = self.subsm(x, g);
                    }
                    if self.info != 0 {
                        self.reset_memory();
                        continue;
                    }
                }
                for i in 0..n {
                    self.d[i] = self.z[i] - x[i];
                }
                at = At::Line666;
            }
            if at == At::Line666 {
                self.lnsrlb(x, *f, g);
                if self.info != 0 || self.iback >= self.maxls {
                    x.copy_from_slice(&self.t);
                    g.copy_from_slice(&self.r);
                    *f = self.fold;
                    if self.col == 0 {
                        if self.info == 0 {
                            self.info = -9;
                            self.nfgv -= 1;
                            self.ifun -= 1;
                            self.iback = self.iback.saturating_sub(1);
                        }
                        self.task = Task::Abnormal;
                        self.msg = Msg::None;
                        self.iter += 1;
                        return;
                    }
                    if self.info == 0 {
                        self.nfgv -= 1;
                    }
                    self.reset_memory();
                    self.task = Task::Start; // RESTART (only != FG matters below)
                    self.msg = Msg::None;
                    at = At::Top;
                    continue;
                } else if self.task == Task::Fg && self.msg == Msg::FgLnsrch {
                    return;
                } else {
                    self.iter += 1;
                    self.sbgnrm = projgr(n, &self.l, &self.u, &self.nbd, x, g);
                    return;
                }
            }
            // LINE777
            if self.sbgnrm <= self.pgtol {
                self.task = Task::Convergence;
                self.msg = Msg::ConvGrad;
                return;
            }
            let ddum = self.fold.abs().max(f.abs()).max(1.0);
            if self.fold - *f <= self.tol * ddum {
                self.task = Task::Convergence;
                self.msg = Msg::ConvF;
                if self.iback >= 10 {
                    self.info = -5;
                }
                return;
            }
            for i in 0..n {
                self.r[i] = g[i] - self.r[i];
            }
            let nrm = blas::dnrm2(n, &self.r);
            let rr = nrm * nrm; // pow(x, 2.0): LLVM's x*x
            let (dr, ddum);
            if self.stp == 1.0 {
                dr = self.gd - self.gdold;
                ddum = -self.gdold;
            } else {
                dr = (self.gd - self.gdold) * self.stp;
                blas::dscal(n, self.stp, &mut self.d);
                ddum = -self.gdold * self.stp;
            }
            at = At::Top;
            if dr <= EPSMACH * ddum {
                self.nskip += 1;
                self.updatd = false;
                continue;
            }
            self.updatd = true;
            self.iupdat += 1;
            self.matupd(rr, dr);
            self.info = self.formt();
            if self.info != 0 {
                self.reset_memory();
                continue;
            }
        }
    }

    /// `errclb`: true on an input error.
    fn errclb(&mut self) -> bool {
        let mut err = self.n == 0 || self.m == 0 || self.factr < 0.0;
        for i in 0..self.n {
            if !(0..=3).contains(&self.nbd[i]) || (self.nbd[i] == 2 && self.l[i] > self.u[i]) {
                err = true;
            }
        }
        if err {
            self.task = Task::Error;
            self.msg = Msg::Other;
        }
        err
    }

    fn active(&mut self, x: &mut [f64]) {
        self.prjctd = false;
        self.cnstnd = false;
        self.boxed = true;
        for i in 0..self.n {
            let nb = self.nbd[i];
            if nb > 0 {
                if nb <= 2 && x[i] <= self.l[i] {
                    if x[i] < self.l[i] {
                        self.prjctd = true;
                        x[i] = self.l[i];
                    }
                } else if nb >= 2 && x[i] >= self.u[i] && x[i] > self.u[i] {
                    self.prjctd = true;
                    x[i] = self.u[i];
                }
            }
        }
        for i in 0..self.n {
            if self.nbd[i] != 2 {
                self.boxed = false;
            }
            if self.nbd[i] == 0 {
                self.iwhere[i] = -1;
            } else {
                self.cnstnd = true;
                self.iwhere[i] = if self.nbd[i] == 2 && self.u[i] - self.l[i] <= 0.0 {
                    3
                } else {
                    0
                };
            }
        }
    }

    /// `cauchy`: the generalized Cauchy point into `z`; returns `info`.
    fn cauchy(&mut self, x: &[f64], g: &[f64]) -> i32 {
        let (n, m, col, head, theta) = (self.n, self.m, self.col, self.head, self.theta);
        let (mut f1, mut tl, mut tu) = (0.0f64, 0.0f64, 0.0f64);
        if self.sbgnrm <= 0.0 {
            self.z.copy_from_slice(x);
            return 0;
        }
        let mut bnded = true;
        let mut nfree = n as i64;
        let mut nbreak: i64 = -1;
        let mut ibkmin: usize = 0;
        let mut bkmin = 0.0f64;
        let col2 = 2 * col;
        // p = wa[0..2m], c = wa[2m..4m], wbp = wa[4m..6m], v = wa[6m..8m]
        let (p0, c0, wbp0, v0) = (0, 2 * m, 4 * m, 6 * m);
        for i in 0..col2 {
            self.wa[p0 + i] = 0.0;
        }
        for i in 0..n {
            let neggi = -g[i];
            let nb = self.nbd[i];
            if self.iwhere[i] != 3 && self.iwhere[i] != -1 {
                if nb <= 2 {
                    tl = x[i] - self.l[i];
                }
                if nb >= 2 {
                    tu = self.u[i] - x[i];
                }
                let xlower = nb <= 2 && tl <= 0.0;
                let xupper = nb >= 2 && tu <= 0.0;
                self.iwhere[i] = 0;
                if xlower {
                    if neggi <= 0.0 {
                        self.iwhere[i] = 1;
                    }
                } else if xupper {
                    if neggi >= 0.0 {
                        self.iwhere[i] = 2;
                    }
                } else if neggi.abs() <= 0.0 {
                    self.iwhere[i] = -3;
                }
            }
            let mut pointr = head;
            if self.iwhere[i] != 0 && self.iwhere[i] != -1 {
                self.d[i] = 0.0;
            } else {
                self.d[i] = neggi;
                f1 = fma(-neggi, neggi, f1);
                for j in 0..col {
                    self.wa[p0 + j] = fma(self.wy[i + n * pointr], neggi, self.wa[p0 + j]);
                    self.wa[p0 + col + j] =
                        fma(self.ws[i + n * pointr], neggi, self.wa[p0 + col + j]);
                    pointr = (pointr + 1) % m;
                }
                if nb <= 2 && nb != 0 && neggi < 0.0 {
                    nbreak += 1;
                    let k = nbreak as usize;
                    self.indx2[k] = i;
                    self.t[k] = tl / (-neggi);
                    if nbreak == 0 || self.t[k] < bkmin {
                        bkmin = self.t[k];
                        ibkmin = k;
                    }
                } else if nb >= 2 && neggi > 0.0 {
                    nbreak += 1;
                    let k = nbreak as usize;
                    self.indx2[k] = i;
                    self.t[k] = tu / neggi;
                    if nbreak == 0 || self.t[k] < bkmin {
                        bkmin = self.t[k];
                        ibkmin = k;
                    }
                } else {
                    nfree -= 1;
                    self.indx2[nfree as usize] = i;
                    if neggi.abs() > 0.0 {
                        bnded = false;
                    }
                }
            }
        }
        if theta != 1.0 {
            blas::dscal(col, theta, &mut self.wa[p0 + col..p0 + 2 * col]);
        }
        self.z.copy_from_slice(x);
        if nbreak == -1 && nfree == n as i64 {
            return 0;
        }
        for j in 0..col2 {
            self.wa[c0 + j] = 0.0;
        }
        let mut f2 = -theta * f1;
        let f2_org = f2;
        if col > 0 {
            let info = self.bmv_wa(p0, v0);
            if info != 0 {
                return info;
            }
            f2 -= blas::ddot(col2, &self.wa[v0..v0 + col2], &self.wa[p0..p0 + col2]);
        }
        let mut dtm = -f1 / f2;
        let mut tsum = 0.0f64;
        self.nseg = 1;
        let mut nleft = nbreak;
        let mut iter = 0i64;
        let mut tj = 0.0f64;
        let mut broke = false;
        // `while (nbreak > -1)`: nbreak is fixed inside, the body leaves by break / return
        while nbreak > -1 && !broke {
            let tj0 = tj;
            let ibp;
            if iter == 0 {
                tj = bkmin;
                ibp = self.indx2[ibkmin];
            } else {
                if iter == 1 && ibkmin as i64 != nbreak {
                    let nb = nbreak as usize;
                    self.t[ibkmin] = self.t[nb];
                    self.indx2[ibkmin] = self.indx2[nb];
                }
                hpsolb(nleft as usize, &mut self.t, &mut self.indx2, iter - 1);
                tj = self.t[nleft as usize];
                ibp = self.indx2[nleft as usize];
            }
            let dt = tj - tj0;
            if dtm < dt {
                if dtm <= 0.0 {
                    dtm = 0.0;
                }
                tsum += dtm;
                blas::daxpy(n, tsum, &self.d, &mut self.z);
                if col > 0 {
                    let (pc, cc) = self.wa.split_at_mut(c0);
                    blas::daxpy(col2, dtm, &pc[p0..p0 + col2], &mut cc[..col2]);
                }
                return 0;
            }
            tsum += dt;
            nleft -= 1;
            iter += 1;
            let mut dibp = self.d[ibp];
            self.d[ibp] = 0.0;
            let zibp;
            if dibp > 0.0 {
                zibp = self.u[ibp] - x[ibp];
                self.z[ibp] = self.u[ibp];
                self.iwhere[ibp] = 2;
            } else {
                zibp = self.l[ibp] - x[ibp];
                self.z[ibp] = self.l[ibp];
                self.iwhere[ibp] = 1;
            }
            if nleft == -1 && nbreak == n as i64 {
                dtm = dt;
                if col > 0 {
                    let (pc, cc) = self.wa.split_at_mut(c0);
                    blas::daxpy(col2, dtm, &pc[p0..p0 + col2], &mut cc[..col2]);
                }
                return 0;
            }
            self.nseg += 1;
            let dibp2 = dibp * dibp; // pow(dibp, 2.0)
            // f1 + dt*f2 + dibp2 - theta*dibp*zibp
            f1 = fma(-(theta * dibp), zibp, fma(dt, f2, f1) + dibp2);
            f2 = fma(-theta, dibp2, f2);
            if col > 0 {
                {
                    let (pc, cc) = self.wa.split_at_mut(c0);
                    blas::daxpy(col2, dt, &pc[p0..p0 + col2], &mut cc[..col2]);
                }
                let mut pointr = head;
                for j in 0..col {
                    self.wa[wbp0 + j] = self.wy[ibp + n * pointr];
                    self.wa[wbp0 + col + j] = theta * self.ws[ibp + n * pointr];
                    pointr = (pointr + 1) % m;
                }
                let info = self.bmv_wa(wbp0, v0);
                if info != 0 {
                    return info;
                }
                let wmc = blas::ddot(col2, &self.wa[c0..c0 + col2], &self.wa[v0..v0 + col2]);
                let wmp = blas::ddot(col2, &self.wa[p0..p0 + col2], &self.wa[v0..v0 + col2]);
                let wmw = blas::ddot(col2, &self.wa[wbp0..wbp0 + col2], &self.wa[v0..v0 + col2]);
                dibp = -dibp;
                {
                    let (pp, rest) = self.wa.split_at_mut(wbp0);
                    blas::daxpy(col2, dibp, &rest[..col2], &mut pp[p0..p0 + col2]);
                }
                dibp = -dibp;
                f1 = fma(dibp, wmc, f1);
                // f2 + dibp*2.0*wmp - dibp2*wmw
                f2 = fma(-dibp2, wmw, fma(dibp * 2.0, wmp, f2));
            }
            f2 = (EPSMACH * f2_org).max(f2);
            if nleft >= 0 {
                dtm = -f1 / f2;
            } else if bnded {
                dtm = 0.0;
                broke = true;
                break;
            } else {
                dtm = -f1 / f2;
                broke = true;
                break;
            }
        }
        let _ = broke;
        if dtm <= 0.0 {
            dtm = 0.0;
        }
        tsum += dtm;
        blas::daxpy(n, tsum, &self.d, &mut self.z);
        if col > 0 {
            let (pc, cc) = self.wa.split_at_mut(c0);
            blas::daxpy(col2, dtm, &pc[p0..p0 + col2], &mut cc[..col2]);
        }
        0
    }

    /// `bmv(m, sy, wt, col, &wa[v_off], &wa[p_off], info)`, in place in `wa` (disjoint).
    fn bmv_wa(&mut self, v_off: usize, p_off: usize) -> i32 {
        let c2 = 2 * self.col;
        let wa: &mut [f64] = &mut self.wa;
        if v_off > p_off {
            let (lo, hi) = wa.split_at_mut(v_off);
            bmv(
                self.m,
                &self.sy,
                &self.wt,
                self.col,
                &hi[..c2],
                &mut lo[p_off..p_off + c2],
            )
        } else {
            let (lo, hi) = wa.split_at_mut(p_off);
            bmv(
                self.m,
                &self.sy,
                &self.wt,
                self.col,
                &lo[v_off..v_off + c2],
                &mut hi[..c2],
            )
        }
    }

    /// `freev`: the free / active sets; returns `wrk`.
    fn freev(&mut self) -> bool {
        let n = self.n;
        self.nenter = 0;
        self.ileave = n;
        if self.iter > 0 && self.cnstnd {
            for i in 0..self.nfree {
                let k = self.index[i];
                if self.iwhere[k] > 0 {
                    self.ileave -= 1;
                    self.indx2[self.ileave] = k;
                }
            }
            for i in self.nfree..n {
                let k = self.index[i];
                if self.iwhere[k] <= 0 {
                    self.indx2[self.nenter] = k;
                    self.nenter += 1;
                }
            }
        }
        let wrk = self.ileave < n || self.nenter > 0 || self.updatd;
        self.nfree = 0;
        let mut iact = n;
        for i in 0..n {
            if self.iwhere[i] <= 0 {
                self.index[self.nfree] = i;
                self.nfree += 1;
            } else {
                iact -= 1;
                self.index[iact] = i;
            }
        }
        wrk
    }

    /// `formk`: the LEL^T factorization of the middle matrix; returns `info`.
    fn formk(&mut self) -> i32 {
        let (n, m, col, head, theta) = (self.n, self.m, self.col, self.head, self.theta);
        let nsub = self.nfree;
        let (ws, wy) = (&self.ws, &self.wy);
        let (ind, indx2) = (&self.index, &self.indx2);
        let wn1 = &mut self.snd;
        let m2 = 2 * m;
        #[allow(clippy::needless_late_init)]
        let upcl;
        if self.updatd {
            if self.iupdat > m {
                for jy in 0..m - 1 {
                    let js = m + jy;
                    let cnt = m - (jy + 1);
                    for k in 0..cnt {
                        wn1[jy + m2 * jy + k] = wn1[(jy + 1) + m2 * (jy + 1) + k];
                    }
                    for k in 0..cnt {
                        wn1[js + m2 * js + k] = wn1[(js + 1) + m2 * (js + 1) + k];
                    }
                    for k in 0..m - 1 {
                        wn1[m + m2 * jy + k] = wn1[(m + 1) + m2 * (jy + 1) + k];
                    }
                }
            }
            let (pbegin, pend, dbegin, dend) = (0, nsub, nsub, n);
            let iy = col - 1;
            let is = m + col - 1;
            let mut ipntr = head + col - 1;
            if ipntr >= m {
                ipntr -= m;
            }
            let mut jpntr = head;
            for jy in 0..col {
                let js = m + jy;
                let (mut temp1, mut temp2, mut temp3) = (0.0f64, 0.0f64, 0.0f64);
                for &k1 in &ind[pbegin..pend] {
                    temp1 = fma(wy[k1 + n * ipntr], wy[k1 + n * jpntr], temp1);
                }
                for &k1 in &ind[dbegin..dend] {
                    temp2 = fma(ws[k1 + n * ipntr], ws[k1 + n * jpntr], temp2);
                    temp3 = fma(ws[k1 + n * ipntr], wy[k1 + n * jpntr], temp3);
                }
                wn1[iy + m2 * jy] = temp1;
                wn1[is + m2 * js] = temp2;
                wn1[is + m2 * jy] = temp3;
                jpntr = (jpntr + 1) % m;
            }
            let jy = col - 1;
            let mut jpntr = head + col - 1;
            if jpntr >= m {
                jpntr -= m;
            }
            let mut ipntr = head;
            for i in 0..col {
                let is = m + i;
                let mut temp3 = 0.0f64;
                for &k1 in &ind[pbegin..pend] {
                    temp3 = fma(ws[k1 + n * ipntr], wy[k1 + n * jpntr], temp3);
                }
                ipntr = (ipntr + 1) % m;
                wn1[is + m2 * jy] = temp3;
            }
            upcl = col - 1;
        } else {
            upcl = col;
        }
        let mut ipntr = head;
        for iy in 0..upcl {
            let is = m + iy;
            let mut jpntr = head;
            for jy in 0..=iy {
                let js = m + jy;
                let (mut temp1, mut temp2, mut temp3, mut temp4) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for &k1 in &indx2[..self.nenter] {
                    temp1 = fma(wy[k1 + n * ipntr], wy[k1 + n * jpntr], temp1);
                    temp2 = fma(ws[k1 + n * ipntr], ws[k1 + n * jpntr], temp2);
                }
                for &k1 in &indx2[self.ileave..n] {
                    temp3 = fma(wy[k1 + n * ipntr], wy[k1 + n * jpntr], temp3);
                    temp4 = fma(ws[k1 + n * ipntr], ws[k1 + n * jpntr], temp4);
                }
                wn1[iy + m2 * jy] = wn1[iy + m2 * jy] + temp1 - temp3;
                wn1[is + m2 * js] = wn1[is + m2 * js] - temp2 + temp4;
                jpntr = (jpntr + 1) % m;
            }
            ipntr = (ipntr + 1) % m;
        }
        let mut ipntr = head;
        for is in m..m + upcl {
            let mut jpntr = head;
            for jy in 0..upcl {
                let (mut temp1, mut temp3) = (0.0f64, 0.0f64);
                for &k1 in &indx2[..self.nenter] {
                    temp1 = fma(ws[k1 + n * ipntr], wy[k1 + n * jpntr], temp1);
                }
                for &k1 in &indx2[self.ileave..n] {
                    temp3 = fma(ws[k1 + n * ipntr], wy[k1 + n * jpntr], temp3);
                }
                if is <= jy + m {
                    wn1[is + m2 * jy] = wn1[is + m2 * jy] + temp1 - temp3;
                } else {
                    wn1[is + m2 * jy] = wn1[is + m2 * jy] - temp1 + temp3;
                }
                jpntr = (jpntr + 1) % m;
            }
            ipntr = (ipntr + 1) % m;
        }
        let wn = &mut self.wn;
        for iy in 0..col {
            let is = col + iy;
            let is1 = m + iy;
            for jy in 0..=iy {
                let js = col + jy;
                let js1 = m + jy;
                wn[jy + m2 * iy] = wn1[iy + m2 * jy] / theta;
                wn[js + m2 * is] = wn1[is1 + m2 * js1] * theta;
            }
            for jy in 0..iy {
                wn[jy + m2 * is] = -wn1[is1 + m2 * jy];
            }
            for jy in iy..col {
                wn[jy + m2 * is] = wn1[is1 + m2 * jy];
            }
            wn[iy + m2 * iy] += self.sy[iy + m * iy];
        }
        if blas::dpotrf_upper(col, wn, m2) != 0 {
            return -1;
        }
        let col2 = 2 * col;
        {
            // dtrtrs('U','T','N', col, col, wn, m2, &wn[m2*col], m2): the factor and the
            // right-hand sides are disjoint columns of wn
            let (a, b) = wn.split_at_mut(m2 * col);
            blas::dtrtrs_upper(true, col, col, a, m2, b, m2);
        }
        for is in col..col2 {
            for js in is..col2 {
                let dot = blas::ddot(
                    col,
                    &wn[m2 * is..m2 * is + col],
                    &wn[m2 * js..m2 * js + col],
                );
                wn[is + m2 * js] += dot;
            }
        }
        let info = blas::dpotrf_upper(col, &mut wn[col + m2 * col..], m2);
        if info != 0 {
            return -2;
        }
        0
    }

    /// `cmprlb`: `r = -Z'B(xcp - xk) - Z'g`; returns `info`.
    fn cmprlb(&mut self, x: &[f64], g: &[f64]) -> i32 {
        let (n, m, col, theta) = (self.n, self.m, self.col, self.theta);
        if !self.cnstnd && col > 0 {
            for i in 0..n {
                self.r[i] = -g[i];
            }
            return 0;
        }
        for i in 0..self.nfree {
            let k = self.index[i];
            self.r[i] = fma(-theta, self.z[k] - x[k], -g[k]);
        }
        // bmv(m, sy, wt, col, &wa[2m], wa)
        if self.bmv_wa(2 * m, 0) != 0 {
            return -8;
        }
        let mut pointr = self.head;
        for j in 0..col {
            let a1 = self.wa[j];
            let a2 = theta * self.wa[col + j];
            for i in 0..self.nfree {
                let k = self.index[i];
                self.r[i] = fma(
                    self.ws[k + n * pointr],
                    a2,
                    fma(self.wy[k + n * pointr], a1, self.r[i]),
                );
            }
            pointr = (pointr + 1) % m;
        }
        0
    }

    /// `subsm`: the subspace minimization; `d` = `r` on entry (as mainlb passes `z, r`).
    fn subsm(&mut self, xx: &[f64], gg: &[f64]) -> i32 {
        // mainlb: subsm(n, m, nfree, index, l, u, nbd, z, r, xp, ws, wy, theta, x, g, …, wa, wn)
        let (n, m, col, head, theta) = (self.n, self.m, self.col, self.head, self.theta);
        let nsub = self.nfree;
        if nsub == 0 {
            return 0;
        }
        let ind = &self.index;
        let d = &mut self.r;
        let x = &mut self.z;
        let wv = &mut self.wa;
        let mut pointr = head;
        for i in 0..col {
            let (mut temp1, mut temp2) = (0.0f64, 0.0f64);
            for j in 0..nsub {
                let k = ind[j];
                temp1 = fma(self.wy[k + n * pointr], d[j], temp1);
                temp2 = fma(self.ws[k + n * pointr], d[j], temp2);
            }
            wv[i] = temp1;
            wv[col + i] = theta * temp2;
            pointr = (pointr + 1) % m;
        }
        let m2 = 2 * m;
        let col2 = 2 * col;
        let info = blas::dtrtrs_upper(true, col2, 1, &self.wn, m2, &mut wv[..], m2);
        if info != 0 {
            return info;
        }
        for v in wv.iter_mut().take(col) {
            *v = -*v;
        }
        let info = blas::dtrtrs_upper(false, col2, 1, &self.wn, m2, &mut wv[..], m2);
        if info != 0 {
            return info;
        }
        let mut pointr = head;
        for jy in 0..col {
            let js = col + jy;
            for i in 0..nsub {
                let k = ind[i];
                d[i] = fma(
                    self.ws[k + n * pointr],
                    wv[js],
                    d[i] + (self.wy[k + n * pointr] * wv[jy] / theta),
                );
            }
            pointr = (pointr + 1) % m;
        }
        blas::dscal(nsub, 1.0 / theta, &mut d[..]);
        self.iword = 0;
        self.xp.copy_from_slice(x);
        let (l, u, nbd) = (&self.l, &self.u, &self.nbd);
        for i in 0..nsub {
            let k = ind[i];
            let dk = d[i];
            let xk = x[k];
            match nbd[k] {
                0 => x[k] = xk + dk,
                1 => {
                    x[k] = l[k].max(xk + dk);
                    if x[k] == l[k] {
                        self.iword = 1;
                    }
                }
                2 => {
                    let xk = l[k].max(xk + dk);
                    x[k] = u[k].min(xk);
                    if x[k] == l[k] || x[k] == u[k] {
                        self.iword = 1;
                    }
                }
                3 => {
                    x[k] = u[k].min(xk + dk);
                    if x[k] == u[k] {
                        self.iword = 1;
                    }
                }
                _ => {}
            }
        }
        if self.iword == 0 {
            return 0;
        }
        let mut dd_p = 0.0f64;
        for i in 0..n {
            dd_p = fma(x[i] - xx[i], gg[i], dd_p);
        }
        if dd_p > 0.0 {
            x.copy_from_slice(&self.xp);
        } else {
            return 0;
        }
        let mut alpha = 1.0f64;
        let mut temp1 = 1.0f64;
        let mut ibd = 0usize;
        for i in 0..nsub {
            let k = ind[i];
            let dk = d[i];
            if nbd[k] != 0 {
                if dk < 0.0 && nbd[k] <= 2 {
                    let temp2 = l[k] - x[k];
                    if temp2 >= 0.0 {
                        temp1 = 0.0;
                    } else if dk * alpha < temp2 {
                        temp1 = temp2 / dk;
                    }
                } else if dk > 0.0 && nbd[k] >= 2 {
                    let temp2 = u[k] - x[k];
                    if temp2 <= 0.0 {
                        temp1 = 0.0;
                    } else if dk * alpha > temp2 {
                        temp1 = temp2 / dk;
                    }
                }
                if temp1 < alpha {
                    alpha = temp1;
                    ibd = i;
                }
            }
        }
        if alpha < 1.0 {
            let dk = d[ibd];
            let k = ind[ibd];
            if dk > 0.0 {
                x[k] = u[k];
                d[ibd] = 0.0;
            } else if dk < 0.0 {
                x[k] = l[k];
                d[ibd] = 0.0;
            }
        }
        for i in 0..nsub {
            let k = ind[i];
            x[k] = fma(alpha, d[i], x[k]);
        }
        0
    }

    /// `lnsrlb`.
    fn lnsrlb(&mut self, x: &mut [f64], f: f64, g: &[f64]) {
        let n = self.n;
        let (ftol, gtol, xtol) = (1e-3, 0.9, 0.1);
        if self.msg != Msg::FgLnsrch {
            self.dnorm = blas::dnrm2(n, &self.d);
            self.dtd = self.dnorm * self.dnorm;
            self.stpmx = 1.0e10;
            if self.cnstnd {
                if self.iter == 0 {
                    self.stpmx = 1.0;
                } else {
                    for i in 0..n {
                        let a1 = self.d[i];
                        if self.nbd[i] != 0 {
                            if a1 < 0.0 && self.nbd[i] <= 2 {
                                let a2 = self.l[i] - x[i];
                                if a2 >= 0.0 {
                                    self.stpmx = 0.0;
                                } else if a1 * self.stpmx < a2 {
                                    self.stpmx = a2 / a1;
                                }
                            } else if a1 > 0.0 && self.nbd[i] >= 2 {
                                let a2 = self.u[i] - x[i];
                                if a2 <= 0.0 {
                                    self.stpmx = 0.0;
                                } else if a1 * self.stpmx > a2 {
                                    self.stpmx = a2 / a1;
                                }
                            }
                        }
                    }
                }
            }
            self.stp = if self.iter == 0 && !self.boxed {
                (1.0 / self.dnorm).min(self.stpmx)
            } else {
                1.0
            };
            self.t.copy_from_slice(x);
            self.r.copy_from_slice(g);
            self.fold = f;
            self.ifun = 0;
            self.iback = 0;
            self.ln_task = Task::Start;
            self.ln_msg = Msg::None;
        }
        self.gd = blas::ddot(n, g, &self.d);
        if self.ifun == 0 {
            self.gdold = self.gd;
            if self.gd >= 0.0 {
                self.info = -4;
                return;
            }
        }
        let mut stp = self.stp;
        dcsrch(
            f,
            self.gd,
            &mut stp,
            ftol,
            gtol,
            xtol,
            0.0,
            self.stpmx,
            &mut self.ln_task,
            &mut self.ln_msg,
            &mut self.search,
        );
        self.stp = stp;
        self.xstep = stp * self.dnorm;
        if self.ln_task != Task::Convergence && self.ln_task != Task::Warning {
            self.task = Task::Fg;
            self.msg = Msg::FgLnsrch;
            self.ifun += 1;
            self.nfgv += 1;
            self.iback = self.ifun - 1;
            if stp == 1.0 {
                x.copy_from_slice(&self.z);
            } else {
                for i in 0..n {
                    x[i] = fma(stp, self.d[i], self.t[i]);
                    if self.nbd[i] == 1 || self.nbd[i] == 2 {
                        x[i] = x[i].max(self.l[i]);
                    }
                    if self.nbd[i] == 2 || self.nbd[i] == 3 {
                        x[i] = x[i].min(self.u[i]);
                    }
                }
            }
        } else {
            self.task = Task::NewX;
            self.msg = Msg::None;
        }
    }

    /// `matupd`.
    fn matupd(&mut self, rr: f64, dr: f64) {
        let (n, m) = (self.n, self.m);
        if self.iupdat <= m {
            self.col = self.iupdat;
            self.itail = (self.head + self.iupdat - 1) % m;
        } else {
            self.itail = (self.itail + 1) % m;
            self.head = (self.head + 1) % m;
        }
        let it = self.itail;
        self.ws[it * n..(it + 1) * n].copy_from_slice(&self.d);
        self.wy[it * n..(it + 1) * n].copy_from_slice(&self.r);
        self.theta = rr / dr;
        let col = self.col;
        if self.iupdat > m {
            for j in 1..col {
                for k in 0..j {
                    self.ss[m * (j - 1) + k] = self.ss[1 + m * j + k];
                }
                for k in 0..col - j {
                    self.sy[(j - 1) + m * (j - 1) + k] = self.sy[j + m * j + k];
                }
            }
        }
        let mut pointr = self.head;
        for j in 0..col - 1 {
            self.sy[col - 1 + m * j] =
                blas::ddot(n, &self.d, &self.wy[pointr * n..(pointr + 1) * n]);
            self.ss[j + m * (col - 1)] =
                blas::ddot(n, &self.ws[pointr * n..(pointr + 1) * n], &self.d);
            pointr = (pointr + 1) % m;
        }
        self.ss[(col - 1) + m * (col - 1)] = if self.stp == 1.0 {
            self.dtd
        } else {
            self.stp * self.stp * self.dtd
        };
        self.sy[(col - 1) + m * (col - 1)] = dr;
    }

    /// `formt`; returns `info`.
    fn formt(&mut self) -> i32 {
        let (m, col, theta) = (self.m, self.col, self.theta);
        for j in 0..col {
            self.wt[m * j] = theta * self.ss[m * j];
        }
        for i in 1..col {
            for j in i..col {
                let k1 = i.min(j);
                let mut ddum = 0.0f64;
                for k in 0..k1 {
                    ddum += (self.sy[i + m * k] * self.sy[j + m * k]) / self.sy[k + m * k];
                }
                self.wt[i + m * j] = fma(theta, self.ss[i + m * j], ddum);
            }
        }
        let info = blas::dpotrf_upper(col, &mut self.wt, m);
        if info != 0 {
            return -3;
        }
        0
    }
}

/// `bmv`: the product of the 2m×2m middle matrix with `v`, into `p`; returns `info`.
fn bmv(m: usize, sy: &[f64], wt: &[f64], col: usize, v: &[f64], p: &mut [f64]) -> i32 {
    if col == 0 {
        return 0;
    }
    p[col] = v[col];
    for i in 1..col {
        let i2 = col + i;
        let mut ssum = 0.0f64;
        for k in 0..i {
            ssum += sy[i + m * k] * v[k] / sy[k + m * k];
        }
        p[i2] = v[i2] + ssum;
    }
    let info = blas::dtrtrs_upper(true, col, 1, wt, m, &mut p[col..], col);
    if info != 0 {
        return info;
    }
    for i in 0..col {
        p[i] = v[i] / sy[i + m * i].sqrt();
    }
    let info = blas::dtrtrs_upper(false, col, 1, wt, m, &mut p[col..], col);
    if info != 0 {
        return info;
    }
    for i in 0..col {
        p[i] = -p[i] / sy[i + m * i].sqrt();
    }
    for i in 0..col {
        let mut ssum = 0.0f64;
        for k in i + 1..col {
            ssum += sy[k + m * i] * p[col + k] / sy[i + m * i];
        }
        p[i] += ssum;
    }
    0
}

/// `projgr`: the infinity norm of the projected gradient.
fn projgr(n: usize, l: &[f64], u: &[f64], nbd: &[i32], x: &[f64], g: &[f64]) -> f64 {
    let mut sbgnrm = 0.0f64;
    for i in 0..n {
        let mut gi = g[i];
        if gi.is_nan() {
            return gi;
        }
        if nbd[i] != 0 {
            if gi < 0.0 {
                if nbd[i] >= 2 {
                    gi = (x[i] - u[i]).max(gi);
                }
            } else if nbd[i] <= 2 {
                gi = (x[i] - l[i]).min(gi);
            }
        }
        sbgnrm = sbgnrm.max(gi.abs());
    }
    sbgnrm
}

/// `hpsolb`: the heap of breakpoints (1-based within, as the C).
fn hpsolb(n: usize, t: &mut [f64], iorder: &mut [usize], iheap: i64) {
    if iheap == 0 {
        for k in 2..=n + 1 {
            let ddum = t[k - 1];
            let indxin = iorder[k - 1];
            let mut i = k;
            while i > 1 {
                let j = i / 2;
                if ddum < t[j - 1] {
                    t[i - 1] = t[j - 1];
                    iorder[i - 1] = iorder[j - 1];
                    i = j;
                } else {
                    break;
                }
            }
            t[i - 1] = ddum;
            iorder[i - 1] = indxin;
        }
    }
    if n > 0 {
        let mut i = 1;
        let out = t[0];
        let indxout = iorder[0];
        let ddum = t[n];
        let indxin = iorder[n];
        loop {
            let mut j = i + i;
            if j <= n {
                if t[j] < t[j - 1] {
                    j += 1;
                }
                if t[j - 1] < ddum {
                    t[i - 1] = t[j - 1];
                    iorder[i - 1] = iorder[j - 1];
                    i = j;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        t[i - 1] = ddum;
        iorder[i - 1] = indxin;
        t[n] = out;
        iorder[n] = indxout;
    }
}

/// `dcsrch` (Moré–Thuente).
#[allow(clippy::too_many_arguments)]
fn dcsrch(
    f: f64,
    g: f64,
    stp: &mut f64,
    ftol: f64,
    gtol: f64,
    xtol: f64,
    stpmin: f64,
    stpmax: f64,
    task: &mut Task,
    msg: &mut Msg,
    s: &mut Search,
) {
    let (xtrapl, xtrapu) = (1.1f64, 4.0f64);
    if *task == Task::Start {
        if *stp < stpmin
            || *stp > stpmax
            || g >= 0.0
            || ftol < 0.0
            || gtol < 0.0
            || xtol < 0.0
            || stpmin < 0.0
            || stpmax < stpmin
        {
            *task = Task::Error;
            *msg = Msg::Other;
            return;
        }
        s.brackt = false;
        s.stage = 1;
        s.finit = f;
        s.ginit = g;
        s.gtest = ftol * s.ginit;
        s.width = stpmax - stpmin;
        s.width1 = s.width / 0.5;
        s.stx = 0.0;
        s.fx = s.finit;
        s.gx = s.ginit;
        s.sty = 0.0;
        s.fy = s.finit;
        s.gy = s.ginit;
        s.stmin = 0.0;
        s.stmax = fma(xtrapu, *stp, *stp);
        *task = Task::Fg;
        *msg = Msg::None;
        return;
    }
    let ftest = fma(*stp, s.gtest, s.finit);
    if s.stage == 1 && f <= ftest && g >= 0.0 {
        s.stage = 2;
    }
    if s.brackt && (*stp <= s.stmin || *stp >= s.stmax) {
        *task = Task::Warning;
        *msg = Msg::WarnRound;
    }
    if s.brackt && (s.stmax - s.stmin) <= xtol * s.stmax {
        *task = Task::Warning;
        *msg = Msg::WarnXtol;
    }
    if *stp == stpmax && f <= ftest && g <= s.gtest {
        *task = Task::Warning;
        *msg = Msg::WarnStpmax;
    }
    if *stp == stpmin && (f > ftest || g >= s.gtest) {
        *task = Task::Warning;
        *msg = Msg::WarnStpmin;
    }
    if f <= ftest && g.abs() <= gtol * (-s.ginit) {
        *task = Task::Convergence;
    }
    if *task == Task::Warning || *task == Task::Convergence {
        return;
    }
    if s.stage == 1 && f <= s.fx && f > ftest {
        let fm = fma(-*stp, s.gtest, f);
        let mut fxm = fma(-s.stx, s.gtest, s.fx);
        let mut fym = fma(-s.sty, s.gtest, s.fy);
        let gm = g - s.gtest;
        let mut gxm = s.gx - s.gtest;
        let mut gym = s.gy - s.gtest;
        dcstep(
            &mut s.stx,
            &mut fxm,
            &mut gxm,
            &mut s.sty,
            &mut fym,
            &mut gym,
            stp,
            fm,
            gm,
            &mut s.brackt,
            s.stmin,
            s.stmax,
        );
        s.fx = fma(s.stx, s.gtest, fxm);
        s.fy = fma(s.sty, s.gtest, fym);
        s.gx = gxm + s.gtest;
        s.gy = gym + s.gtest;
    } else {
        dcstep(
            &mut s.stx,
            &mut s.fx,
            &mut s.gx,
            &mut s.sty,
            &mut s.fy,
            &mut s.gy,
            stp,
            f,
            g,
            &mut s.brackt,
            s.stmin,
            s.stmax,
        );
    }
    if s.brackt {
        if (s.sty - s.stx).abs() >= 0.66 * s.width1 {
            *stp = fma(0.5, s.sty - s.stx, s.stx);
        }
        s.width1 = s.width;
        s.width = (s.sty - s.stx).abs();
    }
    if s.brackt {
        s.stmin = s.stx.min(s.sty);
        s.stmax = s.stx.max(s.sty);
    } else {
        s.stmin = fma(xtrapl, *stp - s.stx, *stp);
        s.stmax = fma(xtrapu, *stp - s.stx, *stp);
    }
    *stp = stp.max(stpmin);
    *stp = stp.min(stpmax);
    if (s.brackt && (*stp <= s.stmin || *stp >= s.stmax))
        || (s.brackt && s.stmax - s.stmin <= xtol * s.stmax)
    {
        *stp = s.stx;
    }
    *task = Task::Fg;
    *msg = Msg::None;
}

/// `dcstep`: the safeguarded step.
#[allow(clippy::too_many_arguments)]
fn dcstep(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: &mut f64,
    fp: f64,
    dp: f64,
    brackt: &mut bool,
    stpmin: f64,
    stpmax: f64,
) {
    let sgnd = dp * (*dx / dx.abs());
    let stpf;
    if fp > *fx {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs().max(dp.abs()));
        let ts = theta / s;
        let mut gamma = s * fma(-(*dx / s), dp / s, ts * ts).sqrt();
        if *stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = fma(r, *stp - *stx, *stx);
        let stpq = fma(
            (*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0,
            *stp - *stx,
            *stx,
        );
        stpf = if (stpc - *stx).abs() < (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        *brackt = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs().max(dp.abs()));
        let ts = theta / s;
        let mut gamma = s * fma(-(*dx / s), dp / s, ts * ts).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = fma(r, *stx - *stp, *stp);
        let stpq = fma(dp / (dp - *dx), *stx - *stp, *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpc
        } else {
            stpq
        };
        *brackt = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs().max(dp.abs()));
        let ts = theta / s;
        let mut gamma = s * 0.0f64.max(fma(-(*dx / s), dp / s, ts * ts)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            fma(r, *stx - *stp, *stp)
        } else if *stp > *stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = fma(dp / (dp - *dx), *stx - *stp, *stp);
        if *brackt {
            let mut sf = if (stpc - *stp).abs() < (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            if *stp > *stx {
                sf = fma(0.66, *sty - *stp, *stp).min(sf);
            } else {
                sf = fma(0.66, *sty - *stp, *stp).max(sf);
            }
            stpf = sf;
        } else {
            let sf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = stpmin.max(stpmax.min(sf));
        }
    } else if *brackt {
        let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
        let s = theta.abs().max(dy.abs().max(dp.abs()));
        let ts = theta / s;
        let mut gamma = s * fma(-(*dy / s), dp / s, ts * ts).sqrt();
        if *stp > *sty {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dy;
        let r = p / q;
        stpf = fma(r, *sty - *stp, *stp);
    } else if *stp > *stx {
        stpf = stpmax;
    } else {
        stpf = stpmin;
    }
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    *stp = stpf;
}

/// `scipy.optimize.minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
/// options=opts)`: `fun(x) -> (f, g)`; `bounds` per variable (`±inf` for none).
pub fn minimize(
    mut fun: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    x0: &[f64],
    bounds: Option<&[(f64, f64)]>,
    opts: &Options,
) -> Result {
    let n = x0.len();
    let m = opts.maxcor;
    let pgtol = opts.gtol;
    let factr = opts.ftol / f64::EPSILON;
    let mut x0 = x0.to_vec();
    let (mut lo, mut hi) = (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]);
    if let Some(b) = bounds {
        for i in 0..n {
            lo[i] = b[i].0;
            hi[i] = b[i].1;
            // np.clip(x0, lo, hi)
            x0[i] = x0[i].max(lo[i]).min(hi[i]);
        }
    }
    let mut nbd = vec![0i32; n];
    let (mut l, mut u) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let (lf, uf) = (lo[i].is_finite(), hi[i].is_finite());
        if lf {
            l[i] = lo[i];
        }
        if uf {
            u[i] = hi[i];
        }
        nbd[i] = match (lf, uf) {
            (false, false) => 0,
            (true, false) => 1,
            (true, true) => 2,
            (false, true) => 3,
        };
    }
    // ScalarFunction: evaluated once at x0, cached on the last x
    let mut nfev = 1usize;
    let (mut cx, (mut cf, mut cg)) = (x0.clone(), fun(&x0));
    let mut x = x0.clone();
    let mut f = 0.0f64;
    let mut g = vec![0.0f64; n];
    let mut s = Lbfgsb::new(n, m, l, u, nbd, factr, pgtol, opts.maxls);
    let mut nit = 0usize;
    loop {
        s.mainlb(&mut x, &mut f, &mut g);
        match s.task {
            Task::Fg => {
                if x != cx {
                    let (nf, ng) = fun(&x);
                    nfev += 1;
                    cx = x.clone();
                    cf = nf;
                    cg = ng;
                }
                f = cf;
                g = cg.clone();
            }
            Task::NewX => {
                nit += 1;
                if nit >= opts.maxiter {
                    s.task = Task::Stop;
                    s.msg = Msg::StopIterc;
                } else if nfev > opts.maxfun {
                    s.task = Task::Stop;
                    s.msg = Msg::StopIter;
                }
            }
            _ => break,
        }
    }
    let status = if s.task == Task::Convergence {
        0
    } else if nfev > opts.maxfun || nit >= opts.maxiter {
        1
    } else {
        2
    };
    let message = format!("{:?}: {:?}", s.task, s.msg);
    Result {
        x,
        fun: f,
        jac: g,
        nit,
        nfev,
        status,
        message,
    }
}
