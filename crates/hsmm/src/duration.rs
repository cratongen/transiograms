use serde::{Deserialize, Serialize};
#[cfg(test)]
use transiograms_core::Stream;
use transiograms_core::error::{check_non_negative, check_positive, check_unit_oc};
use transiograms_core::numerics::{log_add, logsumexp_no_nan};
use transiograms_core::special::ln_gamma;
use transiograms_core::{Result, invalid};

/// Shifted laws on u = 1, 2, ...; truncated and renormalised on `1..=max_duration`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "law", rename_all = "snake_case")]
pub enum Duration {
    /// `p (1 - p)^(u - 1)`, `0 < p <= 1`.
    Geometric { p: f64 },
    /// `e^-rate rate^(u-1) / (u-1)!`, `rate >= 0`.
    Poisson { rate: f64 },
    /// `C(u + r - 2, u - 1) p^r (1 - p)^(u - 1)`.
    NegativeBinomial { r: f64, p: f64 },
    /// `pmf[u - 1]`; support `1..=pmf.len()`.
    Empirical { pmf: Vec<f64> },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DurationDist {
    pub law: Duration,
    pub frozen: bool,
    pub pseudocount: f64,
}

#[inline]
pub(crate) fn ln_mul(a: f64, b: f64) -> f64 {
    if a == 0.0 { 0.0 } else { a * b }
}

const MIN_P: f64 = 1e-12;
const POISSON_MAX_RATE: f64 = 1e6;

/// Zero-allocation moments `(mean, variance, log_z)` of `q(u) ∝ exp(h[u - 1] + theta * (u - 1))`
/// on `u = 1..=h.len()`, assuming finite `theta`.
#[inline]
fn tilted_moments(h: &[f64], theta: f64) -> (f64, f64, f64) {
    let mut max_lw = f64::NEG_INFINITY;
    for (i, &hi) in h.iter().enumerate() {
        let lw = (i as f64).mul_add(theta, hi);
        if lw > max_lw {
            max_lw = lw;
        }
    }
    let mut sum_w = 0.0;
    let mut sum_kw = 0.0;
    let mut sum_k2w = 0.0;
    for (i, &hi) in h.iter().enumerate() {
        let k = i as f64;
        let w = (k.mul_add(theta, hi) - max_lw).exp();
        sum_w += w;
        let kw = k * w;
        sum_kw += kw;
        sum_k2w = k.mul_add(kw, sum_k2w);
    }
    let inv_sw = 1.0 / sum_w;
    let mu_k = sum_kw * inv_sw;
    let mean = 1.0 + mu_k;
    let var = (sum_k2w * inv_sw - mu_k * mu_k).max(0.0);
    let log_z = max_lw + sum_w.ln();
    (mean, var, log_z)
}

/// Safeguarded Newton-Raphson solver for `E_theta[U] = mbar` over `q(u) ∝ exp(h[u-1] + theta*(u-1))`
/// on `1..=h.len()`, returning `(theta, log_z)`. Falls back to bisection whenever a Newton step
/// leaves the bracket `(lo, hi)`.
fn solve_mean_slice(h: &[f64], mbar: f64, hi_bound: f64, guess: Option<f64>) -> (f64, f64) {
    if h.len() <= 1 || mbar <= 1.0 {
        let theta = -1e6;
        return (theta, tilted_moments(h, theta).2);
    }
    let (mean_hi, _, lz_hi) = tilted_moments(h, hi_bound);
    if mean_hi <= mbar {
        return (hi_bound, lz_hi);
    }
    let mut hi = hi_bound;
    let mut lo = hi.min(0.0) - 1.0;
    while tilted_moments(h, lo).0 > mbar && lo > -1e6 {
        lo = hi - 2.0 * (hi - lo);
    }
    let mut theta = match guess {
        Some(g) if g > lo && g < hi && g.is_finite() => g,
        _ => 0.5 * (lo + hi),
    };
    for _ in 0..64 {
        let (mean, var, log_z) = tilted_moments(h, theta);
        let diff = mean - mbar;
        if diff.abs() <= 1e-13 * mbar {
            return (theta, log_z);
        }
        if diff > 0.0 {
            hi = theta;
        } else {
            lo = theta;
        }
        if hi - lo <= 1e-14 * (1.0 + theta.abs()) {
            let mid = 0.5 * (lo + hi);
            return (mid, tilted_moments(h, mid).2);
        }
        let next = if var > 1e-30 {
            theta - diff / var
        } else {
            f64::NAN
        };
        theta = if next > lo && next < hi && next != theta {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    (theta, tilted_moments(h, theta).2)
}

/// Closed-form `O(1)` truncated mean and variance of `q(u) ∝ exp(theta * (u - 1))` on `1..=m`
/// for `theta <= 0.0`.
#[inline]
fn geom_tilted_moments(m: usize, theta: f64) -> (f64, f64) {
    if m <= 1 {
        return (1.0, 0.0);
    }
    let mf = m as f64;
    let mt = mf * theta;
    if mt.abs() < 0.1 {
        // Bernoulli cumulant expansion of K(t) = ln((e^{mt} - 1) / (e^t - 1)); err < 1e-16.
        let m2 = mf * mf;
        let m4 = m2 * m2;
        let m6 = m4 * m2;
        let m8 = m4 * m4;
        let t2 = theta * theta;
        let t3 = t2 * theta;
        let t4 = t2 * t2;
        let t5 = t4 * theta;
        let t6 = t4 * t2;
        let t7 = t6 * theta;
        let c1 = (m2 - 1.0) / 12.0;
        let c3 = -(m4 - 1.0) / 720.0;
        let c5 = (m6 - 1.0) / 30_240.0;
        let c7 = -(m8 - 1.0) / 1_209_600.0;
        let mean = 0.5 * (mf + 1.0) + c1 * theta + c3 * t3 + c5 * t5 + c7 * t7;
        let var = (c1 + 3.0 * c3 * t2 + 5.0 * c5 * t4 + 7.0 * c7 * t6).max(0.0);
        (mean, var)
    } else {
        let q = theta.exp();
        let qm = mt.exp();
        let d1 = -theta.exp_m1();
        let dm = -mt.exp_m1();
        let mean = 1.0 / d1 - (mf * qm) / dm;
        let var = (q / (d1 * d1) - (mf * mf * qm) / (dm * dm)).max(0.0);
        (mean, var)
    }
}

/// `O(1)`-per-iteration safeguarded Newton solver for truncated Geometric MLE.
fn solve_geometric_p(m: usize, mbar: f64) -> f64 {
    let closed = (1.0 / mbar).min(1.0);
    if m <= 1 || closed >= 1.0 {
        return 1.0;
    }
    let theta_closed = (-closed).ln_1p();
    if (geom_tilted_moments(m, theta_closed).0 - mbar).abs() <= 1e-12 * mbar {
        return closed;
    }
    let hi_bound = (-MIN_P).ln_1p();
    if mbar <= 1.0 {
        return 1.0;
    }
    if geom_tilted_moments(m, hi_bound).0 <= mbar {
        return MIN_P;
    }
    let mut hi = hi_bound;
    let mut lo = hi.min(0.0) - 1.0;
    while geom_tilted_moments(m, lo).0 > mbar && lo > -1e6 {
        lo = hi - 2.0 * (hi - lo);
    }
    let mut theta = if theta_closed > lo && theta_closed < hi {
        theta_closed
    } else {
        0.5 * (lo + hi)
    };
    for _ in 0..64 {
        let (mean, var) = geom_tilted_moments(m, theta);
        let diff = mean - mbar;
        if diff.abs() <= 1e-13 * mbar {
            break;
        }
        if diff > 0.0 {
            hi = theta;
        } else {
            lo = theta;
        }
        if hi - lo <= 1e-14 * (1.0 + theta.abs()) {
            theta = 0.5 * (lo + hi);
            break;
        }
        let next = if var > 1e-30 {
            theta - diff / var
        } else {
            f64::NAN
        };
        theta = if next > lo && next < hi && next != theta {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    (-theta.exp_m1()).clamp(MIN_P, 1.0)
}

/// Brent's 1D minimization on `[ax, bx]` to tolerance `tol`, checking endpoints so boundary
/// optima are never missed.
fn brent_min(mut f: impl FnMut(f64) -> f64, ax: f64, bx: f64, tol: f64) -> (f64, f64) {
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    const ZEPS: f64 = 1e-15;
    let (mut a, mut b) = if ax < bx { (ax, bx) } else { (bx, ax) };
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0f64;
    let mut e = 0.0f64;

    for _ in 0..120 {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + ZEPS;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            let mut q2 = 2.0 * (q - r);
            if q2 > 0.0 {
                p = -p;
            }
            q2 = q2.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q2 * etemp).abs() && p > q2 * (a - x) && p < q2 * (b - x) {
                d = p / q2;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    let fa = f(ax);
    if fa < fx {
        x = ax;
        fx = fa;
    }
    let fb = f(bx);
    if fb < fx {
        x = bx;
        fx = fb;
    }
    (x, fx)
}

impl Duration {
    /// Untruncated log pmf at `u >= 1`.
    fn raw_log_pmf(&self, u: usize) -> f64 {
        let k = (u - 1) as f64;
        match self {
            Duration::Geometric { p } => p.ln() + ln_mul(k, (-p).ln_1p()),
            Duration::Poisson { rate } => -rate + ln_mul(k, rate.ln()) - ln_gamma(u as f64),
            Duration::NegativeBinomial { r, p } => {
                if *p >= 1.0 {
                    return if u == 1 { 0.0 } else { f64::NEG_INFINITY };
                }
                ln_gamma(k + r) - ln_gamma(*r) - ln_gamma(u as f64)
                    + r * p.ln()
                    + ln_mul(k, (-p).ln_1p())
            }
            Duration::Empirical { pmf } => match pmf.get(u - 1) {
                Some(&v) if v > 0.0 => v.ln(),
                _ => f64::NEG_INFINITY,
            },
        }
    }

    pub fn validate(&self, m: usize) -> Result<()> {
        match self {
            Duration::Geometric { p } => check_unit_oc(*p, "p")?,
            Duration::Poisson { rate } => check_non_negative(*rate, "rate")?,
            Duration::NegativeBinomial { r, p } => {
                check_positive(*r, "r")?;
                check_unit_oc(*p, "p")?;
            }
            Duration::Empirical { pmf } => {
                if pmf.is_empty() {
                    return invalid("empirical duration pmf must not be empty");
                }
                for &v in pmf {
                    check_non_negative(v, "pmf")?;
                }
            }
        }
        if m == 0 {
            return invalid("max_duration must be at least 1");
        }
        let has_mass = match self {
            Duration::Geometric { .. }
            | Duration::Poisson { .. }
            | Duration::NegativeBinomial { .. } => self.raw_log_pmf(1).is_finite(),
            Duration::Empirical { pmf } => pmf.iter().take(m).any(|&v| v > 0.0),
        };
        if !has_mass {
            return invalid(format!(
                "duration law {self:?} has no mass on 1..={m}; raise max_duration"
            ));
        }
        Ok(())
    }

    /// Index `u - 1`, renormalised on `1..=m`.
    pub fn log_pmf(&self, m: usize) -> Vec<f64> {
        let mut raw = vec![f64::NEG_INFINITY; m];
        if m == 0 {
            return raw;
        }
        match self {
            Duration::Geometric { p } => {
                if *p >= 1.0 {
                    raw[0] = 0.0;
                    return raw;
                }
                let lp = (-p).ln_1p();
                for (i, slot) in raw.iter_mut().enumerate() {
                    *slot = i as f64 * lp;
                }
            }
            Duration::Poisson { rate } => {
                if *rate <= 0.0 {
                    raw[0] = 0.0;
                    return raw;
                }
                let lr = rate.ln();
                let mut ln_fact = 0.0;
                raw[0] = 0.0;
                for (i, slot) in raw.iter_mut().enumerate().skip(1) {
                    ln_fact += (i as f64).ln();
                    *slot = (i as f64).mul_add(lr, -ln_fact);
                }
            }
            Duration::NegativeBinomial { r, p } => {
                if *p >= 1.0 {
                    raw[0] = 0.0;
                    return raw;
                }
                let l1mp = (-p).ln_1p();
                let mut log_binom = 0.0;
                raw[0] = 0.0;
                for (i, slot) in raw.iter_mut().enumerate().skip(1) {
                    log_binom += ((r + (i - 1) as f64) / (i as f64)).ln();
                    *slot = (i as f64).mul_add(l1mp, log_binom);
                }
            }
            Duration::Empirical { pmf } => {
                for (i, slot) in raw.iter_mut().enumerate() {
                    if let Some(&v) = pmf.get(i)
                        && v > 0.0
                    {
                        *slot = v.ln();
                    }
                }
            }
        }
        let total = logsumexp_no_nan(&raw);
        for v in &mut raw {
            *v -= total;
        }
        raw
    }

    /// Computes `(log_pmf, log_survivor)` in a single pass.
    pub(crate) fn log_pmf_and_survivor(&self, m: usize) -> (Vec<f64>, Vec<f64>) {
        let lp = self.log_pmf(m);
        let mut ls = vec![f64::NEG_INFINITY; m];
        let mut acc = f64::NEG_INFINITY;
        for u in (0..m).rev() {
            acc = log_add(acc, lp[u]);
            ls[u] = acc;
        }
        (lp, ls)
    }

    /// `log D(u) = log sum_{v >= u} d(v)`.
    pub fn log_survivor(&self, m: usize) -> Vec<f64> {
        self.log_pmf_and_survivor(m).1
    }

    pub fn mean(&self, m: usize) -> f64 {
        self.log_pmf(m)
            .iter()
            .enumerate()
            .map(|(i, l)| (i + 1) as f64 * l.exp())
            .sum()
    }

    /// 1, 1, 2, m - 1.
    pub fn n_params(&self, m: usize) -> usize {
        match self {
            Duration::Geometric { .. } | Duration::Poisson { .. } => 1,
            Duration::NegativeBinomial { .. } => 2,
            Duration::Empirical { .. } => m.saturating_sub(1),
        }
    }

    /// Weighted MLE from `counts[u - 1]`.
    pub fn fit(&self, counts: &[f64], pseudocount: f64) -> Result<Duration> {
        for &c in counts {
            check_non_negative(c, "duration count")?;
        }
        check_non_negative(pseudocount, "duration pseudocount")?;
        let mut total = 0.0;
        let mut first = 0.0;
        for (i, &c) in counts.iter().enumerate() {
            total += c;
            first = ((i + 1) as f64).mul_add(c, first);
        }
        if let Duration::Empirical { .. } = self {
            let denom = total + pseudocount * counts.len() as f64;
            if denom.is_nan() || denom <= 0.0 {
                return invalid("empirical duration fit needs positive counts or pseudocount");
            }
            return Ok(Duration::Empirical {
                pmf: counts.iter().map(|c| (c + pseudocount) / denom).collect(),
            });
        }
        if total.is_nan() || total <= 0.0 {
            return invalid("duration fit needs positive total count");
        }
        let mbar = first / total;
        let m = counts.len();
        Ok(match self {
            Duration::Geometric { .. } => Duration::Geometric {
                p: solve_geometric_p(m, mbar),
            },
            Duration::Poisson { .. } => {
                let closed = (mbar - 1.0).max(0.0);
                if closed == 0.0 || m <= 1 {
                    return Ok(Duration::Poisson { rate: 0.0 });
                }
                let mut h_buf = vec![0.0; m];
                let mut ln_fact = 0.0;
                for (i, slot) in h_buf.iter_mut().enumerate().skip(1) {
                    ln_fact += (i as f64).ln();
                    *slot = -ln_fact;
                }
                let theta_closed = closed.ln();
                let rate = if (tilted_moments(&h_buf, theta_closed).0 - mbar).abs() <= 1e-12 * mbar
                {
                    closed
                } else {
                    solve_mean_slice(&h_buf, mbar, POISSON_MAX_RATE.ln(), Some(theta_closed))
                        .0
                        .exp()
                };
                Duration::Poisson { rate }
            }
            Duration::NegativeBinomial { .. } => {
                if mbar <= 1.0 + 1e-12 || m <= 1 {
                    return Ok(Duration::NegativeBinomial { r: 1.0, p: 1.0 });
                }
                let mut ln_fact = vec![0.0; m];
                for i in 1..m {
                    ln_fact[i] = ln_fact[i - 1] + (i as f64).ln();
                }
                let sum_k_c = first - total;
                let hi_theta = (-MIN_P).ln_1p();
                let mut h_buf = vec![0.0; m];

                let mut eval_r = |lr: f64| -> (f64, f64, f64) {
                    let r = lr.exp();
                    let mut lg_acc = 0.0;
                    h_buf[0] = 0.0;
                    let mut sum_c_h = 0.0;
                    for i in 1..m {
                        lg_acc += (r + (i - 1) as f64).ln();
                        let hi = lg_acc - ln_fact[i];
                        h_buf[i] = hi;
                        let ci = counts[i];
                        if ci != 0.0 {
                            sum_c_h = ci.mul_add(hi, sum_c_h);
                        }
                    }
                    let closed = (r / (r + mbar - 1.0)).min(1.0);
                    let theta_closed = (-closed).ln_1p();
                    let (mean_c, _, lz_c) = tilted_moments(&h_buf, theta_closed);
                    let (theta, log_z, p) = if (mean_c - mbar).abs() <= 1e-12 * mbar {
                        (theta_closed, lz_c, closed)
                    } else {
                        let (th, lz) = solve_mean_slice(&h_buf, mbar, hi_theta, Some(theta_closed));
                        let p_val = (-th.exp_m1()).clamp(MIN_P, 1.0);
                        (th, lz, p_val)
                    };
                    let ll = sum_c_h + sum_k_c * theta - total * log_z;
                    (r, p, ll)
                };

                let (best_lr, _) = brent_min(|lr| -eval_r(lr).2, 1e-3f64.ln(), 1e4f64.ln(), 1e-10);
                let (r, p, _) = eval_r(best_lr);
                Duration::NegativeBinomial { r, p }
            }
            Duration::Empirical { .. } => unreachable!(),
        })
    }

    /// `sum_u counts[u - 1] ln d(u)` with `d` truncated on `1..=m`, `0 ln 0 = 0`.
    pub(crate) fn weighted_log_lik(&self, counts: &[f64], m: usize) -> f64 {
        self.log_pmf(m)
            .iter()
            .zip(counts)
            .map(|(l, c)| ln_mul(*c, *l))
            .sum()
    }

    /// Untruncated law's mass above `m`.
    pub(crate) fn mass_above(&self, m: usize) -> f64 {
        match self {
            Duration::Geometric { p } => ((-p).ln_1p() * m as f64).exp(),
            Duration::Empirical { pmf } => {
                let total: f64 = pmf.iter().sum();
                if total <= 0.0 {
                    0.0
                } else {
                    pmf.iter().skip(m).sum::<f64>() / total
                }
            }
            _ => {
                let below: f64 = (1..=m).map(|u| self.raw_log_pmf(u).exp()).sum();
                (1.0 - below).max(0.0)
            }
        }
    }

    /// Inverse CDF draw on `1..=m`.
    #[cfg(test)]
    pub(crate) fn draw(log_pmf: &[f64], stream: &mut Stream) -> usize {
        stream.categorical_iter(log_pmf.iter().copied().map(f64::exp)) + 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DurationFamily {
    Geometric,
    Poisson,
    NegativeBinomial,
    Empirical,
}

impl DurationFamily {
    pub(crate) fn template(self, m: usize) -> Duration {
        match self {
            DurationFamily::Geometric => Duration::Geometric { p: 0.5 },
            DurationFamily::Poisson => Duration::Poisson { rate: 1.0 },
            DurationFamily::NegativeBinomial => Duration::NegativeBinomial { r: 1.0, p: 0.5 },
            DurationFamily::Empirical => Duration::Empirical {
                pmf: vec![1.0 / m as f64; m],
            },
        }
    }
}
