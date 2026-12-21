use std::collections::HashMap;

use rayon::prelude::*;
use transiograms_core::error::check_non_negative;
use transiograms_core::nalgebra::Cholesky;
use transiograms_core::numerics::{gth_stationary, logsumexp};
use transiograms_core::rng::tag;
use transiograms_core::{Error, Mat, Result, Stream, convergence, invalid};

use crate::emission::{
    Categorical, CovarianceType, Emission, Family, GaussDensity, Gaussian, GaussianMixture,
    Poisson, chol_logdet, observed,
};
use crate::forward_backward::Pass;
use crate::init::{check_data, initial_emissions, label_counts};
use crate::model::{FitOptions, FitReport, Hmm, Ordering, n_observed, validate_emissions};
use crate::sequence::{Clamp, Sequence, pooled_moments};

pub fn validate_fit_options(opts: &FitOptions, family: &Family) -> Result<()> {
    opts.priors.validate()?;
    check_non_negative(opts.tol, "tol")?;
    if opts.ordering == Ordering::Mean && matches!(family, Family::Categorical { .. }) {
        return invalid("ordering by mean needs continuous emissions; use occupancy");
    }
    Ok(())
}

/// Best restart by final objective, lowest restart index on ties.
pub fn pick_best<M>(results: Vec<Result<(M, FitReport)>>) -> Result<(M, FitReport)> {
    let mut best: Option<(M, FitReport)> = None;
    for res in results {
        let (m, rep) = res?;
        let obj = rep.history.last().copied().unwrap_or(f64::NEG_INFINITY);
        if best
            .as_ref()
            .is_none_or(|(_, b)| obj > b.history.last().copied().unwrap_or(f64::NEG_INFINITY))
        {
            best = Some((m, rep));
        }
    }
    Ok(best.expect("at least one restart"))
}

/// Dirichlet-prior MAP update on the support of `current` (`current[j] > 0`).
/// Returns `None` if `require_count` is set and no count falls on the support, or if total <= 0.
pub fn update_simplex(
    current: &[f64],
    counts: &[f64],
    prior: f64,
    require_count: bool,
) -> Option<Vec<f64>> {
    if require_count
        && current
            .iter()
            .zip(counts)
            .filter_map(|(&p, &c)| (p > 0.0).then_some(c))
            .sum::<f64>()
            <= 0.0
    {
        return None;
    }
    let num: Vec<f64> = current
        .iter()
        .zip(counts)
        .map(|(&p, &c)| {
            if p > 0.0 {
                (c + prior - 1.0).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    let total: f64 = num.iter().sum();
    (total > 0.0).then(|| num.into_iter().map(|x| x / total).collect())
}

pub fn update_transition(transition: &mut Mat, xi: &Mat, prior: f64, require_count: bool) {
    for i in 0..transition.nrows() {
        let row: Vec<f64> = transition.row(i).iter().copied().collect();
        let counts: Vec<f64> = xi.row(i).iter().copied().collect();
        if let Some(updated) = update_simplex(&row, &counts, prior, require_count) {
            for (j, v) in updated.into_iter().enumerate() {
                transition[(i, j)] = v;
            }
        }
    }
}

/// Parallel M-step for all states' emissions given per-sequence `t x K` occupancies.
pub fn update_emissions(
    emissions: &[Emission],
    data: &[Sequence],
    gammas: &[&Mat],
    eps: f64,
    v: &[f64],
) -> Result<Vec<Emission>> {
    emissions
        .par_iter()
        .enumerate()
        .map(|(j, e)| {
            let w: Vec<Vec<f64>> = gammas
                .iter()
                .map(|g| g.column(j).iter().copied().collect())
                .collect();
            update_emission(e, j, data, &w, eps, v)
        })
        .collect()
}

pub fn emission_mean_key(emissions: &[Emission]) -> Result<Vec<f64>> {
    emissions
        .iter()
        .map(|e| match e {
            Emission::Gaussian(g) => Ok(g.mean[0]),
            Emission::Mixture(m) => Ok(m
                .weights
                .iter()
                .zip(&m.components)
                .map(|(w, g)| w * g.mean[0])
                .sum()),
            Emission::Poisson(p) => Ok(p.rate[0]),
            Emission::Categorical(_) => {
                invalid("ordering by mean needs continuous emissions; use occupancy")
            }
        })
        .collect()
}

/// Ensures `s` is positive definite, adding diagonal jitter `1e-10 * tr(s) / d` if needed.
pub fn ensure_pd(s: &mut Mat, err: fn(String) -> Error, msg: &str) -> Result<()> {
    if chol_logdet(s).is_some() {
        return Ok(());
    }
    let d = s.nrows();
    let jitter = 1e-10 * s.trace() / d as f64;
    if !(jitter > 0.0 && jitter.is_finite()) {
        return Err(err(msg.into()));
    }
    for a in 0..d {
        s[(a, a)] += jitter;
    }
    if chol_logdet(s).is_none() {
        return Err(err(msg.into()));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn init_restart(
    template: Option<&Hmm>,
    k: usize,
    family: &Family,
    data: &[Sequence],
    clamps: Option<&[Clamp]>,
    opts: &FitOptions,
    v: &[f64],
    stream: &mut Stream,
) -> Result<Hmm> {
    let ip = opts.init_params;
    let (init_s, init_t, init_e) = template.map_or((true, true, true), |_| {
        (ip.start, ip.transition, ip.emission)
    });
    let emissions = match template {
        Some(t)
            if !init_e || (t.emissions.len() == k && t.emissions.iter().all(Emission::frozen)) =>
        {
            t.emissions.clone()
        }
        _ => initial_emissions(k, family, data, clamps, opts.priors.covariance, v, stream)?
            .into_iter()
            .enumerate()
            .map(
                |(j, e)| match (e, template.and_then(|t| t.emissions.get(j))) {
                    (_, Some(orig)) if orig.frozen() => orig.clone(),
                    (Emission::Categorical(mut c), Some(Emission::Categorical(t))) => {
                        c.pseudocount = t.pseudocount;
                        Emission::Categorical(c)
                    }
                    (e, _) => e,
                },
            )
            .collect(),
    };
    validate_emissions(&emissions, k)?;
    let counts = (init_s || init_t).then(|| label_counts(&emissions, data, clamps, k));
    let (start, transition) = match (template, counts) {
        (_, Some((s, tr))) if init_s && init_t => (s, tr),
        (Some(t), Some((s, tr))) => (
            if init_s { s } else { t.start.clone() },
            if init_t { tr } else { t.transition.clone() },
        ),
        (Some(t), None) => (t.start.clone(), t.transition.clone()),
        (None, _) => unreachable!(),
    };
    let model = Hmm::new(start, transition, emissions)?;
    for (n, seq) in data.iter().enumerate() {
        model.check_sequence(seq, clamps.map(|c| &c[n]), n)?;
    }
    Ok(model)
}

impl Hmm {
    /// Restarts are fit in parallel; restart `r` uses `Stream::new(seed, &[tag::INIT, r])`.
    pub fn fit(
        &mut self,
        family: &Family,
        data: &[Sequence],
        clamps: Option<&[Clamp]>,
        opts: &FitOptions,
    ) -> Result<FitReport> {
        let (model, report) = Self::fit_restarts_with_keys(
            Some(self),
            self.k(),
            family,
            data,
            clamps,
            opts,
            &[tag::INIT],
        )?;
        *self = model;
        Ok(report)
    }

    /// Parallel restarts seeded by `Stream::new(opts.seed, keys ++ [r])`; `template = None`
    /// initialises all parts from scratch.
    pub fn fit_restarts_with_keys(
        template: Option<&Hmm>,
        k: usize,
        family: &Family,
        data: &[Sequence],
        clamps: Option<&[Clamp]>,
        opts: &FitOptions,
        keys: &[u64],
    ) -> Result<(Hmm, FitReport)> {
        validate_fit_options(opts, family)?;
        check_data(k, family, data, clamps)?;
        let (_, v) = pooled_moments(data);
        let n_obs = n_observed(data).max(1) as f64;
        let ip = opts.init_params;
        let restarts = if template.is_none() || ip.start || ip.transition || ip.emission {
            opts.n_init.max(1)
        } else {
            1
        };
        let results: Vec<Result<(Hmm, FitReport)>> = (0..restarts)
            .into_par_iter()
            .map(|r| {
                let mut all = keys.to_vec();
                all.push(r as u64);
                let mut stream = Stream::new(opts.seed, &all);
                let model = init_restart(template, k, family, data, clamps, opts, &v, &mut stream)?;
                let (model, mut report) = model.em(data, clamps, opts, &v, n_obs)?;
                report.restart = r;
                Ok((model, report))
            })
            .collect();
        let (mut model, report) = pick_best(results)?;
        model.reorder(opts.ordering)?;
        Ok((model, report))
    }

    fn em(
        mut self,
        data: &[Sequence],
        clamps: Option<&[Clamp]>,
        opts: &FitOptions,
        v: &[f64],
        n_obs: f64,
    ) -> Result<(Hmm, FitReport)> {
        let mut history: Vec<f64> = Vec::new();
        let mut converged = false;
        let mut m_steps = 0;
        loop {
            let stats: Vec<Pass> = data
                .par_iter()
                .enumerate()
                .map(|(n, seq)| {
                    let lb = self.emission_logs(seq, clamps.map(|c| &c[n]));
                    self.forward_backward(&lb, opts.implementation, n)
                })
                .collect::<Result<_>>()?;
            let obj = stats.iter().map(|s| s.ll).sum::<f64>() + self.log_prior(&opts.priors, v);
            if !obj.is_finite() {
                return convergence(format!(
                    "objective is {obj} at iteration {m_steps}; the model went non-finite"
                ));
            }
            let prev = history.last().copied();
            history.push(obj);
            if let Some(prev) = prev {
                if obj < prev - 1e-9 * prev.abs().max(1.0) {
                    return convergence(format!(
                        "objective decreased at iteration {m_steps}: {prev} to {obj}"
                    ));
                }
                if (obj - prev) / n_obs < opts.tol {
                    converged = true;
                    break;
                }
            }
            if m_steps == opts.max_iter {
                break;
            }
            self.m_step(data, &stats, opts, v)?;
            m_steps += 1;
        }
        Ok((
            self,
            FitReport {
                history,
                converged,
                n_iter: m_steps,
                restart: 0,
            },
        ))
    }

    fn m_step(
        &mut self,
        data: &[Sequence],
        stats: &[Pass],
        opts: &FitOptions,
        v: &[f64],
    ) -> Result<()> {
        let k = self.k();
        let (p, pr) = (opts.params, opts.priors);
        if p.start {
            let counts: Vec<f64> = (0..k)
                .map(|j| stats.iter().map(|s| s.gamma[(0, j)]).sum())
                .collect();
            if let Some(s) = update_simplex(&self.start, &counts, pr.start, false) {
                self.start = s;
            }
        }
        if p.transition {
            let xi = stats
                .iter()
                .fold(Mat::zeros(k, k), |acc, s| acc + &s.xi_sum);
            update_transition(&mut self.transition, &xi, pr.transition, true);
        }
        if p.emission {
            let gammas: Vec<&Mat> = stats.iter().map(|s| &s.gamma).collect();
            self.emissions = update_emissions(&self.emissions, data, &gammas, pr.covariance, v)?;
        }
        Ok(())
    }

    fn reorder(&mut self, ordering: Ordering) -> Result<()> {
        let k = self.k();
        let key: Vec<f64> = match ordering {
            Ordering::None => return Ok(()),
            Ordering::Mean => emission_mean_key(&self.emissions)?,
            Ordering::Occupancy => gth_stationary(&self.transition)?
                .iter()
                .map(|p| -p)
                .collect(),
        };
        let mut perm: Vec<usize> = (0..k).collect();
        perm.sort_by(|&a, &b| key[a].total_cmp(&key[b]));
        self.start = perm.iter().map(|&i| self.start[i]).collect();
        self.transition = Mat::from_fn(k, k, |i, j| self.transition[(perm[i], perm[j])]);
        self.emissions = perm.iter().map(|&i| self.emissions[i].clone()).collect();
        Ok(())
    }
}

/// Weighted M-step of one state's emission, `w[n][t]` the occupancy of sequence `n` at step `t`;
/// shared with the HSMM.
pub fn update_emission(
    e: &Emission,
    state: usize,
    data: &[Sequence],
    w: &[Vec<f64>],
    eps: f64,
    v: &[f64],
) -> Result<Emission> {
    if e.frozen() {
        return Ok(e.clone());
    }
    Ok(match e {
        Emission::Categorical(c) => {
            let m = c.probabilities.len();
            let mut num = vec![c.pseudocount; m];
            for (seq, ws) in data.iter().zip(w) {
                for t in 0..seq.t {
                    let x = seq.x[t];
                    if !x.is_nan() {
                        num[x as usize] += ws[t];
                    }
                }
            }
            let total: f64 = num.iter().sum();
            if total > 0.0 {
                Emission::Categorical(Categorical {
                    probabilities: num.iter().map(|x| x / total).collect(),
                    ..c.clone()
                })
            } else {
                e.clone()
            }
        }
        Emission::Poisson(p) => {
            let d = p.rate.len();
            let (mut g, mut s) = (vec![0.0; d], vec![0.0; d]);
            for (seq, ws) in data.iter().zip(w) {
                for t in 0..seq.t {
                    for (c, &x) in seq.row(t).iter().enumerate() {
                        if !x.is_nan() {
                            g[c] += ws[t];
                            s[c] += ws[t] * x;
                        }
                    }
                }
            }
            Emission::Poisson(Poisson {
                rate: (0..d)
                    .map(|c| if g[c] > 0.0 { s[c] / g[c] } else { p.rate[c] })
                    .collect(),
                frozen: false,
            })
        }
        Emission::Gaussian(g) => Emission::Gaussian(update_gaussian(g, data, w, eps, v, state)?),
        Emission::Mixture(mix) => {
            let nm = mix.components.len();
            let mut dens = GaussDensity::from_mixture(mix);
            let mut r: Vec<Vec<Vec<f64>>> = vec![Vec::with_capacity(data.len()); nm];
            let mut terms = vec![0.0; nm];
            for (seq, ws) in data.iter().zip(w) {
                let mut rs = vec![vec![0.0; seq.t]; nm];
                for t in 0..seq.t {
                    let x = seq.row(t);
                    if ws[t] <= 0.0 || x.iter().all(|v| v.is_nan()) {
                        continue;
                    }
                    for (m, (lw, g)) in dens.iter_mut().enumerate() {
                        terms[m] = *lw + g.log_density(x);
                    }
                    let lb = logsumexp(&terms);
                    if lb == f64::NEG_INFINITY {
                        continue;
                    }
                    for m in 0..nm {
                        rs[m][t] = ws[t] * (terms[m] - lb).exp();
                    }
                }
                for (m, rm) in rs.into_iter().enumerate() {
                    r[m].push(rm);
                }
            }
            let mass: Vec<f64> = r
                .iter()
                .map(|rm| rm.iter().flatten().sum::<f64>())
                .collect();
            let total: f64 = mass.iter().sum();
            if total <= 0.0 {
                return Ok(e.clone());
            }
            let components = mix
                .components
                .iter()
                .zip(&r)
                .map(|(g, rm)| update_gaussian(g, data, rm, eps, v, state))
                .collect::<Result<Vec<_>>>()?;
            Emission::Mixture(GaussianMixture {
                weights: mass.iter().map(|m| m / total).collect(),
                components,
                frozen: false,
            })
        }
    })
}

/// Conditional moments of the missing block given the observed one, per missingness pattern:
/// `K = S_mo S_oo^-1` and `Cov = S_mm - K S_om`.
type CondMoments = Option<(Vec<usize>, Vec<usize>, Mat, Mat)>;

fn conditional(s: &Mat, obs: &[usize]) -> CondMoments {
    let d = s.nrows();
    let mis: Vec<usize> = (0..d).filter(|c| !obs.contains(c)).collect();
    let soo = s.select_rows(obs).select_columns(obs);
    let smo = s.select_rows(&mis).select_columns(obs);
    let smm = s.select_rows(&mis).select_columns(&mis);
    let chol = Cholesky::new(soo)?;
    let kmo = chol.solve(&smo.transpose()).transpose();
    let cov = &smm - &kmo * smo.transpose();
    Some((obs.to_vec(), mis, kmo, cov))
}

fn update_gaussian(
    old: &Gaussian,
    data: &[Sequence],
    w: &[Vec<f64>],
    eps: f64,
    v: &[f64],
    state: usize,
) -> Result<Gaussian> {
    let d = old.mean.len();
    let vc = |c: usize| v.get(c).copied().unwrap_or(0.0);
    let (mean, mut s) = match old.covariance_type {
        CovarianceType::Full => {
            let mut wsum = 0.0;
            let mut mean = vec![0.0; d];
            let mut c = Mat::zeros(d, d);
            let mut cache: HashMap<Vec<usize>, CondMoments> = HashMap::new();
            let mut xhat = vec![0.0; d];
            let mut delta = vec![0.0; d];
            for (seq, ws) in data.iter().zip(w) {
                for t in 0..seq.t {
                    let wt = ws[t];
                    let x = seq.row(t);
                    if wt <= 0.0 {
                        continue;
                    }
                    let obs = observed(x);
                    if obs.is_empty() {
                        continue;
                    }
                    xhat.copy_from_slice(x);
                    if obs.len() < d {
                        let entry = cache
                            .entry(obs.clone())
                            .or_insert_with(|| conditional(&old.covariance, &obs));
                        let Some((o, m, kmo, cm)) = entry.as_ref() else {
                            return convergence(format!(
                                "covariance of state {state} is not positive definite"
                            ));
                        };
                        for (a, &ma) in m.iter().enumerate() {
                            xhat[ma] = old.mean[ma]
                                + o.iter()
                                    .enumerate()
                                    .map(|(b, &ob)| kmo[(a, b)] * (x[ob] - old.mean[ob]))
                                    .sum::<f64>();
                            for (b, &mb) in m.iter().enumerate() {
                                c[(ma, mb)] += wt * cm[(a, b)];
                            }
                        }
                    }
                    // Weighted West update: C += w (x - mean_old)(x - mean_new)^T, written
                    // as w (1 - w / W) delta delta^T to stay exactly symmetric.
                    wsum += wt;
                    let f = wt * (1.0 - wt / wsum);
                    for a in 0..d {
                        delta[a] = xhat[a] - mean[a];
                        mean[a] += wt / wsum * delta[a];
                    }
                    for a in 0..d {
                        for b in 0..d {
                            c[(a, b)] += f * delta[a] * delta[b];
                        }
                    }
                }
            }
            if wsum <= 0.0 {
                return Ok(old.clone());
            }
            let s = if eps > 0.0 {
                for a in 0..d {
                    c[(a, a)] += eps * vc(a);
                }
                c / (wsum + 1.0)
            } else {
                c / wsum
            };
            let s = (&s + s.transpose()) * 0.5;
            (mean, s)
        }
        CovarianceType::Diag | CovarianceType::Spherical => {
            let (mut g, mut mean, mut c) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
            for (seq, ws) in data.iter().zip(w) {
                for t in 0..seq.t {
                    let wt = ws[t];
                    if wt <= 0.0 {
                        continue;
                    }
                    for (a, &x) in seq.row(t).iter().enumerate() {
                        if x.is_nan() {
                            continue;
                        }
                        g[a] += wt;
                        let delta = x - mean[a];
                        mean[a] += wt / g[a] * delta;
                        c[a] += wt * (1.0 - wt / g[a]) * delta * delta;
                    }
                }
            }
            if g.iter().all(|x| *x <= 0.0) {
                return Ok(old.clone());
            }
            for a in 0..d {
                if g[a] <= 0.0 {
                    mean[a] = old.mean[a];
                }
            }
            let s = if old.covariance_type == CovarianceType::Diag {
                Mat::from_fn(d, d, |a, b| {
                    if a != b {
                        0.0
                    } else if g[a] <= 0.0 {
                        old.covariance[(a, a)]
                    } else if eps > 0.0 {
                        (c[a] + eps * vc(a)) / (g[a] + 1.0)
                    } else {
                        c[a] / g[a]
                    }
                })
            } else {
                let (sc, sg): (f64, f64) = (c.iter().sum(), g.iter().sum());
                let s2 = if eps > 0.0 {
                    (sc + eps * (0..d).map(vc).sum::<f64>()) / (sg + d as f64)
                } else {
                    sc / sg
                };
                Mat::identity(d, d) * s2
            };
            (mean, s)
        }
    };
    ensure_pd(
        &mut s,
        Error::Convergence,
        &format!("covariance of state {state} is not positive definite after jitter"),
    )?;
    Ok(Gaussian {
        mean,
        covariance: s,
        covariance_type: old.covariance_type,
        frozen: false,
    })
}
