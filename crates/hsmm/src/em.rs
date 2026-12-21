use rayon::prelude::*;
use transiograms_core::numerics::gth_stationary;
use transiograms_core::rng::tag;
use transiograms_core::{Mat, Result, Stream, convergence, invalid};
use transiograms_hmm::em::{
    emission_mean_key, pick_best, update_emissions_of, update_simplex, update_transition,
    validate_fit_options,
};
use transiograms_hmm::emission::PreparedEmissions;
use transiograms_hmm::model::{emission_log_prior, n_observed_of, sum_ln_positive};
use transiograms_hmm::sequence::pooled_moments_of;
use transiograms_hmm::{Clamp, Family, FitOptions, FitReport, Ordering, Sequence};

use crate::duration::{Duration, DurationFamily};
use crate::forward_backward::{SegmentPosterior, check_sequence_and_memory, posterior_core};
use crate::model::{Hsmm, Tables};

impl Hsmm {
    fn log_prior(&self, opts: &FitOptions, v: &[f64], tables: &Tables) -> f64 {
        let pr = &opts.priors;
        let mut lp = 0.0;
        if pr.start != 1.0 {
            lp += (pr.start - 1.0) * sum_ln_positive(self.start.iter().copied());
        }
        if pr.transition != 1.0 {
            lp += (pr.transition - 1.0) * sum_ln_positive(self.transition.iter().copied());
        }
        for (j, d) in self.durations.iter().enumerate() {
            if d.pseudocount > 0.0 && matches!(d.law, Duration::Empirical { .. }) {
                lp += d.pseudocount
                    * tables.log_d[j]
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .sum::<f64>();
            }
        }
        lp + self
            .emissions
            .iter()
            .map(|e| emission_log_prior(e, pr.covariance, v))
            .sum::<f64>()
    }

    fn e_step<S: AsRef<Sequence> + Sync, C: AsRef<Clamp> + Sync>(
        &self,
        tables: &Tables,
        data: &[S],
        clamps: Option<&[C]>,
    ) -> Result<Vec<SegmentPosterior>> {
        let prepared = PreparedEmissions::new(&self.emissions);
        data.par_iter()
            .enumerate()
            .map(|(n, seq)| {
                let lb = prepared.compute_col_major(seq.as_ref(), clamps.map(|c| c[n].as_ref()));
                posterior_core(tables, &lb, &lb, Some(n))
            })
            .collect()
    }

    fn m_step<S: AsRef<Sequence> + Sync>(
        &mut self,
        data: &[S],
        posts: &[SegmentPosterior],
        opts: &FitOptions,
        v: &[f64],
    ) -> Result<()> {
        let k = self.k();
        let pr = &opts.priors;
        if opts.params.start {
            let counts: Vec<f64> = (0..k)
                .map(|j| posts.iter().map(|p| p.start[j]).sum())
                .collect();
            if let Some(s) = update_simplex(&self.start, &counts, pr.start, false) {
                self.start = s;
            }
        }
        if opts.params.transition && k > 1 {
            let mut xi = Mat::zeros(k, k);
            for p in posts {
                xi += &p.xi_sum;
            }
            update_transition(&mut self.transition, &xi, pr.transition, false);
        }
        if opts.params.duration {
            let updates: Vec<Option<Duration>> = (0..k)
                .into_par_iter()
                .map(|j| -> Result<Option<Duration>> {
                    if self.durations[j].frozen {
                        return Ok(None);
                    }
                    let m = self.max_duration[j];
                    let mut counts = vec![0.0; m];
                    for p in posts {
                        for (c, &val) in counts.iter_mut().zip(&p.durations[j]) {
                            *c += val;
                        }
                    }
                    if counts.iter().sum::<f64>() <= 0.0 {
                        return Ok(None);
                    }
                    let pc = self.durations[j].pseudocount;
                    let law = self.durations[j].law.fit(&counts, pc)?;
                    law.validate(m)?;
                    let current = self.durations[j].law.weighted_log_lik(&counts, m);
                    if matches!(law, Duration::Empirical { .. })
                        || law.weighted_log_lik(&counts, m) >= current
                    {
                        Ok(Some(law))
                    } else {
                        Ok(None)
                    }
                })
                .collect::<Result<_>>()?;
            for (j, upd) in updates.into_iter().enumerate() {
                if let Some(law) = upd {
                    self.durations[j].law = law;
                }
            }
        }
        if opts.params.emission {
            let gammas: Vec<&Mat> = posts.iter().map(|p| &p.gamma).collect();
            self.emissions = update_emissions_of(&self.emissions, data, &gammas, pr.covariance, v)?;
        }
        Ok(())
    }

    /// EM from the current parameters; `history` holds the objective after each E-step.
    fn em<S: AsRef<Sequence> + Sync, C: AsRef<Clamp> + Sync>(
        &mut self,
        data: &[S],
        clamps: Option<&[C]>,
        opts: &FitOptions,
        restart: usize,
        v: &[f64],
        n_obs: f64,
    ) -> Result<FitReport> {
        for (n, seq) in data.iter().enumerate() {
            check_sequence_and_memory(
                &self.emissions,
                seq.as_ref(),
                clamps.map(|c| c[n].as_ref()),
            )?;
        }
        let mut history: Vec<f64> = Vec::new();
        let mut converged = false;
        let mut n_iter = 0;
        loop {
            let tables = self.tables();
            let posts = self.e_step(&tables, data, clamps)?;
            let objective = posts.iter().map(|p| p.log_likelihood).sum::<f64>()
                + self.log_prior(opts, v, &tables);
            if !objective.is_finite() {
                return convergence(format!(
                    "EM objective is {objective} at iteration {n_iter}; the model went non-finite"
                ));
            }
            if let Some(&prev) = history.last() {
                if objective < prev - 1e-9 * prev.abs().max(1.0) {
                    return convergence(format!(
                        "EM objective decreased at iteration {n_iter}: {prev} -> {objective}"
                    ));
                }
                if (objective - prev) / n_obs < opts.tol {
                    converged = true;
                }
            }
            history.push(objective);
            if converged || n_iter >= opts.max_iter {
                break;
            }
            self.m_step(data, &posts, opts, v)?;
            n_iter += 1;
        }
        Ok(FitReport {
            history,
            converged,
            n_iter,
            restart,
        })
    }

    fn reorder(&mut self, ordering: Ordering) -> Result<()> {
        let k = self.k();
        let key: Vec<f64> = match ordering {
            Ordering::None => return Ok(()),
            Ordering::Mean => emission_mean_key(&self.emissions)?,
            Ordering::Occupancy => {
                let nu = if k > 1 {
                    gth_stationary(&self.transition)?
                } else {
                    vec![1.0]
                };
                nu.iter()
                    .zip(self.durations.iter().zip(&self.max_duration))
                    .map(|(n, (d, &m))| -(n * d.law.mean(m)))
                    .collect()
            }
        };
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| key[a].total_cmp(&key[b]));
        self.start = order.iter().map(|&i| self.start[i]).collect();
        self.transition = Mat::from_fn(k, k, |a, b| self.transition[(order[a], order[b])]);
        self.durations = order.iter().map(|&i| self.durations[i].clone()).collect();
        self.emissions = order.iter().map(|&i| self.emissions[i].clone()).collect();
        self.max_duration = order.iter().map(|&i| self.max_duration[i]).collect();
        Ok(())
    }

    /// Restart `r` initialises from `Stream::new(opts.seed, keys ++ [r])`; parts outside
    /// `init_params` come from `template`. Best final objective wins, lowest restart on ties.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fit_restarts<S: AsRef<Sequence> + Sync, C: AsRef<Clamp> + Sync>(
        template: Option<&Hsmm>,
        k: usize,
        family: &Family,
        duration: DurationFamily,
        max_duration: &[usize],
        data: &[S],
        clamps: Option<&[C]>,
        opts: &FitOptions,
        keys: &[u64],
    ) -> Result<(Hsmm, FitReport)> {
        if clamps.is_some_and(|c| c.len() != data.len()) {
            return invalid("give one clamp per sequence");
        }
        if data.is_empty() {
            return invalid("fit needs at least one sequence");
        }
        validate_fit_options(opts, family)?;
        let ip = opts.init_params;
        let init_any = ip.start || ip.transition || ip.emission || ip.duration;
        if template.is_none() && !(ip.start && ip.transition && ip.emission && ip.duration) {
            return invalid("without a starting model every part must be initialised");
        }
        let (_, v) = pooled_moments_of(data);
        let n_obs = n_observed_of(data).max(1) as f64;
        let n_init = if init_any { opts.n_init.max(1) } else { 1 };
        let results: Vec<Result<(Hsmm, FitReport)>> = (0..n_init)
            .into_par_iter()
            .map(|r| {
                let mut model = match template {
                    Some(t) if !init_any => t.clone(),
                    _ => {
                        let mut all = keys.to_vec();
                        all.push(r as u64);
                        let mut stream = Stream::new(opts.seed, &all);
                        let mut m = Hsmm::initialize_of(
                            k,
                            family,
                            duration,
                            data,
                            clamps,
                            &opts.priors,
                            max_duration,
                            &mut stream,
                        )?;
                        if let Some(t) = template {
                            if !ip.start {
                                m.start = t.start.clone();
                            }
                            if !ip.transition {
                                m.transition = t.transition.clone();
                            }
                            if !ip.emission {
                                m.emissions = t.emissions.clone();
                            }
                            if !ip.duration {
                                m.durations = t.durations.clone();
                            }
                            m.carry_pseudocounts(t);
                        }
                        m
                    }
                };
                let report = model.em(data, clamps, opts, r, &v, n_obs)?;
                Ok((model, report))
            })
            .collect();
        let (mut model, report) = pick_best(results)?;
        model.reorder(opts.ordering)?;
        Ok((model, report))
    }

    pub fn fit(
        &mut self,
        family: &Family,
        duration: DurationFamily,
        data: &[Sequence],
        clamps: Option<&[Clamp]>,
        opts: &FitOptions,
    ) -> Result<FitReport> {
        self.validate()?;
        let (model, report) = Hsmm::fit_restarts(
            Some(self),
            self.k(),
            family,
            duration,
            &self.max_duration.clone(),
            data,
            clamps,
            opts,
            &[tag::INIT],
        )?;
        *self = model;
        Ok(report)
    }
}
