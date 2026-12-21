use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::error::check_non_negative;
use transiograms_core::matrix::normalise_rows;
use transiograms_core::numerics::argmax;
use transiograms_core::rng::{RowCdf, tag};
use transiograms_core::{Mat, Result, Stream, invalid, memory};
use transiograms_hmm::emission::{PreparedEmissions, PreparedSampler, check_simplex};
use transiograms_hmm::model::{simplex_dof, validate_emissions};
use transiograms_hmm::{Clamp, Emission, Family, Hmm, Params, Priors, Sequence};

use crate::duration::{Duration, DurationDist, DurationFamily};
use crate::forward_backward::check_sequence_and_memory;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Hsmm {
    pub start: Vec<f64>,
    /// Zero diagonal; K = 1 allowed (`[[0]]`).
    #[serde(with = "transiograms_core::serde_mat")]
    pub transition: Mat,
    pub durations: Vec<DurationDist>,
    pub emissions: Vec<Emission>,
    pub max_duration: Vec<usize>,
}

/// Precomputed linear- and log-space model tables shared by forward-backward, Viterbi and sampling.
#[derive(Clone, Debug)]
pub(crate) struct Tables {
    pub k: usize,
    pub pi: Vec<f64>,
    /// Row-major `k x k`, 0 on diagonal.
    pub p_row: Vec<f64>,
    /// Column-major `k x k`, 0 on diagonal.
    pub p_col: Vec<f64>,
    pub d: Vec<Vec<f64>>,
    pub dd: Vec<Vec<f64>>,
    pub log_pi: Vec<f64>,
    /// `-inf` on the diagonal (column-major `k x k`).
    pub log_p: Mat,
    /// `-inf` on the diagonal (row-major `k x k`).
    pub log_p_row: Vec<f64>,
    pub log_d: Vec<Vec<f64>>,
    pub log_dd: Vec<Vec<f64>>,
}

impl Tables {
    pub fn new(
        start: &[f64],
        transition: &Mat,
        laws: &[&Duration],
        max_duration: &[usize],
    ) -> Self {
        let k = start.len();
        let mut p_row = vec![0.0; k * k];
        let mut p_col = vec![0.0; k * k];
        let mut log_p = Mat::from_element(k, k, f64::NEG_INFINITY);
        let mut log_p_row = vec![f64::NEG_INFINITY; k * k];
        let log_p_data = log_p.as_mut_slice();
        for j in 0..k {
            for i in 0..k {
                if i != j {
                    let p = transition[(i, j)];
                    let lp = p.ln();
                    p_row[i * k + j] = p;
                    p_col[j * k + i] = p;
                    log_p_data[j * k + i] = lp;
                    log_p_row[i * k + j] = lp;
                }
            }
        }
        let mut log_d = Vec::with_capacity(k);
        let mut log_dd = Vec::with_capacity(k);
        let mut d = Vec::with_capacity(k);
        let mut dd = Vec::with_capacity(k);
        for (l, &m) in laws.iter().zip(max_duration) {
            let (ld, ldd) = l.log_pmf_and_survivor(m);
            d.push(ld.iter().map(|v| v.exp()).collect());
            dd.push(ldd.iter().map(|v| v.exp()).collect());
            log_d.push(ld);
            log_dd.push(ldd);
        }
        Tables {
            k,
            pi: start.to_vec(),
            p_row,
            p_col,
            d,
            dd,
            log_pi: start.iter().map(|p| p.ln()).collect(),
            log_p,
            log_p_row,
            log_d,
            log_dd,
        }
    }

    #[inline]
    pub fn m(&self, j: usize) -> usize {
        self.log_d[j].len()
    }
}

/// Precomputed 1D cumulative distribution matching [`Duration::draw`] bit for bit.
struct DurationCdf {
    cdf: Vec<f64>,
    total: f64,
    last_pos: usize,
}

impl DurationCdf {
    fn from_pmf(pmf: &[f64]) -> Self {
        let mut cdf = Vec::with_capacity(pmf.len());
        let mut total = 0.0;
        let mut cumulative = 0.0;
        let mut last_pos = 0;
        for (i, &w) in pmf.iter().enumerate() {
            total += w;
            if w > 0.0 {
                cumulative += w;
                last_pos = i;
            }
            cdf.push(cumulative);
        }
        Self {
            cdf,
            total,
            last_pos,
        }
    }

    #[inline]
    fn draw(&self, stream: &mut Stream) -> usize {
        let target = stream.uniform() * self.total;
        let idx = if self.cdf.len() <= 16 {
            let mut found = self.last_pos;
            for (i, &c) in self.cdf.iter().enumerate() {
                if c > target {
                    found = i;
                    break;
                }
            }
            found
        } else {
            let p = self.cdf.partition_point(|&c| c <= target);
            if p < self.cdf.len() { p } else { self.last_pos }
        };
        idx + 1
    }
}

/// Per (state, u) the model holds `log_d`, `log_dd`, a raw pmf and duration counts.
const DURATION_TABLES: usize = 4;

/// Rejects `max_duration` of 0 and duration tables above the memory budget, before allocating.
pub(crate) fn check_max_duration(max_duration: &[usize]) -> Result<()> {
    if let Some(j) = max_duration.iter().position(|&m| m == 0) {
        return invalid(format!("max_duration must be at least 1 (state {j})"));
    }
    let bytes = max_duration
        .iter()
        .try_fold(0u64, |acc, &m| acc.checked_add(m as u64))
        .and_then(|s| memory::product(&[s, (DURATION_TABLES * size_of::<f64>()) as u64]));
    memory::check_opt(bytes, None, "duration tables")
}

impl Hsmm {
    /// Pseudocounts of `template`'s categorical emissions and durations, state by state.
    pub(crate) fn carry_pseudocounts(&mut self, template: &Hsmm) {
        for (e, t) in self.emissions.iter_mut().zip(&template.emissions) {
            if let (Emission::Categorical(c), Emission::Categorical(tc)) = (e, t) {
                c.pseudocount = tc.pseudocount;
            }
        }
        for (d, t) in self.durations.iter_mut().zip(&template.durations) {
            d.pseudocount = t.pseudocount;
        }
    }

    pub fn new(
        start: Vec<f64>,
        transition: Mat,
        durations: Vec<DurationDist>,
        emissions: Vec<Emission>,
        max_duration: Vec<usize>,
    ) -> Result<Self> {
        let model = Hsmm {
            start,
            transition,
            durations,
            emissions,
            max_duration,
        };
        model.validate()?;
        Ok(model)
    }

    /// Public fields and deserialised JSON bypass `new`, so entry points validate again.
    pub(crate) fn validate(&self) -> Result<()> {
        let Hsmm {
            start,
            transition,
            durations,
            emissions,
            max_duration,
        } = self;
        let k = start.len();
        if k == 0 {
            return invalid("an HSMM needs at least one state");
        }
        if transition.nrows() != k || transition.ncols() != k {
            return invalid(format!("transition must be {k} x {k}"));
        }
        if durations.len() != k || emissions.len() != k || max_duration.len() != k {
            return invalid(format!(
                "give {k} durations, emissions and max_duration, not {}, {} and {}",
                durations.len(),
                emissions.len(),
                max_duration.len()
            ));
        }
        check_max_duration(max_duration)?;
        check_simplex(start, "start")?;
        for i in 0..k {
            if transition[(i, i)] != 0.0 {
                return invalid(format!("transition diagonal must be 0 (row {i})"));
            }
            if k > 1 {
                let row: Vec<f64> = transition.row(i).iter().copied().collect();
                check_simplex(&row, &format!("transition row {i}"))?;
            }
        }
        for (j, (d, &m)) in durations.iter().zip(max_duration).enumerate() {
            check_non_negative(d.pseudocount, &format!("duration {j} pseudocount"))?;
            d.law.validate(m)?;
        }
        validate_emissions(emissions, k)
    }

    /// Geometric equivalence: `d_j` geometric with `p = 1 - a_jj`, `p_ij = a_ij / (1 - a_jj)`.
    pub fn from_hmm(hmm: &Hmm, max_duration: usize) -> Result<Self> {
        let k = hmm.start.len();
        let a = &hmm.transition;
        let mut transition = Mat::zeros(k, k);
        let mut durations = Vec::with_capacity(k);
        for j in 0..k {
            let stay = a[(j, j)];
            if stay >= 1.0 {
                return invalid(format!(
                    "state {j} is absorbing (a_jj = 1): no geometric HSMM equivalent"
                ));
            }
            for i in 0..k {
                if i != j {
                    transition[(j, i)] = a[(j, i)] / (1.0 - stay);
                }
            }
            durations.push(DurationDist {
                law: Duration::Geometric { p: 1.0 - stay },
                frozen: false,
                pseudocount: 0.0,
            });
        }
        Hsmm::new(
            hmm.start.clone(),
            transition,
            durations,
            hmm.emissions.clone(),
            vec![max_duration; k],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn initialize(
        k: usize,
        family: &Family,
        duration: DurationFamily,
        data: &[Sequence],
        clamps: Option<&[Clamp]>,
        priors: &Priors,
        max_duration: &[usize],
        stream: &mut Stream,
    ) -> Result<Self> {
        Self::initialize_of(
            k,
            family,
            duration,
            data,
            clamps,
            priors,
            max_duration,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn initialize_of<S: AsRef<Sequence>, C: AsRef<Clamp>>(
        k: usize,
        family: &Family,
        duration: DurationFamily,
        data: &[S],
        clamps: Option<&[C]>,
        priors: &Priors,
        max_duration: &[usize],
        stream: &mut Stream,
    ) -> Result<Self> {
        if max_duration.len() != k {
            return invalid(format!(
                "give {k} max_duration values, not {}",
                max_duration.len()
            ));
        }
        check_max_duration(max_duration)?;
        if clamps.is_some_and(|c| c.len() != data.len()) {
            return invalid("give one clamp per sequence");
        }
        let hmm = Hmm::initialize_of(k, family, data, clamps, priors, stream)?;
        let prepared = PreparedEmissions::new(&hmm.emissions);
        let mut complete: Vec<Vec<f64>> = max_duration.iter().map(|&m| vec![0.0; m]).collect();
        let mut censored = complete.clone();
        let mut trans = Mat::from_fn(k, k, |i, j| if i == j { 0.0 } else { 1.0 });
        let mut first = vec![1.0; k];
        let mut lb_rm = Vec::new();
        for (n, seq) in data.iter().enumerate() {
            let seq = seq.as_ref();
            let clamp = clamps.map(|c| c[n].as_ref());
            check_sequence_and_memory(&hmm.emissions, seq, clamp)?;
            prepared.fill_row_major(seq, clamp, &mut lb_rm);
            let labels: Vec<usize> = (0..seq.t)
                .map(|t| argmax(lb_rm[t * k..(t + 1) * k].iter().copied()))
                .collect();
            if labels.is_empty() {
                continue;
            }
            first[labels[0]] += 1.0;
            let mut t0 = 0;
            for t in 1..=labels.len() {
                if t < labels.len() && labels[t] == labels[t0] {
                    continue;
                }
                let s = labels[t0];
                let len = (t - t0).min(max_duration[s]);
                if t < labels.len() {
                    complete[s][len - 1] += 1.0;
                    trans[(s, labels[t])] += 1.0;
                } else {
                    censored[s][len - 1] += 1.0;
                }
                t0 = t;
            }
        }
        let pooled = |j: usize| -> Vec<f64> {
            let m = max_duration[j];
            let mut out = vec![0.0; m];
            for (c, z) in complete.iter().zip(&censored) {
                for (u, (a, b)) in c.iter().zip(z).enumerate() {
                    out[u.min(m - 1)] += a + b;
                }
            }
            out
        };
        let mut durations = Vec::with_capacity(k);
        for j in 0..k {
            let m = max_duration[j];
            let own_all: Vec<f64> = complete[j]
                .iter()
                .zip(&censored[j])
                .map(|(a, b)| a + b)
                .collect();
            let counts = [complete[j].clone(), own_all, pooled(j)]
                .into_iter()
                .find(|c| c.iter().sum::<f64>() > 0.0)
                .unwrap_or_else(|| {
                    let mut c = vec![0.0; m];
                    c[0] = 1.0;
                    c
                });
            let pc = if duration == DurationFamily::Empirical {
                1.0
            } else {
                0.0
            };
            let law = duration.template(m).fit(&counts, pc)?;
            durations.push(DurationDist {
                law,
                frozen: false,
                pseudocount: 0.0,
            });
        }
        let total: f64 = first.iter().sum();
        let start = first.iter().map(|v| v / total).collect();
        normalise_rows(&mut trans);
        Hsmm::new(
            start,
            trans,
            durations,
            hmm.emissions,
            max_duration.to_vec(),
        )
    }

    pub(crate) fn k(&self) -> usize {
        self.start.len()
    }

    pub(crate) fn tables(&self) -> Tables {
        let laws: Vec<&Duration> = self.durations.iter().map(|d| &d.law).collect();
        Tables::new(&self.start, &self.transition, &laws, &self.max_duration)
    }

    pub fn sample(&self, lengths: &[usize], seed: u64) -> Vec<(Vec<u32>, Sequence)> {
        let tables = self.tables();
        let k = self.k();
        let d = self.emissions[0].dim();
        let dur_cdfs: Vec<DurationCdf> = tables
            .d
            .iter()
            .map(|pmf| DurationCdf::from_pmf(pmf))
            .collect();
        let trans_cdf = (k > 1).then(|| RowCdf::from_matrix(&self.transition));
        let samplers: Vec<PreparedSampler> =
            self.emissions.iter().map(PreparedSampler::new).collect();
        lengths
            .par_iter()
            .enumerate()
            .map(|(i, &n)| {
                let mut stream = Stream::new(seed, &[tag::SAMPLE, i as u64]);
                let mut states = Vec::with_capacity(n);
                let mut x = Vec::with_capacity(n * d);
                if n == 0 {
                    return (states, Sequence { t: 0, d, x });
                }
                let mut s = stream.categorical(&self.start);
                loop {
                    let u = dur_cdfs[s].draw(&mut stream);
                    for _ in 0..u.min(n - states.len()) {
                        states.push(s as u32);
                        samplers[s].sample_into(&mut stream, &mut x);
                    }
                    if states.len() >= n {
                        break;
                    }
                    if let Some(ref tc) = trans_cdf {
                        s = tc
                            .draw(s, &mut stream)
                            .expect("transition row has positive mass");
                    }
                }
                (states, Sequence { t: n, d, x })
            })
            .collect()
    }

    pub fn n_params(&self, params: Params) -> usize {
        let k = self.k();
        let mut n = 0;
        if params.start {
            n += simplex_dof(self.start.iter().copied());
        }
        if params.transition && k > 2 {
            n += (0..k)
                .map(|i| simplex_dof(self.transition.row(i).iter().copied()))
                .sum::<usize>();
        }
        if params.duration {
            n += self
                .durations
                .iter()
                .zip(&self.max_duration)
                .filter(|(d, _)| !d.frozen)
                .map(|(d, &m)| d.law.n_params(m))
                .sum::<usize>();
        }
        if params.emission {
            n += self.emissions.iter().map(Emission::n_params).sum::<usize>();
        }
        n
    }

    /// Untruncated law's mass above `max_duration`; raise `max_duration` when it exceeds `1e-6`.
    pub fn truncated_mass(&self) -> Vec<f64> {
        self.durations
            .iter()
            .zip(&self.max_duration)
            .map(|(d, &m)| d.law.mass_above(m))
            .collect()
    }
}
