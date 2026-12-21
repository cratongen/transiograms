use serde::{Deserialize, Serialize};
use transiograms_core::{
    Code, Direction, EmptyRow, MISSING, Mat, Projection, RateMatrix, Result, SequenceSet,
    TransitionMatrix,
    error::{check_non_negative, check_positive},
    invalid,
    matrix::normalise_rows,
    numerics::{components, fundamental_matrix, gth_stationary},
};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
    Embedded,
    Fixed {
        step: f64,
    },
    /// Only for chains built from rates.
    Continuous,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FitOptions {
    pub kind: Kind,
    pub direction: Direction,
    pub gap: f64,
    /// Embedded only.
    pub self_transitions: bool,
    pub pseudocount: f64,
    pub on_empty_row: EmptyRow,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            kind: Kind::Embedded,
            direction: Direction::Up,
            gap: 1e-6,
            self_transitions: false,
            pseudocount: 0.0,
            on_empty_row: EmptyRow::Raise,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MarkovChain {
    pub kind: Kind,
    pub direction: Direction,
    /// Embedded: bed transitions; Fixed: step transitions.
    #[serde(with = "transiograms_core::serde_mat::option")]
    pub counts: Option<Mat>,
    /// Total thickness `T_j` of each category (Embedded).
    pub exposure: Option<Vec<f64>>,
    /// Pi (Embedded, Continuous) or P(step) (Fixed).
    pub transition: TransitionMatrix,
    pub generator: Option<RateMatrix>,
    pub proportions: Vec<f64>,
    pub mean_lengths: Option<Vec<f64>>,
    pub bed_frequencies: Vec<f64>,
    /// Fixed: how far `logm(P) / step` moved to be a generator.
    pub projection: Option<Projection>,
    /// Embedded fitted with `self_transitions`: the diagonal is observed, not structural.
    #[serde(default)]
    pub self_transitions: bool,
}

/// Code sequences whose consecutive entries are the transitions the options count: bed codes for
/// Embedded (merged unless `self_transitions`), sampled codes for Fixed.
pub(crate) fn sequences(seqs: &SequenceSet, opts: &FitOptions) -> Result<Vec<Vec<Code>>> {
    check_non_negative(opts.gap, "gap")?;
    match opts.kind {
        Kind::Embedded => Ok(seqs
            .beds(opts.direction, opts.gap, !opts.self_transitions)
            .into_iter()
            .map(|beds| beds.iter().map(|b| b.code).collect())
            .collect()),
        Kind::Fixed { step } => seqs.regular(opts.direction, step, opts.gap),
        Kind::Continuous => {
            invalid("kind Continuous is only for chains built from rates; fit Embedded or Fixed")
        }
    }
}

pub(crate) fn tally(sequences: &[Vec<Code>], m: usize) -> Mat {
    let mut c = Mat::zeros(m, m);
    for s in sequences {
        for w in s.windows(2) {
            c[(w[0] as usize, w[1] as usize)] += 1.0;
        }
    }
    c
}

pub(crate) fn embedded_fit(opts: &FitOptions) -> bool {
    matches!(opts.kind, Kind::Embedded) && !opts.self_transitions
}

fn check_k(k: usize) -> Result<()> {
    if k < 2 {
        return invalid(format!(
            "a Markov chain needs at least 2 categories, got {k}"
        ));
    }
    Ok(())
}

/// Rows renormalised so they sum to 1 within rounding before validation.
pub(crate) fn stochastic(mut p: Mat) -> Result<TransitionMatrix> {
    p.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    normalise_rows(&mut p);
    TransitionMatrix::new(p)
}

/// Stationary law of `p` when it has one closed class; transient categories get 0. Several
/// closed classes raise as `TransitionMatrix::stationary`.
fn stationary(p: &TransitionMatrix) -> Result<Vec<f64>> {
    let (m, k) = (p.matrix(), p.k());
    let classes = components(m);
    let closed: Vec<_> = classes
        .iter()
        .filter(|c| {
            c.iter()
                .all(|&i| (0..k).all(|j| m[(i, j)] <= 0.0 || c.contains(&j)))
        })
        .collect();
    let [c] = closed.as_slice() else {
        return p.stationary();
    };
    if c.len() == k {
        return p.stationary();
    }
    let x = gth_stationary(&Mat::from_fn(c.len(), c.len(), |a, b| m[(c[a], c[b])]))?;
    let mut out = vec![0.0; k];
    c.iter().enumerate().for_each(|(a, &i)| out[i] = x[a]);
    Ok(out)
}

/// `p_ij / (1 - p_ii)` with a zero diagonal; a row with `p_ii = 1` raises.
fn embedded_of(p: &TransitionMatrix) -> Result<TransitionMatrix> {
    let (m, k) = (p.matrix(), p.k());
    if let Some(i) = (0..k).find(|&i| m[(i, i)] >= 1.0) {
        return invalid(format!(
            "category {i} never leaves (p_ii = 1): the chain is reducible"
        ));
    }
    stochastic(Mat::from_fn(k, k, |i, j| {
        if i == j {
            0.0
        } else {
            m[(i, j)] / (1.0 - m[(i, i)])
        }
    }))
}

impl MarkovChain {
    fn base(
        kind: Kind,
        direction: Direction,
        transition: TransitionMatrix,
        proportions: Vec<f64>,
        bed_frequencies: Vec<f64>,
    ) -> Self {
        Self {
            kind,
            direction,
            counts: None,
            exposure: None,
            transition,
            generator: None,
            proportions,
            mean_lengths: None,
            bed_frequencies,
            projection: None,
            self_transitions: false,
        }
    }

    fn with_generator(
        kind: Kind,
        direction: Direction,
        transition: TransitionMatrix,
        q: RateMatrix,
    ) -> Result<Self> {
        let bed_frequencies = transition.stationary()?;
        let mut chain = Self::base(
            kind,
            direction,
            transition,
            q.stationary()?,
            bed_frequencies,
        );
        chain.mean_lengths = Some(q.mean_lengths());
        chain.generator = Some(q);
        Ok(chain)
    }

    pub fn fit(seqs: &SequenceSet, opts: &FitOptions) -> Result<Self> {
        let m = seqs.n_categories;
        check_k(m)?;
        check_non_negative(opts.pseudocount, "pseudocount")?;
        match opts.kind {
            Kind::Embedded => {
                check_non_negative(opts.gap, "gap")?;
                struct EmbeddedTally {
                    exposure: Vec<f64>,
                    merged: Mat,
                    raw: Option<Mat>,
                    prev: Option<(usize, f64)>,
                }
                impl EmbeddedTally {
                    #[inline]
                    fn flush(&mut self) {
                        if let Some((p, bed_thick)) = self.prev.take() {
                            self.exposure[p] += bed_thick;
                        }
                    }

                    #[inline]
                    fn push(&mut self, code: usize, thick: f64) {
                        match &mut self.prev {
                            Some((p, bed_thick)) => {
                                if let Some(rc) = &mut self.raw {
                                    rc[(*p, code)] += 1.0;
                                }
                                if *p == code {
                                    *bed_thick += thick;
                                } else {
                                    self.exposure[*p] += *bed_thick;
                                    self.merged[(*p, code)] += 1.0;
                                    *p = code;
                                    *bed_thick = thick;
                                }
                            }
                            None => {
                                self.prev = Some((code, thick));
                            }
                        }
                    }
                }
                let mut acc = EmbeddedTally {
                    exposure: vec![0.0; m],
                    merged: Mat::zeros(m, m),
                    raw: opts.self_transitions.then(|| Mat::zeros(m, m)),
                    prev: None,
                };
                for hole in &seqs.holes {
                    let n = hole.codes.len();
                    match opts.direction {
                        Direction::Down => {
                            for i in 0..n {
                                let c = hole.codes[i];
                                if c == MISSING {
                                    acc.flush();
                                    continue;
                                }
                                if acc.prev.is_some() && hole.from[i] - hole.to[i - 1] > opts.gap {
                                    acc.flush();
                                }
                                acc.push(c as usize, hole.to[i] - hole.from[i]);
                            }
                        }
                        Direction::Up => {
                            for i in (0..n).rev() {
                                let c = hole.codes[i];
                                if c == MISSING {
                                    acc.flush();
                                    continue;
                                }
                                if acc.prev.is_some() && hole.from[i + 1] - hole.to[i] > opts.gap {
                                    acc.flush();
                                }
                                acc.push(c as usize, (-hole.from[i]) - (-hole.to[i]));
                            }
                        }
                    }
                    acc.flush();
                }
                let EmbeddedTally {
                    exposure,
                    merged: merged_counts,
                    raw: counts,
                    ..
                } = acc;
                if let Some(j) = exposure.iter().position(|&t| t <= 0.0) {
                    return invalid(format!(
                        "category {j} is absent from the data; give data for every category or fewer categories"
                    ));
                }
                let a = opts.pseudocount;
                let transition = TransitionMatrix::from_counts(
                    counts.as_ref().unwrap_or(&merged_counts),
                    a,
                    !opts.self_transitions,
                    opts.on_empty_row,
                )?;
                let pi_merged = opts
                    .self_transitions
                    .then(|| {
                        TransitionMatrix::from_counts(&merged_counts, a, true, opts.on_empty_row)
                    })
                    .transpose()?;
                let pi = pi_merged.as_ref().unwrap_or(&transition);
                let lengths: Vec<f64> = (0..m)
                    .map(|j| {
                        let total = merged_counts.row(j).sum() + (m - 1) as f64 * a;
                        exposure[j] / if total > 0.0 { total } else { 1.0 }
                    })
                    .collect();
                let generator = RateMatrix::from_embedded(pi, &lengths)?;
                let mut chain =
                    Self::with_generator(Kind::Embedded, opts.direction, transition, generator)?;
                chain.counts = Some(counts.unwrap_or(merged_counts));
                chain.exposure = Some(exposure);
                chain.self_transitions = opts.self_transitions;
                Ok(chain)
            }
            Kind::Fixed { step } => {
                check_positive(step, "step")?;
                let counts = tally(&sequences(seqs, opts)?, m);
                let transition = TransitionMatrix::from_counts(
                    &counts,
                    opts.pseudocount,
                    false,
                    opts.on_empty_row,
                )?;
                let mut chain = Self::fixed(transition, step, opts.direction)?;
                chain.counts = Some(counts);
                Ok(chain)
            }
            Kind::Continuous => invalid(
                "kind Continuous is only for chains built from rates; fit Embedded or Fixed",
            ),
        }
    }

    fn fixed(p: TransitionMatrix, step: f64, direction: Direction) -> Result<Self> {
        let proportions = stationary(&p)?;
        let bed_frequencies = stationary(&embedded_of(&p)?)?;
        let mean_lengths = (0..p.k())
            .map(|i| step / (1.0 - p.matrix()[(i, i)]))
            .collect();
        let (generator, projection) = RateMatrix::from_transition(&p, step)
            .map_or((None, None), |(q, pr)| (Some(q), Some(pr)));
        let mut chain = Self::base(
            Kind::Fixed { step },
            direction,
            p,
            proportions,
            bed_frequencies,
        );
        chain.generator = generator;
        chain.mean_lengths = Some(mean_lengths);
        chain.projection = projection;
        Ok(chain)
    }

    /// Embedded without mean lengths: no generator, and `proportions` equal the bed frequencies
    /// (every bed counted with the same thickness). Fixed: `mean_lengths` must be `None` (they
    /// follow from `P`). Continuous: needs an embedded `p` and mean lengths, as `from_rates`.
    pub fn from_transition(
        p: TransitionMatrix,
        kind: Kind,
        mean_lengths: Option<Vec<f64>>,
        direction: Direction,
    ) -> Result<Self> {
        check_k(p.k())?;
        match kind {
            Kind::Fixed { step } => {
                check_positive(step, "step")?;
                if mean_lengths.is_some() {
                    return invalid(
                        "a fixed chain takes no mean_lengths: they follow from the diagonal of P",
                    );
                }
                Self::fixed(p, step, direction)
            }
            Kind::Embedded | Kind::Continuous => {
                if !p.is_embedded() {
                    return invalid(
                        "an embedded chain needs a transition matrix with a zero diagonal",
                    );
                }
                match mean_lengths {
                    Some(l) => {
                        let q = RateMatrix::from_embedded(&p, &l)?;
                        let mut chain = Self::with_generator(kind, direction, p, q)?;
                        chain.mean_lengths = Some(l);
                        Ok(chain)
                    }
                    None if kind == Kind::Continuous => {
                        invalid("a continuous chain needs mean_lengths")
                    }
                    None => {
                        let nu = p.stationary()?;
                        Ok(Self::base(kind, direction, p, nu.clone(), nu))
                    }
                }
            }
        }
    }

    /// Kind Continuous.
    pub fn from_rates(q: RateMatrix, direction: Direction) -> Result<Self> {
        check_k(q.k())?;
        let transition = stochastic(q.embedded().matrix().clone())?;
        Self::with_generator(Kind::Continuous, direction, transition, q)
    }

    /// Embedded given: `RateMatrix::from_partial` with `partial_ij = pi_ij / L_i` (i != q);
    /// symmetric: only i < j of `embedded` is read, the rest from `p_i r_ij = p_j r_ji`.
    /// Embedded None: `RateMatrix::max_entropy(p, L)`.
    /// The background's own mean length is read only when `embedded` is None.
    pub fn from_geology(
        p: &[f64],
        mean_lengths: &[f64],
        embedded: Option<&Mat>,
        background: usize,
        symmetric: bool,
        direction: Direction,
    ) -> Result<Self> {
        check_k(p.len())?;
        let q = RateMatrix::from_geology_axis(p, mean_lengths, embedded, background, symmetric)?;
        Self::from_rates(q, direction)
    }

    pub fn k(&self) -> usize {
        self.transition.k()
    }

    /// Fixed chains return `P^n` when `h = n step` (within `1e-9 step`); otherwise the generator's
    /// `exp(Q h)`.
    pub fn transition_at(&self, h: f64) -> Result<TransitionMatrix> {
        check_non_negative(h, "h")?;
        if let Kind::Fixed { step } = self.kind {
            let n = (h / step).round();
            if n <= u64::MAX as f64 && (h - n * step).abs() <= 1e-9 * step {
                return stochastic(self.transition.power(n as u64));
            }
        }
        match &self.generator {
            Some(q) => Ok(q.transition(h)),
            None => match self.kind {
                Kind::Fixed { step } => invalid(format!(
                    "this fixed chain has no generator: h must be a multiple of the step {step}, got {h}"
                )),
                _ => invalid("this chain has no generator: build it with mean lengths"),
            },
        }
    }

    /// Kemeny and Snell standard deviation of the proportions after `n_steps`: of the
    /// proportions for Fixed, of the bed frequencies (steps are beds) otherwise.
    pub fn proportion_std(&self, n_steps: usize) -> Result<Vec<f64>> {
        if n_steps == 0 {
            return invalid("n_steps must be at least 1");
        }
        let pi = stationary(&self.transition)?;
        let z = fundamental_matrix(self.transition.matrix(), &pi)?;
        Ok((0..self.k())
            .map(|k| {
                (pi[k] * (2.0 * z[(k, k)] - 1.0 - pi[k]) / n_steps as f64)
                    .max(0.0)
                    .sqrt()
            })
            .collect())
    }
}
