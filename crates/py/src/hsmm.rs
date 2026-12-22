//! Duration laws, `HiddenSemiMarkovModel` and `select_states`.

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::{Deserialize, Serialize};
use transiograms_core::rng::tag;
use transiograms_core::{Mat, Result as VResult, Stream};
use transiograms_hmm::{Clamp, Emission, Params, Sequence};
use transiograms_hsmm::{
    Duration, DurationDist, DurationFamily, Hsmm, ModelKind, SelectionSpec, select_states as select,
};

use crate::args::{floats, opt_map, parse_enum, to_rust, vec1, vec1_i64};
use crate::core::{json, unjson};
use crate::hmm::{
    Common, Engine, PyHiddenMarkovModel, distributions, dummy_emissions, extract_start_transition,
    set_pseudocount,
};
use crate::invalid;

fn law_checked(d: DurationDist) -> PyResult<DurationDist> {
    let support = match &d.law {
        Duration::Empirical { pmf } => pmf.len().max(1),
        _ => 1,
    };
    d.law.validate(support).map_err(to_rust)?;
    if !(d.pseudocount >= 0.0 && d.pseudocount.is_finite()) {
        return Err(invalid("pseudocount must be finite and non-negative"));
    }
    Ok(d)
}

fn new_law(law: Duration, pseudocount: f64, frozen: bool) -> PyResult<DurationDist> {
    law_checked(DurationDist {
        law,
        frozen,
        pseudocount,
    })
}

fn check_duration_support(d: &DurationDist, max_duration: usize, what: &str) -> PyResult<()> {
    if max_duration == 0 {
        return Err(invalid("max_duration must be at least 1"));
    }
    transiograms_core::memory::check((max_duration as u64).saturating_mul(24), None, what)
        .map_err(to_rust)?;
    d.law.validate(max_duration).map_err(to_rust)
}

macro_rules! duration_class {
    ($ty:ident, $name:literal, $pat:pat, { $($own:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($own)*

            /// Probabilities of durations ``1..=max_duration``, renormalised on that support.
            ///
            /// Parameters
            /// ----------
            /// max_duration : int
            ///     Longest duration, at least 1.
            ///
            /// Returns
            /// -------
            /// numpy.ndarray
            ///     ``(max_duration,)`` probabilities summing to 1.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When ``max_duration`` is 0 or the law has no mass on the support.
            fn pmf<'py>(
                &self,
                py: Python<'py>,
                max_duration: usize,
            ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                check_duration_support(&self.0, max_duration, "duration pmf")?;
                Ok(vec1(
                    py,
                    self.0
                        .law
                        .log_pmf(max_duration)
                        .into_iter()
                        .map(f64::exp)
                        .collect(),
                ))
            }

            /// Mean duration of the law truncated to ``1..=max_duration``.
            ///
            /// Parameters
            /// ----------
            /// max_duration : int
            ///     Longest duration, at least 1.
            ///
            /// Returns
            /// -------
            /// float
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When ``max_duration`` is 0 or the law has no mass on the support.
            fn mean(&self, max_duration: usize) -> PyResult<f64> {
                check_duration_support(&self.0, max_duration, "duration mean")?;
                Ok(self.0.law.mean(max_duration))
            }

            /// Whether the parameters stay fixed while fitting.
            #[getter]
            fn frozen(&self) -> bool {
                self.0.frozen
            }

            /// JSON text of this object; ``from_json`` reads it back.
            ///
            /// Returns
            /// -------
            /// str
            fn to_json(&self) -> PyResult<String> {
                json(&self.0)
            }

            /// An object of this class from the text written by ``to_json``.
            ///
            /// Parameters
            /// ----------
            /// text : str
            ///
            /// Returns
            /// -------
            /// object
            ///     Of this class.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When ``text`` is not JSON of this class or describes an invalid object.
            #[staticmethod]
            fn from_json(text: &str) -> PyResult<Self> {
                let d = law_checked(unjson(text, $name)?)?;
                if matches!(d.law, $pat) {
                    Ok(Self(d))
                } else {
                    Err(invalid(format!("not {} JSON", $name)))
                }
            }

            fn __repr__(&self) -> String {
                let args = match &self.0.law {
                    Duration::Geometric { p } => format!("p={p}"),
                    Duration::Poisson { rate } => format!("rate={rate}"),
                    Duration::NegativeBinomial { r, p } => format!("r={r}, p={p}"),
                    Duration::Empirical { pmf } => format!("pmf of length {}", pmf.len()),
                };
                format!("{}({args})", $name)
            }
        }
    };
}

/// Geometric duration ``p (1 - p)^(u - 1)`` on ``u = 1, 2, ...``: the duration an HMM implies.
///
/// Parameters
/// ----------
/// p : float
///     ``0 < p <= 1``.
/// frozen : bool
///     Keep the law fixed while fitting.
///
/// Raises
/// ------
/// InvalidInput
///     When a parameter is outside its range.
///
/// Examples
/// --------
/// >>> g = tg.Geometric(0.25)
/// >>> np.round(g.pmf(4), 4)
/// array([0.3657, 0.2743, 0.2057, 0.1543])
/// >>> round(g.mean(1000), 6)
/// 4.0
/// >>> tg.Geometric.from_json(g.to_json()) == g
/// True
#[pyclass(
    module = "transiograms",
    name = "Geometric",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyGeometric(DurationDist);

duration_class!(PyGeometric, "Geometric", Duration::Geometric { .. }, {
    #[new]
    #[pyo3(signature = (p, *, frozen=false))]
    fn new(p: f64, frozen: bool) -> PyResult<Self> {
        new_law(Duration::Geometric { p }, 0.0, frozen).map(Self)
    }
    /// Probability of ending the run at each step.
    #[getter]
    fn p(&self) -> f64 {
        match self.0.law {
            Duration::Geometric { p } => p,
            _ => f64::NAN,
        }
    }
});

/// Shifted Poisson duration ``e^-rate rate^(u-1) / (u-1)!`` on ``u = 1, 2, ...``.
///
/// Parameters
/// ----------
/// rate : float
///     ``rate >= 0``; the mean is ``1 + rate``.
/// frozen : bool
///
/// Raises
/// ------
/// InvalidInput
///     When a parameter is outside its range.
///
/// Examples
/// --------
/// >>> d = tg.ShiftedPoisson(2.0)
/// >>> np.round(d.pmf(4), 4)
/// array([0.1579, 0.3158, 0.3158, 0.2105])
/// >>> round(d.mean(100), 6)
/// 3.0
/// >>> tg.ShiftedPoisson.from_json(d.to_json()) == d
/// True
#[pyclass(
    module = "transiograms",
    name = "ShiftedPoisson",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyShiftedPoisson(DurationDist);

duration_class!(
    PyShiftedPoisson,
    "ShiftedPoisson",
    Duration::Poisson { .. },
    {
        #[new]
        #[pyo3(signature = (rate, *, frozen=false))]
        fn new(rate: f64, frozen: bool) -> PyResult<Self> {
            new_law(Duration::Poisson { rate }, 0.0, frozen).map(Self)
        }
        /// Rate of the shifted law; the mean duration is ``1 + rate``.
        #[getter]
        fn rate(&self) -> f64 {
            match self.0.law {
                Duration::Poisson { rate } => rate,
                _ => f64::NAN,
            }
        }
    }
);

/// Shifted negative binomial duration ``C(u + r - 2, u - 1) p^r (1 - p)^(u - 1)``.
///
/// Parameters
/// ----------
/// r : float
///     ``r > 0``.
/// p : float
///     ``0 < p <= 1``.
/// frozen : bool
///
/// Raises
/// ------
/// InvalidInput
///     When a parameter is outside its range.
///
/// Examples
/// --------
/// >>> d = tg.NegativeBinomial(2.0, 0.5)
/// >>> np.round(d.pmf(3), 4)
/// array([0.3636, 0.3636, 0.2727])
/// >>> round(d.mean(1000), 6)
/// 3.0
/// >>> tg.NegativeBinomial.from_json(d.to_json()) == d
/// True
#[pyclass(
    module = "transiograms",
    name = "NegativeBinomial",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyNegativeBinomial(DurationDist);

duration_class!(
    PyNegativeBinomial,
    "NegativeBinomial",
    Duration::NegativeBinomial { .. },
    {
        #[new]
        #[pyo3(signature = (r, p, *, frozen=false))]
        fn new(r: f64, p: f64, frozen: bool) -> PyResult<Self> {
            new_law(Duration::NegativeBinomial { r, p }, 0.0, frozen).map(Self)
        }
        /// Shape ``r > 0``.
        #[getter]
        fn r(&self) -> f64 {
            match self.0.law {
                Duration::NegativeBinomial { r, .. } => r,
                _ => f64::NAN,
            }
        }
        /// Success probability ``0 < p <= 1``.
        #[getter]
        fn p(&self) -> f64 {
            match self.0.law {
                Duration::NegativeBinomial { p, .. } => p,
                _ => f64::NAN,
            }
        }
    }
);

/// Empirical duration: ``pmf[u - 1]`` on ``u = 1..len(pmf)``.
///
/// Parameters
/// ----------
/// pmf : array_like
///     Non-negative weights, renormalised.
/// pseudocount : float
///     Added to every duration count in the M-step.
/// frozen : bool
///
/// Raises
/// ------
/// InvalidInput
///     When a parameter is outside its range.
///
/// Examples
/// --------
/// >>> d = tg.EmpiricalDuration([1.0, 2.0, 1.0])
/// >>> d.pmf(3)
/// array([0.25, 0.5 , 0.25])
/// >>> d.mean(3)
/// 2.0
/// >>> tg.EmpiricalDuration.from_json(d.to_json()) == d
/// True
#[pyclass(
    module = "transiograms",
    name = "EmpiricalDuration",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyEmpiricalDuration(DurationDist);

duration_class!(
    PyEmpiricalDuration,
    "EmpiricalDuration",
    Duration::Empirical { .. },
    {
        #[new]
        #[pyo3(signature = (pmf, *, pseudocount=0.0, frozen=false))]
        fn new(pmf: &Bound<PyAny>, pseudocount: f64, frozen: bool) -> PyResult<Self> {
            new_law(
                Duration::Empirical {
                    pmf: floats(pmf, "pmf")?,
                },
                pseudocount,
                frozen,
            )
            .map(Self)
        }
        /// Count added to every symbol or duration count in the M-step.
        #[getter]
        fn pseudocount(&self) -> f64 {
            self.0.pseudocount
        }
    }
);

fn duration_of(obj: &Bound<PyAny>) -> PyResult<DurationDist> {
    obj.cast::<PyGeometric>()
        .map(|d| d.get().0.clone())
        .or_else(|_| obj.cast::<PyShiftedPoisson>().map(|d| d.get().0.clone()))
        .or_else(|_| obj.cast::<PyNegativeBinomial>().map(|d| d.get().0.clone()))
        .or_else(|_| obj.cast::<PyEmpiricalDuration>().map(|d| d.get().0.clone()))
        .map_err(|_| {
            invalid(
                "durations must be Geometric, ShiftedPoisson, NegativeBinomial or EmpiricalDuration objects",
            )
        })
}

fn duration_py(py: Python, d: &DurationDist) -> PyResult<Py<PyAny>> {
    Ok(match d.law {
        Duration::Geometric { .. } => Py::new(py, PyGeometric(d.clone()))?.into_any(),
        Duration::Poisson { .. } => Py::new(py, PyShiftedPoisson(d.clone()))?.into_any(),
        Duration::NegativeBinomial { .. } => Py::new(py, PyNegativeBinomial(d.clone()))?.into_any(),
        Duration::Empirical { .. } => Py::new(py, PyEmpiricalDuration(d.clone()))?.into_any(),
    })
}

fn duration_family(s: &str) -> PyResult<DurationFamily> {
    parse_enum(
        s,
        "duration",
        &[
            ("geometric", DurationFamily::Geometric),
            ("poisson", DurationFamily::Poisson),
            ("negative_binomial", DurationFamily::NegativeBinomial),
            ("empirical", DurationFamily::Empirical),
        ],
    )
}

fn family_of_law(d: &Duration) -> DurationFamily {
    match d {
        Duration::Geometric { .. } => DurationFamily::Geometric,
        Duration::Poisson { .. } => DurationFamily::Poisson,
        Duration::NegativeBinomial { .. } => DurationFamily::NegativeBinomial,
        Duration::Empirical { .. } => DurationFamily::Empirical,
    }
}

/// `max_duration` per state: an int for all, a sequence, or None for the longest sequence.
fn max_durations(
    obj: Option<&Bound<PyAny>>,
    k: usize,
    data: Option<&[Sequence]>,
) -> PyResult<Option<Vec<usize>>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(data.map(|d| vec![d.iter().map(|s| s.t).max().unwrap_or(1).max(1); k]));
    };
    let m: Vec<usize> = match obj.extract::<usize>() {
        Ok(m) => vec![m; k],
        Err(_) => obj
            .extract()
            .map_err(|_| invalid("max_duration must be an int, a sequence of ints or None"))?,
    };
    if m.len() != k {
        return Err(invalid(format!(
            "give {k} max_duration values, not {}",
            m.len()
        )));
    }
    Ok(Some(m))
}

struct Engined<'a>(pub(crate) &'a Hsmm);

impl Engine for Engined<'_> {
    fn k(&self) -> usize {
        self.0.start.len()
    }
    fn emissions(&self) -> &[Emission] {
        &self.0.emissions
    }
    fn log_likelihood(&self, seq: &Sequence) -> VResult<f64> {
        self.0.log_likelihood(seq, None)
    }
    fn posterior(&self, seq: &Sequence, clamp: Option<&Clamp>) -> VResult<(Mat, f64, f64)> {
        let p = self.0.posterior(seq, clamp)?;
        Ok((p.gamma, p.entropy, p.log_likelihood))
    }
    fn viterbi(&self, seq: &Sequence, clamp: Option<&Clamp>) -> VResult<(Vec<u32>, f64)> {
        self.0.viterbi(seq, clamp)
    }
    fn decode(&self, seq: &Sequence, clamp: Option<&Clamp>, algorithm: &str) -> VResult<Vec<u32>> {
        if algorithm == "viterbi" {
            return Ok(self.0.viterbi(seq, clamp)?.0);
        }
        let g = self.0.posterior(seq, clamp)?.gamma;
        Ok((0..g.nrows())
            .map(|t| {
                (0..g.ncols()).fold(0, |b, j| if g[(t, j)] > g[(t, b)] { j } else { b }) as u32
            })
            .collect())
    }
    fn sample_posterior(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        n: usize,
        seed: u64,
        index: u64,
    ) -> VResult<Vec<Vec<u32>>> {
        self.0.sample_posterior(seq, clamp, n, seed, index)
    }
    fn sample(&self, lengths: &[usize], seed: u64) -> Vec<(Vec<u32>, Sequence)> {
        self.0.sample(lengths, seed)
    }
    fn n_params(&self, params: Params) -> usize {
        self.0.n_params(params)
    }
}

/// Hidden semi-Markov model: an HMM whose states last an explicit number of steps (bed
/// thickness), with right-censored first and last segments.
///
/// Parameters
/// ----------
/// distributions : int or sequence of distributions
///     The number of states, or one emission object per state.
/// durations : sequence of duration laws, optional
///     One ``Geometric``, ``ShiftedPoisson``, ``NegativeBinomial`` or ``EmpiricalDuration`` per
///     state.
/// start, transition : array_like, optional
///     Start probabilities and a transition matrix with a zero diagonal.
/// duration : {"geometric", "poisson", "negative_binomial", "empirical"}
///     Duration family fitted when ``durations`` is not given.
/// max_duration : int, sequence of int or None
///     Longest duration per state; None means the longest sequence (no truncation). The
///     forward-backward time grows with ``T * K * max_duration``, so None makes it quadratic
///     in the longest length ``T``; on long logs give a cap and check ``truncated_mass``.
/// params, init_params : str
///     Letters of the parts fitted and initialised: s start, t transition, e emissions,
///     d durations.
/// emission, covariance_type, n_symbols, n_mix, max_iter, tol, n_init, seed, start_prior, transition_prior, covariance_prior, pseudocount, direction, ordering
///     As in ``HiddenMarkovModel``.
///
/// Raises
/// ------
/// InvalidInput
///     When an option is unknown, the given parts disagree in their number of states, a
///     transition diagonal is not zero, or ``seed`` is out of range.
///
/// Examples
/// --------
/// >>> truth = tg.HiddenSemiMarkovModel(
/// ...     [tg.Gaussian([0.0], 1.0), tg.Gaussian([5.0], 1.0)],
/// ...     [tg.ShiftedPoisson(6.0), tg.ShiftedPoisson(3.0)],
/// ...     start=[0.5, 0.5], transition=[[0.0, 1.0], [1.0, 0.0]], max_duration=30)
/// >>> states, logs = truth.sample([150, 150], seed=1)
/// >>> hsmm = tg.HiddenSemiMarkovModel(2, duration="poisson", max_duration=30, ordering="mean", seed=1)
/// >>> hsmm = hsmm.fit(logs)
/// >>> hsmm.n_states, [type(d).__name__ for d in hsmm.durations]
/// (2, ['ShiftedPoisson', 'ShiftedPoisson'])
/// >>> found = np.concatenate(hsmm.predict(logs))
/// >>> bool(np.mean(found == np.concatenate(states)) > 0.95)
/// True
/// >>> hsmm.predict_proba(logs)[0].shape
/// (150, 2)
/// >>> paths, log_p = hsmm.viterbi(logs)
/// >>> hsmm.score_samples(logs).shape
/// (2,)
/// >>> bool(hsmm.score(logs) < 0 and hsmm.aic(logs) < hsmm.bic(logs) <= hsmm.icl(logs))
/// True
/// >>> hsmm.sample_posterior(logs[0], n=2, seed=2).shape
/// (2, 150)
/// >>> sim_states, sim_logs = hsmm.sample([50], seed=3)
/// >>> hmm = tg.HiddenMarkovModel(2, seed=1).fit(logs)
/// >>> tg.HiddenSemiMarkovModel.from_hmm(hmm, max_duration=30).n_states
/// 2
/// >>> tg.HiddenSemiMarkovModel.from_json(hsmm.to_json()) == hsmm
/// True
#[pyclass(
    module = "transiograms",
    name = "HiddenSemiMarkovModel",
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct PyHiddenSemiMarkovModel {
    pub(crate) common: Common,
    duration: String,
    max_duration: Option<Vec<usize>>,
    start: Option<Vec<f64>>,
    #[serde(with = "transiograms_core::serde_mat::option")]
    transition: Option<Mat>,
    pub(crate) emissions: Option<Vec<Emission>>,
    durations: Option<Vec<DurationDist>>,
    pub(crate) model: Option<Hsmm>,
    pub(crate) history: Vec<f64>,
    pub(crate) converged: bool,
    pub(crate) n_iter: usize,
}

impl PyHiddenSemiMarkovModel {
    pub(crate) fn fitted(&self) -> PyResult<&Hsmm> {
        self.model.as_ref().ok_or_else(|| {
            invalid("the model is not fitted; call fit or give start, transition, distributions, durations and max_duration")
        })
    }

    pub(crate) fn validate_model(&self) -> PyResult<()> {
        if let Some(h) = &self.model {
            Hsmm::new(
                h.start.clone(),
                h.transition.clone(),
                h.durations.clone(),
                h.emissions.clone(),
                h.max_duration.clone(),
            )
            .map_err(to_rust)?;
        }
        Ok(())
    }

    fn family(&self) -> PyResult<DurationFamily> {
        match self.durations.as_ref().and_then(|d| d.first()) {
            Some(d) => Ok(family_of_law(&d.law)),
            None => duration_family(&self.duration),
        }
    }
}

crate::hmm::sequence_model_methods!(
    PyHiddenSemiMarkovModel,
    Engined,
    "HiddenSemiMarkovModel",
    algorithms: ["viterbi", "map"],
    predict_alg_doc: {
        /// algorithm : {"viterbi", "map"}
        ///     Best segmentation, or per-row posterior argmax.
    },
    {
        #[new]
        #[pyo3(signature = (distributions, durations=None, *, start=None, transition=None, emission="gaussian", duration="geometric", covariance_type="diag", n_symbols=None, n_mix=1, max_duration=None, max_iter=100, tol=1e-6, n_init=1, seed=0, params="sted", init_params=None, start_prior=1.0, transition_prior=1.0, covariance_prior=1e-6, pseudocount=0.0, direction="up", ordering="none"))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            distributions: &Bound<PyAny>,
            durations: Option<&Bound<PyAny>>,
            start: Option<&Bound<PyAny>>,
            transition: Option<&Bound<PyAny>>,
            emission: &str,
            duration: &str,
            covariance_type: &str,
            n_symbols: Option<usize>,
            n_mix: usize,
            max_duration: Option<&Bound<PyAny>>,
            max_iter: usize,
            tol: f64,
            n_init: usize,
            seed: i128,
            params: &str,
            init_params: Option<String>,
            start_prior: f64,
            transition_prior: f64,
            covariance_prior: f64,
            pseudocount: f64,
            direction: &str,
            ordering: &str,
        ) -> PyResult<Self> {
            let (k, emissions) = self::distributions(distributions)?;
            duration_family(duration)?;
            let durations = opt_map(durations, |o| {
                o.try_iter()?
                    .map(|item| duration_of(&item?))
                    .collect::<PyResult<Vec<_>>>()
            })?;
            if let Some(d) = &durations
                && d.len() != k
            {
                return Err(invalid(format!(
                    "give {k} durations, one per state, not {}",
                    d.len()
                )));
            }
            let common = Common::build(
                k,
                emissions.as_deref(),
                emission,
                covariance_type,
                n_symbols,
                n_mix,
                max_iter,
                tol,
                n_init,
                seed,
                params,
                init_params,
                start_prior,
                transition_prior,
                covariance_prior,
                pseudocount,
                direction,
                ordering,
            )?;
            let max_duration = max_durations(max_duration, k, None)?;
            let (start, transition) = extract_start_transition(start, transition)?;
            let model = match (&start, &transition, &emissions, &durations, &max_duration) {
                (Some(s), Some(t), Some(e), Some(d), Some(m)) => Some(
                    Hsmm::new(s.clone(), t.clone(), d.clone(), e.clone(), m.clone())
                        .map_err(to_rust)?,
                ),
                _ => None,
            };
            Ok(Self {
                common,
                duration: duration.to_string(),
                max_duration,
                start,
                transition,
                emissions,
                durations,
                model,
                history: vec![],
                converged: false,
                n_iter: 0,
            })
        }

        /// The HSMM equivalent to ``hmm``: geometric durations with ``p = 1 - a_jj`` and the
        /// transition matrix renormalised off the diagonal.
        ///
        /// Parameters
        /// ----------
        /// hmm : HiddenMarkovModel
        ///     A fitted or fully specified model.
        /// max_duration : int
        ///     Longest duration of every state.
        ///
        /// Returns
        /// -------
        /// HiddenSemiMarkovModel
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When ``hmm`` is not fitted, ``max_duration`` is 0, or a state is absorbing.
        #[staticmethod]
        #[pyo3(signature = (hmm, *, max_duration))]
        fn from_hmm(hmm: &PyHiddenMarkovModel, max_duration: usize) -> PyResult<Self> {
            let h = hmm.fitted()?;
            let model = Hsmm::from_hmm(h, max_duration).map_err(to_rust)?;
            Ok(Self {
                common: Common {
                    n_states: h.k(),
                    params: "sted".to_string(),
                    ..hmm.common().clone()
                },
                duration: "geometric".to_string(),
                max_duration: Some(model.max_duration.clone()),
                start: Some(model.start.clone()),
                transition: Some(model.transition.clone()),
                emissions: Some(model.emissions.clone()),
                durations: Some(model.durations.clone()),
                model: Some(model),
                history: vec![],
                converged: false,
                n_iter: 0,
            })
        }

        /// EM fit over all holes, with seeded restarts.
        ///
        /// Parameters
        /// ----------
        /// sequences, holes, labels, allowed, data
        ///     As in ``HiddenMarkovModel.fit``.
        ///
        /// Returns
        /// -------
        /// HiddenSemiMarkovModel
        ///     This model, fitted.
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When the sequences do not match the emissions or ``labels`` and ``allowed`` leave a row
        ///     no state.
        /// ConvergenceError
        ///     When every restart degenerates.
        #[pyo3(signature = (sequences, *, holes=None, labels=None, allowed=None, data=None))]
        fn fit<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
            sequences: &Bound<'py, PyAny>,
            holes: Option<&Bound<'py, PyAny>>,
            labels: Option<&Bound<'py, PyAny>>,
            allowed: Option<&Bound<'py, PyAny>>,
            data: Option<&Bound<'py, PyAny>>,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let c = slf.common.clone();
            let (inp, family) = c.fit_input(
                slf.emissions.as_deref(),
                sequences,
                holes,
                labels,
                allowed,
                data,
            )?;
            let dfam = slf.family()?;
            let max_duration = match &slf.max_duration {
                Some(m) => m.clone(),
                None => max_durations(None, c.n_states, Some(&inp.seqs))?.expect("data given"),
            };
            let letters = c.init_letters(
                "sted",
                &[
                    ('s', slf.start.is_some()),
                    ('t', slf.transition.is_some()),
                    ('e', slf.emissions.is_some()),
                    ('d', slf.durations.is_some()),
                ],
            );
            let opts = c.fit_options(&letters)?;
            let (start, transition, emissions, durations) = (
                slf.start.clone(),
                slf.transition.clone(),
                slf.emissions.clone(),
                slf.durations.clone(),
            );
            let ip = opts.init_params;
            let need_template_init = (!ip.start && start.is_none())
                || (!ip.transition && transition.is_none())
                || (!ip.emission && emissions.is_none())
                || (!ip.duration && durations.is_none());
            let (model, report) = py
                .detach(|| -> VResult<_> {
                    let clamps = inp.clamps.as_deref();
                    let mut m = if need_template_init {
                        let mut stream = Stream::new(c.seed, &[tag::INIT, 0]);
                        let mut m = Hsmm::initialize(
                            c.n_states,
                            &family,
                            dfam,
                            &inp.seqs,
                            clamps,
                            &opts.priors,
                            &max_duration,
                            &mut stream,
                        )?;
                        match emissions {
                            Some(e) => m.emissions = e,
                            None => set_pseudocount(&mut m.emissions, c.pseudocount),
                        }
                        match durations {
                            Some(d) => m.durations = d,
                            None => {
                                for d in &mut m.durations {
                                    d.pseudocount = c.pseudocount;
                                }
                            }
                        }
                        if let Some(s) = start {
                            m.start = s;
                        }
                        if let Some(t) = transition {
                            m.transition = t;
                        }
                        Hsmm::new(
                            m.start,
                            m.transition,
                            m.durations,
                            m.emissions,
                            m.max_duration,
                        )?
                    } else {
                        let k = c.n_states;
                        let d = inp.seqs.first().map_or(1, |s| s.d).max(1);
                        let s = start.unwrap_or_else(|| vec![1.0 / k as f64; k]);
                        let t = transition.unwrap_or_else(|| {
                            if k == 1 {
                                Mat::zeros(1, 1)
                            } else {
                                Mat::from_fn(k, k, |i, j| {
                                    if i == j { 0.0 } else { 1.0 / (k - 1) as f64 }
                                })
                            }
                        });
                        let e = emissions
                            .unwrap_or_else(|| dummy_emissions(k, &family, d, c.pseudocount));
                        let dur = durations.unwrap_or_else(|| {
                            (0..k)
                                .map(|_| DurationDist {
                                    law: Duration::Geometric { p: 0.5 },
                                    frozen: false,
                                    pseudocount: c.pseudocount,
                                })
                                .collect()
                        });
                        Hsmm::new(s, t, dur, e, max_duration)?
                    };
                    let report = m.fit(&family, dfam, &inp.seqs, clamps, &opts)?;
                    Ok((m, report))
                })
                .map_err(to_rust)?;
            slf.history = report.history;
            slf.converged = report.converged;
            slf.n_iter = report.n_iter;
            slf.model = Some(model);
            Ok(slf)
        }

        /// Duration law of each state: ``Geometric``, ``ShiftedPoisson``, ``NegativeBinomial`` or
        /// ``EmpiricalDuration``.
        #[getter]
        fn durations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
            let d = &self.fitted()?.durations;
            PyList::new(
                py,
                d.iter()
                    .map(|d| duration_py(py, d))
                    .collect::<PyResult<Vec<_>>>()?,
            )
        }

        /// Longest duration per state in rows, int64 ``(K,)``.
        #[getter]
        fn max_duration<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
            Ok(vec1_i64(py, self.fitted()?.max_duration.iter().copied()))
        }

        /// Mass of each untruncated duration law above its ``max_duration``.
        #[getter]
        fn truncated_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
            Ok(vec1(py, self.fitted()?.truncated_mass()))
        }
    }
);

/// Fits models with each number of states and tabulates information criteria and
/// cross-validated log-likelihood.
///
/// Depth samples are autocorrelated, so BIC tends to favour too many states on dense logs; the
/// cross-validated score is the honest check.
///
/// Parameters
/// ----------
/// sequences, holes, data
///     As in ``HiddenMarkovModel.fit``.
/// labels, allowed
///     Clamps; only with a single entry in ``states``.
/// states : sequence of int, optional
///     Numbers of states to try; None means 1 to 6.
/// model : {"hmm", "hsmm"}
/// emission, covariance_type, n_symbols, n_mix, duration, max_duration
///     Model family, as in the classes.
/// cv_folds : int, optional
///     None leaves one hole out, 0 skips cross-validation, k > 0 uses k seeded folds.
/// n_init, seed, max_iter, tol, direction
///     Fit settings.
///
/// Returns
/// -------
/// dict
///     ``states``, ``log_likelihood``, ``n_params``, ``aic``, ``bic``, ``icl``,
///     ``cv_log_likelihood`` and ``cv_per_step``.
///
/// Raises
/// ------
/// InvalidInput
///     When an option is unknown, clamps come with more than one entry in ``states``, or
///     ``cv_folds`` exceeds the number of holes.
///
/// Examples
/// --------
/// >>> d = tg.datasets.electrofacies_logs()
/// >>> keep = np.isin(d["HOLE_ID"], ["W01", "W02", "W03", "W04"])
/// >>> x = np.column_stack([d["GR"], d["RHOB"]])[keep]
/// >>> table = tg.select_states(x, holes=d["HOLE_ID"][keep], states=[2, 3], n_init=1, cv_folds=0)
/// >>> table["states"]
/// array([2, 3])
/// >>> int(table["states"][np.argmin(table["bic"])])
/// 3
#[pyfunction]
#[pyo3(signature = (sequences, *, holes=None, data=None, labels=None, allowed=None, states=None, model="hmm", emission="gaussian", covariance_type="diag", n_symbols=None, n_mix=1, duration="geometric", max_duration=None, cv_folds=None, n_init=5, seed=0, max_iter=100, tol=1e-6, direction="up"))]
#[allow(clippy::too_many_arguments)]
fn select_states<'py>(
    py: Python<'py>,
    sequences: &Bound<'py, PyAny>,
    holes: Option<&Bound<'py, PyAny>>,
    data: Option<&Bound<'py, PyAny>>,
    labels: Option<&Bound<'py, PyAny>>,
    allowed: Option<&Bound<'py, PyAny>>,
    states: Option<Vec<usize>>,
    model: &str,
    emission: &str,
    covariance_type: &str,
    n_symbols: Option<usize>,
    n_mix: usize,
    duration: &str,
    max_duration: Option<usize>,
    cv_folds: Option<usize>,
    n_init: usize,
    seed: i128,
    max_iter: usize,
    tol: f64,
    direction: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let states = states.unwrap_or_else(|| (1..7).collect());
    let clamped = labels.is_some_and(|o| !o.is_none()) || allowed.is_some_and(|o| !o.is_none());
    if clamped && states.len() != 1 {
        return Err(invalid(
            "labels and allowed fix the number of states; give a single entry in states",
        ));
    }
    let is_hsmm = parse_enum(model, "model", &[("hmm", false), ("hsmm", true)])?;
    let k = states.first().copied().unwrap_or(1);
    let common = Common::build(
        k,
        None,
        emission,
        covariance_type,
        n_symbols,
        n_mix,
        max_iter,
        tol,
        n_init,
        seed,
        if is_hsmm { "sted" } else { "ste" },
        None,
        1.0,
        1.0,
        1e-6,
        0.0,
        direction,
        "none",
    )?;
    let (inp, family) = common.fit_input(None, sequences, holes, labels, allowed, data)?;
    let kind = if is_hsmm {
        ModelKind::Hsmm {
            duration: duration_family(duration)?,
            max_duration,
        }
    } else {
        ModelKind::Hmm
    };
    let spec = SelectionSpec {
        states,
        family,
        kind,
        fit: common.fit_options(&common.params)?,
        cv_folds,
    };
    let t = py
        .detach(|| select(&inp.seqs, inp.clamps.as_deref(), &spec))
        .map_err(to_rust)?;
    py_dict!(
        py,
        "states" => vec1_i64(py, t.states),
        "log_likelihood" => vec1(py, t.log_likelihood),
        "n_params" => vec1_i64(py, t.n_params),
        "aic" => vec1(py, t.aic),
        "bic" => vec1(py, t.bic),
        "icl" => vec1(py, t.icl),
        "cv_log_likelihood" => vec1(py, t.cv_log_likelihood),
        "cv_per_step" => vec1(py, t.cv_per_step),
    )
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyGeometric>()?;
    m.add_class::<PyShiftedPoisson>()?;
    m.add_class::<PyNegativeBinomial>()?;
    m.add_class::<PyEmpiricalDuration>()?;
    m.add_class::<PyHiddenSemiMarkovModel>()?;
    m.add_function(wrap_pyfunction!(select_states, m)?)?;
    Ok(())
}
