//! Emission distributions, `HiddenMarkovModel`, and the sequence-model plumbing shared with the
//! HSMM binding (input parsing, clamps, outputs in input row order).

use std::collections::HashMap;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::nalgebra::Cholesky;
use transiograms_core::numerics::logsumexp_no_nan;
use transiograms_core::rng::tag;
use transiograms_core::special::ln_gamma;
use transiograms_core::{Direction, Error, Mat, Result as VResult, Stream};
use transiograms_hmm::{
    Categorical, Clamp, CovarianceType, Decoder, Emission, Family, FitOptions, Gaussian,
    GaussianMixture, Hmm, Implementation, Ordering, Params, Poisson, Priors, Sequence, n_observed,
};

use crate::args::{
    RowMap, column, direction, floats, is_scalar, mat, mat2, matrix, opt_floats, opt_map, opt_mat,
    parse_enum, reverse_rows_in_place, scalar_or_floats, sequences_with_proto, to_rust, vec1,
    vec1_i64,
};
use crate::core::{json, unjson};
use crate::{convergence, invalid};

// ---------------------------------------------------------------- distributions

fn covariance_type(s: &str) -> PyResult<CovarianceType> {
    parse_enum(
        s,
        "covariance_type",
        &[
            ("full", CovarianceType::Full),
            ("diag", CovarianceType::Diag),
            ("spherical", CovarianceType::Spherical),
        ],
    )
}

fn covariance_name(c: CovarianceType) -> &'static str {
    match c {
        CovarianceType::Full => "full",
        CovarianceType::Diag => "diag",
        CovarianceType::Spherical => "spherical",
    }
}

/// `d x d` covariance from a scalar, a `(d,)` diagonal or a `(d, d)` matrix.
fn covariance(obj: &Bound<PyAny>, d: usize, ct: CovarianceType) -> PyResult<Mat> {
    if is_scalar(obj)? {
        let v = obj
            .extract::<f64>()
            .map_err(|_| invalid("covariance must be a number or a numeric array"))?;
        return Ok(Mat::identity(d, d) * v);
    }
    let ndim: usize = obj
        .py()
        .import("numpy")?
        .call_method1("ndim", (obj,))?
        .extract()?;
    let m = match ndim {
        1 => Mat::from_diagonal(&transiograms_core::nalgebra::DVector::from_vec(floats(
            obj,
            "covariance",
        )?)),
        _ => mat(obj, "covariance")?,
    };
    if m.shape() != (d, d) {
        return Err(invalid(format!(
            "covariance must be a scalar, ({d},) or ({d}, {d}), not {:?}",
            m.shape()
        )));
    }
    if ct == CovarianceType::Spherical && ndim == 2 {
        return Err(invalid("a spherical covariance is a scalar"));
    }
    Ok(m)
}

fn gaussian(
    mean: Vec<f64>,
    cov: &Bound<PyAny>,
    ct: CovarianceType,
    frozen: bool,
) -> PyResult<Gaussian> {
    let d = mean.len();
    Ok(Gaussian {
        covariance: covariance(cov, d, ct)?,
        mean,
        covariance_type: ct,
        frozen,
    })
}

fn covariance_py<'py>(py: Python<'py>, g: &Gaussian) -> Bound<'py, PyAny> {
    let c = &g.covariance;
    match g.covariance_type {
        CovarianceType::Full => mat2(py, c).into_any(),
        CovarianceType::Diag => vec1(py, c.diagonal().iter().copied().collect()).into_any(),
        CovarianceType::Spherical => pyo3::types::PyFloat::new(py, c[(0, 0)]).into_any(),
    }
}

fn checked(e: Emission) -> PyResult<Emission> {
    e.validate().map_err(to_rust)?;
    Ok(e)
}

const LN_2PI: f64 = 1.837_877_066_409_345_5;

#[derive(Clone, Copy)]
enum EmissionRef<'a> {
    Categorical(&'a Categorical),
    Gaussian(&'a Gaussian),
    Poisson(&'a Poisson),
    Mixture(&'a GaussianMixture),
}

impl EmissionRef<'_> {
    fn dim(self) -> usize {
        match self {
            EmissionRef::Categorical(_) => 1,
            EmissionRef::Gaussian(g) => g.mean.len(),
            EmissionRef::Poisson(p) => p.rate.len(),
            EmissionRef::Mixture(m) => m.components.first().map_or(0, |g| g.mean.len()),
        }
    }
}

struct FullChol {
    d: usize,
    l_rm: Vec<f64>,
    inv_diag: Vec<f64>,
    full_const: f64,
}

impl FullChol {
    fn from_mat(s: &Mat) -> Option<Self> {
        let d = s.nrows();
        let l = Cholesky::new(s.clone())?.unpack();
        let mut l_rm = vec![0.0; d * d];
        let mut inv_diag = Vec::with_capacity(d);
        let mut logdet_half = 0.0;
        for i in 0..d {
            let diag = l[(i, i)];
            inv_diag.push(1.0 / diag);
            logdet_half += diag.ln();
            let row = &mut l_rm[i * d..i * d + i];
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = l[(i, j)];
            }
        }
        let full_const = -0.5 * (d as f64 * LN_2PI + 2.0 * logdet_half);
        Some(Self {
            d,
            l_rm,
            inv_diag,
            full_const,
        })
    }

    #[inline]
    fn eval_complete(&self, x: &[f64], mean: &[f64], scratch_z: &mut Vec<f64>) -> f64 {
        let d = self.d;
        if d <= 16 {
            let mut z = [0.0f64; 16];
            let mut q = 0.0;
            for i in 0..d {
                let row_l = &self.l_rm[i * d..i * d + i];
                let mut s = x[i] - mean[i];
                for j in 0..i {
                    s = (-row_l[j]).mul_add(z[j], s);
                }
                let zi = s * self.inv_diag[i];
                z[i] = zi;
                q = zi.mul_add(zi, q);
            }
            self.full_const - 0.5 * q
        } else {
            if scratch_z.len() < d {
                scratch_z.resize(d, 0.0);
            }
            let z = &mut scratch_z[..d];
            let mut q = 0.0;
            for i in 0..d {
                let row_l = &self.l_rm[i * d..i * d + i];
                let mut s = x[i] - mean[i];
                for j in 0..i {
                    s = (-row_l[j]).mul_add(z[j], s);
                }
                let zi = s * self.inv_diag[i];
                z[i] = zi;
                q = zi.mul_add(zi, q);
            }
            self.full_const - 0.5 * q
        }
    }

    #[inline]
    fn eval_mask(&self, x: &[f64], mean: &[f64], mut mask: u64, scratch_z: &mut Vec<f64>) -> f64 {
        let m = self.d;
        if m <= 16 {
            let mut z = [0.0f64; 16];
            let mut q = 0.0;
            for i in 0..m {
                let c = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let row_l = &self.l_rm[i * m..i * m + i];
                let mut s = x[c] - mean[c];
                for j in 0..i {
                    s = (-row_l[j]).mul_add(z[j], s);
                }
                let zi = s * self.inv_diag[i];
                z[i] = zi;
                q = zi.mul_add(zi, q);
            }
            self.full_const - 0.5 * q
        } else {
            if scratch_z.len() < m {
                scratch_z.resize(m, 0.0);
            }
            let z = &mut scratch_z[..m];
            let mut q = 0.0;
            for i in 0..m {
                let c = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let row_l = &self.l_rm[i * m..i * m + i];
                let mut s = x[c] - mean[c];
                for j in 0..i {
                    s = (-row_l[j]).mul_add(z[j], s);
                }
                let zi = s * self.inv_diag[i];
                z[i] = zi;
                q = zi.mul_add(zi, q);
            }
            self.full_const - 0.5 * q
        }
    }

    #[inline]
    fn eval_indices(
        &self,
        x: &[f64],
        mean: &[f64],
        obs: &[usize],
        scratch_z: &mut Vec<f64>,
    ) -> f64 {
        let m = self.d;
        if scratch_z.len() < m {
            scratch_z.resize(m, 0.0);
        }
        let z = &mut scratch_z[..m];
        let mut q = 0.0;
        for (i, &c) in obs.iter().enumerate() {
            let row_l = &self.l_rm[i * m..i * m + i];
            let mut s = x[c] - mean[c];
            for j in 0..i {
                s = (-row_l[j]).mul_add(z[j], s);
            }
            let zi = s * self.inv_diag[i];
            z[i] = zi;
            q = zi.mul_add(zi, q);
        }
        self.full_const - 0.5 * q
    }
}

#[derive(Default)]
struct GaussScratch {
    z: Vec<f64>,
    by_mask: HashMap<u64, Option<FullChol>>,
    by_vec: HashMap<Vec<usize>, Option<FullChol>>,
}

enum PreparedGaussRef<'a> {
    Spherical {
        mean: &'a [f64],
        inv_var: f64,
        half_const: f64,
        valid: bool,
    },
    Diag {
        mean: &'a [f64],
        inv_var: Vec<f64>,
        half_const: Vec<f64>,
        total_half_const: f64,
        all_valid: bool,
    },
    Full {
        mean: &'a [f64],
        cov: &'a Mat,
        full: Option<FullChol>,
    },
}

impl<'a> PreparedGaussRef<'a> {
    fn new(g: &'a Gaussian) -> Self {
        let d = g.mean.len();
        match g.covariance_type {
            CovarianceType::Spherical => {
                let var = if d > 0 { g.covariance[(0, 0)] } else { 0.0 };
                let valid = var > 0.0 && var.is_finite();
                PreparedGaussRef::Spherical {
                    mean: &g.mean,
                    inv_var: if valid { 1.0 / var } else { 0.0 },
                    half_const: if valid {
                        -0.5 * (LN_2PI + var.ln())
                    } else {
                        f64::NEG_INFINITY
                    },
                    valid,
                }
            }
            CovarianceType::Diag => {
                let mut inv_var = Vec::with_capacity(d);
                let mut half_const = Vec::with_capacity(d);
                let mut total_half_const = 0.0;
                let mut all_valid = true;
                for c in 0..d {
                    let v = g.covariance[(c, c)];
                    if v > 0.0 && v.is_finite() {
                        let hc = -0.5 * (LN_2PI + v.ln());
                        inv_var.push(1.0 / v);
                        half_const.push(hc);
                        total_half_const += hc;
                    } else {
                        all_valid = false;
                        inv_var.push(f64::NAN);
                        half_const.push(f64::NEG_INFINITY);
                    }
                }
                PreparedGaussRef::Diag {
                    mean: &g.mean,
                    inv_var,
                    half_const,
                    total_half_const,
                    all_valid,
                }
            }
            CovarianceType::Full => PreparedGaussRef::Full {
                mean: &g.mean,
                cov: &g.covariance,
                full: FullChol::from_mat(&g.covariance),
            },
        }
    }

    #[inline]
    fn log_density(&self, x: &[f64], scratch: &mut GaussScratch) -> f64 {
        match self {
            PreparedGaussRef::Spherical {
                mean,
                inv_var,
                half_const,
                valid,
            } => {
                let mut q = 0.0;
                let mut n_obs = 0usize;
                for (&xc, &mc) in x.iter().zip(mean.iter()) {
                    if !xc.is_nan() {
                        let diff = xc - mc;
                        q = diff.mul_add(diff, q);
                        n_obs += 1;
                    }
                }
                if n_obs == 0 {
                    0.0
                } else if !*valid {
                    f64::NEG_INFINITY
                } else {
                    (n_obs as f64) * *half_const - 0.5 * *inv_var * q
                }
            }
            PreparedGaussRef::Diag {
                mean,
                inv_var,
                half_const,
                total_half_const,
                all_valid,
            } => {
                if *all_valid && !x.iter().any(|v| v.is_nan()) {
                    if mean.is_empty() {
                        return 0.0;
                    }
                    let mut q = 0.0;
                    for c in 0..mean.len() {
                        let diff = x[c] - mean[c];
                        q = (diff * diff).mul_add(inv_var[c], q);
                    }
                    return *total_half_const - 0.5 * q;
                }
                let mut q = 0.0;
                let mut c_sum = 0.0;
                let mut any = false;
                for c in 0..mean.len() {
                    let xc = x[c];
                    if !xc.is_nan() {
                        let iv = inv_var[c];
                        if !iv.is_finite() {
                            return f64::NEG_INFINITY;
                        }
                        let diff = xc - mean[c];
                        q = (diff * diff).mul_add(iv, q);
                        c_sum += half_const[c];
                        any = true;
                    }
                }
                if !any { 0.0 } else { c_sum - 0.5 * q }
            }
            PreparedGaussRef::Full { mean, cov, full } => {
                let d = x.len();
                if d <= 64 {
                    let mut mask = 0u64;
                    for (c, &xc) in x.iter().enumerate() {
                        if !xc.is_nan() {
                            mask |= 1u64 << c;
                        }
                    }
                    if mask == 0 {
                        return 0.0;
                    }
                    let full_mask = if d == 64 { u64::MAX } else { (1u64 << d) - 1 };
                    if mask == full_mask {
                        let Some(fc) = full.as_ref() else {
                            return f64::NEG_INFINITY;
                        };
                        return fc.eval_complete(x, mean, &mut scratch.z);
                    }
                    scratch.by_mask.entry(mask).or_insert_with(|| {
                        let mut obs = Vec::with_capacity(mask.count_ones() as usize);
                        let mut m = mask;
                        while m != 0 {
                            let c = m.trailing_zeros() as usize;
                            m &= m - 1;
                            obs.push(c);
                        }
                        let sub = cov.select_rows(&obs).select_columns(&obs);
                        FullChol::from_mat(&sub)
                    });
                    let Some(fc) = scratch.by_mask.get(&mask).and_then(|o| o.as_ref()) else {
                        return f64::NEG_INFINITY;
                    };
                    fc.eval_mask(x, mean, mask, &mut scratch.z)
                } else {
                    let obs: Vec<usize> = (0..d).filter(|&c| !x[c].is_nan()).collect();
                    if obs.is_empty() {
                        return 0.0;
                    }
                    if obs.len() == d {
                        let Some(fc) = full.as_ref() else {
                            return f64::NEG_INFINITY;
                        };
                        return fc.eval_complete(x, mean, &mut scratch.z);
                    }
                    if !scratch.by_vec.contains_key(&obs) {
                        let sub = cov.select_rows(&obs).select_columns(&obs);
                        scratch.by_vec.insert(obs.clone(), FullChol::from_mat(&sub));
                    }
                    let Some(fc) = scratch.by_vec.get(&obs).and_then(|o| o.as_ref()) else {
                        return f64::NEG_INFINITY;
                    };
                    fc.eval_indices(x, mean, &obs, &mut scratch.z)
                }
            }
        }
    }
}

enum PreparedGaussSamplerRef<'a> {
    Diag { mean: &'a [f64], std: Vec<f64> },
    Full { mean: &'a [f64], l_rm: Vec<f64> },
}

impl<'a> PreparedGaussSamplerRef<'a> {
    fn new(g: &'a Gaussian) -> Self {
        let d = g.mean.len();
        let s = &g.covariance;
        match g.covariance_type {
            CovarianceType::Diag | CovarianceType::Spherical => PreparedGaussSamplerRef::Diag {
                mean: &g.mean,
                std: (0..d).map(|i| s[(i, i)].max(0.0).sqrt()).collect(),
            },
            CovarianceType::Full => {
                let l = Cholesky::new(s.clone())
                    .map(|c| c.unpack())
                    .unwrap_or_else(|| {
                        Mat::from_diagonal(&s.diagonal().map(|v| v.max(0.0).sqrt()))
                    });
                let mut l_rm = vec![0.0; d * d];
                for i in 0..d {
                    for j in 0..=i {
                        l_rm[i * d + j] = l[(i, j)];
                    }
                }
                PreparedGaussSamplerRef::Full {
                    mean: &g.mean,
                    l_rm,
                }
            }
        }
    }

    #[inline]
    fn sample_into(&self, rng: &mut Stream, out: &mut Vec<f64>, z_buf: &mut Vec<f64>) {
        match self {
            PreparedGaussSamplerRef::Diag { mean, std } => {
                for (&m, &sd) in mean.iter().zip(std.iter()) {
                    out.push(m + sd * rng.normal());
                }
            }
            PreparedGaussSamplerRef::Full { mean, l_rm } => {
                let d = mean.len();
                if d <= 16 {
                    let mut z = [0.0f64; 16];
                    for zi in z.iter_mut().take(d) {
                        *zi = rng.normal();
                    }
                    for i in 0..d {
                        let row = &l_rm[i * d..i * d + i + 1];
                        let mut acc = 0.0;
                        for j in 0..=i {
                            acc += row[j] * z[j];
                        }
                        out.push(mean[i] + acc);
                    }
                } else {
                    z_buf.clear();
                    for _ in 0..d {
                        z_buf.push(rng.normal());
                    }
                    for i in 0..d {
                        let row = &l_rm[i * d..i * d + i + 1];
                        let mut acc = 0.0;
                        for j in 0..=i {
                            acc += row[j] * z_buf[j];
                        }
                        out.push(mean[i] + acc);
                    }
                }
            }
        }
    }
}

fn sample_poisson(lam: f64, rng: &mut Stream) -> f64 {
    if lam <= 0.0 {
        return 0.0;
    }
    if lam >= 10.0 {
        let (slam, ln_lam) = (lam.sqrt(), lam.ln());
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = rng.uniform() - 0.5;
            let v = rng.uniform_open();
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lam + 0.43).floor();
            if us >= 0.07 && v <= vr {
                return k;
            }
            if k < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            if v.ln() + inv_alpha.ln() - (a / (us * us) + b).ln()
                <= k * ln_lam - lam - ln_gamma(k + 1.0)
            {
                return k;
            }
        }
    }
    let u = rng.uniform();
    let ln_lam = lam.ln();
    let mut k = 0.0;
    let mut cdf = (-lam).exp();
    while cdf <= u {
        k += 1.0;
        let pmf = (k * ln_lam - lam - ln_gamma(k + 1.0)).exp();
        if pmf == 0.0 && k > lam {
            break;
        }
        cdf += pmf;
    }
    k
}

/// Observations of one distribution: `(n, d)` rows; categorical codes with -1 as NaN.
fn observations(x: &Bound<PyAny>, e: EmissionRef<'_>) -> PyResult<(usize, Vec<f64>)> {
    let d = e.dim();
    let (n, dd, mut v) = matrix(x, "x")?;
    let (n, dd) = if dd == 1 && d > 1 && n == d {
        (1, d)
    } else {
        (n, dd)
    };
    if dd != d {
        return Err(invalid(format!("x must have {d} channels, found {dd}")));
    }
    if matches!(e, EmissionRef::Categorical(_)) {
        for x in &mut v {
            if *x == -1.0 {
                *x = f64::NAN;
            }
        }
    }
    Ok((n, v))
}

fn log_density<'py>(
    py: Python<'py>,
    e: EmissionRef<'_>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (n, v) = observations(x, e)?;
    let d = e.dim();
    let out = py.detach(|| {
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        match e {
            EmissionRef::Categorical(c) => {
                let lp: Vec<f64> = c.probabilities.iter().map(|p| p.ln()).collect();
                for &val in &v {
                    let ld = if val.is_nan() {
                        0.0
                    } else if val >= 0.0 && val.fract() == 0.0 && (val as usize) < lp.len() {
                        lp[val as usize]
                    } else {
                        f64::NEG_INFINITY
                    };
                    out.push(ld);
                }
            }
            EmissionRef::Gaussian(g) => {
                let prepared = PreparedGaussRef::new(g);
                let mut scratch = GaussScratch::default();
                for row in v.chunks_exact(d) {
                    out.push(prepared.log_density(row, &mut scratch));
                }
            }
            EmissionRef::Poisson(p) => {
                let rate_floor: Vec<f64> = p.rate.iter().map(|&r| r.max(1e-300)).collect();
                let ln_rate: Vec<f64> = rate_floor.iter().map(|&lam| lam.ln()).collect();
                for row in v.chunks_exact(d) {
                    let mut s = 0.0;
                    for (c, &val) in row.iter().enumerate() {
                        if val.is_nan() {
                            continue;
                        }
                        if val < 0.0 || val.fract() != 0.0 {
                            s = f64::NEG_INFINITY;
                            break;
                        }
                        s += val.mul_add(ln_rate[c], -rate_floor[c]) - ln_gamma(val + 1.0);
                    }
                    out.push(s);
                }
            }
            EmissionRef::Mixture(m) => {
                let log_weights: Vec<f64> = m.weights.iter().map(|w| w.ln()).collect();
                let components: Vec<PreparedGaussRef<'_>> =
                    m.components.iter().map(PreparedGaussRef::new).collect();
                let mut scratches: Vec<GaussScratch> = (0..components.len())
                    .map(|_| GaussScratch::default())
                    .collect();
                let mut terms = Vec::with_capacity(components.len());
                for row in v.chunks_exact(d) {
                    if row.iter().all(|v| v.is_nan()) {
                        out.push(0.0);
                        continue;
                    }
                    terms.clear();
                    for ((lw, comp), sc) in log_weights.iter().zip(&components).zip(&mut scratches)
                    {
                        terms.push(*lw + comp.log_density(row, sc));
                    }
                    out.push(logsumexp_no_nan(&terms));
                }
            }
        }
        out
    });
    Ok(vec1(py, out))
}

fn sample<'py>(
    py: Python<'py>,
    e: EmissionRef<'_>,
    n: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let d = e.dim();
    let categorical = matches!(e, EmissionRef::Categorical(_));
    let need = (n as u64).checked_mul(d as u64 * 8 * (1 + categorical as u64));
    transiograms_core::memory::check(need.unwrap_or(u64::MAX), None, "samples").map_err(to_rust)?;
    if let EmissionRef::Categorical(c) = e {
        let out = py.detach(|| {
            let mut s = Stream::new(seed, &[tag::SAMPLE, 0]);
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(s.categorical(&c.probabilities) as i64);
            }
            out
        });
        return Ok(PyArray1::from_vec(py, out).into_any());
    }
    let v = py.detach(|| {
        let mut s = Stream::new(seed, &[tag::SAMPLE, 0]);
        let mut v: Vec<f64> = Vec::with_capacity(n * d);
        match e {
            EmissionRef::Categorical(_) => unreachable!(),
            EmissionRef::Gaussian(g) => {
                let sampler = PreparedGaussSamplerRef::new(g);
                let mut z_buf = Vec::new();
                for _ in 0..n {
                    sampler.sample_into(&mut s, &mut v, &mut z_buf);
                }
            }
            EmissionRef::Poisson(p) => {
                for _ in 0..n {
                    for &lam in &p.rate {
                        v.push(sample_poisson(lam, &mut s));
                    }
                }
            }
            EmissionRef::Mixture(m) => {
                let samplers: Vec<PreparedGaussSamplerRef<'_>> = m
                    .components
                    .iter()
                    .map(PreparedGaussSamplerRef::new)
                    .collect();
                let mut z_buf = Vec::new();
                for _ in 0..n {
                    let comp = s.categorical(&m.weights);
                    samplers[comp].sample_into(&mut s, &mut v, &mut z_buf);
                }
            }
        }
        v
    });
    Ok(vec1(py, v).reshape([n, d])?.into_any())
}

macro_rules! emission_class {
    ($ty:ident, $inner:ty, $variant:ident, $name:literal, { $($own:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($own)*

            /// Whether the parameters stay fixed while fitting.
            #[getter]
            fn frozen(&self) -> bool {
                self.0.frozen
            }

            /// Log density or log probability of each observation.
            ///
            /// Parameters
            /// ----------
            /// x : array_like
            ///     ``(n, d)`` rows, or ``(n,)`` when ``d = 1``; -1 or NaN marks missing values.
            ///
            /// Returns
            /// -------
            /// numpy.ndarray
            ///     ``(n,)`` log values.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When ``x`` has the wrong number of channels or invalid values.
            fn log_density<'py>(
                &self,
                py: Python<'py>,
                x: &Bound<'py, PyAny>,
            ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                log_density(py, EmissionRef::$variant(&self.0), x)
            }

            /// Seeded draws from this distribution.
            ///
            /// Parameters
            /// ----------
            /// n : int
            ///     Number of draws.
            /// seed : int
            ///     Seed in ``0..2**64-1``; equal seeds give equal draws.
            ///
            /// Returns
            /// -------
            /// numpy.ndarray
            ///     ``(n, d)`` draws, or int64 ``(n,)`` codes for ``Categorical``.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When ``seed`` is out of range.
            #[pyo3(signature = (n, *, seed=0))]
            fn sample<'py>(&self, py: Python<'py>, n: usize, seed: i128) -> PyResult<Bound<'py, PyAny>> {
                let seed = crate::args::seed(seed)?;
                sample(py, EmissionRef::$variant(&self.0), n, seed)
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
            ///     When ``text`` is not valid JSON of this class or describes an invalid object.
            #[staticmethod]
            fn from_json(text: &str) -> PyResult<Self> {
                let inner: $inner = unjson(text, $name)?;
                checked(Emission::$variant(inner.clone()))?;
                Ok(Self(inner))
            }
        }
    };
}

/// Categorical emission over symbols ``0..m-1``.
///
/// Parameters
/// ----------
/// probabilities : array_like
///     Probability of each symbol, summing to 1.
/// pseudocount : float
///     Added to every symbol count in the M-step.
/// frozen : bool
///     Keep the parameters fixed while fitting.
///
/// Raises
/// ------
/// InvalidInput
///     When the probabilities are negative or do not sum to 1, or ``pseudocount`` is negative.
///
/// Examples
/// --------
/// >>> c = tg.Categorical([0.7, 0.2, 0.1])
/// >>> np.round(c.log_density([0, 2, -1]), 4)
/// array([-0.3567, -2.3026,  0.    ])
/// >>> c.sample(5, seed=1).shape
/// (5,)
/// >>> tg.Categorical.from_json(c.to_json()) == c
/// True
#[pyclass(
    module = "transiograms",
    name = "Categorical",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyCategorical(pub Categorical);

emission_class!(PyCategorical, Categorical, Categorical, "Categorical", {
    #[new]
    #[pyo3(signature = (probabilities, *, pseudocount=0.0, frozen=false))]
    fn new(probabilities: &Bound<PyAny>, pseudocount: f64, frozen: bool) -> PyResult<Self> {
        let c = Categorical {
            probabilities: floats(probabilities, "probabilities")?,
            pseudocount,
            frozen,
        };
        checked(Emission::Categorical(c.clone()))?;
        Ok(Self(c))
    }
    /// ``(m,)`` probability of each symbol.
    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec1(py, self.0.probabilities.clone())
    }
    /// Count added to every symbol or duration count in the M-step.
    #[getter]
    fn pseudocount(&self) -> f64 {
        self.0.pseudocount
    }
    fn __repr__(&self) -> String {
        format!("Categorical(probabilities={:?})", self.0.probabilities)
    }
});

/// Gaussian emission.
///
/// Parameters
/// ----------
/// mean : array_like
///     ``(d,)`` mean.
/// covariance : array_like or float
///     ``(d, d)`` for "full", ``(d,)`` for "diag", a scalar for "spherical".
/// covariance_type : {"full", "diag", "spherical"}
/// frozen : bool
///     Keep the parameters fixed while fitting.
///
/// Raises
/// ------
/// InvalidInput
///     When the covariance has the wrong shape for ``covariance_type`` or is not positive
///     definite.
///
/// Examples
/// --------
/// >>> g = tg.Gaussian([0.0, 1.0], [1.0, 4.0], covariance_type="diag")
/// >>> np.round(g.log_density([[0.0, 1.0], [1.0, np.nan]]), 4)
/// array([-2.531 , -1.4189])
/// >>> g.sample(4, seed=1).shape
/// (4, 2)
/// >>> tg.Gaussian.from_json(g.to_json()) == g
/// True
#[pyclass(module = "transiograms", name = "Gaussian", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyGaussian(pub Gaussian);

emission_class!(PyGaussian, Gaussian, Gaussian, "Gaussian", {
    #[new]
    #[pyo3(signature = (mean, covariance, *, covariance_type="full", frozen=false))]
    fn new(
        mean: &Bound<PyAny>,
        covariance: &Bound<PyAny>,
        covariance_type: &str,
        frozen: bool,
    ) -> PyResult<Self> {
        let g = gaussian(
            floats(mean, "mean")?,
            covariance,
            self::covariance_type(covariance_type)?,
            frozen,
        )?;
        checked(Emission::Gaussian(g.clone()))?;
        Ok(Self(g))
    }
    /// ``(d,)`` mean.
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec1(py, self.0.mean.clone())
    }
    /// As constructed: ``(d, d)``, ``(d,)`` or a float.
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        covariance_py(py, &self.0)
    }
    /// "full", "diag" or "spherical".
    #[getter]
    fn covariance_type(&self) -> &'static str {
        covariance_name(self.0.covariance_type)
    }
    fn __repr__(&self) -> String {
        format!(
            "Gaussian(mean={:?}, covariance_type={:?})",
            self.0.mean,
            self.covariance_type()
        )
    }
});

/// Poisson emission with independent channels.
///
/// Parameters
/// ----------
/// rate : array_like
///     ``(d,)`` rates.
/// frozen : bool
///     Keep the parameters fixed while fitting.
///
/// Raises
/// ------
/// InvalidInput
///     When a rate is negative or not finite.
///
/// Examples
/// --------
/// >>> p = tg.Poisson([2.0, 0.5])
/// >>> np.round(p.log_density([[2, 0], [0, 1]]), 4)
/// array([-1.8069, -3.1931])
/// >>> p.sample(3, seed=1).shape
/// (3, 2)
/// >>> tg.Poisson.from_json(p.to_json()) == p
/// True
#[pyclass(module = "transiograms", name = "Poisson", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyPoisson(pub Poisson);

emission_class!(PyPoisson, Poisson, Poisson, "Poisson", {
    #[new]
    #[pyo3(signature = (rate, *, frozen=false))]
    fn new(rate: &Bound<PyAny>, frozen: bool) -> PyResult<Self> {
        let (rate, _) = scalar_or_floats(rate, "rate")?;
        let p = Poisson { rate, frozen };
        checked(Emission::Poisson(p.clone()))?;
        Ok(Self(p))
    }
    /// ``(d,)`` rate of each channel.
    #[getter]
    fn rate<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec1(py, self.0.rate.clone())
    }
    fn __repr__(&self) -> String {
        format!("Poisson(rate={:?})", self.0.rate)
    }
});

/// Mixture of Gaussians sharing one covariance type.
///
/// Parameters
/// ----------
/// weights : array_like
///     ``(m,)`` component weights summing to 1.
/// means : array_like
///     ``(m, d)`` component means.
/// covariances : array_like
///     ``(m, d, d)`` for "full", ``(m, d)`` for "diag", ``(m,)`` for "spherical".
/// covariance_type : {"full", "diag", "spherical"}
/// frozen : bool
///     Keep the parameters fixed while fitting.
///
/// Raises
/// ------
/// InvalidInput
///     When the weights do not sum to 1, the shapes disagree or a covariance is not positive
///     definite.
///
/// Examples
/// --------
/// >>> m = tg.GaussianMixture([0.5, 0.5], [[0.0], [4.0]], [1.0, 1.0], covariance_type="spherical")
/// >>> np.round(m.log_density([0.0, 2.0]), 4)
/// array([-1.6118, -2.9189])
/// >>> m.sample(3, seed=1).shape
/// (3, 1)
/// >>> tg.GaussianMixture.from_json(m.to_json()) == m
/// True
#[pyclass(
    module = "transiograms",
    name = "GaussianMixture",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyGaussianMixture(pub GaussianMixture);

emission_class!(
    PyGaussianMixture,
    GaussianMixture,
    Mixture,
    "GaussianMixture",
    {
        #[new]
        #[pyo3(signature = (weights, means, covariances, *, covariance_type="full", frozen=false))]
        fn new(
            weights: &Bound<PyAny>,
            means: &Bound<PyAny>,
            covariances: &Bound<PyAny>,
            covariance_type: &str,
            frozen: bool,
        ) -> PyResult<Self> {
            let ct = self::covariance_type(covariance_type)?;
            let weights = floats(weights, "weights")?;
            let (m, d, mu) = matrix(means, "means")?;
            let covs = means
                .py()
                .import("numpy")?
                .call_method1("asarray", (covariances, "float64"))?;
            let n_cov: usize = covs.len()?;
            if n_cov != m {
                return Err(invalid(format!(
                    "give {m} covariances, one per mean, not {n_cov}"
                )));
            }
            let components = (0..m)
                .map(|i| {
                    gaussian(
                        mu[i * d..(i + 1) * d].to_vec(),
                        &covs.get_item(i)?,
                        ct,
                        false,
                    )
                })
                .collect::<PyResult<Vec<_>>>()?;
            let g = GaussianMixture {
                weights,
                components,
                frozen,
            };
            checked(Emission::Mixture(g.clone()))?;
            Ok(Self(g))
        }
        /// ``(m,)`` component weights.
        #[getter]
        fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            vec1(py, self.0.weights.clone())
        }
        /// ``(m, d)``.
        #[getter]
        fn means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
            let c = &self.0.components;
            let d = c.first().map_or(0, |g| g.mean.len());
            mat2(py, &Mat::from_fn(c.len(), d, |i, j| c[i].mean[j]))
        }
        /// One covariance per component, in the constructed form.
        #[getter]
        fn covariances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            let items: Vec<Bound<PyAny>> = self
                .0
                .components
                .iter()
                .map(|g| covariance_py(py, g))
                .collect();
            py.import("numpy")?.call_method1("array", (items,))
        }
        /// "full", "diag" or "spherical".
        #[getter]
        fn covariance_type(&self) -> &'static str {
            covariance_name(
                self.0
                    .components
                    .first()
                    .map_or(CovarianceType::Full, |g| g.covariance_type),
            )
        }
        fn __repr__(&self) -> String {
            format!("GaussianMixture(n_components={})", self.0.components.len())
        }
    }
);

pub(crate) fn emission_of(obj: &Bound<PyAny>) -> PyResult<Emission> {
    obj.cast::<PyCategorical>()
        .map(|c| Emission::Categorical(c.get().0.clone()))
        .or_else(|_| {
            obj.cast::<PyGaussian>()
                .map(|g| Emission::Gaussian(g.get().0.clone()))
        })
        .or_else(|_| {
            obj.cast::<PyPoisson>()
                .map(|p| Emission::Poisson(p.get().0.clone()))
        })
        .or_else(|_| {
            obj.cast::<PyGaussianMixture>()
                .map(|m| Emission::Mixture(m.get().0.clone()))
        })
        .map_err(|_| {
            invalid(
                "distributions must be Categorical, Gaussian, Poisson or GaussianMixture objects",
            )
        })
}

pub(crate) fn emission_py(py: Python, e: &Emission) -> PyResult<Py<PyAny>> {
    Ok(match e {
        Emission::Categorical(c) => Py::new(py, PyCategorical(c.clone()))?.into_any(),
        Emission::Gaussian(g) => Py::new(py, PyGaussian(g.clone()))?.into_any(),
        Emission::Poisson(p) => Py::new(py, PyPoisson(p.clone()))?.into_any(),
        Emission::Mixture(m) => Py::new(py, PyGaussianMixture(m.clone()))?.into_any(),
    })
}

/// `n_states` and the given emissions from `distributions` (an int or a sequence of objects).
pub(crate) fn distributions(obj: &Bound<PyAny>) -> PyResult<(usize, Option<Vec<Emission>>)> {
    if let Ok(k) = obj.extract::<usize>() {
        if k == 0 {
            return Err(invalid("give at least one state"));
        }
        return Ok((k, None));
    }
    let e: Vec<Emission> = obj
        .try_iter()
        .map_err(|_| invalid("distributions must be an int or a sequence of distributions"))?
        .map(|item| emission_of(&item?))
        .collect::<PyResult<_>>()?;
    if e.is_empty() {
        return Err(invalid("give at least one distribution"));
    }
    Ok((e.len(), Some(e)))
}

pub(crate) fn extract_start_transition(
    start: Option<&Bound<PyAny>>,
    transition: Option<&Bound<PyAny>>,
) -> PyResult<(Option<Vec<f64>>, Option<Mat>)> {
    Ok((
        opt_floats(start, "start")?,
        opt_mat(transition, "transition")?,
    ))
}

// ---------------------------------------------------------------- shared sequence plumbing

/// Model-independent settings shared by the HMM and HSMM classes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Common {
    pub n_states: usize,
    pub emission: String,
    pub covariance_type: CovarianceType,
    pub n_symbols: Option<usize>,
    pub n_mix: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub n_init: usize,
    pub seed: u64,
    pub params: String,
    pub init_params: Option<String>,
    pub start_prior: f64,
    pub transition_prior: f64,
    pub covariance_prior: f64,
    pub pseudocount: f64,
    pub direction: Direction,
    pub ordering: String,
}

impl Common {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        n_states: usize,
        emissions: Option<&[Emission]>,
        emission: &str,
        covariance_type: &str,
        n_symbols: Option<usize>,
        n_mix: usize,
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
        let seed = crate::args::seed(seed)?;
        let emission = match emissions {
            Some(e) => match e[0] {
                Emission::Categorical(_) => "categorical".to_string(),
                Emission::Gaussian(_) => "gaussian".to_string(),
                Emission::Poisson(_) => "poisson".to_string(),
                Emission::Mixture(_) => "mixture".to_string(),
            },
            None => emission_name(emission)?,
        };
        let common = Self {
            n_states,
            emission,
            covariance_type: self::covariance_type(covariance_type)?,
            n_symbols,
            n_mix,
            max_iter,
            tol,
            n_init,
            seed,
            params: params.to_string(),
            init_params,
            start_prior,
            transition_prior,
            covariance_prior,
            pseudocount,
            direction: self::direction(direction)?,
            ordering: ordering.to_string(),
        };
        common.ordering()?;
        Params::parse(params).map_err(to_rust)?;
        if let Some(p) = &common.init_params {
            Params::parse(p).map_err(to_rust)?;
        }
        Ok(common)
    }

    pub fn categorical(&self) -> bool {
        self.emission == "categorical"
    }

    pub fn priors(&self) -> Priors {
        Priors {
            start: self.start_prior,
            transition: self.transition_prior,
            covariance: self.covariance_prior,
        }
    }

    pub fn ordering(&self) -> PyResult<Ordering> {
        parse_enum(
            &self.ordering,
            "ordering",
            &[
                ("none", Ordering::None),
                ("mean", Ordering::Mean),
                ("occupancy", Ordering::Occupancy),
            ],
        )
    }

    /// `init_params`, or every letter of `all` minus those of the parts given explicitly.
    pub fn init_letters(&self, all: &str, given: &[(char, bool)]) -> String {
        match &self.init_params {
            Some(p) => p.clone(),
            None => all
                .chars()
                .filter(|c| !given.iter().any(|(g, yes)| g == c && *yes))
                .collect(),
        }
    }

    pub fn family(&self, given: Option<&[Emission]>, data: &[Sequence]) -> PyResult<Family> {
        if let Some(e) = given.and_then(|e| e.first()) {
            return Ok(match e {
                Emission::Categorical(c) => Family::Categorical {
                    n_symbols: c.probabilities.len(),
                },
                Emission::Gaussian(g) => Family::Gaussian {
                    covariance_type: g.covariance_type,
                },
                Emission::Poisson(_) => Family::Poisson,
                Emission::Mixture(m) => Family::Mixture {
                    n_mix: m.components.len(),
                    covariance_type: m.components[0].covariance_type,
                },
            });
        }
        let ct = self.covariance_type;
        match self.emission.as_str() {
            "gaussian" => Ok(Family::Gaussian {
                covariance_type: ct,
            }),
            "poisson" => Ok(Family::Poisson),
            "mixture" => Ok(Family::Mixture {
                n_mix: self.n_mix,
                covariance_type: ct,
            }),
            _ => {
                let seen = data
                    .iter()
                    .flat_map(|s| &s.x)
                    .filter(|x| !x.is_nan())
                    .fold(0.0f64, |m, &x| m.max(x + 1.0)) as usize;
                Ok(Family::Categorical {
                    n_symbols: self.n_symbols.unwrap_or(seen.max(1)),
                })
            }
        }
    }

    pub fn fit_options(&self, init_letters: &str) -> PyResult<FitOptions> {
        Ok(FitOptions {
            max_iter: self.max_iter,
            tol: self.tol,
            n_init: self.n_init,
            seed: self.seed,
            params: Params::parse(&self.params).map_err(to_rust)?,
            init_params: Params::parse(init_letters).map_err(to_rust)?,
            priors: self.priors(),
            implementation: Implementation::Log,
            ordering: self.ordering()?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fit_input<'py>(
        &self,
        emissions: Option<&[Emission]>,
        sequences: &Bound<'py, PyAny>,
        holes: Option<&Bound<'py, PyAny>>,
        labels: Option<&Bound<'py, PyAny>>,
        allowed: Option<&Bound<'py, PyAny>>,
        data: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Input, Family)> {
        let d = emissions.map(|e| e[0].dim());
        let inp = input(
            sequences,
            holes,
            labels,
            allowed,
            data,
            self.direction,
            d,
            self.n_states,
            self.categorical(),
        )?;
        let family = self.family(emissions, &inp.seqs)?;
        Ok((inp, family))
    }
}

fn emission_name(s: &str) -> PyResult<String> {
    parse_enum(
        s,
        "emission",
        &[
            ("gaussian", "gaussian"),
            ("categorical", "categorical"),
            ("poisson", "poisson"),
            ("mixture", "mixture"),
        ],
    )
    .map(str::to_string)
}

/// Sequences, their row map and the clamps from `labels` and `allowed`.
pub(crate) struct Input {
    pub seqs: Vec<Sequence>,
    pub map: RowMap,
    pub clamps: Option<Vec<Clamp>>,
}

impl Input {
    pub fn clamp(&self, i: usize) -> Option<&Clamp> {
        self.clamps.as_ref().map(|c| &c[i])
    }
}

/// Per-hole arrays (when `sequences` was a list) are concatenated to match row numbers.
fn per_row<'py>(obj: &Bound<'py, PyAny>, listed: bool) -> PyResult<Bound<'py, PyAny>> {
    if listed && (obj.cast::<PyList>().is_ok() || obj.cast::<PyTuple>().is_ok()) {
        return obj
            .py()
            .import("numpy")?
            .call_method1("concatenate", (obj,));
    }
    Ok(obj.clone())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn input<'py>(
    sequences_: &Bound<'py, PyAny>,
    holes: Option<&Bound<'py, PyAny>>,
    labels: Option<&Bound<'py, PyAny>>,
    allowed: Option<&Bound<'py, PyAny>>,
    data: Option<&Bound<'py, PyAny>>,
    direction: Direction,
    d_expected: Option<usize>,
    k: usize,
    categorical: bool,
) -> PyResult<Input> {
    let (mut seqs, map, proto_cols) =
        sequences_with_proto(sequences_, holes, data, direction, d_expected)?;
    if categorical {
        for s in &mut seqs {
            for x in &mut s.x {
                if *x == -1.0 {
                    *x = f64::NAN;
                }
            }
        }
    }
    let n = map.n_rows;
    let listed = map.list.is_some();
    let effective_data = proto_cols.as_ref().map(|c| c.as_any()).or(data);
    let labels = opt_map(labels, |o| {
        floats(
            &per_row(&column(effective_data, o, "labels")?, listed)?,
            "labels",
        )
    })?;
    if let Some(l) = &labels {
        if l.len() != n {
            return Err(invalid(format!(
                "labels has {} values for {n} rows",
                l.len()
            )));
        }
        if let Some(r) = l.iter().position(|&v| {
            !(v.is_nan() || v == -1.0 || (v >= 0.0 && v.fract() == 0.0 && v < k as f64))
        }) {
            return Err(invalid(format!(
                "labels must be states in 0..{k} or -1, found {} at row {r}",
                l[r]
            )));
        }
    }
    let allowed = opt_map(allowed, |o| -> PyResult<Vec<bool>> {
        let a = per_row(&column(effective_data, o, "allowed")?, listed)?;
        if let Ok(arr) = a.extract::<PyReadonlyArray2<bool>>() {
            let view = arr.as_array();
            let (r, c) = view.dim();
            if (r, c) != (n, k) {
                return Err(invalid(format!(
                    "allowed must have shape ({n}, {k}), not [{r}, {c}]"
                )));
            }
            return Ok(match arr.as_slice() {
                Ok(s) => s.to_vec(),
                Err(_) => view.iter().copied().collect(),
            });
        }
        let a = o
            .py()
            .import("numpy")?
            .call_method1("asarray", (a, "bool"))?;
        let shape: Vec<usize> = a.getattr("shape")?.extract()?;
        if shape != [n, k] {
            return Err(invalid(format!(
                "allowed must have shape ({n}, {k}), not {shape:?}"
            )));
        }
        let arr: PyReadonlyArray2<bool> = a.extract()?;
        Ok(match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        })
    })?;
    let clamps = (labels.is_some() || allowed.is_some()).then(|| {
        map.rows
            .iter()
            .map(|rows| Clamp {
                k,
                allowed: rows
                    .iter()
                    .flat_map(|&r| {
                        let lab = labels.as_ref().map(|l| l[r]).filter(|v| *v >= 0.0);
                        let allowed = &allowed;
                        (0..k).map(move |j| {
                            lab.is_none_or(|v| v as usize == j)
                                && allowed.as_ref().is_none_or(|a| a[r * k + j])
                        })
                    })
                    .collect(),
            })
            .collect()
    });
    Ok(Input { seqs, map, clamps })
}

/// Wraps an already-scattered row-order flat buffer into one array or a list of arrays.
fn flat_to_rows_out<'py, T: numpy::Element + Copy>(
    py: Python<'py>,
    map: &RowMap,
    out: Vec<T>,
    width: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = |n: usize| if width == 1 { vec![n] } else { vec![n, width] };
    match &map.list {
        None => Ok(PyArray1::from_vec(py, out)
            .reshape(shape(map.n_rows))?
            .into_any()),
        Some(lengths) => {
            let mut items = Vec::with_capacity(lengths.len());
            let mut at = 0;
            for &len in lengths {
                let piece = out[at * width..(at + len) * width].to_vec();
                items.push(
                    PyArray1::from_vec(py, piece)
                        .reshape(shape(len))?
                        .into_any(),
                );
                at += len;
            }
            Ok(PyList::new(py, items)?.into_any())
        }
    }
}

/// Keeps the error class and names the sequence instead of the engine's index 0.
pub(crate) fn at(i: usize, e: Error) -> PyErr {
    let name = |m: String| {
        if m.contains("sequence 0") {
            m.replacen("sequence 0", &format!("sequence {i}"), 1)
        } else {
            format!("sequence {i}: {m}")
        }
    };
    match e {
        Error::InvalidInput(m) => invalid(name(m)),
        Error::Convergence(m) => convergence(name(m)),
    }
}

/// What the HMM and HSMM classes share once a model exists.
pub(crate) trait Engine: Sync {
    fn k(&self) -> usize;
    fn emissions(&self) -> &[Emission];
    fn log_likelihood(&self, seq: &Sequence) -> VResult<f64>;
    /// `(gamma, entropy, log_likelihood)`.
    fn posterior(&self, seq: &Sequence, clamp: Option<&Clamp>) -> VResult<(Mat, f64, f64)>;
    fn viterbi(&self, seq: &Sequence, clamp: Option<&Clamp>) -> VResult<(Vec<u32>, f64)>;
    fn decode(&self, seq: &Sequence, clamp: Option<&Clamp>, algorithm: &str) -> VResult<Vec<u32>>;
    fn sample_posterior(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        n: usize,
        seed: u64,
        index: u64,
    ) -> VResult<Vec<Vec<u32>>>;
    fn sample(&self, lengths: &[usize], seed: u64) -> Vec<(Vec<u32>, Sequence)>;
    fn n_params(&self, params: Params) -> usize;
}

pub(crate) fn each<T: Send>(
    inp: &Input,
    f: impl Fn(usize, &Sequence, Option<&Clamp>) -> VResult<T> + Sync,
) -> PyResult<Vec<T>> {
    let results: Vec<VResult<T>> = (0..inp.seqs.len())
        .into_par_iter()
        .map(|i| f(i, &inp.seqs[i], inp.clamp(i)))
        .collect();
    results
        .into_iter()
        .enumerate()
        .map(|(i, r)| r.map_err(|e| at(i, e)))
        .collect()
}

pub(crate) fn score_samples_of(py: Python, e: &impl Engine, inp: &Input) -> PyResult<Vec<f64>> {
    py.detach(|| each(inp, |_, s, _| e.log_likelihood(s)))
}

pub(crate) fn criteria(
    py: Python,
    e: &impl Engine,
    inp: &Input,
    params: &str,
) -> PyResult<(f64, usize, usize, f64)> {
    let params = Params::parse(params).map_err(to_rust)?;
    let res = py.detach(|| each(inp, |_, s, _| e.posterior(s, None)))?;
    let ll = res.iter().map(|r| r.2).sum();
    let entropy = res.iter().map(|r| r.1).sum();
    Ok((ll, e.n_params(params), n_observed(&inp.seqs), entropy))
}

pub(crate) fn predict_of<'py>(
    py: Python<'py>,
    e: &impl Engine,
    inp: &Input,
    algorithm: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let out = py.detach(|| -> PyResult<Vec<i64>> {
        let paths = each(inp, |_, s, c| e.decode(s, c, algorithm))?;
        let mut out = vec![-1i64; inp.map.n_rows];
        for (rows, path) in inp.map.rows.iter().zip(&paths) {
            for (&r, &v) in rows.iter().zip(path) {
                out[r] = v as i64;
            }
        }
        Ok(out)
    })?;
    flat_to_rows_out(py, &inp.map, out, 1)
}

pub(crate) fn proba_of<'py>(
    py: Python<'py>,
    e: &impl Engine,
    inp: &Input,
) -> PyResult<Bound<'py, PyAny>> {
    let k = e.k();
    let out = py.detach(|| -> PyResult<Vec<f64>> {
        let gs = each(inp, |_, s, c| e.posterior(s, c))?;
        let mut out = vec![f64::NAN; inp.map.n_rows * k];
        for (rows, (g, _, _)) in inp.map.rows.iter().zip(&gs) {
            let tn = g.nrows();
            let col = g.as_slice();
            for j in 0..k {
                let col_j = &col[j * tn..(j + 1) * tn];
                for (t, &r) in rows.iter().enumerate() {
                    out[r * k + j] = col_j[t];
                }
            }
        }
        Ok(out)
    })?;
    flat_to_rows_out(py, &inp.map, out, k)
}

pub(crate) fn viterbi_of<'py>(
    py: Python<'py>,
    e: &impl Engine,
    inp: &Input,
) -> PyResult<Bound<'py, PyTuple>> {
    let (out, lp) = py.detach(|| -> PyResult<(Vec<i64>, Vec<f64>)> {
        let res = each(inp, |_, s, c| e.viterbi(s, c))?;
        let mut out = vec![-1i64; inp.map.n_rows];
        let mut lp = Vec::with_capacity(res.len());
        for (rows, (path, score)) in inp.map.rows.iter().zip(&res) {
            for (&r, &v) in rows.iter().zip(path) {
                out[r] = v as i64;
            }
            lp.push(*score);
        }
        Ok((out, lp))
    })?;
    PyTuple::new(
        py,
        [
            flat_to_rows_out(py, &inp.map, out, 1)?,
            vec1(py, lp).into_any(),
        ],
    )
}

pub(crate) fn sample_posterior_of<'py>(
    py: Python<'py>,
    e: &impl Engine,
    inp: &Input,
    n: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let rows = inp.map.n_rows;
    let need = (n as u64).checked_mul(rows as u64 * 8);
    transiograms_core::memory::check(need.unwrap_or(u64::MAX), None, "posterior samples")
        .map_err(to_rust)?;
    let out = py.detach(|| -> PyResult<Vec<i64>> {
        let draws = each(inp, |i, s, c| e.sample_posterior(s, c, n, seed, i as u64))?;
        let mut out = vec![-1i64; n * rows];
        for (map_rows, paths) in inp.map.rows.iter().zip(&draws) {
            for (d, path) in paths.iter().enumerate() {
                let dst = &mut out[d * rows..(d + 1) * rows];
                for (&r, &v) in map_rows.iter().zip(path) {
                    dst[r] = v as i64;
                }
            }
        }
        Ok(out)
    })?;
    Ok(PyArray1::from_vec(py, out).reshape([n, rows])?.into_any())
}

pub(crate) fn sample_of<'py>(
    py: Python<'py>,
    e: &impl Engine,
    lengths: &Bound<'py, PyAny>,
    seed: u64,
    direction: Direction,
) -> PyResult<Bound<'py, PyTuple>> {
    let lengths: Vec<usize> = match lengths.extract::<usize>() {
        Ok(n) => vec![n],
        Err(_) => lengths
            .extract()
            .map_err(|_| invalid("lengths must be an int or a sequence of ints"))?,
    };
    let d = e.emissions()[0].dim();
    let total: u64 = lengths.iter().map(|&l| l as u64).sum();
    transiograms_core::memory::check(total.saturating_mul(8 * (d as u64 + 1)), None, "samples")
        .map_err(to_rust)?;
    let out = py.detach(|| {
        let mut out = e.sample(&lengths, seed);
        if direction == Direction::Up {
            for (s, x) in &mut out {
                s.reverse();
                reverse_rows_in_place(&mut x.x, d);
            }
        }
        out
    });
    let categorical = matches!(e.emissions()[0], Emission::Categorical(_));
    let mut states = Vec::with_capacity(out.len());
    let mut obs = Vec::with_capacity(out.len());
    for (s, x) in out {
        states.push(vec1_i64(py, s.into_iter().map(|v| v as usize)).into_any());
        obs.push(if categorical {
            vec1_i64(py, x.x.iter().map(|&v| v as usize)).into_any()
        } else {
            vec1(py, x.x).reshape([x.t, d])?.into_any()
        });
    }
    PyTuple::new(
        py,
        [
            PyList::new(py, states)?.into_any(),
            PyList::new(py, obs)?.into_any(),
        ],
    )
}

pub(crate) fn distributions_py<'py>(
    py: Python<'py>,
    e: &[Emission],
) -> PyResult<Bound<'py, PyList>> {
    PyList::new(
        py,
        e.iter()
            .map(|e| emission_py(py, e))
            .collect::<PyResult<Vec<_>>>()?,
    )
}

pub(crate) fn set_pseudocount(emissions: &mut [Emission], pseudocount: f64) {
    for e in emissions {
        if let Emission::Categorical(c) = e {
            c.pseudocount = pseudocount;
        }
    }
}

/// Lightweight valid placeholder emissions carrying `pseudocount`, used when `init_params`
/// re-initialises emissions inside `fit_restarts` so we avoid running `initialize()` twice.
pub(crate) fn dummy_emissions(
    k: usize,
    family: &Family,
    d: usize,
    pseudocount: f64,
) -> Vec<Emission> {
    let template = match *family {
        Family::Categorical { n_symbols } => Emission::Categorical(Categorical {
            probabilities: if n_symbols == 0 {
                vec![]
            } else {
                vec![1.0 / n_symbols as f64; n_symbols]
            },
            pseudocount,
            frozen: false,
        }),
        Family::Gaussian { covariance_type } => Emission::Gaussian(Gaussian {
            mean: vec![0.0; d],
            covariance: Mat::identity(d, d),
            covariance_type,
            frozen: false,
        }),
        Family::Poisson => Emission::Poisson(Poisson {
            rate: vec![1.0; d],
            frozen: false,
        }),
        Family::Mixture {
            n_mix,
            covariance_type,
        } => {
            let comp = Gaussian {
                mean: vec![0.0; d],
                covariance: Mat::identity(d, d),
                covariance_type,
                frozen: false,
            };
            Emission::Mixture(GaussianMixture {
                weights: if n_mix == 0 {
                    vec![]
                } else {
                    vec![1.0 / n_mix as f64; n_mix]
                },
                components: vec![comp; n_mix],
                frozen: false,
            })
        }
    };
    vec![template; k]
}

/// Generates the shared `input` helper and the shared `#[pymethods]` block for both
/// `HiddenMarkovModel` and `HiddenSemiMarkovModel`, including model-specific items in `$own`.
macro_rules! sequence_model_methods {
    (
        $ty:ident,
        $engine:ident,
        $name:literal,
        algorithms: [$($alg:literal),+],
        predict_alg_doc: { $(#[doc = $alg_doc:literal])+ },
        { $($own:tt)* }
    ) => {
        impl $ty {
            pub(crate) fn input<'py>(
                &self,
                sequences: &Bound<'py, PyAny>,
                holes: Option<&Bound<'py, PyAny>>,
                labels: Option<&Bound<'py, PyAny>>,
                allowed: Option<&Bound<'py, PyAny>>,
                data: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<crate::hmm::Input> {
                let d = self
                    .model
                    .as_ref()
                    .map(|m| &m.emissions)
                    .or(self.emissions.as_ref())
                    .map(|e| e[0].dim());
                crate::hmm::input(
                    sequences,
                    holes,
                    labels,
                    allowed,
                    data,
                    self.common.direction,
                    d,
                    self.common.n_states,
                    self.common.categorical(),
                )
            }
        }

        #[::pyo3::pymethods]
        impl $ty {
            $($own)*

            /// Total log-likelihood over holes (unclamped).
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// float
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, data=None))]
            fn score(
                &self,
                py: Python,
                sequences: &Bound<PyAny>,
                holes: Option<&Bound<PyAny>>,
                data: Option<&Bound<PyAny>>,
            ) -> PyResult<f64> {
                let inp = self.input(sequences, holes, None, None, data)?;
                Ok(crate::hmm::score_samples_of(py, &$engine(self.fitted()?), &inp)?
                    .into_iter()
                    .sum())
            }

            /// Log-likelihood of each hole (unclamped).
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// numpy.ndarray
            ///     ``(n_holes,)``.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, data=None))]
            fn score_samples<'py>(
                &self,
                py: Python<'py>,
                sequences: &Bound<'py, PyAny>,
                holes: Option<&Bound<'py, PyAny>>,
                data: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                let inp = self.input(sequences, holes, None, None, data)?;
                let lls = crate::hmm::score_samples_of(py, &$engine(self.fitted()?), &inp)?;
                Ok(crate::args::vec1(py, lls))
            }

            /// Most likely states per row.
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, labels, allowed, data
            ///     As in ``fit``.
            $(#[doc = $alg_doc])+
            ///
            /// Returns
            /// -------
            /// numpy.ndarray or list of numpy.ndarray
            ///     int64 states in input row order.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, the sequences do not match its emissions, or ``algorithm`` is unknown.
            #[pyo3(signature = (sequences, *, holes=None, labels=None, allowed=None, data=None, algorithm="viterbi"))]
            #[allow(clippy::too_many_arguments)]
            fn predict<'py>(
                &self,
                py: Python<'py>,
                sequences: &Bound<'py, PyAny>,
                holes: Option<&Bound<'py, PyAny>>,
                labels: Option<&Bound<'py, PyAny>>,
                allowed: Option<&Bound<'py, PyAny>>,
                data: Option<&Bound<'py, PyAny>>,
                algorithm: &str,
            ) -> PyResult<Bound<'py, PyAny>> {
                crate::args::parse_enum(algorithm, "algorithm", &[$(($alg, ())),+])?;
                let inp = self.input(sequences, holes, labels, allowed, data)?;
                crate::hmm::predict_of(py, &$engine(self.fitted()?), &inp, algorithm)
            }

            /// Posterior state probabilities per row.
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, labels, allowed, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// numpy.ndarray or list of numpy.ndarray
            ///     ``(rows, K)``, rows summing to 1.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, labels=None, allowed=None, data=None))]
            fn predict_proba<'py>(
                &self,
                py: Python<'py>,
                sequences: &Bound<'py, PyAny>,
                holes: Option<&Bound<'py, PyAny>>,
                labels: Option<&Bound<'py, PyAny>>,
                allowed: Option<&Bound<'py, PyAny>>,
                data: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let inp = self.input(sequences, holes, labels, allowed, data)?;
                crate::hmm::proba_of(py, &$engine(self.fitted()?), &inp)
            }

            /// Viterbi path per row and its log-probability per hole.
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, labels, allowed, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// paths : numpy.ndarray or list of numpy.ndarray
            ///     int64 states in input row order.
            /// log_probability : numpy.ndarray
            ///     ``(n_holes,)``.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, labels=None, allowed=None, data=None))]
            fn viterbi<'py>(
                &self,
                py: Python<'py>,
                sequences: &Bound<'py, PyAny>,
                holes: Option<&Bound<'py, PyAny>>,
                labels: Option<&Bound<'py, PyAny>>,
                allowed: Option<&Bound<'py, PyAny>>,
                data: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, ::pyo3::types::PyTuple>> {
                let inp = self.input(sequences, holes, labels, allowed, data)?;
                crate::hmm::viterbi_of(py, &$engine(self.fitted()?), &inp)
            }

            /// Seeded state paths and observations, one per length, rows top-down.
            ///
            /// Parameters
            /// ----------
            /// lengths : int or sequence of int
            ///     Rows of each sampled hole.
            /// seed : int
            ///     Seed in ``0..2**64-1``.
            ///
            /// Returns
            /// -------
            /// tuple of (list of numpy.ndarray, list of numpy.ndarray)
            ///     States (int64) and observations (``(t, d)``; int64 ``(t,)`` codes when categorical).
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted or ``seed`` is out of range.
            #[pyo3(signature = (lengths, *, seed=0))]
            fn sample<'py>(
                &self,
                py: Python<'py>,
                lengths: &Bound<'py, PyAny>,
                seed: i128,
            ) -> PyResult<Bound<'py, ::pyo3::types::PyTuple>> {
                let seed = crate::args::seed(seed)?;
                crate::hmm::sample_of(
                    py,
                    &$engine(self.fitted()?),
                    lengths,
                    seed,
                    self.common.direction,
                )
            }

            /// Seeded state paths drawn from the posterior.
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, labels, allowed, data
            ///     As in ``fit``.
            /// n : int
            ///     Number of paths.
            /// seed : int
            ///     Seed in ``0..2**64-1``.
            ///
            /// Returns
            /// -------
            /// numpy.ndarray
            ///     int64 ``(n, rows)``.
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, the sequences do not match its emissions, or ``seed`` is out of range.
            #[pyo3(signature = (sequences, *, n=100, seed=0, holes=None, labels=None, allowed=None, data=None))]
            #[allow(clippy::too_many_arguments)]
            fn sample_posterior<'py>(
                &self,
                py: Python<'py>,
                sequences: &Bound<'py, PyAny>,
                n: usize,
                seed: i128,
                holes: Option<&Bound<'py, PyAny>>,
                labels: Option<&Bound<'py, PyAny>>,
                allowed: Option<&Bound<'py, PyAny>>,
                data: Option<&Bound<'py, PyAny>>,
            ) -> PyResult<Bound<'py, PyAny>> {
                let seed = crate::args::seed(seed)?;
                let inp = self.input(sequences, holes, labels, allowed, data)?;
                crate::hmm::sample_posterior_of(py, &$engine(self.fitted()?), &inp, n, seed)
            }

            /// Akaike information criterion (lower is better).
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// float
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, data=None))]
            fn aic(
                &self,
                py: Python,
                sequences: &Bound<PyAny>,
                holes: Option<&Bound<PyAny>>,
                data: Option<&Bound<PyAny>>,
            ) -> PyResult<f64> {
                let inp = self.input(sequences, holes, None, None, data)?;
                let (ll, p, _, _) =
                    crate::hmm::criteria(py, &$engine(self.fitted()?), &inp, &self.common.params)?;
                Ok(::transiograms_hsmm::aic(ll, p))
            }

            /// Bayesian information criterion (lower is better).
            ///
            /// Depth samples are autocorrelated, so BIC tends to favour too many states on dense logs.
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// float
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, data=None))]
            fn bic(
                &self,
                py: Python,
                sequences: &Bound<PyAny>,
                holes: Option<&Bound<PyAny>>,
                data: Option<&Bound<PyAny>>,
            ) -> PyResult<f64> {
                let inp = self.input(sequences, holes, None, None, data)?;
                let (ll, p, n, _) =
                    crate::hmm::criteria(py, &$engine(self.fitted()?), &inp, &self.common.params)?;
                Ok(::transiograms_hsmm::bic(ll, p, n))
            }

            /// Integrated completed likelihood: BIC plus twice the path entropy (lower is better).
            ///
            /// Parameters
            /// ----------
            /// sequences, holes, data
            ///     As in ``fit``.
            ///
            /// Returns
            /// -------
            /// float
            ///
            /// Raises
            /// ------
            /// InvalidInput
            ///     When the model is not fitted, or the sequences do not match its emissions.
            #[pyo3(signature = (sequences, *, holes=None, data=None))]
            fn icl(
                &self,
                py: Python,
                sequences: &Bound<PyAny>,
                holes: Option<&Bound<PyAny>>,
                data: Option<&Bound<PyAny>>,
            ) -> PyResult<f64> {
                let inp = self.input(sequences, holes, None, None, data)?;
                let (ll, p, n, h) =
                    crate::hmm::criteria(py, &$engine(self.fitted()?), &inp, &self.common.params)?;
                Ok(::transiograms_hsmm::icl(ll, p, n, h))
            }

            /// Number of hidden states.
            #[getter]
            fn n_states(&self) -> usize {
                self.common.n_states
            }
            /// ``(n_states,)`` initial state probabilities; InvalidInput before fitting.
            #[getter]
            fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
                Ok(crate::args::vec1(py, self.fitted()?.start.clone()))
            }
            /// ``(n_states, n_states)`` row-stochastic transition matrix; InvalidInput before fitting.
            #[getter]
            fn transition<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, ::numpy::PyArray2<f64>>> {
                Ok(crate::args::mat2(py, &self.fitted()?.transition))
            }
            /// Emission distribution of each state.
            #[getter]
            fn distributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
                crate::hmm::distributions_py(py, &self.fitted()?.emissions)
            }
            /// Objective (log-likelihood plus log prior) after each EM iteration.
            #[getter]
            fn history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
                crate::args::vec1(py, self.history.clone())
            }
            /// Whether the last fit met ``tol`` before ``max_iter``.
            #[getter]
            fn converged(&self) -> bool {
                self.converged
            }
            /// EM iterations of the best start in the last fit.
            #[getter]
            fn n_iter(&self) -> usize {
                self.n_iter
            }

            /// JSON text of this object; ``from_json`` reads it back.
            ///
            /// Returns
            /// -------
            /// str
            fn to_json(&self) -> PyResult<String> {
                crate::core::json(self)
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
            ///     When ``text`` is not valid JSON of this class or describes an invalid model.
            #[staticmethod]
            fn from_json(text: &str) -> PyResult<Self> {
                let m: Self = crate::core::unjson(text, $name)?;
                m.validate_model()?;
                Ok(m)
            }

            fn __repr__(&self) -> String {
                format!(
                    "{}(n_states={}, emission={:?}, fitted={})",
                    $name,
                    self.common.n_states,
                    self.common.emission,
                    self.model.is_some()
                )
            }
        }
    };
}
pub(crate) use sequence_model_methods;

// ---------------------------------------------------------------- HiddenMarkovModel

struct Engined<'a>(&'a Hmm);

impl Engine for Engined<'_> {
    fn k(&self) -> usize {
        self.0.k()
    }
    fn emissions(&self) -> &[Emission] {
        &self.0.emissions
    }
    fn log_likelihood(&self, seq: &Sequence) -> VResult<f64> {
        self.0.log_likelihood(seq, None, Implementation::Log)
    }
    fn posterior(&self, seq: &Sequence, clamp: Option<&Clamp>) -> VResult<(Mat, f64, f64)> {
        let p = self.0.posterior(seq, clamp, Implementation::Log)?;
        Ok((p.gamma, p.entropy, p.log_likelihood))
    }
    fn viterbi(&self, seq: &Sequence, clamp: Option<&Clamp>) -> VResult<(Vec<u32>, f64)> {
        self.0.viterbi(seq, clamp)
    }
    fn decode(&self, seq: &Sequence, clamp: Option<&Clamp>, algorithm: &str) -> VResult<Vec<u32>> {
        let d = match algorithm {
            "map" => Decoder::Map,
            "posterior_viterbi" => Decoder::PosteriorViterbi,
            _ => Decoder::Viterbi,
        };
        self.0.decode(seq, clamp, d)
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

/// Hidden Markov model of a geological state sequence observed through logs or assays.
///
/// Parameters
/// ----------
/// distributions : int or sequence of distributions
///     The number of states, or one emission object per state (``Categorical``, ``Gaussian``,
///     ``Poisson`` or ``GaussianMixture``).
/// start, transition : array_like, optional
///     Start probabilities ``(K,)`` and transition matrix ``(K, K)``.
/// emission : {"gaussian", "categorical", "poisson", "mixture"}
///     Family fitted when ``distributions`` is an int.
/// covariance_type : {"full", "diag", "spherical"}
/// n_symbols : int, optional
///     Categorical symbols; the largest observed code plus 1 by default.
/// n_mix : int
///     Components per state of a mixture.
/// max_iter, tol, n_init, seed
///     Baum-Welch iterations, gain per observed step that stops it, seeded restarts.
/// params, init_params : str
///     Letters of the parts fitted (s start, t transition, e emissions) and initialised; by
///     default ``init_params`` is "ste" minus the parts given.
/// start_prior, transition_prior, covariance_prior : float
///     Dirichlet concentrations (>= 1) and the covariance shrinkage of the MAP M-step.
/// pseudocount : float
///     Categorical emissions: added to symbol counts.
/// direction : {"up", "down"}
///     "up" runs each hole from its deepest row to its shallowest.
/// implementation : {"log", "scaled"}
///     Forward-backward arithmetic used while fitting.
/// ordering : {"none", "mean", "occupancy"}
///     Relabel the fitted states by first-channel mean or by stationary occupancy.
///
/// Raises
/// ------
/// InvalidInput
///     When an option is unknown, the given parts disagree in their number of states, or
///     ``seed`` is out of range.
///
/// Examples
/// --------
/// >>> truth = tg.HiddenMarkovModel(
/// ...     [tg.Gaussian([0.0], 1.0), tg.Gaussian([5.0], 1.0)],
/// ...     start=[0.5, 0.5], transition=[[0.9, 0.1], [0.1, 0.9]])
/// >>> states, logs = truth.sample([200, 200], seed=1)
/// >>> hmm = tg.HiddenMarkovModel(2, ordering="mean", seed=1).fit(logs)
/// >>> hmm.n_states, hmm.converged
/// (2, True)
/// >>> found = np.concatenate(hmm.predict(logs))
/// >>> bool(np.mean(found == np.concatenate(states)) > 0.95)
/// True
/// >>> hmm.predict_proba(logs)[0].shape
/// (200, 2)
/// >>> paths, log_p = hmm.viterbi(logs)
/// >>> len(paths), log_p.shape
/// (2, (2,))
/// >>> hmm.score_samples(logs).shape
/// (2,)
/// >>> bool(hmm.score(logs) < 0 and hmm.aic(logs) < hmm.bic(logs) <= hmm.icl(logs))
/// True
/// >>> hmm.sample_posterior(logs[0], n=3, seed=2).shape
/// (3, 200)
/// >>> tg.HiddenMarkovModel.from_json(hmm.to_json()) == hmm
/// True
#[pyclass(
    module = "transiograms",
    name = "HiddenMarkovModel",
    eq,
    from_py_object
)]
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct PyHiddenMarkovModel {
    common: Common,
    implementation: String,
    start: Option<Vec<f64>>,
    #[serde(with = "transiograms_core::serde_mat::option")]
    transition: Option<Mat>,
    emissions: Option<Vec<Emission>>,
    model: Option<Hmm>,
    history: Vec<f64>,
    converged: bool,
    n_iter: usize,
}

impl PyHiddenMarkovModel {
    pub(crate) fn common(&self) -> &Common {
        &self.common
    }

    pub fn fitted(&self) -> PyResult<&Hmm> {
        self.model.as_ref().ok_or_else(|| {
            invalid("the model is not fitted; call fit or give start, transition and distributions")
        })
    }

    fn validate_model(&self) -> PyResult<()> {
        if let Some(h) = &self.model {
            Hmm::new(h.start.clone(), h.transition.clone(), h.emissions.clone())
                .map_err(to_rust)?;
        }
        Ok(())
    }
}

sequence_model_methods!(
    PyHiddenMarkovModel,
    Engined,
    "HiddenMarkovModel",
    algorithms: ["viterbi", "map", "posterior_viterbi"],
    predict_alg_doc: {
        /// algorithm : {"viterbi", "map", "posterior_viterbi"}
        ///     Best joint path, per-row posterior argmax, or the best path through rows with
        ///     non-zero posterior.
    },
    {
        #[new]
        #[pyo3(signature = (distributions, *, start=None, transition=None, emission="gaussian", covariance_type="diag", n_symbols=None, n_mix=1, max_iter=100, tol=1e-6, n_init=1, seed=0, params="ste", init_params=None, start_prior=1.0, transition_prior=1.0, covariance_prior=1e-6, pseudocount=0.0, direction="up", implementation="log", ordering="none"))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            distributions: &Bound<PyAny>,
            start: Option<&Bound<PyAny>>,
            transition: Option<&Bound<PyAny>>,
            emission: &str,
            covariance_type: &str,
            n_symbols: Option<usize>,
            n_mix: usize,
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
            implementation: &str,
            ordering: &str,
        ) -> PyResult<Self> {
            let (k, emissions) = self::distributions(distributions)?;
            parse_enum(implementation, "implementation", &[("log", ()), ("scaled", ())])?;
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
            let (start, transition) = extract_start_transition(start, transition)?;
            let model = match (&start, &transition, &emissions) {
                (Some(s), Some(t), Some(e)) => {
                    Some(Hmm::new(s.clone(), t.clone(), e.clone()).map_err(to_rust)?)
                }
                _ => None,
            };
            Ok(Self {
                common,
                implementation: implementation.to_string(),
                start,
                transition,
                emissions,
                model,
                history: vec![],
                converged: false,
                n_iter: 0,
            })
        }

        /// Baum-Welch (EM) fit over all holes, with seeded restarts.
        ///
        /// Parameters
        /// ----------
        /// sequences : array_like, list of array_like or str
        ///     One array per hole (rows top-down, ``(t,)`` or ``(t, d)``), or one array with
        ///     ``holes``.
        /// holes : array_like or str, optional
        ///     Per-row hole ids when ``sequences`` is one array.
        /// labels : array_like or str, optional
        ///     Per-row known state, -1 where unknown (logged core intervals).
        /// allowed : array_like, optional
        ///     ``(rows, K)`` booleans: the states each row may take.
        /// data : mapping, optional
        ///     Strings above name its columns.
        ///
        /// Returns
        /// -------
        /// HiddenMarkovModel
        ///     This model, fitted.
        ///
        /// Raises
        /// ------
        /// InvalidInput
        ///     When the sequences do not match the emissions or ``labels`` and ``allowed`` leave a
        ///     row no state.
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
            let letters = c.init_letters(
                "ste",
                &[
                    ('s', slf.start.is_some()),
                    ('t', slf.transition.is_some()),
                    ('e', slf.emissions.is_some()),
                ],
            );
            let mut opts = c.fit_options(&letters)?;
            if slf.implementation == "scaled" {
                opts.implementation = Implementation::Scaled;
            }
            let (start, transition, emissions) = (
                slf.start.clone(),
                slf.transition.clone(),
                slf.emissions.clone(),
            );
            let ip = opts.init_params;
            let need_template_init = (!ip.start && start.is_none())
                || (!ip.transition && transition.is_none())
                || (!ip.emission && emissions.is_none());
            let (model, report) = py
                .detach(|| -> VResult<_> {
                    let clamps = inp.clamps.as_deref();
                    if !need_template_init
                        && start.is_none()
                        && transition.is_none()
                        && emissions.is_none()
                        && !(matches!(family, Family::Categorical { .. }) && c.pseudocount != 0.0)
                    {
                        return Hmm::fit_restarts_with_keys(
                            None,
                            c.n_states,
                            &family,
                            &inp.seqs,
                            clamps,
                            &opts,
                            &[tag::INIT],
                        );
                    }
                    let mut m = if need_template_init {
                        let mut stream = Stream::new(c.seed, &[tag::INIT, 0]);
                        let mut m = Hmm::initialize(
                            c.n_states,
                            &family,
                            &inp.seqs,
                            clamps,
                            &opts.priors,
                            &mut stream,
                        )?;
                        match emissions {
                            Some(e) => m.emissions = e,
                            None => set_pseudocount(&mut m.emissions, c.pseudocount),
                        }
                        if let Some(s) = start {
                            m.start = s;
                        }
                        if let Some(t) = transition {
                            m.transition = t;
                        }
                        Hmm::new(m.start, m.transition, m.emissions)?
                    } else {
                        let k = c.n_states;
                        let d = inp.seqs.first().map_or(1, |s| s.d).max(1);
                        let s = start.unwrap_or_else(|| vec![1.0 / k as f64; k]);
                        let t =
                            transition.unwrap_or_else(|| Mat::from_element(k, k, 1.0 / k as f64));
                        let e = emissions
                            .unwrap_or_else(|| dummy_emissions(k, &family, d, c.pseudocount));
                        Hmm::new(s, t, e)?
                    };
                    let report = m.fit(&family, &inp.seqs, clamps, &opts)?;
                    Ok((m, report))
                })
                .map_err(to_rust)?;
            slf.history = report.history;
            slf.converged = report.converged;
            slf.n_iter = report.n_iter;
            slf.model = Some(model);
            Ok(slf)
        }

        /// "up" or "down": the order in which rows are read.
        #[getter]
        fn direction(&self) -> &'static str {
            match self.common.direction {
                Direction::Up => "up",
                Direction::Down => "down",
            }
        }
    }
);

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyCategorical>()?;
    m.add_class::<PyGaussian>()?;
    m.add_class::<PyPoisson>()?;
    m.add_class::<PyGaussianMixture>()?;
    m.add_class::<PyHiddenMarkovModel>()?;
    Ok(())
}
