use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use transiograms_core::error::check_non_negative;
use transiograms_core::nalgebra::Cholesky;
use transiograms_core::numerics::logsumexp_no_nan;
use transiograms_core::special::ln_gamma;
use transiograms_core::{Mat, ROW_TOL, Result, Stream, invalid};

use crate::sequence::{Clamp, Sequence};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// Exact `ln(n!) = ln_gamma(n + 1)` lookup table for integer counts `0..=64`.
const LN_FACT_LUT: [f64; 65] = [
    0.0,
    0.0,
    std::f64::consts::LN_2,
    1.791_759_469_228_055,
    3.178_053_830_347_945_3,
    4.787_491_742_782_046,
    6.579_251_212_010_101,
    8.525_161_361_065_415,
    10.604_602_902_745_25,
    12.801_827_480_081_47,
    15.104_412_573_075_518,
    17.502_307_845_873_887,
    19.987_214_495_661_89,
    22.552_163_853_123_425,
    25.191_221_182_738_683,
    27.899_271_383_840_894,
    30.671_860_106_080_675,
    33.505_073_450_136_89,
    36.395_445_208_033_05,
    39.339_884_187_199_495,
    42.335_616_460_753_485,
    45.380_138_898_476_91,
    48.471_181_351_835_23,
    51.606_675_567_764_38,
    54.784_729_398_112_326,
    58.003_605_222_980_525,
    61.261_701_761_002_01,
    64.557_538_627_006_34,
    67.889_743_137_181_54,
    71.257_038_967_168_02,
    74.658_236_348_830_17,
    78.092_223_553_315_32,
    81.557_959_456_115_04,
    85.054_467_017_581_53,
    88.580_827_542_197_7,
    92.136_175_603_687_11,
    95.719_694_542_143_22,
    99.330_612_454_787_44,
    102.968_198_614_513_82,
    106.631_760_260_643_47,
    110.320_639_714_757_4,
    114.034_211_781_461_7,
    117.771_881_399_745_07,
    121.533_081_515_438_64,
    125.317_271_149_356_9,
    129.123_933_639_127_22,
    132.952_575_035_616_32,
    136.802_722_637_326_38,
    140.673_923_648_234_28,
    144.565_743_946_344_9,
    148.477_766_951_773_05,
    152.409_592_584_497_37,
    156.360_836_303_078_8,
    160.331_128_216_630_93,
    164.320_112_263_195_2,
    168.327_445_448_427_68,
    172.352_797_139_162_82,
    176.395_848_406_997_37,
    180.456_291_417_543_78,
    184.533_828_861_449_5,
    188.628_173_423_671_6,
    192.739_047_287_844_9,
    196.866_181_672_889_98,
    201.009_316_399_281_52,
    205.168_199_482_641_2,
];

#[inline]
fn fast_ln_fact(v: f64) -> f64 {
    if v <= 64.0 {
        LN_FACT_LUT[v as usize]
    } else {
        ln_gamma(v + 1.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CovarianceType {
    Full,
    Diag,
    Spherical,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Categorical {
    pub probabilities: Vec<f64>,
    pub pseudocount: f64,
    pub frozen: bool,
}

/// `covariance` is always `d x d`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Gaussian {
    pub mean: Vec<f64>,
    #[serde(with = "transiograms_core::serde_mat")]
    pub covariance: Mat,
    pub covariance_type: CovarianceType,
    pub frozen: bool,
}

/// Independent channels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Poisson {
    pub rate: Vec<f64>,
    pub frozen: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaussianMixture {
    pub weights: Vec<f64>,
    pub components: Vec<Gaussian>,
    pub frozen: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "lowercase")]
pub enum Emission {
    Categorical(Categorical),
    Gaussian(Gaussian),
    Poisson(Poisson),
    Mixture(GaussianMixture),
}

impl Emission {
    /// 1 for categorical.
    pub fn dim(&self) -> usize {
        match self {
            Emission::Categorical(_) => 1,
            Emission::Gaussian(g) => g.mean.len(),
            Emission::Poisson(p) => p.rate.len(),
            Emission::Mixture(m) => m.components.first().map_or(0, |g| g.mean.len()),
        }
    }

    /// Missing channels marginalised; all missing -> 0.
    pub fn log_density(&self, x: &[f64]) -> f64 {
        let mut scratch = EmissionScratch::default();
        PreparedEmission::new(self).log_density(x, &mut scratch, 0)
    }

    /// 0 when frozen.
    pub fn n_params(&self) -> usize {
        let d = self.dim();
        match self {
            Emission::Categorical(c) if !c.frozen => c.probabilities.len().saturating_sub(1),
            Emission::Gaussian(g) if !g.frozen => d + cov_params(g.covariance_type, d),
            Emission::Poisson(p) if !p.frozen => d,
            Emission::Mixture(m) if !m.frozen => {
                let n = m.components.len();
                let ct = m
                    .components
                    .first()
                    .map_or(CovarianceType::Full, |g| g.covariance_type);
                n.saturating_sub(1) + n * d + n * cov_params(ct, d)
            }
            _ => 0,
        }
    }

    pub fn sample(&self, rng: &mut Stream) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.dim());
        PreparedSampler::new(self).sample_into(rng, &mut out);
        out
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Emission::Categorical(c) => {
                check_simplex(&c.probabilities, "categorical probabilities")?;
                check_non_negative(c.pseudocount, "pseudocount")
            }
            Emission::Gaussian(g) => g.validate(),
            Emission::Poisson(p) => {
                if p.rate.is_empty() {
                    return invalid("a Poisson emission needs at least one rate");
                }
                for &r in &p.rate {
                    check_non_negative(r, "Poisson rate")?;
                }
                Ok(())
            }
            Emission::Mixture(m) => {
                if m.components.is_empty() || m.weights.len() != m.components.len() {
                    return invalid(format!(
                        "a mixture needs one weight per component and at least one component, \
                         got {} weights and {} components",
                        m.weights.len(),
                        m.components.len()
                    ));
                }
                check_simplex(&m.weights, "mixture weights")?;
                let (d, ct) = (m.components[0].mean.len(), m.components[0].covariance_type);
                for g in &m.components {
                    g.validate()?;
                    if g.mean.len() != d || g.covariance_type != ct {
                        return invalid(
                            "mixture components must share dimension and covariance type",
                        );
                    }
                }
                Ok(())
            }
        }
    }

    pub fn frozen(&self) -> bool {
        match self {
            Emission::Categorical(c) => c.frozen,
            Emission::Gaussian(g) => g.frozen,
            Emission::Poisson(p) => p.frozen,
            Emission::Mixture(m) => m.frozen,
        }
    }

    pub(crate) fn symbols(&self) -> Option<usize> {
        match self {
            Emission::Categorical(c) => Some(c.probabilities.len()),
            _ => None,
        }
    }

    #[doc(hidden)]
    pub fn symbols_count(&self) -> Option<usize> {
        self.symbols()
    }
}

impl Gaussian {
    fn validate(&self) -> Result<()> {
        let d = self.mean.len();
        if d == 0 {
            return invalid("a Gaussian emission needs at least one channel");
        }
        if self.mean.iter().any(|m| !m.is_finite()) {
            return invalid(format!("Gaussian mean must be finite: {:?}", self.mean));
        }
        let s = &self.covariance;
        if s.shape() != (d, d) {
            return invalid(format!(
                "covariance must be {d} x {d}, not {} x {}",
                s.nrows(),
                s.ncols()
            ));
        }
        if s.iter().any(|v| !v.is_finite()) {
            return invalid("covariance must be finite");
        }
        let scale = s.amax();
        for i in 0..d {
            for j in 0..i {
                if (s[(i, j)] - s[(j, i)]).abs() > 1e-12 * scale {
                    return invalid("covariance must be symmetric");
                }
                if self.covariance_type != CovarianceType::Full
                    && (s[(i, j)] != 0.0 || s[(j, i)] != 0.0)
                {
                    return invalid("diag and spherical covariances must have zero off-diagonals");
                }
            }
            if self.covariance_type == CovarianceType::Spherical
                && (s[(i, i)] - s[(0, 0)]).abs() > 1e-12 * scale
            {
                return invalid("a spherical covariance must have equal diagonal entries");
            }
        }
        if Cholesky::new(s.clone()).is_none() {
            return invalid("covariance must be positive definite");
        }
        Ok(())
    }
}

pub(crate) fn cov_params(ct: CovarianceType, d: usize) -> usize {
    match ct {
        CovarianceType::Full => d * (d + 1) / 2,
        CovarianceType::Diag => d,
        CovarianceType::Spherical => 1,
    }
}

pub fn check_simplex(p: &[f64], what: &str) -> Result<()> {
    if p.is_empty() {
        return invalid(format!("{what} must not be empty"));
    }
    if p.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return invalid(format!("{what} must be finite and non-negative: {p:?}"));
    }
    let sum: f64 = p.iter().sum();
    if (sum - 1.0).abs() > ROW_TOL * p.len().max(1) as f64 {
        return invalid(format!("{what} must sum to 1, not {sum}"));
    }
    Ok(())
}

/// Lower Cholesky factor and log-determinant.
pub(crate) fn chol_logdet(s: &Mat) -> Option<(Mat, f64)> {
    let l = Cholesky::new(s.clone())?.unpack();
    let logdet = 2.0 * l.diagonal().iter().map(|v| v.ln()).sum::<f64>();
    Some((l, logdet))
}

pub(crate) fn forward_solve(l: &Mat, r: &mut [f64]) {
    for i in 0..r.len() {
        let mut s = r[i];
        for j in 0..i {
            s -= l[(i, j)] * r[j];
        }
        r[i] = s / l[(i, i)];
    }
}

pub(crate) fn observed(x: &[f64]) -> Vec<usize> {
    (0..x.len()).filter(|&c| !x[c].is_nan()).collect()
}

// ---------------------------------------------------------------------------
// Precomputed immutable emission evaluators (Sync, built once per EM iter)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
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
struct FullMissingCache {
    by_mask: HashMap<u64, Option<FullChol>>,
    by_vec: HashMap<Vec<usize>, Option<FullChol>>,
}

/// Per-thread scratch space for zero-allocation emission evaluation.
#[doc(hidden)]
#[derive(Default)]
pub struct EmissionScratch {
    z: Vec<f64>,
    terms: Vec<f64>,
    missing: Vec<FullMissingCache>,
}

impl EmissionScratch {
    #[inline]
    fn cache_for(&mut self, slot: usize) -> &mut FullMissingCache {
        if self.missing.len() <= slot {
            self.missing.resize_with(slot + 1, Default::default);
        }
        &mut self.missing[slot]
    }
}

#[derive(Clone, Debug)]
enum PreparedGauss {
    Spherical {
        mean: Vec<f64>,
        inv_var: f64,
        half_const: f64,
        valid: bool,
    },
    Diag {
        mean: Vec<f64>,
        inv_var: Vec<f64>,
        half_const: Vec<f64>,
        total_half_const: f64,
        all_valid: bool,
    },
    Full {
        mean: Vec<f64>,
        cov: Mat,
        full: Option<FullChol>,
    },
}

impl PreparedGauss {
    fn new(g: &Gaussian) -> Self {
        let d = g.mean.len();
        match g.covariance_type {
            CovarianceType::Spherical => {
                let var = if d > 0 { g.covariance[(0, 0)] } else { 0.0 };
                let valid = var > 0.0 && var.is_finite();
                PreparedGauss::Spherical {
                    mean: g.mean.clone(),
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
                PreparedGauss::Diag {
                    mean: g.mean.clone(),
                    inv_var,
                    half_const,
                    total_half_const,
                    all_valid,
                }
            }
            CovarianceType::Full => PreparedGauss::Full {
                mean: g.mean.clone(),
                cov: g.covariance.clone(),
                full: FullChol::from_mat(&g.covariance),
            },
        }
    }

    #[inline]
    fn log_density_complete(&self, x: &[f64], scratch: &mut EmissionScratch) -> f64 {
        match self {
            PreparedGauss::Spherical {
                mean,
                inv_var,
                half_const,
                valid,
            } => {
                if mean.is_empty() {
                    return 0.0;
                }
                if !*valid {
                    return f64::NEG_INFINITY;
                }
                let mut q = 0.0;
                for (&xc, &mc) in x.iter().zip(mean.iter()) {
                    let diff = xc - mc;
                    q = diff.mul_add(diff, q);
                }
                (mean.len() as f64) * *half_const - 0.5 * *inv_var * q
            }
            PreparedGauss::Diag {
                mean,
                inv_var,
                total_half_const,
                all_valid,
                ..
            } => {
                if mean.is_empty() {
                    return 0.0;
                }
                if !*all_valid {
                    return f64::NEG_INFINITY;
                }
                let mut q = 0.0;
                for c in 0..mean.len() {
                    let diff = x[c] - mean[c];
                    q = (diff * diff).mul_add(inv_var[c], q);
                }
                *total_half_const - 0.5 * q
            }
            PreparedGauss::Full { mean, full, .. } => {
                if mean.is_empty() {
                    return 0.0;
                }
                let Some(fc) = full.as_ref() else {
                    return f64::NEG_INFINITY;
                };
                fc.eval_complete(x, mean, &mut scratch.z)
            }
        }
    }

    #[inline]
    fn log_density_maybe_nan(
        &self,
        x: &[f64],
        scratch: &mut EmissionScratch,
        cache_slot: usize,
    ) -> f64 {
        match self {
            PreparedGauss::Spherical {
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
            PreparedGauss::Diag {
                mean,
                inv_var,
                half_const,
                all_valid,
                ..
            } => {
                let mut q = 0.0;
                let mut c_sum = 0.0;
                let mut any = false;
                if *all_valid {
                    for c in 0..mean.len() {
                        let xc = x[c];
                        if !xc.is_nan() {
                            let diff = xc - mean[c];
                            q = (diff * diff).mul_add(inv_var[c], q);
                            c_sum += half_const[c];
                            any = true;
                        }
                    }
                } else {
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
                }
                if !any { 0.0 } else { c_sum - 0.5 * q }
            }
            PreparedGauss::Full { mean, cov, full } => {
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
                    // Ensure missing cache exists and compute factor on miss without holding
                    // simultaneous mutable borrows on `scratch.z`.
                    let cache = scratch.cache_for(cache_slot);
                    cache.by_mask.entry(mask).or_insert_with(|| {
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
                    let cache_ref = &scratch.missing[cache_slot];
                    let Some(fc) = cache_ref.by_mask.get(&mask).and_then(|o| o.as_ref()) else {
                        return f64::NEG_INFINITY;
                    };
                    // Split-borrow fields of `scratch` directly so `fc` and `scratch.z` don't alias.
                    fc.eval_mask(x, mean, mask, &mut scratch.z)
                } else {
                    let obs = observed(x);
                    if obs.is_empty() {
                        return 0.0;
                    }
                    if obs.len() == d {
                        let Some(fc) = full.as_ref() else {
                            return f64::NEG_INFINITY;
                        };
                        return fc.eval_complete(x, mean, &mut scratch.z);
                    }
                    let cache = scratch.cache_for(cache_slot);
                    if !cache.by_vec.contains_key(&obs) {
                        let sub = cov.select_rows(&obs).select_columns(&obs);
                        cache.by_vec.insert(obs.clone(), FullChol::from_mat(&sub));
                    }
                    let cache_ref = &scratch.missing[cache_slot];
                    let Some(fc) = cache_ref.by_vec.get(&obs).and_then(|o| o.as_ref()) else {
                        return f64::NEG_INFINITY;
                    };
                    fc.eval_indices(x, mean, &obs, &mut scratch.z)
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct PreparedPoisson {
    rate_floor: Vec<f64>,
    ln_rate: Vec<f64>,
    sum_rate: f64,
}

impl PreparedPoisson {
    fn new(p: &Poisson) -> Self {
        let mut rate_floor = Vec::with_capacity(p.rate.len());
        let mut ln_rate = Vec::with_capacity(p.rate.len());
        let mut sum_rate = 0.0;
        for &r in &p.rate {
            let lam = r.max(1e-300);
            rate_floor.push(lam);
            ln_rate.push(lam.ln());
            sum_rate += lam;
        }
        Self {
            rate_floor,
            ln_rate,
            sum_rate,
        }
    }

    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut s = 0.0;
        for c in 0..self.rate_floor.len() {
            let v = x[c];
            if v.is_nan() {
                continue;
            }
            if v < 0.0 || v.fract() != 0.0 {
                return f64::NEG_INFINITY;
            }
            s += v.mul_add(self.ln_rate[c], -self.rate_floor[c]) - fast_ln_fact(v);
        }
        s
    }

    #[inline]
    fn log_density_precomputed_complete(&self, x: &[f64], sum_ln_fact: f64) -> f64 {
        let mut s = -self.sum_rate - sum_ln_fact;
        for c in 0..self.ln_rate.len() {
            s = x[c].mul_add(self.ln_rate[c], s);
        }
        s
    }

    #[inline]
    fn log_density_precomputed_with_nan(&self, x: &[f64], sum_ln_fact: f64) -> f64 {
        let mut s = -sum_ln_fact;
        for c in 0..self.ln_rate.len() {
            let v = x[c];
            if !v.is_nan() {
                s = v.mul_add(self.ln_rate[c], s - self.rate_floor[c]);
            }
        }
        s
    }
}

#[derive(Clone, Debug)]
struct PreparedMixture {
    log_weights: Vec<f64>,
    components: Vec<PreparedGauss>,
}

impl PreparedMixture {
    fn new(m: &GaussianMixture) -> Self {
        Self {
            log_weights: m.weights.iter().map(|w| w.ln()).collect(),
            components: m.components.iter().map(PreparedGauss::new).collect(),
        }
    }

    #[inline]
    fn log_density(
        &self,
        x: &[f64],
        no_nan: bool,
        scratch: &mut EmissionScratch,
        base_slot: usize,
    ) -> f64 {
        if !no_nan && x.iter().all(|v| v.is_nan()) {
            return 0.0;
        }
        let nm = self.components.len();
        scratch.terms.clear();
        scratch.terms.reserve(nm);
        for m in 0..nm {
            let ld = if no_nan {
                self.components[m].log_density_complete(x, scratch)
            } else {
                self.components[m].log_density_maybe_nan(x, scratch, base_slot + m)
            };
            scratch.terms.push(self.log_weights[m] + ld);
        }
        logsumexp_no_nan(&scratch.terms)
    }
}

#[derive(Clone, Debug)]
enum PreparedEmission {
    Categorical(Vec<f64>),
    Gaussian(PreparedGauss),
    Poisson(PreparedPoisson),
    Mixture(PreparedMixture),
}

impl PreparedEmission {
    fn new(e: &Emission) -> Self {
        match e {
            Emission::Categorical(c) => {
                PreparedEmission::Categorical(c.probabilities.iter().map(|p| p.ln()).collect())
            }
            Emission::Gaussian(g) => PreparedEmission::Gaussian(PreparedGauss::new(g)),
            Emission::Poisson(p) => PreparedEmission::Poisson(PreparedPoisson::new(p)),
            Emission::Mixture(m) => PreparedEmission::Mixture(PreparedMixture::new(m)),
        }
    }

    fn cache_slots(&self) -> usize {
        match self {
            PreparedEmission::Gaussian(PreparedGauss::Full { .. }) => 1,
            PreparedEmission::Mixture(m) => m.components.len(),
            _ => 0,
        }
    }

    #[inline]
    fn log_density(&self, x: &[f64], scratch: &mut EmissionScratch, slot: usize) -> f64 {
        match self {
            PreparedEmission::Categorical(lp) => {
                let v = x[0];
                if v.is_nan() {
                    0.0
                } else if v >= 0.0 && v.fract() == 0.0 && (v as usize) < lp.len() {
                    lp[v as usize]
                } else {
                    f64::NEG_INFINITY
                }
            }
            PreparedEmission::Gaussian(g) => g.log_density_maybe_nan(x, scratch, slot),
            PreparedEmission::Poisson(p) => p.log_density(x),
            PreparedEmission::Mixture(m) => m.log_density(x, false, scratch, slot),
        }
    }

    #[inline]
    fn log_density_known_nan(
        &self,
        x: &[f64],
        no_nan: bool,
        scratch: &mut EmissionScratch,
        slot: usize,
    ) -> f64 {
        match self {
            PreparedEmission::Categorical(lp) => {
                let v = x[0];
                if v.is_nan() {
                    0.0
                } else if v >= 0.0 && v.fract() == 0.0 && (v as usize) < lp.len() {
                    lp[v as usize]
                } else {
                    f64::NEG_INFINITY
                }
            }
            PreparedEmission::Gaussian(g) => {
                if no_nan {
                    g.log_density_complete(x, scratch)
                } else {
                    g.log_density_maybe_nan(x, scratch, slot)
                }
            }
            PreparedEmission::Poisson(p) => p.log_density(x),
            PreparedEmission::Mixture(m) => m.log_density(x, no_nan, scratch, slot),
        }
    }
}

/// Precomputed immutable emission table across all `K` states (`Sync`, built once per EM iter).
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct PreparedEmissions {
    states: Vec<PreparedEmission>,
    slots: Vec<usize>,
    is_poisson: bool,
    is_categorical: bool,
}

impl PreparedEmissions {
    pub fn new(emissions: &[Emission]) -> Self {
        let mut states = Vec::with_capacity(emissions.len());
        let mut slots = Vec::with_capacity(emissions.len());
        let mut next_slot = 0usize;
        let mut is_poisson = !emissions.is_empty();
        let mut is_categorical = !emissions.is_empty();
        for e in emissions {
            let pe = PreparedEmission::new(e);
            if !matches!(pe, PreparedEmission::Poisson(_)) {
                is_poisson = false;
            }
            if !matches!(pe, PreparedEmission::Categorical(_)) {
                is_categorical = false;
            }
            slots.push(next_slot);
            next_slot += pe.cache_slots();
            states.push(pe);
        }
        Self {
            states,
            slots,
            is_poisson,
            is_categorical,
        }
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.states.len()
    }

    /// Evaluates one observation row into `out[0..k]` using `scratch`.
    #[inline]
    pub fn eval_row(
        &self,
        x: &[f64],
        clamp_row: Option<&[bool]>,
        out: &mut [f64],
        scratch: &mut EmissionScratch,
    ) {
        let k = self.states.len();
        debug_assert!(out.len() >= k);
        if self.is_categorical {
            let v = x[0];
            if v.is_nan() {
                for j in 0..k {
                    out[j] = if clamp_row.is_some_and(|c| !c[j]) {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    };
                }
            } else if v >= 0.0 && v.fract() == 0.0 {
                let idx = v as usize;
                for j in 0..k {
                    if clamp_row.is_some_and(|c| !c[j]) {
                        out[j] = f64::NEG_INFINITY;
                    } else if let PreparedEmission::Categorical(lp) = &self.states[j] {
                        out[j] = lp.get(idx).copied().unwrap_or(f64::NEG_INFINITY);
                    }
                }
            } else {
                out[..k].fill(f64::NEG_INFINITY);
            }
            return;
        }
        if self.is_poisson {
            let mut any_nan = false;
            let mut sum_ln_fact = 0.0;
            for &v in x {
                if v.is_nan() {
                    any_nan = true;
                    continue;
                }
                if v < 0.0 || v.fract() != 0.0 {
                    out[..k].fill(f64::NEG_INFINITY);
                    return;
                }
                sum_ln_fact += fast_ln_fact(v);
            }
            if !any_nan {
                for j in 0..k {
                    if clamp_row.is_some_and(|c| !c[j]) {
                        out[j] = f64::NEG_INFINITY;
                    } else if let PreparedEmission::Poisson(p) = &self.states[j] {
                        out[j] = p.log_density_precomputed_complete(x, sum_ln_fact);
                    }
                }
            } else {
                for j in 0..k {
                    if clamp_row.is_some_and(|c| !c[j]) {
                        out[j] = f64::NEG_INFINITY;
                    } else if let PreparedEmission::Poisson(p) = &self.states[j] {
                        out[j] = p.log_density_precomputed_with_nan(x, sum_ln_fact);
                    }
                }
            }
            return;
        }
        let no_nan = !x.iter().any(|v| v.is_nan());
        for j in 0..k {
            out[j] = if clamp_row.is_some_and(|c| !c[j]) {
                f64::NEG_INFINITY
            } else {
                self.states[j].log_density_known_nan(x, no_nan, scratch, self.slots[j])
            };
        }
    }

    /// Writes row-major `T x K` log densities into `out` (resized to `seq.t * k`).
    pub fn fill_row_major(&self, seq: &Sequence, clamp: Option<&Clamp>, out: &mut Vec<f64>) {
        let k = self.states.len();
        let tn = seq.t;
        out.resize(tn * k, 0.0);
        let mut scratch = EmissionScratch::default();
        for t in 0..tn {
            let row = seq.row(t);
            let clamp_row = clamp.map(|c| c.row(t));
            self.eval_row(row, clamp_row, &mut out[t * k..(t + 1) * k], &mut scratch);
        }
    }

    /// Builds a column-major `T x K` `Mat` of log densities (optimal unit-stride along `t` for HSMM).
    pub fn compute_col_major(&self, seq: &Sequence, clamp: Option<&Clamp>) -> Mat {
        let k = self.states.len();
        let tn = seq.t;
        let mut lb = Mat::zeros(tn, k);
        let data = lb.as_mut_slice();
        let mut scratch = EmissionScratch::default();
        let mut row_buf = [0.0f64; 16];
        let mut row_vec = if k > 16 { vec![0.0; k] } else { Vec::new() };
        for t in 0..tn {
            let row = seq.row(t);
            let clamp_row = clamp.map(|c| c.row(t));
            let dst: &mut [f64] = if k <= 16 {
                &mut row_buf[..k]
            } else {
                &mut row_vec[..k]
            };
            self.eval_row(row, clamp_row, dst, &mut scratch);
            for (j, &val) in dst.iter().enumerate() {
                data[j * tn + t] = val;
            }
        }
        lb
    }

    /// Best allowed state at row `x` (lowest index on ties), or `None` if all channels are NaN
    /// or every allowed state scores `-inf`.
    pub(crate) fn argmax_row(
        &self,
        x: &[f64],
        clamp_row: Option<&[bool]>,
        scratch: &mut EmissionScratch,
    ) -> Option<usize> {
        if x.iter().all(|v| v.is_nan()) {
            return None;
        }
        let no_nan = !x.iter().any(|v| v.is_nan());
        let mut best = f64::NEG_INFINITY;
        let mut arg = None;
        for (j, st) in self.states.iter().enumerate() {
            if clamp_row.is_some_and(|c| !c[j]) {
                continue;
            }
            let v = st.log_density_known_nan(x, no_nan, scratch, self.slots[j]);
            if v > best {
                best = v;
                arg = Some(j);
            }
        }
        arg
    }
}

/// Gaussian density evaluator with Cholesky factor cached per missingness pattern.
pub(crate) struct GaussDensity {
    prepared: PreparedGauss,
    scratch: EmissionScratch,
}

impl GaussDensity {
    pub(crate) fn new(g: &Gaussian) -> Self {
        Self {
            prepared: PreparedGauss::new(g),
            scratch: EmissionScratch::default(),
        }
    }

    pub(crate) fn from_mixture(m: &GaussianMixture) -> Vec<(f64, Self)> {
        m.weights
            .iter()
            .zip(&m.components)
            .map(|(w, g)| (w.ln(), Self::new(g)))
            .collect()
    }

    #[inline]
    pub(crate) fn log_density_known_nan(&mut self, x: &[f64], no_nan: bool) -> f64 {
        if no_nan {
            self.prepared.log_density_complete(x, &mut self.scratch)
        } else {
            self.prepared.log_density_maybe_nan(x, &mut self.scratch, 0)
        }
    }
}

// ---------------------------------------------------------------------------
// Precomputed emission sampler (Cholesky computed once per state)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum PreparedGaussSampler {
    Diag { mean: Vec<f64>, std: Vec<f64> },
    Full { mean: Vec<f64>, l_rm: Vec<f64> },
}

impl PreparedGaussSampler {
    fn new(g: &Gaussian) -> Self {
        let d = g.mean.len();
        let s = &g.covariance;
        match g.covariance_type {
            CovarianceType::Diag | CovarianceType::Spherical => PreparedGaussSampler::Diag {
                mean: g.mean.clone(),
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
                PreparedGaussSampler::Full {
                    mean: g.mean.clone(),
                    l_rm,
                }
            }
        }
    }

    #[inline]
    fn sample_into(&self, rng: &mut Stream, out: &mut Vec<f64>) {
        match self {
            PreparedGaussSampler::Diag { mean, std } => {
                for (&m, &sd) in mean.iter().zip(std.iter()) {
                    out.push(m + sd * rng.normal());
                }
            }
            PreparedGaussSampler::Full { mean, l_rm } => {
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
                    let z: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
                    for i in 0..d {
                        let row = &l_rm[i * d..i * d + i + 1];
                        let mut acc = 0.0;
                        for j in 0..=i {
                            acc += row[j] * z[j];
                        }
                        out.push(mean[i] + acc);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
enum PreparedSamplerInner {
    Categorical(Vec<f64>),
    Gaussian(PreparedGaussSampler),
    Poisson(Vec<f64>),
    Mixture {
        weights: Vec<f64>,
        components: Vec<PreparedGaussSampler>,
    },
}

/// Precomputed emission sampler avoiding per-step Cholesky decomposition while preserving exact
/// `Stream` draw order.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct PreparedSampler(PreparedSamplerInner);

impl PreparedSampler {
    pub fn new(e: &Emission) -> Self {
        Self(match e {
            Emission::Categorical(c) => PreparedSamplerInner::Categorical(c.probabilities.clone()),
            Emission::Gaussian(g) => PreparedSamplerInner::Gaussian(PreparedGaussSampler::new(g)),
            Emission::Poisson(p) => PreparedSamplerInner::Poisson(p.rate.clone()),
            Emission::Mixture(m) => PreparedSamplerInner::Mixture {
                weights: m.weights.clone(),
                components: m.components.iter().map(PreparedGaussSampler::new).collect(),
            },
        })
    }

    #[inline]
    pub fn sample_into(&self, rng: &mut Stream, out: &mut Vec<f64>) {
        match &self.0 {
            PreparedSamplerInner::Categorical(probs) => out.push(rng.categorical(probs) as f64),
            PreparedSamplerInner::Gaussian(g) => g.sample_into(rng, out),
            PreparedSamplerInner::Poisson(rates) => {
                for &lam in rates {
                    out.push(sample_poisson(lam, rng));
                }
            }
            PreparedSamplerInner::Mixture {
                weights,
                components,
            } => {
                let comp = rng.categorical(weights);
                components[comp].sample_into(rng, out);
            }
        }
    }
}

fn sample_poisson(lam: f64, rng: &mut Stream) -> f64 {
    if lam <= 0.0 {
        return 0.0;
    }
    if lam >= 10.0 {
        return sample_poisson_ptrs(lam, rng);
    }
    let u = rng.uniform();
    let ln_lam = lam.ln();
    let mut k = 0.0;
    let mut cdf = (-lam).exp();
    while cdf <= u {
        k += 1.0;
        let pmf = (k * ln_lam - lam - fast_ln_fact(k)).exp();
        if pmf == 0.0 && k > lam {
            break;
        }
        cdf += pmf;
    }
    k
}

/// Hormann (1993) PTRS transformed rejection, exact for `lam >= 10` with O(1) expected draws.
fn sample_poisson_ptrs(lam: f64, rng: &mut Stream) -> f64 {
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
        if v.ln() + inv_alpha.ln() - (a / (us * us) + b).ln() <= k * ln_lam - lam - fast_ln_fact(k)
        {
            return k;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Categorical {
        n_symbols: usize,
    },
    Gaussian {
        covariance_type: CovarianceType,
    },
    Poisson,
    Mixture {
        n_mix: usize,
        covariance_type: CovarianceType,
    },
}
