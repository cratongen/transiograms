use transiograms_core::numerics::{argmax, logsumexp_no_nan, softmax_in_place};
use transiograms_core::rng::tag;
use transiograms_core::{Error, Mat, Result, Stream, invalid, memory};

use crate::emission::{Emission, EmissionScratch, PreparedEmissions};
use crate::model::{Hmm, Implementation};
use crate::sequence::{Clamp, Sequence, check_sequence};

#[derive(Clone, Debug, PartialEq)]
pub struct Posterior {
    pub log_likelihood: f64,
    /// `t x K`.
    pub gamma: Mat,
    /// `K x K`, sum over t of `xi_t`.
    pub xi_sum: Mat,
    /// `H(S | X)` of the whole path.
    pub entropy: f64,
}

pub(crate) struct Pass {
    pub ll: f64,
    pub gamma: Mat,
    pub xi_sum: Mat,
}

/// Precomputed HMM transition/start tables in both row-major and column-major layouts,
/// built once per EM iteration (or once per single-sequence query).
pub(crate) struct HmmTables {
    pub k: usize,
    pub start: Vec<f64>,
    /// `k x k` row-major: `a_row[i * k + j] = transition[(i, j)]`.
    pub a_row: Vec<f64>,
    /// `k x k` column-major: `a_col[j * k + i] = transition[(i, j)]`.
    pub a_col: Vec<f64>,
    pub lpi: Vec<f64>,
    /// `k x k` row-major: `lat_row[i * k + j] = transition[(i, j)].ln()`.
    pub lat_row: Vec<f64>,
    /// `k x k` column-major: `lat_col[j * k + i] = transition[(i, j)].ln()`.
    pub lat_col: Vec<f64>,
}

impl HmmTables {
    pub(crate) fn new(start: &[f64], transition: &Mat) -> Self {
        let k = start.len();
        let a_col = transition.as_slice().to_vec();
        let mut a_row = vec![0.0; k * k];
        let mut lat_row = vec![0.0; k * k];
        let mut lat_col = vec![0.0; k * k];
        for j in 0..k {
            let col_off = j * k;
            for i in 0..k {
                let p = a_col[col_off + i];
                let lp = p.ln();
                a_row[i * k + j] = p;
                lat_row[i * k + j] = lp;
                lat_col[col_off + i] = lp;
            }
        }
        let lpi = start.iter().map(|p| p.ln()).collect();
        Self {
            k,
            start: start.to_vec(),
            a_row,
            a_col,
            lpi,
            lat_row,
            lat_col,
        }
    }
}

pub(crate) fn impossible(n: usize, t: usize) -> Error {
    Error::InvalidInput(format!(
        "observation impossible under the model: sequence {n}, step {t}"
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;

    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n guarantees all 4-wide loads are in bounds.
        unsafe {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_pd(
                _mm256_loadu_pd(ap.add(i + 4)),
                _mm256_loadu_pd(bp.add(i + 4)),
                acc1,
            );
        }
        i += 8;
    }
    acc0 = _mm256_add_pd(acc0, acc1);
    if i + 4 <= n {
        // SAFETY: i + 4 <= n guarantees loads are in bounds.
        unsafe {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
        }
        i += 4;
    }
    let hi = _mm256_extractf128_pd::<1>(acc0);
    let lo = _mm256_castpd256_pd128(acc0);
    let sum2 = _mm_add_pd(lo, hi);
    let sum1 = _mm_add_sd(sum2, _mm_unpackhi_pd(sum2, sum2));
    let mut sum = _mm_cvtsd_f64(sum1);
    while i < n {
        // SAFETY: i < n.
        unsafe {
            sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
        }
        i += 1;
    }
    sum
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 8 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime feature check confirmed AVX2 and FMA.
        return unsafe { dot_f64_avx2(a, b) };
    }
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum = a[i].mul_add(b[i], sum);
    }
    sum
}

#[inline]
fn row_max(xs: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for &x in xs {
        if x > m {
            m = x;
        }
    }
    m
}

pub(crate) fn compute_emission_logs(
    emissions: &[Emission],
    seq: &Sequence,
    clamp: Option<&Clamp>,
) -> Mat {
    PreparedEmissions::new(emissions).compute_col_major(seq, clamp)
}

/// Internal batch emission evaluation writing row-major `T x K` into `out`, reusing a
/// precomputed `PreparedEmissions`.
pub(crate) fn compute_emission_logs_rm(
    prepared: &PreparedEmissions,
    seq: &Sequence,
    clamp: Option<&Clamp>,
    out: &mut Vec<f64>,
) {
    prepared.fill_row_major(seq, clamp, out);
}

/// Validated `t x K` emission log densities, `-inf` where `clamp` forbids a state.
pub fn emission_logs(emissions: &[Emission], seq: &Sequence, clamp: Option<&Clamp>) -> Result<Mat> {
    let Some(first) = emissions.first() else {
        return invalid("give at least one emission");
    };
    check_sequence(seq, clamp, 0, first.dim(), emissions.len(), first.symbols())?;
    Ok(compute_emission_logs(emissions, seq, clamp))
}

/// Log forward pass on row-major `lb_rm` (`tn * k`), returning row-major normalised log alphas
/// `la_rm`, per-step row maxima `m` (avoiding a full `ls` copy), and `ln L`.
/// `Err(t)` names the first dead step.
pub(crate) fn forward_log_rm_raw(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
) -> std::result::Result<(Vec<f64>, Vec<f64>, f64), usize> {
    let k = tables.k;
    let lpi = &tables.lpi;
    let lat_col = &tables.lat_col;
    let mut la = vec![0.0; tn * k];
    let mut m_vec = vec![0.0; tn];
    let mut ll = 0.0;

    if k <= 8 {
        let mut tmp_arr = [0.0f64; 8];
        let mut row_arr = [0.0f64; 8];
        let tmp = &mut tmp_arr[..k];
        let row = &mut row_arr[..k];
        for t in 0..tn {
            let lb_t = &lb_rm[t * k..(t + 1) * k];
            let mt = row_max(lb_t);
            if mt == f64::NEG_INFINITY {
                return Err(t);
            }
            m_vec[t] = mt;
            if t == 0 {
                for j in 0..k {
                    row[j] = (lb_t[j] - mt) + lpi[j];
                }
            } else {
                let la_prev = &la[(t - 1) * k..t * k];
                for j in 0..k {
                    let col = &lat_col[j * k..(j + 1) * k];
                    for i in 0..k {
                        tmp[i] = la_prev[i] + col[i];
                    }
                    row[j] = (lb_t[j] - mt) + logsumexp_no_nan(tmp);
                }
            }
            let s = logsumexp_no_nan(row);
            if s == f64::NEG_INFINITY {
                return Err(t);
            }
            let la_t = &mut la[t * k..(t + 1) * k];
            for j in 0..k {
                la_t[j] = row[j] - s;
            }
            ll += s + mt;
        }
    } else {
        let mut tmp = vec![0.0; k];
        let mut row = vec![0.0; k];
        for t in 0..tn {
            let lb_t = &lb_rm[t * k..(t + 1) * k];
            let mt = row_max(lb_t);
            if mt == f64::NEG_INFINITY {
                return Err(t);
            }
            m_vec[t] = mt;
            if t == 0 {
                for j in 0..k {
                    row[j] = (lb_t[j] - mt) + lpi[j];
                }
            } else {
                let la_prev = &la[(t - 1) * k..t * k];
                for j in 0..k {
                    let col = &lat_col[j * k..(j + 1) * k];
                    for i in 0..k {
                        tmp[i] = la_prev[i] + col[i];
                    }
                    row[j] = (lb_t[j] - mt) + logsumexp_no_nan(&tmp);
                }
            }
            let s = logsumexp_no_nan(&row);
            if s == f64::NEG_INFINITY {
                return Err(t);
            }
            let la_t = &mut la[t * k..(t + 1) * k];
            for j in 0..k {
                la_t[j] = row[j] - s;
            }
            ll += s + mt;
        }
    }
    Ok((la, m_vec, ll))
}

/// `O(K)`-memory log forward pass computing only `ln L` (or `Err(t)` for first dead step).
fn forward_log_only(
    tables: &HmmTables,
    prepared: &PreparedEmissions,
    seq: &Sequence,
    clamp: Option<&Clamp>,
) -> std::result::Result<f64, usize> {
    let k = tables.k;
    let tn = seq.t;
    let lpi = &tables.lpi;
    let lat_col = &tables.lat_col;
    let mut scratch = EmissionScratch::default();
    let mut prev = vec![0.0; k];
    let mut curr = vec![0.0; k];
    let mut lb_t = vec![0.0; k];
    let mut tmp = vec![0.0; k];
    let mut ll = 0.0;
    for t in 0..tn {
        prepared.eval_row(seq.row(t), clamp.map(|c| c.row(t)), &mut lb_t, &mut scratch);
        let mt = row_max(&lb_t);
        if mt == f64::NEG_INFINITY {
            return Err(t);
        }
        if t == 0 {
            for j in 0..k {
                curr[j] = (lb_t[j] - mt) + lpi[j];
            }
        } else {
            for j in 0..k {
                let col = &lat_col[j * k..(j + 1) * k];
                for i in 0..k {
                    tmp[i] = prev[i] + col[i];
                }
                curr[j] = (lb_t[j] - mt) + logsumexp_no_nan(&tmp);
            }
        }
        let s = logsumexp_no_nan(&curr);
        if s == f64::NEG_INFINITY {
            return Err(t);
        }
        for j in 0..k {
            prev[j] = curr[j] - s;
        }
        ll += s + mt;
    }
    Ok(ll)
}

/// `O(K)`-memory scaled forward pass computing only `ln L`; returns `Ok(None)` on underflow
/// requiring fallback to log space.
fn forward_scaled_only(
    tables: &HmmTables,
    prepared: &PreparedEmissions,
    seq: &Sequence,
    clamp: Option<&Clamp>,
    n: usize,
) -> Result<Option<f64>> {
    let k = tables.k;
    let tn = seq.t;
    let start = &tables.start;
    let a_col = &tables.a_col;
    let mut scratch = EmissionScratch::default();
    let mut prev = vec![0.0; k];
    let mut curr = vec![0.0; k];
    let mut lb_t = vec![0.0; k];
    let mut ll = 0.0;
    for t in 0..tn {
        prepared.eval_row(seq.row(t), clamp.map(|c| c.row(t)), &mut lb_t, &mut scratch);
        let mt = row_max(&lb_t);
        if mt == f64::NEG_INFINITY {
            return Err(impossible(n, t));
        }
        let mut ct = 0.0;
        for j in 0..k {
            let bt = (lb_t[j] - mt).exp();
            let prior = if t == 0 {
                start[j]
            } else {
                dot_f64(&prev, &a_col[j * k..(j + 1) * k])
            };
            let val = prior * bt;
            if val < f64::MIN_POSITIVE && lb_t[j] > f64::NEG_INFINITY {
                let reachable = if t == 0 {
                    start[j] > 0.0
                } else {
                    let col = &a_col[j * k..(j + 1) * k];
                    (0..k).any(|i| prev[i] > 0.0 && col[i] > 0.0)
                };
                if reachable {
                    return Ok(None);
                }
            }
            curr[j] = val;
            ct += val;
        }
        if ct <= 0.0 {
            return Err(impossible(n, t));
        }
        let inv_c = 1.0 / ct;
        for j in 0..k {
            prev[j] = curr[j] * inv_c;
        }
        ll += ct.ln() + mt;
    }
    Ok(Some(ll))
}

/// Log-space forward-backward on row-major `lb_rm`, reusing backward `exp(lat + e - m_i)` to
/// halve `exp()` calls in `xi_sum`.
pub(crate) fn fb_log_rm(tables: &HmmTables, lb_rm: &[f64], tn: usize, n: usize) -> Result<Pass> {
    let k = tables.k;
    let (la, m_vec, ll) = forward_log_rm_raw(tables, lb_rm, tn).map_err(|t| impossible(n, t))?;
    let lat_row = &tables.lat_row;
    let mut gamma = Mat::zeros(tn, k);
    let gamma_data = gamma.as_mut_slice();
    let mut xi_rm = vec![0.0; k * k];

    if k <= 8 {
        let mut beta_next = [0.0f64; 8];
        let mut beta = [0.0f64; 8];
        let mut tmp = [0.0f64; 8];
        let mut e = [0.0f64; 8];
        let mut sum_i_arr = [0.0f64; 8];
        let mut w_buf = [0.0f64; 64];

        // Last step t = tn - 1.
        {
            let la_last = &la[(tn - 1) * k..tn * k];
            let z = logsumexp_no_nan(la_last);
            for i in 0..k {
                gamma_data[i * tn + (tn - 1)] = (la_last[i] - z).exp();
            }
        }
        for t in (0..tn - 1).rev() {
            let lb_next = &lb_rm[(t + 1) * k..(t + 2) * k];
            let mt1 = m_vec[t + 1];
            for j in 0..k {
                e[j] = (lb_next[j] - mt1) + beta_next[j];
            }
            for i in 0..k {
                let lat_i = &lat_row[i * k..(i + 1) * k];
                let mut mi = f64::NEG_INFINITY;
                for j in 0..k {
                    let v = lat_i[j] + e[j];
                    tmp[j] = v;
                    if v > mi {
                        mi = v;
                    }
                }
                if mi == f64::NEG_INFINITY {
                    beta[i] = f64::NEG_INFINITY;
                    sum_i_arr[i] = 0.0;
                } else {
                    let w_i = &mut w_buf[i * k..(i + 1) * k];
                    let mut sum_i = 0.0;
                    for j in 0..k {
                        let wv = (tmp[j] - mi).exp();
                        w_i[j] = wv;
                        sum_i += wv;
                    }
                    sum_i_arr[i] = sum_i;
                    beta[i] = mi + sum_i.ln();
                }
            }
            let la_t = &la[t * k..(t + 1) * k];
            for i in 0..k {
                tmp[i] = la_t[i] + beta[i];
            }
            let z = logsumexp_no_nan(&tmp[..k]);
            let mut shift = f64::NEG_INFINITY;
            for i in 0..k {
                let g_ti = (tmp[i] - z).exp();
                gamma_data[i * tn + t] = g_ti;
                if beta[i] > shift {
                    shift = beta[i];
                }
                if g_ti > 0.0 && sum_i_arr[i] > 0.0 {
                    let scale = g_ti / sum_i_arr[i];
                    let w_i = &w_buf[i * k..(i + 1) * k];
                    let xi_i = &mut xi_rm[i * k..(i + 1) * k];
                    for j in 0..k {
                        xi_i[j] = scale.mul_add(w_i[j], xi_i[j]);
                    }
                }
            }
            for i in 0..k {
                beta_next[i] = beta[i] - shift;
            }
        }
    } else {
        let mut beta_next = vec![0.0; k];
        let mut beta = vec![0.0; k];
        let mut tmp = vec![0.0; k];
        let mut e = vec![0.0; k];
        let mut sum_i_arr = vec![0.0; k];
        let mut w_buf = vec![0.0; k * k];

        {
            let la_last = &la[(tn - 1) * k..tn * k];
            let z = logsumexp_no_nan(la_last);
            for i in 0..k {
                gamma_data[i * tn + (tn - 1)] = (la_last[i] - z).exp();
            }
        }
        for t in (0..tn - 1).rev() {
            let lb_next = &lb_rm[(t + 1) * k..(t + 2) * k];
            let mt1 = m_vec[t + 1];
            for j in 0..k {
                e[j] = (lb_next[j] - mt1) + beta_next[j];
            }
            for i in 0..k {
                let lat_i = &lat_row[i * k..(i + 1) * k];
                let mut mi = f64::NEG_INFINITY;
                for j in 0..k {
                    let v = lat_i[j] + e[j];
                    tmp[j] = v;
                    if v > mi {
                        mi = v;
                    }
                }
                if mi == f64::NEG_INFINITY {
                    beta[i] = f64::NEG_INFINITY;
                    sum_i_arr[i] = 0.0;
                } else {
                    let w_i = &mut w_buf[i * k..(i + 1) * k];
                    let mut sum_i = 0.0;
                    for j in 0..k {
                        let wv = (tmp[j] - mi).exp();
                        w_i[j] = wv;
                        sum_i += wv;
                    }
                    sum_i_arr[i] = sum_i;
                    beta[i] = mi + sum_i.ln();
                }
            }
            let la_t = &la[t * k..(t + 1) * k];
            for i in 0..k {
                tmp[i] = la_t[i] + beta[i];
            }
            let z = logsumexp_no_nan(&tmp);
            let mut shift = f64::NEG_INFINITY;
            for i in 0..k {
                let g_ti = (tmp[i] - z).exp();
                gamma_data[i * tn + t] = g_ti;
                if beta[i] > shift {
                    shift = beta[i];
                }
                if g_ti > 0.0 && sum_i_arr[i] > 0.0 {
                    let scale = g_ti / sum_i_arr[i];
                    let w_i = &w_buf[i * k..(i + 1) * k];
                    let xi_i = &mut xi_rm[i * k..(i + 1) * k];
                    for j in 0..k {
                        xi_i[j] = scale.mul_add(w_i[j], xi_i[j]);
                    }
                }
            }
            for i in 0..k {
                beta_next[i] = beta[i] - shift;
            }
        }
    }

    let mut xi_sum = Mat::zeros(k, k);
    let xi_data = xi_sum.as_mut_slice();
    for i in 0..k {
        for j in 0..k {
            xi_data[j * k + i] = xi_rm[i * k + j];
        }
    }
    Ok(Pass { ll, gamma, xi_sum })
}

/// Scaled forward pass on row-major `lb_rm`, returning row-major `(alpha, bt, inv_c, ll)` or
/// `Ok(None)` when a reachable filter entry underflows below `f64::MIN_POSITIVE`.
#[allow(clippy::type_complexity)]
fn forward_scaled_rm(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
    n: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>> {
    let k = tables.k;
    let start = &tables.start;
    let a_col = &tables.a_col;
    let mut bt = vec![0.0; tn * k];
    let mut alpha = vec![0.0; tn * k];
    let mut inv_c = vec![0.0; tn];
    let mut ll = 0.0;

    for t in 0..tn {
        let lb_t = &lb_rm[t * k..(t + 1) * k];
        let mt = row_max(lb_t);
        if mt == f64::NEG_INFINITY {
            return Err(impossible(n, t));
        }
        let bt_t = &mut bt[t * k..(t + 1) * k];
        let mut ct = 0.0;
        if t == 0 {
            let alpha_t = &mut alpha[0..k];
            for j in 0..k {
                let b = (lb_t[j] - mt).exp();
                bt_t[j] = b;
                let a = start[j] * b;
                if a < f64::MIN_POSITIVE && lb_t[j] > f64::NEG_INFINITY && start[j] > 0.0 {
                    return Ok(None);
                }
                alpha_t[j] = a;
                ct += a;
            }
        } else {
            let (head, tail) = alpha.split_at_mut(t * k);
            let alpha_prev = &head[(t - 1) * k..t * k];
            let alpha_t = &mut tail[..k];
            for j in 0..k {
                let b = (lb_t[j] - mt).exp();
                bt_t[j] = b;
                let col = &a_col[j * k..(j + 1) * k];
                let prior = dot_f64(alpha_prev, col);
                let a = prior * b;
                if a < f64::MIN_POSITIVE && lb_t[j] > f64::NEG_INFINITY {
                    let reachable = (0..k).any(|i| alpha_prev[i] > 0.0 && col[i] > 0.0);
                    if reachable {
                        return Ok(None);
                    }
                }
                alpha_t[j] = a;
                ct += a;
            }
        }
        if ct <= 0.0 {
            return Err(impossible(n, t));
        }
        let ic = 1.0 / ct;
        inv_c[t] = ic;
        let alpha_t = &mut alpha[t * k..(t + 1) * k];
        for v in alpha_t.iter_mut() {
            *v *= ic;
        }
        ll += ct.ln() + mt;
    }
    Ok(Some((alpha, bt, inv_c, ll)))
}

#[allow(clippy::type_complexity)]
fn forward_scaled_fixed<const K: usize>(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
    n: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)>> {
    let mut start = [0.0f64; K];
    start.copy_from_slice(&tables.start);
    let a_col = &tables.a_col;
    let mut bt = vec![0.0; tn * K];
    let mut alpha = vec![0.0; tn * K];
    let mut inv_c = vec![0.0; tn];
    let mut ll = 0.0;

    for t in 0..tn {
        let lb_t = &lb_rm[t * K..(t + 1) * K];
        let mut mt = lb_t[0];
        for j in 1..K {
            if lb_t[j] > mt {
                mt = lb_t[j];
            }
        }
        if mt == f64::NEG_INFINITY {
            return Err(impossible(n, t));
        }
        let bt_t = &mut bt[t * K..(t + 1) * K];
        let mut ct = 0.0;
        if t == 0 {
            let alpha_t = &mut alpha[0..K];
            for j in 0..K {
                let b = (lb_t[j] - mt).exp();
                bt_t[j] = b;
                let a = start[j] * b;
                if a < f64::MIN_POSITIVE && lb_t[j] > f64::NEG_INFINITY && start[j] > 0.0 {
                    return Ok(None);
                }
                alpha_t[j] = a;
                ct += a;
            }
        } else {
            let (head, tail) = alpha.split_at_mut(t * K);
            let alpha_prev = &head[(t - 1) * K..t * K];
            let alpha_t = &mut tail[..K];
            for j in 0..K {
                let b = (lb_t[j] - mt).exp();
                bt_t[j] = b;
                let col = &a_col[j * K..(j + 1) * K];
                let mut prior = 0.0;
                for i in 0..K {
                    prior = alpha_prev[i].mul_add(col[i], prior);
                }
                let a = prior * b;
                if a < f64::MIN_POSITIVE && lb_t[j] > f64::NEG_INFINITY {
                    let mut reachable = false;
                    for i in 0..K {
                        if alpha_prev[i] > 0.0 && col[i] > 0.0 {
                            reachable = true;
                            break;
                        }
                    }
                    if reachable {
                        return Ok(None);
                    }
                }
                alpha_t[j] = a;
                ct += a;
            }
        }
        if ct <= 0.0 {
            return Err(impossible(n, t));
        }
        let ic = 1.0 / ct;
        inv_c[t] = ic;
        let alpha_t = &mut alpha[t * K..(t + 1) * K];
        for v in alpha_t.iter_mut() {
            *v *= ic;
        }
        ll += ct.ln() + mt;
    }
    Ok(Some((alpha, bt, inv_c, ll)))
}

fn fb_scaled_fixed<const K: usize>(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
    n: usize,
) -> Result<Pass> {
    let Some((alpha, bt, inv_c, ll)) = forward_scaled_fixed::<K>(tables, lb_rm, tn, n)? else {
        return fb_log_rm(tables, lb_rm, tn, n);
    };
    let a_row = &tables.a_row;
    let mut gamma = Mat::zeros(tn, K);
    let gamma_data = gamma.as_mut_slice();
    for i in 0..K {
        gamma_data[i * tn + (tn - 1)] = alpha[(tn - 1) * K + i];
    }

    let mut beta_next = [1.0f64; K];
    let mut beta = [0.0f64; K];
    let mut e = [0.0f64; K];
    let mut acc = [[0.0f64; K]; K];
    let mut a_mat = [[0.0f64; K]; K];
    for i in 0..K {
        a_mat[i].copy_from_slice(&a_row[i * K..(i + 1) * K]);
    }

    for t in (0..tn - 1).rev() {
        let bt_next = &bt[(t + 1) * K..(t + 2) * K];
        let ic = inv_c[t + 1];
        let mut all_finite = true;
        for j in 0..K {
            let ej = bt_next[j] * beta_next[j] * ic;
            e[j] = ej;
            all_finite &= ej.is_finite();
        }
        if !all_finite {
            return fb_log_rm(tables, lb_rm, tn, n);
        }
        let alpha_t = &alpha[t * K..(t + 1) * K];
        for i in 0..K {
            let mut bi = 0.0;
            for j in 0..K {
                bi = a_mat[i][j].mul_add(e[j], bi);
            }
            beta[i] = bi;
            let ai = alpha_t[i];
            gamma_data[i * tn + t] = ai * bi;
            if ai > 0.0 {
                for j in 0..K {
                    acc[i][j] = ai.mul_add(e[j], acc[i][j]);
                }
            }
        }
        beta_next = beta;
    }
    if !beta_next.iter().all(|v| v.is_finite()) {
        return fb_log_rm(tables, lb_rm, tn, n);
    }
    let mut xi_sum = Mat::zeros(K, K);
    let xi_data = xi_sum.as_mut_slice();
    for i in 0..K {
        for j in 0..K {
            let a_ij = a_mat[i][j];
            let v = if a_ij > 0.0 { a_ij * acc[i][j] } else { 0.0 };
            if !v.is_finite() {
                return fb_log_rm(tables, lb_rm, tn, n);
            }
            xi_data[j * K + i] = v;
        }
    }
    if !gamma.iter().all(|v| v.is_finite()) {
        return fb_log_rm(tables, lb_rm, tn, n);
    }
    Ok(Pass { ll, gamma, xi_sum })
}

/// Scaled forward-backward on row-major `lb_rm`, with branchless dot products, deferred
/// multiplication by `A[i, j]`, small-`K` specialization, and exact fallback to `fb_log_rm`.
pub(crate) fn fb_scaled_rm(tables: &HmmTables, lb_rm: &[f64], tn: usize, n: usize) -> Result<Pass> {
    match tables.k {
        2 => return fb_scaled_fixed::<2>(tables, lb_rm, tn, n),
        3 => return fb_scaled_fixed::<3>(tables, lb_rm, tn, n),
        4 => return fb_scaled_fixed::<4>(tables, lb_rm, tn, n),
        _ => {}
    }
    let Some((alpha, bt, inv_c, ll)) = forward_scaled_rm(tables, lb_rm, tn, n)? else {
        return fb_log_rm(tables, lb_rm, tn, n);
    };
    let k = tables.k;
    let a_row = &tables.a_row;
    let mut gamma = Mat::zeros(tn, k);
    let gamma_data = gamma.as_mut_slice();
    let mut acc = vec![0.0; k * k];

    for i in 0..k {
        gamma_data[i * tn + (tn - 1)] = alpha[(tn - 1) * k + i];
    }

    if k <= 8 {
        let mut beta_next = [1.0f64; 8];
        let mut beta = [0.0f64; 8];
        let mut e = [0.0f64; 8];
        let mut acc_arr = [0.0f64; 64];
        for t in (0..tn - 1).rev() {
            let bt_next = &bt[(t + 1) * k..(t + 2) * k];
            let ic = inv_c[t + 1];
            let mut all_finite = true;
            for j in 0..k {
                let ej = bt_next[j] * beta_next[j] * ic;
                e[j] = ej;
                all_finite &= ej.is_finite();
            }
            if !all_finite {
                return fb_log_rm(tables, lb_rm, tn, n);
            }
            let alpha_t = &alpha[t * k..(t + 1) * k];
            for i in 0..k {
                let a_i = &a_row[i * k..(i + 1) * k];
                let mut bi = 0.0;
                for j in 0..k {
                    bi = a_i[j].mul_add(e[j], bi);
                }
                beta[i] = bi;
                let ai = alpha_t[i];
                let g_ti = ai * bi;
                gamma_data[i * tn + t] = g_ti;
                if ai > 0.0 {
                    let acc_i = &mut acc_arr[i * k..(i + 1) * k];
                    for j in 0..k {
                        acc_i[j] = ai.mul_add(e[j], acc_i[j]);
                    }
                }
            }
            beta_next[..k].copy_from_slice(&beta[..k]);
        }
        if !beta_next[..k].iter().all(|v| v.is_finite()) {
            return fb_log_rm(tables, lb_rm, tn, n);
        }
        acc.copy_from_slice(&acc_arr[..k * k]);
    } else {
        let mut beta_next = vec![1.0; k];
        let mut beta = vec![0.0; k];
        let mut e = vec![0.0; k];
        for t in (0..tn - 1).rev() {
            let bt_next = &bt[(t + 1) * k..(t + 2) * k];
            let ic = inv_c[t + 1];
            let mut all_finite = true;
            for j in 0..k {
                let ej = bt_next[j] * beta_next[j] * ic;
                e[j] = ej;
                all_finite &= ej.is_finite();
            }
            if !all_finite {
                return fb_log_rm(tables, lb_rm, tn, n);
            }
            let alpha_t = &alpha[t * k..(t + 1) * k];
            for i in 0..k {
                let a_i = &a_row[i * k..(i + 1) * k];
                let bi = dot_f64(a_i, &e);
                beta[i] = bi;
                let ai = alpha_t[i];
                gamma_data[i * tn + t] = ai * bi;
                if ai > 0.0 {
                    let acc_i = &mut acc[i * k..(i + 1) * k];
                    for j in 0..k {
                        acc_i[j] = ai.mul_add(e[j], acc_i[j]);
                    }
                }
            }
            std::mem::swap(&mut beta, &mut beta_next);
        }
        if !beta_next.iter().all(|v| v.is_finite()) {
            return fb_log_rm(tables, lb_rm, tn, n);
        }
    }

    let mut xi_sum = Mat::zeros(k, k);
    let xi_data = xi_sum.as_mut_slice();
    for i in 0..k {
        for j in 0..k {
            let a_ij = a_row[i * k + j];
            let v = if a_ij > 0.0 {
                a_ij * acc[i * k + j]
            } else {
                0.0
            };
            if !v.is_finite() {
                return fb_log_rm(tables, lb_rm, tn, n);
            }
            xi_data[j * k + i] = v;
        }
    }
    if !gamma.iter().all(|v| v.is_finite()) {
        return fb_log_rm(tables, lb_rm, tn, n);
    }
    Ok(Pass { ll, gamma, xi_sum })
}

pub(crate) fn forward_backward_rm(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
    imp: Implementation,
    n: usize,
) -> Result<Pass> {
    match imp {
        Implementation::Log => fb_log_rm(tables, lb_rm, tn, n),
        Implementation::Scaled => fb_scaled_rm(tables, lb_rm, tn, n),
    }
}

/// Lightweight log-space MAP decoder skipping `xi_sum`, `path_entropy`, and the `T x K` `gamma`
/// matrix allocation.
pub(crate) fn map_decode_rm(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
    n: usize,
) -> Result<Vec<u32>> {
    let k = tables.k;
    let (la, m_vec, _) = forward_log_rm_raw(tables, lb_rm, tn).map_err(|t| impossible(n, t))?;
    let lat_row = &tables.lat_row;
    let mut path = vec![0u32; tn];
    let mut beta_next = vec![0.0; k];
    let mut beta = vec![0.0; k];
    let mut tmp = vec![0.0; k];
    let mut e = vec![0.0; k];
    let mut g_row = vec![0.0; k];

    {
        let la_last = &la[(tn - 1) * k..tn * k];
        let z = logsumexp_no_nan(la_last);
        for i in 0..k {
            g_row[i] = (la_last[i] - z).exp();
        }
        path[tn - 1] = argmax(g_row.iter().copied()) as u32;
    }
    for t in (0..tn - 1).rev() {
        let lb_next = &lb_rm[(t + 1) * k..(t + 2) * k];
        let mt1 = m_vec[t + 1];
        for j in 0..k {
            e[j] = (lb_next[j] - mt1) + beta_next[j];
        }
        for i in 0..k {
            let lat_i = &lat_row[i * k..(i + 1) * k];
            for j in 0..k {
                tmp[j] = lat_i[j] + e[j];
            }
            beta[i] = logsumexp_no_nan(&tmp);
        }
        let la_t = &la[t * k..(t + 1) * k];
        for i in 0..k {
            tmp[i] = la_t[i] + beta[i];
        }
        let z = logsumexp_no_nan(&tmp);
        for i in 0..k {
            g_row[i] = (tmp[i] - z).exp();
        }
        path[t] = argmax(g_row.iter().copied()) as u32;
        let shift = row_max(&beta);
        for i in 0..k {
            beta_next[i] = beta[i] - shift;
        }
    }
    Ok(path)
}

/// Lightweight log-space `ln(gamma)` row-major `T x K` table skipping `xi_sum` and `path_entropy`,
/// used by `Decoder::PosteriorViterbi`.
pub(crate) fn log_gamma_rm(
    tables: &HmmTables,
    lb_rm: &[f64],
    tn: usize,
    n: usize,
) -> Result<Vec<f64>> {
    let k = tables.k;
    let (la, m_vec, _) = forward_log_rm_raw(tables, lb_rm, tn).map_err(|t| impossible(n, t))?;
    let lat_row = &tables.lat_row;
    let mut out = vec![0.0; tn * k];
    let mut beta_next = vec![0.0; k];
    let mut beta = vec![0.0; k];
    let mut tmp = vec![0.0; k];
    let mut e = vec![0.0; k];

    {
        let la_last = &la[(tn - 1) * k..tn * k];
        let z = logsumexp_no_nan(la_last);
        let dst = &mut out[(tn - 1) * k..tn * k];
        for i in 0..k {
            dst[i] = (la_last[i] - z).exp().ln();
        }
    }
    for t in (0..tn - 1).rev() {
        let lb_next = &lb_rm[(t + 1) * k..(t + 2) * k];
        let mt1 = m_vec[t + 1];
        for j in 0..k {
            e[j] = (lb_next[j] - mt1) + beta_next[j];
        }
        for i in 0..k {
            let lat_i = &lat_row[i * k..(i + 1) * k];
            for j in 0..k {
                tmp[j] = lat_i[j] + e[j];
            }
            beta[i] = logsumexp_no_nan(&tmp);
        }
        let la_t = &la[t * k..(t + 1) * k];
        for i in 0..k {
            tmp[i] = la_t[i] + beta[i];
        }
        let z = logsumexp_no_nan(&tmp);
        let dst = &mut out[t * k..(t + 1) * k];
        for i in 0..k {
            dst[i] = (tmp[i] - z).exp().ln();
        }
        let shift = row_max(&beta);
        for i in 0..k {
            beta_next[i] = beta[i] - shift;
        }
    }
    Ok(out)
}

fn path_entropy_rm(tables: &HmmTables, lb_rm: &[f64], tn: usize, pass: &Pass) -> f64 {
    let k = tables.k;
    let gamma_data = pass.gamma.as_slice();
    let xi_data = pass.xi_sum.as_slice();
    let mut e = 0.0;
    for j in 0..k {
        let g0 = gamma_data[j * tn];
        if g0 > 0.0 {
            e += g0 * tables.lpi[j];
        }
        let xi_col = &xi_data[j * k..(j + 1) * k];
        let lat_col = &tables.lat_col[j * k..(j + 1) * k];
        for i in 0..k {
            if xi_col[i] > 0.0 {
                e += xi_col[i] * lat_col[i];
            }
        }
        let g_col = &gamma_data[j * tn..(j + 1) * tn];
        for t in 0..tn {
            if g_col[t] > 0.0 {
                e += g_col[t] * lb_rm[t * k + j];
            }
        }
    }
    pass.ll - e
}

impl Hmm {
    pub(crate) fn tables(&self) -> HmmTables {
        HmmTables::new(&self.start, &self.transition)
    }

    pub fn log_likelihood(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        imp: Implementation,
    ) -> Result<f64> {
        self.check(seq, clamp, 0)?;
        let tables = self.tables();
        let prepared = PreparedEmissions::new(&self.emissions);
        match imp {
            Implementation::Log => {
                forward_log_only(&tables, &prepared, seq, clamp).map_err(|t| impossible(0, t))
            }
            Implementation::Scaled => {
                match forward_scaled_only(&tables, &prepared, seq, clamp, 0)? {
                    Some(ll) => Ok(ll),
                    None => forward_log_only(&tables, &prepared, seq, clamp)
                        .map_err(|t| impossible(0, t)),
                }
            }
        }
    }

    /// As `log_likelihood` in log space, but an impossible sequence scores `-inf` instead of raising.
    pub fn log_likelihood_or_neg_inf(&self, seq: &Sequence, clamp: Option<&Clamp>) -> Result<f64> {
        self.check(seq, clamp, 0)?;
        let tables = self.tables();
        let prepared = PreparedEmissions::new(&self.emissions);
        Ok(forward_log_only(&tables, &prepared, seq, clamp).unwrap_or(f64::NEG_INFINITY))
    }

    pub fn posterior(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        imp: Implementation,
    ) -> Result<Posterior> {
        self.check(seq, clamp, 0)?;
        let tables = self.tables();
        let prepared = PreparedEmissions::new(&self.emissions);
        let mut lb_rm = Vec::new();
        compute_emission_logs_rm(&prepared, seq, clamp, &mut lb_rm);
        let pass = forward_backward_rm(&tables, &lb_rm, seq.t, imp, 0)?;
        let entropy = path_entropy_rm(&tables, &lb_rm, seq.t, &pass);
        Ok(Posterior {
            log_likelihood: pass.ll,
            gamma: pass.gamma,
            xi_sum: pass.xi_sum,
            entropy,
        })
    }

    /// Stream `(seed, [SAMPLE, index])`, `n` draws sequential.
    pub fn sample_posterior(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        n: usize,
        seed: u64,
        index: u64,
    ) -> Result<Vec<Vec<u32>>> {
        self.check(seq, clamp, 0)?;
        let bytes = memory::product(&[seq.t as u64, size_of::<u32>() as u64])
            .and_then(|b| memory::sum(&[b, size_of::<Vec<u32>>() as u64]))
            .and_then(|b| memory::product(&[b, n as u64]));
        memory::check_opt(bytes, None, &format!("{n} posterior paths"))?;
        let tables = self.tables();
        let prepared = PreparedEmissions::new(&self.emissions);
        let mut lb_rm = Vec::new();
        compute_emission_logs_rm(&prepared, seq, clamp, &mut lb_rm);
        let (la, _, _) =
            forward_log_rm_raw(&tables, &lb_rm, seq.t).map_err(|t| impossible(0, t))?;
        let lat_col = &tables.lat_col;
        let tn = seq.t;
        let k = tables.k;
        let mut stream = Stream::new(seed, &[tag::SAMPLE, index]);
        let mut w = vec![0.0; k];
        Ok((0..n)
            .map(|_| {
                let mut path = vec![0u32; tn];
                for t in (0..tn).rev() {
                    let la_t = &la[t * k..(t + 1) * k];
                    if t + 1 < tn {
                        let next_s = path[t + 1] as usize;
                        let col = &lat_col[next_s * k..(next_s + 1) * k];
                        for i in 0..k {
                            w[i] = la_t[i] + col[i];
                        }
                    } else {
                        w.copy_from_slice(la_t);
                    }
                    softmax_in_place(&mut w);
                    path[t] = stream.categorical(&w) as u32;
                }
                path
            })
            .collect())
    }
}
