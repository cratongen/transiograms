use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::error::check_positive;
use transiograms_core::matrix::{check_probabilities, normalise_rows};
use transiograms_core::numerics::{PreparedRate, expm_rate};
use transiograms_core::{Mat, RateMatrix, Result, invalid};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Structure {
    Exponential,
    Spherical,
    Gaussian,
}

impl Structure {
    pub(crate) fn shape(self, r: f64) -> f64 {
        match self {
            Structure::Exponential => 1.0 - (-3.0 * r).exp(),
            Structure::Spherical if r < 1.0 => 1.5 * r - 0.5 * r.powi(3),
            Structure::Spherical => 1.0,
            Structure::Gaussian => 1.0 - (-3.0 * r * r).exp(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub structure: Structure,
    pub range: f64,
    pub nugget: f64,
}

impl Entry {
    /// Entry `(i, j)` of row `i` at lag `h > 0`, before the complement is applied.
    pub(crate) fn value(&self, i: usize, j: usize, p: &[f64], h: f64) -> f64 {
        let g = self.nugget + (1.0 - self.nugget) * self.structure.shape(h / self.range);
        if i == j {
            1.0 - (1.0 - p[i]) * g
        } else {
            g * p[j]
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Model1D {
    Markov {
        proportions: Vec<f64>,
        rates: RateMatrix,
    },
    /// `entries`: k * k, None at the complement entry of each row.
    Entrywise {
        proportions: Vec<f64>,
        entries: Vec<Option<Entry>>,
        complement: Vec<usize>,
    },
}

/// `T(-h) = D^-1 T(h)^T D`, rows renormalised.
pub(crate) fn reverse(t: &Mat, p: &[f64]) -> Mat {
    let k = t.nrows();
    let mut r = Mat::from_fn(k, k, |i, j| p[j] * t[(j, i)] / p[i]);
    normalise_rows(&mut r);
    r
}

/// Converts a row-major `n x n` slice into a column-major `Mat`.
#[inline]
pub(crate) fn rm_to_mat(rm: &[f64], n: usize) -> Mat {
    let mut m = Mat::zeros(n, n);
    let col = m.as_mut_slice();
    for j in 0..n {
        let dst = &mut col[j * n..(j + 1) * n];
        for i in 0..n {
            dst[i] = rm[i * n + j];
        }
    }
    m
}

/// Converts a column-major `n x n` `Mat` into a row-major slice.
#[inline]
pub(crate) fn mat_to_rm(m: &Mat, rm: &mut [f64]) {
    let n = m.nrows();
    let col = m.as_slice();
    for j in 0..n {
        let src = &col[j * n..(j + 1) * n];
        for i in 0..n {
            rm[i * n + j] = src[i];
        }
    }
}

/// Reverses a row-major `k x k` transition matrix `T(h)` into row-major `T(-h) = D^-1 T(h)^T D`
/// with renormalised rows. `src_rm` and `out_rm` must not alias.
#[inline]
pub(crate) fn reverse_rm_into(src_rm: &[f64], p: &[f64], out_rm: &mut [f64]) {
    let k = p.len();
    for i in 0..k {
        let pi = p[i];
        let row = &mut out_rm[i * k..(i + 1) * k];
        let mut sum = 0.0;
        for j in 0..k {
            let v = p[j] * src_rm[j * k + i] / pi;
            row[j] = v;
            sum += v;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// Reverses a row-major `k x k` transition matrix `T(h)` directly into a column-major `Mat`.
#[inline]
pub(crate) fn reverse_rm_to_mat(src_rm: &[f64], p: &[f64]) -> Mat {
    let k = p.len();
    let mut m = Mat::zeros(k, k);
    let col = m.as_mut_slice();
    if k <= 64 {
        let mut inv_sums = [1.0f64; 64];
        for i in 0..k {
            let pi = p[i];
            let mut sum = 0.0;
            for j in 0..k {
                let v = p[j] * src_rm[j * k + i] / pi;
                col[j * k + i] = v;
                sum += v;
            }
            if sum > 0.0 {
                inv_sums[i] = 1.0 / sum;
            }
        }
        for j in 0..k {
            let dst = &mut col[j * k..(j + 1) * k];
            for i in 0..k {
                dst[i] *= inv_sums[i];
            }
        }
    } else {
        let mut inv_sums = vec![1.0f64; k];
        for i in 0..k {
            let pi = p[i];
            let mut sum = 0.0;
            for j in 0..k {
                let v = p[j] * src_rm[j * k + i] / pi;
                col[j * k + i] = v;
                sum += v;
            }
            if sum > 0.0 {
                inv_sums[i] = 1.0 / sum;
            }
        }
        for j in 0..k {
            let dst = &mut col[j * k..(j + 1) * k];
            for i in 0..k {
                dst[i] *= inv_sums[i];
            }
        }
    }
    m
}

/// Normalises each row of a row-major `n x n` transition matrix to sum to 1, clamping to `<= 1.0`.
#[inline]
pub(crate) fn normalise_rows_rm(t: &mut [f64], n: usize) {
    for row in t.chunks_exact_mut(n) {
        let mut sum = 0.0;
        for &v in row.iter() {
            sum += v;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v = (*v * inv).min(1.0);
            }
        }
    }
}

#[inline]
fn matmul_rm_scalar(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    for i in 0..n {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &mut out[i * n..(i + 1) * n];
        let a0 = a_row[0];
        let b0 = &b[0..n];
        for j in 0..n {
            c_row[j] = a0 * b0[j];
        }
        for k in 1..n {
            let ak = a_row[k];
            let bk = &b[k * n..(k + 1) * n];
            for j in 0..n {
                c_row[j] += ak * bk[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rm_4x4_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= 16 && b.len() >= 16 && out.len() >= 16);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = out.as_mut_ptr();
    // SAFETY: lengths >= 16 verified by caller.
    unsafe {
        let b0 = _mm256_loadu_pd(b_ptr);
        let b1 = _mm256_loadu_pd(b_ptr.add(4));
        let b2 = _mm256_loadu_pd(b_ptr.add(8));
        let b3 = _mm256_loadu_pd(b_ptr.add(12));
        for i in 0..4 {
            let ar = a_ptr.add(i * 4);
            let mut c = _mm256_mul_pd(_mm256_broadcast_sd(&*ar), b0);
            c = _mm256_fmadd_pd(_mm256_broadcast_sd(&*ar.add(1)), b1, c);
            c = _mm256_fmadd_pd(_mm256_broadcast_sd(&*ar.add(2)), b2, c);
            c = _mm256_fmadd_pd(_mm256_broadcast_sd(&*ar.add(3)), b3, c);
            _mm256_storeu_pd(c_ptr.add(i * 4), c);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rm_5_to_8_avx2<const K: usize>(a: &[f64], b: &[f64], out: &mut [f64]) {
    use std::arch::x86_64::*;

    debug_assert!((5..=8).contains(&K));
    debug_assert!(a.len() >= K * K && b.len() >= K * K && out.len() >= K * K);
    let tail = K - 4;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = out.as_mut_ptr();
    // SAFETY: K in 5..=8, so [0..4] and [tail..tail+4] are both within [0..K].
    unsafe {
        for i in 0..K {
            let ar = a_ptr.add(i * K);
            let a0 = _mm256_broadcast_sd(&*ar);
            let mut c0 = _mm256_mul_pd(a0, _mm256_loadu_pd(b_ptr));
            let mut c1 = _mm256_mul_pd(a0, _mm256_loadu_pd(b_ptr.add(tail)));
            for k in 1..K {
                let ak = _mm256_broadcast_sd(&*ar.add(k));
                let bk = b_ptr.add(k * K);
                c0 = _mm256_fmadd_pd(ak, _mm256_loadu_pd(bk), c0);
                c1 = _mm256_fmadd_pd(ak, _mm256_loadu_pd(bk.add(tail)), c1);
            }
            let cr = c_ptr.add(i * K);
            _mm256_storeu_pd(cr, c0);
            _mm256_storeu_pd(cr.add(tail), c1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_rm_dyn_avx2(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    use std::arch::x86_64::*;

    debug_assert!(a.len() >= n * n && b.len() >= n * n && out.len() >= n * n);
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = out.as_mut_ptr();
    // SAFETY: all offsets strictly < n * n.
    unsafe {
        for i in 0..n {
            let ar = a_ptr.add(i * n);
            let cr = c_ptr.add(i * n);
            let a0 = *ar;
            let a0_v = _mm256_set1_pd(a0);
            let mut j = 0;
            while j + 4 <= n {
                _mm256_storeu_pd(
                    cr.add(j),
                    _mm256_mul_pd(a0_v, _mm256_loadu_pd(b_ptr.add(j))),
                );
                j += 4;
            }
            while j < n {
                *cr.add(j) = a0 * *b_ptr.add(j);
                j += 1;
            }
            for k in 1..n {
                let ak = *ar.add(k);
                let ak_v = _mm256_set1_pd(ak);
                let bk = b_ptr.add(k * n);
                let mut j = 0;
                while j + 4 <= n {
                    let c0 = _mm256_loadu_pd(cr.add(j));
                    let b0 = _mm256_loadu_pd(bk.add(j));
                    _mm256_storeu_pd(cr.add(j), _mm256_fmadd_pd(ak_v, b0, c0));
                    j += 4;
                }
                while j < n {
                    *cr.add(j) = ak.mul_add(*bk.add(j), *cr.add(j));
                    j += 1;
                }
            }
        }
    }
}

/// Fast row-major `n x n` matrix multiply `out = a * b` with AVX2+FMA dispatch.
#[inline]
pub(crate) fn matmul_rm(a: &[f64], b: &[f64], out: &mut [f64], n: usize) {
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;

    match n {
        0 => {}
        1 => out[0] = a[0] * b[0],
        2 => {
            out[0] = a[0] * b[0] + a[1] * b[2];
            out[1] = a[0] * b[1] + a[1] * b[3];
            out[2] = a[2] * b[0] + a[3] * b[2];
            out[3] = a[2] * b[1] + a[3] * b[3];
        }
        3 => {
            for i in 0..3 {
                let r = i * 3;
                let (a0, a1, a2) = (a[r], a[r + 1], a[r + 2]);
                out[r] = a0 * b[0] + a1 * b[3] + a2 * b[6];
                out[r + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
                out[r + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
            }
        }
        #[cfg(target_arch = "x86_64")]
        4 if avx2 => unsafe { matmul_rm_4x4_avx2(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        5 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<5>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        6 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<6>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        7 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<7>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        8 if avx2 => unsafe { matmul_rm_5_to_8_avx2::<8>(a, b, out) },
        #[cfg(target_arch = "x86_64")]
        _ if avx2 => unsafe { matmul_rm_dyn_avx2(a, b, out, n) },
        _ => {
            let _ = avx2;
            matmul_rm_scalar(a, b, out, n);
        }
    }
}

fn entrywise_raw(p: &[f64], entries: &[Option<Entry>], complement: &[usize], h: f64) -> Mat {
    let k = p.len();
    let mut t = Mat::zeros(k, k);
    for i in 0..k {
        let mut sum = 0.0;
        for j in (0..k).filter(|&j| j != complement[i]) {
            let v = entries[i * k + j]
                .expect("validated entries")
                .value(i, j, p, h);
            t[(i, j)] = v;
            sum += v;
        }
        t[(i, complement[i])] = 1.0 - sum;
    }
    t
}

fn entrywise_into_rm(
    p: &[f64],
    entries: &[Option<Entry>],
    complement: &[usize],
    h: f64,
    out_rm: &mut [f64],
) {
    let k = p.len();
    for i in 0..k {
        let c = complement[i];
        let row = &mut out_rm[i * k..(i + 1) * k];
        let mut sum = 0.0;
        let mut has_neg = false;
        for j in 0..k {
            if j == c {
                continue;
            }
            let v = entries[i * k + j]
                .expect("validated entries")
                .value(i, j, p, h);
            row[j] = v;
            sum += v;
            if v < 0.0 {
                has_neg = true;
            }
        }
        let comp = 1.0 - sum;
        row[c] = comp;
        if comp < 0.0 {
            has_neg = true;
        }
        if has_neg {
            let mut pos_sum = 0.0;
            for v in row.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
                pos_sum += *v;
            }
            for v in row.iter_mut() {
                *v /= pos_sum;
            }
        }
    }
}

impl Model1D {
    /// Proportions = stationary law of `rates`.
    pub fn markov(rates: RateMatrix) -> Result<Self> {
        let proportions = rates.stationary()?;
        Ok(Model1D::Markov { proportions, rates })
    }

    /// Validated on a lag grid up to `max_lag`.
    pub fn entrywise(
        proportions: Vec<f64>,
        entries: Vec<Option<Entry>>,
        complement: Vec<usize>,
        max_lag: f64,
    ) -> Result<Self> {
        let k = proportions.len();
        check_probabilities(&proportions, k)?;
        if entries.len() != k * k {
            return invalid(format!(
                "give k * k = {} entries, not {}",
                k * k,
                entries.len()
            ));
        }
        if complement.len() != k {
            return invalid(format!(
                "give {k} complement columns, not {}",
                complement.len()
            ));
        }
        if let Some(i) = complement.iter().position(|&c| c >= k) {
            return invalid(format!(
                "complement column {} of row {i} is not a category of {k}",
                complement[i]
            ));
        }
        check_positive(max_lag, "max_lag")?;
        for i in 0..k {
            for j in 0..k {
                match (&entries[i * k + j], j == complement[i]) {
                    (Some(_), true) => {
                        return invalid(format!(
                            "entry ({i}, {j}) is the complement of row {i} and must be None"
                        ));
                    }
                    (None, false) => return invalid(format!("entry ({i}, {j}) is missing")),
                    (Some(e), false) => {
                        if !(e.range > 0.0 && e.range.is_finite()) {
                            return invalid(format!(
                                "entry ({i}, {j}) range {} must be positive and finite",
                                e.range
                            ));
                        }
                        if !(0.0..1.0).contains(&e.nugget) {
                            return invalid(format!(
                                "entry ({i}, {j}) nugget {} must be in [0, 1)",
                                e.nugget
                            ));
                        }
                    }
                    (None, true) => {}
                }
            }
        }
        let lags = (1..=1000)
            .map(|l| max_lag * l as f64 / 1000.0)
            .chain([1e4 * max_lag]);
        for h in lags {
            for i in 0..k {
                let c = complement[i];
                let mut sum = 0.0;
                let mut first_neg: Option<(usize, f64)> = None;
                for j in 0..k {
                    if j == c {
                        continue;
                    }
                    let v =
                        entries[i * k + j]
                            .expect("validated entries")
                            .value(i, j, &proportions, h);
                    sum += v;
                    if v < -1e-15 && first_neg.is_none() {
                        first_neg = Some((j, v));
                    }
                }
                let comp = 1.0 - sum;
                if comp < -1e-15 && first_neg.is_none_or(|(j, _)| c < j) {
                    first_neg = Some((c, comp));
                }
                if let Some((j, v)) = first_neg {
                    return invalid(format!(
                        "entrywise model is negative at entry ({i}, {j}), h = {h}: {v}"
                    ));
                }
            }
        }
        Ok(Model1D::Entrywise {
            proportions,
            entries,
            complement,
        })
    }

    /// `h < 0` by the reversal identity; `|h| = inf` gives the sill `1 p^T`, NaN `h` a NaN matrix.
    pub fn transition(&self, h: f64) -> Mat {
        let k = self.proportions().len();
        if h == 0.0 {
            return Mat::identity(k, k);
        }
        if h.is_nan() {
            return Mat::from_element(k, k, f64::NAN);
        }
        if h.is_infinite() {
            return Mat::from_fn(k, k, |_, j| self.proportions()[j]);
        }
        if h < 0.0 {
            return reverse(&self.transition(-h), self.proportions());
        }
        match self {
            Model1D::Markov { rates, .. } => expm_rate(rates.matrix(), h),
            Model1D::Entrywise {
                proportions,
                entries,
                complement,
            } => {
                let mut t = entrywise_raw(proportions, entries, complement, h);
                for mut row in t.row_iter_mut() {
                    if row.iter().any(|&v| v < 0.0) {
                        row.iter_mut().for_each(|v| *v = v.max(0.0));
                        let sum: f64 = row.iter().sum();
                        row /= sum;
                    }
                }
                t
            }
        }
    }

    /// Evaluates `transition(h)` for every lag in `hs`, writing contiguous row-major `(n, k, k)`
    /// entries into `out_rm`.
    pub fn transition_batch_into(&self, hs: &[f64], out_rm: &mut [f64]) {
        let k = self.proportions().len();
        let kk = k * k;
        assert_eq!(
            out_rm.len(),
            hs.len() * kk,
            "out_rm must have hs.len() * k * k entries"
        );
        if hs.is_empty() || k == 0 {
            return;
        }
        match self {
            Model1D::Markov { proportions, rates } => {
                let prepared = PreparedRate::from_rate_matrix(rates.matrix());
                let eval_one = |h: f64, dst: &mut [f64]| {
                    if h == 0.0 {
                        dst.fill(0.0);
                        for i in 0..k {
                            dst[i * k + i] = 1.0;
                        }
                    } else if h.is_nan() {
                        dst.fill(f64::NAN);
                    } else if h.is_infinite() {
                        for row in dst.chunks_exact_mut(k) {
                            row.copy_from_slice(proportions);
                        }
                    } else if h < 0.0 {
                        if k <= 8 {
                            let mut tmp = [0.0f64; 64];
                            prepared.eval_into(-h, &mut tmp[..kk]);
                            reverse_rm_into(&tmp[..kk], proportions, dst);
                        } else {
                            let mut tmp = vec![0.0f64; kk];
                            prepared.eval_into(-h, &mut tmp);
                            reverse_rm_into(&tmp, proportions, dst);
                        }
                    } else {
                        prepared.eval_into(h, dst);
                    }
                };
                if hs.len() >= 32 {
                    out_rm
                        .par_chunks_exact_mut(kk)
                        .zip(hs.par_iter())
                        .for_each(|(dst, &h)| eval_one(h, dst));
                } else {
                    for (dst, &h) in out_rm.chunks_exact_mut(kk).zip(hs) {
                        eval_one(h, dst);
                    }
                }
            }
            Model1D::Entrywise {
                proportions,
                entries,
                complement,
            } => {
                let eval_one = |h: f64, dst: &mut [f64]| {
                    if h == 0.0 {
                        dst.fill(0.0);
                        for i in 0..k {
                            dst[i * k + i] = 1.0;
                        }
                    } else if h.is_nan() {
                        dst.fill(f64::NAN);
                    } else if h.is_infinite() {
                        for row in dst.chunks_exact_mut(k) {
                            row.copy_from_slice(proportions);
                        }
                    } else if h < 0.0 {
                        if k <= 8 {
                            let mut tmp = [0.0f64; 64];
                            entrywise_into_rm(proportions, entries, complement, -h, &mut tmp[..kk]);
                            reverse_rm_into(&tmp[..kk], proportions, dst);
                        } else {
                            let mut tmp = vec![0.0f64; kk];
                            entrywise_into_rm(proportions, entries, complement, -h, &mut tmp);
                            reverse_rm_into(&tmp, proportions, dst);
                        }
                    } else {
                        entrywise_into_rm(proportions, entries, complement, h, dst);
                    }
                };
                if hs.len() >= 256 {
                    out_rm
                        .par_chunks_exact_mut(kk)
                        .zip(hs.par_iter())
                        .for_each(|(dst, &h)| eval_one(h, dst));
                } else {
                    for (dst, &h) in out_rm.chunks_exact_mut(kk).zip(hs) {
                        eval_one(h, dst);
                    }
                }
            }
        }
    }

    pub fn proportions(&self) -> &[f64] {
        match self {
            Model1D::Markov { proportions, .. } | Model1D::Entrywise { proportions, .. } => {
                proportions
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_batch_into_matches_scalar_markov_and_entrywise() {
        let p = [0.5, 0.3, 0.2];
        let partial =
            Mat::from_row_slice(3, 3, &[-0.25, 0.15, 0.0, 0.35, -0.5, 0.0, 0.0, 0.0, 0.0]);
        let r = RateMatrix::from_partial(&partial, &p, 2).unwrap();
        let markov = Model1D::markov(r).unwrap();

        let e = |structure, range| {
            Some(Entry {
                structure,
                range,
                nugget: 0.0,
            })
        };
        let ew = Model1D::entrywise(
            p.to_vec(),
            vec![
                None,
                e(Structure::Exponential, 6.0),
                e(Structure::Spherical, 8.0),
                e(Structure::Gaussian, 5.0),
                None,
                e(Structure::Exponential, 4.0),
                e(Structure::Spherical, 7.0),
                e(Structure::Exponential, 3.0),
                None,
            ],
            vec![0, 1, 2],
            100.0,
        )
        .unwrap();

        let mut hs: Vec<f64> = (-20..=20).map(|i| i as f64 * 0.35).collect();
        hs.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);

        for model in [&markov, &ew] {
            let k = model.proportions().len();
            let mut out = vec![0.0f64; hs.len() * k * k];
            model.transition_batch_into(&hs, &mut out);
            for (idx, &h) in hs.iter().enumerate() {
                let expected = model.transition(h);
                let got = &out[idx * k * k..(idx + 1) * k * k];
                for i in 0..k {
                    for j in 0..k {
                        let a = got[i * k + j];
                        let b = expected[(i, j)];
                        if b.is_nan() {
                            assert!(a.is_nan(), "expected NaN at h={h}");
                        } else {
                            assert!((a - b).abs() < 1e-13, "h={h} ({i},{j}): {a} vs {b}");
                        }
                    }
                }
            }
        }
    }
}
