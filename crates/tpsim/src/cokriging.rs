use std::mem::size_of;

use rayon::prelude::*;
use transiograms_core::numerics::argmax;
use transiograms_core::{Code, Grid, MISSING, Mat, Prediction, Result, Snapped, invalid, memory};
use transiograms_transiogram::TransitionModel;

use crate::Options;
use crate::search::{Neighbourhood, SparseIndex};

const PREDICT_BLOCK: usize = 1024;
const CACHE_SLOTS_SMALL_K: usize = 256;
const CACHE_SLOTS_LARGE_K: usize = 64;

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Reverses row-major `T(h)` into row-major `T(-h) = D^-1 T(h)^T D` with renormalised rows.
#[inline]
fn reverse_rm_into(src_rm: &[f64], p: &[f64], out_rm: &mut [f64]) {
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

/// Maps a non-zero offset `d` to its canonical positive half-space representative `d_pos`
/// (first non-zero entry of `(dz, dy, dx)` is positive) and whether `d == -d_pos`.
#[inline]
fn canonical_offset(d: [i64; 3]) -> ([i64; 3], bool) {
    let positive = d[2] > 0 || (d[2] == 0 && (d[1] > 0 || (d[1] == 0 && d[0] > 0)));
    if positive {
        (d, false)
    } else {
        ([-d[0], -d[1], -d[2]], true)
    }
}

#[inline]
fn cache_slot(d: [i64; 3], mask: usize) -> usize {
    let mut h = (d[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (d[1] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (d[2] as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 27)) as usize) & mask
}

/// Deterministic direct-mapped cache for out-of-table pairwise lags.
///
/// Keyed by canonical positive sign `zyx(d) > 0`, computing `T(d_pos)` via `PreparedModel` and
/// deriving `T(-d_pos)` via detailed-balance reversal, so cache hits and misses always produce
/// bit-identical matrices independent of thread scheduling or eviction history.
struct OutOfTableCache {
    slots: usize,
    kk: usize,
    keys: Vec<[i64; 3]>,
    pos: Vec<f64>,
    neg: Vec<f64>,
}

impl OutOfTableCache {
    fn new(k: usize) -> Self {
        let slots = if k <= 8 {
            CACHE_SLOTS_SMALL_K
        } else {
            CACHE_SLOTS_LARGE_K
        };
        Self {
            slots,
            kk: k * k,
            keys: Vec::new(),
            pos: Vec::new(),
            neg: Vec::new(),
        }
    }

    pub(crate) fn estimate_bytes(k: usize) -> u64 {
        if k == 0 {
            return 0;
        }
        let slots = if k <= 8 {
            CACHE_SLOTS_SMALL_K as u64
        } else {
            CACHE_SLOTS_LARGE_K as u64
        };
        let kk = (k as u64).saturating_mul(k as u64);
        slots.saturating_mul(
            (size_of::<[i64; 3]>() as u64)
                .saturating_add(kk.saturating_mul(2 * size_of::<f64>() as u64)),
        )
    }

    #[inline]
    fn ensure_init(&mut self) {
        if self.keys.is_empty() && self.kk > 0 {
            self.keys = vec![[0; 3]; self.slots];
            self.pos = vec![0.0; self.slots * self.kk];
            self.neg = vec![0.0; self.slots * self.kk];
        }
    }

    /// Returns `(T(d), T(-d))` as row-major slices of length `k * k`. `d` must be non-zero.
    #[inline]
    fn get_pair(&mut self, nb: &Neighbourhood<'_>, d: [i64; 3]) -> Result<(&[f64], &[f64])> {
        self.ensure_init();
        let (d_pos, flipped) = canonical_offset(d);
        let slot = cache_slot(d_pos, self.slots - 1);
        let start = slot * self.kk;
        let end = start + self.kk;
        if self.keys[slot] != d_pos {
            nb.prep
                .transition_into(nb.grid.lag(d_pos), &mut self.pos[start..end])?;
            reverse_rm_into(
                &self.pos[start..end],
                &nb.model.proportions,
                &mut self.neg[start..end],
            );
            self.keys[slot] = d_pos;
        }
        let pos_slice = &self.pos[start..end];
        let neg_slice = &self.neg[start..end];
        if flipped {
            Ok((neg_slice, pos_slice))
        } else {
            Ok((pos_slice, neg_slice))
        }
    }
}

/// Reusable zero-allocation scratch workspace for grid cokriging solves.
pub(crate) struct CokrigingWorkspace {
    pub data: Vec<(usize, [i64; 3], Code)>,
    at: Vec<f64>,
    lu: Vec<f64>,
    piv: Vec<usize>,
    rhs: Vec<f64>,
    y: Vec<f64>,
    r_buf: Vec<f64>,
    dy_buf: Vec<f64>,
    hager_v: Vec<f64>,
    hager_w: Vec<f64>,
    hager_z: Vec<f64>,
    col_sums: Vec<f64>,
    cache: OutOfTableCache,
    use_avx2_fma: bool,
}

impl CokrigingWorkspace {
    pub fn new(max_data: usize, k: usize) -> Self {
        let m_max = if max_data == 0 || k == 0 {
            0
        } else {
            max_data
                .saturating_mul(k.saturating_sub(1))
                .saturating_add(1)
        };
        Self {
            data: Vec::with_capacity(max_data),
            at: vec![0.0; m_max * m_max],
            lu: vec![0.0; m_max * m_max],
            piv: vec![0; m_max],
            rhs: vec![0.0; m_max],
            y: vec![0.0; m_max],
            r_buf: vec![0.0; m_max],
            dy_buf: vec![0.0; m_max],
            hager_v: vec![0.0; m_max],
            hager_w: vec![0.0; m_max],
            hager_z: vec![0.0; m_max],
            col_sums: vec![0.0; m_max],
            cache: OutOfTableCache::new(k),
            use_avx2_fma: has_avx2_fma(),
        }
    }

    pub(crate) fn cache_bytes(k: usize) -> u64 {
        OutOfTableCache::estimate_bytes(k)
    }

    #[inline]
    fn ensure_m(&mut self, m: usize) {
        let mm = m * m;
        if self.at.len() < mm {
            self.at.resize(mm, 0.0);
            self.lu.resize(mm, 0.0);
        }
        if self.piv.len() < m {
            self.piv.resize(m, 0);
            self.rhs.resize(m, 0.0);
            self.y.resize(m, 0.0);
            self.r_buf.resize(m, 0.0);
            self.dy_buf.resize(m, 0.0);
            self.hager_v.resize(m, 0.0);
            self.hager_w.resize(m, 0.0);
            self.hager_z.resize(m, 0.0);
            self.col_sums.resize(m, 0.0);
        }
    }

    /// Solves `AT * y = rhs` (`m x m` row-major in `self.at[..m*m]`, RHS in `self.rhs[..m]`)
    /// into `self.y[..m]`, using fast LU with partial pivoting + rigorous condition and residual
    /// guard, falling back to truncated SVD whenever the system is singular, near-singular, or
    /// close to the `svd_cutoff` threshold.
    fn solve_transpose(&mut self, m: usize, svd_cutoff: f64) -> Result<()> {
        let ok = if self.use_avx2_fma {
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: `self.use_avx2_fma` was checked via `is_x86_feature_detected!`.
                unsafe { self.try_lu_solve_avx2_fma(m, svd_cutoff) }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                self.try_lu_solve_scalar(m, svd_cutoff)
            }
        } else {
            self.try_lu_solve_scalar(m, svd_cutoff)
        };
        if ok {
            return Ok(());
        }
        // Fallback: 1-RHS truncated SVD with 2 steps of iterative refinement.
        svd_solve_transpose(
            &self.at[..m * m],
            &self.rhs[..m],
            m,
            svd_cutoff,
            &mut self.y[..m],
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn try_lu_solve_avx2_fma(&mut self, m: usize, svd_cutoff: f64) -> bool {
        let mm = m * m;
        self.lu[..mm].copy_from_slice(&self.at[..mm]);
        // SAFETY: caller verified AVX2 and FMA support.
        if !unsafe { lu_factor_avx2_fma(&mut self.lu[..mm], &mut self.piv[..m], m) } {
            return false;
        }
        self.finish_lu_solve_and_guard(m, svd_cutoff)
    }

    fn try_lu_solve_scalar(&mut self, m: usize, svd_cutoff: f64) -> bool {
        let mm = m * m;
        self.lu[..mm].copy_from_slice(&self.at[..mm]);
        if !lu_factor_scalar(&mut self.lu[..mm], &mut self.piv[..m], m) {
            return false;
        }
        self.finish_lu_solve_and_guard(m, svd_cutoff)
    }

    #[inline(always)]
    fn finish_lu_solve_and_guard(&mut self, m: usize, svd_cutoff: f64) -> bool {
        let mm = m * m;
        let mut min_u = f64::INFINITY;
        let mut max_u = 0.0f64;
        for i in 0..m {
            let u = self.lu[i * m + i].abs();
            min_u = min_u.min(u);
            max_u = max_u.max(u);
        }
        if !(min_u > 0.0 && max_u.is_finite()) {
            return false;
        }
        lu_solve(
            &self.lu[..mm],
            &self.piv[..m],
            m,
            &self.rhs[..m],
            &mut self.y[..m],
        );
        if !self.y[..m].iter().all(|v| v.is_finite()) {
            return false;
        }
        let (norm1_at, norm_inf_at) = matrix_norms(&self.at[..mm], m, &mut self.col_sums[..m]);
        let mut res_inf = residual_inf(
            &self.at[..mm],
            m,
            &self.y[..m],
            &self.rhs[..m],
            &mut self.r_buf[..m],
        );
        let mut y_inf = vec_inf(&self.y[..m]);
        let mut scale = norm_inf_at * y_inf + 1.0;
        if res_inf > 1e-12 * scale && res_inf < 1e-6 * scale {
            lu_solve(
                &self.lu[..mm],
                &self.piv[..m],
                m,
                &self.r_buf[..m],
                &mut self.dy_buf[..m],
            );
            if self.dy_buf[..m].iter().all(|v| v.is_finite()) {
                for i in 0..m {
                    self.y[i] += self.dy_buf[i];
                }
                res_inf = residual_inf(
                    &self.at[..mm],
                    m,
                    &self.y[..m],
                    &self.rhs[..m],
                    &mut self.r_buf[..m],
                );
                y_inf = vec_inf(&self.y[..m]);
                scale = norm_inf_at * y_inf + 1.0;
            }
        }
        if !(res_inf.is_finite() && res_inf <= 1e-12 * scale) {
            return false;
        }
        let inv_norm1 = est_inv_1norm(
            &self.lu[..mm],
            &self.piv[..m],
            m,
            &mut self.hager_v[..m],
            &mut self.hager_w[..m],
            &mut self.hager_z[..m],
            &mut self.r_buf[..m],
            &mut self.dy_buf[..m],
        );
        let kappa_1 = norm1_at * inv_norm1;
        let cutoff_ok = svd_cutoff == 0.0 || kappa_1 * (m as f64) * svd_cutoff < 0.05;
        kappa_1.is_finite() && kappa_1 < 1e10 && cutoff_ok
    }
}

/// Scalar in-place LU factorization with partial pivoting (`P * A = L * U`) in row-major `lu`.
fn lu_factor_scalar(lu: &mut [f64], piv: &mut [usize], m: usize) -> bool {
    for (i, slot) in piv.iter_mut().enumerate().take(m) {
        *slot = i;
    }
    for col in 0..m {
        let mut p = col;
        let mut max_val = lu[col * m + col].abs();
        for row in (col + 1)..m {
            let v = lu[row * m + col].abs();
            if v > max_val {
                max_val = v;
                p = row;
            }
        }
        if !(max_val > 0.0 && max_val.is_finite()) {
            return false;
        }
        if p != col {
            piv.swap(col, p);
            let r0 = col * m;
            let r1 = p * m;
            for j in 0..m {
                lu.swap(r0 + j, r1 + j);
            }
        }
        let inv_piv = 1.0 / lu[col * m + col];
        let rem_start = col + 1;
        let rem = m - rem_start;
        if rem == 0 {
            continue;
        }
        let (top, bot) = lu.split_at_mut((col + 1) * m);
        let piv_row = &top[col * m + rem_start..(col + 1) * m];
        for r_off in 0..rem {
            let row_slice = &mut bot[r_off * m..(r_off + 1) * m];
            let factor = row_slice[col] * inv_piv;
            row_slice[col] = factor;
            if factor == 0.0 {
                continue;
            }
            let dst = &mut row_slice[rem_start..];
            for j in 0..rem {
                dst[j] -= factor * piv_row[j];
            }
        }
    }
    true
}

/// AVX2+FMA accelerated in-place LU factorization with partial pivoting in row-major `lu`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn lu_factor_avx2_fma(lu: &mut [f64], piv: &mut [usize], m: usize) -> bool {
    use std::arch::x86_64::*;

    for (i, slot) in piv.iter_mut().enumerate().take(m) {
        *slot = i;
    }
    for col in 0..m {
        let mut p = col;
        let mut max_val = lu[col * m + col].abs();
        for row in (col + 1)..m {
            let v = lu[row * m + col].abs();
            if v > max_val {
                max_val = v;
                p = row;
            }
        }
        if !(max_val > 0.0 && max_val.is_finite()) {
            return false;
        }
        if p != col {
            piv.swap(col, p);
            let r0 = col * m;
            let r1 = p * m;
            for j in 0..m {
                lu.swap(r0 + j, r1 + j);
            }
        }
        let inv_piv = 1.0 / lu[col * m + col];
        let rem_start = col + 1;
        let rem = m - rem_start;
        if rem == 0 {
            continue;
        }
        let (top, bot) = lu.split_at_mut((col + 1) * m);
        let piv_row = &top[col * m + rem_start..(col + 1) * m];
        for r_off in 0..rem {
            let row_slice = &mut bot[r_off * m..(r_off + 1) * m];
            let factor = row_slice[col] * inv_piv;
            row_slice[col] = factor;
            if factor == 0.0 {
                continue;
            }
            let dst = &mut row_slice[rem_start..];
            let mut j = 0usize;
            let vf = _mm256_set1_pd(factor);
            // SAFETY: `j + 8 <= rem` and `j + 4 <= rem` stay strictly within `piv_row` and `dst`.
            unsafe {
                while j + 8 <= rem {
                    let s0 = _mm256_loadu_pd(piv_row.as_ptr().add(j));
                    let s1 = _mm256_loadu_pd(piv_row.as_ptr().add(j + 4));
                    let d0 = _mm256_loadu_pd(dst.as_ptr().add(j));
                    let d1 = _mm256_loadu_pd(dst.as_ptr().add(j + 4));
                    _mm256_storeu_pd(dst.as_mut_ptr().add(j), _mm256_fnmadd_pd(vf, s0, d0));
                    _mm256_storeu_pd(dst.as_mut_ptr().add(j + 4), _mm256_fnmadd_pd(vf, s1, d1));
                    j += 8;
                }
                while j + 4 <= rem {
                    let s0 = _mm256_loadu_pd(piv_row.as_ptr().add(j));
                    let d0 = _mm256_loadu_pd(dst.as_ptr().add(j));
                    _mm256_storeu_pd(dst.as_mut_ptr().add(j), _mm256_fnmadd_pd(vf, s0, d0));
                    j += 4;
                }
            }
            while j < rem {
                dst[j] = (-factor).mul_add(piv_row[j], dst[j]);
                j += 1;
            }
        }
    }
    true
}

/// Solves `B * x = b` given `P * B = L * U` in `lu` and `piv`.
#[inline(always)]
fn lu_solve(lu: &[f64], piv: &[usize], m: usize, b: &[f64], x: &mut [f64]) {
    for i in 0..m {
        let mut s = b[piv[i]];
        let row = &lu[i * m..i * m + i];
        for j in 0..i {
            s -= row[j] * x[j];
        }
        x[i] = s;
    }
    for i in (0..m).rev() {
        let row = &lu[i * m..(i + 1) * m];
        let mut s = x[i];
        for j in (i + 1)..m {
            s -= row[j] * x[j];
        }
        x[i] = s / row[i];
    }
}

/// Solves `B^T * z = rhs` (`U^T * L^T * P * z = rhs`) given `P * B = L * U`.
#[inline(always)]
fn lu_solve_transpose(
    lu: &[f64],
    piv: &[usize],
    m: usize,
    rhs: &[f64],
    z: &mut [f64],
    tmp: &mut [f64],
) {
    tmp[..m].copy_from_slice(&rhs[..m]);
    // Forward solve `U^T * t = rhs`.
    for i in 0..m {
        let row = &lu[i * m..(i + 1) * m];
        let ti = tmp[i] / row[i];
        tmp[i] = ti;
        for j in (i + 1)..m {
            tmp[j] -= row[j] * ti;
        }
    }
    // Backward solve `L^T * u = t`.
    for i in (0..m).rev() {
        let row = &lu[i * m..i * m + i];
        let ui = tmp[i];
        for j in 0..i {
            tmp[j] -= row[j] * ui;
        }
    }
    // Undo row permutation: `(P * z)[i] = z[piv[i]] = u[i]`.
    for i in 0..m {
        z[piv[i]] = tmp[i];
    }
}

/// Returns `(||A||_1, ||A||_inf)` for row-major `m x m` matrix `a`.
#[inline(always)]
fn matrix_norms(a: &[f64], m: usize, col_sums: &mut [f64]) -> (f64, f64) {
    col_sums[..m].fill(0.0);
    let mut norm_inf = 0.0f64;
    for i in 0..m {
        let row = &a[i * m..(i + 1) * m];
        let mut row_sum = 0.0f64;
        for j in 0..m {
            let v = row[j].abs();
            row_sum += v;
            col_sums[j] += v;
        }
        if row_sum > norm_inf {
            norm_inf = row_sum;
        }
    }
    let norm1 = col_sums[..m].iter().copied().fold(0.0f64, f64::max);
    (norm1, norm_inf)
}

#[inline]
fn vec_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()))
}

/// Computes `r = rhs - a * y` and returns `||r||_inf`.
#[inline(always)]
fn residual_inf(a: &[f64], m: usize, y: &[f64], rhs: &[f64], r: &mut [f64]) -> f64 {
    let mut max_r = 0.0f64;
    for i in 0..m {
        let row = &a[i * m..(i + 1) * m];
        let mut dot = 0.0f64;
        for j in 0..m {
            dot += row[j] * y[j];
        }
        let ri = rhs[i] - dot;
        r[i] = ri;
        let ar = ri.abs();
        if ar > max_r || ar.is_nan() {
            max_r = ar;
        }
    }
    max_r
}

/// Hager/Higham 1-norm estimate of `||B^{-1}||_1` from its LU factorization (at most 2 iterations).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn est_inv_1norm(
    lu: &[f64],
    piv: &[usize],
    m: usize,
    v: &mut [f64],
    w: &mut [f64],
    z: &mut [f64],
    xi: &mut [f64],
    tmp: &mut [f64],
) -> f64 {
    let inv_m = 1.0 / m as f64;
    v[..m].fill(inv_m);
    lu_solve(lu, piv, m, v, w);
    let mut gamma = 0.0f64;
    for &wi in w.iter().take(m) {
        if !wi.is_finite() {
            return f64::INFINITY;
        }
        gamma += wi.abs();
    }
    if m <= 1 {
        return gamma;
    }
    for _ in 0..2 {
        for i in 0..m {
            xi[i] = if w[i] >= 0.0 { 1.0 } else { -1.0 };
        }
        lu_solve_transpose(lu, piv, m, xi, z, tmp);
        let mut dot = 0.0f64;
        let mut j_max = 0usize;
        let mut z_max = -1.0f64;
        for i in 0..m {
            let zi = z[i];
            if !zi.is_finite() {
                return f64::INFINITY;
            }
            dot += zi * v[i];
            let az = zi.abs();
            if az > z_max {
                z_max = az;
                j_max = i;
            }
        }
        if z_max <= dot {
            break;
        }
        v[..m].fill(0.0);
        v[j_max] = 1.0;
        lu_solve(lu, piv, m, v, w);
        let mut gamma_new = 0.0f64;
        for &wi in w.iter().take(m) {
            if !wi.is_finite() {
                return f64::INFINITY;
            }
            gamma_new += wi.abs();
        }
        if gamma_new <= gamma {
            break;
        }
        gamma = gamma_new;
    }
    gamma
}

/// 1-RHS truncated SVD fallback matching the exact `svd_cutoff * sigma_max` rule and 2 refinement
/// steps.
fn svd_solve_transpose(
    at: &[f64],
    rhs: &[f64],
    m: usize,
    svd_cutoff: f64,
    y_out: &mut [f64],
) -> Result<()> {
    let at_mat = Mat::from_row_slice(m, m, &at[..m * m]);
    let rhs_vec = nalgebra::DVector::from_column_slice(&rhs[..m]);
    let svd = at_mat.clone().svd(true, true);
    let sigma_max = svd.singular_values.iter().copied().fold(0.0, f64::max);
    let eps = svd_cutoff * sigma_max;
    let mut y_vec = svd.solve(&rhs_vec, eps).or_else(|_| {
        transiograms_core::convergence("cokriging system could not be solved by SVD")
    })?;
    for _ in 0..2 {
        let residual = &rhs_vec - &at_mat * &y_vec;
        y_vec += svd.solve(&residual, eps).or_else(|_| {
            transiograms_core::convergence("cokriging system could not be solved by SVD")
        })?;
    }
    if !y_vec.iter().all(|v| v.is_finite()) {
        return transiograms_core::convergence("cokriging system could not be solved by SVD");
    }
    y_out[..m].copy_from_slice(y_vec.as_slice());
    Ok(())
}

/// Block weights `W` (nK x K) of `sum_beta T(x_beta - x_alpha) W_beta = T(x_0 - x_alpha)`.
/// Retained for direct algebraic testing of full weight blocks (`screening_on_a_line`).
#[cfg(test)]
pub(crate) fn weights<A, B>(
    p: &[f64],
    n: usize,
    free: usize,
    between: impl Fn(usize, usize) -> A,
    to_target: impl Fn(usize) -> B,
    svd_cutoff: f64,
) -> Result<Mat>
where
    A: std::borrow::Borrow<Mat>,
    B: std::borrow::Borrow<Mat>,
{
    let k = p.len();
    let q = argmax(p.iter().copied());
    let keep: Vec<usize> = (0..n * k)
        .filter(|&i| i / k == free || i % k != q)
        .collect();
    let mut position = vec![usize::MAX; n * k];
    for (r, &i) in keep.iter().enumerate() {
        position[i] = r;
    }
    let m = keep.len();
    let mut a = Mat::zeros(m, m);
    let mut b = Mat::zeros(m, k);
    for alpha in 0..n {
        for beta in 0..n {
            let t = between(alpha, beta);
            let t = t.borrow();
            for i in 0..k {
                let r = position[alpha * k + i];
                if r == usize::MAX {
                    continue;
                }
                for j in 0..k {
                    let c = position[beta * k + j];
                    if c != usize::MAX {
                        a[(r, c)] = t[(i, j)];
                    }
                }
            }
        }
        let t = to_target(alpha);
        let t = t.borrow();
        for i in 0..k {
            let r = position[alpha * k + i];
            if r != usize::MAX {
                for j in 0..k {
                    b[(r, j)] = t[(i, j)];
                }
            }
        }
    }
    let svd = a.clone().svd(true, true);
    let sigma_max = svd.singular_values.iter().copied().fold(0.0, f64::max);
    let eps = svd_cutoff * sigma_max;
    let failed = || transiograms_core::convergence("cokriging system could not be solved by SVD");
    let mut reduced = svd.solve(&b, eps).or_else(|_| failed())?;
    for _ in 0..2 {
        let residual = &b - &a * &reduced;
        reduced += svd.solve(&residual, eps).or_else(|_| failed())?;
    }
    if !reduced.iter().all(|v| v.is_finite()) {
        return failed();
    }
    let mut w = Mat::zeros(n * k, k);
    for (r, &i) in keep.iter().enumerate() {
        w.row_mut(i).copy_from(&reduced.row(r));
    }
    Ok(w)
}

/// `Pr_k = sum_alpha W_alpha[c_alpha, k]`.
#[cfg(test)]
pub(crate) fn combine(w: &Mat, codes: impl Iterator<Item = Code>, k: usize) -> Vec<f64> {
    let mut pr = vec![0.0; k];
    for (alpha, c) in codes.enumerate() {
        for j in 0..k {
            pr[j] += w[(alpha * k + c as usize, j)];
        }
    }
    pr
}

/// Index of the first datum at the smallest Euclidean distance from `target`.
fn nearest(target: [f64; 3], xs: impl Iterator<Item = [f64; 3]>) -> usize {
    let dist2 = |x: [f64; 3]| (0..3).map(|a| (target[a] - x[a]).powi(2)).sum::<f64>();
    xs.enumerate()
        .fold((0, f64::INFINITY), |(m, dm), (a, x)| {
            let d = dist2(x);
            if d < dm { (a, d) } else { (m, dm) }
        })
        .0
}

#[inline]
fn fill_cats(k: usize, q: usize, stack: &mut [usize; 64], heap: &mut Vec<usize>) -> usize {
    if k <= 64 {
        let mut idx = 0;
        for c in 0..k {
            if c != q {
                stack[idx] = c;
                idx += 1;
            }
        }
        idx
    } else {
        heap.clear();
        heap.extend((0..k).filter(|&c| c != q));
        heap.len()
    }
}

/// Probabilities before order-relation correction, summing to 1.
pub fn cokrige(
    model: &TransitionModel,
    data: &[([f64; 3], Code)],
    target: [f64; 3],
    svd_cutoff: f64,
) -> Result<Vec<f64>> {
    let k = model.k();
    crate::check_svd_cutoff(svd_cutoff)?;
    if let Some((i, (_, c))) = data.iter().enumerate().find(|(_, d)| d.1 as usize >= k) {
        return invalid(format!(
            "datum {i} has code {c}, not one of the model's {k} categories"
        ));
    }
    if !target.iter().all(|v| v.is_finite()) {
        return invalid(format!("target {target:?} has a non-finite coordinate"));
    }
    if let Some((i, (x, _))) = data
        .iter()
        .enumerate()
        .find(|(_, d)| !d.0.iter().all(|v| v.is_finite()))
    {
        return invalid(format!("datum {i} at {x:?} has a non-finite coordinate"));
    }
    if data.is_empty() {
        return Ok(model.proportions.clone());
    }
    memory::check(
        crate::system_bytes(data.len(), k),
        None,
        "tpsim cokriging system",
    )?;
    if k == 1 {
        return Ok(vec![1.0]);
    }
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let prep = model.prepare()?;
    let n = data.len();
    let kk = k * k;
    let mut t_stack = [0.0f64; 64];
    let mut t_heap = if k > 8 { vec![0.0f64; kk] } else { Vec::new() };

    if n == 1 {
        let t_buf = if k <= 8 {
            &mut t_stack[..kk]
        } else {
            &mut t_heap[..kk]
        };
        prep.transition_into(sub(target, data[0].0), t_buf)?;
        let row_start = (data[0].1 as usize) * k;
        return Ok(t_buf[row_start..row_start + k].to_vec());
    }

    let q = argmax(model.proportions.iter().copied());
    let free = nearest(target, data.iter().map(|d| d.0));
    let km1 = k - 1;
    let m = n * km1 + 1;

    let mut cats_stack = [0usize; 64];
    let mut cats_heap = Vec::new();
    fill_cats(k, q, &mut cats_stack, &mut cats_heap);
    let cats_nonfree: &[usize] = if k <= 64 {
        &cats_stack[..km1]
    } else {
        &cats_heap[..km1]
    };

    let mut ws = CokrigingWorkspace::new(n, k);
    ws.ensure_m(m);

    let block_base = |alpha: usize| -> usize {
        if alpha <= free {
            alpha * km1
        } else {
            alpha * km1 + 1
        }
    };
    let block_len = |alpha: usize| -> usize { if alpha == free { k } else { km1 } };

    // Diagonal blocks: `T(0) = I`.
    for alpha in 0..n {
        let base = block_base(alpha);
        let len = block_len(alpha);
        for ii in 0..len {
            let row = &mut ws.at[(base + ii) * m + base..(base + ii) * m + base + len];
            row.fill(0.0);
            row[ii] = 1.0;
        }
    }

    // Off-diagonal blocks: compute `T(x_beta - x_alpha)` and `T(x_alpha - x_beta)` directly.
    let mut t_ba_stack = [0.0f64; 64];
    let mut t_ba_heap = if k > 8 { vec![0.0f64; kk] } else { Vec::new() };
    for alpha in 0..n {
        let base_a = block_base(alpha);
        let len_a = block_len(alpha);
        let is_free_a = alpha == free;
        for beta in (alpha + 1)..n {
            let base_b = block_base(beta);
            let len_b = block_len(beta);
            let is_free_b = beta == free;
            let (t_ab, t_ba): (&mut [f64], &mut [f64]) = if k <= 8 {
                (&mut t_stack[..kk], &mut t_ba_stack[..kk])
            } else {
                (&mut t_heap[..kk], &mut t_ba_heap[..kk])
            };
            prep.transition_into(sub(data[beta].0, data[alpha].0), t_ab)?;
            prep.transition_into(sub(data[alpha].0, data[beta].0), t_ba)?;
            write_offdiag_blocks(
                &mut ws.at,
                m,
                k,
                base_a,
                len_a,
                is_free_a,
                base_b,
                len_b,
                is_free_b,
                cats_nonfree,
                t_ab,
                t_ba,
            );
        }
    }

    // Single RHS vector `e_red`.
    ws.rhs[..m].fill(0.0);
    for (alpha, &(_, code)) in data.iter().enumerate() {
        let c = code as usize;
        if alpha == free {
            ws.rhs[block_base(alpha) + c] = 1.0;
        } else if c != q {
            let offset = if c < q { c } else { c - 1 };
            ws.rhs[block_base(alpha) + offset] = 1.0;
        }
    }

    ws.solve_transpose(m, svd_cutoff)?;

    // Accumulate `Pr[j] = sum_r y[r] * T(target - x_alpha)[i, j]` directly.
    let mut pr = vec![0.0; k];
    for (alpha, &(x_a, _)) in data.iter().enumerate() {
        let t_buf = if k <= 8 {
            &mut t_stack[..kk]
        } else {
            &mut t_heap[..kk]
        };
        prep.transition_into(sub(target, x_a), t_buf)?;
        let base = block_base(alpha);
        if alpha == free {
            for i in 0..k {
                let yi = ws.y[base + i];
                let t_row = &t_buf[i * k..(i + 1) * k];
                for j in 0..k {
                    pr[j] += yi * t_row[j];
                }
            }
        } else {
            for (ii, &cat) in cats_nonfree.iter().enumerate() {
                let yi = ws.y[base + ii];
                let t_row = &t_buf[cat * k..(cat + 1) * k];
                for j in 0..k {
                    pr[j] += yi * t_row[j];
                }
            }
        }
    }
    Ok(pr)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn write_offdiag_blocks(
    at: &mut [f64],
    m: usize,
    k: usize,
    base_a: usize,
    len_a: usize,
    is_free_a: bool,
    base_b: usize,
    len_b: usize,
    is_free_b: bool,
    cats_nonfree: &[usize],
    t_ab: &[f64],
    t_ba: &[f64],
) {
    // Block (row = beta, col = alpha) gets T_ab^T: AT[base_b + jj, base_a + ii] = T_ab[cat_a[ii], cat_b[jj]].
    for jj in 0..len_b {
        let cj = if is_free_b { jj } else { cats_nonfree[jj] };
        let dst = &mut at[(base_b + jj) * m + base_a..(base_b + jj) * m + base_a + len_a];
        if is_free_a {
            for ii in 0..len_a {
                dst[ii] = t_ab[ii * k + cj];
            }
        } else {
            for ii in 0..len_a {
                dst[ii] = t_ab[cats_nonfree[ii] * k + cj];
            }
        }
    }
    // Block (row = alpha, col = beta) gets T_ba^T: AT[base_a + ii, base_b + jj] = T_ba[cat_b[jj], cat_a[ii]].
    for ii in 0..len_a {
        let ci = if is_free_a { ii } else { cats_nonfree[ii] };
        let dst = &mut at[(base_a + ii) * m + base_b..(base_a + ii) * m + base_b + len_b];
        if is_free_b {
            for jj in 0..len_b {
                dst[jj] = t_ba[jj * k + ci];
            }
        } else {
            for jj in 0..len_b {
                dst[jj] = t_ba[cats_nonfree[jj] * k + ci];
            }
        }
    }
}

/// Zero-allocation grid cokriging from neighbours stored in `ws.data` as `(table_idx, offset, code)`,
/// writing raw probabilities directly into `out_pr[0..k]`.
pub(crate) fn cokrige_offsets_into(
    nb: &Neighbourhood<'_>,
    ws: &mut CokrigingWorkspace,
    svd_cutoff: f64,
    out_pr: &mut [f64],
) -> Result<()> {
    let k = nb.k;
    let n = ws.data.len();
    if n == 0 {
        out_pr.copy_from_slice(&nb.model.proportions);
        return Ok(());
    }
    if k == 1 {
        out_pr[0] = 1.0;
        return Ok(());
    }
    // `n == 1` closed-form fast path: 0 FLOPs, 0 solves, 1 flat table read.
    if n == 1 {
        let (t0, _, c0) = ws.data[0];
        let to_target = nb.table_rm(nb.neg_index(t0));
        let row_start = (c0 as usize) * k;
        out_pr.copy_from_slice(&to_target[row_start..row_start + k]);
        return Ok(());
    }

    let q = nb.q;
    let km1 = k - 1;
    let m = n * km1 + 1;
    ws.ensure_m(m);

    let cats_nonfree: &[usize] = &nb.cats_nonfree;

    // Diagonal blocks: `T(0) = I` directly (free = 0).
    for ii in 0..k {
        let row = &mut ws.at[ii * m..ii * m + k];
        row.fill(0.0);
        row[ii] = 1.0;
    }
    for alpha in 1..n {
        let base = k + (alpha - 1) * km1;
        for ii in 0..km1 {
            let row = &mut ws.at[(base + ii) * m + base..(base + ii) * m + base + km1];
            row.fill(0.0);
            row[ii] = 1.0;
        }
    }

    // Off-diagonal blocks `alpha < beta`.
    {
        let data = &ws.data;
        let at = &mut ws.at;
        let cache = &mut ws.cache;
        for alpha in 0..n {
            let is_free_a = alpha == 0;
            let base_a = if is_free_a { 0 } else { k + (alpha - 1) * km1 };
            let len_a = if is_free_a { k } else { km1 };
            let d_a = data[alpha].1;
            for beta in (alpha + 1)..n {
                let base_b = k + (beta - 1) * km1;
                let d_b = data[beta].1;
                let d = [d_b[0] - d_a[0], d_b[1] - d_a[1], d_b[2] - d_a[2]];
                let (t_ab, t_ba) = match nb.lookup(d) {
                    Some(idx) => (nb.table_rm(idx), nb.table_rm(nb.neg_index(idx))),
                    None => cache.get_pair(nb, d)?,
                };
                write_offdiag_blocks(
                    at,
                    m,
                    k,
                    base_a,
                    len_a,
                    is_free_a,
                    base_b,
                    km1,
                    false,
                    cats_nonfree,
                    t_ab,
                    t_ba,
                );
            }
        }
    }

    // Single RHS vector `e_red` (free = 0).
    ws.rhs[..m].fill(0.0);
    ws.rhs[ws.data[0].2 as usize] = 1.0;
    for alpha in 1..n {
        let c = ws.data[alpha].2 as usize;
        if c != q {
            let offset = if c < q { c } else { c - 1 };
            ws.rhs[k + (alpha - 1) * km1 + offset] = 1.0;
        }
    }

    ws.solve_transpose(m, svd_cutoff)?;

    // Accumulate `Pr[j] = sum_r y[r] * T(x_0 - x_alpha)[i, j]` via O(1) `neg_index`.
    out_pr.fill(0.0);
    {
        let t_rm = nb.table_rm(nb.neg_index(ws.data[0].0));
        for i in 0..k {
            let yi = ws.y[i];
            let t_row = &t_rm[i * k..(i + 1) * k];
            for j in 0..k {
                out_pr[j] += yi * t_row[j];
            }
        }
    }
    for alpha in 1..n {
        let base = k + (alpha - 1) * km1;
        let t_rm = nb.table_rm(nb.neg_index(ws.data[alpha].0));
        for (ii, &cat) in cats_nonfree.iter().enumerate() {
            let yi = ws.y[base + ii];
            let t_row = &t_rm[cat * k..(cat + 1) * k];
            for j in 0..k {
                out_pr[j] += yi * t_row[j];
            }
        }
    }
    Ok(())
}

/// Clip to [0, 1] and renormalise; true if changed.
pub fn correct(probabilities: &mut [f64]) -> bool {
    let changed = probabilities.iter().any(|&p| !(0.0..=1.0).contains(&p));
    if !changed {
        return false;
    }
    for p in probabilities.iter_mut() {
        *p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 1.0) };
    }
    let total: f64 = probabilities.iter().sum();
    let n = probabilities.len() as f64;
    for p in probabilities.iter_mut() {
        *p = if total > 0.0 { *p / total } else { 1.0 / n };
    }
    true
}

pub fn predict(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    hard: &Snapped,
    opts: &Options,
) -> Result<Prediction> {
    let k = crate::check_inputs(model, grid, mask, hard, opts)?;
    let n_cells = grid.n_cells();
    let budget = opts.memory.or_else(memory::available_bytes);
    let per_cell = (k * size_of::<f64>() + 2 * size_of::<Code>() + size_of::<f64>()) as u64;
    let cells = memory::product(&[n_cells as u64, per_cell]);
    memory::check_opt(cells, budget, "tp_cokriging probabilities")?;
    let held = cells.unwrap_or(u64::MAX);
    let (table, max_data) = crate::search_table(model, grid, opts, budget, held)?;
    let sparse_bytes = SparseIndex::estimate_bytes(hard.cells.len(), table.offsets.len());
    if sparse_bytes > 0 {
        let with_sparse = held
            .saturating_add(table.bytes())
            .saturating_add(Neighbourhood::estimate_bytes(&table, k))
            .saturating_add(sparse_bytes)
            .saturating_add(
                (rayon::current_num_threads() as u64)
                    .saturating_mul(crate::system_bytes(max_data, k)),
            );
        memory::check(with_sparse, budget, "tp_cokriging spatial index")?;
    }
    let nb = Neighbourhood::new(model, grid, &table)?;
    let sparse = SparseIndex::build(grid, hard, &nb);
    let mut informed = vec![MISSING; n_cells];
    hard.write_to(&mut informed);
    let Some(total) = n_cells.checked_mul(k) else {
        return invalid(format!(
            "{n_cells} cells of {k} probabilities overflow the address space"
        ));
    };
    let mut probabilities = vec![f64::NAN; total];
    let (n_corrected, estimated) = probabilities
        .par_chunks_mut(PREDICT_BLOCK * k)
        .enumerate()
        .map_init(
            || CokrigingWorkspace::new(max_data, k),
            |ws, (block_idx, chunk)| -> Result<(usize, usize)> {
                let start = block_idx * PREDICT_BLOCK;
                let count = chunk.len() / k;
                let mut local_corrected = 0usize;
                let mut local_estimated = 0usize;
                for offset in 0..count {
                    let cell = start + offset;
                    if mask.is_some_and(|m| !m[cell]) {
                        continue;
                    }
                    let row = &mut chunk[offset * k..(offset + 1) * k];
                    let code = informed[cell];
                    if code != MISSING {
                        row.fill(0.0);
                        row[code as usize] = 1.0;
                        continue;
                    }
                    local_estimated += 1;
                    sparse.search(
                        &nb,
                        cell,
                        &informed,
                        max_data,
                        opts.max_per_octant,
                        &mut ws.data,
                    );
                    cokrige_offsets_into(&nb, ws, opts.svd_cutoff, row)?;
                    if correct(row) {
                        local_corrected += 1;
                    }
                }
                Ok((local_corrected, local_estimated))
            },
        )
        .try_reduce(|| (0usize, 0usize), |a, b| Ok((a.0 + b.0, a.1 + b.1)))?;
    drop(informed);
    let corrected = if estimated == 0 {
        0.0
    } else {
        n_corrected as f64 / estimated as f64
    };
    Ok(Prediction::from_probabilities(k, probabilities, corrected))
}

#[cfg(test)]
mod tests {
    use super::*;
    use transiograms_core::Stream;

    #[test]
    fn correct_clips_and_renormalises() {
        let mut ok = vec![0.2, 0.3, 0.5];
        assert!(!correct(&mut ok));
        assert_eq!(ok, vec![0.2, 0.3, 0.5]);
        let mut bad = vec![-0.1, 0.6, 0.5];
        assert!(correct(&mut bad));
        assert!((bad[0]).abs() == 0.0 && (bad[1] - 0.6 / 1.1).abs() < 1e-15);
        assert!((bad.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        let mut over = vec![1.2, -0.2];
        assert!(correct(&mut over));
        assert_eq!(over, vec![1.0, 0.0]);
    }

    /// x1 < x2 < x0 on a line: Chapman-Kolmogorov screening gives W1 = 0 and W2 = T(x0 - x2).
    #[test]
    fn screening_on_a_line() {
        let pi = Mat::from_row_slice(3, 3, &[0.0, 0.6, 0.4, 0.7, 0.0, 0.3, 0.2, 0.8, 0.0]);
        let model = TransitionModel::from_geology(
            &[0.5, 0.3, 0.2],
            [&[6.0, 4.0, 3.0], &[5.0, 3.0, 2.0], &[2.0, 1.0, 0.8]],
            [Some(&pi), None, Some(&pi)],
            2,
            [20.0, 15.0, 0.0],
        )
        .unwrap();
        let dir = [0.6, -0.48, 0.64];
        let at = |s: f64| [s * dir[0], s * dir[1], s * dir[2]];
        let (x1, x2) = (at(-1.3), at(0.4));
        let x0 = at(1.5);
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let t02 = model.transition(sub(x0, x2));
        for (xs, i1, i2) in [([x1, x2], 0, 1), ([x2, x1], 1, 0)] {
            assert_eq!(nearest(x0, xs.into_iter()), i2);
            let w = weights(
                &model.proportions,
                2,
                i2,
                |a, b| model.transition(sub(xs[b], xs[a])),
                |a| model.transition(sub(x0, xs[a])),
                1e-8,
            )
            .unwrap();
            for i in 0..3 {
                for j in 0..3 {
                    assert!(w[(3 * i1 + i, j)].abs() < 1e-10, "W1 {w}");
                    assert!((w[(3 * i2 + i, j)] - t02[(i, j)]).abs() < 1e-10, "W2 {w}");
                }
            }
            for c1 in 0..3u32 {
                for c2 in 0..3u32 {
                    let mut codes = [0; 2];
                    codes[i1] = c1;
                    codes[i2] = c2;
                    let pr = combine(&w, codes.into_iter(), 3);
                    for j in 0..3 {
                        assert!((pr[j] - t02[(c2 as usize, j)]).abs() < 1e-10);
                    }
                }
            }
        }
        let xs = [x1, x2];
        let a = Mat::from_fn(6, 6, |r, c| {
            model.transition(sub(xs[c / 3], xs[r / 3]))[(r % 3, c % 3)]
        });
        let null = nalgebra::DVector::from_column_slice(&[1.0, 1.0, 1.0, -1.0, -1.0, -1.0]);
        assert!((a * null).amax() < 1e-12);
    }

    #[test]
    fn transpose_lu_matches_full_weights_and_scalar_matches_avx2() {
        let pi = Mat::from_row_slice(3, 3, &[0.0, 0.6, 0.4, 0.7, 0.0, 0.3, 0.2, 0.8, 0.0]);
        let model = TransitionModel::from_geology(
            &[0.5, 0.3, 0.2],
            [&[8.0, 5.0, 4.0], &[6.0, 4.0, 3.0], &[3.0, 2.0, 1.2]],
            [None, Some(&pi), Some(&pi)],
            2,
            [25.0, 12.0, 5.0],
        )
        .unwrap();
        let grid = Grid::new([0.0; 3], [2.0, 2.0, 0.5], [14, 14, 10]).unwrap();
        let table = model.table(&grid, 0.05, None).unwrap();
        let nb = Neighbourhood::new(&model, &grid, &table).unwrap();

        let mut rng = Stream::new(123, &[0]);
        let mut ws_fast = CokrigingWorkspace::new(12, 3);
        let mut ws_scalar = CokrigingWorkspace::new(12, 3);
        ws_scalar.use_avx2_fma = false;

        let sub = |a: [i64; 3], b: [i64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        for n in 1..=12usize {
            let mut chosen = Vec::with_capacity(n);
            while chosen.len() < n {
                let t = rng.below(table.offsets.len() as u64) as usize;
                if chosen
                    .iter()
                    .all(|&(prev, _, _): &(usize, [i64; 3], Code)| prev != t)
                {
                    chosen.push((t, table.offsets[t], rng.below(3) as Code));
                }
            }
            chosen.sort_unstable_by_key(|x| x.0);

            ws_fast.data.clear();
            ws_fast.data.extend_from_slice(&chosen);
            ws_scalar.data.clear();
            ws_scalar.data.extend_from_slice(&chosen);

            let mut pr_fast = [0.0; 3];
            let mut pr_scalar = [0.0; 3];
            cokrige_offsets_into(&nb, &mut ws_fast, 1e-8, &mut pr_fast).unwrap();
            cokrige_offsets_into(&nb, &mut ws_scalar, 1e-8, &mut pr_scalar).unwrap();

            let w = weights(
                &model.proportions,
                n,
                0,
                |a, b| model.transition(grid.lag(sub(chosen[b].1, chosen[a].1))),
                |a| model.transition(grid.lag(sub([0; 3], chosen[a].1))),
                1e-8,
            )
            .unwrap();
            let pr_ref = combine(&w, chosen.iter().map(|x| x.2), 3);

            for j in 0..3 {
                assert!(
                    (pr_fast[j] - pr_ref[j]).abs() < 1e-10,
                    "n={n} j={j}: fast={pr_fast:?} ref={pr_ref:?}"
                );
                assert!(
                    (pr_fast[j] - pr_scalar[j]).abs() < 1e-13,
                    "n={n} j={j}: fast={pr_fast:?} scalar={pr_scalar:?}"
                );
            }
        }
    }
}
