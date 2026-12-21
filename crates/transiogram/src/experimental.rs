use std::collections::HashMap;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::codes::check_codes;
use transiograms_core::error::check_positive;
use transiograms_core::{
    Code, Direction, Grid, MISSING, Mat, Result, Run, SequenceSet, invalid, memory,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Experimental {
    /// Nominal lag `l * Delta` (or the given lags).
    pub lags: Vec<f64>,
    /// Mean `|h|` of the pairs (NaN when none).
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub mean_lags: Vec<f64>,
    /// `F_ij` per lag; lengths for the downhole estimator.
    #[serde(with = "transiograms_core::serde_mat::vec")]
    pub counts: Vec<Mat>,
    /// `F_ij / sum_k F_ik`; NaN row when the tail total is 0.
    #[serde(with = "transiograms_core::serde_mat::vec")]
    pub probabilities: Vec<Mat>,
    pub tail_totals: Vec<Vec<f64>>,
    pub directed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairFilter {
    All,
    SameHole,
    DifferentHole,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairSpec {
    /// (azimuth, dip) degrees; None = omnidirectional.
    pub direction: Option<[f64; 2]>,
    pub lag: f64,
    pub n_lags: usize,
    /// Default `lag / 2`.
    pub lag_tolerance: f64,
    /// Degrees, default 22.5.
    pub angle_tolerance: f64,
    /// Horizontal, default inf.
    pub bandwidth: f64,
    /// Default inf.
    pub vertical_bandwidth: f64,
    /// Default true; false counts both orientations.
    pub directed: bool,
    /// Default All.
    pub pairs: PairFilter,
}

fn wave() -> usize {
    rayon::current_num_threads().max(1)
}

/// Bytes of an `Experimental` with `n_lags` lags and `k` categories, plus `partials` extra sets
/// of per-lag `k x k` matrices and `extra` bytes; checked against the available memory.
fn check_size(n_lags: usize, k: usize, partials: usize, extra: u64, what: &str) -> Result<()> {
    let mat =
        (size_of::<Mat>() as u64).saturating_add((k as u64).saturating_pow(2).saturating_mul(8));
    let per_lag = mat
        .saturating_mul(2 + partials as u64)
        .saturating_add(size_of::<Vec<f64>>() as u64 + 8 * k as u64)
        .saturating_add(8 * (3 + partials as u64));
    memory::check(
        (n_lags as u64)
            .saturating_mul(per_lag)
            .saturating_add(extra),
        None,
        what,
    )
}

fn from_counts(
    lags: Vec<f64>,
    mean_lags: Vec<f64>,
    counts: Vec<Mat>,
    directed: bool,
) -> Experimental {
    let tail_totals: Vec<Vec<f64>> = counts
        .iter()
        .map(|c| c.row_iter().map(|r| r.sum()).collect())
        .collect();
    let probabilities = counts
        .iter()
        .zip(&tail_totals)
        .map(|(c, t)| {
            Mat::from_fn(c.nrows(), c.ncols(), |i, j| {
                if t[i] > 0.0 {
                    c[(i, j)] / t[i]
                } else {
                    f64::NAN
                }
            })
        })
        .collect();
    Experimental {
        lags,
        mean_lags,
        counts,
        probabilities,
        tail_totals,
        directed,
    }
}

fn u64_flat_to_mats(flat: &[u64], n_lags: usize, k: usize) -> Vec<Mat> {
    let kk = k * k;
    (0..n_lags)
        .map(|l| {
            let src = &flat[l * kk..(l + 1) * kk];
            let mut m = Mat::zeros(k, k);
            let col = m.as_mut_slice();
            for j in 0..k {
                let dst = &mut col[j * k..(j + 1) * k];
                for i in 0..k {
                    dst[i] = src[i * k + j] as f64;
                }
            }
            m
        })
        .collect()
}

fn f64_flat_to_mats(flat: &[f64], n_lags: usize, k: usize) -> Vec<Mat> {
    let kk = k * k;
    (0..n_lags)
        .map(|l| {
            let src = &flat[l * kk..(l + 1) * kk];
            let mut m = Mat::zeros(k, k);
            let col = m.as_mut_slice();
            for j in 0..k {
                let dst = &mut col[j * k..(j + 1) * k];
                for i in 0..k {
                    dst[i] = src[i * k + j];
                }
            }
            m
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Cone {
    u: [f64; 3],
    sin_a: f64,
    cos_a: f64,
    sin_d: f64,
    cos_d: f64,
    cos_tol: f64,
    cos_tol_sq_lo: f64,
    bandwidth: f64,
    vertical_bandwidth: f64,
}

impl Cone {
    fn new(direction: [f64; 2], spec: &PairSpec) -> Self {
        let [(sin_a, cos_a), (sin_d, cos_d)] = direction.map(|v| v.to_radians().sin_cos());
        let cos_tol = spec.angle_tolerance.to_radians().cos();
        let cos_tol_sq_lo = if cos_tol > 0.0 {
            cos_tol * cos_tol * (1.0 - 1e-12)
        } else {
            0.0
        };
        Self {
            u: [sin_a * cos_d, cos_a * cos_d, -sin_d],
            sin_a,
            cos_a,
            sin_d,
            cos_d,
            cos_tol,
            cos_tol_sq_lo,
            bandwidth: spec.bandwidth,
            vertical_bandwidth: spec.vertical_bandwidth,
        }
    }

    /// Checks whether a vector `(dx, dy, dz)` with squared length `d2` and length `d` passes the
    /// cone (either `+s` or `-s`), returning `Some(along)` on acceptance.
    #[inline]
    fn accepts_unordered(&self, dx: f64, dy: f64, dz: f64, d: f64) -> Option<f64> {
        let along = dx * self.u[0] + dy * self.u[1] + dz * self.u[2];
        let abs_along = along.abs();
        if abs_along == 0.0 || abs_along < self.cos_tol * d {
            return None;
        }
        let horiz = (dx * self.cos_a - dy * self.sin_a).abs();
        if horiz > self.bandwidth {
            return None;
        }
        let azim = dx * self.sin_a + dy * self.cos_a;
        let vert = (dz * self.cos_d + azim * self.sin_d).abs();
        if vert > self.vertical_bandwidth {
            return None;
        }
        Some(along)
    }

    /// Conservative AABB pruning for a cell-pair difference box `[(d[a]-1)*h, (d[a]+1)*h]`.
    fn cell_offset_possible(&self, d: [i64; 3], cell_size: f64, min_box_dist: f64) -> bool {
        let lo = [
            (d[0] - 1) as f64 * cell_size,
            (d[1] - 1) as f64 * cell_size,
            (d[2] - 1) as f64 * cell_size,
        ];
        let hi = [
            (d[0] + 1) as f64 * cell_size,
            (d[1] + 1) as f64 * cell_size,
            (d[2] + 1) as f64 * cell_size,
        ];
        if !lo.iter().chain(&hi).all(|v| v.is_finite()) {
            return true;
        }
        let interval = |w: [f64; 3]| -> (f64, f64) {
            let mut mn = 0.0;
            let mut mx = 0.0;
            for a in 0..3 {
                let p0 = w[a] * lo[a];
                let p1 = w[a] * hi[a];
                mn += p0.min(p1);
                mx += p0.max(p1);
            }
            (mn, mx)
        };
        if self.bandwidth.is_finite() {
            let (mn, mx) = interval([self.cos_a, -self.sin_a, 0.0]);
            let bw = self.bandwidth * (1.0 + 1e-12) + 1e-12;
            if mn > bw || mx < -bw {
                return false;
            }
        }
        if self.vertical_bandwidth.is_finite() {
            let (mn, mx) = interval([self.sin_a * self.sin_d, self.cos_a * self.sin_d, self.cos_d]);
            let vbw = self.vertical_bandwidth * (1.0 + 1e-12) + 1e-12;
            if mn > vbw || mx < -vbw {
                return false;
            }
        }
        if self.cos_tol > 0.0 && min_box_dist > 0.0 {
            let (mn, mx) = interval(self.u);
            let max_abs = mn.abs().max(mx.abs());
            if max_abs < self.cos_tol * min_box_dist * (1.0 - 1e-12) {
                return false;
            }
        }
        true
    }
}

fn check_spec(spec: &PairSpec) -> Result<()> {
    check_positive(spec.lag, "lag")?;
    if spec.n_lags == 0 {
        return invalid("n_lags must be at least 1");
    }
    check_positive(spec.lag_tolerance, "lag_tolerance")?;
    if !(spec.angle_tolerance > 0.0 && spec.angle_tolerance <= 90.0) {
        return invalid(format!(
            "angle_tolerance must be in (0, 90] degrees, got {}",
            spec.angle_tolerance
        ));
    }
    for (v, name) in [
        (spec.bandwidth, "bandwidth"),
        (spec.vertical_bandwidth, "vertical_bandwidth"),
    ] {
        if v.is_nan() || v < 0.0 {
            return invalid(format!("{name} must be >= 0, got {v}"));
        }
    }
    if let Some(d) = spec.direction
        && d.iter().any(|v| !v.is_finite())
    {
        return invalid(format!("direction {d:?} must be finite"));
    }
    Ok(())
}

/// Exact power-of-two fixed-point scale for associative, commutative `u128` distance summation.
#[derive(Clone, Copy)]
struct DistScale {
    shift: f64,
    inv_shift: f64,
}

impl DistScale {
    fn new(upper: f64) -> Option<Self> {
        if !(upper > 1e-280 && upper < 1e280 && upper.is_finite()) {
            return None;
        }
        let biased_exp = ((upper.to_bits() >> 52) & 0x7ff) as i32;
        let e = biased_exp - 1022;
        // Pick p = 70 - e so d * 2^p <= 2^70 for every d <= upper, leaving 58 bits for pair counts.
        let p = 70 - e;
        let biased_p = 1023 + p;
        let biased_neg_p = 1023 - p;
        if !(1..=2046).contains(&biased_p) || !(1..=2046).contains(&biased_neg_p) {
            return None;
        }
        Some(Self {
            shift: f64::from_bits((biased_p as u64) << 52),
            inv_shift: f64::from_bits((biased_neg_p as u64) << 52),
        })
    }
}

struct BinParams<'a> {
    lag: f64,
    inv_lag: f64,
    tol: f64,
    n_lags: usize,
    k: usize,
    single_bin: bool,
    directed: bool,
    scales: Option<&'a [DistScale]>,
}

struct PairAcc {
    counts: Vec<u64>,
    dist_u128: Vec<u128>,
    dist_f64: Vec<f64>,
}

impl PairAcc {
    fn new(n_lags: usize, k: usize, use_u128: bool) -> Self {
        Self {
            counts: vec![0u64; n_lags * k * k],
            dist_u128: if use_u128 {
                vec![0u128; n_lags]
            } else {
                Vec::new()
            },
            dist_f64: if use_u128 {
                Vec::new()
            } else {
                vec![0.0f64; n_lags]
            },
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (a, b) in self.counts.iter_mut().zip(other.counts) {
            *a += b;
        }
        for (a, b) in self.dist_u128.iter_mut().zip(other.dist_u128) {
            *a += b;
        }
        for (a, b) in self.dist_f64.iter_mut().zip(other.dist_f64) {
            *a += b;
        }
        self
    }

    #[inline]
    fn record_pair(&mut self, bp: &BinParams<'_>, ca: usize, cb: usize, d: f64, dir_sign: f64) {
        let k = bp.k;
        let kk = k * k;
        let mut record_lag = |l: usize| {
            let idx = l - 1;
            let base = idx * kk;
            if !bp.directed {
                self.counts[base + ca * k + cb] += 1;
                self.counts[base + cb * k + ca] += 1;
                if let Some(scales) = bp.scales {
                    let q = (d * scales[idx].shift) as u128;
                    self.dist_u128[idx] += q + q;
                } else {
                    self.dist_f64[idx] += d + d;
                }
            } else if dir_sign > 0.0 {
                self.counts[base + ca * k + cb] += 1;
                if let Some(scales) = bp.scales {
                    self.dist_u128[idx] += (d * scales[idx].shift) as u128;
                } else {
                    self.dist_f64[idx] += d;
                }
            } else {
                self.counts[base + cb * k + ca] += 1;
                if let Some(scales) = bp.scales {
                    self.dist_u128[idx] += (d * scales[idx].shift) as u128;
                } else {
                    self.dist_f64[idx] += d;
                }
            }
        };

        if bp.single_bin {
            let l = (d * bp.inv_lag).round() as usize;
            if l >= 1 && l <= bp.n_lags && (d - l as f64 * bp.lag).abs() <= bp.tol {
                record_lag(l);
            }
        } else {
            let lo_f = ((d - bp.tol) * bp.inv_lag).ceil();
            let hi_f = ((d + bp.tol) * bp.inv_lag).floor();
            if hi_f < 0.0 {
                return;
            }
            let lo = (lo_f.max(1.0) as usize).saturating_sub(1).max(1);
            let hi = ((hi_f.max(0.0) as usize).saturating_add(1)).min(bp.n_lags);
            for l in lo..=hi {
                if (d - l as f64 * bp.lag).abs() <= bp.tol {
                    record_lag(l);
                }
            }
        }
    }
}

struct SoaPoints {
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    codes: Vec<Code>,
    holes: Vec<u32>,
    check_diff_hole: bool,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_tail_scalar(
    pts: &SoaPoints,
    a: usize,
    b_start: usize,
    b_end: usize,
    min_d2: f64,
    reach_sq: f64,
    cone: Option<&Cone>,
    bp: &BinParams<'_>,
    acc: &mut PairAcc,
) {
    let xa = pts.xs[a];
    let ya = pts.ys[a];
    let za = pts.zs[a];
    let ca = pts.codes[a] as usize;
    let ha = if pts.check_diff_hole { pts.holes[a] } else { 0 };
    let hxs = &pts.xs[b_start..b_end];
    let hys = &pts.ys[b_start..b_end];
    let hzs = &pts.zs[b_start..b_end];
    let hcodes = &pts.codes[b_start..b_end];
    let check_diff = pts.check_diff_hole;

    if let Some(c) = cone {
        for off in 0..hxs.len() {
            let dx = hxs[off] - xa;
            let dy = hys[off] - ya;
            let dz = hzs[off] - za;
            let d2 = dx * dx + dy * dy + dz * dz;
            if !(d2 <= reach_sq && d2 >= min_d2) {
                continue;
            }
            let horiz = (dx * c.cos_a - dy * c.sin_a).abs();
            if horiz > c.bandwidth {
                continue;
            }
            let azim = dx * c.sin_a + dy * c.cos_a;
            let vert = (dz * c.cos_d + azim * c.sin_d).abs();
            if vert > c.vertical_bandwidth {
                continue;
            }
            let along = dx * c.u[0] + dy * c.u[1] + dz * c.u[2];
            if along == 0.0 || along * along < c.cos_tol_sq_lo * d2 {
                continue;
            }
            if check_diff && pts.holes[b_start + off] == ha {
                continue;
            }
            let d = d2.sqrt();
            if along.abs() < c.cos_tol * d {
                continue;
            }
            acc.record_pair(bp, ca, hcodes[off] as usize, d, along);
        }
    } else {
        for off in 0..hxs.len() {
            let dx = hxs[off] - xa;
            let dy = hys[off] - ya;
            let dz = hzs[off] - za;
            let d2 = dx * dx + dy * dy + dz * dz;
            if !(d2 <= reach_sq && d2 >= min_d2) {
                continue;
            }
            if check_diff && pts.holes[b_start + off] == ha {
                continue;
            }
            let d = d2.sqrt();
            acc.record_pair(bp, ca, hcodes[off] as usize, d, 1.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_tail_avx2(
    pts: &SoaPoints,
    a: usize,
    b_start: usize,
    b_end: usize,
    min_d2: f64,
    reach_sq: f64,
    cone: Option<&Cone>,
    bp: &BinParams<'_>,
    acc: &mut PairAcc,
) {
    use std::arch::x86_64::*;

    let xa = pts.xs[a];
    let ya = pts.ys[a];
    let za = pts.zs[a];
    let ca = pts.codes[a] as usize;
    let ha = if pts.check_diff_hole { pts.holes[a] } else { 0 };
    let check_diff = pts.check_diff_hole;

    let len = b_end - b_start;
    let x_ptr = unsafe { pts.xs.as_ptr().add(b_start) };
    let y_ptr = unsafe { pts.ys.as_ptr().add(b_start) };
    let z_ptr = unsafe { pts.zs.as_ptr().add(b_start) };
    let hcodes = &pts.codes[b_start..b_end];

    let vxa = _mm256_set1_pd(xa);
    let vya = _mm256_set1_pd(ya);
    let vza = _mm256_set1_pd(za);
    let vmin_d2 = _mm256_set1_pd(min_d2);
    let vreach_sq = _mm256_set1_pd(reach_sq);

    let mut off = 0usize;
    if let Some(c) = cone {
        let vux = _mm256_set1_pd(c.u[0]);
        let vuy = _mm256_set1_pd(c.u[1]);
        let vuz = _mm256_set1_pd(c.u[2]);
        let vcos_a = _mm256_set1_pd(c.cos_a);
        let vsin_a = _mm256_set1_pd(c.sin_a);
        let vcos_d = _mm256_set1_pd(c.cos_d);
        let vsin_d = _mm256_set1_pd(c.sin_d);
        let vbw = _mm256_set1_pd(c.bandwidth);
        let vvbw = _mm256_set1_pd(c.vertical_bandwidth);
        let vcos_sq = _mm256_set1_pd(c.cos_tol_sq_lo);
        let abs_mask = _mm256_set1_pd(f64::from_bits(0x7fff_ffff_ffff_ffff));
        let vzero = _mm256_setzero_pd();

        while off + 4 <= len {
            // SAFETY: off + 4 <= len ensures all 4-wide unaligned loads stay within bounds.
            let (dx, dy, dz) = unsafe {
                (
                    _mm256_sub_pd(_mm256_loadu_pd(x_ptr.add(off)), vxa),
                    _mm256_sub_pd(_mm256_loadu_pd(y_ptr.add(off)), vya),
                    _mm256_sub_pd(_mm256_loadu_pd(z_ptr.add(off)), vza),
                )
            };
            let d2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
            let in_range = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LE_OQ>(d2, vreach_sq),
                _mm256_cmp_pd::<_CMP_GE_OQ>(d2, vmin_d2),
            );
            if _mm256_movemask_pd(in_range) != 0 {
                let horiz = _mm256_and_pd(
                    _mm256_fmsub_pd(dx, vcos_a, _mm256_mul_pd(dy, vsin_a)),
                    abs_mask,
                );
                let azim = _mm256_fmadd_pd(dx, vsin_a, _mm256_mul_pd(dy, vcos_a));
                let vert = _mm256_and_pd(
                    _mm256_fmadd_pd(dz, vcos_d, _mm256_mul_pd(azim, vsin_d)),
                    abs_mask,
                );
                let along =
                    _mm256_fmadd_pd(dx, vux, _mm256_fmadd_pd(dy, vuy, _mm256_mul_pd(dz, vuz)));
                let along_sq = _mm256_mul_pd(along, along);
                let mask = _mm256_and_pd(
                    in_range,
                    _mm256_and_pd(
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_LE_OQ>(horiz, vbw),
                            _mm256_cmp_pd::<_CMP_LE_OQ>(vert, vvbw),
                        ),
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_NEQ_OQ>(along, vzero),
                            _mm256_cmp_pd::<_CMP_GE_OQ>(along_sq, _mm256_mul_pd(vcos_sq, d2)),
                        ),
                    ),
                );
                let mut bits = _mm256_movemask_pd(mask) as u32;
                if bits != 0 {
                    let mut d2_arr = [0.0f64; 4];
                    // SAFETY: d2_arr has 4 f64 elements.
                    unsafe { _mm256_storeu_pd(d2_arr.as_mut_ptr(), d2) };
                    while bits != 0 {
                        let lane = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = off + lane;
                        if check_diff && pts.holes[b_start + idx] == ha {
                            continue;
                        }
                        let b_idx = b_start + idx;
                        let sdx = pts.xs[b_idx] - xa;
                        let sdy = pts.ys[b_idx] - ya;
                        let sdz = pts.zs[b_idx] - za;
                        let d = d2_arr[lane].sqrt();
                        if let Some(exact_along) = c.accepts_unordered(sdx, sdy, sdz, d) {
                            acc.record_pair(bp, ca, hcodes[idx] as usize, d, exact_along);
                        }
                    }
                }
            }
            off += 4;
        }
    } else {
        while off + 4 <= len {
            // SAFETY: off + 4 <= len ensures all 4-wide unaligned loads stay within bounds.
            let (dx, dy, dz) = unsafe {
                (
                    _mm256_sub_pd(_mm256_loadu_pd(x_ptr.add(off)), vxa),
                    _mm256_sub_pd(_mm256_loadu_pd(y_ptr.add(off)), vya),
                    _mm256_sub_pd(_mm256_loadu_pd(z_ptr.add(off)), vza),
                )
            };
            let d2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dz, dz)));
            let mask = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LE_OQ>(d2, vreach_sq),
                _mm256_cmp_pd::<_CMP_GE_OQ>(d2, vmin_d2),
            );
            let mut bits = _mm256_movemask_pd(mask) as u32;
            if bits != 0 {
                let mut d2_arr = [0.0f64; 4];
                // SAFETY: d2_arr has 4 f64 elements.
                unsafe { _mm256_storeu_pd(d2_arr.as_mut_ptr(), d2) };
                while bits != 0 {
                    let lane = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = off + lane;
                    if check_diff && pts.holes[b_start + idx] == ha {
                        continue;
                    }
                    let d = d2_arr[lane].sqrt();
                    acc.record_pair(bp, ca, hcodes[idx] as usize, d, 1.0);
                }
            }
            off += 4;
        }
    }

    if off < len {
        scan_tail_scalar(
            pts,
            a,
            b_start + off,
            b_end,
            min_d2,
            reach_sq,
            cone,
            bp,
            acc,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn scan_tail_vs_range(
    pts: &SoaPoints,
    a: usize,
    b_start: usize,
    b_end: usize,
    min_d2: f64,
    reach_sq: f64,
    cone: Option<&Cone>,
    bp: &BinParams<'_>,
    avx2: bool,
    acc: &mut PairAcc,
) {
    if b_start >= b_end {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2 && b_end - b_start >= 4 {
        // SAFETY: caller verified AVX2 and FMA feature support.
        unsafe {
            scan_tail_avx2(pts, a, b_start, b_end, min_d2, reach_sq, cone, bp, acc);
        }
        return;
    }
    let _ = avx2;
    scan_tail_scalar(pts, a, b_start, b_end, min_d2, reach_sq, cone, bp, acc);
}

pub fn experimental(
    coords: &[[f64; 3]],
    codes: &[Code],
    holes: Option<&[u32]>,
    k: usize,
    spec: &PairSpec,
) -> Result<Experimental> {
    let n = codes.len();
    if coords.len() != n {
        return invalid(format!("{} coordinates but {n} codes", coords.len()));
    }
    if let Some(h) = holes
        && h.len() != n
    {
        return invalid(format!("{} hole ids but {n} codes", h.len()));
    }
    if spec.pairs != PairFilter::All && holes.is_none() {
        return invalid("pairs=same_hole or different_hole needs holes");
    }
    check_codes(codes, k)?;
    check_spec(spec)?;
    check_size(
        spec.n_lags,
        k,
        wave() + 1,
        (n as u64).saturating_mul(80),
        "experimental transiogram",
    )?;
    let active: Vec<usize> = (0..n).filter(|&i| codes[i] != MISSING).collect();
    if let Some(&i) = active
        .iter()
        .find(|&&i| coords[i].iter().any(|v| !v.is_finite()))
    {
        return invalid(format!(
            "row {i} has non-finite coordinates {:?}",
            coords[i]
        ));
    }
    let cone = spec.direction.map(|d| Cone::new(d, spec));
    let directed = spec.directed && cone.is_some();
    let (lag, tol, n_lags) = (spec.lag, spec.lag_tolerance, spec.n_lags);
    let lags: Vec<f64> = (1..=n_lags).map(|l| l as f64 * lag).collect();

    if active.len() < 2 {
        return Ok(from_counts(
            lags,
            vec![f64::NAN; n_lags],
            vec![Mat::zeros(k, k); n_lags],
            directed,
        ));
    }

    let reach = n_lags as f64 * lag + tol;
    let reach_sq = if reach.is_finite() {
        let r = reach * (1.0 + 1e-12);
        r * r
    } else {
        f64::INFINITY
    };
    let min_d = (lag - tol).max(0.0);
    let min_d2 = if min_d > 0.0 {
        let m = min_d * (1.0 - 1e-12);
        m * m
    } else {
        0.0
    };

    // Choose sub=2 (cell_size = reach/2) for dense clouds and sub=1 (cell_size = reach) for sparse.
    let (sub, cell_size) = if !(reach > 0.0 && reach.is_finite()) {
        (0i64, 1.0)
    } else if active.len() >= 512 {
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for &i in &active {
            let p = coords[i];
            for a in 0..3 {
                if p[a] < mn[a] {
                    mn[a] = p[a];
                }
                if p[a] > mx[a] {
                    mx[a] = p[a];
                }
            }
        }
        let ext_x = ((mx[0] - mn[0]) / reach).ceil().max(1.0);
        let ext_y = ((mx[1] - mn[1]) / reach).ceil().max(1.0);
        let ext_z = ((mx[2] - mn[2]) / reach).ceil().max(1.0);
        let est_cells = ext_x * ext_y * ext_z;
        if est_cells.is_finite() && (active.len() as f64) > 8.0 * est_cells {
            (2i64, 0.5 * reach)
        } else {
            (1i64, reach)
        }
    } else {
        (1i64, reach)
    };

    let same_hole_partition = spec.pairs == PairFilter::SameHole;
    let check_diff_hole = spec.pairs == PairFilter::DifferentHole;
    let inv_cell = 1.0 / cell_size;

    // Build CSR cell list + SoA coordinate buffers.
    let mut keyed: Vec<((u32, i64, i64, i64), u32)> = Vec::with_capacity(active.len());
    for &i in &active {
        let hk = if same_hole_partition {
            holes.expect("validated holes")[i]
        } else {
            0
        };
        let key = if sub == 0 {
            (hk, 0, 0, 0)
        } else {
            let p = coords[i];
            (
                hk,
                (p[0] * inv_cell).floor() as i64,
                (p[1] * inv_cell).floor() as i64,
                (p[2] * inv_cell).floor() as i64,
            )
        };
        keyed.push((key, i as u32));
    }
    drop(active);

    if keyed.len() >= 4096 {
        keyed.par_sort_unstable_by_key(|&(key, _)| key);
    } else {
        keyed.sort_unstable_by_key(|&(key, _)| key);
    }

    let n_active = keyed.len();
    let mut xs = Vec::with_capacity(n_active);
    let mut ys = Vec::with_capacity(n_active);
    let mut zs = Vec::with_capacity(n_active);
    let mut p_codes = Vec::with_capacity(n_active);
    let mut p_holes = if check_diff_hole {
        Vec::with_capacity(n_active)
    } else {
        Vec::new()
    };
    let mut cell_starts = Vec::new();
    let mut cell_keys = Vec::new();
    let mut cell_map: HashMap<(u32, i64, i64, i64), usize> = HashMap::new();

    let mut pos = 0;
    while pos < n_active {
        let key = keyed[pos].0;
        let c_idx = cell_keys.len();
        cell_starts.push(pos);
        cell_keys.push(key);
        cell_map.insert(key, c_idx);
        while pos < n_active && keyed[pos].0 == key {
            let orig = keyed[pos].1 as usize;
            let p = coords[orig];
            xs.push(p[0]);
            ys.push(p[1]);
            zs.push(p[2]);
            p_codes.push(codes[orig]);
            if check_diff_hole {
                p_holes.push(holes.expect("validated holes")[orig]);
            }
            pos += 1;
        }
    }
    cell_starts.push(n_active);
    drop(keyed);

    let pts = SoaPoints {
        xs,
        ys,
        zs,
        codes: p_codes,
        holes: p_holes,
        check_diff_hole,
    };

    // Positive half-space cell offsets `(dz, dy, dx) > (0, 0, 0)` pruned by cell-to-cell distance
    // and directional cell-AABB vs cone/bandwidth bounds.
    let mut neighbor_offsets: Vec<[i64; 3]> = Vec::new();
    if sub > 0 {
        for dz in 0..=sub {
            let dy_lo = if dz == 0 { 0 } else { -sub };
            for dy in dy_lo..=sub {
                let dx_lo = if dz == 0 && dy == 0 { 1 } else { -sub };
                for dx in dx_lo..=sub {
                    let mdx = dx.unsigned_abs().saturating_sub(1) as f64 * cell_size;
                    let mdy = dy.unsigned_abs().saturating_sub(1) as f64 * cell_size;
                    let mdz = dz.unsigned_abs().saturating_sub(1) as f64 * cell_size;
                    let min_dist_sq = mdx * mdx + mdy * mdy + mdz * mdz;
                    if min_dist_sq > reach_sq {
                        continue;
                    }
                    if let Some(c) = &cone
                        && !c.cell_offset_possible([dx, dy, dz], cell_size, min_dist_sq.sqrt())
                    {
                        continue;
                    }
                    neighbor_offsets.push([dx, dy, dz]);
                }
            }
        }
    }

    // Build per-lag exact power-of-two u128 distance scales when lags are in normal float range.
    let scales_opt: Option<Vec<DistScale>> = (1..=n_lags)
        .map(|l| DistScale::new(l as f64 * lag + tol))
        .collect();
    let use_u128 = scales_opt.is_some();

    let bp = BinParams {
        lag,
        inv_lag: 1.0 / lag,
        tol,
        n_lags,
        k,
        single_bin: tol < 0.499 * lag,
        directed,
        scales: scales_opt.as_deref(),
    };

    // Split large cells into 256-point tail chunks for balanced parallelism.
    const TAIL_CHUNK: usize = 256;
    let mut tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(cell_keys.len());
    for c_idx in 0..cell_keys.len() {
        let start = cell_starts[c_idx];
        let end = cell_starts[c_idx + 1];
        let mut t = start;
        while t < end {
            let t_end = (t + TAIL_CHUNK).min(end);
            tasks.push((c_idx, t, t_end));
            t = t_end;
        }
    }

    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;

    let run_task = |acc: &mut PairAcc, (c_idx, t_start, t_end): (usize, usize, usize)| {
        let cell_end = cell_starts[c_idx + 1];
        // Self-cell unordered pairs `a < b`.
        for a in t_start..t_end {
            scan_tail_vs_range(
                &pts,
                a,
                a + 1,
                cell_end,
                min_d2,
                reach_sq,
                cone.as_ref(),
                &bp,
                avx2,
                acc,
            );
        }
        // Positive half-space neighbor cells.
        let (hk, cx, cy, cz) = cell_keys[c_idx];
        for &[dx, dy, dz] in &neighbor_offsets {
            let Some(nx) = cx.checked_add(dx) else {
                continue;
            };
            let Some(ny) = cy.checked_add(dy) else {
                continue;
            };
            let Some(nz) = cz.checked_add(dz) else {
                continue;
            };
            let Some(&nb_idx) = cell_map.get(&(hk, nx, ny, nz)) else {
                continue;
            };
            let nb_start = cell_starts[nb_idx];
            let nb_end = cell_starts[nb_idx + 1];
            for a in t_start..t_end {
                scan_tail_vs_range(
                    &pts,
                    a,
                    nb_start,
                    nb_end,
                    min_d2,
                    reach_sq,
                    cone.as_ref(),
                    &bp,
                    avx2,
                    acc,
                );
            }
        }
    };

    let acc = if !use_u128 || tasks.len() <= 1 || n_active < 256 {
        let mut acc = PairAcc::new(n_lags, k, use_u128);
        for &task in &tasks {
            run_task(&mut acc, task);
        }
        acc
    } else {
        // Bound live accumulators strictly to `n_workers` (not Rayon's fold subtree count) while
        // lock-free dynamic chunk stealing load-balances uneven cell densities with zero barriers.
        let n_workers = wave().min(tasks.len()).max(1);
        let batch = (tasks.len() / (n_workers * 16)).clamp(1, 32);
        let next = AtomicUsize::new(0);
        (0..n_workers)
            .into_par_iter()
            .map(|_| {
                let mut acc = PairAcc::new(n_lags, k, true);
                loop {
                    let start = next.fetch_add(batch, Ordering::Relaxed);
                    if start >= tasks.len() {
                        break;
                    }
                    let end = (start + batch).min(tasks.len());
                    for &task in &tasks[start..end] {
                        run_task(&mut acc, task);
                    }
                }
                acc
            })
            .reduce(|| PairAcc::new(n_lags, k, true), PairAcc::merge)
    };

    let counts = u64_flat_to_mats(&acc.counts, n_lags, k);
    let kk = k * k;
    let mean_lags: Vec<f64> = (0..n_lags)
        .map(|l| {
            let pairs: u64 = acc.counts[l * kk..(l + 1) * kk].iter().sum();
            if pairs > 0 {
                if let Some(scales) = &scales_opt {
                    (acc.dist_u128[l] as f64) * scales[l].inv_shift / pairs as f64
                } else {
                    acc.dist_f64[l] / pairs as f64
                }
            } else {
                f64::NAN
            }
        })
        .collect();
    Ok(from_counts(lags, mean_lags, counts, directed))
}

struct MergedRun {
    start: Vec<f64>,
    end: Vec<f64>,
    codes: Vec<Code>,
}

/// Merges contiguous zero-gap equal-code intervals within a run (`end[i] == start[i+1] &&
/// codes[i] == codes[i+1]`), preserving any internal micro-gap (`end[i] < start[i+1]`).
fn merge_run(run: &Run) -> MergedRun {
    let n = run.codes.len();
    let mut start = Vec::with_capacity(n);
    let mut end = Vec::with_capacity(n);
    let mut codes = Vec::with_capacity(n);
    if n == 0 {
        return MergedRun { start, end, codes };
    }
    let mut cur_s = run.start[0];
    let mut cur_e = run.end[0];
    let mut cur_c = run.codes[0];
    for i in 1..n {
        if run.start[i] == cur_e && run.codes[i] == cur_c {
            cur_e = run.end[i];
        } else {
            start.push(cur_s);
            end.push(cur_e);
            codes.push(cur_c);
            cur_s = run.start[i];
            cur_e = run.end[i];
            cur_c = run.codes[i];
        }
    }
    start.push(cur_s);
    end.push(cur_e);
    codes.push(cur_c);
    MergedRun { start, end, codes }
}

/// Exact overlap lengths `|[a0, a1] ∩ [b0 - h, b1 - h] ∩ [r0, r1 - h]|` by a two-pointer sweep,
/// accumulated into row-major `out` (`k * k`).
fn run_lengths_into(run: &MergedRun, h: f64, k: usize, out: &mut [f64]) {
    let n = run.codes.len();
    if n == 0 {
        return;
    }
    let r0 = run.start[0];
    let limit = run.end[n - 1] - h;
    if limit <= r0 {
        return;
    }
    let start = &run.start;
    let end = &run.end;
    let codes = &run.codes;
    let mut first = 0usize;
    for a in 0..n {
        let sa = start[a];
        if sa >= limit {
            break;
        }
        let a0 = sa.max(r0);
        let a1 = end[a].min(limit);
        if a1 <= a0 {
            continue;
        }
        let a0_h = a0 + h;
        let a1_h = a1 + h;
        while first < n && end[first] <= a0_h {
            first += 1;
        }
        let ca = codes[a] as usize * k;
        let mut b = first;
        while b < n && start[b] < a1_h {
            let lo = a0_h.max(start[b]);
            let hi = a1_h.min(end[b]);
            if hi > lo {
                out[ca + codes[b] as usize] += hi - lo;
            }
            b += 1;
        }
    }
}

pub fn downhole(
    seqs: &SequenceSet,
    direction: Direction,
    lags: &[f64],
    gap: f64,
) -> Result<Experimental> {
    if lags.is_empty() {
        return invalid("give at least one lag");
    }
    for &h in lags {
        check_positive(h, "lag")?;
    }
    if gap.is_nan() || gap < 0.0 {
        return invalid(format!("gap must be >= 0, got {gap}"));
    }
    let k = seqs.n_categories;
    let n_lags = lags.len();
    check_size(n_lags, k, wave() + 1, 0, "downhole transiogram")?;
    let runs = seqs.runs(direction, gap);
    let merged: Vec<MergedRun> = if runs.len() >= 16 {
        runs.par_iter().map(merge_run).collect()
    } else {
        runs.iter().map(merge_run).collect()
    };
    drop(runs);

    let kk = k * k;
    let mut flat = vec![0.0f64; n_lags * kk];

    // Fixed chunk size (independent of thread count!) ensures an identical floating-point
    // summation tree across 1 vs N threads.
    let chunk_size = if merged.len() <= 64 { 1 } else { 64 };
    let chunks: Vec<&[MergedRun]> = merged.chunks(chunk_size).collect();
    let n_chunks = chunks.len();

    if n_chunks > 0 {
        let eval_chunk = |chunk: &[MergedRun], h: f64| -> Vec<f64> {
            let mut local = vec![0.0f64; kk];
            for run in chunk {
                run_lengths_into(run, h, k, &mut local);
            }
            local
        };

        let tasks_per_wave = wave().max(1);
        if n_lags >= tasks_per_wave {
            // Saturate cores across lags; each lag sums chunks in strict 0..n_chunks order.
            flat.par_chunks_exact_mut(kk)
                .enumerate()
                .for_each(|(l, dst)| {
                    let h = lags[l];
                    let mut chunk_buf = vec![0.0f64; kk];
                    for chunk in &chunks {
                        chunk_buf.fill(0.0);
                        for run in *chunk {
                            run_lengths_into(run, h, k, &mut chunk_buf);
                        }
                        for (a, &b) in dst.iter_mut().zip(&chunk_buf) {
                            *a += b;
                        }
                    }
                });
        } else {
            // Few lags (or single long drillhole): parallelize across (lag, chunk) in bounded
            // waves and reduce chunks in strict 0..n_chunks order per lag.
            let chunk_wave = tasks_per_wave;
            for chunk_slice in chunks.chunks(chunk_wave) {
                let n_cw = chunk_slice.len();
                let partials: Vec<Vec<f64>> = (0..n_lags * n_cw)
                    .into_par_iter()
                    .map(|idx| {
                        let l = idx / n_cw;
                        let c = idx % n_cw;
                        eval_chunk(chunk_slice[c], lags[l])
                    })
                    .collect();
                for l in 0..n_lags {
                    let dst = &mut flat[l * kk..(l + 1) * kk];
                    for c in 0..n_cw {
                        let src = &partials[l * n_cw + c];
                        for (a, &b) in dst.iter_mut().zip(src) {
                            *a += b;
                        }
                    }
                }
            }
        }
    }

    let counts = f64_flat_to_mats(&flat, n_lags, k);
    Ok(from_counts(lags.to_vec(), lags.to_vec(), counts, true))
}

#[derive(Clone, Copy)]
struct LagBox {
    i_lo: usize,
    i_lo_h: usize,
    len: usize,
    j_lo: usize,
    j_lo_h: usize,
    nj: usize,
    k_lo: usize,
    k_lo_h: usize,
    nk: usize,
}

#[inline]
fn lag_box(grid: &Grid, offset: [i64; 3], l: i64) -> Option<LagBox> {
    let d = offset.map(|v| v.checked_mul(l));
    if !(0..3).all(|a| d[a].is_some_and(|v| v.unsigned_abs() < grid.count[a] as u64)) {
        return None;
    }
    let axis = |a: usize| -> (usize, usize, usize) {
        let v = d[a].expect("checked inside grid");
        let mag = v.unsigned_abs() as usize;
        let count = grid.count[a];
        if v >= 0 {
            (0, mag, count - mag)
        } else {
            (mag, 0, count - mag)
        }
    };
    let (i_lo, i_lo_h, len) = axis(0);
    let (j_lo, j_lo_h, nj) = axis(1);
    let (k_lo, k_lo_h, nk) = axis(2);
    if len == 0 || nj == 0 || nk == 0 {
        return None;
    }
    Some(LagBox {
        i_lo,
        i_lo_h,
        len,
        j_lo,
        j_lo_h,
        nj,
        k_lo,
        k_lo_h,
        nk,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_rows_unmasked(
    codes: &[Code],
    nx: usize,
    ny: usize,
    b: &LagBox,
    row_start: usize,
    row_end: usize,
    k: usize,
    out: &mut [u64],
) {
    let len = b.len;
    let mut kz_off = row_start / b.nj;
    let mut j_off = row_start % b.nj;
    for _ in row_start..row_end {
        let row_t = b.i_lo + nx * ((b.j_lo + j_off) + ny * (b.k_lo + kz_off));
        let row_h = b.i_lo_h + nx * ((b.j_lo_h + j_off) + ny * (b.k_lo_h + kz_off));
        let ts = &codes[row_t..row_t + len];
        let hs = &codes[row_h..row_h + len];
        for (&ct, &ch) in ts.iter().zip(hs.iter()) {
            let t = ct as usize;
            let h = ch as usize;
            if t < k && h < k {
                out[t * k + h] += 1;
            }
        }
        j_off += 1;
        if j_off == b.nj {
            j_off = 0;
            kz_off += 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_rows_masked(
    codes: &[Code],
    mask: &[bool],
    nx: usize,
    ny: usize,
    b: &LagBox,
    row_start: usize,
    row_end: usize,
    k: usize,
    out: &mut [u64],
) {
    let len = b.len;
    let mut kz_off = row_start / b.nj;
    let mut j_off = row_start % b.nj;
    for _ in row_start..row_end {
        let row_t = b.i_lo + nx * ((b.j_lo + j_off) + ny * (b.k_lo + kz_off));
        let row_h = b.i_lo_h + nx * ((b.j_lo_h + j_off) + ny * (b.k_lo_h + kz_off));
        let ts = &codes[row_t..row_t + len];
        let hs = &codes[row_h..row_h + len];
        let mt = &mask[row_t..row_t + len];
        let mh = &mask[row_h..row_h + len];
        for idx in 0..len {
            if mt[idx] && mh[idx] {
                let t = ts[idx] as usize;
                let h = hs[idx] as usize;
                if t < k && h < k {
                    out[t * k + h] += 1;
                }
            }
        }
        j_off += 1;
        if j_off == b.nj {
            j_off = 0;
            kz_off += 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accum_rows(
    codes: &[Code],
    mask: Option<&[bool]>,
    nx: usize,
    ny: usize,
    b: &LagBox,
    row_start: usize,
    row_end: usize,
    k: usize,
    out: &mut [u64],
) {
    if let Some(m) = mask {
        accum_rows_masked(codes, m, nx, ny, b, row_start, row_end, k, out);
    } else {
        accum_rows_unmasked(codes, nx, ny, b, row_start, row_end, k, out);
    }
}

/// Sequential unchecked grid pair counter into flat row-major `out` (`n_lags * k * k`),
/// used by `quality.rs` inside an outer parallel loop over realizations.
pub(crate) fn on_grid_counts_seq_into(
    codes: &[Code],
    grid: &Grid,
    mask: Option<&[bool]>,
    offset: [i64; 3],
    n_lags: usize,
    k: usize,
    out: &mut [u64],
) {
    let kk = k * k;
    debug_assert_eq!(out.len(), n_lags * kk);
    out.fill(0);
    let [nx, ny, _] = grid.count;
    for l in 1..=n_lags {
        let Ok(l_i64) = i64::try_from(l) else {
            break;
        };
        let Some(b) = lag_box(grid, offset, l_i64) else {
            continue;
        };
        let dst = &mut out[(l - 1) * kk..l * kk];
        let n_rows = b.nj * b.nk;
        if k <= 8 {
            let mut local = [0u64; 64];
            accum_rows(codes, mask, nx, ny, &b, 0, n_rows, k, &mut local[..kk]);
            dst.copy_from_slice(&local[..kk]);
        } else {
            accum_rows(codes, mask, nx, ny, &b, 0, n_rows, k, dst);
        }
    }
}

/// Parallel unchecked grid pair counter across `(lag, row_slab)` into flat row-major `out`
/// (`n_lags * k * k`). Exact integer `u64` reduction guarantees bit-identical results across
/// thread counts.
pub(crate) fn on_grid_counts_par_into(
    codes: &[Code],
    grid: &Grid,
    mask: Option<&[bool]>,
    offset: [i64; 3],
    n_lags: usize,
    k: usize,
    out: &mut [u64],
) {
    let kk = k * k;
    debug_assert_eq!(out.len(), n_lags * kk);
    let [nx, ny, _] = grid.count;

    let boxes: Vec<Option<LagBox>> = (1..=n_lags)
        .map(|l| {
            i64::try_from(l)
                .ok()
                .and_then(|li| lag_box(grid, offset, li))
        })
        .collect();
    let total_work: usize = boxes.iter().flatten().map(|b| b.len * b.nj * b.nk).sum();

    if total_work < 32_768 {
        on_grid_counts_seq_into(codes, grid, mask, offset, n_lags, k, out);
        return;
    }

    let target_tasks = (wave() * 4).max(16);
    if n_lags >= target_tasks {
        out.par_chunks_exact_mut(kk)
            .enumerate()
            .for_each(|(lag_idx, dst)| {
                dst.fill(0);
                let Some(b) = boxes[lag_idx] else {
                    return;
                };
                let n_rows = b.nj * b.nk;
                if k <= 8 {
                    let mut local = [0u64; 64];
                    accum_rows(codes, mask, nx, ny, &b, 0, n_rows, k, &mut local[..kk]);
                    dst.copy_from_slice(&local[..kk]);
                } else {
                    accum_rows(codes, mask, nx, ny, &b, 0, n_rows, k, dst);
                }
            });
        return;
    }

    // Split each valid lag across contiguous row slabs so even n_lags <= 6 saturates all cores.
    let target_cells_per_task = (total_work / target_tasks).max(4096);
    let mut tasks: Vec<(usize, usize, usize)> = Vec::with_capacity(target_tasks * 2);
    for (lag_idx, b_opt) in boxes.iter().enumerate() {
        let Some(b) = b_opt else {
            continue;
        };
        let n_rows = b.nj * b.nk;
        let rows_per_task = (target_cells_per_task / b.len.max(1)).max(1);
        let mut r = 0;
        while r < n_rows {
            let r_end = (r + rows_per_task).min(n_rows);
            tasks.push((lag_idx, r, r_end));
            r = r_end;
        }
    }

    out.fill(0);
    if k <= 8 {
        let partials: Vec<(usize, [u64; 64])> = tasks
            .par_iter()
            .map(|&(lag_idx, r_start, r_end)| {
                let b = boxes[lag_idx].expect("valid lag box");
                let mut local = [0u64; 64];
                accum_rows(codes, mask, nx, ny, &b, r_start, r_end, k, &mut local[..kk]);
                (lag_idx, local)
            })
            .collect();
        for (lag_idx, local) in partials {
            let dst = &mut out[lag_idx * kk..(lag_idx + 1) * kk];
            for idx in 0..kk {
                dst[idx] += local[idx];
            }
        }
    } else {
        let partials: Vec<(usize, Vec<u64>)> = tasks
            .par_iter()
            .map(|&(lag_idx, r_start, r_end)| {
                let b = boxes[lag_idx].expect("valid lag box");
                let mut local = vec![0u64; kk];
                accum_rows(codes, mask, nx, ny, &b, r_start, r_end, k, &mut local);
                (lag_idx, local)
            })
            .collect();
        for (lag_idx, local) in partials {
            let dst = &mut out[lag_idx * kk..(lag_idx + 1) * kk];
            for idx in 0..kk {
                dst[idx] += local[idx];
            }
        }
    }
}

pub fn on_grid(
    codes: &[Code],
    grid: &Grid,
    mask: Option<&[bool]>,
    offset: [i64; 3],
    n_lags: usize,
    k: usize,
) -> Result<Experimental> {
    let n = grid.n_cells();
    if codes.len() != n {
        return invalid(format!("{} codes for {n} cells", codes.len()));
    }
    grid.check_mask(mask)?;
    if offset == [0; 3] {
        return invalid("offset must be non-zero");
    }
    if n_lags == 0 {
        return invalid("n_lags must be at least 1");
    }
    check_codes(codes, k)?;
    check_size(n_lags, k, 0, 0, "grid transiogram")?;

    let kk = k * k;
    let mut flat = vec![0u64; n_lags * kk];
    on_grid_counts_par_into(codes, grid, mask, offset, n_lags, k, &mut flat);

    let counts = u64_flat_to_mats(&flat, n_lags, k);
    let step = grid.lag(offset).iter().map(|v| v * v).sum::<f64>().sqrt();
    let lags: Vec<f64> = (1..=n_lags).map(|l| l as f64 * step).collect();
    let mean_lags = lags
        .iter()
        .enumerate()
        .map(|(l, &h)| {
            let total: u64 = flat[l * kk..(l + 1) * kk].iter().sum();
            if total > 0 { h } else { f64::NAN }
        })
        .collect();
    Ok(from_counts(lags, mean_lags, counts, true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use transiograms_core::Stream;

    #[test]
    fn dense_point_cloud_avx2_matches_brute_force_and_same_hole() {
        let mut s = Stream::new(19, &[7]);
        let n = 600;
        let coords: Vec<[f64; 3]> = (0..n)
            .map(|_| [s.uniform() * 6.0, s.uniform() * 6.0, s.uniform() * 4.0])
            .collect();
        let codes: Vec<Code> = (0..n).map(|_| s.below(4) as Code).collect();
        let holes: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();

        for (dir, directed, pairs) in [
            (None, false, PairFilter::All),
            (Some([40.0, -15.0]), true, PairFilter::All),
            (Some([40.0, -15.0]), false, PairFilter::SameHole),
            (Some([115.0, 20.0]), true, PairFilter::DifferentHole),
        ] {
            let spec = PairSpec {
                direction: dir,
                lag: 1.0,
                n_lags: 3,
                lag_tolerance: 0.4,
                angle_tolerance: 25.0,
                bandwidth: 1.8,
                vertical_bandwidth: 1.2,
                directed,
                pairs,
            };
            let got = experimental(&coords, &codes, Some(&holes), 4, &spec).unwrap();
            let cone = dir.map(|d| Cone::new(d, &spec));
            let mut want = vec![Mat::zeros(4, 4); 3];
            for t in 0..n {
                for h in 0..n {
                    if t == h {
                        continue;
                    }
                    let same = holes[t] == holes[h];
                    match pairs {
                        PairFilter::SameHole if !same => continue,
                        PairFilter::DifferentHole if same => continue,
                        _ => {}
                    }
                    let dx = coords[h][0] - coords[t][0];
                    let dy = coords[h][1] - coords[t][1];
                    let dz = coords[h][2] - coords[t][2];
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if let Some(c) = &cone {
                        let Some(along) = c.accepts_unordered(dx, dy, dz, d) else {
                            continue;
                        };
                        if directed && along <= 0.0 {
                            continue;
                        }
                    }
                    for l in 1..=3 {
                        if (d - l as f64).abs() <= 0.4 {
                            want[l - 1][(codes[t] as usize, codes[h] as usize)] += 1.0;
                        }
                    }
                }
            }
            assert_eq!(
                got.counts, want,
                "dir={dir:?} directed={directed} pairs={pairs:?}"
            );
        }
    }

    #[test]
    fn downhole_preserves_internal_micro_gaps_without_merging() {
        let ids: Vec<String> = vec!["H0".into(); 3];
        // Intervals [0, 1] code 0, [1.05, 2.0] code 0 (0.05 micro-gap < gap=0.1), [2.0, 3.0] code 0 (zero gap)
        let from = [0.0, 1.05, 2.0];
        let to = [1.0, 2.0, 3.0];
        let codes = [0, 0, 0];
        let seqs = SequenceSet::from_intervals(&ids, &from, &to, &codes, 2).unwrap();
        let got = downhole(&seqs, Direction::Down, &[0.5], 0.1).unwrap();
        // Exact overlap within [0, 1] U [1.05, 3.0] shifted by 0.5:
        // [0, 1] & [-0.5, 0.5] -> 0.5; [0, 1] & [0.55, 2.5] -> 0.45; [1.05, 3.0] & [0.55, 2.5] -> 1.45 => total = 2.40
        assert!(
            (got.counts[0][(0, 0)] - 2.40).abs() < 1e-12,
            "got {}",
            got.counts[0][(0, 0)]
        );
    }
}
