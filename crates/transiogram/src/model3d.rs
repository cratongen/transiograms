use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::matrix::check_probabilities;
use transiograms_core::numerics::{expm_rate, expm_rate_into};
use transiograms_core::{Error, Mat, ROW_TOL, RateMatrix, Result, invalid};

use crate::model1d::mat_to_rm;

const AXES: [&str; 3] = ["x'", "y'", "z'"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransitionModel {
    pub proportions: Vec<f64>,
    /// Principal x', y', z' (z' up), each the +direction generator.
    pub rates: [RateMatrix; 3],
    /// Azimuth, dip, rake in degrees.
    pub rotation: [f64; 3],
    pub background: usize,
}

fn comb(a: f64, u: [f64; 3], b: f64, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a * u[i] + b * v[i])
}

fn dot(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn norm(h: [f64; 3]) -> f64 {
    dot(h, h).sqrt()
}

fn on_axis(v: usize, e: Error) -> Error {
    match e {
        Error::InvalidInput(m) => Error::InvalidInput(format!("axis {}: {m}", AXES[v])),
        Error::Convergence(m) => Error::Convergence(format!("axis {}: {m}", AXES[v])),
    }
}

impl TransitionModel {
    /// Each rate matrix valid with `p^T R = 0` within `1e-10 max|r|`.
    pub fn new(
        proportions: Vec<f64>,
        rates: [RateMatrix; 3],
        rotation: [f64; 3],
        background: usize,
    ) -> Result<Self> {
        let k = proportions.len();
        check_probabilities(&proportions, k)?;
        if background >= k {
            return invalid(format!("background {background} is not a category of {k}"));
        }
        if let Some(a) = rotation.iter().position(|a| !a.is_finite()) {
            return invalid(format!(
                "rotation angle {a} = {} is not finite",
                rotation[a]
            ));
        }
        for (v, r) in rates.iter().enumerate() {
            if r.k() != k {
                return invalid(format!(
                    "axis {} rates are {}x{}, proportions have {k} categories",
                    AXES[v],
                    r.k(),
                    r.k()
                ));
            }
            r.validate().map_err(|e| on_axis(v, e))?;
            let m = r.matrix();
            let scale = m.amax();
            for j in 0..k {
                let s: f64 = (0..k).map(|i| proportions[i] * m[(i, j)]).sum();
                if s.abs() > 1e-10 * scale {
                    return invalid(format!(
                        "axis {} rates miss p^T R = 0 by {s} in column {j}",
                        AXES[v]
                    ));
                }
            }
        }
        Ok(Self {
            proportions,
            rates,
            rotation,
            background,
        })
    }

    /// Per axis: embedded given -> background fill; None -> maximum entropy (symmetric).
    pub fn from_geology(
        proportions: &[f64],
        mean_lengths: [&[f64]; 3],
        embedded: [Option<&Mat>; 3],
        background: usize,
        rotation: [f64; 3],
    ) -> Result<Self> {
        let k = proportions.len();
        check_probabilities(proportions, k)?;
        if background >= k {
            return invalid(format!("background {background} is not a category of {k}"));
        }
        let mut rates = Vec::with_capacity(3);
        for v in 0..3 {
            let r = RateMatrix::from_geology_axis(
                proportions,
                mean_lengths[v],
                embedded[v],
                background,
                false,
            )
            .map_err(|e| on_axis(v, e))?;
            rates.push(r);
        }
        Self::new(
            proportions.to_vec(),
            rates.try_into().expect("three axes"),
            rotation,
            background,
        )
    }

    pub fn k(&self) -> usize {
        self.proportions.len()
    }

    pub(crate) fn axes(&self) -> [[f64; 3]; 3] {
        if self.rotation == [0.0; 3] {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
        let [(sa, ca), (sd, cd), (sr, cr)] = self.rotation.map(|v| v.to_radians().sin_cos());
        let x1 = [ca, -sa, 0.0];
        let y1 = [sa, ca, 0.0];
        let z1 = [0.0, 0.0, 1.0];
        let y2 = comb(cd, y1, -sd, z1);
        let z2 = comb(sd, y1, cd, z1);
        [comb(cr, x1, -sr, z2), y2, comb(sr, x1, cr, z2)]
    }

    pub fn to_principal(&self, h: [f64; 3]) -> [f64; 3] {
        self.axes().map(|axis| dot(h, axis))
    }

    /// `h != 0`.
    pub fn rates_along(&self, h: [f64; 3]) -> Result<RateMatrix> {
        let length = norm(h);
        if !(length > 0.0 && length.is_finite()) {
            return invalid(format!(
                "rates_along needs a non-zero finite lag, got {h:?}"
            ));
        }
        let k = self.k();
        if k == 1 {
            return Ok(self.rates[0].clone());
        }
        let hp = self.to_principal(h);
        let mut active = [0usize; 3];
        let mut n_active = 0usize;
        for (v, &coord) in hp.iter().enumerate() {
            if coord != 0.0 {
                active[n_active] = v;
                n_active += 1;
            }
        }
        match n_active {
            0 => return invalid(format!("lag {h:?} has no principal component")),
            1 => {
                let v = active[0];
                return Ok(if hp[v] >= 0.0 {
                    self.rates[v].clone()
                } else {
                    self.rates[v].reversed(&self.proportions)
                });
            }
            _ => {}
        }
        let mut rev: [Option<RateMatrix>; 3] = [None, None, None];
        for &v in &active[..n_active] {
            if hp[v] < 0.0 {
                rev[v] = Some(self.rates[v].reversed(&self.proportions));
            }
        }
        let mat_of = |v: usize| -> &Mat {
            match &rev[v] {
                Some(r) => r.matrix(),
                None => self.rates[v].matrix(),
            }
        };
        let q = self.background;
        let mut partial = Mat::zeros(k, k);
        if n_active == 2 {
            let (v0, v1) = (active[0], active[1]);
            let (c0, c1) = (hp[v0].abs() / length, hp[v1].abs() / length);
            let (m0, m1) = (mat_of(v0), mat_of(v1));
            for j in 0..k {
                if j == q {
                    continue;
                }
                for i in 0..k {
                    if i == q {
                        continue;
                    }
                    let a = c0 * m0[(i, j)];
                    let b = c1 * m1[(i, j)];
                    let s = (a * a + b * b).sqrt();
                    partial[(i, j)] = if i == j { -s } else { s };
                }
            }
        } else {
            let (c0, c1, c2) = (
                hp[0].abs() / length,
                hp[1].abs() / length,
                hp[2].abs() / length,
            );
            let (m0, m1, m2) = (mat_of(0), mat_of(1), mat_of(2));
            for j in 0..k {
                if j == q {
                    continue;
                }
                for i in 0..k {
                    if i == q {
                        continue;
                    }
                    let a = c0 * m0[(i, j)];
                    let b = c1 * m1[(i, j)];
                    let d = c2 * m2[(i, j)];
                    let s = (a * a + b * b + d * d).sqrt();
                    partial[(i, j)] = if i == j { -s } else { s };
                }
            }
        }
        RateMatrix::from_partial(&partial, &self.proportions, q)
            .map_err(|e| Error::InvalidInput(format!("interpolated rates along {h:?}: {e}")))
    }

    /// Precomputes principal axes and row-major positive/reversed rate matrices for fast repeated
    /// closeness, transition, batch, and table evaluations.
    pub fn prepare(&self) -> Result<PreparedModel> {
        let k = self.k();
        check_probabilities(&self.proportions, k)?;
        if self.background >= k {
            return invalid(format!(
                "background {} is not a category of {k}",
                self.background
            ));
        }
        if let Some(a) = self.rotation.iter().position(|a| !a.is_finite()) {
            return invalid(format!(
                "rotation angle {a} = {} is not finite",
                self.rotation[a]
            ));
        }
        for (v, r) in self.rates.iter().enumerate() {
            if r.k() != k {
                return invalid(format!(
                    "axis {} rates are {}x{}, proportions have {k} categories",
                    AXES[v],
                    r.k(),
                    r.k()
                ));
            }
        }
        let axes = self.axes();
        let kk = k * k;
        let mut pos_rm = [Vec::new(), Vec::new(), Vec::new()];
        let mut neg_rm = [Vec::new(), Vec::new(), Vec::new()];
        let mut pos_trace = [0.0f64; 3];
        let mut neg_trace = [0.0f64; 3];
        for v in 0..3 {
            let mut pr = vec![0.0f64; kk];
            mat_to_rm(self.rates[v].matrix(), &mut pr);
            pos_trace[v] = self.rates[v].matrix().trace();

            let rev = self.rates[v].reversed(&self.proportions);
            let mut nr = vec![0.0f64; kk];
            mat_to_rm(rev.matrix(), &mut nr);
            neg_trace[v] = rev.matrix().trace();

            pos_rm[v] = pr;
            neg_rm[v] = nr;
        }
        Ok(PreparedModel {
            k,
            background: self.background,
            axes,
            proportions: self.proportions.clone(),
            pos_rm,
            neg_rm,
            pos_trace,
            neg_trace,
        })
    }

    /// `T(0) = I`. Panics when the interpolated rates along `h` are invalid (see `rates_along`).
    pub fn transition(&self, h: [f64; 3]) -> Mat {
        let k = self.k();
        if h == [0.0; 3] {
            return Mat::identity(k, k);
        }
        let r = self
            .rates_along(h)
            .unwrap_or_else(|e| panic!("transition({h:?}): {e}"));
        expm_rate(r.matrix(), norm(h))
    }

    pub(crate) fn try_closeness(&self, h: [f64; 3]) -> Result<f64> {
        let k = self.k();
        if k == 1 || h == [0.0; 3] {
            return Ok(1.0);
        }
        let trace = self.rates_along(h)?.matrix().trace();
        Ok((norm(h) * trace / (k - 1) as f64).exp())
    }

    /// `det T(h)^(1/(k-1))`; 1 when k = 1.
    pub fn closeness(&self, h: [f64; 3]) -> f64 {
        self.try_closeness(h)
            .unwrap_or_else(|e| panic!("closeness({h:?}): {e}"))
    }

    /// NaN for every category at `h = 0`, where no direction is defined.
    pub fn mean_lengths(&self, h: [f64; 3]) -> Vec<f64> {
        if h == [0.0; 3] {
            return vec![f64::NAN; self.k()];
        }
        self.rates_along(h)
            .unwrap_or_else(|e| panic!("mean_lengths({h:?}): {e}"))
            .mean_lengths()
    }
}

/// Precomputed principal axes and flat row-major positive/reversed generators for a
/// [`TransitionModel`], avoiding repeated trigonometry, reversals, and heap allocations in hot
/// loops and batch evaluations.
#[derive(Clone, Debug)]
pub struct PreparedModel {
    k: usize,
    background: usize,
    axes: [[f64; 3]; 3],
    proportions: Vec<f64>,
    pos_rm: [Vec<f64>; 3],
    neg_rm: [Vec<f64>; 3],
    pos_trace: [f64; 3],
    neg_trace: [f64; 3],
}

impl PreparedModel {
    #[inline]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn proportions(&self) -> &[f64] {
        &self.proportions
    }

    #[inline]
    pub fn background(&self) -> usize {
        self.background
    }

    #[inline]
    pub(crate) fn axes(&self) -> [[f64; 3]; 3] {
        self.axes
    }

    #[inline]
    pub fn to_principal(&self, h: [f64; 3]) -> [f64; 3] {
        [
            dot(h, self.axes[0]),
            dot(h, self.axes[1]),
            dot(h, self.axes[2]),
        ]
    }

    #[inline]
    fn axis_rm(&self, v: usize, coord: f64) -> &[f64] {
        if coord >= 0.0 {
            &self.pos_rm[v]
        } else {
            &self.neg_rm[v]
        }
    }

    /// Interpolates the row-major rate matrix along `h` into `q_rm` (`k * k`) with exact Carle
    /// background-fill validation, returning `|h|`.
    pub(crate) fn interp_rates_into(&self, h: [f64; 3], q_rm: &mut [f64]) -> Result<f64> {
        let k = self.k;
        debug_assert_eq!(q_rm.len(), k * k);
        let length = norm(h);
        if !(length > 0.0 && length.is_finite()) {
            return invalid(format!(
                "rates_along needs a non-zero finite lag, got {h:?}"
            ));
        }
        if k == 1 {
            q_rm[0] = self.pos_rm[0][0];
            return Ok(length);
        }
        let hp = self.to_principal(h);
        let mut active = [0usize; 3];
        let mut n_active = 0usize;
        for (v, &coord) in hp.iter().enumerate() {
            if coord != 0.0 {
                active[n_active] = v;
                n_active += 1;
            }
        }
        match n_active {
            0 => return invalid(format!("lag {h:?} has no principal component")),
            1 => {
                let v = active[0];
                q_rm.copy_from_slice(self.axis_rm(v, hp[v]));
                return Ok(length);
            }
            _ => {}
        }

        let q = self.background;
        let mut scale = 0.0f64;

        if n_active == 2 {
            let (v0, v1) = (active[0], active[1]);
            let (c0, c1) = (hp[v0].abs() / length, hp[v1].abs() / length);
            let (r0, r1) = (self.axis_rm(v0, hp[v0]), self.axis_rm(v1, hp[v1]));
            for i in 0..k {
                if i == q {
                    continue;
                }
                let base = i * k;
                for j in 0..k {
                    if j == q {
                        continue;
                    }
                    let idx = base + j;
                    let a = c0 * r0[idx];
                    let b = c1 * r1[idx];
                    let s = (a * a + b * b).sqrt();
                    scale = scale.max(s);
                    q_rm[idx] = if i == j { -s } else { s };
                }
            }
        } else {
            let (c0, c1, c2) = (
                hp[0].abs() / length,
                hp[1].abs() / length,
                hp[2].abs() / length,
            );
            let (r0, r1, r2) = (
                self.axis_rm(0, hp[0]),
                self.axis_rm(1, hp[1]),
                self.axis_rm(2, hp[2]),
            );
            for i in 0..k {
                if i == q {
                    continue;
                }
                let base = i * k;
                for j in 0..k {
                    if j == q {
                        continue;
                    }
                    let idx = base + j;
                    let a = c0 * r0[idx];
                    let b = c1 * r1[idx];
                    let d = c2 * r2[idx];
                    let s = (a * a + b * b + d * d).sqrt();
                    scale = scale.max(s);
                    q_rm[idx] = if i == j { -s } else { s };
                }
            }
        }

        let tol_neg = -1e-12 * scale;
        for i in 0..k {
            if i == q {
                continue;
            }
            let base = i * k;
            let mut sum = 0.0;
            for j in 0..k {
                if j != q {
                    sum += q_rm[base + j];
                }
            }
            let v = -sum;
            if !(v >= tol_neg && v.is_finite()) {
                return invalid(format!(
                    "interpolated rates along {h:?}: rates incompatible with proportions: entry ({i}, {q}) = {v}"
                ));
            }
            q_rm[base + q] = v.max(0.0);
        }

        let p = &self.proportions;
        let mut q_off = 0.0;
        for j in 0..k {
            if j == q {
                continue;
            }
            let mut sum = 0.0;
            for (i, &pi) in p.iter().enumerate() {
                if i != q {
                    sum += pi * q_rm[i * k + j];
                }
            }
            let v = -sum / p[q];
            if !(v >= tol_neg && v.is_finite()) {
                return invalid(format!(
                    "interpolated rates along {h:?}: rates incompatible with proportions: entry ({q}, {j}) = {v}"
                ));
            }
            let v = v.max(0.0);
            q_rm[q * k + j] = v;
            q_off += v;
        }
        q_rm[q * k + q] = -q_off;

        let mut scale_all = 0.0f64;
        for &v in q_rm.iter() {
            if !v.is_finite() {
                return invalid(format!(
                    "interpolated rates along {h:?}: non-finite rate entry {v}"
                ));
            }
            scale_all = scale_all.max(v.abs());
        }
        let row_tol = ROW_TOL * scale_all;
        for i in 0..k {
            let row = &q_rm[i * k..(i + 1) * k];
            if row[i] >= 0.0 {
                return invalid(format!(
                    "interpolated rates along {h:?}: rate matrix diagonal ({i}, {i}) = {} must be negative",
                    row[i]
                ));
            }
            let sum: f64 = row.iter().sum();
            if sum.abs() > row_tol {
                return invalid(format!(
                    "interpolated rates along {h:?}: rate matrix row {i} sums to {sum}, not 0"
                ));
            }
        }
        Ok(length)
    }

    /// Evaluates `closeness(h)` with exact Carle background-fill validation and zero heap
    /// allocation for `k <= 8`.
    pub fn try_closeness(&self, h: [f64; 3]) -> Result<f64> {
        let k = self.k;
        if k == 1 || h == [0.0; 3] {
            return Ok(1.0);
        }
        let length = norm(h);
        if !(length > 0.0 && length.is_finite()) {
            return invalid(format!(
                "rates_along needs a non-zero finite lag, got {h:?}"
            ));
        }
        let hp = self.to_principal(h);
        let mut active = [0usize; 3];
        let mut n_active = 0usize;
        for (v, &coord) in hp.iter().enumerate() {
            if coord != 0.0 {
                active[n_active] = v;
                n_active += 1;
            }
        }
        match n_active {
            0 => return invalid(format!("lag {h:?} has no principal component")),
            1 => {
                let v = active[0];
                let trace = if hp[v] >= 0.0 {
                    self.pos_trace[v]
                } else {
                    self.neg_trace[v]
                };
                return Ok((length * trace / (k - 1) as f64).exp());
            }
            _ => {}
        }

        let q = self.background;
        let p = &self.proportions;

        if k == 2 {
            let i0 = 1 - q;
            let idx = i0 * 2 + i0;
            let s = if n_active == 2 {
                let (v0, v1) = (active[0], active[1]);
                let a = (hp[v0].abs() / length) * self.axis_rm(v0, hp[v0])[idx];
                let b = (hp[v1].abs() / length) * self.axis_rm(v1, hp[v1])[idx];
                (a * a + b * b).sqrt()
            } else {
                let a = (hp[0].abs() / length) * self.axis_rm(0, hp[0])[idx];
                let b = (hp[1].abs() / length) * self.axis_rm(1, hp[1])[idx];
                let d = (hp[2].abs() / length) * self.axis_rm(2, hp[2])[idx];
                (a * a + b * b + d * d).sqrt()
            };
            if !(s > 0.0 && s.is_finite()) {
                return invalid(format!(
                    "interpolated rates along {h:?}: non-positive diagonal rate"
                ));
            }
            let r_qq = -p[i0] * s / p[q];
            if !(r_qq < 0.0 && r_qq.is_finite()) {
                return invalid(format!(
                    "interpolated rates along {h:?}: background diagonal rate {r_qq} must be negative"
                ));
            }
            let trace = if q == 0 { r_qq - s } else { -s + r_qq };
            return Ok((length * trace).exp());
        }

        let mut row_q_stack = [0.0f64; 8];
        let mut col_p_stack = [0.0f64; 8];
        let mut diag_stack = [0.0f64; 8];
        let mut row_q_vec;
        let mut col_p_vec;
        let mut diag_vec;
        let (row_q_cand, col_p_sum, diag): (&mut [f64], &mut [f64], &mut [f64]) = if k <= 8 {
            (
                &mut row_q_stack[..k],
                &mut col_p_stack[..k],
                &mut diag_stack[..k],
            )
        } else {
            row_q_vec = vec![0.0f64; k];
            col_p_vec = vec![0.0f64; k];
            diag_vec = vec![0.0f64; k];
            (&mut row_q_vec, &mut col_p_vec, &mut diag_vec)
        };

        let mut scale = 0.0f64;

        if n_active == 2 {
            let (v0, v1) = (active[0], active[1]);
            let (c0, c1) = (hp[v0].abs() / length, hp[v1].abs() / length);
            let (r0, r1) = (self.axis_rm(v0, hp[v0]), self.axis_rm(v1, hp[v1]));
            for i in 0..k {
                if i == q {
                    continue;
                }
                let base = i * k;
                let pi = p[i];
                let mut row_sum = 0.0;
                for j in 0..k {
                    if j == q {
                        continue;
                    }
                    let idx = base + j;
                    let a = c0 * r0[idx];
                    let b = c1 * r1[idx];
                    let s = (a * a + b * b).sqrt();
                    scale = scale.max(s);
                    let entry = if i == j {
                        if !(s > 0.0 && s.is_finite()) {
                            return invalid(format!(
                                "interpolated rates along {h:?}: rate matrix diagonal ({i}, {i}) must be negative"
                            ));
                        }
                        diag[i] = -s;
                        -s
                    } else {
                        s
                    };
                    row_sum += entry;
                    col_p_sum[j] += pi * entry;
                }
                row_q_cand[i] = -row_sum;
            }
        } else {
            let (c0, c1, c2) = (
                hp[0].abs() / length,
                hp[1].abs() / length,
                hp[2].abs() / length,
            );
            let (r0, r1, r2) = (
                self.axis_rm(0, hp[0]),
                self.axis_rm(1, hp[1]),
                self.axis_rm(2, hp[2]),
            );
            for i in 0..k {
                if i == q {
                    continue;
                }
                let base = i * k;
                let pi = p[i];
                let mut row_sum = 0.0;
                for j in 0..k {
                    if j == q {
                        continue;
                    }
                    let idx = base + j;
                    let a = c0 * r0[idx];
                    let b = c1 * r1[idx];
                    let d = c2 * r2[idx];
                    let s = (a * a + b * b + d * d).sqrt();
                    scale = scale.max(s);
                    let entry = if i == j {
                        if !(s > 0.0 && s.is_finite()) {
                            return invalid(format!(
                                "interpolated rates along {h:?}: rate matrix diagonal ({i}, {i}) must be negative"
                            ));
                        }
                        diag[i] = -s;
                        -s
                    } else {
                        s
                    };
                    row_sum += entry;
                    col_p_sum[j] += pi * entry;
                }
                row_q_cand[i] = -row_sum;
            }
        }

        let tol_neg = -1e-12 * scale;
        for (i, &v) in row_q_cand.iter().enumerate() {
            if i != q && !(v >= tol_neg && v.is_finite()) {
                return invalid(format!(
                    "interpolated rates along {h:?}: rates incompatible with proportions: entry ({i}, {q}) = {v}"
                ));
            }
        }
        let mut r_qq = 0.0;
        for (j, &s) in col_p_sum.iter().enumerate() {
            if j == q {
                continue;
            }
            let v = -s / p[q];
            if !(v >= tol_neg && v.is_finite()) {
                return invalid(format!(
                    "interpolated rates along {h:?}: rates incompatible with proportions: entry ({q}, {j}) = {v}"
                ));
            }
            r_qq -= v.max(0.0);
        }
        if !(r_qq < 0.0 && r_qq.is_finite()) {
            return invalid(format!(
                "interpolated rates along {h:?}: rate matrix diagonal ({q}, {q}) = {r_qq} must be negative"
            ));
        }
        diag[q] = r_qq;
        let mut trace = 0.0;
        for &d_ii in diag.iter() {
            trace += d_ii;
        }
        Ok((length * trace / (k - 1) as f64).exp())
    }

    /// Evaluates `T(h)` into contiguous row-major `out_rm` (`k * k`), with zero heap allocation
    /// for `k <= 8`.
    pub fn transition_into(&self, h: [f64; 3], out_rm: &mut [f64]) -> Result<()> {
        let k = self.k;
        let kk = k * k;
        assert_eq!(out_rm.len(), kk, "out_rm must have k * k entries");
        if h == [0.0; 3] {
            out_rm.fill(0.0);
            for i in 0..k {
                out_rm[i * k + i] = 1.0;
            }
            return Ok(());
        }
        if k <= 8 {
            let mut q_rm = [0.0f64; 64];
            let len = self.interp_rates_into(h, &mut q_rm[..kk])?;
            expm_rate_into(&q_rm[..kk], k, len, out_rm);
        } else {
            let mut q_rm = vec![0.0f64; kk];
            let len = self.interp_rates_into(h, &mut q_rm)?;
            expm_rate_into(&q_rm, k, len, out_rm);
        }
        Ok(())
    }

    /// Evaluates `T(h)` for every lag in `hs`, writing contiguous row-major `(n, k, k)` into
    /// `out_rm`. Uses Rayon parallelism when `hs.len() >= 64`.
    pub fn transition_batch_into(&self, hs: &[[f64; 3]], out_rm: &mut [f64]) -> Result<()> {
        let kk = self.k * self.k;
        assert_eq!(
            out_rm.len(),
            hs.len() * kk,
            "out_rm must have hs.len() * k * k entries"
        );
        if hs.is_empty() || self.k == 0 {
            return Ok(());
        }
        if hs.len() >= 64 {
            out_rm
                .par_chunks_exact_mut(kk)
                .zip(hs.par_iter())
                .try_for_each(|(dst, &h)| self.transition_into(h, dst))
        } else {
            for (dst, &h) in out_rm.chunks_exact_mut(kk).zip(hs) {
                self.transition_into(h, dst)?;
            }
            Ok(())
        }
    }

    /// Evaluates `closeness(h)` for every lag in `hs`. Uses Rayon parallelism when `hs.len() >= 64`.
    pub fn closeness_batch(&self, hs: &[[f64; 3]]) -> Result<Vec<f64>> {
        if hs.len() >= 64 {
            hs.par_iter().map(|&h| self.try_closeness(h)).collect()
        } else {
            hs.iter().map(|&h| self.try_closeness(h)).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_model_matches_transition_model_across_k_and_rotations() {
        for k in [1usize, 2, 3, 5, 9] {
            let p: Vec<f64> = (0..k).map(|i| (i + 1) as f64).collect();
            let p_sum: f64 = p.iter().sum();
            let p: Vec<f64> = p.into_iter().map(|v| v / p_sum).collect();
            let l0: Vec<f64> = p.iter().map(|&pi| 12.0 * pi).collect();
            let l1: Vec<f64> = p.iter().map(|&pi| 6.0 * pi).collect();
            let l2: Vec<f64> = p.iter().map(|&pi| 2.0 * pi).collect();
            let rot = if k % 2 == 0 {
                [0.0; 3]
            } else {
                [35.0, -20.0, 15.0]
            };
            let m = TransitionModel::from_geology(
                &p,
                [l0.as_slice(), l1.as_slice(), l2.as_slice()],
                [None, None, None],
                k - 1,
                rot,
            )
            .unwrap();
            let prep = m.prepare().unwrap();

            let mut hs = vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -2.0, 0.0],
                [0.0, 0.0, 0.5],
                [1.5, -0.7, 0.3],
                [-2.0, 1.1, -0.8],
            ];
            for idx in 0..70 {
                let a = idx as f64 * 0.23 - 5.0;
                hs.push([a, a * 0.4 + 0.3, -a * 0.2 + 0.1]);
            }

            let cs = prep.closeness_batch(&hs).unwrap();
            let mut ts = vec![0.0f64; hs.len() * k * k];
            prep.transition_batch_into(&hs, &mut ts).unwrap();

            for (idx, &h) in hs.iter().enumerate() {
                assert!(
                    (cs[idx] - m.closeness(h)).abs() < 1e-13,
                    "k={k} h={h:?} closeness mismatch"
                );
                let expected = m.transition(h);
                let got = &ts[idx * k * k..(idx + 1) * k * k];
                for i in 0..k {
                    for j in 0..k {
                        assert!(
                            (got[i * k + j] - expected[(i, j)]).abs() < 1e-12,
                            "k={k} h={h:?} ({i},{j})"
                        );
                    }
                }
            }
        }
    }
}
