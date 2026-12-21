use std::cell::RefCell;
use std::ops::Range;

use rayon::prelude::*;
use transiograms_core::matrix::check_probabilities;
use transiograms_core::numerics::{PreparedRate, expm_rate_into, golden_section, nelder_mead};
use transiograms_core::{Mat, ROW_TOL, RateMatrix, Result, TransitionMatrix, convergence, invalid};

use crate::experimental::Experimental;
use crate::model1d::{Entry, Model1D, Structure, matmul_rm, normalise_rows_rm};

fn check_experimental(exp: &Experimental) -> Result<usize> {
    let n = exp.lags.len();
    if n == 0 {
        return invalid("the experimental transiogram has no lags");
    }
    if exp.mean_lags.len() != n
        || exp.probabilities.len() != n
        || exp.tail_totals.len() != n
        || exp.counts.len() != n
    {
        return invalid("the experimental transiogram arrays have different lengths");
    }
    let k = exp.probabilities[0].nrows();
    if k == 0
        || exp
            .probabilities
            .iter()
            .any(|p| p.nrows() != k || p.ncols() != k)
        || exp.tail_totals.iter().any(|t| t.len() != k)
    {
        return invalid("the experimental transiogram matrices must all be k x k");
    }
    Ok(k)
}

/// Mean lag when known, else the nominal lag.
fn effective_lags(exp: &Experimental) -> Vec<f64> {
    exp.lags
        .iter()
        .zip(&exp.mean_lags)
        .map(|(&l, &m)| if m.is_finite() && m > 0.0 { m } else { l })
        .collect()
}

/// `(h, i, N_i, row of t_hat)` for every usable row.
fn usable_rows(exp: &Experimental) -> Vec<(f64, usize, f64, Vec<f64>)> {
    let lags = effective_lags(exp);
    let mut out = Vec::new();
    for (l, &h) in lags.iter().enumerate() {
        if !(h > 0.0 && h.is_finite()) {
            continue;
        }
        for (i, &n) in exp.tail_totals[l].iter().enumerate() {
            let row: Vec<f64> = exp.probabilities[l].row(i).iter().copied().collect();
            if n > 0.0 && row.iter().all(|v| v.is_finite()) {
                out.push((h, i, n, row));
            }
        }
    }
    out
}

fn initial_rates(exp: &Experimental, k: usize) -> Result<RateMatrix> {
    let lags = effective_lags(exp);
    let Some(l) = (0..lags.len()).find(|&l| {
        lags[l] > 0.0
            && exp.tail_totals[l].iter().all(|&n| n > 0.0)
            && exp.probabilities[l].iter().all(|v| v.is_finite())
    }) else {
        return invalid("no lag has every category as a tail: pass start=");
    };
    let t = &exp.probabilities[l];
    if let Ok((r, _)) =
        TransitionMatrix::new(t.clone()).and_then(|m| RateMatrix::from_transition(&m, lags[l]))
    {
        return Ok(r);
    }
    let total: f64 = exp.tail_totals[l].iter().sum();
    let p: Vec<f64> = exp.tail_totals[l].iter().map(|n| n / total).collect();
    let lengths: Vec<f64> = (0..k)
        .map(|i| lags[l] / (1.0 - t[(i, i)]).max(1e-6))
        .collect();
    RateMatrix::max_entropy(&p, &lengths).or_else(|_| {
        convergence("no starting rates from the first lag (no matrix logarithm, no maximum-entropy chain): pass start=")
    })
}

struct GroupedRows {
    lags: Vec<f64>,
    ranges: Vec<Range<usize>>,
    row_i: Vec<usize>,
    row_n: Vec<f64>,
    row_t: Vec<f64>,
    k: usize,
    is_regular: bool,
}

impl GroupedRows {
    fn from_rows(rows: &[(f64, usize, f64, Vec<f64>)], k: usize) -> Self {
        let mut idx_by_lag: Vec<(f64, usize)> =
            rows.iter().enumerate().map(|(idx, r)| (r.0, idx)).collect();
        idx_by_lag.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        let mut lags = Vec::new();
        let mut ranges = Vec::new();
        let mut row_i = Vec::with_capacity(rows.len());
        let mut row_n = Vec::with_capacity(rows.len());
        let mut row_t = Vec::with_capacity(rows.len() * k);

        let mut pos = 0;
        while pos < idx_by_lag.len() {
            let h = idx_by_lag[pos].0;
            let start = row_i.len();
            while pos < idx_by_lag.len() && idx_by_lag[pos].0 == h {
                let (_, r_idx) = idx_by_lag[pos];
                let (_, i, n, ref row) = rows[r_idx];
                row_i.push(i);
                row_n.push(n);
                row_t.extend_from_slice(row);
                pos += 1;
            }
            lags.push(h);
            ranges.push(start..row_i.len());
        }

        let is_regular = lags.len() >= 2 && {
            let step = lags[0];
            lags.iter()
                .enumerate()
                .all(|(idx, &h)| (h - (idx as f64 + 1.0) * step).abs() <= 1e-12 * h)
        };

        Self {
            lags,
            ranges,
            row_i,
            row_n,
            row_t,
            k,
            is_regular,
        }
    }

    #[inline]
    fn sse_group(&self, group_idx: usize, t_rm: &[f64]) -> f64 {
        let k = self.k;
        let mut acc = 0.0;
        for r in self.ranges[group_idx].clone() {
            let i = self.row_i[r];
            let n = self.row_n[r];
            let target = &self.row_t[r * k..(r + 1) * k];
            let pred = &t_rm[i * k..(i + 1) * k];
            let mut s = 0.0;
            for j in 0..k {
                let d = target[j] - pred[j];
                s += d * d;
            }
            acc += n * s;
        }
        acc
    }
}

/// Builds row-major `q_rm` from unconstrained log-rates `x` with Carle background fill and
/// validates the exact constraints of `RateMatrix::from_partial` + `RateMatrix::new`.
#[inline]
fn fill_and_validate_q_rm(
    x: &[f64],
    others: &[usize],
    p: &[f64],
    q: usize,
    inv_pq: f64,
    k: usize,
    q_rm: &mut [f64],
) -> bool {
    let m = others.len();
    let mut scale = 0.0f64;
    for (ii, &i) in others.iter().enumerate() {
        let row = &mut q_rm[i * k..(i + 1) * k];
        let x_row = &x[ii * m..(ii + 1) * m];
        for (jj, &j) in others.iter().enumerate() {
            let v = x_row[jj].exp();
            if !v.is_finite() {
                return false;
            }
            scale = scale.max(v);
            row[j] = if i == j { -v } else { v };
        }
    }
    let tol_neg = -1e-12 * scale;
    for &i in others {
        let row = &mut q_rm[i * k..(i + 1) * k];
        let mut sum = 0.0;
        for &j in others {
            sum += row[j];
        }
        let v = -sum;
        if !(v >= tol_neg && v.is_finite()) {
            return false;
        }
        row[q] = v.max(0.0);
    }
    let mut q_off = 0.0;
    for &j in others {
        let mut sum = 0.0;
        for &i in others {
            sum += p[i] * q_rm[i * k + j];
        }
        let v = -sum * inv_pq;
        if !(v >= tol_neg && v.is_finite()) {
            return false;
        }
        let v = v.max(0.0);
        q_rm[q * k + j] = v;
        q_off += v;
    }
    q_rm[q * k + q] = -q_off;

    let mut scale_all = 0.0f64;
    for &v in &q_rm[..k * k] {
        if !v.is_finite() {
            return false;
        }
        scale_all = scale_all.max(v.abs());
    }
    let row_tol = ROW_TOL * scale_all;
    for i in 0..k {
        let row = &q_rm[i * k..(i + 1) * k];
        if row[i] >= 0.0 {
            return false;
        }
        let mut sum = 0.0;
        for &v in row {
            sum += v;
        }
        if sum.abs() > row_tol {
            return false;
        }
    }
    true
}

fn eval_grouped_sse(
    grouped: &GroupedRows,
    q_rm: &[f64],
    t1: &mut [f64],
    t_cur: &mut [f64],
    t_next: &mut [f64],
) -> f64 {
    let k = grouped.k;
    let n_lags = grouped.lags.len();
    if n_lags == 1 {
        expm_rate_into(q_rm, k, grouped.lags[0], t1);
        return grouped.sse_group(0, t1);
    }
    if grouped.is_regular {
        let step = grouped.lags[0];
        expm_rate_into(q_rm, k, step, t1);
        let mut sse = grouped.sse_group(0, t1);
        t_cur.copy_from_slice(t1);
        let mut since_anchor = 0usize;
        for idx in 1..n_lags {
            if since_anchor < 64 {
                matmul_rm(t_cur, t1, t_next, k);
                normalise_rows_rm(t_next, k);
                since_anchor += 1;
            } else {
                expm_rate_into(q_rm, k, grouped.lags[idx], t_next);
                since_anchor = 0;
            }
            sse += grouped.sse_group(idx, t_next);
            t_cur.copy_from_slice(t_next);
        }
        sse
    } else {
        let prepared = PreparedRate::from_row_major(q_rm, k);
        let mut sse = 0.0;
        for (idx, &h) in grouped.lags.iter().enumerate() {
            prepared.eval_into(h, t1);
            sse += grouped.sse_group(idx, t1);
        }
        sse
    }
}

impl Model1D {
    pub fn fit_markov(
        exp: &Experimental,
        proportions: Option<&[f64]>,
        background: usize,
        start: Option<&RateMatrix>,
    ) -> Result<Self> {
        let k = check_experimental(exp)?;
        if background >= k {
            return invalid(format!("background {background} is not a category of {k}"));
        }
        let start = match start {
            Some(r) if r.k() != k => {
                return invalid(format!("start rates are {}x{}, not {k}x{k}", r.k(), r.k()));
            }
            Some(r) => r.clone(),
            None => initial_rates(exp, k)?,
        };
        let p = match proportions {
            Some(p) => p.to_vec(),
            None => start.stationary()?,
        };
        check_probabilities(&p, k)?;
        if k == 1 {
            return Ok(Model1D::Markov {
                proportions: p,
                rates: RateMatrix::new(Mat::zeros(1, 1))?,
            });
        }
        let q = background;
        let others: Vec<usize> = (0..k).filter(|&i| i != q).collect();
        let build = |x: &[f64]| -> Result<RateMatrix> {
            let mut partial = Mat::zeros(k, k);
            let mut it = x.iter();
            for &i in &others {
                for &j in &others {
                    let v = it.next().expect("(k-1)^2 parameters").exp();
                    partial[(i, j)] = if i == j { -v } else { v };
                }
            }
            RateMatrix::from_partial(&partial, &p, q)
        };
        let s = start.matrix();
        let floor = 1e-6 * s.amax();
        let mut shrink = 1.0;
        let x0 = loop {
            let x: Vec<f64> = others
                .iter()
                .flat_map(|&i| others.iter().map(move |&j| (i, j)))
                .map(|(i, j)| {
                    if i == j {
                        (-s[(i, i)]).ln()
                    } else {
                        (shrink * s[(i, j)]).max(floor).ln()
                    }
                })
                .collect();
            if build(&x).is_ok() {
                break x;
            }
            shrink *= 0.5;
            if shrink < 1e-12 {
                return convergence("no valid starting rates for these proportions");
            }
        };
        let rows = usable_rows(exp);
        if rows.is_empty() {
            return invalid("the experimental transiogram has no non-empty rows");
        }
        let grouped = GroupedRows::from_rows(&rows, k);
        let inv_pq = 1.0 / p[q];
        let kk = k * k;
        let dyn_ws = if k > 8 {
            Some(RefCell::new(vec![0.0f64; 4 * kk]))
        } else {
            None
        };
        let objective = |x: &[f64]| -> f64 {
            if k <= 8 {
                let mut q_rm = [0.0f64; 64];
                if !fill_and_validate_q_rm(x, &others, &p, q, inv_pq, k, &mut q_rm[..kk]) {
                    return f64::INFINITY;
                }
                let mut t1 = [0.0f64; 64];
                let mut t_cur = [0.0f64; 64];
                let mut t_next = [0.0f64; 64];
                eval_grouped_sse(
                    &grouped,
                    &q_rm[..kk],
                    &mut t1[..kk],
                    &mut t_cur[..kk],
                    &mut t_next[..kk],
                )
            } else {
                let mut ws = dyn_ws.as_ref().expect("k > 8 workspace").borrow_mut();
                let (q_rm, rest) = ws.split_at_mut(kk);
                if !fill_and_validate_q_rm(x, &others, &p, q, inv_pq, k, q_rm) {
                    return f64::INFINITY;
                }
                let (t1, rest) = rest.split_at_mut(kk);
                let (t_cur, t_next) = rest.split_at_mut(kk);
                eval_grouped_sse(&grouped, q_rm, t1, t_cur, t_next)
            }
        };
        let m = (k - 1) * (k - 1);
        let max_eval = 2000 * m;
        let (x, _, converged) = nelder_mead(objective, &x0, 0.2, 1e-10, max_eval);
        if !converged {
            return convergence(format!(
                "the Markov fit did not converge in {max_eval} evaluations: pass start= (for example the rates of a fit with proportions=) or fewer lags"
            ));
        }
        let rates = build(&x)?;
        Ok(Model1D::Markov {
            proportions: p,
            rates,
        })
    }

    /// `structures`: one for every entry, or k * k (row-major; the complement entries are ignored).
    pub fn fit_entrywise(
        exp: &Experimental,
        proportions: &[f64],
        structures: &[Structure],
        complement: &[usize],
    ) -> Result<Self> {
        let k = check_experimental(exp)?;
        check_probabilities(proportions, k)?;
        if structures.len() != 1 && structures.len() != k * k {
            return invalid(format!(
                "give 1 or k * k = {} structures, not {}",
                k * k,
                structures.len()
            ));
        }
        if complement.len() != k || complement.iter().any(|&c| c >= k) {
            return invalid(format!("give {k} complement columns, each below {k}"));
        }
        let rows = usable_rows(exp);
        let (Some(first), Some(last)) = (
            rows.iter().map(|r| r.0).reduce(f64::min),
            rows.iter().map(|r| r.0).reduce(f64::max),
        ) else {
            return invalid("the experimental transiogram has no non-empty rows");
        };
        let (lo, hi) = ((0.01 * first).ln(), (100.0 * last).ln());

        let mut tasks: Vec<(usize, usize, Structure, Vec<(f64, f64, f64)>)> =
            Vec::with_capacity(k * k.saturating_sub(1));
        for i in 0..k {
            for j in (0..k).filter(|&j| j != complement[i]) {
                let structure = structures[if structures.len() == 1 { 0 } else { i * k + j }];
                let samples: Vec<(f64, f64, f64)> = rows
                    .iter()
                    .filter(|r| r.1 == i)
                    .map(|(h, _, n, row)| (*h, *n, row[j]))
                    .collect();
                tasks.push((i, j, structure, samples));
            }
        }

        let solve_one =
            |(i, j, structure, samples): &(usize, usize, Structure, Vec<(f64, f64, f64)>)| {
                let entry = |ln_range: f64| Entry {
                    structure: *structure,
                    range: ln_range.exp(),
                    nugget: 0.0,
                };
                let loss = |ln_range: f64| {
                    let e = entry(ln_range);
                    let mut acc = 0.0;
                    for &(h, n, target) in samples {
                        let d = target - e.value(*i, *j, proportions, h);
                        acc += n * d * d;
                    }
                    acc
                };
                let (x, _) = golden_section(loss, lo, hi, 1e-10);
                (*i, *j, entry(x))
            };

        let solved: Vec<(usize, usize, Entry)> = if k >= 4 {
            tasks.par_iter().map(solve_one).collect()
        } else {
            tasks.iter().map(solve_one).collect()
        };

        let mut entries = vec![None; k * k];
        for (i, j, e) in solved {
            entries[i * k + j] = Some(e);
        }
        Self::entrywise(proportions.to_vec(), entries, complement.to_vec(), last)
    }

    /// Experimental minus model `t_ij` at each lag of `exp` (the mean lag of its pairs when known,
    /// the nominal lag otherwise): the misfit `fit_markov` and `fit_entrywise` minimise, weighted
    /// there by the tail totals. NaN where the experimental entry is NaN.
    pub fn residuals(&self, exp: &Experimental) -> Result<Vec<Mat>> {
        let k = check_experimental(exp)?;
        if self.proportions().len() != k {
            return invalid(format!(
                "the model has {} categories, the experimental transiogram {k}",
                self.proportions().len()
            ));
        }
        Ok(effective_lags(exp)
            .iter()
            .zip(&exp.probabilities)
            .map(|(&h, t)| t - self.transition(h))
            .collect())
    }
}
