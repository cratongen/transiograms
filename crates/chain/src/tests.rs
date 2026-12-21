//! Statistical tests on transition counts.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use transiograms_core::special::chi2_sf;
use transiograms_core::{
    Code, Mat, Result, SequenceSet, invalid, memory, numerics::quasi_independence,
};

use crate::fit::{FitOptions, Kind, MarkovChain, embedded_fit, sequences, tally};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    G,
    Pearson,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TestResult {
    /// "independence", "order 2 vs 1", "symmetry", "homogeneity", "exponential".
    pub name: String,
    /// "g", "pearson", "bowker", "ks".
    pub method: String,
    pub statistic: f64,
    /// 0 for "ks".
    pub df: usize,
    pub p_value: f64,
    /// Null-hypothesis expected counts when tabular.
    #[serde(with = "transiograms_core::serde_mat::option")]
    pub expected: Option<Mat>,
    /// Fraction of allowed cells with expected < 5.
    pub small_expected: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrderTable {
    pub orders: Vec<usize>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub log_likelihood: Vec<f64>,
    pub n_params: Vec<usize>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub aic: Vec<f64>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub bic: Vec<f64>,
    pub n_transitions: usize,
}

struct StatAcc {
    method: Method,
    stat: f64,
    small: usize,
    allowed: usize,
}

impl StatAcc {
    fn new(method: Method) -> Self {
        Self {
            method,
            stat: 0.0,
            small: 0,
            allowed: 0,
        }
    }

    fn push(&mut self, obs: f64, exp: f64) {
        self.allowed += 1;
        if exp < 5.0 {
            self.small += 1;
        }
        if exp > 0.0 {
            self.stat += match self.method {
                Method::Pearson => (obs - exp) * (obs - exp) / exp,
                Method::G if obs > 0.0 => 2.0 * obs * (obs / exp).ln(),
                Method::G => 0.0,
            };
        }
    }

    fn finish(self, name: &str, df: usize, expected: Mat) -> TestResult {
        let method = match self.method {
            Method::G => "g",
            Method::Pearson => "pearson",
        };
        result(
            name,
            method,
            self.stat.max(0.0),
            df,
            expected,
            self.small,
            self.allowed,
        )
    }
}

fn result(
    name: &str,
    method: &str,
    stat: f64,
    df: usize,
    expected: Mat,
    small: usize,
    allowed: usize,
) -> TestResult {
    TestResult {
        name: name.into(),
        method: method.into(),
        statistic: stat,
        df,
        p_value: if df == 0 {
            1.0
        } else {
            chi2_sf(stat, df as f64)
        },
        expected: Some(expected),
        small_expected: if allowed == 0 {
            0.0
        } else {
            small as f64 / allowed as f64
        },
    }
}

/// Categories kept after repeatedly dropping those with a zero row or column margin.
fn kept(n: &Mat) -> Vec<usize> {
    let mut keep: Vec<usize> = (0..n.nrows()).collect();
    loop {
        let next: Vec<usize> = keep
            .iter()
            .copied()
            .filter(|&i| {
                keep.iter().map(|&j| n[(i, j)]).sum::<f64>() > 0.0
                    && keep.iter().map(|&j| n[(j, i)]).sum::<f64>() > 0.0
            })
            .collect();
        if next.len() == keep.len() {
            return keep;
        }
        keep = next;
    }
}

/// Expected counts under (quasi-)independence, full size with zeros elsewhere, and the kept rows
/// and columns. Quasi-independence keeps the categories left by `kept`; the ordinary contingency
/// keeps every row and every column with a positive margin.
fn independence_expected(
    n: &Mat,
    structural_diagonal: bool,
) -> Result<(Mat, Vec<usize>, Vec<usize>)> {
    let m = n.nrows();
    let mut e = Mat::zeros(m, m);
    if structural_diagonal {
        let keep = kept(n);
        let r = keep.len();
        if r <= 2 {
            return invalid(format!(
                "an embedded chain with {r} categories always alternates; no test exists"
            ));
        }
        let rows: Vec<f64> = keep
            .iter()
            .map(|&i| keep.iter().map(|&j| n[(i, j)]).sum())
            .collect();
        let cols: Vec<f64> = keep
            .iter()
            .map(|&j| keep.iter().map(|&i| n[(i, j)]).sum())
            .collect();
        let q = quasi_independence(&rows, &cols, 1e-13, 100_000)?;
        for (a, &i) in keep.iter().enumerate() {
            for (b, &j) in keep.iter().enumerate() {
                e[(i, j)] = q[(a, b)];
            }
        }
        return Ok((e, keep.clone(), keep));
    }
    let rows: Vec<f64> = (0..m).map(|i| n.row(i).sum()).collect();
    let cols: Vec<f64> = (0..m).map(|j| n.column(j).sum()).collect();
    let rk: Vec<usize> = (0..m).filter(|&i| rows[i] > 0.0).collect();
    let ck: Vec<usize> = (0..m).filter(|&j| cols[j] > 0.0).collect();
    if rk.len() < 2 || ck.len() < 2 {
        return invalid(format!(
            "the independence test needs at least 2 categories with exits and 2 with entries, got {} and {}",
            rk.len(),
            ck.len()
        ));
    }
    let total: f64 = rows.iter().sum();
    for &i in &rk {
        for &j in &ck {
            e[(i, j)] = rows[i] * cols[j] / total;
        }
    }
    Ok((e, rk, ck))
}

impl MarkovChain {
    fn counts_or_raise(&self) -> Result<&Mat> {
        match &self.counts {
            Some(c) => Ok(c),
            None => invalid("this test needs transition counts: fit the chain from data"),
        }
    }

    fn structural_diagonal(&self) -> bool {
        self.kind == Kind::Embedded && !self.self_transitions
    }

    /// Order 1 against independence: quasi-independence for embedded chains, ordinary
    /// contingency otherwise. On a fixed chain bed persistence makes this test reject almost
    /// always; it says nothing about juxtaposition.
    pub fn independence_test(&self, method: Method) -> Result<TestResult> {
        let n = self.counts_or_raise()?;
        let structural = self.structural_diagonal();
        let (e, rk, ck) = independence_expected(n, structural)?;
        let r = rk.len();
        let df = if structural {
            r * r - 3 * r + 1
        } else {
            (r - 1) * (ck.len() - 1)
        };
        let mut acc = StatAcc::new(method);
        for &i in &rk {
            for &j in &ck {
                if !(structural && i == j) {
                    acc.push(n[(i, j)], e[(i, j)]);
                }
            }
        }
        Ok(acc.finish("independence", df, e))
    }

    /// Bowker on counts.
    pub fn symmetry_test(&self) -> Result<TestResult> {
        let n = self.counts_or_raise()?;
        let m = n.nrows();
        let mut e = n.clone();
        let (mut stat, mut df, mut small) = (0.0, 0, 0);
        for i in 0..m {
            for j in (i + 1)..m {
                let s = n[(i, j)] + n[(j, i)];
                e[(i, j)] = s / 2.0;
                e[(j, i)] = s / 2.0;
                if s > 0.0 {
                    stat += (n[(i, j)] - n[(j, i)]).powi(2) / s;
                    df += 1;
                    if s / 2.0 < 5.0 {
                        small += 2;
                    }
                }
            }
        }
        Ok(result("symmetry", "bowker", stat, df, e, small, 2 * df))
    }

    /// `Pi_obs - Pi_expected` under quasi-independence (Miall 1973), or under ordinary
    /// independence when the diagonal is not structural; positive entries are preferred paths.
    /// Rows and columns of categories dropped for a zero margin are NaN.
    pub fn difference_matrix(&self) -> Result<Mat> {
        let n = self.counts_or_raise()?;
        let (e, rk, ck) = independence_expected(n, self.structural_diagonal())?;
        let m = n.nrows();
        let p = self.transition.matrix();
        let mut d = Mat::from_element(m, m, f64::NAN);
        for &i in &rk {
            let s: f64 = e.row(i).sum();
            for &j in &ck {
                d[(i, j)] = p[(i, j)] - e[(i, j)] / s;
            }
        }
        Ok(d)
    }
}

/// Raises unless the history tables of `order` (`copies` of them) plus `extra` bytes fit
/// the memory budget.
fn check_histories(
    seqs: &[Vec<Code>],
    m: usize,
    order: usize,
    copies: u64,
    extra: u64,
) -> Result<()> {
    let positions: u64 = seqs
        .iter()
        .map(|s| s.len().saturating_sub(order) as u64)
        .sum();
    // Per distinct history (at most one per position): its key, its row, two Vec headers and a
    // map slot.
    let needed = memory::product(&[order as u64, 4])
        .and_then(|key| memory::sum(&[key, memory::product(&[m as u64, 8])?, 80]))
        .and_then(|per| memory::product(&[per, positions, copies]))
        .and_then(|tables| memory::sum(&[tables, extra]));
    memory::check_opt(needed, None, "order test history tables")
}

fn fixed_order_test(
    seqs: &[Vec<Code>],
    m: usize,
    order: usize,
    method: Method,
) -> Result<TestResult> {
    let n_hist = u32::try_from(order)
        .ok()
        .and_then(|o| m.checked_pow(o))
        .filter(|&h| h.checked_mul(m * 8).is_some());
    let Some(n_hist) = n_hist else {
        return invalid(format!(
            "order {order} with {m} categories gives more than 2^64 histories; lower the order"
        ));
    };
    let transitions: usize = seqs.iter().map(|s| s.len().saturating_sub(order)).sum();
    if n_hist > transitions {
        return invalid(format!(
            "order {order} with {m} categories has {n_hist} histories but only {transitions} \
             transitions; lower the order"
        ));
    }
    if transitions == 0 {
        return invalid(format!(
            "no run is longer than {order} steps; give longer sequences"
        ));
    }
    check_histories(seqs, m, order, 2, (n_hist * m * 8) as u64)?;
    let n_coarse = n_hist / m;
    let mut fine = vec![0.0f64; n_hist * m];
    for s in seqs {
        if s.len() <= order {
            continue;
        }
        let mut idx = 0usize;
        for &code in &s[..order] {
            idx = idx * m + code as usize;
        }
        for t in order..s.len() {
            let next = s[t] as usize;
            fine[idx * m + next] += 1.0;
            idx = (idx - (s[t - order] as usize) * n_coarse) * m + next;
        }
    }
    let mut coarse = vec![0.0f64; n_coarse * m];
    let mut coarse_rows = vec![0usize; n_coarse];
    let mut row_totals = vec![0.0f64; n_hist];
    for c0 in 0..m {
        let base_h = c0 * n_coarse;
        for c_idx in 0..n_coarse {
            let h = base_h + c_idx;
            let row = &fine[h * m..(h + 1) * m];
            let rt: f64 = row.iter().sum();
            if rt > 0.0 {
                row_totals[h] = rt;
                coarse_rows[c_idx] += 1;
                let c_row = &mut coarse[c_idx * m..(c_idx + 1) * m];
                for j in 0..m {
                    c_row[j] += row[j];
                }
            }
        }
    }
    let mut coarse_totals = vec![0.0f64; n_coarse];
    let mut df = 0usize;
    for c_idx in 0..n_coarse {
        let rows = coarse_rows[c_idx];
        if rows > 0 {
            let c_row = &coarse[c_idx * m..(c_idx + 1) * m];
            let mut ct = 0.0;
            let mut pos_cols = 0usize;
            for &v in c_row {
                ct += v;
                if v > 0.0 {
                    pos_cols += 1;
                }
            }
            coarse_totals[c_idx] = ct;
            df += rows.saturating_sub(1) * pos_cols.saturating_sub(1);
        }
    }
    let mut expected = Mat::zeros(n_hist, m);
    let exp_slice = expected.as_mut_slice();
    let mut acc = StatAcc::new(method);
    for c0 in 0..m {
        let base_h = c0 * n_coarse;
        for c_idx in 0..n_coarse {
            let h = base_h + c_idx;
            let rt = row_totals[h];
            if rt > 0.0 {
                let ct = coarse_totals[c_idx];
                let c_row = &coarse[c_idx * m..(c_idx + 1) * m];
                let f_row = &fine[h * m..(h + 1) * m];
                for j in 0..m {
                    let e = rt * c_row[j] / ct;
                    exp_slice[j * n_hist + h] = e;
                    acc.push(f_row[j], e);
                }
            }
        }
    }
    let name = if order == 1 {
        "independence".to_string()
    } else {
        format!("order {order} vs {}", order - 1)
    };
    Ok(acc.finish(&name, df, expected))
}

fn embedded_order2_test(seqs: &[Vec<Code>], m: usize, method: Method) -> Result<TestResult> {
    let mut n = vec![0.0; m * m * m];
    let at = |i: usize, j: usize, k: usize| (i * m + j) * m + k;
    for s in seqs {
        for w in s.windows(3) {
            n[at(w[0] as usize, w[1] as usize, w[2] as usize)] += 1.0;
        }
    }
    let mut expected = Mat::zeros(m * m, m);
    let mut acc = StatAcc::new(method);
    let mut df = 0;
    for j in 0..m {
        let nij: Vec<f64> = (0..m)
            .map(|i| (0..m).map(|k| n[at(i, j, k)]).sum())
            .collect();
        let njk: Vec<f64> = (0..m)
            .map(|k| (0..m).map(|i| n[at(i, j, k)]).sum())
            .collect();
        let nj: f64 = nij.iter().sum();
        if nj == 0.0 {
            continue;
        }
        let rows = (0..m).filter(|&i| i != j && nij[i] > 0.0).count();
        let cols = (0..m).filter(|&k| k != j && njk[k] > 0.0).count();
        df += rows.saturating_sub(1) * cols.saturating_sub(1);
        for i in (0..m).filter(|&i| i != j) {
            for k in (0..m).filter(|&k| k != j) {
                let e = nij[i] * njk[k] / nj;
                expected[(i * m + j, k)] = e;
                if nij[i] > 0.0 {
                    acc.push(n[at(i, j, k)], e);
                }
            }
        }
    }
    if df == 0 {
        return invalid(
            "no middle category has two predecessors and two successors; no order 2 test exists",
        );
    }
    Ok(acc.finish("order 2 vs 1", df, expected))
}

/// Order `order` against `order - 1`. Fixed: Anderson and Goodman on k-histories, the first
/// `order` states of every run dropped. Embedded (no self-transitions): order 1 is the
/// quasi-independence test, order 2 the triplet test; higher orders raise.
pub fn order_test(
    seqs: &SequenceSet,
    opts: &FitOptions,
    order: usize,
    method: Method,
) -> Result<TestResult> {
    if order == 0 {
        return invalid("order must be at least 1");
    }
    let m = seqs.n_categories;
    match opts.kind {
        Kind::Fixed { .. } => fixed_order_test(&sequences(seqs, opts)?, m, order, method),
        Kind::Embedded => {
            if order == 1 {
                return MarkovChain::fit(seqs, opts)?.independence_test(method);
            }
            if order > 2 {
                return invalid(format!(
                    "embedded order tests go up to order 2, got {order}"
                ));
            }
            if opts.self_transitions {
                return invalid("the embedded order 2 test needs self_transitions = false");
            }
            embedded_order2_test(&sequences(seqs, opts)?, m, method)
        }
        Kind::Continuous => invalid("order tests take kind Embedded or Fixed"),
    }
}

fn rows_log_likelihood(rows: &[usize], m: usize) -> f64 {
    let mut ll = 0.0;
    for row in rows.chunks_exact(m) {
        let tot: usize = row.iter().sum();
        if tot > 0 {
            let tot_f = tot as f64;
            for &c in row {
                if c > 0 {
                    let cf = c as f64;
                    ll += cf * (cf / tot_f).ln();
                }
            }
        }
    }
    ll
}

/// Fixed only. Every order is fitted on the same transitions: the first `max_order` states of
/// every run are dropped.
pub fn select_order(seqs: &SequenceSet, opts: &FitOptions, max_order: usize) -> Result<OrderTable> {
    if !matches!(opts.kind, Kind::Fixed { .. }) {
        return invalid("select_order needs kind Fixed");
    }
    let m = seqs.n_categories;
    let n_params = |k: usize| {
        u32::try_from(k)
            .ok()
            .and_then(|k| m.checked_pow(k)?.checked_mul(m.saturating_sub(1)))
    };
    if n_params(max_order).is_none() {
        return invalid(format!(
            "max_order {max_order} with {m} categories gives more than 2^64 parameters; lower it"
        ));
    }
    let s = sequences(seqs, opts)?;
    check_histories(&s, m, max_order, 1, 0)?;
    let n: usize = s.iter().map(|x| x.len().saturating_sub(max_order)).sum();
    if n == 0 {
        return invalid(format!(
            "no run is longer than {max_order} steps; give longer sequences"
        ));
    }
    let mut log_likelihood = vec![0.0f64; max_order + 1];
    let dense_hist = u32::try_from(max_order)
        .ok()
        .and_then(|o| m.checked_pow(o))
        .filter(|&h| h <= n && h.checked_mul(m).is_some());
    if let Some(n_hist) = dense_hist {
        let mut counts = vec![0usize; n_hist * m];
        if max_order == 0 {
            for seq in &s {
                for &code in seq {
                    counts[code as usize] += 1;
                }
            }
        } else {
            let stride = n_hist / m;
            for seq in &s {
                if seq.len() <= max_order {
                    continue;
                }
                let mut idx = 0usize;
                for &code in &seq[..max_order] {
                    idx = idx * m + code as usize;
                }
                for t in max_order..seq.len() {
                    let next = seq[t] as usize;
                    counts[idx * m + next] += 1;
                    idx = (idx - (seq[t - max_order] as usize) * stride) * m + next;
                }
            }
        }
        let mut cur_hist = n_hist;
        for k in (0..=max_order).rev() {
            log_likelihood[k] = rows_log_likelihood(&counts[..cur_hist * m], m);
            if k > 0 {
                let next_hist = cur_hist / m;
                let block = next_hist * m;
                for c0 in 1..m {
                    let src_base = c0 * block;
                    for i in 0..block {
                        counts[i] += counts[src_base + i];
                    }
                }
                cur_hist = next_hist;
            }
        }
    } else {
        let mut map: HashMap<&[Code], usize> = HashMap::new();
        let mut rows: Vec<usize> = Vec::new();
        for seq in &s {
            for t in max_order..seq.len() {
                let key = &seq[t - max_order..t];
                let row_idx = *map.entry(key).or_insert_with(|| {
                    let id = rows.len() / m;
                    rows.resize(rows.len() + m, 0);
                    id
                });
                rows[row_idx * m + seq[t] as usize] += 1;
            }
        }
        for k in (0..=max_order).rev() {
            log_likelihood[k] = rows_log_likelihood(&rows, m);
            if k > 1 {
                let mut next_map: HashMap<&[Code], usize> = HashMap::with_capacity(map.len());
                let mut next_rows: Vec<usize> = Vec::new();
                for (key, row_idx) in map {
                    let coarse_key = &key[1..];
                    let dst_idx = *next_map.entry(coarse_key).or_insert_with(|| {
                        let id = next_rows.len() / m;
                        next_rows.resize(next_rows.len() + m, 0);
                        id
                    });
                    let src = &rows[row_idx * m..(row_idx + 1) * m];
                    let dst = &mut next_rows[dst_idx * m..(dst_idx + 1) * m];
                    for j in 0..m {
                        dst[j] += src[j];
                    }
                }
                map = next_map;
                rows = next_rows;
            } else if k == 1 {
                let mut totals = vec![0usize; m];
                for row in rows.chunks_exact(m) {
                    for j in 0..m {
                        totals[j] += row[j];
                    }
                }
                rows = totals;
                map.clear();
            }
        }
    }
    let ln_n = (n as f64).ln();
    let mut t = OrderTable {
        orders: Vec::with_capacity(max_order + 1),
        log_likelihood: Vec::with_capacity(max_order + 1),
        n_params: Vec::with_capacity(max_order + 1),
        aic: Vec::with_capacity(max_order + 1),
        bic: Vec::with_capacity(max_order + 1),
        n_transitions: n,
    };
    for (k, ll) in log_likelihood.into_iter().enumerate() {
        let np = n_params(k).expect("bounded by n_params(max_order)");
        t.orders.push(k);
        t.log_likelihood.push(ll);
        t.n_params.push(np);
        t.aic.push(-2.0 * ll + 2.0 * np as f64);
        t.bic.push(-2.0 * ll + np as f64 * ln_n);
    }
    Ok(t)
}

/// Pooled against per-group transition matrices. `expected` stacks the groups' tables
/// (group-major, `H m` rows).
pub fn homogeneity_test(
    groups: &[SequenceSet],
    opts: &FitOptions,
    method: Method,
) -> Result<TestResult> {
    if groups.len() < 2 {
        return invalid(format!("give at least 2 groups, got {}", groups.len()));
    }
    let m = groups[0].n_categories;
    if let Some(h) = groups.iter().position(|g| g.n_categories != m) {
        return invalid(format!(
            "group {h} has {} categories but group 0 has {m}",
            groups[h].n_categories
        ));
    }
    let counts: Vec<Mat> = groups
        .iter()
        .map(|g| Ok(tally(&sequences(g, opts)?, m)))
        .collect::<Result<_>>()?;
    let pooled = counts.iter().fold(Mat::zeros(m, m), |a, c| a + c);
    let structural = embedded_fit(opts);
    let mut expected = Mat::zeros(groups.len() * m, m);
    let mut acc = StatAcc::new(method);
    let mut df = 0;
    for i in 0..m {
        let pr: f64 = pooled.row(i).sum();
        if pr == 0.0 {
            continue;
        }
        let groups_i = counts.iter().filter(|c| c.row(i).sum() > 0.0).count();
        let cols_i = (0..m)
            .filter(|&j| !(structural && i == j) && pooled[(i, j)] > 0.0)
            .count();
        df += groups_i.saturating_sub(1) * cols_i.saturating_sub(1);
        for (h, c) in counts.iter().enumerate() {
            let hr: f64 = c.row(i).sum();
            for j in (0..m).filter(|&j| !(structural && i == j)) {
                let e = hr * pooled[(i, j)] / pr;
                expected[(h * m + i, j)] = e;
                if hr > 0.0 {
                    acc.push(c[(i, j)], e);
                }
            }
        }
    }
    Ok(acc.finish("homogeneity", df, expected))
}

#[cfg(test)]
mod unit_tests {
    use std::collections::BTreeMap;

    use super::*;
    use transiograms_core::{Direction, Stream};

    fn ref_ll(seqs: &[Vec<Code>], m: usize, order: usize, skip: usize) -> f64 {
        let mut map: BTreeMap<&[Code], Vec<f64>> = BTreeMap::new();
        for s in seqs {
            for t in skip.max(order)..s.len() {
                let row = map.entry(&s[t - order..t]).or_insert_with(|| vec![0.0; m]);
                row[s[t] as usize] += 1.0;
            }
        }
        map.values()
            .map(|row| {
                let tot: f64 = row.iter().sum();
                row.iter()
                    .filter(|&&c| c > 0.0)
                    .map(|&c| c * (c / tot).ln())
                    .sum::<f64>()
            })
            .sum()
    }

    #[test]
    fn select_order_dense_sparse_and_zero_match_reference() {
        let m = 4;
        let mut st = Stream::new(123, &[]);
        let seq1: Vec<Code> = (0..60).map(|_| st.below(m as u64) as Code).collect();
        let seq2: Vec<Code> = (0..50).map(|_| st.below(m as u64) as Code).collect();
        let raw = vec![seq1, seq2];
        let seqs = SequenceSet::from_regular(&raw, m).unwrap();
        let opts = FitOptions {
            kind: Kind::Fixed { step: 1.0 },
            direction: Direction::Down,
            ..Default::default()
        };
        // max_order = 0 (dense, trivial), 2 (dense: 4^2 = 16 <= 106), 5 (sparse: 4^5 = 1024 > 100)
        for max_order in [0, 2, 5] {
            let table = select_order(&seqs, &opts, max_order).unwrap();
            assert_eq!(table.orders.len(), max_order + 1);
            for k in 0..=max_order {
                let want = ref_ll(&raw, m, k, max_order);
                assert!(
                    (table.log_likelihood[k] - want).abs() < 1e-11,
                    "max_order={max_order} k={k}: got {}, want {want}",
                    table.log_likelihood[k]
                );
            }
        }
    }
}
