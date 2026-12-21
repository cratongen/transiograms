use transiograms_core::numerics::{exp_shifted_sum_no_nan, log_add, softmax_in_place};
use transiograms_core::rng::tag;
use transiograms_core::{Mat, Result, Stream, invalid, memory};
use transiograms_hmm::emission::PreparedEmissions;
use transiograms_hmm::sequence::check_sequence_validated;
use transiograms_hmm::{Clamp, Emission, Sequence};

use crate::duration::ln_mul;
use crate::model::{Hsmm, Tables};

#[derive(Clone, Debug, PartialEq)]
pub struct SegmentPosterior {
    pub log_likelihood: f64,
    pub gamma: Mat,
    pub xi_sum: Mat,
    pub start: Vec<f64>,
    pub durations: Vec<Vec<f64>>,
    pub entropy: f64,
}

/// `(t + 1) x K` matrices alive in one pass: two emission tables, F, S, G, H and gamma.
const PASS_MATRICES: usize = 7;

/// Validates sequence shape/values and memory budget for an HSMM pass.
pub(crate) fn check_sequence_and_memory(
    emissions: &[Emission],
    seq: &Sequence,
    clamp: Option<&Clamp>,
) -> Result<()> {
    let Some(first) = emissions.first() else {
        return invalid("give at least one emission");
    };
    let bytes = (seq.t as u64).checked_add(1).and_then(|r| {
        memory::product(&[
            r,
            emissions.len() as u64,
            (PASS_MATRICES * size_of::<f64>()) as u64,
        ])
    });
    memory::check_opt(bytes, None, "HSMM pass over the sequence")?;
    check_sequence_validated(
        seq,
        clamp,
        0,
        first.dim(),
        emissions.len(),
        first.symbols_count(),
    )
}

/// Validated `t x K` emission log densities, `-inf` where `clamp` forbids a state.
pub(crate) fn log_b(emissions: &[Emission], seq: &Sequence, clamp: Option<&Clamp>) -> Result<Mat> {
    check_sequence_and_memory(emissions, seq, clamp)?;
    Ok(PreparedEmissions::new(emissions).compute_col_major(seq, clamp))
}

#[inline]
fn lse_with_max(terms: &[f64], max_val: f64) -> f64 {
    if max_val == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if terms.len() == 1 {
        return max_val;
    }
    max_val + exp_shifted_sum_no_nan(terms, max_val).ln()
}

pub(crate) struct Forward {
    /// Rows `0..=T`; row 0 unused.
    pub f: Mat,
    /// Rows `0..T`; `S_0 = ln pi`.
    pub s: Mat,
    pub log_likelihood: f64,
    /// First 0-based step no path can explain.
    pub dead: Option<usize>,
}

pub(crate) fn forward(tab: &Tables, lb: &Mat) -> Forward {
    let (t_len, k) = (lb.nrows(), tab.k);
    let f_rows = t_len + 1;
    let s_rows = t_len.max(1);
    let mut f = Mat::from_element(f_rows, k, f64::NEG_INFINITY);
    let mut s = Mat::from_element(s_rows, k, f64::NEG_INFINITY);
    let lb_data = lb.as_slice();
    let f_data = f.as_mut_slice();
    let s_data = s.as_mut_slice();
    let log_p_data = tab.log_p.as_slice();

    for j in 0..k {
        s_data[j * s_rows] = tab.log_pi[j];
    }
    let max_m = (0..k).map(|j| tab.m(j)).max().unwrap_or(0);
    let mut terms = Vec::with_capacity(max_m.max(k));
    let mut dead = None;

    for t in 1..=t_len {
        let is_last = t == t_len;
        let mut alive = false;
        for j in 0..k {
            let lw_j = if is_last {
                &tab.log_dd[j]
            } else {
                &tab.log_d[j]
            };
            let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
            let s_j = &s_data[j * s_rows..(j + 1) * s_rows];
            let u_max = t.min(lw_j.len());
            terms.clear();
            let mut max_val = f64::NEG_INFINITY;
            let mut e = 0.0;
            for u in 1..=u_max {
                e += lb_j[t - u];
                if e == f64::NEG_INFINITY {
                    break;
                }
                let prev = s_j[t - u];
                if prev == f64::NEG_INFINITY {
                    continue;
                }
                alive = true;
                let v = prev + lw_j[u - 1] + e;
                if v > max_val {
                    max_val = v;
                }
                terms.push(v);
            }
            f_data[j * f_rows + t] = lse_with_max(&terms, max_val);
        }
        if !alive && dead.is_none() {
            dead = Some(t - 1);
        }
        if !is_last {
            match k {
                1 => {}
                2 => {
                    // Col-major log_p: [(1, 0)] = log_p_data[1], [(0, 1)] = log_p_data[2].
                    s_data[t] = f_data[f_rows + t] + log_p_data[1];
                    s_data[s_rows + t] = f_data[t] + log_p_data[2];
                }
                _ => {
                    for j in 0..k {
                        let col = &log_p_data[j * k..(j + 1) * k];
                        terms.clear();
                        let mut max_val = f64::NEG_INFINITY;
                        for i in 0..k {
                            if i == j {
                                continue;
                            }
                            let v = f_data[i * f_rows + t] + col[i];
                            if v > max_val {
                                max_val = v;
                            }
                            terms.push(v);
                        }
                        s_data[j * s_rows + t] = lse_with_max(&terms, max_val);
                    }
                }
            }
        }
    }

    let log_likelihood = if t_len == 0 {
        0.0
    } else {
        terms.clear();
        let mut max_val = f64::NEG_INFINITY;
        for j in 0..k {
            let v = f_data[j * f_rows + t_len];
            if v > max_val {
                max_val = v;
            }
            terms.push(v);
        }
        lse_with_max(&terms, max_val)
    };
    if log_likelihood == f64::NEG_INFINITY && dead.is_none() {
        dead = Some(t_len.saturating_sub(1));
    }
    Forward {
        f,
        s,
        log_likelihood,
        dead,
    }
}

/// `(G, H)`: `G` rows `0..=T`, `H` rows `0..T`.
pub(crate) fn backward(tab: &Tables, lb: &Mat) -> (Mat, Mat) {
    let (t_len, k) = (lb.nrows(), tab.k);
    let g_rows = t_len + 1;
    let h_rows = t_len.max(1);
    let mut g = Mat::from_element(g_rows, k, f64::NEG_INFINITY);
    let mut h = Mat::from_element(h_rows, k, f64::NEG_INFINITY);
    let lb_data = lb.as_slice();
    let g_data = g.as_mut_slice();
    let h_data = h.as_mut_slice();
    let log_p_row = &tab.log_p_row;

    for j in 0..k {
        g_data[j * g_rows + t_len] = 0.0;
    }
    let max_m = (0..k).map(|j| tab.m(j)).max().unwrap_or(0);
    let mut terms = Vec::with_capacity(max_m.max(k));

    for t in (0..t_len).rev() {
        let rem = t_len - t;
        for j in 0..k {
            let ld_j = &tab.log_d[j];
            let m_j = ld_j.len();
            let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
            let g_j = &g_data[j * g_rows..(j + 1) * g_rows];
            let u_max = rem.min(m_j);
            let censored = rem <= m_j;
            let u_interior = if censored { u_max - 1 } else { u_max };
            terms.clear();
            let mut max_val = f64::NEG_INFINITY;
            let mut e = 0.0;
            let mut alive = true;
            for u in 1..=u_interior {
                e += lb_j[t + u - 1];
                if e == f64::NEG_INFINITY {
                    alive = false;
                    break;
                }
                let next = g_j[t + u];
                if next == f64::NEG_INFINITY {
                    continue;
                }
                let v = ld_j[u - 1] + e + next;
                if v > max_val {
                    max_val = v;
                }
                terms.push(v);
            }
            if alive && censored {
                // Peeled right-censored segment u = rem (ends at t_len where g[t_len, j] == 0).
                e += lb_j[t_len - 1];
                if e > f64::NEG_INFINITY {
                    let v = tab.log_dd[j][rem - 1] + e;
                    if v > max_val {
                        max_val = v;
                    }
                    terms.push(v);
                }
            }
            h_data[j * h_rows + t] = lse_with_max(&terms, max_val);
        }
        if t >= 1 {
            match k {
                1 => {}
                2 => {
                    g_data[t] = log_p_row[1] + h_data[h_rows + t];
                    g_data[g_rows + t] = log_p_row[2] + h_data[t];
                }
                _ => {
                    for j in 0..k {
                        let row = &log_p_row[j * k..(j + 1) * k];
                        terms.clear();
                        let mut max_val = f64::NEG_INFINITY;
                        for i in 0..k {
                            if i == j {
                                continue;
                            }
                            let v = row[i] + h_data[i * h_rows + t];
                            if v > max_val {
                                max_val = v;
                            }
                            terms.push(v);
                        }
                        g_data[j * g_rows + t] = lse_with_max(&terms, max_val);
                    }
                }
            }
        }
    }
    (g, h)
}

pub(crate) fn impossible<T>(seq_index: Option<usize>, step: usize) -> Result<T> {
    match seq_index {
        Some(n) => invalid(format!(
            "observation impossible under the model: sequence {n}, step {step}"
        )),
        None => invalid(format!(
            "observation impossible under the model: step {step}"
        )),
    }
}

/// Scaled linear-space forward pass returning `ln L`, or `None` when underflow/overflow requires
/// exact log-space fallback.
fn forward_scaled_ll(tab: &Tables, lb: &Mat) -> Option<f64> {
    let (t_len, k) = (lb.nrows(), tab.k);
    if t_len == 0 {
        return Some(0.0);
    }
    let lb_data = lb.as_slice();
    let mut m = vec![f64::NEG_INFINITY; t_len];
    for j in 0..k {
        let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
        for t in 0..t_len {
            if lb_j[t] > m[t] {
                m[t] = lb_j[t];
            }
        }
    }
    let mut m_sum = 0.0;
    for &mt in &m {
        if mt == f64::NEG_INFINITY {
            return None;
        }
        m_sum += mt;
    }

    let mut bt = vec![0.0; t_len * k];
    for j in 0..k {
        let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
        let bt_j = &mut bt[j * t_len..(j + 1) * t_len];
        for t in 0..t_len {
            bt_j[t] = (lb_j[t] - m[t]).exp();
        }
    }

    let f_rows = t_len + 1;
    let mut f_bar = vec![0.0; f_rows * k];
    let mut s_bar = vec![0.0; t_len * k];
    let mut inv_c = vec![1.0; t_len + 1];
    for j in 0..k {
        s_bar[j * t_len] = tab.pi[j];
    }

    let mut log_c_acc = 0.0;
    let mut max_log_c_at_underflow = f64::NEG_INFINITY;
    let p_col = &tab.p_col;

    for t in 1..=t_len {
        let is_last = t == t_len;
        let mut s_f = 0.0;
        let mut step_underflow = false;
        for j in 0..k {
            let w_j = if is_last { &tab.dd[j] } else { &tab.d[j] };
            let bt_j = &bt[j * t_len..(j + 1) * t_len];
            let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
            let s_j = &s_bar[j * t_len..(j + 1) * t_len];
            let u_max = t.min(w_j.len());
            let mut acc = 0.0;
            let mut eb = bt_j[t - 1];
            if eb == 0.0 {
                if lb_j[t - 1] > f64::NEG_INFINITY {
                    step_underflow = true;
                }
            } else {
                acc = (s_j[t - 1] * w_j[0]).mul_add(eb, acc);
                for u in 2..=u_max {
                    eb *= bt_j[t - u] * inv_c[t - u + 1];
                    if eb == 0.0 {
                        if lb_j[t - u] > f64::NEG_INFINITY {
                            step_underflow = true;
                        }
                        break;
                    }
                    if !eb.is_finite() || eb > 1e150 {
                        return None;
                    }
                    acc = (s_j[t - u] * w_j[u - 1]).mul_add(eb, acc);
                }
            }
            f_bar[j * f_rows + t] = acc;
            s_f += acc;
        }
        if !s_f.is_finite() {
            return None;
        }
        if s_f > 0.0 {
            if s_f < 1e-150 {
                return None;
            }
            let ic = 1.0 / s_f;
            inv_c[t] = ic;
            log_c_acc += s_f.ln();
            for j in 0..k {
                f_bar[j * f_rows + t] *= ic;
            }
        } else if is_last {
            return None;
        }
        if step_underflow && log_c_acc > max_log_c_at_underflow {
            max_log_c_at_underflow = log_c_acc;
        }
        if !is_last {
            match k {
                1 => {}
                2 => {
                    s_bar[t] = f_bar[f_rows + t] * p_col[1];
                    s_bar[t_len + t] = f_bar[t] * p_col[2];
                }
                _ => {
                    for j in 0..k {
                        let col = &p_col[j * k..(j + 1) * k];
                        let mut acc = 0.0;
                        for i in 0..k {
                            acc = f_bar[i * f_rows + t].mul_add(col[i], acc);
                        }
                        s_bar[j * t_len + t] = acc;
                    }
                }
            }
        }
    }
    if log_c_acc - max_log_c_at_underflow < -550.0 {
        return None;
    }
    let lnl = log_c_acc + m_sum;
    lnl.is_finite().then_some(lnl)
}

/// Scaled linear-space HSMM Forward-Backward fast path: pure FMA in forward, backward, and
/// duration accumulation (zero `exp()` calls inside `O(T * K * D_max)` loops!), with strict
/// numerical guards and automatic fallback to `posterior_log`.
fn posterior_scaled(tab: &Tables, lb: &Mat, lb_free: &Mat) -> Option<SegmentPosterior> {
    let (t_len, k) = (lb.nrows(), tab.k);
    if t_len == 0 {
        let durations = (0..k).map(|j| vec![0.0; tab.m(j)]).collect();
        return Some(SegmentPosterior {
            log_likelihood: 0.0,
            gamma: Mat::zeros(0, k),
            xi_sum: Mat::zeros(k, k),
            start: vec![0.0; k],
            durations,
            entropy: 0.0,
        });
    }

    let lb_data = lb.as_slice();
    let lb_free_data = lb_free.as_slice();
    let mut m = vec![f64::NEG_INFINITY; t_len];
    for j in 0..k {
        let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
        for t in 0..t_len {
            if lb_j[t] > m[t] {
                m[t] = lb_j[t];
            }
        }
    }
    let mut m_sum = 0.0;
    for &mt in &m {
        if mt == f64::NEG_INFINITY {
            return None;
        }
        m_sum += mt;
    }

    let mut bt = vec![0.0; t_len * k];
    for j in 0..k {
        let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
        let bt_j = &mut bt[j * t_len..(j + 1) * t_len];
        for t in 0..t_len {
            bt_j[t] = (lb_j[t] - m[t]).exp();
        }
    }

    // Scaled forward pass.
    let f_rows = t_len + 1;
    let mut f_bar = vec![0.0; f_rows * k];
    let mut s_bar = vec![0.0; t_len * k];
    let mut inv_c = vec![1.0; t_len + 1];
    for j in 0..k {
        s_bar[j * t_len] = tab.pi[j];
    }

    let mut log_c_acc = 0.0;
    let mut max_log_c_at_underflow = f64::NEG_INFINITY;
    let p_col = &tab.p_col;
    let p_row = &tab.p_row;

    for t in 1..=t_len {
        let is_last = t == t_len;
        let mut s_f = 0.0;
        let mut step_underflow = false;
        for j in 0..k {
            let w_j = if is_last { &tab.dd[j] } else { &tab.d[j] };
            let bt_j = &bt[j * t_len..(j + 1) * t_len];
            let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
            let s_j = &s_bar[j * t_len..(j + 1) * t_len];
            let u_max = t.min(w_j.len());
            let mut acc = 0.0;
            let mut eb = bt_j[t - 1];
            if eb == 0.0 {
                if lb_j[t - 1] > f64::NEG_INFINITY {
                    step_underflow = true;
                }
            } else {
                acc = (s_j[t - 1] * w_j[0]).mul_add(eb, acc);
                for u in 2..=u_max {
                    eb *= bt_j[t - u] * inv_c[t - u + 1];
                    if eb == 0.0 {
                        if lb_j[t - u] > f64::NEG_INFINITY {
                            step_underflow = true;
                        }
                        break;
                    }
                    if !eb.is_finite() || eb > 1e150 {
                        return None;
                    }
                    acc = (s_j[t - u] * w_j[u - 1]).mul_add(eb, acc);
                }
            }
            f_bar[j * f_rows + t] = acc;
            s_f += acc;
        }
        if !s_f.is_finite() {
            return None;
        }
        if s_f > 0.0 {
            if s_f < 1e-150 {
                return None;
            }
            let ic = 1.0 / s_f;
            inv_c[t] = ic;
            log_c_acc += s_f.ln();
            for j in 0..k {
                f_bar[j * f_rows + t] *= ic;
            }
        } else if is_last {
            return None;
        }
        if step_underflow && log_c_acc > max_log_c_at_underflow {
            max_log_c_at_underflow = log_c_acc;
        }
        if !is_last {
            match k {
                1 => {}
                2 => {
                    s_bar[t] = f_bar[f_rows + t] * p_col[1];
                    s_bar[t_len + t] = f_bar[t] * p_col[2];
                }
                _ => {
                    for j in 0..k {
                        let col = &p_col[j * k..(j + 1) * k];
                        let mut acc = 0.0;
                        for i in 0..k {
                            acc = f_bar[i * f_rows + t].mul_add(col[i], acc);
                        }
                        s_bar[j * t_len + t] = acc;
                    }
                }
            }
        }
    }
    if log_c_acc - max_log_c_at_underflow < -550.0 {
        return None;
    }
    let lnl = log_c_acc + m_sum;
    if !lnl.is_finite() {
        return None;
    }

    // Scaled backward pass.
    let g_rows = t_len + 1;
    let mut g_bar = vec![0.0; g_rows * k];
    let mut h_bar = vec![0.0; t_len * k];
    for j in 0..k {
        g_bar[j * g_rows + t_len] = 1.0;
    }

    for t in (0..t_len).rev() {
        let rem = t_len - t;
        for j in 0..k {
            let d_j = &tab.d[j];
            let m_j = d_j.len();
            let bt_j = &bt[j * t_len..(j + 1) * t_len];
            let g_j = &g_bar[j * g_rows..(j + 1) * g_rows];
            let u_max = rem.min(m_j);
            let censored = rem <= m_j;
            let u_interior = if censored { u_max - 1 } else { u_max };
            let mut acc = 0.0;
            let mut eb = 1.0;
            let mut alive = true;
            for u in 1..=u_interior {
                eb *= bt_j[t + u - 1] * inv_c[t + u];
                if eb == 0.0 {
                    alive = false;
                    break;
                }
                if !eb.is_finite() || eb > 1e150 {
                    return None;
                }
                acc = (d_j[u - 1] * g_j[t + u]).mul_add(eb, acc);
            }
            if alive && censored {
                eb *= bt_j[t_len - 1] * inv_c[t_len];
                if !eb.is_finite() || eb > 1e150 {
                    return None;
                }
                acc = tab.dd[j][rem - 1].mul_add(eb, acc);
            }
            if !acc.is_finite() || acc > 1e150 {
                return None;
            }
            h_bar[j * t_len + t] = acc;
        }
        if t >= 1 {
            match k {
                1 => {}
                2 => {
                    let g0 = p_row[1] * h_bar[t_len + t];
                    let g1 = p_row[2] * h_bar[t];
                    if !g0.is_finite() || !g1.is_finite() || g0 > 1e150 || g1 > 1e150 {
                        return None;
                    }
                    g_bar[t] = g0;
                    g_bar[g_rows + t] = g1;
                }
                _ => {
                    for j in 0..k {
                        let row = &p_row[j * k..(j + 1) * k];
                        let mut acc = 0.0;
                        for i in 0..k {
                            acc = row[i].mul_add(h_bar[i * t_len + t], acc);
                        }
                        if !acc.is_finite() || acc > 1e150 {
                            return None;
                        }
                        g_bar[j * g_rows + t] = acc;
                    }
                }
            }
        }
    }

    // Start posterior and forward-backward consistency self-check.
    let mut start = vec![0.0; k];
    let mut start_sum = 0.0;
    let mut joint = 0.0;
    for j in 0..k {
        let sj = tab.pi[j] * h_bar[j * t_len];
        start[j] = sj;
        start_sum += sj;
        joint += ln_mul(sj, tab.log_pi[j]);
    }
    if !start_sum.is_finite() || (start_sum - 1.0).abs() > 1e-10 {
        return None;
    }

    // Duration sufficient statistics (pure FMA, zero exp calls!).
    let mut durations: Vec<Vec<f64>> = (0..k).map(|j| vec![0.0; tab.m(j)]).collect();
    for j in 0..k {
        let d_j = &tab.d[j];
        let dd_j = &tab.dd[j];
        let ld_j = &tab.log_d[j];
        let ldd_j = &tab.log_dd[j];
        let m_j = d_j.len();
        let bt_j = &bt[j * t_len..(j + 1) * t_len];
        let s_j = &s_bar[j * t_len..(j + 1) * t_len];
        let g_j = &g_bar[j * g_rows..(j + 1) * g_rows];
        let dur_j = &mut durations[j];

        // Non-censored segments ending at t in 1..t_len.
        for t in 1..t_len {
            let g_tj = g_j[t];
            if g_tj == 0.0 {
                continue;
            }
            let mut eb = inv_c[t] * bt_j[t - 1];
            if eb == 0.0 {
                continue;
            }
            if !eb.is_finite() || eb > 1e150 {
                return None;
            }
            let u_max = t.min(m_j);
            let eta1 = (s_j[t - 1] * d_j[0]) * (eb * g_tj);
            if eta1 > 0.0 {
                dur_j[0] += eta1;
                joint += eta1 * ld_j[0];
            }
            for u in 2..=u_max {
                eb *= bt_j[t - u] * inv_c[t - u + 1];
                if eb == 0.0 {
                    break;
                }
                if !eb.is_finite() || eb > 1e150 {
                    return None;
                }
                let eta = (s_j[t - u] * d_j[u - 1]) * (eb * g_tj);
                if eta > 0.0 {
                    dur_j[u - 1] += eta;
                    joint += eta * ld_j[u - 1];
                }
            }
        }

        // Right-censored segments ending at t == t_len: O(D_max) exact prefix sum, zero exp calls.
        let max_u = t_len.min(m_j);
        let mut prefix = 0.0;
        let mut eb = inv_c[t_len];
        let mut alive = true;
        for v in 1..=m_j {
            if alive && v <= max_u {
                if v == 1 {
                    eb *= bt_j[t_len - 1];
                } else {
                    eb *= bt_j[t_len - v] * inv_c[t_len - v + 1];
                }
                if eb == 0.0 {
                    alive = false;
                } else {
                    if !eb.is_finite() || eb > 1e150 {
                        return None;
                    }
                    let dd_v = dd_j[v - 1];
                    if dd_v > 0.0 {
                        let eta_over_dd = s_j[t_len - v] * eb;
                        if !eta_over_dd.is_finite() || eta_over_dd > 1e150 {
                            return None;
                        }
                        let eta = eta_over_dd * dd_v;
                        if eta > 0.0 {
                            joint += eta * ldd_j[v - 1];
                        }
                        prefix += eta_over_dd;
                    }
                }
            }
            dur_j[v - 1] = d_j[v - 1].mul_add(prefix, dur_j[v - 1]);
        }
    }

    // Transition sufficient statistics: unit-stride (i, j, t), multiply by P[i, j] once.
    let mut xi_sum = Mat::zeros(k, k);
    for i in 0..k {
        let f_i = &f_bar[i * f_rows..(i + 1) * f_rows];
        for j in 0..k {
            if i == j {
                continue;
            }
            let p_ij = p_row[i * k + j];
            if p_ij == 0.0 {
                continue;
            }
            let h_j = &h_bar[j * t_len..(j + 1) * t_len];
            let mut acc = 0.0;
            for t in 1..t_len {
                acc = f_i[t].mul_add(h_j[t], acc);
            }
            let val = p_ij * acc;
            if !val.is_finite() {
                return None;
            }
            xi_sum[(i, j)] = val;
            joint += ln_mul(val, tab.log_p_row[i * k + j]);
        }
    }

    // State occupancies: unit-stride (j, t) with per-step normalization self-check.
    let mut gamma = Mat::zeros(t_len, k);
    let gamma_data = gamma.as_mut_slice();
    let mut row_sums = vec![0.0; t_len];
    for j in 0..k {
        let s_j = &s_bar[j * t_len..(j + 1) * t_len];
        let h_j = &h_bar[j * t_len..(j + 1) * t_len];
        let f_j = &f_bar[j * f_rows..(j + 1) * f_rows];
        let g_j = &g_bar[j * g_rows..(j + 1) * g_rows];
        let gamma_j = &mut gamma_data[j * t_len..(j + 1) * t_len];
        let lb_free_j = &lb_free_data[j * t_len..(j + 1) * t_len];
        let mut running = 0.0;
        for t in 0..t_len {
            let st = s_j[t] * h_j[t];
            let en = if t >= 1 { f_j[t] * g_j[t] } else { 0.0 };
            running += st - en;
            if !(-1e-9..=1.0 + 1e-9).contains(&running) {
                return None;
            }
            let g_tj = running.clamp(0.0, 1.0);
            gamma_j[t] = g_tj;
            row_sums[t] += g_tj;
            if g_tj > 0.0 && lb_free_j[t] > f64::NEG_INFINITY {
                joint += g_tj * lb_free_j[t];
            }
        }
    }
    for &rs in &row_sums {
        if !rs.is_finite() || (rs - 1.0).abs() > 1e-9 {
            return None;
        }
    }
    let entropy = lnl - joint;
    if !entropy.is_finite() || entropy < -1e-9 {
        return None;
    }

    Some(SegmentPosterior {
        log_likelihood: lnl,
        gamma,
        xi_sum,
        start,
        durations,
        entropy,
    })
}

/// Optimized log-space HSMM Forward-Backward fallback (overflow/underflow proof, `O(K * D_max)`
/// right-censoring via log-prefix sum, unit-stride column loops).
fn posterior_log(
    tab: &Tables,
    lb: &Mat,
    lb_free: &Mat,
    seq_index: Option<usize>,
) -> Result<SegmentPosterior> {
    let (t_len, k) = (lb.nrows(), tab.k);
    let fw = forward(tab, lb);
    let lnl = fw.log_likelihood;
    if lnl == f64::NEG_INFINITY {
        return impossible(seq_index, fw.dead.unwrap_or(0));
    }
    let mut durations: Vec<Vec<f64>> = (0..k).map(|j| vec![0.0; tab.m(j)]).collect();
    if t_len == 0 {
        return Ok(SegmentPosterior {
            log_likelihood: 0.0,
            gamma: Mat::zeros(0, k),
            xi_sum: Mat::zeros(k, k),
            start: vec![0.0; k],
            durations,
            entropy: 0.0,
        });
    }
    let (g, h) = backward(tab, lb);
    let f_rows = t_len + 1;
    let s_rows = t_len;
    let g_rows = t_len + 1;
    let h_rows = t_len;
    let f_data = fw.f.as_slice();
    let s_data = fw.s.as_slice();
    let g_data = g.as_slice();
    let h_data = h.as_slice();
    let lb_data = lb.as_slice();
    let lb_free_data = lb_free.as_slice();

    let mut start = vec![0.0; k];
    let mut joint = 0.0;
    for j in 0..k {
        let sj = (tab.log_pi[j] + h_data[j * h_rows] - lnl).exp();
        start[j] = sj;
        joint += ln_mul(sj, tab.log_pi[j]);
    }

    // Duration sufficient statistics.
    for j in 0..k {
        let ld_j = &tab.log_d[j];
        let ldd_j = &tab.log_dd[j];
        let m_j = ld_j.len();
        let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
        let s_j = &s_data[j * s_rows..(j + 1) * s_rows];
        let g_j = &g_data[j * g_rows..(j + 1) * g_rows];
        let dur_j = &mut durations[j];

        // Non-censored segments ending at t in 1..t_len.
        for t in 1..t_len {
            let g_tj = g_j[t];
            if g_tj == f64::NEG_INFINITY {
                continue;
            }
            let g_minus_lnl = g_tj - lnl;
            let mut e = 0.0;
            for u in 1..=t.min(m_j) {
                e += lb_j[t - u];
                if e == f64::NEG_INFINITY {
                    break;
                }
                let prev = s_j[t - u];
                if prev == f64::NEG_INFINITY {
                    continue;
                }
                let lw = ld_j[u - 1];
                if lw == f64::NEG_INFINITY {
                    continue;
                }
                let eta = (prev + lw + e + g_minus_lnl).exp();
                if eta > 0.0 {
                    joint += eta * lw;
                    dur_j[u - 1] += eta;
                }
            }
        }

        // Right-censored segments ending at t == t_len: O(D_max) exact log-prefix sum.
        let max_u = t_len.min(m_j);
        let mut e = 0.0;
        let mut log_prefix = f64::NEG_INFINITY;
        let mut alive = true;
        for v in 1..=m_j {
            if alive && v <= max_u {
                e += lb_j[t_len - v];
                if e == f64::NEG_INFINITY {
                    alive = false;
                } else {
                    let prev = s_j[t_len - v];
                    let lw = ldd_j[v - 1];
                    if prev > f64::NEG_INFINITY && lw > f64::NEG_INFINITY {
                        let log_ratio = prev + e - lnl;
                        let eta = (log_ratio + lw).exp();
                        if eta > 0.0 {
                            joint += eta * lw;
                        }
                        log_prefix = log_add(log_prefix, log_ratio);
                    }
                }
            }
            let ld = ld_j[v - 1];
            if log_prefix > f64::NEG_INFINITY && ld > f64::NEG_INFINITY {
                dur_j[v - 1] += (ld + log_prefix).exp();
            }
        }
    }

    // Flipped (i, j, t) unit-stride xi_sum loop.
    let mut xi_sum = Mat::zeros(k, k);
    for i in 0..k {
        let f_i = &f_data[i * f_rows..(i + 1) * f_rows];
        for j in 0..k {
            if i == j {
                continue;
            }
            let lp_ij = tab.log_p_row[i * k + j];
            if lp_ij == f64::NEG_INFINITY {
                continue;
            }
            let lp_shift = lp_ij - lnl;
            let h_j = &h_data[j * h_rows..(j + 1) * h_rows];
            let mut acc = 0.0;
            for t in 1..t_len {
                let fi = f_i[t];
                let hj = h_j[t];
                if fi > f64::NEG_INFINITY && hj > f64::NEG_INFINITY {
                    acc += (fi + hj + lp_shift).exp();
                }
            }
            xi_sum[(i, j)] = acc;
            joint += ln_mul(acc, lp_ij);
        }
    }

    // Flipped (j, t) unit-stride gamma loop across all 6 matrices.
    let mut gamma = Mat::zeros(t_len, k);
    let gamma_data = gamma.as_mut_slice();
    for j in 0..k {
        let s_j = &s_data[j * s_rows..(j + 1) * s_rows];
        let h_j = &h_data[j * h_rows..(j + 1) * h_rows];
        let f_j = &f_data[j * f_rows..(j + 1) * f_rows];
        let g_j = &g_data[j * g_rows..(j + 1) * g_rows];
        let gamma_j = &mut gamma_data[j * t_len..(j + 1) * t_len];
        let lb_free_j = &lb_free_data[j * t_len..(j + 1) * t_len];
        let mut running = 0.0;
        for t in 0..t_len {
            let st = (s_j[t] + h_j[t] - lnl).exp();
            let en = if t >= 1 {
                (f_j[t] + g_j[t] - lnl).exp()
            } else {
                0.0
            };
            running += st - en;
            let g_tj = running.clamp(0.0, 1.0);
            gamma_j[t] = g_tj;
            if g_tj > 0.0 && lb_free_j[t] > f64::NEG_INFINITY {
                joint += g_tj * lb_free_j[t];
            }
        }
    }

    Ok(SegmentPosterior {
        log_likelihood: lnl,
        gamma,
        xi_sum,
        start,
        durations,
        entropy: lnl - joint,
    })
}

/// Posterior from clamped `lb`; `lb_free` (unclamped) feeds the entropy's emission term.
pub(crate) fn posterior_core(
    tab: &Tables,
    lb: &Mat,
    lb_free: &Mat,
    seq_index: Option<usize>,
) -> Result<SegmentPosterior> {
    if let Some(post) = posterior_scaled(tab, lb, lb_free) {
        return Ok(post);
    }
    posterior_log(tab, lb, lb_free, seq_index)
}

#[inline]
fn draw_log_buf(w: &mut [f64], stream: &mut Stream) -> usize {
    softmax_in_place(w);
    stream.categorical(w)
}

pub(crate) fn sample_posterior_core(
    tab: &Tables,
    lb: &Mat,
    n: usize,
    stream: &mut Stream,
) -> Result<Vec<Vec<u32>>> {
    let (t_len, k) = (lb.nrows(), tab.k);
    let fw = forward(tab, lb);
    if fw.log_likelihood == f64::NEG_INFINITY {
        return impossible(None, fw.dead.unwrap_or(0));
    }
    let f_rows = t_len + 1;
    let s_rows = t_len.max(1);
    let lb_data = lb.as_slice();
    let f_data = fw.f.as_slice();
    let s_data = fw.s.as_slice();
    let log_p_data = tab.log_p.as_slice();

    let max_m = (0..k).map(|j| tab.m(j)).max().unwrap_or(0);
    let mut weights = Vec::with_capacity(max_m);
    let mut prev = vec![0.0; k];
    let mut end_probs = vec![0.0; k];
    if t_len > 0 {
        for j in 0..k {
            end_probs[j] = f_data[j * f_rows + t_len];
        }
        softmax_in_place(&mut end_probs);
    }

    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut path = vec![0u32; t_len];
        if t_len == 0 {
            out.push(path);
            continue;
        }
        let mut t = t_len;
        let mut j = stream.categorical(&end_probs);
        loop {
            let lw_j = if t == t_len {
                &tab.log_dd[j]
            } else {
                &tab.log_d[j]
            };
            let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
            let s_j = &s_data[j * s_rows..(j + 1) * s_rows];
            let u_max = t.min(lw_j.len());
            weights.clear();
            let mut e = 0.0;
            for u in 1..=u_max {
                e += lb_j[t - u];
                weights.push(s_j[t - u] + lw_j[u - 1] + e);
            }
            let u = draw_log_buf(&mut weights, stream) + 1;
            path[t - u..t].fill(j as u32);
            t -= u;
            if t == 0 {
                break;
            }
            let col = &log_p_data[j * k..(j + 1) * k];
            for i in 0..k {
                prev[i] = f_data[i * f_rows + t] + col[i];
            }
            j = draw_log_buf(&mut prev, stream);
        }
        out.push(path);
    }
    Ok(out)
}

impl Hsmm {
    pub fn log_likelihood(&self, seq: &Sequence, clamp: Option<&Clamp>) -> Result<f64> {
        self.validate()?;
        let lb = log_b(&self.emissions, seq, clamp)?;
        let tab = self.tables();
        if let Some(ll) = forward_scaled_ll(&tab, &lb) {
            return Ok(ll);
        }
        let fw = forward(&tab, &lb);
        if fw.log_likelihood == f64::NEG_INFINITY {
            return impossible(None, fw.dead.unwrap_or(0));
        }
        Ok(fw.log_likelihood)
    }

    /// As `log_likelihood`, but an impossible sequence scores `-inf` instead of raising.
    pub(crate) fn log_likelihood_or_neg_inf(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
    ) -> Result<f64> {
        let lb = log_b(&self.emissions, seq, clamp)?;
        let tab = self.tables();
        if let Some(ll) = forward_scaled_ll(&tab, &lb) {
            return Ok(ll);
        }
        Ok(forward(&tab, &lb).log_likelihood)
    }

    pub fn posterior(&self, seq: &Sequence, clamp: Option<&Clamp>) -> Result<SegmentPosterior> {
        self.validate()?;
        let lb = log_b(&self.emissions, seq, clamp)?;
        posterior_core(&self.tables(), &lb, &lb, None)
    }

    pub fn sample_posterior(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        n: usize,
        seed: u64,
        index: u64,
    ) -> Result<Vec<Vec<u32>>> {
        self.validate()?;
        let lb = log_b(&self.emissions, seq, clamp)?;
        let bytes = memory::product(&[seq.t as u64, size_of::<u32>() as u64])
            .and_then(|b| memory::sum(&[b, size_of::<Vec<u32>>() as u64]))
            .and_then(|b| memory::product(&[b, n as u64]));
        memory::check_opt(bytes, None, &format!("{n} posterior paths"))?;
        let mut stream = Stream::new(seed, &[tag::SAMPLE, index]);
        sample_posterior_core(&self.tables(), &lb, n, &mut stream)
    }
}
