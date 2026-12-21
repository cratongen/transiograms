use transiograms_core::numerics::argmax;
use transiograms_core::{Mat, Result};
use transiograms_hmm::{Clamp, Sequence};

use crate::forward_backward::{impossible, log_b};
use crate::model::{Hsmm, Tables};

/// Best segmentation: `(path, ln P(x, s*))`; smallest `u` and lowest state index on ties.
pub(crate) fn viterbi_core(tab: &Tables, lb: &Mat) -> Result<(Vec<u32>, f64)> {
    let (t_len, k) = (lb.nrows(), tab.k);
    if t_len == 0 {
        return Ok((Vec::new(), 0.0));
    }
    let ninf = f64::NEG_INFINITY;
    let v_rows = t_len + 1;
    let w_rows = t_len;
    let mut v = vec![ninf; v_rows * k];
    let mut w = vec![ninf; w_rows * k];
    let mut best_u = vec![0u32; v_rows * k];
    let mut best_i = vec![0u32; w_rows * k];
    let lb_data = lb.as_slice();
    let log_p_data = tab.log_p.as_slice();

    for j in 0..k {
        w[j * w_rows] = tab.log_pi[j];
    }

    for t in 1..=t_len {
        let is_last = t == t_len;
        for j in 0..k {
            let lw_j = if is_last {
                &tab.log_dd[j]
            } else {
                &tab.log_d[j]
            };
            let lb_j = &lb_data[j * t_len..(j + 1) * t_len];
            let w_j = &w[j * w_rows..(j + 1) * w_rows];
            let u_max = t.min(lw_j.len());
            let mut best_val = ninf;
            let mut best_len = 0u32;
            let mut e = 0.0;
            for u in 1..=u_max {
                e += lb_j[t - u];
                if e == ninf {
                    break;
                }
                let prev = w_j[t - u];
                if prev == ninf {
                    continue;
                }
                let score = prev + lw_j[u - 1] + e;
                if score > best_val {
                    best_val = score;
                    best_len = u as u32;
                }
            }
            v[j * v_rows + t] = best_val;
            best_u[t * k + j] = best_len;
        }
        if !is_last {
            match k {
                1 => {}
                2 => {
                    // Col-major log_p: [(1, 0)] = log_p_data[1], [(0, 1)] = log_p_data[2].
                    let s0 = v[v_rows + t] + log_p_data[1];
                    if s0 > ninf {
                        w[t] = s0;
                        best_i[t * 2] = 1;
                    }
                    let s1 = v[t] + log_p_data[2];
                    if s1 > ninf {
                        w[w_rows + t] = s1;
                        best_i[t * 2 + 1] = 0;
                    }
                }
                _ => {
                    for j in 0..k {
                        let col = &log_p_data[j * k..(j + 1) * k];
                        let mut best_w = ninf;
                        let mut bi = 0u32;
                        for i in 0..k {
                            if i == j {
                                continue;
                            }
                            let score = v[i * v_rows + t] + col[i];
                            if score > best_w {
                                best_w = score;
                                bi = i as u32;
                            }
                        }
                        w[j * w_rows + t] = best_w;
                        best_i[t * k + j] = bi;
                    }
                }
            }
        }
    }

    let mut j = argmax((0..k).map(|i| v[i * v_rows + t_len]));
    let score = v[j * v_rows + t_len];
    if score == ninf {
        return impossible(None, t_len - 1);
    }
    let mut path = vec![0u32; t_len];
    let mut t = t_len;
    loop {
        let u = best_u[t * k + j] as usize;
        path[t - u..t].fill(j as u32);
        t -= u;
        if t == 0 {
            break;
        }
        j = best_i[t * k + j] as usize;
    }
    Ok((path, score))
}

impl Hsmm {
    pub fn viterbi(&self, seq: &Sequence, clamp: Option<&Clamp>) -> Result<(Vec<u32>, f64)> {
        self.validate()?;
        let lb = log_b(&self.emissions, seq, clamp)?;
        viterbi_core(&self.tables(), &lb)
    }
}
