use transiograms_core::Result;

use crate::emission::PreparedEmissions;
use crate::forward_backward::{compute_emission_logs_rm, impossible, log_gamma_rm, map_decode_rm};
use crate::model::{Decoder, Hmm};
use crate::sequence::{Clamp, Sequence};

/// Cold-path forward reachability check returning the first step where every state scores `-inf`.
#[cold]
fn first_dead_step_rm(
    log_start: &[f64],
    log_a_row: &[f64],
    scores_rm: &[f64],
    tn: usize,
    k: usize,
) -> usize {
    let mut delta: Vec<f64> = (0..k).map(|j| log_start[j] + scores_rm[j]).collect();
    let mut next = vec![0.0; k];
    if delta.iter().all(|&x| x == f64::NEG_INFINITY) {
        return 0;
    }
    for t in 1..tn {
        let s_t = &scores_rm[t * k..(t + 1) * k];
        for j in 0..k {
            let mut best = f64::NEG_INFINITY;
            for i in 0..k {
                let c = delta[i] + log_a_row[i * k + j];
                if c > best {
                    best = c;
                }
            }
            next[j] = best + s_t[j];
        }
        std::mem::swap(&mut delta, &mut next);
        if delta.iter().all(|&x| x == f64::NEG_INFINITY) {
            return t;
        }
    }
    tn - 1
}

/// Max-product path on row-major `scores_rm` (`tn * k`) and `log_a_row` (`k * k`); on ties the
/// lowest lexicographic optimal path wins. `Err(t)` names the first step where every state scores
/// `-inf`. Runs backward pass only on the hot path; checks forward reachability only if dead.
pub(crate) fn viterbi_path_rm(
    log_start: &[f64],
    log_a_row: &[f64],
    scores_rm: &[f64],
    tn: usize,
    k: usize,
) -> std::result::Result<(Vec<u32>, f64), usize> {
    // v[t * k + i]: best log score of x_t..x_T over paths starting in state i at t. Choosing each
    // state front to back as the lowest index that attains the optimum yields the lowest
    // lexicographic optimal path.
    let mut v = vec![0.0; tn * k];
    v[(tn - 1) * k..tn * k].copy_from_slice(&scores_rm[(tn - 1) * k..tn * k]);
    for t in (0..tn - 1).rev() {
        let (head, tail) = v.split_at_mut((t + 1) * k);
        let v_t = &mut head[t * k..(t + 1) * k];
        let v_next = &tail[..k];
        let s_t = &scores_rm[t * k..(t + 1) * k];
        for i in 0..k {
            let si = s_t[i];
            if si == f64::NEG_INFINITY {
                v_t[i] = f64::NEG_INFINITY;
                continue;
            }
            let la_i = &log_a_row[i * k..(i + 1) * k];
            let mut best_tail = f64::NEG_INFINITY;
            for j in 0..k {
                let c = la_i[j] + v_next[j];
                if c > best_tail {
                    best_tail = c;
                }
            }
            v_t[i] = si + best_tail;
        }
    }
    let mut best_idx = 0usize;
    let mut best = f64::NEG_INFINITY;
    for j in 0..k {
        let c = log_start[j] + v[j];
        if j == 0 || c > best {
            best = c;
            best_idx = j;
        }
    }
    if best == f64::NEG_INFINITY {
        return Err(first_dead_step_rm(log_start, log_a_row, scores_rm, tn, k));
    }
    let mut path = vec![0u32; tn];
    path[0] = best_idx as u32;
    for t in 1..tn {
        let i = path[t - 1] as usize;
        let la_i = &log_a_row[i * k..(i + 1) * k];
        let v_t = &v[t * k..(t + 1) * k];
        let mut bj = 0usize;
        let mut bv = f64::NEG_INFINITY;
        for j in 0..k {
            let c = la_i[j] + v_t[j];
            if j == 0 || c > bv {
                bv = c;
                bj = j;
            }
        }
        path[t] = bj as u32;
    }
    Ok((path, best))
}

impl Hmm {
    pub fn viterbi(&self, seq: &Sequence, clamp: Option<&Clamp>) -> Result<(Vec<u32>, f64)> {
        self.check(seq, clamp, 0)?;
        let tables = self.tables();
        let prepared = PreparedEmissions::new(&self.emissions);
        let mut lb_rm = Vec::new();
        compute_emission_logs_rm(&prepared, seq, clamp, &mut lb_rm);
        viterbi_path_rm(&tables.lpi, &tables.lat_row, &lb_rm, seq.t, tables.k)
            .map_err(|t| impossible(0, t))
    }

    pub fn decode(
        &self,
        seq: &Sequence,
        clamp: Option<&Clamp>,
        decoder: Decoder,
    ) -> Result<Vec<u32>> {
        match decoder {
            Decoder::Viterbi => Ok(self.viterbi(seq, clamp)?.0),
            Decoder::Map => {
                self.check(seq, clamp, 0)?;
                let tables = self.tables();
                let prepared = PreparedEmissions::new(&self.emissions);
                let mut lb_rm = Vec::new();
                compute_emission_logs_rm(&prepared, seq, clamp, &mut lb_rm);
                map_decode_rm(&tables, &lb_rm, seq.t, 0)
            }
            Decoder::PosteriorViterbi => {
                self.check(seq, clamp, 0)?;
                let tables = self.tables();
                let prepared = PreparedEmissions::new(&self.emissions);
                let mut lb_rm = Vec::new();
                compute_emission_logs_rm(&prepared, seq, clamp, &mut lb_rm);
                let scores_rm = log_gamma_rm(&tables, &lb_rm, seq.t, 0)?;
                let zero_or_dead = |p: f64| if p > 0.0 { 0.0 } else { f64::NEG_INFINITY };
                let start: Vec<f64> = self.start.iter().map(|&p| zero_or_dead(p)).collect();
                let a_row: Vec<f64> = tables.a_row.iter().map(|&p| zero_or_dead(p)).collect();
                viterbi_path_rm(&start, &a_row, &scores_rm, seq.t, tables.k)
                    .map(|r| r.0)
                    .map_err(|t| impossible(0, t))
            }
        }
    }
}
