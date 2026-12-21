//! Fit-quality report: how far an ensemble of grid realizations sits from the proportions and
//! transiograms of the model it was simulated from.

use std::mem::size_of;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::codes::check_codes;
use transiograms_core::{Grid, MISSING, Mat, Realizations, Result, invalid, memory};

use crate::TransitionModel;
use crate::experimental::{on_grid_counts_par_into, on_grid_counts_seq_into};
use crate::model1d::{mat_to_rm, matmul_rm, normalise_rows_rm, rm_to_mat};

/// Standard errors below this count as this value in [`FitQuality::max_standard_errors`].
pub const SE_FLOOR: f64 = 1e-3;

/// Ensemble proportions and transiograms against the model, per realization and on average.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitQuality {
    pub k: usize,
    pub n_realizations: usize,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub target_proportions: Vec<f64>,
    /// `n_realizations * k`, realization-major; NaN for a realization with no active cell.
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub proportions: Vec<f64>,
    /// Cell offsets `l * direction`, `l = 1..=n_lags`, direction-major.
    pub offsets: Vec<[i64; 3]>,
    /// Model `t_ij` at each offset.
    #[serde(with = "transiograms_core::serde_mat::vec")]
    pub model: Vec<Mat>,
    /// Mean over the realizations where row `i` has pairs; NaN when none has.
    #[serde(with = "transiograms_core::serde_mat::vec")]
    pub mean: Vec<Mat>,
    /// Spread across realizations over `sqrt(count)`; NaN with fewer than two values.
    #[serde(with = "transiograms_core::serde_mat::vec")]
    pub standard_error: Vec<Mat>,
}

impl FitQuality {
    /// Ensemble proportions, averaged over realizations with active cells.
    pub fn mean_proportions(&self) -> Vec<f64> {
        (0..self.k)
            .map(|c| mean_se((0..self.n_realizations).map(|r| self.proportions[r * self.k + c])).0)
            .collect()
    }

    /// Largest `|mean proportion - target|`.
    pub fn proportion_error(&self) -> f64 {
        self.mean_proportions()
            .iter()
            .zip(&self.target_proportions)
            .map(|(m, t)| (m - t).abs())
            .fold(f64::NAN, f64::max)
    }

    /// Largest `|mean t_ij - model t_ij|` over every finite entry and offset.
    pub fn transiogram_error(&self) -> f64 {
        self.mean
            .iter()
            .zip(&self.model)
            .flat_map(|(m, t)| m.iter().zip(t.iter()).map(|(a, b)| (a - b).abs()))
            .fold(f64::NAN, f64::max)
    }

    /// Largest `|mean t_ij - model t_ij| / max(se, SE_FLOOR)`; NaN with one realization.
    pub fn max_standard_errors(&self) -> f64 {
        let mut z = f64::NAN;
        for ((m, t), s) in self.mean.iter().zip(&self.model).zip(&self.standard_error) {
            for ((a, b), se) in m.iter().zip(t.iter()).zip(s.iter()) {
                if se.is_nan() {
                    continue;
                }
                z = z.max((a - b).abs() / se.max(SE_FLOOR));
            }
        }
        z
    }
}

fn mean_se(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut mean, mut m2) = (0usize, 0.0, 0.0);
    for x in values.filter(|v| v.is_finite()) {
        n += 1;
        let d = x - mean;
        mean += d / n as f64;
        m2 += d * (x - mean);
    }
    match n {
        0 => (f64::NAN, f64::NAN),
        1 => (mean, f64::NAN),
        _ => {
            let c = n as f64;
            (mean, (m2 / ((c - 1.0) * c)).sqrt())
        }
    }
}

/// Compares `sims` with `model` at offsets `l * d` for each direction `d` and `l = 1..=n_lags`,
/// pooling pairs over the active cells of each realization.
pub fn fit_quality(
    model: &TransitionModel,
    grid: &Grid,
    mask: Option<&[bool]>,
    sims: &Realizations,
    directions: &[[i64; 3]],
    n_lags: usize,
) -> Result<FitQuality> {
    let (k, n, cells) = (model.k(), sims.n, grid.n_cells());
    if sims.k != k {
        return invalid(format!(
            "realizations have {} categories but the model has {k}",
            sims.k
        ));
    }
    if sims.n_cells != cells || n.checked_mul(cells) != Some(sims.codes.len()) {
        return invalid(format!(
            "realizations hold {} cells each but the grid has {cells}",
            sims.n_cells
        ));
    }
    if n == 0 {
        return invalid("realizations must hold at least one realization");
    }
    grid.check_mask(mask)?;
    if directions.is_empty() || directions.contains(&[0; 3]) {
        return invalid("directions must be non-empty and non-zero");
    }
    if n_lags == 0 {
        return invalid("n_lags must be at least 1");
    }
    check_codes(&sims.codes, k)?;
    let m = memory::product(&[directions.len() as u64, n_lags as u64]);
    let needed = m.and_then(|m| {
        let mat = memory::product(&[8, k as u64, k as u64])?.checked_add(size_of::<Mat>() as u64)?;
        let mats = memory::product(&[m, mat, n as u64 + 4])?;
        let props = memory::product(&[8, n as u64, k as u64])?;
        mats.checked_add(props)
    });
    memory::check_opt(needed, None, "fit-quality report")?;
    let m = m.unwrap() as usize;
    let kk = k * k;
    let chunk_len = cells.max(1);

    let mut proportions = vec![0.0f64; n * k];
    let mut all_probs = vec![0.0f64; n * m * kk];

    let process_realization = |codes: &[transiograms_core::Code],
                               prop_row: &mut [f64],
                               prob_slice: &mut [f64],
                               use_par_grid: bool| {
        let mut total = 0.0f64;
        if let Some(msk) = mask {
            for (&code, &active) in codes.iter().zip(msk.iter()) {
                if active && code != MISSING {
                    prop_row[code as usize] += 1.0;
                    total += 1.0;
                }
            }
        } else {
            for &code in codes {
                if code != MISSING {
                    prop_row[code as usize] += 1.0;
                    total += 1.0;
                }
            }
        }
        prop_row.iter_mut().for_each(|v| *v /= total);

        let mut counts_buf = vec![0u64; n_lags * kk];
        for (dir_idx, &d) in directions.iter().enumerate() {
            if use_par_grid {
                on_grid_counts_par_into(codes, grid, mask, d, n_lags, k, &mut counts_buf);
            } else {
                on_grid_counts_seq_into(codes, grid, mask, d, n_lags, k, &mut counts_buf);
            }
            for l in 0..n_lags {
                let c_mat = &counts_buf[l * kk..(l + 1) * kk];
                let off = dir_idx * n_lags + l;
                let p_mat = &mut prob_slice[off * kk..(off + 1) * kk];
                for i in 0..k {
                    let c_row = &c_mat[i * k..(i + 1) * k];
                    let p_row = &mut p_mat[i * k..(i + 1) * k];
                    let row_sum: u64 = c_row.iter().sum();
                    if row_sum > 0 {
                        let denom = row_sum as f64;
                        for j in 0..k {
                            p_row[j] = c_row[j] as f64 / denom;
                        }
                    } else {
                        p_row.fill(f64::NAN);
                    }
                }
            }
        }
    };

    if n == 1 {
        process_realization(
            &sims.codes[..chunk_len],
            &mut proportions,
            &mut all_probs,
            true,
        );
    } else {
        proportions
            .par_chunks_exact_mut(k)
            .zip(all_probs.par_chunks_exact_mut(m * kk))
            .zip(sims.codes.par_chunks_exact(chunk_len))
            .for_each(|((prop_row, prob_slice), codes)| {
                process_realization(codes, prop_row, prob_slice, false);
            });
    }

    let mut offsets = Vec::with_capacity(m);
    let mut model_t = Vec::with_capacity(m);
    let mut t1_rm = vec![0.0f64; kk];
    let mut t_cur = vec![0.0f64; kk];
    let mut t_next = vec![0.0f64; kk];
    for &d in directions {
        // l = 1: exact `model.transition(grid.lag(d))`.
        offsets.push(d);
        let t1 = model.transition(grid.lag(d));
        mat_to_rm(&t1, &mut t1_rm);
        t_cur.copy_from_slice(&t1_rm);
        model_t.push(t1);

        let mut since_anchor = 0usize;
        for l in 2..=n_lags as i64 {
            let off_d = d.map(|v| v.saturating_mul(l));
            offsets.push(off_d);
            let exact_mul = d.iter().all(|&v| v.checked_mul(l).is_some());
            if exact_mul && since_anchor < 64 {
                matmul_rm(&t_cur, &t1_rm, &mut t_next, k);
                normalise_rows_rm(&mut t_next, k);
                model_t.push(rm_to_mat(&t_next, k));
                t_cur.copy_from_slice(&t_next);
                since_anchor += 1;
            } else {
                let tm = model.transition(grid.lag(off_d));
                mat_to_rm(&tm, &mut t_cur);
                model_t.push(tm);
                since_anchor = 0;
            }
        }
    }

    // Welford `mean_se` in strict `r = 0..n` order, parallelized across independent offsets.
    let (mean, standard_error): (Vec<Mat>, Vec<Mat>) = (0..m)
        .into_par_iter()
        .map(|off| {
            let (mut mu, mut se) = (Mat::zeros(k, k), Mat::zeros(k, k));
            for i in 0..k {
                for j in 0..k {
                    let entry = i * k + j;
                    let (m_val, s_val) =
                        mean_se((0..n).map(|r| all_probs[(r * m + off) * kk + entry]));
                    mu[(i, j)] = m_val;
                    se[(i, j)] = s_val;
                }
            }
            (mu, se)
        })
        .unzip();

    Ok(FitQuality {
        k,
        n_realizations: n,
        target_proportions: model.proportions.clone(),
        proportions,
        offsets,
        model: model_t,
        mean,
        standard_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use transiograms_core::Code;

    fn model() -> TransitionModel {
        TransitionModel::from_geology(
            &[0.5, 0.3, 0.2],
            [&[12.0, 8.0, 6.0], &[12.0, 8.0, 6.0], &[2.0, 1.0, 0.8]],
            [None, None, None],
            2,
            [0.0; 3],
        )
        .unwrap()
    }

    #[test]
    fn hand_counted_two_realizations() {
        let grid = Grid::new([0.0; 3], [1.0; 3], [4, 1, 1]).unwrap();
        let sims = Realizations {
            n: 2,
            n_cells: 4,
            k: 3,
            codes: vec![0, 0, 1, 2, 1, 1, 1, MISSING],
            corrected: vec![0.0; 2],
            objective: Vec::new(),
        };
        let q = fit_quality(&model(), &grid, None, &sims, &[[1, 0, 0]], 1).unwrap();
        assert_eq!(q.proportions, vec![0.5, 0.25, 0.25, 0.0, 1.0, 0.0]);
        assert_eq!(q.mean_proportions(), vec![0.25, 0.625, 0.125]);
        assert!((q.proportion_error() - 0.325).abs() < 1e-12);
        assert_eq!(q.offsets, vec![[1, 0, 0]]);
        let (mu, se) = (&q.mean[0], &q.standard_error[0]);
        assert_eq!([mu[(0, 0)], mu[(0, 1)], mu[(0, 2)]], [0.5, 0.5, 0.0]);
        assert_eq!([mu[(1, 0)], mu[(1, 1)], mu[(1, 2)]], [0.0, 0.5, 0.5]);
        assert!(se[(0, 0)].is_nan() && mu[(2, 0)].is_nan());
        assert!((se[(1, 1)] - 0.5).abs() < 1e-12);
        let t = model().transition([1.0, 0.0, 0.0]);
        assert_eq!(q.model[0], t);
        let want = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .filter(|&(i, j)| mu[(i, j)].is_finite())
            .map(|(i, j)| (mu[(i, j)] - t[(i, j)]).abs())
            .fold(0.0, f64::max);
        assert_eq!(q.transiogram_error(), want);
    }

    #[test]
    fn rejects_mismatched_inputs() {
        let grid = Grid::new([0.0; 3], [1.0; 3], [4, 1, 1]).unwrap();
        let sims = Realizations {
            n: 1,
            n_cells: 4,
            k: 3,
            codes: vec![0, 1, 2, 0],
            corrected: vec![0.0],
            objective: Vec::new(),
        };
        let m = model();
        assert!(fit_quality(&m, &grid, None, &sims, &[[0, 0, 0]], 1).is_err());
        assert!(fit_quality(&m, &grid, None, &sims, &[[1, 0, 0]], 0).is_err());
        assert!(fit_quality(&m, &grid, Some(&[true]), &sims, &[[1, 0, 0]], 1).is_err());
        let small = Grid::new([0.0; 3], [1.0; 3], [3, 1, 1]).unwrap();
        assert!(fit_quality(&m, &small, None, &sims, &[[1, 0, 0]], 1).is_err());
        let mut bad = sims.clone();
        bad.codes[0] = 3;
        assert!(fit_quality(&m, &grid, None, &bad, &[[1, 0, 0]], 1).is_err());
        let one = fit_quality(&m, &grid, None, &sims, &[[1, 0, 0]], 1).unwrap();
        assert!(one.max_standard_errors().is_nan());
    }

    #[test]
    fn identical_on_1_and_8_threads() {
        let grid = Grid::new([0.0; 3], [3.0, 3.0, 0.5], [9, 7, 6]).unwrap();
        let n_cells = grid.n_cells();
        let codes = (0..3 * n_cells)
            .map(|i| (transiograms_core::rng::splitmix(i as u64) % 3) as Code)
            .collect();
        let sims = Realizations {
            n: 3,
            n_cells,
            k: 3,
            codes,
            corrected: vec![0.0; 3],
            objective: Vec::new(),
        };
        let run = || {
            let q = fit_quality(&model(), &grid, None, &sims, &[[1, 0, 0], [0, 0, -1]], 4);
            serde_json::to_string(&q.unwrap()).unwrap()
        };
        let pool = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        };
        assert_eq!(pool(1).install(run), pool(8).install(run));
    }

    #[test]
    fn json_round_trip_keeps_nan() {
        let grid = Grid::new([0.0; 3], [1.0; 3], [4, 1, 1]).unwrap();
        let sims = Realizations {
            n: 2,
            n_cells: 4,
            k: 3,
            codes: vec![0, 0, 1, 2, 1, 1, 1, MISSING],
            corrected: vec![0.0; 2],
            objective: Vec::new(),
        };
        let q = fit_quality(&model(), &grid, None, &sims, &[[1, 0, 0]], 2).unwrap();
        let back: FitQuality = serde_json::from_str(&serde_json::to_string(&q).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_string(&back).unwrap(),
            serde_json::to_string(&q).unwrap()
        );
    }
}
