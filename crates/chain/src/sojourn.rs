use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::rng::tag;
use transiograms_core::{Code, Direction, Result, SequenceSet, Stream, invalid};

use crate::tests::TestResult;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sojourn {
    pub n_beds: Vec<usize>,
    pub n_open: Vec<usize>,
    pub total: Vec<f64>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub mean_length: Vec<f64>,
    pub thickness: Vec<Vec<f64>>,
    pub open: Vec<Vec<bool>>,
}

/// Merged beds per category. `mean_length = total / exits` (NaN with no exit), the MLE of an
/// exponential thickness with the open-ended beds censored. For sampled logs a run of `s`
/// samples spans between `(s - 1) step` and `(s + 1) step`, so short beds carry a
/// discretisation bias.
pub fn sojourn(seqs: &SequenceSet, direction: Direction, gap: f64) -> Sojourn {
    let m = seqs.n_categories;
    let mut s = Sojourn {
        n_beds: vec![0; m],
        n_open: vec![0; m],
        total: vec![0.0; m],
        mean_length: vec![f64::NAN; m],
        thickness: vec![vec![]; m],
        open: vec![vec![]; m],
    };
    let mut exits = vec![0usize; m];
    for bed in seqs.beds(direction, gap, true).iter().flatten() {
        let c = bed.code as usize;
        let open = bed.open_start || bed.open_end;
        s.n_beds[c] += 1;
        s.n_open[c] += open as usize;
        s.total[c] += bed.thickness;
        exits[c] += !bed.open_end as usize;
        s.thickness[c].push(bed.thickness);
        s.open[c].push(open);
    }
    for c in 0..m {
        if exits[c] > 0 {
            s.mean_length[c] = s.total[c] / exits[c] as f64;
        }
    }
    s
}

#[inline]
fn ks_exponential(x: &mut [f64]) -> f64 {
    let len = x.len();
    if len == 2 {
        let (a, b) = if x[0].total_cmp(&x[1]).is_le() {
            (x[0], x[1])
        } else {
            (x[1], x[0])
        };
        let neg_inv_mean = -2.0 / (a + b);
        let f0 = 1.0 - (a * neg_inv_mean).exp();
        let f1 = 1.0 - (b * neg_inv_mean).exp();
        let d0 = (0.5 - f0).max(f0);
        let d1 = (1.0 - f1).max(f1 - 0.5);
        return d0.max(d1).max(0.0);
    }
    x.sort_unstable_by(f64::total_cmp);
    let n = len as f64;
    let inv_n = 1.0 / n;
    let sum: f64 = x.iter().sum();
    let neg_inv_mean = -n / sum;
    let mut d = 0.0f64;
    for (i, &v) in x.iter().enumerate() {
        let f = 1.0 - (v * neg_inv_mean).exp();
        let lo = i as f64 * inv_n;
        let hi = (i + 1) as f64 * inv_n;
        d = d.max((hi - f).max(f - lo));
    }
    d
}

impl Sojourn {
    /// Kaplan-Meier, open beds censored: distinct event thicknesses and the survival just after
    /// each. An unknown code gives empty vectors.
    pub fn survival(&self, code: Code) -> (Vec<f64>, Vec<f64>) {
        let c = code as usize;
        let Some(thick) = self.thickness.get(c) else {
            return (vec![], vec![]);
        };
        let mut beds: Vec<(f64, bool)> = thick
            .iter()
            .copied()
            .zip(self.open[c].iter().copied())
            .collect();
        beds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let (mut times, mut surv, mut s, mut i) = (vec![], vec![], 1.0, 0);
        while i < beds.len() {
            let (t, at_risk, mut events) = (beds[i].0, beds.len() - i, 0);
            while i < beds.len() && beds[i].0 == t {
                events += usize::from(!beds[i].1);
                i += 1;
            }
            if events > 0 {
                s *= 1.0 - events as f64 / at_risk as f64;
                times.push(t);
                surv.push(s);
            }
        }
        (times, surv)
    }

    /// Kolmogorov-Smirnov between the closed beds and the exponential with their mean, p value
    /// by parametric bootstrap (replicate `b` draws from `[BOOTSTRAP, b]`).
    pub fn exponential_test(
        &self,
        code: Code,
        n_bootstrap: usize,
        seed: u64,
    ) -> Result<TestResult> {
        let c = code as usize;
        let Some(thick) = self.thickness.get(c) else {
            return invalid(format!(
                "code {code} is not one of {} categories",
                self.thickness.len()
            ));
        };
        let mut closed: Vec<f64> = thick
            .iter()
            .zip(&self.open[c])
            .filter_map(|(&t, &o)| (!o).then_some(t))
            .collect();
        if closed.len() < 2 {
            return invalid(format!(
                "category {code} has {} closed beds; the exponential test needs at least 2",
                closed.len()
            ));
        }
        let n = closed.len();
        let mean = closed.iter().sum::<f64>() / n as f64;
        let d = ks_exponential(&mut closed);
        let exceed: usize = if n == 2 {
            (0..n_bootstrap)
                .into_par_iter()
                .map(|b| {
                    let mut st = Stream::new(seed, &[tag::BOOTSTRAP, b as u64]);
                    let mut x = [mean * st.exponential(), mean * st.exponential()];
                    usize::from(ks_exponential(&mut x) >= d)
                })
                .sum()
        } else if n <= 64 {
            (0..n_bootstrap)
                .into_par_iter()
                .map_init(
                    || [0.0f64; 64],
                    |buf, b| {
                        let mut st = Stream::new(seed, &[tag::BOOTSTRAP, b as u64]);
                        let x = &mut buf[..n];
                        for slot in x.iter_mut() {
                            *slot = mean * st.exponential();
                        }
                        usize::from(ks_exponential(x) >= d)
                    },
                )
                .sum()
        } else {
            (0..n_bootstrap)
                .into_par_iter()
                .map_init(
                    || vec![0.0f64; n],
                    |x, b| {
                        let mut st = Stream::new(seed, &[tag::BOOTSTRAP, b as u64]);
                        for slot in x.iter_mut() {
                            *slot = mean * st.exponential();
                        }
                        usize::from(ks_exponential(x) >= d)
                    },
                )
                .sum()
        };
        Ok(TestResult {
            name: "exponential".into(),
            method: "ks".into(),
            statistic: d,
            df: 0,
            p_value: (1 + exceed) as f64 / (1 + n_bootstrap) as f64,
            expected: None,
            small_expected: 0.0,
        })
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn ks_ref(x: &[f64]) -> f64 {
        let mut s = x.to_vec();
        s.sort_by(f64::total_cmp);
        let n = s.len() as f64;
        let mean = s.iter().sum::<f64>() / n;
        s.iter()
            .enumerate()
            .map(|(i, &v)| {
                let f = 1.0 - (-v / mean).exp();
                ((i + 1) as f64 / n - f).max(f - i as f64 / n)
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn ks_and_bootstrap_branches_match_reference() {
        let mut st = Stream::new(77, &[]);
        for n in [2usize, 15, 100] {
            let data: Vec<f64> = (0..n).map(|_| 3.0 * st.exponential()).collect();
            let mut copy = data.clone();
            let got = ks_exponential(&mut copy);
            let want = ks_ref(&data);
            assert!((got - want).abs() < 1e-14, "n={n}: got {got}, want {want}");
            let so = Sojourn {
                n_beds: vec![n],
                n_open: vec![0],
                total: vec![data.iter().sum()],
                mean_length: vec![data.iter().sum::<f64>() / n as f64],
                thickness: vec![data],
                open: vec![vec![false; n]],
            };
            let r1 = so.exponential_test(0, 99, 5).unwrap();
            let r2 = so.exponential_test(0, 99, 5).unwrap();
            assert_eq!(r1, r2);
            assert!((0.0..=1.0).contains(&r1.p_value));
        }
    }
}
