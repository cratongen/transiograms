use serde::{Deserialize, Serialize};
use transiograms_core::{Mat, Result};

use crate::fit::MarkovChain;

/// Entropies in bits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entropy {
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub post: Vec<f64>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub pre: Vec<f64>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub post_normalized: Vec<f64>,
    #[serde(with = "transiograms_core::serde_mat::values")]
    pub pre_normalized: Vec<f64>,
    pub chain: f64,
    pub max: f64,
}

/// Shannon entropy in bits; a certain outcome gives +0.0, not -0.0.
fn h(ps: impl Iterator<Item = f64>) -> f64 {
    0.0 - ps.filter(|&p| p > 0.0).map(|p| p * p.log2()).sum::<f64>()
}

impl MarkovChain {
    /// Hattori (1976). `pre_j` is NaN for a category never entered.
    pub fn entropy(&self) -> Result<Entropy> {
        let m = self.k();
        let p = self.transition.matrix();
        let nu = self.transition.stationary()?;
        let post: Vec<f64> = (0..m).map(|i| h(p.row(i).iter().copied())).collect();
        let owned_r;
        let r: &Mat = match &self.counts {
            Some(c) => c,
            None => {
                owned_r = Mat::from_fn(m, m, |i, j| nu[i] * p[(i, j)]);
                &owned_r
            }
        };
        let pre: Vec<f64> = (0..m)
            .map(|j| {
                let s: f64 = r.column(j).sum();
                if s > 0.0 {
                    h(r.column(j).iter().map(|&v| v / s))
                } else {
                    f64::NAN
                }
            })
            .collect();
        let max = ((m - usize::from(self.transition.is_embedded())) as f64).log2();
        let norm = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .map(|&x| if max > 0.0 { x / max } else { 0.0 })
                .collect()
        };
        Ok(Entropy {
            post_normalized: norm(&post),
            pre_normalized: norm(&pre),
            chain: nu.iter().zip(&post).map(|(a, b)| a * b).sum(),
            post,
            pre,
            max,
        })
    }

    /// `F - F^T` with `F_jk = p_j q_jk` or `nu_j pi_jk`.
    pub fn asymmetry(&self) -> Result<Mat> {
        let (w, m) = match &self.generator {
            Some(q) => (q.stationary()?, q.matrix()),
            None => (self.transition.stationary()?, self.transition.matrix()),
        };
        Ok(Mat::from_fn(self.k(), self.k(), |j, k| {
            w[j] * m[(j, k)] - w[k] * m[(k, j)]
        }))
    }
}
