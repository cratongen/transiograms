//! Property-based regression tests generalizing historical bug fixes in `transiograms-core`.

use proptest::prelude::*;
use serde::{Deserialize, Serialize};
use transiograms_core::memory;
use transiograms_core::numerics::expm_rate;
use transiograms_core::{Error, Mat, ROW_TOL, RateMatrix, TransitionMatrix};

fn embedded_rate_matrix() -> impl Strategy<Value = RateMatrix> {
    (2usize..=5).prop_flat_map(|k| {
        (
            proptest::collection::vec(0.2f64..=1.0, k * k),
            proptest::collection::vec(0.2f64..=20.0, k),
        )
            .prop_map(move |(weights, lengths)| {
                let mut p = Mat::zeros(k, k);
                for i in 0..k {
                    let mut row_sum = 0.0;
                    for j in 0..k {
                        if i != j {
                            let w = weights[i * k + j];
                            p[(i, j)] = w;
                            row_sum += w;
                        }
                    }
                    for j in 0..k {
                        if i != j {
                            p[(i, j)] /= row_sum;
                        }
                    }
                }
                let embedded = TransitionMatrix::new(p).expect("valid embedded matrix");
                RateMatrix::from_embedded(&embedded, &lengths).expect("valid generator")
            })
    })
}

fn maybe_nan() -> impl Strategy<Value = f64> {
    prop_oneof![
        1 => Just(f64::NAN),
        2 => -1e12f64..=1e12f64,
        1 => prop_oneof![
            Just(0.0),
            Just(1.0),
            Just(-1.0),
            Just(1e-300),
            Just(-1e100),
        ],
    ]
}

fn nan_matrix() -> impl Strategy<Value = Mat> {
    let dims = prop_oneof![
        1 => Just((0usize, 0usize)),
        5 => (1usize..=6, 0usize..=6),
    ];
    dims.prop_flat_map(|(r, c)| {
        proptest::collection::vec(maybe_nan(), r * c)
            .prop_map(move |data| Mat::from_row_slice(r, c, &data))
    })
}

fn budget_pair() -> impl Strategy<Value = (u64, u64)> {
    prop_oneof![
        3 => (any::<u64>(), any::<u64>()),
        1 => any::<u64>().prop_map(|b| (b, b)),
        1 => (0u64..u64::MAX).prop_map(|b| (b + 1, b)),
        1 => (1u64..=u64::MAX).prop_map(|b| (b - 1, b)),
    ]
}

#[derive(Debug, Serialize, Deserialize)]
struct NanHolder {
    #[serde(with = "transiograms_core::serde_mat")]
    mat: Mat,
    #[serde(with = "transiograms_core::serde_mat::values")]
    vals: Vec<f64>,
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Regression for commit `637296e`:
    /// "fix(core): keep expm_rate stochastic at huge lags and round-trip NaN in serde_mat".
    ///
    /// At huge lags (`1e2..=1e6` times the longest mean length), `expm_rate` must stay finite
    /// with entries in `[0, 1]`, rows summing to `1` within `1e-12`, and every row approaching
    /// the generator's stationary distribution `pi`.
    #[test]
    fn expm_rate_stays_stochastic_and_approaches_stationary_at_huge_lags(
        q in embedded_rate_matrix(),
        log_mult in 2.0f64..=6.0,
    ) {
        let k = q.k();
        let max_len = q.mean_lengths().into_iter().fold(0.0f64, f64::max);
        let h = 10f64.powf(log_mult) * max_len;
        let t = expm_rate(q.matrix(), h);
        let pi = q.stationary().expect("irreducible generator has stationary law");

        for i in 0..k {
            let row_sum: f64 = t.row(i).sum();
            prop_assert!(
                (row_sum - 1.0).abs() <= ROW_TOL,
                "row {i} summed to {row_sum} at lag {h}"
            );
            for j in 0..k {
                let v = t[(i, j)];
                prop_assert!(v.is_finite(), "non-finite entry ({i}, {j}) = {v} at lag {h}");
                prop_assert!(
                    (0.0..=1.0).contains(&v),
                    "entry ({i}, {j}) = {v} outside [0, 1] at lag {h}"
                );
                prop_assert!(
                    (v - pi[j]).abs() < 1e-6,
                    "T({h})[({i}, {j})] = {v} did not approach pi[{j}] = {}",
                    pi[j]
                );
            }
        }
    }

    /// Regression for commit `637296e`:
    /// "fix(core): keep expm_rate stochastic at huge lags and round-trip NaN in serde_mat".
    ///
    /// Serde JSON round-tripping through `serde_mat` and `serde_mat::values` must preserve exact
    /// NaN positions and finite values for arbitrary `(r, c)` matrices and `Vec<f64>` vectors.
    #[test]
    fn serde_mat_and_values_round_trip_mixed_nan_and_finite(
        mat in nan_matrix(),
        vals in proptest::collection::vec(maybe_nan(), 0..=24),
    ) {
        let orig = NanHolder { mat, vals };
        let json = serde_json::to_string(&orig).expect("serialize NanHolder");
        let back: NanHolder = serde_json::from_str(&json).expect("deserialize NanHolder");

        prop_assert_eq!(back.mat.shape(), orig.mat.shape());
        let (rows, cols) = orig.mat.shape();
        for i in 0..rows {
            for j in 0..cols {
                let a = orig.mat[(i, j)];
                let b = back.mat[(i, j)];
                if a.is_nan() {
                    prop_assert!(b.is_nan(), "expected NaN at ({i}, {j}), got {b}");
                } else {
                    prop_assert_eq!(b.to_bits(), a.to_bits());
                }
            }
        }

        prop_assert_eq!(back.vals.len(), orig.vals.len());
        for (idx, (&a, &b)) in orig.vals.iter().zip(&back.vals).enumerate() {
            if a.is_nan() {
                prop_assert!(b.is_nan(), "expected NaN at index {idx}, got {b}");
            } else {
                prop_assert_eq!(b.to_bits(), a.to_bits());
            }
        }
    }

    /// Regression for commits `ae18d98`, `b120cc8`, and `922b931`:
    /// "fix(core): budget memory from process limits / cgroup v2 / Windows & macOS".
    ///
    /// `memory::available_bytes()` reports a positive byte budget on Linux, Windows, and macOS;
    /// `memory::check(needed, Some(budget), ...)` accepts iff `needed <= budget`; and
    /// `memory::check_opt(None, Some(budget), ...)` always returns `Err(Error::InvalidInput(_))`.
    #[test]
    fn memory_budget_check_and_available_bytes((needed, budget) in budget_pair()) {
        #[cfg(any(target_os = "linux", windows, target_os = "macos"))]
        {
            let avail = memory::available_bytes();
            prop_assert!(
                matches!(avail, Some(b) if b > 0),
                "expected Some(b > 0) on supported OS, got {avail:?}"
            );
        }

        let res = memory::check(needed, Some(budget), "prop");
        if needed <= budget {
            prop_assert!(res.is_ok(), "expected Ok for needed={needed} <= budget={budget}");
        } else {
            prop_assert!(
                matches!(res, Err(Error::InvalidInput(_))),
                "expected InvalidInput for needed={needed} > budget={budget}, got {res:?}"
            );
        }

        let opt_res = memory::check_opt(Some(needed), Some(budget), "prop");
        prop_assert_eq!(opt_res.is_ok(), needed <= budget);

        let overflow_res = memory::check_opt(None, Some(budget), "prop");
        prop_assert!(
            matches!(overflow_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for None byte count, got {overflow_res:?}"
        );
    }
}
