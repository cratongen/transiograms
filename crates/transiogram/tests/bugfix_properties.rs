//! Property-based regression tests generalizing historical bug fixes in `transiograms-transiogram`.

use std::collections::HashSet;

use proptest::prelude::*;
use transiograms_core::numerics::nelder_mead;
use transiograms_core::{Direction, Error, Grid, Mat, SequenceSet};
use transiograms_transiogram::{
    Experimental, Model1D, PairFilter, PairSpec, TransitionModel, downhole, experimental, on_grid,
};

fn quadratic_problem() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, Vec<f64>, f64, usize)> {
    (1usize..=5).prop_flat_map(|dim| {
        (
            proptest::collection::vec(0.5f64..=10.0, dim),
            proptest::collection::vec(-10.0f64..=10.0, dim),
            proptest::collection::vec(4.0f64..=20.0, dim),
            0.1f64..=0.5,
            1usize..=5,
        )
    })
}

fn unconvergeable_experimental() -> impl Strategy<Value = (Experimental, usize)> {
    (2usize..=4, 1usize..=4).prop_flat_map(|(k, n_lags)| {
        (
            0.5f64..=5.0,
            100.0f64..=500.0,
            proptest::collection::vec(1.0f64..=10.0, k - 1),
            proptest::collection::vec(0.85f64..=0.98, k - 1),
        )
            .prop_map(move |(lag_step, tail0, other_tails, diag_other)| {
                let lags: Vec<f64> = (1..=n_lags).map(|l| l as f64 * lag_step).collect();
                let mut tails = Vec::with_capacity(k);
                tails.push(tail0);
                tails.extend(other_tails);

                // Column 0 is identically zero (singular => no real matrix logarithm) while
                // category 0 has phi_0 >> sum_{j != 0} phi_j (no max-entropy fallback), so
                // `Model1D::fit_markov` cannot converge to a valid Markov generator.
                let mut t = Mat::zeros(k, k);
                t[(0, 1)] = 1.0;
                if k == 2 {
                    t[(1, 1)] = 1.0;
                } else {
                    for i in 1..k {
                        let d = diag_other[i - 1];
                        let other = if i == 1 { 2 } else { 1 };
                        t[(i, i)] = d;
                        t[(i, other)] = 1.0 - d;
                    }
                }
                let counts_mat = Mat::from_fn(k, k, |i, j| t[(i, j)] * tails[i]);
                let exp = Experimental {
                    mean_lags: lags.clone(),
                    lags,
                    counts: vec![counts_mat; n_lags],
                    probabilities: vec![t; n_lags],
                    tail_totals: vec![tails; n_lags],
                    directed: true,
                };
                (exp, k)
            })
    })
}

fn anisotropic_transition_model() -> impl Strategy<Value = TransitionModel> {
    (2usize..=3).prop_flat_map(|k| {
        let rotation = (0.0f64..=360.0, -90.0f64..=90.0, -180.0f64..=180.0);
        let scales = proptest::array::uniform3(0.15f64..=2.0);
        if k == 2 {
            (0.2f64..=0.8, scales, rotation)
                .prop_map(|(p0, scales, (az, dip, rake))| {
                    let p = [p0, 1.0 - p0];
                    let ls: [[f64; 2]; 3] =
                        std::array::from_fn(|v| [p[0] / scales[v], p[1] / scales[v]]);
                    TransitionModel::from_geology(
                        &p,
                        [&ls[0], &ls[1], &ls[2]],
                        [None, None, None],
                        1,
                        [az, dip, rake],
                    )
                    .expect("valid 2-state anisotropic model")
                })
                .boxed()
        } else {
            (
                proptest::array::uniform3(0.5f64..=1.5),
                proptest::array::uniform3(proptest::array::uniform3(0.2f64..=0.35)),
                scales,
                rotation,
            )
                .prop_map(|(w, phis, scales, (az, dip, rake))| {
                    let wsum: f64 = w.iter().sum();
                    let p: [f64; 3] = std::array::from_fn(|i| w[i] / wsum);
                    let ls: [[f64; 3]; 3] = std::array::from_fn(|v| {
                        std::array::from_fn(|i| p[i] / (scales[v] * phis[v][i]))
                    });
                    TransitionModel::from_geology(
                        &p,
                        [&ls[0], &ls[1], &ls[2]],
                        [None, None, None],
                        2,
                        [az, dip, rake],
                    )
                    .expect("valid 3-state anisotropic model")
                })
                .boxed()
        }
    })
}

fn small_grid() -> impl Strategy<Value = Grid> {
    (
        3usize..6,
        3usize..6,
        1usize..4,
        proptest::array::uniform3(0.5f64..=3.0),
    )
        .prop_map(|(nx, ny, nz, size)| {
            Grid::new([0.0; 3], size, [nx, ny, nz]).expect("valid small grid")
        })
}

fn pair_spec(n_lags: usize) -> PairSpec {
    PairSpec {
        direction: None,
        lag: 1.0,
        n_lags,
        lag_tolerance: 0.5,
        angle_tolerance: 22.5,
        bandwidth: f64::INFINITY,
        vertical_bandwidth: f64::INFINITY,
        directed: true,
        pairs: PairFilter::All,
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Regression for commit `be97e29`:
    /// "fix(transiogram): raise ConvergenceError when the Markov fit does not converge".
    ///
    /// For non-constant quadratic objectives with tight tolerance (`1e-12`) and a tiny evaluation
    /// budget (`1..=5`), `nelder_mead` must report `converged == false`.
    #[test]
    fn nelder_mead_reports_non_convergence_for_tiny_budget(
        (coeffs, center, offset, step, max_eval) in quadratic_problem(),
    ) {
        let x0: Vec<f64> = center.iter().zip(&offset).map(|(c, d)| c + d).collect();
        let objective = |x: &[f64]| -> f64 {
            x.iter()
                .zip(&center)
                .zip(&coeffs)
                .map(|((xi, ci), ai)| ai * (xi - ci).powi(2))
                .sum()
        };
        let (_, _, converged) = nelder_mead(objective, &x0, step, 1e-12, max_eval);
        prop_assert!(
            !converged,
            "expected converged == false for max_eval = {max_eval}"
        );
    }

    /// Regression for commit `be97e29`:
    /// "fix(transiogram): raise ConvergenceError when the Markov fit does not converge".
    ///
    /// When a multi-category experimental transiogram cannot be fitted to a Markov generator,
    /// `Model1D::fit_markov` must return `Err(Error::Convergence(_))` instead of silently
    /// returning an unconverged model.
    #[test]
    fn fit_markov_returns_convergence_error_when_unconvergeable(
        (exp, k) in unconvergeable_experimental(),
    ) {
        let res = Model1D::fit_markov(&exp, None, k - 1, None);
        prop_assert!(
            matches!(res, Err(Error::Convergence(_))),
            "expected Convergence error for k={k}, got {res:?}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Regression for commit `ca8c203`:
    /// "fix(transiogram): bound the table search and cost it before allocating".
    ///
    /// The ellipsoid-bounded `TransitionModel::table` search must contain every non-zero grid
    /// offset whose `model.closeness(grid.lag(d)) >= closeness_limit` (verified against a
    /// brute-force scan over all non-zero grid offsets).
    #[test]
    fn table_contains_every_offset_above_closeness_limit(
        model in anisotropic_transition_model(),
        grid in small_grid(),
        closeness_limit in 0.15f64..=0.5,
    ) {
        let table = model
            .table(&grid, closeness_limit, None)
            .expect("small table fits in memory");
        let found: HashSet<[i64; 3]> = table.offsets.iter().copied().collect();

        prop_assert_eq!(found.len(), table.offsets.len(), "duplicate table offsets");
        prop_assert!(!found.contains(&[0, 0, 0]), "zero offset must be excluded");
        prop_assert!(
            table.closeness.windows(2).all(|w| w[0] >= w[1]),
            "table must be sorted by closeness descending"
        );

        let ex = grid.count[0] as i64 - 1;
        let ey = grid.count[1] as i64 - 1;
        let ez = grid.count[2] as i64 - 1;
        for dz in -ez..=ez {
            for dy in -ey..=ey {
                for dx in -ex..=ex {
                    let d = [dx, dy, dz];
                    if d == [0, 0, 0] {
                        continue;
                    }
                    let c = model.closeness(grid.lag(d));
                    let positive_half =
                        dz > 0 || (dz == 0 && dy > 0) || (dz == 0 && dy == 0 && dx > 0);
                    if positive_half {
                        prop_assert_eq!(
                            found.contains(&d),
                            c >= closeness_limit,
                            "offset {:?} closeness {} vs limit {}",
                            d,
                            c,
                            closeness_limit
                        );
                        prop_assert_eq!(
                            found.contains(&d),
                            found.contains(&d.map(|v| -v)),
                            "table must include both +d and -d for {:?}",
                            d
                        );
                    } else if c >= closeness_limit + 1e-12 {
                        prop_assert!(
                            found.contains(&d),
                            "offset {d:?} with closeness {c} >= {closeness_limit} missing"
                        );
                    } else if c < closeness_limit - 1e-12 {
                        prop_assert!(
                            !found.contains(&d),
                            "offset {d:?} with closeness {c} < {closeness_limit} unexpectedly kept"
                        );
                    }
                }
            }
        }
    }

    /// Regression for commit `ca8c203`:
    /// "fix(transiogram): bound the table search and cost it before allocating".
    ///
    /// Absurd `n_lags`, absurd category counts `k`, and tiny explicit memory budgets must be
    /// rejected with `Err(Error::InvalidInput(_))` before allocating in `experimental`,
    /// `downhole`, `on_grid`, and `TransitionModel::table`.
    #[test]
    fn estimators_and_table_reject_absurd_sizes_and_tiny_budgets_before_allocating(
        model in anisotropic_transition_model(),
        absurd_n_lags in (1usize << 36)..(1usize << 40),
        absurd_k in 1_000_000usize..10_000_000,
        tiny_budget in 1u64..=100,
    ) {
        let coords = [[0.0; 3], [1.0, 0.0, 0.0]];
        let codes = [0, 1];

        let exp_lags = experimental(&coords, &codes, None, 2, &pair_spec(absurd_n_lags));
        prop_assert!(
            matches!(exp_lags, Err(Error::InvalidInput(_))),
            "expected InvalidInput for experimental n_lags={absurd_n_lags}, got {exp_lags:?}"
        );

        let exp_k = experimental(&coords, &codes, None, absurd_k, &pair_spec(1));
        prop_assert!(
            matches!(exp_k, Err(Error::InvalidInput(_))),
            "expected InvalidInput for experimental k={absurd_k}, got {exp_k:?}"
        );

        let seqs = SequenceSet::from_regular(&[vec![0, 1]], absurd_k).expect("metadata-only seqs");
        let dh_k = downhole(&seqs, Direction::Up, &[1.0], 0.0);
        prop_assert!(
            matches!(dh_k, Err(Error::InvalidInput(_))),
            "expected InvalidInput for downhole k={absurd_k}, got {dh_k:?}"
        );

        let tiny_grid = Grid::new([0.0; 3], [1.0; 3], [2, 1, 1]).expect("valid tiny grid");
        let grid_lags = on_grid(&codes, &tiny_grid, None, [1, 0, 0], absurd_n_lags, 2);
        prop_assert!(
            matches!(grid_lags, Err(Error::InvalidInput(_))),
            "expected InvalidInput for on_grid n_lags={absurd_n_lags}, got {grid_lags:?}"
        );

        let grid_k = on_grid(&codes, &tiny_grid, None, [1, 0, 0], 1, absurd_k);
        prop_assert!(
            matches!(grid_k, Err(Error::InvalidInput(_))),
            "expected InvalidInput for on_grid k={absurd_k}, got {grid_k:?}"
        );

        let table_grid = Grid::new([0.0; 3], [1.0; 3], [3, 3, 2]).expect("valid table grid");
        let table_res = model.table(&table_grid, 0.25, Some(tiny_budget));
        prop_assert!(
            matches!(table_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for table budget={tiny_budget}, got {table_res:?}"
        );
    }
}
