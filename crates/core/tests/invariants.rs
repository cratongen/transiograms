//! Property-based mathematical invariants and adversarial counterexample regressions for
//! `transiograms-core`.

use proptest::prelude::*;
use transiograms_core::numerics::{
    expm_rate, fundamental_matrix, gth_stationary, log_add, logm_stochastic, logsumexp,
};
use transiograms_core::special::chi2_sf;
use transiograms_core::{
    Code, Direction, Error, Grid, Mat, ROW_TOL, RateMatrix, SequenceSet, Stream, TransitionMatrix,
};

fn irreducible_rate_matrix() -> impl Strategy<Value = RateMatrix> {
    (2usize..=5).prop_flat_map(|k| {
        (
            proptest::collection::vec(0.2f64..=2.0, k * k),
            proptest::collection::vec(0.3f64..=15.0, k),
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

fn random_grid() -> impl Strategy<Value = Grid> {
    (
        proptest::array::uniform3(-1000.0f64..=1000.0),
        proptest::array::uniform3(0.1f64..=50.0),
        proptest::array::uniform3(1usize..=6),
    )
        .prop_map(|(origin, size, count)| Grid::new(origin, size, count).expect("valid grid"))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// INV-CORE-1 (Semigroup & Stochasticity):
    /// `T(0) = I`, `T(h) >= 0`, `T(h) 1 = 1`, and `T(h1 + h2) = T(h1) T(h2)` within `1e-11`.
    #[test]
    fn inv_core_1_semigroup_and_stochasticity(
        q in irreducible_rate_matrix(),
        h1 in 0.0f64..=15.0,
        h2 in 0.0f64..=15.0,
    ) {
        let k = q.k();
        let t0 = expm_rate(q.matrix(), 0.0);
        let id = Mat::identity(k, k);
        let err0 = (&t0 - &id).amax();
        prop_assert!(err0 <= 1e-15, "T(0) != I: max diff {}", err0);

        let t1 = expm_rate(q.matrix(), h1);
        let t2 = expm_rate(q.matrix(), h2);
        let t12 = expm_rate(q.matrix(), h1 + h2);

        for (label, m) in [("T(h1)", &t1), ("T(h2)", &t2), ("T(h1+h2)", &t12)] {
            for i in 0..k {
                let row_sum: f64 = m.row(i).sum();
                prop_assert!(
                    (row_sum - 1.0).abs() <= ROW_TOL,
                    "{} row {} sum {} deviates from 1",
                    label,
                    i,
                    row_sum
                );
                for j in 0..k {
                    let v = m[(i, j)];
                    prop_assert!(
                        v.is_finite() && (0.0..=(1.0 + 1e-15)).contains(&v),
                        "{} entry ({}, {}) = {} outside [0, 1]",
                        label,
                        i,
                        j,
                        v
                    );
                }
            }
        }

        let prod = &t1 * &t2;
        let ck_err = (&t12 - &prod).amax();
        prop_assert!(
            ck_err <= 1e-11,
            "Chapman-Kolmogorov error {} for h1={}, h2={}",
            ck_err,
            h1,
            h2
        );
    }

    /// INV-CORE-2 (Stationarity & Reversibility):
    /// GTH stationary `pi > 0`, `sum pi = 1`, `pi^T Q = 0`, `pi^T T(h) = pi^T`,
    /// `Q* = Q.reversed(&pi)` is a valid generator with `pi^T Q* = 0`, `Q*.reversed(&pi) == Q`,
    /// and `exp(Q* h) = D^-1 T(h)^T D`.
    #[test]
    fn inv_core_2_stationarity_and_reversibility(
        q in irreducible_rate_matrix(),
        h in 0.0f64..=15.0,
    ) {
        let k = q.k();
        let qm = q.matrix();
        let scale = qm.amax();
        let pi = gth_stationary(qm).expect("irreducible generator has stationary law");

        prop_assert_eq!(pi.len(), k, "stationary length {} != {}", pi.len(), k);
        let pi_sum: f64 = pi.iter().sum();
        prop_assert!(
            (pi_sum - 1.0).abs() <= 1e-12,
            "stationary sum {} != 1",
            pi_sum
        );
        for (i, &p) in pi.iter().enumerate() {
            prop_assert!(
                p > 0.0 && p.is_finite(),
                "stationary entry {} = {} must be positive",
                i,
                p
            );
        }

        for j in 0..k {
            let col_bal: f64 = (0..k).map(|i| pi[i] * qm[(i, j)]).sum();
            prop_assert!(
                col_bal.abs() <= 1e-11 * scale,
                "pi^T Q col {} = {} (scale {})",
                j,
                col_bal,
                scale
            );
        }

        let t = q.transition(h);
        for j in 0..k {
            let pi_t: f64 = (0..k).map(|i| pi[i] * t.matrix()[(i, j)]).sum();
            prop_assert!(
                (pi_t - pi[j]).abs() <= 1e-11,
                "pi^T T(h)[{}] = {} vs pi = {}",
                j,
                pi_t,
                pi[j]
            );
        }

        let q_rev = q.reversed(&pi);
        prop_assert!(q_rev.validate().is_ok(), "reversed generator must be valid");
        let rev_scale = q_rev.matrix().amax();
        for j in 0..k {
            let col_bal: f64 = (0..k).map(|i| pi[i] * q_rev.matrix()[(i, j)]).sum();
            prop_assert!(
                col_bal.abs() <= 1e-11 * rev_scale,
                "pi^T Q* col {} = {}",
                j,
                col_bal
            );
        }

        let q_rev_rev = q_rev.reversed(&pi);
        let inv_err = (q_rev_rev.matrix() - qm).amax();
        prop_assert!(
            inv_err <= 1e-11 * scale,
            "double reversal error {} (scale {})",
            inv_err,
            scale
        );

        let t_rev = q_rev.transition(h);
        for i in 0..k {
            for j in 0..k {
                let expected = pi[j] * t.matrix()[(j, i)] / pi[i];
                let diff = (t_rev.matrix()[(i, j)] - expected).abs();
                prop_assert!(
                    diff <= 1e-11,
                    "T*(h)[{}, {}] = {} vs D^-1 T(h)^T D = {}",
                    i,
                    j,
                    t_rev.matrix()[(i, j)],
                    expected
                );
            }
        }
    }

    /// INV-CORE-3 (Liouville / Closeness Determinant Identity):
    /// `det(exp(Q h)) = exp(h * tr(Q))` within relative tolerance `1e-10`.
    #[test]
    fn inv_core_3_liouville_determinant_identity(
        q in irreducible_rate_matrix(),
        u in 0.0f64..=8.0,
    ) {
        let tr = q.matrix().trace();
        let h = u / -tr;
        let t = expm_rate(q.matrix(), h);
        let det = t.determinant();
        let expected = (h * tr).exp();
        let rel_err = (det - expected).abs() / expected;
        prop_assert!(
            rel_err <= 1e-10,
            "Liouville identity rel err {}: det={}, expected={}",
            rel_err,
            det,
            expected
        );
    }

    /// INV-CORE-4 (Log-Exponential Inverse & Fundamental Matrix):
    /// For small `h`, `logm_stochastic(exp(Q h)) / h == Q`, and `Z = (I - P + 1 pi^T)^-1`
    /// satisfies `Z 1 = 1` and `pi^T Z = pi^T`.
    #[test]
    fn inv_core_4_log_exp_inverse_and_fundamental_matrix(
        q in irreducible_rate_matrix(),
        mu_h in 0.05f64..=0.6,
    ) {
        let k = q.k();
        let qm = q.matrix();
        let mu = (0..k).map(|i| qm[(i, i)].abs()).fold(0.0f64, f64::max);
        let h = mu_h / mu;
        let p = expm_rate(qm, h);

        let log_p = logm_stochastic(&p).expect("small-lag exp(Q h) has principal logarithm");
        let q_rec = log_p / h;
        let log_err = (&q_rec - qm).amax();
        prop_assert!(
            log_err <= 1e-10 * qm.amax(),
            "logm(exp(Q h))/h error {} (scale {})",
            log_err,
            qm.amax()
        );

        let pi = gth_stationary(qm).expect("irreducible generator has stationary law");
        let z = fundamental_matrix(&p, &pi).expect("irreducible P has fundamental matrix");
        for i in 0..k {
            let row_sum: f64 = z.row(i).sum();
            prop_assert!(
                (row_sum - 1.0).abs() <= 1e-10,
                "Z 1 row {} = {}, expected 1",
                i,
                row_sum
            );
        }
        for j in 0..k {
            let col_val: f64 = (0..k).map(|i| pi[i] * z[(i, j)]).sum();
            prop_assert!(
                (col_val - pi[j]).abs() <= 1e-10,
                "pi^T Z col {} = {}, expected {}",
                j,
                col_val,
                pi[j]
            );
        }
        let a = Mat::from_fn(k, k, |i, j| usize::from(i == j) as f64 - p[(i, j)] + pi[j]);
        let inv_err = (&a * &z - Mat::identity(k, k)).amax();
        prop_assert!(
            inv_err <= 1e-10,
            "(I - P + 1 pi^T) Z != I, max diff {}",
            inv_err
        );
    }

    /// INV-CORE-5 (Grid Bijection & Snap):
    /// `grid.index(grid.ijk(i)) == i`, `grid.locate(grid.centroid(i)) == Some(i)`, and snapping
    /// every centroid returns each cell with zero conflicts and zero outside points.
    #[test]
    fn inv_core_5_grid_bijection_and_snap(grid in random_grid()) {
        let n = grid.n_cells();
        let mut coords = Vec::with_capacity(n);
        let mut codes = Vec::with_capacity(n);

        for i in 0..n {
            let ijk = grid.ijk(i);
            prop_assert_eq!(grid.index(ijk), i, "index(ijk({})) != {}", i, i);
            let c = grid.centroid(i);
            prop_assert_eq!(
                grid.locate(c),
                Some(i),
                "locate(centroid({})) != Some({})",
                i,
                i
            );
            coords.push(c);
            codes.push((i % 3) as Code);
        }

        let snapped = grid.snap(&coords, &codes, None).expect("snap centroids");
        prop_assert_eq!(snapped.conflicts, 0, "unexpected conflicts {}", snapped.conflicts);
        prop_assert_eq!(snapped.outside, 0, "unexpected outside {}", snapped.outside);
        prop_assert_eq!(snapped.cells.len(), n, "snapped count {} != {}", snapped.cells.len(), n);
        for i in 0..n {
            prop_assert_eq!(snapped.cells[i], i, "snapped cell {} != {}", snapped.cells[i], i);
            prop_assert_eq!(snapped.codes[i], codes[i], "snapped code mismatch at {}", i);
        }
    }

    /// CE-1 (Property): `expm_rate(Q, +inf) == 1 pi^T` and `expm_rate(Q, NaN)` is all-NaN.
    #[test]
    fn ce_1_expm_rate_infinity_and_nan_prop(q in irreducible_rate_matrix()) {
        let k = q.k();
        let pi = q.stationary().expect("irreducible generator has stationary law");
        let t_inf = expm_rate(q.matrix(), f64::INFINITY);
        for i in 0..k {
            for j in 0..k {
                prop_assert!(
                    (t_inf[(i, j)] - pi[j]).abs() <= 1e-12,
                    "expm_rate(Q, +inf)[{}, {}] = {} vs pi = {}",
                    i,
                    j,
                    t_inf[(i, j)],
                    pi[j]
                );
            }
        }
        let t_nan = expm_rate(q.matrix(), f64::NAN);
        for i in 0..k {
            for j in 0..k {
                prop_assert!(
                    t_nan[(i, j)].is_nan(),
                    "expm_rate(Q, NaN)[{}, {}] = {} was not NaN",
                    i,
                    j,
                    t_nan[(i, j)]
                );
            }
        }
    }

    /// CE-3 (Property): `chi2_sf(x, df)` returns NaN for any `df <= 0`, NaN/inf `df`, or NaN `x`,
    /// even when `x <= 0`.
    #[test]
    fn ce_3_chi2_sf_invalid_df_or_nan_x_prop(
        x in -100.0f64..=100.0,
        nonpos_df in -100.0f64..=0.0,
    ) {
        prop_assert!(
            chi2_sf(x, nonpos_df).is_nan(),
            "chi2_sf({}, {}) should be NaN",
            x,
            nonpos_df
        );
        prop_assert!(
            chi2_sf(x, f64::NAN).is_nan(),
            "chi2_sf({}, NaN) should be NaN",
            x
        );
        prop_assert!(
            chi2_sf(x, f64::INFINITY).is_nan(),
            "chi2_sf({}, +inf) should be NaN",
            x
        );
        let pos_df = nonpos_df.abs() + 1.0;
        prop_assert!(
            chi2_sf(f64::NAN, pos_df).is_nan(),
            "chi2_sf(NaN, {}) should be NaN",
            pos_df
        );
    }
}

/// CE-1: `expm_rate(Q, +inf)` terminates immediately with `1 pi^T`, and NaN inputs return all-NaN.
#[test]
fn ce_1_expm_rate_infinity_and_nan() {
    let q = Mat::from_row_slice(
        3,
        3,
        &[-0.25, 0.15, 0.10, 0.35, -0.5, 0.15, 0.1, 0.375, -0.475],
    );
    let pi = gth_stationary(&q).expect("stationary");
    let t_inf = expm_rate(&q, f64::INFINITY);
    for i in 0..3 {
        for j in 0..3 {
            assert!((t_inf[(i, j)] - pi[j]).abs() <= 1e-12);
        }
    }
    let t_nan = expm_rate(&q, f64::NAN);
    assert!(t_nan.iter().all(|v| v.is_nan()));

    let mut q_nan = q.clone();
    q_nan[(0, 1)] = f64::NAN;
    assert!(expm_rate(&q_nan, 1.0).iter().all(|v| v.is_nan()));
}

/// CE-2: `log_add` and `logsumexp` never swallow NaN when combined with +/-inf.
#[test]
fn ce_2_log_add_and_logsumexp_do_not_swallow_nan() {
    assert!(log_add(f64::NAN, f64::INFINITY).is_nan());
    assert!(log_add(f64::NAN, f64::NEG_INFINITY).is_nan());
    assert!(log_add(f64::INFINITY, f64::NAN).is_nan());
    assert!(log_add(f64::NEG_INFINITY, f64::NAN).is_nan());
    assert!(log_add(f64::NAN, 0.0).is_nan());

    assert!(logsumexp(&[f64::NAN]).is_nan());
    assert!(logsumexp(&[f64::NAN, f64::NEG_INFINITY]).is_nan());
    assert!(logsumexp(&[f64::NAN, f64::INFINITY]).is_nan());
    assert!(logsumexp(&[f64::INFINITY, f64::NAN]).is_nan());
    assert!(logsumexp(&[f64::NEG_INFINITY, f64::NAN]).is_nan());
}

/// CE-3: `chi2_sf` returns NaN for invalid `df` or NaN `x`, even when `x <= 0`.
#[test]
fn ce_3_chi2_sf_nan_and_nonpositive_df() {
    assert!(chi2_sf(0.0, 0.0).is_nan());
    assert!(chi2_sf(-1.0, 0.0).is_nan());
    assert!(chi2_sf(-5.0, -2.0).is_nan());
    assert!(chi2_sf(0.0, f64::NAN).is_nan());
    assert!(chi2_sf(-1.0, f64::NAN).is_nan());
    assert!(chi2_sf(-1.0, f64::INFINITY).is_nan());
    assert!(chi2_sf(f64::NAN, 2.0).is_nan());
    assert!(chi2_sf(f64::NAN, -1.0).is_nan());
}

/// CE-4: `Stream::categorical` panics on negative weights.
#[test]
#[should_panic]
fn ce_4_stream_categorical_panics_on_negative_weights() {
    let mut s = Stream::new(42, &[]);
    let _ = s.categorical(&[1.0, -0.25, 2.0]);
}

/// CE-4 (NaN): `Stream::categorical` also panics on NaN weights.
#[test]
#[should_panic]
fn ce_4_stream_categorical_panics_on_nan_weights() {
    let mut s = Stream::new(42, &[]);
    let _ = s.categorical(&[f64::NAN, 1.0]);
}

/// CE-5: `SequenceSet::regular` terminates immediately when `start = 1e16` and `step = 1e-3`,
/// and rejects huge sample counts via the memory budget.
#[test]
fn ce_5_sequence_regular_huge_start_and_memory_budget() {
    let hole = vec!["h0".to_string()];

    // Precision-loss domain: `start + step == start` in f64; must terminate instead of looping.
    let seq_precision = SequenceSet::from_intervals(&hole, &[1e16], &[1e16 + 4.0], &[0], 2)
        .expect("valid interval");
    let sampled = seq_precision
        .regular(Direction::Down, 1e-3, 1e-6)
        .expect("finite sample count terminates cleanly");
    assert_eq!(sampled.len(), 1);
    assert!(sampled[0].iter().all(|&c| c == 0));

    // Huge sample count within u64::MAX must be rejected by the memory budget.
    let seq_huge =
        SequenceSet::from_intervals(&hole, &[0.0], &[1e15], &[0], 2).expect("valid huge interval");
    let err = seq_huge.regular(Direction::Down, 1e-3, 1e-6).unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)), "got {err:?}");

    // Sample count exceeding u64::MAX must also be rejected cleanly.
    let seq_overflow = SequenceSet::from_intervals(&hole, &[1e16], &[2e16], &[0], 2)
        .expect("valid overflow interval");
    let err_overflow = seq_overflow
        .regular(Direction::Down, 1e-3, 1e-6)
        .unwrap_err();
    assert!(
        matches!(err_overflow, Error::InvalidInput(_)),
        "got {err_overflow:?}"
    );
}

/// CE-6 & CE-7: Single-category `RateMatrix([[0.0]])` has infinite mean length, stochastic
/// `[[1.0]]` embedded matrix, and `is_reversible` returns `false` without panicking on short `p`.
#[test]
fn ce_6_ce_7_single_category_rate_matrix_and_short_p() {
    let q = RateMatrix::new(Mat::zeros(1, 1)).expect("valid 1x1 generator");

    let lengths = q.mean_lengths();
    assert_eq!(lengths.len(), 1);
    assert!(lengths[0].is_infinite() && lengths[0].is_sign_positive());

    let embedded = q.embedded();
    assert_eq!(embedded.k(), 1);
    assert!((embedded.matrix()[(0, 0)] - 1.0).abs() <= 1e-15);
    assert!(TransitionMatrix::new(embedded.matrix().clone()).is_ok());

    assert!(!q.is_reversible(&[], 1e-12));
    assert!(!q.is_reversible(&[0.5, 0.5], 1e-12));
    assert!(!q.is_reversible(&[f64::NAN], 1e-12));
    assert!(!q.is_reversible(&[1.0], -1.0));
    assert!(q.is_reversible(&[1.0], 1e-12));
}
