//! Property-based regression tests generalizing historical bug fixes in `transiograms-chain`.

use proptest::prelude::*;
use transiograms_chain::{
    FitOptions, Hard, Kind, MarkovChain, Method, Start, Target, order_test, select_order, sojourn,
};
use transiograms_core::{Code, Direction, Error, Mat, RateMatrix, SequenceSet, TransitionMatrix};

fn matrix_with_deterministic_row() -> impl Strategy<Value = (Mat, Vec<bool>, bool)> {
    (2usize..=6).prop_flat_map(|k| {
        (
            0..k,
            proptest::collection::vec(any::<bool>(), k),
            proptest::collection::vec(0.1f64..=1.0, k * k),
            any::<bool>(),
        )
            .prop_map(move |(forced_det, mut is_det, weights, embedded_mode)| {
                is_det[forced_det] = true;
                let mut p = Mat::zeros(k, k);
                for i in 0..k {
                    if is_det[i] {
                        p[(i, (i + 1) % k)] = 1.0;
                        continue;
                    }
                    let mut sum = 0.0;
                    for j in 0..k {
                        if embedded_mode && i == j {
                            continue;
                        }
                        let w = weights[i * k + j];
                        p[(i, j)] = w;
                        sum += w;
                    }
                    for j in 0..k {
                        if !(embedded_mode && i == j) {
                            p[(i, j)] /= sum;
                        }
                    }
                }
                (p, is_det, embedded_mode)
            })
    })
}

fn irreducible_rate_matrix() -> impl Strategy<Value = RateMatrix> {
    (2usize..=4).prop_flat_map(|k| {
        (
            proptest::collection::vec(0.2f64..=1.0, k * k),
            proptest::collection::vec(0.5f64..=10.0, k),
        )
            .prop_map(move |(weights, lengths)| {
                let mut p = Mat::zeros(k, k);
                for i in 0..k {
                    let mut sum = 0.0;
                    for j in 0..k {
                        if i != j {
                            let w = weights[i * k + j];
                            p[(i, j)] = w;
                            sum += w;
                        }
                    }
                    for j in 0..k {
                        if i != j {
                            p[(i, j)] /= sum;
                        }
                    }
                }
                let embedded = TransitionMatrix::new(p).expect("valid embedded matrix");
                RateMatrix::from_embedded(&embedded, &lengths).expect("valid generator")
            })
    })
}

fn small_regular_sequence() -> impl Strategy<Value = (SequenceSet, usize, usize)> {
    (2usize..=4, 5usize..=30).prop_flat_map(|(k, len)| {
        proptest::collection::vec(0..k as Code, len).prop_map(move |codes| {
            let seqs = SequenceSet::from_regular(&[codes], k).expect("valid regular sequence");
            (seqs, k, len)
        })
    })
}

fn sojourn_dataset() -> impl Strategy<Value = (SequenceSet, Code)> {
    (2usize..=3, 3usize..=6).prop_flat_map(|(k, cycles)| {
        (
            proptest::collection::vec(0.1f64..=20.0, k * cycles),
            0..k as Code,
        )
            .prop_map(move |(thicknesses, target_code)| {
                let n = thicknesses.len();
                let holes = vec!["h0".to_string(); n];
                let mut from = Vec::with_capacity(n);
                let mut to = Vec::with_capacity(n);
                let mut codes = Vec::with_capacity(n);
                let mut depth = 0.0;
                for (idx, dt) in thicknesses.into_iter().enumerate() {
                    from.push(depth);
                    depth += dt;
                    to.push(depth);
                    codes.push((idx % k) as Code);
                }
                let seqs = SequenceSet::from_intervals(&holes, &from, &to, &codes, k)
                    .expect("valid interval sequence");
                (seqs, target_code)
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Regression for commit `8b7b03f`:
    /// "fix(chain): report a certain row's entropy as +0.0, not -0.0".
    ///
    /// For transition matrices with at least one deterministic row (`1.0` in one column, `0.0`
    /// elsewhere), every entry of `Entropy` (`post`, `pre`, `post_normalized`, `pre_normalized`,
    /// `chain`) must be finite, non-negative, and never `-0.0`.
    #[test]
    fn deterministic_rows_report_positive_zero_entropy(
        (p, is_det, embedded_mode) in matrix_with_deterministic_row(),
    ) {
        let tm = TransitionMatrix::new(p).expect("valid transition matrix");
        let kind = if embedded_mode {
            Kind::Embedded
        } else {
            Kind::Fixed { step: 1.0 }
        };
        let chain = MarkovChain::from_transition(tm, kind, None, Direction::Up)
            .expect("irreducible chain");
        let ent = chain.entropy().expect("entropy succeeds");

        for &v in ent
            .post
            .iter()
            .chain(&ent.pre)
            .chain(&ent.post_normalized)
            .chain(&ent.pre_normalized)
            .chain(std::iter::once(&ent.chain))
        {
            prop_assert!(v.is_finite(), "expected finite entropy, got {v}");
            prop_assert!(v >= 0.0, "expected entropy >= 0.0, got {v}");
            prop_assert!(
                !(v == 0.0 && v.is_sign_negative()),
                "entropy reported -0.0 instead of +0.0"
            );
        }

        for (i, &det) in is_det.iter().enumerate() {
            if det {
                prop_assert!(
                    ent.post[i] == 0.0 && !ent.post[i].is_sign_negative(),
                    "deterministic row {i} had post entropy {}",
                    ent.post[i]
                );
                prop_assert!(
                    ent.post_normalized[i] == 0.0 && !ent.post_normalized[i].is_sign_negative(),
                    "deterministic row {i} had post_normalized entropy {}",
                    ent.post_normalized[i]
                );
            }
        }
    }

    /// Regression for commits `ae2d276` and `9b55f1f`:
    /// "fix(chain): validate order, simulation and bridge sizes before allocating" and
    /// "fix(chain): reject order tests beyond the data and bound bootstrap memory".
    ///
    /// When `k^order > n_transitions` (or `order` is huge), fixed `order_test` must reject with
    /// `Err(Error::InvalidInput(_))` before allocating; likewise for `select_order` with huge
    /// `max_order`.
    #[test]
    fn order_tests_reject_orders_beyond_data_before_allocating(
        (seqs, k, len) in small_regular_sequence(),
        extra_order in 0usize..=180,
        huge_max_order in 40usize..=200,
        use_pearson in any::<bool>(),
    ) {
        let min_beyond = (1usize..=64)
            .find(|&o| {
                k.checked_pow(o as u32)
                    .is_none_or(|h| h > len.saturating_sub(o))
            })
            .expect("k >= 2 exceeds len <= 30 well before order 64");
        let order = min_beyond + extra_order;
        let opts = FitOptions {
            kind: Kind::Fixed { step: 1.0 },
            direction: Direction::Down,
            ..Default::default()
        };
        let method = if use_pearson {
            Method::Pearson
        } else {
            Method::G
        };

        let ord_res = order_test(&seqs, &opts, order, method);
        prop_assert!(
            matches!(ord_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for k={k}, len={len}, order={order}, got {ord_res:?}"
        );

        let sel_res = select_order(&seqs, &opts, huge_max_order);
        prop_assert!(
            matches!(sel_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for select_order max_order={huge_max_order}, got {sel_res:?}"
        );
    }

    /// Regression for commits `ae2d276` and `9b55f1f`:
    /// "fix(chain): validate order, simulation and bridge sizes before allocating".
    ///
    /// `MarkovChain::simulate` (steps, beds, and continuous length) checks the required memory
    /// against the system budget before allocating and rejects absurd `n` or length with
    /// `Err(Error::InvalidInput(_))`.
    #[test]
    fn simulate_rejects_oversized_requests_before_allocating(
        q in irreducible_rate_matrix(),
        huge_n in 1_000_000_000usize..10_000_000_000,
        mod_length in 1_000.0f64..=5_000.0,
        huge_length in 1e12f64..=1e15,
    ) {
        let fixed = MarkovChain::from_transition(
            q.transition(1.0),
            Kind::Fixed { step: 1.0 },
            None,
            Direction::Up,
        )
        .expect("valid fixed chain");
        let cont = MarkovChain::from_rates(q, Direction::Up).expect("valid continuous chain");

        let steps_res = fixed.simulate(
            Target::Steps(10_000),
            &Hard::default(),
            Start::Stationary,
            huge_n,
            0,
        );
        prop_assert!(
            matches!(steps_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for huge Steps n={huge_n}, got {steps_res:?}"
        );

        let beds_res = cont.simulate(
            Target::Beds(10_000),
            &Hard::default(),
            Start::Stationary,
            huge_n,
            0,
        );
        prop_assert!(
            matches!(beds_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for huge Beds n={huge_n}, got {beds_res:?}"
        );

        let len_n_res = cont.simulate(
            Target::Length(mod_length),
            &Hard::default(),
            Start::Stationary,
            huge_n,
            0,
        );
        prop_assert!(
            matches!(len_n_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for huge Length n={huge_n}, got {len_n_res:?}"
        );

        let len_huge_res = cont.simulate(
            Target::Length(huge_length),
            &Hard::default(),
            Start::Stationary,
            1,
            0,
        );
        prop_assert!(
            matches!(len_huge_res, Err(Error::InvalidInput(_))),
            "expected InvalidInput for huge Length={huge_length}, got {len_huge_res:?}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Regression for commit `9b55f1f`:
    /// "fix(chain): reject order tests beyond the data and bound bootstrap memory".
    ///
    /// `Sojourn::exponential_test` reduces bootstrap exceedances in constant memory, returning a
    /// finite KS statistic `>= 0.0`, `p_value` in `[0.0, 1.0]`, and bit-identical results across
    /// repeated calls with the same seed.
    #[test]
    fn sojourn_exponential_test_is_valid_and_deterministic(
        (seqs, code) in sojourn_dataset(),
        n_bootstrap in 10usize..=200,
        seed in any::<u64>(),
    ) {
        let so = sojourn(&seqs, Direction::Down, 1e-6);
        let first = so
            .exponential_test(code, n_bootstrap, seed)
            .expect("at least 2 closed beds");
        let second = so
            .exponential_test(code, n_bootstrap, seed)
            .expect("at least 2 closed beds");

        prop_assert!(
            first.statistic.is_finite() && first.statistic >= 0.0,
            "invalid KS statistic {}",
            first.statistic
        );
        prop_assert!(
            first.p_value.is_finite() && (0.0..=1.0).contains(&first.p_value),
            "invalid p_value {}",
            first.p_value
        );
        prop_assert_eq!(first, second);
    }
}
