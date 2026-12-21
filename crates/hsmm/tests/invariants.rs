//! Mathematical invariant tests and adversarial counterexample regressions for `transiograms-hsmm`.

use proptest::prelude::*;
use transiograms_core::{Error, Mat};
use transiograms_hmm::{
    Categorical, CovarianceType, Emission, Family, FitOptions, Gaussian, Hmm, Implementation,
    Ordering, Params, Poisson, Priors, Sequence,
};
use transiograms_hsmm::{Duration, DurationDist, DurationFamily, Hsmm};

fn normalize_simplex(weights: &[f64]) -> Vec<f64> {
    let sum: f64 = weights.iter().sum();
    let mut out: Vec<f64> = weights.iter().map(|&w| w / sum).collect();
    let prefix: f64 = out[..out.len() - 1].iter().sum();
    if let Some(last) = out.last_mut() {
        *last = (1.0 - prefix).max(1e-12);
    }
    let renorm: f64 = out.iter().sum();
    out.iter_mut().for_each(|v| *v /= renorm);
    out
}

fn make_zero_diag_transition(k: usize, raw: &[f64]) -> Mat {
    let mut p = Mat::zeros(k, k);
    for i in 0..k {
        let off: Vec<f64> = (0..k).filter(|&j| j != i).map(|j| raw[i * k + j]).collect();
        let norm = normalize_simplex(&off);
        let mut idx = 0;
        for j in 0..k {
            if j != i {
                p[(i, j)] = norm[idx];
                idx += 1;
            }
        }
    }
    p
}

fn make_hmm_transition_with_positive_diag(k: usize, stays: &[f64], raw_off: &[f64]) -> Mat {
    let mut a = Mat::zeros(k, k);
    for i in 0..k {
        let stay = stays[i];
        let off: Vec<f64> = (0..k)
            .filter(|&j| j != i)
            .map(|j| raw_off[i * k + j])
            .collect();
        let norm = normalize_simplex(&off);
        let mut idx = 0;
        for j in 0..k {
            if i == j {
                a[(i, j)] = stay;
            } else {
                a[(i, j)] = (1.0 - stay) * norm[idx];
                idx += 1;
            }
        }
    }
    a
}

fn diag_gaussian(mean: Vec<f64>, vars: &[f64]) -> Emission {
    let d = mean.len();
    let covariance = Mat::from_fn(d, d, |i, j| if i == j { vars[i] } else { 0.0 });
    Emission::Gaussian(Gaussian {
        mean,
        covariance,
        covariance_type: CovarianceType::Diag,
        frozen: false,
    })
}

fn dist(law: Duration) -> DurationDist {
    DurationDist {
        law,
        frozen: false,
        pseudocount: 0.0,
    }
}

fn max_abs_diff(a: &Mat, b: &Mat) -> f64 {
    let diff = a - b;
    if diff.iter().any(|v| v.is_nan()) {
        f64::INFINITY
    } else {
        diff.amax()
    }
}

fn build_duration(family: DurationFamily, p: f64, rate: f64, r: f64, raw_pmf: &[f64]) -> Duration {
    match family {
        DurationFamily::Geometric => Duration::Geometric { p },
        DurationFamily::Poisson => Duration::Poisson { rate },
        DurationFamily::NegativeBinomial => Duration::NegativeBinomial { r, p },
        DurationFamily::Empirical => Duration::Empirical {
            pmf: normalize_simplex(raw_pmf),
        },
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // INV-HSMM-1 (Geometric HSMM == HMM Exact Reduction):
    // For random 2..=3-state HMMs with transition[(i, i)] > 0 and sequences of length T in 2..=7,
    // Hsmm::from_hmm(&hmm, m) (with m chosen so truncation tail a_jj^m < 1e-15) matches
    // hmm.log_likelihood, gamma, viterbi, and path_entropy to 1e-10.
    #[test]
    fn inv_hsmm_1_geometric_hsmm_matches_hmm_exactly(
        k in 2usize..=3,
        seq_len in 2usize..=7,
        d in 1usize..=2,
        seed in any::<u64>(),
        stays in prop::collection::vec(0.05f64..0.55, 3),
        raw_start in prop::collection::vec(0.2f64..2.0, 3),
        raw_off in prop::collection::vec(0.2f64..2.0, 9),
        mean_offsets in prop::collection::vec(-0.4f64..0.4, 6),
        vars in prop::collection::vec(0.4f64..1.5, 6),
    ) {
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_hmm_transition_with_positive_diag(k, &stays[..k], &raw_off);
        let emissions: Vec<Emission> = (0..k)
            .map(|j| {
                let mean: Vec<f64> = (0..d)
                    .map(|c| j as f64 * 2.5 + mean_offsets[j * d + c])
                    .collect();
                diag_gaussian(mean, &vars[j * d..(j + 1) * d])
            })
            .collect();
        let hmm = Hmm::new(start, transition, emissions).unwrap();

        let max_stay = (0..k)
            .map(|i| hmm.transition[(i, i)])
            .fold(0.0f64, f64::max);
        let m = ((15.0 / -max_stay.log10()).ceil() as usize + 1).max(seq_len);
        let hsmm = Hsmm::from_hmm(&hmm, m).unwrap();
        for (j, &tail) in hsmm.truncated_mass().iter().enumerate() {
            prop_assert!(tail < 1e-14, "state {} truncation mass {} too large", j, tail);
        }

        let (_, seq) = hmm.sample(&[seq_len], seed).remove(0);

        let hmm_ll = hmm.log_likelihood(&seq, None, Implementation::Log).unwrap();
        let hsmm_ll = hsmm.log_likelihood(&seq, None).unwrap();
        let ll_tol = 1e-10 * hmm_ll.abs().max(1.0);
        prop_assert!(
            (hmm_ll - hsmm_ll).abs() <= ll_tol,
            "ll mismatch: hmm={} vs hsmm={}",
            hmm_ll,
            hsmm_ll
        );

        let hmm_post = hmm.posterior(&seq, None, Implementation::Log).unwrap();
        let hsmm_post = hsmm.posterior(&seq, None).unwrap();
        prop_assert!(
            (hmm_post.log_likelihood - hsmm_post.log_likelihood).abs() <= ll_tol,
            "posterior ll mismatch: hmm={} vs hsmm={}",
            hmm_post.log_likelihood,
            hsmm_post.log_likelihood
        );
        let gamma_diff = max_abs_diff(&hmm_post.gamma, &hsmm_post.gamma);
        prop_assert!(gamma_diff <= 1e-10, "gamma max abs diff {}", gamma_diff);

        let ent_tol = 1e-10 * hmm_post.entropy.abs().max(1.0);
        prop_assert!(
            (hmm_post.entropy - hsmm_post.entropy).abs() <= ent_tol,
            "entropy mismatch: hmm={} vs hsmm={}",
            hmm_post.entropy,
            hsmm_post.entropy
        );

        let (hmm_path, hmm_vit) = hmm.viterbi(&seq, None).unwrap();
        let (hsmm_path, hsmm_vit) = hsmm.viterbi(&seq, None).unwrap();
        let vit_tol = 1e-10 * hmm_vit.abs().max(1.0);
        prop_assert!(
            (hmm_vit - hsmm_vit).abs() <= vit_tol,
            "viterbi score mismatch: hmm={} vs hsmm={}",
            hmm_vit,
            hsmm_vit
        );
        prop_assert_eq!(hmm_path, hsmm_path);
    }

    // INV-HSMM-2 (Segment Posterior Normalization & EM Monotonicity):
    // For random 2..=3-state HSMMs across all 4 duration families (Geometric, Poisson,
    // NegativeBinomial, Empirical): sum_j gamma[(t, j)] == 1, viterbi_log_prob <= log_likelihood
    // + 1e-9, path_entropy >= -1e-12, and EM objective is finite and monotone non-decreasing.
    #[test]
    fn inv_hsmm_2_segment_posterior_normalization_and_em_monotonicity(
        (k, dur_idx, seq_len) in (2usize..=3, 0usize..4, 4usize..=14),
        seed in any::<u64>(),
        p_vals in prop::collection::vec(0.25f64..0.8, 3),
        rate_vals in prop::collection::vec(0.3f64..2.5, 3),
        r_vals in prop::collection::vec(0.8f64..3.0, 3),
        raw_pmfs in prop::collection::vec(0.2f64..2.0, 18),
        raw_start in prop::collection::vec(0.3f64..2.0, 3),
        raw_trans in prop::collection::vec(0.3f64..2.0, 9),
        mean_offsets in prop::collection::vec(-0.3f64..0.3, 3),
        vars in prop::collection::vec(0.5f64..1.2, 3),
    ) {
        let dur_family = [
            DurationFamily::Geometric,
            DurationFamily::Poisson,
            DurationFamily::NegativeBinomial,
            DurationFamily::Empirical,
        ][dur_idx];
        let m = 6usize;

        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_zero_diag_transition(k, &raw_trans);
        let durations: Vec<DurationDist> = (0..k)
            .map(|j| {
                let law = build_duration(
                    dur_family,
                    p_vals[j],
                    rate_vals[j],
                    r_vals[j],
                    &raw_pmfs[j * m..(j + 1) * m],
                );
                dist(law)
            })
            .collect();
        let emissions: Vec<Emission> = (0..k)
            .map(|j| diag_gaussian(vec![j as f64 * 3.0 + mean_offsets[j]], &[vars[j]]))
            .collect();
        let hsmm = Hsmm::new(start, transition, durations, emissions, vec![m; k]).unwrap();

        // Posterior invariants on a sampled sequence.
        let (_, seq) = hsmm.sample(&[seq_len], seed).remove(0);
        let post = hsmm.posterior(&seq, None).unwrap();
        let (vit_path, vit_score) = hsmm.viterbi(&seq, None).unwrap();
        prop_assert_eq!(vit_path.len(), seq_len);
        prop_assert!(post.log_likelihood.is_finite());

        prop_assert_eq!(post.gamma.shape(), (seq_len, k));
        for t in 0..seq_len {
            let mut sum = 0.0;
            for j in 0..k {
                let g = post.gamma[(t, j)];
                prop_assert!(
                    g.is_finite() && (0.0..=1.0 + 1e-12).contains(&g),
                    "gamma[{}, {}] = {} out of [0, 1]",
                    t,
                    j,
                    g
                );
                sum += g;
            }
            prop_assert!(
                (sum - 1.0).abs() <= 1e-10,
                "gamma row {} sum = {}",
                t,
                sum
            );
        }

        let start_sum: f64 = post.start.iter().sum();
        prop_assert!(
            (start_sum - 1.0).abs() <= 1e-10,
            "posterior start sum = {}",
            start_sum
        );
        prop_assert!(
            vit_score <= post.log_likelihood + 1e-9,
            "viterbi {} > log_likelihood {}",
            vit_score,
            post.log_likelihood
        );
        prop_assert!(
            post.entropy.is_finite() && post.entropy >= -1e-12,
            "path entropy {} negative or non-finite",
            post.entropy
        );

        // EM monotonicity starting from a perturbed valid model of the same family.
        let data: Vec<Sequence> = hsmm
            .sample(&[24, 24], seed.wrapping_add(17))
            .into_iter()
            .map(|(_, s)| s)
            .collect();
        let init_durations: Vec<DurationDist> = (0..k)
            .map(|_| {
                let law = match dur_family {
                    DurationFamily::Geometric => Duration::Geometric { p: 0.5 },
                    DurationFamily::Poisson => Duration::Poisson { rate: 1.0 },
                    DurationFamily::NegativeBinomial => Duration::NegativeBinomial { r: 1.5, p: 0.5 },
                    DurationFamily::Empirical => Duration::Empirical {
                        pmf: vec![1.0 / m as f64; m],
                    },
                };
                dist(law)
            })
            .collect();
        let init_emissions: Vec<Emission> = (0..k)
            .map(|j| diag_gaussian(vec![j as f64 * 2.5 + 0.5], &[1.5]))
            .collect();
        let uniform_start = vec![1.0 / k as f64; k];
        let uniform_trans = Mat::from_fn(k, k, |i, j| {
            if i == j {
                0.0
            } else {
                1.0 / (k - 1) as f64
            }
        });
        let mut fit_model =
            Hsmm::new(uniform_start, uniform_trans, init_durations, init_emissions, vec![m; k])
                .unwrap();

        let opts = FitOptions {
            max_iter: 12,
            tol: 1e-8,
            n_init: 1,
            seed,
            params: Params::parse("sted").unwrap(),
            init_params: Params::parse("").unwrap(),
            priors: Priors::default(),
            ordering: Ordering::None,
            ..FitOptions::default()
        };
        let family = Family::Gaussian {
            covariance_type: CovarianceType::Diag,
        };
        let report = fit_model
            .fit(&family, dur_family, &data, None, &opts)
            .unwrap();
        prop_assert!(!report.history.is_empty(), "HSMM EM history must not be empty");
        for (i, &val) in report.history.iter().enumerate() {
            prop_assert!(val.is_finite(), "history[{}] = {} is not finite", i, val);
        }
        for (i, w) in report.history.windows(2).enumerate() {
            let floor = w[0] - 1e-9 * w[0].abs().max(1.0);
            prop_assert!(
                w[1] >= floor,
                "HSMM EM ({:?}) decreased at iter {}: {} -> {} (floor {})",
                dur_family,
                i,
                w[0],
                w[1],
                floor
            );
        }
    }

    // INV-HSMM-3 (Duration Law Normalization & Survivor Monotonicity):
    // For all 4 Duration families: sum_{u=1..=m} exp(log_pmf[u-1]) == 1, exp(log_survivor[0]) == 1,
    // log_survivor is non-increasing, and 1.0 <= mean(m) <= m.
    #[test]
    fn inv_hsmm_3_duration_normalization_and_survivor_monotonicity(
        m in 1usize..=30,
        p in 1e-3f64..=1.0,
        rate in 0.0f64..20.0,
        r in 0.1f64..20.0,
        raw_pmf in prop::collection::vec(0.0f64..5.0, 1..=30),
    ) {
        let mut emp_pmf = raw_pmf;
        emp_pmf[0] += 0.1;
        let laws = [
            Duration::Geometric { p },
            Duration::Poisson { rate },
            Duration::NegativeBinomial { r, p },
            Duration::Empirical { pmf: emp_pmf },
        ];
        for law in &laws {
            prop_assert!(law.validate(m).is_ok(), "law {:?} failed validate({})", law, m);
            let lp = law.log_pmf(m);
            let ls = law.log_survivor(m);
            prop_assert_eq!(lp.len(), m);
            prop_assert_eq!(ls.len(), m);

            let pmf_sum: f64 = lp.iter().map(|&v| v.exp()).sum();
            prop_assert!(
                (pmf_sum - 1.0).abs() <= 1e-12,
                "law {:?} m={}: sum exp(log_pmf) = {}",
                law,
                m,
                pmf_sum
            );
            for (u, &v) in lp.iter().enumerate() {
                let pr = v.exp();
                prop_assert!(
                    pr.is_finite() && (0.0..=1.0 + 1e-12).contains(&pr),
                    "law {:?} u={}: pmf={}",
                    law,
                    u + 1,
                    pr
                );
            }

            prop_assert!(
                (ls[0].exp() - 1.0).abs() <= 1e-12,
                "law {:?} m={}: exp(log_survivor[0]) = {}",
                law,
                m,
                ls[0].exp()
            );
            for u in 0..(m - 1) {
                prop_assert!(
                    ls[u + 1] <= ls[u] + 1e-12,
                    "law {:?} m={}: log_survivor[{}]={} > log_survivor[{}]={}",
                    law,
                    m,
                    u + 1,
                    ls[u + 1],
                    u,
                    ls[u]
                );
            }
            prop_assert!(
                (ls[m - 1].exp() - lp[m - 1].exp()).abs() <= 1e-12,
                "law {:?} m={}: tail survivor {} vs pmf {}",
                law,
                m,
                ls[m - 1].exp(),
                lp[m - 1].exp()
            );

            let mean = law.mean(m);
            prop_assert!(
                mean.is_finite() && mean >= 1.0 - 1e-12 && mean <= m as f64 + 1e-12,
                "law {:?} m={}: mean {} outside [1, {}]",
                law,
                m,
                mean,
                m
            );
        }
    }

    // CE-13 Regression: Duration::fit on counts concentrated entirely at u = 1 (mbar == 1.0)
    // terminates immediately without hanging for Geometric, Poisson, NegativeBinomial, Empirical.
    #[test]
    fn ce13_duration_fit_concentrated_at_one_terminates_immediately(
        m in 1usize..=20,
        c0 in 1e-3f64..1e6,
    ) {
        let mut counts = vec![0.0; m];
        counts[0] = c0;
        let templates = [
            Duration::Geometric { p: 0.4 },
            Duration::Poisson { rate: 1.5 },
            Duration::NegativeBinomial { r: 2.0, p: 0.5 },
            Duration::Empirical {
                pmf: vec![1.0 / m as f64; m],
            },
        ];
        for tmpl in &templates {
            let fitted = tmpl.fit(&counts, 0.0).unwrap();
            prop_assert!(
                fitted.validate(m).is_ok(),
                "fitted {:?} invalid for m={}",
                fitted,
                m
            );
            let mean = fitted.mean(m);
            prop_assert!(
                (mean - 1.0).abs() <= 1e-9,
                "fitted {:?} mean {} != 1.0 for m={}",
                fitted,
                mean,
                m
            );
        }
    }

    // CE-12 Regression: Hsmm::fit rejects invalid priors and negative/NaN/infinite tol up front.
    #[test]
    fn ce12_hsmm_fit_rejects_invalid_priors_and_tol_up_front(
        bad_dirichlet in prop_oneof![
            -10.0f64..0.9999,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        bad_cov_prior in prop_oneof![
            -10.0f64..-1e-9,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        bad_tol in prop_oneof![
            -10.0f64..-1e-9,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
    ) {
        let mut model = Hsmm::new(
            vec![0.5, 0.5],
            Mat::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]),
            vec![
                dist(Duration::Geometric { p: 0.5 }),
                dist(Duration::Geometric { p: 0.5 }),
            ],
            vec![diag_gaussian(vec![-1.0], &[1.0]), diag_gaussian(vec![1.0], &[1.0])],
            vec![4, 4],
        )
        .unwrap();
        let data = vec![Sequence {
            t: 6,
            d: 1,
            x: vec![-1.0, -0.8, 1.0, 1.2, -0.9, 0.9],
        }];
        let family = Family::Gaussian {
            covariance_type: CovarianceType::Diag,
        };

        let bad_opts = [
            FitOptions {
                priors: Priors {
                    start: bad_dirichlet,
                    ..Priors::default()
                },
                ..FitOptions::default()
            },
            FitOptions {
                priors: Priors {
                    transition: bad_dirichlet,
                    ..Priors::default()
                },
                ..FitOptions::default()
            },
            FitOptions {
                priors: Priors {
                    covariance: bad_cov_prior,
                    ..Priors::default()
                },
                ..FitOptions::default()
            },
            FitOptions {
                tol: bad_tol,
                ..FitOptions::default()
            },
        ];
        for opts in &bad_opts {
            prop_assert!(
                matches!(
                    model.fit(&family, DurationFamily::Geometric, &data, None, opts),
                    Err(Error::InvalidInput(_))
                ),
                "expected InvalidInput for opts {:?}",
                opts
            );
        }
    }
}

#[test]
fn ce12_hsmm_validate_rejects_mixed_emission_families_and_mismatched_symbols() {
    let start = vec![0.5, 0.5];
    let transition = Mat::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    let durations = vec![
        dist(Duration::Geometric { p: 0.5 }),
        dist(Duration::Geometric { p: 0.5 }),
    ];
    let max_duration = vec![4, 4];

    let gauss_1d = diag_gaussian(vec![0.0], &[1.0]);
    let gauss_2d = diag_gaussian(vec![0.0, 1.0], &[1.0, 1.0]);
    let cat_2 = Emission::Categorical(Categorical {
        probabilities: vec![0.4, 0.6],
        pseudocount: 0.0,
        frozen: false,
    });
    let cat_3 = Emission::Categorical(Categorical {
        probabilities: vec![0.2, 0.3, 0.5],
        pseudocount: 0.0,
        frozen: false,
    });
    let pois_1d = Emission::Poisson(Poisson {
        rate: vec![2.0],
        frozen: false,
    });

    // Mixed families: Gaussian(d=1) + Categorical, Gaussian(d=1) + Poisson(d=1), Categorical + Poisson.
    for pair in [
        vec![gauss_1d.clone(), cat_2.clone()],
        vec![gauss_1d.clone(), pois_1d.clone()],
        vec![cat_2.clone(), pois_1d],
        vec![gauss_1d, gauss_2d],
        vec![cat_2, cat_3],
    ] {
        let res = Hsmm::new(
            start.clone(),
            transition.clone(),
            durations.clone(),
            pair,
            max_duration.clone(),
        );
        assert!(matches!(res, Err(Error::InvalidInput(_))));
    }

    // Mutating public emissions field after construction is also rejected by entry points.
    let mut valid = Hsmm::new(
        start,
        transition,
        durations,
        vec![
            Emission::Categorical(Categorical {
                probabilities: vec![0.5, 0.5],
                pseudocount: 0.0,
                frozen: false,
            }),
            Emission::Categorical(Categorical {
                probabilities: vec![0.3, 0.7],
                pseudocount: 0.0,
                frozen: false,
            }),
        ],
        max_duration,
    )
    .unwrap();
    valid.emissions[1] = Emission::Categorical(Categorical {
        probabilities: vec![0.2, 0.3, 0.5],
        pseudocount: 0.0,
        frozen: false,
    });
    let seq = Sequence {
        t: 4,
        d: 1,
        x: vec![0.0, 1.0, 0.0, 1.0],
    };
    assert!(matches!(
        valid.log_likelihood(&seq, None),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        valid.posterior(&seq, None),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        valid.viterbi(&seq, None),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn ce12_hsmm_zero_objective_em_converges_cleanly() {
    let mut model = Hsmm::new(
        vec![1.0],
        Mat::zeros(1, 1),
        vec![dist(Duration::Empirical {
            pmf: vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        })],
        vec![Emission::Categorical(Categorical {
            probabilities: vec![1.0],
            pseudocount: 0.0,
            frozen: false,
        })],
        vec![6],
    )
    .unwrap();
    let seq = Sequence {
        t: 6,
        d: 1,
        x: vec![0.0; 6],
    };
    let opts = FitOptions {
        max_iter: 15,
        tol: 1e-6,
        n_init: 1,
        seed: 0,
        params: Params::parse("sted").unwrap(),
        init_params: Params::parse("").unwrap(),
        priors: Priors {
            start: 1.0,
            transition: 1.0,
            covariance: 0.0,
        },
        ordering: Ordering::None,
        ..FitOptions::default()
    };
    let report = model
        .fit(
            &Family::Categorical { n_symbols: 1 },
            DurationFamily::Empirical,
            &[seq],
            None,
            &opts,
        )
        .unwrap();
    assert!(report.converged);
    assert!(
        report
            .history
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1e-12)
    );
}
