//! Property-based regression tests generalizing historical bug fixes in `transiograms-hsmm`.

use proptest::prelude::*;
use transiograms_core::{Error, Mat, Stream};
use transiograms_hmm::{
    Categorical, CovarianceType, Emission, Family, FitOptions, Gaussian, Ordering, Params, Priors,
    Sequence,
};
use transiograms_hsmm::{
    Duration, DurationDist, DurationFamily, Hsmm, ModelKind, SelectionSpec, select_states,
};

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

fn truncated_wll(law: &Duration, counts: &[f64]) -> f64 {
    law.log_pmf(counts.len())
        .iter()
        .zip(counts)
        .map(|(&l, &c)| if c == 0.0 { 0.0 } else { c * l })
        .sum()
}

fn diag_gaussian_1d(mean: f64) -> Emission {
    Emission::Gaussian(Gaussian {
        mean: vec![mean],
        covariance: Mat::from_diagonal_element(1, 1, 1.0),
        covariance_type: CovarianceType::Diag,
        frozen: false,
    })
}

fn template_duration(family: DurationFamily, m: usize) -> Duration {
    match family {
        DurationFamily::Geometric => Duration::Geometric { p: 0.4 },
        DurationFamily::Poisson => Duration::Poisson { rate: 1.5 },
        DurationFamily::NegativeBinomial => Duration::NegativeBinomial { r: 2.0, p: 0.5 },
        DurationFamily::Empirical => Duration::Empirical {
            pmf: vec![1.0 / m as f64; m],
        },
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // Commit c3ec2b8: fix(hsmm): reject absurd max_duration and draw counts before allocating
    // (and truncated duration MLE)
    // Property 1: For positive count vectors of length m in 3..=12 (including skewed counts where
    // truncation at m is active), Duration::fit for Geometric, Poisson, and NegativeBinomial
    // returns a valid law matching the empirical mean away from parameter boundaries and achieving
    // truncated log-likelihood >= local perturbations.
    #[test]
    fn truncated_duration_mle_matches_mean_and_beats_perturbations(
        base in prop::collection::vec(0.05f64..5.0, 3..=12),
        skew in 0.0f64..4.0,
    ) {
        let m = base.len();
        let counts: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, &b)| b * ((i + 1) as f64).powf(skew))
            .collect();
        let total: f64 = counts.iter().sum();
        let mbar: f64 = counts
            .iter()
            .enumerate()
            .map(|(i, &c)| (i + 1) as f64 * c)
            .sum::<f64>()
            / total;

        // Geometric
        let geo = Duration::Geometric { p: 0.5 }.fit(&counts, 0.0).unwrap();
        prop_assert!(geo.validate(m).is_ok());
        let Duration::Geometric { p } = geo else {
            return Err(TestCaseError::fail(format!("expected Geometric, got {geo:?}")));
        };
        if p > 1e-10 && p < 1.0 - 1e-10 {
            prop_assert!(
                (geo.mean(m) - mbar).abs() <= 1e-5 * mbar,
                "Geometric mean {} vs mbar {mbar} (p={p}, m={m})",
                geo.mean(m)
            );
        } else if p <= 1e-10 {
            prop_assert!(mbar >= 0.5 * (m as f64 + 1.0) - 1e-5);
        }
        let s_geo = truncated_wll(&geo, &counts);
        let tol_geo = 1e-7 * (1.0 + s_geo.abs());
        for factor in [0.5, 0.9, 0.99, 1.01, 1.1, 1.5] {
            let alt = Duration::Geometric {
                p: (p * factor).clamp(1e-12, 1.0),
            };
            prop_assert!(s_geo >= truncated_wll(&alt, &counts) - tol_geo);
        }
        let untrunc_geo = Duration::Geometric {
            p: (1.0 / mbar).clamp(1e-12, 1.0),
        };
        prop_assert!(s_geo >= truncated_wll(&untrunc_geo, &counts) - tol_geo);

        // Poisson
        let poi = Duration::Poisson { rate: 1.0 }.fit(&counts, 0.0).unwrap();
        prop_assert!(poi.validate(m).is_ok());
        let Duration::Poisson { rate } = poi else {
            return Err(TestCaseError::fail(format!("expected Poisson, got {poi:?}")));
        };
        if rate > 1e-10 && rate < 1e6 * 0.99 {
            prop_assert!(
                (poi.mean(m) - mbar).abs() <= 1e-5 * mbar,
                "Poisson mean {} vs mbar {mbar} (rate={rate}, m={m})",
                poi.mean(m)
            );
        }
        let s_poi = truncated_wll(&poi, &counts);
        let tol_poi = 1e-7 * (1.0 + s_poi.abs());
        for factor in [0.5, 0.9, 0.99, 1.01, 1.1, 1.5] {
            let alt = Duration::Poisson {
                rate: (rate * factor).clamp(0.0, 1e6),
            };
            prop_assert!(s_poi >= truncated_wll(&alt, &counts) - tol_poi);
        }
        let untrunc_poi = Duration::Poisson {
            rate: (mbar - 1.0).max(0.0),
        };
        prop_assert!(s_poi >= truncated_wll(&untrunc_poi, &counts) - tol_poi);

        // NegativeBinomial
        let nb = Duration::NegativeBinomial { r: 1.0, p: 0.5 }
            .fit(&counts, 0.0)
            .unwrap();
        prop_assert!(nb.validate(m).is_ok());
        let Duration::NegativeBinomial { r, p } = nb else {
            return Err(TestCaseError::fail(format!("expected NegativeBinomial, got {nb:?}")));
        };
        if p > 1e-10 && p < 1.0 - 1e-10 && r > 1.1e-3 && r < 0.99e4 {
            prop_assert!(
                (nb.mean(m) - mbar).abs() <= 1e-5 * mbar,
                "NegativeBinomial mean {} vs mbar {mbar} (r={r}, p={p}, m={m})",
                nb.mean(m)
            );
        }
        let s_nb = truncated_wll(&nb, &counts);
        let tol_nb = 1e-6 * (1.0 + s_nb.abs());
        for r_fac in [0.9, 0.99, 1.0, 1.01, 1.1] {
            for p_fac in [0.9, 0.99, 1.0, 1.01, 1.1] {
                let alt = Duration::NegativeBinomial {
                    r: (r * r_fac).clamp(1e-3, 1e4),
                    p: (p * p_fac).clamp(1e-12, 1.0),
                };
                prop_assert!(s_nb >= truncated_wll(&alt, &counts) - tol_nb);
            }
        }
    }

    // Commit c3ec2b8: fix(hsmm): reject absurd max_duration and draw counts before allocating
    // Property 2: Invalid duration pseudocounts (negative, NaN, Inf) are rejected by Duration::fit,
    // and absurd max_duration, sequence lengths, or posterior draw counts return
    // Err(Error::InvalidInput(_)) before allocating.
    #[test]
    fn preallocation_guards_and_duration_pseudocount_validation(
        bad_pc in prop_oneof![
            -1e6f64..-1e-9,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        huge_m in (1usize << 40)..=usize::MAX,
        absurd_n in (1usize << 48)..=usize::MAX,
        absurd_t in (1usize << 48)..=(usize::MAX / 4),
        counts in prop::collection::vec(0.1f64..5.0, 2..=6),
    ) {
        let m = counts.len();
        for law in [
            Duration::Geometric { p: 0.5 },
            Duration::Poisson { rate: 1.5 },
            Duration::NegativeBinomial { r: 2.0, p: 0.5 },
            Duration::Empirical {
                pmf: vec![1.0 / m as f64; m],
            },
        ] {
            prop_assert!(matches!(
                law.fit(&counts, bad_pc),
                Err(Error::InvalidInput(_))
            ));
        }

        // Hsmm::new rejects absurd max_duration before allocating.
        let one_state = Hsmm::new(
            vec![1.0],
            Mat::zeros(1, 1),
            vec![DurationDist {
                law: Duration::Geometric { p: 0.5 },
                frozen: false,
                pseudocount: 0.0,
            }],
            vec![diag_gaussian_1d(0.0)],
            vec![huge_m],
        );
        prop_assert!(matches!(one_state, Err(Error::InvalidInput(_))));

        let seq = Sequence {
            t: 6,
            d: 1,
            x: vec![-1.0, -0.8, 1.0, 1.2, -0.9, 0.9],
        };
        let data = vec![seq.clone()];
        let diag = Family::Gaussian {
            covariance_type: CovarianceType::Diag,
        };

        // Hsmm::initialize and select_states reject absurd max_duration before allocating.
        let init_res = Hsmm::initialize(
            2,
            &diag,
            DurationFamily::Geometric,
            &data,
            None,
            &Priors::default(),
            &[huge_m, 4],
            &mut Stream::new(0, &[1]),
        );
        prop_assert!(matches!(init_res, Err(Error::InvalidInput(_))));

        let spec = SelectionSpec {
            states: vec![2],
            family: diag,
            kind: ModelKind::Hsmm {
                duration: DurationFamily::Geometric,
                max_duration: Some(huge_m),
            },
            fit: FitOptions {
                max_iter: 2,
                ..FitOptions::default()
            },
            cv_folds: Some(0),
        };
        prop_assert!(matches!(
            select_states(&data, None, &spec),
            Err(Error::InvalidInput(_))
        ));

        // Valid small 2-state HSMM: absurd draw counts and sequence lengths fail before allocating.
        let mut model = Hsmm::new(
            vec![0.5, 0.5],
            Mat::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]),
            vec![
                DurationDist {
                    law: Duration::Geometric { p: 0.4 },
                    frozen: false,
                    pseudocount: 0.0,
                },
                DurationDist {
                    law: Duration::Geometric { p: 0.4 },
                    frozen: false,
                    pseudocount: 0.0,
                },
            ],
            vec![diag_gaussian_1d(-1.0), diag_gaussian_1d(1.0)],
            vec![4, 4],
        )
        .unwrap();

        prop_assert!(matches!(
            model.sample_posterior(&seq, None, absurd_n, 0, 0),
            Err(Error::InvalidInput(_))
        ));

        let bad_seq = Sequence {
            t: absurd_t,
            d: 1,
            x: Vec::new(),
        };
        prop_assert!(matches!(
            model.log_likelihood(&bad_seq, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            model.posterior(&bad_seq, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            model.viterbi(&bad_seq, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            model.sample_posterior(&bad_seq, None, 1, 0, 0),
            Err(Error::InvalidInput(_))
        ));

        // Mutating public max_duration to an absurd value is caught by every entry point.
        model.max_duration[0] = huge_m;
        prop_assert!(matches!(
            model.log_likelihood(&seq, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            model.posterior(&seq, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            model.viterbi(&seq, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            model.sample_posterior(&seq, None, 1, 0, 0),
            Err(Error::InvalidInput(_))
        ));
        let opts = FitOptions {
            max_iter: 2,
            ..FitOptions::default()
        };
        prop_assert!(matches!(
            model.fit(&diag, DurationFamily::Geometric, &data, None, &opts),
            Err(Error::InvalidInput(_))
        ));
    }

    // Commit d5eb7fa: fix(hsmm): keep pseudocounts across restarts and expose Duration::validate
    // Property 3: Duration::validate accepts valid parameters and rejects out-of-domain parameters
    // across all four duration families (Geometric, Poisson, NegativeBinomial, Empirical).
    #[test]
    fn duration_validate_accepts_valid_and_rejects_invalid(
        m in 1usize..=20,
        valid_p in 1e-6f64..=1.0,
        valid_rate in 0.0f64..100.0,
        valid_r in 1e-3f64..100.0,
        valid_pmf in prop::collection::vec(0.01f64..5.0, 1..=20),
        bad_p in prop_oneof![
            -10.0f64..=0.0,
            1.0001f64..10.0,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        bad_rate in prop_oneof![
            -10.0f64..-1e-9,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        bad_r in prop_oneof![
            -10.0f64..=0.0,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        bad_emp in prop_oneof![
            -10.0f64..-1e-9,
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
    ) {
        let valid_laws = [
            Duration::Geometric { p: valid_p },
            Duration::Poisson { rate: valid_rate },
            Duration::NegativeBinomial {
                r: valid_r,
                p: valid_p,
            },
            Duration::Empirical { pmf: valid_pmf },
        ];
        for law in &valid_laws {
            prop_assert!(law.validate(m).is_ok(), "{law:?} should validate for m={m}");
            prop_assert!(matches!(law.validate(0), Err(Error::InvalidInput(_))));
        }

        let mut past_m = vec![0.0; m];
        past_m.push(1.0);
        let invalid_laws = [
            Duration::Geometric { p: bad_p },
            Duration::Poisson { rate: bad_rate },
            Duration::NegativeBinomial {
                r: bad_r,
                p: valid_p,
            },
            Duration::NegativeBinomial {
                r: valid_r,
                p: bad_p,
            },
            Duration::Empirical { pmf: Vec::new() },
            Duration::Empirical { pmf: vec![0.0; m] },
            Duration::Empirical {
                pmf: vec![1.0, bad_emp],
            },
            Duration::Empirical { pmf: past_m },
        ];
        for law in &invalid_laws {
            prop_assert!(
                matches!(law.validate(m), Err(Error::InvalidInput(_))),
                "{law:?} should fail validation for m={m}"
            );
        }
    }

    // Commit d5eb7fa: fix(hsmm): keep pseudocounts across restarts and expose Duration::validate
    // Property 4: Multi-restart Hsmm::fit with init_params.emission = true preserves categorical
    // emission pseudocounts (and duration pseudocounts) on every state, keeping all categorical
    // emission probabilities strictly positive even for unobserved symbols.
    #[test]
    fn hsmm_restarts_preserve_categorical_pseudocounts(
        k in 2usize..=3,
        n_symbols in 3usize..=5,
        n_init in 2usize..=3,
        dur_idx in 0usize..4,
        seed in any::<u64>(),
        cat_pcs in prop::collection::vec(0.1f64..5.0, 3),
        dur_pcs in prop::collection::vec(0.1f64..5.0, 3),
        raw_start in prop::collection::vec(0.2f64..2.0, 3),
        raw_trans in prop::collection::vec(0.2f64..2.0, 9),
        raw_emit in prop::collection::vec(0.2f64..2.0, 15),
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
            .map(|j| DurationDist {
                law: template_duration(dur_family, m),
                frozen: false,
                pseudocount: dur_pcs[j],
            })
            .collect();
        let emissions: Vec<Emission> = (0..k)
            .map(|j| {
                Emission::Categorical(Categorical {
                    probabilities: normalize_simplex(&raw_emit[j * n_symbols..(j + 1) * n_symbols]),
                    pseudocount: cat_pcs[j],
                    frozen: false,
                })
            })
            .collect();
        let mut hsmm = Hsmm::new(start, transition, durations, emissions, vec![m; k]).unwrap();

        // Remap the last symbol to 0 so symbol `n_symbols - 1` never appears in the data.
        let unobserved = n_symbols - 1;
        let mut data: Vec<Sequence> = hsmm
            .sample(&[35, 35], seed)
            .into_iter()
            .map(|p| p.1)
            .collect();
        for seq in &mut data {
            for v in &mut seq.x {
                if (*v as usize) == unobserved {
                    *v = 0.0;
                }
            }
        }

        let sted = Params::parse("sted").unwrap();
        let opts = FitOptions {
            max_iter: 10,
            tol: 1e-6,
            n_init,
            seed,
            params: sted,
            init_params: sted,
            priors: Priors::default(),
            ordering: Ordering::None,
            ..FitOptions::default()
        };
        hsmm.fit(&Family::Categorical { n_symbols }, dur_family, &data, None, &opts)
            .unwrap();

        for j in 0..k {
            prop_assert_eq!(hsmm.durations[j].pseudocount.to_bits(), dur_pcs[j].to_bits());
            let Emission::Categorical(c) = &hsmm.emissions[j] else {
                return Err(TestCaseError::fail(format!(
                    "expected Categorical emission, got {:?}",
                    hsmm.emissions[j]
                )));
            };
            prop_assert_eq!(c.pseudocount.to_bits(), cat_pcs[j].to_bits());
            prop_assert_eq!(c.probabilities.len(), n_symbols);
            let sum: f64 = c.probabilities.iter().sum();
            prop_assert!((sum - 1.0).abs() <= 1e-11);
            for &p in &c.probabilities {
                prop_assert!(p.is_finite() && p > 0.0);
            }
        }
    }
}
