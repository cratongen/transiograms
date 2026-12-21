//! Mathematical invariant tests and adversarial counterexample regressions for `transiograms-hmm`.

use proptest::prelude::*;
use transiograms_core::{Error, Mat};
use transiograms_hmm::{
    Categorical, Clamp, CovarianceType, Decoder, Emission, Family, FitOptions, Gaussian, Hmm,
    Implementation, Ordering, Params, Poisson, Priors, Sequence,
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

fn make_transition(k: usize, raw: &[f64]) -> Mat {
    let mut a = Mat::zeros(k, k);
    for i in 0..k {
        let row = normalize_simplex(&raw[i * k..(i + 1) * k]);
        for j in 0..k {
            a[(i, j)] = row[j];
        }
    }
    a
}

fn make_gaussian(mean: Vec<f64>, vars: &[f64], corr: f64, ct: CovarianceType) -> Emission {
    let d = mean.len();
    let covariance = match ct {
        CovarianceType::Spherical => Mat::identity(d, d) * vars[0],
        CovarianceType::Diag => Mat::from_fn(d, d, |i, j| if i == j { vars[i] } else { 0.0 }),
        CovarianceType::Full => Mat::from_fn(d, d, |i, j| {
            if i == j {
                vars[i]
            } else {
                corr * (vars[i] * vars[j]).sqrt()
            }
        }),
    };
    Emission::Gaussian(Gaussian {
        mean,
        covariance,
        covariance_type: ct,
        frozen: false,
    })
}

fn build_emissions(
    k: usize,
    family_idx: usize,
    cov_idx: usize,
    d: usize,
    n_symbols: usize,
    raw: &[f64],
    corr: f64,
) -> (Family, Vec<Emission>) {
    match family_idx {
        0 => {
            let ct = [
                CovarianceType::Diag,
                CovarianceType::Spherical,
                CovarianceType::Full,
            ][cov_idx];
            let emissions = (0..k)
                .map(|j| {
                    let mean: Vec<f64> = (0..d)
                        .map(|c| j as f64 * 2.5 + raw[(j * d + c) % raw.len()])
                        .collect();
                    let vars: Vec<f64> = (0..d)
                        .map(|c| 0.4 + raw[(j * d + c + 8) % raw.len()])
                        .collect();
                    make_gaussian(mean, &vars, corr, ct)
                })
                .collect();
            (
                Family::Gaussian {
                    covariance_type: ct,
                },
                emissions,
            )
        }
        1 => {
            let emissions = (0..k)
                .map(|j| {
                    let start = j * n_symbols;
                    Emission::Categorical(Categorical {
                        probabilities: normalize_simplex(&raw[start..start + n_symbols]),
                        pseudocount: 0.0,
                        frozen: false,
                    })
                })
                .collect();
            (Family::Categorical { n_symbols }, emissions)
        }
        _ => {
            let emissions = (0..k)
                .map(|j| {
                    let rate: Vec<f64> = (0..d)
                        .map(|c| 1.5 + j as f64 * 2.5 + raw[(j * d + c) % raw.len()])
                        .collect();
                    Emission::Poisson(Poisson {
                        rate,
                        frozen: false,
                    })
                })
                .collect();
            (Family::Poisson, emissions)
        }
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // INV-HMM-1 (Posterior Normalization & Conservation):
    // For random 2..=4-state HMMs across Gaussian/Categorical/Poisson (with or without NaN
    // missing values): sum_j gamma[(t, j)] == 1, gamma >= 0, sum_{i,j} xi_sum == T - 1,
    // viterbi_log_prob <= forward_log_likelihood + 1e-9, path_entropy >= -1e-12, and
    // Implementation::Log == Implementation::Scaled.
    #[test]
    fn inv_hmm_1_posterior_normalization_conservation_and_pass_equivalence(
        k in 2usize..=4,
        seq_len in 1usize..=20,
        (family_idx, cov_idx, d, n_symbols) in (0usize..3, 0usize..3, 1usize..=2, 2usize..=4),
        (with_nans, nan_row_seed, partial_row_seed) in (any::<bool>(), 0usize..20, 0usize..20),
        seed in any::<u64>(),
        corr in -0.45f64..0.45,
        raw_start in prop::collection::vec(0.2f64..2.0, 4),
        raw_trans in prop::collection::vec(0.2f64..2.0, 16),
        raw_emit in prop::collection::vec(0.2f64..2.0, 16),
    ) {
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let (_, emissions) = build_emissions(k, family_idx, cov_idx, d, n_symbols, &raw_emit, corr);
        let hmm = Hmm::new(start, transition, emissions).unwrap();

        let (_, mut seq) = hmm.sample(&[seq_len], seed).remove(0);
        if with_nans {
            let full_row = nan_row_seed % seq_len;
            for c in 0..seq.d {
                seq.x[full_row * seq.d + c] = f64::NAN;
            }
            if seq.d > 1 && seq_len > 1 {
                let partial_row = (partial_row_seed + 1) % seq_len;
                seq.x[partial_row * seq.d] = f64::NAN;
            }
        }

        let post_log = hmm.posterior(&seq, None, Implementation::Log).unwrap();
        let post_scaled = hmm.posterior(&seq, None, Implementation::Scaled).unwrap();
        let ll_log = hmm.log_likelihood(&seq, None, Implementation::Log).unwrap();
        let ll_scaled = hmm.log_likelihood(&seq, None, Implementation::Scaled).unwrap();
        let (vit_path, vit_score) = hmm.viterbi(&seq, None).unwrap();

        prop_assert_eq!(vit_path.len(), seq_len);
        prop_assert!(post_log.log_likelihood.is_finite());
        prop_assert!(post_scaled.log_likelihood.is_finite());

        // Gamma normalization and non-negativity at every step.
        prop_assert_eq!(post_log.gamma.shape(), (seq_len, k));
        for t in 0..seq_len {
            let mut row_sum = 0.0;
            for j in 0..k {
                let g = post_log.gamma[(t, j)];
                prop_assert!(
                    g.is_finite() && (0.0..=1.0 + 1e-12).contains(&g),
                    "gamma[{}, {}] = {} out of [0, 1]",
                    t,
                    j,
                    g
                );
                row_sum += g;
            }
            prop_assert!(
                (row_sum - 1.0).abs() <= 1e-10,
                "gamma row {} sum = {}",
                t,
                row_sum
            );
        }

        // Transition conservation: sum_{i,j} xi_sum[(i,j)] == T - 1.
        prop_assert_eq!(post_log.xi_sum.shape(), (k, k));
        for &v in post_log.xi_sum.iter() {
            prop_assert!(v.is_finite() && v >= -1e-15, "xi_sum entry {} invalid", v);
        }
        let expected_xi = (seq_len - 1) as f64;
        let xi_total: f64 = post_log.xi_sum.iter().sum();
        prop_assert!(
            (xi_total - expected_xi).abs() <= 1e-9 * (seq_len as f64),
            "xi_sum total {} vs expected {}",
            xi_total,
            expected_xi
        );

        // Viterbi lower-bounds the marginal log-likelihood, and path entropy is non-negative.
        prop_assert!(
            vit_score <= post_log.log_likelihood + 1e-9,
            "viterbi {} > log_likelihood {}",
            vit_score,
            post_log.log_likelihood
        );
        prop_assert!(
            post_log.entropy.is_finite() && post_log.entropy >= -1e-12,
            "log pass entropy {} negative or non-finite",
            post_log.entropy
        );
        prop_assert!(
            post_scaled.entropy.is_finite() && post_scaled.entropy >= -1e-12,
            "scaled pass entropy {} negative or non-finite",
            post_scaled.entropy
        );

        // Log and Scaled forward-backward passes match.
        let ll_tol = 1e-9 * (1.0 + post_log.log_likelihood.abs());
        prop_assert!(
            (post_log.log_likelihood - post_scaled.log_likelihood).abs() <= ll_tol,
            "ll log {} vs scaled {}",
            post_log.log_likelihood,
            post_scaled.log_likelihood
        );
        prop_assert!(
            (ll_log - post_log.log_likelihood).abs() <= ll_tol,
            "forward ll {} vs posterior ll {}",
            ll_log,
            post_log.log_likelihood
        );
        prop_assert!(
            (ll_scaled - post_scaled.log_likelihood).abs() <= ll_tol,
            "scaled forward ll {} vs scaled posterior ll {}",
            ll_scaled,
            post_scaled.log_likelihood
        );
        let gamma_diff = max_abs_diff(&post_log.gamma, &post_scaled.gamma);
        prop_assert!(gamma_diff <= 1e-9, "gamma diff {}", gamma_diff);
        let xi_tol = 1e-9 * (1.0 + post_log.xi_sum.amax());
        let xi_diff = max_abs_diff(&post_log.xi_sum, &post_scaled.xi_sum);
        prop_assert!(xi_diff <= xi_tol, "xi_sum diff {} > {}", xi_diff, xi_tol);
        let ent_tol = 1e-8 * (1.0 + post_log.entropy.abs());
        prop_assert!(
            (post_log.entropy - post_scaled.entropy).abs() <= ent_tol,
            "entropy log {} vs scaled {}",
            post_log.entropy,
            post_scaled.entropy
        );
    }

    // INV-HMM-2 (EM Monotonicity):
    // Across every iteration of Hmm::fit, history[t + 1] >= history[t] - 1e-9 * max(|history[t]|, 1)
    // and every entry is finite.
    #[test]
    fn inv_hmm_2_em_objective_is_finite_and_monotone(
        k in 2usize..=3,
        (family_idx, cov_idx, d, n_symbols) in (0usize..3, 0usize..3, 1usize..=2, 2usize..=4),
        (use_scaled, with_nans) in (any::<bool>(), any::<bool>()),
        seed in any::<u64>(),
        corr in -0.4f64..0.4,
        raw_start in prop::collection::vec(0.3f64..2.0, 3),
        raw_trans in prop::collection::vec(0.3f64..2.0, 9),
        raw_emit in prop::collection::vec(0.3f64..2.0, 12),
    ) {
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let (family, emissions) =
            build_emissions(k, family_idx, cov_idx, d, n_symbols, &raw_emit, corr);
        let mut hmm = Hmm::new(start, transition, emissions).unwrap();

        let mut data: Vec<Sequence> = hmm
            .sample(&[35, 35], seed)
            .into_iter()
            .map(|(_, s)| s)
            .collect();
        if with_nans {
            let d0 = data[0].d;
            for c in 0..d0 {
                data[0].x[3 * d0 + c] = f64::NAN;
            }
            let d1 = data[1].d;
            if d1 > 1 {
                data[1].x[7 * d1] = f64::NAN;
            }
        }

        let ste = Params::parse("ste").unwrap();
        let opts = FitOptions {
            max_iter: 18,
            tol: 1e-8,
            n_init: 1,
            seed,
            params: ste,
            init_params: ste,
            priors: Priors::default(),
            implementation: if use_scaled {
                Implementation::Scaled
            } else {
                Implementation::Log
            },
            ordering: Ordering::None,
        };
        let report = hmm.fit(&family, &data, None, &opts).unwrap();
        prop_assert!(!report.history.is_empty(), "EM history must not be empty");
        for (i, &val) in report.history.iter().enumerate() {
            prop_assert!(val.is_finite(), "history[{}] = {} is not finite", i, val);
        }
        for (i, w) in report.history.windows(2).enumerate() {
            let floor = w[0] - 1e-9 * w[0].abs().max(1.0);
            prop_assert!(
                w[1] >= floor,
                "EM decreased at iter {}: {} -> {} (floor {})",
                i,
                w[0],
                w[1],
                floor
            );
        }
    }

    // INV-HMM-3 (Clamping Exactness):
    // When Clamp pins step t to allowed state(s) S, gamma[(t, j)] == 0.0 for all j not in S,
    // and Viterbi / MAP / PosteriorViterbi paths all obey path[t] in S.
    #[test]
    fn inv_hmm_3_clamping_exactness(
        k in 2usize..=4,
        seq_len in 4usize..=16,
        family_idx in 0usize..3,
        seed in any::<u64>(),
        masks in prop::collection::vec(1u8..16u8, 16),
        raw_start in prop::collection::vec(0.2f64..2.0, 4),
        raw_trans in prop::collection::vec(0.2f64..2.0, 16),
        raw_emit in prop::collection::vec(0.2f64..2.0, 16),
    ) {
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let (_, emissions) = build_emissions(k, family_idx, 0, 1, 3, &raw_emit, 0.0);
        let hmm = Hmm::new(start, transition, emissions).unwrap();
        let (_, seq) = hmm.sample(&[seq_len], seed).remove(0);

        let full_mask = (1u8 << k) - 1;
        let mut allowed = vec![false; seq_len * k];
        for t in 0..seq_len {
            let mut bits = masks[t] & full_mask;
            if bits == 0 {
                bits = 1u8 << (t % k);
            }
            for j in 0..k {
                allowed[t * k + j] = ((bits >> j) & 1) == 1;
            }
        }
        let clamp = Clamp { k, allowed };

        for imp in [Implementation::Log, Implementation::Scaled] {
            let post = hmm.posterior(&seq, Some(&clamp), imp).unwrap();
            for t in 0..seq_len {
                let mut sum = 0.0;
                for j in 0..k {
                    let g = post.gamma[(t, j)];
                    if !clamp.allowed[t * k + j] {
                        prop_assert!(
                            g == 0.0,
                            "imp {:?}: forbidden state {} at t={} had gamma={}",
                            imp,
                            j,
                            t,
                            g
                        );
                    }
                    sum += g;
                }
                prop_assert!((sum - 1.0).abs() <= 1e-10, "clamped row {} sum = {}", t, sum);
            }
        }

        for decoder in [Decoder::Viterbi, Decoder::Map, Decoder::PosteriorViterbi] {
            let path = hmm.decode(&seq, Some(&clamp), decoder).unwrap();
            prop_assert_eq!(path.len(), seq_len);
            for (t, &state) in path.iter().enumerate() {
                let s = state as usize;
                prop_assert!(
                    s < k && clamp.allowed[t * k + s],
                    "decoder {:?} chose forbidden state {} at step {}",
                    decoder,
                    s,
                    t
                );
            }
        }
    }

    // DP-5 Contract: Poisson with rate == 0.0 uses the documented 1e-300 rate floor
    // (pinned by theory.rs::poisson_density_matches_closed_form to avoid -inf collapse in EM),
    // while still rejecting non-integer and negative observations with -inf.
    #[test]
    fn dp5_poisson_zero_rate_follows_floored_contract(
        k_pos in 1u32..1000,
        frac in 0.05f64..0.95,
        other_rate in 0.1f64..20.0,
    ) {
        let zero = Emission::Poisson(Poisson {
            rate: vec![0.0],
            frozen: false,
        });
        prop_assert!(zero.validate().is_ok());
        prop_assert!((zero.log_density(&[0.0]) - (-1e-300)).abs() <= 1e-15);
        prop_assert!(zero.log_density(&[f64::NAN]) == 0.0);
        let kf = f64::from(k_pos);
        let expected_floored =
            kf * 1e-300f64.ln() - 1e-300 - transiograms_core::special::ln_gamma(kf + 1.0);
        prop_assert!(
            (zero.log_density(&[kf]) - expected_floored).abs() <= 1e-10,
            "got {} vs floored {}",
            zero.log_density(&[kf]),
            expected_floored
        );
        prop_assert_eq!(zero.log_density(&[kf + frac]), f64::NEG_INFINITY);
        prop_assert_eq!(zero.log_density(&[frac]), f64::NEG_INFINITY);
        prop_assert_eq!(zero.log_density(&[-kf]), f64::NEG_INFINITY);

        let mixed = Emission::Poisson(Poisson {
            rate: vec![0.0, other_rate],
            frozen: false,
        });
        let single = Emission::Poisson(Poisson {
            rate: vec![other_rate],
            frozen: false,
        });
        let lp_at_zero = mixed.log_density(&[0.0, kf]);
        let lp_other = single.log_density(&[kf]);
        prop_assert!(
            (lp_at_zero - lp_other).abs() <= 1e-12,
            "mixed {} vs single {}",
            lp_at_zero,
            lp_other
        );
        prop_assert!(
            (mixed.log_density(&[kf, kf]) - (lp_other + expected_floored)).abs() <= 1e-10
        );
    }

    // CE-11 Regression: Gaussian::validate rejects upper-triangular non-zeros (even 1e-14)
    // when CovarianceType::Diag or CovarianceType::Spherical.
    #[test]
    fn ce11_gaussian_validate_rejects_upper_triangular_nonzeros(
        d in 2usize..=4,
        eps_exp in -15i32..=-12,
        neg in any::<bool>(),
        pair_seed in 0usize..12,
        is_spherical in any::<bool>(),
    ) {
        let eps = 10f64.powi(eps_exp) * if neg { -1.0 } else { 1.0 };
        let mut pairs = Vec::new();
        for r in 0..d {
            for c in (r + 1)..d {
                pairs.push((r, c));
            }
        }
        let (r, c) = pairs[pair_seed % pairs.len()];
        let ct = if is_spherical {
            CovarianceType::Spherical
        } else {
            CovarianceType::Diag
        };

        // Upper-triangular only non-zero (within symmetry tolerance 1e-12).
        let mut cov_upper = Mat::identity(d, d);
        cov_upper[(r, c)] = eps;
        let g_upper = Emission::Gaussian(Gaussian {
            mean: vec![0.0; d],
            covariance: cov_upper,
            covariance_type: ct,
            frozen: false,
        });
        prop_assert!(
            matches!(g_upper.validate(), Err(Error::InvalidInput(_))),
            "expected upper-triangular eps={} at ({},{}) to be rejected for {:?}",
            eps,
            r,
            c,
            ct
        );

        // Lower-triangular only non-zero.
        let mut cov_lower = Mat::identity(d, d);
        cov_lower[(c, r)] = eps;
        let g_lower = Emission::Gaussian(Gaussian {
            mean: vec![0.0; d],
            covariance: cov_lower,
            covariance_type: ct,
            frozen: false,
        });
        prop_assert!(
            matches!(g_lower.validate(), Err(Error::InvalidInput(_))),
            "expected lower-triangular eps={} at ({},{}) to be rejected for {:?}",
            eps,
            c,
            r,
            ct
        );
    }

    // CE-12 Regression: EM with exact obj == 0.0 converges cleanly without spurious
    // Convergence("objective decreased").
    #[test]
    fn ce12_em_zero_objective_converges_cleanly(
        seq_len in 2usize..=30,
        use_scaled in any::<bool>(),
    ) {
        let mut hmm = Hmm::new(
            vec![1.0],
            Mat::from_row_slice(1, 1, &[1.0]),
            vec![Emission::Categorical(Categorical {
                probabilities: vec![1.0],
                pseudocount: 0.0,
                frozen: false,
            })],
        )
        .unwrap();
        let data = vec![Sequence {
            t: seq_len,
            d: 1,
            x: vec![0.0; seq_len],
        }];
        let ste = Params::parse("ste").unwrap();
        let none = Params::parse("").unwrap();
        let opts = FitOptions {
            max_iter: 20,
            tol: 1e-6,
            n_init: 1,
            seed: 0,
            params: ste,
            init_params: none,
            priors: Priors {
                start: 1.0,
                transition: 1.0,
                covariance: 0.0,
            },
            implementation: if use_scaled {
                Implementation::Scaled
            } else {
                Implementation::Log
            },
            ordering: Ordering::None,
        };
        let report = hmm
            .fit(&Family::Categorical { n_symbols: 1 }, &data, None, &opts)
            .unwrap();
        prop_assert!(report.converged, "1-state zero-objective EM did not converge");
        prop_assert!(!report.history.is_empty());
        for (i, &obj) in report.history.iter().enumerate() {
            prop_assert!(
                obj.is_finite() && obj.abs() <= 1e-12,
                "history[{}] = {} expected ~0.0",
                i,
                obj
            );
        }
    }
}

#[test]
fn ce11_explicit_1e14_upper_triangular_rejected() {
    for ct in [CovarianceType::Diag, CovarianceType::Spherical] {
        let mut cov = Mat::identity(2, 2);
        cov[(0, 1)] = 1e-14;
        let g = Emission::Gaussian(Gaussian {
            mean: vec![0.0, 0.0],
            covariance: cov,
            covariance_type: ct,
            frozen: false,
        });
        assert!(matches!(g.validate(), Err(Error::InvalidInput(_))));
    }
}

#[test]
fn ce12_two_state_deterministic_zero_objective_em() {
    let mut hmm = Hmm::new(
        vec![1.0, 0.0],
        Mat::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]),
        vec![
            Emission::Categorical(Categorical {
                probabilities: vec![1.0, 0.0],
                pseudocount: 0.0,
                frozen: false,
            }),
            Emission::Categorical(Categorical {
                probabilities: vec![0.0, 1.0],
                pseudocount: 0.0,
                frozen: false,
            }),
        ],
    )
    .unwrap();
    let seq = Sequence {
        t: 10,
        d: 1,
        x: vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    };
    let opts = FitOptions {
        max_iter: 20,
        tol: 1e-6,
        n_init: 1,
        seed: 0,
        params: Params::parse("ste").unwrap(),
        init_params: Params::parse("").unwrap(),
        priors: Priors {
            start: 1.0,
            transition: 1.0,
            covariance: 0.0,
        },
        implementation: Implementation::Log,
        ordering: Ordering::None,
    };
    let report = hmm
        .fit(&Family::Categorical { n_symbols: 2 }, &[seq], None, &opts)
        .unwrap();
    assert!(report.converged);
    assert!(
        report
            .history
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1e-12)
    );
}
