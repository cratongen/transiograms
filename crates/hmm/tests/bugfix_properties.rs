//! Property-based regression tests generalizing historical bug fixes in `transiograms-hmm`.

use proptest::prelude::*;
use transiograms_core::{Error, Mat, Stream};
use transiograms_hmm::{
    Categorical, CovarianceType, Emission, Family, FitOptions, Gaussian, Hmm, Implementation,
    Ordering, Params, Poisson, Priors, Sequence,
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

fn make_diag_gaussian(mean: Vec<f64>, vars: &[f64], frozen: bool) -> Emission {
    let d = mean.len();
    let covariance = Mat::from_fn(d, d, |i, j| if i == j { vars[i] } else { 0.0 });
    Emission::Gaussian(Gaussian {
        mean,
        covariance,
        covariance_type: CovarianceType::Diag,
        frozen,
    })
}

fn emission_bit_equal(a: &Emission, b: &Emission) -> bool {
    match (a, b) {
        (Emission::Gaussian(ga), Emission::Gaussian(gb)) => {
            ga.frozen == gb.frozen
                && ga.covariance_type == gb.covariance_type
                && ga.mean.len() == gb.mean.len()
                && ga
                    .mean
                    .iter()
                    .zip(&gb.mean)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                && ga.covariance.shape() == gb.covariance.shape()
                && ga
                    .covariance
                    .iter()
                    .zip(gb.covariance.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        }
        (Emission::Categorical(ca), Emission::Categorical(cb)) => {
            ca.frozen == cb.frozen
                && ca.pseudocount.to_bits() == cb.pseudocount.to_bits()
                && ca.probabilities.len() == cb.probabilities.len()
                && ca
                    .probabilities
                    .iter()
                    .zip(&cb.probabilities)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        }
        _ => a == b,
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

    // Commit 70f578a: fix(hmm): address review findings in emissions, forward-backward, Viterbi and EM
    // Property 1: Poisson log_density returns -inf on non-integer or negative inputs, and both
    // the direct (lam < 10) and PTRS (lam >= 10) samplers produce non-negative integers.
    #[test]
    fn poisson_non_integer_density_and_ptrs_sampling(
        lam in 0.1f64..50.0,
        lam_direct in 0.5f64..9.5,
        lam_ptrs in 10.0f64..40.0,
        k_int in 0u32..40,
        frac in 0.05f64..0.95,
        neg in -50.0f64..-0.01,
        seed in any::<u64>(),
    ) {
        let non_int = f64::from(k_int) + frac;
        let single = Emission::Poisson(Poisson {
            rate: vec![lam],
            frozen: false,
        });
        prop_assert_eq!(single.log_density(&[non_int]), f64::NEG_INFINITY);
        prop_assert_eq!(single.log_density(&[neg]), f64::NEG_INFINITY);

        let multi = Emission::Poisson(Poisson {
            rate: vec![lam, lam_direct],
            frozen: false,
        });
        prop_assert_eq!(multi.log_density(&[f64::from(k_int), non_int]), f64::NEG_INFINITY);
        prop_assert_eq!(multi.log_density(&[neg, f64::from(k_int)]), f64::NEG_INFINITY);
        prop_assert!(multi.log_density(&[f64::from(k_int), f64::from(k_int)]).is_finite());

        let sampler = Emission::Poisson(Poisson {
            rate: vec![lam_direct, lam_ptrs],
            frozen: false,
        });
        let mut rng = Stream::new(seed, &[0]);
        for _ in 0..16 {
            let draw = sampler.sample(&mut rng);
            prop_assert_eq!(draw.len(), 2);
            for v in draw {
                prop_assert!(v.is_finite() && v >= 0.0 && v.fract() == 0.0);
            }
        }
    }

    // Commit 70f578a: fix(hmm): address review findings in emissions, forward-backward, Viterbi and EM
    // Property 2a: Frozen Gaussian emissions remain bit-for-bit unchanged across multi-restart EM
    // even when init_params.emission is true (with Ordering::None).
    #[test]
    fn frozen_gaussian_emissions_preserved_across_restarts(
        k in 2usize..=3,
        d in 1usize..=2,
        n_init in 2usize..=3,
        seed in any::<u64>(),
        frozen_bits in 1u8..8u8,
        raw_start in prop::collection::vec(0.2f64..2.0, 3),
        raw_trans in prop::collection::vec(0.2f64..2.0, 9),
        mean_offsets in prop::collection::vec(-0.5f64..0.5, 6),
        vars in prop::collection::vec(0.5f64..2.0, 6),
    ) {
        let mut frozen_flags: Vec<bool> = (0..k).map(|j| ((frozen_bits >> j) & 1) == 1).collect();
        if !frozen_flags.iter().any(|&f| f) {
            frozen_flags[0] = true;
        }
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let emissions: Vec<Emission> = (0..k)
            .map(|j| {
                let mean: Vec<f64> = (0..d)
                    .map(|c| j as f64 * 3.0 + mean_offsets[j * d + c])
                    .collect();
                let state_vars = &vars[j * d..(j + 1) * d];
                make_diag_gaussian(mean, state_vars, frozen_flags[j])
            })
            .collect();
        let mut hmm = Hmm::new(start, transition, emissions).unwrap();
        let orig_emissions = hmm.emissions.clone();
        let data: Vec<Sequence> = hmm.sample(&[40, 40], seed).into_iter().map(|p| p.1).collect();
        let ste = Params::parse("ste").unwrap();
        let opts = FitOptions {
            max_iter: 15,
            tol: 1e-6,
            n_init,
            seed,
            params: ste,
            init_params: ste,
            priors: Priors::default(),
            implementation: Implementation::Log,
            ordering: Ordering::None,
        };
        let family = Family::Gaussian {
            covariance_type: CovarianceType::Diag,
        };
        hmm.fit(&family, &data, None, &opts).unwrap();
        for (j, &is_frozen) in frozen_flags.iter().enumerate() {
            if is_frozen {
                prop_assert!(
                    emission_bit_equal(&hmm.emissions[j], &orig_emissions[j]),
                    "frozen Gaussian state {j} changed: {:?} vs {:?}",
                    hmm.emissions[j],
                    orig_emissions[j]
                );
            }
        }
    }

    // Commit 70f578a: fix(hmm): address review findings in emissions, forward-backward, Viterbi and EM
    // Property 2b: Frozen Categorical emissions remain bit-for-bit unchanged across multi-restart
    // EM even when init_params.emission is true (with Ordering::None).
    #[test]
    fn frozen_categorical_emissions_preserved_across_restarts(
        k in 2usize..=3,
        n_symbols in 2usize..=4,
        n_init in 2usize..=3,
        seed in any::<u64>(),
        frozen_bits in 1u8..8u8,
        pseudocount in 0.0f64..2.0,
        raw_start in prop::collection::vec(0.2f64..2.0, 3),
        raw_trans in prop::collection::vec(0.2f64..2.0, 9),
        raw_emit in prop::collection::vec(0.2f64..2.0, 12),
    ) {
        let mut frozen_flags: Vec<bool> = (0..k).map(|j| ((frozen_bits >> j) & 1) == 1).collect();
        if !frozen_flags.iter().any(|&f| f) {
            frozen_flags[0] = true;
        }
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let emissions: Vec<Emission> = (0..k)
            .map(|j| {
                Emission::Categorical(Categorical {
                    probabilities: normalize_simplex(&raw_emit[j * n_symbols..(j + 1) * n_symbols]),
                    pseudocount,
                    frozen: frozen_flags[j],
                })
            })
            .collect();
        let mut hmm = Hmm::new(start, transition, emissions).unwrap();
        let orig_emissions = hmm.emissions.clone();
        let data: Vec<Sequence> = hmm.sample(&[40, 40], seed).into_iter().map(|p| p.1).collect();
        let ste = Params::parse("ste").unwrap();
        let opts = FitOptions {
            max_iter: 15,
            tol: 1e-6,
            n_init,
            seed,
            params: ste,
            init_params: ste,
            priors: Priors::default(),
            implementation: Implementation::Log,
            ordering: Ordering::None,
        };
        let family = Family::Categorical { n_symbols };
        hmm.fit(&family, &data, None, &opts).unwrap();
        for (j, &is_frozen) in frozen_flags.iter().enumerate() {
            if is_frozen {
                prop_assert!(
                    emission_bit_equal(&hmm.emissions[j], &orig_emissions[j]),
                    "frozen Categorical state {j} changed: {:?} vs {:?}",
                    hmm.emissions[j],
                    orig_emissions[j]
                );
            }
        }
    }

    // Commit 70f578a: fix(hmm): address review findings in emissions, forward-backward, Viterbi and EM
    // Property 3: Log and Scaled forward-backward passes agree on log_likelihood, gamma, and
    // xi_sum (including sequences with NaN missing rows), and absurd draw counts or sequence
    // lengths return Err(Error::InvalidInput(_)) before allocating.
    #[test]
    fn log_and_scaled_pass_equivalence_and_size_guards(
        k in 2usize..=3,
        seq_len in 5usize..=18,
        is_categorical in any::<bool>(),
        seed in any::<u64>(),
        nan_idx in 0usize..5,
        partial_idx in 0usize..5,
        absurd_n in (1usize << 48)..=usize::MAX,
        absurd_t in (1usize << 48)..=(usize::MAX / 4),
        raw_start in prop::collection::vec(0.2f64..2.0, 3),
        raw_trans in prop::collection::vec(0.2f64..2.0, 9),
        raw_emit in prop::collection::vec(0.2f64..2.0, 9),
    ) {
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let emissions: Vec<Emission> = if is_categorical {
            (0..k)
                .map(|j| {
                    Emission::Categorical(Categorical {
                        probabilities: normalize_simplex(&raw_emit[j * 3..(j + 1) * 3]),
                        pseudocount: 0.0,
                        frozen: false,
                    })
                })
                .collect()
        } else {
            (0..k)
                .map(|j| {
                    let mean = vec![j as f64 * 2.0 + raw_emit[j], raw_emit[j + 3]];
                    let vars = [0.5 + raw_emit[j], 0.5 + raw_emit[j + 3]];
                    make_diag_gaussian(mean, &vars, false)
                })
                .collect()
        };
        let hmm = Hmm::new(start, transition, emissions).unwrap();
        let (_, mut seq) = hmm.sample(&[seq_len], seed).remove(0);

        let missing_row = nan_idx % seq_len;
        for c in 0..seq.d {
            seq.x[missing_row * seq.d + c] = f64::NAN;
        }
        if seq.d > 1 {
            let partial_row = (partial_idx + 1) % seq_len;
            seq.x[partial_row * seq.d] = f64::NAN;
        }

        let log_post = hmm.posterior(&seq, None, Implementation::Log).unwrap();
        let scaled_post = hmm.posterior(&seq, None, Implementation::Scaled).unwrap();
        let log_ll = hmm.log_likelihood(&seq, None, Implementation::Log).unwrap();
        let scaled_ll = hmm.log_likelihood(&seq, None, Implementation::Scaled).unwrap();

        let ll_tol = 1e-9 * (1.0 + log_post.log_likelihood.abs());
        prop_assert!((log_post.log_likelihood - scaled_post.log_likelihood).abs() <= ll_tol);
        prop_assert!((log_ll - log_post.log_likelihood).abs() <= ll_tol);
        prop_assert!((scaled_ll - scaled_post.log_likelihood).abs() <= ll_tol);
        prop_assert!(max_abs_diff(&log_post.gamma, &scaled_post.gamma) <= 1e-9);
        let xi_tol = 1e-9 * (1.0 + log_post.xi_sum.amax());
        prop_assert!(max_abs_diff(&log_post.xi_sum, &scaled_post.xi_sum) <= xi_tol);
        let ent_tol = 1e-8 * (1.0 + log_post.entropy.abs());
        prop_assert!((log_post.entropy - scaled_post.entropy).abs() <= ent_tol);

        // Pre-allocation guards: absurd draw counts and absurd/overflowing sequence lengths.
        prop_assert!(matches!(
            hmm.sample_posterior(&seq, None, absurd_n, seed, 0),
            Err(Error::InvalidInput(_))
        ));
        let bad_len = Sequence {
            t: absurd_t,
            d: seq.d,
            x: Vec::new(),
        };
        prop_assert!(matches!(
            hmm.log_likelihood(&bad_len, None, Implementation::Log),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            hmm.posterior(&bad_len, None, Implementation::Scaled),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            hmm.viterbi(&bad_len, None),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            hmm.sample_posterior(&bad_len, None, 1, seed, 0),
            Err(Error::InvalidInput(_))
        ));
        let overflow_seq = Sequence {
            t: usize::MAX / 2 + 1,
            d: 2,
            x: Vec::new(),
        };
        prop_assert!(matches!(
            hmm.log_likelihood(&overflow_seq, None, Implementation::Log),
            Err(Error::InvalidInput(_))
        ));
    }

    // Commit 0e4664f: fix(hmm): keep categorical pseudocounts when restarts reinitialise emissions
    // Property 4: Multi-restart Hmm::fit with init_params.emission = true preserves categorical
    // pseudocounts on every state, keeping all emission probabilities strictly positive even for
    // symbols that never appear in the data.
    #[test]
    fn categorical_pseudocounts_preserved_across_restarts(
        k in 2usize..=3,
        n_symbols in 3usize..=5,
        n_init in 2usize..=3,
        seed in any::<u64>(),
        pseudocounts in prop::collection::vec(0.1f64..5.0, 3),
        raw_start in prop::collection::vec(0.2f64..2.0, 3),
        raw_trans in prop::collection::vec(0.2f64..2.0, 9),
        raw_emit in prop::collection::vec(0.2f64..2.0, 15),
    ) {
        let start = normalize_simplex(&raw_start[..k]);
        let transition = make_transition(k, &raw_trans);
        let emissions: Vec<Emission> = (0..k)
            .map(|j| {
                Emission::Categorical(Categorical {
                    probabilities: normalize_simplex(&raw_emit[j * n_symbols..(j + 1) * n_symbols]),
                    pseudocount: pseudocounts[j],
                    frozen: false,
                })
            })
            .collect();
        let mut hmm = Hmm::new(start, transition, emissions).unwrap();

        // Remap the last symbol to 0 so symbol `n_symbols - 1` is completely unobserved.
        let unobserved = n_symbols - 1;
        let mut data: Vec<Sequence> = hmm.sample(&[40, 40], seed).into_iter().map(|p| p.1).collect();
        for seq in &mut data {
            for v in &mut seq.x {
                if (*v as usize) == unobserved {
                    *v = 0.0;
                }
            }
        }

        let ste = Params::parse("ste").unwrap();
        let opts = FitOptions {
            max_iter: 15,
            tol: 1e-6,
            n_init,
            seed,
            params: ste,
            init_params: ste,
            priors: Priors::default(),
            implementation: Implementation::Log,
            ordering: Ordering::None,
        };
        hmm.fit(&Family::Categorical { n_symbols }, &data, None, &opts)
            .unwrap();

        for j in 0..k {
            let Emission::Categorical(c) = &hmm.emissions[j] else {
                return Err(TestCaseError::fail(format!(
                    "expected Categorical emission, got {:?}",
                    hmm.emissions[j]
                )));
            };
            prop_assert_eq!(c.pseudocount.to_bits(), pseudocounts[j].to_bits());
            prop_assert_eq!(c.probabilities.len(), n_symbols);
            let sum: f64 = c.probabilities.iter().sum();
            prop_assert!((sum - 1.0).abs() <= 1e-11);
            for &p in &c.probabilities {
                prop_assert!(p.is_finite() && p > 0.0);
            }
        }
    }
}
