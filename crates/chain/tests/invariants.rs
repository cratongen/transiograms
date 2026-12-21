//! Property-based mathematical invariants and adversarial counterexample regressions for
//! `transiograms-chain`.

use proptest::prelude::*;
use transiograms_chain::{Hard, Kind, MarkovChain, Simulated, Start, Target};
use transiograms_core::{Code, Direction, Mat, ROW_TOL, RateMatrix, TransitionMatrix};

fn feasible_max_entropy_params() -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    (2usize..=5).prop_flat_map(|k| {
        if k == 2 {
            (0.15f64..=0.85, 0.2f64..=2.0)
                .prop_map(|(p0, rate)| {
                    let p = vec![p0, 1.0 - p0];
                    let lengths = vec![p[0] / rate, p[1] / rate];
                    (p, lengths)
                })
                .boxed()
        } else {
            (
                proptest::collection::vec(0.3f64..=2.0, k),
                proptest::collection::vec(0.4f64..=0.7, k),
            )
                .prop_map(move |(weights, phis)| {
                    let sum: f64 = weights.iter().sum();
                    let p: Vec<f64> = weights.into_iter().map(|w| w / sum).collect();
                    let lengths: Vec<f64> = (0..k).map(|i| p[i] / phis[i]).collect();
                    (p, lengths)
                })
                .boxed()
        }
    })
}

fn symmetric_geology_params() -> impl Strategy<Value = (Vec<f64>, Vec<f64>, Mat, usize)> {
    (3usize..=4).prop_flat_map(|k| {
        (
            proptest::collection::vec(0.3f64..=2.0, k),
            proptest::collection::vec(1.0f64..=10.0, k),
            proptest::collection::vec(0.05f64..=0.45, k * k),
        )
            .prop_map(move |(weights, lengths, alphas)| {
                let bg = k - 1;
                let sum: f64 = weights.iter().sum();
                let p: Vec<f64> = weights.into_iter().map(|w| w / sum).collect();
                let mut emb = Mat::zeros(k, k);
                for i in 0..bg {
                    for j in (i + 1)..bg {
                        let cap = (p[i] / lengths[i]).min(p[j] / lengths[j]);
                        let flux = alphas[i * k + j] * cap / k as f64;
                        emb[(i, j)] = flux * lengths[i] / p[i];
                    }
                }
                (p, lengths, emb, bg)
            })
    })
}

fn irreducible_stochastic_matrix() -> impl Strategy<Value = (TransitionMatrix, bool)> {
    (2usize..=5).prop_flat_map(|k| {
        (
            any::<bool>(),
            any::<bool>(),
            proptest::collection::vec(0.1f64..=2.0, k * k),
        )
            .prop_map(move |(embedded, det_row0, weights)| {
                let mut p = Mat::zeros(k, k);
                for i in 0..k {
                    if i == 0 && det_row0 {
                        p[(0, 1)] = 1.0;
                        continue;
                    }
                    let mut sum = 0.0;
                    for j in 0..k {
                        if embedded && i == j {
                            continue;
                        }
                        let w = weights[i * k + j];
                        p[(i, j)] = w;
                        sum += w;
                    }
                    for j in 0..k {
                        if !(embedded && i == j) {
                            p[(i, j)] /= sum;
                        }
                    }
                }
                let tm = TransitionMatrix::new(p).expect("valid stochastic matrix");
                (tm, embedded)
            })
    })
}

fn positive_stochastic_matrix() -> impl Strategy<Value = TransitionMatrix> {
    (2usize..=4).prop_flat_map(|k| {
        proptest::collection::vec(0.15f64..=2.0, k * k).prop_map(move |weights| {
            let mut p = Mat::zeros(k, k);
            for i in 0..k {
                let mut sum = 0.0;
                for j in 0..k {
                    let w = weights[i * k + j];
                    p[(i, j)] = w;
                    sum += w;
                }
                for j in 0..k {
                    p[(i, j)] /= sum;
                }
            }
            TransitionMatrix::new(p).expect("valid positive stochastic matrix")
        })
    })
}

fn irreducible_rate_matrix() -> impl Strategy<Value = RateMatrix> {
    (2usize..=4).prop_flat_map(|k| {
        (
            proptest::collection::vec(0.2f64..=2.0, k * k),
            proptest::collection::vec(0.5f64..=8.0, k),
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

fn verify_beds(beds: &(Vec<f64>, Vec<f64>, Vec<Code>), length: f64, k: usize, hard: &Hard) {
    let (froms, tos, codes) = beds;
    assert!(!froms.is_empty());
    assert_eq!(froms.len(), tos.len());
    assert_eq!(froms.len(), codes.len());
    assert!(froms[0].abs() <= 1e-12, "start {}", froms[0]);
    assert!(
        (*tos.last().unwrap() - length).abs() <= 1e-12,
        "end {}",
        tos.last().unwrap()
    );
    for i in 0..froms.len() {
        assert!(
            froms[i].is_finite() && tos[i].is_finite() && froms[i] < tos[i],
            "bad bed [{}, {}]",
            froms[i],
            tos[i]
        );
        assert!((codes[i] as usize) < k, "bad code {}", codes[i]);
        if i > 0 {
            assert!(
                (froms[i] - tos[i - 1]).abs() <= 1e-12,
                "gap between {} and {}",
                tos[i - 1],
                froms[i]
            );
        }
    }
    for h in 0..hard.codes.len() {
        let (hf, ht, hc) = (hard.from[h], hard.to[h], hard.codes[h]);
        if ht > hf {
            let mut covered = 0.0;
            for i in 0..froms.len() {
                let lo = froms[i].max(hf);
                let hi = tos[i].min(ht);
                if hi - lo > 1e-12 {
                    assert_eq!(
                        codes[i], hc,
                        "bed [{}, {}] code {} disagrees with hard [{}, {}] code {}",
                        froms[i], tos[i], codes[i], hf, ht, hc
                    );
                    covered += hi - lo;
                }
            }
            assert!(
                (covered - (ht - hf)).abs() <= 1e-10,
                "hard interval [{hf}, {ht}] coverage {covered}"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// INV-CHAIN-1 (Carle-Fogg Max-Entropy Consistency):
    /// For `RateMatrix::max_entropy(p, L)` / `MarkovChain::from_geology(..., None, ...)`:
    /// `chain.proportions == p`, `chain.mean_lengths == L`, `Q = diag(1/L) (Pi - I)`,
    /// `Q 1 = 0`, `p^T Q = 0`, and `Q.is_reversible(p, 1e-11)`.
    #[test]
    fn inv_chain_1_carle_fogg_max_entropy(
        (p, lengths) in feasible_max_entropy_params(),
    ) {
        let k = p.len();
        let q_me = RateMatrix::max_entropy(&p, &lengths).expect("feasible max_entropy");
        let chain = MarkovChain::from_geology(&p, &lengths, None, k - 1, false, Direction::Up)
            .expect("from_geology max_entropy");
        let q = chain.generator.as_ref().expect("generator present");
        let chain_l = chain.mean_lengths.as_ref().expect("mean_lengths present");
        let qm = q.matrix();
        let pi = chain.transition.matrix();
        let scale = qm.amax();

        prop_assert!(
            (qm - q_me.matrix()).amax() <= 1e-12 * scale,
            "from_geology(None) differs from RateMatrix::max_entropy"
        );
        for i in 0..k {
            prop_assert!(
                (chain.proportions[i] - p[i]).abs() <= 1e-11,
                "proportion {} = {} vs {}",
                i,
                chain.proportions[i],
                p[i]
            );
            prop_assert!(
                (chain_l[i] - lengths[i]).abs() <= 1e-11 * lengths[i],
                "mean_length {} = {} vs {}",
                i,
                chain_l[i],
                lengths[i]
            );
            let row_sum: f64 = qm.row(i).sum();
            prop_assert!(
                row_sum.abs() <= ROW_TOL * scale,
                "Q row {} sums to {}",
                i,
                row_sum
            );
            for j in 0..k {
                let expected = (if i == j { -1.0 } else { pi[(i, j)] }) / lengths[i];
                prop_assert!(
                    (qm[(i, j)] - expected).abs() <= 1e-11 * scale,
                    "Q[{}, {}] = {} vs diag(1/L)(Pi - I) = {}",
                    i,
                    j,
                    qm[(i, j)],
                    expected
                );
            }
        }
        for j in 0..k {
            let bal: f64 = (0..k).map(|i| p[i] * qm[(i, j)]).sum();
            prop_assert!(
                bal.abs() <= 1e-11 * scale,
                "p^T Q col {} = {}",
                j,
                bal
            );
        }
        prop_assert!(
            q.is_reversible(&p, 1e-11),
            "max-entropy generator must be reversible under p"
        );
    }

    /// INV-CHAIN-1 (Carle-Fogg Symmetric Embedded Consistency):
    /// For `MarkovChain::from_geology(p, L, Some(emb), bg, true, ...)`:
    /// `chain.proportions == p`, non-background `mean_lengths == L`, `Q = diag(1/L_chain)(Pi - I)`,
    /// `Q 1 = 0`, `p^T Q = 0`, and `Q.is_reversible(p, 1e-11)`.
    #[test]
    fn inv_chain_1_carle_fogg_symmetric_embedded(
        (p, lengths, emb, bg) in symmetric_geology_params(),
    ) {
        let k = p.len();
        let chain = MarkovChain::from_geology(&p, &lengths, Some(&emb), bg, true, Direction::Up)
            .expect("valid symmetric geology chain");
        let q = chain.generator.as_ref().expect("generator present");
        let chain_l = chain.mean_lengths.as_ref().expect("mean_lengths present");
        let qm = q.matrix();
        let pi = chain.transition.matrix();
        let scale = qm.amax();

        for i in 0..k {
            prop_assert!(
                (chain.proportions[i] - p[i]).abs() <= 1e-11,
                "proportion {} = {} vs {}",
                i,
                chain.proportions[i],
                p[i]
            );
            if i != bg {
                prop_assert!(
                    (chain_l[i] - lengths[i]).abs() <= 1e-11 * lengths[i],
                    "non-bg mean_length {} = {} vs {}",
                    i,
                    chain_l[i],
                    lengths[i]
                );
            }
            let row_sum: f64 = qm.row(i).sum();
            prop_assert!(
                row_sum.abs() <= ROW_TOL * scale,
                "Q row {} sums to {}",
                i,
                row_sum
            );
            for j in 0..k {
                let expected = (if i == j { -1.0 } else { pi[(i, j)] }) / chain_l[i];
                prop_assert!(
                    (qm[(i, j)] - expected).abs() <= 1e-11 * scale,
                    "Q[{}, {}] = {} vs diag(1/L)(Pi - I) = {}",
                    i,
                    j,
                    qm[(i, j)],
                    expected
                );
            }
        }
        for j in 0..k {
            let bal: f64 = (0..k).map(|i| p[i] * qm[(i, j)]).sum();
            prop_assert!(
                bal.abs() <= 1e-11 * scale,
                "p^T Q col {} = {}",
                j,
                bal
            );
        }
        prop_assert!(
            q.is_reversible(&p, 1e-11),
            "symmetric geology generator must be reversible under p"
        );
    }

    /// INV-CHAIN-2 (Entropy Bounds):
    /// Entropies (in bits, `log2`) satisfy `0 <= post[i] <= max <= log2(k)`,
    /// `0 <= post_normalized[i] <= 1`, `0 <= pre_normalized[i] <= 1`, `0 <= chain <= max`,
    /// and never produce `-0.0`.
    #[test]
    fn inv_chain_2_entropy_bounds(
        (tm, embedded) in irreducible_stochastic_matrix(),
    ) {
        let kind = if embedded {
            Kind::Embedded
        } else {
            Kind::Fixed { step: 1.0 }
        };
        let chain = MarkovChain::from_transition(tm, kind, None, Direction::Up)
            .expect("valid irreducible chain");
        let k = chain.k();
        let ent = chain.entropy().expect("entropy succeeds");
        let expected_max = ((k - usize::from(embedded)) as f64).log2();
        let max_bits = (k as f64).log2();

        prop_assert!(
            (ent.max - expected_max).abs() <= 1e-12,
            "ent.max {} != expected {}",
            ent.max,
            expected_max
        );
        prop_assert!(
            !ent.max.is_sign_negative() && ent.max.is_finite(),
            "ent.max {} invalid",
            ent.max
        );
        prop_assert!(
            !ent.chain.is_sign_negative() && ent.chain <= ent.max + 1e-12,
            "ent.chain {} outside [0, {}]",
            ent.chain,
            ent.max
        );

        for i in 0..k {
            let po = ent.post[i];
            let pr = ent.pre[i];
            let pon = ent.post_normalized[i];
            let prn = ent.pre_normalized[i];
            prop_assert!(
                po.is_finite() && !po.is_sign_negative() && po <= ent.max + 1e-12 && po <= max_bits + 1e-12,
                "post[{}] = {} outside [0, {}]",
                i,
                po,
                ent.max
            );
            prop_assert!(
                pr.is_finite() && !pr.is_sign_negative() && pr <= ent.max + 1e-12 && pr <= max_bits + 1e-12,
                "pre[{}] = {} outside [0, {}]",
                i,
                pr,
                ent.max
            );
            prop_assert!(
                pon.is_finite() && !pon.is_sign_negative() && pon <= 1.0 + 1e-12,
                "post_normalized[{}] = {} outside [0, 1]",
                i,
                pon
            );
            prop_assert!(
                prn.is_finite() && !prn.is_sign_negative() && prn <= 1.0 + 1e-12,
                "pre_normalized[{}] = {} outside [0, 1]",
                i,
                prn
            );
        }
    }

    /// CE-9 (Property): `MarkovChain::transition_at` on a fixed chain with generator at huge `h`
    /// (`h / step > u64::MAX as f64`) returns a stochastic matrix matching stationary `p`.
    #[test]
    fn ce_9_fixed_transition_at_huge_lag_prop(
        q in irreducible_rate_matrix(),
        step_scale in 0.05f64..=0.4,
        log10_h in 22.0f64..=100.0,
    ) {
        let k = q.k();
        let mu = (0..k).map(|i| q.matrix()[(i, i)].abs()).fold(0.0f64, f64::max);
        let step = step_scale / mu;
        let p = q.transition(step);
        let chain = MarkovChain::from_transition(p, Kind::Fixed { step }, None, Direction::Up)
            .expect("fixed chain from small-lag exp(Q step)");
        prop_assert!(chain.generator.is_some(), "expected exact generator");

        let h = 10f64.powf(log10_h);
        prop_assert!(h / step > u64::MAX as f64, "h/step must exceed u64::MAX");
        let t = chain.transition_at(h).expect("transition_at huge lag");
        for i in 0..k {
            let row_sum: f64 = t.matrix().row(i).sum();
            prop_assert!(
                (row_sum - 1.0).abs() <= ROW_TOL,
                "row {} sum {} != 1",
                i,
                row_sum
            );
            for j in 0..k {
                let v = t.matrix()[(i, j)];
                prop_assert!(
                    v.is_finite() && (0.0..=(1.0 + 1e-15)).contains(&v),
                    "entry ({}, {}) = {} invalid",
                    i,
                    j,
                    v
                );
                prop_assert!(
                    (v - chain.proportions[j]).abs() <= 1e-10,
                    "entry ({}, {}) = {} vs stationary {}",
                    i,
                    j,
                    v,
                    chain.proportions[j]
                );
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// INV-CHAIN-3 (Discrete Bridge Exact Conditioning):
    /// Every hard step code is honored and all simulated codes lie in `0..k`.
    #[test]
    fn inv_chain_3_discrete_bridge_exact_conditioning(
        tm in positive_stochastic_matrix(),
        len in 8usize..=24,
        raw_pos in proptest::collection::vec(0usize..24, 1..=4),
        raw_codes in proptest::collection::vec(0u32..4, 4),
        seed in any::<u64>(),
    ) {
        let k = tm.k();
        let chain = MarkovChain::from_transition(tm, Kind::Fixed { step: 1.0 }, None, Direction::Up)
            .expect("valid fixed chain");

        let mut positions: Vec<usize> = raw_pos.into_iter().map(|p| p % len).collect();
        positions.sort_unstable();
        positions.dedup();
        let codes: Vec<Code> = positions
            .iter()
            .enumerate()
            .map(|(i, _)| (raw_codes[i] as usize % k) as Code)
            .collect();
        let coords: Vec<f64> = positions.iter().map(|&p| p as f64).collect();
        let hard = Hard {
            from: coords.clone(),
            to: coords,
            codes: codes.clone(),
        };

        let sim = chain
            .simulate(Target::Steps(len), &hard, Start::Stationary, 4, seed)
            .expect("discrete bridge simulation succeeds");
        let Simulated::Codes(reals) = sim else {
            return Err(TestCaseError::fail("expected Simulated::Codes"));
        };
        prop_assert_eq!(reals.len(), 4, "expected 4 realizations, got {}", reals.len());
        for (r_idx, r) in reals.iter().enumerate() {
            prop_assert_eq!(r.len(), len, "realization {} len {} != {}", r_idx, r.len(), len);
            for (t, &c) in r.iter().enumerate() {
                prop_assert!((c as usize) < k, "realization {} pos {} invalid code {}", r_idx, t, c);
            }
            for (&pos, &hc) in positions.iter().zip(&codes) {
                prop_assert_eq!(
                    r[pos],
                    hc,
                    "realization {} pos {} got {} expected hard {}",
                    r_idx,
                    pos,
                    r[pos],
                    hc
                );
            }
        }
    }

    /// INV-CHAIN-3 (Continuous Bridge Exact Conditioning):
    /// Every hard interval is honored, beds cover `[0, length]` contiguously, and all codes lie
    /// in `0..k`.
    #[test]
    fn inv_chain_3_continuous_bridge_exact_conditioning(
        q in irreducible_rate_matrix(),
        gaps in proptest::collection::vec(0.2f64..=1.5, 4),
        widths in proptest::collection::vec(0.2f64..=1.2, 3),
        n_hard in 1usize..=3,
        raw_codes in proptest::collection::vec(0u32..4, 3),
        seed in any::<u64>(),
    ) {
        let k = q.k();
        let chain = MarkovChain::from_rates(q, Direction::Up).expect("valid continuous chain");

        let mut from = Vec::with_capacity(n_hard);
        let mut to = Vec::with_capacity(n_hard);
        let mut codes = Vec::with_capacity(n_hard);
        let mut cursor = gaps[0];
        for i in 0..n_hard {
            let a = cursor;
            let b = a + widths[i];
            from.push(a);
            to.push(b);
            codes.push((raw_codes[i] as usize % k) as Code);
            cursor = b + gaps[i + 1];
        }
        let length = cursor;
        let hard = Hard { from, to, codes };

        let sim = chain
            .simulate(Target::Length(length), &hard, Start::Stationary, 4, seed)
            .expect("continuous bridge simulation succeeds");
        let Simulated::Beds(reals) = sim else {
            return Err(TestCaseError::fail("expected Simulated::Beds"));
        };
        prop_assert_eq!(reals.len(), 4, "expected 4 realizations, got {}", reals.len());
        for beds in &reals {
            verify_beds(beds, length, k, &hard);
        }
    }
}

/// CE-8: Continuous bridge with zero-length (`mt == 0.0`) and tiny-length (`mt ~ 1e-12`)
/// intervals never produces NaN or panics.
#[test]
fn ce_8_continuous_bridge_zero_and_tiny_intervals() {
    let q = RateMatrix::new(Mat::from_row_slice(
        3,
        3,
        &[-0.25, 0.15, 0.10, 0.35, -0.5, 0.15, 0.1, 0.375, -0.475],
    ))
    .expect("valid generator");
    let chain = MarkovChain::from_rates(q, Direction::Up).expect("valid continuous chain");

    // Subnormal gap: `length > 0.0` while `mu * length == 0.0`, directly hitting the `mt == 0.0`
    // guard in `Bridge::draw`.
    let subnormal = f64::from_bits(1);
    let hard_mt_zero = Hard {
        from: vec![0.0, subnormal],
        to: vec![0.0, 1.0],
        codes: vec![0, 0],
    };
    let Simulated::Beds(reals) = chain
        .simulate(Target::Length(2.0), &hard_mt_zero, Start::Stationary, 4, 7)
        .expect("mt == 0.0 bridge succeeds")
    else {
        panic!("expected Simulated::Beds");
    };
    for beds in &reals {
        verify_beds(beds, 2.0, 3, &hard_mt_zero);
    }

    // Tiny gap `1e-12` with matching endpoints and with differing endpoints.
    for (end_code, seed) in [(0, 11u64), (1, 13u64)] {
        let hard_tiny = Hard {
            from: vec![0.0, 1.0 + 1e-12],
            to: vec![1.0, 2.0],
            codes: vec![0, end_code],
        };
        let Simulated::Beds(reals) = chain
            .simulate(Target::Length(2.0), &hard_tiny, Start::Stationary, 4, seed)
            .expect("tiny-interval bridge succeeds")
        else {
            panic!("expected Simulated::Beds");
        };
        for beds in &reals {
            verify_beds(beds, 2.0, 3, &hard_tiny);
        }
    }

    // Touching intervals with exact zero gap.
    let hard_touching = Hard {
        from: vec![0.0, 1.0],
        to: vec![1.0, 2.0],
        codes: vec![0, 2],
    };
    let Simulated::Beds(reals) = chain
        .simulate(
            Target::Length(2.0),
            &hard_touching,
            Start::Stationary,
            4,
            17,
        )
        .expect("touching-interval simulation succeeds")
    else {
        panic!("expected Simulated::Beds");
    };
    for beds in &reals {
        verify_beds(beds, 2.0, 3, &hard_touching);
    }
}

/// CE-9: `MarkovChain::transition_at` on a fixed chain with generator at huge `h`
/// (`h / step > u64::MAX as f64`, e.g. `1e25`) does not saturate to `u64::MAX` or panic,
/// and returns a stochastic matrix matching stationary `p`.
#[test]
fn ce_9_fixed_chain_transition_at_huge_lag() {
    let q = RateMatrix::new(Mat::from_row_slice(
        3,
        3,
        &[-0.25, 0.15, 0.10, 0.35, -0.5, 0.15, 0.1, 0.375, -0.475],
    ))
    .expect("valid generator");
    let step = 0.5;
    let p = q.transition(step);
    let chain = MarkovChain::from_transition(p, Kind::Fixed { step }, None, Direction::Up)
        .expect("valid fixed chain");
    assert!(chain.generator.is_some());

    for h in [1e22, 1e25, 1e30, 1e100, 1e300] {
        let t = chain
            .transition_at(h)
            .expect("transition_at huge lag succeeds");
        for i in 0..3 {
            let row_sum: f64 = t.matrix().row(i).sum();
            assert!(
                (row_sum - 1.0).abs() <= ROW_TOL,
                "h={h}, row {i}: {row_sum}"
            );
            for j in 0..3 {
                let v = t.matrix()[(i, j)];
                assert!(v.is_finite() && (0.0..=(1.0 + 1e-15)).contains(&v));
                assert!(
                    (v - chain.proportions[j]).abs() <= 1e-10,
                    "h={h}, ({i},{j}): {v} vs {}",
                    chain.proportions[j]
                );
            }
        }
    }
}
