//! Mathematical invariant tests and adversarial counterexample regressions for `transiograms-tpsim`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use proptest::prelude::*;
use transiograms_core::{Code, Error, Grid, MISSING, Mat, RateMatrix, Snapped, Stream};
use transiograms_tpsim::{
    Options, QuenchOptions, cokrige, objective, predict, quench, quench_lags, simulate,
};
use transiograms_transiogram::TransitionModel;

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

/// Builds a valid 3D `TransitionModel` for `k in 2..=3` whose interpolated rate matrices along
/// every 3D lag are guaranteed valid.
fn build_model(
    k: usize,
    raw_p: &[f64],
    raw_sym: &[f64],
    cycle: f64,
    axis_scales: [f64; 3],
    rotation: [f64; 3],
) -> TransitionModel {
    let proportions = normalize_simplex(&raw_p[..k]);
    let mut flow = Mat::zeros(k, k);
    let mut idx = 0;
    for i in 0..k {
        for j in (i + 1)..k {
            let s = raw_sym[idx];
            flow[(i, j)] = s;
            flow[(j, i)] = s;
            idx += 1;
        }
    }
    if k >= 3 {
        for i in 0..k {
            flow[(i, (i + 1) % k)] += cycle;
        }
    }
    let base_q = Mat::from_fn(k, k, |i, j| {
        if i == j {
            -(0..k)
                .filter(|&m| m != i)
                .map(|m| flow[(i, m)] / proportions[i])
                .sum::<f64>()
        } else {
            flow[(i, j)] / proportions[i]
        }
    });
    let rates: [RateMatrix; 3] =
        std::array::from_fn(|a| RateMatrix::new(&base_q * axis_scales[a]).unwrap());
    TransitionModel::new(proportions, rates, rotation, 0).unwrap()
}

fn build_snapped(n_cells: usize, k: usize, raw: &[(usize, usize)]) -> Snapped {
    let mut by_cell: BTreeMap<usize, Code> = BTreeMap::new();
    for &(c, code) in raw {
        by_cell.insert(c % n_cells, (code % k) as Code);
    }
    Snapped {
        cells: by_cell.keys().copied().collect(),
        codes: by_cell.values().copied().collect(),
        conflicts: 0,
        outside: 0,
    }
}

fn pool_one() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
    })
}

fn pool_four() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // INV-TPSIM-1 (Cokriging Sum-to-1 & Exact Hard Interpolation):
    // For random 2..=3-state TransitionModels and random 2D/3D neighbour sets, cokrige raw
    // probabilities sum to 1.0 within 1e-9, and placing a datum at [0, 0, 0] returns
    // [..., 1.0, ...].
    #[test]
    fn inv_tpsim_1_cokriging_sum_to_one_and_exact_hard_interpolation(
        k in 2usize..=3,
        is_2d in any::<bool>(),
        raw_p in prop::collection::vec(0.25f64..2.0, 3),
        raw_sym in prop::collection::vec(0.6f64..1.5, 3),
        cycle in 0.0f64..0.2,
        axis_scales in prop::array::uniform3(0.2f64..0.8),
        rotation in prop::array::uniform3(-45.0f64..45.0),
        raw_pts in prop::collection::vec((-4i32..=4, -4i32..=4, -4i32..=4, 0usize..3), 1..=8),
        hard_code_raw in 0usize..3,
        hard_at_end in any::<bool>(),
    ) {
        let model = build_model(k, &raw_p, &raw_sym, cycle, axis_scales, rotation);

        // Deduplicate integer lattice offsets and exclude the origin [0, 0, 0].
        let mut seen: BTreeSet<[i32; 3]> = BTreeSet::new();
        let mut data: Vec<([f64; 3], Code)> = Vec::new();
        for (ix, iy, iz, c) in raw_pts {
            let key = if is_2d { [ix, iy, 0] } else { [ix, iy, iz] };
            if key == [0, 0, 0] || !seen.insert(key) {
                continue;
            }
            let pt = [
                f64::from(key[0]) * 0.7,
                f64::from(key[1]) * 0.7,
                f64::from(key[2]) * 0.7,
            ];
            data.push((pt, (c % k) as Code));
        }
        if data.is_empty() {
            data.push(([0.7, 0.0, 0.0], 0));
        }

        // Empty data returns model proportions.
        let prior = cokrige(&model, &[], [0.0, 0.0, 0.0], 1e-8).unwrap();
        prop_assert_eq!(prior.len(), k);
        for j in 0..k {
            prop_assert!(
                (prior[j] - model.proportions[j]).abs() <= 1e-12,
                "empty cokrige[{}]={} vs proportion {}",
                j,
                prior[j],
                model.proportions[j]
            );
        }

        // Raw cokriging probabilities sum to 1.0 within 1e-9.
        let raw = cokrige(&model, &data, [0.0, 0.0, 0.0], 1e-8).unwrap();
        prop_assert_eq!(raw.len(), k);
        for (j, &v) in raw.iter().enumerate() {
            prop_assert!(v.is_finite(), "raw cokrige[{}] = {} is not finite", j, v);
        }
        let raw_sum: f64 = raw.iter().sum();
        prop_assert!(
            (raw_sum - 1.0).abs() <= 1e-9,
            "raw cokrige sum = {} (diff {})",
            raw_sum,
            (raw_sum - 1.0).abs()
        );

        // Exact hard interpolation at [0, 0, 0] alone and alongside other neighbours.
        let hard_code = (hard_code_raw % k) as Code;
        let alone = cokrige(&model, &[([0.0, 0.0, 0.0], hard_code)], [0.0, 0.0, 0.0], 1e-8)
            .unwrap();
        for (j, &p) in alone.iter().enumerate() {
            let expected = if j == hard_code as usize { 1.0 } else { 0.0 };
            prop_assert!(
                (p - expected).abs() <= 1e-9,
                "single hard interp[{}] = {}, expected {}",
                j,
                p,
                expected
            );
        }

        let mut with_hard = data;
        if hard_at_end {
            with_hard.push(([0.0, 0.0, 0.0], hard_code));
        } else {
            with_hard.insert(0, ([0.0, 0.0, 0.0], hard_code));
        }
        let interp = cokrige(&model, &with_hard, [0.0, 0.0, 0.0], 1e-8).unwrap();
        let interp_sum: f64 = interp.iter().sum();
        prop_assert!(
            (interp_sum - 1.0).abs() <= 1e-9,
            "hard interp sum = {}",
            interp_sum
        );
        for (j, &p) in interp.iter().enumerate() {
            let expected = if j == hard_code as usize { 1.0 } else { 0.0 };
            prop_assert!(
                (p - expected).abs() <= 1e-9,
                "hard interp[{}] = {}, expected {}",
                j,
                p,
                expected
            );
        }
    }

    // INV-TPSIM-2 (Quenching Monotonicity, Incremental Delta Exactness & Freeze Invariance):
    // For random initial grids and hard cells, quench objective history is strictly
    // non-increasing, final objective equals a fresh full recount, and every hard cell stays
    // untouched.
    #[test]
    fn inv_tpsim_2_quenching_monotonicity_exactness_and_freeze_invariance(
        k in 2usize..=3,
        raw_p in prop::collection::vec(0.25f64..2.0, 3),
        raw_sym in prop::collection::vec(0.6f64..1.5, 3),
        cycle in 0.0f64..0.2,
        axis_scales in prop::array::uniform3(0.2f64..0.8),
        rotation in prop::array::uniform3(-30.0f64..30.0),
        count in prop::array::uniform3(3usize..=5),
        size in prop::array::uniform3(0.6f64..1.5),
        use_mask in any::<bool>(),
        prop_weight in 0.0f64..2.0,
        seed in any::<u64>(),
    ) {
        let model = build_model(k, &raw_p, &raw_sym, cycle, axis_scales, rotation);
        let grid = Grid::new([0.0; 3], size, count).unwrap();
        let n = grid.n_cells();

        let mut rng = Stream::new(seed, &[0]);
        let mask_vec: Vec<bool> = (0..n).map(|x| !use_mask || (x % 9 != 0)).collect();
        let mask_opt = use_mask.then_some(mask_vec.as_slice());

        let mut codes: Vec<Code> = (0..n)
            .map(|x| {
                if mask_vec[x] {
                    rng.below(k as u64) as Code
                } else {
                    MISSING
                }
            })
            .collect();
        let mut frozen: Vec<bool> = (0..n)
            .map(|x| mask_vec[x] && (rng.below(5) == 0))
            .collect();
        if !frozen.iter().any(|&f| f)
            && let Some(first_active) = mask_vec.iter().position(|&m| m)
        {
            frozen[first_active] = true;
        }
        let initial = codes.clone();

        let q = QuenchOptions {
            max_iter: 6,
            limit: 0.2,
            tol: 0.0,
            proportion_weight: prop_weight,
        };
        let lags = quench_lags(&model, &grid, q.limit);
        let init_recount = objective(&initial, &grid, mask_opt, &model, &lags, q.proportion_weight);

        let history = quench(&mut codes, &frozen, &grid, mask_opt, &model, &q, seed, 0).unwrap();
        prop_assert!(!history.is_empty(), "quench history must not be empty");
        for (i, &val) in history.iter().enumerate() {
            prop_assert!(
                val.is_finite() && val >= 0.0,
                "quench history[{}] = {} invalid",
                i,
                val
            );
        }
        prop_assert!(
            (history[0] - init_recount).abs() <= 1e-11 * (1.0 + init_recount),
            "initial history[0]={} vs recount {}",
            history[0],
            init_recount
        );
        for (i, w) in history.windows(2).enumerate() {
            prop_assert!(
                w[1] <= w[0],
                "quench objective increased at sweep {}: {} -> {}",
                i + 1,
                w[0],
                w[1]
            );
        }

        let final_reported = *history.last().unwrap();
        let final_recount = objective(&codes, &grid, mask_opt, &model, &lags, q.proportion_weight);
        prop_assert!(
            (final_reported - final_recount).abs() <= 1e-11 * (1.0 + final_recount),
            "final objective {} differs from fresh recount {}",
            final_reported,
            final_recount
        );

        for x in 0..n {
            if !mask_vec[x] {
                prop_assert_eq!(codes[x], MISSING, "masked cell {} was modified", x);
            } else {
                prop_assert!((codes[x] as usize) < k, "active cell {} got code {}", x, codes[x]);
                if frozen[x] {
                    prop_assert_eq!(
                        codes[x],
                        initial[x],
                        "frozen hard cell {} changed from {} to {}",
                        x,
                        initial[x],
                        codes[x]
                    );
                }
            }
        }
    }

    // INV-TPSIM-3 (Determinism & Thread-Count Invariance):
    // predict and simulate with the same seed are bit-for-bit reproducible across repeated runs
    // and across 1-thread vs 4-thread rayon pools.
    #[test]
    fn inv_tpsim_3_determinism_and_thread_count_invariance(
        k in 2usize..=3,
        raw_p in prop::collection::vec(0.25f64..2.0, 3),
        raw_sym in prop::collection::vec(0.6f64..1.5, 3),
        cycle in 0.0f64..0.2,
        axis_scales in prop::array::uniform3(0.2f64..0.8),
        rotation in prop::array::uniform3(-30.0f64..30.0),
        count in prop::array::uniform3(3usize..=4),
        size in prop::array::uniform3(0.8f64..1.5),
        raw_hard in prop::collection::vec((0usize..64, 0usize..3), 1..=5),
        with_quench in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let model = build_model(k, &raw_p, &raw_sym, cycle, axis_scales, rotation);
        let grid = Grid::new([0.0; 3], size, count).unwrap();
        let hard = build_snapped(grid.n_cells(), k, &raw_hard);
        let opts = Options {
            n_realizations: 2,
            seed,
            max_data: 6,
            closeness_limit: 0.1,
            max_per_octant: 0,
            svd_cutoff: 1e-8,
            quench: with_quench.then(|| QuenchOptions {
                max_iter: 2,
                ..QuenchOptions::default()
            }),
            memory: None,
        };

        let (p1, s1) = pool_one().install(|| {
            (
                predict(&model, &grid, None, &hard, &opts).unwrap(),
                simulate(&model, &grid, None, &hard, &opts).unwrap(),
            )
        });
        let (p4, s4) = pool_four().install(|| {
            (
                predict(&model, &grid, None, &hard, &opts).unwrap(),
                simulate(&model, &grid, None, &hard, &opts).unwrap(),
            )
        });
        let (p_rep, s_rep) = (
            predict(&model, &grid, None, &hard, &opts).unwrap(),
            simulate(&model, &grid, None, &hard, &opts).unwrap(),
        );

        for other_p in [&p4, &p_rep] {
            prop_assert_eq!(p1.k, other_p.k);
            prop_assert_eq!(&p1.most_likely, &other_p.most_likely);
            prop_assert_eq!(p1.corrected.to_bits(), other_p.corrected.to_bits());
            prop_assert_eq!(p1.probabilities.len(), other_p.probabilities.len());
            for (i, (&a, &b)) in p1.probabilities.iter().zip(&other_p.probabilities).enumerate() {
                prop_assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "predict probability[{}] bit mismatch: {} vs {}",
                    i,
                    a,
                    b
                );
            }
            for (i, (&a, &b)) in p1.entropy.iter().zip(&other_p.entropy).enumerate() {
                prop_assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "predict entropy[{}] bit mismatch: {} vs {}",
                    i,
                    a,
                    b
                );
            }
        }

        for other_s in [&s4, &s_rep] {
            prop_assert_eq!(s1.n, other_s.n);
            prop_assert_eq!(s1.n_cells, other_s.n_cells);
            prop_assert_eq!(s1.k, other_s.k);
            prop_assert_eq!(&s1.codes, &other_s.codes);
            prop_assert_eq!(s1.corrected.len(), other_s.corrected.len());
            for (i, (&a, &b)) in s1.corrected.iter().zip(&other_s.corrected).enumerate() {
                prop_assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "simulate corrected[{}] bit mismatch: {} vs {}",
                    i,
                    a,
                    b
                );
            }
            prop_assert_eq!(s1.objective.len(), other_s.objective.len());
            for (r, (oa, ob)) in s1.objective.iter().zip(&other_s.objective).enumerate() {
                prop_assert_eq!(oa.len(), ob.len());
                for (it, (&a, &b)) in oa.iter().zip(ob).enumerate() {
                    prop_assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "simulate objective[{}][{}] bit mismatch: {} vs {}",
                        r,
                        it,
                        a,
                        b
                    );
                }
            }
        }
    }

    // CE-14 Regression: svd_cutoff >= 1.0 (as well as negative, NaN, or infinite values)
    // returns Err(Error::InvalidInput(_)) in predict and simulate instead of zeroing all
    // singular values.
    #[test]
    fn ce14_svd_cutoff_at_least_one_returns_invalid_input(
        bad_cutoff in prop_oneof![
            1.0f64..1000.0,
            -100.0f64..-1e-9,
            Just(1.0),
            Just(1.5),
            Just(10.0),
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
    ) {
        let model = build_model(
            2,
            &[0.5, 0.5],
            &[1.0],
            0.0,
            [0.4, 0.4, 0.4],
            [0.0; 3],
        );
        let grid = Grid::new([0.0; 3], [1.0; 3], [3, 3, 2]).unwrap();
        let hard = Snapped {
            cells: vec![0, 5],
            codes: vec![0, 1],
            conflicts: 0,
            outside: 0,
        };
        let opts = Options {
            n_realizations: 1,
            seed: 0,
            max_data: 4,
            closeness_limit: 0.1,
            max_per_octant: 0,
            svd_cutoff: bad_cutoff,
            quench: None,
            memory: None,
        };
        prop_assert!(
            matches!(predict(&model, &grid, None, &hard, &opts), Err(Error::InvalidInput(_))),
            "predict should reject svd_cutoff={}",
            bad_cutoff
        );
        prop_assert!(
            matches!(simulate(&model, &grid, None, &hard, &opts), Err(Error::InvalidInput(_))),
            "simulate should reject svd_cutoff={}",
            bad_cutoff
        );
    }
}

#[test]
fn ce14_explicit_svd_cutoffs_rejected() {
    let model = build_model(
        3,
        &[0.5, 0.3, 0.2],
        &[1.0, 0.9, 1.1],
        0.1,
        [0.4, 0.4, 0.4],
        [0.0; 3],
    );
    let grid = Grid::new([0.0; 3], [1.0; 3], [3, 3, 2]).unwrap();
    let hard = Snapped {
        cells: vec![0, 4],
        codes: vec![0, 2],
        conflicts: 0,
        outside: 0,
    };
    for cutoff in [1.0, 1.5, 10.0] {
        let opts = Options {
            max_data: 4,
            closeness_limit: 0.1,
            svd_cutoff: cutoff,
            quench: None,
            ..Options::default()
        };
        assert!(matches!(
            predict(&model, &grid, None, &hard, &opts),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            simulate(&model, &grid, None, &hard, &opts),
            Err(Error::InvalidInput(_))
        ));
    }
}
