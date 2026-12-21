//! Mathematical invariant tests and adversarial counterexample regressions for `transiograms-mcrf`.

use std::collections::BTreeMap;

use proptest::prelude::*;
use transiograms_core::{Code, Error, Grid, MISSING, Mat, RateMatrix, Snapped};
use transiograms_mcrf::{Neighbourhood, Options, conditional, conditional_eq13, predict, simulate};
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

/// Builds a valid (and asymmetric for `k >= 3`) 3D `TransitionModel` for `k in 2..=4` whose
/// interpolated rate matrices along every 3D lag are guaranteed valid.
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

fn build_snapped_masked(k: usize, mask: &[bool], raw: &[(usize, usize)]) -> Snapped {
    let active: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();
    let mut by_cell: BTreeMap<usize, Code> = BTreeMap::new();
    for &(c, code) in raw {
        let cell = active[c % active.len()];
        by_cell.insert(cell, (code % k) as Code);
    }
    Snapped {
        cells: by_cell.keys().copied().collect(),
        codes: by_cell.values().copied().collect(),
        conflicts: 0,
        outside: 0,
    }
}

fn nonzero_lag(raw: [f64; 3], axis: usize, neg: bool) -> [f64; 3] {
    let mut h = raw;
    let a = axis % 3;
    if h[a].abs() < 0.15 {
        h[a] = if neg { -0.5 } else { 0.5 };
    }
    h
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // INV-MCRF-1 (Eq. 14 == Eq. 13 Symmetry Invariance):
    // For random 2..=4-state (asymmetric) TransitionModels and random 1..=5 neighbour lags/codes,
    // conditional (Eq. 14) equals conditional_eq13 for EVERY choice of first in 0..n within 1e-11,
    // and the output is a valid probability distribution summing to 1.0.
    #[test]
    fn inv_mcrf_1_eq14_equals_eq13_for_every_first_neighbour(
        k in 2usize..=4,
        raw_p in prop::collection::vec(0.25f64..2.0, 4),
        raw_sym in prop::collection::vec(0.6f64..1.5, 6),
        cycle in 0.05f64..0.25,
        axis_scales in prop::array::uniform3(0.2f64..0.8),
        rotation in prop::array::uniform3(-45.0f64..45.0),
        raw_nb in prop::collection::vec(
            (
                prop::array::uniform3(-3.0f64..3.0),
                0usize..3,
                any::<bool>(),
                0usize..4,
            ),
            1..=5,
        ),
    ) {
        let model = build_model(k, &raw_p, &raw_sym, cycle, axis_scales, rotation);
        let neighbours: Vec<([f64; 3], Code)> = raw_nb
            .into_iter()
            .map(|(h, axis, neg, c)| (nonzero_lag(h, axis, neg), (c % k) as Code))
            .collect();

        let eq14 = conditional(&model, &neighbours).unwrap();
        prop_assert_eq!(eq14.len(), k);
        for (j, &p) in eq14.iter().enumerate() {
            prop_assert!(
                p.is_finite() && (0.0..=1.0).contains(&p),
                "eq14[{}] = {} out of [0, 1]",
                j,
                p
            );
        }
        let sum: f64 = eq14.iter().sum();
        prop_assert!((sum - 1.0).abs() <= 1e-12, "eq14 sum = {}", sum);

        for first in 0..neighbours.len() {
            let eq13 = conditional_eq13(&model, &neighbours, first).unwrap();
            prop_assert_eq!(eq13.len(), k);
            for j in 0..k {
                let diff = (eq14[j] - eq13[j]).abs();
                prop_assert!(
                    diff <= 1e-11,
                    "first={} state={}: eq14={} vs eq13={} (diff={})",
                    first,
                    j,
                    eq14[j],
                    eq13[j],
                    diff
                );
            }
        }

        // Neighbour order invariance.
        let mut reversed = neighbours;
        reversed.reverse();
        let eq14_rev = conditional(&model, &reversed).unwrap();
        for j in 0..k {
            prop_assert!(
                (eq14[j] - eq14_rev[j]).abs() <= 1e-12,
                "order invariance state {}: {} vs {}",
                j,
                eq14[j],
                eq14_rev[j]
            );
        }
    }

    // INV-MCRF-2a (Single-Datum Reduction):
    // With a single neighbour at lag h = x_g - x_0 with code c, conditional equals row c of
    // T(-h); zero lag is one-hot and empty neighbourhood equals model proportions.
    #[test]
    fn inv_mcrf_2a_single_datum_reduction(
        k in 2usize..=4,
        raw_p in prop::collection::vec(0.25f64..2.0, 4),
        raw_sym in prop::collection::vec(0.6f64..1.5, 6),
        cycle in 0.05f64..0.25,
        axis_scales in prop::array::uniform3(0.2f64..0.8),
        rotation in prop::array::uniform3(-35.0f64..35.0),
        raw_lag in prop::array::uniform3(-3.0f64..3.0),
        (lag_axis, lag_neg, code_raw) in (0usize..3, any::<bool>(), 0usize..4),
    ) {
        let model = build_model(k, &raw_p, &raw_sym, cycle, axis_scales, rotation);

        // Single-datum reduction: h = x_g - x_0 => P(Z(x_0) = j | Z(x_0 + h) = c) = T(-h)[c, j].
        let h = nonzero_lag(raw_lag, lag_axis, lag_neg);
        let c = (code_raw % k) as Code;
        let got = conditional(&model, &[(h, c)]).unwrap();
        let back = model.transition([-h[0], -h[1], -h[2]]);
        prop_assert_eq!(got.len(), k);
        for j in 0..k {
            let expected = back[(c as usize, j)];
            prop_assert!(
                (got[j] - expected).abs() <= 1e-11,
                "single-datum state {}: got {} vs T(-h)[{}, {}] = {}",
                j,
                got[j],
                c,
                j,
                expected
            );
        }

        // Zero lag is one-hot; empty neighbourhood equals model proportions.
        let one_hot = conditional(&model, &[([0.0; 3], c)]).unwrap();
        for (j, &p) in one_hot.iter().enumerate() {
            let expected = if j == c as usize { 1.0 } else { 0.0 };
            prop_assert!(
                (p - expected).abs() <= 1e-15,
                "zero-lag state {}: {} vs {}",
                j,
                p,
                expected
            );
        }
        let empty = conditional(&model, &[]).unwrap();
        for j in 0..k {
            prop_assert!(
                (empty[j] - model.proportions[j]).abs() <= 1e-12,
                "empty state {}: {} vs {}",
                j,
                empty[j],
                model.proportions[j]
            );
        }
    }

    // INV-MCRF-2b (Exact Hard Conditioning):
    // predict and simulate honor every hard cell across 2D/3D grids, masks, and neighbourhood
    // modes (Sectors and Nearest).
    #[test]
    fn inv_mcrf_2b_exact_hard_conditioning(
        k in 2usize..=4,
        raw_p in prop::collection::vec(0.25f64..2.0, 4),
        raw_sym in prop::collection::vec(0.6f64..1.5, 6),
        cycle in 0.05f64..0.25,
        axis_scales in prop::array::uniform3(0.2f64..0.8),
        rotation in prop::array::uniform3(-35.0f64..35.0),
        (is_2d, count_xy, count_z) in (any::<bool>(), prop::array::uniform2(3usize..=4), 2usize..=3),
        size in prop::array::uniform3(0.7f64..1.5),
        (use_mask, nb_idx) in (any::<bool>(), 0usize..3),
        raw_hard in prop::collection::vec((0usize..64, 0usize..4), 1..=6),
        seed in any::<u64>(),
    ) {
        let model = build_model(k, &raw_p, &raw_sym, cycle, axis_scales, rotation);
        let count = [count_xy[0], count_xy[1], if is_2d { 1 } else { count_z }];
        let grid = Grid::new([0.0; 3], size, count).unwrap();
        let n_cells = grid.n_cells();
        let mask_vec: Vec<bool> = (0..n_cells).map(|cell| !use_mask || (cell % 7 != 0)).collect();
        let mask_opt = use_mask.then_some(mask_vec.as_slice());
        let hard = build_snapped_masked(k, &mask_vec, &raw_hard);
        prop_assert!(!hard.cells.is_empty());

        let neighbourhood = [
            Neighbourhood::Sectors,
            Neighbourhood::Nearest(4),
            Neighbourhood::Nearest(8),
        ][nb_idx];
        let opts = Options {
            neighbourhood,
            closeness_limit: 0.05,
            n_realizations: 2,
            seed,
            memory: None,
        };

        let pred = predict(&model, &grid, mask_opt, &hard, &opts).unwrap();
        prop_assert_eq!(pred.k, k);
        prop_assert!(pred.corrected == 0.0);
        for cell in 0..n_cells {
            let row = &pred.probabilities[cell * k..(cell + 1) * k];
            if !mask_vec[cell] {
                prop_assert!(row.iter().all(|v| v.is_nan()), "masked cell {} not NaN", cell);
                prop_assert_eq!(pred.most_likely[cell], MISSING);
                continue;
            }
            for &p in row {
                prop_assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            }
            let row_sum: f64 = row.iter().sum();
            prop_assert!(
                (row_sum - 1.0).abs() <= 1e-11,
                "predict cell {} sum = {}",
                cell,
                row_sum
            );
            prop_assert!((pred.most_likely[cell] as usize) < k);
            prop_assert!(
                pred.entropy[cell].is_finite()
                    && (-1e-12..=1.0 + 1e-12).contains(&pred.entropy[cell])
            );
        }
        for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
            let row = &pred.probabilities[cell * k..(cell + 1) * k];
            prop_assert_eq!(pred.most_likely[cell], code);
            for (j, &p) in row.iter().enumerate() {
                if j == code as usize {
                    prop_assert_eq!(p.to_bits(), 1.0f64.to_bits());
                } else {
                    prop_assert_eq!(p.to_bits(), 0.0f64.to_bits());
                }
            }
        }

        let sim = simulate(&model, &grid, mask_opt, &hard, &opts).unwrap();
        prop_assert_eq!(sim.n, 2);
        prop_assert_eq!(sim.n_cells, n_cells);
        prop_assert_eq!(sim.k, k);
        for r in 0..sim.n {
            let real = &sim.codes[r * n_cells..(r + 1) * n_cells];
            for cell in 0..n_cells {
                if !mask_vec[cell] {
                    prop_assert_eq!(real[cell], MISSING);
                } else {
                    prop_assert!((real[cell] as usize) < k);
                }
            }
            for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                prop_assert_eq!(
                    real[cell],
                    code,
                    "realization {} hard cell {} got {} expected {}",
                    r,
                    cell,
                    real[cell],
                    code
                );
            }
        }
    }

    // CE-15 Regression: closeness_limit <= 0.0, closeness_limit > 1.0, or closeness_limit = NaN
    // returns Err(Error::InvalidInput(_)) in mcrf::predict and mcrf::simulate.
    #[test]
    fn ce15_invalid_closeness_limit_returns_invalid_input(
        bad_limit in prop_oneof![
            -100.0f64..=0.0,
            1.000_001f64..100.0,
            Just(0.0),
            Just(-0.0),
            Just(-1e-12),
            Just(1.0 + 1e-12),
            Just(f64::NAN),
            Just(f64::INFINITY),
            Just(f64::NEG_INFINITY),
        ],
        use_sectors in any::<bool>(),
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
            neighbourhood: if use_sectors {
                Neighbourhood::Sectors
            } else {
                Neighbourhood::Nearest(4)
            },
            closeness_limit: bad_limit,
            n_realizations: 1,
            seed: 0,
            memory: None,
        };
        prop_assert!(
            matches!(predict(&model, &grid, None, &hard, &opts), Err(Error::InvalidInput(_))),
            "predict should reject closeness_limit={}",
            bad_limit
        );
        prop_assert!(
            matches!(simulate(&model, &grid, None, &hard, &opts), Err(Error::InvalidInput(_))),
            "simulate should reject closeness_limit={}",
            bad_limit
        );
    }
}

#[test]
fn ce15_explicit_closeness_limit_boundaries() {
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

    for bad in [
        0.0,
        -1e-12,
        -1.0,
        1.0 + 1e-12,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let opts = Options {
            closeness_limit: bad,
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

    // Valid upper boundary closeness_limit == 1.0 is accepted.
    let ok_opts = Options {
        closeness_limit: 1.0,
        ..Options::default()
    };
    assert!(predict(&model, &grid, None, &hard, &ok_opts).is_ok());
    assert!(simulate(&model, &grid, None, &hard, &ok_opts).is_ok());
}
