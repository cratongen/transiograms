//! Property-based regression tests generalizing historical bug fixes in `transiograms-tpsim`.

use std::collections::BTreeMap;

use proptest::prelude::*;
use transiograms_core::{Code, Error, Grid, Snapped};
use transiograms_tpsim::{Options, QuenchOptions, cokrige, predict, simulate};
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

fn build_model(
    k: usize,
    raw_p: &[f64],
    scales: [f64; 3],
    raw_phi: [[f64; 3]; 3],
    rotation: [f64; 3],
) -> TransitionModel {
    let proportions = normalize_simplex(&raw_p[..k]);
    let lengths: [Vec<f64>; 3] = std::array::from_fn(|v| {
        if k == 2 {
            vec![scales[v] * proportions[0], scales[v] * proportions[1]]
        } else {
            (0..k)
                .map(|i| scales[v] * proportions[i] / raw_phi[v][i])
                .collect()
        }
    });
    TransitionModel::from_geology(
        &proportions,
        [&lengths[0], &lengths[1], &lengths[2]],
        [None, None, None],
        0,
        rotation,
    )
    .unwrap()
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

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    // Commit 3895de3: fix(tpsim): check cokriging and simulation memory before allocating
    // Property 1: Tight memory budgets (1..=64 bytes), absurd n_realizations, and absurd grid
    // counts all return Err(Error::InvalidInput(_)) in predict and simulate before allocating.
    #[test]
    fn tpsim_rejects_tight_memory_and_absurd_sizes_before_allocating(
        k in 2usize..=3,
        raw_p in prop::collection::vec(0.2f64..2.0, 3),
        scales in prop::array::uniform3(1.5f64..5.0),
        raw_phi in prop::array::uniform3(prop::array::uniform3(0.6f64..1.0)),
        rotation in prop::array::uniform3(-30.0f64..30.0),
        count in prop::array::uniform3(2usize..=4),
        size in prop::array::uniform3(0.5f64..2.0),
        raw_hard in prop::collection::vec((0usize..64, 0usize..3), 0..=3),
        tight_budget in 1u64..=64,
        absurd_n in (1usize << 48)..=usize::MAX,
        huge_side in 1_000_000usize..2_000_000,
    ) {
        let model = build_model(k, &raw_p, scales, raw_phi, rotation);
        let grid = Grid::new([0.0; 3], size, count).unwrap();
        let hard = build_snapped(grid.n_cells(), k, &raw_hard);

        let tight_no_quench = Options {
            n_realizations: 1,
            max_data: 4,
            closeness_limit: 0.2,
            quench: None,
            memory: Some(tight_budget),
            ..Options::default()
        };
        prop_assert!(matches!(
            predict(&model, &grid, None, &hard, &tight_no_quench),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            simulate(&model, &grid, None, &hard, &tight_no_quench),
            Err(Error::InvalidInput(_))
        ));

        let tight_with_quench = Options {
            quench: Some(QuenchOptions::default()),
            ..tight_no_quench
        };
        prop_assert!(matches!(
            simulate(&model, &grid, None, &hard, &tight_with_quench),
            Err(Error::InvalidInput(_))
        ));

        let absurd_reals = Options {
            n_realizations: absurd_n,
            max_data: 4,
            closeness_limit: 0.2,
            quench: None,
            memory: None,
            ..Options::default()
        };
        prop_assert!(matches!(
            simulate(&model, &grid, None, &hard, &absurd_reals),
            Err(Error::InvalidInput(_))
        ));

        let huge_grid = Grid::new([0.0; 3], [1.0; 3], [huge_side, huge_side, huge_side]).unwrap();
        let empty = Snapped {
            cells: Vec::new(),
            codes: Vec::new(),
            conflicts: 0,
            outside: 0,
        };
        let default_opts = Options {
            n_realizations: 1,
            max_data: 4,
            closeness_limit: 0.2,
            quench: None,
            memory: None,
            ..Options::default()
        };
        prop_assert!(matches!(
            predict(&model, &huge_grid, None, &empty, &default_opts),
            Err(Error::InvalidInput(_))
        ));
        prop_assert!(matches!(
            simulate(&model, &huge_grid, None, &empty, &default_opts),
            Err(Error::InvalidInput(_))
        ));
    }

    // Commit 3895de3: fix(tpsim): check cokriging and simulation memory before allocating
    // Property 2: For valid 2..=3-state models, small grids, and random hard data, cokrige and
    // predict produce finite probability rows summing to 1 with exact hard-cell probability 1,
    // and simulate honors every hard datum across all realizations.
    #[test]
    fn tpsim_cokrige_predict_and_simulate_honor_hard_data(
        k in 2usize..=3,
        raw_p in prop::collection::vec(0.2f64..2.0, 3),
        scales in prop::array::uniform3(1.5f64..5.0),
        raw_phi in prop::array::uniform3(prop::array::uniform3(0.6f64..1.0)),
        rotation in prop::array::uniform3(-30.0f64..30.0),
        count in prop::array::uniform3(3usize..=5),
        size in prop::array::uniform3(0.8f64..2.0),
        raw_hard in prop::collection::vec((0usize..125, 0usize..3), 1..=6),
        seed in any::<u64>(),
        with_quench in any::<bool>(),
    ) {
        let model = build_model(k, &raw_p, scales, raw_phi, rotation);
        let grid = Grid::new([0.0; 3], size, count).unwrap();
        let n_cells = grid.n_cells();
        let hard = build_snapped(n_cells, k, &raw_hard);

        // Pointwise cokriging: sums to 1 and reproduces a hard datum at its own centroid.
        let hard_points: Vec<([f64; 3], Code)> = hard
            .cells
            .iter()
            .zip(&hard.codes)
            .map(|(&cell, &code)| (grid.centroid(cell), code))
            .collect();
        let at_hard = cokrige(&model, &hard_points, hard_points[0].0, 1e-8).unwrap();
        prop_assert_eq!(at_hard.len(), k);
        prop_assert!(at_hard.iter().all(|v| v.is_finite()));
        prop_assert!((at_hard.iter().sum::<f64>() - 1.0).abs() <= 1e-9);
        for (j, &p) in at_hard.iter().enumerate() {
            let expected = if j == hard.codes[0] as usize { 1.0 } else { 0.0 };
            prop_assert!((p - expected).abs() <= 1e-9);
        }

        if let Some(uninformed) = (0..n_cells).find(|c| !hard.cells.contains(c)) {
            let at_free = cokrige(&model, &hard_points, grid.centroid(uninformed), 1e-8).unwrap();
            prop_assert_eq!(at_free.len(), k);
            prop_assert!(at_free.iter().all(|v| v.is_finite()));
            prop_assert!((at_free.iter().sum::<f64>() - 1.0).abs() <= 1e-9);
        }

        // Grid prediction: valid probabilities summing to 1, exact hard-cell probability 1.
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
        let pred = predict(&model, &grid, None, &hard, &opts).unwrap();
        prop_assert_eq!(pred.k, k);
        prop_assert_eq!(pred.probabilities.len(), n_cells * k);
        for cell in 0..n_cells {
            let row = &pred.probabilities[cell * k..(cell + 1) * k];
            for &p in row {
                prop_assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            }
            prop_assert!((row.iter().sum::<f64>() - 1.0).abs() <= 1e-11);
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

        // Simulation: every realization is valid and honors all hard cells.
        let sim = simulate(&model, &grid, None, &hard, &opts).unwrap();
        prop_assert_eq!(sim.n, 2);
        prop_assert_eq!(sim.n_cells, n_cells);
        prop_assert_eq!(sim.k, k);
        prop_assert_eq!(sim.codes.len(), 2 * n_cells);
        for r in 0..sim.n {
            let real = &sim.codes[r * n_cells..(r + 1) * n_cells];
            for &c in real {
                prop_assert!((c as usize) < k);
            }
            for (&cell, &code) in hard.cells.iter().zip(&hard.codes) {
                prop_assert_eq!(real[cell], code);
            }
        }
    }
}
