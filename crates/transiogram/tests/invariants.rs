//! Property-based mathematical invariants and adversarial counterexample regressions for
//! `transiograms-transiogram`.

use proptest::prelude::*;
use transiograms_core::{
    Code, Direction, Error, Grid, MISSING, Mat, ROW_TOL, RateMatrix, SequenceSet, TransitionMatrix,
};
use transiograms_transiogram::{
    Experimental, Model1D, PairFilter, PairSpec, TransitionModel, downhole, experimental, on_grid,
};

fn dot3(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn norm3(u: [f64; 3]) -> f64 {
    dot3(u, u).sqrt()
}

fn irreducible_rate_matrix() -> impl Strategy<Value = RateMatrix> {
    (2usize..=4).prop_flat_map(|k| {
        (
            proptest::collection::vec(0.2f64..=2.0, k * k),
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

/// Geometrically anisotropic 3D `TransitionModel` built from a reversible max-entropy base
/// generator scaled along the three principal axes, guaranteeing valid ellipsoidal interpolation
/// in every direction in R^3.
fn anisotropic_transition_model() -> impl Strategy<Value = TransitionModel> {
    (2usize..=4).prop_flat_map(|k| {
        let base = if k == 2 {
            (0.2f64..=0.8, 0.3f64..=1.5)
                .prop_map(|(p0, rate)| {
                    let p = vec![p0, 1.0 - p0];
                    let l = vec![p[0] / rate, p[1] / rate];
                    let q0 = RateMatrix::max_entropy(&p, &l).expect("2-state max_entropy");
                    (p, q0)
                })
                .boxed()
        } else {
            (
                proptest::collection::vec(0.4f64..=2.0, k),
                proptest::collection::vec(0.4f64..=0.7, k),
            )
                .prop_map(move |(weights, phis)| {
                    let sum: f64 = weights.iter().sum();
                    let p: Vec<f64> = weights.into_iter().map(|w| w / sum).collect();
                    let l: Vec<f64> = (0..k).map(|i| p[i] / phis[i]).collect();
                    let q0 = RateMatrix::max_entropy(&p, &l).expect("k-state max_entropy");
                    (p, q0)
                })
                .boxed()
        };
        (
            base,
            proptest::array::uniform3(0.25f64..=2.5),
            (0.0f64..=360.0, -90.0f64..=90.0, -180.0f64..=180.0),
            0..k,
        )
            .prop_map(|((p, q0), scales, (az, dip, rake), background)| {
                let rates: [RateMatrix; 3] = std::array::from_fn(|v| {
                    RateMatrix::new(q0.matrix() * scales[v]).expect("scaled generator")
                });
                TransitionModel::new(p, rates, [az, dip, rake], background)
                    .expect("valid anisotropic 3D model")
            })
    })
}

fn verify_experimental_rows(
    exp: &Experimental,
    k: usize,
) -> std::result::Result<(), TestCaseError> {
    prop_assert_eq!(
        exp.probabilities.len(),
        exp.lags.len(),
        "probabilities len {} != lags len {}",
        exp.probabilities.len(),
        exp.lags.len()
    );
    prop_assert_eq!(
        exp.tail_totals.len(),
        exp.lags.len(),
        "tail_totals len {} != lags len {}",
        exp.tail_totals.len(),
        exp.lags.len()
    );
    for l in 0..exp.lags.len() {
        let prob = &exp.probabilities[l];
        let totals = &exp.tail_totals[l];
        for i in 0..k {
            if totals[i] == 0.0 {
                for j in 0..k {
                    prop_assert!(
                        prob[(i, j)].is_nan(),
                        "lag {} empty row {} col {} should be NaN, got {}",
                        l,
                        i,
                        j,
                        prob[(i, j)]
                    );
                }
            } else {
                let mut row_sum = 0.0;
                for j in 0..k {
                    let v = prob[(i, j)];
                    prop_assert!(
                        v.is_finite() && (0.0..=(1.0 + 1e-15)).contains(&v),
                        "lag {} row {} col {} = {} outside [0, 1]",
                        l,
                        i,
                        j,
                        v
                    );
                    row_sum += v;
                }
                prop_assert!(
                    (row_sum - 1.0).abs() <= ROW_TOL,
                    "lag {} row {} sum {} != 1",
                    l,
                    i,
                    row_sum
                );
            }
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// INV-TG-1 (1D Markov Transiogram Laws):
    /// `T(0) = I`, `T(h) >= 0`, `T(h) 1 = 1`, `p^T T(h) = p^T`, `T(-h) = D^-1 T(h)^T D`,
    /// and `lim_{h->inf} T(h) = 1 p^T`.
    #[test]
    fn inv_tg_1_model1d_markov_laws(
        q in irreducible_rate_matrix(),
        h in 0.05f64..=10.0,
    ) {
        let max_len = q.mean_lengths().into_iter().fold(0.0f64, f64::max);
        let model = Model1D::markov(q).expect("irreducible generator gives Model1D::Markov");
        let p = model.proportions();
        let k = p.len();

        let t0 = model.transition(0.0);
        let id_err = (&t0 - Mat::identity(k, k)).amax();
        prop_assert!(id_err <= 1e-15, "T(0) != I, diff {}", id_err);

        let t_pos = model.transition(h);
        let t_neg = model.transition(-h);

        for (label, m) in [("T(+h)", &t_pos), ("T(-h)", &t_neg)] {
            for i in 0..k {
                let row_sum: f64 = m.row(i).sum();
                prop_assert!(
                    (row_sum - 1.0).abs() <= ROW_TOL,
                    "{} row {} sum {} != 1",
                    label,
                    i,
                    row_sum
                );
                for j in 0..k {
                    let v = m[(i, j)];
                    prop_assert!(
                        v.is_finite() && (0.0..=(1.0 + 1e-15)).contains(&v),
                        "{} entry ({}, {}) = {} invalid",
                        label,
                        i,
                        j,
                        v
                    );
                }
            }
            for j in 0..k {
                let pt: f64 = (0..k).map(|i| p[i] * m[(i, j)]).sum();
                prop_assert!(
                    (pt - p[j]).abs() <= 1e-11,
                    "{} p^T T[{}] = {} vs {}",
                    label,
                    j,
                    pt,
                    p[j]
                );
            }
        }

        for i in 0..k {
            for j in 0..k {
                let expected = p[j] * t_pos[(j, i)] / p[i];
                let diff = (t_neg[(i, j)] - expected).abs();
                prop_assert!(
                    diff <= 1e-11,
                    "T(-h)[{}, {}] = {} vs D^-1 T(h)^T D = {}",
                    i,
                    j,
                    t_neg[(i, j)],
                    expected
                );
            }
        }

        let t_inf = model.transition(f64::INFINITY);
        let t_far = model.transition(1e6 * max_len);
        for i in 0..k {
            for j in 0..k {
                prop_assert!(
                    (t_inf[(i, j)] - p[j]).abs() <= 1e-12,
                    "T(+inf)[{}, {}] = {} vs {}",
                    i,
                    j,
                    t_inf[(i, j)],
                    p[j]
                );
                prop_assert!(
                    (t_far[(i, j)] - p[j]).abs() <= 1e-10,
                    "T(far)[{}, {}] = {} vs {}",
                    i,
                    j,
                    t_far[(i, j)],
                    p[j]
                );
            }
        }
    }

    /// INV-TG-1 (3D TransitionModel Laws):
    /// `T(0) = I`, `T(h) >= 0`, `T(h) 1 = 1`, `p^T T(h) = p^T`, `T(-h) = D^-1 T(h)^T D`,
    /// `0 < closeness(h) <= 1`, `closeness(0) = 1`, `closeness(-h) = closeness(h)`,
    /// and `lim_{|h|->inf} T(h) = 1 p^T`.
    #[test]
    fn inv_tg_1_model3d_laws(
        model in anisotropic_transition_model(),
        raw_h in proptest::array::uniform3(-4.0f64..=4.0),
    ) {
        let h = if norm3(raw_h) < 1e-3 {
            [1.0, 0.5, -0.5]
        } else {
            raw_h
        };
        let neg_h = h.map(|v| -v);
        let k = model.k();
        let p = &model.proportions;

        let t0 = model.transition([0.0; 3]);
        prop_assert!(
            (&t0 - Mat::identity(k, k)).amax() <= 1e-15,
            "3D T(0) != I"
        );
        let c0 = model.closeness([0.0; 3]);
        prop_assert!(
            (c0 - 1.0).abs() <= 1e-15,
            "closeness(0) = {} != 1",
            c0
        );

        let t_pos = model.transition(h);
        let t_neg = model.transition(neg_h);
        for (label, m) in [("T(+h)", &t_pos), ("T(-h)", &t_neg)] {
            for i in 0..k {
                let row_sum: f64 = m.row(i).sum();
                prop_assert!(
                    (row_sum - 1.0).abs() <= ROW_TOL,
                    "{} row {} sum {} != 1",
                    label,
                    i,
                    row_sum
                );
                for j in 0..k {
                    let v = m[(i, j)];
                    prop_assert!(
                        v.is_finite() && (0.0..=(1.0 + 1e-15)).contains(&v),
                        "{} entry ({}, {}) = {} invalid",
                        label,
                        i,
                        j,
                        v
                    );
                }
            }
            for j in 0..k {
                let pt: f64 = (0..k).map(|i| p[i] * m[(i, j)]).sum();
                prop_assert!(
                    (pt - p[j]).abs() <= 1e-11,
                    "{} p^T T[{}] = {} vs {}",
                    label,
                    j,
                    pt,
                    p[j]
                );
            }
        }

        for i in 0..k {
            for j in 0..k {
                let expected = p[j] * t_pos[(j, i)] / p[i];
                let diff = (t_neg[(i, j)] - expected).abs();
                prop_assert!(
                    diff <= 1e-11,
                    "3D T(-h)[{}, {}] = {} vs D^-1 T(h)^T D = {}",
                    i,
                    j,
                    t_neg[(i, j)],
                    expected
                );
            }
        }

        let c_pos = model.closeness(h);
        let c_neg = model.closeness(neg_h);
        prop_assert!(
            c_pos > 0.0 && c_pos <= 1.0 + 1e-15,
            "closeness(+h) = {} outside (0, 1]",
            c_pos
        );
        prop_assert!(
            c_neg > 0.0 && c_neg <= 1.0 + 1e-15,
            "closeness(-h) = {} outside (0, 1]",
            c_neg
        );
        prop_assert!(
            (c_pos - c_neg).abs() <= 1e-12,
            "closeness(+h)={} != closeness(-h)={}",
            c_pos,
            c_neg
        );

        let max_len = model
            .rates
            .iter()
            .flat_map(|r| r.mean_lengths())
            .fold(0.0f64, f64::max);
        let scale = 1e6 * max_len / norm3(h);
        let h_far = h.map(|v| v * scale);
        let t_far = model.transition(h_far);
        for i in 0..k {
            for j in 0..k {
                prop_assert!(
                    (t_far[(i, j)] - p[j]).abs() <= 1e-10,
                    "3D T(far)[{}, {}] = {} vs {}",
                    i,
                    j,
                    t_far[(i, j)],
                    p[j]
                );
            }
        }
    }

    /// INV-TG-1 (Non-reversible 3D Reversal):
    /// For a non-reversible generator scaled across principal axes and a lag in the positive
    /// principal octant, `T(-h) = D^-1 T(h)^T D` and `closeness(-h) = closeness(h)`.
    #[test]
    fn inv_tg_1_model3d_nonreversible_reversal(
        q0 in irreducible_rate_matrix(),
        scales in proptest::array::uniform3(0.3f64..=2.0),
        hp in proptest::array::uniform3(0.2f64..=3.0),
        (az, dip, rake) in (0.0f64..=360.0, -90.0f64..=90.0, -180.0f64..=180.0),
    ) {
        let p = q0.stationary().expect("irreducible stationary");
        let k = p.len();
        let rates: [RateMatrix; 3] = std::array::from_fn(|v| {
            RateMatrix::new(q0.matrix() * scales[v]).expect("scaled generator")
        });
        let model = TransitionModel::new(p.clone(), rates, [az, dip, rake], k - 1)
            .expect("valid non-reversible 3D model");

        let col0 = model.to_principal([1.0, 0.0, 0.0]);
        let col1 = model.to_principal([0.0, 1.0, 0.0]);
        let col2 = model.to_principal([0.0, 0.0, 1.0]);
        let h = [dot3(hp, col0), dot3(hp, col1), dot3(hp, col2)];
        let neg_h = h.map(|v| -v);

        let t_pos = model.transition(h);
        let t_neg = model.transition(neg_h);
        for i in 0..k {
            for j in 0..k {
                let expected = p[j] * t_pos[(j, i)] / p[i];
                prop_assert!(
                    (t_neg[(i, j)] - expected).abs() <= 1e-11,
                    "non-reversible 3D T(-h)[{}, {}] = {} vs {}",
                    i,
                    j,
                    t_neg[(i, j)],
                    expected
                );
            }
        }
        let c_pos = model.closeness(h);
        let c_neg = model.closeness(neg_h);
        prop_assert!(
            (c_pos - c_neg).abs() <= 1e-12,
            "non-reversible closeness(+h)={} != closeness(-h)={}",
            c_pos,
            c_neg
        );
    }

    /// INV-TG-2 (Rotation Equivariance & Principal Axis Reduction):
    /// Rotating model and lag together preserves `T(h)` and `closeness(h)` to `1e-11`;
    /// along each principal axis `v`, `TransitionModel::transition(h * e_v)` equals
    /// `rates[v].transition(h)`.
    #[test]
    fn inv_tg_2_rotation_equivariance_and_principal_axes(
        base in anisotropic_transition_model(),
        (az, dip, rake) in (0.0f64..=360.0, -90.0f64..=90.0, -180.0f64..=180.0),
        raw_hp in proptest::array::uniform3(-4.0f64..=4.0),
        h_axis in 0.05f64..=8.0,
    ) {
        let hp = if norm3(raw_hp) < 1e-3 {
            [1.0, -0.5, 0.25]
        } else {
            raw_hp
        };
        let m0 = TransitionModel::new(
            base.proportions.clone(),
            base.rates.clone(),
            [0.0; 3],
            base.background,
        )
        .expect("unrotated model");
        let m_rot = TransitionModel::new(
            base.proportions.clone(),
            base.rates.clone(),
            [az, dip, rake],
            base.background,
        )
        .expect("rotated model");

        let col0 = m_rot.to_principal([1.0, 0.0, 0.0]);
        let col1 = m_rot.to_principal([0.0, 1.0, 0.0]);
        let col2 = m_rot.to_principal([0.0, 0.0, 1.0]);
        let h_world = [dot3(hp, col0), dot3(hp, col1), dot3(hp, col2)];

        let hp_back = m_rot.to_principal(h_world);
        for a in 0..3 {
            prop_assert!(
                (hp_back[a] - hp[a]).abs() <= 1e-11,
                "to_principal round-trip axis {}: {} vs {}",
                a,
                hp_back[a],
                hp[a]
            );
        }

        let t_diff = (m_rot.transition(h_world) - m0.transition(hp)).amax();
        prop_assert!(
            t_diff <= 1e-11,
            "rotation equivariance T(h) diff {}",
            t_diff
        );
        let c_diff = (m_rot.closeness(h_world) - m0.closeness(hp)).abs();
        prop_assert!(
            c_diff <= 1e-11,
            "rotation equivariance closeness diff {}",
            c_diff
        );

        let std_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let rot_axes = [
            [col0[0], col1[0], col2[0]],
            [col0[1], col1[1], col2[1]],
            [col0[2], col1[2], col2[2]],
        ];
        for v in 0..3 {
            let expected = m0.rates[v].transition(h_axis);
            let lag0 = std_axes[v].map(|x| x * h_axis);
            let diff0 = (m0.transition(lag0) - expected.matrix()).amax();
            prop_assert!(
                diff0 <= 1e-12,
                "unrotated axis {} diff {}",
                v,
                diff0
            );
            let lag_rot = rot_axes[v].map(|x| x * h_axis);
            let diff_rot = (m_rot.transition(lag_rot) - expected.matrix()).amax();
            prop_assert!(
                diff_rot <= 1e-11,
                "rotated axis {} diff {}",
                v,
                diff_rot
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// INV-TG-3 (Experimental Row-Sums: `downhole`):
    /// Every non-NaN row of `downhole` is in `[0, 1]` and sums to `1.0` within `1e-12`.
    #[test]
    fn inv_tg_3_downhole_row_sums(
        k in 2usize..=4,
        n_holes in 1usize..=3,
        thicknesses in proptest::collection::vec(0.2f64..=2.5, 18),
        raw_gaps in proptest::collection::vec(0.0f64..=1.2, 18),
        raw_codes in proptest::collection::vec(0u32..5, 18),
        up in any::<bool>(),
    ) {
        let per_hole = 6;
        let mut holes = Vec::with_capacity(n_holes * per_hole);
        let mut from = Vec::with_capacity(n_holes * per_hole);
        let mut to = Vec::with_capacity(n_holes * per_hole);
        let mut codes = Vec::with_capacity(n_holes * per_hole);
        for h in 0..n_holes {
            let mut depth = 0.0;
            for j in 0..per_hole {
                let idx = h * per_hole + j;
                if j > 0 && raw_gaps[idx] > 0.7 {
                    depth += raw_gaps[idx];
                }
                let next = depth + thicknesses[idx];
                holes.push(format!("H{h}"));
                from.push(depth);
                to.push(next);
                let c = if raw_codes[idx] == 4 {
                    MISSING
                } else {
                    (raw_codes[idx] as usize % k) as Code
                };
                codes.push(c);
                depth = next;
            }
        }
        let seqs = SequenceSet::from_intervals(&holes, &from, &to, &codes, k)
            .expect("valid drillhole intervals");
        let dir = if up { Direction::Up } else { Direction::Down };
        let lags = [0.5, 1.5, 3.0, 12.0];
        let exp = downhole(&seqs, dir, &lags, 0.5).expect("downhole succeeds");
        verify_experimental_rows(&exp, k)?;
    }

    /// INV-TG-3 (Experimental Row-Sums: `experimental` on 3D points):
    /// Every non-NaN row of `experimental` is in `[0, 1]` and sums to `1.0` within `1e-12`.
    #[test]
    fn inv_tg_3_experimental_points_row_sums(
        k in 2usize..=4,
        pts in proptest::collection::vec(
            (
                proptest::array::uniform3(0.0f64..=15.0),
                0u32..5,
            ),
            10..=35,
        ),
        use_dir in any::<bool>(),
        az in 0.0f64..=360.0,
        dip in -45.0f64..=45.0,
        directed in any::<bool>(),
    ) {
        let coords: Vec<[f64; 3]> = pts.iter().map(|(c, _)| *c).collect();
        let codes: Vec<Code> = pts
            .iter()
            .map(|(_, c)| if *c == 4 { MISSING } else { (*c as usize % k) as Code })
            .collect();
        let spec = PairSpec {
            direction: use_dir.then_some([az, dip]),
            lag: 2.5,
            n_lags: 5,
            lag_tolerance: 1.25,
            angle_tolerance: 30.0,
            bandwidth: f64::INFINITY,
            vertical_bandwidth: f64::INFINITY,
            directed,
            pairs: PairFilter::All,
        };
        let exp = experimental(&coords, &codes, None, k, &spec).expect("experimental succeeds");
        verify_experimental_rows(&exp, k)?;
    }

    /// INV-TG-3 (Experimental Row-Sums: `on_grid`):
    /// Every non-NaN row of `on_grid` is in `[0, 1]` and sums to `1.0` within `1e-12`.
    #[test]
    fn inv_tg_3_on_grid_row_sums(
        k in 2usize..=4,
        count in proptest::array::uniform3(2usize..=5),
        raw_codes in proptest::collection::vec(0u32..5, 125),
        raw_mask in proptest::collection::vec(any::<bool>(), 125),
        raw_offset in proptest::array::uniform3(-2i64..=2),
        n_lags in 1usize..=5,
    ) {
        let grid = Grid::new([0.0; 3], [1.0, 2.0, 0.5], count).expect("valid grid");
        let n = grid.n_cells();
        let codes: Vec<Code> = raw_codes[..n]
            .iter()
            .map(|&c| if c == 4 { MISSING } else { (c as usize % k) as Code })
            .collect();
        let mask = &raw_mask[..n];
        let offset = if raw_offset == [0, 0, 0] {
            [1, 0, 0]
        } else {
            raw_offset
        };
        let exp = on_grid(&codes, &grid, Some(mask), offset, n_lags, k)
            .expect("on_grid succeeds");
        verify_experimental_rows(&exp, k)?;
    }
}

/// CE-Domain (Carle Ellipsoidal Interpolation Counterexample):
/// Constructs a valid 4-state `TransitionModel` whose principal rate matrices are strongly
/// non-proportional (state 0 transitions primarily to state 1 along x', and primarily to state 2
/// along y'). Each principal axis is valid, yet Carle ellipsoidal interpolation along the diagonal
/// `[1, 1, 0]` produces a negative background fill rate and returns `Err(Error::InvalidInput(_))`.
#[test]
fn ce_domain_carle_ellipsoidal_off_axis_counterexample() {
    let p = vec![0.25, 0.25, 0.25, 0.25];
    let rx = RateMatrix::new(Mat::from_row_slice(
        4,
        4,
        &[
            -0.99, 0.98, 0.00, 0.01, //
            0.98, -0.99, 0.01, 0.00, //
            0.00, 0.01, -0.02, 0.01, //
            0.01, 0.00, 0.01, -0.02,
        ],
    ))
    .expect("valid rx");
    let ry = RateMatrix::new(Mat::from_row_slice(
        4,
        4,
        &[
            -0.99, 0.00, 0.98, 0.01, //
            0.00, -0.02, 0.01, 0.01, //
            0.98, 0.01, -0.99, 0.00, //
            0.01, 0.01, 0.00, -0.02,
        ],
    ))
    .expect("valid ry");
    let rz = rx.clone();

    let model = TransitionModel::new(p, [rx.clone(), ry.clone(), rz.clone()], [0.0; 3], 3)
        .expect("principal rate matrices satisfy validation and p^T R = 0");

    // Principal axes remain valid.
    assert_eq!(model.rates_along([1.0, 0.0, 0.0]).expect("x axis"), rx);
    assert_eq!(model.rates_along([0.0, 1.0, 0.0]).expect("y axis"), ry);
    assert_eq!(model.rates_along([0.0, 0.0, 1.0]).expect("z axis"), rz);

    // Off-axis diagonal violates Carle ellipsoidal background fill (`r[(0, 3)] < 0`).
    let err = model.rates_along([1.0, 1.0, 0.0]).unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput(_)),
        "expected Error::InvalidInput on incompatible off-axis diagonal, got {err:?}"
    );
}
