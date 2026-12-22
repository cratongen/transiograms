"""Formal invariant and counterexample-regression property tests across Python and Rust layers.

Uses a deterministic seeded ``numpy.random.Generator`` runner (``run_property``) with zero extra
dependencies beyond NumPy, pytest, and optional matplotlib (for ``tg.plot`` regressions).
"""

import json
import math

import numpy as np
import pytest
import transiograms as tg

COMMON_KEYS = {"protocol", "kind", "columns", "units", "categories", "crs", "length_unit"}


def run_property(check, *, trials: int = 30, seed: int = 20261221) -> None:
    """Run a randomized property check deterministically over ``trials`` independent seeds."""
    for trial in range(trials):
        rng = np.random.default_rng(seed + trial)
        try:
            check(rng, trial)
        except AssertionError as exc:
            msg = f"property failed on trial={trial}, seed={seed + trial}: {exc}"
            raise AssertionError(msg) from exc


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plt.close("all")


class _Proto:
    """Minimal ``__minetypes__`` protocol wrapper for tests."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def __minetypes__(self) -> dict:
        return self._payload


def _readonly(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr)
    out.flags.writeable = False
    return out


def _random_rate_matrix(rng: np.random.Generator, k: int) -> np.ndarray:
    q = rng.uniform(0.1, 2.0, size=(k, k))
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _random_model3d(rng: np.random.Generator, k: int) -> tg.TransitionModel:
    raw = rng.uniform(0.2, 1.0, size=k)
    proportions = raw / raw.sum()
    proportions[-1] = 1.0 - proportions[:-1].sum()
    scales = rng.uniform(4.0, 18.0, size=3)
    lengths = np.empty((3, k), dtype=float)
    for axis in range(3):
        if k == 2:
            lengths[axis] = scales[axis] * proportions
        else:
            phi = rng.uniform(0.85, 1.15, size=k)
            lengths[axis] = scales[axis] * proportions / phi
    return tg.TransitionModel.from_geology(proportions, lengths)


# ---------------------------------------------------------------------------
# 1. Markov chains (INV-CHAIN-1..3, INV-CORE-2..3, CE-8, CE-9)
# ---------------------------------------------------------------------------


def test_markov_chain_semigroup_stationarity_and_reversibility():
    """INV-CHAIN-1, INV-CHAIN-2: Chapman-Kolmogorov semigroup, stationarity, and balance."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 6))
        q = _random_rate_matrix(rng, k)
        chain = tg.MarkovChain.from_rates(q)
        p = chain.proportions
        lengths = chain.mean_lengths
        pi_emb = chain.transition_matrix

        # Carle-Fogg identity: Q = diag(1 / L) (Pi - I)
        rebuilt_q = (pi_emb - np.eye(k)) / lengths[:, None]
        np.testing.assert_allclose(chain.generator, rebuilt_q, atol=1e-12)
        np.testing.assert_allclose(p @ chain.generator, 0.0, atol=1e-11)

        # Semigroup T(0) = I, T(h1 + h2) = T(h1) T(h2), row stochastic, stationary, Liouville
        h1 = float(rng.uniform(0.05, 3.0))
        h2 = float(rng.uniform(0.05, 3.0))
        t0 = chain.transition_at(0.0)
        t1 = chain.transition_at(h1)
        t2 = chain.transition_at(h2)
        t12 = chain.transition_at(h1 + h2)
        np.testing.assert_allclose(t0, np.eye(k), atol=1e-14)
        np.testing.assert_allclose(t12, t1 @ t2, atol=1e-11)
        assert float(np.linalg.det(t1)) == pytest.approx(
            math.exp(h1 * float(np.trace(chain.generator))), rel=1e-10, abs=1e-12
        )
        for mat in (t1, t2, t12):
            assert np.all(mat >= -1e-15)
            np.testing.assert_allclose(mat.sum(axis=1), 1.0, atol=1e-12)
            np.testing.assert_allclose(p @ mat, p, atol=1e-11)

        # Asymmetry is always skew-symmetric with zero row sums
        asym = chain.asymmetry()
        np.testing.assert_allclose(asym + asym.T, 0.0, atol=1e-12)
        np.testing.assert_allclose(asym.sum(axis=1), 0.0, atol=1e-12)

        # Maximum-entropy (from_geology without embedded) satisfies detailed balance
        raw = rng.uniform(0.25, 1.0, size=k)
        props = raw / raw.sum()
        props[-1] = 1.0 - props[:-1].sum()
        mean_l = 5.0 * props if k == 2 else 5.0 * props / rng.uniform(0.9, 1.1, size=k)
        rev_chain = tg.MarkovChain.from_geology(props, mean_l, symmetric=True)
        q_rev = rev_chain.generator
        flux = rev_chain.proportions[:, None] * q_rev
        np.testing.assert_allclose(flux, flux.T, atol=1e-11)
        np.testing.assert_allclose(rev_chain.asymmetry(), 0.0, atol=1e-11)

        # Kemeny-Snell proportion_std matches pure-NumPy oracle and scales as 1/sqrt(n)
        fixed_p = rng.dirichlet(np.ones(k) * 2.0, size=k)
        fixed = tg.MarkovChain.from_matrix(fixed_p, step=1.0)
        n_steps = int(rng.integers(20, 200))
        std = fixed.proportion_std(n_steps)
        oracle = tg.checks.kemeny_snell_std(fixed_p, n_steps)
        np.testing.assert_allclose(std, oracle, atol=1e-12)
        np.testing.assert_allclose(fixed.proportion_std(4 * n_steps), std / 2.0, atol=1e-12)

    run_property(check)


def test_markov_chain_transition_at_huge_lag_no_u64_saturation():
    """CE-9 regression: h / step > u64::MAX must never silently saturate n as u64."""
    # Even-period cycles have a negative real eigenvalue (-1), so no real matrix logarithm.
    periodic_2 = tg.MarkovChain.from_matrix([[0.0, 1.0], [1.0, 0.0]], step=1.0)
    periodic_4 = tg.MarkovChain.from_matrix(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]],
        step=0.5,
    )
    assert periodic_2.generator is None
    assert periodic_4.generator is None

    for chain, step in ((periodic_2, 1.0), (periodic_4, 0.5)):
        for huge_h in (1e22 * step, 1e30 * step, 1e100 * step):
            with pytest.raises(tg.InvalidInput):
                chain.transition_at(huge_h)

    # Aperiodic fixed chains with a generator fall back to exp(Q h) -> 1 p^T.
    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 5))
        q = _random_rate_matrix(rng, k)
        step = float(rng.uniform(0.25, 2.0))
        p_step = tg.MarkovChain.from_rates(q).transition_at(step)
        fixed = tg.MarkovChain.from_matrix(p_step, step=step)
        assert fixed.generator is not None

        huge_h = float(10.0 ** rng.uniform(22.0, 40.0)) * step
        mat = fixed.transition_at(huge_h)
        assert np.all(np.isfinite(mat))
        assert np.all((mat >= 0.0) & (mat <= 1.0))
        np.testing.assert_allclose(mat.sum(axis=1), 1.0, atol=1e-12)
        expected = np.broadcast_to(fixed.proportions, (k, k))
        np.testing.assert_allclose(mat, expected, atol=1e-10)

    run_property(check, trials=20)


def test_markov_chain_bridge_conditioning_and_touching_intervals():
    """INV-CHAIN-3 & CE-8: discrete and continuous bridges preserve hard data without NaN."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 5))
        q = _random_rate_matrix(rng, k)
        chain = tg.MarkovChain.from_rates(q)
        length = 10.0
        # Include touching intervals (gap = 0) and a positive bridge gap.
        c0, c1, c2 = (int(rng.integers(0, k)) for _ in range(3))
        res = chain.simulate(
            length,
            n=4,
            seed=int(rng.integers(0, 10**6)),
            hard_from=[1.0, 2.0, 6.0],
            hard_to=[2.0, 3.0, 7.0],
            hard_codes=[c0, c1, c2],
        )
        assert np.all(np.isfinite(res["from"])) and np.all(np.isfinite(res["to"]))
        for r in range(4):
            sel = res["realization"] == r
            starts = res["from"][sel]
            ends = res["to"][sel]
            codes = res["code"][sel]
            assert starts[0] == pytest.approx(0.0, abs=1e-12)
            assert ends[-1] == pytest.approx(length, abs=1e-12)
            assert np.all(ends > starts)
            np.testing.assert_allclose(starts[1:], ends[:-1], atol=1e-12)
            for mid, want in ((1.5, c0), (2.5, c1), (6.5, c2)):
                idx = int(np.flatnonzero((starts <= mid) & (mid < ends))[0])
                assert int(codes[idx]) == want

    run_property(check, trials=20)


# ---------------------------------------------------------------------------
# 2. HMM & HSMM (INV-HMM-1..3, INV-HSMM-1..3, CE-10, CE-11, CE-12, CE-13)
# ---------------------------------------------------------------------------


def test_poisson_zero_rate_floored_contract():
    """DP-5 contract: Poisson(0) floors rate at 1e-300 (preserving EM stability) and rejects non-integers."""
    p0 = tg.Poisson(0.0)
    ld = p0.log_density([0, 1, 2, 5, 100, np.nan, -1, 1.5])
    assert ld[0] == pytest.approx(0.0, abs=1e-15)
    for idx, val in zip(range(1, 5), (1, 2, 5, 100), strict=True):
        want = val * math.log(1e-300) - 1e-300 - math.lgamma(val + 1)
        assert ld[idx] == pytest.approx(want, abs=1e-10)
    assert ld[5] == 0.0
    assert ld[6] == -np.inf and ld[7] == -np.inf
    np.testing.assert_array_equal(p0.sample(20, seed=0), np.zeros((20, 1)))

    def check(rng: np.random.Generator, _trial: int) -> None:
        lam = float(rng.uniform(0.1, 10.0))
        mv = tg.Poisson([0.0, lam])
        count = int(rng.integers(0, 12))
        pos = int(rng.integers(1, 10))
        xs = np.array([[0.0, float(count)], [float(pos), float(count)], [np.nan, float(count)]])
        out = mv.log_density(xs)
        exact = count * math.log(lam) - lam - math.lgamma(count + 1)
        floored = exact + pos * math.log(1e-300) - 1e-300 - math.lgamma(pos + 1)
        assert out[0] == pytest.approx(exact, abs=1e-12)
        assert out[1] == pytest.approx(floored, abs=1e-10)
        assert out[2] == pytest.approx(exact, abs=1e-12)

    run_property(check)


def test_gaussian_diag_and_spherical_reject_upper_triangle_entries():
    """CE-11 regression: Diag/Spherical Gaussian rejects non-zero upper-triangle off-diagonals."""
    # Exact CE-11 witness: |s[0,1] - s[1,0]| = 1e-13 <= 1e-12 * scale passes symmetry,
    # lower triangle is 0, yet upper triangle is non-zero.
    upper_eps = np.array([[1.0, 1e-13], [0.0, 1.0]])
    upper_asym = np.array([[1.0, 0.3], [0.0, 1.0]])
    lower_asym = np.array([[1.0, 0.0], [0.3, 1.0]])
    sym_off = np.array([[1.0, 0.2], [0.2, 1.0]])

    for bad in (upper_eps, upper_asym, lower_asym, sym_off):
        with pytest.raises(tg.InvalidInput):
            tg.Gaussian([0.0, 0.0], bad, covariance_type="diag")

    for cov_type in ("diag", "spherical"):
        base = tg.Gaussian(
            [0.0, 0.0],
            [1.0, 1.0] if cov_type == "diag" else 1.0,
            covariance_type=cov_type,
        )
        payload = json.loads(base.to_json())
        payload["covariance"] = [[1.0, 1e-13], [0.0, 1.0]]
        with pytest.raises(tg.InvalidInput):
            tg.Gaussian.from_json(json.dumps(payload))


def test_hmm_inference_log_scaled_equivalence_and_brute_force():
    """INV-HMM-1, INV-HMM-2, INV-HMM-3: forward-backward, Viterbi, log==scaled, EM monotonicity."""

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 4))
        t_len = int(rng.integers(4, 8))
        start = rng.dirichlet(np.ones(k) * 2.0)
        trans = rng.dirichlet(np.ones(k) * 2.0, size=k)

        if trial % 2 == 0:
            means = rng.uniform(-3.0, 3.0, size=(k, 1))
            vars_ = rng.uniform(0.5, 2.5, size=(k, 1))
            dists = [tg.Gaussian(means[j], vars_[j], covariance_type="diag") for j in range(k)]
            x = rng.normal(0.0, 2.0, size=(t_len, 1))
        else:
            rates = rng.uniform(0.5, 5.0, size=(k, 1))
            dists = [tg.Poisson(rates[j]) for j in range(k)]
            x = rng.poisson(2.5, size=(t_len, 1)).astype(float)

        hmm_log = tg.HiddenMarkovModel(
            dists, start=start, transition=trans, direction="down", implementation="log"
        )
        hmm_scl = tg.HiddenMarkovModel(
            dists, start=start, transition=trans, direction="down", implementation="scaled"
        )

        log_b = np.column_stack([d.log_density(x) for d in dists])
        ll, best_path, best_lp, gamma_ref, _ = tg.checks.brute_force_hmm(start, trans, log_b)

        assert hmm_log.score(x) == pytest.approx(ll, abs=1e-11)
        assert hmm_scl.score(x) == pytest.approx(ll, abs=1e-11)

        gamma_log = hmm_log.predict_proba(x)
        gamma_scl = hmm_scl.predict_proba(x)
        np.testing.assert_allclose(gamma_log.sum(axis=1), 1.0, atol=1e-12)
        assert np.all((gamma_log >= 0.0) & (gamma_log <= 1.0))
        np.testing.assert_allclose(gamma_log, gamma_ref, atol=1e-11)
        np.testing.assert_allclose(gamma_scl, gamma_ref, atol=1e-11)

        vpath, vlp = hmm_log.viterbi(x)
        np.testing.assert_array_equal(vpath, best_path)
        assert float(vlp[0]) == pytest.approx(best_lp, abs=1e-11)
        np.testing.assert_array_equal(hmm_log.predict(x, algorithm="map"), np.argmax(gamma_log, axis=1))

        # Clamping exactness (INV-HMM-3): clamped step receives probability 1 on its label
        clamp_t = int(rng.integers(0, t_len))
        clamp_state = int(rng.integers(0, k))
        labels = np.full(t_len, -1, dtype=int)
        labels[clamp_t] = clamp_state
        gamma_clamped = hmm_log.predict_proba(x, labels=labels)
        assert gamma_clamped[clamp_t, clamp_state] == pytest.approx(1.0, abs=1e-12)
        assert int(hmm_log.predict(x, labels=labels)[clamp_t]) == clamp_state

    run_property(check, trials=25)

    # EM monotonicity over randomized fits
    def check_em(rng: np.random.Generator, _trial: int) -> None:
        obs = [rng.normal(0.0, 1.0, size=(40, 1)), rng.normal(2.5, 1.0, size=(40, 1))]
        model = tg.HiddenMarkovModel(
            2, max_iter=15, tol=1e-9, seed=int(rng.integers(0, 10**6)), direction="down"
        ).fit(obs)
        h = model.history
        assert np.all(np.isfinite(h))
        assert np.all(np.diff(h) >= -1e-9 * np.maximum(np.abs(h[:-1]), 1.0))

    run_property(check_em, trials=10)


def test_hsmm_geometric_reduction_and_brute_force_posterior():
    """INV-HSMM-1, INV-HSMM-2, INV-HSMM-3: geometric HMM reduction, brute-force oracle, EM."""

    def check_geom_reduction(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 4))
        start = rng.dirichlet(np.ones(k) * 2.0)
        # Keep self-transition <= 0.75 so truncation mass < 1e-14 with modest max_duration.
        trans = rng.uniform(0.1, 1.0, size=(k, k))
        np.fill_diagonal(trans, 0.0)
        stay = rng.uniform(0.1, 0.75, size=k)
        trans = trans / trans.sum(axis=1, keepdims=True) * (1.0 - stay)[:, None]
        np.fill_diagonal(trans, stay)

        dists = [tg.Gaussian([float(j * 2.0)], 1.0) for j in range(k)]
        hmm = tg.HiddenMarkovModel(dists, start=start, transition=trans, direction="down")
        max_d = max(30, math.ceil(math.log(1e-14) / math.log(float(stay.max()))) + 2)
        hsmm = tg.HiddenSemiMarkovModel.from_hmm(hmm, max_duration=max_d)
        _, obs = hmm.sample([30], seed=int(rng.integers(0, 10**6)))
        x = obs[0]

        assert hsmm.score(x) == pytest.approx(hmm.score(x), abs=1e-10)
        np.testing.assert_allclose(hsmm.predict_proba(x), hmm.predict_proba(x), atol=1e-10)
        v_hsmm, lp_hsmm = hsmm.viterbi(x)
        v_hmm, lp_hmm = hmm.viterbi(x)
        np.testing.assert_array_equal(v_hsmm, v_hmm)
        assert float(lp_hsmm[0]) == pytest.approx(float(lp_hmm[0]), abs=1e-10)

    run_property(check_geom_reduction, trials=15)

    def check_brute_force(rng: np.random.Generator, _trial: int) -> None:
        k = 3
        t_len = 6
        start = rng.dirichlet(np.ones(k) * 2.0)
        trans = rng.uniform(0.2, 1.0, size=(k, k))
        np.fill_diagonal(trans, 0.0)
        trans /= trans.sum(axis=1, keepdims=True)

        durs = [
            tg.Geometric(float(rng.uniform(0.2, 0.8))),
            tg.ShiftedPoisson(float(rng.uniform(0.5, 3.0))),
            tg.NegativeBinomial(float(rng.uniform(1.0, 4.0)), float(rng.uniform(0.3, 0.8))),
        ]
        max_d = [4, 5, 4]
        dists = [tg.Gaussian([float(j * 1.5)], 1.0) for j in range(k)]
        hsmm = tg.HiddenSemiMarkovModel(
            dists,
            durs,
            start=start,
            transition=trans,
            max_duration=max_d,
            direction="down",
        )
        _, obs = hsmm.sample(t_len, seed=int(rng.integers(0, 10**6)))
        x = obs[0]

        log_b = np.column_stack([d.log_density(x) for d in dists])
        pmfs = [d.pmf(m) for d, m in zip(durs, max_d)]
        for pmf in pmfs:
            assert np.all(pmf >= 0.0) and pmf.sum() == pytest.approx(1.0, abs=1e-12)
        log_d = [np.log(p) for p in pmfs]
        with np.errstate(divide="ignore"):
            log_s = [np.log(np.cumsum(p[::-1])[::-1]) for p in pmfs]
        ll, best_path, best_lp, gamma_ref, ent_ref = tg.checks.brute_force_hsmm(
            start, trans, log_d, log_s, log_b
        )
        assert hsmm.score(x) == pytest.approx(ll, abs=1e-11)
        gamma = hsmm.predict_proba(x)
        np.testing.assert_allclose(gamma.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(gamma, gamma_ref, atol=1e-11)
        vpath, vlp = hsmm.viterbi(x)
        np.testing.assert_array_equal(vpath, best_path)
        assert float(vlp[0]) == pytest.approx(best_lp, abs=1e-11)
        assert (hsmm.icl(x) - hsmm.bic(x)) / 2.0 == pytest.approx(ent_ref, abs=1e-9)

    run_property(check_brute_force, trials=15)


# ---------------------------------------------------------------------------
# 3. Transiograms (INV-TG-1..3)
# ---------------------------------------------------------------------------


def test_transiogram_1d_and_3d_semigroup_reversal_and_closeness():
    """INV-TG-1, INV-TG-2, INV-TG-3: 1D/3D reversal, semigroup, closeness, empirical simplex."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 5))
        q = _random_rate_matrix(rng, k)
        m1 = tg.TransiogramModel.markov(q)
        p1 = m1.proportions
        h1, h2 = float(rng.uniform(0.1, 3.0)), float(rng.uniform(0.1, 3.0))

        np.testing.assert_allclose(m1.transition(0.0), np.eye(k), atol=1e-14)
        np.testing.assert_allclose(m1.transition(h1 + h2), m1.transition(h1) @ m1.transition(h2), atol=1e-11)
        t_pos = m1.transition(h1)
        t_neg = m1.transition(-h1)
        rev = (p1[None, :] * t_pos.T) / p1[:, None]
        np.testing.assert_allclose(t_neg, rev, atol=1e-11)

        m3 = _random_model3d(rng, k)
        p3 = m3.proportions
        vec = rng.uniform(-3.0, 3.0, size=3)
        if np.linalg.norm(vec) < 0.1:
            vec[0] = 1.0
        t3_0 = m3.transition([0.0, 0.0, 0.0])
        t3_p = m3.transition(vec)
        t3_n = m3.transition(-vec)
        np.testing.assert_allclose(t3_0, np.eye(k), atol=1e-14)
        np.testing.assert_allclose(t3_p.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(p3 @ t3_p, p3, atol=1e-10)
        np.testing.assert_allclose(t3_n, (p3[None, :] * t3_p.T) / p3[:, None], atol=1e-10)
        # Collinear semigroup along a fixed ray
        np.testing.assert_allclose(
            m3.transition(1.5 * vec), m3.transition(vec) @ m3.transition(0.5 * vec), atol=1e-10
        )
        # Closeness identity: det(T(h))^(1/(k-1)) and even symmetry c(h) == c(-h)
        assert m3.closeness([0.0, 0.0, 0.0]) == pytest.approx(1.0, abs=1e-14)
        c_pos = float(m3.closeness(vec))
        c_neg = float(m3.closeness(-vec))
        det_val = float(np.linalg.det(t3_p)) ** (1.0 / (k - 1))
        assert c_pos == pytest.approx(det_val, rel=1e-9, abs=1e-11)
        assert c_pos == pytest.approx(c_neg, rel=1e-11, abs=1e-12)

        # Experimental downhole transiogram simplex & counts consistency
        codes = rng.integers(0, k, size=40)
        exp = tg.downhole_transiogram(codes, lags=[1.0, 2.0, 4.0], categories=k)
        assert np.all(exp.counts >= 0.0)
        np.testing.assert_allclose(exp.tail_totals, exp.counts.sum(axis=2), atol=1e-12)
        for lag_idx in range(3):
            for row_idx in range(k):
                if exp.tail_totals[lag_idx, row_idx] > 0.0:
                    np.testing.assert_allclose(exp.probabilities[lag_idx, row_idx].sum(), 1.0, atol=1e-12)

    run_property(check, trials=25)


# ---------------------------------------------------------------------------
# 4. T-PROGS / tpsim (INV-TPSIM-1..3, CE-14)
# ---------------------------------------------------------------------------


def test_tpsim_svd_cutoff_rejection_and_prediction_simulation_invariants():
    """INV-TPSIM-1..3 & CE-14: svd_cutoff >= 1.0 rejected; exact hard data & quench descent."""
    base_model = tg.TransitionModel.from_geology(
        [0.5, 0.3, 0.2], [[10.0, 8.0, 6.0], [10.0, 8.0, 6.0], [3.0, 2.0, 1.5]]
    )
    grid = tg.Grid((0.0, 0.0, 0.0), (2.0, 2.0, 1.0), (4, 4, 3))
    xyz = np.array([[1.0, 1.0, 0.5], [5.0, 5.0, 1.5], [7.0, 3.0, 2.5]])
    codes = np.array([0, 1, 2])

    for bad_cutoff in (1.0, 1.0 + 1e-12, 2.5, -0.01, float("nan"), float("inf")):
        with pytest.raises(tg.InvalidInput):
            tg.tp_cokriging(base_model, grid, xyz, codes, svd_cutoff=bad_cutoff)
        with pytest.raises(tg.InvalidInput):
            tg.tprogs_simulate(base_model, grid, xyz, codes, n=1, seed=0, svd_cutoff=bad_cutoff, quench=False)

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 5))
        model = _random_model3d(rng, k)
        g = tg.Grid((0.0, 0.0, 0.0), (2.0, 2.0, 1.0), (4, 3, 2))
        mask = np.ones(g.n_cells, dtype=bool)
        inactive = rng.choice(g.n_cells, size=4, replace=False)
        mask[inactive] = False
        active = np.flatnonzero(mask)
        hard_cells = rng.choice(active, size=3, replace=False)
        hard_xyz = g.coords[hard_cells]
        hard_codes = rng.integers(0, k, size=3)

        pred = tg.tp_cokriging(model, g, hard_xyz, hard_codes, mask=mask)
        probs = pred.probabilities
        assert np.all(np.isnan(probs[inactive]))
        assert np.all(pred.most_likely[inactive] == -1)
        assert np.all(np.isnan(pred.entropy[inactive]))
        assert np.all((probs[active] >= 0.0) & (probs[active] <= 1.0))
        np.testing.assert_allclose(probs[active].sum(axis=1), 1.0, atol=1e-12)
        assert np.all((pred.entropy[active] >= -1e-15) & (pred.entropy[active] <= 1.0 + 1e-12))
        for cell, code in zip(hard_cells, hard_codes):
            assert probs[cell, code] == 1.0
            assert pred.most_likely[cell] == code

        seed = int(rng.integers(0, 10**6))
        sim = tg.tprogs_simulate(
            model, g, hard_xyz, hard_codes, n=2, seed=seed, mask=mask, quench_iterations=3
        )
        sim2 = tg.tprogs_simulate(
            model, g, hard_xyz, hard_codes, n=2, seed=seed, mask=mask, quench_iterations=3
        )
        np.testing.assert_array_equal(sim.realizations, sim2.realizations)
        assert np.all(sim.realizations[:, inactive] == -1)
        assert np.all((sim.realizations[:, active] >= 0) & (sim.realizations[:, active] < k))
        for cell, code in zip(hard_cells, hard_codes):
            assert np.all(sim.realizations[:, cell] == code)
        for obj in sim.objective:
            assert np.all(np.diff(obj) <= 1e-12)

    run_property(check, trials=15)


# ---------------------------------------------------------------------------
# 5. MCRF / MCP (INV-MCRF-1..2, CE-15)
# ---------------------------------------------------------------------------


def test_mcrf_closeness_limit_rejection_and_eq14_matches_brute_force():
    """INV-MCRF-1..2 & CE-15: invalid closeness_limit rejected; Eq. 14 == mcp_brute_force."""
    base_model = tg.TransitionModel.from_geology(
        [0.5, 0.3, 0.2], [[12.0, 8.0, 6.0], [12.0, 8.0, 6.0], [3.0, 2.0, 1.5]]
    )
    grid = tg.Grid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (5, 5, 1))
    xyz = np.array([[0.5, 0.5, 0.5], [4.5, 4.5, 0.5]])
    codes = np.array([0, 2])

    for bad_limit in (0.0, -0.05, 1.0 + 1e-9, 2.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(tg.InvalidInput):
            tg.mcp_predict(base_model, grid, xyz, codes, closeness_limit=bad_limit)
        with pytest.raises(tg.InvalidInput):
            tg.mcrf_simulate(base_model, grid, xyz, codes, n=1, seed=0, closeness_limit=bad_limit)

    # Eq. 14 == checks.mcp_brute_force and permutation invariance over neighbour ordering
    grid2d = tg.Grid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (11, 11, 1))
    x0 = np.array([5.5, 5.5, 0.5])
    center_cell = int(np.flatnonzero(np.all(grid2d.coords == x0, axis=1))[0])
    offsets = np.array([[2.0, 1.0, 0.0], [-2.0, 2.0, 0.0], [-1.0, -3.0, 0.0], [3.0, -2.0, 0.0]], dtype=float)

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 4))
        model = _random_model3d(rng, k)
        n_nb = int(rng.integers(1, 5))
        chosen = rng.choice(len(offsets), size=n_nb, replace=False)
        pts = x0 + offsets[chosen]
        nb_codes = rng.integers(0, k, size=n_nb)

        pred = tg.mcp_predict(model, grid2d, pts, nb_codes, neighbours=n_nb, closeness_limit=1e-12)
        t_list = [model.transition(pt - x0) for pt in pts]
        oracle = tg.checks.mcp_brute_force(model.proportions, t_list, nb_codes.tolist())
        np.testing.assert_allclose(pred.probabilities[center_cell], oracle, atol=1e-10)

        # Neighbour permutation symmetry
        perm = rng.permutation(n_nb)
        pred_perm = tg.mcp_predict(
            model, grid2d, pts[perm], nb_codes[perm], neighbours=n_nb, closeness_limit=1e-12
        )
        np.testing.assert_allclose(
            pred_perm.probabilities[center_cell], pred.probabilities[center_cell], atol=1e-12
        )

        # MCRF simulation preserves hard data, sets corrected == 0, and is deterministic
        seed = int(rng.integers(0, 10**6))
        sim1 = tg.mcrf_simulate(model, grid2d, pts, nb_codes, n=2, seed=seed, closeness_limit=1e-4)
        sim2 = tg.mcrf_simulate(model, grid2d, pts, nb_codes, n=2, seed=seed, closeness_limit=1e-4)
        np.testing.assert_array_equal(sim1.realizations, sim2.realizations)
        np.testing.assert_array_equal(sim1.corrected, 0.0)
        snapped_cells, snapped_codes = grid2d.snap(pts, nb_codes)
        assert np.all(sim1.realizations[:, snapped_cells] == snapped_codes)

    run_property(check, trials=20)


# ---------------------------------------------------------------------------
# 6. __minetypes__ protocol invariants (INV-PROTO-1..2)
# ---------------------------------------------------------------------------


def test_minetypes_protocol_invariants():
    """INV-PROTO-1 & INV-PROTO-2: producer schema/immutability and consumer equivalence."""
    # O(1) lazy grid metadata on huge grid (no coordinate allocation)
    huge = tg.Grid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (100_000, 100_000, 100_000))
    huge_d = huge.__minetypes__()
    assert COMMON_KEYS <= set(huge_d) and "coords" not in huge_d
    assert huge_d["protocol"] == 1 and huge_d["kind"] == "grid"

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 5))
        names = [f"facies_{trial}_{j}" for j in range(k)]
        cats = tg.Categories(names)
        c_dict = cats.__minetypes__()
        assert COMMON_KEYS <= set(c_dict) and c_dict["protocol"] == 1
        assert c_dict["kind"] == "categories" and c_dict["names"] == names
        assert tg.Categories(_Proto(c_dict)) == cats

        grid = tg.Grid((0.0, 0.0, 0.0), (5.0, 5.0, 1.0), (3, 3, 2))
        g_dict = grid.__minetypes__()
        assert COMMON_KEYS <= set(g_dict) and "coords" not in g_dict
        assert tg.Grid(_Proto(g_dict)) == grid

        model = _random_model3d(rng, k)
        hard_cells = rng.choice(grid.n_cells, size=3, replace=False)
        hard_xyz = grid.coords[hard_cells]
        hard_codes = rng.integers(0, k, size=3)

        epsg = int(rng.integers(3000, 33000))
        g_proto = dict(g_dict, crs=f"epsg:{epsg}", length_unit=" m ")
        pts_proto = {
            "protocol": 1,
            "kind": "point_set",
            "coords": _readonly(hard_xyz.astype(np.float64)),
            "columns": {"lith": _readonly(hard_codes.astype(np.int32))},
            "units": {},
            "categories": {"lith": {"names": names, "colors": None, "mapping": {}, "other": None}},
            "crs": f'PROJCS["UTM",AUTHORITY["EPSG","{epsg}"]]',
            "length_unit": "m",
        }

        # Consumer equivalence: raw arrays == __minetypes__ wrappers
        pred_raw = tg.mcp_predict(model, grid, hard_xyz, hard_codes)
        pred_proto = tg.mcp_predict(model, _Proto(g_proto), _Proto(pts_proto))
        np.testing.assert_allclose(pred_proto.probabilities, pred_raw.probabilities, atol=1e-14)

        sim_raw = tg.mcrf_simulate(model, grid, hard_xyz, hard_codes, n=2, seed=trial)
        sim_proto = tg.mcrf_simulate(model, _Proto(g_proto), _Proto(pts_proto), n=2, seed=trial)
        np.testing.assert_array_equal(sim_proto.realizations, sim_raw.realizations)

        # Producer contract on Realizations
        rd = sim_proto.__minetypes__()
        assert COMMON_KEYS <= set(rd) and rd["protocol"] == 1 and rd["kind"] == "grid"
        assert "coords" not in rd
        assert rd["crs"] == f"epsg:{epsg}" and rd["length_unit"] == "m"
        for i in range(2):
            arr = rd["columns"][f"realization_{i}"]
            assert arr.dtype == np.int32 and arr.shape == (grid.n_cells,)
            assert arr.flags.c_contiguous and not arr.flags.writeable
            assert arr.dtype.byteorder in ("=", "|")
            np.testing.assert_array_equal(arr, sim_proto.realizations[i].astype(np.int32))

        # Validation rejects mismatched CRS, unit, non-zero rotation, and bool protocol
        with pytest.raises(tg.InvalidInput, match="crs mismatch"):
            tg.mcp_predict(model, _Proto(g_proto), _Proto(dict(pts_proto, crs=f"EPSG:{epsg + 1}")))
        with pytest.raises(tg.InvalidInput, match="length_unit mismatch"):
            tg.mcp_predict(model, _Proto(g_proto), _Proto(dict(pts_proto, length_unit="ft")))
        with pytest.raises(tg.InvalidInput, match="rotation"):
            tg.Grid(_Proto(dict(g_dict, rotation=(10.0, 0.0, 0.0))))
        with pytest.raises(tg.InvalidInput, match="protocol"):
            tg.Grid(_Proto(dict(g_dict, protocol=True)))

    run_property(check, trials=15)


# ---------------------------------------------------------------------------
# 7. Python helper regressions (CE-16)
# ---------------------------------------------------------------------------


def test_python_helpers_regressions_strip_log_selection_quasi_independence():
    """CE-16: strip_log empty/all-missing, selection all-NaN, quasi_independence checks."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # plot.strip_log: empty and all-missing codes raise InvalidInput
    with pytest.raises(tg.InvalidInput, match="empty"):
        tg.plot.strip_log([])
    with pytest.raises(tg.InvalidInput, match="non-missing"):
        tg.plot.strip_log([-1, -1, -1])

    # plot.selection: all-NaN criterion does not crash np.nanargmin
    table = {
        "states": [1, 2, 3],
        "aic": [np.nan, np.nan, np.nan],
        "bic": [42.0, np.nan, 35.0],
    }
    fig, ax = tg.plot.selection(table, criteria=("aic", "bic"))
    # Two series lines plus one star marker for finite bic (none for all-NaN aic)
    assert len(ax.get_lines()) == 3
    plt.close(fig)

    # checks.quasi_independence: non-square / non-2D / empty tables raise ValueError
    for bad in ([], [1, 2, 3], np.zeros((0, 0)), np.ones((2, 3)), np.ones((2, 2, 2))):
        with pytest.raises(ValueError, match="square"):
            tg.checks.quasi_independence(bad)

    # checks.quasi_independence: converges on BOTH row and column margins with zero diagonal
    def check_qi(rng: np.random.Generator, _trial: int) -> None:
        m = int(rng.integers(3, 7))
        # Generate strictly positive off-diagonal counts so IPF always has a unique interior fit.
        counts = rng.uniform(5.0, 50.0, size=(m, m))
        np.fill_diagonal(counts, 0.0)
        rows = counts.sum(axis=1)
        cols = counts.sum(axis=0)
        expected = tg.checks.quasi_independence(counts, tol=1e-12)

        assert expected.shape == (m, m)
        assert np.all(np.isfinite(expected)) and np.all(expected >= 0.0)
        np.testing.assert_array_equal(np.diag(expected), 0.0)
        scale = float(rows.sum())
        np.testing.assert_allclose(expected.sum(axis=1), rows, atol=1e-11 * scale)
        np.testing.assert_allclose(expected.sum(axis=0), cols, atol=1e-11 * scale)

        # Quasi-independence factorization: E_ij = a_i b_j off-diagonal -> cross-ratio invariant
        if m >= 4:
            lhs = expected[0, 1] * expected[2, 3]
            rhs = expected[0, 3] * expected[2, 1]
            assert lhs == pytest.approx(rhs, rel=1e-10)

    run_property(check_qi, trials=25)
