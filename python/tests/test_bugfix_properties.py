"""Property-based regression tests derived from historical Python/PyO3/plot/protocol bug fixes."""

import ast
import inspect
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import transiograms as tg

COMMON_KEYS = {"protocol", "kind", "columns", "units", "categories", "crs", "length_unit"}


def run_property(check, *, trials: int = 40, seed: int = 20260401) -> None:
    for trial in range(trials):
        rng = np.random.default_rng(seed + trial)
        try:
            check(rng, trial)
        except AssertionError as exc:
            raise AssertionError(f"property failed on trial={trial}, seed={seed + trial}: {exc}") from exc


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    plt.close("all")


class _ProtoWrapper:
    """Wraps a raw protocol v1 dict in an object exposing ``__minetypes__()``."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def __minetypes__(self) -> dict:
        return self._payload


def _readonly(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr)
    out.flags.writeable = False
    return out


def _random_rate_matrix(rng: np.random.Generator, k: int) -> np.ndarray:
    q = rng.uniform(0.05, 2.0, size=(k, k))
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _random_model3d(rng: np.random.Generator, k: int) -> tg.TransitionModel:
    raw = rng.uniform(0.2, 1.0, size=k)
    proportions = raw / raw.sum()
    proportions[-1] = 1.0 - proportions[:-1].sum()
    scales = rng.uniform(4.0, 20.0, size=3)
    lengths = np.empty((3, k), dtype=float)
    for axis in range(3):
        if k == 2:
            lengths[axis] = scales[axis] * proportions
        else:
            phi = rng.uniform(0.85, 1.15, size=k)
            lengths[axis] = scales[axis] * proportions / phi
    return tg.TransitionModel.from_geology(proportions, lengths)


def _assert_positive_zero(value: float, label: str) -> None:
    if value == 0.0:
        assert math.copysign(1.0, float(value)) > 0.0, f"{label} reported -0.0"
        assert not np.signbit(value), f"{label} had negative sign bit"


def _stub_callables():
    stub_path = Path(tg._transiograms.__file__).with_name("_transiograms.pyi")
    stub = ast.parse(stub_path.read_text(encoding="utf-8"))
    out = []
    for node in stub.body:
        if isinstance(node, ast.FunctionDef):
            out.append((node.name, getattr(tg._transiograms, node.name), node))
        elif isinstance(node, ast.ClassDef):
            cls = getattr(tg._transiograms, node.name)
            for member in node.body:
                is_prop = any(isinstance(d, ast.Name) and d.id == "property" for d in member.decorator_list)
                if isinstance(member, ast.FunctionDef) and not is_prop:
                    name = f"{node.name}.{member.name}"
                    if name.endswith(("__eq__", "__len__", "__repr__")):
                        continue
                    obj = cls if member.name == "__init__" else getattr(cls, member.name)
                    out.append((name, obj, member))
    return out


def _stub_signature(fn: ast.FunctionDef) -> list[tuple[str, str, object]]:
    args = fn.args
    pos = args.posonlyargs + args.args
    defaults = [None] * (len(pos) - len(args.defaults)) + [ast.literal_eval(d) for d in args.defaults]
    out = [
        (arg.arg, "positional", default)
        for arg, default in zip(pos, defaults)
        if arg.arg not in ("self", "cls")
    ]
    out += [
        (arg.arg, "keyword", None if default is None else ast.literal_eval(default))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults)
    ]
    return out


def _runtime_signature(obj: object) -> list[tuple[str, str, object]]:
    out = []
    for param in inspect.signature(obj).parameters.values():
        if param.name in ("self", "cls"):
            continue
        kind = "keyword" if param.kind == param.KEYWORD_ONLY else "positional"
        out.append((param.name, kind, None if param.default is param.empty else param.default))
    return out


# 1. Commit 8b7b03f — fix(chain): report a certain row's entropy as +0.0, not -0.0
def test_certain_row_entropy_has_no_negative_zero():
    """Commit 8b7b03f: a certain row must report +0.0, never -0.0, in Entropy fields."""

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 6))
        kind = "embedded" if trial % 2 == 0 else "fixed"
        perm = rng.permutation(k)
        n_det = k if trial % 4 == 0 else int(rng.integers(1, k + 1))
        det_rows = set(rng.choice(k, size=n_det, replace=False).tolist())

        p = np.zeros((k, k), dtype=float)
        for pos, row in enumerate(perm):
            nxt = int(perm[(pos + 1) % k])
            if int(row) in det_rows:
                p[row, nxt] = 1.0
            else:
                weights = rng.uniform(0.1, 1.0, size=k)
                if kind == "embedded":
                    weights[row] = 0.0
                p[row] = weights / weights.sum()

        ent = tg.MarkovChain.from_matrix(p, kind=kind).entropy()
        for row in det_rows:
            assert ent.post[row] == 0.0
            _assert_positive_zero(float(ent.post[row]), f"post[{row}]")
        for field in ("post", "pre", "post_normalized", "pre_normalized"):
            arr = getattr(ent, field)
            for idx, val in enumerate(arr):
                if np.isfinite(val):
                    _assert_positive_zero(float(val), f"{field}[{idx}]")
        _assert_positive_zero(float(ent.chain), "chain")
        _assert_positive_zero(float(ent.max), "max")
        if n_det == k:
            assert ent.chain == 0.0

    run_property(check)


# 2. Commit 9c4dac7 — fix(py): freeze the cell that holds a hard point
def test_fixed_chain_hard_points_freeze_containing_cell():
    """Commit 9c4dac7: fixed-chain hard points on boundaries and interiors freeze their cell."""

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 6))
        p = rng.dirichlet(np.ones(k), size=k)
        dyadic = trial % 2 == 0
        step = float(rng.integers(1, 11) * 0.25) if dyadic else float(rng.uniform(0.25, 2.5))
        n_cells = int(rng.integers(10, 22))
        length = step * n_cells

        if dyadic:
            n_hard = int(rng.integers(2, min(6, n_cells // 2)))
            chosen = np.sort(rng.choice(n_cells, size=n_hard, replace=False))
        else:
            candidates = np.arange(0, n_cells, 2)
            n_hard = int(rng.integers(2, min(6, len(candidates))))
            chosen = np.sort(rng.choice(candidates, size=n_hard, replace=False))

        hard_from = []
        expected_cells = []
        for idx_i, cell_idx in enumerate(chosen):
            if idx_i % 2 == 0:
                pos = step * float(cell_idx)
            else:
                pos = (float(cell_idx) + float(rng.uniform(0.05, 0.95))) * step
            hard_from.append(pos)
            cell = min(n_cells - 1, max(0, math.floor(pos / step)))
            if dyadic:
                assert cell == int(cell_idx)
            expected_cells.append(cell)

        assert len(set(expected_cells)) == len(expected_cells)
        hard_codes = rng.integers(0, k, size=len(hard_from))
        chain = tg.MarkovChain.from_matrix(p, step=step)
        sims = chain.simulate(
            length,
            n=16,
            seed=int(rng.integers(0, 10**6)),
            hard_from=hard_from,
            hard_to=hard_from if trial % 2 == 1 else None,
            hard_codes=hard_codes,
        )
        assert sims.shape == (16, n_cells)
        for cell, code in zip(expected_cells, hard_codes):
            assert np.all(sims[:, cell] == code), f"cell {cell} not frozen to {code}"

    run_property(check)


# 3. Commit cd9a39c — fix(py): treat size-one arrays as arrays on NumPy 1.26
def test_size_one_arrays_return_arrays_without_deprecation_warnings():
    """Commit cd9a39c: size-1 arrays keep array shapes and emit no DeprecationWarning."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 5))
        q = _random_rate_matrix(rng, k)
        chain = tg.MarkovChain.from_rates(q)
        m1d = tg.TransiogramModel.markov(q)
        m3d = _random_model3d(rng, k)

        h = float(rng.uniform(0.1, 5.0))
        lag3 = rng.uniform(0.2, 5.0, size=(1, 3)) * rng.choice([-1.0, 1.0], size=(1, 3))
        mu = float(rng.uniform(-5.0, 5.0))
        var = float(rng.uniform(0.2, 4.0))
        lam = float(rng.uniform(0.2, 6.0))
        cat_probs = rng.dirichlet(np.ones(k))
        geom_p = float(rng.uniform(0.05, 0.95))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)

            t_chain = chain.transition_at(np.array([h]))
            assert isinstance(t_chain, np.ndarray) and t_chain.shape == (1, k, k)
            np.testing.assert_allclose(t_chain[0], chain.transition_at(h), atol=1e-12)

            t_m1d = m1d.transition(np.array([h]))
            assert isinstance(t_m1d, np.ndarray) and t_m1d.shape == (1, k, k)

            t_m3d = m3d.transition(lag3)
            assert isinstance(t_m3d, np.ndarray) and t_m3d.shape == (1, k, k)
            c_m3d = m3d.closeness(lag3)
            assert isinstance(c_m3d, np.ndarray) and c_m3d.shape == (1,)

            gauss = tg.Gaussian(np.array([mu]), np.array([var]), covariance_type="diag")
            assert isinstance(gauss.covariance, np.ndarray) and gauss.covariance.shape == (1,)
            g_ld = gauss.log_density(np.array([float(rng.normal(mu, 1.0))]))
            assert isinstance(g_ld, np.ndarray) and g_ld.shape == (1,)

            pois = tg.Poisson(np.array([lam]))
            assert isinstance(pois.rate, np.ndarray) and pois.rate.shape == (1,)
            p_ld = pois.log_density(np.array([int(rng.integers(0, 8))]))
            assert isinstance(p_ld, np.ndarray) and p_ld.shape == (1,)

            cat = tg.Categorical(cat_probs)
            cat_ld = cat.log_density(np.array([int(rng.integers(0, k))]))
            assert isinstance(cat_ld, np.ndarray) and cat_ld.shape == (1,)

            pmf1 = tg.Geometric(geom_p).pmf(1)
            assert isinstance(pmf1, np.ndarray) and pmf1.shape == (1,)
            assert pmf1[0] == pytest.approx(1.0, abs=1e-12)

        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep == [], f"unexpected DeprecationWarning: {[str(w.message) for w in dep]}"

    run_property(check)


# 4a. Commit b1913cf — fix(py): name the cause for text codes
def test_text_codes_raise_invalid_input_naming_from_labels():
    """Commit b1913cf: string codes raise InvalidInput pointing to Categories.from_labels."""
    vocab = np.array(["sand", "silt", "clay", "shale", "marl", "gravel"])

    def check(rng: np.random.Generator, _trial: int) -> None:
        n_rows = int(rng.integers(5, 25))
        labels = rng.choice(vocab, size=n_rows)
        for fn in (
            lambda: tg.MarkovChain().fit(labels),
            lambda: tg.sojourn(labels),
            lambda: tg.downhole_transiogram(labels, lags=[1.0]),
        ):
            with pytest.raises(tg.InvalidInput) as exc_info:
                fn()
            assert "Categories.from_labels" in str(exc_info.value)

    run_property(check)


# 4b. Commit b1913cf — fix(py): name the cause for out-of-range seeds
def test_out_of_range_seeds_raise_invalid_input_not_overflow():
    """Commit b1913cf: negative and >= 2**64 seeds raise InvalidInput, never OverflowError."""
    chain = tg.MarkovChain.from_matrix([[0.8, 0.2], [0.3, 0.7]], step=1.0)
    model = tg.TransitionModel.from_geology([0.5, 0.5], [[4.0, 4.0], [4.0, 4.0], [2.0, 2.0]])
    grid = tg.Grid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2))
    hard_xyz = np.array([[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]])
    hard_codes = np.array([0, 1])

    def check(rng: np.random.Generator, trial: int) -> None:
        if trial % 2 == 0:
            neg_seed = -int(rng.integers(1, 2**31))
            huge_seed = 2**64 + int(rng.integers(0, 2**31))
        else:
            neg_seed = -(2**64) - int(rng.integers(0, 10**6))
            huge_seed = 2**80 + int(rng.integers(0, 10**6))

        for bad_seed in (neg_seed, huge_seed):
            for fn in (
                lambda s=bad_seed: chain.simulate(5.0, seed=s),
                lambda s=bad_seed: tg.HiddenMarkovModel(2, seed=s),
                lambda s=bad_seed: tg.HiddenSemiMarkovModel(2, seed=s),
                lambda s=bad_seed: tg.tprogs_simulate(model, grid, hard_xyz, hard_codes, n=1, seed=s),
                lambda s=bad_seed: tg.mcrf_simulate(model, grid, hard_xyz, hard_codes, n=1, seed=s),
            ):
                with pytest.raises(tg.InvalidInput) as exc_info:
                    fn()
                assert not isinstance(exc_info.value, OverflowError)
                assert "seed" in str(exc_info.value)

    run_property(check)


# 4c. Commit b1913cf — fix(py): name the cause for short categories in plots
def test_short_categories_raise_invalid_input_in_plots():
    """Commit b1913cf: Categories shorter than k raise InvalidInput before matplotlib."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 6))
        short_k = int(rng.integers(1, k))
        short_cats = tg.Categories([f"cat_{i}" for i in range(short_k)])

        mat = rng.dirichlet(np.ones(k), size=k)
        with pytest.raises(tg.InvalidInput, match="categories"):
            tg.plot.transition_matrix(mat, categories=short_cats)

        codes = rng.integers(0, k, size=int(rng.integers(8, 25)))
        codes[0] = k - 1
        with pytest.raises(tg.InvalidInput, match="categories"):
            tg.plot.strip_log(codes, categories=short_cats)
        plt.close("all")

    run_property(check, trials=20)


# 5a. Commits f8209ff, 9b55f1f, ae18d98, 922b931 — memory budget guards (zero-alloc checks)
def test_memory_budget_guards_reject_absurd_requests_without_allocating():
    """Commits 9b55f1f, ae18d98, 922b931: Grid.coords, Emission.sample, order_test guard memory."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        dims = tuple(int(v) for v in rng.integers(10**4, 10**5, size=3))
        grid = tg.Grid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), dims)
        assert grid.n_cells >= 10**12
        with pytest.raises(tg.InvalidInput):
            _ = grid.coords

        huge_n = int(rng.integers(10**12, 10**15))
        for dist in (
            tg.Gaussian([0.0, 1.0], [1.0, 2.0], covariance_type="diag"),
            tg.Poisson([float(rng.uniform(0.5, 4.0))]),
            tg.Categorical([0.4, 0.6]),
            tg.GaussianMixture([0.5, 0.5], [[0.0], [2.0]], [1.0, 1.0], covariance_type="spherical"),
        ):
            with pytest.raises(tg.InvalidInput):
                dist.sample(huge_n)

        m = int(rng.integers(3, 6))
        n_obs = int(rng.integers(30, 100))
        codes = rng.integers(0, m, size=n_obs)
        codes[:m] = np.arange(m)
        min_order = math.ceil(math.log(n_obs, m)) + 1
        order = int(rng.integers(min_order, min_order + 6))
        assert m**order > n_obs - order
        with pytest.raises(tg.InvalidInput):
            tg.order_test(codes, order=order)

    run_property(check, trials=30)


# 5b. Commits f8209ff, 9b55f1f, 922b931 — transition stack memory budget guards
def test_transition_stack_memory_budget_guards():
    """Commits f8209ff, 9b55f1f, 922b931: transition_at and transition guard oversized stacks."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.choice([200, 220, 240]))
        n_lags = int(rng.integers(1_500_000, 2_000_000))
        lag1 = float(rng.uniform(1.0, 5.0))
        lag3 = rng.uniform(0.5, 5.0, size=3)

        wide_chain = tg.MarkovChain.from_matrix(np.full((k, k), 1.0 / k), step=1.0)
        with pytest.raises(tg.InvalidInput):
            wide_chain.transition_at(np.broadcast_to(lag1, n_lags))

        wide_model3d = tg.TransitionModel.from_geology(np.full(k, 1.0 / k), np.full((3, k), 5.0))
        with pytest.raises(tg.InvalidInput):
            wide_model3d.transition(np.broadcast_to(lag3, (n_lags, 3)))

        wide_model1d = tg.TransiogramModel.markov(wide_model3d.rates_z)
        with pytest.raises(tg.InvalidInput):
            wide_model1d.transition(np.broadcast_to(lag1, n_lags))

    run_property(check, trials=5)


# 6. Commit be97e29 — raise ConvergenceError when Markov fit does not converge
def test_fit_markov_raises_convergence_error_when_unrecoverable():
    """Commit be97e29: unrecoverable Markov fits raise ConvergenceError, never a silent result.

    Python's ``TransiogramModel.fit_markov`` manages the simplex budget internally and raises
    ``ConvergenceError`` when no valid starting rates exist or the simplex fails to converge.
    Star-alternating sequences over 2..5 states yield bipartite lag-1 transition matrices with
    eigenvalue -1 (no real matrix logarithm) and unequal tail totals (no maximum-entropy chain).
    """

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 6))
        half = int(rng.integers(max(6, 2 * k), 30))
        codes = np.zeros(2 * half, dtype=int)
        odd_vals = np.array([1 + (i % (k - 1)) for i in range(half)], dtype=int)
        rng.shuffle(odd_vals[:-1])
        codes[1::2] = odd_vals

        step = float(rng.integers(1, 13) * 0.25)
        from_ = np.arange(len(codes), dtype=float) * step
        to = from_ + step
        exp = tg.downhole_transiogram(
            codes,
            lags=[step, 2.0 * step],
            from_=from_,
            to=to,
            direction="down",
            categories=k,
        )
        with pytest.raises(tg.ConvergenceError) as exc_info:
            tg.TransiogramModel.fit_markov(exp)
        assert isinstance(exc_info.value, RuntimeError)
        assert not str(exc_info.value).endswith(".")

    run_property(check)


# 7. Commits 0e4664f & d5eb7fa — keep categorical/duration pseudocounts across restarts
def test_pseudocounts_survive_multi_restart_hmm_and_hsmm():
    """Commits 0e4664f & d5eb7fa: multi-restart HMM and HSMM keep pseudocounts on every state."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        n_states = int(rng.integers(2, 4))
        n_symbols = int(rng.integers(3, 6))
        pc = float(rng.uniform(0.1, 5.0))
        n_init = int(rng.integers(2, 4))
        fit_seed = int(rng.integers(0, 10**6))

        obs = [rng.integers(0, n_symbols, size=60) for _ in range(2)]
        obs[0][:n_symbols] = np.arange(n_symbols)

        hmm = tg.HiddenMarkovModel(
            n_states,
            emission="categorical",
            n_symbols=n_symbols,
            pseudocount=pc,
            n_init=n_init,
            max_iter=15,
            seed=fit_seed,
            direction="down",
        ).fit(obs)
        assert len(hmm.distributions) == n_states
        for dist in hmm.distributions:
            assert dist.pseudocount == pc
            assert np.all(dist.probabilities > 0.0)
            assert np.isclose(dist.probabilities.sum(), 1.0, atol=1e-12)

        hsmm = tg.HiddenSemiMarkovModel(
            n_states,
            emission="categorical",
            duration="empirical",
            n_symbols=n_symbols,
            max_duration=6,
            pseudocount=pc,
            n_init=n_init,
            max_iter=8,
            seed=fit_seed,
            direction="down",
        ).fit(obs)
        assert len(hsmm.distributions) == n_states
        assert len(hsmm.durations) == n_states
        for dist in hsmm.distributions:
            assert dist.pseudocount == pc
            assert np.all(dist.probabilities > 0.0)
        for dur in hsmm.durations:
            assert dur.pseudocount == pc

    run_property(check, trials=25)


# 8. Commit 2a40f79 — fix(plot): put the strip-log legend below the strip
def test_strip_log_places_legend_below_the_strip():
    """Commit 2a40f79: strip_log anchors the legend below the strip axes."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 6))
        n_rows = int(rng.integers(8, 30))
        codes = rng.integers(0, k, size=n_rows)
        codes[0] = k - 1
        thicknesses = rng.uniform(0.2, 2.5, size=n_rows)
        to = np.cumsum(thicknesses)
        from_ = np.r_[0.0, to[:-1]]
        cats = tg.Categories([f"facies_{i}" for i in range(k)])
        posterior = rng.dirichlet(np.ones(k), size=n_rows) if trial % 2 == 1 else None

        fig, axes = tg.plot.strip_log(codes, from_=from_, to=to, posterior=posterior, categories=cats)
        try:
            strip_ax = axes[0] if posterior is not None else axes
            leg = strip_ax.get_legend()
            assert leg is not None
            assert not leg.get_frame_on()

            anchor_axes = leg.get_bbox_to_anchor().transformed(strip_ax.transAxes.inverted())
            assert anchor_axes.y0 < 0.0 and anchor_axes.y1 < 0.0

            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            leg_box = leg.get_window_extent(renderer)
            ax_box = strip_ax.get_window_extent(renderer)
            assert leg_box.y1 <= ax_box.y0 + 1e-6
        finally:
            plt.close(fig)

    run_property(check, trials=15)


# 9a. Commit 637296e — keep expm_rate stochastic at huge lags
def test_continuous_chains_stay_stochastic_at_huge_lags():
    """Commit 637296e: continuous-time transitions remain stochastic at huge lags (1e3..1e6)."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 6))
        q = _random_rate_matrix(rng, k)
        chain = tg.MarkovChain.from_rates(q)
        model1d = tg.TransiogramModel.markov(q)
        lags = 10.0 ** rng.uniform(3.0, 6.0, size=5)

        for mats in (chain.transition_at(lags), model1d.transition(lags)):
            assert np.all(np.isfinite(mats))
            assert np.all((mats >= 0.0) & (mats <= 1.0))
            np.testing.assert_allclose(mats.sum(axis=2), 1.0, atol=1e-12)

    run_property(check)


# 9b. Commit 637296e — round-trip NaN in serde_mat (Prediction & ExperimentalTransiogram)
def test_nan_json_round_trip_preserves_masks():
    """Commit 637296e: Prediction and ExperimentalTransiogram with NaNs round-trip via JSON."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        k = int(rng.integers(2, 5))
        model = _random_model3d(rng, k)
        dims = tuple(int(v) for v in rng.integers(2, 5, size=3))
        grid = tg.Grid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), dims)

        n_inactive = int(rng.integers(1, max(2, grid.n_cells // 2)))
        mask = np.ones(grid.n_cells, dtype=bool)
        mask[rng.choice(grid.n_cells, size=n_inactive, replace=False)] = False
        active_cells = np.flatnonzero(mask)
        hard_cells = rng.choice(active_cells, size=min(3, len(active_cells)), replace=False)
        hard_xyz = grid.coords[hard_cells]
        hard_codes = rng.integers(0, k, size=len(hard_cells))

        pred = tg.mcp_predict(model, grid, hard_xyz, hard_codes, mask=mask)
        assert np.any(np.isnan(pred.probabilities)) and np.any(np.isnan(pred.entropy))
        pred_rt = tg.Prediction.from_json(pred.to_json())
        assert pred_rt == pred
        np.testing.assert_array_equal(np.isnan(pred_rt.probabilities), np.isnan(pred.probabilities))
        np.testing.assert_array_equal(np.isnan(pred_rt.entropy), np.isnan(pred.entropy))
        fin_p = ~np.isnan(pred.probabilities)
        np.testing.assert_allclose(
            pred_rt.probabilities[fin_p], pred.probabilities[fin_p], rtol=1e-12, atol=1e-12
        )
        fin_e = ~np.isnan(pred.entropy)
        np.testing.assert_allclose(pred_rt.entropy[fin_e], pred.entropy[fin_e], rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(pred_rt.most_likely, pred.most_likely)

        n_samples = int(rng.integers(4, 11))
        codes = rng.integers(0, k, size=n_samples)
        lags = [1.0, float(n_samples + rng.uniform(5.0, 20.0))]
        exp = tg.downhole_transiogram(codes, lags=lags, categories=k)
        assert np.any(np.isnan(exp.probabilities))
        exp_rt = tg.ExperimentalTransiogram.from_json(exp.to_json())
        assert exp_rt.to_json() == exp.to_json()
        np.testing.assert_array_equal(np.isnan(exp_rt.probabilities), np.isnan(exp.probabilities))
        fin_pr = ~np.isnan(exp.probabilities)
        np.testing.assert_allclose(
            exp_rt.probabilities[fin_pr], exp.probabilities[fin_pr], rtol=1e-12, atol=1e-12
        )

        # Also check experimental_transiogram where empty bins yield NaN mean_lags AND probabilities.
        pts_xyz = np.column_stack([np.arange(n_samples, dtype=float), np.zeros((n_samples, 2))])
        exp_pts = tg.experimental_transiogram(pts_xyz, codes, lag=1.0, n_lags=n_samples + 4, categories=k)
        assert np.any(np.isnan(exp_pts.mean_lags)) and np.any(np.isnan(exp_pts.probabilities))
        exp_pts_rt = tg.ExperimentalTransiogram.from_json(exp_pts.to_json())
        assert exp_pts_rt.to_json() == exp_pts.to_json()
        np.testing.assert_array_equal(np.isnan(exp_pts_rt.mean_lags), np.isnan(exp_pts.mean_lags))
        np.testing.assert_array_equal(np.isnan(exp_pts_rt.probabilities), np.isnan(exp_pts.probabilities))

    run_property(check, trials=25)


# 10a. Commit e38293d — fix(py): make stub and runtime defaults agree
def test_stub_and_runtime_signatures_agree():
    """Commit e38293d: runtime signatures match _transiograms.pyi defaults without ellipses."""
    callables = _stub_callables()
    assert len(callables) > 0

    for name, obj, node in callables:
        assert _stub_signature(node) == _runtime_signature(obj), f"signature mismatch for {name}"
        assert "..." not in str(inspect.signature(obj)), f"ellipsis default in {name}"

    def check(rng: np.random.Generator, _trial: int) -> None:
        idx = int(rng.integers(0, len(callables)))
        name, obj, node = callables[idx]
        assert _stub_signature(node) == _runtime_signature(obj), name
        assert "..." not in str(inspect.signature(obj)), name

    run_property(check)


# 10b. Commit e38293d — InvalidInput messages have no trailing period
def test_invalid_input_messages_have_no_trailing_period():
    """Commit e38293d: randomized InvalidInput errors never end with a trailing period."""
    base_model = tg.TransitionModel.from_geology([0.5, 0.5], [[4.0, 4.0], [4.0, 4.0], [2.0, 2.0]])

    def check(rng: np.random.Generator, trial: int) -> None:
        bad_p = np.full((2, 2), float(rng.uniform(0.6, 0.9)))
        dup = f"unit_{trial}"
        neg_size = -float(rng.uniform(0.1, 5.0))
        bad_seed = -int(rng.integers(1, 10**6))
        bad_geom_p = float(rng.uniform(1.05, 5.0))
        bad_cat = rng.uniform(0.6, 1.2, size=2)
        bad_lag = -float(rng.uniform(0.1, 5.0))
        bad_name = f"invalid_{trial}"

        calls = (
            lambda: tg.MarkovChain.from_matrix(bad_p),
            lambda: tg.Categories([dup, dup]),
            lambda: tg.Grid((0.0, 0.0, 0.0), (neg_size, 1.0, 1.0), (2, 2, 2)),
            lambda: tg.HiddenMarkovModel(2, seed=bad_seed),
            lambda: tg.Geometric(bad_geom_p),
            lambda: tg.Categorical(bad_cat),
            lambda: tg.downhole_transiogram([0, 1, 0], lags=[bad_lag]),
            lambda: tg.order_test(np.arange(20) % 2, order=0),
            lambda: tg.MarkovChain(bad_name),
            lambda: tg.HiddenMarkovModel(2, emission=bad_name),
            lambda: base_model.transition([np.inf, 0.0, 0.0]),
        )
        for fn in calls:
            with pytest.raises(tg.InvalidInput) as exc_info:
                fn()
            msg = str(exc_info.value)
            assert msg and not msg.endswith("."), f"trailing period in InvalidInput: {msg!r}"

    run_property(check)


# 11a. Commit c621246 — __minetypes__ protocol round-trip for Grid, Categories, Realizations
def test_minetypes_protocol_round_trip():
    """Commit c621246: Categories, Grid, and Realizations round-trip through __minetypes__()."""
    palette = ["#e69f00", "#56b4e9", "#009e73", "#0072b2", "#d55e00"]

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 6))
        names = [f"lith_{trial}_{i}" for i in range(k)]
        colors = palette[:k] if trial % 2 == 0 else None
        cats = tg.Categories(names, colors=colors)
        cat_dict = cats.__minetypes__()
        assert COMMON_KEYS <= set(cat_dict)
        assert cat_dict["protocol"] == 1 and cat_dict["kind"] == "categories"
        assert cat_dict["names"] == names and cat_dict["colors"] == colors
        assert tg.Categories(cat_dict) == cats
        assert tg.Categories(_ProtoWrapper(cat_dict)) == cats

        origin = tuple(float(v) for v in rng.uniform(-50.0, 50.0, size=3))
        size = tuple(float(v) for v in rng.uniform(1.0, 10.0, size=3))
        count = tuple(int(v) for v in rng.integers(2, 5, size=3))
        grid = tg.Grid(origin, size, count)
        grid_dict = grid.__minetypes__()
        assert COMMON_KEYS <= set(grid_dict)
        assert grid_dict["protocol"] == 1 and grid_dict["kind"] == "grid"
        assert "coords" not in grid_dict
        assert grid_dict["origin"] == origin
        assert grid_dict["size"] == size
        assert grid_dict["count"] == count
        assert tg.Grid(grid_dict) == grid
        assert tg.Grid(_ProtoWrapper(grid_dict)) == grid

        epsg = int(rng.integers(2000, 33000))
        unit = str(rng.choice(["m", "ft", "cm"]))
        grid_proto = dict(grid_dict, crs=f"epsg:{epsg}", length_unit=f" {unit} ")

        n_pts = min(4, grid.n_cells)
        chosen = rng.choice(grid.n_cells, size=n_pts, replace=False)
        pts_proto = {
            "protocol": 1,
            "kind": "point_set",
            "coords": _readonly(grid.coords[chosen].astype(np.float64)),
            "columns": {"facies": _readonly(rng.integers(0, k, size=n_pts, dtype=np.int32))},
            "units": {},
            "categories": {
                "facies": {
                    "names": names,
                    "colors": colors,
                    "mapping": {},
                    "other": None,
                }
            },
            "crs": f'PROJCS["UTM",AUTHORITY["EPSG","{epsg}"]]',
            "length_unit": unit,
        }
        model = _random_model3d(rng, k)
        n_real = int(rng.integers(1, 4))
        real = tg.mcrf_simulate(
            model,
            _ProtoWrapper(grid_proto),
            _ProtoWrapper(pts_proto),
            n=n_real,
            seed=int(rng.integers(0, 10**6)),
        )
        real_dict = real.__minetypes__()
        assert COMMON_KEYS <= set(real_dict)
        assert real_dict["protocol"] == 1 and real_dict["kind"] == "grid"
        assert "coords" not in real_dict
        assert real_dict["crs"] == f"epsg:{epsg}"
        assert real_dict["length_unit"] == unit
        for i in range(n_real):
            col = f"realization_{i}"
            arr = real_dict["columns"][col]
            assert arr.dtype == np.int32 and arr.shape == (grid.n_cells,)
            assert arr.flags.c_contiguous and not arr.flags.writeable
            assert arr.dtype.byteorder in ("=", "|")
            np.testing.assert_array_equal(arr, real.realizations[i].astype(np.int32))
            assert real_dict["categories"][col]["names"] == names

        assert tg.Grid(real) == grid
        gt = tg.grid_transiogram("realization_0", real, offset=(1, 0, 0), n_lags=1)
        assert gt.probabilities.shape == (1, k, k)

    run_property(check, trials=25)


# 11b. Commit c621246 — __minetypes__ CRS and length_unit mismatch validation
def test_minetypes_crs_and_length_unit_mismatch_raises():
    """Commit c621246: mismatched CRS or length_unit pairs always raise InvalidInput."""
    units = ["m", "metre", "ft", "us_ft", "cm", "mm", "km"]

    def check(rng: np.random.Generator, trial: int) -> None:
        k = int(rng.integers(2, 5))
        model = _random_model3d(rng, k)
        grid = tg.Grid((0.0, 0.0, 0.0), (5.0, 5.0, 1.0), (3, 3, 2))
        epsg_a, epsg_b = rng.choice(np.arange(2000, 33000), size=2, replace=False)
        unit_a, unit_b = rng.choice(units, size=2, replace=False)

        grid_proto = dict(grid.__minetypes__(), crs=f"EPSG:{int(epsg_a)}", length_unit=str(unit_a))
        base_pts = {
            "protocol": 1,
            "kind": "point_set",
            "coords": _readonly(grid.coords[:3].astype(np.float64)),
            "columns": {"facies": _readonly(rng.integers(0, k, size=3, dtype=np.int32))},
            "units": {},
            "categories": {
                "facies": {
                    "names": [f"c{i}" for i in range(k)],
                    "colors": None,
                    "mapping": {},
                    "other": None,
                }
            },
            "crs": f"epsg:{int(epsg_a)}",
            "length_unit": str(unit_a),
        }
        bad_crs_label = (
            f"EPSG:{int(epsg_b)}" if trial % 2 == 0 else f'PROJCS["Other",AUTHORITY["EPSG","{int(epsg_b)}"]]'
        )
        pts_bad_crs = dict(base_pts, crs=bad_crs_label)
        pts_bad_unit = dict(base_pts, length_unit=str(unit_b))

        consumers = (
            lambda g, p: tg.tp_cokriging(model, g, p),
            lambda g, p: tg.mcp_predict(model, g, p),
            lambda g, p: tg.mcrf_simulate(model, g, p, n=1, seed=0),
            lambda g, p: tg.tprogs_simulate(model, g, p, n=1, seed=0, quench_iterations=1),
        )
        for consume in consumers:
            with pytest.raises(tg.InvalidInput, match="crs mismatch"):
                consume(_ProtoWrapper(grid_proto), _ProtoWrapper(pts_bad_crs))
            with pytest.raises(tg.InvalidInput, match="length_unit mismatch"):
                consume(_ProtoWrapper(grid_proto), _ProtoWrapper(pts_bad_unit))

    run_property(check, trials=25)
