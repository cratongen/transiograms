---
name: transiograms
description: Write correct categorical and stratigraphic modeling code with transiograms (`import transiograms as tg`). Use for Markov chains, hidden Markov models (HMM), hidden semi-Markov models (HSMM), electrofacies log segmentation, sojourn duration laws, transiograms, T-PROGS, MCRF, MCP, and 3D drillhole facies simulation in Python, even when the user never names transiograms. Do not use for kriging or SGS (`boitata`), synthetic deposits (`orebodies`), meshes (`wireframes`), geophysics (`geophysics`), pit design (`mineplanning`), scheduling (`minescheduling`), or SEG-Y (`segyrs`).
---

# transiograms

Import `transiograms` as `tg`. Install with `pip install transiograms` (Python 3.11 or newer; NumPy is the only core dependency) and add matplotlib with `pip install "transiograms[plot]"` for `tg.plot`.

Read [references/api-catalog.md](references/api-catalog.md) when you need the complete symbol table for `tg.__all__`, `tg.datasets`, `tg.plot`, and `tg.checks`, or runnable `__minetypes__` handoff recipes for `orebodies`, `geophysics`, `mineplanning`, `minescheduling`, and `wireframes`.

## Scope and sibling boundaries

`transiograms` belongs to the eight-library `cratongen` family. None imports another; containers cross through the `__minetypes__` v1 protocol, Arrow streams, and NumPy arrays.

| Library | Import | Owns |
| --- | --- | --- |
| boitata | `import boitata as bt` | Geostatistics: drill holes, compositing, declustering, variography, kriging, SGS/SIS/MPS simulation, recoverable resources, model checks |
| geophysics | `import geophysics as gp` | Forward geophysical modeling: gravity, magnetics, seismic FDTD and reflectivity, DC/IP, EM, MT, GPR, rock physics |
| mineplanning | `import mineplanning as mp` | Economic block valuation, slope precedence, ultimate pit, nested shells, pushbacks, stope optimization, pit design |
| minescheduling | `import minescheduling as ms` | Open-pit and underground production scheduling, stockpiles, blending, stochastic scheduling |
| orebodies | `import orebodies as ob` | Seeded synthetic deposits with known truth grids, multi-phase drilling campaigns, blastholes, reconciliation |
| segyrs | `import segyrs` | Reading, writing, editing, and slicing SEG-Y files larger than memory |
| transiograms | `import transiograms as tg` | Markov chains, hidden Markov and semi-Markov models, sojourn laws, transiograms, T-PROGS, MCRF, and MCP categorical simulation |
| wireframes | `import wireframes as wf` | Solids, surfaces, and strings: exact mesh booleans, repair, loft, extrude, DTM, exact block fractions |

## Task to API routing

### Sequence models and hypothesis tests

| Goal | API | Minimal call shape |
| --- | --- | --- |
| Bed-to-bed chain + mean lengths + continuous generator `Q` | `tg.MarkovChain("embedded")` | `tg.MarkovChain("embedded").fit("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)` |
| Regular-step discrete chain along constant sample spacing | `tg.MarkovChain("fixed", step=...)` | `tg.MarkovChain("fixed", step=1.0).fit("CODE", holes="HOLE_ID", depth="DEPTH", data=d)` |
| Continuous-lag chain from geology or rate matrix | `tg.MarkovChain.from_geology`, `tg.MarkovChain.from_rates` | `tg.MarkovChain.from_geology(props, mean_lengths)` |
| Chain from known transition matrix | `tg.MarkovChain.from_matrix` | `tg.MarkovChain.from_matrix(P, kind="embedded", mean_lengths=L)` |
| Bed thickness survival and exponential test | `tg.sojourn` -> `tg.Sojourn` | `tg.sojourn("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)` |
| Stratigraphic entropy in bits | `chain.entropy()` -> `tg.Entropy` | `ent = chain.entropy(); ent.chain, ent.post_normalized` |
| Test independence, symmetry, order, homogeneity | `independence_test`, `symmetry_test`, `tg.order_test`, `tg.select_order`, `tg.homogeneity_test` -> `tg.TestResult` | `tg.order_test("CODE", order=2, kind="embedded", holes="HOLE_ID", from_="FROM", to="TO", data=d)` |

### Hidden Markov and semi-Markov log models

| Goal | API | Minimal call shape |
| --- | --- | --- |
| Segment well logs with geometric state durations | `tg.HiddenMarkovModel` | `tg.HiddenMarkovModel(3, direction="down", ordering="mean", seed=0).fit(obs, holes=h)` |
| Segment logs with explicit bed-thickness durations | `tg.HiddenSemiMarkovModel`, `HiddenSemiMarkovModel.from_hmm` | `tg.HiddenSemiMarkovModel(3, duration="poisson", max_duration=30, direction="down", seed=0).fit(obs, holes=h)` |
| Pick number of states with AIC, BIC, ICL, and hole CV | `tg.select_states` | `tg.select_states(obs, holes=h, states=[2, 3, 4], direction="down", seed=0)` |
| Emission laws (continuous, multimodal, count, discrete) | `tg.Gaussian`, `tg.GaussianMixture`, `tg.Poisson`, `tg.Categorical` | `tg.Gaussian(mean, cov, covariance_type="diag")` |
| HSMM sojourn duration laws | `tg.Geometric`, `tg.ShiftedPoisson`, `tg.NegativeBinomial`, `tg.EmpiricalDuration` | `tg.ShiftedPoisson(rate=6.0)` |

### Transiograms and 3D categorical engines

| Goal | API | Minimal call shape |
| --- | --- | --- |
| Downhole, directional scattered, or grid transiograms | `tg.downhole_transiogram`, `tg.experimental_transiogram`, `tg.grid_transiogram` -> `tg.ExperimentalTransiogram` | `tg.experimental_transiogram(xyz, codes, direction=(0.0, 0.0), lag=10.0, n_lags=6)` |
| Fit 1D Markov or entrywise transiogram curve | `tg.TransiogramModel.fit_markov`, `fit_entrywise`, `markov`, `entrywise` | `tg.TransiogramModel.fit_markov(exp, proportions=chain.proportions)` |
| Build 3D anisotropic rate-matrix model | `tg.TransitionModel`, `tg.TransitionModel.from_geology` | `tg.TransitionModel.from_geology(props, mean_lengths_xyz, rotation=(az, dip, rake))` |
| Simulate 3D facies matching model transiograms (SIS + quenching) | `tg.tprogs_simulate` -> `tg.Realizations` | `tg.tprogs_simulate(model, grid, xyz, codes, n=10, seed=0)` |
| Fast sequential Markov random field simulation | `tg.mcrf_simulate` -> `tg.Realizations` | `tg.mcrf_simulate(model, grid, xyz, codes, n=10, seed=0)` |
| Local probabilities without simulation (cokriging or MCP) | `tg.tp_cokriging`, `tg.mcp_predict` -> `tg.Prediction` | `tg.mcp_predict(model, grid, xyz, codes)` |
| Score realization proportions and transiograms against model | `tg.fit_quality` -> `tg.FitQuality` | `tg.fit_quality(model, grid, real, n_lags=6)` |
| Categories, axis-aligned grids, offline data, plots, oracles | `tg.Categories`, `tg.Grid`, `tg.datasets`, `tg.plot`, `tg.checks` | `tg.plot.grid_slice(real.realizations[0], grid, axis="z", index=0)` |

## Conventions and silent-failure traps

- **Keyword-only options and mutating `fit`.** Pass options as keywords on the constructor (`tg.MarkovChain("embedded", direction="down")`, not positional). `fit(...)` updates the object in place and returns `self`. Strings name columns of `data=`.
- **Upward default on sequence models.** `direction="up"` is the default on `MarkovChain`, `HiddenMarkovModel`, `HiddenSemiMarkovModel`, `sojourn`, and `downhole_transiogram`. Drillhole `FROM`/`TO` depths run top-down, so `"up"` reads from base to collar (older to younger). Pass `direction="down"` for top-down well-log segmentation.
- **`on_empty_row="uniform"` capping-unit trap.** `MarkovChain` defaults to `on_empty_row="raise"`. In upward reads, a capping unit that only appears at hole tops has zero outgoing transitions and raises `tg.InvalidInput`. Set `on_empty_row="uniform"` or `pseudocount > 0` to fit those holes, then inspect that row so artificial uniform probabilities do not enter stratigraphic interpretation.
- **Dip sign mismatch between model and experimental calls.** `tg.TransitionModel.rotation` is `(azimuth, dip, rake)` in degrees where azimuth is clockwise from north and dip `0` leaves the principal `+z'` axis pointing up. `tg.experimental_transiogram(..., direction=(azimuth, dip))` uses dip positive downward, so vertical up is `dip = -90.0`.
- **Codes, missing values, and gaps.** In-memory NumPy code arrays are `int64` with `-1` missing (or float with `NaN`); across `__minetypes__`, codes serialize as `int32` with `-1` missing. `tg.Categories.encode` maps `None` and `NaN` to `-1`, and `decode` maps `-1` to `None`. Any interval gap larger than `gap` (default `1e-6`) splits a hole so no transition crosses it. Masked or unfilled grid cells are `-1`.
- **Grid ordering and coordinates.** `tg.Grid(origin, size, count)` takes the minimum corner of cell `(0, 0, 0)` and `count=(nx, ny, nz)` with no rotation. 1D cell arrays are `x-fastest` (`ix + nx * (iy + ny * iz)`), so `values.reshape(grid.shape)` has shape `(nz, ny, nx)`.
- **HSMM `max_duration` cost.** Leaving `max_duration=None` sets the cap to the longest sequence length `T`, making forward-backward `O(T * K * T)`. Set an integer `max_duration` on long logs and verify `hsmm.truncated_mass` stays near zero.
- **Unconditional MCRF drift vs T-PROGS.** Unconditional `tg.mcrf_simulate` can drift from model proportions and transiograms (`tg.datasets.layered_drillholes` documents this). Prefer `tg.tprogs_simulate(..., quench=True)` when transiogram reproduction matters, and score every ensemble with `tg.fit_quality`.
- **Fixed-step tests on interval data.** `tg.order_test` defaults to `kind="fixed"` and `tg.select_order` always uses fixed steps. On `FROM`/`TO` intervals, pass `kind="embedded"` to `order_test` or pass `step=` to resample at a regular spacing.
- **Feasible `from_geology` proportions and mean lengths.** Every category must satisfy `p_i / L_i <= sum_{j != i} p_j / L_j` along each principal axis (for two categories, `p_0 / L_0 == p_1 / L_1`), otherwise `from_geology` raises `tg.InvalidInput`.
- **Errors and serialization.** `tg.TransiogramsError` is the base exception; `tg.InvalidInput` subclasses `ValueError`, and `tg.ConvergenceError` subclasses `RuntimeError`. Every Rust type round-trips via `to_json()` and `from_json(text)` (which `pickle` uses). Estimators are not scikit-learn compatible and do not read or write CSV or Parquet files.

## Verified end-to-end recipes

### 1. Stratigraphic Markov chain, sojourn lengths, entropy, and plots

```python
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

intervals = tg.datasets.varved_sequence(seed=0)
cats = tg.Categories(intervals["names"])

chain = tg.MarkovChain("embedded").fit(
    "CODE", holes="HOLE_ID", from_="FROM", to="TO", data=intervals
)
ent = chain.entropy()
indep = chain.independence_test()
order = tg.order_test(
    "CODE", order=2, kind="embedded", holes="HOLE_ID", from_="FROM", to="TO", data=intervals
)
stay = tg.sojourn("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=intervals)
beds = chain.simulate(10.0, n=2, seed=0)

assert np.allclose(chain.transition_matrix.sum(axis=1), 1.0)
assert isinstance(ent, tg.Entropy) and 0.0 < ent.chain <= ent.max
assert indep.p_value < 0.01 and order.df > 0
assert np.all(stay.mean_length > 0.0) and beds["code"].size > 0
assert tg.MarkovChain.from_json(chain.to_json()).n_categories == len(cats)

with tempfile.TemporaryDirectory() as tmp:
    fig1, _ = tg.plot.transition_matrix(chain, categories=cats)
    fig1.savefig(Path(tmp) / "transition_matrix.png")
    plt.close(fig1)
    fig2, _ = tg.plot.sojourn(stay, 0)
    fig2.savefig(Path(tmp) / "sojourn.png")
    plt.close(fig2)
```

### 2. Electrofacies well-log segmentation with HMM and HSMM

```python
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

logs = tg.datasets.electrofacies_logs(seed=0)
keep = np.isin(logs["HOLE_ID"], ["W01", "W02", "W03", "W04"])
holes = logs["HOLE_ID"][keep]
obs = np.column_stack([logs["GR"][keep], logs["RHOB"][keep]])

table = tg.select_states(
    obs, holes=holes, states=[2, 3, 4], direction="down", n_init=1, max_iter=30, cv_folds=0, seed=0
)
hmm = tg.HiddenMarkovModel(
    3, covariance_type="diag", direction="down", ordering="mean", n_init=1, max_iter=40, seed=0
).fit(obs, holes=holes)
pred = hmm.predict(obs, holes=holes)
proba = hmm.predict_proba(obs, holes=holes)
hsmm = tg.HiddenSemiMarkovModel.from_hmm(hmm, max_duration=30)

assert int(table["states"][np.argmin(table["bic"])]) == 3
assert hmm.converged and pred.shape == (obs.shape[0],) and proba.shape == (obs.shape[0], 3)
assert np.allclose(proba.sum(axis=1), 1.0) and hsmm.n_states == 3

w01 = holes == "W01"
with tempfile.TemporaryDirectory() as tmp:
    fig1, _ = tg.plot.selection(table, criteria=("aic", "bic", "icl"))
    fig1.savefig(Path(tmp) / "selection.png")
    plt.close(fig1)
    fig2, axes = tg.plot.strip_log(pred[w01], depth=logs["DEPTH"][keep][w01], posterior=proba[w01])
    assert len(axes) == 2
    fig2.savefig(Path(tmp) / "strip_log.png")
    plt.close(fig2)
```

### 3. 3D transiogram modeling, T-PROGS, MCRF, MCP, and cokriging

```python
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

intervals = tg.datasets.varved_sequence(seed=0)
cats = tg.Categories(intervals["names"])
chain = tg.MarkovChain("embedded").fit(
    "CODE", holes="HOLE_ID", from_="FROM", to="TO", data=intervals
)
exp_z = tg.downhole_transiogram(
    "CODE", lags=[0.5, 1.0, 2.0, 3.0], holes="HOLE_ID", from_="FROM", to="TO", data=intervals
)
v_model = tg.TransiogramModel.fit_markov(exp_z, proportions=chain.proportions)

grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 2.0), (6, 6, 4))
model = tg.TransitionModel.from_geology(
    chain.proportions, [[25.0, 20.0, 15.0], [25.0, 20.0, 15.0], [4.0, 3.0, 2.0]]
)
xyz = np.array([[15.0, 15.0, 1.0], [45.0, 45.0, 5.0], [25.0, 35.0, 3.0]])
hard = np.array([0, 1, 2])
cells, snapped = grid.snap(xyz, hard)

tprogs = tg.tprogs_simulate(model, grid, xyz, hard, n=2, seed=0, quench_iterations=2)
mcrf = tg.mcrf_simulate(model, grid, xyz, hard, n=2, seed=0)
mcp = tg.mcp_predict(model, grid, xyz, hard)
cok = tg.tp_cokriging(model, grid, xyz, hard, max_data=4)
emp_x = tg.grid_transiogram(tprogs.realizations[0], grid, offset=(1, 0, 0), n_lags=3)
qual = tg.fit_quality(model, grid, tprogs, n_lags=2)

assert v_model.kind == "markov" and emp_x.probabilities.shape == (3, 3, 3)
assert np.all(tprogs.realizations[:, cells] == snapped)
assert np.all(mcrf.realizations[:, cells] == snapped)
assert np.allclose(mcp.probabilities.sum(axis=1), 1.0)
assert np.allclose(cok.probabilities.sum(axis=1), 1.0)
assert np.isfinite(qual.proportion_error) and np.isfinite(qual.transiogram_error)

with tempfile.TemporaryDirectory() as tmp:
    fig1, _ = tg.plot.transiogram(exp_z, v_model, categories=cats)
    fig1.savefig(Path(tmp) / "transiogram.png")
    plt.close(fig1)
    fig2, _ = tg.plot.grid_slice(tprogs.realizations[0], grid, axis="z", index=0, categories=cats)
    fig2.savefig(Path(tmp) / "slice.png")
    plt.close(fig2)
```

## Before you report a result

Run quantitative checks against the fitted object and small-case oracles in `tg.checks` before reporting estimates or simulations:

- **Markov chains:** verify row sums equal 1, check `entropy().chain <= entropy().max`, and test structure with `independence_test`, `symmetry_test`, or `order_test`.
- **Simulations:** check hard-data preservation via `grid.snap(xyz, hard)` against `realizations[:, cells]` and inspect `tg.fit_quality` for `proportion_error`, `transiogram_error`, and `max_standard_errors`.
- **HMM and HSMM:** check `converged`, `score`, `aic`/`bic`/`icl`, `truncated_mass` (for HSMM), and label agreement when labels exist.
- **Small-case oracles:** `tg.checks` enumerates paths (`<= 500_000`) to cross-check chain, HMM, HSMM, and MCP math on small inputs.

```python
import numpy as np
import transiograms as tg

# 1. Chain checks and analytical oracles
P = np.array([[0.85, 0.15], [0.25, 0.75]])
chain = tg.MarkovChain.from_matrix(P)
assert np.allclose(chain.transition_matrix.sum(axis=1), 1.0)
assert np.allclose(chain.proportion_std(100), tg.checks.kemeny_snell_std(P, 100))

exp_counts = tg.checks.quasi_independence([[0, 30, 10], [20, 0, 20], [10, 30, 0]])
assert np.allclose(exp_counts.sum(axis=1), [40.0, 40.0, 40.0]) and np.trace(exp_counts) == 0.0
assert np.allclose(tg.checks.markov_bridge_marginal(P, 0, 1, 2, 1).sum(), 1.0)

# 2. Small-case HMM and HSMM brute-force checks
log_b = np.log([[0.9, 0.1], [0.85, 0.15], [0.1, 0.9]])
ll, path, _, gamma, _ = tg.checks.brute_force_hmm([0.5, 0.5], P, log_b)
assert np.isfinite(ll) and path.tolist() == [0, 0, 1] and np.allclose(gamma.sum(axis=1), 1.0)

log_d = [np.log([0.5, 0.5]), np.log([0.5, 0.5])]
log_s = [np.log([1.0, 0.5]), np.log([1.0, 0.5])]
hsmm_out = tg.checks.brute_force_hsmm([0.5, 0.5], [[0.0, 1.0], [1.0, 0.0]], log_d, log_s, log_b)
assert hsmm_out[1].tolist() == [0, 0, 1]

# 3. MCP conditional oracle and simulation fit_quality check
mcp_p = tg.checks.mcp_brute_force([0.6, 0.4], [P], [0])
assert np.isclose(mcp_p.sum(), 1.0)
grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 2.0), (5, 5, 3))
model = tg.TransitionModel.from_geology([0.6, 0.4], [[30.0, 20.0], [30.0, 20.0], [6.0, 4.0]])
xyz, hard = np.array([[15.0, 15.0, 1.0]]), np.array([0])
cells, snapped = grid.snap(xyz, hard)
reals = tg.tprogs_simulate(model, grid, xyz, hard, n=4, seed=0, quench_iterations=2)
fq = tg.fit_quality(model, grid, reals, n_lags=2)
assert np.all(reals.realizations[:, cells] == snapped)
assert fq.proportion_error < 0.25 and np.allclose(fq.mean_proportions.sum(), 1.0)
```

## Performance and memory guardrails

- **Pass all holes in one call.** `MarkovChain.fit`, `sojourn`, `order_test`, `select_order`, `homogeneity_test`, `downhole_transiogram`, `experimental_transiogram`, `HiddenMarkovModel`, `HiddenSemiMarkovModel`, and `select_states` accept all holes together. Looping `fit` over individual holes overwrites the model with the last hole.
- **Draw all realizations in one call.** Pass `n=` and `seed=` once to `tprogs_simulate`, `mcrf_simulate`, `MarkovChain.simulate`, or `sample`. One call builds the neighbour offset or sector table once and gives every realization an independent deterministic stream; looping `n=1` rebuilds search tables and repeats realization 0 when `seed` is unchanged.
- **Respect the `memory=` byte budget.** `tp_cokriging`, `tprogs_simulate`, `mcp_predict`, and `mcrf_simulate` default `memory=` to available RAM and raise `tg.InvalidInput` with the exact byte requirement before allocating if a grid exceeds budget. Pass the user's explicit limit rather than inventing one or pre-allocating realizations in Python.
- **Vectorize lag evaluation and keep quenching in Rust.** Pass lag arrays directly to `model.transition(lags)` instead of looping over `grid.coords`, leave `quench=True` on `tprogs_simulate`, and cap `max_duration` on `HiddenSemiMarkovModel`. Quote runtimes only after measuring on the current machine.

## Cross-library `__minetypes__` handoffs

`tg.Categories`, `tg.Grid`, and `tg.Realizations` implement `__minetypes__()` (protocol version 1). `Realizations.__minetypes__()` emits `kind="grid"` with `int32` columns `realization_0 .. realization_{n-1}` and `-1` for missing cells. Sequence functions read `drillholes`, `intervals`, and `composites` protocol objects directly; spatial functions read `grid`, `block_model`, `point_set`, and `composites` directly.

```python
import numpy as np
import transiograms as tg

grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 2.0), (4, 4, 3))
model = tg.TransitionModel.from_geology(
    [0.5, 0.3, 0.2], [[20.0, 15.0, 10.0], [20.0, 15.0, 10.0], [4.0, 3.0, 2.0]]
)
real = tg.mcrf_simulate(model, grid, np.empty((0, 3)), np.empty(0, dtype=np.int64), n=2, seed=0)
proto = real.__minetypes__()

assert proto["protocol"] == 1 and proto["kind"] == "grid"
assert proto["columns"]["realization_0"].dtype == np.int32
assert tg.Grid(proto).count == grid.count
```

Direct `boitata` round-trip (`# sibling: boitata`); see [references/api-catalog.md](references/api-catalog.md) for `orebodies`, `geophysics`, `mineplanning`, `minescheduling`, and `wireframes`:

```python
# sibling: boitata
import boitata as bt
import numpy as np
import transiograms as tg

lith = bt.datasets.stacked_sulphide_lenses()["lithology"]
cats = tg.Categories.from_labels(lith["LITH"])
chain = tg.MarkovChain(on_empty_row="uniform").fit(
    cats.encode(lith["LITH"]), holes=lith["HOLE_ID"], from_=lith["FROM"], to=lith["TO"]
)
grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 2.0), (4, 4, 3))
model = tg.TransitionModel.from_geology(chain.proportions, [[20.0] * len(cats)] * 3)
reals = tg.mcrf_simulate(model, grid, np.empty((0, 3)), np.empty(0, dtype=np.int64), n=2, seed=0)
bt_model = bt.BlockModel.from_minetypes(reals)
assert "realization_0" in bt_model.column_names
```

## Anti-patterns and live introspection

| Never do this | Do this instead |
| --- | --- |
| Pass constructor options positionally (`tg.MarkovChain("embedded", "down")`) | Pass keyword arguments (`tg.MarkovChain("embedded", direction="down")`) |
| Loop `fit` per hole ID or loop `n=1` per realization | Pass all holes in one `fit` call and set `n=` once on simulation calls |
| Assume `experimental_transiogram` dip sign matches `TransitionModel.rotation` | Remember `experimental_transiogram` dip is positive downward (`-90` = up); `rotation` dip `0` keeps `+z'` up |
| Leave `on_empty_row="raise"` on upward holes with a capping unit without checking | Pass `on_empty_row="uniform"` or `pseudocount > 0`, and inspect that row |
| Reshape 1D grid arrays as `(nx, ny, nz)` | Reshape with `values.reshape(grid.shape)` which is `(nz, ny, nx)` (x-fastest) |
| Leave `max_duration=None` on long HSMM logs | Set an explicit integer `max_duration` and inspect `hsmm.truncated_mass` |
| Trust unconditional `mcrf_simulate` proportions without checking | Check `tg.fit_quality` or run `tg.tprogs_simulate(..., quench=True)` |
| Guess method names or keyword defaults | Inspect `_transiograms.pyi` and `help(...)` on the installed package |

Inspect exact signatures and exports from the installed wheel before writing an unfamiliar call:

```sh
python -c "import inspect, pathlib, transiograms as tg; print(tg.__version__, len(tg.__all__), pathlib.Path(tg.__file__).with_name('_transiograms.pyi')); help(tg.MarkovChain.fit)"
```
