# transiograms API catalog and sibling handoffs

Complete public API inventory for `transiograms` (`tg.__all__`, `tg.datasets`, `tg.plot`, `tg.checks`) and runnable cross-library `__minetypes__` handoff recipes.

## Contents

- [Core containers and errors](#core-containers-and-errors)
- [Markov chains and sequence tests](#markov-chains-and-sequence-tests)
- [Hidden Markov and semi-Markov models](#hidden-markov-and-semi-markov-models)
- [Transiograms and 3D spatial simulation](#transiograms-and-3d-spatial-simulation)
- [Datasets, plotting, and oracles](#datasets-plotting-and-oracles)
- [Emission, duration, and entrywise cookbook](#emission-duration-and-entrywise-cookbook)
- [Extended sibling handoffs](#extended-sibling-handoffs)

## Core containers and errors

| Symbol | Role and key methods or attributes |
| --- | --- |
| `tg.Categories` | Category names and optional colors; `from_labels(labels)`, `encode(labels)`, `decode(codes)`, `names`, `colors`, `to_json`, `from_json`, `__minetypes__` |
| `tg.Grid` | Axis-aligned regular grid (`origin`, `size`, `count`); `n_cells`, `shape` `(nz, ny, nx)`, `coords`, `snap(coords, codes, mask=None)`, `to_json`, `from_json`, `__minetypes__` |
| `tg.TransiogramsError` | Base exception class for all `transiograms` errors |
| `tg.InvalidInput` | Subclasses `TransiogramsError` and `ValueError`; message names the invalid argument or byte count |
| `tg.ConvergenceError` | Subclasses `TransiogramsError` and `RuntimeError`; raised when an iterative fit or cokriging solve fails |

## Markov chains and sequence tests

| Symbol | Role and key methods or attributes |
| --- | --- |
| `tg.MarkovChain` | `kind="embedded"` or `"fixed"`, or continuous via `from_rates` / `from_geology`; `fit`, `from_matrix`, `transition_matrix`, `generator`, `proportions`, `mean_lengths`, `bed_frequencies`, `transition_at`, `independence_test`, `symmetry_test`, `entropy`, `difference_matrix`, `asymmetry`, `proportion_std`, `simulate`, `simulate_beds` |
| `tg.Entropy` | Returned by `chain.entropy()`; `post`, `pre`, `post_normalized`, `pre_normalized`, `chain`, `max` (all in bits) |
| `tg.Sojourn` | Returned by `tg.sojourn`; `n_beds`, `n_open`, `total`, `mean_length`, `thickness(code)`, `survival(code)`, `exponential_test(code)` |
| `tg.TestResult` | Returned by hypothesis tests; `name`, `method`, `statistic`, `df`, `p_value`, `expected`, `small_expected` |
| `tg.sojourn` | Compute Kaplan-Meier bed thickness survival with right-censored open beds at hole ends and gaps |
| `tg.order_test` | Test Markov order (`order=2` default) with G-test or Pearson statistic |
| `tg.select_order` | Compare candidate Markov orders up to `max_order` with information criteria |
| `tg.homogeneity_test` | Test whether transition matrices differ across `groups` (for example domains or boreholes) |

## Hidden Markov and semi-Markov models

| Symbol | Role and key methods or attributes |
| --- | --- |
| `tg.HiddenMarkovModel` | Baum-Welch HMM with `fit`, `predict` (`viterbi`, `map`, `posterior_viterbi`), `predict_proba`, `viterbi`, `score`, `score_samples`, `sample`, `sample_posterior`, `aic`, `bic`, `icl`, `ordering`, `converged`, `history` |
| `tg.HiddenSemiMarkovModel` | Explicit-duration HSMM (`from_hmm`, `durations`, `max_duration`, `truncated_mass`) with the same inference methods |
| `tg.select_states` | Fit candidate state counts for `"hmm"` or `"hsmm"`, returning `states`, `log_likelihood`, `n_params`, `aic`, `bic`, `icl`, `cv_log_likelihood`, `cv_per_step` |
| `tg.Gaussian` | Multivariate Gaussian emission (`mean`, `covariance`, `covariance_type="full"|"diag"|"spherical"`, `frozen`) |
| `tg.GaussianMixture` | Gaussian mixture emission (`weights`, `means`, `covariances`, `covariance_type`, `frozen`) |
| `tg.Poisson` | Count-data Poisson emission (`rate`, `frozen`) |
| `tg.Categorical` | Discrete symbol emission (`probabilities`, `pseudocount`, `frozen`) |
| `tg.Geometric` | Memoryless HSMM duration law (`p`, `pmf(max_duration)`, `mean(max_duration)`) |
| `tg.ShiftedPoisson` | Unimodal shifted Poisson duration law (`rate`, `pmf`, `mean`) |
| `tg.NegativeBinomial` | Overdispersed negative binomial duration law (`r`, `p`, `pmf`, `mean`) |
| `tg.EmpiricalDuration` | Non-parametric discrete duration PMF (`pmf`, `pseudocount`, `frozen`) |

## Transiograms and 3D spatial simulation

| Symbol | Role and key methods or attributes |
| --- | --- |
| `tg.ExperimentalTransiogram` | Empirical lag table (`lags`, `mean_lags`, `counts`, `probabilities`, `tail_totals`, `directed`) |
| `tg.downhole_transiogram` | Downhole transiogram along interval or regular-depth drillholes at explicit `lags` |
| `tg.experimental_transiogram` | 2D or 3D scattered-point transiogram with `direction=(azimuth, dip)` (dip positive down), `lag`, `n_lags`, tolerances, bandwidths, and `pairs` filter |
| `tg.grid_transiogram` | Exact transiogram along a cell step `offset=(dx, dy, dz)` on a `tg.Grid` |
| `tg.TransiogramModel` | 1D model via `markov`, `fit_markov`, `entrywise`, or `fit_entrywise`; `transition(h)`, `residuals(exp)` |
| `tg.TransitionModel` | 3D anisotropic rate-matrix model (`rates_x`, `rates_y`, `rates_z`, `rotation`, `background`) or `from_geology`; `transition(lags)`, `rates(lag)`, `closeness(lags)`, `mean_lengths(lag)` |
| `tg.Prediction` | Local probability grid (`probabilities`, `most_likely`, `entropy`, `corrected`) |
| `tg.Realizations` | Ensemble of simulated grids (`realizations`, `proportions`, `probabilities`, `most_likely`, `entropy`, `corrected`, `objective`, `__minetypes__`) |
| `tg.FitQuality` | Ensemble validation (`target_proportions`, `proportions`, `mean_proportions`, `offsets`, `model`, `mean`, `standard_error`, `proportion_error`, `transiogram_error`, `max_standard_errors`) |
| `tg.tp_cokriging` | Transition-probability cokriging returning `tg.Prediction` |
| `tg.tprogs_simulate` | Sequential indicator simulation with transition-probability cokriging and zero-temperature quenching returning `tg.Realizations` |
| `tg.mcp_predict` | Fast Markov-type categorical prediction (nearest per sector or `neighbours` count) returning `tg.Prediction` |
| `tg.mcrf_simulate` | Sequential Markov chain random field simulation returning `tg.Realizations` |
| `tg.fit_quality` | Compare simulated `tg.Realizations` against a `tg.TransitionModel` across grid directions and lags |

## Datasets, plotting, and oracles

| Module | Functions |
| --- | --- |
| `tg.datasets` | `tg.datasets.varved_sequence` (12 holes, 30 m varved beds), `tg.datasets.electrofacies_logs` (20 holes, GR + RHOB logs), `tg.datasets.layered_drillholes` (25 vertical holes sampled from a 32 x 32 x 30 3D realization) |
| `tg.plot` | `tg.plot.transition_matrix`, `tg.plot.sojourn`, `tg.plot.strip_log`, `tg.plot.selection`, `tg.plot.transiogram`, `tg.plot.grid_slice` (every function takes `ax=None` or `axes=None` and returns `(fig, ax)` or `(fig, axes)`) |
| `tg.checks` | `tg.checks.quasi_independence`, `tg.checks.kemeny_snell_std`, `tg.checks.markov_bridge_marginal`, `tg.checks.brute_force_hmm`, `tg.checks.brute_force_hsmm`, `tg.checks.mcp_brute_force` |

## Emission, duration, and entrywise cookbook

This standalone block exercises alternative emissions (`tg.Categorical`, `tg.Poisson`, `tg.GaussianMixture`), explicit duration laws (`tg.Geometric`, `tg.ShiftedPoisson`, `tg.NegativeBinomial`, `tg.EmpiricalDuration`), `tg.select_order`, `tg.homogeneity_test`, `tg.experimental_transiogram`, `tg.TransiogramModel.fit_entrywise`, and `tg.datasets.layered_drillholes`.

```python
import numpy as np
import transiograms as tg

# Sequence order selection and homogeneity across two hole groups
varved = tg.datasets.varved_sequence(seed=0)
orders = tg.select_order(
    "CODE", max_order=2, step=0.5, holes="HOLE_ID", from_="FROM", to="TO", data=varved
)
groups = np.where(np.isin(varved["HOLE_ID"], [f"DH{i:02d}" for i in range(1, 7)]), "north", "south")
homog = tg.homogeneity_test(
    "CODE", groups, holes="HOLE_ID", from_="FROM", to="TO", data=varved
)
assert orders["order"].tolist() == [0, 1, 2] and isinstance(homog, tg.TestResult)

# Emission laws: Categorical, Poisson, GaussianMixture
cat_hmm = tg.HiddenMarkovModel(
    [tg.Categorical([0.8, 0.2]), tg.Categorical([0.2, 0.8])],
    start=[0.5, 0.5],
    transition=[[0.9, 0.1], [0.1, 0.9]],
)
_, cat_obs = cat_hmm.sample([40], seed=0)
assert cat_hmm.predict(cat_obs)[0].shape == (40,)

pois_hmm = tg.HiddenMarkovModel(
    [tg.Poisson(2.0), tg.Poisson(12.0)],
    start=[0.5, 0.5],
    transition=[[0.85, 0.15], [0.15, 0.85]],
)
_, pois_obs = pois_hmm.sample([40], seed=0)
assert pois_hmm.predict(pois_obs)[0].shape == (40,)

mix = tg.GaussianMixture([0.5, 0.5], [[0.0], [2.0]], [[[0.5]], [[0.5]]])
assert mix.log_density([[0.0], [2.0]]).shape == (2,)

# HSMM duration laws: Geometric, ShiftedPoisson, NegativeBinomial, EmpiricalDuration
for law in (
    tg.Geometric(0.3),
    tg.ShiftedPoisson(3.0),
    tg.NegativeBinomial(2.0, 0.4),
    tg.EmpiricalDuration([0.2, 0.5, 0.3]),
):
    pmf = law.pmf(6)
    assert np.isclose(pmf.sum(), 1.0) or law.mean(6) > 0.0

# 3D scattered experimental_transiogram and entrywise TransiogramModel on layered_drillholes
dh = tg.datasets.layered_drillholes(seed=0)
xyz = np.column_stack([dh["X"], dh["Y"], dh["Z"]])
exp_v = tg.experimental_transiogram(
    xyz, dh["CODE"], holes=dh["HOLE_ID"], direction=(0.0, -90.0), lag=2.0, n_lags=4, pairs="same_hole"
)
props = np.bincount(dh["CODE"], minlength=3) / len(dh["CODE"])
entry = tg.TransiogramModel.fit_entrywise(exp_v, props)
assert entry.kind == "entrywise" and entry.transition([2.0, 4.0]).shape == (2, 3, 3)
```

## Extended sibling handoffs

### orebodies

Encode `orebodies` truth-grid unit names with `tg.Categories.from_labels`, keep `"air"` at `-1`, and wrap the grid with `tg.Grid(truth)` via `__minetypes__`.

```python
# sibling: orebodies
import numpy as np
import orebodies as ob
import transiograms as tg

truth = ob.OrogenicGold(20261112).blocks((0.0, 0.0, 100.0), (20.0, 20.0, 10.0), (10, 10, 10))
names = np.asarray(truth.names)
rock = names != "air"
cats = tg.Categories.from_labels(names[rock])
codes = np.full(len(names), -1, dtype=np.int64)
codes[rock] = cats.encode(names[rock])

grid = tg.Grid(truth)
vertical = tg.grid_transiogram(codes, grid, offset=(0, 0, 1), n_lags=3, categories=cats)
assert vertical.probabilities.shape == (3, len(cats), len(cats))
```

### geophysics

Map simulated `int32` facies codes to density (`t/m3`) on `real.__minetypes__()` and pass the protocol dict to `gp.from_earth_model` for forward gravity modeling.

```python
# sibling: geophysics
import geophysics as gp
import numpy as np
import transiograms as tg

grid = tg.Grid((0.0, 0.0, -60.0), (20.0, 20.0, 20.0), (4, 4, 3))
model = tg.TransitionModel.from_geology(
    [0.5, 0.3, 0.2], [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [15.0, 12.0, 10.0]]
)
real = tg.mcrf_simulate(model, grid, np.empty((0, 3)), np.empty(0, dtype=np.int64), n=1, seed=0)
proto = real.__minetypes__()
facies = proto["columns"]["realization_0"]
proto["columns"]["density"] = np.array([2.55, 2.70, 2.95])[facies]
proto["units"]["density"] = "t/m3"

earth = gp.from_earth_model(proto, background_density=2670.0)
stations = np.column_stack([np.linspace(10.0, 70.0, 4), np.full(4, 40.0), np.full(4, 5.0)])
gz = gp.gravity(earth.grid, stations, density=earth.density_contrast)["g_z"]
assert gz.shape == (4,) and np.isfinite(gz).all()
```

### mineplanning and minescheduling

Attach 1-based `int32` `domain`, `density` (`t/m3`), and grade columns to `real.__minetypes__()` to drive slope precedence, ultimate pit optimization, and open-pit scheduling.

```python
# sibling: mineplanning
# sibling: minescheduling
import mineplanning as mp
import minescheduling as ms
import numpy as np
import transiograms as tg

grid = tg.Grid((0.0, 0.0, 0.0), (20.0, 20.0, 20.0), (4, 4, 3))
model = tg.TransitionModel.from_geology(
    [0.5, 0.3, 0.2], [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [15.0, 12.0, 10.0]]
)
real = tg.mcrf_simulate(model, grid, np.empty((0, 3)), np.empty(0, dtype=np.int64), n=1, seed=0)
proto = real.__minetypes__()
codes = proto["columns"]["realization_0"]
proto["columns"]["domain"] = (codes + 1).astype(np.int32)
proto["columns"]["density"] = np.array([2.55, 2.70, 2.95])[codes]
proto["columns"]["cu"] = np.array([0.1, 0.6, 1.4])[codes]

slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(d, 0.0, 65.0, 20.0, 5.0, 4.0) for d in (1, 2, 3)])
graph = mp.build_slope_precedence(proto, slopes, max_bench_span=3)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.5),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.5,
            processing_cost_per_t=14.0,
        ),
    ]
)
pit = mp.solve_ultimate_pit(proto, graph, econ)
assert graph.is_closed(pit.mask)

sched = ms.schedule_openpit_dbs(
    graph.arcs,
    ms.Horizon([1.0, 1.0], discount_rate=0.10),
    [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.88,
            net_price=80.0,
            processing_cost_per_t=14.0,
            mining_cost_per_t=2.5,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.5),
    ],
    [ms.CapacityLimit("mining", "total_tonnes", upper=[5.0e6, 5.0e6])],
    block_model=proto,
    seed=0,
)
assert sched.verify_balance() <= 1e-9
```

### wireframes and segyrs

`tg.Grid` is axis-aligned, so pass `grid` (or `(grid.coords, grid.size)`) directly to `wf.Mesh.block_fraction` to build a simulation `mask` from a closed solid. `segyrs` owns binary SEG-Y trace I/O and has no categorical handoff with `transiograms`.

```python
# sibling: wireframes
import numpy as np
import transiograms as tg
import wireframes as wf

solid = wf.datasets.box([0.0, 0.0, 0.0], [10.0, 20.0, 5.0])
grid = tg.Grid((0.0, 0.0, 0.0), (5.0, 10.0, 5.0), (2, 2, 1))
fractions = solid.block_fraction(grid.coords, grid.size)
assert np.allclose(fractions, 1.0)
```
