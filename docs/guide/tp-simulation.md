# T-PROGS simulation

Transition-probability cokriging (Carle and Fogg) estimates category probabilities at each grid cell from nearby hard data using a 3D `TransitionModel` in place of indicator covariances. Call `tg.tp_cokriging` when you want probability maps without simulating. Call `tg.tprogs_simulate` to draw realizations by sequential indicator simulation (SIS) and then quench each realization toward the target proportions and short-lag transiograms.

```python
import numpy as np
import transiograms as tg

d = tg.datasets.layered_drillholes(seed=0)
grid = tg.Grid.from_json(d["grid"])
model = tg.TransitionModel.from_json(d["model"])
xyz = np.column_stack([d["X"], d["Y"], d["Z"]])
real = tg.tprogs_simulate(model, grid, xyz, d["CODE"], n=10, seed=0)
print(real.realizations.shape, real.proportions.mean(axis=0).round(3))
```

```text
(10, 30720) [0.5   0.3   0.199]
```

## Conditioning and quenching controls

Pass hard data as 3D point coordinates (such as composite midpoints). Internally, `grid.snap` assigns each occupied cell the datum nearest its centroid. Use `mask` to restrict simulation to active cells; inactive cells receive `-1`.

Control neighbourhood size and annealing with four parameters:

- `max_data` (even integer) caps the number of conditioning data in each cokriging system.
- `closeness_limit` drops lags whose transition matrix is too close to the sill proportions.
- `quench_iterations` and `quench_tol` bound the zero-temperature quench sweeps over lags with closeness above `quench_limit`.
- `quench=False` skips quenching when you want raw SIS realizations.

Hard cells never change during simulation or quenching.

## Inspect results and memory budgets

`tg.tp_cokriging` returns a `Prediction` holding `probabilities` `(n_cells, k)`, `most_likely`, normalized `entropy`, and `corrected` (the fraction of cells requiring probability clipping). `tg.tprogs_simulate` returns `Realizations` holding `realizations` `(n, n_cells)` int64 codes, per-realization `proportions`, ensemble `probabilities`, and quench `objective` histories. Grid cells run `x` fastest, so `values.reshape(grid.shape)` indexes `[iz, iy, ix]`.

Both functions check estimated memory against available system RAM (or an explicit `memory=` byte limit) before allocating. Oversized requests raise `tg.InvalidInput` with the required byte count.

## Measure reproduction and mid-lag limits

Call `tg.fit_quality` to compare simulated realizations against the input `TransitionModel`. It reports ensemble proportion errors, grid transiograms along lags `1..n_lags`, and `max_standard_errors` across realizations. Values of `max_standard_errors` above `4` indicate systematic departure beyond Monte Carlo noise.

Indicator cokriging weights do not produce an exact Markov chain random field, and quenching fits only lags with closeness above `quench_limit` (adjacent cells at the default `0.4`). Run an unconditional test on a `48 x 48 x 32` grid (`3 x 3 x 0.5 m` cells, `10` realizations):

```python
import numpy as np
import transiograms as tg

pi_z = [[0.0, 0.6, 0.4], [0.7, 0.0, 0.3], [0.2105263158, 0.7894736842, 0.0]]
lengths = [[12.0, 8.0, 6.0], [12.0, 8.0, 6.0], [2.0, 1.0, 0.8]]
m5 = tg.TransitionModel.from_geology([0.5, 0.3, 0.2], lengths, embedded_z=pi_z, background=2)
g5 = tg.Grid((0.0, 0.0, 0.0), (3.0, 3.0, 0.5), (48, 48, 32))
r = tg.tprogs_simulate(m5, g5, np.empty((0, 3)), [], n=10, seed=1)
q = tg.fit_quality(m5, g5, r, directions=[(1, 0, 0), (0, 0, 1), (0, 0, -1)])
print(q)
gap = np.nanmax(np.abs(q.mean - q.model), axis=(1, 2))
print("largest gap per lag along x:", gap[:6].round(3))
```

```text
FitQuality(n=10, k=3, offsets=18, proportion_error=0.0000, transiogram_error=0.0260, max_standard_errors=15.4)
largest gap per lag along x: [0.    0.022 0.026 0.023 0.019 0.013]
```

Quenching matches proportions (`0.0000` error) and lag 1 (`0.000` error), while lags 2 to 4 depart by up to `0.026` (`15.4` standard errors). Minority categories become more continuous at mid lags (`t_22` along `x` at lag 3 is `0.350` versus `0.324` in the model). Lowering `quench_limit` to `0.1` yields a `0.027` gap, and disabling quenching (`quench=False`) widens the gap to `0.075` with a `0.018` proportion error. Always inspect `tg.fit_quality` on your project grid before relying on mid-lag continuity.

## Verification guarantees

The test suite verifies that a single datum returns the exact row of `T(x0 - x1)`, probabilities sum to `1` within `1e-12`, every realization honours every snapped hard cell, quenching never increases its objective, and seeded runs match bit-for-bit across thread counts.

See the [T-PROGS example](../examples/05-tprogs/README.md) and the [borehole-to-T-PROGS case study](../case-studies/01-borehole-tprogs/README.md).
