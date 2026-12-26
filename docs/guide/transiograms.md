# Transiograms

A transiogram `t_ij(h) = P(Z(x + h) = j | Z(x) = i)` measures categorical spatial continuity in the way a variogram measures continuous grades. Diagonal curves (auto-transiograms) start at `1` at lag `0` and decay toward the sill proportion `p_j`. Off-diagonal curves (cross-transiograms) start at `0` and rise toward `p_j`.

## Measure experimental transiograms

Choose the estimator that matches your data support:

| Function | Input support | Notes |
| --- | --- | --- |
| `tg.downhole_transiogram(codes, lags=, from_=, to=)` | Drillhole intervals | Exact interval overlap lengths, no lag tolerance |
| `tg.experimental_transiogram(coords, codes, direction=, lag=, n_lags=)` | 3D points or composites | Lag classes with angle and bandwidth tolerances; `pairs="same_hole"` or `"different_hole"` |
| `tg.grid_transiogram(codes, grid, offset=, n_lags=)` | Categorical 3D grid | Counts cell pairs along one integer cell offset |

Every estimator returns an `ExperimentalTransiogram` with `lags`, `mean_lags`, `counts`, and `probabilities` shaped `(n_lags, k, k)`. Specify directional vectors as `(azimuth, dip)` in degrees, where dip `-90` points vertically upward.

## Fit 1D and 3D models

`tg.TransiogramModel` represents transiograms along one direction through two parametric families:

- **Markov models** (`TransiogramModel.markov(rates)` and `TransiogramModel.fit_markov(experimental, proportions=)`): compute `T(h) = exp(R h)` from a rate matrix `R` fitted by weighted least squares. Pass `proportions` to anchor the sills at sample proportions; without them, the sills drift to the starting generator's stationary proportions (up to `0.046` away from sample proportions across 40 seeded `5 x 60 m` logs in `crates/transiogram/tests/audit.rs`). A non-convergent fit raises `tg.ConvergenceError`.
- **Entrywise models** (`TransiogramModel.entrywise(proportions, structures, ranges)` and `fit_entrywise`): fit one exponential, spherical, or Gaussian curve per entry and close each row to `1` through a complement entry (Li 2007). Construction raises `tg.InvalidInput` if any entry becomes negative.

`tg.TransitionModel(proportions, rates_x, rates_y, rates_z, rotation=)` builds the 3D anisotropic model consumed by T-PROGS, MCP, and MCRF. It takes one transition rate matrix per principal axis, interpolates intermediate directions following Carle and Fogg, and rotates axes by `(azimuth, dip, rake)` in degrees. Call `TransitionModel.from_geology(proportions, mean_lengths)` to construct maximum-entropy generators directly from mean lengths per axis, with optional `embedded_x`, `embedded_y`, and `embedded_z` matrices.

## Check residuals and cyclic limits

Call `TransiogramModel.residuals(experimental)` to compute experimental minus model probabilities `(n_lags, k, k)`. Both Markov and entrywise models are monotonic at long lags and cannot reproduce oscillating transiograms from periodic beds of uniform thickness. Inspect the residuals to quantify that structural gap:

```python
import numpy as np
import transiograms as tg

d = tg.datasets.varved_sequence(seed=0)
exp = tg.downhole_transiogram(
    d["CODE"], lags=[0.5, 1.0, 1.5, 2.0], holes=d["HOLE_ID"], from_=d["FROM"], to=d["TO"]
)
fit = tg.TransiogramModel.fit_markov(exp)
print(f"varved: largest |residual| = {np.nanmax(np.abs(fit.residuals(exp))):.3f}")

rng = np.random.default_rng(7)
thickness = rng.integers(3, 6, size=20_000)
codes = np.repeat(np.arange(20_000) % 3, thickness)
cyclic = tg.downhole_transiogram(codes, lags=np.arange(1.0, 13.0), depth=np.arange(codes.size) + 0.5)
r = tg.TransiogramModel.fit_markov(cyclic).residuals(cyclic)
worst_lag = cyclic.lags[np.nanargmax(np.abs(r).max(axis=(1, 2)))]
print(f"cyclic: largest |residual| = {np.nanmax(np.abs(r)):.3f} at lag {worst_lag:.0f}")
```

```text
varved: largest |residual| = 0.046
cyclic: largest |residual| = 0.449 at lag 8
```

The Markov-generated varved logs show small sampling residuals (`0.046`). On the periodic 3-to-5-cell cyclic sequence, the best Markov fit misses lag `8` by `0.449`. When your residuals stay large at mid lags, treat the transiogram model as a smoothed approximation over those lags.

## Verification guarantees

Across 200 lags up to `20` mean lengths and at `10^4` mean lengths, the test suite checks non-negative entries, row sums equal to `1` within `1e-12`, `T(0) = I`, `T(h) -> 1 p^T`, reversal symmetry `p_i t_ij(h) = p_j t_ji(-h)`, and `det T(h) = exp(h tr R)`. It also checks `fit_markov` recovery of known rate matrices within `5%`.

See the [transiograms and closeness example](../examples/04-transiograms/README.md) and the [borehole-to-T-PROGS case study](../case-studies/01-borehole-tprogs/README.md).
