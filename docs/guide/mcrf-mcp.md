# MCP and MCRF

Markov-type categorical prediction (MCP, Li and Zhang) predicts category probabilities at a target cell `x0` from the nearest datum in each quadrant (2D) or octant (3D). It treats those directional neighbours as conditionally independent given the category at `x0`:

`P(Z(x0) = k | data) proportional to p_k * prod_g t_{k, c_g}(x_g - x0)`.

Call `tg.mcp_predict` to compute these probabilities directly from hard data. Call `tg.mcrf_simulate` to simulate along a seeded random path using the same conditional over hard data and previously simulated cells. Both accept `neighbours="sectors"` (default) or an integer count of nearest neighbours.

```python
import numpy as np
import transiograms as tg

d = tg.datasets.layered_drillholes(seed=0)
grid = tg.Grid.from_json(d["grid"])
model = tg.TransitionModel.from_json(d["model"])
xyz = np.column_stack([d["X"], d["Y"], d["Z"]])
pred = tg.mcp_predict(model, grid, xyz, d["CODE"])
real = tg.mcrf_simulate(model, grid, xyz, d["CODE"], n=10, seed=0)
q = tg.fit_quality(model, grid, real)
print(q)
print("ensemble:", q.mean_proportions.round(3), "target:", q.target_proportions.round(3))
```

```text
FitQuality(n=10, k=3, offsets=24, proportion_error=0.0418, transiogram_error=0.3529, max_standard_errors=87.9)
ensemble: [0.469 0.29  0.242] target: [0.5 0.3 0.2]
```

If all candidate categories evaluate to zero likelihood at a cell, the solver drops the least close neighbour and retries instead of flooring probabilities at an arbitrary constant.

## Conditional independence drift in 2D and 3D

On a 1D vertical column, the nearest cell above and the nearest cell below screen all farther cells of a Markov chain. Two vertical sectors are exact in 1D. Across 20 realizations of `20,000` 1D cells (`crates/mcrf/tests/limits.rs`), MCRF stays within `0.006` transiogram error (`2.8` standard errors) and `0.0005` proportion error.

In 2D and 3D, neighbours around a cell share spatial correlation and are not conditionally independent. Treating them as independent double-counts shared information, which makes the conditional distribution overconfident. Realizations become too continuous and drift from target proportions, most strongly in unconditional simulation.

Compare `neighbours="sectors"` against `neighbours=4` on an unconditional `48 x 48 x 32` grid (`10` realizations):

```python
import numpy as np
import transiograms as tg

pi_z = [[0.0, 0.6, 0.4], [0.7, 0.0, 0.3], [0.2105263158, 0.7894736842, 0.0]]
lengths = [[12.0, 8.0, 6.0], [12.0, 8.0, 6.0], [2.0, 1.0, 0.8]]
m5 = tg.TransitionModel.from_geology([0.5, 0.3, 0.2], lengths, embedded_z=pi_z, background=2)
g5 = tg.Grid((0.0, 0.0, 0.0), (3.0, 3.0, 0.5), (48, 48, 32))
axes = [(1, 0, 0), (0, 0, 1), (0, 0, -1)]
for nb in ("sectors", 4):
    r = tg.mcrf_simulate(m5, g5, np.empty((0, 3)), [], n=10, seed=1, neighbours=nb)
    q = tg.fit_quality(m5, g5, r, directions=axes)
    up = q.mean[6, 1, 1]
    print(nb, q.mean_proportions.round(3), round(q.transiogram_error, 3), round(q.max_standard_errors, 1), up.round(3))
print("model t_11(1) along +z:", q.model[6, 1, 1].round(3))
```

```text
sectors [0.462 0.314 0.225] 0.19 31.2 0.765
4 [0.486 0.297 0.217] 0.088 22.4 0.671
model t_11(1) along +z: 0.643
```

Full neighbourhood sweep on the same grid and seed:

| Neighbourhood | Proportion error | Largest transiogram error | Max standard errors |
| --- | --- | --- | --- |
| `"sectors"` (default) | `0.038` | `0.190` | `31.2` |
| `1` | `0.001` | `0.393` | `374.0` |
| `2` | `0.002` | `0.276` | `101.0` |
| `4` | `0.017` | `0.088` | `22.4` |
| `8` | `0.054` | `0.262` | `56.8` |

With `"sectors"`, vertical `t_11(1)` rises to `0.765` against the model's `0.643`. Four nearest neighbours reduce both proportion drift (`0.017`) and transiogram error (`0.088`), though no MCRF neighbourhood matches T-PROGS quenching on proportion fidelity. Dense hard data reduce drift: on the `96 x 96 x 32` M6 grid with 16 drillholes (`crates/mcrf/tests/acceptance.rs`), ensemble proportions stay within `0.02`. Check `tg.fit_quality` on your own grid, and switch to `tprogs_simulate` when strict proportion reproduction matters.

## Verification guarantees

The test suite verifies that the MCP conditional equals the maximum-entropy joint table honouring every pairwise transiogram (`tg.checks.mcp_brute_force`, 243 cells for three categories and four neighbours) within `1e-10`. It also checks that two collinear neighbours produce the exact Markov bridge `t_ak(h1) t_kb(h2) / t_ab(h1 + h2)` and that every realization honours all hard cells.

See the [MCP and MCRF example](../examples/06-mcrf-mcp/README.md) and the [well-log electrofacies case study](../case-studies/02-electrofacies-mcrf/README.md).
