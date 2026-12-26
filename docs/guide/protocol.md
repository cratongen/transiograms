# Protocol and boitata

`transiograms` belongs to the Cratongen family of standalone geoscience libraries alongside `boitata`, `segyrs`, and `wireframes`. None of these packages imports another. Instead, they exchange tables, grids, and categories through the `__minetypes__` protocol and NumPy arrays.

## Pass protocol objects into transiograms

You can pass `boitata` objects directly into `transiograms` functions without converting columns by hand:

- **Sequence and hidden models** (`MarkovChain.fit`, `downhole_transiogram`, `sojourn`, `order_test`, `select_order`, `homogeneity_test`, `HiddenMarkovModel`, `HiddenSemiMarkovModel`) accept `drillholes`, `intervals`, and `composites` protocol objects. They read hole indices, `from_depth`, and `to_depth` automatically.
- **Spatial estimators and simulators** (`experimental_transiogram`, `tp_cokriging`, `tprogs_simulate`, `mcp_predict`, `mcrf_simulate`, `grid_transiogram`, `fit_quality`) accept `grid` and `block_model` targets plus `point_set` and `composites` data.

## Export protocol objects from transiograms

`tg.Categories`, `tg.Grid`, and `tg.Realizations` implement `__minetypes__()`. Category codes cross the protocol boundary as `int32` arrays with `-1` for missing or masked cells.

```python
import numpy as np
import transiograms as tg

grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (4, 4, 3))
model = tg.TransitionModel.from_geology(
    [0.5, 0.3, 0.2],
    [[40.0, 30.0, 20.0], [40.0, 30.0, 20.0], [4.0, 3.0, 2.0]],
)
real = tg.tprogs_simulate(model, grid, np.empty((0, 3)), [], n=2, seed=0)
proto = real.__minetypes__()
print(proto["kind"], sorted(proto["columns"].keys()), proto["columns"]["realization_0"].dtype)
```

```text
grid ['realization_0', 'realization_1'] int32
```

## Exchange map with boitata

| Data | boitata object | transiograms object or call |
| --- | --- | --- |
| Category table | `Categories` (`kind="categories"`) | `tg.Categories(cats)` or `categories=cats` |
| Drillhole intervals | `Drillholes`, `intervals`, `composites` | `MarkovChain().fit(dh)` or `fit("CODE", data=dh)` |
| Conditioning points | `PointSet` or `composites` | `coords` and `codes` arguments on grid functions |
| Category codes | `int32` (`-1` missing) or float with `NaN` | `int32` at protocol boundary; `int64` with `-1` internally |
| Block grid | `BlockModel(origin, size, count)`, unrotated | `tg.Grid(block_model)` or `grid=block_model`, cells `x` fastest |
| Realizations | `BlockModel.with_column` or protocol consumer | `Realizations.__minetypes__()` (`int32`) or `real.realizations[r]` |
| Probabilities | `SIS(proportions=)` or domain kriging | `real.probabilities`, `(n_cells, k)` rows summing to `1` |

## Practical rules across the boundary

- Pass category names and optional colors directly to `tg.Categories`. `boitata` category JSON includes extra `mapping` and `other` keys that `tg.Categories.from_json` rejects.
- Convert rotated `boitata` block models into local block-model coordinates before passing `coords`, and express structural anisotropy in `TransitionModel.rotation`.
- Pass composite midpoints as hard data points to grid estimators and simulators.
- Use the same integer `seed` across both packages when you pair categorical realizations with grade simulations: realization `i` uses the same `realization_seed(seed, i)` key in both libraries.

See both end-to-end workflows in the [borehole-to-T-PROGS case study](../case-studies/01-borehole-tprogs/README.md) and the [well-log electrofacies case study](../case-studies/02-electrofacies-mcrf/README.md).
