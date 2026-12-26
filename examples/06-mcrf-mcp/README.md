# MCP and MCRF

Verify Markov-type categorical prediction (MCP) against the maximum-entropy joint table in
`tg.checks.mcp_brute_force`, compute grid predictions, draw conditioned MCRF realizations, and
inspect the 3D conditional-independence drift with `tg.fit_quality`.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

d = tg.datasets.layered_drillholes(seed=0)
names = tg.Categories(["mud", "sand", "gravel"], colors=["#8c8c8c", "#e69f00", "#0072b2"])
grid = tg.Grid.from_json(d["grid"])
model = tg.TransitionModel.from_json(d["model"])
xyz = np.column_stack([d["X"], d["Y"], d["Z"]])
```

## Maximum-entropy brute-force verification

For four directional neighbours around one target cell, MCP equals the maximum-entropy joint
distribution over all `3^5 = 243` category assignments that honours each pairwise transiogram.

```python
small = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (21, 21, 1))
x0 = np.array([105.0, 105.0, 0.5])
near = x0 + np.array([[30.0, 10.0, 0.0], [-20.0, 40.0, 0.0], [-30.0, -20.0, 0.0], [10.0, -50.0, 0.0]])
codes = [0, 2, 1, 2]
cell = int(np.flatnonzero(np.all(small.coords == x0, axis=1))[0])
mcp = tg.mcp_predict(model, small, near, codes, closeness_limit=1e-6).probabilities[cell]
brute = tg.checks.mcp_brute_force(model.proportions, [model.transition(x - x0) for x in near], codes)
print("MCP:        ", mcp.round(6))
print("brute force:", brute.round(6))
assert np.allclose(mcp, brute, atol=1e-10)
```

```text
MCP:         [0.365447 0.305492 0.329061]
brute force: [0.365447 0.305492 0.329061]
```

## Grid prediction and conditioned MCRF realizations

Predict probabilities across the full 3D grid, check that hard cells receive probability `1`,
and simulate five realizations with the default sector neighbourhood.

```python
pred = tg.mcp_predict(model, grid, xyz, d["CODE"])
cells, hard = grid.snap(xyz, d["CODE"])
assert np.allclose(pred.probabilities.sum(axis=1), 1.0, atol=1e-12)
assert bool(np.all(pred.probabilities[cells, hard] == 1.0))

real = tg.mcrf_simulate(model, grid, xyz, d["CODE"], n=5, seed=0)
assert bool(np.all(real.realizations[:, cells] == hard))
print("hard data honoured in prediction and all realizations:", True)
print("proportions per realization:")
print(real.proportions.round(3))

fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), layout="constrained")
panels = [(d["field"], "Sampled field"), (pred.most_likely, "MCP most likely")]
panels += [(real.realizations[r], f"MCRF realization {r + 1}") for r in range(4)]
for ax, (values, title) in zip(axes.flat, panels):
    tg.plot.grid_slice(values, grid, axis="y", index=15, categories=names, ax=ax)
    ax.set_title(f"{title}, y = 155 m")
fig.savefig("sections.png")
```

```text
hard data honoured in prediction and all realizations: True
proportions per realization:
[[0.482 0.288 0.23 ]
 [0.459 0.295 0.246]
 [0.46  0.284 0.256]
 [0.489 0.273 0.238]
 [0.456 0.288 0.256]]
```

![sections](sections.png)

## Quantify 3D neighbourhood drift

Compare `neighbours="sectors"` against `neighbours=4` with `tg.fit_quality`. In 3D, sector
neighbours share spatial correlation, so assuming conditional independence makes realizations
over-continuous and shifts proportions away from the target.

```python
real_4 = tg.mcrf_simulate(model, grid, xyz, d["CODE"], n=5, seed=0, neighbours=4)
q_sec = tg.fit_quality(model, grid, real)
q_4 = tg.fit_quality(model, grid, real_4)
print("sectors:", q_sec)
print("4 nn:   ", q_4)
print("target proportions:", q_sec.target_proportions.round(3))
print("sectors ensemble:  ", q_sec.mean_proportions.round(3))
print("4 nn ensemble:     ", q_4.mean_proportions.round(3))
```

```text
sectors: FitQuality(n=5, k=3, offsets=24, proportion_error=0.0451, transiogram_error=0.3552, max_standard_errors=99.1)
4 nn:    FitQuality(n=5, k=3, offsets=24, proportion_error=0.0288, transiogram_error=0.2643, max_standard_errors=61.6)
target proportions: [0.5 0.3 0.2]
sectors ensemble:   [0.469 0.286 0.245]
4 nn ensemble:      [0.481 0.29  0.229]
```

Full script: [`example_06.py`](example_06.py)
