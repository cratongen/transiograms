# T-PROGS simulation

Estimate category probabilities on a 3D grid with transition-probability cokriging, draw 10
conditioned realizations with T-PROGS quenching, and quantify proportion and transiogram
reproduction with `tg.fit_quality`.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"

d = tg.datasets.layered_drillholes(seed=0)
names = tg.Categories(["mud", "sand", "gravel"], colors=["#8c8c8c", "#e69f00", "#0072b2"])
grid = tg.Grid.from_json(d["grid"])
model = tg.TransitionModel.from_json(d["model"])
xyz = np.column_stack([d["X"], d["Y"], d["Z"]])
print(grid, len(d["CODE"]), "composites")
```

```text
Grid(origin=[0.0, 0.0, 0.0], size=[10.0, 10.0, 1.0], count=[32, 32, 30]) 750 composites
```

## Transition-probability cokriging

Compute cell probabilities, most-likely facies, and normalized entropy on the `z = 15.5 m`
horizontal slice through the 25 drillholes.

```python
pred = tg.tp_cokriging(model, grid, xyz, d["CODE"])
assert np.allclose(pred.probabilities.sum(axis=1), 1.0, atol=1e-12)
print(f"clipped and renormalised at {pred.corrected:.1%} of cells")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
tg.plot.grid_slice(pred.most_likely, grid, index=15, categories=names, ax=axes[0])
axes[0].plot(d["X"], d["Y"], "k.", ms=3)
axes[0].set_title("Most likely facies")
tg.plot.grid_slice(pred.probabilities[:, 2], grid, index=15, ax=axes[1], vmin=0, vmax=1)
axes[1].set_title("P(gravel)")
tg.plot.grid_slice(pred.entropy, grid, index=15, ax=axes[2], vmin=0, vmax=1)
axes[2].set_title("Normalised entropy")
fig.savefig("cokriging.png")
```

```text
clipped and renormalised at 0.0% of cells
```

![cokriging](cokriging.png)

## Conditioned T-PROGS realizations

Draw 10 seeded realizations. Every realization honours every snapped hard-data cell and runs on
its own deterministic stream independent of thread count.

```python
real = tg.tprogs_simulate(model, grid, xyz, d["CODE"], n=10, seed=0)
cells, codes = grid.snap(xyz, d["CODE"])
assert bool(np.all(real.realizations[:, cells] == codes))
print(f"{len(real)} realizations of {grid.n_cells} cells; hard data honoured:", True)
print("ensemble proportions:", real.proportions.mean(axis=0).round(3), "model:", model.proportions)

fig, axes = plt.subplots(2, 3, figsize=(13, 6.2), layout="constrained")
for r, ax in enumerate(axes[0]):
    tg.plot.grid_slice(real.realizations[r], grid, index=15, categories=names, ax=ax)
    ax.set_title(f"Realization {r + 1}, z = 15.5 m")
for r, ax in enumerate(axes[1]):
    tg.plot.grid_slice(real.realizations[r], grid, axis="y", index=15, categories=names, ax=ax)
    ax.set_title(f"Realization {r + 1}, y = 155 m")
fig.savefig("realizations.png")
```

```text
10 realizations of 30720 cells; hard data honoured: True
ensemble proportions: [0.5   0.3   0.199] model: [0.5 0.3 0.2]
```

![realizations](realizations.png)

## Quench descent and fit quality

Quenching minimizes misfit on global proportions and adjacent lags (`closeness > quench_limit`).
Compare the vertical sand auto-transiogram of the realizations against both the input model and
the underlying field, then summarize reproduction with `tg.fit_quality`.

```python
for obj in real.objective:
    assert np.all(np.diff(obj) <= 1e-12)

fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.4), layout="constrained")
for obj in real.objective:
    a.plot(obj, marker="o", color=ACCENT, lw=0.8)
a.set(xlabel="sweep", ylabel="objective", title="Quench objective")

lags = np.arange(1, 9)
ensemble = []
for r in real.realizations:
    e = tg.grid_transiogram(r, grid, offset=(0, 0, 1), n_lags=8)
    ensemble.append(e.probabilities[:, 1, 1])
    b.plot(lags, e.probabilities[:, 1, 1], color=GRAY, lw=0.8)
target = model.transition(np.outer(lags, [0.0, 0.0, 1.0]))[:, 1, 1]
field = tg.grid_transiogram(d["field"], grid, offset=(0, 0, 1), n_lags=8).probabilities[:, 1, 1]
b.plot(lags, target, color=ACCENT, lw=2, label="model")
b.plot(lags, field, color=HIGHLIGHT, lw=2, ls="--", label="sampled field")
b.set(xlabel="vertical lag (m)", ylabel="t_sand,sand", title="Sand auto-transiogram")
b.legend()
fig.savefig("reproduction.png")

q = tg.fit_quality(model, grid, real)
print("lag (m):            ", lags[:6])
print("model:              ", target[:6].round(3))
print("realizations (mean):", np.mean(ensemble, axis=0)[:6].round(3))
print(q)
```

```text
lag (m):             [1 2 3 4 5 6]
model:               [0.79  0.644 0.542 0.47  0.42  0.385]
realizations (mean): [0.791 0.674 0.591 0.524 0.467 0.415]
FitQuality(n=10, k=3, offsets=24, proportion_error=0.0006, transiogram_error=0.1480, max_standard_errors=42.6)
```

![reproduction](reproduction.png)

Full script: [`example_05.py`](example_05.py)
