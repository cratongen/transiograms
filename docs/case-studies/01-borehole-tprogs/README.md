# Borehole logs to 3D T-PROGS facies model

Build a conditioned 3D facies model from 25 vertical boreholes in a fluvial channel-levee-floodplain
sequence (`mud`, `sand`, and `gravel`) across a 320 m x 320 m x 30 m volume. Audit vertical
stacking with Markov chains and sojourns, fit and compare Markov and entrywise transiograms,
simulate 20 T-PROGS realizations with and without quenching, verify spatial reproduction with
`tg.fit_quality`, and package the output through `__minetypes__()` for downstream block-model work.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"

d = tg.datasets.layered_drillholes(seed=0)
names = tg.Categories(["mud", "sand", "gravel"], colors=["#8c8c8c", "#e69f00", "#0072b2"])
grid = tg.Grid.from_json(d["grid"])
xyz = np.column_stack([d["X"], d["Y"], d["Z"]])
n_holes = len(np.unique(d["HOLE_ID"]))
sample_p = np.bincount(d["CODE"], minlength=3) / len(d["CODE"])
print(f"grid: {grid.count} cells ({grid.n_cells} total), cell size {grid.size} m")
print(f"drillholes: {n_holes} holes, {len(d['CODE'])} one-metre composites")
print("sample proportions (mud, sand, gravel):", sample_p.round(3))
```

```text
grid: (32, 32, 30) cells (30720 total), cell size (10.0, 10.0, 1.0) m
drillholes: 25 holes, 750 one-metre composites
sample proportions (mud, sand, gravel): [0.497 0.287 0.216]
```

## Stage 1: vertical stacking and bed-thickness audit

Before fitting spatial transiograms, audit the vertical logs with an embedded Markov chain and
Kaplan-Meier sojourn analysis. Check whether facies juxtapositions depart from random stacking
and measure mean vertical bed thickness per facies.

```python
chain = tg.MarkovChain("embedded").fit("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)
ind = chain.independence_test()
soj = tg.sojourn("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)
print("embedded transition matrix (upward):")
print(chain.transition_matrix.round(3))
print(f"quasi-independence: G = {ind.statistic:.2f}, df = {ind.df}, p = {ind.p_value:.3g}")
print("embedded mean bed lengths (m):", chain.mean_lengths.round(2))
print("sojourn mean lengths (m):     ", soj.mean_length.round(2))
assert np.allclose(chain.transition_matrix.sum(axis=1), 1.0, atol=1e-12)
```

```text
embedded transition matrix (upward):
[[0.    0.545 0.455]
 [0.696 0.    0.304]
 [0.667 0.333 0.   ]]
quasi-independence: G = 0.00, df = 1, p = 0.946
embedded mean bed lengths (m): [8.48 9.35 7.71]
sojourn mean lengths (m):      [8.48 9.35 7.71]
```

## Stage 2: downhole transiograms and 1D model comparison

Measure exact interval overlaps downhole from 0.5 m to 12.0 m, verify consistency with point
transiograms on the composite midpoints, and compare a continuous-lag Markov model against an
entrywise exponential model (Li 2007). Both anchor their sills at `sample_p`.

```python
lags = np.arange(0.5, 12.5, 0.5)
exp = tg.downhole_transiogram("CODE", holes="HOLE_ID", from_="FROM", to="TO", lags=lags, data=d)
pts = tg.experimental_transiogram(
    xyz,
    d["CODE"],
    holes=d["HOLE_ID"],
    direction=(0.0, -90.0),
    lag=1.0,
    n_lags=6,
    lag_tolerance=0.25,
    angle_tolerance=1.0,
    pairs="same_hole",
)
assert np.allclose(pts.probabilities[:6], exp.probabilities[[1, 3, 5, 7, 9, 11]], atol=1e-12)

markov_z = tg.TransiogramModel.fit_markov(exp, proportions=sample_p)
entry_z = tg.TransiogramModel.fit_entrywise(exp, sample_p, structures="exponential")

res_m = markov_z.residuals(exp)
res_e = entry_z.residuals(exp)
print(
    f"Markov fit:    max |res| = {np.nanmax(np.abs(res_m)):.4f}, RMSE = {np.sqrt(np.nanmean(res_m**2)):.4f}"
)
print(
    f"Entrywise fit: max |res| = {np.nanmax(np.abs(res_e)):.4f}, RMSE = {np.sqrt(np.nanmean(res_e**2)):.4f}"
)
print("vertical mean lengths from Markov rates (m):", (-1 / np.diag(markov_z.rates)).round(2))

h_plot = np.linspace(0.0, 12.0, 200)
t_m = markov_z.transition(h_plot)
t_e = entry_z.transition(h_plot)
fig, axes = plt.subplots(3, 3, figsize=(10.5, 7.6), sharex=True, sharey=True, layout="constrained")
for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        ax.plot(exp.lags, exp.probabilities[:, i, j], "o", ms=3, color=GRAY, label="downhole data")
        ax.plot(h_plot, t_m[:, i, j], color=ACCENT, lw=1.6, label="Markov")
        ax.plot(h_plot, t_e[:, i, j], color=HIGHLIGHT, lw=1.3, ls="--", label="entrywise")
        ax.axhline(sample_p[j], color=GRAY, lw=0.7, ls=":")
        if i == 0:
            ax.set_title(f"to {names.names[j]}")
        if j == 0:
            ax.set_ylabel(f"from {names.names[i]}")
        if i == 2:
            ax.set_xlabel("vertical lag (m)")
axes[0, 0].legend(loc="lower left", fontsize=8)
fig.suptitle("Downhole transiograms: experimental data vs Markov and entrywise fits")
fig.savefig("transiogram_fit.png")
```

```text
Markov fit:    max |res| = 0.2960, RMSE = 0.0669
Entrywise fit: max |res| = 0.2869, RMSE = 0.0628
vertical mean lengths from Markov rates (m): [9.13 6.52 5.14]
```

![transiogram_fit](transiogram_fit.png)

## Stage 3: assemble the 3D anisotropic transition model

Scale the fitted vertical rate matrix along strike (10:1 lateral-to-vertical ratio) and across
strike (6:1 ratio), rotated 25 degrees east of north to align with the palaeochannel axis. Check
the M4 mathematical invariants before running simulation.

```python
model = tg.TransitionModel(
    sample_p,
    rates_x=0.10 * markov_z.rates,
    rates_y=(1.0 / 6.0) * markov_z.rates,
    rates_z=markov_z.rates,
    rotation=(25.0, 0.0, 0.0),
)
check_lags = np.array([[0.0, 0.0, 0.0], [20.0, 10.0, 2.0], [1e5, 0.0, 0.0]])
t_check = model.transition(check_lags)
assert np.array_equal(t_check[0], np.eye(3))
assert np.allclose(t_check.sum(axis=2), 1.0, atol=1e-12) and t_check.min() >= 0.0
assert np.allclose(t_check[2, 0], sample_p, atol=1e-6)
print(model)
print("strike mean lengths (m):", model.mean_lengths([1.0, 0.0, 0.0]).round(1))
print("vertical mean lengths (m):", model.mean_lengths([0.0, 0.0, 1.0]).round(2))
```

```text
TransitionModel(n_categories=3, rotation=[25.0, 0.0, 0.0], background=2)
strike mean lengths (m): [79.5 56.8 44.8]
vertical mean lengths (m): [9.13 6.52 5.14]
```

## Stage 4: cokriging, 20-realization T-PROGS, and quenching audit

Compute cokriged probabilities and normalized entropy, then simulate 20 conditioned realizations
with quenching (`quench=True`) and without quenching (`quench=False`). Compare both ensembles
with `tg.fit_quality` across `+x`, `+y`, `+z`, and `-z`.

```python
pred = tg.tp_cokriging(model, grid, xyz, d["CODE"])
sim_q = tg.tprogs_simulate(model, grid, xyz, d["CODE"], n=20, seed=0, quench=True)
sim_raw = tg.tprogs_simulate(model, grid, xyz, d["CODE"], n=20, seed=0, quench=False)

cells, hard = grid.snap(xyz, d["CODE"])
assert bool(np.all(sim_q.realizations[:, cells] == hard))
assert bool(np.all(sim_raw.realizations[:, cells] == hard))
for obj in sim_q.objective:
    assert np.all(np.diff(obj) <= 1e-12)

fq_q = tg.fit_quality(model, grid, sim_q)
fq_raw = tg.fit_quality(model, grid, sim_raw)
print("hard cells honoured across all 20 realizations:", len(cells), "cells")
print(
    f"unquenched SIS: prop err = {fq_raw.proportion_error:.4f}, "
    f"transiogram err = {fq_raw.transiogram_error:.4f}, max SE = {fq_raw.max_standard_errors:.1f}"
)
print(
    f"quenched T-PROGS: prop err = {fq_q.proportion_error:.4f}, "
    f"transiogram err = {fq_q.transiogram_error:.4f}, max SE = {fq_q.max_standard_errors:.1f}"
)
print("target proportions:  ", sample_p.round(3))
print("unquenched ensemble: ", fq_raw.mean_proportions.round(3))
print("quenched ensemble:   ", fq_q.mean_proportions.round(3))
```

```text
hard cells honoured across all 20 realizations: 750 cells
unquenched SIS: prop err = 0.0098, transiogram err = 0.0978, max SE = 31.1
quenched T-PROGS: prop err = 0.0010, transiogram err = 0.1304, max SE = 31.7
target proportions:   [0.497 0.287 0.216]
unquenched ensemble:  [0.488 0.291 0.222]
quenched ensemble:    [0.498 0.286 0.215]
```

Visualize cokriged gravel probability, normalized entropy, one quenched realization on a vertical
section, and the vertical sand auto-transiogram comparison between quenched and unquenched runs.

```python
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), layout="constrained")
tg.plot.grid_slice(pred.probabilities[:, 2], grid, index=15, ax=axes[0, 0], vmin=0, vmax=1)
axes[0, 0].plot(d["X"], d["Y"], "k.", ms=3)
axes[0, 0].set_title("Cokriged P(gravel), z = 15.5 m")

tg.plot.grid_slice(pred.entropy, grid, index=15, ax=axes[0, 1], vmin=0, vmax=1)
axes[0, 1].set_title("Normalized entropy, z = 15.5 m")

tg.plot.grid_slice(sim_q.realizations[0], grid, axis="y", index=15, categories=names, ax=axes[1, 0])
axes[1, 0].set_title("T-PROGS realization 1, section y = 155 m")

v_lags = np.arange(1, 9)
target_ss = model.transition(np.outer(v_lags, [0.0, 0.0, 1.0]))[:, 1, 1]
q_curves = np.array(
    [
        tg.grid_transiogram(r, grid, offset=(0, 0, 1), n_lags=8).probabilities[:, 1, 1]
        for r in sim_q.realizations
    ]
)
raw_curves = np.array(
    [
        tg.grid_transiogram(r, grid, offset=(0, 0, 1), n_lags=8).probabilities[:, 1, 1]
        for r in sim_raw.realizations
    ]
)
axes[1, 1].plot(v_lags, target_ss, color="black", lw=2.0, label="model")
axes[1, 1].plot(v_lags, q_curves.mean(axis=0), color=ACCENT, marker="o", ms=4, label="T-PROGS (quenched)")
axes[1, 1].plot(
    v_lags, raw_curves.mean(axis=0), color=HIGHLIGHT, ls="--", marker="s", ms=4, label="SIS (unquenched)"
)
axes[1, 1].set(xlabel="vertical lag (m)", ylabel="t_sand,sand", title="Vertical sand auto-transiogram")
axes[1, 1].legend()
fig.savefig("tprogs_model.png")
```

![tprogs_model](tprogs_model.png)

## Stage 5: block-model handoff via `__minetypes__`

Export the 20 realizations through the `__minetypes__` grid protocol (`int32` realization columns)
alongside ensemble probabilities for domain-controlled kriging or simulation in `boitata`.

```python
proto = sim_q.__minetypes__()
assert proto["kind"] == "grid"
assert proto["columns"]["realization_0"].dtype == np.int32
assert np.allclose(sim_q.probabilities.sum(axis=1), 1.0, atol=1e-12)
print(
    "protocol kind:",
    proto["kind"],
    "columns:",
    len(proto["columns"]),
    "dtype:",
    proto["columns"]["realization_0"].dtype,
)
print("probability table shape:", sim_q.probabilities.shape, "most_likely shape:", sim_q.most_likely.shape)
```

```text
protocol kind: grid columns: 20 dtype: int32
probability table shape: (30720, 3) most_likely shape: (30720,)
```

Full script: [`case_study_01.py`](case_study_01.py)
