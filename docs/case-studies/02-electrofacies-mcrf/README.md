# Well-log electrofacies segmentation and MCRF prediction

Run an end-to-end subsurface characterization workflow from raw wireline logs to 3D categorical
grids. Select the number of electrofacies across 20 exploration wells (`GR` and `RHOB` at 0.1 m
spacing), compare semi-supervised HMM and negative-binomial HSMM segmentation under partial core
control, composite the decoded logs to 1 m intervals, build a 3D transition model, and benchmark
MCP, MCRF (`"sectors"` vs `4` nearest neighbours), and T-PROGS on the 3D grid.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"

logs = tg.datasets.electrofacies_logs(seed=0)
names = tg.Categories(["clean sand", "silty sand", "shale"], colors=["#e69f00", "#56b4e9", "#8c8c8c"])
x = np.column_stack([logs["GR"], logs["RHOB"]])
well_ids = np.unique(logs["HOLE_ID"])
print(f"{len(well_ids)} wells, {len(x)} wireline samples (0.1 m spacing, 30 m per well)")
```

```text
20 wells, 6000 wireline samples (0.1 m spacing, 30 m per well)
```

## Stage 1: select the number of electrofacies

Fit candidate models from `K = 1` to `K = 5` using `tg.select_states` with 5-fold well-level
cross-validation. Dense wireline logs have strong autocorrelation, so check held-out
log-likelihood per step alongside BIC.

```python
sel = tg.select_states(
    x, holes=logs["HOLE_ID"], states=range(1, 6), n_init=3, cv_folds=5, seed=0, direction="down"
)
for k, bic, cv in zip(sel["states"], sel["bic"], sel["cv_per_step"]):
    print(f"K = {k}: BIC = {bic:9.1f}, 5-fold CV log-likelihood/step = {cv:.3f}")
best_k = int(sel["states"][np.argmin(sel["bic"])])
assert best_k == 3
print("selected K by BIC:", best_k)
```

```text
K = 1: BIC =   54662.4, 5-fold CV log-likelihood/step = -4.554
K = 2: BIC =   46989.0, 5-fold CV log-likelihood/step = -3.712
K = 3: BIC =   34602.6, 5-fold CV log-likelihood/step = -2.873
K = 4: BIC =   34691.0, 5-fold CV log-likelihood/step = -2.874
K = 5: BIC =   34795.8, 5-fold CV log-likelihood/step = -2.876
selected K by BIC: 3
```

## Stage 2: semi-supervised HMM and HSMM segmentation

Treat four wells (`W01` to `W04`) as partially cored over two logged intervals (`6..10 m` and
`18..22 m`) and leave the remaining 16 wells uncored. Fit a semi-supervised `HiddenMarkovModel`
and a negative-binomial `HiddenSemiMarkovModel`, then evaluate accuracy on the uncored samples.

```python
# Order ground-truth labels by ascending mean GR so codes match `ordering="mean"`.
true_gr = [logs["GR"][logs["STATE"] == s].mean() for s in range(3)]
rank = np.argsort(true_gr)
inv_rank = np.empty(3, dtype=np.int64)
inv_rank[rank] = np.arange(3)
truth_ordered = inv_rank[logs["STATE"]]

cored_wells = np.isin(logs["HOLE_ID"], ["W01", "W02", "W03", "W04"])
cored_depth = ((logs["DEPTH"] >= 6.0) & (logs["DEPTH"] <= 10.0)) | (
    (logs["DEPTH"] >= 18.0) & (logs["DEPTH"] <= 22.0)
)
cored_mask = cored_wells & cored_depth
labels = np.where(cored_mask, truth_ordered, -1)
print(f"cored samples: {int(cored_mask.sum())} ({cored_mask.mean():.1%} of total)")

hmm = tg.HiddenMarkovModel(
    3, covariance_type="diag", n_init=5, seed=0, direction="down", ordering="mean"
).fit(x, holes=logs["HOLE_ID"], labels=labels)
hmm_states = hmm.predict(x, holes=logs["HOLE_ID"], labels=labels)

hsmm = tg.HiddenSemiMarkovModel(
    3,
    duration="negative_binomial",
    max_duration=120,
    covariance_type="diag",
    n_init=3,
    seed=0,
    direction="down",
    ordering="mean",
).fit(x, holes=logs["HOLE_ID"], labels=labels)
hsmm_states = hsmm.predict(x, holes=logs["HOLE_ID"], labels=labels)

uncored = ~cored_mask
hmm_acc = np.mean(hmm_states[uncored] == truth_ordered[uncored])
hsmm_acc = np.mean(hsmm_states[uncored] == truth_ordered[uncored])
assert bool(np.all(hmm_states[cored_mask] == truth_ordered[cored_mask]))
assert bool(np.all(hsmm_states[cored_mask] == truth_ordered[cored_mask]))
assert hmm_acc > 0.95 and hsmm_acc > 0.95
print(f"HMM:  uncored accuracy = {hmm_acc:.2%}, BIC = {hmm.bic(x, holes=logs['HOLE_ID']):.1f}")
print(
    f"HSMM: uncored accuracy = {hsmm_acc:.2%}, BIC = {hsmm.bic(x, holes=logs['HOLE_ID']):.1f}, "
    f"max truncated mass = {hsmm.truncated_mass.max():.2e}"
)
```

```text
cored samples: 320 (5.3% of total)
HMM:  uncored accuracy = 100.00%, BIC = 34602.6
HSMM: uncored accuracy = 100.00%, BIC = 34611.8, max truncated mass = 2.16e-03
```

Inspect uncertainty on an uncored well (`W10`) using posterior sampling, and plot state selection
curves alongside the `W10` strip log and posterior bands.

```python
w10 = logs["HOLE_ID"] == "W10"
post_w10 = hmm.predict_proba(x[w10])
draws_w10 = hmm.sample_posterior(x[w10], n=200, seed=4)
uncertain_rows = int(np.sum(draws_w10.min(axis=0) != draws_w10.max(axis=0)))
print(f"uncored well W10: {uncertain_rows} of {int(w10.sum())} rows vary across 200 posterior draws")

fig = plt.figure(figsize=(12.2, 5.2), layout="constrained")
gs = fig.add_gridspec(1, 5, width_ratios=[1.8, 1.8, 1.1, 0.55, 0.95])
ax_sel = fig.add_subplot(gs[0])
tg.plot.selection(sel, ax=ax_sel)
ax_sel.set_title("State criteria")

ax_cv = fig.add_subplot(gs[1])
ax_cv.plot(sel["states"], sel["cv_per_step"], marker="o", color=ACCENT)
ax_cv.set(xlabel="states", ylabel="CV log-likelihood / step", title="5-fold CV")

ax_gr = fig.add_subplot(gs[2])
ax_gr.plot(logs["GR"][w10], logs["DEPTH"][w10], color=GRAY, lw=0.8)
ax_gr.set(xlabel="GR (API)", ylabel="depth (m)", title="W10 GR")
ax_gr.invert_yaxis()

ax_s = fig.add_subplot(gs[3], sharey=ax_gr)
ax_p = fig.add_subplot(gs[4], sharey=ax_gr)
tg.plot.strip_log(
    hmm_states[w10], depth=logs["DEPTH"][w10], posterior=post_w10, categories=names, ax=[ax_s, ax_p]
)
ax_s.set_title("HMM")
fig.savefig("segmentation_audit.png")
```

```text
uncored well W10: 5 of 300 rows vary across 200 posterior draws
```

![segmentation_audit](segmentation_audit.png)

## Stage 3: composite decoded electrofacies and build a 3D transition model

Place the 20 wells on a 5 x 4 drill pattern covering a `240 m x 240 m x 30 m` grid (`10 x 10 x 1 m`
cells). Composite each well's 0.1 m decoded HMM electrofacies to 1 m intervals by majority code,
fit the vertical Markov transiogram, and assemble a 3D `TransitionModel`.

```python
grid = tg.Grid((0.0, 0.0, 0.0), (10.0, 10.0, 1.0), (24, 24, 30))
cx_grid, cy_grid = np.meshgrid(np.linspace(25.0, 215.0, 5), np.linspace(35.0, 205.0, 4))
collars_x, collars_y = cx_grid.ravel(), cy_grid.ravel()

comp_holes, comp_from, comp_to, comp_x, comp_y, comp_z, comp_code = [], [], [], [], [], [], []
for idx, wid in enumerate(well_ids):
    m = logs["HOLE_ID"] == wid
    s_well = hmm_states[m].reshape(30, 10)
    maj = np.array([np.bincount(row, minlength=3).argmax() for row in s_well], dtype=np.int64)
    z_top = np.arange(30, dtype=float)
    comp_holes.append(np.full(30, wid))
    comp_from.append(z_top)
    comp_to.append(z_top + 1.0)
    comp_x.append(np.full(30, collars_x[idx]))
    comp_y.append(np.full(30, collars_y[idx]))
    comp_z.append(30.0 - (z_top + 0.5))
    comp_code.append(maj)

composites = {
    "HOLE_ID": np.concatenate(comp_holes),
    "FROM": np.concatenate(comp_from),
    "TO": np.concatenate(comp_to),
    "X": np.concatenate(comp_x),
    "Y": np.concatenate(comp_y),
    "Z": np.concatenate(comp_z),
    "FACIES": np.concatenate(comp_code),
}
p_comp = np.bincount(composites["FACIES"], minlength=3) / len(composites["FACIES"])
exp_z = tg.downhole_transiogram(
    "FACIES", holes="HOLE_ID", from_="FROM", to="TO", lags=np.arange(1.0, 10.0), data=composites
)
vert = tg.TransiogramModel.fit_markov(exp_z, proportions=p_comp)
model = tg.TransitionModel(p_comp, 0.08 * vert.rates, 0.08 * vert.rates, vert.rates)
print("composite proportions:", p_comp.round(3))
print("vertical mean lengths (m):", (-1 / np.diag(vert.rates)).round(2))
print("max downhole residual:", round(float(np.nanmax(np.abs(vert.residuals(exp_z)))), 4))
```

```text
composite proportions: [0.393 0.368 0.238]
vertical mean lengths (m): [1.95 1.98 1.71]
max downhole residual: 0.0639
```

## Stage 4: MCP prediction and MCRF versus T-PROGS spatial benchmark

Run `mcp_predict` for direct conditional probability maps, then simulate 10 realizations each with
MCRF (`neighbours="sectors"`), MCRF (`neighbours=4`), and T-PROGS (`quench=True`). Compare hard
data honouring, proportion drift, and transiogram reproduction with `tg.fit_quality`.

```python
xyz = np.column_stack([composites["X"], composites["Y"], composites["Z"]])
hard_codes = composites["FACIES"]
cells, snapped = grid.snap(xyz, hard_codes)

mcp = tg.mcp_predict(model, grid, xyz, hard_codes)
assert np.allclose(mcp.probabilities.sum(axis=1), 1.0, atol=1e-12)
assert bool(np.all(mcp.probabilities[cells, snapped] == 1.0))

mcrf_sec = tg.mcrf_simulate(model, grid, xyz, hard_codes, n=10, seed=0, neighbours="sectors")
mcrf_4 = tg.mcrf_simulate(model, grid, xyz, hard_codes, n=10, seed=0, neighbours=4)
tprogs = tg.tprogs_simulate(model, grid, xyz, hard_codes, n=10, seed=0)

results = [("MCRF sectors", mcrf_sec), ("MCRF 4-nn", mcrf_4), ("T-PROGS", tprogs)]
print(f"{'Method':<14} {'Prop err':>9} {'Trans err':>10} {'Max SE':>8}  Ensemble proportions")
for label, sim in results:
    assert bool(np.all(sim.realizations[:, cells] == snapped))
    fq = tg.fit_quality(model, grid, sim)
    print(
        f"{label:<14} {fq.proportion_error:9.4f} {fq.transiogram_error:10.4f} "
        f"{fq.max_standard_errors:8.1f}  {fq.mean_proportions.round(3)}"
    )
print(f"{'Target':<14} {'':>9} {'':>10} {'':>8}  {p_comp.round(3)}")
```

```text
Method          Prop err  Trans err   Max SE  Ensemble proportions
MCRF sectors      0.0464     0.1770     19.7  [0.357 0.358 0.285]
MCRF 4-nn         0.0198     0.0890     33.4  [0.376 0.366 0.258]
T-PROGS           0.0010     0.0211      9.9  [0.393 0.368 0.239]
Target                                        [0.393 0.368 0.238]
```

Plot vertical cross-sections (`y = 115 m`) from MCP, MCRF (`4` neighbours), and T-PROGS alongside
the ensemble proportion comparison across all three simulation methods.

```python
fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), layout="constrained")
tg.plot.grid_slice(mcp.most_likely, grid, axis="y", index=11, categories=names, ax=axes[0, 0])
axes[0, 0].set_title("MCP most likely, y = 115 m")

tg.plot.grid_slice(mcrf_4.realizations[0], grid, axis="y", index=11, categories=names, ax=axes[0, 1])
axes[0, 1].set_title("MCRF (4 neighbours) realization 1")

tg.plot.grid_slice(tprogs.realizations[0], grid, axis="y", index=11, categories=names, ax=axes[1, 0])
axes[1, 0].set_title("T-PROGS realization 1")

w = 0.25
idx_c = np.arange(3)
axes[1, 1].bar(idx_c - w, mcrf_sec.proportions.mean(axis=0), w, color=GRAY, label="MCRF sectors")
axes[1, 1].bar(idx_c, mcrf_4.proportions.mean(axis=0), w, color=HIGHLIGHT, label="MCRF 4-nn")
axes[1, 1].bar(idx_c + w, tprogs.proportions.mean(axis=0), w, color=ACCENT, label="T-PROGS")
axes[1, 1].scatter(idx_c, p_comp, color="black", zorder=3, label="target")
axes[1, 1].set_xticks(idx_c, names.names)
axes[1, 1].set(ylabel="volume proportion", title="Ensemble proportion fidelity")
axes[1, 1].legend(fontsize=8)
fig.savefig("spatial_comparison.png")
```

![spatial_comparison](spatial_comparison.png)

Full script: [`case_study_02.py`](case_study_02.py)
