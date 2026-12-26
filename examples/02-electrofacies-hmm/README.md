# Electrofacies HMM

Segment 20 wireline logs of gamma ray (GR) and bulk density (RHOB) into three electrofacies with
a Gaussian hidden Markov model. Clamp a logged core interval, sample posterior paths, verify
inference against brute-force enumeration, and fit Poisson and Gaussian mixture emissions.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"

logs = tg.datasets.electrofacies_logs(seed=0)
x = np.column_stack([logs["GR"], logs["RHOB"]])
print(x.shape, "rows across", len(np.unique(logs["HOLE_ID"])), "wells")
```

```text
(6000, 2) rows across 20 wells
```

## Fit a Gaussian HMM and decode facies

Fit three diagonal-covariance Gaussian states with five seeded restarts. Setting `ordering="mean"`
orders states by rising mean GR, and `direction="down"` reads rows top-down.

```python
hmm = tg.HiddenMarkovModel(3, covariance_type="diag", n_init=5, seed=0, direction="down", ordering="mean")
hmm.fit(x, holes=logs["HOLE_ID"])
print("converged:", hmm.converged, "in", hmm.n_iter, "iterations")
print(hmm.transition.round(3))
for j, dist in enumerate(hmm.distributions):
    print(f"state {j}: GR {dist.mean[0]:6.1f}, RHOB {dist.mean[1]:.3f}")

states = hmm.predict(x, holes=logs["HOLE_ID"])
confusion = np.zeros((3, 3), int)
np.add.at(confusion, (logs["STATE"], states), 1)
agreement = confusion.max(axis=1).sum() / confusion.sum()
print(f"agreement with true states after relabelling: {agreement:.1%}")
assert agreement > 0.95
```

```text
converged: True in 2 iterations
[[0.953 0.031 0.017]
 [0.021 0.951 0.027]
 [0.032 0.026 0.942]]
state 0: GR   40.0, RHOB 2.651
state 1: GR   99.7, RHOB 2.450
state 2: GR  159.7, RHOB 2.652
agreement with true states after relabelling: 100.0%
```

Plot the monotone Baum-Welch objective alongside well `W01`, its Viterbi column, and posterior
state probabilities.

```python
well = logs["HOLE_ID"] == "W01"
posterior = hmm.predict_proba(x[well])
fig = plt.figure(figsize=(10, 5.6), layout="constrained")
grid = fig.add_gridspec(1, 4, width_ratios=[2.2, 1.2, 0.6, 1.0])
a = fig.add_subplot(grid[0])
a.plot(hmm.history, marker="o", ms=3, color=ACCENT)
a.set(xlabel="EM iteration", ylabel="objective", title="Baum-Welch")
b = fig.add_subplot(grid[1])
b.plot(logs["GR"][well], logs["DEPTH"][well], color=GRAY, lw=0.8)
b.set(xlabel="GR (API)", ylabel="depth (m)", title="W01")
b.invert_yaxis()
c, p = fig.add_subplot(grid[2], sharey=b), fig.add_subplot(grid[3], sharey=b)
tg.plot.strip_log(states[well], depth=logs["DEPTH"][well], posterior=posterior, ax=[c, p])
c.set_title("Viterbi")
fig.savefig("segmentation.png")
```

![segmentation](segmentation.png)

## Clamp logged core and run the brute-force check

Pass `labels` (`-1` for unknown rows) to fix a logged core interval between 10 and 12 m. Then
compare Viterbi and the forward log-likelihood on an 8-step window against exhaustive search over
all `3^8` state paths.

```python
labels = np.full(well.sum(), -1)
core = (logs["DEPTH"][well] > 10.0) & (logs["DEPTH"][well] < 12.0)
labels[core] = 2
clamped = hmm.predict(x[well], labels=labels)
draws = hmm.sample_posterior(x[well], n=200, seed=1, labels=labels)
assert bool(np.all(clamped[core] == 2))
print(
    "core rows clamped to state 2:",
    True,
    "uncertain rows:",
    int(np.sum(draws.min(axis=0) != draws.max(axis=0))),
)

short = x[:8]
log_b = np.column_stack([dist.log_density(short) for dist in hmm.distributions])
ll, best_path, best_lp, _, _ = tg.checks.brute_force_hmm(hmm.start, hmm.transition, log_b)
vpath, vlp = hmm.viterbi(short)
assert np.array_equal(vpath, best_path)
assert abs(vlp[0] - best_lp) < 1e-12
assert abs(hmm.score(short) - ll) < 1e-12
print("brute-force Viterbi and log-likelihood match within 1e-12:", True)
```

```text
core rows clamped to state 2: True uncertain rows: 1
brute-force Viterbi and log-likelihood match within 1e-12: True
```

## Poisson counts, Gaussian mixtures, and JSON round-trip

Use `emission="poisson"` for fracture counts per metre and `emission="mixture"` for bimodal
heterolithic facies. Serialize any fitted model to JSON with `to_json` and `from_json`.

```python
count_truth = tg.HiddenMarkovModel(
    [tg.Poisson([1.5]), tg.Poisson([8.0])],
    start=[0.7, 0.3],
    transition=[[0.95, 0.05], [0.10, 0.90]],
)
true_c, counts = count_truth.sample([300] * 5, seed=0)
poisson = tg.HiddenMarkovModel(2, emission="poisson", n_init=3, seed=0, ordering="mean").fit(counts)
c_agree = np.mean(np.concatenate(poisson.predict(counts)) == np.concatenate(true_c))
print(
    "Poisson rates:", [round(float(p.rate[0]), 2) for p in poisson.distributions], f"agreement: {c_agree:.1%}"
)
assert abs(poisson.score_samples(counts).sum() - poisson.score(counts)) < 1e-12
assert tg.HiddenMarkovModel.from_json(poisson.to_json()) == poisson

heterolithic = tg.GaussianMixture([0.5, 0.5], [[75.0], [125.0]], [64.0, 64.0], covariance_type="spherical")
mix_truth = tg.HiddenMarkovModel(
    [tg.GaussianMixture([1.0], [[20.0]], [25.0], covariance_type="spherical"), heterolithic],
    start=[0.5, 0.5],
    transition=[[0.97, 0.03], [0.04, 0.96]],
)
mix_states, gr = mix_truth.sample([400] * 4, seed=1)
mixture = tg.HiddenMarkovModel(
    2, emission="mixture", n_mix=2, covariance_type="spherical", n_init=3, seed=0, ordering="mean"
).fit(gr)
for j, m in enumerate(mixture.distributions):
    print(f"mixture state {j}: weights {m.weights.round(3)}, means {m.means.ravel().round(1)}")

fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
grid_x = np.linspace(0.0, 170.0, 400)
flat = np.concatenate(gr).ravel()
flat_s = np.concatenate(mix_states)
for j, colour in enumerate([GRAY, ACCENT]):
    ax.hist(flat[flat_s == j], bins=60, range=(0, 170), density=True, alpha=0.45, color=colour)
    ax.plot(grid_x, np.exp(mixture.distributions[j].log_density(grid_x)), color=colour, lw=1.5)
ax.set(xlabel="GR (API)", ylabel="density", title="Fitted Gaussian mixture emissions")
fig.savefig("mixtures.png")
```

```text
Poisson rates: [1.46, 7.95] agreement: 98.9%
mixture state 0: weights [0.999 0.001], means [20.1 60.5]
mixture state 1: weights [0.475 0.525], means [ 75.1 124.6]
```

![mixtures](mixtures.png)

Full script: [`example_02.py`](example_02.py)
