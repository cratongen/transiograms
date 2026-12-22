# Counts, mixtures and model choice

Gaussian emissions fit continuous logs. Two other families cover the rest: a Poisson emission for
counts per sample (fractures or veinlets per metre), and a Gaussian mixture for a facies whose
readings have two or more modes. This page fits both on seeded synthetic holes with known
parameters, scores each hole, picks the number of states with AIC, BIC and ICL, and saves a model
to JSON.

```python
import math

import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"
```

## Poisson counts

A two-state generator: sound rock with 1.5 fractures per metre and fractured zones with 8. Five
holes of 300 one-metre samples each, all from seed 0.

```python
truth = tg.HiddenMarkovModel(
    [tg.Poisson([1.5]), tg.Poisson([8.0])],
    start=[0.7, 0.3],
    transition=[[0.95, 0.05], [0.10, 0.90]],
)
true_states, counts = truth.sample([300] * 5, seed=0)
print("first counts of hole 0:", counts[0][:12, 0].astype(int))
```

```text
first counts of hole 0: [ 8  8  2  7  8  8 15  8  9  9  7 11]
```

`emission="poisson"` fits one rate per state. `ordering="mean"` puts the sound state first.

```python
poisson = tg.HiddenMarkovModel(2, emission="poisson", n_init=3, seed=0, ordering="mean")
poisson.fit(counts)
print("rates:", [round(float(p.rate[0]), 2) for p in poisson.distributions])
print(poisson.transition.round(3))
decoded = poisson.predict(counts)
agree = np.mean(np.concatenate(decoded) == np.concatenate(true_states))
print(f"Viterbi agrees with the true states on {agree:.1%} of samples")
```

```text
rates: [1.46, 7.95]
[[0.946 0.054]
 [0.12  0.88 ]]
Viterbi agrees with the true states on 98.9% of samples
```

`score_samples` returns the log-likelihood of each hole; the holes are independent, so they sum
to `score`. A hole with a low value per sample fits the model worst.

```python
per_hole = poisson.score_samples(counts)
print("per hole:", per_hole.round(1))
print("per sample:", (per_hole / [len(c) for c in counts]).round(3))
print("sum matches score:", bool(abs(per_hole.sum() - poisson.score(counts)) < 1e-12))
```

```text
per hole: [-592.  -591.  -577.3 -643.4 -644.9]
per sample: [-1.973 -1.97  -1.924 -2.145 -2.15 ]
sum matches score: True
```

Theory check: `Poisson.log_density` equals the closed form `k log(rate) - rate - log(k!)`.

```python
rate = float(poisson.distributions[1].rate[0])
k = np.arange(15.0)
closed = np.array([v * math.log(rate) - rate - math.lgamma(v + 1) for v in k])
print(
    "largest gap below 1e-12:",
    bool(np.max(np.abs(poisson.distributions[1].log_density(k[:, None]) - closed)) < 1e-12),
)
```

```text
largest gap below 1e-12: True
```

## A bimodal facies

The second generator has a clean sand with one GR mode and a heterolithic facies whose readings
split between a sandy mode at 75 API and a shaly mode at 125 API. A single Gaussian per state
would put the heterolithic mean between the modes, where almost no readings fall. Every state in a
model shares one emission family, so the sand is a mixture with a single component.

```python
heterolithic = tg.GaussianMixture([0.5, 0.5], [[75.0], [125.0]], [64.0, 64.0], covariance_type="spherical")
generator = tg.HiddenMarkovModel(
    [tg.GaussianMixture([1.0], [[20.0]], [25.0], covariance_type="spherical"), heterolithic],
    start=[0.5, 0.5],
    transition=[[0.97, 0.03], [0.04, 0.96]],
)
mix_states, gr = generator.sample([400] * 4, seed=1)

mixture = tg.HiddenMarkovModel(
    2, emission="mixture", n_mix=2, covariance_type="spherical", n_init=3, seed=0, ordering="mean"
)
mixture.fit(gr)
for j, m in enumerate(mixture.distributions):
    print(
        f"state {j}: weights {m.weights.round(4)}, means {m.means.ravel().round(1)}, variances {np.array2string(m.covariances, precision=3)}"
    )
```

```text
state 0: weights [9.992e-01 8.000e-04], means [20.1 60.5], variances [2.338e+01 1.194e-03]
state 1: weights [0.475 0.525], means [ 75.1 124.6], variances [66.83  59.809]
```

The heterolithic state recovers both modes and their equal weights. The sand state needs one
component, so EM shrinks its spare one onto a single reading at 60.5 API, which
shows as the narrow spike in the figure below. `covariance_prior` keeps that variance above zero.

Theory check: `GaussianMixture.log_density` equals the log of the weighted sum of normal
densities, computed here by hand.

```python
x = np.linspace(0.0, 170.0, 9)
w, mu, var = heterolithic.weights, heterolithic.means.ravel(), heterolithic.covariances
by_hand = np.log(
    sum(w[i] * np.exp(-((x - mu[i]) ** 2) / (2 * var[i])) / np.sqrt(2 * np.pi * var[i]) for i in range(2))
)
print("largest gap below 1e-12:", bool(np.max(np.abs(heterolithic.log_density(x) - by_hand)) < 1e-12))
```

```text
largest gap below 1e-12: True
```

## How many states

Fit one to four states with two mixture components each and compare the criteria (lower is
better). ICL adds the entropy of the state paths to BIC, so it penalises states that overlap.

```python
rows = []
for n_states in range(1, 5):
    m = tg.HiddenMarkovModel(
        n_states, emission="mixture", n_mix=2, covariance_type="spherical", n_init=3, seed=0
    ).fit(gr)
    rows.append((n_states, m.aic(gr), m.bic(gr), m.icl(gr)))
    print(f"{n_states} states: AIC {rows[-1][1]:9.1f}  BIC {rows[-1][2]:9.1f}  ICL {rows[-1][3]:9.1f}")
best = {
    name: rows[int(np.argmin([r[i] for r in rows]))][0] for i, name in enumerate(["AIC", "BIC", "ICL"], 1)
}
print("lowest:", best)
```

```text
1 states: AIC   14333.2  BIC   14360.1  ICL   14360.1
2 states: AIC   11822.7  BIC   11892.6  ICL   11893.9
3 states: AIC   11833.8  BIC   11952.1  ICL   11954.4
4 states: AIC   11848.3  BIC   12025.8  ICL   12226.6
lowest: {'AIC': 2, 'BIC': 2, 'ICL': 2}
```

All three criteria pick two states, the number in the generator. The left panel overlays the
fitted emission of each state on the readings of its true state.

```python
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
grid = np.linspace(0.0, 170.0, 400)
flat = np.concatenate(gr).ravel()
labels = np.concatenate(mix_states)
for j, colour in enumerate([GRAY, ACCENT]):
    a.hist(flat[labels == j], bins=60, range=(0, 170), density=True, alpha=0.45, color=colour)
    a.plot(grid, np.exp(mixture.distributions[j].log_density(grid)), color=colour, lw=1.5)
a.set(xlabel="GR (API)", ylabel="density", title="Fitted emission per state")
n = [r[0] for r in rows]
for i, (name, colour) in enumerate([("AIC", GRAY), ("BIC", ACCENT), ("ICL", HIGHLIGHT)], 1):
    b.plot(n, [r[i] for r in rows], marker="o", label=name, color=colour)
b.set(xlabel="states", ylabel="criterion", title="Model choice", xticks=n)
b.legend()
fig.savefig("mixtures.png")
```

![mixtures](mixtures.png)

## Saving a model

`to_json` writes the fitted parameters; `from_json` rebuilds a model that compares equal and
scores the same data to the same value.

```python
text = poisson.to_json()
again = tg.HiddenMarkovModel.from_json(text)
print(
    len(text),
    "characters; equal:",
    again == poisson,
    "; score gap below 1e-12:",
    bool(abs(again.score(counts) - poisson.score(counts)) < 1e-12),
)
```

```text
823 characters; equal: True ; score gap below 1e-12: True
```

Full script: [`example_02_02.py`](example_02_02.py)
