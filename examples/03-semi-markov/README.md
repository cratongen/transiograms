# Semi-Markov durations and state selection

Fit a hidden semi-Markov model (HSMM) when beds have a characteristic thickness away from one
sample. Compare duration families with AIC, BIC, and ICL, verify `from_hmm` and `brute_force_hsmm`
equivalence, and select the number of states with leave-one-hole-out cross-validation.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"

truth = tg.HiddenSemiMarkovModel(
    [tg.Gaussian([m], 1.0) for m in (0.0, 2.5, 5.0)],
    [tg.NegativeBinomial(6.0, 0.4), tg.NegativeBinomial(4.0, 0.5), tg.ShiftedPoisson(3.0)],
    start=[0.4, 0.3, 0.3],
    transition=[[0.0, 0.6, 0.4], [0.5, 0.0, 0.5], [0.7, 0.3, 0.0]],
    max_duration=40,
    direction="down",
)
_, obs = truth.sample([400] * 8, seed=0)
```

## Recover peaked bed-thickness distributions

Fit both an HMM (geometric durations) and an HSMM (negative binomial durations) to the same eight
logs. Check that `HiddenSemiMarkovModel.from_hmm` reproduces the HMM log-likelihood and Viterbi
paths.

```python
hmm = tg.HiddenMarkovModel(3, n_init=3, seed=0, direction="down", ordering="mean").fit(obs)
hsmm = tg.HiddenSemiMarkovModel(
    3, duration="negative_binomial", max_duration=40, n_init=3, seed=0, direction="down", ordering="mean"
).fit(obs)
print(f"log-likelihood: HMM {hmm.score(obs):.1f}, HSMM {hsmm.score(obs):.1f}")
print(f"BIC:            HMM {hmm.bic(obs):.1f}, HSMM {hsmm.bic(obs):.1f}")

same = tg.HiddenSemiMarkovModel.from_hmm(hmm, max_duration=400)
assert abs(same.score(obs) - hmm.score(obs)) < 1e-10
assert all(np.array_equal(a, b) for a, b in zip(same.predict(obs), hmm.predict(obs)))
print("from_hmm matches HMM log-likelihood and Viterbi:", True)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained", sharey=True)
u = np.arange(1, 41)
for j, ax in enumerate(axes):
    ax.bar(u, truth.durations[j].pmf(40), color=GRAY, label="true")
    ax.plot(u, hsmm.durations[j].pmf(40), color=ACCENT, marker="o", ms=3, label="HSMM")
    a = hmm.transition[j, j]
    ax.plot(u, (1 - a) * a ** (u - 1), color=HIGHLIGHT, label="HMM (geometric)")
    ax.set(xlabel="thickness (steps)", title=f"state {j}", xlim=(0, 30))
axes[0].set_ylabel("probability")
axes[0].legend()
fig.savefig("durations.png")
```

```text
log-likelihood: HMM -5919.0, HSMM -5848.4
BIC:            HMM 11951.0, HSMM 11833.9
from_hmm matches HMM log-likelihood and Viterbi: True
```

![durations](durations.png)

## Compare duration families and run the brute-force check

Fit all four duration families (`geometric`, `poisson`, `negative_binomial`, `empirical`) on a
two-state dataset mixing geometric and empirical durations, then verify exact forward-backward
and Viterbi agreement with `tg.checks.brute_force_hsmm` on an 8-step slice.

```python
mix_truth = tg.HiddenSemiMarkovModel(
    [tg.Gaussian([0.0], 1.0), tg.Gaussian([3.0], 1.0)],
    [tg.Geometric(0.25), tg.EmpiricalDuration([0.0, 0.1, 0.2, 0.4, 0.2, 0.1])],
    start=[0.5, 0.5],
    transition=[[0.0, 1.0], [1.0, 0.0]],
    max_duration=[30, 6],
    direction="down",
)
_, mix_obs = mix_truth.sample([300] * 6, seed=1)
for family in ("geometric", "poisson", "negative_binomial", "empirical"):
    m = tg.HiddenSemiMarkovModel(
        2, duration=family, max_duration=30, seed=0, direction="down", ordering="mean"
    ).fit(mix_obs)
    assert np.isclose(m.score_samples(mix_obs).sum(), m.score(mix_obs))
    print(
        f"{family:>17}: log L {m.score(mix_obs):8.1f}  BIC {m.bic(mix_obs):8.1f}  ICL {m.icl(mix_obs):8.1f}"
    )

x_short = mix_obs[0][:8]
pmfs = [law.pmf(int(dmax)) for law, dmax in zip(mix_truth.durations, mix_truth.max_duration)]
with np.errstate(divide="ignore"):
    log_d = [np.log(p) for p in pmfs]
    log_surv = [np.log(np.cumsum(p[::-1])[::-1]) for p in pmfs]
log_b = np.column_stack([g.log_density(x_short) for g in mix_truth.distributions])
lnl, best_p, _, gamma, _ = tg.checks.brute_force_hsmm(
    mix_truth.start, mix_truth.transition, log_d, log_surv, log_b
)
vpath, _ = mix_truth.viterbi(x_short)
assert abs(mix_truth.score(x_short) - lnl) < 1e-12
assert np.array_equal(vpath, best_p)
assert np.abs(mix_truth.predict_proba(x_short) - gamma).max() < 1e-12
print("brute-force HSMM check passed within 1e-12:", True)
```

```text
        geometric: log L  -3402.5  BIC   6857.5  ICL   7338.5
          poisson: log L  -3377.5  BIC   6807.5  ICL   7235.2
negative_binomial: log L  -3328.3  BIC   6724.0  ICL   7102.8
        empirical: log L  -3303.8  BIC   7079.8  ICL   7375.7
brute-force HSMM check passed within 1e-12: True
```

## Select the number of states with cross-validation

Evaluate `K = 1..6` on `electrofacies_logs` using AIC, BIC, ICL, and leave-one-hole-out
log-likelihood per step.

```python
logs = tg.datasets.electrofacies_logs(seed=0)
x = np.column_stack([logs["GR"], logs["RHOB"]])
table = tg.select_states(x, holes=logs["HOLE_ID"], states=range(1, 7), n_init=5, seed=0, direction="down")
for k, bic, cv in zip(table["states"], table["bic"], table["cv_per_step"]):
    print(f"K = {k}: BIC {bic:9.1f}, held-out log-likelihood per step {cv:.3f}")
assert int(table["states"][np.argmin(table["bic"])]) == 3

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
tg.plot.selection(table, ax=a)
b.plot(table["states"], table["cv_per_step"], marker="o", color=ACCENT)
b.set(xlabel="number of states", ylabel="held-out log-likelihood per step", title="Leave one hole out")
fig.savefig("selection.png")
```

```text
K = 1: BIC   54662.4, held-out log-likelihood per step -4.558
K = 2: BIC   44542.5, held-out log-likelihood per step -3.725
K = 3: BIC   34602.6, held-out log-likelihood per step -2.872
K = 4: BIC   34691.0, held-out log-likelihood per step -2.875
K = 5: BIC   34795.8, held-out log-likelihood per step -2.876
K = 6: BIC   34919.0, held-out log-likelihood per step -2.877
```

![selection](selection.png)

Full script: [`example_03.py`](example_03.py)
