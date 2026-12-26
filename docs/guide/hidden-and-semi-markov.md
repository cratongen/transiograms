# Hidden and semi-Markov models

Use hidden Markov models (HMMs) and hidden semi-Markov models (HSMMs) to segment continuous wireline logs or assay counts into geological states when core logging is missing or incomplete. Both models treat facies as a latent sequence and each reading as a draw from its state's emission distribution.

## Hidden Markov models

In a `HiddenMarkovModel`, each state lasts a geometric number of steps. Build a model by passing a state count `K` or an explicit list of emission distributions:

```python
import numpy as np
import transiograms as tg

logs = tg.datasets.electrofacies_logs(seed=0)
x = np.column_stack([logs["GR"], logs["RHOB"]])
hmm = tg.HiddenMarkovModel(3, covariance_type="diag", n_init=5, seed=0, direction="down", ordering="mean")
hmm.fit(x, holes=logs["HOLE_ID"])
states = hmm.predict(x, holes=logs["HOLE_ID"])
print(states.shape, hmm.converged)
```

```text
(6000,) True
```

Four emission families cover continuous logs, counts, and multimodal facies:

- `tg.Gaussian(mean, covariance, covariance_type=)` models unimodal continuous channels.
- `tg.GaussianMixture(weights, means, covariances)` models multimodal or heterolithic facies.
- `tg.Poisson(rate)` models count data such as fractures or veins per metre.
- `tg.Categorical(probabilities)` models discrete logged attributes.

Pass `start` and `transition` with explicit emission objects to construct a ready-to-score model without fitting. Set `frozen=True` on any emission object to hold its parameters fixed during Baum-Welch. Use `params` and `init_params` to control which model blocks EM updates or initializes.

Pass `sequences` either as a list of per-hole arrays (rows top-down) or as one stacked array with `holes=`. Outputs match the input container shape and row order. Mark missing channels with `NaN` so the emission marginalizes them out.

## Inference and semi-supervised clamping

Use these inference methods on both `HiddenMarkovModel` and `HiddenSemiMarkovModel`:

| Method | Output |
| --- | --- |
| `score`, `score_samples` | Total or per-hole log-likelihood |
| `predict(algorithm=)` | Decoded states per row using `"viterbi"`, `"map"`, or `"posterior_viterbi"` |
| `predict_proba` | Posterior state probabilities per row |
| `viterbi` | Most likely path and its log-probability per hole |
| `sample_posterior(n=, seed=)` | `n` state paths drawn from the exact posterior |
| `sample(lengths, seed=)` | Synthetic state and observation sequences |
| `aic`, `bic`, `icl` | Information criteria for model comparison |

Pass `labels` (integer state code per row, `-1` unknown) or `allowed` (boolean mask of shape `(rows, K)`) to clamp rows to logged core. Calling `fit` with `labels` runs semi-supervised Baum-Welch.

## Hidden semi-Markov models

An HMM always assigns highest probability to a one-step bed because its sojourn distribution is geometric. When beds have a characteristic thickness away from one sample, use `tg.HiddenSemiMarkovModel` with an explicit duration law:

| Duration law | Parameters | Mean duration (steps) |
| --- | --- | --- |
| `tg.Geometric(p)` | `0 < p <= 1` | `1 / p` |
| `tg.ShiftedPoisson(rate)` | `rate >= 0` | `1 + rate` |
| `tg.NegativeBinomial(r, p)` | `r > 0`, `0 < p <= 1` | `1 + r (1 - p) / p` |
| `tg.EmpiricalDuration(pmf)` | Weights on `1..len(pmf)` | Weighted mean |

Fit a negative binomial HSMM to multi-well logs and inspect its duration means and truncation mass:

```python
import numpy as np
import transiograms as tg

d = tg.datasets.electrofacies_logs(seed=0)
holes = [d["HOLE_ID"] == h for h in np.unique(d["HOLE_ID"])]
sequences = [np.column_stack([d["GR"][m], d["RHOB"][m]]) for m in holes]
hsmm = tg.HiddenSemiMarkovModel(3, duration="negative_binomial", max_duration=150, n_init=3, seed=0)
hsmm.fit(sequences)
means = [law.mean(150) for law in hsmm.durations]
order = np.argsort(means)
print("mean thickness (samples):", [round(means[i], 1) for i in order])
print("truncated mass:", np.array2string(hsmm.truncated_mass[order], precision=1))
```

```text
mean thickness (samples): [16.3, 20.4, 21.8]
truncated mass: [1.5e-04 4.9e-04 3.4e-05]
```

An HSMM transition matrix has a zero diagonal because a state changes once its duration expires. The first and last segments of each hole are right-censored. Setting `max_duration=None` uses the longest sequence length `T`, making forward-backward runtime scale as `T * K * D` with `D = T` (memory stays `O(T * K)`). On long logs, set `max_duration` to several times your thickest expected bed and check `truncated_mass`. On these 300-sample logs, `max_duration=150` leaves at most `5e-4` truncated mass, whereas `max_duration=40` cuts off `0.2` to `1.0` of the tail.

You can convert any fitted HMM into an exact equivalent geometric HSMM with `HiddenSemiMarkovModel.from_hmm(hmm, max_duration=)`. In `params`, use `s` (start), `t` (transition), `e` (emission), and `d` (duration).

## Select the number of states

Call `tg.select_states(sequences, states=range(1, 7), model="hmm")` (or `model="hsmm"`) to compare state counts by AIC, BIC, ICL, and cross-validated log-likelihood. Set `cv_folds=None` for leave-one-hole-out cross-validation, `0` to skip cross-validation, or an integer `k` for `k` seeded folds. Dense wireline logs are strongly autocorrelated, so BIC can over-select states; inspect `cv_per_step` alongside BIC. Plot the results with `tg.plot.selection(table)`.

## Verification guarantees

On short 4-state, 8-step sequences, the test suite checks Viterbi paths, forward log-likelihoods, posteriors, and path entropies against exhaustive enumeration in `tg.checks.brute_force_hmm` and `tg.checks.brute_force_hsmm` within `1e-12`. The suite also checks that EM never decreases its objective, that `from_hmm` reproduces HMM log-likelihoods within `1e-10`, and that `select_states` recovers `K = 3` on `electrofacies_logs(seed=0)`.

Continue to the [electrofacies HMM example](../examples/02-electrofacies-hmm/README.md), the [semi-Markov example](../examples/03-semi-markov/README.md), or the [well-log electrofacies case study](../case-studies/02-electrofacies-mcrf/README.md).
