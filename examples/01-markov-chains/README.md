# Markov chains and bridges

Fit embedded and fixed-step Markov chains to 12 drillholes of fining-upward sand, silt, and clay
cycles. Test random stacking, Markov order, and exponential bed thicknesses, then draw conditioned
simulations and verify bridge marginals against the closed form.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg
from matplotlib.colors import ListedColormap

ACCENT, GRAY, HIGHLIGHT = "#0072b2", "#8c8c8c", "#d55e00"

d = tg.datasets.varved_sequence(seed=0)
names = tg.Categories(d["names"], colors=["#e69f00", "#56b4e9", "#0072b2"])
truth = tg.MarkovChain.from_json(d["generator"])
print(f"{len(np.unique(d['HOLE_ID']))} holes, {len(d['CODE'])} beds")
```

```text
12 holes, 448 beds
```

## Embedded chain and independence test

Supply interval rows top-down by depth. The default `direction="up"` reads each hole from its
base (older to younger), so a transition from sand to silt means silt overlies sand.

```python
chain = tg.MarkovChain("embedded").fit("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)
print(chain.transition_matrix.round(3))
print("mean thickness (m):", chain.mean_lengths.round(2), "true:", truth.mean_lengths)
print("volume proportions:", chain.proportions.round(3))

test = chain.independence_test()
print(f"quasi-independence: G = {test.statistic:.1f}, df = {test.df}, p = {test.p_value:.1e}")
print("difference matrix:")
print(chain.difference_matrix().round(3))
entropy = chain.entropy()
print("post-entropy (bits):", entropy.post.round(3))

nu, length = chain.bed_frequencies, chain.mean_lengths
assert np.allclose(chain.transition_matrix.sum(axis=1), 1.0, atol=1e-12)
assert np.abs(chain.proportions - nu * length / np.sum(nu * length)).max() < 1e-12
```

```text
[[0.    0.828 0.172]
 [0.121 0.    0.879]
 [0.84  0.16  0.   ]]
mean thickness (m): [1.2  0.83 0.46] true: [1.2 0.8 0.5]
volume proportions: [0.478 0.331 0.191]
quasi-independence: G = 234.9, df = 1, p = 5.1e-53
difference matrix:
[[ 0.     0.35  -0.35 ]
 [-0.36   0.     0.36 ]
 [ 0.338 -0.338  0.   ]]
post-entropy (bits): [0.663 0.531 0.634]
```

Compare the fitted and true embedded matrices and check continuous-lag transition probabilities
from sand against the exact generator.

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
tg.plot.transition_matrix(chain, categories=names, ax=axes[0])
axes[0].set_title("Fitted embedded matrix")
tg.plot.transition_matrix(truth, categories=names, ax=axes[1])
axes[1].set_title("True embedded matrix")
h = np.linspace(0, 6, 120)
fitted, exact = chain.transition_at(h), truth.transition_at(h)
for j, color in enumerate(names.colors):
    axes[2].plot(h, fitted[:, 0, j], color=color, label=f"to {names.names[j]}")
    axes[2].plot(h, exact[:, 0, j], color=color, ls="--")
axes[2].axhline(chain.proportions[0], color=GRAY, lw=0.8)
axes[2].set(xlabel="lag (m)", ylabel="P(h)", title="From sand: fitted (solid), true (dashed)")
axes[2].legend()
fig.savefig("matrices.png")
```

![matrices](matrices.png)

## Fixed-step order test and sojourn checks

Resample the holes at 0.1 m spacing to fit a fixed-step chain, compare candidate Markov orders
on the same transitions, and test whether bed thicknesses follow an exponential law.

```python
step = 0.1
depth, holes, codes = [], [], []
for hole in np.unique(d["HOLE_ID"]):
    at = d["HOLE_ID"] == hole
    z = np.arange(step / 2, d["TO"][at][-1], step)
    idx = np.searchsorted(d["TO"][at], z, side="right")
    depth.append(z)
    holes.append(np.full(z.size, hole))
    codes.append(d["CODE"][at][idx])
log = {"HOLE_ID": np.concatenate(holes), "DEPTH": np.concatenate(depth), "CODE": np.concatenate(codes)}

fixed = tg.MarkovChain("fixed").fit("CODE", holes="HOLE_ID", depth="DEPTH", data=log)
order_t = tg.order_test("CODE", order=2, holes="HOLE_ID", depth="DEPTH", data=log)
table = tg.select_order("CODE", max_order=3, holes="HOLE_ID", depth="DEPTH", data=log)
print(f"step {fixed.step:.2f} m, order 2 vs 1: G = {order_t.statistic:.1f}, p = {order_t.p_value:.2f}")
print("BIC by order:", table["bic"].round(0), "best order:", table["order"][np.argmin(table["bic"])])

soj = tg.sojourn("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained", sharey=True)
for code, ax in enumerate(axes):
    tg.plot.sojourn(soj, code, ax=ax, color=names.colors[code])
    ks = soj.exponential_test(code, n_bootstrap=199, seed=0)
    ax.set_title(f"{names.names[code]}: KS p = {ks.p_value:.2f}")
fig.savefig("sojourns.png")
```

```text
step 0.10 m, order 2 vs 1: G = 13.9, p = 0.31
BIC by order: [7364. 2869. 2954. 3220.] best order: 1
```

![sojourns](sojourns.png)

## Conditioned simulation and Markov bridge check

Simulate 20 logs of 6 m conditioned on sand at the base and clay from 2.0 to 2.6 m. Then verify
that 20,000 simulated Markov bridges match the exact closed-form marginal from
`tg.checks.markov_bridge_marginal`.

```python
sims = fixed.simulate(6.0, n=20, seed=3, hard_from=[0.0, 2.0], hard_to=[0.0, 2.6], hard_codes=[0, 2])
assert bool(np.all(sims[:, 20:26] == 2))
print("conditioned realizations:", sims.shape, "clay interval honoured in all:", True)

p_mat = fixed.transition_matrix
bridge = fixed.simulate(3.0, n=20_000, seed=5, hard_from=[0.0, 2.95], hard_codes=[0, 2])
t = 10
got = np.bincount(bridge[:, t], minlength=3) / len(bridge)
want = tg.checks.markov_bridge_marginal(p_mat, 0, 2, 29, t)
print("sampled bridge marginal:", got.round(4))
print("closed-form marginal:   ", want.round(4))
assert np.max(np.abs(got - want)) < 0.015

fig, (ax0, ax1) = plt.subplots(
    1, 2, figsize=(12, 3.2), gridspec_kw={"width_ratios": [2.2, 1]}, layout="constrained"
)
ax0.imshow(
    sims,
    aspect="auto",
    cmap=ListedColormap(names.colors),
    interpolation="nearest",
    extent=(0, 6.0, 20.5, 0.5),
)
ax0.axvspan(2.0, 2.6, fill=False, ec=HIGHLIGHT, lw=1.5)
ax0.set(xlabel="height above base (m)", ylabel="realization", title="Conditioned fixed-step logs")
ax1.bar(np.arange(3) - 0.2, got, 0.4, color=ACCENT, label="sampled")
ax1.bar(np.arange(3) + 0.2, want, 0.4, color=GRAY, label="closed form")
ax1.set_xticks(range(3), names.names)
ax1.set(ylabel=f"P(code at step {t})", title="Bridge marginal")
ax1.legend()
fig.savefig("bridges.png")
```

```text
conditioned realizations: (20, 60) clay interval honoured in all: True
sampled bridge marginal: [0.537  0.3282 0.1348]
closed-form marginal:    [0.5403 0.3252 0.1345]
```

![bridges](bridges.png)

Full script: [`example_01.py`](example_01.py)
