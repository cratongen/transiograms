# Transiograms and closeness

Measure vertical transiograms from 25 drillholes, compare Markov and entrywise 1D models, build
an anisotropic 3D `TransitionModel`, and map the closeness measure used by T-PROGS and MCRF
neighbourhood searches.

```python
import matplotlib.pyplot as plt
import numpy as np
import transiograms as tg

d = tg.datasets.layered_drillholes(seed=0)
names = tg.Categories(["mud", "sand", "gravel"], colors=["#8c8c8c", "#e69f00", "#0072b2"])
truth = tg.TransitionModel.from_json(d["model"])
grid = tg.Grid.from_json(d["grid"])
p = np.bincount(d["CODE"], minlength=3) / len(d["CODE"])
field_p = np.bincount(d["field"], minlength=3) / d["field"].size
print("sample proportions:", p.round(3), "field:", field_p.round(3), "model:", truth.proportions)
```

```text
sample proportions: [0.497 0.287 0.216] field: [0.525 0.263 0.211] model: [0.5 0.3 0.2]
```

## Downhole versus point estimators and 1D model fits

`downhole_transiogram` computes exact interval overlaps with no lag tolerance. Compare it with
`experimental_transiogram` on composite midpoints, then fit both a Markov model (`fit_markov`)
and an entrywise exponential model (`fit_entrywise`).

```python
lags = np.arange(0.5, 12.5, 0.5)
exp = tg.downhole_transiogram("CODE", holes="HOLE_ID", from_="FROM", to="TO", lags=lags, data=d)
markov = tg.TransiogramModel.fit_markov(exp, proportions=p)
entrywise = tg.TransiogramModel.fit_entrywise(exp, p, structures="exponential")

field_exp = tg.grid_transiogram(d["field"], grid, offset=(0, 0, 1), n_lags=12)
field_fit = tg.TransiogramModel.fit_markov(field_exp, proportions=field_p)
print("vertical mean lengths (m) from 25 holes:", (-1 / np.diag(markov.rates)).round(2))
print("vertical mean lengths (m) from field:   ", (-1 / np.diag(field_fit.rates)).round(2))
print("max |residual| Markov:   ", round(float(np.nanmax(np.abs(markov.residuals(exp)))), 4))
print("max |residual| entrywise:", round(float(np.nanmax(np.abs(entrywise.residuals(exp)))), 4))

xyz = np.column_stack([d["X"], d["Y"], d["Z"]])
points = tg.experimental_transiogram(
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
whole = [1, 3, 5]
assert np.allclose(points.probabilities[:3], exp.probabilities[whole], atol=1e-12)
print("point and downhole estimators match at 1, 2, 3 m:", True)

fig, axes = tg.plot.transiogram(exp, markov, h=np.linspace(0, 12, 200), categories=names)
fig.suptitle("Vertical transiograms: data (points) and Markov model (lines)")
fig.savefig("vertical.png")
```

```text
vertical mean lengths (m) from 25 holes: [9.13 6.52 5.14]
vertical mean lengths (m) from field:    [10.54  6.79  5.24]
max |residual| Markov:    0.296
max |residual| entrywise: 0.2869
point and downhole estimators match at 1, 2, 3 m: True
```

![vertical](vertical.png)

## Anisotropic 3D model and closeness contours

Assemble a 3D `TransitionModel` with rotated horizontal anisotropy (`azimuth = 30` degrees).
Verify the two-category closed-form closeness `exp(-(1/L_0 + 1/L_1) h)` and verify M4
mathematical invariants at zero, intermediate, and far-field lags.

```python
two = tg.TransitionModel.from_geology([0.4, 0.6], [[20.0, 30.0], [10.0, 15.0], [2.0, 3.0]])
hz = np.linspace(0.0, 6.0, 5)
got_c = two.closeness(np.outer(hz, [0.0, 0.0, 1.0]))
want_c = np.exp(-(1 / 2.0 + 1 / 3.0) * hz)
assert np.allclose(got_c, want_c, atol=1e-12)
print("two-category closeness matches closed form:", True)

vertical_len = -1 / np.diag(markov.rates)
model = tg.TransitionModel.from_geology(
    p, [10 * vertical_len, 4 * vertical_len, vertical_len], rotation=(30.0, 0.0, 0.0)
)
far = model.transition(np.array([[0.0, 0.0, 0.0], [3.0, 5.0, 1.0], [1e5, 0.0, 0.0]]))
assert np.allclose(far.sum(axis=2), 1.0, atol=1e-12) and far.min() >= 0.0
assert np.array_equal(far[0], np.eye(3))
assert np.allclose(far[2, 0], p, atol=1e-6)
print("T(0) = I, rows sum to 1, T(far) = p:", True)

h_plot = np.linspace(0.0, 150.0, 200)
x_grid = np.linspace(-60.0, 60.0, 121)
xx, yy = np.meshgrid(x_grid, x_grid)
c_map = model.closeness(np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])).reshape(xx.shape)

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
t_x = model.transition(np.outer(h_plot, [1.0, 0.0, 0.0]))
for j, color in enumerate(names.colors):
    ax0.plot(h_plot, t_x[:, j, j], color=color, label=names.names[j])
ax0.set(xlabel="lag along x (m)", ylabel="t_jj(h)", title="Auto-transiograms along x")
ax0.legend()
cs = ax1.contourf(xx, yy, c_map, levels=np.linspace(0.0, 1.0, 11))
fig.colorbar(cs, ax=ax1, label="closeness")
ax1.set(xlabel="east (m)", ylabel="north (m)", title="Horizontal closeness (30 deg azimuth)", aspect="equal")
fig.savefig("closeness.png")
```

```text
two-category closeness matches closed form: True
T(0) = I, rows sum to 1, T(far) = p: True
```

![closeness](closeness.png)

Full script: [`example_04.py`](example_04.py)
