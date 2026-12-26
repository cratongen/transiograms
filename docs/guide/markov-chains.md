# Markov chains

A Markov chain models a drillhole as a sequence of categories where the next category depends only on the current category. Choose from three chain constructors based on your input data:

| Constructor | Input transitions | Outputs |
| --- | --- | --- |
| `MarkovChain("embedded")` | Transitions between successive beds (zero diagonal) | `transition_matrix`, `mean_lengths`, generator `Q` |
| `MarkovChain("fixed")` | Transitions between samples one `step` apart | `P(step)`, and `Q` when `P` has a real logarithm |
| `MarkovChain.from_rates(Q)` | Continuous-lag transition rate matrix `Q` | `P(h) = exp(Q h)` at any lag `h` |

You can also construct a continuous-lag generator from geological parameters with `MarkovChain.from_geology(proportions, mean_lengths, embedded)`. This matches the T-PROGS parameterization from volume proportions, mean bed thicknesses, and optional embedded juxtapositions.

## Pass sequence data

Every sequence function takes `codes` plus keyword arguments for hole structure. Pass `holes`, `from_`, and `to` for interval logs, or pass `depth` and `step` for regular samples. Optional arguments include `gap`, `categories`, and `data`. When you pass `data`, string arguments name columns of that mapping:

```python
import transiograms as tg

d = tg.datasets.varved_sequence(seed=0)
chain = tg.MarkovChain().fit("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)
print(chain.transition_matrix.round(2))
print(chain.mean_lengths.round(2))
```

```text
[[0.   0.83 0.17]
 [0.12 0.   0.88]
 [0.84 0.16 0.  ]]
[1.2  0.83 0.46]
```

Supply rows top-down by depth. The default `direction="up"` reads each hole from its base (older to younger), so a transition `i` to `j` means category `j` overlies category `i`. Missing codes (`-1` for integers or `NaN` for floats) and gaps wider than `gap` split a hole into independent runs. No transition crosses a run boundary.

## Test sequence structure

Use five built-in hypothesis tests to check Markov assumptions on your logs:

- Call `chain.independence_test()` to test random stacking. Embedded chains run Goodman quasi-independence; fixed chains run contingency independence. Call `chain.difference_matrix()` to inspect preferred transitions.
- Call `tg.order_test(codes, order=2)` and `tg.select_order(codes, max_order=3)` to test Markov order. All candidate orders fit on the exact same transition counts.
- Call `tg.homogeneity_test(codes, groups)` to compare one pooled transition matrix against separate matrices per hole group.
- Call `chain.symmetry_test()` to run a Bowker test of `n_ij = n_ji`.
- Call `tg.sojourn(codes)` and `Sojourn.exponential_test(code)` to test bed thicknesses against the exponential law implied by a Markov chain. Beds cut by the top or base of a hole count as right-censored.

## Simulate conditioned sequences

Call `chain.simulate(length, n=, seed=)` to draw `n` synthetic logs. Fixed-step chains return integer arrays per step. Continuous-lag chains return bed tables with keys `realization`, `from`, `to`, and `code`.

Pass `hard_from`, `hard_to`, and `hard_codes` to honour logged intervals. Between conditioning intervals, the sampler draws exact Markov bridges (using Hobolth and Stone for continuous time). Simulated coordinates start at position `0` along the chain's `direction`.

## Verification guarantees

The test suite verifies four mathematical invariants on every release:

- Every fitted transition matrix has rows summing to `1` within `1e-12`.
- A seeded `10^5`-step simulation reproduces `P` within three binomial standard deviations and proportions within three Kemeny and Snell standard deviations (`tg.checks.kemeny_snell_std`).
- The independence test agrees with `tg.checks.quasi_independence` and SciPy.
- Sampled bridge marginals match the exact closed form in `tg.checks.markov_bridge_marginal`.

See the worked [Markov chains and bridges example](../examples/01-markov-chains/README.md) for runnable figures and checks.
