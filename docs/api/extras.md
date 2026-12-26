# Plots, datasets, checks

These submodules are accessed as attributes (`tg.plot`, `tg.datasets`, `tg.checks`).

## tg.plot

Every plotting function accepts `ax=None` (or `axes=None`), returns `(fig, ax)` or `(fig, axes)`, forwards `**kwargs` to Matplotlib, and imports Matplotlib on demand (`pip install "transiograms[plot]"`).

| Function | Output |
| --- | --- |
| `transition_matrix(matrix, *, categories=None, annotate=True)` | Heat map of a matrix or `MarkovChain` |
| `sojourn(sojourn, code, *, exponential=True)` | Kaplan-Meier thickness survival curve and exponential law |
| `strip_log(codes, *, depth=None, from_=None, to=None, posterior=None, categories=None)` | Categorical log with optional posterior probability bands |
| `selection(table, *, criteria=("aic", "bic", "icl"))` | State selection criteria from `select_states` |
| `transiogram(experimental=None, model=None, *, h=None, categories=None)` | `k x k` matrix of transiogram curves |
| `grid_slice(values, grid, *, axis="z", index=0, categories=None)` | 2D slice through a 3D grid property |

::: transiograms.plot
    options:
      show_root_heading: false
      heading_level: 3
      members_order: alphabetical

## tg.datasets

Offline seeded synthetic datasets returning dictionaries of NumPy arrays and model JSON strings.

| Function | Contents |
| --- | --- |
| `varved_sequence(seed=0)` | 12 vertical holes of sand, silt, and clay intervals (`HOLE_ID`, `FROM`, `TO`, `CODE`, `names`, `generator`) |
| `electrofacies_logs(seed=0)` | 20 wells x 300 samples from a 3-state Gaussian HMM (`HOLE_ID`, `DEPTH`, `GR`, `RHOB`, `STATE`, `model`) |
| `layered_drillholes(seed=0)` | 25 vertical holes through a 3D MCRF realization (`X`, `Y`, `Z`, `FROM`, `TO`, `HOLE_ID`, `CODE`, `field`, `model`, `grid`) |

::: transiograms.datasets
    options:
      show_root_heading: false
      heading_level: 3
      members_order: alphabetical

## tg.checks

Pure NumPy reference oracles used by the test suite and verification scripts.

| Function | Computes |
| --- | --- |
| `quasi_independence(counts)` | Expected embedded counts by iterative proportional fitting |
| `kemeny_snell_std(P, n)` | Standard deviation of chain proportions over `n` steps |
| `markov_bridge_marginal(P, a, b, n, t)` | Exact marginal `P(x_t = j | x_0 = a, x_n = b)` |
| `brute_force_hmm(start, transition, log_b)` | Exhaustive log-likelihood, Viterbi path, posteriors, and path entropy |
| `brute_force_hsmm(start, transition, log_d, log_survivor, log_b)` | Exhaustive semi-Markov log-likelihood, Viterbi path, posteriors, and entropy |
| `mcp_brute_force(p, T_list, codes)` | Exact maximum-entropy MCP conditional distribution |

::: transiograms.checks
    options:
      show_root_heading: false
      heading_level: 3
      members_order: alphabetical
