---
title: transiograms
---

# transiograms

<div class="tg-hero" markdown>

![transiograms](brand/wordmark-black.svg#only-light){ width="372" }
![transiograms](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="tg-pitch">Markov models of geological categories in Rust and Python. Fit lithology sequences down drillholes, model 1D and 3D transiograms, and simulate facies on 3D grids.</p>

[Install](install.md){ .md-button .md-button--primary }
[Guide](guide/markov-chains.md){ .md-button }
[Case studies](case-studies/01-borehole-tprogs/README.md){ .md-button }

</div>

Use `transiograms` when you work with logged geological categories such as facies, lithology, alteration, or ore type and want testable spatial models. Along drillholes and wireline logs, you fit Markov chains, hidden Markov models, and hidden semi-Markov models. On 3D grids, you build anisotropic transition models from transiograms and run T-PROGS, Markov chain random fields (MCRF), or Markov-type categorical prediction (MCP).

The core runs in Rust and exposes the Python package `import transiograms as tg`. NumPy is the only required runtime dependency. Every stochastic function takes an integer `seed` and produces bit-identical output across thread counts.

## Quick start

Install the package from PyPI:

```bash
pip install transiograms
```

Fit an embedded Markov chain to 12 seeded drillholes of sand, silt, and clay:

```python
import transiograms as tg

d = tg.datasets.varved_sequence(seed=0)
print(d["names"])
chain = tg.MarkovChain().fit("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=d)
print(chain.transition_matrix.round(2))
print(chain.mean_lengths.round(2))
print(chain.independence_test())
```

```text
['sand', 'silt', 'clay']
[[0.   0.83 0.17]
 [0.12 0.   0.88]
 [0.84 0.16 0.  ]]
[1.2  0.83 0.46]
TestResult(name="independence", method="g", statistic=234.913759, df=1, p_value=5.0557e-53)
```

Rows represent the bed below and columns represent the bed above. Sand transitions upward into silt 83% of the time, and silt transitions into clay 88% of the time. The independence test rejects random stacking with `G = 234.9`.

## Documentation map

| Section | What you find there |
| --- | --- |
| [Install](install.md) | PyPI wheels, optional plotting dependencies, uv, conda, pixi, and source builds |
| [Guide](guide/markov-chains.md) | Conceptual guides and method limits for chains, HMM/HSMM, transiograms, T-PROGS, MCRF, and the protocol |
| [Examples](examples/01-markov-chains/README.md) | Six runnable task scripts with printed outputs, theory checks, and figures |
| [Case studies](case-studies/01-borehole-tprogs/README.md) | Two end-to-end geological workflows with quantitative model checks |
| [API](api/core.md) | Complete class, method, and function reference from docstrings |
