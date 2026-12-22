<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/transiograms/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/transiograms/main/docs/brand/mark-black.svg" alt="transiograms" width="120">
  </picture>
</p>

<h1 align="center">transiograms</h1>

<p align="center">
  Markov models of geological categories in Rust and Python.<br>
  <a href="https://cratongen.github.io/transiograms/">Docs</a> ·
  <a href="https://cratongen.github.io/transiograms/examples/01-markov-chains/01-embedded-chains/">Examples</a> ·
  <a href="https://cratongen.github.io/transiograms/api/core/">API</a>
</p>

<p align="center">
  <a href="https://github.com/cratongen/transiograms/actions/workflows/ci.yml"><img src="https://github.com/cratongen/transiograms/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/cratongen/transiograms/actions/workflows/docs.yml"><img src="https://github.com/cratongen/transiograms/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/cratongen/transiograms/actions/workflows/release.yml"><img src="https://github.com/cratongen/transiograms/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://pypi.org/project/transiograms/"><img src="https://img.shields.io/pypi/v/transiograms" alt="PyPI"></a>
  <a href="https://github.com/cratongen/transiograms/blob/main/LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-black" alt="License"></a>
</p>

`transiograms` fits facies and lithology sequences down drillholes with Markov chains, hidden Markov models and hidden semi-Markov models, models 1D and 3D transiograms, and simulates categories on 3D grids with T-PROGS and MCRF.

## Install

```sh
pip install transiograms
```

Published on PyPI and imported as `transiograms`. Wheels for Linux (glibc and musl, x86_64 and aarch64), macOS (x86_64 and arm64) and Windows (x86_64), Python >= 3.11.
NumPy is the only runtime dependency; `pip install "transiograms[plot]"` adds Matplotlib for `tg.plot`.
See the [install page](https://cratongen.github.io/transiograms/install-and-release/) for uv, conda, pixi and source builds.

## Agent plugin

Without help, a coding agent guesses at transiograms calls. The plugin gives it the library's rules and tells it to
read each signature from the installed package, so the code it writes matches your version. One plugin serves
Claude, Codex, ChatGPT and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/transiograms
/plugin install transiograms@transiograms
```

In [Codex](https://developers.openai.com/codex), and from there in the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/transiograms
codex plugin add transiograms@transiograms
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/transiograms/tree/main/packaging/plugin
```

## Examples

```python
import numpy as np
import transiograms as tg

beds = tg.datasets.varved_sequence(seed=0)
chain = tg.MarkovChain("embedded").fit("CODE", holes="HOLE_ID", from_="FROM", to="TO", data=beds)
print(chain.transition_matrix.round(2))
print("mean thickness (m):", chain.mean_lengths.round(2))

holes = tg.datasets.layered_drillholes(seed=0)
lags = np.arange(1.0, 9.0)
exp = tg.downhole_transiogram("CODE", holes="HOLE_ID", from_="FROM", to="TO", lags=lags, data=holes)
p = np.bincount(holes["CODE"], minlength=3) / len(holes["CODE"])
vertical = tg.TransiogramModel.fit_markov(exp, proportions=p)
print("vertical mean lengths (m):", (-1 / np.diag(vertical.rates)).round(2))
print("largest residual:", np.nanmax(np.abs(vertical.residuals(exp))).round(3))
```

```text
[[0.   0.83 0.17]
 [0.12 0.   0.88]
 [0.84 0.16 0.  ]]
mean thickness (m): [1.2  0.83 0.46]
vertical mean lengths (m): [9.43 7.4  5.44]
largest residual: 0.136
```

The [examples folder](https://github.com/cratongen/transiograms/tree/main/examples) holds worked pages covering
Markov chains, hidden and semi-Markov models, transiograms, T-PROGS, MCP/MCRF and `boitata` integration; the
[docs render them with figures](https://cratongen.github.io/transiograms/examples/01-markov-chains/01-embedded-chains/).

## License

MIT OR Apache-2.0
