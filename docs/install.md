# Install

Install `transiograms` from PyPI on CPython 3.11 or newer. NumPy is the only runtime dependency.

## Install from PyPI

Install the core package with pip:

```sh
pip install transiograms
```

Add Matplotlib when you use `tg.plot`:

```sh
pip install "transiograms[plot]"
```

With uv, run:

```sh
uv pip install transiograms
```

Inside a conda or pixi environment, install the wheel from PyPI with `pip install transiograms` or add it under `[pypi-dependencies]` in `pixi.toml`.

Verify the installation:

```python
import transiograms as tg

print(tg.__version__)
```

## Supported wheels

Each release publishes `cp311-abi3` binary wheels for CPython 3.11 through 3.15 on seven targets:

| Platform | Rust target | Wheel tag |
| --- | --- | --- |
| Linux x86_64, glibc | `x86_64-unknown-linux-gnu` | `manylinux_2_28_x86_64` |
| Linux aarch64, glibc | `aarch64-unknown-linux-gnu` | `manylinux_2_28_aarch64` |
| Linux x86_64, musl | `x86_64-unknown-linux-musl` | `musllinux_1_2_x86_64` |
| Linux aarch64, musl | `aarch64-unknown-linux-musl` | `musllinux_1_2_aarch64` |
| macOS Intel | `x86_64-apple-darwin` | `macosx_10_15_x86_64` |
| macOS Apple silicon | `aarch64-apple-darwin` | `macosx_11_0_arm64` |
| Windows x64 | `x86_64-pc-windows-msvc` | `win_amd64` |

PyPy and free-threaded CPython builds do not use `abi3` wheels. Build from the source distribution on those interpreters.

## Build from source

Building from the source distribution requires Rust 1.97 or newer (edition 2024):

```sh
pip install transiograms --no-binary transiograms
```

To build from a local git clone for development, install the toolchain with mise and compile the extension into `.venv`:

```sh
mise install
mise run py:build
```

## Install the agent plugin

The repository ships a plugin skill for Claude Code, Codex, ChatGPT, and Antigravity. The plugin instructs coding agents to read installed `_transiograms.pyi` signatures and docstrings before writing code.

In Claude Code:

```console
/plugin marketplace add cratongen/transiograms
/plugin install transiograms@transiograms
```

In Codex:

```sh
codex plugin marketplace add cratongen/transiograms
codex plugin add transiograms@transiograms
```

In Antigravity:

```sh
agy plugin install https://github.com/cratongen/transiograms/tree/main/packaging/plugin
```
