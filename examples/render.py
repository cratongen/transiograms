"""Runs each example and case-study script cell by cell and writes its README.md.

The module docstring is the opening text. Cells start with `# %%` (code), `# %% [markdown]` (text
written as `# ` comments), or `# %% [hidden]` (run, not shown). Each script runs in its own folder,
so figures saved with `fig.savefig("name.png")` land next to the script. `common.py` sets the
shared figure style. Pass relative paths such as `01-markov-chains` or
`case-studies/01-borehole-tprogs` to render selected pages, or pass no arguments to render all pages.
"""

import ast
import contextlib
import io
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.figure

ROOT = Path(__file__).resolve().parent
DOCS_STUDIES = ROOT.parent / "docs" / "case-studies"
sys.path.insert(0, str(ROOT))
import common  # noqa: F401  (applies the shared figure style)

SAVED: list[Path] = []
_savefig = matplotlib.figure.Figure.savefig


def _recording_savefig(self, fname, *args, **kwargs):
    SAVED.append(Path(fname).resolve())
    return _savefig(self, fname, *args, **kwargs)


matplotlib.figure.Figure.savefig = _recording_savefig


def cells(source: str):
    kind, lines = None, []
    for line in source.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                yield kind, "\n".join(lines).strip("\n")
            kind = "markdown" if "[markdown]" in line else "hidden" if "[hidden]" in line else "code"
            lines = []
        elif kind is not None:
            lines.append(line)
    if kind is not None:
        yield kind, "\n".join(lines).strip("\n")


def render(script: Path) -> str:
    source = script.read_text(encoding="utf-8")
    namespace = {"__file__": str(script), "__name__": "__main__"}
    parts = [ast.get_docstring(ast.parse(source)) or ""]
    for kind, body in cells(source):
        if kind == "markdown":
            parts.append(
                "\n".join(
                    line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines()
                )
            )
            continue
        SAVED.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.chdir(script.parent):
            exec(compile(body, str(script), "exec"), namespace)  # noqa: S102
        if kind == "hidden":
            continue
        block = f"```python\n{body}\n```"
        if printed := out.getvalue().rstrip():
            block += f"\n\n```text\n{printed}\n```"
        for figure in SAVED:
            block += f"\n\n![{figure.stem}]({figure.name})"
        parts.append(block)
    parts.append(f"Full script: [`{script.name}`]({script.name})")
    return "\n\n".join(parts) + "\n"


def _find_script(folder: Path) -> Path:
    candidates = sorted(folder.glob("example_*.py")) + sorted(folder.glob("case_study_*.py"))
    if not candidates:
        raise FileNotFoundError(f"no script in {folder}")
    return candidates[0]


def pages() -> list[Path]:
    examples = sorted(ROOT.glob("[0-9][0-9]-*/example_*.py"))
    studies = sorted((ROOT / "case-studies").glob("[0-9][0-9]-*/case_study_*.py"))
    return examples + studies


def _sync_case_study(script: Path) -> None:
    studies_root = ROOT / "case-studies"
    if studies_root not in script.parents:
        return
    out = DOCS_STUDIES / script.parent.relative_to(studies_root)
    out.mkdir(parents=True, exist_ok=True)
    for f in script.parent.iterdir():
        if f.suffix in {".md", ".png", ".py"}:
            shutil.copy2(f, out / f.name)


if __name__ == "__main__":
    chosen = [_find_script(ROOT / p) for p in sys.argv[1:]] or pages()
    for script in chosen:
        (script.parent / "README.md").write_text(render(script), encoding="utf-8", newline="\n")
        _sync_case_study(script)
        print(f"rendered {script.parent.relative_to(ROOT).as_posix()}")
    if not chosen:
        print("no example pages yet")
