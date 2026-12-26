"""Copies rendered examples and case studies into docs/ before a build."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _copy_pages(source_glob, src_root: Path, dst_root: Path) -> None:
    shutil.rmtree(dst_root, ignore_errors=True)
    for page in sorted(source_glob):
        out = dst_root / page.parent.relative_to(src_root)
        out.mkdir(parents=True, exist_ok=True)
        for f in page.parent.iterdir():
            if f.suffix in {".md", ".png", ".py"}:
                shutil.copy2(f, out / f.name)


def on_pre_build(config):
    examples_root = ROOT / "examples"
    _copy_pages(
        examples_root.glob("[0-9][0-9]-*/README.md"),
        examples_root,
        ROOT / "docs" / "examples",
    )
    studies_root = examples_root / "case-studies"
    if studies_root.is_dir():
        _copy_pages(
            studies_root.glob("[0-9][0-9]-*/README.md"),
            studies_root,
            ROOT / "docs" / "case-studies",
        )
