import inspect
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import transiograms as tg

ROOT = Path(__file__).parents[2]
PLUGIN = ROOT / "packaging" / "plugin"
SKILL_DIR = PLUGIN / "skills" / "transiograms"
SKILL = SKILL_DIR / "SKILL.md"
REFERENCES_DIR = SKILL_DIR / "references"
CLAUDE = PLUGIN / ".claude-plugin" / "plugin.json"
PORTABLE = PLUGIN / "plugin.json"
CLAUDE_MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
CODEX_MARKETPLACE = ROOT / ".agents" / "plugins" / "marketplace.json"

BANNED_CHARS = {
    "\u2014": "em dash",
    "\u2013": "en dash",
    "\u2018": "left single curly quote",
    "\u2019": "right single curly quote",
    "\u201c": "left double curly quote",
    "\u201d": "right double curly quote",
}

BANNED_WORDS = (
    "additionally",
    "crucial",
    "delve",
    "enhance",
    "foster",
    "landscape",
    "pivotal",
    "showcase",
    "testament",
    "underscore",
    "vibrant",
    "utilize",
    "leverage",
)

FENCE_RE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
SIBLING_RE = re.compile(r"^\s*#\s*sibling:\s*([A-Za-z_]\w*)", re.MULTILINE)
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")

pytestmark = pytest.mark.skipif(not PLUGIN.is_dir(), reason="packaging/plugin not present")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def all_skill_docs() -> list[Path]:
    docs = [SKILL]
    if REFERENCES_DIR.is_dir():
        docs.extend(sorted(REFERENCES_DIR.glob("*.md")))
    return docs


def frontmatter() -> dict[str, str]:
    text = SKILL.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    assert len(parts) == 3 and parts[0] == "", "SKILL.md must start with YAML frontmatter"
    return dict(line.split(": ", 1) for line in parts[1].splitlines() if line.strip())


def extract_python_blocks() -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for doc in all_skill_docs():
        rel = doc.relative_to(SKILL_DIR).as_posix()
        text = doc.read_text(encoding="utf-8")
        for idx, match in enumerate(FENCE_RE.finditer(text), start=1):
            blocks.append((f"{rel}#block-{idx}", match.group(1)))
    return blocks


def sibling_installed(pkg: str) -> bool:
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.find_spec({pkg!r}); "
        "sys.exit(0 if spec is not None and spec.origin is not None else 1)"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    return proc.returncode == 0


def test_manifests_carry_the_library_version() -> None:
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert {load(CLAUDE)["version"], load(PORTABLE)["version"], tg.__version__} == {version}


def test_manifests_agree_on_what_the_plugin_is() -> None:
    claude, portable = load(CLAUDE), load(PORTABLE)
    claude_market = load(CLAUDE_MARKETPLACE)["plugins"][0]
    for field in ("name", "description", "author", "homepage", "repository", "license", "keywords"):
        assert claude[field] == portable[field], field
    assert claude["name"] == "transiograms"
    assert claude_market["description"] == portable["description"]
    assert portable["extensions"]["com.openai"]["interface"]["longDescription"] == portable["description"]
    pyproject_license = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "license"
    ]
    assert claude["license"] == pyproject_license


def test_both_marketplaces_point_at_the_plugin_folder() -> None:
    claude = load(CLAUDE_MARKETPLACE)["plugins"]
    codex = load(CODEX_MARKETPLACE)["plugins"]
    assert [entry["name"] for entry in claude] == [entry["name"] for entry in codex] == ["transiograms"]
    assert (ROOT / claude[0]["source"]).resolve() == PLUGIN.resolve()
    assert (ROOT / codex[0]["source"]["path"]).resolve() == PLUGIN.resolve()
    assert {"installation", "authentication"} <= set(codex[0]["policy"])
    assert codex[0]["category"]


def test_portable_manifest_stays_within_the_listing_limits() -> None:
    portable = load(PORTABLE)
    interface = portable["extensions"]["com.openai"]["interface"]
    assert len(interface["displayName"]) <= 30
    assert len(interface["shortDescription"]) <= 30
    assert len(portable["suggestedPrompts"]) <= 3


def test_skill_frontmatter_and_line_budget() -> None:
    fields = frontmatter()
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"])
    assert 0 < len(fields["description"]) <= 1024
    assert not set("<>") & set(fields["description"])
    line_count = len(SKILL.read_text(encoding="utf-8").splitlines())
    assert line_count < 400, f"SKILL.md has {line_count} lines; keep it strictly under 400"


def test_skill_and_references_name_only_exported_symbols() -> None:
    modules = {
        name for name in dir(tg) if not name.startswith("_") and isinstance(getattr(tg, name), ModuleType)
    }
    exported = {"__all__", "__version__", "__file__", *tg.__all__, *modules}
    missing = set()
    for doc in all_skill_docs():
        text = doc.read_text(encoding="utf-8")
        for name, attr in set(re.findall(r"\btg\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?", text)):
            if name not in exported:
                missing.add(f"{doc.name}: tg.{name}")
            elif attr and not hasattr(getattr(tg, name), attr):
                missing.add(f"{doc.name}: tg.{name}.{attr}")
    assert missing == set()


def test_skill_and_references_cover_full_public_api() -> None:
    combined = "\n".join(doc.read_text(encoding="utf-8") for doc in all_skill_docs())
    missing_top = {name for name in tg.__all__ if not re.search(rf"\btg\.{re.escape(name)}\b", combined)}
    assert missing_top == set(), f"Missing from SKILL.md + references/: {sorted(missing_top)}"

    for modname in ("datasets", "plot", "checks"):
        mod = getattr(tg, modname)
        public_funcs = [
            name for name, obj in vars(mod).items() if not name.startswith("_") and inspect.isfunction(obj)
        ]
        missing_sub = {
            name
            for name in public_funcs
            if not re.search(rf"\btg\.{re.escape(modname)}\.{re.escape(name)}\b", combined)
        }
        assert missing_sub == set(), f"Missing tg.{modname} functions: {sorted(missing_sub)}"


def test_prose_hygiene_and_reference_links() -> None:
    for doc in all_skill_docs():
        text = doc.read_text(encoding="utf-8")
        for ch, label in BANNED_CHARS.items():
            assert ch not in text, f"{doc.name} contains banned {label} ({ch!r})"
        for word in BANNED_WORDS:
            assert not re.search(rf"\b{word}\b", text, re.IGNORECASE), (
                f"{doc.name} contains banned slop word {word!r}"
            )
        for target in LINK_RE.findall(text):
            if target.startswith(("http://", "https://")):
                continue
            resolved = (doc.parent / target).resolve()
            assert resolved.is_file(), f"{doc.name} has broken relative link: {target}"


_BLOCKS = extract_python_blocks()


@pytest.mark.parametrize(("block_id", "code"), _BLOCKS, ids=[bid for bid, _ in _BLOCKS])
def test_code_blocks_execute(block_id: str, code: str, tmp_path: Path) -> None:
    siblings = SIBLING_RE.findall(code)
    for pkg in siblings:
        if not sibling_installed(pkg):
            pytest.skip(f"sibling package {pkg!r} is not installed")
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, f"{block_id} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
