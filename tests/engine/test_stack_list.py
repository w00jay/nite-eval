"""The nightly's runner list (`config/nightly.yaml`, `stack.runner`) is closed under first-party imports.

A listed Python file that imports a module of this repository the list lacks fails here, so the list cannot fall
behind the code: a change to such a module would otherwise reach a night's runs without a full pass. Every import
statement counts, wherever it stands in the file, with the `__init__.py` of each package on the way. The family
modules are not imports (`families.registered` loads them by name); an item's hash covers what they build.
"""

import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("nite_engine", "nite_eval")


def _module_files(name: str, src: Path) -> list[Path]:
    """The files importing `name` runs: each package's `__init__.py` on the way, then the module's own file."""
    parts = name.split(".")
    found = [src.joinpath(*parts[:i], "__init__.py") for i in range(1, len(parts) + 1)]
    found.append(src.joinpath(*parts).with_suffix(".py"))
    return [f for f in found if f.is_file()]


def first_party_imports(path: Path, src: Path) -> set[Path]:
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert not node.level, f"{path}: a relative import, which this check does not follow"
            names += [node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names)]
    return {f for name in names if name.split(".")[0] in PACKAGES for f in _module_files(name, src)}


def lacking(runner: list[str], root: Path) -> dict[str, list[str]]:
    """Listed file -> the first-party files it imports that the list lacks."""
    listed = {p for glob in runner for p in root.glob(glob) if p.is_file()}
    out = {}
    for path in sorted(listed):
        if path.suffix == ".py":
            missing = sorted(str(f.relative_to(root)) for f in first_party_imports(path, root / "src") - listed)
            if missing:
                out[str(path.relative_to(root))] = missing
    return out


def _runner() -> list[str]:
    return yaml.safe_load((ROOT / "config/nightly.yaml").read_text())["stack"]["runner"]


def test_the_rule_sees_an_import_the_list_lacks(tmp_path):
    pkg = tmp_path / "src/nite_engine"
    (pkg / "hook").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "hook/__init__.py").write_text("")
    inner = "def f():\n    from nite_engine.hook.c import x\n"  # an import inside a function counts too
    (pkg / "a.py").write_text(f"import json\nfrom nite_engine import b\n\n{inner}")
    (pkg / "b.py").write_text("import yaml\n")
    (pkg / "hook/c.py").write_text("x = 1\n")
    assert lacking(["src/nite_engine/a.py"], tmp_path) == {
        "src/nite_engine/a.py": [
            "src/nite_engine/__init__.py",
            "src/nite_engine/b.py",
            "src/nite_engine/hook/__init__.py",
            "src/nite_engine/hook/c.py",
        ]
    }
    assert lacking(["src/nite_engine/**/*.py"], tmp_path) == {}


def test_every_entry_of_the_runner_list_names_a_file():
    assert [glob for glob in _runner() if not any(p.is_file() for p in ROOT.glob(glob))] == []


def test_the_runner_list_lacks_no_first_party_import():
    assert lacking(_runner(), ROOT) == {}
