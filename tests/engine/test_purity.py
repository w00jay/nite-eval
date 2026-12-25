"""Only the runner hook may import Inspect or the legacy harness; the rest of the engine needs neither.

Everything under `src/nite_engine` outside `hook/` imports no Inspect, no `dotenv`, no `nite_eval`, no clock and no
randomness, and nothing outside `hook/` imports `hook`. The core, the families, the player, the store, the
re-score, the view and the table are imported, and the families played, in a fresh interpreter where `inspect_ai`
and `nite_eval` cannot be imported at all.
"""

import ast
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import nite_engine

ROOT = Path(nite_engine.__file__).parent
HOOK = ROOT / "hook"
FORBIDDEN_IMPORTS = {"inspect_ai", "dotenv", "nite_eval", "time", "datetime", "random", "uuid", "secrets"}
CORE = sorted(p for p in ROOT.rglob("*.py") if HOOK not in p.parents)


def imported(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names |= {f"{node.module}.{a.name}" for a in node.names}
    return names


def test_the_hook_is_the_only_exempt_folder():
    exempt = {p for p in ROOT.rglob("*.py") if p not in CORE}
    assert exempt == set(HOOK.rglob("*.py")) and exempt, "only files under hook/ may be left out of CORE"


@pytest.mark.parametrize("path", CORE, ids=lambda p: str(p.relative_to(ROOT)))
def test_the_core_imports_no_runner_no_legacy_harness_no_clock_and_no_randomness(path):
    tops = {n.split(".")[0] for n in imported(path)}
    assert not tops & FORBIDDEN_IMPORTS, tops & FORBIDDEN_IMPORTS


@pytest.mark.parametrize("path", CORE, ids=lambda p: str(p.relative_to(ROOT)))
def test_nothing_outside_the_hook_imports_the_hook(path):
    assert not {n for n in imported(path) if n == "nite_engine.hook" or n.startswith("nite_engine.hook.")}


BLOCKED = textwrap.dedent(
    """
    import sys
    sys.modules["inspect_ai"] = None  # any import of it now raises ImportError
    sys.modules["nite_eval"] = None
    import nite_engine, nite_engine.episode, nite_engine.store, nite_engine.rescore, nite_engine.view, nite_engine.table
    from nite_engine.families import registered
    from nite_engine.play import play
    families = registered(dropped=True)
    played = [play(f.build(c), f.trajectories(c, f.cases[c].params)[0]).passed for f in families for c in f.cases]
    try:
        import nite_engine.hook.task
    except ImportError:
        hook = "refused"
    else:
        hook = "imported"
    print(all(played), len(played), hook)
    """
)


def test_the_core_families_and_player_work_with_inspect_and_the_legacy_harness_absent():
    out = subprocess.run([sys.executable, "-c", BLOCKED], capture_output=True, text=True, check=True).stdout.split()
    assert out[0] == "True" and int(out[1]) >= 2 and out[2] == "refused"
