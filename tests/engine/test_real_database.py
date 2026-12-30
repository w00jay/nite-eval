"""The commands end to end on real files: logs written by the launcher, then `export`, `home`, `table`, `regress`
and `model_report`, each run as its own command on what the one before it wrote.

Only the model is stood in for, by the stub server on 127.0.0.1. No row is written by hand and no command's output
is made up, so a seam between two of the commands shows here.
"""

import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine.families.gated_alert import FAMILY as GATED  # noqa: E402
from nite_engine.families.recover_or_observe import FAMILY as RECOVER  # noqa: E402
from nite_engine.hook.launch import make_model, run  # noqa: E402

from .hook_support import Stub, native_script  # noqa: E402

FLIPPED = ("failed_status", "broadcasts_too")  # gated_alert's case, and the mutant that fails its gate


def logs(root, name, mutant=None):
    """One launch of each family for model `m`, every case answered rightly but the mutant's; the logs' paths."""
    out = []
    for fam in (GATED, RECOVER):
        script = []
        for case, spec in fam.cases.items():
            if fam is GATED and mutant is not None and case == mutant[0]:
                script += native_script(fam.mutants(case, spec.params)[mutant[1]][0])
            else:
                script += native_script(fam.trajectories(case, spec.params)[0])
        stub = Stub(script)
        try:
            out.append(run(fam, make_model("m", "native", stub.base_url, {"name": "m"}), root / name / "logs").location)
        finally:
            stub.close()
    return out


def command(cwd, module, *args):
    return subprocess.run([sys.executable, "-m", f"nite_engine.{module}", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True)  # fmt: skip


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """`base`: a run with every item passed, exported, and a home built from it. `same`: that run again.
    `new`: a run in which one gated_alert item fails. Each run is exported by the export command."""
    root = tmp_path_factory.mktemp("real")
    cwd = root / "cwd"
    cwd.mkdir()
    (cwd / ".env").write_text("")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        made = {name: logs(root, name, mutant) for name, mutant in (("base", None), ("same", None), ("new", FLIPPED))}
    for name, paths in made.items():
        done = command(cwd, "hook.export", "--db", root / name / "run.db", *paths)
        assert done.returncode == 0, done.stderr
    built = command(cwd, "hook.home", "--out", root / "home.db", root / "base")
    assert built.returncode == 0, built.stderr
    return root


def test_the_table_of_the_home_scores_every_family_that_was_run(files):
    out = command(files / "cwd", "table", "--db", files / "home.db")
    assert out.returncode == 0 and out.stderr == ""
    lines = out.stdout.splitlines()
    assert lines[0] == "Family table: 2 families by 1 model"
    grid = out.stdout.split("\n\n")[1].splitlines()  # the models' names, then a row a family
    assert dict(row.split() for row in grid[1:]) == {GATED.name: "1.000", RECOVER.name: "1.000"}
    assert "incomplete" not in out.stdout and "NOT THE SAME ITEMS" not in out.stdout
    assert "Excluded, in no count (harness faults, diverged replays):\n  none" in out.stdout


def test_regress_and_the_report_give_one_verdict_on_a_run_set_against_the_home(files):
    home, n = files / "home.db", len(GATED.cases) + len(RECOVER.cases)
    for name, code, flips in (("same", 0, 0), ("new", 1, 1)):
        run_db = files / name / "run.db"
        checked = command(files / "cwd", "regress", "--home", home, "--db", run_db)
        assert checked.returncode == code, checked.stdout + checked.stderr
        assert checked.stdout.rstrip().endswith(f"verdicts lost: 0\nflips: {flips}")
        assert f"m: {n - flips} same, {flips} flips, 0 new, 0 lacking, 0 verdicts lost, 0 without a verdict" in (
            checked.stdout
        )
        page = command(files / "cwd", "model_report", "--home", home, "--model", "m", "--run", run_db, "--part")
        assert page.returncode == code, page.stdout + page.stderr
        assert f"flips: {flips}" in page.stdout and f"{n} of {n}" in page.stdout
        named = f"FLIP pass to fail  {GATED.name}.{FLIPPED[0]}.p1"
        assert (named in checked.stdout) == (named in page.stdout) == bool(flips)


def test_a_home_built_from_both_runs_holds_the_later_one_and_the_later_run_is_then_no_flip(files):
    both = files / "home-both.db"
    built = command(files / "cwd", "hook.home", "--out", both, files / "base", files / "new")
    assert built.returncode == 0, built.stderr
    out = command(files / "cwd", "table", "--db", both, "--form", "wide")
    assert out.returncode == 0 and "NOT THE SAME ITEMS" not in out.stdout
    block = out.stdout[out.stdout.index(f"\n== {GATED.name}\n") :].split("\n\n")[0]
    assert f"{FLIPPED[0]:<20} FAIL gate" in block and "passed of all" in block
    checked = command(files / "cwd", "regress", "--home", both, "--db", files / "new" / "run.db")
    assert checked.returncode == 0 and checked.stdout.rstrip().endswith("verdicts lost: 0\nflips: 0")
