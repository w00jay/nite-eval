"""A dropped family: refused for a new run, and nothing else. What already ran of it is still read, exported and
re-scored by name."""

import json
import subprocess
import sys

import pytest

from nite_engine import store
from nite_engine.families import DROPPED, EXPERIMENTS, registered


def test_registered_leaves_a_dropped_family_out_unless_asked_for_it():
    kept = {f.name for f in registered()}
    every = {f.name for f in registered(dropped=True)}
    assert set(DROPPED) == {"missing_not_invented", "forbidden_fix", "recover_auth"} and set(DROPPED) <= every
    assert DROPPED["recover_auth"].startswith("superseded by recover_or_observe"), "retired, not failed"
    assert kept == every - set(DROPPED) - set(EXPERIMENTS)  # an experiment is left out too, and is not a dropped one


@pytest.mark.parametrize("name", sorted(DROPPED))
def test_the_launcher_offers_no_dropped_family(name, capsys):
    pytest.importorskip("inspect_ai")
    from nite_engine.hook import launch

    with pytest.raises(SystemExit) as e:
        launch.main(["--family", name, "--model", "m", "--path", "native", "--log-dir", "unused"])
    assert e.value.code == 2 and f"invalid choice: '{name}'" in capsys.readouterr().err


def a_log_of_the_dropped_family(tmp_path) -> str:
    """One item of missing_not_invented, played valid through the hook against the stub server."""
    from nite_engine.families.missing_not_invented import FAMILY
    from nite_engine.hook.launch import make_model, run

    from .hook_support import Stub, native_script

    case = "all_present"
    s = Stub(native_script(FAMILY.trajectories(case, FAMILY.cases[case].params)[0]))
    try:
        log = run(FAMILY, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs", cases=[case])
    finally:
        s.close()
    return log.location


def command(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True)


def stored_runs(db) -> list[tuple[str, str]]:
    conn = store.open_readonly(db)
    try:
        return [(r["run_id"], r["family"]) for r in conn.execute("SELECT run_id, family FROM fam_runs")]
    finally:
        conn.close()


def test_the_export_command_still_takes_a_log_of_the_dropped_family(tmp_path, dotenv_free_cwd):
    pytest.importorskip("inspect_ai")
    log = a_log_of_the_dropped_family(tmp_path)
    out = command("nite_engine.hook.export", "--db", str(tmp_path / "d.db"), log)
    assert out.returncode == 0, out.stderr
    runs = stored_runs(tmp_path / "d.db")
    assert len(runs) == 1 and runs[0][1] == "missing_not_invented"


def test_the_rescore_command_still_rescores_a_stored_run_of_the_dropped_family(tmp_path, dotenv_free_cwd):
    pytest.importorskip("inspect_ai")
    from nite_engine.families.missing_not_invented import FAMILY
    from nite_engine.hook.export import export_log

    export_log(tmp_path / "d.db", a_log_of_the_dropped_family(tmp_path), FAMILY)  # passed: only the re-score looks
    [(run_id, family)] = stored_runs(tmp_path / "d.db")
    out = command("nite_engine.rescore", "--db", str(tmp_path / "d.db"), "--run", run_id)
    assert out.returncode == 0 and family == "missing_not_invented", out.stderr
    [shown] = json.loads(out.stdout)
    assert shown["run_id"] == run_id and shown["added_seq"] == 2  # one case ran, so the run has no family score
    assert [(i["task_id"], i["passed"], i["end_source"]) for i in shown["items"]] == [
        ("missing_not_invented.all_present.p1", 1, "replayed")]  # fmt: skip
