"""A half-exported run: the export marks `eval_runs.status` completed last, so a run left at another status may
lack rows. The readers that decide something refuse a file holding one, by name; the readers that show runs leave
it out. The databases are written by `test_home.add_run`, and one run's status is then set back to `running`.
"""

import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import model_report, regress, store  # noqa: E402
from nite_engine.hook import home  # noqa: E402

from .test_home import FAIL, FAULT, GATED, MOVE, T2, add_run, all_pass  # noqa: E402
from .test_table import table  # noqa: E402

B = list(GATED.cases)[1]


def half(path, run_id):
    conn = store.connect(path)
    with conn:
        assert conn.execute("UPDATE eval_runs SET status = 'running' WHERE run_id = ?", (run_id,)).rowcount == 1
    conn.close()


@pytest.fixture
def mixed(tmp_path):
    """One file: a whole run of model `a`, and a later half-exported run of model `b` with a harness fault."""
    path = tmp_path / "src" / "r.db"
    add_run(path, "fam-1", GATED, all_pass(GATED), model="a")
    add_run(path, "fam-2", GATED, all_pass(GATED) | {B: FAULT}, model="b", started=T2)
    half(path, "fam-2")
    return path


def test_the_table_leaves_a_half_exported_run_out(mixed):
    rc, out, err = table(mixed)
    assert rc == 0 and err == "" and out.splitlines()[0] == "Family table: 1 family by 1 model"
    assert "fam-1 (seq 1)" in out and "fam-2" not in out
    rc, _, err = table(mixed, "--run", "fam-2")
    assert rc == 1 and "no family run fam-2" in err


def test_the_view_leaves_a_half_exported_run_out(mixed):
    def view(*args):
        return subprocess.run([sys.executable, "-m", "nite_engine.view", "--db", str(mixed), "--passed", *args],
                              capture_output=True, text=True)  # fmt: skip

    shown = view()
    assert shown.returncode == 0 and "fam-1" in shown.stdout and "fam-2" not in shown.stdout
    asked = view("--run", "fam-2")
    assert asked.returncode != 0 and "no family run fam-2" in asked.stderr


def test_nothing_is_owed_from_a_half_exported_run(mixed):
    conn = store.open_readonly(mixed)
    try:
        assert store.owed(conn, "b") == [] and store.half_exported(conn) == ["fam-2"]
    finally:
        conn.close()


def test_the_home_is_not_built_from_a_source_holding_a_half_exported_run(mixed, tmp_path):
    with pytest.raises(home.HomeError, match="fam-2 .* was not fully exported"):
        home.build(tmp_path / "home.db", [mixed.parent])
    assert not (tmp_path / "home.db").exists()


def test_regress_and_the_report_refuse_a_half_exported_run_and_exit_2(tmp_path, capsys):
    add_run(tmp_path / "src" / "a.db", "fam-1", GATED, all_pass(GATED))
    add_run(tmp_path / "src" / "a.db", "fam-2", MOVE, all_pass(MOVE))
    home.build(tmp_path / "home.db", [tmp_path / "src"])
    add_run(tmp_path / "r.db", "fam-9", GATED, all_pass(GATED) | {B: FAIL}, started=T2)  # a flip, half exported
    half(tmp_path / "r.db", "fam-9")
    args = ["--home", str(tmp_path / "home.db")]
    assert regress.main([*args, "--db", str(tmp_path / "r.db")]) == 2
    assert "fam-9 in the run's database was not fully exported" in capsys.readouterr().err
    assert model_report.main([*args, "--model", "m", "--run", str(tmp_path / "r.db")]) == 2
    assert "fam-9 in the run's database was not fully exported" in capsys.readouterr().err
    half(tmp_path / "home.db", "fam-2")
    assert regress.main([*args, "--db", str(tmp_path / "r.db")]) == 2
    assert "fam-2 in the home database was not fully exported" in capsys.readouterr().err
    assert model_report.main([*args, "--model", "m"]) == 2
    assert "fam-2" in capsys.readouterr().err
