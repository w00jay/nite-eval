"""What a results database says the model was shown: the hashes, and one way of writing rows.

A new log keeps each item's hashes and limits in its sample metadata, as the item ran, and the export stores
those, whichever tree exports it. A log written before they were kept is checked against the exporting tree's
case (the system prompt as sent, the ask, the tools) and refused, with nothing written, when any differs. The
launcher's `--db` and an export from the log file store the same rows. A re-score of a run shown another prompt
is diverged, and the table marks runs shown different items.
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402

from nite_engine import rescore, store  # noqa: E402
from nite_engine.families.gated_alert import FAMILY as GATED  # noqa: E402
from nite_engine.families.recover_auth import FAMILY as AUTH  # noqa: E402
from nite_engine.families.recover_auth import P1  # noqa: E402
from nite_engine.hook.export import HASHES, ExportError, commit_of, export_log  # noqa: E402
from nite_engine.hook.launch import main, make_model, run  # noqa: E402

from .hook_support import chat, native_script, text_script, variant  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

SCRIPTS = {"native": native_script, "text": text_script}
KEPT = ("item_hash", "prompt_hash", "limits")
STAMPED_AT = ("started_at", "finished_at", "created_at")  # set by the clock when a row is written
CONFIG = Path(__file__).resolve().parents[2] / "config" / "eval_config.yaml"


def launched(stub, tmp_path, fam=GATED, path="native", model="m"):
    """Every case of the family, each played by its first valid trajectory, through the stub."""
    script = [e for c in fam.cases for e in SCRIPTS[path](fam.trajectories(c, fam.cases[c].params)[0])]
    s = stub(script)
    return run(fam, make_model(model, path, s.base_url, {"name": model}), tmp_path / f"logs-{model}")


def old_style(log, tmp_path) -> Path:
    """A copy of the log as one written before the hashes were kept: the same log with the three keys taken out."""
    old = read_eval_log(log.location)
    for s in old.samples or []:
        for k in KEPT:
            (s.metadata or {}).pop(k, None)
    out = tmp_path / f"old-{Path(log.location).name}"
    write_eval_log(old, str(out))
    return out


def items(db) -> dict[str, sqlite3.Row]:
    conn = store.open_readonly(db)
    try:
        return {r["task_id"]: r for r in conn.execute("SELECT * FROM fam_items")}
    finally:
        conn.close()


def tables(db) -> dict[str, list]:
    """Every table's rows, sorted, with the columns the clock sets left out."""
    conn = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {t: sorted((repr({k: v for k, v in dict(r).items() if k not in STAMPED_AT}) for r in conn.execute(
            f"SELECT * FROM {t}")), key=str) for t in names}  # fmt: skip
    finally:
        conn.close()


def provenance(db) -> list[str]:
    conn = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    try:
        return [json.loads(p)["item_hashes"] for (p,) in conn.execute("SELECT provenance FROM eval_runs")]
    finally:
        conn.close()


@pytest.mark.parametrize("path", ["native", "text"])
def test_a_new_log_keeps_each_items_hashes_and_limits_as_it_ran(stub, tmp_path, path):
    log = read_eval_log(launched(stub, tmp_path, path=path).location)
    for s in log.samples or []:
        case = GATED.build(s.metadata["case"], s.metadata["paramset"])
        h = store.case_hashes(case)
        assert (s.metadata["item_hash"], s.metadata["prompt_hash"]) == h
        assert s.metadata["limits"] == {"max_tokens": 4096, "max_turns": 8, "max_calls": 10, "wall_seconds": 300}


def test_a_new_log_exported_by_a_tree_with_another_prompt_stores_the_hashes_it_ran_under(stub, tmp_path):
    shown_a = variant(GATED, system="Keep the body short.")
    log = launched(stub, tmp_path, fam=shown_a)
    db = tmp_path / "r.db"
    export_log(db, log.location, GATED)  # the exporting tree has prompt B
    for task_id, row in items(db).items():
        case = shown_a.build(task_id.split(".")[1])
        assert (row["item_hash"], row["prompt_hash"]) == store.case_hashes(case)
        assert (row["item_hash"], row["prompt_hash"]) != store.case_hashes(GATED.build(task_id.split(".")[1]))
        assert row["system_prompt"].endswith("Keep the body short.")
    assert provenance(db) == [HASHES[True]]


def test_an_old_log_shown_what_this_tree_sends_is_stamped_with_this_trees_hashes_and_says_so(stub, tmp_path):
    old = old_style(launched(stub, tmp_path), tmp_path)
    db = tmp_path / "r.db"
    export_log(db, old, GATED)
    for task_id, row in items(db).items():
        assert (row["item_hash"], row["prompt_hash"]) == store.case_hashes(GATED.build(task_id.split(".")[1]))
    assert provenance(db) == [HASHES[False]] and "limits, user replies and checks are not in the log" in HASHES[False]


@pytest.mark.parametrize(
    ("path", "change", "named"),
    [("native", {"system": "Keep the body short."}, "system prompt"), ("text", {"system": "Keep it short."},
     "system prompt"), ("native", {"ask": "Be quick."}, "ask"), ("native", {"tool_note": "Fast."}, "tools"),
     ("text", {"tool_note": "Fast."}, "tools")],
)  # fmt: skip
def test_an_old_log_shown_something_else_is_refused_naming_the_item_and_its_commit_and_writes_nothing(
    stub, tmp_path, path, change, named
):
    old = old_style(launched(stub, tmp_path, fam=variant(GATED, **change), path=path), tmp_path)
    db = tmp_path / "r.db"
    export_log(db, launched(stub, tmp_path, model="other"), GATED)  # a run already in the database
    before = tables(db)
    with pytest.raises(ExportError) as e:
        export_log(db, old, GATED)
    msg = str(e.value)
    assert msg.startswith(f"{GATED.name}.failed_status.p1: the log was sent another {named} than this tree's case")
    assert "\n" not in msg and msg.endswith(f"export it with the tree it ran at, {commit_of(read_eval_log(str(old)))}")
    assert tables(db) == before


def test_a_log_shown_another_prompt_is_diverged_on_a_rescore_by_this_tree(stub, tmp_path):
    db = tmp_path / "r.db"
    [run_id] = export_log(db, launched(stub, tmp_path, fam=variant(GATED, system="Keep the body short.")).location,
                          GATED)  # fmt: skip
    conn = store.connect(db)
    try:
        assert rescore.rescore_run(conn, run_id, GATED, commit="test") == 2
        sc = store.latest_scoring(conn, run_id)
        assert sc is not None
        rows = store.item_scores(conn, sc["scoring_id"])
    finally:
        conn.close()
    assert {(r["end_source"], r["passed"], r["detail"]) for r in rows} == {
        ("diverged", None, "the system prompt, ask or tools changed")
    }


def test_the_launchers_db_and_an_export_of_its_log_file_store_the_same_rows(stub, tmp_path, capsys):
    s = stub([(200, chat("OK")), *native_script(AUTH.trajectories("expired_token", P1)[0])])
    by_launcher = tmp_path / "launcher.db"
    assert main(["--family", "recover_auth", "--model", "qwen3.8-27b", "--path", "native", "--base-url", s.base_url,
                 "--log-dir", str(tmp_path / "logs"), "--config", str(CONFIG), "--cases", "expired_token",
                 "--db", str(by_launcher)]) == 0  # fmt: skip
    log = json.loads(capsys.readouterr().out)["log"]
    from_file = tmp_path / "file.db"
    export_log(from_file, log)
    a, b = tables(by_launcher), tables(from_file)
    assert a == b and set(a) >= {"fam_items", "fam_turns", "fam_calls", "fam_item_scores", "eval_runs"}
    assert "attachment://" not in json.dumps(a)


def test_the_table_marks_two_versions_for_runs_shown_different_prompts_exported_by_one_tree(stub, tmp_path):
    db = tmp_path / "r.db"
    export_log(db, launched(stub, tmp_path, fam=variant(GATED, system="Keep the body short."), model="m-a").location,
               GATED)  # fmt: skip
    export_log(db, launched(stub, tmp_path, model="m-b").location, GATED)
    out = subprocess.run([sys.executable, "-m", "nite_engine.table", "--db", str(db), "--width", "1000"],
                         capture_output=True, text=True).stdout  # fmt: skip
    assert "NOT THE SAME ITEMS: the runs differ on failed_status, one_high, quiet, two_highs_one_old" in out
    assert "  version 1: m-a" in out and "  version 2: m-b" in out
