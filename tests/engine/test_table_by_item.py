"""The table reads a model's family item by item across its runs, as the home and the regression check do.

No model and no Inspect log: each run is stored by `test_home.add_run`. Two layouts make a family's items sit in
more than one run: an intake, whose smoke step runs one case in a launch of its own, and a home, which takes each
item's latest run.
"""

import sqlite3

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import store  # noqa: E402
from nite_eval.results_db import ResultsDB  # noqa: E402

from .test_home import FAIL, GATED, PASS, T1, T2, T3, add_run, all_pass  # noqa: E402
from .test_table import block, row, table  # noqa: E402

SMOKED = "quiet"  # the family's twin case
REST = {c: PASS for c in GATED.cases if c != SMOKED}


def split(path, model="m", rest=None):
    """An intake's two runs of the family: the smoke step's one case, then the family's launch without it."""
    add_run(path, f"smoke-{model}", GATED, {SMOKED: PASS}, model=model, started=T1)
    add_run(path, f"rest-{model}", GATED, REST if rest is None else rest, model=model, started=T2)


def test_a_family_whose_cases_sit_in_two_runs_has_a_score_marked_and_both_runs_named(tmp_path):
    path = tmp_path / "r.db"
    split(path, rest=REST | {"failed_status": FAIL})
    rc, out, err = table(path, "--form", "narrow", "--width", "1000")
    body = block(out, GATED.name)
    assert rc == 0 and err == "" and "inc" not in row(body, "family score")
    assert row(body, "family score") == ["0.667+"] and row(out.split("\n\n")[2], GATED.name) == ["0.667+"]
    assert row(body, "base passed") == ["2/3"] and row(body, "twin passed") == ["1/1"]
    assert row(body, "passed of all") == ["3/4"]
    assert [row(body, c) for c in GATED.cases] == [["PASS"], ["out"], ["PASS"], ["PASS"]]
    shown = f"  m1 gated_alert: rest-m (seq 1): one_high, failed_status, two_highs_one_old; smoke-m (seq 1): {SMOKED}"
    assert shown in out and "Runs left out" not in out
    assert "+: a family score over items of more than one run of the model" in out


def test_a_later_run_of_one_case_replaces_that_case_alone(tmp_path):
    path = tmp_path / "r.db"
    add_run(path, "whole", GATED, all_pass(GATED), started=T1)
    add_run(path, "again", GATED, {"one_high": FAIL}, started=T2)
    rc, out, _ = table(path, "--form", "narrow", "--width", "1000")
    body = block(out, GATED.name)
    assert rc == 0 and row(body, "family score") == ["0.667+"]
    assert [row(body, c) for c in GATED.cases] == [["out"], ["PASS"], ["PASS"], ["PASS"]]
    assert "  m1 gated_alert: again (seq 1): one_high; whole (seq 1): failed_status, two_highs_one_old, quiet" in out
    assert "Runs left out" not in out


def test_a_later_whole_run_is_shown_alone_unmarked_and_the_earlier_ones_are_left_out(tmp_path):
    path = tmp_path / "r.db"
    split(path)
    add_run(path, "whole", GATED, all_pass(GATED) | {"one_high": FAIL}, started=T3)
    rc, out, _ = table(path, "--form", "narrow", "--width", "1000")
    assert rc == 0 and row(block(out, GATED.name), "family score") == ["0.667"] and "+:" not in out
    assert "  m1 gated_alert: whole (seq 1)\n" in out
    assert out[out.index("Runs left out") :].splitlines()[1:3] == [
        "  smoke-m (m, gated_alert): shown instead whole",
        "  rest-m (m, gated_alert): shown instead whole",
    ]


def test_one_model_in_two_runs_beside_one_in_a_whole_run_is_the_same_items(tmp_path):
    path = tmp_path / "r.db"
    add_run(path, "a-whole", GATED, all_pass(GATED), model="a")  # columns are in the order the runs ran
    split(path, model="b")
    rc, out, _ = table(path, "--form", "narrow")
    assert rc == 0 and row(block(out, GATED.name), "family score") == ["1.000", "1.000+"]
    assert "NOT THE SAME ITEMS" not in out and "items version" not in out


def test_an_item_at_another_hash_taken_from_an_earlier_run_is_marked_as_other_items(tmp_path):
    path = tmp_path / "r.db"
    add_run(path, "whole-a", GATED, all_pass(GATED), model="a")
    add_run(path, "old-b", GATED, {SMOKED: PASS}, model="b", started=T1, stale=True)
    add_run(path, "rest-b", GATED, REST, model="b", started=T2)
    rc, out, _ = table(path, "--form", "narrow", "--width", "1000")
    assert rc == 0 and f"NOT THE SAME ITEMS: the runs differ on {SMOKED}; the scores" in out
    assert "  version 1: m1" in out and "  version 2: m2" in out


def test_a_scoring_by_number_is_refused_for_a_family_shown_from_two_runs_unless_one_run_is_named(tmp_path):
    path = tmp_path / "r.db"
    split(path)
    rc, out, err = table(path, "--scoring", "1")
    assert rc == 1 and out == "" and err.count("\n") == 1
    assert "--scoring reads one run" in err and "rest-m, smoke-m" in err and "--run" in err
    rc, out, _ = table(path, "--run", "rest-m", "--scoring", "1", "--form", "narrow")
    assert rc == 0 and row(block(out, GATED.name), "family score") == ["inc"]
    assert row(block(out, GATED.name), SMOKED) == ["-"]


def test_an_earlier_run_with_no_scoring_at_this_engine_epoch_gives_no_item(tmp_path):
    path = tmp_path / "r.db"
    split(path)
    conn = sqlite3.connect(path)
    with conn:  # a scoring is append-only in the store; this file is the test's own
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'fam_scorings'"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("UPDATE fam_scorings SET engine_epoch = engine_epoch - 1 WHERE run_id = 'smoke-m'")
    conn.close()
    rc, out, _ = table(path, "--form", "narrow", "--width", "1000")
    body = block(out, GATED.name)
    assert rc == 0 and row(body, "family score") == ["inc"] and row(body, SMOKED) == ["-"]
    assert "  m1 gated_alert: rest-m (seq 1)\n" in out
    assert "  smoke-m (m, gated_alert): shown instead rest-m" in out


def test_a_run_with_two_items_of_one_case_is_refused_as_the_family_score_refuses_it(tmp_path):
    path, second = tmp_path / "r.db", f"{GATED.name}.{SMOKED}.p2"
    add_run(path, "whole", GATED, all_pass(GATED))
    db = ResultsDB(path)
    db.register_tasks("whole", ["m"], [(second, "family", "base")])
    db.close()
    conn = store.connect(path)
    with conn:
        store.insert(conn, "fam_items", {"run_id": "whole", "model_name": "m", "task_id": second,
                                         "family": GATED.name, "case_name": SMOKED, "paramset": "p2",
                                         "ability": GATED.ability, "twin": 1, "item_hash": "h2",
                                         "prompt_hash": "p2"})  # fmt: skip
    rows = [{"model_name": "m", "task_id": t, "end_reason": "answered", "kind": "answered", "passed": 0,
             "end_source": "replayed"} for t in (*(f"{GATED.name}.{c}.p1" for c in GATED.cases), second)]  # fmt: skip
    store.add_scoring(conn, "whole", "rescore", "c", rows)
    with pytest.raises(store.StoreError, match=f"case '{SMOKED}' has more than one item"):
        store.family_score(conn, "whole")
    conn.close()
    rc, out, err = table(path)
    assert rc == 1 and out == "" and err.count("\n") == 1
    assert f"whole: case '{SMOKED}' has more than one item; parameter sets are not built" in err
