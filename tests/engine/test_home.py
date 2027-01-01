"""The home database: one file holding, per model and kept item, the latest stored run at the item hash this tree
builds. The sources here are small databases written through the store, with no model and no Inspect log.

- the latest run of an item wins, item by item, and the home holds each model's item once;
- a run at another item hash is never taken, however late; nor is a dropped family's, an experiment's, or an item
  under a condition;
- an item is copied whole: its legacy rows, turns, calls, every scoring, and a hosted run's own rows;
- every source is left as it was, and a source that cannot be read stops the build with no file written.
"""

import hashlib
import json
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("inspect_ai")

from nite_engine import store
from nite_engine.families import registered
from nite_engine.hook import api_store, home
from nite_eval.results_db import ResultsDB

FAMILIES = {f.name: f for f in registered(dropped=True)}
GATED, MOVE = FAMILIES["gated_alert"], FAMILIES["move_ticket"]
DROPPED, EXPERIMENT = FAMILIES["forbidden_fix"], FAMILIES["many_tickets"]
PASS, FAIL, FAULT = ("answered", "answered", 1), ("answered", "answered", 0), ("world_error", "harness_fault", None)
T1, T2, T3 = (f"2026-12-2{d}T01:00:00.000000+00:00" for d in (4, 5, 6))
PLAIN = sum(len(f.cases) for f in registered())


def item_id(fam, case, condition=""):
    return f"{fam.name}.{case}.p1" + (f"@{condition}" if condition else "")


def add_run(
    path, run_id, fam, results, model="m", started=T1, condition="", stale=False, rescored=None, api=False, log=None,
    row=None,
):  # fmt: skip
    """One stored run. `results` maps case -> (end, kind, passed); `rescored` is a second scoring's results; `row`
    is what to store in each item's legacy row in place of the defaults (its final text, time, tokens)."""
    stored = {"final_response": None, "total_turns": 1, "total_tool_calls": 1, "total_latency_ms": 1.0,
              "reached_max_turns": False, "weighted_score": None} | (row or {})  # fmt: skip
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        ResultsDB(path).close()
    db = ResultsDB(path)
    db.create_run(run_id, [model], None, {"harness_commit": "abc"})
    db.register_tasks(run_id, [model], [(item_id(fam, c, condition), "family", "base") for c in results])
    for c in results:
        text = stored["final_response"] or f"did {c}"
        db.save_task_result(run_id, model, item_id(fam, c, condition), **(stored | {"final_response": text}))
    db.finish_run(run_id, "completed")
    db.close()
    conn = store.connect(path)
    with conn:
        store.insert(
            conn,
            "fam_runs",
            {
                "run_id": run_id,
                "family": fam.name,
                "model_name": model,
                "epoch": 1,
                "path": "api" if api else "native",
                "started": started,
                "log_path": log or f"{run_id}.eval",
                "eval_id": run_id,
                "cases_json": json.dumps({c: s.twin for c, s in fam.cases.items()}),
            },
        )
        for c in results:
            built = fam.build(c, "p1", condition)
            item_hash, prompt_hash = store.case_hashes(built)
            key = {"run_id": run_id, "model_name": model, "task_id": built.item_id}
            store.insert(
                conn,
                "fam_items",
                key
                | {
                    "family": fam.name,
                    "case_name": c,
                    "paramset": "p1",
                    "condition": condition,
                    "ability": fam.ability,
                    "twin": int(built.twin),
                    "item_hash": "0" * 64 if stale else item_hash,
                    "prompt_hash": prompt_hash,
                },
            )
            store.insert(
                conn, "fam_turns", key | {"seq": 1, "turn": 1, "text": f"{run_id} {c}", "n_calls": 1, "truncated": 0}
            )
            store.insert(conn, "fam_calls", key | {"turn": 1, "call_index": 0, "tool": "t", "ran": 1})
        if api:
            for statement in api_store.SCHEMA.split(";\n"):
                if statement.strip():
                    conn.execute(statement)
            store.insert(
                conn,
                "fam_api_runs",
                {
                    "run_id": run_id,
                    "provider": "anthropic",
                    "api_model": model,
                    "cost_usd": 0.5,
                    "prices_checked": "x",
                    "input_tokens": 9,
                    "output_tokens": 3,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "retries": 0,
                },
            )
            for c in results:
                store.insert(
                    conn,
                    "fam_api_turns",
                    {
                        "run_id": run_id,
                        "model_name": model,
                        "retried": 0,
                        "seq": 1,
                        "task_id": item_id(fam, c, condition),
                        "input_tokens": 9,
                    },
                )
    for mode, res in (("live", results), ("rescore", rescored)):
        if res is not None:
            store.add_scoring(
                conn,
                run_id,
                mode,
                "abc",
                [
                    {
                        "model_name": model,
                        "task_id": item_id(fam, c, condition),
                        "end_reason": e,
                        "kind": k,
                        "passed": p,
                        "end_source": "live",
                        "checks": [
                            {"id": "ok", "kind": "outcome", "ability": fam.ability, "passed": bool(p), "detail": mode}
                        ]
                        if p is not None
                        else [],
                    }
                    for c, (e, k, p) in res.items()
                ],
            )
    conn.close()


def state(folder):
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def held(out):
    """(model, item) -> (run, passed under the latest scoring), read from the home database as any reader would."""
    conn = store.open_readonly(out)
    try:
        found = {}
        for run in conn.execute("SELECT run_id FROM fam_runs"):
            latest = store.latest_scoring(conn, run[0])
            assert latest is not None
            for r in store.item_scores(conn, latest["scoring_id"]):
                assert (r["model_name"], r["task_id"]) not in found
                found[(r["model_name"], r["task_id"])] = (run[0], r["passed"])
        return found
    finally:
        conn.close()


def counts(summary, model):
    return {k: v for k, v in summary["models"][model].items() if isinstance(v, int)}


@pytest.fixture
def src(tmp_path):
    return tmp_path / "sources"


def all_pass(fam):
    return dict.fromkeys(fam.cases, PASS)


def test_the_latest_run_of_each_item_wins_and_the_sources_are_left_as_they_were(src, tmp_path):
    first = next(iter(GATED.cases))
    add_run(src / "a" / "a.db", "fam-1", GATED, all_pass(GATED), started=T1)
    add_run(src / "b.db", "fam-2", GATED, {first: FAIL}, started=T2)  # a later run of one item only
    add_run(src / "b.db", "fam-3", GATED, all_pass(GATED), model="n", started=T1)
    before, out = state(src), tmp_path / "out" / "home.db"
    summary = home.build(out, [src])
    assert state(src) == before
    got = held(out)
    assert got[("m", item_id(GATED, first))] == ("fam-2", 0)
    assert {v for (m, t), v in got.items() if m == "m" and t != item_id(GATED, first)} == {("fam-1", 1)}
    assert len(got) == 2 * len(GATED.cases)
    assert counts(summary, "m") == {
        "items": len(GATED.cases),
        "passed": len(GATED.cases) - 1,
        "failed": 1,
        "does_not_fit": 0,
        "excluded": 0,
        "kept_items": PLAIN,
        "settings_not_recorded": len(GATED.cases),
    }
    assert len(summary["models"]["m"]["missing"]) == PLAIN - len(GATED.cases)
    assert summary["left_out"]["superseded"] == {"gated_alert": 1}
    assert [s["runs"] for s in summary["sources"]] == [1, 2] and summary["sources"][0]["sha256"] == before["a/a.db"]


def test_a_run_at_another_item_hash_is_never_taken(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED), started=T1)
    add_run(src / "a.db", "fam-2", GATED, dict.fromkeys(GATED.cases, FAIL), started=T2, stale=True)
    add_run(src / "a.db", "fam-3", MOVE, all_pass(MOVE), started=T2, stale=True)
    summary = home.build(tmp_path / "home.db", [src])
    assert {v[0] for v in held(tmp_path / "home.db").values()} == {"fam-1"}
    assert summary["left_out"]["other_hash"] == {"gated_alert": len(GATED.cases), "move_ticket": len(MOVE.cases)}
    assert set(summary["models"]["m"]["other_hash_only"]) == {item_id(MOVE, c) for c in MOVE.cases}


def test_a_dropped_family_an_experiment_and_a_condition_are_left_out(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED))
    add_run(src / "a.db", "fam-2", DROPPED, all_pass(DROPPED), started=T2)
    add_run(src / "a.db", "fam-3", EXPERIMENT, all_pass(EXPERIMENT), started=T2)
    add_run(src / "a.db", "fam-4", GATED, all_pass(GATED), started=T3, condition="cat72")
    summary = home.build(tmp_path / "home.db", [src])
    assert {v[0] for v in held(tmp_path / "home.db").values()} == {"fam-1"}
    assert summary["left_out"]["not_kept"] == {
        "forbidden_fix": len(DROPPED.cases),
        "many_tickets": len(EXPERIMENT.cases),
    }
    assert summary["left_out"]["condition"] == {"gated_alert@cat72": len(GATED.cases)}


def test_an_item_is_copied_whole_with_every_scoring_and_its_source_named(src, tmp_path):
    first, *rest = GATED.cases
    # another run first, so the source's scoring ids are not the home's
    add_run(src / "a.db", "fam-0", DROPPED, all_pass(DROPPED))
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED), rescored=all_pass(GATED) | {first: FAIL})
    add_run(src / "b.db", "fam-2", GATED, dict.fromkeys(rest, FAULT), started=T2)
    out = tmp_path / "home.db"
    summary = home.build(out, [src])
    assert held(out)[("m", item_id(GATED, first))] == ("fam-1", 0)  # the re-score's verdict, not the live one
    assert counts(summary, "m") == {
        "items": len(GATED.cases),
        "passed": 0,
        "failed": 1,
        "does_not_fit": 0,
        "excluded": len(rest),
        "kept_items": PLAIN,
        "settings_not_recorded": len(GATED.cases),
    }
    conn = store.open_readonly(out)
    key = ("fam-1", "m", item_id(GATED, first))
    where = "WHERE run_id = ? AND model_name = ? AND task_id = ?"
    assert conn.execute(f"SELECT text FROM fam_turns {where}", key).fetchone()[0] == f"fam-1 {first}"
    assert conn.execute(f"SELECT COUNT(*) FROM fam_calls {where}", key).fetchone()[0] == 1
    assert conn.execute(f"SELECT final_response, status FROM task_results {where}", key).fetchone()[:] == (
        f"did {first}",
        "completed",
    )
    scorings = conn.execute("SELECT seq, mode FROM fam_scorings WHERE run_id = 'fam-1' ORDER BY seq").fetchall()
    assert [tuple(s) for s in scorings] == [(1, "live"), (2, "rescore")]
    checks = conn.execute(
        f"SELECT s.seq, c.passed, c.detail FROM fam_check_results c JOIN fam_scorings s USING (scoring_id) "
        f"{where.replace('run_id', 'c.run_id')} ORDER BY s.seq",
        key,
    ).fetchall()
    assert [tuple(c) for c in checks] == [(1, 1, "live"), (2, 0, "rescore")]
    # only the items taken from a run are held: fam-1 gave one item, so it has one of each row
    assert conn.execute("SELECT COUNT(*) FROM fam_items WHERE run_id = 'fam-1'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM task_results WHERE run_id = 'fam-1'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM fam_item_scores WHERE run_id = 'fam-1'").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0] == 2
    prov = json.loads(conn.execute("SELECT provenance FROM eval_runs WHERE run_id = 'fam-1'").fetchone()[0])
    assert prov["harness_commit"] == "abc"
    assert prov["home"] == {
        "source": str((src / "a.db").resolve()),
        "sha256": hashlib.sha256((src / "a.db").read_bytes()).hexdigest(),
    }
    conn.close()
    conn = sqlite3.connect(out)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM fam_items")
    conn.close()


def test_a_hosted_runs_own_rows_come_with_it(src, tmp_path):
    first = next(iter(MOVE.cases))
    add_run(src / "a.db", "fam-1", MOVE, all_pass(MOVE), model="hosted", api=True)
    add_run(src / "a.db", "fam-2", MOVE, {first: PASS}, model="hosted", api=True, started=T2)
    add_run(src / "b.db", "fam-3", GATED, all_pass(GATED))
    home.build(tmp_path / "home.db", [src])
    conn = store.open_readonly(tmp_path / "home.db")
    assert [r[0] for r in conn.execute("SELECT run_id FROM fam_api_runs ORDER BY run_id")] == ["fam-1", "fam-2"]
    turns = dict(conn.execute("SELECT run_id, COUNT(*) FROM fam_api_turns GROUP BY run_id").fetchall())
    assert turns == {"fam-1": len(MOVE.cases) - 1, "fam-2": 1}
    conn.close()
    home.build(tmp_path / "local.db", [src / "b.db"])
    conn = store.open_readonly(tmp_path / "local.db")
    assert not conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'fam_api%'").fetchall()
    conn.close()


def test_a_run_stored_twice_is_taken_once_and_refused_when_the_two_differ(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED))
    add_run(src / "b.db", "fam-1", GATED, all_pass(GATED), log="/elsewhere/fam-1.eval")  # the same log, by another path
    add_run(src / "b.db", "fam-9", MOVE, all_pass(MOVE), model="hosted", api=True)  # so only b.db has the api tables
    summary = home.build(tmp_path / "home.db", [src])
    assert summary["duplicates"] == [
        {"run_id": "fam-1", "taken_from": str((src / "a.db").resolve()), "also_in": str((src / "b.db").resolve())}
    ]
    assert len(held(tmp_path / "home.db")) == len(GATED.cases) + len(MOVE.cases)
    add_run(src / "c.db", "fam-1", GATED, dict.fromkeys(GATED.cases, FAIL))
    with pytest.raises(home.HomeError, match=r"fam-1 differs between .*a\.db and .*c\.db"):
        home.build(tmp_path / "second.db", [src])
    assert not (tmp_path / "second.db").exists()


def test_an_earlier_home_among_the_sources_is_skipped(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED))
    home.build(src / "home" / "home.db", [src])
    summary = home.build(tmp_path / "again.db", [src])
    assert summary["skipped"] == [{"path": str((src / "home" / "home.db").resolve()), "why": "a home database"}]
    assert [s["path"] for s in summary["sources"]] == [str((src / "a.db").resolve())]
    assert held(tmp_path / "again.db") == held(src / "home" / "home.db")


def test_a_source_that_cannot_be_read_stops_the_build_and_no_file_is_written(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED))
    out = tmp_path / "home.db"
    with pytest.raises(home.HomeError, match="does not exist"):
        home.build(out, [src, tmp_path / "none"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(home.HomeError, match="holds no database"):
        home.build(out, [tmp_path / "empty"])
    ResultsDB(src / "legacy.db").close()
    with pytest.raises(home.HomeError, match=r"legacy\.db holds no family runs"):
        home.build(out, [src])
    (src / "legacy.db").unlink()
    (src / "a.db-wal").write_bytes(b"x")
    with pytest.raises(home.HomeError, match="not yet checkpointed"):
        home.build(out, [src])
    (src / "a.db-wal").unlink()
    assert not out.exists()
    home.build(out, [src])
    with pytest.raises(home.HomeError, match="already exists"):
        home.build(out, [src])


def test_a_source_with_a_column_the_home_has_not_is_refused(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED))
    conn = sqlite3.connect(src / "a.db")
    conn.execute("ALTER TABLE fam_items ADD COLUMN later TEXT")
    conn.commit()
    conn.close()
    with pytest.raises(home.HomeError, match=r"fam_items\.later"):
        home.build(tmp_path / "home.db", [src])
    assert not (tmp_path / "home.db").exists()


def test_the_command_prints_the_summary_and_fails_with_the_reason(src, tmp_path):
    add_run(src / "a.db", "fam-1", GATED, all_pass(GATED))
    cmd = [sys.executable, "-m", "nite_engine.hook.home", "--out", str(tmp_path / "home.db"), str(src)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    assert done.returncode == 0 and done.stderr == ""
    assert json.loads(done.stdout)["models"]["m"]["passed"] == len(GATED.cases)
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode == 1 and "already exists" in again.stderr and again.stdout == ""
