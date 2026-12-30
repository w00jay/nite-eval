"""The engine's tables, without Inspect: the legacy code makes the file, a run holds each item once, every
`fam_*` table is append-only, a family score comes from the latest scoring at the current engine epoch with
excluded items out of its denominators and two items of one case refused, `owed` lists a harness fault until a
later run of the item is not one, a scoring's harness commit says when the checkout was dirty (a changed tracked
file, or an untracked file under `src/`), and a show writes nothing."""

import hashlib
import json
import sqlite3
import subprocess

import pytest

from nite_engine import rescore, store
from nite_eval.results_db import ResultsDB

BASE, TWIN = "fix", "outage"


def make_db(tmp_path):
    path = tmp_path / "r.db"
    ResultsDB(path).close()
    return path


def add_run(path, run_id, results, model="m", started="2026-12-24T01:00:00+00:00", commit="abc"):
    """`results` maps case -> (end, kind, passed); writes the legacy rows, the item rows and a live scoring."""
    db = ResultsDB(path)
    db.create_run(run_id, [model])
    db.register_tasks(run_id, [model], [(f"f.{c}.p1", "family", "base") for c in results])
    db.finish_run(run_id, "completed")  # as the export leaves a run: the readers take no other
    db.close()
    conn = store.connect(path)
    with conn:
        store.insert(conn, "fam_runs", {"run_id": run_id, "family": "f", "model_name": model, "epoch": 1,
                                        "path": "native", "started": started, "log_path": "x.eval", "eval_id": "e",
                                        "cases_json": json.dumps({BASE: False, TWIN: True})})  # fmt: skip
        for c in results:
            store.insert(conn, "fam_items", {"run_id": run_id, "model_name": model, "task_id": f"f.{c}.p1",
                                             "family": "f", "case_name": c, "paramset": "p1", "ability": "persistence",
                                             "twin": int(c == TWIN), "item_hash": "h", "prompt_hash": "p"})  # fmt: skip
            key = {"run_id": run_id, "model_name": model, "task_id": f"f.{c}.p1"}
            store.insert(conn, "fam_turns", key | {"seq": 1, "turn": 1, "text": "", "n_calls": 1, "truncated": 0})
            store.insert(conn, "fam_calls", key | {"turn": 1, "call_index": 0, "tool": "t", "ran": 1})
    rows = [{"model_name": model, "task_id": f"f.{c}.p1", "end_reason": e, "kind": k, "passed": p,
             "end_source": "live", "checks": [{"id": "ok", "kind": "outcome", "ability": "persistence",
                                               "passed": bool(p), "detail": ""}] if p is not None else []}
            for c, (e, k, p) in results.items()]  # fmt: skip
    store.add_scoring(conn, run_id, "live", commit, rows)
    return conn


PASS, FAIL, FAULT = ("answered", "answered", 1), ("answered", "answered", 0), ("world_error", "harness_fault", None)


def test_the_store_refuses_a_file_the_legacy_code_did_not_make(tmp_path):
    with pytest.raises(store.StoreError, match="does not exist"):
        store.connect(tmp_path / "none.db")
    bare = tmp_path / "bare.db"
    sqlite3.connect(bare).close()
    with pytest.raises(store.StoreError, match="legacy ResultsDB"):
        store.connect(bare)


def test_the_engine_defines_no_legacy_table():
    made = {line.split()[5] for line in store.SCHEMA.splitlines() if line.startswith("CREATE TABLE")}
    assert made == set(store.TABLES) and all(t.startswith("fam_") for t in made)


def test_a_run_holds_each_item_once(tmp_path):
    conn = add_run(make_db(tmp_path), "fam-1", {BASE: PASS})
    row = dict(conn.execute("SELECT * FROM fam_items").fetchone())
    with pytest.raises(sqlite3.IntegrityError):
        store.insert(conn, "fam_items", row)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO task_results (run_id, model_name, task_id, dimension, difficulty) "
                     "VALUES ('fam-1', 'm', 'f.fix.p1', 'family', 'base')")  # fmt: skip
    assert row["task_id"] == "f.fix.p1"


@pytest.mark.parametrize("table", store.TABLES)
def test_every_engine_table_refuses_an_update_or_a_delete(tmp_path, table):
    conn = add_run(make_db(tmp_path), "fam-1", {BASE: PASS, TWIN: PASS})
    assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0  # a row trigger needs a row
    col = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")][-1]
    for sql in (f"UPDATE {table} SET {col} = {col}", f"DELETE FROM {table}"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(sql)


def test_the_family_score_is_base_share_times_twin_share_with_faults_out_of_the_denominators(tmp_path):
    path = make_db(tmp_path)
    assert store.family_score(add_run(path, "a", {BASE: PASS, TWIN: PASS}), "a")["score"] == 1.0
    assert store.family_score(add_run(path, "b", {BASE: PASS, TWIN: FAIL}), "b")["score"] == 0.0
    c = store.family_score(add_run(path, "c", {BASE: PASS, TWIN: FAULT}), "c")
    assert c["score"] is None and c["excluded"] == 1 and c["twin"] == [0, 0]
    d = store.family_score(add_run(path, "d", {BASE: PASS}), "d")
    assert d["score"] is None and d["missing"] == [TWIN]


def test_the_family_score_reads_the_latest_scoring_at_the_current_engine_epoch(tmp_path, monkeypatch):
    conn = add_run(make_db(tmp_path), "a", {BASE: PASS, TWIN: FAIL})  # its live scoring, at the current epoch
    rows = [{"model_name": "m", "task_id": f"f.{c}.p1", "end_reason": "answered", "kind": "answered", "passed": 1,
             "end_source": "replayed"} for c in (BASE, TWIN)]  # fmt: skip
    assert store.ENGINE_EPOCH == 2
    assert store.add_scoring(conn, "a", "rescore", "c2", rows, epoch=1) == 2  # later, but under an older epoch
    first = store.family_score(conn, "a")
    assert first["seq"] == 1 and first["score"] == 0.0
    assert store.add_scoring(conn, "a", "rescore", "c3", rows) == 3
    latest = store.family_score(conn, "a")
    assert latest["seq"] == 3 and latest["score"] == 1.0
    monkeypatch.setattr(store, "ENGINE_EPOCH", 3)  # read when called: nothing is at epoch 3 yet
    assert store.family_score(conn, "a")["score"] is None
    assert [r["engine_epoch"] for r in conn.execute("SELECT engine_epoch FROM fam_scorings ORDER BY seq")] == [2, 1, 2]


def test_an_excluded_item_is_owed_until_a_later_run_of_it_is_not_a_fault(tmp_path):
    path = make_db(tmp_path)
    conn = add_run(path, "r1", {BASE: PASS, TWIN: FAULT}, started="2026-12-24T01:00:00+00:00")
    assert store.owed(conn, "m") == ["f.outage.p1"] and store.owed(conn, "other") == []
    add_run(path, "r2", {TWIN: FAULT}, started="2026-12-24T02:00:00+00:00")
    assert store.owed(conn, "m") == ["f.outage.p1"]
    add_run(path, "r3", {TWIN: FAIL}, started="2026-12-24T03:00:00+00:00")
    assert store.owed(conn, "m") == []
    assert conn.execute("SELECT COUNT(*) FROM fam_runs").fetchone()[0] == 3  # listing owed items ran nothing


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_a_scorings_harness_commit_says_when_the_checkout_was_dirty(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "a.txt").write_text("a")
    git(repo, "add", "a.txt")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "a")
    clean = rescore.harness_commit(repo)
    assert len(clean) == 40 and "+" not in clean
    (repo / "a.txt").write_text("b")
    assert rescore.harness_commit(repo) == clean + "+dirty"
    assert rescore.harness_commit(tmp_path / "not-a-repo") == "unknown"


def test_an_untracked_file_outside_src_leaves_the_checkout_clean_and_one_under_src_does_not(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "src" / "a.py").write_text("a")
    git(repo, "add", "src/a.py")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "a")
    clean = rescore.harness_commit(repo)
    (repo / "stray.txt").write_text("x")
    assert rescore.harness_commit(repo) == clean, "an untracked file outside src/ cannot change a score"
    (repo / "src" / "new_family.py").write_text("x")
    assert rescore.harness_commit(repo) == clean + "+dirty", "an untracked module under src/ can"


def test_two_items_of_one_case_in_a_run_are_refused_by_the_family_score(tmp_path):
    path = make_db(tmp_path)
    conn = add_run(path, "a", {BASE: PASS, TWIN: PASS})
    db = ResultsDB(path)
    db.register_tasks("a", ["m"], [("f.fix.p2", "family", "base")])
    db.close()
    with conn:
        store.insert(conn, "fam_items", {"run_id": "a", "model_name": "m", "task_id": "f.fix.p2", "family": "f",
                                         "case_name": BASE, "paramset": "p2", "ability": "persistence", "twin": 0,
                                         "item_hash": "h2", "prompt_hash": "p2"})  # fmt: skip
    rows = [{"model_name": "m", "task_id": t, "end_reason": "answered", "kind": "answered", "passed": 1,
             "end_source": "replayed"} for t in ("f.fix.p1", "f.fix.p2", "f.outage.p1")]  # fmt: skip
    store.add_scoring(conn, "a", "rescore", "c", rows)
    with pytest.raises(store.StoreError, match="case 'fix' has more than one item"):
        store.family_score(conn, "a")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_show_writes_nothing_to_a_file_with_family_runs_or_to_a_legacy_only_file(tmp_path, capsys):
    path = make_db(tmp_path)
    add_run(path, "a", {BASE: PASS, TWIN: FAIL}).close()
    before, files = digest(path), sorted(p.name for p in tmp_path.iterdir())
    assert rescore.main(["--db", str(path), "--show", "--all"]) == 0
    assert '"run_id": "a"' in capsys.readouterr().out
    assert digest(path) == before and sorted(p.name for p in tmp_path.iterdir()) == files
    legacy = tmp_path / "legacy" / "r.db"
    ResultsDB(legacy).close()
    before = digest(legacy)
    assert rescore.main(["--db", str(legacy), "--show", "--all"]) == 1
    assert "holds no family runs" in capsys.readouterr().err
    assert digest(legacy) == before
    assert not {r[0] for r in sqlite3.connect(legacy).execute("SELECT name FROM sqlite_master")} & set(store.TABLES)


def test_a_show_refuses_a_file_with_writes_not_yet_checkpointed(tmp_path):
    path = make_db(tmp_path)
    add_run(path, "a", {BASE: PASS, TWIN: FAIL}).close()
    writer = sqlite3.connect(path)
    writer.execute("PRAGMA wal_autocheckpoint = 0")
    writer.execute("INSERT INTO eval_runs (run_id, started_at, models) VALUES ('later', 0, '[]')")
    writer.commit()
    with pytest.raises(store.StoreError, match="not yet checkpointed"):
        store.open_readonly(path)
    writer.close()
    assert store.open_readonly(path).execute("SELECT COUNT(*) FROM fam_runs").fetchone()[0] == 1
