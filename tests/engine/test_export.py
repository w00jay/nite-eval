"""The export, against the stub server on 127.0.0.1, on both tool paths.

Settings are read from `extra_body` on the native path and from the top level on the text path; timings are NULL
when the server sends none; a request cut off by the wall time is a row that is not a turn; the calls of an
over-cap or truncated turn are stored as not run; a call whose arguments do not parse is stored with its error.
Each epoch is a run of its own under plain item ids, `status` and `error` follow the legacy rows, a log is never
exported twice, the legacy `ResultsDB` opens what the export wrote, and a legacy run's report does not change
when a family run sits beside it.
"""

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.event import ModelEvent  # noqa: E402
from inspect_ai.log import EvalRevision, read_eval_log, write_eval_log  # noqa: E402

from nite_engine import store  # noqa: E402
from nite_engine.families.recover_auth import FAMILY, P1  # noqa: E402
from nite_engine.hook.export import ExportError, commit_of, export_log, settings_of  # noqa: E402
from nite_engine.hook.launch import main, make_model, run  # noqa: E402
from nite_eval.report import generate_report  # noqa: E402
from nite_eval.results_db import ResultsDB  # noqa: E402

from .hook_support import ENDS, REJECTION, alerts_family, chat, native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

CASE = "expired_token"
TRAJECTORY = FAMILY.trajectories(CASE, P1)[0]
ENTRY = {"name": "m", "chat_template_kwargs": {"reasoning_effort": "medium"}}
SCRIPTS = {"native": native_script, "text": text_script}


def launched(s, path, tmp_path, family=FAMILY, case=CASE, **kw):
    return run(family, make_model("m", path, s.base_url, ENTRY), tmp_path / "logs", cases=[case], **kw)


def exported(tmp_path, log, family=FAMILY):
    db = tmp_path / "r.db"
    return db, export_log(db, log, family)


def written(log, tmp_path, name):
    """The log, as changed in memory, written to a file of its own: the export reads logs only from files."""
    out = tmp_path / name
    out.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, str(out))
    return out


def rows(db, table, **where):
    conn = store.connect(db)
    clause = " AND ".join(f"{k} = ?" for k in where) or "1"
    return [dict(r) for r in conn.execute(f"SELECT * FROM {table} WHERE {clause}", list(where.values()))]


def snapshot(db):
    conn = store.connect(db)
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    return {t: sorted(map(tuple, conn.execute(f"SELECT * FROM {t}")), key=repr) for t in tables}


@pytest.mark.parametrize("path", ["native", "text"])
def test_settings_are_read_from_extra_body_on_native_and_the_top_level_on_text(path, stub, tmp_path):
    log = launched(stub(SCRIPTS[path](TRAJECTORY)), path, tmp_path)
    assert log.samples
    call = next(e for e in log.samples[0].events if isinstance(e, ModelEvent)).call
    assert call is not None
    request = call.request
    assert ("extra_body" in request) == (path == "native") and ("cache_prompt" in request) == (path == "text")
    db, [run_id] = exported(tmp_path, log)
    [r] = rows(db, "fam_runs")
    settings = json.loads(r["settings_json"])
    assert settings["cache_prompt"] is False and settings["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    assert settings["temperature"] == 0 and settings["max_tokens"] == FAMILY.build(CASE).limits.max_tokens
    assert not {"extra_body", "extra_headers", "messages", "tools", "model"} & set(settings)
    assert r["path"] == path and r["run_id"] == run_id
    [item] = rows(db, "fam_items")
    assert (item["tools_json"] is not None) == (path == "native") and item["ask"] == FAMILY.build(CASE).ask


def test_both_request_shapes_give_the_same_settings():
    native = {
        "model": "m",
        "messages": [],
        "tools": [],
        "temperature": 0,
        "max_tokens": 9,
        "tool_choice": "auto",
        "extra_headers": {"x-irid": "r"},
        "extra_body": {"cache_prompt": False, "chat_template_kwargs": {"a": 1}},
    }
    text = {"model": "m", "messages": [], "temperature": 0, "max_tokens": 9, "cache_prompt": False,
            "chat_template_kwargs": {"a": 1}}  # fmt: skip
    assert settings_of(native) == settings_of(text) | {"tool_choice": "auto"}


@pytest.mark.parametrize("path", ["native", "text"])
def test_timings_are_null_when_the_server_sends_none(path, stub, tmp_path):
    script = SCRIPTS[path](TRAJECTORY)
    timings = {"prompt_n": 598, "prompt_ms": 800.0, "predicted_n": 89, "predicted_ms": 2161.8, "cache_n": 0}
    script[0] = (200, script[0][1] | {"timings": timings})
    db, _ = exported(tmp_path, launched(stub(script), path, tmp_path))
    turns = sorted(rows(db, "fam_turns"), key=lambda t: t["seq"])
    assert {k: turns[0][k] for k in timings} == timings
    assert all(t[k] is None for t in turns[1:] for k in timings)
    assert all(t["prompt_tokens"] == 10 and t["completion_tokens"] == 5 for t in turns)
    [legacy] = rows(db, "task_results")
    assert legacy["predicted_n"] == 89 and legacy["prompt_tokens"] == 10 * len(turns)


def test_a_request_cut_off_by_the_wall_time_is_a_row_that_is_not_a_turn(stub, tmp_path):
    s = stub([native_script(TRAJECTORY)[0], (200, chat("late"), 3)])
    db, _ = exported(tmp_path, launched(s, "native", tmp_path, wall_seconds=1))
    turns = sorted(rows(db, "fam_turns"), key=lambda t: t["seq"])
    assert [t["turn"] for t in turns] == [1, None]
    assert "cancelled" in turns[1]["error"] and turns[1]["text"] is None and turns[1]["n_calls"] == 0
    [legacy] = rows(db, "task_results")
    assert legacy["status"] == "failed" and legacy["error"] == "time_limit" and legacy["weighted_score"] is None
    [item] = rows(db, "fam_items")
    assert json.loads(item["limits_json"])["wall_seconds"] == 1  # the launch's override, not the case's own


@pytest.mark.parametrize("path", ["native", "text"])
@pytest.mark.parametrize("end", ["call_cap", "truncated"])
def test_the_calls_of_an_over_cap_or_truncated_turn_are_stored_as_not_run(end, path, stub, tmp_path):
    limits, traj = ENDS[end]
    fam = alerts_family(limits=limits)
    db, _ = exported(tmp_path, launched(stub(SCRIPTS[path](traj)), path, tmp_path, family=fam, case="ok"), fam)
    [score] = rows(db, "fam_item_scores")
    assert score["end_reason"] == end
    calls = sorted(rows(db, "fam_calls"), key=lambda c: (c["turn"], c["call_index"]))
    last = max(c["turn"] for c in calls)
    assert [c["ran"] for c in calls if c["turn"] == last] == [0] * len(traj[last - 1].calls)
    assert all(c["ran"] == 1 and c["result_json"] for c in calls if c["turn"] < last)
    assert all(c["result_json"] is None and c["ok"] is None for c in calls if c["turn"] == last)
    [t] = [t for t in rows(db, "fam_turns") if t["turn"] == last]
    assert t["truncated"] == (end == "truncated") and (t["finish_reason"] == "length") == (end == "truncated")


def test_a_call_whose_arguments_do_not_parse_is_stored_with_its_error(stub, tmp_path):
    broken = chat(None, [("search", {})], turn=1)
    broken["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"server": "notion", "query": '
    s = stub([(200, broken), *native_script(TRAJECTORY)[:-1], (200, chat(TRAJECTORY[-1].text, turn=9))])
    db, _ = exported(tmp_path, launched(s, "native", tmp_path))
    first = next(c for c in rows(db, "fam_calls") if c["turn"] == 1)
    assert first["parse_error"] and first["ran"] == 1 and first["ok"] == 0 and first["error"] == "invalid_args"
    assert "arguments must be a JSON object" in first["result_json"]


def test_two_epochs_of_one_launch_are_two_runs_under_plain_item_ids(stub, tmp_path):
    db, ids = exported(tmp_path, launched(stub(native_script(TRAJECTORY) * 2), "native", tmp_path, epochs=2))
    assert len(ids) == 2 and ids[1] == ids[0] + "-e2"
    assert sorted((r["run_id"], r["epoch"]) for r in rows(db, "fam_runs")) == [(ids[0], 1), (ids[1], 2)]
    assert {(r["run_id"], r["task_id"]) for r in rows(db, "task_results")} == {
        (i, f"recover_auth.{CASE}.p1") for i in ids
    }


def test_status_and_error_are_stored_as_the_legacy_rows_store_them(stub, tmp_path):
    answered = launched(stub(native_script(TRAJECTORY[:3]) + [(200, chat("It is pg_4417."))]), "native", tmp_path)
    refused = launched(stub([native_script(TRAJECTORY)[0], (500, REJECTION)]), "native", tmp_path)
    faulted = launched(stub([native_script(TRAJECTORY)[0], (503, {"error": {"message": "busy"}})]), "native",
                       tmp_path)  # fmt: skip
    got = {}
    for name, log in (("answered", answered), ("refused", refused), ("faulted", faulted)):
        db, _ = exported(tmp_path / name, log)
        [legacy], [score] = rows(db, "task_results"), rows(db, "fam_item_scores")
        got[name] = (legacy["status"], legacy["error"], legacy["weighted_score"], score["kind"], score["passed"])
    assert got["answered"] == ("completed", None, None, "answered", 0)
    assert got["refused"][0] == "failed" and got["refused"][1].startswith("malformed_output: ")
    assert got["refused"][2:] == (None, "model_failure", 0)
    assert got["faulted"][0] == "failed" and got["faulted"][1].startswith("harness_fault: ")
    assert got["faulted"][2:] == (None, "harness_fault", None)


def test_a_log_is_never_exported_twice_and_the_refusal_changes_nothing(stub, tmp_path):
    log = launched(stub(native_script(TRAJECTORY)), "native", tmp_path)
    db, _ = exported(tmp_path, log)
    before = snapshot(db)
    with pytest.raises(ExportError, match="already exported"):
        export_log(db, log, FAMILY)
    with pytest.raises(ExportError, match="already exported"):
        export_log(db, read_eval_log(log.location, resolve_attachments=True), FAMILY)
    assert snapshot(db) == before


def test_the_live_scorings_commit_comes_from_the_log_and_says_when_it_was_dirty(stub, tmp_path):
    log = launched(stub(native_script(TRAJECTORY)), "native", tmp_path)
    log.eval.revision = EvalRevision(type="git", origin="o", commit="abc1234", dirty=True)
    assert commit_of(log) == "abc1234+dirty"
    db, _ = exported(tmp_path, written(log, tmp_path, "dirty.eval"))
    assert [r["harness_commit"] for r in rows(db, "fam_scorings")] == ["abc1234+dirty"]
    log.eval.revision = EvalRevision(type="git", origin="o", commit="abc1234", dirty=False)
    assert commit_of(log) == "abc1234"


def legacy_run(db):
    rdb = ResultsDB(db)
    rdb.create_run("run-legacy", ["m"], {"k": 1})
    rdb.register_tasks("run-legacy", ["m"], [("research_x_easy_01", "research", "easy")])
    rdb.save_task_result(
        "run-legacy",
        "m",
        "research_x_easy_01",
        final_response="answer",
        total_turns=2,
        total_tool_calls=1,
        total_latency_ms=10.0,
        reached_max_turns=False,
        weighted_score=0.75,
    )
    rdb.save_score("run-legacy", "m", "research_x_easy_01", "accuracy", "checklist", 0.75, 0.75, 1.0)
    rdb.finish_run("run-legacy")  # fmt: skip
    rdb.close()


def test_the_legacy_results_db_opens_what_the_export_wrote(stub, tmp_path):
    db, [run_id] = exported(tmp_path, launched(stub(native_script(TRAJECTORY)), "native", tmp_path))
    rdb = ResultsDB(db)
    assert rdb.get_run_status(run_id) == "completed"
    assert rdb.get_run_summary(run_id)["m"]["total"] == 1
    [score] = rdb.get_model_scores(run_id, "m")
    assert score["dimension"] == "family" and score["weighted_score"] is None and score["status"] == "completed"
    rdb.close()


def test_a_legacy_runs_report_is_the_same_with_a_family_run_beside_it(stub, tmp_path):
    alone, beside = tmp_path / "alone.db", tmp_path / "beside.db"
    legacy_run(alone)
    shutil.copy(alone, beside)
    run_ids = export_log(beside, launched(stub(native_script(TRAJECTORY)), "native", tmp_path), FAMILY)
    a, b = ResultsDB(alone), ResultsDB(beside)
    assert generate_report(a, "run-legacy") == generate_report(b, "run-legacy")
    keep = "SELECT * FROM task_results WHERE run_id = 'run-legacy'"
    assert a._conn.execute(keep).fetchall() == b._conn.execute(keep).fetchall()
    assert b.get_run_status(run_ids[0]) == "completed" and "research" in generate_report(a, "run-legacy")


CONFIG = Path(__file__).resolve().parents[2] / "config" / "eval_config.yaml"
OUTAGE = FAMILY.trajectories("outage", P1)[0]


def cli(s, tmp_path, *extra):
    return main(["--family", "recover_auth", "--model", "qwen3.8-27b", "--path", "native", "--base-url", s.base_url,
                 "--log-dir", str(tmp_path / "logs"), "--config", str(CONFIG), *extra])  # fmt: skip


def test_main_exports_its_run_and_runs_only_what_is_owed_when_asked(stub, tmp_path, capsys):
    db = tmp_path / "r.db"
    s = stub([(200, chat("OK")), *native_script(TRAJECTORY), (503, {"error": {"message": "busy"}})])
    assert cli(s, tmp_path, "--db", str(db)) == 0
    first = json.loads(capsys.readouterr().out)
    assert len(first["runs"]) == 1 and [r["kind"] for r in first["items"]] == ["answered", "harness_fault"]
    conn = store.connect(db)
    assert store.owed(conn, "qwen3.8-27b") == ["recover_auth.outage.p1"]  # listed; nothing ran it
    again = stub([(200, chat("OK")), *native_script(OUTAGE)])
    assert cli(again, tmp_path, "--owed", str(db), "--db", str(db)) == 0
    second = json.loads(capsys.readouterr().out)
    assert [r["item_id"] for r in second["items"]] == ["recover_auth.outage.p1"] and second["runs"] != first["runs"]
    assert store.owed(conn, "qwen3.8-27b") == []
    idle = stub([(200, chat("OK"))])
    assert cli(idle, tmp_path, "--owed", str(db)) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "nothing_owed" and idle.bodies == []


def test_owed_and_cases_together_are_refused_before_anything_is_sent(stub, tmp_path, capsys):
    idle = stub([(200, chat("OK"))])
    with pytest.raises(SystemExit) as e:
        cli(idle, tmp_path, "--owed", str(tmp_path / "r.db"), "--cases", "outage")
    assert e.value.code == 2 and "not allowed with" in capsys.readouterr().err and idle.bodies == []


def test_a_live_scoring_keeps_the_engine_epoch_the_run_was_scored_under(stub, tmp_path):
    log = launched(stub(native_script(TRAJECTORY)), "native", tmp_path)
    assert log.samples
    assert log.samples[0].store["nite_engine"]["engine_epoch"] == store.ENGINE_EPOCH == 2
    db, [run_id] = exported(tmp_path / "now", log)
    assert [r["engine_epoch"] for r in rows(db, "fam_scorings")] == [2]
    for s in log.samples or []:
        del s.store["nite_engine"]["engine_epoch"]  # a log from before the record carried its epoch
    log.eval.eval_id = "olderlog-" + log.eval.eval_id
    old_db, [old_run] = exported(tmp_path / "old", written(log, tmp_path, "old/old.eval"))
    assert [r["engine_epoch"] for r in rows(old_db, "fam_scorings")] == [1]
    assert store.family_score(store.connect(old_db), old_run)["score"] is None  # not current until re-scored
