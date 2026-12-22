"""Run health: the checks that keep a broken run from reading as a clean one."""

import json
import tempfile

from nite_eval.report import generate_report
from nite_eval.results_db import ResultsDB
from nite_eval.run_health import HealthThresholds, assess_run_health

TASKS = [
    ("r1", "research", "easy"),
    ("r2", "research", "hard"),
    ("c1", "coding", "easy"),
    ("c2", "coding", "hard"),
]


def _db(models=("m",)) -> ResultsDB:
    db = ResultsDB(tempfile.mktemp(suffix=".db"))
    db.create_run("run-1", list(models))
    db.register_tasks("run-1", list(models), TASKS)
    return db


def _done(db, task_id, model="m", score=0.8, error=None):
    db.save_task_result(
        run_id="run-1",
        model_name=model,
        task_id=task_id,
        final_response="" if error else "ok",
        total_turns=1,
        total_tool_calls=0,
        total_latency_ms=1.0,
        reached_max_turns=False,
        weighted_score=0.0 if error else score,
        error=error,
    )


def _judge(db, task_id, error=None, model="m", dim="quality"):
    db.save_score(
        run_id="run-1",
        model_name=model,
        task_id=task_id,
        dimension=dim,
        method="judge_rubric",
        raw_score=None if error else 4,
        normalized=0.0 if error else 0.75,
        weight=0.0 if error else 1.0,
        details={"error": error} if error else {"reasoning": "fine"},
    )


def test_clean_run_is_healthy():
    db = _db()
    for t, _, _ in TASKS:
        _done(db, t)
        _judge(db, t)
    health = assess_run_health(db, "run-1")
    assert health.healthy, health.problems
    assert "**Run health:** OK" in generate_report(db, "run-1")


def test_missing_sandbox_image_is_flagged():
    # run-20261204-060611: every coding task failed on a pruned image.
    db = _db()
    _done(db, "r1")
    _done(db, "r2")
    _done(db, "c1", error="sandbox_unavailable: pull access denied for nite-eval-go")
    _done(db, "c2", error="sandbox_unavailable: pull access denied for nite-eval-go")
    health = assess_run_health(db, "run-1")
    assert not health.healthy
    text = " | ".join(health.problems)
    assert "every coding task failed" in text
    assert "sandbox_unavailable" in text
    # 2 of 4 failed is over the default 25%.
    assert "2 of 4 attempted tasks failed" in text
    report = generate_report(db, "run-1")
    assert "## Run health: UNHEALTHY" in report
    # The verdict comes before the score table, where it cannot be scrolled past.
    assert report.index("Run health") < report.index("## Summary")


def test_model_skipped_on_warm_up_is_flagged():
    db = _db(models=("a", "b"))
    for t, _, _ in TASKS:
        _done(db, t, model="a")
    # Model b never warmed up: its tasks stay pending.
    health = assess_run_health(db, "run-1")
    assert not health.healthy
    assert any(p.startswith("b: 4 task(s) never finished") for p in health.problems)


def test_judge_error_rate_over_limit():
    db = _db()
    for t, _, _ in TASKS:
        _done(db, t)
    _judge(db, "r1", error="all_3_runs_failed")
    _judge(db, "r2")
    _judge(db, "c1")
    _judge(db, "c2")
    health = assess_run_health(db, "run-1")
    assert any("1 of 4 judge calls failed" in p for p in health.problems)
    # Looser limits from config let it pass. Both: the failed row is also 3 of 12
    # judge calls, over change 6's 2% line (test_run_health_judgments.py).
    loose = HealthThresholds.from_config({"health": {"max_judge_error_rate": 0.5, "max_failed_judgment_rate": 0.5}})
    assert assess_run_health(db, "run-1", loose).healthy
    only_rows = HealthThresholds.from_config({"health": {"max_judge_error_rate": 0.5}})
    assert any("failed judgments: 3 of 12" in p for p in assess_run_health(db, "run-1", only_rows).problems)


def test_single_model_failure_under_limit_is_not_flagged():
    # One task the model got wrong is a result, not a broken run.
    db = _db()
    _done(db, "r1", error="max_turns_without_answer")
    for t in ("r2", "c1", "c2"):
        _done(db, t)
    assert assess_run_health(db, "run-1").healthy


def test_unhandled_exception_is_flagged_even_alone():
    db = _db()
    _done(db, "r1", error="unhandled exception")
    for t in ("r2", "c1", "c2"):
        _done(db, t)
    health = assess_run_health(db, "run-1")
    assert health.problems == ["1 task(s) failed with a harness error: unhandled exception"]


def test_thresholds_default_without_config():
    assert HealthThresholds.from_config({}) == HealthThresholds()
    assert HealthThresholds.from_config(None) == HealthThresholds()


def test_judge_details_that_are_not_json_are_ignored():
    db = _db()
    for t, _, _ in TASKS:
        _done(db, t)
        _judge(db, t)
    db._conn.execute("UPDATE score_details SET details_json = 'not json' WHERE task_id = 'r1'")
    assert assess_run_health(db, "run-1").healthy
    assert json.loads(db._conn.execute("SELECT models FROM eval_runs").fetchone()[0]) == ["m"]
