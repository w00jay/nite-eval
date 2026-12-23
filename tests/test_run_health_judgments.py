"""Cut-over 1, change 6: failed judgments over 2% of judge calls mark a run unhealthy.

Calls are counted per judgment: a judge_rubric row is `judge_samples` calls, a checklist
row one. A row's failures come from its `failed_judgments` record; a row that failed
before the record existed counts all its calls. `label` uses count toward the line.
"""

import tempfile

from nite_eval.report import generate_report
from nite_eval.results_db import ResultsDB
from nite_eval.run_health import HealthThresholds, assess_run_health, render_health_section


def _db(n_rubric: int, n_checklist: int = 0) -> ResultsDB:
    db = ResultsDB(tempfile.mktemp(suffix=".db"))
    db.create_run("run-1", ["m"])
    db.register_tasks("run-1", ["m"], [("t", "research", "easy")])
    db.save_task_result(
        run_id="run-1",
        model_name="m",
        task_id="t",
        final_response="ok",
        total_turns=1,
        total_tool_calls=0,
        total_latency_ms=1.0,
        reached_max_turns=False,
        weighted_score=0.8,
    )
    for i in range(n_rubric):
        _row(db, f"r{i}", "judge_rubric", {"reasoning": "fine"})
    for i in range(n_checklist):
        _row(db, f"c{i}", "checklist", {"criteria": ["a"], "met": [True], "unmet": []})
    return db


def _row(db, dim, method, details, weight=1.0):
    db.save_score(
        run_id="run-1",
        model_name="m",
        task_id="t",
        dimension=dim,
        method=method,
        raw_score=4,
        normalized=0.75,
        weight=weight,
        details=details,
    )


def test_clean_run_counts_calls_and_no_failures():
    db = _db(10, 5)
    health = assess_run_health(db, "run-1", judge_samples=3)
    assert health.healthy, health.problems
    assert health.judge_calls == 35
    assert health.failed_judgments == {}


def test_two_percent_is_the_line():
    # 34 rubric rows x 3 = 102 calls with 2 failures: 1.96%, healthy.
    db = _db(34)
    _row(db, "x1", "judge_rubric", {"reasoning": "a", "failed_judgments": {"truncated": 2}})
    health = assess_run_health(db, "run-1", judge_samples=3)
    assert health.judge_calls == 105
    assert health.healthy, health.problems
    # A third failure: 3 of 105 is 2.9%.
    _row(db, "x2", "judge_rubric", {"reasoning": "b", "failed_judgments": {"label": 1}})
    health = assess_run_health(db, "run-1", judge_samples=3)
    assert not health.healthy
    assert any("3 of 108 judge calls" in p and "label 1" in p and "truncated 2" in p for p in health.problems)


def test_label_counts_toward_the_line():
    db = _db(1)
    _row(db, "x", "judge_rubric", {"reasoning": "a", "failed_judgments": {"label": 3}})
    assert not assess_run_health(db, "run-1", judge_samples=3).healthy


def test_a_failed_row_without_a_record_counts_all_its_calls():
    # Rows stored before change 6 carry only {"error": ...}.
    db = _db(60)
    _row(db, "old", "judge_rubric", {"error": "all_3_runs_failed"}, weight=0.0)
    health = assess_run_health(db, "run-1", judge_samples=3)
    assert health.failed_judgments == {"unrecorded": 3}
    _row(db, "oldc", "checklist", {"error": "checklist_parse_error: x"}, weight=0.0)
    health = assess_run_health(db, "run-1", judge_samples=3)
    assert health.failed_judgments == {"unrecorded": 4}


def test_samples_decide_the_denominator():
    db = _db(10)
    assert assess_run_health(db, "run-1", judge_samples=1).judge_calls == 10
    assert assess_run_health(db, "run-1").judge_calls == 30  # default 3


def test_limit_is_configurable():
    t = HealthThresholds.from_config({"health": {"max_failed_judgment_rate": 0.5}})
    assert t.max_failed_judgment_rate == 0.5
    assert HealthThresholds().max_failed_judgment_rate == 0.02
    db = _db(1)
    _row(db, "x", "judge_rubric", {"reasoning": "a", "failed_judgments": {"truncated": 1}})
    assert assess_run_health(db, "run-1", t, judge_samples=3).healthy


def test_counts_are_shown_on_a_healthy_report():
    db = _db(100)
    _row(db, "x", "judge_rubric", {"reasoning": "a", "failed_judgments": {"truncated": 1}})
    health = assess_run_health(db, "run-1", judge_samples=3)
    lines = "\n".join(render_health_section(health))
    assert "**Run health:** OK" in lines
    assert "Failed judgments: 1 of 303 judge calls (0.3%): truncated 1" in lines
    assert "Failed judgments: 1 of 303" in generate_report(db, "run-1", judge_samples=3)


def test_no_judged_rows_prints_no_count_line():
    db = _db(0)
    lines = "\n".join(render_health_section(assess_run_health(db, "run-1")))
    assert "Failed judgments" not in lines
