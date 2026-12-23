"""A task can be run and shown without counting toward the composite (cut-over 1).

agentic_mcp_hard_01 ties its 401 to the first call_mcp_tool whatever came
before (D1), which the legacy mocks cannot change. The operator decided on
2026-12-13 that it stays in the run and the report and leaves the composite:
agentic rests on 4 tasks and the composite on 16 of 17.
"""

from nite_eval.report import generate_report
from nite_eval.results_db import ResultsDB

WEIGHTS = {"research": 0.25, "planning": 0.25, "coding": 0.25, "agentic": 0.25}


def _db(tmp_path) -> ResultsDB:
    db = ResultsDB(tmp_path / "t.db")
    db.create_run("run-x", ["m1"])
    rows = [
        ("agentic_a", "agentic", 0.8),
        ("agentic_b", "agentic", 0.6),
        ("agentic_mcp_hard_01", "agentic", 0.0),
        ("research_a", "research", 0.5),
    ]
    for task_id, dim, score in rows:
        db.register_tasks("run-x", ["m1"], [(task_id, dim, "medium")])
        db.save_task_result(
            run_id="run-x",
            model_name="m1",
            task_id=task_id,
            final_response="x",
            total_turns=1,
            total_tool_calls=1,
            total_latency_ms=1.0,
            reached_max_turns=False,
            weighted_score=score,
        )
    return db


def test_dimension_mean_leaves_the_task_out(tmp_path):
    db = _db(tmp_path)
    assert round(db.get_dimension_averages("run-x", "m1")["agentic"], 3) == round(1.4 / 3, 3)
    assert db.get_dimension_averages("run-x", "m1", exclude_tasks={"agentic_mcp_hard_01"})["agentic"] == 0.7
    db.close()


def test_a_dimension_of_only_excluded_tasks_is_absent_not_zero(tmp_path):
    db = _db(tmp_path)
    avgs = db.get_dimension_averages("run-x", "m1", exclude_tasks={"agentic_a", "agentic_b", "agentic_mcp_hard_01"})
    assert "agentic" not in avgs
    db.close()


def test_report_says_shown_not_in_the_composite(tmp_path):
    db = _db(tmp_path)
    report = generate_report(db, "run-x", WEIGHTS, composite_excluded={"agentic_mcp_hard_01"})
    assert "Composite over 3 of 4 tasks" in report
    assert "agentic_mcp_hard_01 is shown, not in the composite" in report
    row = next(line for line in report.splitlines() if line.startswith("| mcp_hard_01"))
    assert "shown, not in the composite" in row
    # Agentic's column is the mean of the two tasks that count.
    summary = next(line for line in report.splitlines() if line.startswith("| m1 |"))
    assert "| 0.70 |" in summary
    db.close()


def test_report_without_exclusions_is_unchanged(tmp_path):
    db = _db(tmp_path)
    assert "not in the composite" not in generate_report(db, "run-x", WEIGHTS)
    db.close()
