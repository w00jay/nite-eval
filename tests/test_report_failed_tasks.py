"""The report lists every failed task with its kind (cut-over 1, A.8).

A failed task scores 0 in its dimension, and before this the report showed
only the 0.00. The kind says whether the 0 is a loop, a truncation, a broken
call, a non-answer or the harness.
"""

import pytest

from nite_eval.report import generate_report
from nite_eval.report_failures import failure_kind
from nite_eval.results_db import ResultsDB

# One of each kind; the error strings are the ones the runner and run_task write.
ERRORS = {
    "research_a": "non_answer:empty",
    "agentic_mcp_hard_01": "non_answer:tool_call_fragment",
    "coding_wine_medium_01": "non_answer:no_work",
    "coding_b": "degenerate_repetition: '\\n' repeated 12249 times, 99% of 24725 chars (turn 3)",
    "planning_c": "unparsed_tool_call: 3 on turn 4 (json) after 1 retry; raw: '<tool_call>'",
    "coding_d": "truncated: finish_reason=length (85000 chars, max_tokens=32768) (turn 9)",
    "coding_e": "sandbox_unavailable: image nite-eval-go:1.23 not found",
    "research_f": "task_timeout: 91s exceeded budget of 90s after 6 turns / 12 tool calls",
    "agentic_g": "Connection refused",
}
KINDS = {
    "research_a": "non_answer:empty",
    "agentic_mcp_hard_01": "non_answer:tool_call_fragment",
    "coding_wine_medium_01": "non_answer:no_work",
    "coding_b": "degenerate_repetition",
    "planning_c": "unparsed_tool_call",
    "coding_d": "truncated",
    "coding_e": "sandbox_unavailable",
    "research_f": "task_timeout",
    "agentic_g": "error",
}


@pytest.mark.parametrize("task_id", sorted(ERRORS))
def test_failure_kind(task_id):
    assert failure_kind(ERRORS[task_id]) == KINDS[task_id]


def test_failure_kind_of_nothing():
    assert failure_kind(None) == "error"
    assert failure_kind("") == "error"


def _db(tmp_path) -> ResultsDB:
    db = ResultsDB(tmp_path / "t.db")
    db.create_run("run-x", ["m1"])
    for task_id, error in ERRORS.items():
        dim = task_id.split("_")[0]
        db.register_tasks("run-x", ["m1"], [(task_id, dim, "medium")])
        db.save_task_result(
            run_id="run-x",
            model_name="m1",
            task_id=task_id,
            final_response="x",
            total_turns=3,
            total_tool_calls=2,
            total_latency_ms=10.0,
            reached_max_turns=False,
            weighted_score=0.0,
            error=error,
        )
    db.register_tasks("run-x", ["m1"], [("research_ok", "research", "easy")])
    db.save_task_result(
        run_id="run-x",
        model_name="m1",
        task_id="research_ok",
        final_response="fine",
        total_turns=2,
        total_tool_calls=1,
        total_latency_ms=10.0,
        reached_max_turns=False,
        weighted_score=0.8,
    )
    return db


def test_report_lists_each_failed_task_with_its_kind(tmp_path):
    db = _db(tmp_path)
    report = generate_report(db, "run-x")
    section = report.split("## Failed Tasks", 1)[1].split("\n## ", 1)[0]
    for task_id, kind in KINDS.items():
        row = next(line for line in section.splitlines() if f"| {task_id} |" in line)
        assert f"| {kind} |" in row, row
    assert "research_ok" not in section
    db.close()


def test_no_section_without_failures(tmp_path):
    db = ResultsDB(tmp_path / "t.db")
    db.create_run("run-x", ["m1"])
    db.register_tasks("run-x", ["m1"], [("research_ok", "research", "easy")])
    db.save_task_result(
        run_id="run-x",
        model_name="m1",
        task_id="research_ok",
        final_response="fine",
        total_turns=2,
        total_tool_calls=1,
        total_latency_ms=10.0,
        reached_max_turns=False,
        weighted_score=0.8,
    )
    assert "## Failed Tasks" not in generate_report(db, "run-x")
    db.close()
