"""The canary flag: did an answer cite facts only its tools could have supplied.

A canary is a fact the fixture author invented, so it cannot come from training
knowledge. Citing one proves retrieval. Checking `total_tool_calls > 0` cannot
see the case this exists for: gemma4 received all five research_wine_medium_01
canaries in its tool results, cited none, and scored 0.825.

The flag is reported, never scored. These tests pin where the canaries come
from, what "received" and "cited" mean, and that no score in the report moves.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from nite_eval.grounding import compute_flag, run_flags
from nite_eval.report import generate_report
from nite_eval.results_db import ResultsDB
from nite_eval.task_loader import load_task, load_tasks

TASKS = Path(__file__).resolve().parent.parent / "tasks"

BASE_YAML = """\
id: t1
dimension: planning
difficulty: easy
user_message: plan it
"""


def _write(tmp_path: Path, extra: str) -> Path:
    path = tmp_path / "t1.yaml"
    path.write_text(BASE_YAML + textwrap.dedent(extra))
    return path


# --- where canaries come from ---


def test_canaries_come_from_a_contains_check_grounding_criterion(tmp_path):
    path = _write(
        tmp_path,
        """\
        scoring:
          grounding:
            weight: 0.15
            method: contains_check
            criteria: ['9.5', '14.2']
        """,
    )
    assert load_task(path).canaries == ["9.5", "14.2"]


def test_canaries_come_from_a_top_level_list(tmp_path):
    path = _write(
        tmp_path,
        """\
        canaries: [SwingBench-24, FIN-27]
        scoring:
          quality: {weight: 1.0, method: judge_rubric}
        """,
    )
    assert load_task(path).canaries == ["SwingBench-24", "FIN-27"]


def test_a_grounding_criterion_judged_by_rubric_supplies_no_canaries(tmp_path):
    path = _write(
        tmp_path,
        """\
        scoring:
          grounding: {weight: 0.15, method: judge_rubric, criteria: 'cites the tools'}
        """,
    )
    assert load_task(path).canaries == []


def test_a_rubric_grounding_criterion_may_sit_beside_a_canary_list(tmp_path):
    path = _write(
        tmp_path,
        """\
        canaries: [FIN-27]
        scoring:
          grounding: {weight: 0.15, method: judge_rubric, criteria: 'cites the tools'}
        """,
    )
    assert load_task(path).canaries == ["FIN-27"]


def test_a_task_without_either_has_no_canaries(tmp_path):
    path = _write(tmp_path, "scoring: {quality: {weight: 1.0, method: judge_rubric}}\n")
    assert load_task(path).canaries == []


def test_both_sources_is_a_load_error(tmp_path):
    """Two lists drift. One task, one list."""
    path = _write(
        tmp_path,
        """\
        canaries: [FIN-27]
        scoring:
          grounding: {weight: 0.15, method: contains_check, criteria: [FIN-27]}
        """,
    )
    with pytest.raises(ValueError, match="canaries"):
        load_task(path)


def test_an_unquoted_number_canary_is_a_load_error(tmp_path):
    """A bare 0.847 parses as a float; matching would die on .lower() mid-report."""
    path = _write(tmp_path, "canaries: [0.847]\n")
    with pytest.raises(ValueError, match="string"):
        load_task(path)


def test_the_grounded_tasks_supply_their_canaries():
    by_id = {t.id: t.canaries for t in load_tasks(TASKS) if t.canaries}
    assert by_id == {
        "research_finance_hard_01": ["SwingBench-24", "FIN-27", "0.847", "11.3"],
        "research_wine_medium_01": ["Window Watch", "27%"],
        "agentic_brain_easy_01": ["418"],
        "planning_wine_easy_01": ["9.5", "14.2", "31.4"],
        "planning_mcp_medium_01": ["wooj-brain", "47219"],
        "planning_finance_hard_01": ["112", "74"],
        "planning_artemis_medium_01": ["ephem-sync", "487"],
        "planning_brain_hard_01": ["embed-box", "917"],
    }


# --- received and cited ---


def test_cited_is_the_received_canaries_the_answer_repeats():
    flag = compute_flag(["A-1", "B-2", "C-3"], ['{"x": "A-1 and B-2"}'], "We found A-1.")
    assert flag.received == ("A-1", "B-2")
    assert flag.cited == ("A-1",)


def test_a_canary_cited_but_never_received_does_not_count():
    """That is recall or coincidence, not retrieval."""
    flag = compute_flag(["A-1", "B-2"], ['{"x": "A-1"}'], "A-1 and B-2 both.")
    assert flag.cited == ("A-1",)
    assert flag.in_response == ("A-1", "B-2")


def test_no_tool_results_means_nothing_received():
    flag = compute_flag(["A-1"], [], "A-1")
    assert flag.received == ()
    assert flag.cited == ()


def test_matching_is_case_insensitive_both_ways():
    flag = compute_flag(["Wooj-Brain"], ['{"server": "WOOJ-BRAIN"}'], "migrate wooj-brain first")
    assert flag.cited == ("Wooj-Brain",)


def test_a_canary_split_across_two_results_is_not_received():
    flag = compute_flag(["A-1"], ['{"x": "A-"}', '{"x": "1"}'], "A-1")
    assert flag.received == ()


def test_a_missing_response_cites_nothing():
    flag = compute_flag(["A-1"], ['"A-1"'], None)
    assert flag.received == ("A-1",)
    assert flag.cited == ()


# --- from the DB ---


def _db(tmp_path, models=("m1", "m2")):
    db = ResultsDB(tmp_path / "t.db")
    db.create_run("run-x", list(models))
    return db


def _result(db, model, task_id, *, response, tool_results, dimension="planning", score=0.5, error=None):
    db.register_tasks("run-x", [model], [(task_id, dimension, "easy")])
    db.save_task_result(
        run_id="run-x",
        model_name=model,
        task_id=task_id,
        final_response=response,
        total_turns=max(1, len(tool_results)),
        total_tool_calls=len(tool_results),
        total_latency_ms=1000.0,
        reached_max_turns=False,
        weighted_score=score,
        error=error,
        tools_declared=2,
    )
    db.save_tool_calls(
        "run-x",
        model,
        task_id,
        [
            {"turn": i, "call_index": 0, "tool_name": "lookup", "arguments": {}, "result": r}
            for i, r in enumerate(tool_results)
        ],
    )


def test_run_flags_reads_tool_results_and_responses_from_the_db(tmp_path):
    db = _db(tmp_path)
    _result(db, "m1", "t1", response="limit is 9.5s", tool_results=[{"limit_s": 9.5, "p50": "14.2"}])
    _result(db, "m2", "t1", response="limit is 9.5s", tool_results=[])
    flags = run_flags(db._conn, "run-x", {"t1": ["9.5", "14.2", "31.4"]})
    assert flags[("m1", "t1")].received == ("9.5", "14.2")
    assert flags[("m1", "t1")].cited == ("9.5",)
    assert flags[("m2", "t1")].received == ()
    db.close()


def test_run_flags_skips_tasks_without_canaries_and_failed_results(tmp_path):
    db = _db(tmp_path)
    _result(db, "m1", "t1", response="9.5", tool_results=["9.5"], error="boom")
    _result(db, "m1", "t2", response="9.5", tool_results=["9.5"])
    flags = run_flags(db._conn, "run-x", {"t1": ["9.5"]})
    assert flags == {}
    db.close()


# --- the report ---


def _run_with_canaries(tmp_path):
    db = _db(tmp_path)
    _result(db, "m1", "t1", response="9.5 and 14.2", tool_results=[{"a": "9.5 14.2 31.4"}], score=0.8)
    _result(db, "m2", "t1", response="no numbers here", tool_results=[{"a": "9.5 14.2 31.4"}], score=0.7)
    _result(db, "m1", "t2", response="ok", tool_results=[], dimension="research", score=0.6)
    _result(db, "m2", "t2", response="ok", tool_results=[], dimension="research", score=0.4)
    return db


CANARIES = {"t1": ["9.5", "14.2", "31.4"], "t2": ["FIN-27"]}


def test_report_renders_the_grounding_section(tmp_path):
    db = _run_with_canaries(tmp_path)
    report = generate_report(db, "run-x", canaries=CANARIES)
    assert "## Grounding" in report
    assert "| t1 | 3 | 2/3 | **0/3** |" in report
    assert "| t2 | 1 | — | — |" in report
    assert "not part of any score" in report
    db.close()


def test_report_omits_the_section_when_no_task_has_canaries(tmp_path):
    db = _run_with_canaries(tmp_path)
    assert "## Grounding" not in generate_report(db, "run-x")
    assert "## Grounding" not in generate_report(db, "run-x", canaries={})
    db.close()


def test_report_omits_the_section_when_no_task_in_the_run_has_canaries(tmp_path):
    db = _run_with_canaries(tmp_path)
    assert "## Grounding" not in generate_report(db, "run-x", canaries={"other_task": ["X"]})
    db.close()


def _without_grounding_section(report: str) -> str:
    lines = report.split("\n")
    start = lines.index("## Grounding")
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
    return "\n".join(lines[:start] + lines[end:])


def test_the_flag_changes_nothing_else_in_the_report(tmp_path):
    """Every score, composite and table outside the section is byte-identical."""
    db = _run_with_canaries(tmp_path)
    without = generate_report(db, "run-x")
    with_flag = generate_report(db, "run-x", canaries=CANARIES)
    assert with_flag != without
    assert _without_grounding_section(with_flag) == without
    db.close()


def test_computing_the_flag_writes_nothing_to_the_db(tmp_path):
    db = _run_with_canaries(tmp_path)
    before = db._conn.total_changes
    generate_report(db, "run-x", canaries=CANARIES)
    assert db._conn.total_changes == before
    db.close()
