"""A non-answer is a failure with a kind, not a scored completion (cut-over 1, A.8).

The two stored cases are from run-20261219-194400 (tests/fixtures/epoch7):
- qwen4-35b-a3b-iq3s / agentic_mcp_hard_01: 295 characters ending in two
  <tool_call> blocks, stored as completed at 0.49;
- qwen3.6-35b-a3b / coding_wine_medium_01: 28 characters and 0 tool calls on a
  sandbox task, stored as completed at 0.0.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nite_eval.conversation_runner import NO_ANSWER_PREFIX, ConversationResult, TurnResult
from nite_eval.hermes_parser import ParsedResponse
from nite_eval.non_answer import classify_non_answer
from nite_eval.orchestrator import run_task
from nite_eval.results_db import ResultsDB
from nite_eval.task_loader import TaskDefinition

STORED = json.loads((Path(__file__).resolve().parent / "fixtures" / "epoch7" / "stored_20261219.json").read_text())[
    "non_answer_rows"
]
FRAGMENT = STORED["qwen4-35b-a3b-iq3s/agentic_mcp_hard_01"]
NO_WORK = STORED["qwen3.6-35b-a3b/coding_wine_medium_01"]


def test_stored_rows_are_what_the_fixture_says():
    assert (FRAGMENT["status"], round(FRAGMENT["weighted_score"], 2)) == ("completed", 0.49)
    assert (NO_WORK["status"], NO_WORK["total_tool_calls"], len(NO_WORK["final_response"])) == ("completed", 0, 28)


def test_stored_tool_call_fragment():
    assert classify_non_answer(FRAGMENT["final_response"], FRAGMENT["total_tool_calls"], False) == "tool_call_fragment"


def test_stored_no_work_on_a_sandbox_task():
    assert classify_non_answer(NO_WORK["final_response"], 0, True) == "no_work"


@pytest.mark.parametrize("text", ["", "   \n"])
def test_empty(text):
    assert classify_non_answer(text, 3, False) == "empty"


@pytest.mark.parametrize(
    ("text", "calls", "sandboxed"),
    [
        # The stand-in for "every turn ended in a call" is left out on purpose.
        (f"{NO_ANSWER_PREFIX} every one of 25 turns ended in a tool call (40 calls total)]", 40, True),
        # A short real answer with work behind it.
        ("Done: config.go written and tests pass.", 6, True),
        # Zero calls is not a non-answer on a mock task: research can answer from memory.
        ("The answer is 42, for these reasons...", 0, False),
    ],
)
def test_answers_that_are_scored(text, calls, sandboxed):
    assert classify_non_answer(text, calls, sandboxed) is None


def test_the_xml_call_dialect_is_a_fragment_too():
    assert classify_non_answer('Let me check.\n<function="check_server_health">', 2, False) == "tool_call_fragment"


# --- run_task records it as a failure and does not score it ---

RUN, MODEL = "run-001", "m"


def _task(task_id: str, environment: dict | None = None) -> TaskDefinition:
    return TaskDefinition(
        id=task_id,
        dimension="agentic",
        difficulty="hard",
        description="",
        system_prompt="s",
        tools=[{"type": "function", "function": {"name": "x"}}],
        user_message="u",
        scoring={"q": {"method": "judge_rubric", "weight": 1.0}},
        environment=environment or {},
    )


def _conv(final: str, calls: int) -> ConversationResult:
    turn = TurnResult(
        turn=1,
        response=final,
        parsed=ParsedResponse(),
        tool_responses=[{"name": "x", "arguments": {}, "result": {}}] * calls,
    )
    return ConversationResult(
        turns=[turn],
        final_response=final,
        total_tool_calls=calls,
        total_latency_ms=1.0,
        total_completion_tokens=1,
        total_prompt_tokens=1,
        total_predicted_ms=1.0,
        total_predicted_n=1,
        reached_max_turns=False,
    )


def _run(task: TaskDefinition, conv: ConversationResult) -> tuple[dict, MagicMock]:
    db = ResultsDB(tempfile.mktemp(suffix=".db"))
    db.create_run(RUN, [MODEL])
    db.register_tasks(RUN, [MODEL], [(task.id, task.dimension, task.difficulty)])
    with (
        patch("nite_eval.orchestrator.run_conversation", return_value=conv),
        patch("nite_eval.orchestrator.score_task", return_value=([], 0.5, 0.0)) as scored,
        patch("nite_eval.orchestrator.SandboxToolEnv"),
        patch("nite_eval.orchestrator.run_automated_checks", return_value={}),
    ):
        run_task(task, MODEL, "http://x", MagicMock(), db, RUN, {})
    row = db._conn.execute(
        "SELECT status, error, weighted_score FROM task_results WHERE task_id = ?", (task.id,)
    ).fetchone()
    return {"status": row[0], "error": row[1], "weighted_score": row[2]}, scored


def test_run_task_fails_the_stored_fragment_without_scoring_it():
    row, scored = _run(_task("agentic_mcp_hard_01"), _conv(FRAGMENT["final_response"], FRAGMENT["total_tool_calls"]))
    assert row == {"status": "failed", "error": "non_answer:tool_call_fragment", "weighted_score": 0.0}
    scored.assert_not_called()


def test_run_task_fails_the_stored_no_work_sandbox_row():
    row, scored = _run(
        _task("coding_wine_medium_01", {"image": "nite-eval-deno:2.1"}), _conv(NO_WORK["final_response"], 0)
    )
    assert row["status"] == "failed"
    assert row["error"] == "non_answer:no_work"
    scored.assert_not_called()


def test_run_task_still_scores_a_real_answer():
    row, scored = _run(_task("agentic_x"), _conv("The token expired; refreshed it and the search now works.", 4))
    assert row["status"] == "completed"
    scored.assert_called_once()
