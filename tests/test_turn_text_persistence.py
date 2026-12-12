"""Every turn's prose is stored, so the last-turn defect is checkable backwards.

Until 2026-12-12 only `final_response` was persisted, and finding that the judge
had scored an 852-char coda instead of a 5572-char plan took a hand-written turn
dump against a rerun — which was not even byte-identical to the original. With
per-turn rows the same question is one query over the DB.
"""

import sqlite3
import tempfile
from unittest.mock import MagicMock, patch

from nite_eval.conversation_runner import ConversationResult, TurnResult
from nite_eval.hermes_parser import extract_tool_calls
from nite_eval.orchestrator import collect_turn_records, run_task
from nite_eval.results_db import ResultsDB
from nite_eval.task_loader import TaskDefinition

RUN_ID = "run-001"
MODEL = "model-a"
TASK_ID = "planning_wine_easy_01"
CALL = '<tool_call>\n{"name": "check_dependency", "arguments": {"pkg": "x"}}\n</tool_call>'


def _turn(n: int, response: str, from_reasoning: bool = False) -> TurnResult:
    parsed = extract_tool_calls(response)
    return TurnResult(
        turn=n,
        response=response,
        parsed=parsed,
        tool_responses=[{"name": c.name, "arguments": c.arguments, "result": {}} for c in parsed.tool_calls],
        from_reasoning=from_reasoning,
    )


def _conv(turns: list[TurnResult], error: str | None = None) -> ConversationResult:
    return ConversationResult(
        turns=turns,
        final_response="" if error else "done",
        total_tool_calls=sum(len(t.tool_responses) for t in turns),
        total_latency_ms=1.0,
        total_completion_tokens=1,
        total_prompt_tokens=1,
        total_predicted_ms=1.0,
        total_predicted_n=1,
        reached_max_turns=False,
        error=error,
    )


def _task() -> TaskDefinition:
    return TaskDefinition(
        id=TASK_ID,
        dimension="planning",
        difficulty="easy",
        description="",
        system_prompt="s",
        tools=[{"type": "function", "function": {"name": "check_dependency"}}],
        user_message="u",
        scoring={},
    )


def _db(path: str | None = None) -> ResultsDB:
    db = ResultsDB(path or tempfile.mktemp(suffix=".db"))
    db.create_run(RUN_ID, [MODEL])
    db.register_tasks(RUN_ID, [MODEL], [(TASK_ID, "planning", "easy")])
    return db


def _run(db: ResultsDB, conv: ConversationResult) -> None:
    with (
        patch("nite_eval.orchestrator.run_conversation", return_value=conv),
        patch("nite_eval.orchestrator.score_task", return_value=([], 0.5, 0.0)),
    ):
        run_task(_task(), MODEL, "http://x", MagicMock(), db, RUN_ID, {})


def _wine() -> ConversationResult:
    return _conv([_turn(1, "The whole plan. " * 40 + CALL), _turn(2, CALL), _turn(3, "Coda.")])


def test_collect_turn_records_strips_calls_and_flags_them():
    records = collect_turn_records(_wine())
    assert [(r["turn"], r["made_tool_call"]) for r in records] == [(1, True), (2, True), (3, False)]
    assert records[0]["content"].startswith("The whole plan.")
    assert "<tool_call>" not in records[0]["content"]
    assert records[1]["content"] == ""
    assert records[2]["content"] == "Coda."


def test_reasoning_fallback_is_not_stored_as_content_but_is_flagged():
    records = collect_turn_records(_conv([_turn(1, "thinking aloud " * 30 + CALL, from_reasoning=True)]))
    assert records[0]["content"] == ""
    assert records[0]["from_reasoning"] is True


def test_completed_task_persists_every_turn():
    with _db() as db:
        _run(db, _wine())
        rows = db.get_turn_texts(RUN_ID, MODEL, TASK_ID)
        assert [r["turn"] for r in rows] == [1, 2, 3]
        assert rows[0]["made_tool_call"] is True
        assert rows[0]["content"].startswith("The whole plan.")
        assert rows[2] == {"turn": 3, "content": "Coda.", "made_tool_call": False, "from_reasoning": False}


def test_failed_task_persists_its_turns_too():
    with _db() as db:
        _run(db, _conv([_turn(1, "Partial plan text. " * 30 + CALL)], error="task_timeout: 91s"))
        rows = db.get_turn_texts(RUN_ID, MODEL, TASK_ID)
        assert len(rows) == 1
        assert rows[0]["content"].startswith("Partial plan text.")


def test_final_response_column_keeps_its_meaning():
    """report.py reads final_response as the last tool-free answer."""
    with _db() as db:
        _run(db, _wine())
        (final,) = db._conn.execute("SELECT final_response FROM task_results WHERE task_id = ?", (TASK_ID,)).fetchone()
        assert final == "done"


def test_an_existing_db_gains_the_table():
    """A results DB created before 2026-12-12 has no turn_texts table."""
    path = tempfile.mktemp(suffix=".db")
    with _db(path) as db:
        db._conn.execute("DROP TABLE turn_texts")
        db._conn.commit()
    con = sqlite3.connect(path)
    assert "turn_texts" not in {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()

    with ResultsDB(path) as db:
        db.save_turn_texts(RUN_ID, MODEL, TASK_ID, collect_turn_records(_wine()))
        assert len(db.get_turn_texts(RUN_ID, MODEL, TASK_ID)) == 3


def test_a_run_with_no_turns_writes_nothing():
    with _db() as db:
        _run(db, _conv([], error="boom"))
        assert db.get_turn_texts(RUN_ID, MODEL, TASK_ID) == []
