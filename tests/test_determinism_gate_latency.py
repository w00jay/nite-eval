"""The gate must find a leak that sits further back than the preceding result.

The measured case is qwen4-35b-a3b / coding_mcp_hard_01 in the epoch-6 pre-merge
pair, run-20261221-004753 against run-20261221-054526. The two traces split at
turn 28, and the turn-27 result before the split was byte-identical, so the gate
printed "preceding result identical — the leak is further upstream" and stopped.
The only earlier result that differed was turn 26: a failing Go test dumping the
model's own log attrs, latency_ms:41.363 against latency_ms:41.029. The model
read it, carried on identically for a turn, then wrote different code.

The results below are the stored turn-26 results from those two runs, verbatim.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

_GATE = Path(__file__).resolve().parents[1] / "scripts" / "check_determinism_gate.py"
_spec = importlib.util.spec_from_file_location("check_determinism_gate", _GATE)
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
sys.modules["check_determinism_gate"] = gate
_spec.loader.exec_module(gate)

MODEL, TASK = "qwen4-35b-a3b", "coding_mcp_hard_01"
RUN_A, RUN_B = "run-20261221-004753", "run-20261221-054526"


def _turn26(latency: str, logged: str) -> str:
    return (
        '{"content": {"exit_code": 0, "stdout": "patched\\nVET_DONE\\n--- FAIL: TestProxiedCallLogsStructuredFields '
        "(0.00s)\\n    gateway_test.go:760: status = 200, want 200\\n--- FAIL: TestLogEmittedForTimeout (0.00s)\\n"
        "    gateway_test.go:796: no log line with status 504: [{level:0 msg:proxied_request "
        f"attrs:map[latency_ms:{latency} server:slow status:504 tool:slow]}}]\\n1970/01/01 00:00:00 INFO "
        f'proxied_request server=\\"\\" tool=\\"\\" latency_ms={logged} status=200\\n'
        'FAIL\\nFAIL\\tmcpgateway\\t0.000s\\nFAIL\\n", "stderr": "", "timed_out": false}}'
    )


TURN26_A = _turn26("41.363", "0.004")
TURN26_B = _turn26("41.029", "0.002")
SAME = '{"content": {"exit_code": 0, "stdout": "ok\\n"}}'


def _db(tmp_path: Path, turn26_b: str = TURN26_B) -> Path:
    """Two runs whose traces agree to turn 27 and split at turn 28."""
    path = tmp_path / "gate.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE eval_runs (run_id TEXT, scoring_epoch INTEGER, provenance TEXT);
        CREATE TABLE task_results (run_id TEXT, model_name TEXT, task_id TEXT, dimension TEXT,
                                   status TEXT, weighted_score REAL, total_tool_calls INTEGER);
        CREATE TABLE score_details (run_id TEXT, model_name TEXT, task_id TEXT, dimension TEXT,
                                    method TEXT, normalized REAL);
        CREATE TABLE tool_calls (run_id TEXT, model_name TEXT, task_id TEXT, turn INTEGER,
                                 call_index INTEGER, tool_name TEXT, arguments TEXT, result TEXT);
        """
    )
    for run, t26, t28 in ((RUN_A, TURN26_A, '{"command": "patch A"}'), (RUN_B, turn26_b, '{"command": "patch B"}')):
        conn.execute("INSERT INTO eval_runs VALUES (?, 6, '{}')", (run,))
        conn.execute("INSERT INTO task_results VALUES (?, ?, ?, 'coding', 'completed', 0.5625, 4)", (run, MODEL, TASK))
        for turn, args, result in (
            (25, '{"command": "go vet"}', SAME),
            (26, '{"command": "go test"}', t26),
            (27, '{"command": "cat gateway_test.go"}', SAME),
            (28, t28, SAME),
        ):
            row = (run, MODEL, TASK, turn, args, result)
            conn.execute("INSERT INTO tool_calls VALUES (?, ?, ?, ?, 0, 'run_code', ?, ?)", row)
    conn.commit()
    conn.close()
    return path


def test_the_fixture_differs_only_inside_latency_values():
    pos, kind = gate.first_diff(TURN26_A, TURN26_B)
    assert kind == "differs"
    assert TURN26_A[pos - 14 : pos] == "latency_ms:41."


def test_the_earliest_differing_result_is_found_past_an_identical_preceding_one(tmp_path):
    conn = sqlite3.connect(_db(tmp_path))
    before_a = gate.preceding_result(conn, RUN_A, MODEL, TASK, 28, 0)
    assert before_a == gate.preceding_result(conn, RUN_B, MODEL, TASK, 28, 0)
    origin = gate.first_differing_result(conn, RUN_A, RUN_B, MODEL, TASK, 28, 0)
    assert origin is not None
    turn, idx, pos, kind, a, b = origin
    assert (turn, idx, kind) == (26, 0, "differs")
    assert gate.in_latency_value(a, b, pos)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ('"latency_ms\\":1.144,', '"latency_ms\\":1.178,'),  # slog JSON, as stored
        ("latency_ms=0.004 status", "latency_ms=0.002 status"),  # slog text
        ("attrs:map[latency_ms:41.363 ", "attrs:map[latency_ms:41.029 "),  # Go %v of a map
    ],
)
def test_latency_values_in_each_logged_shape(a, b):
    pos, _ = gate.first_diff(a, b)
    assert gate.in_latency_value(a, b, pos)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("HOSTNAME=02c32ab71364", "HOSTNAME=9f1e0d2c4b7a"),  # a real leak
        ("elapsed_ms:41.363 ", "elapsed_ms:41.029 "),  # another key
        ("latency_ms:41.363 status:504", "latency_ms:41.363 status:200"),  # after the value
        ("latency_ms:41.3", "latency_ms:41.3 extra"),  # one result ends
    ],
)
def test_other_differences_are_not_latency(a, b):
    pos, _ = gate.first_diff(a, b)
    assert not gate.in_latency_value(a, b, pos)


def test_an_earlier_non_latency_difference_is_the_origin(tmp_path):
    """Only the FIRST differing byte across earlier results decides the tag."""
    conn = sqlite3.connect(_db(tmp_path))
    conn.execute(
        "UPDATE tool_calls SET result = ? WHERE run_id = ? AND turn = 25",
        ('{"content": {"exit_code": 0, "stdout": "HOSTNAME=9f1e0d2c4b7a\\n"}}', RUN_B),
    )
    origin = gate.first_differing_result(conn, RUN_A, RUN_B, MODEL, TASK, 28, 0)
    assert origin is not None
    turn, _, pos, _, a, b = origin
    assert turn == 25
    assert not gate.in_latency_value(a, b, pos)


def test_the_gate_tags_the_split_and_still_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gate", RUN_A, RUN_B, "--db", str(_db(tmp_path))])
    assert gate.main() == 1
    out = capsys.readouterr().out
    assert f"{MODEL} / {TASK} [latency_ms only]" in out
    assert "earliest differing result: turn 26 call 0, differs at byte" in out
    assert "GATE FAILED" in out


def test_an_upstream_leak_is_not_tagged(tmp_path, monkeypatch, capsys):
    leak = TURN26_B.replace("VET_DONE", "VET_DONE HOSTNAME=02c32ab71364")
    monkeypatch.setattr(sys, "argv", ["gate", RUN_A, RUN_B, "--db", str(_db(tmp_path, turn26_b=leak))])
    assert gate.main() == 1
    out = capsys.readouterr().out
    assert "[latency_ms only]" not in out
    assert "earliest differing result: turn 26 call 0" in out
