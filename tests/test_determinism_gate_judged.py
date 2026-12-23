"""G3 leaves every judged method out, checklist included (H.6, cut-over 1).

A checklist is scored by the judge, so its move between repeats is judge variance, not a
deterministic criterion moving. No coding task has a checklist, so the default
`--dimension coding` was never affected; `--dimension planning` or `research` was.
"""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

_GATE = Path(__file__).resolve().parents[1] / "scripts" / "check_determinism_gate.py"
_spec = importlib.util.spec_from_file_location("check_determinism_gate_judged", _GATE)
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


def test_judged_methods_are_rubric_and_checklist():
    assert set(gate.JUDGED_METHODS) == {"judge_rubric", "checklist"}


def test_deterministic_scores_leave_out_checklist_and_rubric():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE score_details (run_id, model_name, task_id, dimension, method, normalized)")
    rows = [
        ("judge_rubric", "quality", 0.75),
        ("checklist", "coverage", 0.5),
        ("contains_check", "grounding", 1.0),
        ("subset_match", "tool_coverage", 0.8),
    ]
    for method, dim, n in rows:
        conn.execute("INSERT INTO score_details VALUES ('r', 'm', 't', ?, ?, ?)", (dim, method, n))
    assert gate.deterministic_scores(conn, "r", "m", "t") == {"grounding": 1.0, "tool_coverage": 0.8}
