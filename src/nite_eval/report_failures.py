"""The report's list of failed tasks, each with its kind (cut-over 1, A.8)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from nite_eval.non_answer import NON_ANSWER_PREFIX

if TYPE_CHECKING:
    import sqlite3

# Every error the runner writes opens with its kind and a colon:
# `degenerate_repetition: …`, `unparsed_tool_call: …`, `truncated: …`,
# `task_timeout: …`, `sandbox_unavailable: …`. Anything else is an exception's
# message, reported as `error`.
_KIND_RE = re.compile(r"^([a-z][a-z_]*):")

DETAIL_CHARS = 100


def failure_kind(error: str | None) -> str:
    text = (error or "").strip()
    if text.startswith(NON_ANSWER_PREFIX):
        return text.split()[0]
    match = _KIND_RE.match(text)
    return match.group(1) if match else "error"


def render_failed_tasks(conn: sqlite3.Connection, run_id: str) -> list[str]:
    rows = conn.execute(
        "SELECT model_name, task_id, dimension, total_turns, total_tool_calls, error "
        "FROM task_results WHERE run_id = ? AND status = 'failed' ORDER BY model_name, task_id",
        (run_id,),
    ).fetchall()
    if not rows:
        return []
    lines = [
        "## Failed Tasks",
        "",
        "Each scores 0 in its dimension. The kind says why: a loop, a truncation, a call that "
        "never parsed, a non-answer, a timeout, the sandbox, or an exception (`error`).",
        "",
        "| Model | Task | Dimension | Kind | Turns | Tool calls | Detail |",
        "|-------|------|-----------|------|-------|------------|--------|",
    ]
    for model, task_id, dim, turns, calls, error in rows:
        detail = " ".join((error or "").split())[:DETAIL_CHARS].replace("|", "\\|")
        lines.append(
            f"| {model} | {task_id} | {dim} | {failure_kind(error)} | {turns or 0} | {calls or 0} | {detail} |"
        )
    lines.append("")
    return lines
