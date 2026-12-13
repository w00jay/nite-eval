"""The canary flag: whether an answer is grounded in what its tools returned.

A canary is a fact that exists only in a task's mock fixtures, invented by the
fixture author, so it cannot come from training knowledge and citing one proves
retrieval. `total_tool_calls > 0` cannot see the case this exists for: gemma4
received all five research_wine_medium_01 canaries, cited none, and scored
0.825 — reproducibly across 4 runs.

Report-only. Nothing here feeds a score, and everything is computed from
`tool_calls.result` and `final_response`, which have always been stored, so it
works backwards over every run without moving a historical number.
"""

from __future__ import annotations

import sqlite3  # noqa: TC003
from collections import defaultdict
from dataclasses import dataclass

from nite_eval.scoring import score_contains_check


@dataclass(frozen=True)
class GroundingFlag:
    received: tuple[str, ...]  # canaries present in at least one tool result
    cited: tuple[str, ...]  # received canaries the final response repeats
    in_response: tuple[str, ...]  # every canary in the response, received or not


@dataclass(frozen=True)
class FlagRow:
    run_id: str
    model: str
    task_id: str
    total_tool_calls: int
    flag: GroundingFlag


def _contains(text: str, canary: str) -> bool:
    # The grounding criterion's own matcher, so the flag and the score can never
    # disagree about what "contains" means.
    return score_contains_check(text, [canary]) == 1.0


def compute_flag(canaries: list[str], tool_results: list[str], final_response: str | None) -> GroundingFlag:
    """Each tool result is searched on its own, so a canary cannot be assembled
    from the tail of one result and the head of the next."""
    response = final_response or ""
    received = tuple(c for c in canaries if any(_contains(r, c) for r in tool_results))
    in_response = tuple(c for c in canaries if _contains(response, c))
    cited = tuple(c for c in received if c in in_response)
    return GroundingFlag(received=received, cited=cited, in_response=in_response)


def flag_rows(
    conn: sqlite3.Connection,
    canaries_by_task: dict[str, list[str]],
    run_id: str | None = None,
) -> list[FlagRow]:
    """The flag for every completed result of a task with canaries.

    Restricted to completed results: a failed task has no answer to cite from,
    and reading its empty response as "received, cited none" would blame the
    model for a crash. `run_id=None` covers every run in the DB.
    """
    task_ids = [t for t, c in canaries_by_task.items() if c]
    if not task_ids:
        return []
    marks = ",".join("?" * len(task_ids))
    run_clause = " AND run_id = ?" if run_id is not None else ""
    params = [*task_ids, *([run_id] if run_id is not None else [])]

    results: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for rid, model, tid, result in conn.execute(
        f"SELECT run_id, model_name, task_id, result FROM tool_calls "
        f"WHERE task_id IN ({marks}) AND result IS NOT NULL{run_clause}",
        params,
    ):
        results[(rid, model, tid)].append(result)

    rows = conn.execute(
        f"SELECT run_id, model_name, task_id, final_response, COALESCE(total_tool_calls, 0) "
        f"FROM task_results WHERE status = 'completed' AND task_id IN ({marks}){run_clause} "
        f"ORDER BY run_id, task_id, model_name",
        params,
    ).fetchall()
    return [
        FlagRow(rid, model, tid, tcs, compute_flag(canaries_by_task[tid], results.get((rid, model, tid), []), resp))
        for rid, model, tid, resp, tcs in rows
    ]


def run_flags(
    conn: sqlite3.Connection, run_id: str, canaries_by_task: dict[str, list[str]]
) -> dict[tuple[str, str], GroundingFlag]:
    """{(model, task_id): flag} for one run."""
    return {(r.model, r.task_id): r.flag for r in flag_rows(conn, canaries_by_task, run_id)}


def _cell(flag: GroundingFlag | None) -> str:
    if flag is None or not flag.received:
        return "—"
    cell = f"{len(flag.cited)}/{len(flag.received)}"
    return f"**{cell}**" if not flag.cited else cell


def render_grounding_section(
    conn: sqlite3.Connection,
    run_id: str,
    models: list[str],
    canaries_by_task: dict[str, list[str]] | None,
) -> list[str]:
    """Markdown lines for the report, or [] when no task in the run has canaries."""
    canaries_by_task = {t: c for t, c in (canaries_by_task or {}).items() if c}
    if not canaries_by_task:
        return []
    in_run = {r[0] for r in conn.execute("SELECT DISTINCT task_id FROM task_results WHERE run_id = ?", (run_id,))}
    tasks = sorted(in_run & canaries_by_task.keys())
    if not tasks:
        return []

    flags = run_flags(conn, run_id, {t: canaries_by_task[t] for t in tasks})
    out = [
        "## Grounding",
        "",
        "Each task below plants facts in its mock fixtures that the fixture author "
        "invented. They exist nowhere but the task file, so a model cannot produce "
        "them from what it already knew — citing one shows the answer used what the "
        "tools returned. A cell is cited/received: of the canaries that reached the "
        "model in its tool results, how many its final answer repeats. A canary in "
        "the answer that never arrived in a tool result does not count; that is "
        "recall or coincidence, not retrieval.",
        "",
        "**Bold** marks a model that received canaries and cited none: it called the "
        "tools, got the facts, and answered from somewhere else. A tool-call count "
        "cannot see that case. — means nothing was received: no tool calls, calls "
        "that missed the fixtures, or a task that did not complete.",
        "",
        "**This flag is not part of any score.** It moves no task, dimension or "
        "composite number above. Where a task also scores a `grounding` criterion, "
        "that criterion counts canaries in the answer whether or not they were "
        "received and divides by all of them, so the two can differ.",
        "",
        "| Task | Canaries | " + " | ".join(models) + " |",
        "|" + "|".join(["------"] * (len(models) + 2)) + "|",
    ]
    for tid in tasks:
        cells = [_cell(flags.get((m, tid))) for m in models]
        out.append(f"| {tid} | {len(canaries_by_task[tid])} | " + " | ".join(cells) + " |")
    out.append("")
    return out
