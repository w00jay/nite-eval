#!/usr/bin/env python3
"""Compute the canary flag over every stored run, read-only.

For each task with canaries (see `TaskDefinition.canaries`), across every
completed result in the DB:

  received  results whose tool results carried at least one canary
  cited     of those, results whose answer repeats at least one received canary
  0-call    results that made no tool calls, and how many of them contain a
            canary anyway — that should be 0. A nonzero count means the canary
            is guessable or coincidental, and it is named so it can be replaced.

Canaries come from the task YAMLs as they are now, so a run from before a
task's fixtures carried them shows nothing received for that task — correct,
since the model could not have received them.

The DB is opened with mode=ro: this never writes, and never runs ResultsDB's
schema migration against the live results file.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from nite_eval.grounding import FlagRow, flag_rows
from nite_eval.task_loader import load_tasks

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "results" / "runs" / "eval_results.db"


def _summarise(task_id: str, canaries: list[str], rows: list[FlagRow]) -> list[str]:
    received = [r for r in rows if r.flag.received]
    cited = [r for r in received if r.flag.cited]
    no_calls = [r for r in rows if r.total_tool_calls == 0]
    guessed = Counter(c for r in no_calls for c in r.flag.in_response)
    unreceived = Counter(
        c for r in rows if r.total_tool_calls > 0 for c in r.flag.in_response if c not in r.flag.received
    )
    first = min((r.run_id for r in received), default=None)

    out = [f"{task_id}  canaries: {', '.join(canaries)}"]
    out.append(f"  completed results:            {len(rows)}")
    out.append(f"  received >=1 canary:          {len(received)}" + (f"  (first in {first})" if first else ""))
    out.append(f"    of those, cited >=1:        {len(cited)}")
    out.append(f"    of those, cited none:       {len(received) - len(cited)}")
    out.append(f"  zero tool calls:              {len(no_calls)}")
    out.append(f"    of those, contain a canary: {sum(1 for r in no_calls if r.flag.in_response)}")
    for canary, n in sorted(guessed.items()):
        out.append(f"      GUESSABLE? {canary!r} in {n} zero-call answer(s)")
    if unreceived:
        out.append("  in an answer without being received (tool-using results):")
        for canary, n in sorted(unreceived.items()):
            out.append(f"      {canary!r}: {n}")
    out.append("  per canary (received / cited):")
    for c in canaries:
        n_recv = sum(1 for r in rows if c in r.flag.received)
        n_cite = sum(1 for r in rows if c in r.flag.cited)
        out.append(f"      {c!r}: {n_recv} / {n_cite}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--tasks", type=Path, default=ROOT / "tasks")
    args = ap.parse_args()

    if not args.db.exists():
        print(f"no DB at {args.db}", file=sys.stderr)
        return 1
    canaries = {t.id: t.canaries for t in load_tasks(args.tasks) if t.canaries}
    if not canaries:
        print("no task declares canaries")
        return 0

    conn = sqlite3.connect(f"file:{args.db.resolve()}?mode=ro", uri=True)
    try:
        rows = flag_rows(conn, canaries)
        runs = conn.execute("SELECT COUNT(DISTINCT run_id) FROM task_results").fetchone()[0]
    finally:
        conn.close()

    print(f"{args.db} — {runs} runs, {len(canaries)} tasks with canaries, {len(rows)} completed results\n")
    for task_id in sorted(canaries):
        print("\n".join(_summarise(task_id, canaries[task_id], [r for r in rows if r.task_id == task_id])))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
