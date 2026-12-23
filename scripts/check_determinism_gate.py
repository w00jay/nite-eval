#!/usr/bin/env python3
"""Evaluate the coding-determinism acceptance gate over repeat runs.

Give it the run IDs of N back-to-back repeats of the same suite and it reports
whether the harness is reproducible, against four conditions:

  G1  the ordered (turn, call_index, tool_name, arguments) trace is
      byte-identical across every run
  G2  no task flips between completed and failed
  G3  no deterministic criterion moves (anything a judge does not score:
      not judge_rubric, not checklist)
  G4  weighted_score spread stays within --spread

G1 carries the statistical power. G2 alone is underpowered at n=3: given a
diverged trace the historical flip rate is ~26% per pair, so a handful of pairs
would be expected to show zero flips even with nothing fixed.

G4's default of 0.09 is the tightest bound no judge-only case in the recorded
history would have failed. Across 37 groups / 99 runs whose model output was
byte-identical, the worst weighted-score spread was 0.0875 and every criterion
that moved was judge_rubric.

A G1 failure prints the first differing byte of the tool result that PRECEDES
the divergence, and of the EARLIEST tool result that differs, when that is an
earlier one. A model can read a differing result, carry on identically for a
few turns and only then write something different, so the preceding result
can be identical while the leak sits further back. The gate is only honestly
waived by showing that byte carries no clock, address, hostname or temp path.

Two known non-leaks are tagged on the earliest differing result: a line
permutation, and a latency_ms value the model's own code logs. Tagged, never
excused: both remain G1 failures and the gate still exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict

DEFAULT_DB = "results/runs/eval_results.db"

# Everything that is not the judge is supposed to be a pure function of the
# model's output. Naming the exceptions rather than listing the deterministic
# methods means a method added later is covered without editing this script.
# checklist is judged too (cut-over 1, H.6): its move between repeats is judge
# variance. No coding task has one, so the default --dimension coding never saw
# the difference; planning and research did.
JUDGED_METHODS = ("judge_rubric", "checklist")

# Substrings that make a divergence self-evidently environmental. Used only to
# annotate a G1 failure — never to excuse one automatically.
VOLATILE_HINTS = (
    "0x",
    "HOSTNAME",
    "/tmp/",
    "elapsed",
    "ms)",
    "s)",
)

# A duration the model's own generated code logs, e.g. coding_mcp_hard_01's
# gateway writing latency_ms=0.004 or "latency_ms":1.144. It is outside the
# harness's control. Matches text that ends inside such a value: the key, any
# quoting or separator (stored JSON escapes quotes as \"), then the digits the
# two results still share.
_LATENCY_TAIL_RE = re.compile(r'latency_ms[\\"=: ]*[0-9.]*$')

# Results are stored as JSON, so a newline inside one arrives as the two
# characters \ and n. Splitting on real newlines alone would see a single line
# and call every result a permutation of itself.
_LINE_SPLIT_RE = re.compile(r"\\n|\n")


def _split_lines(text: str) -> list[str]:
    return _LINE_SPLIT_RE.split(text)


def line_permutation(a: str, b: str) -> bool:
    """True when two results hold exactly the same lines in a different order.

    Go randomizes map iteration per process, so a table-driven test backed by a
    map emits its subtest blocks permuted between runs. That is the order of
    lines, not a token inside one, so no substitution reaches it and
    _normalize_volatile deliberately does not try — see its docstring and
    test_sandbox_normalization.test_go_map_iteration_order_remains_a_known_gap.

    Distinguishing it matters because the window-limited VOLATILE_HINTS scan
    reports NONE here, which reads as "this may be real" and points an operator
    at the one surface already measured, documented and declined.

    Multiset, not set: a line emitted three times and twice is a real
    divergence. Identical results are not a permutation — nothing was reordered.
    """
    if a == b:
        return False
    return sorted(_split_lines(a)) == sorted(_split_lines(b))


def permutation_shape(a: str, b: str) -> tuple[int, int]:
    """(total lines, positions whose line changed). Positions, not lines moved."""
    la, lb = _split_lines(a), _split_lines(b)
    moved = sum(1 for x, y in zip(la, lb, strict=False) if x != y)
    return len(la), moved


def permutation_note(total: int, moved: int) -> str:
    """The note for a G1 failure whose preceding results differ only in line order.

    Two known causes print the same lines in a different order: Go randomizes
    map iteration per process, and CPython salts str hashes per process, which
    reorders anything printed in set order (pytest's "Differing items" for a
    dict comparison was the measured case, before coding_artemis_medium_01
    pinned PYTHONHASHSEED). The line order alone cannot tell them apart, so the
    note names both rather than guessing the runtime.
    """
    return (
        f"line-permutation only: {total} lines, {moved} positions reordered, none added or removed — "
        "the known line-order exception (Go map iteration, or Python hash order where "
        "PYTHONHASHSEED is not pinned), not a leak"
    )


def in_latency_value(a: str, b: str, pos: int) -> bool:
    """True when the first differing byte, at pos, lies inside a latency_ms value.

    Both results must hold a digit at pos, and the 40 characters before it must
    end inside a latency_ms value. A difference anywhere else, or one result
    simply ending, is not this exception.
    """
    if pos >= len(a) or pos >= len(b) or not (a[pos].isdigit() and b[pos].isdigit()):
        return False
    return bool(_LATENCY_TAIL_RE.search(a[:pos][-40:]))


def latency_note() -> str:
    return (
        "latency_ms only: the first differing byte is inside a latency_ms value that the "
        "model's own code logs — the known model-logged duration exception, not a leak"
    )


def fetch_pairs(conn: sqlite3.Connection, runs: list[str], dimension: str | None) -> list[tuple[str, str]]:
    placeholders = ",".join("?" * len(runs))
    q = f"SELECT DISTINCT model_name, task_id FROM task_results WHERE run_id IN ({placeholders})"
    args: list[str] = list(runs)
    if dimension:
        q += " AND dimension = ?"
        args.append(dimension)
    return [(r[0], r[1]) for r in conn.execute(q, args)]


def trace(conn: sqlite3.Connection, run: str, model: str, task: str) -> list[tuple]:
    """The ordered call trace, with 'no arguments' spelled one way.

    A NULL and a '{}' both mean the call carried no arguments — the storage
    layer has written each at different times — so comparing them raw would
    report a divergence where the model did the same thing twice.
    """
    rows = conn.execute(
        "SELECT turn, call_index, tool_name, arguments FROM tool_calls "
        "WHERE run_id=? AND model_name=? AND task_id=? ORDER BY turn, call_index",
        (run, model, task),
    )
    return [(t, i, n, (a if a not in (None, "null", "{}") else "{}")) for t, i, n, a in rows]


def results(conn: sqlite3.Connection, run: str, model: str, task: str) -> tuple:
    row = conn.execute(
        "SELECT status, weighted_score, total_tool_calls FROM task_results "
        "WHERE run_id=? AND model_name=? AND task_id=?",
        (run, model, task),
    ).fetchone()
    return row if row else (None, None, None)


def deterministic_scores(conn: sqlite3.Connection, run: str, model: str, task: str) -> dict[str, float]:
    return {
        d: n
        for d, n in conn.execute(
            "SELECT dimension, normalized FROM score_details "
            "WHERE run_id=? AND model_name=? AND task_id=? AND method NOT IN (?, ?)",
            (run, model, task, *JUDGED_METHODS),
        )
    }


def preceding_result(conn: sqlite3.Connection, run: str, model: str, task: str, turn: int, idx: int) -> str:
    """The tool result the model saw immediately before the diverging call."""
    row = conn.execute(
        "SELECT result FROM tool_calls "
        "WHERE run_id=? AND model_name=? AND task_id=? "
        "AND (turn < ? OR (turn = ? AND call_index < ?)) "
        "ORDER BY turn DESC, call_index DESC LIMIT 1",
        (run, model, task, turn, turn, idx),
    ).fetchone()
    return row[0] if row and row[0] else ""


def earlier_results(conn: sqlite3.Connection, run: str, model: str, task: str, turn: int, idx: int) -> list[tuple]:
    """Every (turn, call_index, result) before the diverging call, in trace order."""
    rows = conn.execute(
        "SELECT turn, call_index, result FROM tool_calls "
        "WHERE run_id=? AND model_name=? AND task_id=? "
        "AND (turn < ? OR (turn = ? AND call_index < ?)) "
        "ORDER BY turn, call_index",
        (run, model, task, turn, turn, idx),
    )
    return [(t, i, r or "") for t, i, r in rows]


def first_differing_result(
    conn: sqlite3.Connection, run_a: str, run_b: str, model: str, task: str, turn: int, idx: int
) -> tuple | None:
    """The earliest tool result before the divergence that differs between two runs.

    Returns (turn, call_index, byte, kind, result_a, result_b), or None when every
    earlier result is identical. Up to the divergence the two traces are
    identical, so their calls pair by position; a position whose (turn,
    call_index) does not match stops the scan rather than compare unlike calls.
    """
    for (ta, ia, ra), (tb, ib, rb) in zip(
        earlier_results(conn, run_a, model, task, turn, idx),
        earlier_results(conn, run_b, model, task, turn, idx),
        strict=False,
    ):
        if (ta, ia) != (tb, ib):
            break
        if ra != rb:
            pos, kind = first_diff(ra, rb)
            return ta, ia, pos, kind, ra, rb
    return None


def preceding_key(conn: sqlite3.Connection, run: str, model: str, task: str, turn: int, idx: int) -> tuple | None:
    """(turn, call_index) of the call immediately before the diverging one."""
    row = conn.execute(
        "SELECT turn, call_index FROM tool_calls "
        "WHERE run_id=? AND model_name=? AND task_id=? "
        "AND (turn < ? OR (turn = ? AND call_index < ?)) "
        "ORDER BY turn DESC, call_index DESC LIMIT 1",
        (run, model, task, turn, turn, idx),
    ).fetchone()
    return (row[0], row[1]) if row else None


def first_diff(a: str, b: str) -> tuple[int, str]:
    """Position of the first differing character, and how the two differ.

    "prefix" must be reported distinctly from "differs": when one result is a
    truncation of the other, the surrounding context reads as identical and a
    bare position looks like a false alarm.
    """
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i, "differs"
    if len(a) != len(b):
        return min(len(a), len(b)), f"prefix (lengths {len(a)} vs {len(b)})"
    return 0, "identical"


def mixed_provenance(conn: sqlite3.Connection, runs: list[str]) -> tuple[list[str], list[str]]:
    """(errors, warnings) for repeats that were not produced by the same thing.

    Repeats from different scoring epochs measure different things, so the gate
    refuses them. A different harness commit, server build or GGUF is allowed but
    named, because a gate pass across it says less than it seems to.
    """
    cols = {r[1] for r in conn.execute("PRAGMA table_info(eval_runs)")}
    if "scoring_epoch" not in cols:
        return [], ["results DB predates provenance; cannot check that the repeats share a harness"]
    rows = {
        r[0]: (r[1], r[2])
        for r in conn.execute(
            f"SELECT run_id, scoring_epoch, provenance FROM eval_runs WHERE run_id IN ({','.join('?' for _ in runs)})",
            runs,
        )
    }
    errors: list[str] = []
    warnings: list[str] = []
    epochs = {rows[r][0] for r in runs if r in rows and rows[r][0] is not None}
    if len(epochs) > 1:
        errors.append(f"runs span scoring epochs {sorted(epochs)}; they are not comparable")
    if any(r in rows and rows[r][0] is None for r in runs):
        warnings.append("some runs predate provenance; harness and builds unknown for those")

    def prov(run: str) -> dict:
        try:
            return json.loads(rows[run][1]) if run in rows and rows[run][1] else {}
        except ValueError:
            return {}

    commits = {(prov(r).get("harness") or {}).get("commit") for r in runs} - {None}
    if len(commits) > 1:
        warnings.append(f"runs come from {len(commits)} harness commits")
    for name in {n for r in runs for n in (prov(r).get("targets") or {})}:
        builds = {((prov(r).get("targets") or {}).get(name, {}).get("server") or {}).get("version") for r in runs}
        prints = {((prov(r).get("targets") or {}).get(name, {}).get("gguf") or {}).get("fingerprint") for r in runs}
        if len(builds - {None}) > 1:
            warnings.append(f"{name}: server build differs between runs")
        if len(prints - {None}) > 1:
            warnings.append(f"{name}: GGUF differs between runs")
    return errors, warnings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Run IDs of the repeats (2 or more)")
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--dimension", default="coding", help="Restrict to one dimension (default: coding)")
    ap.add_argument("--spread", type=float, default=0.09, help="G4 max weighted_score spread (default 0.09)")
    ap.add_argument("--context", type=int, default=60, help="Chars of context around a G1 diff")
    args = ap.parse_args()

    if len(args.runs) < 2:
        print("Need at least 2 runs to compare.", file=sys.stderr)
        return 2

    conn = sqlite3.connect(args.db)
    errors, warnings = mixed_provenance(conn, args.runs)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        return 2
    pairs = sorted(fetch_pairs(conn, args.runs, args.dimension))
    if not pairs:
        print("No matching (model, task) pairs found.", file=sys.stderr)
        return 2

    failures: dict[str, list[str]] = defaultdict(list)
    incomplete: list[str] = []
    rows = []

    for model, task in pairs:
        label = f"{model} / {task}"
        statuses, scores, traces, dets = [], [], [], []
        missing = False
        for run in args.runs:
            status, score, counted = results(conn, run, model, task)
            if status is None:
                missing = True
                break
            statuses.append(status)
            scores.append(score)
            traces.append(trace(conn, run, model, task))
            dets.append(deterministic_scores(conn, run, model, task))
            # A trace that was counted but not stored cannot be compared. Before
            # the persistence fix this was every failed task.
            if counted and not traces[-1]:
                incomplete.append(f"{label} [{run}]: {counted} calls counted, 0 stored")
        if missing:
            incomplete.append(f"{label}: absent from at least one run")
            continue

        g1 = len({repr(t) for t in traces}) == 1
        g2 = len(set(statuses)) == 1
        keys = set().union(*(d.keys() for d in dets)) if dets else set()
        g3 = all(len({d.get(k) for d in dets}) == 1 for k in keys)
        numeric = [s for s in scores if s is not None]
        spread = (max(numeric) - min(numeric)) if numeric else 0.0
        g4 = spread <= args.spread

        rows.append((label, g1, g2, g3, spread, g4, statuses))

        if not g1:
            base = traces[0]
            tag = ""
            for other_i, other in enumerate(traces[1:], start=1):
                for i in range(max(len(base), len(other))):
                    a = base[i] if i < len(base) else None
                    b = other[i] if i < len(other) else None
                    if a != b:
                        turn, idx = (a or b)[0], (a or b)[1]
                        ra = preceding_result(conn, args.runs[0], model, task, turn, idx)
                        rb = preceding_result(conn, args.runs[other_i], model, task, turn, idx)
                        p, kind = first_diff(ra, rb)
                        lo, hi = max(0, p - args.context), p + args.context
                        origin = first_differing_result(conn, args.runs[0], args.runs[other_i], model, task, turn, idx)
                        detail = (
                            f"  {label}: first divergence at turn {turn} call {idx}\n"
                            f"    preceding result {kind} at byte {p}\n"
                            f"      run A: ...{ra[lo:hi]!r}...\n"
                            f"      run B: ...{rb[lo:hi]!r}...\n"
                        )
                        # Classify on the earliest differing result: that is where
                        # the runs first saw different things.
                        oa, ob, op, okind = ra, rb, p, kind
                        if origin is not None:
                            ot, oi, op, okind, oa, ob = origin
                            if (ot, oi) != preceding_key(conn, args.runs[0], model, task, turn, idx):
                                olo, ohi = max(0, op - args.context), op + args.context
                                detail += (
                                    f"    earliest differing result: turn {ot} call {oi}, {okind} at byte {op}\n"
                                    f"      run A: ...{oa[olo:ohi]!r}...\n"
                                    f"      run B: ...{ob[olo:ohi]!r}...\n"
                                )
                        olo, ohi = max(0, op - args.context), op + args.context
                        hint = [h for h in VOLATILE_HINTS if h in oa[olo:ohi] or h in ob[olo:ohi]]
                        if not ra and not rb:
                            note = "no preceding result stored — trace unavailable, not evidence"
                        elif origin is None:
                            note = "every earlier result identical — the split did not come from a tool result"
                        elif line_permutation(oa, ob):
                            total, moved = permutation_shape(oa, ob)
                            tag = " [line-permutation only]"
                            note = permutation_note(total, moved)
                        elif okind == "differs" and in_latency_value(oa, ob, op):
                            tag = " [latency_ms only]"
                            note = latency_note()
                        else:
                            note = f"volatile markers present: {hint or 'NONE — investigate, this may be real'}"
                        failures["G1_detail"].append(detail + f"    {note}")
                        break
                break
            # Annotated, never excused: a permutation or a model-logged latency is still a G1 failure.
            failures["G1"].append(label + tag)
        if not g2:
            failures["G2"].append(f"{label}: {' -> '.join(statuses)}")
        if not g3:
            moved = [k for k in keys if len({d.get(k) for d in dets}) != 1]
            failures["G3"].append(f"{label}: {', '.join(sorted(moved))}")
        if not g4:
            failures["G4"].append(f"{label}: spread {spread:.3f} > {args.spread}")

    width = max(len(r[0]) for r in rows) if rows else 20
    print(f"\nDeterminism gate over {len(args.runs)} runs: {', '.join(args.runs)}")
    print(f"Dimension: {args.dimension or 'all'}    G4 threshold: {args.spread}\n")
    print(f"{'pair'.ljust(width)}  G1    G2    G3    spread  G4")
    print("-" * (width + 34))
    for label, g1, g2, g3, spread, g4, _ in rows:
        mark = lambda ok: " ok " if ok else "FAIL"  # noqa: E731
        print(f"{label.ljust(width)}  {mark(g1)}  {mark(g2)}  {mark(g3)}  {spread:6.3f}  {mark(g4)}")

    if incomplete:
        print("\nUNCOMPARABLE (gate cannot be evaluated on these):")
        for line in incomplete:
            print(f"  {line}")

    for gate in ("G1", "G2", "G3", "G4"):
        if failures[gate]:
            print(f"\n{gate} FAILURES:")
            for line in failures[gate]:
                print(f"  {line}")
    if failures["G1_detail"]:
        print("\nG1 divergence origins (the leak is in the earliest differing result before the split):")
        for line in failures["G1_detail"]:
            print(line)

    hard = any(failures[g] for g in ("G1", "G2", "G3", "G4")) or bool(incomplete)
    print("\n" + ("GATE FAILED" if hard else "GATE PASSED"))
    if incomplete and not any(failures[g] for g in ("G1", "G2", "G3", "G4")):
        print("(failed only because some pairs were uncomparable — fix those, then re-run)")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
