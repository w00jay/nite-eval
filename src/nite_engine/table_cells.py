"""One model's column in one family block of the table, read item by item across the model's runs of that row.

A family's items may sit in more than one run: an intake's smoke step runs a case in a launch of its own, and a
home database holds each item's latest run. So a case's cell is its item in the latest run that holds one, and the
family score is over those items by the one rule `store.score_cases` has. The cases are the latest run's. An
earlier run gives an item only for a case no later run holds, and only under its latest scoring at the current
engine epoch: one with no scoring at this epoch gives nothing, so a cell is never of two epochs. `--scoring SEQ` is
a number within one run, so it is refused for a cell that more than one run would fill; `--run` names the one.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from nite_engine import store
from nite_engine.checks import GATE, OUTCOME

if TYPE_CHECKING:
    import sqlite3


class TableError(RuntimeError):
    pass


def scoring(conn: sqlite3.Connection, run_id: str, seq: int | None) -> sqlite3.Row:
    if seq is None:
        row = store.latest_scoring(conn, run_id)
        if row is None:
            raise TableError(f"{run_id} has no scoring at engine epoch {store.ENGINE_EPOCH}; pass --scoring")
        return row
    row = conn.execute("SELECT * FROM fam_scorings WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()
    if row is None:
        raise TableError(f"{run_id} has no scoring {seq}")
    return row


def case_cell(conn: sqlite3.Connection, sid: int, r: sqlite3.Row, words: dict) -> tuple[str, str | None]:
    """A case's cell, and for a model failure its end, said under the narrow form's block."""
    if r["passed"] is None:
        return words["no_fit" if r["kind"] == "does_not_fit" else "excluded"], None
    if r["passed"]:
        return "PASS", None
    if r["kind"] == "model_failure":
        return words["model"].format(end=r["end_reason"]), r["end_reason"]
    kinds = {c["kind"] for c in conn.execute(
        "SELECT kind FROM fam_check_results WHERE scoring_id = ? AND run_id = ? AND model_name = ? AND task_id = ? "
        "AND passed = 0", (sid, r["run_id"], r["model_name"], r["task_id"]))}  # fmt: skip
    gate, outcome = GATE in kinds, OUTCOME in kinds
    return words["both" if gate and outcome else "gate" if gate else "outcome" if outcome else "fail"], None


def column(conn: sqlite3.Connection, runs: list[sqlite3.Row], row: str, seq: int | None, words: dict) -> dict:
    """The column of a row and model whose exported runs, in the order they ran, are `runs`.

    `runs` in the result are the runs that gave an item, the latest first, each with its scoring's seq and its
    cases; `run` and `seq` are the latest run's.
    """
    newest = runs[-1]
    cases = {c: bool(t) for c, t in json.loads(newest["cases_json"]).items()}
    taken: list[tuple[int, sqlite3.Row]] = []  # (scoring id, item row), a case once
    have: set[str] = set()
    used = []
    for run in reversed(runs):
        if run is newest:
            sc = scoring(conn, run["run_id"], seq)
        elif all(c in have for c in cases):
            break
        elif seq is not None:
            ids = ", ".join(sorted(r["run_id"] for r in runs))
            raise TableError(f"--scoring reads one run, and {row} of {newest['model_name']} is shown from more than "
                             f"one ({ids}): name one with --run")  # fmt: skip
        else:
            sc = store.latest_scoring(conn, run["run_id"])
            if sc is None:
                continue
        sid = int(sc["scoring_id"])
        mine = [r for r in store.item_scores(conn, sid)
                if r["case_name"] not in have and (run is newest or r["case_name"] in cases)]  # fmt: skip
        if mine or run is newest:
            used.append((run, sc["seq"], [r["case_name"] for r in sorted(mine, key=lambda r: _place(cases, r))]))
        taken += [(sid, r) for r in mine]
        have |= {r["case_name"] for r in mine}
    rows = [r for _, r in taken]
    per_case, ends, excluded, no_fit, hashes = {}, [], [], [], {}
    for sid, r in sorted(taken, key=lambda t: t[1]["task_id"]):
        per_case[r["case_name"]], end = case_cell(conn, sid, r, words)
        if end:
            ends.append((r["case_name"], end))
        if r["passed"] is None:
            (no_fit if r["kind"] == "does_not_fit" else excluded).append(
                (r["task_id"], r["end_reason"], r["end_source"], r["detail"])
            )
        hashes[r["case_name"]] = conn.execute(
            "SELECT item_hash FROM fam_items WHERE run_id = ? AND model_name = ? AND task_id = ?",
            (r["run_id"], r["model_name"], r["task_id"]),
        ).fetchone()[0]
    return {"run": newest, "seq": used[0][1], "runs": used, "fs": store.score_cases(cases, rows),
            "counts": store.item_counts(rows), "cases": per_case, "ends": ends, "twins": cases, "hashes": hashes,
            "excluded": excluded, "no_fit": no_fit}  # fmt: skip


def _place(cases: dict, r: sqlite3.Row) -> int:
    return list(cases).index(r["case_name"]) if r["case_name"] in cases else len(cases)
