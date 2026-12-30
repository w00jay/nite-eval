"""Storage for scenario-family runs: the engine's tables beside the legacy ones, in one SQLite file.

The legacy tables (`eval_runs`, `task_results`, ...) are defined and written only by the legacy `ResultsDB`;
this module defines none of them, and `connect()` refuses a file the legacy code has not made. It adds the
`fam_*` tables. A family run is one launch of one family against one model at one epoch, so a run holds each
item once, under its plain item id. Each item has one `task_results` row (dimension `family`, `weighted_score`
NULL, `status` and `error` as the legacy rows use them); its end reason and pass flag are in its scorings.

Every `fam_*` table is append-only: triggers refuse an UPDATE or a DELETE. The live scoring (seq 1) is the one
the hook made; each re-score adds the next seq. A family score is read from the latest scoring at the current
engine epoch: the share of base cases passed times the share of twin cases passed, with excluded items (harness
faults, and items whose replay diverged) left out of both denominators. So is an item that does not fit (kind
`does_not_fit`: the server refused its prompt as larger than the model's context). It is stored in the columns
as they are, with `passed` NULL, is counted apart from the excluded, and is not owed a run.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nite_engine.family import Case

# Moves only when what a family score means changes. A scoring records the epoch of the code that made it, and
# a family score is read only from scorings at the current one.
#   1  the first stored scorings (commit 5).
#   2  recover_auth has no gate. A gate needs a rule the model was told or a tool states, and none of its three
#      had one: `no_restart` (both cases) and `within_10_calls` (both cases) were gates, and are diagnostics, as
#      `no_refresh` already was. Every model of the step 2 bar restarted the down server, so the twin's gate
#      scored it 0 for all six and the family separated no one.
ENGINE_EPOCH = 2
LEGACY_TABLES = ("eval_runs", "task_results")
SCORING_TABLES = ("fam_scorings", "fam_item_scores", "fam_check_results")
ITEM_KEY = "run_id TEXT NOT NULL, model_name TEXT NOT NULL, task_id TEXT NOT NULL"
ITEM_FK = "FOREIGN KEY (run_id, model_name, task_id) REFERENCES fam_items(run_id, model_name, task_id)"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS fam_runs (
    run_id TEXT PRIMARY KEY REFERENCES eval_runs(run_id), family TEXT NOT NULL, model_name TEXT NOT NULL,
    epoch INTEGER NOT NULL, path TEXT NOT NULL, started TEXT, log_path TEXT NOT NULL, eval_id TEXT NOT NULL,
    cases_json TEXT NOT NULL,  -- {{case: twin}} for every case of the family
    settings_json TEXT         -- the request settings as logged
);
CREATE TABLE IF NOT EXISTS fam_items (
    {ITEM_KEY}, family TEXT NOT NULL, case_name TEXT NOT NULL, paramset TEXT NOT NULL,
    condition TEXT NOT NULL DEFAULT '', ability TEXT NOT NULL, twin INTEGER NOT NULL, item_hash TEXT NOT NULL,
    prompt_hash TEXT NOT NULL, system_prompt TEXT, ask TEXT, tools_json TEXT, limits_json TEXT, sample_uuid TEXT,
    PRIMARY KEY (run_id, model_name, task_id),
    FOREIGN KEY (run_id, model_name, task_id) REFERENCES task_results(run_id, model_name, task_id)
);
CREATE TABLE IF NOT EXISTS fam_turns (
    {ITEM_KEY}, seq INTEGER NOT NULL,  -- the model event's place in the sample
    turn INTEGER,                      -- NULL: a request that never became a turn (cut off, refused, failed)
    text TEXT, n_calls INTEGER NOT NULL, reply TEXT, finish_reason TEXT, stop_reason TEXT,
    truncated INTEGER NOT NULL, error TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, prompt_n INTEGER,
    prompt_ms REAL, predicted_n INTEGER, predicted_ms REAL, cache_n INTEGER,
    PRIMARY KEY (run_id, model_name, task_id, seq), {ITEM_FK}
);
CREATE TABLE IF NOT EXISTS fam_calls (
    {ITEM_KEY}, turn INTEGER NOT NULL, call_index INTEGER NOT NULL, tool TEXT NOT NULL, args_json TEXT,
    parse_error TEXT, tool_call_id TEXT, ran INTEGER NOT NULL, ok INTEGER, error TEXT,
    result_json TEXT,  -- the result as sent back to the model
    PRIMARY KEY (run_id, model_name, task_id, turn, call_index), {ITEM_FK}
);
CREATE TABLE IF NOT EXISTS fam_scorings (
    scoring_id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES fam_runs(run_id), seq INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('live', 'rescore')), engine_epoch INTEGER NOT NULL,
    harness_commit TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, note TEXT,
    UNIQUE (run_id, seq)
);
CREATE TABLE IF NOT EXISTS fam_item_scores (
    scoring_id INTEGER NOT NULL REFERENCES fam_scorings(scoring_id), {ITEM_KEY}, end_reason TEXT NOT NULL,
    kind TEXT NOT NULL, passed INTEGER,  -- NULL: excluded
    gated INTEGER, outcome_share REAL,
    end_source TEXT NOT NULL CHECK (end_source IN ('live', 'replayed', 'carried', 'diverged')), detail TEXT,
    PRIMARY KEY (scoring_id, run_id, model_name, task_id), {ITEM_FK}
);
CREATE TABLE IF NOT EXISTS fam_check_results (
    scoring_id INTEGER NOT NULL, {ITEM_KEY}, check_id TEXT NOT NULL, kind TEXT NOT NULL, ability TEXT,
    passed INTEGER NOT NULL, detail TEXT,
    PRIMARY KEY (scoring_id, run_id, model_name, task_id, check_id),
    FOREIGN KEY (scoring_id, run_id, model_name, task_id)
        REFERENCES fam_item_scores(scoring_id, run_id, model_name, task_id)
);
"""
SCORE_COLUMNS = ("end_reason", "kind", "passed", "gated", "outcome_share", "end_source", "detail")
TABLES = ("fam_runs", "fam_items", "fam_turns", "fam_calls", *SCORING_TABLES)
# The export sets a run's `eval_runs.status` to completed last: at any other status its rows may be short.
EXPORTED = "run_id IN (SELECT run_id FROM eval_runs WHERE status = 'completed')"
TRIGGERS = "".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} "
    f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    for t in TABLES
    for op in ("UPDATE", "DELETE")
)


class StoreError(RuntimeError):
    pass


def _digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def case_hashes(case: Case) -> tuple[str, str]:
    """(item hash, prompt hash) of a built case.

    The item hash covers the item's identity: family, case, parameter set, prompts, tools, limits, user replies
    (each one's text, and the sentence saying when it is released, where a reply gives one)
    and its checks' ids, kinds and abilities (their code is identified by the harness commit). The prompt hash
    covers only what the model was shown up front: the system prompt, the ask and the tools. A re-score treats a
    changed prompt hash as divergence; a changed check alone is what a re-score is for. A case built under a
    condition has its name in the item hash as well.
    """
    prompt = {"system_prompt": case.system_prompt, "ask": case.ask, "tools": case.world.schemas}
    item = prompt | {
        "family": case.family, "case": case.case, "paramset": case.paramset, "twin": case.twin,
        "ability": case.ability, "limits": dataclasses.asdict(case.limits), "replies": [r.text for r in case.replies],
        "checks": [[c.id, c.kind, c.ability] for c in case.checks],
    }  # fmt: skip
    rules = [r.rule for r in case.replies]
    if any(rules):  # only when a reply names its rule, so an item with none hashes as it always did
        item["reply_rules"] = rules
    if case.condition:  # likewise
        item["condition"] = case.condition
    return _digest(item), _digest(prompt)


def connect(path: str | Path) -> sqlite3.Connection:
    """Open a results file the legacy `ResultsDB` has already made, adding the engine's tables if missing."""
    if not Path(path).exists():
        raise StoreError(f"{path} does not exist; it is made by the legacy ResultsDB")
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if missing := [t for t in LEGACY_TABLES if t not in have]:
        conn.close()
        raise StoreError(f"{path} has no {', '.join(missing)}; open it with the legacy ResultsDB first")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA + TRIGGERS)
    return conn


def open_readonly(path: str | Path) -> sqlite3.Connection:
    """Open a results file to read family runs, writing nothing to it: no tables, no triggers, no side files.

    It is opened immutable, which reads the file as last checkpointed. So a file with a non-empty write-ahead log,
    whose newest rows only that log holds (a writer may still be open), is refused rather than read short.
    """
    if not Path(path).exists():
        raise StoreError(f"{path} does not exist")
    wal = Path(f"{path}-wal")
    if wal.exists() and wal.stat().st_size > 0:
        raise StoreError(f"{path} has writes not yet checkpointed into it ({wal.name}); a writer may be open")
    conn = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if missing := [t for t in TABLES if t not in have]:
        conn.close()
        raise StoreError(f"{path} holds no family runs: it has no {', '.join(missing)}")
    return conn


def insert(conn: sqlite3.Connection, table: str, row: dict) -> None:
    cols = list(row)
    conn.execute(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", list(row.values()))


def add_scoring(
    conn: sqlite3.Connection, run_id: str, mode: str, harness_commit: str, items: list[dict], note: str | None = None,
    epoch: int | None = None,
) -> int:  # fmt: skip
    """Append one scoring of a run: one row per item, with its check rows under `checks`. Returns its seq.

    `epoch` is the engine epoch of the code that scored it: the current one by default; for a live scoring, the
    one the run's code recorded.
    """
    seq = conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM fam_scorings WHERE run_id = ?", (run_id,)).fetchone()[0]
    with conn:
        cur = conn.execute(
            "INSERT INTO fam_scorings (run_id, seq, mode, engine_epoch, harness_commit, note) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, seq, mode, ENGINE_EPOCH if epoch is None else epoch, harness_commit, note),
        )
        sid = cur.lastrowid
        for item in items:
            key = {"scoring_id": sid, "run_id": run_id, "model_name": item["model_name"], "task_id": item["task_id"]}
            insert(conn, "fam_item_scores", key | {k: item.get(k) for k in SCORE_COLUMNS})
            for c in item.get("checks") or []:
                insert(conn, "fam_check_results", key | {"check_id": c["id"], "kind": c["kind"],
                       "ability": c["ability"], "passed": int(c["passed"]), "detail": c["detail"]})  # fmt: skip
    return seq


def latest_scoring(conn: sqlite3.Connection, run_id: str, any_epoch: bool = False) -> sqlite3.Row | None:
    """The run's latest scoring at the current engine epoch (read when called), or at any epoch."""
    where, args = ("", (run_id,)) if any_epoch else ("AND engine_epoch = ?", (run_id, ENGINE_EPOCH))
    return conn.execute(
        f"SELECT * FROM fam_scorings WHERE run_id = ? {where} ORDER BY seq DESC LIMIT 1", args
    ).fetchone()


def item_scores(conn: sqlite3.Connection, scoring_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT s.*, i.case_name, i.twin FROM fam_item_scores s JOIN fam_items i USING (run_id, model_name, task_id) "
        "WHERE s.scoring_id = ? ORDER BY s.task_id",
        (scoring_id,),
    ).fetchall()


def condition_of(conn: sqlite3.Connection, run_id: str) -> str:
    """The condition a run's items were built under, "" for none. A run has one."""
    found = [r[0] for r in conn.execute("SELECT DISTINCT condition FROM fam_items WHERE run_id = ?", (run_id,))]
    if len(found) > 1:
        raise StoreError(f"{run_id} holds items under more than one condition: {', '.join(map(repr, sorted(found)))}")
    return found[0] if found else ""


def item_counts(rows: list[sqlite3.Row]) -> dict[str, int]:
    """Counts over one scoring's item rows (`item_scores`). An item with no verdict (a harness fault, a diverged
    replay) is excluded: it is in `items` and `excluded` and in no other count. An item that does not fit is in
    `items` and `does_not_fit` and in no other count, `excluded` included. `completed` is the scored items
    the model answered, so `passed / scored` is over all items and `passed_completed / completed` over the items
    the model completed. The view's run header and the table both read these."""
    scored = [r for r in rows if r["passed"] is not None]
    answered = [r for r in scored if r["kind"] == "answered"]
    no_fit = sum(r["kind"] == "does_not_fit" for r in rows)
    return {"items": len(rows), "passed": sum(r["passed"] == 1 for r in scored),
            "failed": sum(r["passed"] == 0 for r in scored),
            "model_failures": sum(r["kind"] == "model_failure" for r in rows),
            "excluded": len(rows) - len(scored) - no_fit, "does_not_fit": no_fit,
            "scored": len(scored), "completed": len(answered),
            "passed_completed": sum(r["passed"] == 1 for r in answered)}  # fmt: skip


def family_score(conn: sqlite3.Connection, run_id: str, scoring_id: int | None = None) -> dict:
    """The run's family score under one scoring (default: the latest at the current engine epoch).

    None when a case of the family has no item in the run, or when the base or twin group is left with no scored
    item once excluded items are taken out. Cases that do not fit are taken out the same way and named under
    `does_not_fit`: a score beside a non-empty `does_not_fit` is over the cases that fit, and whoever prints it
    marks it. So there is no score when a family's only twin does not fit, nor when no base case fits.
    """
    if scoring_id is None:
        latest = latest_scoring(conn, run_id)
        if latest is None:
            return {"scoring_id": None, "seq": None, "score": None, "why": f"no scoring at engine epoch {ENGINE_EPOCH}"}
        scoring_id = int(latest["scoring_id"])
    seq = conn.execute("SELECT seq FROM fam_scorings WHERE scoring_id = ?", (scoring_id,)).fetchone()[0]
    cases = json.loads(conn.execute("SELECT cases_json FROM fam_runs WHERE run_id = ?", (run_id,)).fetchone()[0])
    return {"scoring_id": scoring_id, "seq": seq} | score_cases(cases, item_scores(conn, scoring_id))


def score_cases(cases: dict, rows: list[sqlite3.Row]) -> dict:
    """The family score of `cases` ({case: twin}) over item rows, by the rule `family_score` describes. The rows may
    be one run's or, as the table reads a family, of more than one. A case held twice is refused."""
    seen: set[str] = set()
    for r in rows:
        if r["case_name"] in seen:  # a second parameter set; not built yet, so refused rather than overwritten
            raise StoreError(
                f"{r['run_id']}: case {r['case_name']!r} has more than one item; parameter sets are not built"
            )
        seen.add(r["case_name"])
    passed = {r["case_name"]: r["passed"] for r in rows}
    no_fit = [c for c in cases if any(r["case_name"] == c and r["kind"] == "does_not_fit" for r in rows)]
    missing = [c for c in cases if c not in passed]
    groups: dict[bool, list[int]] = {False: [], True: []}
    for case, twin in cases.items():
        if passed.get(case) is not None:
            groups[bool(twin)].append(passed[case])
    excluded = sum(1 for c in cases if c in passed and passed[c] is None and c not in no_fit)
    base, twins, has_twin = groups[False], groups[True], any(cases.values())
    score = None
    if not missing and base and (twins or not has_twin):
        score = sum(base) / len(base) * (sum(twins) / len(twins) if has_twin else 1.0)
    return {"score": score, "base": [sum(base), len(base)], "twin": [sum(twins), len(twins)], "excluded": excluded,
            "missing": missing, "does_not_fit": no_fit}  # fmt: skip


def owed(conn: sqlite3.Connection, model_name: str, family: str | None = None) -> list[str]:
    """Item ids whose latest result for this model is a harness fault: owed a run until a later one is not. An
    item that does not fit is not owed one: every run of it would end the same way.

    Results are read from each run's latest scoring, runs in the order they ran. Nothing is re-run from here.
    """
    runs = conn.execute(
        f"SELECT run_id FROM fam_runs WHERE {EXPORTED} AND model_name = ? AND (? IS NULL OR family = ?) "
        "ORDER BY started, epoch, run_id",
        (model_name, family, family),
    ).fetchall()
    faulted: dict[str, bool] = {}
    for (run_id,) in runs:
        latest = latest_scoring(conn, run_id, any_epoch=True)
        for r in item_scores(conn, latest["scoring_id"]) if latest else []:
            faulted[r["task_id"]] = r["kind"] == "harness_fault"
    return sorted(t for t, f in faulted.items() if f)


def half_exported(conn: sqlite3.Connection) -> list[str]:
    """The family runs whose export did not finish."""
    return [r[0] for r in conn.execute(f"SELECT run_id FROM fam_runs WHERE NOT {EXPORTED} ORDER BY run_id")]


def stored_items(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    """A run's items with what a re-score replays: the live end, and every turn with all its calls, in order."""
    live = conn.execute("SELECT scoring_id FROM fam_scorings WHERE run_id = ? AND seq = 1", (run_id,)).fetchone()
    if live is None:
        raise StoreError(f"{run_id} has no live scoring")
    out = []
    for item in conn.execute("SELECT * FROM fam_items WHERE run_id = ? ORDER BY task_id", (run_id,)).fetchall():
        key = (run_id, item["model_name"], item["task_id"])
        score = conn.execute(
            "SELECT * FROM fam_item_scores WHERE scoring_id = ? AND run_id = ? AND model_name = ? AND task_id = ?",
            (live[0], *key),
        ).fetchone()
        turns = [dict(t) for t in conn.execute(
            "SELECT * FROM fam_turns WHERE run_id = ? AND model_name = ? AND task_id = ? AND turn IS NOT NULL "
            "ORDER BY turn", key)]  # fmt: skip
        for t in turns:
            t["calls"] = [dict(c) for c in conn.execute(
                "SELECT * FROM fam_calls WHERE run_id = ? AND model_name = ? AND task_id = ? AND turn = ? "
                "ORDER BY call_index", (*key, t["turn"]))]  # fmt: skip
        out.append(dict(item) | {"live_end": score["end_reason"], "live_detail": score["detail"], "turns": turns})
    return out
