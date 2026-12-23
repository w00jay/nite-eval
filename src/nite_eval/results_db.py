"""SQLite storage for evaluation results, checkpointing, and resume.

Schema:
  eval_runs      — top-level run metadata (one per overnight run)
  task_results   — per-model per-task results (the checkpoint unit)
  score_details  — per-dimension scores with judge reasoning
  tool_calls     — recorded tool call sequences for provenance
  turn_texts     — per-turn assistant prose, so what a judge saw is checkable
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id         TEXT PRIMARY KEY,
    started_at     REAL NOT NULL,
    finished_at    REAL,
    status         TEXT NOT NULL DEFAULT 'running',  -- running, completed, failed
    models         TEXT NOT NULL,  -- JSON array of model names
    config_snapshot TEXT  -- JSON dump of eval config for reproducibility
);

CREATE TABLE IF NOT EXISTS task_results (
    run_id          TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    dimension       TEXT NOT NULL,
    difficulty      TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',  -- pending, running, completed, failed, skipped
    started_at      REAL,
    finished_at     REAL,
    final_response  TEXT,
    total_turns     INTEGER,
    total_tool_calls INTEGER,
    total_latency_ms REAL,
    reached_max_turns INTEGER,  -- 0/1 boolean
    weighted_score  REAL,       -- final weighted composite for this task
    error           TEXT,
    PRIMARY KEY (run_id, model_name, task_id),
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
);

CREATE TABLE IF NOT EXISTS score_details (
    run_id        TEXT NOT NULL,
    model_name    TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    dimension     TEXT NOT NULL,  -- scoring dimension name
    method        TEXT NOT NULL,  -- judge_rubric, sequence_match, checklist, etc.
    raw_score     REAL,
    normalized    REAL,           -- 0.0-1.0
    weight        REAL,
    judge_model   TEXT,           -- which judge scored this (flow-judge, reward-anything, null for deterministic)
    reasoning     TEXT,           -- judge reasoning text
    confidence    REAL,           -- judge confidence (from averaging)
    details_json  TEXT,           -- full details as JSON
    PRIMARY KEY (run_id, model_name, task_id, dimension),
    FOREIGN KEY (run_id, model_name, task_id)
        REFERENCES task_results(run_id, model_name, task_id)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    run_id      TEXT NOT NULL,
    model_name  TEXT NOT NULL,
    task_id     TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    call_index  INTEGER NOT NULL,  -- position within the turn
    tool_name   TEXT NOT NULL,
    arguments   TEXT,              -- JSON
    result      TEXT,              -- JSON mock response
    PRIMARY KEY (run_id, model_name, task_id, turn, call_index),
    FOREIGN KEY (run_id, model_name, task_id)
        REFERENCES task_results(run_id, model_name, task_id)
);

-- Added 2026-12-12. final_response is the last tool-free turn only, and text
-- written alongside an earlier tool call was stored nowhere, so a judge scoring
-- a coda instead of the plan was invisible in the DB. CREATE IF NOT EXISTS
-- runs on every open, so an existing DB gains the table empty.
CREATE TABLE IF NOT EXISTS turn_texts (
    run_id          TEXT NOT NULL,
    model_name      TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    turn            INTEGER NOT NULL,
    content         TEXT,               -- assistant prose; tool-call blocks stripped, reasoning excluded
    made_tool_call  INTEGER NOT NULL,   -- 0/1
    from_reasoning  INTEGER NOT NULL DEFAULT 0,  -- 1: the turn's text was reasoning_content, so content is ''
    PRIMARY KEY (run_id, model_name, task_id, turn),
    FOREIGN KEY (run_id, model_name, task_id)
        REFERENCES task_results(run_id, model_name, task_id)
);

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_task_results_status
    ON task_results(run_id, status);
CREATE INDEX IF NOT EXISTS idx_task_results_model
    ON task_results(run_id, model_name);
CREATE INDEX IF NOT EXISTS idx_task_results_dimension
    ON task_results(run_id, dimension);
"""


def _json_or_none(value: object) -> str | None:
    """NULL for an absent field, so a call whose result never came back reads
    back as {} instead of as the JSON string "null". `default=str` keeps an
    unserialisable sandbox payload from failing the write for the whole task.
    """
    return None if value is None else json.dumps(value, default=str)


@dataclass
class PendingTask:
    """A task that still needs to be run for a model."""

    model_name: str
    task_id: str
    dimension: str
    difficulty: str


class ResultsDB:
    """SQLite database for evaluation results and checkpointing."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        cursor = self._conn.cursor()
        cursor.executescript(SCHEMA_SQL)

        self._add_missing_columns(cursor)

        # Check/set schema version
        cursor.execute("SELECT COUNT(*) FROM schema_version")
        if cursor.fetchone()[0] == 0:
            cursor.execute("INSERT INTO schema_version VALUES (?)", (SCHEMA_VERSION,))
        self._conn.commit()

    # Columns added after the initial schema. SCHEMA_SQL only runs CREATE TABLE
    # IF NOT EXISTS, so an existing results DB would silently never gain them.
    ADDED_COLUMNS = (
        ("task_results", "repaired_tool_calls", "INTEGER DEFAULT 0"),
        # Fraction of a task's declared weight that had no implementation and
        # was excluded from the average. A score means little without it: 0.86
        # over 35% of the criteria is not the same claim as 0.86 over all of
        # them.
        ("task_results", "unscored_weight", "REAL DEFAULT 0"),
        # Tool calls the task's mocks could not answer. A fixture gap and a bad
        # answer are indistinguishable in a score, so the count is stored to
        # keep them apart.
        ("task_results", "unmatched_mock_calls", "INTEGER DEFAULT 0"),
        # A bounded JSON sample of those calls. The count says a gap happened;
        # only the arguments say whether the fixture was too narrow or the
        # model emitted a call nothing could match, and the report told readers
        # to assume the former.
        ("task_results", "unmatched_mock_samples", "TEXT"),
        # Tokens generated and consumed across every generation the task made.
        # total_latency_ms alone measures how long a model took, not how fast
        # it generates, so a terse model and a quick one are indistinguishable
        # in the report. NULL means the server reported no usage block; 0 would
        # claim the model generated nothing.
        ("task_results", "completion_tokens", "INTEGER"),
        ("task_results", "prompt_tokens", "INTEGER"),
        # Decoder-only totals from the server's `timings` block. completion_tokens
        # over wall clock measures end-to-end task throughput, which is confounded
        # by turn count: a model that loops spends its time on prompt processing
        # and reads slow even when it decodes fast. Qwopus3.8 read 37.4 tok/s
        # against qwen3.8-27b's 38.4 while using 2.7x the prompt tokens, and that
        # comparison said nothing about either decoder. predicted_n / predicted_ms
        # is decode speed proper. NULL means the server reported no timings block.
        ("task_results", "predicted_ms", "REAL"),
        ("task_results", "predicted_n", "INTEGER"),
        # How many tools the task offered. A task completing with zero tool
        # calls only means something if there were tools to call, and the
        # report cannot tell the two apart from the DB alone. NULL for runs
        # before 2026-09-06, which is why the report skips those rather than
        # reading a missing count as "no tools offered".
        ("task_results", "tools_declared", "INTEGER"),
        # Which backend generated the run and under which tool-calling format.
        # A local model on Hermes tags and a frontier model on its native tool
        # API are not doing the same task, so a score comparison across the two
        # needs the format visible rather than inferred from the model name.
        # NULL for runs before frontier support, which is why the report treats
        # a missing value as "unknown" rather than "local".
        ("task_results", "provider", "TEXT"),
        ("task_results", "native_tools", "INTEGER"),
        # Measured API spend for this task, from the provider's own usage
        # numbers. 0 for local models, NULL for runs that predate pricing.
        ("task_results", "cost_usd", "REAL"),
        ("eval_runs", "total_cost_usd", "REAL"),
        # What produced the run: harness commit, server builds, GGUF
        # fingerprints, judge builds, sandbox image IDs (see provenance.py).
        # The config snapshot alone could not tell a model change from a
        # rebuilt llama.cpp or a re-downloaded GGUF.
        ("eval_runs", "provenance", "TEXT"),
        # Runs from different scoring epochs are not comparable. NULL for runs
        # that predate the field.
        ("eval_runs", "scoring_epoch", "INTEGER"),
    )

    def _add_missing_columns(self, cursor: sqlite3.Cursor) -> None:
        for table, column, decl in self.ADDED_COLUMNS:
            existing = {r[1] for r in cursor.execute(f"PRAGMA table_info({table})")}
            if column not in existing:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    # --- Run management ---

    def create_run(
        self,
        run_id: str,
        models: list[str],
        config: dict | None = None,
        provenance: dict | None = None,
    ) -> None:
        """Create a new evaluation run."""
        self._conn.execute(
            "INSERT INTO eval_runs (run_id, started_at, status, models, config_snapshot, provenance, scoring_epoch)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                time.time(),
                "running",
                json.dumps(models),
                json.dumps(config) if config else None,
                json.dumps(provenance, default=str) if provenance else None,
                (provenance or {}).get("scoring_epoch"),
            ),
        )
        self._conn.commit()

    def get_run_provenance(self, run_id: str) -> tuple[dict | None, int | None]:
        """(provenance, scoring_epoch) for a run; (None, None) for runs that predate them."""
        row = self._conn.execute(
            "SELECT provenance, scoring_epoch FROM eval_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not row:
            return None, None
        try:
            prov = json.loads(row[0]) if row[0] else None
        except ValueError:
            prov = None
        return prov, row[1]

    def finish_run(self, run_id: str, status: str = "completed", total_cost_usd: float | None = None) -> None:
        """Mark a run as finished."""
        self._conn.execute(
            "UPDATE eval_runs SET finished_at = ?, status = ?, total_cost_usd = ? WHERE run_id = ?",
            (time.time(), status, total_cost_usd, run_id),
        )
        self._conn.commit()

    def get_run_status(self, run_id: str) -> str | None:
        """Get the status of a run, or None if it doesn't exist."""
        cursor = self._conn.execute("SELECT status FROM eval_runs WHERE run_id = ?", (run_id,))
        row = cursor.fetchone()
        return row[0] if row else None

    # --- Task checkpointing ---

    def register_tasks(
        self,
        run_id: str,
        models: list[str],
        tasks: list[tuple[str, str, str]],
    ) -> None:
        """Register all (model, task) pairs for a run as pending.

        Args:
            tasks: list of (task_id, dimension, difficulty) tuples
        """
        rows = [
            (run_id, model, task_id, dimension, difficulty)
            for model in models
            for task_id, dimension, difficulty in tasks
        ]
        self._conn.executemany(
            "INSERT OR IGNORE INTO task_results"
            " (run_id, model_name, task_id, dimension, difficulty)"
            " VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()

    def get_pending_tasks(self, run_id: str, model_name: str) -> list[PendingTask]:
        """Get tasks that haven't completed for a model in this run."""
        cursor = self._conn.execute(
            "SELECT model_name, task_id, dimension, difficulty FROM task_results "
            "WHERE run_id = ? AND model_name = ? AND status IN ('pending', 'running')",
            (run_id, model_name),
        )
        return [PendingTask(*row) for row in cursor.fetchall()]

    def mark_task_running(self, run_id: str, model_name: str, task_id: str) -> None:
        self._conn.execute(
            "UPDATE task_results SET status = 'running', started_at = ? "
            "WHERE run_id = ? AND model_name = ? AND task_id = ?",
            (time.time(), run_id, model_name, task_id),
        )
        self._conn.commit()

    def save_task_result(
        self,
        run_id: str,
        model_name: str,
        task_id: str,
        final_response: str,
        total_turns: int,
        total_tool_calls: int,
        total_latency_ms: float,
        reached_max_turns: bool,
        weighted_score: float,
        error: str | None = None,
        repaired_tool_calls: int = 0,
        unscored_weight: float = 0.0,
        unmatched_mock_calls: int = 0,
        completion_tokens: int | None = None,
        prompt_tokens: int | None = None,
        predicted_ms: float | None = None,
        predicted_n: int | None = None,
        unmatched_mock_samples: str | None = None,
        tools_declared: int | None = None,
        provider: str | None = None,
        native_tools: bool | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """Save a completed task result (the checkpoint)."""
        status = "failed" if error else "completed"
        self._conn.execute(
            "UPDATE task_results SET "
            "status = ?, finished_at = ?, final_response = ?, "
            "total_turns = ?, total_tool_calls = ?, total_latency_ms = ?, "
            "reached_max_turns = ?, weighted_score = ?, error = ?, "
            "repaired_tool_calls = ?, unscored_weight = ?, unmatched_mock_calls = ?, "
            "completion_tokens = ?, prompt_tokens = ?, predicted_ms = ?, predicted_n = ?, unmatched_mock_samples = ?, "
            "tools_declared = ?, provider = ?, native_tools = ?, cost_usd = ? "
            "WHERE run_id = ? AND model_name = ? AND task_id = ?",
            (
                status,
                time.time(),
                final_response,
                total_turns,
                total_tool_calls,
                total_latency_ms,
                int(reached_max_turns),
                weighted_score,
                error,
                repaired_tool_calls,
                unscored_weight,
                unmatched_mock_calls,
                completion_tokens,
                prompt_tokens,
                predicted_ms,
                predicted_n,
                unmatched_mock_samples,
                tools_declared,
                provider,
                None if native_tools is None else int(native_tools),
                cost_usd,
                run_id,
                model_name,
                task_id,
            ),
        )
        self._conn.commit()

    # --- Score details ---

    def save_score(
        self,
        run_id: str,
        model_name: str,
        task_id: str,
        dimension: str,
        method: str,
        raw_score: float | None,
        normalized: float | None,
        weight: float,
        judge_model: str | None = None,
        reasoning: str | None = None,
        confidence: float | None = None,
        details: dict | None = None,
    ) -> None:
        """Save a per-dimension score."""
        self._conn.execute(
            "INSERT OR REPLACE INTO score_details "
            "(run_id, model_name, task_id, dimension, method, raw_score, normalized, "
            "weight, judge_model, reasoning, confidence, details_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                model_name,
                task_id,
                dimension,
                method,
                raw_score,
                normalized,
                weight,
                judge_model,
                reasoning,
                confidence,
                json.dumps(details) if details else None,
            ),
        )
        self._conn.commit()

    # --- Tool call recording ---

    def save_tool_calls(
        self,
        run_id: str,
        model_name: str,
        task_id: str,
        calls: list[dict],
    ) -> None:
        """Save tool call sequence from a conversation.

        Args:
            calls: list of {turn, call_index, tool_name, arguments, result}
        """
        rows = []
        skipped = 0
        for c in calls:
            # turn, call_index and tool_name are NOT NULL, and executemany
            # aborts the whole batch on one bad row — so a single unusable
            # record would cost the entire task's trace. Drop it instead.
            if c.get("turn") is None or c.get("call_index") is None or not c.get("tool_name"):
                skipped += 1
                continue
            rows.append(
                (
                    run_id,
                    model_name,
                    task_id,
                    c["turn"],
                    c["call_index"],
                    c["tool_name"],
                    _json_or_none(c.get("arguments")),
                    _json_or_none(c.get("result")),
                )
            )
        if skipped:
            logger.warning(
                "Skipped %d unidentifiable tool call record(s) for %s/%s/%s",
                skipped,
                run_id,
                model_name,
                task_id,
            )
        self._conn.executemany(
            "INSERT OR REPLACE INTO tool_calls "
            "(run_id, model_name, task_id, turn, call_index, tool_name, arguments, result) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()

    def get_tool_calls(self, run_id: str, model_name: str, task_id: str) -> list[dict]:
        """Retrieve tool calls for scoring."""
        cursor = self._conn.execute(
            "SELECT turn, call_index, tool_name, arguments, result FROM tool_calls "
            "WHERE run_id = ? AND model_name = ? AND task_id = ? "
            "ORDER BY turn, call_index",
            (run_id, model_name, task_id),
        )
        return [
            {
                "turn": row[0],
                "call_index": row[1],
                "name": row[2],
                "arguments": json.loads(row[3]) if row[3] else {},
                "result": json.loads(row[4]) if row[4] else {},
            }
            for row in cursor.fetchall()
        ]

    # --- Per-turn prose ---

    def save_turn_texts(self, run_id: str, model_name: str, task_id: str, turns: list[dict]) -> None:
        """Save one row per turn: {turn, content, made_tool_call, from_reasoning}."""
        self._conn.executemany(
            "INSERT OR REPLACE INTO turn_texts "
            "(run_id, model_name, task_id, turn, content, made_tool_call, from_reasoning) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    model_name,
                    task_id,
                    t["turn"],
                    t.get("content") or "",
                    int(bool(t.get("made_tool_call"))),
                    int(bool(t.get("from_reasoning"))),
                )
                for t in turns
            ],
        )
        self._conn.commit()

    def get_turn_texts(self, run_id: str, model_name: str, task_id: str) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT turn, content, made_tool_call, from_reasoning FROM turn_texts "
            "WHERE run_id = ? AND model_name = ? AND task_id = ? ORDER BY turn",
            (run_id, model_name, task_id),
        )
        return [
            {"turn": r[0], "content": r[1], "made_tool_call": bool(r[2]), "from_reasoning": bool(r[3])}
            for r in cursor.fetchall()
        ]

    # --- Query helpers ---

    def get_model_scores(self, run_id: str, model_name: str) -> list[dict]:
        """Get all task scores for a model in a run."""
        cursor = self._conn.execute(
            "SELECT task_id, dimension, difficulty, weighted_score, status, total_latency_ms "
            "FROM task_results WHERE run_id = ? AND model_name = ? ORDER BY task_id",
            (run_id, model_name),
        )
        return [
            {
                "task_id": row[0],
                "dimension": row[1],
                "difficulty": row[2],
                "weighted_score": row[3],
                "status": row[4],
                "latency_ms": row[5],
            }
            for row in cursor.fetchall()
        ]

    def get_dimension_averages(
        self, run_id: str, model_name: str, exclude_tasks: Collection[str] = ()
    ) -> dict[str, float]:
        """Get average weighted score per dimension for a model.

        A failed task scores 0 in its dimension rather than being left out.
        Averaging only completed tasks meant a model was judged on the tasks it
        managed to finish, so failing more tasks raised the average of what
        remained: in run-20260831-173704 ornith's coding read 0.60 off the one
        coding task of four that completed, and in run-20260831-163006 all four
        failed, the dimension vanished from the dict entirely, and
        compute_composite renormalised over the survivors to give 0.80 where
        four-dimension scoring gives 0.60.

        Tasks still pending are excluded, so an interrupted run does not score
        work it never attempted, and a dimension with nothing terminal in it —
        a --dimension filtered run — stays absent rather than becoming a
        phantom zero.

        This changes what every dimension score means. Numbers from before it
        are not comparable to numbers after, for any model.

        `exclude_tasks` are run and shown but left out of the means, and so out
        of the composite (a task's `in_composite: false`, cut-over 1).
        """
        excluded = sorted(exclude_tasks)
        not_in = f"AND task_id NOT IN ({', '.join('?' * len(excluded))}) " if excluded else ""
        cursor = self._conn.execute(
            "SELECT dimension, "
            "AVG(CASE WHEN status IN ('completed', 'failed') "
            "    THEN COALESCE(weighted_score, 0.0) END) "
            f"FROM task_results WHERE run_id = ? AND model_name = ? {not_in}"
            "GROUP BY dimension "
            "HAVING SUM(CASE WHEN status IN ('completed', 'failed') THEN 1 ELSE 0 END) > 0",
            (run_id, model_name, *excluded),
        )
        return {row[0]: row[1] for row in cursor.fetchall()}

    def get_run_summary(self, run_id: str) -> dict:
        """Get a summary of a run across all models."""
        cursor = self._conn.execute(
            "SELECT model_name, COUNT(*) as total, "
            "SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as completed, "
            "SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) as failed, "
            "AVG(CASE WHEN status = 'completed' THEN weighted_score END) as avg_score, "
            "SUM(cost_usd) as cost_usd, "
            "MAX(provider) as provider, MAX(native_tools) as native_tools "
            "FROM task_results WHERE run_id = ? GROUP BY model_name",
            (run_id,),
        )
        return {
            row[0]: {
                "total": row[1],
                "completed": row[2],
                "failed": row[3],
                "avg_score": row[4],
                "cost_usd": row[5],
                # NULL for runs recorded before frontier support; the report
                # prints "?" for those rather than claiming they were local.
                "provider": row[6],
                "native_tools": row[7],
            }
            for row in cursor.fetchall()
        }

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ResultsDB:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
