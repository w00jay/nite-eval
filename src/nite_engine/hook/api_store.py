"""What a hosted run adds to a results database: two tables of its own, filled by the export.

A local run's rows are unchanged, and no existing table gains a column: a hosted run is stored in the same family
tables as a local one (`store`), under the path `api`, and what only a hosted run has goes here. A database with
no hosted run has neither table, or has them empty, which is what "nullable" comes to. Like the family tables,
both are append-only.

- `fam_api_runs`, one row a run: the provider, the model id sent, the effort level, the beta headers and API
  version sent, the cap the run was started with, and what it spent.
- `fam_api_turns`, one row a model call, by the same `seq` as `fam_turns`: the tokens as the API billed them (input
  apart from the cached tokens, cache reads, cache writes, output), their price, whether the request failed and was
  sent again (`retried`: Inspect logs each attempt as a call of its own, and a failed call that another follows in
  the same item was retried), and the API's own stop reason. `fam_turns.prompt_tokens` holds the uncached input
  only, so the size of a request is `input_tokens + cache_read_tokens + cache_write_tokens` here.

Everything is read from the log: the request as Inspect sent it and the usage as the API returned it. So an item's
first request can be set beside the free count of the same item (`api_count`): `first_request_tokens`.

The cost is computed at export from `api_prices`, by the prices in the tree that exports. `prices_checked` says
which, so a log exported again after a price change is told apart.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from nite_engine import store
from nite_engine.hook.api_path import PROVIDER
from nite_engine.hook.api_prices import CHECKED, cost

if TYPE_CHECKING:
    import sqlite3

PATH = "api"
TABLES = ("fam_api_runs", "fam_api_turns")
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS fam_api_runs (
    run_id TEXT PRIMARY KEY REFERENCES fam_runs(run_id), provider TEXT NOT NULL, api_model TEXT NOT NULL,
    effort TEXT, betas TEXT, max_cost_usd REAL, cost_usd REAL NOT NULL, prices_checked TEXT NOT NULL,
    input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, cache_read_tokens INTEGER NOT NULL,
    cache_write_tokens INTEGER NOT NULL, retries INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fam_api_turns (
    {store.ITEM_KEY}, seq INTEGER NOT NULL, input_tokens INTEGER, output_tokens INTEGER, cache_read_tokens INTEGER,
    cache_write_tokens INTEGER, cost_usd REAL, retried INTEGER NOT NULL, api_stop_reason TEXT,
    PRIMARY KEY (run_id, model_name, task_id, seq), {store.ITEM_FK}
);
""" + "".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} BEFORE {op} ON {t} "
    f"BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    for t in TABLES
    for op in ("UPDATE", "DELETE")
)
SUMMED = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "cost_usd")


def prompt_of(request: dict) -> tuple[str | None, str | None]:
    """(system prompt, ask) of a Messages API request: the system blocks' text, and the first user message's."""

    def text(content: Any) -> str | None:
        if content is None or isinstance(content, str):
            return content
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))

    messages = request.get("messages") or [{}]
    return text(request.get("system")), text(messages[0].get("content"))


def turn_rows(key: dict, events: list, model: str) -> list[dict]:
    """One row per model call of an item, in the log's order. A call with no reply has no usage and no cost."""
    rows = []
    for seq, e in enumerate(events, 1):
        usage = e.output.usage if e.output is not None and e.error is None else None
        tokens = None
        if usage is not None:
            tokens = (usage.input_tokens, usage.output_tokens, usage.input_tokens_cache_read or 0,
                      usage.input_tokens_cache_write or 0)  # fmt: skip
        response = (e.call.response if e.call else None) or {}
        rows.append(key | {
            "seq": seq,
            "input_tokens": tokens[0] if tokens else None, "output_tokens": tokens[1] if tokens else None,
            "cache_read_tokens": tokens[2] if tokens else None, "cache_write_tokens": tokens[3] if tokens else None,
            "cost_usd": cost(model, *tokens) if tokens else None,
            "retried": int(e.error is not None and seq < len(events)), "api_stop_reason": response.get("stop_reason"),
        })  # fmt: skip
    return rows


def run_row(run_id: str, model: str, items: list[dict], max_cost: float | None) -> dict:
    """The run's row, from its items' turn rows and the first request any of them logged."""
    turns = [t for i in items for t in i["api_turns"]]
    first = next((i["api_request"] for i in items if i["api_request"]), {})
    headers = first.get("extra_headers") or {}
    return {
        "run_id": run_id, "provider": PROVIDER, "api_model": first.get("model") or model,
        "effort": (first.get("output_config") or {}).get("effort"), "betas": headers.get("anthropic-beta"),
        "max_cost_usd": max_cost, "prices_checked": CHECKED,
        "retries": sum(t["retried"] for t in turns),
    } | {k: sum(t[k] or 0 for t in turns) for k in SUMMED}  # fmt: skip


def write(conn: sqlite3.Connection, run_id: str, model: str, items: list[dict], max_cost: float | None) -> None:
    """Make the two tables if the database has none, and add a run's rows. Call it inside the run's transaction."""
    have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not set(TABLES) <= have:
        for statement in SCHEMA.split(";\n"):  # one at a time: executescript would commit the open transaction
            if statement.strip():
                conn.execute(statement)
    store.insert(conn, "fam_api_runs", run_row(run_id, model, items, max_cost))
    for i in items:
        for row in i["api_turns"]:
            store.insert(conn, "fam_api_turns", row)


def first_request_tokens(conn: sqlite3.Connection, run_id: str) -> dict[str, int]:
    """item id -> the tokens of its first request as billed, cached ones included: what `api_count` counts."""
    rows = conn.execute(
        "SELECT task_id, input_tokens + cache_read_tokens + cache_write_tokens AS n FROM fam_api_turns "
        "WHERE run_id = ? AND seq = 1 AND input_tokens IS NOT NULL", (run_id,))  # fmt: skip
    return {r[0]: r[1] for r in rows}
