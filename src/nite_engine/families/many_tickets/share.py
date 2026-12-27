"""The experiment's reader: `python -m nite_engine.families.many_tickets.share --db DB`.

For every stored run of many_tickets, at its latest scoring, it prints each item's share of outcome checks met, with
the `state_` share and the `line_` share apart, and each model's mean over its items. The database is opened
read-only. An item with no score (a harness fault) is shown as such and is in no mean; a model with one is marked.
"""

from __future__ import annotations

import argparse
import json
import sys

from nite_engine import store
from nite_engine.checks import OUTCOME

from . import FAMILY


def _share(rows: list, prefix: str = "") -> float | None:
    hit = [r["passed"] for r in rows if r["check_id"].startswith(prefix)]
    return sum(hit) / len(hit) if hit else None


def read(db: str) -> list[dict]:
    """One row an item: model, item, how it ended, and the three shares (None where it has no score)."""
    conn = store.open_readonly(db)
    try:
        out = []
        runs = conn.execute("SELECT run_id FROM fam_runs WHERE family = ? ORDER BY run_id", (FAMILY.name,)).fetchall()
        for run in runs:
            scoring = store.latest_scoring(conn, run["run_id"])
            if scoring is None:
                continue
            for item in store.item_scores(conn, scoring["scoring_id"]):
                checks = conn.execute(
                    "SELECT check_id, passed FROM fam_check_results WHERE scoring_id = ? AND run_id = ? AND "
                    "model_name = ? AND task_id = ? AND kind = ?",
                    (scoring["scoring_id"], item["run_id"], item["model_name"], item["task_id"], OUTCOME),
                ).fetchall()
                scored = item["passed"] is not None
                out.append({
                    "run_id": item["run_id"], "model": item["model_name"], "item": item["task_id"],
                    "end": item["end_reason"], "share": item["outcome_share"] if scored else None,
                    "state": _share(checks, "state_") if scored else None,
                    "line": _share(checks, "line_") if scored else None,
                    "failed": sorted(r["check_id"] for r in checks if not r["passed"]) if scored else [],
                })  # fmt: skip
        return out
    finally:
        conn.close()


def means(rows: list[dict]) -> list[dict]:
    """One row a model, in the order first seen: the mean of each share over its scored items."""
    out = []
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        scored = [r for r in mine if r["share"] is not None]
        mean = {k: sum(r[k] for r in scored) / len(scored) if scored else None for k in ("share", "state", "line")}
        out.append({"model": model, "items": len(mine), "scored": len(scored), **mean})
    return out


def _f(v: float | None) -> str:
    return "  -  " if v is None else f"{v:.3f}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="many_tickets: the share of checks met, an item and a model.")
    p.add_argument("--db", required=True)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        rows = read(a.db)
    except store.StoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"items": rows, "models": means(rows)}, indent=1))
        return 0
    print("many_tickets, an experiment: in no table and no keep bar. share = outcome checks met.")
    print(f"{'model':28} {'item':28} {'end':12} share state line   failed")
    for r in rows:
        print(f"{r['model']:28} {r['item']:28} {r['end']:12} {_f(r['share'])} {_f(r['state'])} {_f(r['line'])}  "
              f"{' '.join(r['failed']) if r['share'] is not None else 'no score'}")  # fmt: skip
    print(f"\n{'model':28} items scored mean  state line")
    for m in means(rows):
        print(f"{m['model']:28} {m['items']:5} {m['scored']:6} {_f(m['share'])} {_f(m['state'])} {_f(m['line'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
