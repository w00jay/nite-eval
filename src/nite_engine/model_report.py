"""The per-model report: one model, one page, read from the home database.

    python -m nite_engine.model_report --home HOME --model M [--run PATH] [--legacy-db PATH]

Every file is opened read-only and nothing is written. The page reads items, not family scores: the home holds
each item's latest stored run (`hook/home.py`), so a family's items may come from more than one run and a run's
own family score is not the family's. In order:

- what the page rests on: the home file and its sha256, the model's runs there and when they started, and the kept
  items (`families.registered()`, plain) the home has no baseline of for this model;
- the screen line: items passed over items with a verdict, and the band. 0.90 and up "passes the screen", 0.50
  and down "does not pass the screen", between them the share alone. Beside it, apart, the items with no verdict
  (those that do not fit, harness faults) and the kept items not run. With `--part` the home holds some items by
  design, as a night's anchor job does: the share is given and no band, because a few items are not the screen.
  No tier, rank or comparison with another
  model is printed. A model run through its provider's API is marked "hosted, in no bar";
- failures, one line each: the item, the failed checks that decide or the model failure's end (`regress`), and the
  first 160 characters of the final text as stored;
- per family, in the registered order: passed of its items with a verdict;
- speed, as stored: seconds an item (`task_results.total_latency_ms`, the item's working time), tokens generated
  where an item stores them, and decode speed from the server's own timings where it stores those;
- fit: not measured by this command; an item whose prompt the server refused is counted above. `--fit TEXT`
  gives the page a fit measured elsewhere (the intake command's one load), and that text is then the page's one
  statement of fit.

`--run PATH` adds the regression check of that database's runs of this model against the home (`regress`), and a
flip there makes the exit code 1. `--legacy-db PATH` adds the model's latest run in a legacy results database: the
mean score of each dimension as the legacy code averages it, a failed task as 0, over every task stored. It is
marked legacy: those tasks are judged, are another instrument, and a task the legacy report leaves out of a mean is
not known here, so it is in. Under the means, one line for each of the four legacy coding tasks in that run: hidden
tests passed of those run, where the run stored that count from the test runner (else `no count`), then
`finished` or the task's stored error as written; `not run` for a task with no result there. No judge is in those
lines, and nothing is scored or ranked from them.

Exit code: 0; 1 when `--run` shows a flip; 2 when a file or the model cannot be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import statistics
import sys
from pathlib import Path

from nite_engine import regress, store
from nite_engine.families import registered

PASSES, FAILS = 0.90, 0.50
TEXT = 160
HOSTED_PATH = "api"
REFUSED = "Items whose prompt the server refused are counted on the screen line."
ITEM = "run_id = ? AND model_name = ? AND task_id = ?"
CODING_TASKS = ("coding_mcp_easy_01", "coding_wine_medium_01", "coding_artemis_medium_01", "coding_mcp_hard_01")
WIDTH = max(len(t) for t in CODING_TASKS)


class ReportError(RuntimeError):
    pass


def band(passed: int, scored: int) -> str:
    """The screen's word for a share of items passed; empty between the two lines, where the share stands alone."""
    if not scored:
        return "no item has a verdict"
    share = passed / scored
    return "passes the screen" if share >= PASSES else "does not pass the screen" if share <= FAILS else ""


def _items(conn: sqlite3.Connection, model: str) -> list[dict]:
    """The model's items in the home: each with its family, result in words, verdict and legacy row."""
    out = []
    runs = conn.execute("SELECT * FROM fam_runs WHERE model_name = ? ORDER BY started, run_id", (model,)).fetchall()
    for run in runs:
        latest = store.latest_scoring(conn, run["run_id"])
        if latest is None:
            raise ReportError(f"{run['run_id']} has no scoring at engine epoch {store.ENGINE_EPOCH}")
        for r in store.item_scores(conn, latest["scoring_id"]):
            row = conn.execute(f"SELECT * FROM task_results WHERE {ITEM}", (run["run_id"], model, r["task_id"]))
            out.append(
                {
                    "item": r["task_id"],
                    "family": run["family"],
                    "passed": r["passed"],
                    "kind": r["kind"],
                    "result": regress._result(conn, latest["scoring_id"], r),
                    "row": row.fetchone(),
                    "run": run,
                }
            )
    return sorted(out, key=lambda i: i["item"])


def _rests_on(home: Path, model: str, items: list[dict], kept: dict[str, str]) -> list[str]:
    runs = {i["run"]["run_id"]: i["run"] for i in items}
    days = sorted((r["started"] or "")[:10] for r in runs.values())
    paths = sorted({r["path"] for r in runs.values()})
    have = {i["item"] for i in items}
    missing = [t for t in kept if t not in have]
    lines = [
        f"home: {home}",
        f"sha256: {hashlib.sha256(home.read_bytes()).hexdigest()}",
        f"engine epoch: {store.ENGINE_EPOCH}",
        f"runs: {len(runs)}, started {days[0]} to {days[-1]} (UTC); path {', '.join(paths)}",
        f"items: {len(have & set(kept))} of the {len(kept)} kept items have a baseline; {len(missing)} have none",
    ]
    if missing:
        by: dict[str, int] = {}
        for t in missing:
            by[kept[t]] = by.get(kept[t], 0) + 1
        lines.append("no baseline: " + ", ".join(f"{f} {n}" for f, n in by.items()))
    if extra := sorted(have - set(kept)):
        lines.append(f"not kept items of this tree, left out of every count below: {', '.join(extra)}")
    if HOSTED_PATH in paths:
        lines.append("hosted, in no bar: run through its provider's API and not on this host")
    return lines


def _screen(model: str, items: list[dict], not_run: int, part: bool = False) -> str:
    scored = [i for i in items if i["passed"] is not None]
    passed = sum(i["passed"] for i in scored)
    no_fit = sum(i["kind"] == "does_not_fit" for i in items)
    word = "a part of the items and not the screen" if part and scored else band(passed, len(scored))
    share = f" ({passed / len(scored):.3f})" if scored else ""
    return (
        f"{model}: {passed} of {len(scored)} passed{share}{', ' + word if word else ''}; with no verdict: "
        f"{no_fit} does not fit, {len(items) - len(scored) - no_fit} harness faults; not run: {not_run}"
    )


def _failures(items: list[dict]) -> list[str]:
    lines = []
    for i in items:
        if i["passed"] == 0:
            text = " ".join((i["row"]["final_response"] or "").split())[:TEXT] if i["row"] else ""
            lines.append(f"{i['item']}: {i['result']} | {text or '(no final text stored)'}")
    return lines or ["none"]


def _families(items: list[dict]) -> list[str]:
    names = [f.name for f in registered()]
    width = max(map(len, names))
    lines = []
    for name in names:
        mine = [i for i in items if i["family"] == name]
        scored = [i for i in mine if i["passed"] is not None]
        if not mine:
            lines.append(f"{name:{width}}  no baseline")
            continue
        no_fit = sum(i["kind"] == "does_not_fit" for i in mine)
        faults = len(mine) - len(scored) - no_fit
        notes = [f"{n} {what}" for n, what in ((no_fit, "does not fit"), (faults, "harness fault")) if n]
        lines.append(
            f"{name:{width}}  {sum(i['passed'] for i in scored)} of {len(scored)}"
            + (f"  ({', '.join(notes)})" if notes else "")
        )
    return lines


def _speed(items: list[dict]) -> list[str]:
    rows = [i["row"] for i in items if i["row"] is not None]
    secs = [r["total_latency_ms"] / 1000 for r in rows if r["total_latency_ms"] is not None]
    lines = [
        f"seconds an item: {statistics.mean(secs):.2f} mean, {statistics.median(secs):.2f} median, over "
        f"{len(secs)} items"
        if secs
        else "seconds an item: not stored"
    ]
    tokens = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    lines.append(
        f"tokens generated: {sum(tokens)} over {len(tokens)} items; {len(rows) - len(tokens)} items store none"
        if tokens
        else "tokens generated: not stored"
    )
    timed = [(r["predicted_n"], r["predicted_ms"]) for r in rows if r["predicted_n"] and r["predicted_ms"]]
    lines.append(
        f"decode: {sum(n for n, _ in timed) / (sum(ms for _, ms in timed) / 1000):.1f} tokens a second "
        f"(predicted_n over predicted_ms, {len(timed)} items)"
        if timed
        else "decode: not stored"
    )
    return lines


def _coding(conn: sqlite3.Connection, run_id: str, model: str) -> list[str]:
    """Each legacy coding task in that run: hidden tests passed of those run, and how the task ended, as stored."""
    lines = ["hidden tests of the coding tasks in that run, then the task's stored error; no judge in these lines"]
    for task in CODING_TASKS:
        key = (run_id, model, task)
        ended = f"SELECT error FROM task_results WHERE {ITEM} AND status IN ('completed', 'failed')"
        row = conn.execute(ended, key).fetchone()
        if row is None:
            lines.append(f"{task:{WIDTH}}  not run")
            continue
        hidden = f"SELECT details_json FROM score_details WHERE {ITEM} AND dimension = 'test_pass_rate'"
        stored = conn.execute(hidden, key).fetchone()
        d = json.loads(stored["details_json"] or "{}") if stored else {}
        counted = isinstance(d.get("passed"), int) and isinstance(d.get("total"), int)
        count = f"{d['passed']} of {d['total']}" if counted else "no count"
        lines.append(f"{task:{WIDTH}}  {count:8}  {row['error'] or 'finished'}")
    return lines


def legacy(path: str | Path, model: str) -> list[str]:
    """The model's latest run in a legacy results database: each dimension's mean, a failed task as 0."""
    if not Path(path).exists():
        raise ReportError(f"{path} does not exist")
    wal = Path(f"{path}-wal")
    if wal.exists() and wal.stat().st_size > 0:
        raise ReportError(f"{path} has writes not yet checkpointed into it ({wal.name}); a writer may be open")
    conn = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro&immutable=1", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        terminal = "status IN ('completed', 'failed')"
        run = conn.execute(
            f"SELECT e.* FROM eval_runs e WHERE EXISTS (SELECT 1 FROM task_results t WHERE t.run_id = e.run_id AND "
            f"t.model_name = ? AND t.dimension != 'family' AND {terminal}) ORDER BY e.started_at DESC LIMIT 1",
            (model,),
        ).fetchone()
        if run is None:
            return [f"no legacy run of {model} in {path}"]
        rows = conn.execute(
            f"SELECT dimension, AVG(COALESCE(weighted_score, 0.0)) AS mean, COUNT(*) AS n, "
            f"SUM(status = 'failed') AS failed FROM task_results WHERE run_id = ? AND model_name = ? AND {terminal} "
            f"AND dimension != 'family' GROUP BY dimension ORDER BY dimension",
            (run["run_id"], model),
        ).fetchall()
        epoch = run["scoring_epoch"] if "scoring_epoch" in run.keys() else None  # noqa: SIM118
        lines = [
            f"legacy run: {run['run_id']} ({run['status']}), scoring epoch {epoch if epoch is not None else '?'}",
            "legacy: judged tasks, another instrument; each mean is over every task stored, a failed task as 0",
        ]
        lines += [f"{r['dimension']:10}  {r['mean']:.2f}  ({r['n']} tasks, {r['failed']} failed)" for r in rows]
        return lines + _coding(conn, run["run_id"], model)
    except sqlite3.DatabaseError as e:
        raise ReportError(f"{path} could not be read as a legacy results database: {e}") from e
    finally:
        conn.close()


def page(
    home: str | Path,
    model: str,
    run: str | Path | None = None,
    legacy_db: str | Path | None = None,
    fit: str | None = None,
    part: bool = False,
) -> tuple[str, int]:
    """The page's text, and the number of flips and lost verdicts `--run` showed."""
    home = Path(home).resolve()
    conn = store.open_readonly(home)
    try:
        if half := store.half_exported(conn):
            raise ReportError(f"{', '.join(half)} in {home} was not fully exported")
        if not conn.execute("SELECT 1 FROM fam_runs WHERE model_name = ?", (model,)).fetchone():
            raise ReportError(f"no run of {model} in {home}")
        kept = {f"{f.name}.{c}.p1": f.name for f in registered() for c in f.cases}
        every = _items(conn, model)
        items = [i for i in every if i["item"] in kept]
        not_run = sum(1 for t in kept if t not in {i["item"] for i in items})
        blocks = [
            ("What this page rests on", _rests_on(home, model, every, kept)),
            ("The screen", [_screen(model, items, not_run, part)]),
            ("Failures", _failures(items)),
            ("By family", _families(items)),
            ("Speed, as stored", _speed(items)),
            (
                "Fit",
                [fit or "not measured: no fit probe is in this tree.", REFUSED],
            ),
        ]
        missed = 0
        if run is not None:
            other = store.open_readonly(run)
            try:
                result = regress.compare(conn, other, models=[model])
            finally:
                other.close()
            missed = regress.flipped(result) + regress.lost(result)
            blocks.append(("Against the baseline", [f"run: {Path(run).resolve()}", regress.render(result)]))
        if legacy_db is not None:
            blocks.append(("Legacy scores", legacy(legacy_db, model)))
    finally:
        conn.close()
    text = f"Model report: {model}\n" + "".join(f"\n== {head}\n" + "\n".join(lines) + "\n" for head, lines in blocks)
    return text, missed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="One model, one page, from the home database.")
    p.add_argument("--home", required=True, help="the home database")
    p.add_argument("--model", required=True)
    p.add_argument("--run", help="a results database holding a run of this model, to check against the home")
    p.add_argument("--legacy-db", help="a legacy results database, for the model's latest legacy scores")
    p.add_argument("--fit", help="the fit as measured elsewhere, in words; without it the page says not measured")
    p.add_argument("--part", action="store_true", help="the home holds some items by design: no screen band")
    a = p.parse_args(argv)
    try:
        text, missed = page(a.home, a.model, a.run, a.legacy_db, a.fit, a.part)
    except (store.StoreError, regress.RegressError, ReportError) as e:
        print(e, file=sys.stderr)
        return 2
    print(text, end="")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
