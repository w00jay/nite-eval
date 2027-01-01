"""The regression check: set a run against the home database, item by item, and print what changed.

    python -m nite_engine.regress --home HOME --db PATH [--run RUN ...] [--model M ...]

Both files are opened read-only (`store.open_readonly`) and nothing is written. HOME is the baseline: each model's
stored result of each item (`hook/home.py`). PATH holds the run to check: all its family runs, or those named.
Where PATH holds an item more than once for a model, the latest run of it is the one checked. Each side is read
under its latest scoring at the current engine epoch.

Per model in the run, every item it ran falls in one place:

- same: the baseline holds the item at the same item hash with the same result. An item with no verdict on either
  side, for the same kind of reason, is the same; the line says how many of the same are those;
- a flip: the same item hash, a verdict on both sides, and the verdicts differ. `pass to fail` or `fail to pass`,
  named with what failed: the failed checks that decide (gate, outcome), or a model failure's end;
- new: the baseline has no result of this item for this model, or has one at another item hash. A changed item is
  never a flip: the two results are of different items;
- a verdict lost: the same item hash, the baseline has a verdict (pass or fail) and the run has none (a harness
  fault, an item that does not fit). Listed, and not a flip: nothing was measured tonight. It fails the check all
  the same, because an item that stops being measured would otherwise pass unseen;
- without a verdict: the same item hash and no verdict in the baseline, where the run has a verdict or has none
  for another kind of reason. Listed, and neither a flip nor a loss.

And the baseline items of that model the run did not run are counted as lacking, by family. An item of a family
dropped since the home was made is not one of them, because no run holds it any more; the line says how many of the
baseline those are. A model the run does not hold is not reported. With `--part` the run is some items by design, as
a night's anchor is: what it did not run is not counted or listed, and the line says how many items it ran of the
baseline's.

Exit code: 0 when no item flipped and no verdict was lost, 1 when one did or was, 2 when a file or a run could not
be read. The last two lines printed are the counts: `verdicts lost: N` and `flips: N`.
"""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from nite_engine import store
from nite_engine.checks import GATE, OUTCOME
from nite_engine.families import DROPPED

if TYPE_CHECKING:
    import sqlite3

NO_BASELINE, OTHER_HASH = "no baseline", "the baseline is at another item hash"


class RegressError(RuntimeError):
    pass


def _result(conn: sqlite3.Connection, sid: int, r: sqlite3.Row) -> str:
    """An item's result in words: PASS, the failed checks that decide, a model failure's end, or why no verdict."""
    if r["passed"] is None:
        return f"{r['kind']}: {r['end_reason']}"
    if r["passed"]:
        return "PASS"
    if r["kind"] == "model_failure":
        return f"MODEL {r['end_reason']}"
    failed = conn.execute(
        "SELECT kind, check_id FROM fam_check_results WHERE scoring_id = ? AND run_id = ? AND model_name = ? "
        "AND task_id = ? AND passed = 0 ORDER BY kind, check_id", (sid, r["run_id"], r["model_name"], r["task_id"]),
    ).fetchall()  # fmt: skip
    parts = [f"{kind}: {', '.join(c['check_id'] for c in failed if c['kind'] == kind)}"
             for kind in (GATE, OUTCOME) if any(c["kind"] == kind for c in failed)]  # fmt: skip
    return "FAIL " + "; ".join(parts) if parts else "FAIL"


def items(conn: sqlite3.Connection, where: str, runs: list[str] | None = None,
          models: list[str] | None = None) -> dict[tuple[str, str], dict]:  # fmt: skip
    """(model, item) -> its latest result among the runs asked for, read under each run's latest scoring."""
    if half := store.half_exported(conn):
        raise RegressError(f"{', '.join(half)} in {where} was not fully exported")
    found = conn.execute("SELECT * FROM fam_runs ORDER BY started, epoch, run_id").fetchall()
    if unknown := [r for r in runs or [] if r not in {x["run_id"] for x in found}]:
        raise RegressError(f"no family run {', '.join(unknown)} in {where}")
    if unknown := [m for m in models or [] if m not in {x["model_name"] for x in found}]:
        raise RegressError(f"no run of {', '.join(unknown)} in {where}")
    out: dict[tuple[str, str], dict] = {}
    for run in found:
        if (runs and run["run_id"] not in runs) or (models and run["model_name"] not in models):
            continue
        latest = store.latest_scoring(conn, run["run_id"])
        if latest is None:
            raise RegressError(f"{run['run_id']} in {where} has no scoring at engine epoch {store.ENGINE_EPOCH}")
        hashes = dict(conn.execute("SELECT task_id, item_hash FROM fam_items WHERE run_id = ?", (run["run_id"],)))
        for r in store.item_scores(conn, latest["scoring_id"]):
            out[(r["model_name"], r["task_id"])] = {
                "run": run["run_id"], "family": run["family"], "hash": hashes[r["task_id"]], "passed": r["passed"],
                "kind": r["kind"], "result": _result(conn, latest["scoring_id"], r)}  # fmt: skip
    return out


def compare(home: sqlite3.Connection, run: sqlite3.Connection, runs: list[str] | None = None,
            models: list[str] | None = None) -> dict[str, dict]:  # fmt: skip
    """Per model in the run: the count of items the same, and the flips, new items, items without a verdict and
    baseline items lacking, each in item order."""
    baseline, ran = items(home, "the home database"), items(run, "the run's database", runs, models)
    out: dict[str, dict] = {}
    for model in sorted({m for m, _ in ran}):
        mine = {t: v for (m, t), v in baseline.items() if m == model}
        got: dict = {"same": 0, "same_no_verdict": 0, "flips": [], "new": [], "no_verdict": [],
                     "baseline": len(mine),
                     "dropped": sum(v["family"] in DROPPED for v in mine.values())}  # fmt: skip
        for task in sorted(t for m, t in ran if m == model):
            now, was = ran[(model, task)], mine.get(task)
            if was is None or was["hash"] != now["hash"]:
                got["new"].append({"item": task, "why": NO_BASELINE if was is None else OTHER_HASH,
                                   "now": now["result"], "run": now["run"]})  # fmt: skip
                continue
            if (was["passed"], was["passed"] is None and was["kind"]) == (
                now["passed"], now["passed"] is None and now["kind"]):  # fmt: skip
                got["same"] += 1
                got["same_no_verdict"] += now["passed"] is None
                continue
            row = {"item": task, "was": was["result"], "now": now["result"], "baseline_run": was["run"],
                   "run": now["run"]}  # fmt: skip
            if was["passed"] is None or now["passed"] is None:
                got["no_verdict"].append(row | {"lost": was["passed"] is not None})
            else:
                got["flips"].append(row | {"way": "pass to fail" if was["passed"] else "fail to pass"})
        got["lacks"] = sorted(
            t
            for t, v in mine.items()
            if v["family"] not in DROPPED and ((model, t) not in ran or ran[(model, t)]["hash"] != v["hash"])
        )
        out[model] = got
    return out


def flipped(result: dict[str, dict]) -> int:
    return sum(len(m["flips"]) for m in result.values())


def lost(result: dict[str, dict]) -> int:
    """The items whose baseline has a verdict and whose run has none."""
    return sum(n["lost"] for m in result.values() for n in m["no_verdict"])


def render(result: dict[str, dict], part: bool = False) -> str:
    lines = []
    for model, got in result.items():
        ran = got["same"] + len(got["flips"]) + len(got["new"]) + len(got["no_verdict"])
        lacking = "" if part else f"{len(got['lacks'])} lacking, "
        of = f"{ran} items run of the baseline's {got['baseline']}" if part else f"baseline {got['baseline']}"
        of += f", {got['dropped']} of it in dropped families" if got["dropped"] else ""
        both = got["same_no_verdict"]
        same = f"{got['same']} same" + (f" ({both} of them with no verdict on either side)" if both else "")
        gone = sum(n["lost"] for n in got["no_verdict"])
        lines.append(f"{model}: {same}, {len(got['flips'])} flips, {len(got['new'])} new, {lacking}"
                     f"{gone} verdicts lost, {len(got['no_verdict']) - gone} without a verdict ({of})")  # fmt: skip
        for f in got["flips"]:
            lines.append(f"  FLIP {f['way']}  {f['item']}: was {f['was']} ({f['baseline_run']}); now {f['now']} "
                         f"({f['run']})")  # fmt: skip
        for n in got["no_verdict"]:
            word = "LOST VERDICT" if n["lost"] else "NO VERDICT"
            lines.append(f"  {word}  {n['item']}: was {n['was']} ({n['baseline_run']}); now {n['now']} "
                         f"({n['run']})")  # fmt: skip
        for n in got["new"]:
            lines.append(f"  NEW  {n['item']}: {n['why']}; now {n['now']} ({n['run']})")
        if got["lacks"] and not part:
            by: dict[str, int] = {}
            for t in got["lacks"]:
                by[t.split(".")[0]] = by.get(t.split(".")[0], 0) + 1
            lines.append(f"  LACKS {len(got['lacks'])}: " + ", ".join(f"{f} {n}" for f, n in by.items()))
    lines += [f"verdicts lost: {lost(result)}", f"flips: {flipped(result)}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Set a run against the home database and print what changed.")
    p.add_argument("--home", required=True, help="the home database: the baseline")
    p.add_argument("--db", required=True, help="the results database holding the run to check")
    p.add_argument("--run", action="append", help="check only this family run (repeatable); default: every run")
    p.add_argument("--model", action="append", help="check only this model (repeatable)")
    p.add_argument("--part", action="store_true", help="the run is some items by design: do not list what it lacks")
    a = p.parse_args(argv)
    conns = []
    try:
        for path in (a.home, a.db):
            conns.append(store.open_readonly(path))
        result = compare(conns[0], conns[1], a.run, a.model)
    except (store.StoreError, RegressError) as e:
        print(e, file=sys.stderr)
        return 2
    finally:
        for c in conns:
            c.close()
    print(f"Regression check: {a.db} against {a.home} (engine epoch {store.ENGINE_EPOCH})")
    print(render(result, a.part))
    return 1 if flipped(result) or lost(result) else 0


if __name__ == "__main__":
    raise SystemExit(main())
