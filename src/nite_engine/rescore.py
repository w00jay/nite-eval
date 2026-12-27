"""Re-score stored family runs under the current family code, adding a scoring and overwriting nothing.

    python -m nite_engine.rescore --db PATH (--run RUN [RUN ...] | --all) [--note TEXT]
    python -m nite_engine.rescore --db PATH --show (--run RUN [RUN ...] | --all)

Each item's case is built fresh, and its stored turns, each with every call it made, are replayed through the
same `Episode` as `play()`. The replay must meet the world the model met: when a replayed tool result or user
reply differs from the one sent back live, or the prompt, ask or tools changed, the model's later turns answered
a different world, and the item is `diverged`: not scored, excluded. So is an item whose case the family no longer
has (a family reworked under other case names), or of a condition the engine no longer has: there is no case to
build, and it is never scored by the checks of another. Otherwise:

- an end the world can see (answered, stalled, non_answer, truncated, turn_cap, call_cap) is `replayed`, and
  must come out as it did live, else the item is `diverged`;
- an end set from outside the world (time_limit, malformed_output, refused) is `carried` from the record after the
  stored turns replay; the checks are evaluated on the replayed trace, and the item cannot pass;
- a harness fault is `carried` with no check rows, excluded, and stays owed (`store.owed`);
- an item that does not fit (`does_not_fit`) is `carried` the same way, with no check rows; it is not owed a run.

A check that raises in the re-score makes the item a harness fault in that scoring. The scoring row records the
engine epoch and the harness commit, with `+dirty` when the checkout had uncommitted changes. A re-score adds the
`fam_*` tables and their triggers to a results file that lacks them; `--show` opens the file read-only and
writes nothing.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from nite_engine import store
from nite_engine.checks import evaluate
from nite_engine.episode import DOES_NOT_FIT, HARNESS_FAULTS, UNSCORED, Episode, kind_of
from nite_engine.families import registered
from nite_engine.family import CONDITIONS
from nite_engine.world import HarnessError

if TYPE_CHECKING:
    import sqlite3

    from nite_engine.family import Case, Family

STOPPED = frozenset({"time_limit", "malformed_output", "refused"})  # set by Episode.stop(), from outside the world
CARRIED = HARNESS_FAULTS | {DOES_NOT_FIT}  # ends with no verdict: carried as they are, never replayed
REPO = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def harness_commit(repo: Path = REPO) -> str:
    """HEAD of the checkout this code runs from; `unknown` outside git.

    `+dirty` when a tracked file is changed anywhere (the legacy rule, `provenance.py`), or when an untracked file
    that is not ignored lies under `src/`: an uncommitted family module is picked up by `registered()`, so it can
    change a score, while a stray file elsewhere in the checkout cannot.
    """
    try:
        head = _git(repo, "rev-parse", "HEAD")
        tracked = _git(repo, "status", "--porcelain", "--untracked-files=no")
        new_code = _git(repo, "ls-files", "--others", "--exclude-standard", "--", "src")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+dirty" if tracked or new_code else "")


def _score(end: str, source: str, result: dict | None = None, detail: str | None = None) -> dict:
    kind = kind_of(end)
    scored = result is not None and kind not in UNSCORED and source != "diverged"
    return {
        "end_reason": end,
        "kind": kind,
        "passed": int(kind == "answered" and result["passed"]) if scored and result else None,
        "gated": int(result["gated"]) if scored and result else None,
        "outcome_share": result["outcome_share"] if scored and result else None,
        "end_source": source,
        "detail": detail,
        "checks": result["checks"] if scored and result else [],
    }


def _replay(case: Case, item: dict) -> dict:
    live = item["live_end"]
    if live in CARRIED:
        return _score(live, "carried", detail=item["live_detail"])
    if store.case_hashes(case)[1] != item["prompt_hash"]:
        return _score(live, "diverged", detail="the system prompt, ask or tools changed")
    ep, turns = Episode(case), item["turns"]
    try:
        for k, t in enumerate(turns, 1):
            if not ep.next_turn():
                return _score(live, "diverged", detail=f"the replay ended {ep.end} before turn {k}")
            calls = [(c["tool"], None if c["parse_error"] else json.loads(c["args_json"])) for c in t["calls"]]
            step = ep.turn(calls, t["text"] or "", truncated=bool(t["truncated"]))
            sent = [None if c["result_json"] is None else json.loads(c["result_json"]) for c in t["calls"] if c["ran"]]
            if step.results != sent:
                return _score(live, "diverged", detail=f"turn {k}: a tool result differs from the one sent")
            if step.reply != t["reply"]:
                return _score(live, "diverged", detail=f"turn {k}: the user reply differs from the one sent")
            if ep.end is not None and k < len(turns):
                return _score(live, "diverged", detail=f"the replay ended {ep.end} at turn {k} of {len(turns)}")
        if live in STOPPED:
            if ep.end is not None:
                return _score(live, "diverged", detail=f"the replay ended {ep.end}; live, {live} stopped it")
            ep.stop(live)
            source = "carried"
        else:
            if ep.end is None:
                ep.next_turn()  # as play() does: the turn past the cap is never taken
            if ep.end != live:
                return _score(live, "diverged", detail=f"the replay ended {ep.end}; live it ended {live}")
            source = "replayed"
        result = evaluate(case.checks, ep.trace())
    except HarnessError as e:
        return _score(e.kind, "replayed", detail=str(e))
    return _score(live, source, result)


def _retired(item: dict, what: str) -> dict:
    """An item of a case or a condition that is no longer there: a harness fault, or an item that did not fit, is
    carried, as ever; anything else diverged."""
    live = item["live_end"]
    if live in CARRIED:
        return _score(live, "carried", detail=item["live_detail"])
    return _score(live, "diverged", detail=what)


def rescore_run(
    conn: sqlite3.Connection, run_id: str, family: Family | None = None, note: str | None = None,
    commit: str | None = None,
) -> int:  # fmt: skip
    """Add one scoring of the run under the current code; returns its seq. Earlier rows are never changed."""
    run = conn.execute("SELECT r.family, e.status FROM fam_runs r JOIN eval_runs e USING (run_id) WHERE run_id = ?",
                       (run_id,)).fetchone()  # fmt: skip
    if run is None:
        raise store.StoreError(f"{run_id} is not a family run")
    if run["status"] != "completed":
        raise store.StoreError(f"{run_id} was not fully exported (status {run['status']!r})")
    if family is None:
        family = next((f for f in registered(dropped=True) if f.name == run["family"]), None)
        if family is None:
            raise store.StoreError(f"{run_id}: family {run['family']!r} is not registered")
    scores = []
    for item in store.stored_items(conn, run_id):
        who = {"model_name": item["model_name"], "task_id": item["task_id"]}
        if item["case_name"] not in family.cases:
            scores.append(who | _retired(item, "the case is no longer in the family"))
            continue
        if item["condition"] and item["condition"] not in CONDITIONS:
            scores.append(who | _retired(item, f"the condition {item['condition']} is no longer in the engine"))
            continue
        case = family.build(item["case_name"], item["paramset"], item["condition"])
        scores.append(who | _replay(case, item))
    return store.add_scoring(conn, run_id, "rescore", commit or harness_commit(), scores, note)


def _runs(conn: sqlite3.Connection, a: argparse.Namespace) -> list[str]:
    if a.all:
        return [r[0] for r in conn.execute("SELECT run_id FROM fam_runs ORDER BY started, epoch, run_id")]
    return a.run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Re-score stored family runs, adding a scoring; or show their scores.")
    p.add_argument("--db", required=True)
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--run", nargs="+")
    which.add_argument("--all", action="store_true")
    p.add_argument("--show", action="store_true", help="print the scores; add nothing")
    p.add_argument("--note")
    a = p.parse_args(argv)
    try:
        conn = store.open_readonly(a.db) if a.show else store.connect(a.db)
    except store.StoreError as e:
        print(f"rescore: {e}", file=sys.stderr)
        return 1
    out = []
    try:
        for run_id in _runs(conn, a):
            seq = None if a.show else rescore_run(conn, run_id, note=a.note)
            score = store.family_score(conn, run_id)
            items = store.item_scores(conn, score["scoring_id"]) if score["scoring_id"] is not None else []
            out.append({"run_id": run_id, "added_seq": seq, "family_score": score,
                        "items": [{k: r[k] for k in ("task_id", "end_reason", "kind", "passed", "end_source")}
                                  for r in items]})  # fmt: skip
    finally:
        conn.close()  # the last close checkpoints the write-ahead log, so a later show can read the file
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
