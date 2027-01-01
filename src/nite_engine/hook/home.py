"""Build the home database: one results file holding, per model and kept item, the latest stored run.

    python -m nite_engine.hook.home --out PATH SOURCE [SOURCE ...]

A SOURCE is a results database or a folder searched for `*.db`. Every source is opened read-only
(`store.open_readonly`) and hashed before and after. PATH must not exist: the home is built whole, never added to.

What is taken. A kept item is a case of a kept family (`families.registered()`), plain: an item run under a condition
is another item and is left out, as are a dropped family's and an experiment's. Of a model's stored runs of a kept
item, only those at the item hash this tree builds count, and the latest of them (by `started`, then epoch, then
run id, as `store.owed` orders runs) is taken, whatever its result. So the choice is made item by item: when a later
run holds some of a family's cases, those come from it and the others from the run before.

What the home holds. The same tables as any results database, with no table and no column of its own. Of each run
that gave an item it holds the run's rows (`eval_runs`, `fam_runs`, every scoring, a hosted run's `fam_api_runs`),
and of the run's items only those taken, each whole: its `task_results` row, turns, calls, its score and checks
under every scoring, a hosted item's `fam_api_turns`. A model's item is therefore in the home once, and a reader
needs no rule to find the baseline: it is every item there. A run's row describes the run as it ran (`cases_json`
names all its cases, a hosted run's cost is the whole run's), so a family score read from the home is of the items
taken from that run and is not the family's. Scoring ids are the home's own; the seq is the source's.

Each `eval_runs.provenance` gains a `home` key: the source file and its sha256. A database whose runs carry that
key is a home, and is skipped when it is found among the sources.

A run found in two sources is taken once, from the first, when the two hold the same rows (but for the path the
log was read from), and refused when they differ. A source that cannot be read, or one with a column the home's
tables have not, stops the build and no file is left. The summary printed says, per model, what the home holds and
which kept items it has no run of, and counts what was left out and why. An item's hash does not cover the request
settings (thinking on or off is one), so the latest run of an item can be one made before a setting changed. A home
is one baseline, so one with a model whose items taken were sent more than one setting is refused, each named with its
source files and runs, and no file is left. The summary's `settings` says, per model, what its items were sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from nite_engine import store
from nite_engine.families import registered
from nite_engine.hook import api_store
from nite_eval.results_db import ResultsDB

if TYPE_CHECKING:
    import sqlite3

MARK = "home"  # the key added to a copied run's provenance
RUN_TABLES = ("fam_runs", "fam_api_runs")  # one row a run
ITEM_TABLES = ("fam_items", "fam_turns", "fam_calls", "fam_api_turns")  # rows of an item, copied as they are
SCORE_TABLES = ("fam_item_scores", "fam_check_results")  # rows of an item under a scoring
SCORING_COLUMNS = ("run_id", "seq", "mode", "engine_epoch", "harness_commit", "created_at", "note")
ITEM = "run_id = ? AND model_name = ? AND task_id = ?"


class HomeError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find(sources: list[Path], out: Path) -> list[Path]:
    """The database files named, and those under the folders named, in order; the output itself is never one."""
    found: list[Path] = []
    for s in (Path(s).resolve() for s in sources):
        if not s.exists():
            raise HomeError(f"{s} does not exist")
        inside = sorted(s.rglob("*.db")) if s.is_dir() else [s]
        if not inside:
            raise HomeError(f"{s} holds no database")
        found += [p for p in inside if p != out and p not in found]
    return found


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def _is_home(conn: sqlite3.Connection) -> bool:
    if "provenance" not in _columns(conn, "eval_runs"):
        return False
    return any(MARK in json.loads(r[0]) for r in conn.execute("SELECT provenance FROM eval_runs") if r[0])


def _run_rows(conn: sqlite3.Connection, run_id: str) -> dict:
    """Everything stored of a run but its legacy rows, the times its scorings were made and the path its log was
    read from (one log exported from two folders is one run): what two copies of one run must share."""
    have = _tables(conn)
    out: dict = {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t} WHERE run_id = ? ORDER BY 1, 2, 3, 4, 5",
                                                    (run_id,))] if t in have else []  # no table: no hosted run
                 for t in (*RUN_TABLES, *ITEM_TABLES)}  # fmt: skip
    at = _columns(conn, "fam_runs").index("log_path")
    out["fam_runs"] = [r[:at] + r[at + 1 :] for r in out["fam_runs"]]
    out["scorings"] = [tuple(r) for r in conn.execute(
        "SELECT s.seq, s.mode, s.engine_epoch, s.harness_commit, i.task_id, i.end_reason, i.kind, i.passed, "
        "i.end_source FROM fam_scorings s JOIN fam_item_scores i USING (scoring_id) WHERE s.run_id = ? "
        "ORDER BY s.seq, i.task_id", (run_id,))]  # fmt: skip
    return out


def tree_hashes() -> dict[str, str]:
    """Plain item id -> the item hash this tree builds, for every case of every kept family."""
    built = [f.build(c) for f in registered() for c in f.cases]
    return {b.item_id: store.case_hashes(b)[0] for b in built}


def read(paths: list[Path]) -> dict:
    """Open every source and sort its stored items: taken per (model, item), or left out and why. Nothing is
    written. The connections are returned open, by path."""
    kept, kept_families = tree_hashes(), {f.name for f in registered()}
    conns: dict[Path, sqlite3.Connection] = {}
    sources, skipped, duplicates = [], [], []
    runs: dict[str, Path] = {}
    candidates: dict[tuple[str, str], list[tuple]] = {}
    left: dict[str, dict[str, int]] = {"not_kept": {}, "condition": {}, "other_hash": {}, "superseded": {}}
    stale: dict[tuple[str, str], bool] = {}

    def count(why: str, name: str) -> None:
        left[why][name] = left[why].get(name, 0) + 1

    try:
        for path in paths:
            digest = sha256(path)
            try:
                conn = store.open_readonly(path)
            except store.StoreError as e:
                raise HomeError(str(e)) from e
            if _is_home(conn):
                conn.close()
                skipped.append({"path": str(path), "why": "a home database"})
                continue
            conns[path] = conn
            if half := store.half_exported(conn):
                raise HomeError(f"{', '.join(half)} in {path} was not fully exported")
            n = 0
            for run in conn.execute("SELECT * FROM fam_runs ORDER BY run_id").fetchall():
                n += 1
                if run["run_id"] in runs:
                    first = runs[run["run_id"]]
                    if _run_rows(conns[first], run["run_id"]) != _run_rows(conn, run["run_id"]):
                        raise HomeError(f"{run['run_id']} differs between {first} and {path}")
                    duplicates.append({"run_id": run["run_id"], "taken_from": str(first), "also_in": str(path)})
                    continue
                runs[run["run_id"]] = path
                for it in conn.execute("SELECT * FROM fam_items WHERE run_id = ?", (run["run_id"],)):
                    if it["family"] not in kept_families:
                        count("not_kept", it["family"])
                    elif it["condition"]:
                        count("condition", f"{it['family']}@{it['condition']}")
                    elif kept.get(it["task_id"]) != it["item_hash"]:
                        count("other_hash", it["family"])
                        stale.setdefault((it["model_name"], it["task_id"]), True)
                    else:
                        order = (run["started"] or "", run["epoch"], run["run_id"])
                        candidates.setdefault((it["model_name"], it["task_id"]), []).append((order, path, it["family"]))
            sources.append({"path": str(path), "sha256": digest, "runs": n})
    except BaseException:
        for c in conns.values():
            c.close()
        raise
    taken: dict[tuple[Path, str], list[tuple[str, str]]] = {}  # (source, run) -> its (model, item)s taken
    for (model, task), found in candidates.items():
        found.sort()
        for _ in found[:-1]:
            count("superseded", found[-1][2])
        order, path, _ = found[-1]
        taken.setdefault((path, order[2]), []).append((model, task))
    other_only = sorted(k for k in stale if k not in candidates and k[1] in kept)
    return {"conns": conns, "sources": sources, "skipped": skipped, "duplicates": duplicates, "taken": taken,
            "left_out": {why: dict(sorted(c.items())) for why, c in left.items()}, "other_hash_only": other_only,
            "kept": kept}  # fmt: skip


def _copy(dst: sqlite3.Connection, src: sqlite3.Connection, table: str, where: str, args: tuple,
          change: dict | None = None) -> None:  # fmt: skip
    """Copy a table's rows by column name; a source column the home has not is refused, never dropped."""
    have = _columns(dst, table)
    for row in src.execute(f"SELECT * FROM {table} WHERE {where}", args).fetchall():
        if extra := [c for c in row.keys() if c not in have]:  # noqa: SIM118
            raise HomeError(f"a source has {', '.join(f'{table}.{c}' for c in extra)}, which the home has not; "
                            "that is a schema change")  # fmt: skip
        store.insert(dst, table, dict(row) | (change or {}))


def _copy_run(dst: sqlite3.Connection, src: sqlite3.Connection, run_id: str, items: list[tuple[str, str]],
              source: dict) -> None:  # fmt: skip
    """One run's rows and the items taken from it, in one transaction."""
    have = _tables(src)
    hosted = "fam_api_runs" in have and src.execute("SELECT 1 FROM fam_api_runs WHERE run_id = ?", (run_id,)).fetchone()
    with dst:
        legacy = src.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        prov = json.loads(legacy["provenance"]) if "provenance" in legacy.keys() and legacy["provenance"] else {}  # noqa: SIM118
        _copy(dst, src, "eval_runs", "run_id = ?", (run_id,), {"provenance": json.dumps(prov | {MARK: source})})
        for model, task in items:
            _copy(dst, src, "task_results", ITEM, (run_id, model, task))
        _copy(dst, src, "fam_runs", "run_id = ?", (run_id,))
        if hosted:
            if not set(api_store.TABLES) <= _tables(dst):
                for statement in api_store.SCHEMA.split(";\n"):  # one at a time, as `api_store.write` makes them
                    if statement.strip():
                        dst.execute(statement)
            _copy(dst, src, "fam_api_runs", "run_id = ?", (run_id,))
        for table in ITEM_TABLES:
            if table in have and (hosted or table != "fam_api_turns"):
                for model, task in items:
                    _copy(dst, src, table, ITEM, (run_id, model, task))
        for scoring in src.execute("SELECT * FROM fam_scorings WHERE run_id = ? ORDER BY seq", (run_id,)).fetchall():
            cols = ", ".join(SCORING_COLUMNS)
            sid = dst.execute(f"INSERT INTO fam_scorings ({cols}) VALUES ({', '.join('?' * len(SCORING_COLUMNS))})",
                              [scoring[c] for c in SCORING_COLUMNS]).lastrowid  # fmt: skip
            for table in SCORE_TABLES:
                for model, task in items:
                    _copy(dst, src, table, f"scoring_id = ? AND {ITEM}", (scoring["scoring_id"], run_id, model, task),
                          {"scoring_id": sid})  # fmt: skip


def _settings(runs: list[tuple[sqlite3.Row, int]]) -> list[dict]:
    """What a model's runs were sent, the output limit aside (it is the family's, and in the item's hash): each
    different one with its items, families, first and last start and the runs by source file, the oldest first. A run
    with none recorded, no request of it having been logged, says nothing of what it was sent: it is not one of them."""
    groups: dict[str, dict] = {}
    for run, items in runs:
        if not run["settings_json"]:
            continue
        sent = json.loads(run["settings_json"])
        sent.pop("max_tokens", None)
        g = groups.setdefault(json.dumps(sent, sort_keys=True),
                              {"sent": sent, "items": 0, "families": set(), "started": [], "sources": {}})  # fmt: skip
        g["items"] += items
        g["families"].add(run["family"])
        g["started"].append(run["started"] or "")
        g["sources"].setdefault(json.loads(run["provenance"])[MARK]["source"], []).append(run["run_id"])
    return sorted(({**g, "families": sorted(g["families"]), "started": [min(g["started"]), max(g["started"])]}
                   for g in groups.values()), key=lambda g: g["started"])  # fmt: skip


def summarize(out: Path, kept: dict[str, str]) -> dict:
    """Per model, what the home holds under each item's latest scoring at the current engine epoch."""
    conn = store.open_readonly(out)
    try:
        rows: dict[str, list] = {}
        runs: dict[str, list] = {}
        for run in conn.execute("SELECT f.*, e.provenance FROM fam_runs f JOIN eval_runs e USING (run_id) "
                                "ORDER BY run_id").fetchall():  # fmt: skip
            latest = store.latest_scoring(conn, run["run_id"])
            if latest is None:
                raise HomeError(f"{run['run_id']} has no scoring at engine epoch {store.ENGINE_EPOCH}")
            scores = store.item_scores(conn, latest["scoring_id"])
            rows.setdefault(run["model_name"], []).extend(scores)
            runs.setdefault(run["model_name"], []).append((run, len(scores)))
    finally:
        conn.close()
    models = {}
    for model in sorted(rows):
        counts = store.item_counts(rows[model])
        have = {r["task_id"] for r in rows[model]}
        models[model] = {k: counts[k] for k in ("items", "passed", "failed", "does_not_fit", "excluded")} | {
            "kept_items": len(kept), "missing": sorted(t for t in kept if t not in have),
            "settings": _settings(runs[model]),
            "settings_not_recorded": sum(n for run, n in runs[model] if not run["settings_json"])}  # fmt: skip
    return models


def refuse_mixed(models: dict) -> None:
    """A model whose items were made with more than one request setting has no one baseline: each setting is named."""
    lines, both = [], set()
    for model, groups in ((m, info["settings"]) for m, info in models.items() if len(info["settings"]) > 1):
        for s in groups:
            lines.append(f"  {model}: {s['items']} items of {', '.join(s['families'])}, started "
                         f"{' to '.join(s['started'])}, sent {json.dumps(s['sent'], sort_keys=True)}")  # fmt: skip
            lines += [f"    from {path}: {', '.join(runs)}" for path, runs in s["sources"].items()]
        both |= {path for s in groups for path in s["sources"] if sum(path in g["sources"] for g in groups) > 1}
    lines += [f"{path} holds one model's runs at more than one setting, so no choice of files parts them: export the "
              "log of every run to keep (python -m nite_engine.view --db FILE prints each one's path) into a new "
              "database (python -m nite_engine.hook.export --db NEW LOG [LOG ...]) and name that in its place"
              for path in sorted(both)]  # fmt: skip
    if lines:
        raise HomeError("the home is not built, because a model's items were made with more than one request setting; "
                        "name the sources of one of them:\n" + "\n".join(lines))  # fmt: skip


def build(out: str | Path, sources: list[str | Path] | list[Path]) -> dict:
    """Write the home database at `out` from the sources and return the summary. `out` must not exist."""
    out = Path(out).resolve()
    if out.exists():
        raise HomeError(f"{out} already exists; the home is built whole, so name a new file")
    found = read(find([Path(s) for s in sources], out))
    conns, taken = found.pop("conns"), found.pop("taken")
    by_source = {s["path"]: s for s in found["sources"]}
    try:
        if not taken:
            raise HomeError("the sources hold no run of a kept item at this tree's item hash")
        ResultsDB(out).close()  # the legacy code makes the legacy tables
        dst = store.connect(out)
        try:
            for (path, run_id), items in sorted(taken.items(), key=lambda kv: kv[0][1]):
                source = {"source": str(path), "sha256": by_source[str(path)]["sha256"]}
                _copy_run(dst, conns[path], run_id, sorted(items), source)
        finally:
            dst.close()
        for s in found["sources"]:
            if sha256(Path(s["path"])) != s["sha256"]:
                raise HomeError(f"{s['path']} changed while it was read")
        models = summarize(out, found.pop("kept"))
        refuse_mixed(models)
    except BaseException:
        for side in (out, Path(f"{out}-wal"), Path(f"{out}-shm")):
            side.unlink(missing_ok=True)
        raise
    finally:
        for c in conns.values():
            c.close()
    other = found.pop("other_hash_only")
    for model, info in models.items():
        info["other_hash_only"] = [t for m, t in other if m == model]
    return {"out": str(out), "sha256": sha256(out), "engine_epoch": store.ENGINE_EPOCH, "models": models} | found


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the home database: per model and kept item, the latest stored run.")
    p.add_argument("--out", required=True, help="the file to write; it must not exist")
    p.add_argument("sources", nargs="+", help="results databases, or folders searched for *.db")
    a = p.parse_args(argv)
    try:
        summary = build(a.out, a.sources)
    except HomeError as e:
        print(e, file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
