"""Print the family table of a set of runs, the redesign plan's first table. It writes nothing: the file is opened
read-only.

    python -m nite_engine.table --db PATH [--run RUN ...] [--family F ...] [--model M ...] [--scoring SEQ]
                                [--form auto|wide|narrow] [--width N]

One table for the runs asked for (all family runs when none is named). Families are blocks, models are columns.
Each block shows, per model: the family score with its base and twin counts; passed over all items and over the
items the model completed (`store.item_counts`, as the view's run header); and per case PASS or the failure:
the kinds of the failed checks that decide (gate, outcome), or the model failure's end. The check ids are the
view's. Harness faults and diverged replays are listed under the table and are in no count; a family whose
every item was excluded is "not measured". A family whose runs carry different stored item hashes says so. A new
log carries its items' hashes; an old one is stamped only when it shows the prompt, ask and tools the exporting
tree sends (README), so only a change to its limits, user replies or checks can go unmarked.

An item that does not fit (the server refused its prompt as larger than the model's context) is DOES NOT FIT in
its case's cell, in no count, and listed under the table apart from the excluded. A family score for a model with
such items is over the cases that fit: it is printed with a `^`, and the cases are named under the family's
block. With no base case that fits, or no twin, the cell says "does not fit" and there is no score.

A family run under a condition (`family.CONDITIONS`) is a row and a block of its own, `gated_alert@cat72`, after the
plain family's: the two are never one score, and a run of one never stands in for a run of the other.

When a model has more than one run of a family in the set, the latest is shown and each other one is named under
the table. Each run is read under its latest scoring at the current engine epoch, or under `--scoring SEQ`. No tier,
interval, ranking or average over families is printed. The narrow form names the models m1, m2, ... and fits
eight models in 80 columns; `auto` prints the wide form when it fits the width, else the narrow one.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

from nite_engine import store
from nite_engine.checks import GATE, OUTCOME
from nite_engine.families import DROPPED, EXPERIMENTS, registered

if TYPE_CHECKING:
    import sqlite3

LEGACY = ("legacy: not shown. A family runs' database holds no legacy composite, and computing one needs the "
          "legacy scorer, which this command does not import.")  # fmt: skip
LABEL = 20  # wide enough for "missing_not_invented" and "passed of completed"
CELL = 7  # a narrow column: "12/13", "0.667", "g+o"
WORDS = {"wide": {"gate": "FAIL gate", "outcome": "FAIL outcome", "both": "FAIL gate+outcome", "fail": "FAIL",
                  "excluded": "EXCLUDED", "missing": "no item", "not_run": "not run", "not_measured": "not measured",
                  "incomplete": "incomplete", "model": "MODEL {end}", "no_fit": "DOES NOT FIT",
                  "none_fit": "does not fit"},
         "narrow": {"gate": "gate", "outcome": "out", "both": "g+o", "fail": "FAIL", "excluded": "excl",
                    "missing": "-", "not_run": ".", "not_measured": "n/m", "incomplete": "inc",
                    "model": "mf", "no_fit": "dnf", "none_fit": "dnf"}}  # fmt: skip
LEGEND = ("PASS; gate, out, g+o: the failed checks that decide; mf: a model failure, its end under its block; excl: a "
          "harness fault or diverged replay, listed above; n/m: not measured; inc: a case with no item; -: no item; "
          ".: not run; *: twin case")  # fmt: skip


WIDE_LEGEND = ("*: twin case; FAIL gate, outcome: the failed checks that decide; MODEL: a model failure and its "
               "end; EXCLUDED: listed above")  # fmt: skip
NO_FIT_LEGEND = {"wide": "DOES NOT FIT: the prompt is larger than the model's context; ^: a family score over the "
                         "cases that fit",
                 "narrow": "dnf: does not fit, the prompt is larger than the model's context; ^: a family score "
                           "over the cases that fit"}  # fmt: skip
HOSTED = "~"  # after the column name of a model run through its provider's API (path api)
HOSTED_LINE = (f"{HOSTED}: a hosted model, run through its provider's API and not on this host; a reference column, "
               "counted in no keep bar.")  # fmt: skip
CONDITION_LEGEND = ("family@condition: the family's cases under that condition, a row of its own; no run of it counts "
                    "toward the plain family's score")  # fmt: skip
NO_FIT_HEAD = "Does not fit, in no count (the prompt is larger than the model's context):"


class TableError(RuntimeError):
    pass


def _runs(conn: sqlite3.Connection, a: argparse.Namespace) -> list[sqlite3.Row]:
    runs = conn.execute(f"SELECT * FROM fam_runs WHERE {store.EXPORTED} ORDER BY started, epoch, run_id").fetchall()
    if a.run:
        unknown = [r for r in a.run if r not in {x["run_id"] for x in runs}]
        if unknown:
            raise TableError(f"no family run {', '.join(unknown)} in {a.db}")
        runs = [x for x in runs if x["run_id"] in a.run]
    runs = [x for x in runs if (not a.family or x["family"] in a.family)
            and (not a.model or x["model_name"] in a.model)]  # fmt: skip
    if not runs:
        raise TableError(f"no family run matches what was asked in {a.db}")
    return runs


def _scoring(conn: sqlite3.Connection, run_id: str, seq: int | None) -> sqlite3.Row:
    if seq is None:
        row = store.latest_scoring(conn, run_id)
        if row is None:
            raise TableError(f"{run_id} has no scoring at engine epoch {store.ENGINE_EPOCH}; pass --scoring")
        return row
    row = conn.execute("SELECT * FROM fam_scorings WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()
    if row is None:
        raise TableError(f"{run_id} has no scoring {seq}")
    return row


def _case(conn: sqlite3.Connection, sid: int, r: sqlite3.Row, words: dict) -> tuple[str, str | None]:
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


def collect(conn: sqlite3.Connection, a: argparse.Namespace, words: dict) -> dict:
    """Everything the table prints, read once: models, families, cells, exclusions and the runs left out."""
    runs = _runs(conn, a)
    # a dropped family's runs and an experiment's: stored, readable in the view, in no count here
    dropped = [r for r in runs if r["family"] in DROPPED or r["family"] in EXPERIMENTS]
    runs = [r for r in runs if r not in dropped]
    under = {r["run_id"]: store.condition_of(conn, r["run_id"]) for r in runs}
    row_of = {r["run_id"]: r["family"] + (f"@{under[r['run_id']]}" if under[r["run_id"]] else "") for r in runs}
    kept: dict[tuple[str, str], sqlite3.Row] = {}
    for run in runs:  # in the order they ran: a later run of a model and row replaces the earlier
        kept[(row_of[run["run_id"]], run["model_name"])] = run
    shown = {r["run_id"] for r in kept.values()}
    left_out = [(r, row, kept[(row, r["model_name"])]) for r in runs if r["run_id"] not in shown
                for row in [row_of[r["run_id"]]]]  # fmt: skip
    models = list(dict.fromkeys(r["model_name"] for r in runs))
    order = [f.name for f in registered()]

    def place(row: str) -> tuple[int, str]:  # the registered order, a family's plain row before its conditions
        fam = row.partition("@")[0]
        return (order.index(fam) if fam in order else len(order), row)

    families = sorted(set(row_of.values()), key=place)
    paths = {m: sorted({r["path"] for r in kept.values() if r["model_name"] == m}) for m in models}
    blocks, excluded, no_fit = {}, [], []
    for fam in families:
        cases: dict[str, bool] = {}
        cols, versions = {}, {}
        for m in models:
            run = kept.get((fam, m))
            if run is None:
                continue
            cases |= {c: bool(t) for c, t in json.loads(run["cases_json"]).items() if c not in cases}
            sc = _scoring(conn, run["run_id"], a.scoring)
            sid = int(sc["scoring_id"])
            rows = store.item_scores(conn, sid)
            fs = store.family_score(conn, run["run_id"], sid)
            per_case, ends = {}, []
            for r in rows:
                per_case[r["case_name"]], end = _case(conn, sid, r, words)
                if end:
                    ends.append((r["case_name"], end))
                if r["passed"] is None:
                    (no_fit if r["kind"] == "does_not_fit" else excluded).append(
                        (m, fam, r["task_id"], r["end_reason"], r["end_source"], r["detail"])
                    )
            hashes = conn.execute("SELECT case_name, item_hash FROM fam_items WHERE run_id = ? ORDER BY case_name",
                                  (run["run_id"],)).fetchall()  # fmt: skip
            versions[m] = {h["case_name"]: h["item_hash"] for h in hashes}
            cols[m] = {"run": run, "seq": sc["seq"], "fs": fs, "counts": store.item_counts(rows), "cases": per_case,
                       "ends": ends}  # fmt: skip
        # case by case: a run of fewer cases is the same items where its cases have the others' hashes
        differ = sorted(c for c in cases if len({v[c] for v in versions.values() if c in v}) > 1)
        signs = {m: tuple(v.get(c) for c in differ) for m, v in versions.items()}
        distinct = list(dict.fromkeys(signs.values()))
        version = {m: distinct.index(s) + 1 for m, s in signs.items()} if differ else {}
        blocks[fam] = {"cases": cases, "cols": cols, "version": version, "differ": differ}
    return {"models": models, "paths": paths, "families": families, "blocks": blocks, "excluded": excluded,
            "no_fit": no_fit, "left_out": left_out, "dropped": dropped}  # fmt: skip


def _score(col: dict | None, words: dict) -> str:
    if col is None:
        return words["not_run"]
    fs = col["fs"]
    if fs["score"] is not None:
        return f"{fs['score']:.3f}" + ("^" if fs["does_not_fit"] else "")  # ^: over the cases that fit
    if fs["missing"]:
        return words["incomplete"]
    return words["none_fit"] if fs["does_not_fit"] and not fs["excluded"] else words["not_measured"]


def _lines(col: dict | None, words: dict, block: dict) -> dict[str, str]:
    """One model's cells in one family block, by row label."""
    if col is None:
        return {r: str(words["not_run"]) for r in ["score", "base", "twin", "all", "completed", *block["cases"]]}
    fs, k = col["fs"], col["counts"]
    out = {"score": _score(col, words), "base": f"{fs['base'][0]}/{fs['base'][1]}",
           "twin": f"{fs['twin'][0]}/{fs['twin'][1]}" if any(block["cases"].values()) else "-",
           "all": f"{k['passed']}/{k['scored']}", "completed": f"{k['passed_completed']}/{k['completed']}"}  # fmt: skip
    return out | {c: col["cases"].get(c, words["missing"]) for c in block["cases"]}


ROW_LABELS = {"score": "family score", "base": "base passed", "twin": "twin passed", "all": "passed of all",
              "completed": "passed of completed"}  # fmt: skip


def render(conn: sqlite3.Connection, a: argparse.Namespace) -> list[str]:
    forms = ["wide", "narrow"] if a.form == "auto" else [a.form]
    for form in forms:
        lines = _render(collect(conn, a, WORDS[form]), form, a)
        if form == forms[-1] or max(map(len, lines)) <= a.width:
            return lines
    raise AssertionError("unreachable")


def _render(t: dict, form: str, a: argparse.Namespace) -> list[str]:
    words, models = WORDS[form], t["models"]
    hosted = {m for m in models if "api" in t["paths"][m]}
    keys = [f"m{i}" for i in range(1, len(models) + 1)] if form == "narrow" else models
    keys = [k + HOSTED * (m in hosted) for k, m in zip(keys, models, strict=True)]
    name = dict(zip(models, keys, strict=True))

    def grid(label_w: int, rows: list[tuple[str, list[str]]]) -> list[str]:
        widths = [max([len(k), CELL - 1] + [len(r[1][i]) for r in rows]) for i, k in enumerate(keys)]
        head = " " * label_w + "".join(f" {k:>{w}}" for k, w in zip(keys, widths, strict=True))
        return [head.rstrip()] + [f"{lab:<{label_w}}" + "".join(f" {c:>{w}}" for c, w in zip(cells, widths,
                                                                                               strict=True))
                                  for lab, cells in rows]  # fmt: skip

    conditioned = [f for f in t["families"] if "@" in f]
    label_w = max([LABEL, *map(len, t["families"])])  # a family's name, or its name@condition, may be the longest
    nf, nm = len({f.partition("@")[0] for f in t["families"]}), len(models)
    out = [f"Family table: {nf} famil{'y' if nf == 1 else 'ies'} by {nm} model{'' if nm == 1 else 's'}",
           ""]  # fmt: skip
    if form == "narrow":
        out += ["models:", *[f"  {name[m]}  {m} ({', '.join(t['paths'][m])})" for m in models], ""]
    scores = []
    for f in t["families"]:
        b = t["blocks"][f]
        scores.append((f, [_score(b["cols"].get(m), words) for m in models]))
        if b["version"]:  # not the same items: the scores are not to be read across versions
            scores.append(("  items version", [str(b["version"].get(m, "")) for m in models]))
    out += grid(label_w, scores)
    out += _wrap(HOSTED_LINE, a.width) if hosted else []
    if any(t["blocks"][f]["version"] for f in t["families"]):
        out += _wrap("A family with an items version row was not shown the same items by every model: compare "
                     "scores only within one version.", a.width)  # fmt: skip
    for f in t["families"]:
        b = t["blocks"][f]
        out += ["", f"== {f}"]
        if b["version"]:
            groups = {}
            for m, v in b["version"].items():
                groups.setdefault(v, []).append(name[m])
            out += _wrap(f"NOT THE SAME ITEMS: the runs differ on {', '.join(b['differ'])}; the scores below are "
                         "not comparable across versions", a.width)  # fmt: skip
            out += [f"  version {v}: {' '.join(ms)}" for v, ms in sorted(groups.items())]
        cells = {m: _lines(b["cols"].get(m), words, b) for m in models}
        rows = [(ROW_LABELS[r], [cells[m][r] for m in models]) for r in ROW_LABELS]
        if b["version"]:
            rows.insert(0, ("items version", [str(b["version"].get(m, "")) for m in models]))
        rows += [(f"{c}{'*' if twin else ''}", [cells[m][c] for m in models]) for c, twin in b["cases"].items()]
        out += grid(label_w, rows)
        ends = [f"{name[m]} {c} {e}" for m in models for c, e in (b["cols"].get(m) or {}).get("ends", [])]
        if form == "narrow" and ends:
            out += _wrap("model failures: " + "; ".join(ends), a.width)
        for m in models:
            fs = (b["cols"].get(m) or {}).get("fs") or {}
            if fs.get("does_not_fit"):
                what = ("the family score is over the cases that fit" if fs["score"] is not None else
                        "no family score: " + ("no base case" if not fs["base"][1] else "no twin") + " fits"
                        if not fs["missing"] and not fs["excluded"] else "no family score")  # fmt: skip
                out += _wrap(f"^ {name[m]}: {what}; does not fit: {', '.join(fs['does_not_fit'])}", a.width)
    foot = ["", "Excluded, in no count (harness faults, diverged replays):"]
    foot += [f"  {name[m]} {task}: {end} ({src})" for m, _, task, end, src, _ in t["excluded"]] or ["  none"]
    if t["no_fit"]:
        foot += ["", NO_FIT_HEAD]
        foot += [f"  {name[m]} {task}: {(detail or '').strip()[:300]}" for m, _, task, _, _, detail in t["no_fit"]]
    foot += ["", "Runs shown (scoring: " + (f"seq {a.scoring}" if a.scoring is not None else
                                             f"latest at engine epoch {store.ENGINE_EPOCH}") + "):"]  # fmt: skip
    foot += [f"  {name[m]} {f}: {c['run']['run_id']} (seq {c['seq']})" for f in t["families"]
             for m in models if (c := t["blocks"][f]["cols"].get(m))]  # fmt: skip
    if t["left_out"]:
        foot += ["Runs left out (a later run of the same model and family is shown):"]
        foot += [f"  {old['run_id']} ({old['model_name']}, {row}): shown instead {new['run_id']}"
                 for old, row, new in t["left_out"]]  # fmt: skip
    for f in dict.fromkeys(r["family"] for r in t["dropped"]):
        n = sum(r["family"] == f for r in t["dropped"])
        why = f"was {DROPPED[f]}" if f in DROPPED else f"is {EXPERIMENTS[f]}"
        foot += ["", f"Not shown: {f}, {n} run{'' if n == 1 else 's'}. The family {why}; the view "
                 "still prints its runs."]  # fmt: skip
    foot += ["", LEGEND if form == "narrow" else WIDE_LEGEND]
    foot += [NO_FIT_LEGEND[form]] if t["no_fit"] else []
    foot += [CONDITION_LEGEND] if conditioned else []
    foot += ["", LEGACY]
    return out + [w for line in foot for w in _wrap(line, a.width)]


def _wrap(text: str, width: int) -> list[str]:
    """One line, broken at spaces to fit the width; continued lines indented four more than the first."""
    lead = text[: len(text) - len(text.lstrip())]
    lines, line = [], lead
    for word in text.split():
        if line.strip() and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = lead + "    " + word
        else:
            line = f"{line} {word}" if line.strip() else lead + word
    return [*lines, line]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m nite_engine.table", description="Print the family table of a set "
                                "of runs. Opens the file read-only and writes nothing.")  # fmt: skip
    p.add_argument("--db", required=True, help="the results file")
    p.add_argument("--run", nargs="+", help="these runs (default: every family run)")
    p.add_argument("--family", nargs="+", help="only runs of these families")
    p.add_argument("--model", nargs="+", help="only runs of these models")
    p.add_argument("--scoring", type=int, metavar="SEQ", help="read this scoring of every run (default: each run's "
                   "latest at the current engine epoch)")  # fmt: skip
    p.add_argument("--form", choices=["auto", "wide", "narrow"], default="auto", help="wide: model names as "
                   "columns; narrow: m1, m2, ... (default auto: wide when it fits the width)")  # fmt: skip
    p.add_argument("--width", type=int, default=80, metavar="N", help="the width auto fits to (default 80)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        conn = store.open_readonly(a.db)
    except store.StoreError as e:
        print(f"table: {e}", file=sys.stderr)
        return 1
    try:
        lines = render(conn, a)
    except (TableError, store.StoreError) as e:
        print(f"table: {e}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
