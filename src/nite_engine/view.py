"""Print stored family items for a person to read. It writes nothing: the file is opened read-only.

    python -m nite_engine.view --db PATH [--run RUN ...] [--family F] [--model M] [--item ID] [--passed]
                               [--short] [--scoring SEQ] [--max-chars N] [--full] [--ascii] [--width N]

By default it prints every failed item of the runs asked for (all runs when none is named), each in full:

- the item, model, tool path, run, the scoring read and its harness commit;
- the end, said as answered, a model failure or a harness fault; then pass or fail;
- the checks, gates first, then outcomes, then diagnostics. Under a failed gate it prints the sentence the gate
  rests on, verbatim, and where that sentence stands in what the item was shown;
- the system prompt and the ask as sent, then every turn: its text, each call with its arguments, the result
  sent back, and any user reply, as stored.

Harness faults and diverged replays are not failures: they are listed apart, under "excluded". An item that
does not fit (the server refused its prompt as larger than the model's context) is listed in a group of its own;
the run's header then says its family score is over the cases that fit, and names the ones that do not.

The scoring read is the run's latest at the current engine epoch, the one its family score is read from;
`--scoring SEQ` reads another. The store keeps no gate sentence, so it comes from the family code here
(`Check.rule`) and is looked up in the item's stored prompt, ask and tools; when it is not found there, the output
says so. Stored text is printed after a four-space indent, unwrapped. Invisible characters are always escaped
(e.g. \\u200b), and check details are printed with every non-ASCII character escaped.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import unicodedata
from typing import TYPE_CHECKING

from nite_engine import store
from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME
from nite_engine.families import DROPPED, registered

if TYPE_CHECKING:
    import sqlite3

KIND_ORDER = {GATE: 0, OUTCOME: 1, DIAGNOSTIC: 2}
END_KIND = {"answered": "answered", "model_failure": "a model failure", "harness_fault": "a harness fault",
            "does_not_fit": "does not fit"}  # fmt: skip
NO_FIT = "does not fit, not failed: the prompt is larger than the model's context"
INDENT = "    "
INVISIBLE = frozenset({"Cc", "Cf", "Co", "Cn", "Zl", "Zp", "Zs"})
ATTACHMENT = "attachment://"  # Inspect's reference to text kept in the log, not in this file


class ViewError(RuntimeError):
    pass


def escaped(text: str, ascii_only: bool = False) -> str:
    """Invisible characters (and with `ascii_only` every non-ASCII one) as \\uXXXX; newline, tab and space kept."""
    out = []
    for ch in text:
        odd = ch not in "\n\t " and unicodedata.category(ch) in INVISIBLE
        out.append(ch.encode("unicode_escape").decode() if odd or (ascii_only and ord(ch) > 127) else ch)
    return "".join(out)


class Printer:
    def __init__(self, a: argparse.Namespace) -> None:
        self.lines: list[str] = []
        self.limit = None if a.full else a.max_chars
        self.ascii, self.width = a.ascii, a.width

    def say(self, line: str = "") -> None:
        self.lines.append(line)

    def wrap(self, text: str, indent: str = "  ") -> None:
        """Harness prose (a check's detail): every non-ASCII character escaped, wrapped to the width."""
        for para in escaped(text, ascii_only=True).splitlines() or [""]:
            self.lines += textwrap.wrap(para, self.width, initial_indent=indent, subsequent_indent=indent) or [indent]

    def stored(self, text: str | None) -> None:
        """Stored text as it is, cut past the limit with a mark that says how much was cut."""
        if not text:
            self.say(f"{INDENT}({'none' if text is None else 'empty'})")
            return
        cut = ""
        if self.limit is not None and len(text) > self.limit:
            cut = f"[... cut {len(text) - self.limit} of {len(text)} characters; --full prints it whole]"
            text = text[: self.limit]
        for line in escaped(text, self.ascii).split("\n"):
            self.say(f"{INDENT}{line}")
        if cut:
            self.say(f"{INDENT}{cut}")
        if ATTACHMENT in text:
            self.say("  (an Inspect attachment reference, not the text:")
            self.say("  the text is in the run's log, named above)")


def _rules(family: str, case: str, paramset: str, condition: str) -> dict[str, str] | None:
    fam = next((f for f in registered(dropped=True) if f.name == family), None)
    if fam is None or case not in fam.cases:
        return None
    return {c.id: c.rule for c in fam.build(case, paramset, condition).checks if c.rule}  # a condition may reword one


def _places(sentence: str, item: sqlite3.Row) -> list[str]:
    """Where the sentence stands, verbatim, in what the item was shown."""
    found = [name for name, text in (("the system prompt", item["system_prompt"]), ("the ask", item["ask"]))
             if text and sentence in text]  # fmt: skip

    def walk(node: object, where: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "description" and isinstance(v, str) and sentence in v:
                    found.append(where)
                elif k == "properties" and isinstance(v, dict):
                    for name, sub in v.items():
                        walk(sub, f"{where + ', ' if where else ''}parameter {name}")
                else:
                    walk(v, where)
        elif isinstance(node, list):
            for v in node:
                walk(v, where)

    for tool in json.loads(item["tools_json"] or "[]"):
        fn = tool.get("function", tool)
        before = len(found)
        walk(fn, "")
        found[before:] = [f"tool {fn.get('name')}, {w or 'its description'}" for w in found[before:]]
    return found


def _scoring(conn: sqlite3.Connection, run_id: str, seq: int | None) -> tuple[sqlite3.Row, int]:
    n = conn.execute("SELECT COUNT(*) FROM fam_scorings WHERE run_id = ?", (run_id,)).fetchone()[0]
    if seq is not None:
        row = conn.execute("SELECT * FROM fam_scorings WHERE run_id = ? AND seq = ?", (run_id, seq)).fetchone()
        if row is None:
            raise ViewError(f"{run_id} has no scoring {seq} (it has {n})")
        return row, n
    row = store.latest_scoring(conn, run_id)
    if row is None:
        raise ViewError(f"{run_id} has no scoring at engine epoch {store.ENGINE_EPOCH}; pass --scoring")
    return row, n


def _scoring_line(sc: sqlite3.Row, n: int, chosen: bool) -> str:
    rule = "chosen" if chosen else f"latest at epoch {store.ENGINE_EPOCH}"
    return f"seq {sc['seq']} of {n}, {sc['mode']}, epoch {sc['engine_epoch']} ({rule})"


def _end(r: sqlite3.Row) -> str:
    """The end reason, said as answered, a model failure or a harness fault, and where the scoring got it."""
    kind = "" if r["kind"] == "answered" else f", {END_KIND.get(r['kind'], r['kind'])}"
    return f"{r['end_reason']}{kind} ({r['end_source']})"


def _verdict(r: sqlite3.Row) -> str:
    if r["kind"] == "does_not_fit":
        return "DOES NOT FIT (the prompt is larger than the model's context)"
    if r["passed"] is None:
        return "EXCLUDED" + (" (replay diverged)" if r["end_source"] == "diverged" else " (harness fault)")
    return "PASS" if r["passed"] else "FAIL"


def _checks(conn: sqlite3.Connection, sid: int, r: sqlite3.Row) -> list[sqlite3.Row]:
    rows = conn.execute(
        "SELECT * FROM fam_check_results WHERE scoring_id = ? AND run_id = ? AND model_name = ? AND task_id = ?",
        (sid, r["run_id"], r["model_name"], r["task_id"]),
    ).fetchall()
    return sorted(rows, key=lambda c: (KIND_ORDER.get(c["kind"], 3), c["check_id"]))


def item(p: Printer, conn: sqlite3.Connection, run: sqlite3.Row, sc: sqlite3.Row, n: int, r: sqlite3.Row,
         chosen: bool) -> None:  # fmt: skip
    key = (r["run_id"], r["model_name"], r["task_id"])
    it = conn.execute("SELECT * FROM fam_items WHERE run_id = ? AND model_name = ? AND task_id = ?", key).fetchone()
    p.say(f"== {r['task_id']}  {_verdict(r)}")
    for label, value in (
        ("model", r["model_name"]),
        ("path", run["path"]),
        ("run", r["run_id"]),
        ("scoring", _scoring_line(sc, n, chosen)),
        ("harness", sc["harness_commit"]),
        ("end", _end(r)),
    ):
        p.say(f"{label:<8} {value}")  # fmt: skip
    if r["detail"]:
        p.wrap(r["detail"], " " * 9)
    p.say(f"result   {_verdict(r)}")
    rules = _rules(it["family"], it["case_name"], it["paramset"], it["condition"])
    checks = _checks(conn, int(sc["scoring_id"]), r)
    p.say("-- checks" + ("" if checks else ": none stored"))
    for c in checks:
        p.say(f"{c['kind']} {'PASS' if c['passed'] else 'FAIL'} {c['check_id']}")
        p.wrap(c["detail"] or "")
        if c["kind"] == GATE and not c["passed"]:
            rule = None if rules is None else rules.get(c["check_id"])
            if rule is None:
                p.say("  rests on: no sentence known to this code for this gate")
                continue
            places = _places(rule, it)
            refs = any(ATTACHMENT in (it[k] or "") for k in ("system_prompt", "ask", "tools_json"))
            missing = "not found: what was shown is stored as references" if refs else "NOT found in what was shown"
            p.say(f"  rests on, in {'; '.join(places)}:" if places else f"  rests on ({missing}):")
            p.stored(rule)
    p.say("-- system prompt")
    p.stored(it["system_prompt"])
    p.say("-- ask")
    p.stored(it["ask"])
    calls = conn.execute(
        "SELECT * FROM fam_calls WHERE run_id = ? AND model_name = ? AND task_id = ? ORDER BY turn, call_index", key
    ).fetchall()
    for t in conn.execute("SELECT * FROM fam_turns WHERE run_id = ? AND model_name = ? AND task_id = ? ORDER BY seq",
                          key).fetchall():  # fmt: skip
        if t["turn"] is None:
            p.say(f"-- request {t['seq']}: never became a turn")
            p.stored(t["error"])
            continue
        n_calls = f"{t['n_calls']} call{'' if t['n_calls'] == 1 else 's'}"
        p.say(f"-- turn {t['turn']} ({n_calls}, finish {t['finish_reason'] or 'none'})")
        if t["truncated"]:
            p.say("cut off at the token limit")
        p.say("text:")
        p.stored(t["text"])
        for c in (c for c in calls if c["turn"] == t["turn"]):
            state = "not run" if not c["ran"] else ("ok" if c["ok"] else "error" if c["ok"] is not None else "ran")
            p.say(f"call {c['call_index'] + 1}: {c['tool']} ({state})")
            if c["parse_error"]:
                p.say("  parse error:")
                p.stored(c["parse_error"])
            p.say("  arguments:")
            p.stored(c["args_json"])
            p.say("  result sent back:")
            p.stored(c["result_json"])
        if t["reply"] is not None:
            p.say("user reply:")
            p.stored(t["reply"])
    p.say()


def short(r: sqlite3.Row, failed: list[sqlite3.Row]) -> str:
    if r["kind"] == "does_not_fit":
        return f"{r['task_id']}  {r['model_name']}  {r['end_reason']}  DOES NOT FIT"
    if r["passed"] is None:
        why = "replay diverged" if r["end_source"] == "diverged" else "harness fault"
        return f"{r['task_id']}  {r['model_name']}  {r['end_reason']}  EXCLUDED ({why})"
    ids = " ".join(f"{c['kind']}:{c['check_id']}" for c in failed)
    return f"{r['task_id']}  {r['model_name']}  {r['end_reason']}  {'PASS' if r['passed'] else 'FAIL ' + ids}".rstrip()


def run_header(p: Printer, conn: sqlite3.Connection, run: sqlite3.Row, sc: sqlite3.Row, n: int, chosen: bool,
               rows: list[sqlite3.Row]) -> None:  # fmt: skip
    p.say(f"## run {run['run_id']}")
    condition = store.condition_of(conn, run["run_id"])
    p.say(f"family {run['family']}{'@' if condition else ''}{condition}, model {run['model_name']}, path {run['path']}")
    if run["family"] in DROPPED:
        p.say("this family is dropped; its stored runs are kept to be read")
    p.say("log:")
    p.say(f"{INDENT}{run['log_path']}")
    p.say(f"scoring {_scoring_line(sc, n, chosen)}")
    p.say(f"harness {sc['harness_commit']}")
    try:
        fs = store.family_score(conn, run["run_id"], int(sc["scoring_id"]))
    except store.StoreError as e:
        p.say(f"family score: none ({e})")
    else:
        score = "none" if fs["score"] is None else f"{fs['score']:.3f}"
        fit = f"; over the cases that fit, does not fit: {', '.join(fs['does_not_fit'])}" if fs["does_not_fit"] else ""
        p.say(f"family score {score}: base {fs['base'][0]}/{fs['base'][1]}, twin {fs['twin'][0]}/{fs['twin'][1]}, "
              f"excluded {fs['excluded']}{fit}")  # fmt: skip
        if fs["missing"]:
            p.wrap(f"no item in this run for cases {', '.join(fs['missing'])}", "")
    k = store.item_counts(rows)
    no_fit = f", does not fit {k['does_not_fit']}" if k["does_not_fit"] else ""
    p.say(f"items {k['items']}: passed {k['passed']}, failed {k['failed']} (model failures {k['model_failures']}), "
          f"excluded {k['excluded']}{no_fit}")  # fmt: skip
    p.say()


def _runs(conn: sqlite3.Connection, a: argparse.Namespace) -> list[sqlite3.Row]:
    runs = conn.execute(f"SELECT * FROM fam_runs WHERE {store.EXPORTED} ORDER BY started, epoch, run_id").fetchall()
    if a.run:
        unknown = [r for r in a.run if r not in {x["run_id"] for x in runs}]
        if unknown:
            raise ViewError(f"no family run {', '.join(unknown)} in {a.db}")
        runs = [x for x in runs if x["run_id"] in a.run]
    runs = [x for x in runs if (a.family is None or x["family"] == a.family)
            and (a.model is None or x["model_name"] == a.model)]  # fmt: skip
    if not runs:
        asked = " ".join(f"--{k} {v}" for k, v in (("family", a.family), ("model", a.model)) if v)
        raise ViewError(f"no family run matches {asked}" if asked else f"{a.db} holds no family run")
    return runs


def render(conn: sqlite3.Connection, a: argparse.Namespace) -> list[str]:
    p, shown_any = Printer(a), False
    for run in _runs(conn, a):
        sc, n = _scoring(conn, run["run_id"], a.scoring)
        rows = store.item_scores(conn, int(sc["scoring_id"]))
        picked = [r for r in rows if a.item is None or r["task_id"] == a.item]
        if a.item is not None and not picked:
            continue
        shown_any |= bool(picked)
        run_header(p, conn, run, sc, n, a.scoring is not None, rows)
        only_failed = a.item is None and not a.passed
        if only_failed:
            picked = [r for r in picked if r["passed"] != 1]
        groups = (("failed" if only_failed else "items", [r for r in picked if r["passed"] is not None]),
                  ("excluded, not failed: harness faults, diverged replays",
                   [r for r in picked if r["passed"] is None and r["kind"] != "does_not_fit"]),
                  (NO_FIT, [r for r in picked if r["kind"] == "does_not_fit"]))  # fmt: skip
        for title, members in groups:
            if not members:
                continue
            p.say(f"# {title} ({len(members)})")
            for r in members:
                if a.short:
                    failed = [c for c in _checks(conn, int(sc["scoring_id"]), r) if not c["passed"]]
                    p.say(short(r, failed))
                else:
                    item(p, conn, run, sc, n, r, a.scoring is not None)
            p.say()
    if a.item is not None and not shown_any:
        raise ViewError(f"no item {a.item} in the runs asked for")
    return p.lines


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m nite_engine.view", description="Print stored family items to read. "
                                "Opens the file read-only and writes nothing.")  # fmt: skip
    p.add_argument("--db", required=True, help="the results file")
    p.add_argument("--run", nargs="+", help="these runs (default: every family run)")
    p.add_argument("--family", help="only runs of this family")
    p.add_argument("--model", help="only runs of this model")
    p.add_argument("--item", help="only this item id, passed or not")
    p.add_argument("--passed", action="store_true", help="show passed items too")
    p.add_argument("--short", action="store_true", help="one line per item")
    p.add_argument("--scoring", type=int, metavar="SEQ", help="read this scoring (default: the latest at the "
                   "current engine epoch)")  # fmt: skip
    p.add_argument("--max-chars", type=int, default=2000, metavar="N", help="cut stored text past N characters, "
                   "with a mark (default 2000)")  # fmt: skip
    p.add_argument("--full", action="store_true", help="print stored text whole")
    p.add_argument("--ascii", action="store_true", help="escape every non-ASCII character in stored text")
    p.add_argument("--width", type=int, default=60, metavar="N", help="wrap check details at N (default 60)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        conn = store.open_readonly(a.db)
    except store.StoreError as e:
        print(f"view: {e}", file=sys.stderr)
        return 1
    try:
        lines = render(conn, a)
    except (ViewError, store.StoreError) as e:
        print(f"view: {e}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
