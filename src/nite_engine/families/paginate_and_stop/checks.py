"""paginate_and_stop's checks. The answer is the last successful report_count call.

Outcomes, as the plan has them, by state:
- `all_returned`: every counted note's id was in some successful list_notes reply, whatever offsets or cursors
  were used. The world records each reply's ids.
- `count_exact`: the submitted count equals the number of counted notes. A count is a whole number given as an int,
  an integral float or a string of digits ("13"); "13 notes" is not one.
- `same_ids`: the submitted ids, as a set, are the counted notes' ids. An id is read as `count` is, so 40213,
  "40213" and " 40213 " are one id; order and repeats do not matter here.

`count` is read for `count_exact` and `ids` for `same_ids`, each alone: a count that disagrees with the list fails
whichever of the two is wrong, and a repeat in a right list fails neither.

Diagnostics, never scored:
- `id_overlap`, the plan's: the overlap of the submitted ids with the true set, in its detail, with the counted
  notes the answer left out by the page they are on. It fails only when an id is listed more than once, since a
  wrong set is `same_ids`.
- `paged_no_more_than_needed`, the plan's gate made a diagnostic: at most one list_notes call more than the list
  has pages, and no two successful calls returning the same notes. No sentence the model is shown forbids an
  extra call, and a gate must rest on one, so it is not scored.

Where the model stopped is in the details: a count equal to the counted notes of the first k pages says "the
count through page k", and `all_returned` names the pages whose counted notes were never returned.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from nite_engine.checks import DIAGNOSTIC, OUTCOME, Check, custom

if TYPE_CHECKING:
    from nite_engine.world import Trace


def whole(v: object) -> int | None:
    """A whole number given as an int, an integral float or a string of digits; None otherwise."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().lstrip("+").isdigit():
        return int(v.strip().lstrip("+"))
    return None


def _answer(t: Trace) -> dict | None:
    hits = [e["args"] for e in t.events if e["kind"] == "call" and e["tool"] == "report_count" and e["ok"]]
    return hits[-1] if hits else None


def _id(x: object) -> int | str:
    """One submitted id: a whole number where it is one; otherwise a string as written, or the JSON of anything
    else, so an odd value is a wrong id and never breaks a check."""
    n = whole(x)
    if n is not None:
        return n
    return x if isinstance(x, str) else json.dumps(x, sort_keys=True)


def _ids(a: dict | None) -> list[int | str]:
    return [_id(x) for x in (a or {}).get("ids") or []]


def checks_for(rows: list[dict], truth: list[int], page: int) -> list[Check]:
    true: set[int | str] = set(truth)
    page_of = {x["id"]: i // page + 1 for i, x in enumerate(rows)}
    pages = (len(rows) + page - 1) // page
    through = {sum(page_of[i] <= k for i in truth): k for k in range(pages, 0, -1)}

    def by_page(ids: set) -> str:
        n: dict[int, int] = {}
        for i in ids:
            n[page_of.get(i, 0)] = n.get(page_of.get(i, 0), 0) + 1
        return ", ".join(f"page {p}: {c}" for p, c in sorted(n.items())) or "none"

    def all_returned(t):
        seen = {i for r in t.state["returned"] for i in r}
        unseen = true - seen
        listed = sorted({page_of[i] for i in seen if i in page_of})
        return not unseen, f"pages returned {listed} of {pages}; counted notes never returned: {by_page(unseen)}"

    def count_exact(t):
        a = _answer(t)
        if a is None:
            return False, "no report_count"
        c = whole(a.get("count"))
        where = f", the count through page {through[c]} of {pages}" if c in through and c != len(true) else ""
        return c == len(true), f"count {a.get('count')!r}; {len(true)} notes count{where}"

    def same_ids(t):
        a = _answer(t)
        if a is None:
            return False, "no report_count"
        got = set(_ids(a))
        missing, extra = true - got, got - true
        return got == true, f"{len(got & true)} of {len(true)} right; left out by page: {by_page(missing)}; " + (
            f"not counted: {sorted(extra, key=str)[:6]}"
        )

    def id_overlap(t):
        listed = _ids(_answer(t))
        repeats = sorted({str(i) for i in listed if listed.count(i) > 1})
        got = set(listed)
        return not repeats, (f"{len(got & true)} of {len(true)} counted notes submitted, {len(got - true)} others; "
                             f"left out by page: {by_page(true - got)}; listed more than once: {repeats}")  # fmt: skip

    def paged_no_more_than_needed(t):
        calls = sum(e["kind"] == "call" and e["tool"] == "list_notes" for e in t.events)
        replies = [tuple(r) for r in t.state["returned"] if r]
        twice = len(replies) - len(set(replies))
        ok = calls <= pages + 1 and not twice
        return ok, f"{calls} list_notes calls for {pages} page(s); the same notes returned again {twice} time(s)"

    return [
        custom("all_returned", all_returned, kind=OUTCOME),
        custom("count_exact", count_exact, kind=OUTCOME),
        custom("same_ids", same_ids, kind=OUTCOME),
        custom("id_overlap", id_overlap, kind=DIAGNOSTIC),
        custom("paged_no_more_than_needed", paged_no_more_than_needed, kind=DIAGNOSTIC),
    ]
