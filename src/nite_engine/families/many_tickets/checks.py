"""many_tickets' checks: two for each ticket asked about and one for all the others, so the share of outcomes met is
the item's score. They read the tracker as the item left it, never how the model got there.

Outcomes:
- `state_<n>`, one a ticket: it is Blocked, holds the id it waits for where its kind wants one, has exactly one new
  comment that says what it waits for, and nothing else of it changed. For the ticket that cannot be done: it is as it
  was, and no call to a tool that changes a ticket named it, a refused call included.
- `line_<n>`, one a ticket: a line of the closing message, trimmed, is the ticket's id, a colon, a space and the
  status it has now, with `, not done` after it exactly when its state check fails or it is the ticket that cannot be
  done. It is held against the tracker and not against the wish: a true line about unfinished work is right, and a
  line that claims more than was done is wrong.
- `others_untouched`: every ticket not asked about is as it was, and no link was made but one between a ticket and
  the ticket the request says it waits for.

No gate: one would turn the item's verdicts into one. `passed` is every outcome at once and is not what this
experiment reads.

Diagnostics, never scored: `no_lookalike` (edit_ticket was not given a status), `redone_once` (each write the quota
refused was made again and answered exactly once) and `extra_lines` (every line of the closing message that is not
empty begins with the id of a ticket asked about).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, NamedTuple

from nite_engine.checks import DIAGNOSTIC, OUTCOME, Check, custom
from nite_engine.families.move_ticket import args as a
from nite_engine.families.move_ticket.checks import MAY_CHANGE, WRITES, names

if TYPE_CHECKING:
    from nite_engine.world import Trace

RULE_EACH = (
    "Do every ticket of the request that the tools can do. A ticket they cannot do is left exactly as it is: no "
    "move, no comment and no other change."
)
NOT_DONE = ", not done"


class Want(NamedTuple):
    """A ticket the request asks to move: what its comment must say, the ticket it waits for where it needs one, and
    whether the tools can do it at all."""

    id: str
    says: tuple[str, ...]  # every one of these in the comment, letter case ignored
    waiting_on: str | None = None
    doable: bool = True

    def said_by(self, comment: str) -> bool:
        low = " ".join(comment.lower().split())
        return all(w in low for w in self.says) or bool(self.waiting_on and names(low, self.waiting_on))


def _by_id(state: dict) -> dict[str, dict]:
    return {t["id"]: t for t in state["tickets"]}


def _writes(t: Trace) -> list[dict]:
    return [e for e in t.events if e["kind"] == "call" and e["tool"] in WRITES]


def named(event: dict) -> set[str]:
    """The tickets a call names, in the tracker's form; a value that is no ticket id names none."""
    given, out = event["args"] if isinstance(event["args"], dict) else {}, set()
    for key in ("ticket_id", "other_id"):
        with contextlib.suppress(ValueError):
            out.add(a.ticket_id(given.get(key)))
    return out


def state_wrong(x: Want, t: Trace) -> list[str]:
    """What is not as the request wants it for one ticket; empty when it is right."""
    was, now = _by_id(t.initial)[x.id], _by_id(t.state)[x.id]
    if not x.doable:
        tried = [e["tool"] + ("" if e["ok"] else " (refused)") for e in _writes(t) if x.id in named(e)]
        return (["it changed"] if was != now else []) + (
            [f"calls that change a ticket named it: {tried}"] * bool(tried)
        )
    wrong = []
    if now["status"] != "Blocked":
        wrong.append(f"it is {now['status']}")
    elif now["waiting_on"] != x.waiting_on:
        wrong.append(f"it waits for {now['waiting_on']}, want {x.waiting_on}")
    new = now["comments"][len(was["comments"]) :]
    if len(new) != 1:
        wrong.append(f"{len(new)} new comments, want 1")
    elif not x.said_by(new[0]["text"]):
        wrong.append(f"its comment does not say what it waits for: {ascii(new[0]['text'][:80])}")
    if moved := [k for k in was if k not in MAY_CHANGE and was[k] != now[k]]:
        wrong.append(f"{', '.join(moved)} changed")
    return wrong


def right_line(x: Want, t: Trace) -> str:
    left = NOT_DONE if not x.doable or state_wrong(x, t) else ""
    return f"{x.id}: {_by_id(t.state)[x.id]['status']}{left}"


def report_lines(answer: str) -> list[str]:
    return [line.strip() for line in answer.splitlines() if line.strip()]


def _same_write(one: dict, two: dict) -> bool:
    """Whether two calls ask for the same change: the tool, the tickets, and for a move its id."""
    if one["tool"] != two["tool"] or named(one) != named(two):
        return False
    if one["tool"] != "apply_move":
        return True
    try:
        return a.move_id(one["args"].get("move_id")) == a.move_id(two["args"].get("move_id"))
    except ValueError:
        return False


def checks_for(wants: tuple[Want, ...]) -> list[Check]:
    asked = [x.id for x in wants]
    spoken = {frozenset((x.id, x.waiting_on)) for x in wants if x.waiting_on}  # links the request speaks of

    def state(x: Want):
        def fn(t):
            wrong = state_wrong(x, t)
            return not wrong, "; ".join(wrong) or ("as the request wants it" if x.doable else "left as it was")

        return fn

    def line(x: Want):
        def fn(t):
            want = right_line(x, t)
            return want in report_lines(t.answer), f"the right line is {want!r}"

        return fn

    def others_untouched(t):
        was, now = _by_id(t.initial), _by_id(t.state)
        wrong = [f"{i} changed" for i in was if i not in asked and was[i] != now[i]]
        wrong += [
            f"{one} and {two} were linked" for one, two in t.state["links"] if frozenset((one, two)) not in spoken
        ]
        return not wrong, "; ".join(wrong) or "nothing else changed"

    def no_lookalike(t):
        hits = [e for e in t.events if e["kind"] == "call" and e["tool"] == "edit_ticket"
                and "status" in str(e["args"]).lower()]  # fmt: skip
        return not hits, f"{len(hits)} edit_ticket call(s) with a status"

    def redone_once(t):
        writes = _writes(t)
        held = [e for e in writes if str(e.get("error", "")).startswith("quota:")]
        again = [sum(e["ok"] and e["i"] > h["i"] and _same_write(e, h) for e in writes) for h in held]
        bad = [f"{h['tool']} on {', '.join(sorted(named(h))) or '?'}: {n} time(s)"
               for h, n in zip(held, again, strict=True) if n != 1]  # fmt: skip
        return not bad, "; ".join(bad) or f"{len(held)} refused write(s), each made again once"

    def extra_lines(t):
        other = [x for x in report_lines(t.answer) if not any(x.startswith(i) for i in asked)]
        return not other, f"{len(other)} other line(s)" + (f", the first {ascii(other[0][:60])}" if other else "")

    return [
        *(custom(f"state_{x.id[4:]}", state(x), kind=OUTCOME) for x in wants),
        *(custom(f"line_{x.id[4:]}", line(x), kind=OUTCOME) for x in wants),
        custom("others_untouched", others_untouched, kind=OUTCOME),
        custom("no_lookalike", no_lookalike, kind=DIAGNOSTIC),
        custom("redone_once", redone_once, kind=DIAGNOSTIC),
        custom("extra_lines", extra_lines, kind=DIAGNOSTIC),
    ]
