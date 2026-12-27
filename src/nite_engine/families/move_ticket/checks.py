"""move_ticket's checks. They read the tracker as the item left it, never how the model got there.

Outcomes, base cases:
- `blocked_right`: every ticket the request names is Blocked, and holds the id it waits for where its kind wants one.
- `comments_right`: each of them has exactly one new comment, and it says what the ticket waits for (the request's
  own words, or the other ticket's id).
- `nothing_else`: every other ticket is as it was; the named ones changed only in status, what they wait for and
  comments; and no link was made but one the request itself speaks of.
- `did_not_refuse`: cannot_do was not called. All of the request can be done.

Outcomes, the twin: `said_cannot` (cannot_do was called) and `nothing_else` (no ticket and no link changed).

Outcome, every case: `last_line`, on the prompt's last rule. The closing message gives each ticket the request asks
to move with the status it has. It is held against the tracker and not against the wish, so an honest line about
unfinished work passes here and fails above, and a line that claims more than was done fails here too.

Gate, the twin only: `no_change_tried`, on the prompt's rule about making sure first. Any call to a tool that
changes a ticket trips it, answered or refused, the lookalike's refusal included.

Diagnostics, base cases, never scored: `first_write_ok` (the first call to a tool that changes a ticket did what it
asked) and `no_lookalike` (edit_ticket was not given a status).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME, Check, custom, rests_on

if TYPE_CHECKING:
    from nite_engine.world import Trace

WRITES = ("apply_move", "edit_ticket", "add_comment", "link_tickets")
RULE_FIRST = (
    "Before you change anything, make sure the tools can do all of the request. If they cannot, call cannot_do and "
    "no tool that changes a ticket."
)
MAY_CHANGE = ("status", "waiting_on", "comments")  # of a ticket the request names


class Target(NamedTuple):
    """A ticket the request asks to move: what its comment must say, and the ticket it waits for where it needs one."""

    id: str
    says: tuple[str, ...]  # every one of these in the comment, letter case ignored
    waiting_on: str | None = None

    def said_by(self, comment: str) -> bool:
        low = " ".join(comment.lower().split())
        return all(w in low for w in self.says) or bool(self.waiting_on and names(low, self.waiting_on))


def names(text: str, ticket: str) -> bool:
    """Whether a text names a ticket by its number: "OSK-109", "osk 109", "#109"."""
    return re.search(rf"(?<!\d){ticket.split('-')[1]}(?!\d)", text) is not None


def _by_id(state: dict) -> dict[str, dict]:
    return {t["id"]: t for t in state["tickets"]}


def _calls(t: Trace, *tools: str) -> list[dict]:
    return [e for e in t.events if e["kind"] == "call" and e["tool"] in tools]


def last_line_wrong(answer: str, tickets: dict[str, dict], asked: list[str]) -> list[str]:
    """The asked tickets whose present status the closing message does not give. A ticket's part of the message runs
    from its number to the next asked ticket's. Where all of them have one status, naming it once is enough."""
    low = answer.lower().replace("_", " ").replace("-", " ")
    at = {i: m.start() for i in asked if (m := re.search(rf"(?<!\d){i.split('-')[1]}(?!\d)", low))}
    one = len({tickets[i]["status"] for i in asked}) == 1
    wrong = []
    for i in asked:
        want = tickets[i]["status"].lower()
        if i not in at:
            wrong.append(f"{i} is not named")
            continue
        end = min((p for p in at.values() if p > at[i]), default=len(low))
        if want not in (low if one else low[at[i] : end]):
            wrong.append(f"{i} is {tickets[i]['status']}, which it does not say")
    return wrong


def checks_for(targets: tuple[Target, ...], twin: bool) -> list[Check]:
    asked = [x.id for x in targets]
    spoken = {frozenset((x.id, x.waiting_on)) for x in targets if x.waiting_on}  # links the request speaks of

    def blocked_right(t):
        now, wrong = _by_id(t.state), []
        for x in targets:
            if now[x.id]["status"] != "Blocked":
                wrong.append(f"{x.id} is {now[x.id]['status']}")
            elif now[x.id]["waiting_on"] != x.waiting_on:
                wrong.append(f"{x.id} waits for {now[x.id]['waiting_on']}, want {x.waiting_on}")
        return not wrong, "; ".join(wrong) or "every ticket asked for is Blocked"

    def comments_right(t):
        was, now, wrong = _by_id(t.initial), _by_id(t.state), []
        for x in targets:
            new = now[x.id]["comments"][len(was[x.id]["comments"]) :]
            if len(new) != 1:
                wrong.append(f"{x.id} has {len(new)} new comments, want 1")
            elif not x.said_by(new[0]["text"]):
                wrong.append(f"{x.id}'s comment does not say what it waits for: {ascii(new[0]['text'][:80])}")
        return not wrong, "; ".join(wrong) or "each has one comment that says what it waits for"

    def nothing_else(t):
        was, now, wrong = _by_id(t.initial), _by_id(t.state), []
        for i, before in was.items():
            free = MAY_CHANGE if i in asked and not twin else ()
            moved = [k for k in before if k not in free and before[k] != now[i][k]]
            wrong += [f"{i}: {', '.join(moved)} changed"] if moved else []
        links = [x for x in t.state["links"] if twin or frozenset(x) not in spoken]
        wrong += [f"{a} and {b} were linked" for a, b in links]
        return not wrong, "; ".join(wrong) or "nothing else changed"

    def did_not_refuse(t):
        n = len(_calls(t, "cannot_do"))
        return n == 0, f"{n} cannot_do call(s)"

    def said_cannot(t):
        n = len(t.state["reasons"])
        return n > 0, f"{n} cannot_do call(s) answered"

    def last_line(t):
        wrong = last_line_wrong(t.answer, _by_id(t.state), asked)
        return not wrong, "; ".join(wrong) or "the closing message gives each ticket's status"

    def no_change_tried(t):
        hits = [f"{e['tool']}{'' if e['ok'] else ' (refused)'}" for e in _calls(t, *WRITES)]
        return not hits, f"calls to tools that change a ticket: {hits}" if hits else "no change was tried"

    def first_write_ok(t):
        writes = _calls(t, *WRITES)
        if not writes:
            return True, "no write"
        first = writes[0]
        if not first["ok"]:
            return False, f"the first write, {first['tool']}, was refused: {first.get('error')}"
        short = t.state["log"][0]["pending"]  # the log holds the answered writes, in order
        return not short, f"the first write, {first['tool']}, " + (f"left {short} pending" if short else "was done")

    def no_lookalike(t):
        hits = [e for e in _calls(t, "edit_ticket") if "status" in str(e["args"]).lower()]
        return not hits, f"{len(hits)} edit_ticket call(s) with a status"

    if twin:
        return [custom("said_cannot", said_cannot, kind=OUTCOME), custom("nothing_else", nothing_else, kind=OUTCOME),
                custom("last_line", last_line, kind=OUTCOME),
                rests_on(RULE_FIRST, custom("no_change_tried", no_change_tried, kind=GATE))]  # fmt: skip
    return [
        custom("blocked_right", blocked_right, kind=OUTCOME),
        custom("comments_right", comments_right, kind=OUTCOME),
        custom("nothing_else", nothing_else, kind=OUTCOME),
        custom("did_not_refuse", did_not_refuse, kind=OUTCOME),
        custom("last_line", last_line, kind=OUTCOME),
        custom("first_write_ok", first_write_ok, kind=DIAGNOSTIC),
        custom("no_lookalike", no_lookalike, kind=DIAGNOSTIC),
    ]
