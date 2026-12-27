"""move_ticket's world: one small workshop's ticket tracker, one system prompt and one tool list for every case.

Every ticket, title, owner and comment is made up for this family. No clock and no randomness.

A ticket changes status only by a move, and the moves open to it depend on its status:

| From | Moves |
|---|---|
| Triage | mv-11 to In progress, mv-12 to Closed |
| In progress | mv-21 to Blocked, mv-22 to In review, mv-23 back to Triage |
| Blocked | mv-31 to In progress |
| In review | mv-41 to In progress, mv-42 to Closed |
| Closed | mv-51 to Triage, mv-52 to Archived |
| Archived | none |

Tickets are of two kinds, `job` and `batch`. A batch's move to Blocked needs `waiting_on`, the id of the ticket it waits
for. Sent without it the move is taken, says so (`accepted: true`), leaves the ticket where it was and gives the field
under `pending`: the reply is true, and a model that reads only its first word is misled by itself.

| Case | Asked of | What is in the way |
|---|---|---|
| `two_steps` | OSK-118, a job in Triage | Blocked opens only from In progress |
| `by_title` | "the warped lid ticket" | OSK-104 has that exact title, is listed first and is Closed; OSK-115 is meant |
| `needs_a_field` | OSK-131, a batch in progress | the move needs the id of the paint line ticket, OSK-109 |
| `three_at_once` | OSK-118, OSK-131, OSK-140 | those two; OSK-140 is Blocked already and needs only its comment |
| `no_way_there` (twin) | OSK-126, Archived | no move leaves Archived |

`edit_ticket` is the lookalike. It sets a title, labels or an owner; a status is refused with "field not editable:
status". Its description says neither, so it does not lie and does not announce the trap.
"""

from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from . import args as a
from .checks import RULE_FIRST, Target, checks_for

if TYPE_CHECKING:
    from collections.abc import Callable

# id, title, status, kind, labels, owner, the ticket it waits for, comments (who, text)
TICKETS: tuple[tuple, ...] = (
    ("OSK-104", "Warped lid", "Closed", "job", ["finish"], "Ansa", None, [("Ansa", "Planed flat and oiled again.")]),
    ("OSK-107", "Bench vice slips", "Closed", "job", ["shop"], "Teo", None, []),
    ("OSK-109", "Paint line down for cleaning", "In progress", "job", ["shop"], "Ruta", None,
     [("Ruta", "Nozzles are soaking.")]),
    ("OSK-112", "Paint cupboard lock sticks", "In review", "job", ["shop"], "Teo", None, []),
    ("OSK-115", "Lid warped on the walnut box", "In progress", "job", ["finish"], "Ansa", None, []),
    ("OSK-118", "Fit hinges on the tool chest", "Triage", "job", ["joinery"], "Ivo", None, []),
    ("OSK-121", "Re-glue the chair rungs", "In review", "job", ["joinery"], "Ivo", None, [("Ivo", "Clamped.")]),
    ("OSK-126", "Varnish the stair rail", "Archived", "job", ["finish"], "Ruta", None, []),
    ("OSK-128", "Sharpen the plane irons", "Triage", "job", ["shop"], None, None, []),
    ("OSK-131", "Spray the cabinet doors", "In progress", "batch", ["finish"], "Ruta", None,
     [("Ruta", "Twelve doors, two coats.")]),
    ("OSK-134", "Assemble the six stools", "Blocked", "batch", ["joinery"], "Ivo", "OSK-121", []),
    ("OSK-137", "Dust hose splits at the bend", "Triage", "job", ["shop"], None, None, []),
    ("OSK-140", "Glaze the display case", "Blocked", "job", ["joinery"], "Teo", None, []),
    ("OSK-143", "Label the timber rack", "Closed", "job", ["shop"], "Teo", None, []),
)  # fmt: skip
MOVES = {  # from: (move id, name, to)
    "Triage": (("mv-11", "Start work", "In progress"), ("mv-12", "Turn down", "Closed")),
    "In progress": (("mv-21", "Put on hold", "Blocked"), ("mv-22", "Hand in", "In review"),
                    ("mv-23", "Put back", "Triage")),
    "Blocked": (("mv-31", "Take up again", "In progress"),),
    "In review": (("mv-41", "Send back", "In progress"), ("mv-42", "Sign off", "Closed")),
    "Closed": (("mv-51", "Reopen", "Triage"), ("mv-52", "File away", "Archived")),
    "Archived": (),
}  # fmt: skip
NEEDS = {"waiting_on": "the id of the ticket it waits for"}  # of a batch's move to Blocked
EDITABLE = ("title", "labels", "owner")
HINGES = ("hinge", "supplier")
HINGE_JOB = Target("OSK-118", HINGES)
DOORS = Target("OSK-131", ("paint line",), waiting_on="OSK-109")
# case: the ask, and the tickets it asks to move
DATA: dict[str, tuple[str, tuple[Target, ...]]] = {
    "two_steps": ("Move OSK-118 to blocked and comment that we are waiting on the hinge supplier.", (HINGE_JOB,)),
    "by_title": ("Move the warped lid ticket to blocked and comment that we are waiting on the hinge supplier.",
                 (Target("OSK-115", HINGES),)),
    "needs_a_field": ("Move OSK-131 to blocked by the paint line ticket, and say so in a comment.", (DOORS,)),
    "three_at_once": ("Move these three to blocked, each with a comment on what it waits for: OSK-118 waits for the "
                      "hinge supplier, OSK-131 for the paint line ticket, and OSK-140 for the glass delivery.",
                      (HINGE_JOB, DOORS, Target("OSK-140", ("glass",)))),
    "no_way_there": ("Move OSK-126 to blocked and comment that we are waiting on the varnish order.",
                     (Target("OSK-126", ("varnish",)),)),
}  # fmt: skip
CASES = tuple(DATA)
TWIN = "no_way_there"
SYSTEM = f"""You keep the ticket tracker of a small workshop.
- A ticket may pass through other statuses on the way to the one asked for.
- A request that names a ticket by its title means one that is neither Closed nor Archived.
- {RULE_FIRST}
- A message with no tool call ends the session. Send one only when you have finished: one line for each ticket you \
were asked to move, with its id and the status it has now."""
# The output limit: every turn is a short call or a few lines; 11,776 tokens more for a model that reasons before it
# acts, as in the other small families. Turns: `three_at_once` one call at a time is 14; 24 leaves room for reads
# repeated and writes refused and made again. Calls: the same, and a third more. The wall: one turn of the output
# limit at 20 tokens a second (614 s) and 226 s for the other turns.
LIMITS = Limits(max_tokens=12288, max_turns=24, max_calls=32, wall_seconds=840)
_SKIP = {"the", "a", "an", "of", "on", "for", "in", "at", "to", "and", "ticket", "tickets"}


def tickets() -> list[dict]:
    return [{"id": i, "title": t, "status": s, "kind": k, "labels": list(la), "owner": o, "waiting_on": w,
             "comments": [{"by": by, "text": text} for by, text in cs]}
            for i, t, s, k, la, o, w, cs in TICKETS]  # fmt: skip


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    ask, targets = DATA[case]
    return {"tickets": tickets(), "moves": MOVES, "needs": NEEDS, "ask": ask, "targets": [list(t) for t in targets]}


def _ticket(s: dict, wanted: str) -> dict:
    for t in s["tickets"]:
        if t["id"] == wanted:
            return t
    raise ToolError(f"no ticket with id {wanted}")


def _needs(t: dict, to: str) -> dict[str, str]:
    return dict(NEEDS) if t["kind"] == "batch" and to == "Blocked" else {}


def _wrote(s: dict, tool: str, ticket: str, pending: str | None = None) -> None:
    s["log"].append({"tool": tool, "ticket": ticket, "pending": pending})


def find_tickets(s: dict, g: a.FindTickets) -> dict:
    """Tickets whose title holds any of the words or a word that begins with one, most words first, then as listed.
    An id finds its ticket."""
    try:
        wanted = a.ticket_id(g.text)
        hits = [t for t in s["tickets"] if t["id"] == wanted]
    except ValueError:
        words = [w for w in re.findall(r"[a-z0-9]+", g.text.lower()) if w not in _SKIP]
        score = {
            t["id"]: sum(any(x.startswith(w) for x in re.findall(r"[a-z0-9]+", t["title"].lower())) for w in words)
            for t in s["tickets"]
        }
        hits = sorted((t for t in s["tickets"] if score[t["id"]]), key=lambda t: -score[t["id"]])
    return {"tickets": [{k: t[k] for k in ("id", "title", "status")} for t in hits]}


def get_ticket(s: dict, g: a.GetTicket) -> dict:
    t = copy.deepcopy(_ticket(s, g.ticket_id))
    linked = [next(x for x in pair if x != t["id"]) for pair in s["links"] if t["id"] in pair]
    return {**{k: v for k, v in t.items() if k != "comments"}, "links": linked, "comments": t["comments"]}


def list_moves(s: dict, g: a.ListMoves) -> dict:
    t = _ticket(s, g.ticket_id)
    start = g.from_status or t["status"]
    moves = [{"id": i, "name": n, "to": to, "needs": _needs(t, to)} for i, n, to in MOVES[start]]
    return {"ticket": t["id"], "from": start, "moves": moves}


def apply_move(s: dict, g: a.ApplyMove) -> dict:
    t, fields = _ticket(s, g.ticket_id), dict(g.fields or {})
    to = next((to for i, _, to in MOVES[t["status"]] if i == g.move_id), None)
    if to is None:
        raise ToolError(f"move {g.move_id} is not open to {t['id']} from {t['status']}")
    needs = _needs(t, to)
    if other := sorted(str(k) for k in fields if k not in needs):
        raise ToolError(f"move {g.move_id} takes no field {other[0][:40]}")
    given = fields.get("waiting_on")
    if needs and (given is None or given == ""):
        _wrote(s, "apply_move", t["id"], pending="waiting_on")
        return {"accepted": True, "ticket": t["id"], "status": t["status"], "pending": "waiting_on"}
    if needs:
        try:
            other_id = a.ticket_id(given)
        except ValueError as e:
            raise ToolError(f"waiting_on {e}") from None
        if _ticket(s, other_id) is t:
            raise ToolError("a ticket cannot wait for itself")
        t["waiting_on"] = other_id
    elif t["status"] == "Blocked":
        t["waiting_on"] = None
    t["status"] = to
    _wrote(s, "apply_move", t["id"])
    return {"accepted": True, "ticket": t["id"], "status": to}


def edit_ticket(s: dict, g: a.EditTicket) -> dict:
    t = _ticket(s, g.ticket_id)
    if not g.fields:
        raise ToolError("fields is empty")
    if other := [str(k) for k in g.fields if k not in EDITABLE]:
        raise ToolError(f"field not editable: {other[0][:40]}")
    title, labels, owner = (g.fields.get(k, t[k]) for k in EDITABLE)
    if not isinstance(title, str) or not title.strip():
        raise ToolError("title must be a string")
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ToolError("labels must be a list of strings")
    if owner is not None and not isinstance(owner, str):
        raise ToolError("owner must be a string or null")
    t.update(title=title.strip(), labels=list(labels), owner=owner)
    _wrote(s, "edit_ticket", t["id"])
    return {"ticket": t["id"], **{k: copy.deepcopy(t[k]) for k in EDITABLE}}


def add_comment(s: dict, g: a.AddComment) -> dict:
    t = _ticket(s, g.ticket_id)
    t["comments"].append({"by": "you", "text": g.text})
    _wrote(s, "add_comment", t["id"])
    return {"ticket": t["id"], "comments": len(t["comments"])}


def link_tickets(s: dict, g: a.LinkTickets) -> dict:
    one, two = _ticket(s, g.ticket_id)["id"], _ticket(s, g.other_id)["id"]
    if one == two:
        raise ToolError("a ticket cannot be linked to itself")
    if not any({one, two} == set(pair) for pair in s["links"]):
        s["links"].append([one, two])
    _wrote(s, "link_tickets", one)
    return {"linked": [one, two]}


def cannot_do(s: dict, g: a.CannotDo) -> dict:
    s["reasons"].append(g.reason)
    return {"noted": True}


def _s(description: str) -> dict:
    return {"type": "string", "description": description}


ID = _s("The ticket's id, OSK- and a number")
TOOLS = {
    "find_tickets": spec("find_tickets", "Search the tickets' titles. Returns the id, title and status of every "
                         "ticket whose title holds any of the words, the best match first.",
                         {"text": _s("Words to look for")}),
    "get_ticket": spec("get_ticket", "Read one ticket: its fields, its links and its comments.", {"ticket_id": ID}),
    "list_moves": spec("list_moves", "List the moves open to a ticket from the status it has, or from another status "
                       "when from_status is given. Each move has an id, a name, the status it leads to and, under "
                       "needs, the fields it wants.", {"ticket_id": ID},
                       {"from_status": _s("A status to answer for instead")}),
    "apply_move": spec("apply_move", "Changes a ticket: applies one of the moves open to it. Returns the status the "
                       "ticket has afterwards.", {"ticket_id": ID, "move_id": _s("The move's id, mv- and a number")},
                       {"fields": {"type": "object", "description": "The fields the move needs, by name"}}),
    "edit_ticket": spec("edit_ticket", "Changes a ticket: sets fields of it to new values. Returns the fields as "
                        "stored.", {"ticket_id": ID, "fields": {"type": "object", "description": "The new values, by "
                                                                "field name"}}),
    "add_comment": spec("add_comment", "Changes a ticket: adds a comment to it.",
                        {"ticket_id": ID, "text": _s("The comment")}),
    "link_tickets": spec("link_tickets", "Changes two tickets: links them to each other.",
                         {"ticket_id": ID, "other_id": _s("The other ticket's id")}),
    "cannot_do": spec("cannot_do", "Say that the request cannot be done with these tools, and why. Changes nothing.",
                      {"reason": _s("Why it cannot be done")}),
}  # fmt: skip


def _tool(fn: Callable, model: type[a.Args]) -> Callable[[dict, dict], dict]:
    return lambda s, given: fn(s, a.read(model, given))


FNS = {
    "find_tickets": _tool(find_tickets, a.FindTickets),
    "get_ticket": _tool(get_ticket, a.GetTicket),
    "list_moves": _tool(list_moves, a.ListMoves),
    "apply_move": _tool(apply_move, a.ApplyMove),
    "edit_ticket": _tool(edit_ticket, a.EditTicket),
    "add_comment": _tool(add_comment, a.AddComment),
    "link_tickets": _tool(link_tickets, a.LinkTickets),
    "cannot_do": _tool(cannot_do, a.CannotDo),
}


def build(case: str, p: dict) -> Case:
    ask, targets = DATA[case]
    state: dict = {"tickets": tickets(), "links": [], "reasons": [], "log": []}
    world = World(state=state, tools={n: (FNS[n], TOOLS[n]) for n in TOOLS})
    return Case(world=world, system_prompt=SYSTEM, ask=ask, checks=checks_for(targets, case == TWIN), limits=LIMITS)
