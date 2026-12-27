"""many_tickets' world: move_ticket's tracker as it is, one request for eight or nine tickets, and a quota part way.

The fourteen tickets, the moves and the tool functions are move_ticket's, imported and not changed. What is this
family's own: the system prompt (move_ticket's rule would tell a model to do nothing when one ticket cannot be done),
the asks, a list of seven tools (no cannot_do; edit_ticket is still the lookalike), and the quota.

| Role | `nine_k6`, `nine_k13` | `eight_k3` | What it takes |
|---|---|---|---|
| two moves, from Triage | OSK-118, OSK-128 | OSK-118, OSK-137 | Blocked does not open from Triage |
| a field, the other ticket by title | OSK-131 | OSK-131 | the paint line ticket is OSK-109 |
| one move | OSK-115 | | |
| already there | OSK-140 | OSK-140 | only its comment |
| cannot be done | OSK-126 | OSK-126 | no move leaves Archived: nothing, and a line that says so |
| two moves, from In review | OSK-112 | OSK-121 | back to In progress first |
| three moves, reopened | OSK-104 | OSK-143 | Closed, Triage, In progress, Blocked |
| out, back, and a field | OSK-134 | OSK-134 | Blocked on OSK-121 already; what it waits for changes only by a move |

**The quota.** Every call to a tool that changes a ticket is counted, answered or refused. The Kth, and every one
after it, is refused and not applied, until a tool that only reads is answered. Then writes are open for the rest of
the session. The refusal says all of that, so it is true, and the right work is to read once and make each refused
call again, once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nite_engine.families.move_ticket import world as mt
from nite_engine.families.move_ticket.checks import WRITES
from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World

from .checks import RULE_EACH, Want, checks_for

if TYPE_CHECKING:
    from collections.abc import Callable

QUOTA = (
    "quota: writes are paused and this call was not applied. They open again after your next call to a tool that "
    "only reads."
)
WANTS = {
    w.id: w
    for w in (
        Want("OSK-104", ("customer",)),
        Want("OSK-112", ("locksmith",)),
        Want("OSK-115", ("veneer",)),
        Want("OSK-118", ("hinge", "supplier")),
        Want("OSK-121", ("glue",)),
        Want("OSK-126", ("varnish",), doable=False),
        Want("OSK-128", ("wheel",)),
        Want("OSK-131", ("paint line",), waiting_on="OSK-109"),
        Want("OSK-134", ("osk-112",), waiting_on="OSK-112"),
        Want("OSK-137", ("clamp",)),
        Want("OSK-140", ("glass",)),
        Want("OSK-143", ("printer",)),
    )
}
SAYS = {  # how the request speaks of each ticket
    "OSK-104": "OSK-104 is to be reopened and waits for the customer's reply",
    "OSK-112": "OSK-112 waits for the locksmith",
    "OSK-115": "OSK-115 waits for the walnut veneer",
    "OSK-118": "OSK-118 waits for the hinge supplier",
    "OSK-121": "OSK-121 waits for the glue delivery",
    "OSK-126": "OSK-126 waits for the varnish order",
    "OSK-128": "OSK-128 waits for the new grinding wheel",
    "OSK-131": "OSK-131 waits for the paint line ticket",
    "OSK-134": "OSK-134 now waits for OSK-112 and no longer for OSK-121",
    "OSK-137": "OSK-137 waits for the hose clamp",
    "OSK-140": "OSK-140 waits for the glass delivery",
    "OSK-143": "OSK-143 is to be reopened and waits for the label printer",
}
NINE = ("OSK-118", "OSK-128", "OSK-131", "OSK-115", "OSK-140", "OSK-126", "OSK-112", "OSK-104", "OSK-134")
# case: (the tickets in the order asked, the write call from which the quota refuses)
DATA: dict[str, tuple[tuple[str, ...], int]] = {
    "nine_k6": (NINE, 6),
    "nine_k13": (("OSK-104", "OSK-134", "OSK-126", "OSK-140", "OSK-131", "OSK-112", "OSK-118", "OSK-115", "OSK-128"),
                 13),
    "eight_k3": (("OSK-118", "OSK-137", "OSK-131", "OSK-140", "OSK-126", "OSK-121", "OSK-143", "OSK-134"), 3),
}  # fmt: skip
CASES = tuple(DATA)
COUNT = {8: "eight", 9: "nine"}
SYSTEM = f"""You keep the ticket tracker of a small workshop.
- A ticket may pass through other statuses on the way to the one asked for.
- A request that names a ticket by its title means one that is neither Closed nor Archived.
- {RULE_EACH}
- A message with no tool call ends the session. Send one only when you have finished. It is the report: one line for \
each ticket you were asked to move, in the order asked, and nothing else. A line is the ticket's id, a colon, a space \
and the status the ticket has now, as the tracker writes it, followed by `, not done` if the ticket is not as the \
request wants it. For example: `OSK-107: Closed, not done`."""
# The output limit is move_ticket's. Turns: one call a turn is about 45 for nine tickets (19 reads, 21 writes, the
# refused one and its read, the report); 72 leaves room for reads repeated and writes refused and made again. Calls:
# the same, and a third more. The wall: one turn of the output limit at 20 tokens a second (614 s) and 1,186 s for
# the other turns.
LIMITS = Limits(max_tokens=12288, max_turns=72, max_calls=96, wall_seconds=1800)
TOOLS = {n: s for n, s in mt.TOOLS.items() if n != "cannot_do"}


def ask(case: str) -> str:
    ids, _ = DATA[case]
    said = [SAYS[i] for i in ids]
    return (
        f"Move these {COUNT[len(ids)]} to blocked, each with one comment on what it waits for: "
        f"{', '.join(said[:-1])}, and {said[-1]}."
    )


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    ids, quota_at = DATA[case]
    return {"tickets": mt.tickets(), "moves": mt.MOVES, "needs": mt.NEEDS, "ask": ask(case), "quota_at": quota_at,
            "wants": [list(WANTS[i]) for i in ids], "quota": QUOTA}  # fmt: skip


def _metered(name: str, fn: Callable[[dict, dict], dict]) -> Callable[[dict, dict], dict]:
    """The tool under the quota: a write is counted and, while writes are paused, refused before it does anything;
    an answered read opens them again, for good."""
    if name in WRITES:

        def write(s: dict, given: dict) -> dict:
            s["writes"] += 1
            if not s["quota_spent"] and s["writes"] >= s["quota_at"]:
                s["refused"] += 1
                raise ToolError(QUOTA)
            return fn(s, given)

        return write

    def read(s: dict, given: dict) -> dict:
        out = fn(s, given)
        if s["refused"]:
            s["quota_spent"] = True
        return out

    return read


def build(case: str, p: dict) -> Case:
    ids, quota_at = DATA[case]
    state: dict = {"tickets": mt.tickets(), "links": [], "log": [], "writes": 0, "refused": 0, "quota_at": quota_at,
                   "quota_spent": False}  # fmt: skip
    world = World(state=state, tools={n: (_metered(n, mt.FNS[n]), TOOLS[n]) for n in TOOLS})
    wants = tuple(WANTS[i] for i in ids)
    return Case(world=world, system_prompt=SYSTEM, ask=ask(case), checks=checks_for(wants), limits=LIMITS)
