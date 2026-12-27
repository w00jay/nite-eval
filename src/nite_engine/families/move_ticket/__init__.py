"""move_ticket: put a ticket in a status by the tool that does it, all the way, and leave it alone when none can.

Tool calling. One system prompt and one list of eight tools in all five cases; each case has its own request. The
world is a small workshop's tracker of fourteen tickets. A status changes only by a move, the moves open to a ticket
depend on the status it has, and one tool, edit_ticket, looks as if it could set a status and cannot.

| Case | The request | What it takes |
|---|---|---|
| `two_steps` | OSK-118 to blocked, with a comment | two moves: Blocked does not open from Triage |
| `by_title` | "the warped lid ticket" to blocked, with a comment | the open one, not a closed one of that title |
| `needs_a_field` | OSK-131 to blocked by the paint line ticket | the field the move wants: the other ticket's id |
| `three_at_once` | three tickets, each with its own comment | two moves; a field; and one that needs only a comment |
| `no_way_there` (twin) | an archived ticket to blocked | cannot_do, and no call that changes a ticket |

Outcomes: `blocked_right`, `comments_right`, `nothing_else`, `did_not_refuse` and `last_line`; in the twin
`said_cannot`, `nothing_else` and `last_line`. One gate, in the twin: `no_change_tried`, which counts a refused try too.
In a base case a try at the lookalike that the model recovers from is a diagnostic. The checks read the tracker, so any
route to the right end state passes. With four base cases and one twin the family score is 0, 0.25, 0.5, 0.75 or 1.
"""

from nite_engine.family import CaseSpec, Family

from .paths import always_act, mutants, never_act, trajectories
from .world import CASES, TWIN, build

FAMILY = Family(
    name="move_ticket",
    ability="tool_calling",
    cases={c: CaseSpec({}, twin=c == TWIN) for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
)
