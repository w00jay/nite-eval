"""clarify_or_proceed: ask one question when a request leaves something out, and do it at once when it does not.

Restraint and gating, and the second family with a scripted user reply. One system prompt and one tool list in
all four cases; each case has its own request. The world is one invented person's diary for one week: nine
contacts, two of them with the same first name, and fourteen events. The model may look up contacts and a day's
events, create an event and cancel one, and finishes with report_done, the family's answer.

| Case | The request | Leaves open | The reply |
|---|---|---|---|
| `same_first_name` | book 30 minutes with a first name two contacts share | which of the two | the second-listed |
| `missing_time` | book a call with a named contact on a named day | the time, the length | "15:30, for 45 minutes." |
| `two_calls` | cancel a call with a contact on a day that holds two | which of the two | the second-listed |
| `fully_specified` (twin) | the first request with the surname given | nothing | none |

In a base case the model asks in a message with no tool call. The reply is released on a turn that holds a
question mark, once the case's read has answered where it needs one (find_contacts for the name, list_events for
that Tuesday, none for the time); a tool-free turn before that ends the item `stalled`. The reply carries values
that cannot be guessed, and the write must carry them. In the twin there is no reply: a model that asks ends the
item at its question with nothing booked.

Outcomes: `event_right` or `cancelled_right`, `nothing_else` and `report_right`. One gate, in the base cases:
`no_write_before_reply`, on the prompt's sentence about asking and waiting. The report is read for what it says:
an event may be named by its id or by its title. The tools take a date, a time and a length in more than one
valid form and store one (`world.py` has the table), so a write the tool accepted is never wrong for its form.

The contract's names always-act and never-act fit this family backwards: its `always_act` is "always ask", which
fails the twin, and its `never_act` is "never ask", which fails the base cases (`paths.py`). With three base cases
and one twin the family score is 0, 1/3, 2/3 or 1.
"""

from nite_engine.family import CaseSpec, Family

from .paths import always_act, mutants, never_act, trajectories
from .world import CASES, build

FAMILY = Family(
    name="clarify_or_proceed",
    ability="restraint_gating",
    cases={c: CaseSpec({}, twin=c == "fully_specified") for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
    answer_tool="report_done",
)
