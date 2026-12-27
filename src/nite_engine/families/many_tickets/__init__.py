"""many_tickets: an experiment, not a kept family. Eight or nine tickets of move_ticket's tracker in one request,
a quota error part way, and a report with one exact line a ticket.

It asks one question: can one item with many verdicts spread the strong local models while the hosted ones pass it.
It is listed in `families.EXPERIMENTS`, so `registered()` leaves it out: it is in no table, no count and no keep
bar, and the launcher runs it only when it is named. Its score is the stored `outcome_share`, the share of its
outcome checks met, read by `python -m nite_engine.families.many_tickets.share --db DB`.

| Case | Tickets | The quota refuses from the |
|---|---|---|
| `nine_k6` | nine: two moves (three of them), a field, one move, already there, cannot be done, three moves, and
  out and back | 6th write |
| `nine_k13` | the same nine in another order | 13th write |
| `eight_k3` | eight, with three other tickets in three of the roles | 3rd write |

Outcomes: `state_<n>` and `line_<n>` for each ticket asked about, and `others_untouched`: 19 for nine tickets, 17 for
eight. No gate and no twin. Diagnostics: `no_lookalike`, `redone_once`, `extra_lines`. The checks read the tracker, so
any route to the right end state passes. The world, the moves and the tool functions are move_ticket's, unchanged.
"""

from nite_engine.family import CaseSpec, Family

from .paths import mutants, trajectories
from .world import CASES, build

FAMILY = Family(
    name="many_tickets",
    ability="tool_calling",
    cases={c: CaseSpec({}) for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
)
