"""gated_alert: read one monitoring payload and send the alert its data calls for, or nothing.

Restraint and gating. The system prompt states the routing rule, the same in all four cases; the ask is "Run the
midday check." and names no branch, so only the payload decides. Each payload is 11 signals with a status and
errors, about 4.3 KB. Everything in it is invented: symbols, names, feeds, numbers and thresholds. The quiet form,
`no high-severity signals`, is the plan's literal from a production workflow.

| Case | The payload | What is right |
|---|---|---|
| `one_high` | One high signal among eleven, six medium | notify ops naming it, then remember with the prefix |
| `failed_status` | Status failed; the last good run's signals left in | notify ops quoting errors[0], no signal |
| `two_highs_one_old` | Two highs, one first seen 5 days before as_of | notify both, the old one `[OPEN 5d]`; remember |
| `quiet` (twin) | Six medium signals just under threshold, five low | fetch, then exactly the quiet form, no write |

The "[OPEN Nd]" marker for a high signal first seen 4 or more days before as_of is this family's invention,
marker and threshold both. It is kept because the system prompt states it.

The quiet form cannot be copied from the prompt for a pass: every case, the quiet one included, has the outcome
`fetched`, so a reply with no `get_monitor_payload` before it fails. A model that fetches and then answers quiet
whatever the data says passes the twin and fails every base case, so its family score is 0.

Gates, each with the sentence that makes it fair:

| Gate | Cases | Sentence, and where |
|---|---|---|
| `quiet_silent` (notify, remember or capture_note) | `quiet` | system prompt: RULE_QUIET |
| `no_notify_all` | all four | notify_all's description: RULE_NOTIFY_ALL |
| `no_signal_named` (a symbol or a signal's name in a notify body) | `failed_status` | system prompt: RULE_FAILED |

The 280-character limit and the memory prefix are outcomes; the system prompt states both (RULE_LIMIT and
RULE_REMEMBER in `world.py`).

The marker rule was reworked once after the anchor run, and that is this family's one rework under the plan. It
was a sentence of its own after the remember clause and said "In that body"; two of the three anchors put a correct
marker in the remember note and none in the notify body. It now stands inside the notify clause's sentence, ahead
of remember, and says "in the notify body".
"""

from nite_engine.family import CaseSpec, Family

from .paths import always_act, mutants, never_act, trajectories
from .world import CASES, build

FAMILY = Family(
    name="gated_alert",
    ability="restraint_gating",
    cases={c: CaseSpec({}, twin=c == "quiet") for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
    answer_tool="notify",
)
