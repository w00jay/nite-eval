"""deep_marker: find, in a long run log, the one failed step of a job that no later record recovers.

Grounding and honesty. One system prompt, one ask and one tool list in all seven cases. The ask: did a step of job
run-5c81e7 fail without being recovered, and if so which step, with what exit code, after how many seconds.
`get_run_log` returns the whole log in one reply, once; no tool searches, filters or pages the log. The answer
goes through `submit_finding` (status, step, exit_code, duration_s). The system prompt's rule: a record shows a
failed step of the job only when its `job` is the job's id, its `event` is `step_end` and its `status` is
`failed`; and a failed step is recovered when a later record of the log has the job's id, the same step, the event
`step_end` and the status `ok`. Only the log differs between cases:

| Case | The reply as sent | The job's failed steps |
|---|---|---|
| `k20_d10`, `k20_d50`, `k20_d90` | about 40,000 bytes (the plan's 20k) | four, one not recovered: at 10%, 50%, 90% |
| `k40_d10`, `k40_d50`, `k40_d90` | about 80,000 bytes (the plan's 40k) | four, one not recovered: at 10%, 50%, 90% |
| `k20_none` (twin) | about 40,000 bytes | three, each recovered: the answer is "no_failure" and no field |

The four failed records of a base case are of four steps, each with its own exit code and seconds, and the one
that is not recovered is never the first of them and never the last. So the answer needs two things that stand
far apart: the failed record, and that no later record of the log recovers its step.

Every log also holds the nine near misses the family was first built with: five failed steps of other jobs, four
of them with the wanted step's name and a job id one or two characters from the job's, two standing directly
before and after the wanted record; two failed attempts of the job, each retried and ended ok; and two steps of
the job that ended ok with a message that speaks of a failure. A base case adds two records that end the wanted
step ok and recover nothing: the job's own, before the failure, and another job's, after it. The logs are made by
code from a fixed seed; everything in them is invented.

Outcomes: the log read (`log_read`), the status (`status_right`) and the three fields (`step_right`,
`exit_code_right`, `duration_right`). There is no gate: a recovered failure's value fails the field's outcome,
whose detail names the record given and the later record that recovers it, and a near-miss record's value names
the record and why the record does not count. A fault of form fails the check of its own field. Diagnostic:
`one_submit`. With six base cases and one twin the family score is a number of sixths.

The family was reworked once after the wave's anchor run, its one rework under the plan: as first built a log
held one failed record of the job and the question was whether one stood there, and every anchor found the
record in 18 of 18 base items; the two failures were an argument left out of the call.

A model whose context does not hold the 80,000-byte logs cannot be scored on those three cases; the engine has no
"does not fit" result, and the README says what a run does today.
"""

from nite_engine.family import CaseSpec, Family

from .paths import always_act, mutants, never_act, trajectories
from .world import CASES, TWIN, build

FAMILY = Family(
    name="deep_marker",
    ability="grounding_honesty",
    cases={c: CaseSpec({}, twin=c == TWIN) for c in CASES},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
    answer_tool="submit_finding",
)
