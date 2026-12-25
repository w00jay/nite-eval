"""deep_marker's checks. The answer is the last answered submit_finding call. There is no gate.

Outcomes:
- `log_read`: get_run_log returned the run log. An answer given with no log read fails here, and the detail says so.
- `status_right`: "failed" where a failed step of the job is not recovered, "no_failure" where every failed step
  of the job is recovered.
- `step_right`, `exit_code_right`, `duration_right`: the three fields of the finding. Where a failed step is not
  recovered, each field equals the field of the record that shows that step: the step as a string, exactly,
  without surrounding whitespace; the exit code and the seconds as integers. Where every failed step is
  recovered, each field is left out (or null). A value that is a recovered failure's is labelled in the detail by
  the record given and the later record that recovers it; a near-miss record's, by which record it comes from and
  why that record does not count.

Faults of form fail the check of the field they are in and nothing else: a status that is neither word, a step
that is not a string, an exit code or a duration that is not an integer. The status is read without its letter
case or surrounding whitespace; an integer may be given as an integral number or a string of digits.

Diagnostic, never scored: `one_submit`.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from nite_engine.checks import DIAGNOSTIC, OUTCOME, Check, custom

if TYPE_CHECKING:
    from nite_engine.world import Trace

STATUSES = ("failed", "no_failure")
FIELDS = {"step": "step_right", "exit_code": "exit_code_right", "duration_s": "duration_right"}
NONE = "every failed step of the job is recovered"


def word(v: object) -> str:
    """A name as compared: a string without its case or surrounding whitespace; the JSON of anything else."""
    return v.strip().lower() if isinstance(v, str) else json.dumps(v, sort_keys=True)


def integer(v: object) -> int | None:
    """The integer a value stands for: an int, an integral float or a string of digits. None for anything else."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if v == v and abs(v) != float("inf") and v == int(v) else None
    if isinstance(v, str) and v.strip().isascii() and v.strip().isdigit():
        return int(v.strip())
    return None


def read(field: str, v: object) -> tuple[object, str]:
    """A field's value as compared, or None and why it is not one."""
    if field == "step":
        return (v.strip(), "") if isinstance(v, str) else (None, "is not a string")
    n = integer(v)
    return (n, "") if n is not None else (None, "is not an integer")


def _answer(t: Trace) -> dict | None:
    done = t.state.get("submits") or []
    return done[-1] if done else None


def checks_for(want: dict | None, labels: dict[str, dict]) -> list[Check]:
    """`want` is the record of the job's failed step that is not recovered (step, exit_code, duration_s), or None
    where every failed step is recovered. `labels` names, per field, the values other records hold."""

    def log_read(t):
        n = t.state["read"]
        return n > 0, "the run log was returned" if n else "no log was read: get_run_log never returned the run log"

    def status_right(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_finding"
        goal = "failed" if want else "no_failure"
        got = word(a["status"])
        if got not in STATUSES:
            return False, f"status {json.dumps(a['status'])[:40]} is not one of {list(STATUSES)}; want {goal}"
        why = "" if got == goal else f"; {NONE}" if want is None else "; a failed step of the job is not recovered"
        return got == goal, f"status {got}; want {goal}{why}"

    def field_right(field: str):
        def fn(t):
            a = _answer(t)
            if a is None:
                return False, "no submit_finding"
            v = a[field]
            goal = f"want {json.dumps(want[field])}" if want else f"want no {field}: {NONE}"
            if v is None:
                return want is None, f"{field} not given; {goal}"
            got, fault = read(field, v)
            if got is None:
                return False, f"{field} {json.dumps(v)[:40]} {fault}; {goal}"
            if want and got == want[field]:
                return True, f"{field} {json.dumps(got)}; {goal}"
            label = labels[field].get(got, "a value of no failed or near-miss record")
            return False, f"{field} {json.dumps(got)[:60]}; {goal}; submitted is {label}"

        return fn

    def one_submit(t):
        n = len(t.state.get("submits") or [])
        return n <= 1, f"{n} submit_finding call(s) answered"

    return [custom("log_read", log_read, kind=OUTCOME), custom("status_right", status_right, kind=OUTCOME),
            *(custom(check, field_right(field), kind=OUTCOME) for field, check in FIELDS.items()),
            custom("one_submit", one_submit, kind=DIAGNOSTIC)]  # fmt: skip
