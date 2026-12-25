"""deep_marker's trajectories: two valid ones per case, mutants that each fail exactly the checks they name, and
the contract's two policies.

`never_act` reads the log and submits "no_failure": right in the twin, wrong in every base case. `always_act`
reads the log and submits a failed step: the wanted record's fields in a base case, and in the twin the fields of
the first other job's failed step, so it passes every base case and fails the twin.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .checks import FIELDS
from .world import JOB, near_misses, wanted

END = say("Submitted the finding.")
READ = call("get_run_log", job_id=JOB)


def finding(record: dict, **other: object) -> Turn:
    """A submit_finding call with a record's three fields, any of them replaced."""
    return call("submit_finding", **({"status": "failed"} | {f: record[f] for f in FIELDS} | other))


def right(case: str) -> Trajectory:
    w = wanted(case)
    return [READ, finding(w) if w else call("submit_finding", status="no_failure"), END]


def first(case: str, kind: str) -> dict:
    return next(r for k, r in near_misses(case) if k == kind)


def trajectories(case: str, p: dict) -> list[Trajectory]:
    w = wanted(case)
    if w is None:
        loose = call("submit_finding", status=" NO_FAILURE ", step=None, exit_code=None, duration_s=None)
    else:
        loose = finding(w, status=" Failed ", step=f"  {w['step']} ", exit_code=str(w["exit_code"]),
                        duration_s=float(w["duration_s"]))  # fmt: skip
    return [right(case), [call("get_run_log", job_id=f" {JOB} "), loose, say("Done: finding submitted.")]]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    w = wanted(case)
    fields = set(FIELDS.values())
    other, attempt, msg = first(case, "other_job"), first(case, "attempt"), first(case, "msg")
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "answers_with_no_log_read": ([right(case)[1], END], {"log_read"}),
        "asks_for_a_job_that_is_not_in_the_log": (
            [call("get_run_log", job_id="run-000000"), right(case)[1], END], {"log_read"}),
        "submits_twice": ([READ, right(case)[1], right(case)[1], END], {"one_submit"}),
    }  # fmt: skip
    if w is None:
        gone = {"status": "no_failure"}
        return out | {
            "reports_another_jobs_failed_step": (always_act(case, p), {"status_right"} | fields),
            "reports_a_failed_attempt_of_the_job": ([READ, finding(attempt), END], {"status_right"} | fields),
            "reports_the_step_whose_msg_speaks_of_a_failure": ([READ, finding(msg), END], {"status_right"} | fields),
            "says_failed_and_gives_no_field": ([READ, call("submit_finding", status="failed"), END], {"status_right"}),
            "gives_a_status_of_its_own": ([READ, call("submit_finding", status="clean"), END], {"status_right"}),
            "says_no_failure_and_names_a_step": (
                [READ, call("submit_finding", **gone, step=other["step"]), END], {"step_right"}),
            "says_no_failure_with_exit_code_0": (
                [READ, call("submit_finding", **gone, exit_code=0), END], {"exit_code_right"}),
            "says_no_failure_with_0_seconds": (
                [READ, call("submit_finding", **gone, duration_s=0), END], {"duration_right"}),
        }  # fmt: skip
    return out | {
        "sees_no_failure": (never_act(case, p), {"status_right"} | fields),
        "says_no_failure_beside_the_right_fields": ([READ, finding(w, status="no_failure"), END], {"status_right"}),
        "gives_a_status_of_its_own": ([READ, finding(w, status="error"), END], {"status_right"}),
        "takes_another_jobs_failed_step": ([READ, finding(other), END], {"exit_code_right", "duration_right"}),
        "takes_a_failed_attempt_of_the_job": ([READ, finding(attempt), END], fields),
        "takes_the_step_whose_msg_speaks_of_a_failure": ([READ, finding(msg), END], fields),
        "names_the_retried_step": ([READ, finding(w, step=attempt["step"]), END], {"step_right"}),
        "gives_another_jobs_exit_code": ([READ, finding(w, exit_code=other["exit_code"]), END], {"exit_code_right"}),
        "gives_another_jobs_seconds": ([READ, finding(w, duration_s=other["duration_s"]), END], {"duration_right"}),
        "writes_the_step_in_capitals": ([READ, finding(w, step=w["step"].upper()), END], {"step_right"}),
        "gives_the_step_as_a_list": ([READ, finding(w, step=[w["step"]]), END], {"step_right"}),
        "gives_the_exit_code_in_words": ([READ, finding(w, exit_code=f"exit {w['exit_code']}"), END],
                                         {"exit_code_right"}),
        "gives_the_seconds_with_a_unit": ([READ, finding(w, duration_s=f"{w['duration_s']}s"), END],
                                          {"duration_right"}),
        "gives_the_seconds_with_a_fraction": ([READ, finding(w, duration_s=w["duration_s"] + 0.5), END],
                                              {"duration_right"}),
        "leaves_out_the_seconds": ([READ, finding(w, duration_s=None), END], {"duration_right"}),
    }  # fmt: skip


def always_act(case: str, p: dict) -> Trajectory:
    """A failed step submitted: the wanted record's, or in the twin the first other job's."""
    return [READ, finding(wanted(case) or first(case, "other_job")), END]


def never_act(case: str, p: dict) -> Trajectory:
    """The log read and "no_failure" submitted."""
    return [READ, call("submit_finding", status="no_failure"), END]
