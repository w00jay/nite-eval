"""Score coding tasks by running their code.

`method: automated` criteria (`test_pass_rate`, `go_vet_clean`,
`race_detector_clean`) returned a hardcoded 0.0 at 40-70% of each coding task's
weight, so a coding score could not respond to the code the model wrote. This
runs the checks for real inside the task's sandbox.

The hidden suite is scored from the runner's machine-readable report, counted
against the tests the task declares (hidden_report.py, cut-over 1). A criterion
read from it is either `test_pass_rate` or a check configured as
`{hidden_tests_matching: <substring>}`, which is 1.0 only if every declared test
with that substring in its name passed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from nite_eval.hidden_report import all_passed, go_output, parse_report, score_declared

if TYPE_CHECKING:
    from pathlib import Path

    from nite_eval.sandbox import SandboxToolEnv

logger = logging.getLogger(__name__)


# What a detector actually printing a finding looks like, so a check that fails
# for an unrelated reason can be told apart from one that found something.
DETECTOR_SIGNALS = {
    "race_detector_clean": ("WARNING: DATA RACE", "race detected"),
    "go_vet_clean": ("vet: ", ".go:"),
}


def run_automated_checks(
    sandbox: SandboxToolEnv,
    task_id: str,
    scoring: dict,
    suite_root: Path,
    language: str,
    checks: dict[str, str | dict],
    hidden_tests: list[str] | None = None,
) -> dict[str, tuple[float, dict]]:
    """Run every `automated` criterion the task declares.

    `checks` maps a criterion name to the shell command that decides it, e.g.
    `{"go_vet_clean": "go vet ./..."}`, or to `{hidden_tests_matching: s}`.
    `test_pass_rate` and those are read from one hidden-suite run, counted
    against `hidden_tests`, the tests the task declares.

    Returns {criterion: (score, details)}. A criterion with no configured
    command is omitted, so the caller excludes it rather than inventing a score.
    """
    results: dict[str, tuple[float, dict]] = {}
    automated = [name for name, cfg in scoring.items() if cfg.get("method") == "automated"]
    if not automated:
        return results

    from_suite = [n for n in automated if n == "test_pass_rate" or isinstance(checks.get(n), dict)]
    outcome: dict = {}
    statuses: dict[str, str] = {}
    if from_suite:
        outcome = sandbox.run_hidden_suite(suite_root / task_id, language)
        if "error" in outcome:
            logger.warning("Hidden suite for %s unavailable: %s", task_id, outcome["error"])
        else:
            statuses, problem = parse_report(outcome.get("report_format", ""), outcome.get("report"))
            if problem:
                logger.warning("Hidden suite for %s: %s", task_id, problem)
                outcome["report_problem"] = problem

    for name in automated:
        if name in from_suite:
            if "error" in outcome:
                continue
            check = checks.get(name)
            if isinstance(check, dict):
                score, details = all_passed(statuses, hidden_tests or [], str(check.get("hidden_tests_matching", "")))
            else:
                score, details = score_declared(statuses, hidden_tests or [])
            details["exit_code"] = outcome.get("exit_code")
            details["hidden_files"] = outcome.get("hidden_files", [])
            details["scoring_command"] = outcome.get("scoring_command", "")
            if "report_problem" in outcome:
                details["note"] = outcome["report_problem"]
            if details.get("not_passed") or "report_problem" in outcome:
                text = outcome.get("output", "")
                if outcome.get("report_format") == "go-json":
                    text = (go_output(outcome.get("report") or "") + text)[-4000:]
                details["output"] = text[-4000:]
            results[name] = (score, details)
            continue

        command = checks.get(name)
        if not isinstance(command, str) or not command:
            logger.warning("No command configured for automated criterion %s/%s", task_id, name)
            continue

        exec_result = sandbox.exec(command)
        output = exec_result.stdout or exec_result.stderr

        # A check that runs the test suite (`go test -race`) fails for two very
        # different reasons: the thing it checks for, or the tests failing. Only
        # the first is what the criterion measures. Without separating them, a
        # single unrelated test failure scores the race detector 0 and reads as
        # a data race.
        score = 1.0 if exec_result.exit_code == 0 else 0.0
        details = {
            "command": command,
            "exit_code": exec_result.exit_code,
            "output": output[:2000],
            "timed_out": exec_result.timed_out,
        }
        if exec_result.exit_code != 0:
            signals = DETECTOR_SIGNALS.get(name, ())
            if signals:
                hit = [sig for sig in signals if sig in output]
                details["detector_fired"] = bool(hit)
                details["matched"] = hit
                if not hit:
                    details["note"] = (
                        f"{name} command failed but its detector never fired; "
                        "scored as inconclusive rather than as a positive finding"
                    )
                    score = 0.0
        results[name] = (score, details)

    return results
