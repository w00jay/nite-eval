"""Decide whether a finished run is fit to read.

A run used to exit 0 however it went. run-20261204-060611 lost its whole coding
dimension to a pruned sandbox image, every coding task scored 0.00, the report
printed the zeros as if they were measurements, and nothing outside the report
said anything had gone wrong. A model whose warm-up failed was skipped with one
console line and its tasks stayed pending, which reads the same as a model that
was never asked for.

This module turns those cases into a verdict the runner can act on: the
orchestrator exits non-zero for an unhealthy run, the report opens with the
reasons, and the scheduled runner's heartbeat reports a failure.

The checks only read what the run already stored. None of them changes a score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nite_eval.results_db import ResultsDB

# Methods whose score comes from a judge model. A failure there is stored as a
# score_details row with weight 0 and {"error": ...} in details_json.
JUDGE_METHODS = ("judge_rubric", "checklist")

# Task errors that say the harness, not the model, failed. Any one of them
# means some scores in the run are not measurements of the model.
INFRA_ERROR_MARKERS = (
    "sandbox_unavailable",
    "pull access denied",
    "unhandled exception",
)

# Exit code the orchestrator uses for a run that finished but is unhealthy.
# 2 is the budget cap and 130 an interrupt, so this keeps them apart.
UNHEALTHY_EXIT_CODE = 3


@dataclass(frozen=True)
class HealthThresholds:
    """Limits above which a run is flagged. Overridable under `health:` in the eval config."""

    # Share of attempted tasks (across all models) that ended with an error.
    max_failed_fraction: float = 0.25
    # Share of judge-scored criteria whose judge call failed.
    max_judge_error_rate: float = 0.05
    # Share of judge calls that failed or read a regex label (cut-over 1, change 6).
    max_failed_judgment_rate: float = 0.02

    @classmethod
    def from_config(cls, cfg: dict | None) -> HealthThresholds:
        section = (cfg or {}).get("health") or {}
        defaults = cls()
        return cls(
            max_failed_fraction=float(section.get("max_failed_fraction", defaults.max_failed_fraction)),
            max_judge_error_rate=float(section.get("max_judge_error_rate", defaults.max_judge_error_rate)),
            max_failed_judgment_rate=float(section.get("max_failed_judgment_rate", defaults.max_failed_judgment_rate)),
        )


@dataclass
class RunHealth:
    run_id: str
    problems: list[str] = field(default_factory=list)
    # Change 6's count: judge calls in the run, and failed judgments by kind.
    judge_calls: int = 0
    failed_judgments: dict[str, int] = field(default_factory=dict)

    @property
    def healthy(self) -> bool:
        return not self.problems


def assess_run_health(
    db: ResultsDB, run_id: str, thresholds: HealthThresholds | None = None, judge_samples: int = 3
) -> RunHealth:
    """Check a run for the failure modes that leave plausible-looking zeros behind.

    `judge_samples` is how many calls a judge_rubric row made (3 when averaged).
    """
    t = thresholds or HealthThresholds()
    health = RunHealth(run_id=run_id)
    conn = db._conn

    rows = conn.execute(
        "SELECT model_name, task_id, dimension, status, error FROM task_results WHERE run_id = ?",
        (run_id,),
    ).fetchall()
    if not rows:
        health.problems.append("no tasks were registered for this run")
        return health

    # 1. Tasks never attempted. A model skipped after a failed warm-up leaves
    #    every one of its tasks pending.
    never_ran: dict[str, int] = {}
    for model, _task, _dim, status, _err in rows:
        if status in ("pending", "running"):
            never_ran[model] = never_ran.get(model, 0) + 1
    for model, n in sorted(never_ran.items()):
        health.problems.append(f"{model}: {n} task(s) never finished (warm-up failure or run cut short)")

    # 2. A whole dimension failed for a model. That is almost always the harness
    #    (missing image, dead judge, broken fixture), not the model.
    by_model_dim: dict[tuple[str, str], list[str]] = {}
    for model, _task, dim, status, _err in rows:
        if status in ("completed", "failed"):
            by_model_dim.setdefault((model, dim), []).append(status)
    for (model, dim), statuses in sorted(by_model_dim.items()):
        if statuses and all(s == "failed" for s in statuses):
            health.problems.append(f"{model}: every {dim} task failed ({len(statuses)} of {len(statuses)})")

    # 3. Harness errors, counted by kind.
    infra: dict[str, int] = {}
    for _model, _task, _dim, status, err in rows:
        if status != "failed" or not err:
            continue
        lowered = err.lower()
        for marker in INFRA_ERROR_MARKERS:
            if marker in lowered:
                infra[marker] = infra.get(marker, 0) + 1
                break
    for marker, n in sorted(infra.items()):
        health.problems.append(f"{n} task(s) failed with a harness error: {marker}")

    # 4. Overall failure rate.
    attempted = [r for r in rows if r[3] in ("completed", "failed")]
    failed = [r for r in attempted if r[3] == "failed"]
    if attempted:
        frac = len(failed) / len(attempted)
        if frac > t.max_failed_fraction:
            health.problems.append(
                f"{len(failed)} of {len(attempted)} attempted tasks failed "
                f"({frac:.0%}, limit {t.max_failed_fraction:.0%})"
            )

    # 5. Judge failures. Each one drops a criterion from its task's average, so
    #    a high rate quietly turns the composite into a different measurement.
    placeholders = ",".join("?" for _ in JUDGE_METHODS)
    judge_rows = conn.execute(
        f"SELECT method, details_json FROM score_details WHERE run_id = ? AND method IN ({placeholders})",
        (run_id, *JUDGE_METHODS),
    ).fetchall()
    if judge_rows:
        errors = sum(1 for (_m, raw) in judge_rows if _has_error(raw))
        rate = errors / len(judge_rows)
        if rate > t.max_judge_error_rate:
            health.problems.append(
                f"{errors} of {len(judge_rows)} judge calls failed ({rate:.0%}, limit {t.max_judge_error_rate:.0%})"
            )

    # 6. Failed judgments by kind, over judge calls (change 6). Unlike 5 this sees a
    #    sample that failed among three, a truncated reply and a regex-label read.
    for method, raw in judge_rows:
        calls = judge_samples if method == "judge_rubric" else 1
        health.judge_calls += calls
        for kind, n in _row_failures(raw, calls).items():
            health.failed_judgments[kind] = health.failed_judgments.get(kind, 0) + n
    failed = sum(health.failed_judgments.values())
    if health.judge_calls and failed / health.judge_calls > t.max_failed_judgment_rate:
        health.problems.append(f"failed judgments: {_judgment_summary(health)}, limit {t.max_failed_judgment_rate:.0%}")

    return health


def _row_failures(details_json: str | None, calls: int) -> dict[str, int]:
    """A row's counted kinds. A failed row stored before change 6 has no record, so
    all its calls count, as `unrecorded`."""
    try:
        details = json.loads(details_json) if details_json else {}
    except (TypeError, ValueError):
        return {}
    if not isinstance(details, dict):
        return {}
    recorded = details.get("failed_judgments")
    if isinstance(recorded, dict):
        return {str(k): int(v) for k, v in recorded.items()}
    return {"unrecorded": calls} if details.get("error") else {}


def _judgment_summary(health: RunHealth) -> str:
    failed = sum(health.failed_judgments.values())
    kinds = ", ".join(f"{k} {n}" for k, n in sorted(health.failed_judgments.items()))
    share = failed / health.judge_calls if health.judge_calls else 0.0
    return f"{failed} of {health.judge_calls} judge calls ({share:.1%})" + (f": {kinds}" if kinds else "")


def render_health_section(health: RunHealth) -> list[str]:
    """Markdown lines for the top of the report."""
    counted = [f"Failed judgments: {_judgment_summary(health)}", ""] if health.judge_calls else []
    if health.healthy:
        return ["**Run health:** OK", "", *counted]
    lines = [
        "## Run health: UNHEALTHY",
        "",
        "Some scores below are not measurements of the models. Read them only after the causes are fixed.",
        "",
    ]
    lines.extend(f"- {p}" for p in health.problems)
    lines.append("")
    lines.extend(counted)
    return lines


def _has_error(details_json: str | None) -> bool:
    if not details_json:
        return False
    try:
        details = json.loads(details_json)
    except (TypeError, ValueError):
        return False
    return isinstance(details, dict) and bool(details.get("error"))
