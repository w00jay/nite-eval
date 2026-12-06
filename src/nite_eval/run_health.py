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

    @classmethod
    def from_config(cls, cfg: dict | None) -> HealthThresholds:
        section = (cfg or {}).get("health") or {}
        defaults = cls()
        return cls(
            max_failed_fraction=float(section.get("max_failed_fraction", defaults.max_failed_fraction)),
            max_judge_error_rate=float(section.get("max_judge_error_rate", defaults.max_judge_error_rate)),
        )


@dataclass
class RunHealth:
    run_id: str
    problems: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not self.problems


def assess_run_health(db: ResultsDB, run_id: str, thresholds: HealthThresholds | None = None) -> RunHealth:
    """Check a run for the failure modes that leave plausible-looking zeros behind."""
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
        f"SELECT details_json FROM score_details WHERE run_id = ? AND method IN ({placeholders})",
        (run_id, *JUDGE_METHODS),
    ).fetchall()
    if judge_rows:
        errors = sum(1 for (raw,) in judge_rows if _has_error(raw))
        rate = errors / len(judge_rows)
        if rate > t.max_judge_error_rate:
            health.problems.append(
                f"{errors} of {len(judge_rows)} judge calls failed ({rate:.0%}, limit {t.max_judge_error_rate:.0%})"
            )

    return health


def render_health_section(health: RunHealth) -> list[str]:
    """Markdown lines for the top of the report."""
    if health.healthy:
        return ["**Run health:** OK", ""]
    lines = [
        "## Run health: UNHEALTHY",
        "",
        "Some scores below are not measurements of the models. Read them only after the causes are fixed.",
        "",
    ]
    lines.extend(f"- {p}" for p in health.problems)
    lines.append("")
    return lines


def _has_error(details_json: str | None) -> bool:
    if not details_json:
        return False
    try:
        details = json.loads(details_json)
    except (TypeError, ValueError):
        return False
    return isinstance(details, dict) and bool(details.get("error"))
