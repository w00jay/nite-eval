"""Main evaluation orchestrator.

Runs the full pipeline: load tasks → for each model → run conversations →
score (deterministic + judge) → persist to SQLite → generate summary.
Supports checkpoint/resume — restarting picks up from the last incomplete task.

Usage:
    uv run python -m nite_eval.orchestrator
    uv run python -m nite_eval.orchestrator --models qwen3.8-27b
    uv run python -m nite_eval.orchestrator --dimension agentic --resume run-20260405
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from rich.console import Console
from rich.table import Table

from nite_eval.automated_scoring import run_automated_checks
from nite_eval.config_check import check_prompt_cache_off, check_referenced_files
from nite_eval.conversation_runner import ConversationResult, ModelBackend, run_conversation
from nite_eval.cost import BudgetExceededError, CostTracker, PriceBook
from nite_eval.evidence import build_code_evidence, build_tool_evidence
from nite_eval.gpu_check import GpuPlacementError, resolve_expected_uuids, verify_runtime_placement
from nite_eval.gpu_check import preflight as gpu_preflight
from nite_eval.judge import FLOW_JUDGE_DIMENSIONS, RoutedJudgeClient, build_judge
from nite_eval.judge_text import JUDGE_TEXT_DIMENSIONS, build_judge_text, turn_prose
from nite_eval.mock_tools import MockToolEnv, summarise_unmatched
from nite_eval.model_manager import check_health, warm_up_model
from nite_eval.non_answer import NON_ANSWER_PREFIX, classify_non_answer
from nite_eval.provenance import collect_provenance, provenance_drift
from nite_eval.providers import build_backend, is_local, model_id_for, native_tools_for
from nite_eval.report import save_report  # noqa: TC001
from nite_eval.results_db import ResultsDB
from nite_eval.rubrics import get_rubric
from nite_eval.run_health import UNHEALTHY_EXIT_CODE, HealthThresholds, assess_run_health
from nite_eval.sandbox import (
    ORPHAN_AGE_SECONDS,
    PROCESS_LABEL,
    SandboxError,
    SandboxSpec,
    SandboxToolEnv,
    build_command,
    docker_available,
    missing_images,
    reap_orphans,
    stale_images,
)
from nite_eval.scoring import (
    ScoreResult,
    aggregate_task_scores,
    compute_composite,
    score_checklist_with_judge,
    score_contains_check,
    score_distractor_avoidance,
    score_sequence_match,
    score_subset_match,
    score_tool_args_match,
    score_tool_ordering,
    score_with_judge,
)
from nite_eval.task_loader import TaskDefinition, load_tasks

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)
console = Console()

DEFAULT_CONFIG = "config/eval_config.yaml"

# Criteria that ask whether the response's facts match what the tools returned.
# These get the tool results appended to the judge prompt; every other criterion
# is about the response itself and does not need them.
EVIDENCE_DIMENSIONS = frozenset(
    {"no_hallucination", "data_accuracy", "data_threading", "constraint_handling", "contradiction_handling"}
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def generate_run_id() -> str:
    return datetime.now(UTC).strftime("run-%Y%m%d-%H%M%S")


def resolve_max_tokens(task_max_tokens: int | None, model_cfg: dict, eval_cfg: dict) -> int:
    """Resolve a generation budget as model > task > global.

    A model entry wins so it can *lower* a task's budget, not just raise it: a
    model that loops fills whatever coding gives it, and capping it there is a
    per-model fact, not a per-task one. Raising works the same way, which is
    what the frontier examples in `eval_config.yaml` use it for.

    Zero is treated as unset at every level, matching the `or` semantics the
    task-level read has always had.
    """
    return int(model_cfg.get("max_tokens") or task_max_tokens or eval_cfg.get("max_tokens") or 2048)


def score_task(
    task: TaskDefinition,
    conv: ConversationResult,
    judge: RoutedJudgeClient,
    judge_averaging: bool = True,
    automated_results: dict[str, tuple[float, dict]] | None = None,
    carried: dict[str, ScoreResult] | None = None,
) -> tuple[list[ScoreResult], float, float]:
    """Score a completed conversation against a task's scoring config.

    Returns (per-criterion ScoreResults, weighted total, excluded weight
    fraction). The third value is what makes the second interpretable: a task
    scored over 35% of its declared criteria is a narrower claim than the same
    number over all of them.

    `carried` maps a criterion name to a result scored earlier, which is used
    as it is instead of being scored again. The re-score command passes the
    stored rows it is not re-scoring, so a partial re-score still goes through
    this one aggregation.
    """
    scores: list[ScoreResult] = []

    # Collect tool calls for deterministic scoring
    actual_calls = []
    for turn in conv.turns:
        for tr in turn.tool_responses:
            actual_calls.append({"name": tr["name"], "arguments": tr.get("arguments", {})})

    # Ground truth for fact-checking criteria. The judge otherwise sees only the
    # prompt and the final answer, so "do the cited numbers match the data" was
    # unanswerable and the criterion fell through to a free 1.0.
    evidence = build_tool_evidence(conv, tools=task.tools)

    # The files the model wrote. Given to every judge_rubric criterion rather
    # than to a named subset: it is empty for a task that wrote nothing, so it
    # is self-limiting, and a hardcoded name list is what caused the defect this
    # fixes — EVIDENCE_DIMENSIONS silently excluded every coding criterion, so
    # code_quality and friends were scored from the closing prose alone. A new
    # criterion added to a task YAML would have been excluded the same way.
    code_evidence = build_code_evidence(conv, tools=task.tools)

    # What judges read: the final answer plus substantive text the model wrote
    # alongside earlier tool calls, fitted per criterion to the room that judge
    # leaves. Coding keeps `final_response` — its judges see the code itself.
    # Deterministic criteria (contains_check) still read `final_response`.
    judge_text = build_judge_text(conv) if task.dimension in JUDGE_TEXT_DIMENSIONS else None

    def judge_response(room: Callable[[], int]) -> str:
        if judge_text is None or not judge_text.earlier:
            return conv.final_response
        return judge_text.render(room())

    for dim_name, dim_cfg in task.scoring.items():
        method = dim_cfg.get("method", "")
        weight = dim_cfg.get("weight", 0.0)
        criteria = dim_cfg.get("criteria", "")

        if carried and dim_name in carried:
            scores.append(carried[dim_name])

        elif method == "judge_rubric":
            rubric = get_rubric(dim_name)
            dim_evidence = evidence if dim_name in EVIDENCE_DIMENSIONS else ""
            sr = score_with_judge(
                judge=judge,
                dimension=dim_name,
                rubric=rubric,
                task_description=task.user_message,
                model_response=judge_response(
                    partial(judge.response_room, dim_name, rubric, task.user_message, dim_evidence, code_evidence)
                ),
                use_averaging=judge_averaging,
                evidence=dim_evidence,
                code_evidence=code_evidence,
            )
            # score_with_judge sets weight=0.0 on JudgeError as an escape hatch.
            # Unconditionally assigning the task weight here overwrote it, so a
            # judge that failed to respond scored 0 at full weight — nine
            # historical criteria carry a 0.0 with no reasoning for this reason.
            # A failed judge is a missing measurement, not a bad answer.
            if sr.details.get("error"):
                logger.warning(
                    "Judge failed for %s/%s — excluded from weighting: %s",
                    task.id,
                    dim_name,
                    sr.details["error"],
                )
                sr.details["unscored"] = True
                sr.details["declared_weight"] = weight
            else:
                sr.weight = weight
            scores.append(sr)

        elif method == "sequence_match":
            raw = score_sequence_match(actual_calls, task.expected_tool_sequence)
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details={"criteria": criteria},
                )
            )

        elif method == "subset_match":
            raw = score_subset_match(actual_calls, task.expected_tools_called)
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details={"criteria": criteria},
                )
            )

        elif method == "checklist":
            criteria_list = criteria if isinstance(criteria, list) else [criteria]
            raw, details = score_checklist_with_judge(
                judge=judge,
                criteria=criteria_list,
                task_description=task.user_message,
                response_text=judge_response(judge.checklist_room),
            )
            sr = ScoreResult(
                dimension=dim_name,
                method=method,
                score=raw,
                weight=weight,
                details=details,
            )
            # A failed checklist judge is a missing measurement. Falling back to
            # substring matching would quietly restore the scoring this replaced.
            if details.get("error"):
                logger.warning("Checklist judge failed for %s/%s: %s", task.id, dim_name, details["error"])
                sr.weight = 0.0
                sr.details["unscored"] = True
                sr.details["declared_weight"] = weight
            scores.append(sr)

        elif method == "contains_check":
            criteria_list = criteria if isinstance(criteria, list) else [criteria]
            raw = score_contains_check(conv.final_response, criteria_list)
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details={"criteria": criteria_list},
                )
            )

        elif method == "tool_args_match":
            raw = score_tool_args_match(actual_calls, task.expected_tool_sequence)
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details={"criteria": criteria},
                )
            )

        elif method == "tool_absence":
            forbidden = criteria if isinstance(criteria, list) else task.distractor_tools
            raw = score_distractor_avoidance(actual_calls, forbidden)
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details={"forbidden": forbidden},
                )
            )

        elif method == "tool_ordering":
            raw = score_tool_ordering(actual_calls, task.expected_tool_ordering)
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details={"ordering": task.expected_tool_ordering},
                )
            )

        elif method == "automated" and (automated_results or {}).get(dim_name):
            raw, details = (automated_results or {})[dim_name]
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=raw,
                    weight=weight,
                    details=details,
                )
            )

        elif method in ("deterministic", "partial_match", "exact_match", "automated"):
            # No implementation exists for these. They used to be faked:
            # `deterministic` returned 1.0 whenever the conversation did not
            # error (free marks for not crashing), or re-ran the same
            # subset_match as the task's own tool_coverage dimension — the
            # identical measurement counted two or three times. `automated`
            # returned a hardcoded 0.0 at 40-70% of each coding task's weight.
            #
            # An unmeasurable criterion is excluded from the weighted average
            # rather than scored, so a task's number reflects only what was
            # actually measured. weight=0 removes it from aggregation.
            logger.warning(
                "Unscored criterion %s/%s (method=%s) — excluded from weighting",
                task.id,
                dim_name,
                method,
            )
            scores.append(
                ScoreResult(
                    dimension=dim_name,
                    method=method,
                    score=0.0,
                    weight=0.0,
                    details={
                        "unscored": True,
                        "declared_weight": weight,
                        "note": f"no implementation for method '{method}'",
                    },
                )
            )

        else:
            logger.warning("Unknown scoring method %s for %s/%s", method, task.id, dim_name)

    weighted = aggregate_task_scores(scores)

    declared = sum(cfg.get("weight", 0.0) for cfg in task.scoring.values())
    excluded = sum(sr.details.get("declared_weight", 0.0) for sr in scores if sr.details.get("unscored"))
    unscored_fraction = (excluded / declared) if declared else 0.0

    return scores, weighted, unscored_fraction


def save_scores(db: ResultsDB, run_id: str, model_name: str, task_id: str, scores: list[ScoreResult]) -> None:
    """One score_details row per criterion. Shared by a run and the re-score command."""
    for sr in scores:
        judge_model = None
        reasoning = None
        confidence = None
        if sr.method == "judge_rubric":
            judge_model = "flow-judge" if sr.dimension in FLOW_JUDGE_DIMENSIONS else "reward-anything"
            reasoning = sr.details.get("reasoning")
            confidence = sr.details.get("confidence")

        db.save_score(
            run_id=run_id,
            model_name=model_name,
            task_id=task_id,
            dimension=sr.dimension,
            method=sr.method,
            raw_score=sr.details.get("raw_score", sr.score),
            normalized=sr.score,
            weight=sr.weight,
            judge_model=judge_model,
            reasoning=reasoning,
            confidence=confidence,
            details=sr.details,
        )


def collect_tool_records(conv: ConversationResult) -> list[dict]:
    """Flatten a conversation's executed tool calls into tool_calls rows."""
    return [
        {
            "turn": turn.turn,
            "call_index": i,
            "tool_name": tr.get("name"),
            "arguments": tr.get("arguments"),
            "result": tr.get("result"),
        }
        for turn in conv.turns
        for i, tr in enumerate(turn.tool_responses)
    ]


def collect_turn_records(conv: ConversationResult) -> list[dict]:
    """One turn_texts row per turn: the prose (calls stripped, reasoning excluded)
    and whether the turn made a tool call."""
    return [
        {
            "turn": turn.turn,
            "content": turn_prose(turn),
            "made_tool_call": bool(turn.parsed.tool_calls),
            "from_reasoning": turn.from_reasoning,
        }
        for turn in conv.turns
    ]


def run_task(
    task: TaskDefinition,
    model_name: str,
    target_url: str,
    judge: RoutedJudgeClient,
    db: ResultsDB,
    run_id: str,
    eval_cfg: dict,
    system_suffix: str = "",
    chat_template_kwargs: dict | None = None,
    native_tools: bool = False,
    max_tokens: int | None = None,
    backend: ModelBackend | None = None,
    tracker: CostTracker | None = None,
    provider: str = "local",
    api_model_id: str = "",
) -> float:
    """Run a single task for a model and persist results. Returns weighted score."""
    db.mark_task_running(run_id, model_name, task.id)
    console.print(f"    [bold]{task.id}[/bold] ({task.difficulty})", end="")

    # A task that declares an `environment:` runs against a real container; the
    # rest keep their mocks. SandboxToolEnv exposes the same call() interface,
    # so run_conversation does not know the difference.
    sandbox: SandboxToolEnv | None = None
    spec = SandboxSpec.from_task_yaml(task.environment)
    if spec is not None:
        try:
            sandbox = SandboxToolEnv(spec)
            sandbox.start()
        except SandboxError as e:
            console.print(f" [red]sandbox unavailable: {e}[/red]")
            db.save_task_result(
                run_id=run_id,
                model_name=model_name,
                task_id=task.id,
                final_response="",
                total_turns=0,
                total_tool_calls=0,
                total_latency_ms=0,
                reached_max_turns=False,
                weighted_score=0.0,
                error=f"sandbox_unavailable: {e}",
                tools_declared=len(task.tools or []),
            )
            return 0.0

    tool_env = sandbox if sandbox is not None else MockToolEnv.from_task_yaml(task.mock_responses)

    # Run conversation
    conv = run_conversation(
        base_url=target_url,
        model_name=model_name,
        system_prompt=task.system_prompt,
        tools=task.tools,
        user_message=task.user_message,
        mock_env=tool_env,
        max_turns=task.max_turns,
        max_tool_calls=task.max_tool_calls,
        timeout_seconds=task.timeout_seconds,
        temperature=eval_cfg.get("temperature", 0.0),
        max_tokens=resolve_max_tokens(task.max_tokens, {"max_tokens": max_tokens}, eval_cfg),
        system_suffix=system_suffix,
        chat_template_kwargs=chat_template_kwargs,
        native_tools=native_tools,
        backend=backend,
    )

    # Price the generation even when the task failed — a task that errored
    # partway still spent whatever it spent.
    cost = 0.0
    if tracker is not None:
        cost = tracker.record(
            api_model_id or model_name,
            conv.total_prompt_tokens,
            conv.total_completion_tokens,
            provider,
        )
    provenance = {"provider": provider, "native_tools": native_tools, "cost_usd": cost}

    # Record tool calls before branching on the outcome. This used to sit after
    # the failure return, so a failed task's calls were counted in
    # total_tool_calls and never stored — and a task that fails in one run and
    # completes in the next is exactly the trace a determinism check needs.
    tool_records = collect_tool_records(conv)
    if tool_records:
        db.save_tool_calls(run_id, model_name, task.id, tool_records)
    # Per-turn prose, for the same reason: final_response alone could not show
    # that a judge had scored an 852-char coda instead of a 5572-char plan.
    turn_records = collect_turn_records(conv)
    if turn_records:
        db.save_turn_texts(run_id, model_name, task.id, turn_records)

    # A non-answer is a failure with a kind, not a completion to score (cut-over
    # 1): an empty answer, a final turn that is an unparsed tool call, or a
    # sandbox task that never called a tool. It then costs no judge calls.
    if not conv.error:
        kind = classify_non_answer(conv.final_response, conv.total_tool_calls, sandbox is not None)
        if kind:
            conv.error = f"{NON_ANSWER_PREFIX}{kind}"

    if conv.error:
        if sandbox is not None:
            sandbox.stop()
        console.print(f" [red]ERROR: {conv.error}[/red]")
        # Persist the last raw response. A failed task with an empty
        # final_response is undiagnosable after the fact — the offending text
        # is exactly what you need to tell a model bug from a harness bug.
        last_response = conv.turns[-1].response if conv.turns else ""
        db.save_task_result(
            run_id=run_id,
            model_name=model_name,
            task_id=task.id,
            final_response=last_response,
            total_turns=len(conv.turns),
            total_tool_calls=conv.total_tool_calls,
            total_latency_ms=conv.total_latency_ms,
            reached_max_turns=conv.reached_max_turns,
            weighted_score=0.0,
            error=conv.error,
            repaired_tool_calls=conv.repaired_tool_calls,
            unmatched_mock_calls=len(getattr(tool_env, "unmatched_calls", [])),
            unmatched_mock_samples=summarise_unmatched(getattr(tool_env, "unmatched_calls", [])),
            # 0 across a whole task means the server never reported a usage block,
            # not that the model generated nothing, so store NULL and let the
            # report say "unavailable" rather than print a fabricated 0 tok/s.
            completion_tokens=conv.total_completion_tokens or None,
            prompt_tokens=conv.total_prompt_tokens or None,
            predicted_ms=conv.total_predicted_ms or None,
            predicted_n=conv.total_predicted_n or None,
            tools_declared=len(task.tools or []),
            **provenance,
        )
        if tracker is not None:
            tracker.check()
        return 0.0

    # Score
    # Automated criteria are decided by running the code, after the conversation
    # ends so the hidden suite is never visible to the model.
    automated_results: dict[str, tuple[float, dict]] = {}
    if sandbox is not None:
        try:
            automated_results = run_automated_checks(
                sandbox=sandbox,
                task_id=task.id,
                scoring=task.scoring,
                suite_root=Path(eval_cfg.get("suite_root", "tasks/coding/suites")),
                language=task.environment.get("language", ""),
                checks=task.environment.get("checks", {}),
                hidden_tests=task.environment.get("hidden_tests", []),
            )
        except SandboxError as e:
            logger.warning("Automated checks failed for %s: %s", task.id, e)
        finally:
            sandbox.stop()

    scores, weighted, unscored_weight = score_task(
        task,
        conv,
        judge,
        judge_averaging=eval_cfg.get("judge_averaging", True),
        automated_results=automated_results,
    )

    save_scores(db, run_id, model_name, task.id, scores)

    # Save task result (checkpoint)
    db.save_task_result(
        run_id=run_id,
        model_name=model_name,
        task_id=task.id,
        final_response=conv.final_response,
        total_turns=len(conv.turns),
        total_tool_calls=conv.total_tool_calls,
        total_latency_ms=conv.total_latency_ms,
        reached_max_turns=conv.reached_max_turns,
        weighted_score=weighted,
        repaired_tool_calls=conv.repaired_tool_calls,
        unmatched_mock_calls=len(getattr(tool_env, "unmatched_calls", [])),
        unmatched_mock_samples=summarise_unmatched(getattr(tool_env, "unmatched_calls", [])),
        unscored_weight=unscored_weight,
        # 0 across a whole task means the server never reported a usage block,
        # not that the model generated nothing, so store NULL and let the
        # report say "unavailable" rather than print a fabricated 0 tok/s.
        completion_tokens=conv.total_completion_tokens or None,
        prompt_tokens=conv.total_prompt_tokens or None,
        predicted_ms=conv.total_predicted_ms or None,
        predicted_n=conv.total_predicted_n or None,
        # Zero tool calls only means something if tools were on offer; the
        # report cannot tell "chose not to" from "had none" without this.
        tools_declared=len(task.tools or []),
        **provenance,
    )

    turns_str = f"{len(conv.turns)}t/{conv.total_tool_calls}tc"
    repaired = f", {conv.repaired_tool_calls} repaired" if conv.repaired_tool_calls else ""
    unscored = f", {unscored_weight:.0%} unscored" if unscored_weight else ""
    spend = f", ${cost:.3f}" if cost else ""
    console.print(f" → {weighted:.2f} ({turns_str}, {conv.total_latency_ms:.0f}ms{repaired}{unscored}{spend})")
    if tracker is not None:
        tracker.check()
    return weighted


def print_results(
    db: ResultsDB,
    run_id: str,
    models: list[str],
    weights: dict[str, float],
    composite_excluded: set[str] | None = None,
) -> None:
    """Print a summary table of results."""
    console.print("\n[bold]═══ Evaluation Results ═══[/bold]\n")

    # Per-model table
    table = Table(show_header=True, border_style="cyan")
    table.add_column("Model", style="bold")
    table.add_column("Research", justify="right")
    table.add_column("Planning", justify="right")
    table.add_column("Coding", justify="right")
    table.add_column("Agentic", justify="right")
    table.add_column("Composite", justify="right", style="bold")
    table.add_column("Tasks", justify="right")

    for model in models:
        dim_avgs = db.get_dimension_averages(run_id, model, exclude_tasks=composite_excluded or ())
        composite = compute_composite(dim_avgs, weights) if dim_avgs else 0.0
        summary = db.get_run_summary(run_id).get(model, {})

        table.add_row(
            model,
            f"{dim_avgs.get('research', 0):.2f}",
            f"{dim_avgs.get('planning', 0):.2f}",
            f"{dim_avgs.get('coding', 0):.2f}",
            f"{dim_avgs.get('agentic', 0):.2f}",
            f"{composite:.2f}",
            f"{summary.get('completed', 0)}/{summary.get('total', 0)}",
        )

    console.print(table)


# Rough bytes-per-token ratio for English prompts. Only used for the pre-flight
# estimate; actual spend is always measured from the provider's usage numbers.
CHARS_PER_TOKEN = 4


def estimate_run_cost(model_cfgs: list[dict], eval_cfg: dict, price_book: PriceBook, args) -> None:
    """Print a rough pre-flight cost estimate without calling any provider.

    Deliberately pessimistic: it assumes every task runs to max_turns and fills
    max_tokens on every turn. Real runs usually finish earlier, so treat this as
    a ceiling for choosing --max-cost, not a forecast.
    """
    tasks = load_tasks(dimension=args.dimension, difficulty=args.difficulty)
    console.print("\n[bold]═══ Cost estimate (upper bound, no API calls made) ═══[/bold]\n")
    table = Table(show_header=True, border_style="cyan")
    table.add_column("Model")
    table.add_column("Provider")
    table.add_column("Input tok", justify="right")
    table.add_column("Output tok", justify="right")
    table.add_column("Est. cost", justify="right")

    total = 0.0
    unpriced: list[str] = []
    for cfg in model_cfgs:
        model_id = model_id_for(cfg)
        provider = cfg.get("provider", "local")
        in_tokens = 0
        out_tokens = 0
        for task in tasks:
            max_tokens = resolve_max_tokens(task.max_tokens, cfg, eval_cfg)
            prompt_tokens = (len(task.system_prompt) + len(task.user_message) + len(str(task.tools))) // CHARS_PER_TOKEN
            # Each turn resends the growing history: turn i carries the prompt
            # plus everything generated so far.
            for turn in range(1, task.max_turns + 1):
                in_tokens += prompt_tokens + (turn - 1) * max_tokens
                out_tokens += max_tokens

        cost = price_book.cost_usd(model_id, in_tokens, out_tokens, provider)
        if cost is None:
            unpriced.append(model_id)
            cost_str = "unpriced"
        else:
            total += cost
            cost_str = f"${cost:.2f}"
        table.add_row(cfg["name"], provider, f"{in_tokens:,}", f"{out_tokens:,}", cost_str)

    console.print(table)
    console.print(f"\nEstimated ceiling for priced models: [bold]${total:.2f}[/bold]")
    if unpriced:
        console.print(
            f"[yellow]No prices configured for: {', '.join(sorted(set(unpriced)))} — "
            "add them under `cost.prices` in the config to include them.[/yellow]"
        )


def print_spend(tracker: CostTracker) -> None:
    """Report measured API spend (local models contribute nothing)."""
    if not tracker.spent_usd and not tracker.unpriced_models:
        return
    console.print(f"\nAPI spend this run: [bold]${tracker.spent_usd:.2f}[/bold]")
    for model_id, spend in sorted(tracker.by_model.items(), key=lambda kv: -kv[1]):
        console.print(f"  {model_id}: ${spend:.2f}")
    if tracker.unpriced_models:
        console.print(
            "[yellow]Unpriced (excluded from the total and the cap): "
            f"{', '.join(sorted(tracker.unpriced_models))}[/yellow]"
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Suppress noisy loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Run nite-eval evaluation pipeline")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Eval config path")
    parser.add_argument("--models", nargs="+", help="Override models to evaluate")
    parser.add_argument("--dimension", help="Filter tasks to one dimension")
    parser.add_argument("--difficulty", help="Filter tasks by difficulty")
    parser.add_argument("--resume", help="Resume a previous run by ID")
    parser.add_argument("--skip-server-check", action="store_true", help="Skip server health checks")
    parser.add_argument("--dry-run", action="store_true", help="Print a cost estimate and exit without calling models")
    parser.add_argument("--max-cost", type=float, help="Abort the run once API spend reaches this many USD")
    parser.add_argument(
        "--skip-gpu-check",
        action="store_true",
        help="Skip GPU placement verification (target/judge pinned to the right GPUs)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    target_url = cfg["target"]["base_url"]
    judge_cfg = cfg["judge"]
    eval_cfg = cfg.get("evaluation", {})
    weights = cfg.get("scoring", {}).get("dimension_weights")
    results_dir = Path(cfg.get("results", {}).get("dir", "results/runs"))
    db_name = cfg.get("results", {}).get("db_name", "eval_results.db")

    models_cfg = cfg.get("models", [])
    by_name = {m["name"]: m for m in models_cfg}
    models = args.models or [m["name"] for m in models_cfg]
    unknown = [name for name in models if name not in by_name]
    if unknown:
        console.print(f"[red]Unknown model(s) in config: {', '.join(unknown)}[/red]")
        sys.exit(1)
    if not models:
        console.print("[red]No models configured[/red]")
        sys.exit(1)
    selected_cfgs = [by_name[name] for name in models]

    # Frontier models are reached through their own SDKs; local models keep the
    # runner's llama-server path, which is what a None backend selects.
    price_book = PriceBook(cfg.get("cost", {}).get("prices"))
    if args.dry_run:
        estimate_run_cost(selected_cfgs, eval_cfg, price_book, args)
        return

    cap = args.max_cost if args.max_cost is not None else cfg.get("cost", {}).get("max_usd")
    tracker = CostTracker(price_book=price_book, cap_usd=cap)
    if cap is not None:
        console.print(f"API budget cap: [bold]${cap:.2f}[/bold]")

    try:
        backend_by_model = {m["name"]: build_backend(m) for m in selected_cfgs}
    except (KeyError, ValueError) as e:
        console.print(f"[red]Model config error: {e}[/red]")
        sys.exit(1)
    provider_by_model: dict[str, str] = {m["name"]: str(m.get("provider", "local")) for m in selected_cfgs}
    api_model_by_model: dict[str, str] = {m["name"]: str(model_id_for(m)) for m in selected_cfgs}
    local_models = [m["name"] for m in selected_cfgs if is_local(m)]

    # Per-model system-prompt suffix (e.g. "/no_think" for Qwen3 models).
    # Applied to every task for that model via chat-template trigger.
    system_suffix_by_model: dict[str, str] = {m["name"]: m.get("system_suffix", "") for m in models_cfg}

    # Per-model chat-template kwargs, forwarded to llama-server and into the
    # Jinja template. Qwen3.8's template has no `/no_think` branch — its only
    # thinking switch is `{"enable_thinking": false}`.
    template_kwargs_by_model: dict[str, dict] = {m["name"]: m.get("chat_template_kwargs") or {} for m in models_cfg}
    # Opt-in per model: send tool schemas in the request and read the server's
    # structured tool_calls, instead of pasting definitions into the prompt and
    # parsing the reply out of text. Ornith's documented usage is the native
    # path and it returns clean calls there; asked to hand-write JSON in prose
    # it emitted four distinct malformation classes across three runs.
    # API models default to their provider's native tool API; local models
    # default to Hermes tags, unchanged. Setting `native_tools: false` on an API
    # model runs it the local way, which is how the format's own contribution to
    # a score gap gets measured instead of assumed.
    native_tools_by_model: dict[str, bool] = {m["name"]: native_tools_for(m) for m in models_cfg}

    # Per-model generation budget, overriding the task's and the global one.
    # Lowering is the point as often as raising: a model that loops fills
    # whatever coding hands it, and a bigger budget only buys a longer loop.
    max_tokens_by_model: dict[str, int | None] = {m["name"]: m.get("max_tokens") for m in models_cfg}

    # Check servers
    if not args.skip_server_check:
        console.print("Checking servers...")
        if local_models and not check_health(target_url):
            console.print(f"[red]Target server not responding at {target_url}[/red]")
            sys.exit(1)
        judge_base = judge_cfg["base_url"].replace("/v1", "")
        if not check_health(judge_base):
            console.print(f"[red]Judge server not responding at {judge_base}[/red]")
            sys.exit(1)
        console.print("[green]Servers OK[/green]")

    # Verify GPU placement. A judge sharing a GPU with the model under
    # evaluation contends for VRAM and pushes the target's layers to host
    # memory — the run still completes and still writes scores, but the
    # latency numbers are meaningless. Fail loudly instead.
    if not args.skip_gpu_check and local_models:
        console.print("Checking GPU placement...")
        swap_cfg = Path(cfg.get("target", {}).get("llama_swap_config", "config/llama_swap_config.yaml"))

        # llama-swap only resolves a model's command line when it swaps that
        # model in, so a moved GGUF or a rebuilt fork checkout surfaces
        # mid-sweep as a load failure, after earlier models have been scored.
        # Only the models this run will actually touch are checked.
        missing = check_referenced_files(swap_cfg, model_names=set(local_models))
        if missing:
            console.print("[red]Files named in the llama-swap config are missing:[/red]")
            for m in missing:
                console.print(f"  [red]- {m}[/red]")
            sys.exit(1)

        # Scoring epoch 4 assumes llama-server's prompt cache is off on every
        # target: with it on, an answer depended on the tasks run before it.
        # The flag lives in the gitignored swap config, so check it here.
        cached = check_prompt_cache_off(swap_cfg, model_names=set(local_models))
        if cached:
            console.print("[red]Prompt caching is on for a target (scoring epoch 4 needs it off):[/red]")
            for m in cached:
                console.print(f"  [red]- {m}[/red]")
            sys.exit(1)

        try:
            _, gpu_warnings = gpu_preflight(swap_cfg, strict=True)
        except GpuPlacementError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
        for w in gpu_warnings:
            console.print(f"  [yellow]warning: {w}[/yellow]")
        console.print("[green]GPU placement OK[/green]")

    # Clear sandboxes left by an interrupted previous run. A process killed
    # mid-task never runs stop(), and the container then idles holding memory.
    # By age, because another run on this host may be mid-task right now.
    have_docker = docker_available()
    if have_docker:
        orphans = reap_orphans(older_than_seconds=ORPHAN_AGE_SECONDS)
        if orphans:
            console.print(f"[yellow]Reaped {len(orphans)} orphaned sandbox container(s)[/yellow]")

    # Load tasks
    tasks = load_tasks(dimension=args.dimension, difficulty=args.difficulty)
    if not tasks:
        console.print("[red]No tasks found[/red]")
        sys.exit(1)

    # A missing sandbox image does not stop a run: every coding task fails on
    # its own with "pull access denied" and scores 0.00, after the model under
    # evaluation has already been loaded. Fail before that instead. Only when a
    # daemon is reachable — without one, the k8s CronJob's documented behaviour
    # stands and coding records sandbox_unavailable per task.
    sandbox_images = {t.environment["image"] for t in tasks if t.environment.get("image")}
    if have_docker and sandbox_images:
        absent = missing_images(sandbox_images)
        if absent:
            console.print("[red]Sandbox images for coding tasks are missing:[/red]")
            for image in absent:
                console.print(f"  [red]- {image}[/red]  build with: {build_command(image)}")
            sys.exit(1)
        # Present but not built from the checkout's Dockerfile (an old build
        # from an unpinned base, or a Dockerfile edited since). It still runs,
        # so warn; run_nightly.sh rebuilds these before the orchestrator starts.
        for image, reason in stale_images(sandbox_images):
            console.print(f"  [yellow]warning: {image}: {reason}; rebuild with: {build_command(image)}[/yellow]")

    console.print(f"Loaded {len(tasks)} tasks across {len({t.dimension for t in tasks})} dimensions")

    # Set up run
    run_id = args.resume or generate_run_id()
    results_dir.mkdir(parents=True, exist_ok=True)
    db = ResultsDB(results_dir / db_name)

    # What produced this run, beyond the config: harness commit, server builds,
    # GGUF fingerprints, judge builds, sandbox image IDs. Best effort; a probe
    # that fails records its error and never stops the run.
    provenance = collect_provenance(
        repo_dir=Path.cwd(),
        swap_config=Path(cfg.get("target", {}).get("llama_swap_config", "config/llama_swap_config.yaml")),
        local_models=list(local_models),
        judge_cfg=judge_cfg,
        sandbox_images=sandbox_images if have_docker else None,
    )
    harness = provenance.get("harness") or {}
    if harness.get("dirty"):
        console.print(
            "[yellow]warning: tracked files are modified, so the recorded commit is not the code that ran[/yellow]"
        )

    if not args.resume:
        db.create_run(run_id, models, cfg, provenance=provenance)
        db.register_tasks(
            run_id,
            models,
            [(t.id, t.dimension, t.difficulty) for t in tasks],
        )
        console.print(f"Created run [bold]{run_id}[/bold] — {len(models)} models × {len(tasks)} tasks")
    else:
        status = db.get_run_status(run_id)
        if not status:
            console.print(f"[red]Run {run_id} not found in database[/red]")
            sys.exit(1)
        console.print(f"Resuming run [bold]{run_id}[/bold] (status: {status})")
        # A resumed run mixes tasks scored before and after the resume. If
        # anything that produced them changed in between, say so; the stored
        # provenance stays the original one.
        stored, _ = db.get_run_provenance(run_id)
        for change in provenance_drift(stored, provenance):
            console.print(f"[yellow]warning: since this run started: {change}[/yellow]")

    # Initialize judge (local by default; judge.frontier routes dimensions to an API model)
    judge = build_judge(judge_cfg, tracker)
    health_thresholds = HealthThresholds.from_config(cfg)
    unhealthy = False

    try:
        for model in models:
            provider = provider_by_model.get(model, "local")
            fmt = "native" if native_tools_by_model.get(model) else "hermes"
            console.print(
                f"\n[bold cyan]═══ {model} ═══[/bold cyan] "
                f"[dim]({provider}/{fmt}, {api_model_by_model.get(model, model)})[/dim]"
            )

            # Warm up model via llama-swap. API providers have nothing to load.
            if model in local_models and eval_cfg.get("warm_up", True):
                console.print(f"  Warming up {model}...")
                if not warm_up_model(target_url, model, timeout=120.0):
                    # Its tasks stay pending and the run health check reports
                    # them, so a skipped model no longer passes for a clean run.
                    console.print(f"  [red]Failed to warm up {model}, skipping (run will be marked unhealthy)[/red]")
                    continue

                # Re-verify placement now that the model is actually resident.
                # llama-swap loads on first request, so the startup check ran
                # while the target GPU was empty and could only validate config,
                # never where this model really landed.
                if not args.skip_gpu_check:
                    try:
                        target_uuid, judge_uuid = resolve_expected_uuids()
                        gpu_errors, _ = verify_runtime_placement(target_uuid, judge_uuid)
                    except GpuPlacementError as e:
                        console.print(f"  [red]{e}[/red]")
                        sys.exit(1)
                    if gpu_errors:
                        console.print(f"  [red]GPU placement wrong after loading {model}:[/red]")
                        for err in gpu_errors:
                            console.print(f"    [red]- {err}[/red]")
                        sys.exit(1)

            # Get pending tasks for resume support
            pending = db.get_pending_tasks(run_id, model)
            pending_ids = {p.task_id for p in pending}

            if not pending_ids:
                console.print("  All tasks complete, skipping")
                continue

            console.print(f"  {len(pending_ids)} tasks to run")

            for task in tasks:
                if task.id not in pending_ids:
                    continue
                try:
                    run_task(
                        task,
                        model,
                        target_url,
                        judge,
                        db,
                        run_id,
                        eval_cfg,
                        system_suffix=system_suffix_by_model.get(model, ""),
                        chat_template_kwargs=template_kwargs_by_model.get(model) or None,
                        native_tools=native_tools_by_model.get(model, False),
                        max_tokens=max_tokens_by_model.get(model),
                        backend=backend_by_model.get(model),
                        tracker=tracker,
                        provider=provider_by_model.get(model, "local"),
                        api_model_id=api_model_by_model.get(model) or str(model),
                    )
                except BudgetExceededError:
                    raise
                except Exception:
                    logger.exception("Task %s failed for %s", task.id, model)
                    db.save_task_result(
                        run_id=run_id,
                        model_name=model,
                        task_id=task.id,
                        final_response="",
                        total_turns=0,
                        total_tool_calls=0,
                        total_latency_ms=0,
                        reached_max_turns=False,
                        weighted_score=0.0,
                        error="unhandled exception",
                        tools_declared=len(task.tools or []),
                    )

        db.finish_run(run_id, total_cost_usd=tracker.spent_usd)
        shown_only = {t.id for t in tasks if not t.in_composite}
        print_results(db, run_id, models, weights, shown_only)
        print_spend(tracker)

        # Generate Markdown report
        report_path = save_report(
            db,
            run_id,
            results_dir,
            weights,
            mdd=float(cfg.get("scoring", {}).get("min_detectable_difference", 0.05)),
            dimension_mdd={
                str(k): float(v)
                for k, v in (cfg.get("scoring", {}).get("dimension_min_detectable_difference") or {}).items()
            },
            judge_samples=3 if eval_cfg.get("judge_averaging", True) else 1,
            health_thresholds=health_thresholds,
            canaries={t.id: t.canaries for t in tasks if t.canaries},
            composite_excluded=shown_only,
        )
        console.print(f"\nReport saved to [bold]{report_path}[/bold]")

        # A run that finished is not the same as a run worth reading. Exit
        # non-zero so an unattended runner's heartbeat reports a failure.
        health = assess_run_health(
            db, run_id, health_thresholds, judge_samples=3 if eval_cfg.get("judge_averaging", True) else 1
        )
        if not health.healthy:
            console.print("\n[red bold]Run is UNHEALTHY:[/red bold]")
            for problem in health.problems:
                console.print(f"  [red]- {problem}[/red]")
            unhealthy = True

    except BudgetExceededError as e:
        console.print(f"\n[red]Budget cap reached: {e}[/red]")
        console.print(f"[yellow]Progress saved — resume with --resume {run_id} (raise --max-cost first)[/yellow]")
        db.finish_run(run_id, status="budget_exceeded", total_cost_usd=tracker.spent_usd)
        print_spend(tracker)
        sys.exit(2)
    except KeyboardInterrupt:
        console.print(f"\n[yellow]Interrupted — progress saved, resume with --resume {run_id}[/yellow]")
        db.finish_run(run_id, status="interrupted", total_cost_usd=tracker.spent_usd)
        print_spend(tracker)
        sys.exit(130)
    finally:
        judge.close()
        for backend in backend_by_model.values():
            if backend is not None:
                backend.close()
        db.close()
        # A run that ends mid-task — Ctrl-C, an unhandled error, a killed
        # process — leaves its sandbox container running. Reaping only at
        # startup meant one could idle for hours holding memory. Only this
        # process's own: another run's sandboxes are not ours to remove.
        if docker_available():
            with contextlib.suppress(Exception):
                leftover = reap_orphans(label=PROCESS_LABEL)
                if leftover:
                    console.print(f"[yellow]Cleaned up {len(leftover)} sandbox container(s)[/yellow]")

    if unhealthy:
        sys.exit(UNHEALTHY_EXIT_CODE)


if __name__ == "__main__":
    main()
