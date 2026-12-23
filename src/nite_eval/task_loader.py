"""Load task definitions from tasks/ directory.

Tasks are YAML files organized by dimension: tasks/{dimension}/{task_id}.yaml
Each task is a self-contained definition with tools, mock responses, scoring, etc.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_TASKS_DIR = Path("tasks")

# Every method orchestrator.score_task dispatches on. A name outside this set
# used to be logged and dropped at scoring time, so its weight vanished from the
# task without anything failing (cut-over 1, A.8). It is now a load error.
SCORING_METHODS = frozenset(
    {
        "judge_rubric",
        "checklist",
        "contains_check",
        "sequence_match",
        "subset_match",
        "tool_args_match",
        "tool_absence",
        "tool_ordering",
        "automated",
        # No implementation; scored as excluded weight, never as a number.
        "deterministic",
        "partial_match",
        "exact_match",
    }
)


@dataclass
class TaskDefinition:
    """A single evaluation task loaded from YAML."""

    id: str
    dimension: str
    difficulty: str
    description: str
    system_prompt: str
    tools: list[dict[str, Any]]
    user_message: str
    scoring: dict[str, Any]
    max_turns: int = 8
    max_tool_calls: int = 20
    timeout_seconds: int = 90
    # Per-task generation budget. None falls back to evaluation.max_tokens.
    # Coding tasks need far more than the global default: the model writes
    # whole source files inside a JSON string in a tool call, and running out
    # mid-string truncates the call so it never parses.
    max_tokens: int | None = None
    source_project: str = ""
    mock_responses: dict[str, Any] = field(default_factory=dict)
    test_suite: dict[str, Any] = field(default_factory=dict)
    expected_tool_sequence: list[dict[str, Any]] = field(default_factory=list)
    expected_tools_called: list[str] = field(default_factory=list)
    expected_tool_sequence_flexible: bool = False
    # Tools the model should NOT call, for `tool_absence` scoring.
    distractor_tools: list[str] = field(default_factory=list)
    # [before, after] pairs for `tool_ordering` scoring.
    expected_tool_ordering: list[list[str]] = field(default_factory=list)
    # Real execution environment. When present the task runs against a
    # container instead of mocks, and `automated` criteria become measurable.
    environment: dict[str, Any] = field(default_factory=dict)
    # Facts the fixture author invented, so citing one proves retrieval. Feeds
    # the report-only grounding flag (grounding.py), never a score.
    canaries: list[str] = field(default_factory=list)
    # False keeps the task in the run and the report but out of its dimension's
    # mean, and so out of the composite (agentic_mcp_hard_01 from cut-over 1).
    in_composite: bool = True

    @property
    def judge_dimensions(self) -> list[str]:
        """Return scoring dimensions that use judge_rubric method."""
        return [name for name, cfg in self.scoring.items() if cfg.get("method") == "judge_rubric"]

    @property
    def deterministic_dimensions(self) -> list[str]:
        """Return scoring dimensions that use deterministic methods."""
        return [
            name
            for name, cfg in self.scoring.items()
            if cfg.get("method")
            in (
                "deterministic",
                "sequence_match",
                "subset_match",
                "checklist",
                "contains_check",
                "exact_match",
                "partial_match",
                "automated",
                "tool_args_match",
                "tool_absence",
                "tool_ordering",
            )
        ]


def _canaries(data: dict[str, Any], path: Path) -> list[str]:
    """A task's canaries: its `contains_check` grounding criteria, or a top-level list.

    Both at once is an error rather than a merge, so there is one list to keep
    in step with the fixtures. A non-string canary is an error too: a bare
    0.847 parses as a float and matching calls .lower() on it.
    """
    declared = data.get("canaries")
    grounding = (data.get("scoring") or {}).get("grounding") or {}
    scored = None
    if grounding.get("method") == "contains_check":
        criteria = grounding.get("criteria")
        scored = criteria if isinstance(criteria, list) else [criteria]
    if declared is not None and scored is not None:
        raise ValueError(f"{path}: declares both top-level canaries and a contains_check grounding criterion; keep one")
    canaries = declared if declared is not None else (scored or [])
    if not isinstance(canaries, list) or not all(isinstance(c, str) and c for c in canaries):
        raise ValueError(f"{path}: canaries must be a list of non-empty strings, quote numbers: {canaries!r}")
    return canaries


def _validate_scoring(data: dict[str, Any], path: Path) -> None:
    """Refuse a scoring config that would load and then score silently."""
    scoring = data.get("scoring") or {}
    for name, cfg in scoring.items():
        method = (cfg or {}).get("method")
        if method not in SCORING_METHODS:
            raise ValueError(f"{path}: criterion {name!r} has unknown scoring method {method!r}")
    uses_args = any((cfg or {}).get("method") == "tool_args_match" for cfg in scoring.values())
    if uses_args and not any(entry.get("args_must_contain") for entry in data.get("expected_tool_sequence") or []):
        raise ValueError(
            f"{path}: a tool_args_match criterion needs args_must_contain on at least one "
            "expected_tool_sequence entry; with none it scores 1.0 for any calls. A re-score "
            "of a run recorded before scoring epoch 7 loads that run's own tasks: pass "
            "--tasks-dir with the current tasks."
        )
    environment = data.get("environment") or {}
    if environment.get("image") and (scoring.get("test_pass_rate") or {}).get("method") == "automated":
        declared = environment.get("hidden_tests")
        if not isinstance(declared, list) or not declared or not all(isinstance(t, str) and t for t in declared):
            raise ValueError(
                f"{path}: test_pass_rate is counted against environment.hidden_tests, "
                "a non-empty list of the hidden suite's test names"
            )
    if not isinstance(data.get("in_composite", True), bool):
        raise ValueError(f"{path}: in_composite must be true or false: {data['in_composite']!r}")


def load_task(path: Path) -> TaskDefinition:
    """Load a single task from a YAML file."""
    with open(path) as f:
        data = yaml.safe_load(f)
    _validate_scoring(data, path)

    return TaskDefinition(
        id=data["id"],
        dimension=data["dimension"],
        difficulty=data["difficulty"],
        description=data.get("description", ""),
        system_prompt=data.get("system_prompt", ""),
        tools=data.get("tools", []),
        user_message=data["user_message"],
        scoring=data.get("scoring", {}),
        max_turns=data.get("max_turns", 8),
        max_tool_calls=data.get("max_tool_calls", 20),
        timeout_seconds=data.get("timeout_seconds", 90),
        max_tokens=data.get("max_tokens"),
        source_project=data.get("source_project", ""),
        mock_responses=data.get("mock_responses", {}),
        test_suite=data.get("test_suite", {}),
        expected_tool_sequence=data.get("expected_tool_sequence", []),
        expected_tools_called=data.get("expected_tools_called", []),
        expected_tool_sequence_flexible=data.get("expected_tool_sequence_flexible", False),
        distractor_tools=data.get("distractor_tools", []),
        expected_tool_ordering=data.get("expected_tool_ordering", []),
        environment=data.get("environment", {}),
        canaries=_canaries(data, path),
        in_composite=data.get("in_composite", True),
    )


def load_tasks(
    tasks_dir: Path = DEFAULT_TASKS_DIR,
    dimension: str | None = None,
    difficulty: str | None = None,
) -> list[TaskDefinition]:
    """Load all tasks, optionally filtered by dimension and/or difficulty."""
    if not tasks_dir.exists():
        logger.warning("Tasks directory not found: %s", tasks_dir)
        return []

    tasks: list[TaskDefinition] = []
    for path in sorted(tasks_dir.rglob("*.yaml")):
        task = load_task(path)
        if dimension and task.dimension != dimension:
            continue
        if difficulty and task.difficulty != difficulty:
            continue
        tasks.append(task)

    logger.info("Loaded %d tasks from %s", len(tasks), tasks_dir)
    return tasks
