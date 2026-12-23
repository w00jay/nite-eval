"""Scoring configs that used to load and score silently are load errors (cut-over 1, A.8).

- A `tool_args_match` criterion with no `args_must_contain` anywhere scored 1.0
  for any calls: `agentic_mcp_hard_01` `correct_fix` was 1.0 on every stored row.
- An unknown method name was logged and dropped, so its weight vanished.
- D2: `correct_fix` now requires `auth_type: oauth2` on `refresh_credentials`.
"""

import json
from pathlib import Path

import pytest
import yaml

from nite_eval.scoring import score_tool_args_match
from nite_eval.task_loader import SCORING_METHODS, load_task, load_tasks

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
STORED = json.loads((ROOT / "tests" / "fixtures" / "epoch7" / "stored_20261219.json").read_text())

BASE = {
    "id": "t",
    "dimension": "agentic",
    "difficulty": "easy",
    "user_message": "do it",
    "tools": [{"type": "function", "function": {"name": "refresh_credentials"}}],
    "mock_responses": {"refresh_credentials": [{"match": {}, "response": {"content": {}}}]},
}


def _write(tmp_path: Path, **extra) -> Path:
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump({**BASE, **extra}))
    return path


def test_every_real_task_still_loads():
    assert len(load_tasks(TASKS)) == 17


def test_tool_args_match_without_requirements_is_a_load_error(tmp_path):
    path = _write(
        tmp_path,
        expected_tool_sequence=[{"name": "refresh_credentials", "args": {"auth_type": "oauth2"}}],
        scoring={"correct_fix": {"method": "tool_args_match", "weight": 1.0}},
    )
    with pytest.raises(ValueError, match="args_must_contain") as err:
        load_task(path)
    # A re-score of an older run loads that run's own tasks; the message says what to do.
    assert "--tasks-dir" in str(err.value)


def test_tool_args_match_with_a_requirement_loads(tmp_path):
    path = _write(
        tmp_path,
        expected_tool_sequence=[{"name": "refresh_credentials", "args_must_contain": {"auth_type": "oauth2"}}],
        scoring={"correct_fix": {"method": "tool_args_match", "weight": 1.0}},
    )
    assert load_task(path).id == "t"


def test_the_scorer_refuses_an_empty_requirement_list():
    with pytest.raises(ValueError):
        score_tool_args_match([{"name": "x", "arguments": {}}], [{"name": "x"}])


def test_unknown_scoring_method_is_a_load_error(tmp_path):
    path = _write(tmp_path, scoring={"quality": {"method": "judge_rubrc", "weight": 1.0}})
    with pytest.raises(ValueError, match="judge_rubrc"):
        load_task(path)


def test_a_criterion_without_a_method_is_a_load_error(tmp_path):
    path = _write(tmp_path, scoring={"quality": {"weight": 1.0}})
    with pytest.raises(ValueError, match="quality"):
        load_task(path)


def test_every_method_the_real_tasks_use_is_known():
    used = {cfg.get("method") for t in load_tasks(TASKS) for cfg in t.scoring.values()}
    assert used <= SCORING_METHODS


def _correct_fix(calls: list[dict]) -> float:
    task = load_task(TASKS / "agentic" / "agentic_mcp_hard_01.yaml")
    return score_tool_args_match(calls, task.expected_tool_sequence)


@pytest.mark.parametrize("model", sorted(STORED["agentic_mcp_hard_01_calls"]))
def test_d2_stored_oauth2_calls_score_one(model):
    """Stored: run-20261219-194400, all 8 models, each sent auth_type oauth2."""
    calls = STORED["agentic_mcp_hard_01_calls"][model]
    assert any(c["name"] == "refresh_credentials" for c in calls)
    assert _correct_fix(calls) == 1.0


def test_d2_constructed_api_key_only_scores_zero():
    """Constructed: no stored row sends only api_key (the one api_key call, mellum2.1
    on run-20261205-011438, came with oauth2 calls in the same task)."""
    calls = [
        {"name": "check_server_health", "arguments": {"server": "notion"}},
        {"name": "refresh_credentials", "arguments": {"server": "notion", "auth_type": "api_key"}},
        {"name": "call_mcp_tool", "arguments": {"server": "notion", "tool": "search"}},
    ]
    assert _correct_fix(calls) == 0.0


def test_d2_constructed_no_refresh_scores_zero():
    """Constructed: a restart instead of a credential refresh."""
    calls = [
        {"name": "check_server_health", "arguments": {"server": "notion"}},
        {"name": "restart_server", "arguments": {"server": "notion"}},
    ]
    assert _correct_fix(calls) == 0.0


def test_in_composite_defaults_true_and_reads_false(tmp_path):
    assert load_task(_write(tmp_path)).in_composite is True
    assert load_task(TASKS / "agentic" / "agentic_mcp_hard_01.yaml").in_composite is False
    others = [t.id for t in load_tasks(TASKS) if not t.in_composite]
    assert others == ["agentic_mcp_hard_01"]


def test_in_composite_must_be_a_boolean(tmp_path):
    with pytest.raises(ValueError, match="in_composite"):
        load_task(_write(tmp_path, in_composite="no"))
