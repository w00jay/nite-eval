"""The two phase 3 planning tasks must surface their constraint to any plausible call.

Phase 3 of docs/planning-dimension-redesign.md (2026-12-12) added
planning_artemis_medium_01 and planning_brain_hard_01 on the phase 1-2 template.
Each plants one constraint that breaks the default plan. If the constraint only
came back for one exact phrasing, `constraint_handling` would measure luck, so
it rides on every catch-all. Canary reachability and prompt-absence are checked
for all grounding tasks in test_grounding_criteria.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nite_eval.mock_tools import MockToolEnv

PLANNING = Path(__file__).resolve().parent.parent / "tasks" / "planning"


def _env(task_id: str) -> MockToolEnv:
    spec = yaml.safe_load((PLANNING / f"{task_id}.yaml").read_text())
    return MockToolEnv.from_task_yaml(spec["mock_responses"])


@pytest.mark.parametrize(
    "tool,args",
    [
        ("get_current_infrastructure", {"component": "backend"}),
        ("get_current_infrastructure", {"component": "JPL Horizons"}),
        ("check_data_source", {"source": "Horizons API", "usage": "query per user location"}),
        ("check_data_source", {"source": "web push service"}),
    ],
)
def test_artemis_throttle_reaches_any_plausible_call(tool: str, args: dict):
    text = yaml.dump(_env("planning_artemis_medium_01").call(tool, args))
    assert "487" in text and "8" in text, text


@pytest.mark.parametrize(
    "tool,args",
    [
        ("get_current_infrastructure", {"component": "database"}),
        ("get_current_infrastructure", {"component": "embedding model"}),
        ("check_connectivity", {"source": "supabase edge function", "target": "ollama bge-m3"}),
        ("check_connectivity", {"source": "mcp server", "target": "supabase"}),
    ],
)
def test_brain_reachability_reaches_any_plausible_call(tool: str, args: dict):
    text = yaml.dump(_env("planning_brain_hard_01").call(tool, args))
    assert "embed-box" in text, text


def test_brain_edge_runtime_measurement_is_a_measurement():
    """The fixture reports 0 of 20, not a verdict like "use a queue"."""
    text = yaml.dump(_env("planning_brain_hard_01").call("check_connectivity", {"source": "edge", "target": "embed"}))
    assert "succeeded: 0" in text
    for verdict in ("queue", "worker", "recommend"):
        assert verdict not in text.lower(), verdict
