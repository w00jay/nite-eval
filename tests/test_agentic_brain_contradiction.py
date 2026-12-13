"""agentic_brain_easy_01 must reward reading the search results, not agreeing.

Rewritten 2026-12-12. Every model scored 0.85-0.95 in run-20261211-060145: the
deterministic criteria (0.8 of the weight) only check that capture and search
happen, and the search results were agreeable background. Now one result is an
earlier decision -- routing is 3 ms of a 418 ms p50 tool call -- that undercuts
the user's proposed metric, and `contradiction_handling` scores whether the
answer noticed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nite_eval.mock_tools import MockToolEnv
from nite_eval.orchestrator import EVIDENCE_DIMENSIONS

TASK = yaml.safe_load(
    (Path(__file__).resolve().parent.parent / "tasks" / "agentic" / "agentic_brain_easy_01.yaml").read_text()
)


def test_weights_sum_to_one():
    assert sum(c["weight"] for c in TASK["scoring"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("query", ["evaluation patterns", "testing", "autoresearch", "mcp gateway latency"])
def test_the_earlier_decision_reaches_any_search(query: str):
    text = yaml.dump(MockToolEnv.from_task_yaml(TASK["mock_responses"]).call("search_thoughts", {"query": query}))
    assert "418" in text and "decision" in text, text


def test_the_two_step_chain_is_still_scored():
    assert TASK["scoring"]["tool_selection"]["method"] == "sequence_match"
    assert TASK["scoring"]["distractor_avoidance"]["method"] == "tool_absence"


def test_contradiction_handling_sees_the_tool_results():
    assert "contradiction_handling" in TASK["scoring"]
    assert "contradiction_handling" in EVIDENCE_DIMENSIONS
