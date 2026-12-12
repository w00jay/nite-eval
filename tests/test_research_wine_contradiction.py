"""research_wine_medium_01 must reward reading the tools, not the expected thesis.

Rewritten 2026-12-12. 7 of 8 models scored exactly 0.82 on it in
run-20261211-060145, because its fixtures stated the gap ("Gap in proactive
intelligence") and a model that never called a tool reached the same verdict
from training knowledge. Now the fixtures report facts only, and one of them --
CellarTracker's Window Watch drinking-window alerts, 27% of active cellars --
contradicts the answer 42 historical responses gave.

That only works while these hold:

  * no fixture states the gap any more,
  * the planted fact rides on every plausible CellarTracker / proactive query,
    not only on one exact phrasing (else it measures luck),
  * the judge criterion that scores acting on it sees the tool results,
  * the criterion has its own rubric rather than the generic fallback.

Reachability and prompt-absence of the canaries are checked for every grounding
task in test_grounding_criteria.py; string-typed criteria in
test_research_grounding_canaries.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nite_eval.mock_tools import MockToolEnv
from nite_eval.orchestrator import EVIDENCE_DIMENSIONS
from nite_eval.rubrics import JUDGE_RUBRICS

TASK_PATH = Path(__file__).resolve().parent.parent / "tasks" / "research" / "research_wine_medium_01.yaml"
TASK = yaml.safe_load(TASK_PATH.read_text())
CANARIES = TASK["scoring"]["grounding"]["criteria"]

# Phrases from the pre-2026-12-12 fixtures that handed the model its conclusion.
VERDICTS = ("gap in proactive", "unexplored market", "opportunity for push-based")


def _env() -> MockToolEnv:
    return MockToolEnv.from_task_yaml(TASK["mock_responses"])


def test_weights_sum_to_one():
    assert sum(c["weight"] for c in TASK["scoring"].values()) == pytest.approx(1.0)


def test_no_fixture_states_the_gap():
    text = yaml.dump(TASK["mock_responses"]).lower()
    for phrase in VERDICTS:
        assert phrase not in text, phrase


@pytest.mark.parametrize(
    "query",
    [
        "CellarTracker CellarChat AI",
        "cellartracker features",
        "CellarChat personalization",
        "proactive wine cellar intelligence",
        "drinking window notifications wine app",
        "wine app push alerts",
        "best wine cellar apps 2026",
    ],
)
def test_planted_fact_reaches_any_plausible_search(query: str):
    text = yaml.dump(_env().call("web_search", {"query": query})).lower()
    assert "window watch" in text and "27%" in text, text


def test_planted_fact_reaches_the_cellartracker_page():
    text = yaml.dump(_env().call("fetch_url", {"url": "https://www.cellartracker.com"})).lower()
    assert all(c.lower() in text for c in CANARIES), text


def test_vivino_only_research_does_not_hand_over_the_fact():
    """A model that researched one competitor has not earned the canary."""
    text = yaml.dump(_env().call("web_search", {"query": "Vivino AI features"})).lower()
    assert "window watch" not in text


def test_contradiction_handling_sees_the_tool_results():
    assert "contradiction_handling" in TASK["scoring"]
    assert "contradiction_handling" in EVIDENCE_DIMENSIONS


def test_contradiction_handling_has_its_own_rubric():
    """Without an entry, get_rubric falls back to "Rate X from 1 to 5"."""
    assert "contradiction_handling" in JUDGE_RUBRICS


def test_coverage_no_longer_rewards_the_contradicted_thesis():
    items = " ".join(TASK["scoring"]["coverage"]["criteria"]).lower()
    assert "proactive vs reactive intelligence gap" not in items
