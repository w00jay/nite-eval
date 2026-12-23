"""Prompt, suite and fixture repairs to the legacy tasks (cut-over 1, A.8 D3 to D7).

The container fixtures behind D3 and D4 are in test_hidden_suite_fixtures.py.
"""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from nite_eval.mock_tools import MockToolEnv
from nite_eval.task_loader import load_task, load_tasks

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
SUITES = TASKS / "coding" / "suites"
STORED = json.loads((ROOT / "tests" / "fixtures" / "epoch7" / "stored_20261219.json").read_text())

SUITE_NAMES = {
    "coding_artemis_medium_01": ("test_hidden_horizons.py", r"^(?:async )?def (test_\w+)"),
    "coding_mcp_easy_01": ("config_hidden_test.go", r"^func (TestHidden\w+)\("),
    "coding_mcp_hard_01": ("gateway_hidden_test.go", r"^func (TestHidden\w+)\("),
    "coding_wine_medium_01": ("hidden_scan_test.ts", r'^Deno\.test\("([^"]+)"'),
}


@pytest.mark.parametrize("task_id", sorted(SUITE_NAMES))
def test_declared_hidden_tests_are_exactly_the_suites_tests(task_id):
    """test_pass_rate is counted against this list, so it must not drift from the suite."""
    filename, pattern = SUITE_NAMES[task_id]
    in_suite = re.findall(pattern, (SUITES / task_id / filename).read_text(), re.MULTILINE)
    declared = load_task(TASKS / "coding" / f"{task_id}.yaml").environment["hidden_tests"]
    assert declared == in_suite
    assert len(declared) == len(set(declared))


def test_a_sandbox_task_without_declared_tests_is_a_load_error(tmp_path):
    data = yaml.safe_load((TASKS / "coding" / "coding_mcp_easy_01.yaml").read_text())
    del data["environment"]["hidden_tests"]
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="hidden_tests"):
        load_task(path)


def test_no_task_still_names_a_hidden_test_command():
    """The harness supplies the scoring command now (hidden_report.RUNNERS)."""
    for task in load_tasks(TASKS):
        assert "hidden_test_cmd" not in task.environment, task.id


# --- D3: coding_mcp_easy_01 states the file's path and that the harness owns go.mod ---


def test_d3_prompt_states_the_path_and_go_mod_ownership():
    prompt = load_task(TASKS / "coding" / "coding_mcp_easy_01.yaml").user_message
    assert "/app/mcpconfig/config.go" in prompt
    assert "not a subdirectory" in prompt
    assert "go.mod, go.sum and vendor/" in prompt
    assert "do not create, replace or edit them" in prompt


# --- D4: coding_mcp_hard_01's helpers carry a reserved prefix ---


def test_d4_every_helper_in_the_mcp_hard_suite_is_prefixed():
    """The suite shares the model's package; an unprefixed helper can collide."""
    source = (SUITES / "coding_mcp_hard_01" / "gateway_hidden_test.go").read_text()
    names = re.findall(r"^(?:func|type|var|const) (\w+)", source, re.MULTILINE)
    helpers = [n for n in names if not n.startswith("TestHidden")]
    assert helpers, "the suite has helpers"
    assert all(n.startswith("hidden") for n in helpers), helpers


# --- D6: coding_artemis_medium_01 defines "recent" and states the date ---


ARTEMIS_PROMPT = TASKS / "coding" / "coding_artemis_medium_01.yaml"
ARTEMIS_SUITE = SUITES / "coding_artemis_medium_01" / "test_hidden_horizons.py"


def test_d6_prompt_and_suite_agree_on_recent():
    """test_cache_refetches_after_ttl_expires expects the 300 s TTL for JD 2460600.5.

    Two models computed "recent" from the real date (2026) and failed it; two
    hard-coded a threshold and passed. The prompt now gives the current date as
    a JD and the window in days, and the epoch the suite uses must fall inside.
    """
    prompt = load_task(ARTEMIS_PROMPT).user_message
    today_m = re.search(r"current JD is (\d+\.\d+) \(TDB\)", prompt)
    window_m = re.search(r"within\s+(\d+) days of the current JD", prompt)
    assert today_m and window_m, "the prompt states the current JD and the window"
    today, window = float(today_m.group(1)), float(window_m.group(1))
    assert today == 2460600.5
    ttl_test = ARTEMIS_SUITE.read_text().split("async def test_cache_refetches_after_ttl_expires", 1)[1]
    ttl_test = ttl_test.split("\nasync def ", 1)[0]
    assert "ttl_recent=300.0" in ttl_test
    epochs = [float(x) for x in re.findall(r"get_position\((\d+\.\d+)\)", ttl_test)]
    assert epochs and all(abs(e - today) <= window for e in epochs)


def _calendar(jd: float) -> str:
    """Horizons' A.D. label for a JD at 00:00, e.g. 2460600.5 -> 2024-Oct-17."""
    return (datetime(1970, 1, 1) + timedelta(days=jd - 2440587.5)).strftime("%Y-%b-%d")


def test_d6_no_calendar_date_contradicts_a_jd():
    """The sample once paired JD 2460600.5 with 2024-Sep-15, which is JD 2460568.5:
    32 days off, outside the window. A model that converted the calendar date
    read the suite's epoch as historical. Every label must match its JD, and the
    current date is given as a JD with no calendar date beside it.
    """
    prompt = load_task(ARTEMIS_PROMPT).user_message
    for text in (prompt, ARTEMIS_SUITE.read_text()):
        labels = re.findall(r"(\d{7}\.\d+) = A\.D\. (\d{4}-[A-Z][a-z]{2}-\d{2}) 00:00", text)
        assert labels
        for jd, label in labels:
            assert _calendar(float(jd)) == label, (jd, label)
    sentence = prompt.split("Recent and historical", 1)[1].split("\n\n", 1)[0]
    assert not re.search(r"\b(19|20)\d\d-", sentence), sentence


# --- D7: planning_wine_easy_01 answers both argument orders ---


def _wine_env() -> MockToolEnv:
    spec = yaml.safe_load((TASKS / "planning" / "planning_wine_easy_01.yaml").read_text())
    return MockToolEnv.from_task_yaml(spec["mock_responses"])


@pytest.mark.parametrize("model", ["muse-glimmer-30b", "qwen3.6-35b-a3b", "qwen4-35b-a3b-iq3s"])
def test_d7_stored_reversed_order_now_gets_the_figures(model):
    """Stored: run-20261219-194400. These three sent edge functions first and got none."""
    calls = STORED["planning_wine_easy_01_check_dependency"][model]
    reversed_call = next(a for a in calls if "edge function" in a["tech_a"].lower() and "vision" in a["tech_b"].lower())
    latency = _wine_env().call("check_dependency", reversed_call)["content"]["observed_vision_latency_s"]
    assert (latency["p50"], latency["p95"]) == (14.2, 31.4)


@pytest.mark.parametrize("model", ["gemma4-26b-a4b", "ornith-1.5-35b-a3b", "qwen3.8-27b", "qwen4-35b-a3b"])
def test_d7_stored_original_order_still_gets_them(model):
    calls = STORED["planning_wine_easy_01_check_dependency"][model]
    original = next(a for a in calls if "vision" in a["tech_a"].lower() and "edge function" in a["tech_b"].lower())
    latency = _wine_env().call("check_dependency", original)["content"]["observed_vision_latency_s"]
    assert latency["p50"] == 14.2


def test_d7_edge_function_alone_still_gets_only_the_limit():
    content = _wine_env().call("check_dependency", {"tech_a": "Supabase Edge Functions", "tech_b": "Deno KV"})[
        "content"
    ]
    assert "observed_vision_latency_s" not in content
    assert content["wall_clock_limit_s"] == 9.5
