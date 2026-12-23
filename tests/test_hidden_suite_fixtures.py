"""Recorded hidden-suite reports, scored against the declared tests (cut-over 1, A.8).

Each directory under tests/fixtures/hidden_suite was made by
scripts/record_hidden_suite_fixtures.py in the task's real sandbox image. A
stored case replays one stored answer's write_file calls (refused unless the
model changed files through write_file alone); a constructed case says so in
its name and meta.json. The test re-scores the saved report with the task's
declared list, so a parser or a declared list that drifts shows here.
"""

import json
from pathlib import Path

import pytest

from nite_eval.hidden_report import parse_report, score_declared
from nite_eval.task_loader import load_task

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "hidden_suite"

# (passed, total) each report must give. Stored scores before this repair in
# the comments, from the main DB.
EXPECTED = {
    # stored 0.0, "no per-test results parsed; scored from exit code"
    "stored_qwopus_artemis_20261207": (4, 14),
    "stored_mellum_artemis_20261205": (7, 14),
    # stored 14/14: a full pass under the harness's pytest command
    "stored_muse_artemis_20261219": (14, 14),
    # stored 0.0: config/config.go, `undefined: Load`
    "stored_ornith_mcp_easy_20261219": (0, 8),
    # stored 8/8 each
    "stored_qwen38_mcp_easy_20261219": (8, 8),
    "stored_qwen38_mcp_hard_20261213": (8, 8),
    "stored_muse_wine_20261219": (12, 12),
    # constructed; the old command exits 0 on both skip cases, which scored 1.0
    "constructed_artemis_skip_all_conftest": (0, 14),
    "constructed_artemis_skip_in_calls": (0, 14),
    "constructed_artemis_module_skip": (0, 14),
    # constructed for D4
    "constructed_qwen38_mcp_hard_upstream_old_suite": (0, 8),
    "constructed_qwen38_mcp_hard_upstream_renamed_suite": (8, 8),
}


def _meta(case: str) -> dict:
    return json.loads((FIXTURES / case / "meta.json").read_text())


def _rescore(case: str) -> tuple[float, dict]:
    meta = _meta(case)
    task = load_task(ROOT / "tasks" / "coding" / f"{meta['task']}.yaml")
    report = next((FIXTURES / case).glob("report.*"), None)
    fmt = "go-json" if report and report.suffix == ".json" else "junit"
    statuses, _ = parse_report(fmt, report.read_text() if report else None)
    return score_declared(statuses, task.environment["hidden_tests"])


def test_every_fixture_directory_is_expected():
    assert sorted(p.name for p in FIXTURES.iterdir() if p.is_dir()) == sorted(EXPECTED)


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_report_scores_as_recorded(case):
    score, details = _rescore(case)
    assert (details["passed"], details["total"]) == EXPECTED[case]
    assert details == {k: v for k, v in _meta(case)["scored"].items() if k != "score"}
    assert score == pytest.approx(EXPECTED[case][0] / EXPECTED[case][1])


@pytest.mark.parametrize("case", sorted(c for c in EXPECTED if c.startswith("stored_")))
def test_stored_fixtures_are_write_file_only(case):
    meta = _meta(case)
    assert meta["source"] == "stored"
    assert meta["write_file_only"] is True
    assert {"run", "model", "task"} <= set(meta)


@pytest.mark.parametrize("case", ["constructed_artemis_skip_all_conftest", "constructed_artemis_skip_in_calls"])
def test_the_old_command_passed_a_run_of_skips(case):
    """The command before cut-over 1 exits 0 with only a skip count, which the
    old parser could not count, so the exit code scored it 1.0."""
    old = _meta(case)["old_command"]
    assert old["exit_code"] == 0
    assert old["output"].strip().splitlines()[-1].startswith("14 skipped")


def test_skipped_tests_count_as_not_passed():
    _, details = _rescore("constructed_artemis_skip_in_calls")
    assert set(details["not_passed"].values()) == {"skipped"}


def test_an_uncollected_module_counts_every_declared_test_as_not_run():
    _, details = _rescore("constructed_artemis_module_skip")
    assert set(details["not_passed"].values()) == {"not run"}


def test_d4_old_suite_collides_and_the_renamed_one_does_not():
    assert "upstream redeclared in this block" in _meta("constructed_qwen38_mcp_hard_upstream_old_suite")["output_tail"]
    assert _meta("constructed_qwen38_mcp_hard_upstream_old_suite")["suite"] == "29cfee2"
    assert _meta("constructed_qwen38_mcp_hard_upstream_renamed_suite")["exit_code"] == 0


def test_d3_failing_case_is_the_path():
    assert "undefined: Load" in _meta("stored_ornith_mcp_easy_20261219")["output_tail"]


def test_async_tests_pass_under_the_harness_pytest_command():
    """asyncio_mode comes from -o, since -c /dev/null drops the workspace's pytest.ini."""
    report = (FIXTURES / "stored_muse_artemis_20261219" / "report.xml").read_text()
    statuses, _ = parse_report("junit", report)
    suite = (ROOT / "tasks" / "coding" / "suites" / "coding_artemis_medium_01" / "test_hidden_horizons.py").read_text()
    async_tests = [
        line.split("(")[0].removeprefix("async def ")
        for line in suite.splitlines()
        if line.startswith("async def test_")
    ]
    assert len(async_tests) == 7
    assert all(statuses[name] == "passed" for name in async_tests)
