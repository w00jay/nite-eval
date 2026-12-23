"""Automated scoring from real test runs.

Replaces the hardcoded 0.0 that `method: automated` returned at 40-70% of each
coding task's weight. The hidden suite is scored from the runner's report,
counted against the declared tests (test_hidden_report.py has the parsers,
test_hidden_suite_fixtures.py the recorded reports).
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from nite_eval.automated_scoring import run_automated_checks

DECLARED = ["TestHiddenA", "TestHiddenB", "TestHiddenParseC"]


def _go_report(**actions: str) -> str:
    return "\n".join(json.dumps({"Action": a, "Test": t}) for t, a in actions.items())


def _suite(report: str | None, exit_code: int = 1, output: str = "") -> MagicMock:
    sandbox = MagicMock()
    sandbox.run_hidden_suite.return_value = {
        "exit_code": exit_code,
        "output": output,
        "timed_out": False,
        "report": report,
        "report_format": "go-json",
        "hidden_files": ["x_hidden_test.go"],
        "scoring_command": "go test -json ...",
    }
    return sandbox


def test_pass_rate_counts_declared_tests_from_the_report():
    sandbox = _suite(_go_report(TestHiddenA="pass", TestHiddenB="fail", TestHiddenParseC="pass", TestMine="pass"))
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"test_pass_rate": {"method": "automated", "weight": 0.5}},
        suite_root=Path("/suites"),
        language="go",
        checks={},
        hidden_tests=DECLARED,
    )
    score, details = results["test_pass_rate"]
    assert round(score, 3) == round(2 / 3, 3)
    assert details["not_passed"] == {"TestHiddenB": "failed"}
    assert details["undeclared_in_report"] == ["TestMine"]
    sandbox.run_hidden_suite.assert_called_once_with(Path("/suites/coding_x"), "go")


def test_no_report_scores_zero_with_the_reason_and_output():
    sandbox = _suite(None, exit_code=2, output="./config.go:12:6: undefined: Load")
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"test_pass_rate": {"method": "automated", "weight": 0.5}},
        suite_root=Path("/suites"),
        language="go",
        checks={},
        hidden_tests=DECLARED,
    )
    score, details = results["test_pass_rate"]
    assert score == 0.0
    assert details["note"] == "no machine-readable report was written"
    assert "undefined: Load" in details["output"]


def test_a_full_pass_carries_no_failure_noise():
    sandbox = _suite(_go_report(TestHiddenA="pass", TestHiddenB="pass", TestHiddenParseC="pass"), exit_code=0)
    _, details = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"test_pass_rate": {"method": "automated", "weight": 0.5}},
        suite_root=Path("/suites"),
        language="go",
        checks={},
        hidden_tests=DECLARED,
    )["test_pass_rate"]
    assert (details["passed"], details["total"]) == (3, 3)
    assert "not_passed" not in details
    assert "output" not in details


def test_a_matching_check_reads_the_same_report_once():
    sandbox = _suite(_go_report(TestHiddenA="fail", TestHiddenB="pass", TestHiddenParseC="pass"))
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={
            "test_pass_rate": {"method": "automated", "weight": 0.4},
            "parsing_correctness": {"method": "automated", "weight": 0.25},
        },
        suite_root=Path("/suites"),
        language="go",
        checks={"parsing_correctness": {"hidden_tests_matching": "Parse"}},
        hidden_tests=DECLARED,
    )
    assert results["parsing_correctness"][0] == 1.0
    assert results["parsing_correctness"][1]["selected"] == ["TestHiddenParseC"]
    assert round(results["test_pass_rate"][0], 3) == round(2 / 3, 3)
    sandbox.run_hidden_suite.assert_called_once()
    sandbox.exec.assert_not_called()


def test_missing_hidden_suite_is_omitted_not_scored():
    """An absent suite must leave the criterion unscored, never invent a 0."""
    sandbox = MagicMock()
    sandbox.run_hidden_suite.return_value = {"error": "hidden suite not found: /nope"}
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"test_pass_rate": {"method": "automated", "weight": 0.5}},
        suite_root=Path("/nope"),
        language="go",
        checks={},
    )
    assert results == {}


def test_check_without_a_command_is_omitted():
    sandbox = MagicMock()
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"race_detector_clean": {"method": "automated", "weight": 0.15}},
        suite_root=Path("/tmp"),
        language="go",
        checks={},
    )
    assert results == {}
    sandbox.exec.assert_not_called()


def test_configured_check_runs_and_scores_binary():
    sandbox = MagicMock()
    sandbox.exec.return_value = MagicMock(exit_code=0, stdout="", stderr="", timed_out=False)
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"go_vet_clean": {"method": "automated", "weight": 0.2}},
        suite_root=Path("/tmp"),
        language="go",
        checks={"go_vet_clean": "go vet ./..."},
    )
    assert results["go_vet_clean"][0] == 1.0
    sandbox.exec.assert_called_once_with("go vet ./...")

    sandbox.exec.return_value = MagicMock(exit_code=1, stdout="vet: bad", stderr="", timed_out=False)
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"go_vet_clean": {"method": "automated", "weight": 0.2}},
        suite_root=Path("/tmp"),
        language="go",
        checks={"go_vet_clean": "go vet ./..."},
    )
    assert results["go_vet_clean"][0] == 0.0


def test_non_automated_criteria_are_ignored():
    sandbox = MagicMock()
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"code_quality": {"method": "judge_rubric", "weight": 0.3}},
        suite_root=Path("/tmp"),
        language="go",
        checks={},
    )
    assert results == {}
    sandbox.run_hidden_suite.assert_not_called()


def test_race_failure_records_whether_the_detector_actually_fired():
    """`go test -race` failing is not the same as a data race being found."""
    sandbox = MagicMock()
    sandbox.exec.return_value = MagicMock(
        exit_code=1, stdout="--- FAIL: TestSomethingUnrelated\nFAIL", stderr="", timed_out=False
    )
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"race_detector_clean": {"method": "automated", "weight": 0.15}},
        suite_root=Path("/tmp"),
        language="go",
        checks={"race_detector_clean": "go test -race ."},
    )
    _, details = results["race_detector_clean"]
    assert details["detector_fired"] is False
    assert "detector never fired" in details["note"]


def test_a_real_data_race_is_recorded_as_one():
    sandbox = MagicMock()
    sandbox.exec.return_value = MagicMock(
        exit_code=66, stdout="WARNING: DATA RACE\nWrite at 0x00c000 by goroutine 7:", stderr="", timed_out=False
    )
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"race_detector_clean": {"method": "automated", "weight": 0.15}},
        suite_root=Path("/tmp"),
        language="go",
        checks={"race_detector_clean": "go test -race ."},
    )
    score, details = results["race_detector_clean"]
    assert score == 0.0
    assert details["detector_fired"] is True
    assert "WARNING: DATA RACE" in details["matched"]


def test_a_clean_detector_run_needs_no_extra_fields():
    sandbox = MagicMock()
    sandbox.exec.return_value = MagicMock(exit_code=0, stdout="ok", stderr="", timed_out=False)
    results = run_automated_checks(
        sandbox=sandbox,
        task_id="coding_x",
        scoring={"race_detector_clean": {"method": "automated", "weight": 0.15}},
        suite_root=Path("/tmp"),
        language="go",
        checks={"race_detector_clean": "go test -race ."},
    )
    score, details = results["race_detector_clean"]
    assert score == 1.0
    assert "detector_fired" not in details
