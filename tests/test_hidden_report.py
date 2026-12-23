"""Parsers and counting for hidden-suite reports (hidden_report.py)."""

import json

from nite_eval.hidden_report import (
    RUNNERS,
    all_passed,
    go_output,
    parse_go_json,
    parse_junit,
    parse_report,
    score_declared,
)

JUNIT = """<?xml version="1.0"?>
<testsuites><testsuite name="s">
  <testcase classname="m" name="test_ok"/>
  <testcase classname="m" name="test_fail"><failure message="assert 1 == 2"/></testcase>
  <testcase classname="m" name="test_err"><error message="boom"/></testcase>
  <testcase classname="m" name="test_skip"><skipped message="nah"/></testcase>
</testsuite></testsuites>"""


def test_junit_statuses():
    assert parse_junit(JUNIT) == {
        "test_ok": "passed",
        "test_fail": "failed",
        "test_err": "error",
        "test_skip": "skipped",
    }


def test_junit_name_reported_twice_keeps_the_worse():
    xml = '<testsuite><testcase name="a"/><testcase name="a"><failure/></testcase></testsuite>'
    assert parse_junit(xml) == {"a": "failed"}


def _events(*events: dict) -> str:
    return "\n".join(json.dumps(e) for e in events)


def test_go_json_last_action_wins_and_subtests_are_ignored():
    stream = _events(
        {"Action": "run", "Test": "TestHiddenA"},
        {"Action": "output", "Test": "TestHiddenA", "Output": "=== RUN   TestHiddenA\n"},
        {"Action": "fail", "Test": "TestHiddenA/case1"},
        {"Action": "pass", "Test": "TestHiddenA"},
        {"Action": "skip", "Test": "TestHiddenB"},
        {"Action": "fail", "Test": "TestHiddenC"},
        {"Action": "fail", "Package": "mcpconfig"},
    )
    assert parse_go_json(stream + "\nnot json\n") == {
        "TestHiddenA": "passed",
        "TestHiddenB": "skipped",
        "TestHiddenC": "failed",
    }
    assert go_output(stream) == "=== RUN   TestHiddenA\n"


def test_a_missing_or_broken_report_scores_nothing_and_says_why():
    assert parse_report("junit", None) == ({}, "no machine-readable report was written")
    statuses, problem = parse_report("junit", "<testsuite><testcase")
    assert statuses == {}
    assert problem is not None
    assert problem.startswith("report did not parse")


def test_declared_tests_decide_the_count():
    statuses = {"a": "passed", "b": "failed", "c": "skipped", "extra": "passed"}
    score, details = score_declared(statuses, ["a", "b", "c", "d"])
    assert score == 0.25
    assert details == {
        "passed": 1,
        "total": 4,
        "not_passed": {"b": "failed", "c": "skipped", "d": "not run"},
        "undeclared_in_report": ["extra"],
    }


def test_a_model_test_that_passes_cannot_raise_the_score():
    score, _ = score_declared({"test_mine": "passed"}, ["test_hidden"])
    assert score == 0.0


def test_all_passed_selects_by_substring():
    declared = ["test_parse_a", "test_parse_b", "test_cache"]
    assert (
        all_passed({"test_parse_a": "passed", "test_parse_b": "passed", "test_cache": "failed"}, declared, "parse")[0]
        == 1.0
    )
    score, details = all_passed({"test_parse_a": "passed", "test_parse_b": "skipped"}, declared, "parse")
    assert score == 0.0
    assert details["not_passed"] == {"test_parse_b": "skipped"}
    assert all_passed({}, declared, "nothing_matches")[0] == 0.0


def test_runners_ignore_model_written_config():
    assert "--noconftest" in RUNNERS["python"].command
    assert "-c /dev/null" in RUNNERS["python"].command
    assert "--no-config" in RUNNERS["typescript"].command
    assert "-json" in RUNNERS["go"].command
