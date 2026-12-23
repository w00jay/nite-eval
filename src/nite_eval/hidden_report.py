"""Hidden-suite results from the runner's machine-readable report (cut-over 1, A.8).

The score used to come from the terminal output: a count line parsed by regex,
and with nothing parsed the exit code decided. Both failed in ways a run could
not see. The sandbox keeps the first 8,000 characters of a command's output, so
a long pytest failure lost its count line and scored 0 from the exit code
(qwopus3.8 on coding_artemis_medium_01, 48,033 characters cut, run-20261207-060119).
And a run that skipped every test exits 0, so a model-written conftest.py that
skips them all scored 1.0.

Now the harness supplies the runner's configuration and a report path the
model never saw: pytest's JUnit XML, `go test -json`, deno's JUnit XML. Each
test the task declares (`environment.hidden_tests`) counts as passed only if
the report says it passed; skipped, failed, errored or absent from the report
all count as not passed. pytest runs with `--noconftest` and `-c /dev/null`, and
deno with `--no-config`, so no model-written config reaches the scoring run.

What this does not defend against: the model's code runs inside the test
process, so code written to forge a report could. The repair closes the holes
seen or constructed so far (a cut count line, a skip-all conftest), not that.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass

# Removed and recreated just before the scoring run, after the conversation, so
# nothing the model wrote into /tmp is there.
HIDDEN_DIR = "/tmp/nite-hidden"

PASSED = "passed"


@dataclass(frozen=True)
class Runner:
    command: str  # {files}: the suite's files, {dir}: HIDDEN_DIR
    report: str
    fmt: str  # "junit" or "go-json"


RUNNERS = {
    "python": Runner(
        "python -m pytest {files} -q -p no:cacheprovider --noconftest -c /dev/null --rootdir . "
        "-o asyncio_mode=auto --junitxml={dir}/report.xml 2>&1",
        "report.xml",
        "junit",
    ),
    # stdout is the JSON stream; stderr carries a build failure's messages,
    # which are printed back so the scoring record keeps them.
    "go": Runner(
        "go test -json -run '^TestHidden' . > {dir}/report.json 2> {dir}/stderr.txt; "
        "rc=$?; cat {dir}/stderr.txt; exit $rc",
        "report.json",
        "go-json",
    ),
    "typescript": Runner(
        "deno test --quiet --no-config --junit-path={dir}/report.xml {files} 2>&1",
        "report.xml",
        "junit",
    ),
}


def runner_for(language: str) -> Runner | None:
    return RUNNERS.get(language.lower())


def parse_junit(text: str) -> dict[str, str]:
    """{test name: passed | failed | error | skipped} from a JUnit XML report."""
    statuses: dict[str, str] = {}
    root = ET.fromstring(text)
    for case in root.iter("testcase"):
        name = case.get("name", "")
        kinds = {child.tag for child in case}
        if "error" in kinds:
            status = "error"
        elif "failure" in kinds:
            status = "failed"
        elif "skipped" in kinds:
            status = "skipped"
        else:
            status = PASSED
        # A name reported twice keeps its worst outcome.
        if statuses.get(name, PASSED) == PASSED:
            statuses[name] = status
    return statuses


def parse_go_json(text: str) -> dict[str, str]:
    """{top-level test name: pass | fail | skip} from `go test -json`, last action wins."""
    statuses: dict[str, str] = {}
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        test, action = event.get("Test"), event.get("Action")
        if not test or "/" in test or action not in ("pass", "fail", "skip"):
            continue
        statuses[test] = PASSED if action == "pass" else {"fail": "failed", "skip": "skipped"}[action]
    return statuses


def go_output(text: str, limit: int = 4000) -> str:
    """The human-readable output inside a `go test -json` stream, for the scoring record."""
    out: list[str] = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("Action") == "output":
            out.append(event.get("Output", ""))
    return "".join(out)[-limit:]


def parse_report(fmt: str, text: str | None) -> tuple[dict[str, str], str | None]:
    """(statuses, problem). A missing or unreadable report gives no statuses and says why."""
    if not text:
        return {}, "no machine-readable report was written"
    try:
        return (parse_junit(text) if fmt == "junit" else parse_go_json(text)), None
    except ET.ParseError as e:
        return {}, f"report did not parse: {e}"


def score_declared(statuses: dict[str, str], declared: list[str]) -> tuple[float, dict]:
    """The fraction of declared tests the report shows as passed."""
    not_passed = {name: statuses.get(name, "not run") for name in declared if statuses.get(name) != PASSED}
    passed = len(declared) - len(not_passed)
    details: dict[str, object] = {"passed": passed, "total": len(declared)}
    if not_passed:
        details["not_passed"] = not_passed
    undeclared = sorted(set(statuses) - set(declared))
    if undeclared:
        details["undeclared_in_report"] = undeclared[:20]
    return (passed / len(declared) if declared else 0.0), details


def all_passed(statuses: dict[str, str], declared: list[str], matching: str) -> tuple[float, dict]:
    """1.0 if every declared test whose name contains `matching` passed, else 0.0."""
    selected = [name for name in declared if matching in name]
    failed = {name: statuses.get(name, "not run") for name in selected if statuses.get(name) != PASSED}
    score = 1.0 if selected and not failed else 0.0
    details: dict[str, object] = {"selected": selected, "matching": matching}
    if failed:
        details["not_passed"] = failed
    return score, details
