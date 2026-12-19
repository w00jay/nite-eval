"""The surplus-closing-brace repair, from qwen4-35b-a3b in run-20261219-021009.

planning_artemis_medium_01 failed on its retry turn with three calls, none
parsed. Calls 1 and 2 are JSON with one `}` too many followed by XML closers;
call 3 is an XML dialect (`<function="x">`, `<parameter name="k">`) that no
parser path reads, and is deliberately left unread here.
"""

import json
from pathlib import Path

import pytest

from nite_eval.hermes_parser import extract_tool_calls

CALL_1 = (
    "<tool_call>\n"
    '{"name": "check_data_source", "arguments": {"source": "JPL Horizons", "usage": "Per-user observer '
    "requests: for each user location, ask Horizons for topocentric apparent RA/Dec/az/alt of Artemis II "
    'plus Moon and Sun positions, ~2,000 users x a few checks/day"}}}\n'
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)
CALL_2 = (
    "<tool_call>\n"
    '{"name": "estimate_effort", "arguments": {"task": "Push notification pipeline: device token '
    "registration, scheduling a notification exactly one hour before each computed visibility window, "
    'delivery reliability and dedupe", "context": "Small public service, ~2,000 beta users, existing '
    'Next.js app plus managed Postgres 16, no existing mobile app"}}}\n'
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)
CALL_3 = (
    "<tool_call>\n"
    '<function="estimate_effort">\n'
    '<parameter name="task">Topocentric visibility computation: convert stored geocentric ephemeris to '
    "observer-local az/alt, account for Moon and Sun position for glare and illumination, apply altitude "
    "and cloud thresholds to decide whether a window is photographable</parameter>\n"
    '<parameter name="context">Python 3.12 worker, Postgres 16, must run for arbitrary user locations '
    "without calling Horizons per user</parameter>\n"
    "</function>\n"
    "</tool_call>"
)
TURN_3 = "Let me re-issue those calls properly formatted." + CALL_1 + CALL_2 + CALL_3


def test_call_1_surplus_brace_then_xml_closers():
    parsed = extract_tool_calls(CALL_1)
    assert parsed.errors == []
    assert [tc.name for tc in parsed.tool_calls] == ["check_data_source"]
    args = parsed.tool_calls[0].arguments
    assert args["source"] == "JPL Horizons"
    assert args["usage"].endswith("~2,000 users x a few checks/day")
    assert parsed.repaired == 2  # the closers, and the surplus brace


def test_call_2_surplus_brace_then_xml_closers():
    parsed = extract_tool_calls(CALL_2)
    assert parsed.errors == []
    assert [tc.name for tc in parsed.tool_calls] == ["estimate_effort"]
    assert set(parsed.tool_calls[0].arguments) == {"task", "context"}


def test_call_3_dialect_is_still_unread():
    parsed = extract_tool_calls(CALL_3)
    assert parsed.tool_calls == []
    assert [e["error"] for e in parsed.errors] == ["malformed_json"]


def test_the_failed_turn_now_yields_two_calls_and_one_error():
    parsed = extract_tool_calls(TURN_3)
    assert [tc.name for tc in parsed.tool_calls] == ["check_data_source", "estimate_effort"]
    assert [e["error"] for e in parsed.errors] == ["malformed_json"]
    assert parsed.text == "Let me re-issue those calls properly formatted."


def test_surplus_brace_without_xml_closers():
    parsed = extract_tool_calls('<tool_call>{"name": "web_search", "arguments": {"query": "x"}}}</tool_call>')
    assert [(tc.name, tc.arguments) for tc in parsed.tool_calls] == [("web_search", {"query": "x"})]
    assert parsed.repaired == 1


def test_two_surplus_braces_are_trimmed():
    parsed = extract_tool_calls('<tool_call>{"name": "web_search", "arguments": {"query": "x"}}} }</tool_call>')
    assert [tc.name for tc in parsed.tool_calls] == ["web_search"]


def test_braces_inside_a_string_are_not_surplus():
    """A value ending in `}}` is balanced JSON: it parses before any repair runs."""
    response = '<tool_call>{"name": "write_file", "arguments": {"path": "a.go", "content": "x}}"}}</tool_call>'
    parsed = extract_tool_calls(response)
    assert parsed.tool_calls[0].arguments["content"] == "x}}"
    assert parsed.repaired == 0


def test_surplus_brace_not_at_the_end_is_left_alone():
    """Only a trailing run is trimmed; a stray brace mid-payload still fails."""
    response = '<tool_call>{"name": "web_search"}, "arguments": {"query": "x"}}</tool_call>'
    parsed = extract_tool_calls(response)
    assert parsed.tool_calls == []
    assert [e["error"] for e in parsed.errors] == ["malformed_json"]


FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "unparsed_tool_call_cells.json").read_text())


def test_fixture_covers_all_28_stored_cells():
    assert FIXTURE["cells"] == 28
    assert sum(len(t["runs"]) for t in FIXTURE["texts"]) == 28


@pytest.mark.parametrize("cell", FIXTURE["texts"], ids=lambda t: f"{t['model']}-{t['task']}-{len(t['text'])}")
def test_stored_unparsed_cells_are_unchanged(cell):
    """Main's unparsed_tool_call failures since 12-01 parse exactly as they did at 8463c65."""
    parsed = extract_tool_calls(cell["text"])
    got = {
        "tool_calls": [[tc.name, tc.arguments] for tc in parsed.tool_calls],
        "errors": [e["error"] for e in parsed.errors],
        "repaired": parsed.repaired,
    }
    assert got == cell["expected"]
