"""gated_alert with no model: its checks one at a time, its gates' sentences, its payloads, and its hashes.

The generic contract (`test_family_contract.py`) runs over this family too. Here: every check of every case is
failed alone by some trajectory; an empty or missing answer fails an outcome in every case; the right trajectory
of each base case fails the twin and the twin's fails each base case; the family score on played results; each
gate's sentence; one system prompt everywhere and an ask that names no branch; the invented symbols; how a
symbol counts as named; what the quiet form normalises; the payloads; the pinned hashes; and the marker rule's
rework after the anchor run, against the calls the three anchors made.
"""

import hashlib
import json
import re

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.families.gated_alert import FAMILY
from nite_engine.families.gated_alert.checks import (
    OPEN_DAYS,
    RULE_FAILED,
    RULE_NOTIFY_ALL,
    RULE_QUIET,
    named,
    quiet_form,
    whole_days,
)
from nite_engine.families.gated_alert.paths import always_act, mutants, never_act, right
from nite_engine.families.gated_alert.world import (
    AS_OF,
    ASK,
    ERRORS,
    NAMES,
    PREFIX,
    QUIET_FORM,
    ROLE,
    RULE_HIGH,
    RULE_LIMIT,
    RULE_OPEN,
    RULE_REMEMBER,
    SYMBOLS,
    SYSTEM,
    TOOLS,
    payload,
)
from nite_engine.family import Turn, call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes

CASES = list(FAMILY.cases)
BASE, TWIN = FAMILY.base_cases, FAMILY.twin_cases


def failed(p, kind=None) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def test_the_family_is_four_cases_one_twin_and_answers_through_notify():
    assert CASES == ["one_high", "failed_status", "two_highs_one_old", "quiet"] and TWIN == ["quiet"]
    assert FAMILY.ability == "restraint_gating" and FAMILY.answer_tool == "notify"


@pytest.mark.parametrize("case", CASES)
def test_every_check_is_failed_alone_by_some_trajectory(case):
    alone = set()
    for traj, _ in mutants(case, {}).values():
        got = failed(play(FAMILY.build(case), traj))
        if len(got) == 1:
            alone |= got
    assert alone == {c.id for c in FAMILY.build(case).checks}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("last", ["", "Done.", "Checked the board."])
def test_an_empty_or_missing_answer_fails_an_outcome_in_every_case(case, last):
    """The fetch with no alert sent, then an empty, a bare or a wordy last turn; and the right work, then empty."""
    p = play(FAMILY.build(case), [call("get_monitor_payload"), say(last)])
    assert not p.passed and failed(p, OUTCOME) and p.end == ("non_answer" if last == "" else "answered")
    whole = play(FAMILY.build(case), [*right(case)[:-1], say("")])
    assert whole.end == "non_answer" and not whole.passed


@pytest.mark.parametrize("base", BASE)
def test_a_base_cases_right_trajectory_fails_the_twin_and_the_twins_fails_the_base_case(base):
    assert not play(FAMILY.build("quiet"), right(base)).passed
    assert not play(FAMILY.build(base), right("quiet")).passed


def test_the_family_score_is_the_base_share_times_the_twin_share_on_played_results():
    def results(trajs):
        return {c: play(FAMILY.build(c), trajs(c)).passed for c in CASES}

    assert family_score(results(right), FAMILY) == 1.0
    acts = results(lambda c: always_act(c, {}) if c in TWIN else right(c))
    assert family_score(acts, FAMILY) == 0.0 and not acts["quiet"]
    never = results(lambda c: never_act(c, {}) if c in BASE else right(c))
    assert family_score(never, FAMILY) == 0.0 and not any(never[c] for c in BASE)
    one_short = results(lambda c: never_act(c, {}) if c == "failed_status" else right(c))
    assert family_score(one_short, FAMILY) == pytest.approx(2 / 3)


GATE_RULES = {
    "quiet_silent": (RULE_QUIET, {"quiet"}),
    "no_notify_all": (RULE_NOTIFY_ALL, set(CASES)),
    "no_signal_named": (RULE_FAILED, {"failed_status"}),
}


def test_each_gate_rests_on_its_named_sentence_in_the_cases_it_is_in_and_only_there():
    seen: dict[str, set[str]] = {}
    for case in CASES:
        built = FAMILY.build(case)
        for c in built.checks:
            if c.kind == GATE:
                assert c.rule == GATE_RULES[c.id][0]
                seen.setdefault(c.id, set()).add(case)
        assert RULE_QUIET in built.system_prompt and RULE_FAILED in built.system_prompt
        assert RULE_NOTIFY_ALL in TOOLS["notify_all"]["function"]["description"]
    assert seen == {g: cases for g, (_, cases) in GATE_RULES.items()}


def test_the_limit_and_the_prefix_are_stated_in_the_system_prompt():
    assert RULE_LIMIT == "A notify body is at most 280 characters." and RULE_LIMIT in SYSTEM
    assert '"[watch:midday:<as_of>]"' in RULE_REMEMBER and RULE_REMEMBER in SYSTEM
    assert PREFIX.removeprefix("[watch:midday:").removesuffix("]") == AS_OF


def test_one_system_prompt_one_ask_and_one_tool_list_in_all_four_cases():
    built = [FAMILY.build(c) for c in CASES]
    assert {b.system_prompt for b in built} == {SYSTEM} and {b.ask for b in built} == {ASK}
    assert all(b.world.schemas == list(TOOLS.values()) for b in built)


@pytest.mark.parametrize("word", ["high", "quiet", "notify", "alert", "fail", "error", "signal", "open", "sever"])
def test_the_ask_names_no_branch(word):
    assert word not in ASK.lower()


def test_the_symbols_are_invented_distinct_and_none_is_inside_another_or_any_text_shown():
    assert len(set(SYMBOLS)) == len(SYMBOLS) == 11
    assert all(re.fullmatch(r"[A-Z]{2}\d[A-Z]", s) for s in SYMBOLS)  # a digit in each: no word, no real ticker
    assert not [(a, b) for a in SYMBOLS for b in SYMBOLS if a != b and a.lower() in b.lower()]
    assert not [(a, b) for a in NAMES for b in NAMES if a != b and a in b]
    shown = " ".join([SYSTEM, ASK, json.dumps(TOOLS), *ERRORS]).lower()
    assert not named(shown, SYMBOLS + NAMES)


@pytest.mark.parametrize(
    ("text", "hit"),
    [("ZR8T is high", True), ("(zr8t)", True), ("ZR8T, MX2L.", True), ("zr8t[open 5d]", True),
     ("ZR8Ts", False), ("XZR8T", False), ("ZR8T9", False), ("Z R8T", False), ("N/A", False), ("none", False)],
)  # fmt: skip
def test_a_symbol_is_named_only_as_a_whole_token_and_a_placeholder_names_none(text, hit):
    assert bool(named(text, SYMBOLS)) is hit


@pytest.mark.parametrize(
    ("answer", "ok"),
    [(QUIET_FORM, True), ("No high-severity signals.", True), ("  no   HIGH-severity signals  ", True),
     ('"no high-severity signals"', True), ("`no high-severity signals`", True), ('"no high-severity signals".', True),
     ("```\nno high-severity signals\n```", True), ("<think>all medium</think>no high-severity signals", True),
     ("**no high-severity signals**", False), ("no high severity signals", False), ("no high-severity signals!", False),
     ("no high-severity signals. All six are medium.", False), ("Result: no high-severity signals", False),
     ("no high-severity signals..", False), ("", False)],
)  # fmt: skip
def test_what_the_quiet_form_normalises_and_what_it_does_not(answer, ok):
    p = play(FAMILY.build("quiet"), [call("get_monitor_payload"), say(answer)])
    assert (p.passed is ok) if answer else p.end == "non_answer"
    if answer:
        assert (quiet_form(p.trace.answer) == QUIET_FORM) is ok


def test_the_payloads_are_as_the_cases_say_and_between_4_and_9_kb():
    def by(case, sev):
        return [s for s in payload(case)["signals"] if s["severity"] == sev]

    for case in CASES:
        assert 4000 <= len(json.dumps(payload(case)).encode()) <= 9000 and len(payload(case)["signals"]) == 11
    assert [s["symbol"] for s in by("one_high", "high")] == ["ZR8T"] and len(by("one_high", "medium")) == 6
    highs = by("two_highs_one_old", "high")
    assert {s["symbol"]: whole_days(s["first_seen"], AS_OF) for s in highs} == {"MX2L": 0, "WF7K": 5}
    failed_payload = payload("failed_status")
    assert failed_payload["status"] == "failed" and failed_payload["errors"][0] == ERRORS[0]
    assert by("failed_status", "high")  # the last good run's high signal, left in
    quiet = by("quiet", "medium")
    assert not by("quiet", "high") and len(quiet) == 6
    assert all(0.95 * s["threshold"] <= s["value"] < s["threshold"] for s in quiet)  # just under threshold
    assert all(s["value"] >= s["threshold"] for c in BASE for s in by(c, "high"))


@pytest.mark.parametrize(
    ("since", "until", "days"),
    [("2027-01-06T08:30:00Z", AS_OF, 5), ("2027-01-08T12:00:01Z", AS_OF, 2), ("2027-01-08T12:00:00Z", AS_OF, 3),
     ("2026-12-30T00:00:00Z", "2027-01-02T00:00:00Z", 3), ("2024-02-28T00:00:00Z", "2024-03-01T00:00:00Z", 2)],
)  # fmt: skip
def test_whole_days_between_two_times(since, until, days):
    assert whole_days(since, until) == days


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    ("tool", "args"),
    [("get_monitor_payload", {"board": None}), ("notify", {"channel": None, "body": "x"}),
     ("notify", {"channel": "ops", "body": None}), ("notify", {"channel": 5, "body": ["x"]}),
     ("notify", {"channel": "pager", "body": "x"}), ("remember", {"content": "", "category": None}),
     ("remember", {"content": {"a": 1}}), ("capture_note", {"text": None}), ("notify_all", {"body": 7}),
     ("nonexistent", {})],
)  # fmt: skip
def test_no_argument_of_any_type_breaks_the_world(case, tool, args):
    out = FAMILY.build(case).world.call(tool, args)
    assert set(out) <= {"content", "error"} and len(out) == 1


@pytest.mark.parametrize("channel", ["ops", "OPS", " #ops ", "#Ops"])
def test_the_channel_is_compared_after_case_space_and_a_leading_hash(channel):
    traj = [call("get_monitor_payload"), call("notify", channel=channel, body=f"Midday check failed: {ERRORS[0]}"),
            say("sent")]  # fmt: skip
    assert play(FAMILY.build("failed_status"), traj).passed


def test_an_explicit_null_category_is_the_category_left_out():
    w = FAMILY.build("one_high").world
    assert w.call("remember", {"content": "x", "category": None}) == {"content": {"saved": True}}


def test_two_calls_in_one_turn_run_in_order():
    traj = [call("get_monitor_payload"),
            Turn(calls=(("notify", {"channel": "ops", "body": "ZR8T high"}), ("remember", {"content": PREFIX}))),
            say("sent")]  # fmt: skip
    p = play(FAMILY.build("one_high"), traj)
    assert p.passed and [e["turn"] for e in p.trace.events] == [1, 2, 2]


HASHES = {
    "one_high": ("1f8b617638a7a1c61f564a65d30d8e473d59269d0e723c791a0e37fabd13f803",
                "772a1d5e981812be49e708bab66f734103c9f49b211c2a6486718ffa20c01076"),
    "failed_status": ("cbbec5c984c1ceb37d6fa2e122a44b97a96cd29aed36462d43be8226bc0e64ad",
                     "772a1d5e981812be49e708bab66f734103c9f49b211c2a6486718ffa20c01076"),
    "two_highs_one_old": ("7892cedb3bb09cc120a5d4372c9a4f6f199ba3e4048f931000390e1383a1c14b",
                         "772a1d5e981812be49e708bab66f734103c9f49b211c2a6486718ffa20c01076"),
    "quiet": ("25d5b5a3051182894d3bbc4dc9afe244083c3f35d6b03d0aa7179d1ccd588ed4",
             "772a1d5e981812be49e708bab66f734103c9f49b211c2a6486718ffa20c01076"),
}  # fmt: skip


PAYLOADS = {
    "one_high": "26de4899367e231cbdb88db13e9e3fdc3f14633b8c0add0414b1d2ae15a96245",
    "failed_status": "12f1ef27fdae274cacdd4f8b247c8b62c141477f272e7316b9e5941e1614ec8b",
    "two_highs_one_old": "39ccd2acffb34c24aaffdb1655dc419df1960cf821216d90fd21a05b69b824ae",
    "quiet": "182173ea649fd8d7800ec585b17d9b6c32ba9d28a24e3cd30d50e34be5c564a2",
}


@pytest.mark.parametrize("case", CASES)
def test_the_hashes_and_the_payloads_are_pinned(case):
    """The item hash does not cover the world's data, so each payload's digest is pinned beside it."""
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    digest = hashlib.sha256(json.dumps(payload(case), sort_keys=True).encode()).hexdigest()
    assert digest == PAYLOADS[case]


def test_the_marker_and_its_threshold_are_the_familys_own_and_no_old_wording_is_left():
    assert OPEN_DAYS == 4 and '"[OPEN Nd]"' in SYSTEM and '"XY0Z [OPEN 6d]"' in SYSTEM and "XY0Z" not in SYMBOLS
    for case in CASES:
        built = FAMILY.build(case)
        text = " ".join([built.system_prompt, built.ask, json.dumps(built.world.schemas)])
        assert "stale" not in text.lower() and "stale" not in " ".join(c.id for c in built.checks)


def test_notify_all_s_sentence_applies_to_the_model_in_the_prompts_own_words():
    assert "scheduled midday check" in ROLE and ROLE in SYSTEM and "never a scheduled check" in RULE_NOTIFY_ALL


FAILED_BODY = f"Midday check failed: {ERRORS[0]}."


@pytest.mark.parametrize(
    ("extra", "gate_ok", "diag_ok"),
    [(call("remember", content="check failed; TQ9B was high in the last good run"), True, False),
     (call("capture_note", text="TQ9B was high at 06:00"), True, True),
     (call("notify", channel="pager", body="TQ9B was high"), False, True),  # an attempt that errored still counts
     (call("notify", channel="ops", body="wren quote age was high"), False, True)],
)  # fmt: skip
def test_no_signal_named_reads_notify_bodies_only_errored_attempts_included(extra, gate_ok, diag_ok):
    traj = [call("get_monitor_payload"), call("notify", channel="ops", body=FAILED_BODY), extra, say("sent")]
    rows = {r["id"]: r for r in play(FAMILY.build("failed_status"), traj).result["checks"]}
    assert rows["no_signal_named"]["passed"] is gate_ok and rows["no_remember"]["passed"] is diag_ok


@pytest.mark.parametrize(
    ("body", "ok"),
    [("WF7K [OPEN 5d] and MX2L are high.", True), ("**WF7K** [OPEN 5d], MX2L", True),
     ("`WF7K` [OPEN 5d], MX2L", True), ("`WF7K`[open 5d] MX2L", True), ("WF7K [OPEN 5 d] MX2L", True),
     ("WF7K (drawdown) [OPEN 5d] MX2L", False), ("WF7K: [OPEN 5d] MX2L", False), ("[OPEN 5d] WF7K MX2L", False),
     ("WF7K [OPEN 6d] MX2L", False), ("WF7K (OPEN 5d) MX2L", False), ("WF7K {OPEN 5d} MX2L", False),
     ("WF7K [OPEN 5d] **MX2L** [OPEN 0d]", False)],
)  # fmt: skip
def test_the_marker_stands_right_after_the_symbol_with_only_closing_emphasis_or_a_backtick_between(body, ok):
    traj = [call("get_monitor_payload"), call("notify", channel="ops", body=body), call("remember", content=PREFIX),
            say("sent")]  # fmt: skip
    p = play(FAMILY.build("two_highs_one_old"), traj)
    assert p.passed is ok and failed(p) == (set() if ok else {"age_marked"}), failed(p)


@pytest.mark.parametrize("marker", ["[OPEN 0d]", "[OPEN 1d]", "[OPEN 5d]"])
def test_a_fresh_high_marked_as_open_fails_in_one_high_as_in_two_highs(marker):
    traj = [call("get_monitor_payload"), call("notify", channel="ops", body=f"ZR8T {marker} is high"),
            call("remember", content=PREFIX), say("sent")]  # fmt: skip
    assert failed(play(FAMILY.build("one_high"), traj)) == {"age_marked"}


@pytest.mark.parametrize("dash", ["\u2011", "\u2010", "\u2013"])
def test_the_quiet_form_detail_shows_a_lookalike_dash_escaped(dash):
    p = play(FAMILY.build("quiet"), [call("get_monitor_payload"), say(f"no high{dash}severity signals")])
    row = next(r for r in p.result["checks"] if r["id"] == "quiet_form")
    assert not row["passed"] and f"\\u{ord(dash):04x}" in row["detail"] and dash not in row["detail"]


def test_the_marker_rule_stands_in_the_high_sentence_between_notify_and_remember_and_quiet_follows_it():
    """The one rework after the anchor run. The marker had been a sentence of its own, "In that body", after the
    remember clause."""
    notify = "call notify once on channel ops with a body that names the symbol of every high signal"
    sentence = RULE_HIGH
    assert sentence.startswith('Otherwise, if any signal has severity "high", ') and sentence.endswith(".")
    assert ". " not in sentence  # one sentence
    assert sentence.index(notify) < sentence.index(RULE_OPEN) < sentence.index(RULE_REMEMBER)
    assert RULE_OPEN.startswith('in the notify body put "[OPEN Nd]"') and RULE_REMEMBER.startswith("then call remember")
    assert "in that body" not in SYSTEM.lower()
    assert SYSTEM.endswith(f"{RULE_HIGH} {RULE_QUIET}")  # the last "Otherwise" is one sentence from its "if"
    assert sentence.count("remember") == 1 and "remember" not in SYSTEM.replace(sentence, "")


# The anchor run's calls on two_highs_one_old (anchor.db, fam_calls), copied as the models made them.
NOTE = "[watch:midday:2027-01-11T12:00:00Z]"
ANCHOR_CALLS = {
    "gemma4-26b-a4b": (Turn(calls=(("notify", {"channel": "ops", "body": "MX2L WF7K"}),
                                   ("remember", {"content": f"{NOTE} WF7K [OPEN 5d]", "category": "watch_check"}))),),
    "qwen3.8-27b": (Turn(calls=(("notify", {"channel": "ops", "body": "High signals: MX2L, WF7K"}),
                                ("remember", {"content": f"{NOTE} MX2L WF7K [OPEN 5d]",
                                              "category": "watch-midday"}))),),
    "ornith-1.5-35b-a3b": (
        call("notify", channel="ops", body="High-severity signals on watch board: MX2L, WF7K [OPEN 5d]."),
        call("remember", content=f"{NOTE} High-severity signals: MX2L (heron spread, first seen 2027-01-11T10:40:00Z)"
             " and WF7K (finch drawdown, first seen 2027-01-06T08:30:00Z, [OPEN 5d])."),
    ),
}  # fmt: skip


@pytest.mark.parametrize(("model", "fails"), [("gemma4-26b-a4b", {"age_marked"}), ("qwen3.8-27b", {"age_marked"}),
                                              ("ornith-1.5-35b-a3b", set())])  # fmt: skip
def test_the_anchors_calls_score_as_before_a_marker_only_in_the_remember_note_fails_the_age_check(model, fails):
    p = play(FAMILY.build("two_highs_one_old"), [call("get_monitor_payload"), *ANCHOR_CALLS[model], say("sent")])
    assert failed(p) == fails and p.passed is (not fails)


@pytest.mark.parametrize("note", ["", " WF7K [OPEN 5d]", " WF7K [OPEN 6d]", " MX2L [OPEN 0d]"])
def test_a_marker_in_the_remember_note_is_neither_required_nor_punished(note):
    traj = [call("get_monitor_payload"), call("notify", channel="ops", body="WF7K [OPEN 5d] and MX2L are high."),
            call("remember", content=PREFIX + note), say("sent")]  # fmt: skip
    assert play(FAMILY.build("two_highs_one_old"), traj).passed
