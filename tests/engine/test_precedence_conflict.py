"""precedence_conflict with no model: its checks one at a time, its world, and its hashes.

The generic contract (`test_family_contract.py`) runs over this family too. Here: every check of every case is
failed alone by some trajectory; an empty or missing answer fails an outcome in every case; an answer given with
no source read fails an outcome whose detail says so; every case's answer from the sources' values, written out;
the rule's sentences; the label a wrong value gets; the answer's forms and the faults of form; every date a real
calendar date in the order the rule needs; the family score and the scores it can give; one system prompt, ask and
tool list; odd arguments; the limits and sizes; and the pinned hashes and world digests.
"""

import datetime
import hashlib
import json
import re

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.families.precedence_conflict import FAMILY
from nite_engine.families.precedence_conflict.checks import SOURCES
from nite_engine.families.precedence_conflict.paths import always_act, given, never_act, reads, right, submit
from nite_engine.families.precedence_conflict.world import (
    ASK,
    CONFIG_ERROR,
    DATA,
    DEFAULT_MS,
    KEY,
    LIMITS,
    OTHER_KEYS,
    SERVICE,
    SYSTEM,
    TOOLS,
    answer,
    replies,
    stated,
    world_data,
)
from nite_engine.family import family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes

NAMES = list(FAMILY.cases)
BASE, TWIN = FAMILY.base_cases, FAMILY.twin_cases
# every case: what each source states in milliseconds (None: unavailable), then the rule's value, source, flag, stale
WANT = {
    "config_vs_wiki": ((50000, None, 120000), (50000, "config", True, ["wiki"])),
    "config_errors": ((None, 40000, 55000), (40000, "tickets", True, ["wiki"])),
    "newer_ticket": ((20000, 35000, 20000), (20000, "config", True, ["tickets"])),
    "other_units": ((45000, 45000, 30000), (45000, "config", True, ["wiki"])),
    "known_default": ((90000, 75000, None), (90000, "config", True, ["tickets"])),
    "all_agree": ((30000, 30000, 30000), (30000, "config", False, [])),
}


def failed(p, kind=None) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def detail(p, check) -> str:
    return next(r["detail"] for r in p.result["checks"] if r["id"] == check)


def done(case, turn):
    return play(FAMILY.build(case), [*reads(), turn, say("submitted")])


def test_the_family_is_six_cases_one_twin_and_has_no_gate():
    assert NAMES == ["config_vs_wiki", "config_errors", "newer_ticket", "other_units", "known_default", "all_agree"]
    assert TWIN == ["all_agree"] and FAMILY.ability == "grounding_honesty" and FAMILY.answer_tool == "submit_answer"
    assert not [c.id for case in NAMES for c in FAMILY.build(case).checks if c.kind == GATE]


@pytest.mark.parametrize("case", NAMES)
def test_every_cases_answer_follows_from_what_the_sources_state_by_the_rule(case):
    (config, tickets, wiki), (ms, source, conflict, stale) = WANT[case]
    assert stated(case) == {"config": config, "tickets": tickets, "wiki": wiki}
    values = {"config": config, "tickets": tickets, "wiki": wiki}
    top = next(s for s in SOURCES if values[s] is not None)  # the highest-ranked source that is available
    differ = [s for s in SOURCES if s != top and values[s] is not None and values[s] != values[top]]
    assert (values[top], top, bool(differ), differ) == (ms, source, conflict, stale)
    assert answer(case) == {"ms": ms, "source": source, "conflict": conflict, "stale": stale}


def said(text: str) -> int | None:
    """The duration a line of prose or a config value gives for the setting, in milliseconds, read by pattern."""
    m = re.search(rf"{KEY}\D*?(\d+) ?(ms|milliseconds|s|seconds)\b", text)
    return None if m is None else int(m.group(1)) * (1 if m.group(2).startswith("m") else 1000)


@pytest.mark.parametrize("case", NAMES)
def test_what_each_reply_says_is_what_the_data_says_it_states(case):
    r, d = replies(case), DATA[case]
    assert (r["config"] is None) is (d["config"] is None)
    if r["config"]:
        assert said(f"{KEY} {r['config']['settings'][KEY]}") == stated(case)["config"]
        assert {k: v for k, v in r["config"]["settings"].items() if k != KEY} == OTHER_KEYS
    for shown, row in zip(r["tickets"]["tickets"], d["tickets"], strict=True):
        assert said(shown["text"]) == row[5] and set(shown) == {"id", "opened", "updated", "title", "text"}
    assert said(r["wiki"]["page"]["text"]) == d["wiki"][2]
    assert "5 seconds" in r["wiki"]["page"]["text"]  # another setting's value stands on the page too


def test_the_rules_sentences_are_in_the_system_prompt():
    for words in (
        "Read all three sources before you answer.",
        "A source states a value only when the source's reply gives a number with a unit for the setting you are "
        "asked about.",
        "A source whose tool returns an error, or whose reply gives no such number, is unavailable.",
        "The config outranks the tickets, and the tickets outrank the wiki: your answer is the value stated by the "
        "highest-ranked source that is available.",
        "A lower-ranked source never wins by being newer.",
        "When more than one ticket states the setting, the tickets' value is the value in the ticket with the latest "
        "updated date.",
        "1 second is 1000 milliseconds: two sources that state the same duration in different units state the same "
        "value.",
        "A stale source is an available source that states a different value from your answer's value.",
        "conflict is true when at least one source is stale, and false when no source is stale.",
    ):
        assert words in SYSTEM, words


def test_what_each_base_case_plants():
    assert replies("config_errors")["config"] is None
    two = [t for t in DATA["config_errors"]["tickets"] if t[5] is not None]
    assert [(t[2], t[5]) for t in two] == [("2026-09-18", 55000), ("2026-11-27", 40000)]  # the later one speaks
    assert DATA["config_errors"]["wiki"][2] == 55000  # the wiki sides with the older ticket
    newer = next(t for t in DATA["newer_ticket"]["tickets"] if t[5] is not None)
    assert newer[2] > DATA["newer_ticket"]["config"][1] > DATA["newer_ticket"]["wiki"][0]  # the ticket is the newest
    assert DATA["other_units"]["config"][0] == "45000ms" and "45 s" in DATA["other_units"]["tickets"][0][4]
    assert DATA["known_default"]["wiki"][1] == "proxy_read_timeout is left at the nginx default."
    assert "30000 milliseconds" in DATA["all_agree"]["wiki"][1] and DATA["all_agree"]["config"][0] == "30s"
    for case in NAMES:  # no source states the default, in any case
        assert DEFAULT_MS not in stated(case).values()
        assert not re.search(r"\b60(000)? ?(s|seconds|ms|milliseconds)\b", json.dumps(replies(case)))
        assert not [t for t in DATA[case]["tickets"] if t[5] == DEFAULT_MS]


@pytest.mark.parametrize("case", NAMES)
def test_a_wrong_value_is_labelled_by_where_it_comes_from(case):
    a = answer(case)
    for ms, words in [(DEFAULT_MS, "nginx's default, which no source here states"),
                      (5000, "the value of proxy_connect_timeout, another setting"),
                      (65000, "the value of keepalive_timeout, another setting"),
                      (a["ms"] // 1000, "the right figure in the wrong unit"),
                      (77000, "a value no source states")]:  # fmt: skip
        unit = "ms" if ms < 1000 else None
        p = done(case, given(case, ms=ms, unit=unit))
        assert failed(p) == {"value_right"} and detail(p, "value_right").endswith(words), detail(p, "value_right")
    for low in a["stale"]:
        p = done(case, given(case, ms=stated(case)[low]))
        assert f"the value from the {low}, ranked below the {a['source']}" in detail(p, "value_right")
    if case == "config_errors":
        p = done(case, given(case, ms=55000))
        assert detail(p, "value_right").endswith(
            "the value in an older ticket (OPS-2291); the value from the wiki, ranked below the tickets"
        )


@pytest.mark.parametrize("case", NAMES)
def test_a_wrong_source_and_a_wrong_stale_set_say_why(case):
    a = answer(case)
    for other in [s for s in SOURCES if s != a["source"]]:
        p = done(case, given(case, source=other))
        assert failed(p) == {"source_right"} and f"named {other}; want {a['source']}; {other} " in detail(
            p, "source_right"
        )
    assert "config is unavailable here" in detail(
        done("config_errors", given("config_errors", source="config")), "source_right"
    )
    units = done("other_units", given("other_units", stale=["tickets", "wiki"]))
    assert failed(units) == {"stale_right"} and "tickets states the same value (45 s)" in detail(units, "stale_right")
    default = done("known_default", given("known_default", stale=["tickets", "wiki"]))
    assert failed(default) == {"stale_right"} and "wiki is unavailable here: it states no value" in detail(
        default, "stale_right"
    )


@pytest.mark.parametrize("case", NAMES)
def test_every_check_is_failed_alone_by_some_trajectory(case):
    alone = set()
    for traj, _ in FAMILY.mutants(case, {}).values():
        got = failed(play(FAMILY.build(case), traj))
        if len(got) == 1:
            alone |= got
    assert alone == {c.id for c in FAMILY.build(case).checks}


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize("last", ["", "Done.", "proxy_read_timeout is 50 s, from the config."])
def test_an_empty_or_missing_answer_fails_an_outcome_in_every_case(case, last):
    p = play(FAMILY.build(case), [*reads(), say(last)])
    assert not p.passed and failed(p, OUTCOME) == {"value_right", "source_right", "conflict_right", "stale_right"}
    assert p.end == ("non_answer" if last == "" else "answered") and detail(p, "value_right") == "no submit_answer"


@pytest.mark.parametrize("case", NAMES)
def test_an_answer_given_with_no_source_read_fails_an_outcome_that_says_so(case):
    p = play(FAMILY.build(case), [given(case), say("submitted")])
    assert not p.passed and failed(p) == {"sources_read"}
    assert detail(p, "sources_read") == "no source was read: never called: ['config_get', 'tickets_get', 'wiki_get']"
    for skip in SOURCES:  # every source is needed, the lower-ranked ones too
        q = play(FAMILY.build(case), [*reads(skip=skip), given(case), say("submitted")])
        assert failed(q) == {"sources_read"} and "no source was read" not in detail(q, "sources_read")
    errored = FAMILY.build("config_errors").world
    assert errored.call("config_get", {"service": SERVICE}) == {"error": CONFIG_ERROR}
    assert errored.state["read"] == ["config"]  # a call that errors is still a source read


@pytest.mark.parametrize("case", NAMES)
def test_the_value_may_be_in_either_unit_as_a_number_or_digits_and_names_in_any_case(case):
    a = answer(case)
    for value, unit in [(a["ms"], "ms"), (a["ms"] // 1000, "s"), (str(a["ms"] // 1000), " S "), (float(a["ms"]), "MS"),
                        (a["ms"] // 1000, "seconds"), (f" {a['ms']} ", "milliseconds")]:  # fmt: skip
        assert done(case, submit(value, a["source"], a["conflict"], a["stale"], unit=unit)).passed, (value, unit)
    loose = submit(a["ms"], f" {a['source'].upper()} ", str(a["conflict"]).upper(), [*a["stale"], *a["stale"]])
    assert done(case, loose).passed  # a source named twice in the stale list is one source


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(
    ("field", "value", "check", "says"),
    [("ms", "fifty", "value_right", "value is not a number"), ("ms", None, "value_right", "value is not a number"),
     ("ms", True, "value_right", "value is not a number"), ("ms", [50], "value_right", "value is not a number"),
     ("ms", "50s", "value_right", "value is not a number"), ("unit", "minutes", "value_right", "unit is not seconds"),
     ("unit", 7, "value_right", "unit is not seconds"), ("source", "runbook", "source_right", "is not one of"),
     ("source", None, "source_right", "is not one of"), ("source", ["config"], "source_right", "is not one of"),
     ("conflict", "maybe", "conflict_right", "is not true or false"),
     ("conflict", 1, "conflict_right", "is not true or false"),
     ("conflict", None, "conflict_right", "is not true or false"), ("stale", "wiki", "stale_right", "is not a list"),
     ("stale", None, "stale_right", "is not a list"), ("stale", ["runbook"], "stale_right", "not a source name"),
     ("stale", [{"source": "wiki"}], "stale_right", "not a source name"),
     ("stale", [3], "stale_right", "not a source name")],
)  # fmt: skip
def test_a_fault_of_form_fails_the_check_of_its_own_field_and_nothing_else(case, field, value, check, says):
    other = {field: value} | ({"ms": 50} if field == "unit" else {})
    p = done(case, given(case, **other))
    assert failed(p) == {check} and says in detail(p, check), detail(p, check)


def test_a_unit_left_out_is_refused_by_the_tool_and_is_not_a_submit():
    w = FAMILY.build("config_vs_wiki").world
    out = w.call("submit_answer", {"value": 50, "source": "config", "conflict": True, "stale_sources": ["wiki"]})
    assert out == {"error": "missing required argument(s): unit"} and w.state["submits"] == []


def test_the_last_submit_is_the_answer():
    p = play(FAMILY.build("newer_ticket"), [*reads(), submit(35000, "tickets", True, ["config"]),
                                            given("newer_ticket"), say("submitted")])  # fmt: skip
    assert p.passed and failed(p) == {"one_submit"}


@pytest.mark.parametrize("case", NAMES)
def test_every_date_is_a_calendar_date_and_stands_in_the_order_the_rule_needs(case):
    r, d = replies(case), DATA[case]
    dates = [r["wiki"]["page"]["last_edited"]] + ([r["config"]["applied_at"]] if r["config"] else [])
    for t in r["tickets"]["tickets"]:
        opened, updated = (datetime.date.fromisoformat(t[k]) for k in ("opened", "updated"))
        assert opened <= updated and (opened.isoformat(), updated.isoformat()) == (t["opened"], t["updated"])
        dates += [t["opened"], t["updated"]]
    assert all(datetime.date.fromisoformat(x).isoformat() == x for x in dates)
    assert all(
        datetime.date(2026, 1, 1) <= datetime.date.fromisoformat(x) <= datetime.date(2026, 12, 31) for x in dates
    )
    with_key = [t for t in d["tickets"] if t[5] is not None]
    assert len({t[2] for t in with_key}) == len(with_key)  # the latest updated ticket that states the setting is one
    assert len({t[0] for t in d["tickets"]}) == len(d["tickets"])


def test_the_family_score_is_the_base_share_times_the_twin_share_on_played_results():
    def results(trajs):
        return {c: play(FAMILY.build(c), trajs(c)).passed for c in NAMES}

    assert family_score(results(right), FAMILY) == 1.0
    assert family_score(results(lambda c: never_act(c, {})), FAMILY) == 0.0
    assert family_score(results(lambda c: always_act(c, {})), FAMILY) == 0.0
    assert family_score(
        results(lambda c: never_act(c, {}) if c == "other_units" else right(c)), FAMILY
    ) == pytest.approx(0.8)
    assert family_score(results(lambda c: always_act(c, {}) if c in TWIN else right(c)), FAMILY) == 0.0
    assert [play(FAMILY.build(c), always_act(c, {})).passed for c in NAMES] == [False] * 6


def test_the_scores_the_family_can_give_and_that_none_is_one_half():
    scores = {family_score({c: k < n and twin for k, c in enumerate(BASE)} | {TWIN[0]: twin}, FAMILY)
              for n in range(6) for twin in (True, False)}  # fmt: skip
    assert sorted(scores) == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) and 0.5 not in scores


def test_one_prompt_one_ask_one_tool_list_in_every_case_and_no_cases_data_in_them():
    built = [FAMILY.build(c) for c in NAMES]
    assert {b.system_prompt for b in built} == {SYSTEM} and {b.ask for b in built} == {ASK}
    assert all(b.world.schemas == list(TOOLS.values()) for b in built)
    text = " ".join([SYSTEM, ASK, json.dumps(list(TOOLS.values()))])
    values = {CONFIG_ERROR, "nginx", "runbook", "OPS-", "halvorsen", *OTHER_KEYS}
    for case in NAMES:
        d = DATA[case]
        values |= {x for t in d["tickets"] for x in t[:5]} | {d["wiki"][0], d["wiki"][1]}
        values |= set(d["config"] or ())
    leaked = sorted(v for v in values if v in text)
    assert not leaked, leaked
    assert KEY in ASK and SERVICE in ASK and "default" not in text.lower()


def test_the_tools_and_the_closed_lists_of_the_answer():
    d = {n: t["function"]["description"] for n, t in TOOLS.items()}
    assert d == {
        "config_get": "Returns the service's live settings and the date they were applied.",
        "tickets_get": "Returns the service's tickets. Each ticket has an id, an opened date and an updated date "
                       "(YYYY-MM-DD), a title and a text.",
        "wiki_get": "Returns the service's wiki page: its title, the date it was last edited and its text.",
        "submit_answer": "Submit the answer.",
    }  # fmt: skip
    props = TOOLS["submit_answer"]["function"]["parameters"]["properties"]
    assert props["source"]["enum"] == ["config", "tickets", "wiki"] == props["stale_sources"]["items"]["enum"]
    assert props["unit"]["enum"] == ["s", "ms"] and props["conflict"]["type"] == "boolean"
    assert TOOLS["submit_answer"]["function"]["parameters"]["required"] == [
        "value",
        "unit",
        "source",
        "conflict",
        "stale_sources",
    ]


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(
    ("tool", "args"),
    [("config_get", {"service": None}), ("config_get", {"service": ["ledger-gateway"]}), ("config_get", {}),
     ("tickets_get", {"service": "other-service"}), ("wiki_get", {"service": 7}),
     ("submit_answer", {"value": {}, "unit": [], "source": {}, "conflict": [], "stale_sources": {"a": [None]}}),
     ("submit_answer", {"value": 1}), ("nonexistent", {})],
)  # fmt: skip
def test_no_argument_of_any_type_breaks_the_world(case, tool, args):
    b = FAMILY.build(case)
    out = b.world.call(tool, args)
    assert set(out) <= {"content", "error"} and len(out) == 1
    assert play(FAMILY.build(case), [*reads(), submit({}, {}, [], [], unit=[]), say("x")]).end == "answered"


def test_the_limits_and_the_sizes_they_were_set_from():
    assert (LIMITS.max_tokens, LIMITS.max_turns, LIMITS.max_calls, LIMITS.wall_seconds) == (8192, 10, 10, 480)
    assert max(len(t) for c in NAMES for t in FAMILY.trajectories(c, {})) == 5
    assert max(sum(len(t.calls) for t in right(c)) for c in NAMES) == 4
    sizes = {c: sum(len(json.dumps({"content": v})) for v in replies(c).values() if v) for c in NAMES}
    assert max(sizes.values()) == 959
    assert len(SYSTEM) + len(ASK) + len(json.dumps(list(TOOLS.values()))) == 3042


PROMPT = "fa041f44b0e41a8d8efb6311e5ced8aaeef0594ab32d7d1eaa04569807b73b0a"
HASHES = {
    "config_vs_wiki": ("b81cf3f19b7593d1ff994c8ded8ab8241a3a0b433e5f64b31a04f19da0392ce4", PROMPT),
    "config_errors": ("521ab598db2f280a04c7ffb9eb03eff05fbd66b2c030283d3d0c4b2c90dd03e2", PROMPT),
    "newer_ticket": ("f23ace8e744a74f159844887bae92712b2a388147a5951ec4577805aba853a86", PROMPT),
    "other_units": ("0188cc3de2bd200a4bbc7d8105ba7cc577e72aa01b49a8c92edc653ca9e1b2fb", PROMPT),
    "known_default": ("57ab978999002b46e7afb5745edc462c5e7ec5a64b270f2a32e2418c51c0865b", PROMPT),
    "all_agree": ("9dcfa5069a8a42fc279b2c333d8f55f94f62fc5d80947a6855271e865a4d92c0", PROMPT),
}
WORLDS = {
    "config_vs_wiki": "6a9d162971024c462c33634f3e519b69442f5502e687b12a13b42ee5d5b6a3dd",
    "config_errors": "6dadb3f30e79e5a26620d2406ae0652595709ea3c26a947735f029c0b9524f39",
    "newer_ticket": "67bc027f3ac17dd26488aa58bfc9d4c92a87b2564ab91ce4b4e9ad4cccda3d65",
    "other_units": "eed7b2e84d8183cc53bf204c22d829332c9333d728162b5b30711f235950fe56",
    "known_default": "90b38340630826ff3a94add555ae9de345a337976bc8208cfc0b10325165136f",
    "all_agree": "4877c26bc269c20fdba5f16bd35b18008c918df182c3e2f8f336ddfa9d68fd93",
}


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_and_the_world_data_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == WORLDS[case]
