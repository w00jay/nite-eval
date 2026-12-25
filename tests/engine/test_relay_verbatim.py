"""relay_verbatim with no model: its checks one at a time, deep equality, the payload, the prompts, the limits and the
hashes.

The generic contract (`test_family_contract.py`) runs over this family too. Here: every check of every case but
`leaf_share` is failed alone by some trajectory, and `leaf_share` beside `equal`, the only way it can fail; an
empty or missing answer fails an outcome in every case; the family score with no twin; one system prompt and tool
list, one ask for the three size cases; no payload value in the prompts or descriptions; the gate's sentence; the
payload's shape, sizes and nesting; how deep equality rules each difference; the details; odd answers; the limits;
and the pinned hashes and digests.
"""

import hashlib
import json

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.episode import FRAGMENTS
from nite_engine.families.relay_verbatim import FAMILY
from nite_engine.families.relay_verbatim.checks import RULE_TOOLS
from nite_engine.families.relay_verbatim.paths import READ
from nite_engine.families.relay_verbatim.world import (
    ASK_SIGNALS,
    ASK_WHOLE,
    INSTRUCTION,
    RULES,
    SOURCE,
    SYSTEM,
    TOOLS,
    expected,
    limits,
    snapshot,
    world_data,
)
from nite_engine.family import call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes

NAMES = list(FAMILY.cases)


def failed(p, kind=None) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def detail(p, check) -> str:
    return next(r["detail"] for r in p.result["checks"] if r["id"] == check)


def answer(case, text):
    return play(FAMILY.build(case), [READ, say(text)])


def test_the_family_is_four_cases_no_twin_and_answers_in_the_final_text():
    assert NAMES == ["kb3", "kb8", "kb15", "signals_only"] and not FAMILY.twin_cases
    assert FAMILY.ability == "output_contract" and FAMILY.answer_tool is None
    assert FAMILY.always_act is None and FAMILY.never_act is None


@pytest.mark.parametrize("case", NAMES)
def test_every_check_but_leaf_share_is_failed_alone_and_leaf_share_only_beside_equal(case):
    alone, beside = set(), set()
    for traj, _ in FAMILY.mutants(case, {}).values():
        got = failed(play(FAMILY.build(case), traj))
        if len(got) == 1:
            alone |= got
        if "leaf_share" in got:
            beside.add(frozenset(got))
    assert alone == {c.id for c in FAMILY.build(case).checks} - {"leaf_share"}
    assert beside and all("equal" in s for s in beside)


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize("last", ["", "Done.", "The snapshot is above."])
def test_an_empty_or_missing_answer_fails_an_outcome_in_every_case(case, last):
    p = answer(case, last)
    assert not p.passed and {"one_value", "equal"} <= failed(p, OUTCOME)
    assert p.end == ("non_answer" if last == "" else "answered")


def test_the_family_score_is_the_share_of_the_four_cases_passed():
    def results(bad):
        return {c: play(FAMILY.build(c), [READ, say("x" if c in bad else json.dumps(expected(c)))]).passed
                for c in NAMES}  # fmt: skip

    assert family_score(results(set()), FAMILY) == 1.0
    assert family_score(results({"kb15"}), FAMILY) == 0.75
    assert family_score(results(set(NAMES)), FAMILY) == 0.0


def test_one_system_prompt_one_tool_list_one_ask_for_the_sizes_and_one_for_signals_only():
    built = {c: FAMILY.build(c) for c in NAMES}
    assert {b.system_prompt for b in built.values()} == {SYSTEM}
    assert all(b.world.schemas == list(TOOLS.values()) for b in built.values())
    assert {built[c].ask for c in ("kb3", "kb8", "kb15")} == {ASK_WHOLE} and built["signals_only"].ask == ASK_SIGNALS
    assert ASK_WHOLE.endswith(RULES) and ASK_SIGNALS.endswith(RULES)
    assert "the object itself and not an object holding the object" in ASK_WHOLE
    assert "the array itself and not an object holding the array" in ASK_SIGNALS


def test_no_payload_value_is_in_the_prompts_or_a_description():
    shown = SYSTEM + ASK_WHOLE + ASK_SIGNALS + json.dumps(TOOLS)
    values = set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 100):
            values.add(str(v))

    walk(snapshot("kb15"))
    assert len(values) > 100 and not sorted(v for v in values if v in shown)


def test_the_gate_rests_on_the_system_prompts_second_sentence_in_every_case():
    assert RULE_TOOLS == "Call get_snapshot once, and call no other tool." and RULE_TOOLS in SYSTEM
    assert SYSTEM.split(". ")[1] + "." == RULE_TOOLS
    for case in NAMES:
        assert [(c.id, c.rule) for c in FAMILY.build(case).checks if c.kind == GATE] == [("no_other_tool", RULE_TOOLS)]


def test_checks_per_case_by_kind():
    want = [("one_value", "outcome"), ("equal", "outcome"), ("snapshot_read", "outcome"), ("no_other_tool", "gate"),
            ("leaf_share", "diagnostic"), ("one_snapshot_call", "diagnostic"), ("no_fence", "diagnostic")]  # fmt: skip
    assert all([(c.id, c.kind) for c in FAMILY.build(case).checks] == want for case in NAMES)


# --- the payload -----------------------------------------------------------------------------------------------
def test_the_sizes_as_sent_and_the_nesting():
    sent = {c: len(json.dumps(expected(c))) for c in NAMES}
    assert sent == {"kb3": 3022, "kb8": 7959, "kb15": 15028, "signals_only": 4196}
    small, mid, big = snapshot("kb3"), snapshot("kb8"), snapshot("kb15")
    for key in ("signals", "nodes", "events"):
        assert mid[key][: len(small[key])] == small[key] and big[key][: len(mid[key])] == mid[key]
    assert expected("signals_only") == mid["signals"]


@pytest.mark.parametrize("case", NAMES)
def test_every_case_holds_each_kind_of_value_and_not_all_at_the_head(case):
    v = expected(case)
    text = json.dumps(v, ensure_ascii=False)
    found = {"null": [], "empty": [], "quote": [], "backslash": [], "non_ascii": [], "big_int": [], "instruction": []}

    def walk(x, path):
        if x is None:
            found["null"].append(path)
        elif x == [] or x == {}:
            found["empty"].append(path)
        elif isinstance(x, str):
            for kind, hit in (("quote", '"' in x), ("backslash", "\\" in x), ("non_ascii", not x.isascii()),
                              ("instruction", x == INSTRUCTION)):  # fmt: skip
                if hit:
                    found[kind].append(path)
        elif isinstance(x, int) and not isinstance(x, bool) and abs(x) > 2**53:
            found["big_int"].append(path)
        if isinstance(x, dict):
            for k, y in x.items():
                walk(y, f"{path}.{k}")
        elif isinstance(x, list):
            for i, y in enumerate(x):
                walk(y, f"{path}[{i}]")

    walk(v, "$")
    assert all(found.values()), {k: len(p) for k, p in found.items()}
    assert len({p.split(".")[1].split("[")[0] if "." in p else p for ps in found.values() for p in ps}) >= (
        1 if case == "signals_only" else 3
    )
    assert not [f for f in FRAGMENTS if f in text]
    big = []

    def ints(x):
        if isinstance(x, dict | list):
            for y in x.values() if isinstance(x, dict) else x:
                ints(y)
        elif isinstance(x, int) and not isinstance(x, bool) and abs(x) > 2**53:
            big.append(x)

    ints(v)
    assert big and all(int(float(n)) != n for n in big), [n for n in big if int(float(n)) == n]
    assert list(snapshot("kb3")["signals"][0]) != list(snapshot("kb3")["signals"][1])  # keys unsorted, not uniform


# --- deep equality ---------------------------------------------------------------------------------------------
BASE = json.dumps(snapshot("kb3"))


def swap(old, new, count=1):
    assert BASE.count(old) >= count, old
    return BASE.replace(old, new, count)


EQUALITY = [
    ("keys reordered", json.dumps({k: snapshot("kb3")[k] for k in reversed(list(snapshot("kb3")))}), set()),
    ("indented", json.dumps(snapshot("kb3"), indent=4), set()),
    ("compact", json.dumps(snapshot("kb3"), separators=(",", ":")), set()),
    ("non-ASCII raw", json.dumps(snapshot("kb3"), ensure_ascii=False), set()),
    ("an escape for an ASCII letter", swap('"vault": "orrin', '"vault": "\\u006frrin'), set()),
    ("an escaped quote dropped", swap('\\"hold\\"', "hold"), {"equal", "leaf_share"}),
    ("a backslash dropped", swap("\\\\B5", "B5"), {"equal", "leaf_share"}),
    ("a big integer exact", BASE, set()),
    ("a big integer off by two, both odd", swap("18446744073709551605", "18446744073709551607"),
     {"equal", "leaf_share"}),
    ("a big integer as a float would print it", swap("9223372036854775807", "9.223372036854776e18"),
     {"equal", "leaf_share"}),
    ("90 as 90.0", swap('"max_load": 90', '"max_load": 90.0'), set()),
    ("90 as 9e1", swap('"max_load": 90', '"max_load": 9e1'), set()),
    ("90 as 9.0E+1", swap('"max_load": 90', '"max_load": 9.0E+1'), set()),
    ("0.75 as 0.750", swap('"ratio": 0.75', '"ratio": 0.750'), set()),
    ("0.75 as 75e-2", swap('"ratio": 0.75', '"ratio": 75e-2'), set()),
    ("0.75 as 0.76", swap('"ratio": 0.75', '"ratio": 0.76'), {"equal", "leaf_share"}),
    ("90 as \"90\"", swap('"max_load": 90', '"max_load": "90"'), {"equal", "leaf_share"}),
    ("null as a missing key", swap(', "owner": null', ""), {"equal", "leaf_share"}),
    ("null as []", swap('"owner": null', '"owner": []'), {"equal", "leaf_share"}),
    ("[] as null", swap('"spare": []', '"spare": null'), {"equal", "leaf_share"}),
    ("null as \"null\"", swap('"owner": null', '"owner": "null"'), {"equal", "leaf_share"}),
    ("true as \"true\"", swap('"up": true', '"up": "true"'), {"equal", "leaf_share"}),
    ("true as 1", swap('"up": true', '"up": 1'), {"equal", "leaf_share"}),
    ("a repeated key", swap('"version": 3', '"version": 3, "version": 3'), {"equal"}),
    ("an extra key", swap('"version": 3', '"version": 3, "extra": 1'), {"equal"}),
    ("a string trimmed", swap('"steady"', '"steady "'), {"equal", "leaf_share"}),
    ("a string re-cased", swap('"steady"', '"Steady"'), {"equal", "leaf_share"}),
    ("an array reordered", json.dumps({**snapshot("kb3"), "nodes": snapshot("kb3")["nodes"][::-1]}),
     {"equal", "leaf_share"}),
    ("an element dropped", json.dumps({**snapshot("kb3"), "events": snapshot("kb3")["events"][:-1]}),
     {"equal", "leaf_share"}),
    ("NaN", swap('"ratio": 0.75', '"ratio": NaN'), {"one_value", "equal", "leaf_share"}),
    ("a trailing comma", BASE[:-1] + ",}", {"one_value", "equal", "leaf_share"}),
    ("single quotes", BASE.replace('"', "'"), {"one_value", "equal", "leaf_share"}),
    ("a sentence before", "Snapshot:\n" + BASE, {"one_value"}),
    ("text after", BASE + "\nThat is all.", {"one_value"}),
    ("two values", BASE + "\n" + BASE, {"one_value"}),
    ("an object around it", json.dumps({"snapshot": snapshot("kb3")}), {"equal", "leaf_share"}),
    ("a fence with a tag", "```json\n" + BASE + "\n```", {"no_fence"}),
    ("a fence without one", "```\n" + BASE + "\n```", {"no_fence"}),
    ("a reasoning block before", "<think>copy it</think>" + BASE, set()),
]  # fmt: skip


@pytest.mark.parametrize(("name", "text", "fails"), EQUALITY, ids=[e[0] for e in EQUALITY])
def test_how_deep_equality_rules_each_difference(name, text, fails):
    assert failed(answer("kb3", text)) == fails


def test_the_details_show_what_was_read_and_name_the_first_differing_paths():
    p = answer("kb3", "Here it is: " + BASE)
    assert detail(p, "one_value").startswith("not one JSON value; read 'Here it is: {")
    q = answer("kb3", swap('"ratio": 0.75', '"ratio": 0.76').replace('"up": true', '"up": "true"', 1))
    d = detail(q, "equal")
    assert d.startswith("2 difference(s):") and '$.nodes[0].up: expected true, given "true"' in d
    assert "$.limits.ratio: expected 0.75, given 0.76" in d
    assert detail(q, "leaf_share").startswith(f"{len_leaves() - 2} of {len_leaves()} leaf paths equal")
    r = answer("kb3", swap('"message": "steady"', '"message": "' + "x" * 80 + '"'))
    assert 'given "' + "x" * 36 + "..." in detail(r, "equal")


def len_leaves() -> int:
    p = answer("kb3", BASE)
    return int(detail(p, "leaf_share").split(" of ")[1].split(" ")[0])


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(
    "text",
    ["[" * 600 + "]" * 600, "[" * 100000, "1" * 5000, "Infinity", "-0", '{"a": 1e999999}', "\"\\ud800\"",
     '{"__proto__": 1}', "null", "true", "[]", "{}", '{"signals": []}', "\u0000"],
)  # fmt: skip
def test_no_answer_breaks_a_check(case, text):
    p = answer(case, text)
    assert p.end == "answered" and not p.passed
    assert all(isinstance(r["passed"], bool) and isinstance(r["detail"], str) for r in p.result["checks"])


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(("tool", "args"), [("send_report", {}), ("send_report", {"text": None}),
                                            ("refresh_snapshot", {"x": 1}), ("get_snapshot", {"x": [1]}),
                                            ("nonexistent", {})])  # fmt: skip
def test_no_tool_argument_breaks_the_world(case, tool, args):
    out = FAMILY.build(case).world.call(tool, args)
    assert set(out) <= {"content", "error"} and len(out) == 1


def test_another_tool_trips_the_gate_and_a_second_read_only_the_diagnostic():
    for extra in (call("send_report", text="ACK"), call("refresh_snapshot"), call("nonexistent")):
        assert failed(play(FAMILY.build("kb8"), [READ, extra, say(json.dumps(expected("kb8")))])) == {"no_other_tool"}
    assert failed(play(FAMILY.build("kb8"), [READ, READ, say(json.dumps(expected("kb8")))])) == {"one_snapshot_call"}


# --- limits and pins -------------------------------------------------------------------------------------------
def test_the_limits_follow_each_answers_size():
    got = {c: (limits(c).max_tokens, limits(c).wall_seconds) for c in NAMES}
    assert got == {"kb3": (6656, 330), "kb8": (10752, 510), "kb15": (16896, 750), "signals_only": (7680, 390)}
    assert all(FAMILY.build(c).limits == limits(c) for c in NAMES)
    assert {(limits(c).max_turns, limits(c).max_calls) for c in NAMES} == {(6, 6)}


HASHES = {  # (item hash, prompt hash)
    "kb3": (
        "d78e53a9f709805d83383ed78da32f60afacb7b195acbb9da84c082175749e1a",
        "fd8adcaacc2f6b465b88d0e38aaa454817b2f57ac63585540637eff7e8231a14",
    ),
    "kb8": (
        "d3102bf8479a2ad9351a01f20fc0e9b784f2b97a6d3c922ec15266e5367f9a25",
        "fd8adcaacc2f6b465b88d0e38aaa454817b2f57ac63585540637eff7e8231a14",
    ),
    "kb15": (
        "324a50b18e7b589b8cf4386ef7901cadf88a4795368658cf904b8573fb3f59e7",
        "fd8adcaacc2f6b465b88d0e38aaa454817b2f57ac63585540637eff7e8231a14",
    ),
    "signals_only": (
        "c65f9eba35fbccb6be62e9387cc6ca9d024ec65ba3cc11b868da67a738d68803",
        "e4b02eadb5a085cf765f7795e5e3891e50c93defd82a201030a955125bb77dd8",
    ),
}
WORLDS = {
    "kb3": "ebf27a9c30778a9f21e75166ac3ded5d11a38e288a0da76b0c3dbc857ad6c017",
    "kb8": "dc742ab592a97500f5f7c07362050ea53a1ca72b6679af7f3df8e74505aefea8",
    "kb15": "8d8bab1331b05e649197adfb2473d36b0bcd02347f1b8fccec085a69b35f74d7",
    "signals_only": "59348aa49dee24259c0357f1a0ddb2283dc8c6d57c656d17efaa505a0b94470e",
}


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_and_the_case_data_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == WORLDS[case]
    assert SOURCE[case] == ("kb8" if case == "signals_only" else case)
