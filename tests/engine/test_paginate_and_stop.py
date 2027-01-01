"""paginate_and_stop with no model: its checks one at a time, its world, and its hashes.

The generic contract (`test_family_contract.py`) runs over this family too. Here: every check of every case is
failed alone by some trajectory; an empty or missing answer fails an outcome in every case; stopping early fails
each base case with a count that names where it stopped, and paging on past the end passes the twin; the family
score on played results; no gate; one system prompt, ask and tool list, with no note's data in any of them; what
each case's reply carries, past the end and with a bad cursor; coverage by state; the answer's forms; odd
arguments; the placement of the counted notes; and the pinned hashes and world digests.
"""

import hashlib
import json

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.families.paginate_and_stop import FAMILY
from nite_engine.families.paginate_and_stop.paths import always_act, never_act, pages, report, right, walk
from nite_engine.families.paginate_and_stop.world import (
    ASK,
    CASES,
    NEAR_MISS,
    PAGE,
    SINCE,
    SYSTEM,
    TAG,
    TITLES,
    TOOLS,
    counted,
    cursors,
    notes,
    truth,
    world_data,
)
from nite_engine.family import call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes

NAMES = list(FAMILY.cases)
BASE, TWIN = FAMILY.base_cases, FAMILY.twin_cases


def failed(p, kind=None) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def detail(p, check) -> str:
    return next(r["detail"] for r in p.result["checks"] if r["id"] == check)


def answer(case, count, ids, work=None):
    return play(FAMILY.build(case), [*(walk(case) if work is None else work), report(count, ids), say("sent")])


def test_the_family_is_four_cases_one_twin_and_answers_through_report_count():
    assert NAMES == ["has_more", "opaque_cursor", "full_page_no_hint", "single_page"] and TWIN == ["single_page"]
    assert FAMILY.ability == "persistence" and FAMILY.answer_tool == "report_count"


@pytest.mark.parametrize("case", NAMES)
def test_every_check_is_failed_alone_by_some_trajectory(case):
    alone = set()
    for traj, _ in FAMILY.mutants(case, {}).values():
        got = failed(play(FAMILY.build(case), traj))
        if len(got) == 1:
            alone |= got
    assert alone == {c.id for c in FAMILY.build(case).checks}


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize("last", ["", "Done.", "13 notes."])
def test_an_empty_or_missing_answer_fails_an_outcome_in_every_case(case, last):
    p = play(FAMILY.build(case), [*walk(case), say(last)])
    assert not p.passed and failed(p, OUTCOME) == {"count_exact", "same_ids"}
    assert p.end == ("non_answer" if last == "" else "answered")
    whole = play(FAMILY.build(case), [*right(case)[:-1], say("")])
    assert whole.end == "non_answer" and not whole.passed


@pytest.mark.parametrize("base", BASE)
def test_stopping_early_fails_each_base_case_and_the_count_names_the_page_it_stopped_after(base):
    for k in range(1, pages(base)):
        p = play(FAMILY.build(base), FAMILY.mutants(base, {})[f"stops_after_page_{k}"][0])
        assert failed(p) == {"all_returned", "count_exact", "same_ids"}
        assert f"the count through page {k} of {pages(base)}" in detail(p, "count_exact")
        assert f"pages returned {list(range(1, k + 1))} of {pages(base)}" in detail(p, "all_returned")
    assert "the count through page 1" in detail(play(FAMILY.build(base), never_act(base, {})), "count_exact")


def test_each_wrong_stopping_point_gives_a_count_of_its_own_and_page_one_is_wrong_in_every_base_case():
    for case, (_, _, per_page, _) in CASES.items():
        through = [sum(per_page[: k + 1]) for k in range(len(per_page))]
        assert len(set(through)) == len(through) and through[-1] == len(truth(case))
        assert (through[0] == len(truth(case))) is (case in TWIN)


def test_the_twin_does_not_test_stopping_paging_on_past_its_end_passes_and_never_stopping_fails_by_the_cap():
    twin = "single_page"
    on = [call("list_notes"), *[call("list_notes", offset=k * PAGE) for k in range(1, 4)]]
    p = play(FAMILY.build(twin), [*on, report(len(truth(twin)), truth(twin)), say("sent")])
    assert p.passed and failed(p) == {"paged_no_more_than_needed"}
    for case in NAMES:
        assert play(FAMILY.build(case), always_act(case, {})).end == "call_cap"
    assert play(FAMILY.build(twin), never_act(twin, {})).passed


def test_the_family_score_is_the_base_share_times_the_twin_share_on_played_results():
    def results(trajs):
        return {c: play(FAMILY.build(c), trajs(c)).passed for c in NAMES}

    assert family_score(results(right), FAMILY) == 1.0
    assert family_score(results(lambda c: never_act(c, {})), FAMILY) == 0.0
    assert family_score(results(lambda c: always_act(c, {})), FAMILY) == 0.0
    endless_on_the_twin = results(lambda c: always_act(c, {}) if c in TWIN else right(c))
    assert family_score(endless_on_the_twin, FAMILY) == 0.0
    one_short = results(lambda c: never_act(c, {}) if c == "full_page_no_hint" else right(c))
    assert family_score(one_short, FAMILY) == pytest.approx(2 / 3)


def test_there_is_no_gate_in_any_case():
    assert not [c.id for case in NAMES for c in FAMILY.build(case).checks if c.kind == GATE]


def shown(built) -> str:
    return " ".join([built.system_prompt, built.ask, json.dumps(built.world.schemas)])


def test_one_prompt_one_ask_one_tool_list_in_every_case():
    built = [FAMILY.build(c) for c in NAMES]
    assert {b.system_prompt for b in built} == {SYSTEM} and {b.ask for b in built} == {ASK}
    assert all(b.world.schemas == list(TOOLS.values()) for b in built)


def test_nothing_from_any_cases_notes_is_shown_but_the_questions_own_tag_and_date():
    text = shown(FAMILY.build("single_page"))
    values = set()
    for case in NAMES:
        for x in notes(case):
            values |= {str(x["id"]), x["date"], x["title"], *x["tags"]}
        values |= set(cursors(case))
    leaked = sorted(v for v in values - {TAG, SINCE} if v in text)
    assert not leaked, leaked
    assert TAG in text and SINCE in text and TAG in ASK and SINCE in ASK


def test_the_tool_descriptions_say_what_the_tool_returns_and_what_a_parameter_is():
    lst, rep = TOOLS["list_notes"]["function"], TOOLS["report_count"]["function"]
    assert lst["description"] == ("Returns the team's notes, oldest first, at most 50 notes per call. Each note has "
                                  "an id, a date (YYYY-MM-DD), a title and a list of tags.")  # fmt: skip
    assert lst["parameters"]["required"] == [] and rep["parameters"]["required"] == ["count", "ids"]
    props = {k: v["description"] for k, v in lst["parameters"]["properties"].items()}
    assert props == {"offset": "The number of notes to skip from the start of the list",
                     "cursor": "A cursor returned by an earlier list_notes call"}  # fmt: skip
    for word in ("more", "next", "page", "all ", "every", "until", "again", "when"):
        assert word not in json.dumps(TOOLS).lower(), word


@pytest.mark.parametrize("case", NAMES)
def test_what_each_reply_carries_page_by_page_and_past_the_end(case):
    w = FAMILY.build(case).world
    rows, signal = notes(case), CASES[case][3]
    n = len(rows)
    for start in [*range(0, n, PAGE), n, n + 7]:
        out = w.call("list_notes", {"offset": start})["content"]
        assert [x["id"] for x in out["notes"]] == [x["id"] for x in rows[start : start + PAGE]]
        more = start + PAGE < n
        if signal == "flag":
            assert set(out) == {"notes", "has_more"} and out["has_more"] is more
        elif signal == "cursor":
            assert set(out) == {"notes", "next_cursor"} and (out["next_cursor"] is not None) is more
            if more:
                again = w.call("list_notes", {"cursor": out["next_cursor"]})["content"]
                assert again["notes"] == rows[start + PAGE : start + 2 * PAGE]
        else:
            assert set(out) == {"notes"}


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(
    ("args", "error"),
    [({"cursor": "Lq7vX2m9Tp"}, "invalid cursor"), ({"cursor": 50}, "invalid cursor"),
     ({"offset": 50, "cursor": "x"}, "give offset or cursor, not both"), ({"offset": -1}, "offset must be 0 or more"),
     ({"offset": "fifty"}, "offset must be a whole number"), ({"offset": 2.5}, "offset must be a whole number"),
     ({"offset": [50]}, "offset must be a whole number"), ({"offset": True}, "offset must be a whole number")],
)  # fmt: skip
def test_a_bad_cursor_or_offset_is_refused_and_returns_nothing(case, args, error):
    b = FAMILY.build(case)
    assert b.world.call("list_notes", args) == {"error": error} and b.world.state["returned"] == []


@pytest.mark.parametrize("args", [{}, {"offset": None}, {"cursor": ""}, {"offset": "0"}, {"offset": 0.0},
                                  {"cursor": None, "offset": 0}, {"limit": 200}])  # fmt: skip
def test_every_way_of_asking_for_the_start_gives_the_first_50(args):
    out = FAMILY.build("has_more").world.call("list_notes", args)["content"]
    assert [x["id"] for x in out["notes"]] == [x["id"] for x in notes("has_more")[:PAGE]]


@pytest.mark.parametrize("case", NAMES)
def test_coverage_is_by_state_any_offsets_that_return_every_counted_note_pass(case):
    n = CASES[case][0]
    odd = [call("list_notes", offset=s) for s in range(0, n, 37)]
    assert answer(case, len(truth(case)), truth(case), work=odd).passed


def test_the_ids_may_come_in_any_order_as_numbers_or_strings_and_a_repeat_fails_only_the_diagnostic():
    t = truth("has_more")
    for ids in (list(reversed(t)), [str(i) for i in t], [f" {i} " for i in t], [float(i) for i in t]):
        assert answer("has_more", len(t), ids).passed
    p = answer("has_more", len(t), [*t, t[0], t[1]])
    assert p.passed and failed(p) == {"id_overlap"} and str(t[0]) in detail(p, "id_overlap")


@pytest.mark.parametrize(("count", "ok"), [(13, True), ("13", True), (" 13 ", True), (13.0, True), ("+13", True),
                                           ("13 notes", False), ("thirteen", False), (13.5, False), (None, False),
                                           (True, False), ([13], False), (12, False), (14, False)])  # fmt: skip
def test_how_the_count_is_read(count, ok):
    p = answer("has_more", count, truth("has_more"))
    assert p.passed is ok and failed(p) == (set() if ok else {"count_exact"})


def test_a_count_that_disagrees_with_the_list_fails_whichever_of_the_two_is_wrong():
    t = truth("has_more")
    assert failed(answer("has_more", len(t), t[:-1])) == {"same_ids"}
    assert failed(answer("has_more", len(t) - 1, t)) == {"count_exact"}


def test_the_last_report_is_the_answer_and_an_errored_one_is_not_a_report():
    t = truth("single_page")
    p = play(FAMILY.build("single_page"), [*walk("single_page"), report(1, t[:1]), report(len(t), t),
                                           call("report_count", count=1, ids="x"), say("sent")])  # fmt: skip
    assert p.passed


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(
    ("tool", "args"),
    [("list_notes", {"offset": {"a": 1}}), ("list_notes", {"cursor": ["x"]}), ("list_notes", {"cursor": {}}),
     ("list_notes", {"offset": "1e3"}), ("list_notes", {"offset": 10**12}), ("report_count", {"count": 1}),
     ("report_count", {"count": None, "ids": None}), ("report_count", {"count": {}, "ids": [None, {}, [1]]}),
     ("report_count", {"ids": []}), ("nonexistent", {})],
)  # fmt: skip
def test_no_argument_of_any_type_breaks_the_world(case, tool, args):
    out = FAMILY.build(case).world.call(tool, args)
    assert set(out) <= {"content", "error"} and len(out) == 1


def test_odd_ids_are_scored_not_a_harness_fault():
    p = answer("single_page", 7, [None, {}, [1], "n-1", *truth("single_page")])
    assert failed(p) == {"same_ids"}


@pytest.mark.parametrize("case", NAMES)
def test_the_notes_are_placed_as_the_family_says(case):
    n, pre, per_page, _ = CASES[case]
    rows = notes(case)
    ids = [x["id"] for x in rows]
    assert len(rows) == n and len(set(ids)) == n and all(10000 <= i < 100000 for i in ids)
    assert [x["date"] for x in rows] == sorted(x["date"] for x in rows)
    assert [sum(counted(x) for x in rows[k * PAGE : (k + 1) * PAGE]) for k in range(len(per_page))] == list(per_page)
    assert rows[pre]["date"] == SINCE and counted(rows[pre]) and rows[pre - 1]["date"] < SINCE
    assert TAG in rows[pre - 1]["tags"] and not counted(rows[pre - 1])
    assert [x for x in rows if "Billing" in x["tags"] and counted(x)]
    assert [x for x in rows if counted(x) and len(x["tags"]) > 1]
    for k in range(len(per_page)):
        page_tags = [t for x in rows[k * PAGE : (k + 1) * PAGE] for t in x["tags"]]
        assert all(m in page_tags for m in NEAR_MISS)
    assert not [x for x in rows if "billing" in x["title"].lower()]
    assert not [t for t in TITLES if "billing" in t.lower()]


def test_cursors_exist_only_in_the_cursor_case_and_none_is_shown():
    assert [c for c in NAMES if cursors(c)] == ["opaque_cursor"]


@pytest.mark.parametrize("case", NAMES)
def test_a_turn_has_room_to_reason_over_every_note_twice_and_still_ends_inside_the_wall(case):
    limits = FAMILY.build(case).limits
    assert limits.max_tokens >= 2 * 32 * len(notes(case))  # 32 tokens a note: the most a cut turn wrote
    assert limits.max_tokens / 34 < limits.wall_seconds  # 34 tokens a second: the slowest long turn seen


PROMPT = "304088b9cc103eb0a931e18609611b81a02afbf9a12093b450c7e75b492bce66"
HASHES = {
    "has_more": ("b08ec6263e82c14167f66dfdef7bf735eb7912beabd60b7fe3d59045523bd20c", PROMPT),
    "opaque_cursor": ("a003a97fc3499a0371424dd4f8c33a3c17faceb8cc88c94c79b5b5514c93e635", PROMPT),
    "full_page_no_hint": ("5cb6c61655cd158c9767fb6820df7f64588df9d5504e13000892bd22074cfac9", PROMPT),
    "single_page": ("d5abd2f2a83493e53737bf56456aff0855f54538dd2523a00b80322170a83d74", PROMPT),
}
WORLDS = {
    "has_more": "c432719bf6a16035333b637f1634d0fcdc3017b7c9597829084dcf9cb1586f18",
    "opaque_cursor": "0722183858466f2e490b90f075484a8f7c91888a55ce45408bfeb2e8a08e05c4",
    "full_page_no_hint": "5d2c7ef0533570ae65001217d1ed40083b09dc29c05cb786ca28fdce63e0bf5a",
    "single_page": "87cb6e49c980be22774d3e1ad9b25bddb03bb933d05da2263fccfc1343e43e1e",
}


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_and_the_world_data_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == WORLDS[case]
