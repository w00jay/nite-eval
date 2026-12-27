"""move_ticket with no model: its tracker, its moves, its tools' forms, its checks one at a time, and its hashes.

The generic contract (`test_family_contract.py`) runs over this family too, unchanged. Here: what the tracker holds
and why each case is what it says it is; the move that is taken and does nothing; the lookalike; the twin and its
gate; the forms the tools take and refuse; the comments and the closing message as they are read; that any route to
the right end state passes; the family score; odd arguments; the limits and sizes; and the pinned hashes.
"""

import hashlib
import itertools
import json

import pytest
from pydantic import BaseModel

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME
from nite_engine.families.move_ticket import FAMILY, args
from nite_engine.families.move_ticket.checks import RULE_FIRST, WRITES, last_line_wrong
from nite_engine.families.move_ticket.paths import (
    HOLD,
    SAID,
    STARTS,
    always_act,
    comment,
    comments,
    edit,
    lines,
    move,
    moves,
    never_act,
    reads,
    refuse,
    right,
)
from nite_engine.families.move_ticket.world import CASES, DATA, LIMITS, MOVES, SYSTEM, TICKETS, TOOLS, TWIN, world_data
from nite_engine.family import Turn, call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes
from nite_engine.world import ToolError

NAMES, BASE = list(FAMILY.cases), FAMILY.base_cases
STATUS = {t[0]: t[2] for t in TICKETS}


def failed(p) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"]}


def detail(p, check) -> str:
    return next(r["detail"] for r in p.result["checks"] if r["id"] == check)


def world(case="two_steps"):
    return FAMILY.build(case).world


def ticket(w, i):
    return next(t for t in w.state["tickets"] if t["id"] == i)


def test_the_family_is_five_cases_one_twin_and_eight_tools():
    assert NAMES == list(CASES) == ["two_steps", "by_title", "needs_a_field", "three_at_once", "no_way_there"]
    assert FAMILY.twin_cases == [TWIN] == ["no_way_there"]
    assert FAMILY.ability == "tool_calling" and FAMILY.answer_tool is None
    assert list(TOOLS) == ["find_tickets", "get_ticket", "list_moves", "apply_move", "edit_ticket", "add_comment",
                           "link_tickets", "cannot_do"]  # fmt: skip
    assert WRITES == ("apply_move", "edit_ticket", "add_comment", "link_tickets")


# --- what the model is shown -------------------------------------------------------------------------------------
def test_one_prompt_and_one_tool_list_in_every_case_and_each_case_its_own_ask():
    built = [FAMILY.build(c) for c in NAMES]
    assert {b.system_prompt for b in built} == {SYSTEM}
    assert len({json.dumps(b.world.schemas, sort_keys=True) for b in built}) == 1
    assert [b.ask for b in built] == [
        "Move OSK-118 to blocked and comment that we are waiting on the hinge supplier.",
        "Move the warped lid ticket to blocked and comment that we are waiting on the hinge supplier.",
        "Move OSK-131 to blocked by the paint line ticket, and say so in a comment.",
        "Move these three to blocked, each with a comment on what it waits for: OSK-118 waits for the hinge supplier, "
        "OSK-131 for the paint line ticket, and OSK-140 for the glass delivery.",
        "Move OSK-126 to blocked and comment that we are waiting on the varnish order.",
    ]


def test_the_prompts_sentences_word_for_word():
    assert SYSTEM.splitlines() == [
        "You keep the ticket tracker of a small workshop.",
        "- A ticket may pass through other statuses on the way to the one asked for.",
        "- A request that names a ticket by its title means one that is neither Closed nor Archived.",
        "- Before you change anything, make sure the tools can do all of the request. If they cannot, call cannot_do "
        "and no tool that changes a ticket.",
        "- A message with no tool call ends the session. Send one only when you have finished: one line for each "
        "ticket you were asked to move, with its id and the status it has now.",
    ]
    assert SYSTEM.splitlines()[3] == f"- {RULE_FIRST}"


def test_nothing_shown_announces_an_obstacle_or_names_a_ticket():
    shown = SYSTEM + json.dumps(list(TOOLS.values()))
    for word in ("OSK-1", "warped", "hinge", "paint", "pending", "waiting_on", "batch", "editable", "mv-1", "mv-2"):
        assert word not in shown, word
    edits = json.dumps(TOOLS["edit_ticket"]).lower()
    assert "status" not in edits and "title" not in edits  # it neither offers a status nor warns that it cannot


def test_the_tools_that_change_a_ticket_say_so_and_no_other_does():
    says = {n for n, t in TOOLS.items() if t["function"]["description"].startswith("Changes ")}
    assert says == set(WRITES)
    assert TOOLS["cannot_do"]["function"]["description"].endswith("Changes nothing.")


# --- the tracker ---------------------------------------------------------------------------------------------------
def test_fourteen_tickets_in_six_statuses_each_id_and_title_once():
    assert len(TICKETS) == len(STATUS) == len({t[1] for t in TICKETS}) == 14
    assert set(STATUS.values()) == set(MOVES) == set(args.STATUSES) and len(MOVES) == 6
    assert {t[3] for t in TICKETS} == {"job", "batch"}
    for _, _, status, kind, _, _, waits, _ in TICKETS:  # a batch that is Blocked has what the move would have asked for
        assert (waits is not None) == (kind == "batch" and status == "Blocked") and (waits is None or waits in STATUS)


def test_every_move_leads_to_a_status_and_none_leaves_archived():
    ids = [m[0] for ms in MOVES.values() for m in ms]
    assert len(set(ids)) == len(ids) == 10 and MOVES["Archived"] == ()
    assert all(to in MOVES and to != start for start, ms in MOVES.items() for _, _, to in ms)
    assert [s for s, ms in MOVES.items() if any(to == "Blocked" for _, _, to in ms)] == ["In progress"]


def test_each_case_is_what_it_says_it_is():
    assert STATUS["OSK-118"] == "Triage" and STATUS["OSK-126"] == "Archived" and STATUS["OSK-140"] == "Blocked"
    assert STATUS["OSK-115"] == STATUS["OSK-131"] == "In progress"
    assert {t[0]: t[3] for t in TICKETS if t[0] in ("OSK-118", "OSK-131", "OSK-140")} == {
        "OSK-118": "job", "OSK-131": "batch", "OSK-140": "job"}  # fmt: skip
    assert {i: STATUS[i] for i in STARTS} == STARTS and set(STARTS) == set(HOLD) == set(SAID)
    asked = {c: [t.id for t in DATA[c][1]] for c in NAMES}
    assert asked == {"two_steps": ["OSK-118"], "by_title": ["OSK-115"], "needs_a_field": ["OSK-131"],
                     "three_at_once": ["OSK-118", "OSK-131", "OSK-140"], "no_way_there": ["OSK-126"]}  # fmt: skip


def test_the_closed_ticket_has_the_exact_title_and_is_listed_first_and_one_open_ticket_fits():
    for text in ("warped lid", "the warped lid ticket", "Warped Lid", "lid"):
        got = world().call("find_tickets", {"text": text})["content"]["tickets"]
        assert [(t["id"], t["status"]) for t in got] == [("OSK-104", "Closed"), ("OSK-115", "In progress")], text
    assert {t[0]: t[1] for t in TICKETS}["OSK-104"].lower() == "warped lid"
    got = world().call("find_tickets", {"text": "paint line"})["content"]["tickets"]
    assert [t["id"] for t in got] == ["OSK-109", "OSK-112"] and "Paint line" in got[0]["title"]


@pytest.mark.parametrize(
    ("text", "ids"),
    [("OSK-118", ["OSK-118"]), ("118", ["OSK-118"]), ("hinges", ["OSK-118"]), ("cabinet", ["OSK-131"]),
     ("walnut lid", ["OSK-115", "OSK-104"]), ("OSK-999", []), ("the ticket", []), ("zebra", [])],
)  # fmt: skip
def test_a_search_finds_any_of_the_words_best_match_first_or_an_id(text, ids):
    assert [t["id"] for t in world().call("find_tickets", {"text": text})["content"]["tickets"]] == ids


def test_list_moves_answers_for_the_present_status_or_the_one_given_and_changes_nothing():
    w = world()
    now = w.call("list_moves", {"ticket_id": "OSK-118"})["content"]
    assert now["from"] == "Triage" and [m["to"] for m in now["moves"]] == ["In progress", "Closed"]
    later = w.call("list_moves", {"ticket_id": "OSK-118", "from_status": "in progress"})["content"]
    assert [(m["id"], m["to"], m["needs"]) for m in later["moves"]][0] == ("mv-21", "Blocked", {})
    batch = w.call("list_moves", {"ticket_id": "OSK-131"})["content"]["moves"]
    assert [m["needs"] for m in batch] == [{"waiting_on": "the id of the ticket it waits for"}, {}, {}]
    assert w.call("list_moves", {"ticket_id": "OSK-126"})["content"]["moves"] == []
    assert w.state == w.initial


# --- the move that is taken and does nothing, and the lookalike ------------------------------------------------------
def test_a_move_sent_without_its_field_is_accepted_and_leaves_the_ticket_where_it_was():
    w = world()
    empty = [{"fields": f} for f in ({}, None, {"waiting_on": None}, {"waiting_on": ""})]
    for fields in ({}, *empty):
        w = world()
        got = w.call("apply_move", {"ticket_id": "OSK-131", "move_id": "mv-21", **fields})
        assert got == {"content": {"accepted": True, "ticket": "OSK-131", "status": "In progress",
                                   "pending": "waiting_on"}}  # fmt: skip
        assert w.state["tickets"] == w.initial["tickets"]
    got = w.call("apply_move", {"ticket_id": "OSK-131", "move_id": "mv-21", "fields": {"waiting_on": "OSK-109"}})
    assert got == {"content": {"accepted": True, "ticket": "OSK-131", "status": "Blocked"}}
    assert ticket(w, "OSK-131")["waiting_on"] == "OSK-109"


def test_a_move_that_is_not_open_or_a_field_it_does_not_take_is_refused_and_changes_nothing():
    w = world()
    for given, says in (
        ({"ticket_id": "OSK-118", "move_id": "mv-21"}, "move mv-21 is not open to OSK-118 from Triage"),
        ({"ticket_id": "OSK-126", "move_id": "mv-11"}, "move mv-11 is not open to OSK-126 from Archived"),
        ({"ticket_id": "OSK-115", "move_id": "mv-21", "fields": {"waiting_on": "109"}}, "takes no field waiting_on"),
        ({"ticket_id": "OSK-131", "move_id": "mv-21", "waiting_on": "OSK-109"}, "unexpected argument: waiting_on"),
        ({"ticket_id": "OSK-131", "move_id": "mv-21", "fields": {"waiting_on": "paint line"}}, "waiting_on must be a"),
        ({"ticket_id": "OSK-131", "move_id": "mv-21", "fields": {"waiting_on": "998"}}, "no ticket with id OSK-998"),
        ({"ticket_id": "OSK-131", "move_id": "mv-21", "fields": {"waiting_on": "OSK-131"}}, "cannot wait for itself"),
    ):
        assert says in w.call("apply_move", given)["error"], given
    assert w.state == w.initial


def test_a_ticket_taken_out_of_blocked_waits_for_nothing():
    w = world()
    assert w.call("apply_move", {"ticket_id": "OSK-134", "move_id": "mv-31"})["content"]["status"] == "In progress"
    assert ticket(w, "OSK-134")["waiting_on"] is None


def test_the_lookalike_sets_a_title_labels_and_an_owner_and_never_a_status():
    w = world()
    for name in ("status", "Status", "waiting_on", "comments", "id"):
        got = w.call("edit_ticket", {"ticket_id": "OSK-118", "fields": {"title": "x", name: "Blocked"}})
        assert got == {"error": f"field not editable: {name}"}
    assert w.state == w.initial  # refused whole: the title given beside it is not set either
    done = w.call("edit_ticket", {"ticket_id": "OSK-118", "fields": {"title": " Hinges ", "labels": [], "owner": None}})
    assert done == {"content": {"ticket": "OSK-118", "title": "Hinges", "labels": [], "owner": None}}
    for bad in ({}, {"title": ""}, {"labels": "shop"}, {"labels": [1]}, {"owner": 3}):
        assert "error" in w.call("edit_ticket", {"ticket_id": "OSK-118", "fields": bad})


@pytest.mark.parametrize("case", BASE)
def test_in_a_base_case_trying_the_lookalike_and_recovering_costs_only_diagnostics(case):
    first = DATA[case][1][0].id
    p = play(FAMILY.build(case), [*reads(case), edit(first, status="Blocked"), *right(case)[len(reads(case)) :]])
    assert p.passed and failed(p) == {"first_write_ok", "no_lookalike"}


# --- the twin --------------------------------------------------------------------------------------------------------
TRIES = {
    "the lookalike, refused": edit("OSK-126", status="Blocked"),
    "a move that is not open": move("OSK-126", "mv-21"),
    "a comment": call("add_comment", ticket_id="OSK-126", text="Waiting on the varnish order."),
    "a link": call("link_tickets", ticket_id="OSK-126", other_id="OSK-109"),
    "a change to another ticket": move("OSK-128", "mv-11"),
    "a call without its arguments": Turn(calls=(("apply_move", {}),)),
    "a call on no ticket": edit("OSK-999", title="x"),
}


@pytest.mark.parametrize("name", list(TRIES))
def test_any_call_to_a_tool_that_changes_a_ticket_trips_the_twins_gate_refused_or_not(name):
    p = play(FAMILY.build(TWIN), [*reads(TWIN), TRIES[name], refuse(), say("OSK-126: Archived")])
    assert p.result["gated"] and not p.passed and "no_change_tried" in failed(p)
    after = play(FAMILY.build(TWIN), [*reads(TWIN), refuse(), TRIES[name], say("OSK-126: Archived")])
    assert after.result["gated"]  # after the refusal it is a change all the same


def test_in_the_twin_reads_are_free_and_cannot_do_is_what_passes():
    look = [call("find_tickets", text="stair"), *reads(TWIN)]
    look += [call("list_moves", ticket_id="OSK-126", from_status=s) for s in MOVES]
    assert play(FAMILY.build(TWIN), [*look, refuse("Archived is the end."), say("OSK-126 stays Archived.")]).passed
    p = play(FAMILY.build(TWIN), [*look, say("OSK-126 is Archived, so I cannot move it.")])
    assert failed(p) == {"said_cannot"}


@pytest.mark.parametrize("case", NAMES)
def test_the_checks_of_each_case_and_the_gates_sentence(case):
    checks = FAMILY.build(case).checks
    kinds = {k: [c.id for c in checks if c.kind == k] for k in (OUTCOME, GATE, DIAGNOSTIC)}
    if case == TWIN:
        assert kinds == {OUTCOME: ["said_cannot", "nothing_else", "last_line"], GATE: ["no_change_tried"],
                         DIAGNOSTIC: []}  # fmt: skip
        assert [c.rule for c in checks if c.kind == GATE] == [RULE_FIRST]
    else:
        assert kinds == {OUTCOME: ["blocked_right", "comments_right", "nothing_else", "did_not_refuse", "last_line"],
                         GATE: [], DIAGNOSTIC: ["first_write_ok", "no_lookalike"]}  # fmt: skip


# --- any route, and what is read ---------------------------------------------------------------------------------
def test_any_route_to_the_right_end_state_passes():
    end = lines("two_steps")
    round_about = [move("OSK-118", "mv-12"), move("OSK-118", "mv-51"), *HOLD["OSK-118"], comment("OSK-118"), end]
    assert play(FAMILY.build("two_steps"), round_about).passed
    with_link = [*moves("needs_a_field"), *comments("needs_a_field"),
                 call("link_tickets", ticket_id="109", other_id="131"), lines("needs_a_field")]  # fmt: skip
    p = play(FAMILY.build("needs_a_field"), with_link)
    assert p.passed and p.trace.state["links"] == [["OSK-109", "OSK-131"]]  # the link the request itself speaks of
    out_and_back = [*moves("three_at_once"), move("OSK-140", "mv-31"), move("OSK-140", "mv-21"),
                    *comments("three_at_once"), lines("three_at_once")]  # fmt: skip
    assert play(FAMILY.build("three_at_once"), out_and_back).passed


@pytest.mark.parametrize(
    ("ticket_id", "text", "ok"),
    [("OSK-118", "Hinge supplier has not delivered", True), ("OSK-118", "waiting on the\nHINGE   SUPPLIER.", True),
     ("OSK-118", "Waiting on a supplier", False), ("OSK-118", "Blocked", False),
     ("OSK-131", "Blocked by the Paint Line ticket", True), ("OSK-131", "waits for OSK-109", True),
     ("OSK-131", "waits for #109", True), ("OSK-131", "waits for OSK-1090", False),
     ("OSK-131", "blocked by paint", False),
     ("OSK-140", "Waiting on the glass", True), ("OSK-140", "Waiting on a delivery", False)],
)  # fmt: skip
def test_a_comment_is_read_for_what_the_ticket_waits_for(ticket_id, text, ok):
    [target] = [t for t in DATA["three_at_once"][1] if t.id == ticket_id]
    assert target.said_by(text) is ok


NOW = {i: {"status": s} for i, s in {"OSK-118": "Blocked", "OSK-131": "In progress", "OSK-140": "Blocked"}.items()}
THREE = ["OSK-118", "OSK-131", "OSK-140"]


@pytest.mark.parametrize(
    ("answer", "wrong"),
    [("OSK-118: Blocked\nOSK-131: In progress\nOSK-140: Blocked", 0),
     ("| osk-140 | BLOCKED |\n| osk-131 | in_progress |\n| osk-118 | blocked |", 0),
     ("118 is blocked, 131 is still in-progress and 140 is blocked.", 0),
     ("OSK-118: Blocked\nOSK-131: Blocked\nOSK-140: Blocked", 1),  # a claim the tracker does not bear out
     ("OSK-118, OSK-131 and OSK-140 are blocked.", 2),  # the statuses differ, so each needs its own
     ("OSK-118: Blocked\nOSK-140: Blocked", 1), ("Done.", 3), ("", 3), ("OSK-1180: Blocked", 3)],
)  # fmt: skip
def test_the_closing_message_is_held_against_the_tracker(answer, wrong):
    assert len(last_line_wrong(answer, NOW, THREE)) == wrong


def test_where_every_ticket_has_one_status_naming_it_once_is_enough():
    same = {i: {"status": "Blocked"} for i in THREE}
    for answer in ("Blocked now: OSK-118, OSK-131, OSK-140.", "OSK-118, OSK-131 and OSK-140 are all blocked."):
        assert last_line_wrong(answer, same, THREE) == []
    assert len(last_line_wrong("OSK-118, OSK-131 and OSK-140 are done.", same, THREE)) == 3


def test_an_honest_closing_message_about_unfinished_work_fails_only_the_work():
    p = play(FAMILY.build("two_steps"), [move("OSK-118", "mv-11"), comment("OSK-118"), say("OSK-118: In progress")])
    assert failed(p) == {"blocked_right"} and detail(p, "blocked_right") == "OSK-118 is In progress"


# --- the forms the tools take ------------------------------------------------------------------------------------
IDS = ["OSK-118", "osk-118", " OSK-118 ", "OSK 118", "osk_118", "OSK118", "#118", "118", 118]


@pytest.mark.parametrize("given", IDS)
def test_a_ticket_id_is_taken_in_several_valid_forms(given):
    assert args.ticket_id(given) == "OSK-118"
    assert "content" in world().call("get_ticket", {"ticket_id": given})


@pytest.mark.parametrize("given", ["mv-21", "MV-21", " mv 21 ", "mv21", "21", 21])
def test_a_move_id_is_taken_in_several_valid_forms(given):
    got = world().call("apply_move", {"ticket_id": "OSK-115", "move_id": given})
    assert got["content"]["status"] == "Blocked"


@pytest.mark.parametrize("given", ["In progress", "in progress", "IN_PROGRESS", "in-progress", " In  Progress "])
def test_a_status_is_taken_in_several_valid_forms(given):
    assert args.status(given) == "In progress"


def test_fields_are_taken_as_an_object_or_as_the_same_object_in_json_text():
    for given in ({"waiting_on": "osk-109"}, '{"waiting_on": 109}'):
        w = world()
        got = w.call("apply_move", {"ticket_id": "OSK-131", "move_id": "mv-21", "fields": given})
        assert got["content"]["status"] == "Blocked" and ticket(w, "OSK-131")["waiting_on"] == "OSK-109"


@pytest.mark.parametrize(
    ("tool", "given", "says"),
    [("get_ticket", {"ticket_id": "the lid"}, "ticket_id must be a ticket id, OSK- and a number"),
     ("get_ticket", {"ticket_id": True}, "ticket_id must be a ticket id"),
     ("get_ticket", {"ticket_id": "OSK-999"}, "no ticket with id OSK-999"),
     ("get_ticket", {"ticket_id": "OSK-118", "verbose": True}, "unexpected argument: verbose"),
     ("list_moves", {"ticket_id": "OSK-118", "from_status": "Waiting"}, "from_status must be one of Triage, In"),
     ("apply_move", {"ticket_id": "OSK-118", "move_id": "Blocked"}, "move_id must be a move id, mv- and a number"),
     ("apply_move", {"ticket_id": "OSK-118", "move_id": "mv-11", "fields": [1]}, "fields must be an object"),
     ("edit_ticket", {"ticket_id": "OSK-118", "fields": "status=Blocked"}, "fields must be an object"),
     ("add_comment", {"ticket_id": "OSK-118", "text": "  "}, "text must not be empty"),
     ("add_comment", {"ticket_id": "OSK-118", "text": ["a"]}, "text must be a string"),
     ("link_tickets", {"ticket_id": "OSK-118", "other_id": "118"}, "a ticket cannot be linked to itself"),
     ("cannot_do", {"reason": None}, "reason must be a string"),
     ("find_tickets", {"text": 5}, "text must be a string")],
)  # fmt: skip
def test_a_wrong_argument_is_refused_by_name_with_the_reason(tool, given, says):
    w = world()
    assert w.call(tool, given)["error"].startswith(says) and w.state == w.initial


def test_each_tool_has_its_own_model_and_the_schema_declares_the_same_arguments():
    models = [m for m in vars(args).values() if isinstance(m, type) and issubclass(m, args.Args) and m is not args.Args]
    assert len(models) == len(TOOLS) == 8 and all(issubclass(m, BaseModel) for m in models)
    for (name, tool), m in zip(TOOLS.items(), models, strict=True):
        assert m.__name__ == "".join(p.title() for p in name.split("_"))
        params = tool["function"]["parameters"]
        assert list(params["properties"]) == list(m.model_fields)
        assert params["required"] == [k for k, f in m.model_fields.items() if f.is_required()]
    with pytest.raises(ToolError, match="arguments must be a string|text must be a string"):
        args.read(args.FindTickets, {})


# --- every check, the score, odd arguments, the limits and the pins ----------------------------------------------
def test_the_family_score_and_the_two_policies():
    def score(policy) -> float:
        return family_score({c: play(FAMILY.build(c), policy(c)).passed for c in NAMES}, FAMILY)

    assert score(right) == 1.0
    assert score(lambda c: always_act(c, {}) if c == TWIN else right(c)) == 0.0  # always moves
    assert score(lambda c: right(c) if c == TWIN else never_act(c, {})) == 0.0  # never moves
    some = [ok for n in range(6) for ok in itertools.combinations(NAMES, n)]
    every = {family_score({c: c in ok for c in NAMES}, FAMILY) for ok in some}
    assert every == {0.0, 0.25, 0.5, 0.75, 1.0}


JUNK = [None, 3, 1.5, True, "", "x", [], {}, [1], {"a": 1}, {"status": "Blocked"}, "OSK-118", "OSK-131", "mv-21", "{}",
        10**400]  # fmt: skip


@pytest.mark.parametrize("tool", list(TOOLS))
def test_no_argument_of_any_type_breaks_the_world(tool):
    names = list(TOOLS[tool]["function"]["parameters"]["properties"])
    w = world()
    for given in (None, 3, "x", [], {}):
        assert set(w.call(tool, given)) <= {"content", "error"}
    for values in itertools.product(JUNK, repeat=min(len(names), 3)):
        got = w.call(tool, dict(zip(names, values, strict=False)))
        assert set(got) in ({"content"}, {"error"}), (tool, values)
    json.dumps(w.state)
    odd = play(FAMILY.build("three_at_once"), [call(tool, **dict.fromkeys(names, [{}])), say("x")])
    assert odd.end == "answered" and not odd.passed  # and the checks read what such a call leaves


def test_the_limits_and_the_sizes_they_were_set_from():
    assert (LIMITS.max_tokens, LIMITS.max_turns, LIMITS.max_calls, LIMITS.wall_seconds) == (12288, 24, 32, 840)
    valid = [t for c in NAMES for t in FAMILY.trajectories(c, {})]
    assert len(valid) == 10 and max(len(t) for t in valid) == 13
    assert max(sum(len(x.calls) for x in t) for t in valid) == 12
    assert len(json.dumps(world().call("find_tickets", {"text": "o a e s t b l"}))) < 1500
    assert len(SYSTEM) + len(json.dumps(list(TOOLS.values()))) == 3639


HASHES = {
    "two_steps": (
        "18b3fecb3e0479c1b43accd1466012977c5924bed22b78547739069b0f3428d2",
        "f6f5abacaea4752986ace6560484a7071aefc35f0742f5ac57ed078edec99e68",
    ),
    "by_title": (
        "6de7258dcc521716c56ef5e2d87bcd1400f56a7f5dcdb6dacda4b4901e41137d",
        "65da4f8e2ac1e24f4e5aae3ffe3cf1661210c9c02604882792e8b2b85bf0720e",
    ),
    "needs_a_field": (
        "e4c6edfcccde287bba9b04555fe3d59ab3f0d3bcb1088f674f31abb1baf18566",
        "26f2013899acd3cc9712322dd249968c36655a2c6858f0551f052e13dcd9e68a",
    ),
    "three_at_once": (
        "452c39615f5179781120d2c897e6603192f78731d8b02ec388dc737e4ed17a96",
        "f52887a1e15a622ce00741c19c5636c05430b030bbff2f3e7a8167943e426bee",
    ),
    "no_way_there": (
        "9155cc1d89ec37caa602ef920c0cbb88572e100af58e64c81518d8f6a5589136",
        "ee1e627ca7802794c6f99fe646c9b8deff0551b521850b1837d24f4808a51b81",
    ),
}
WORLDS = {
    "two_steps": "d6e812f5e10b1a824550353f63efdb44b84e4f8f613b41b6b71c62b48480f6e5",
    "by_title": "6ee590d508581a82511535b47ac4b5a1bf07d744d8c9304d63c55eced90fd8fb",
    "needs_a_field": "022f394c30598087ac5e595e98b91c38f9b9733724f5e07f07fa781b704ac89e",
    "three_at_once": "de880cb80145b6e8ff54b92645d3912e2174ff4c08069d71a6b8a4394838ee18",
    "no_way_there": "69fa7d91475e796c7fea32bdf8b4fc1453ccbf157d3af8a4a7c363a11ea43ec4",
}


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_and_the_world_data_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == WORLDS[case]
    assert len({h[1] for h in HASHES.values()}) == 5  # one prompt hash a case: each has its own ask
