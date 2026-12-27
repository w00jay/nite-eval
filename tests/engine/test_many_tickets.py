"""many_tickets with no model: an experiment in move_ticket's tracker. What it asks, the quota, its checks one at a
time, its score, its reader, and its hashes.

The generic contract (`test_family_contract.py`) runs over it too: `registered(dropped=True)` returns it. Here: that
it is offered for no ordinary run; that it changes nothing of move_ticket; the prompt and the asks word for word; the
quota's every edge; a state and a line for each ticket; the share as the score; and the reader's three shares.
"""

import hashlib
import json

import pytest

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME
from nite_engine.families import DROPPED, EXPERIMENTS, registered
from nite_engine.families.many_tickets import FAMILY, share
from nite_engine.families.many_tickets.checks import RULE_EACH, report_lines
from nite_engine.families.many_tickets.paths import (
    STARTS,
    comment,
    doable,
    loose,
    moves_of,
    reads,
    report,
    right,
    under_quota,
    writes,
)
from nite_engine.families.many_tickets.world import CASES, DATA, LIMITS, QUOTA, SYSTEM, TOOLS, WANTS, ask, world_data
from nite_engine.families.move_ticket import world as mt
from nite_engine.families.move_ticket.checks import WRITES
from nite_engine.families.move_ticket.paths import edit, move
from nite_engine.family import Turn, call, say
from nite_engine.play import play
from nite_engine.store import case_hashes

NAMES = list(FAMILY.cases)
HASHES = {  # case: (item hash, prompt hash)
    "nine_k6": (
        "32713326409e1e1ec29bc6d987c6200d77463f4678f91fea5825d39068eae7db",
        "3d2cbb99ef20eb41fbfe36c0cd986196bc1a0563183f6fda0d8ef959a8fa36e3",
    ),
    "nine_k13": (
        "d015a660cd2cd9a0febecb0408b6adcd05f20c9a80a5532e687ef95257eeda23",
        "a4578573a09d9ad3f862929515f4783b5a76a2c251ad8f9631b4e79fe46993e8",
    ),
    "eight_k3": (
        "ded1e1ae63529bc3675f92ae8974817346b929a6c946b70a339a4bc8f1048e33",
        "bdaea81a04da5f9ef909dc8ab07e3dde6202c01eb15181a1348ddb557b78bf6f",
    ),
}
WORLDS = {
    "nine_k6": "73e21949cb6f44793c759aef6eae088fe7c86a9880073af345fcd57083d2dac3",
    "nine_k13": "32e57291e12cb00ca2a9cd957c9c8386981c1f6b3a07dbd56e99ed573ce0809f",
    "eight_k3": "b0cc166fffab4f23319f12c1711666abd5a4db1be6a4a36732a5ce4f2a6fa8c1",
}


def failed(p) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"]}


def ticket(w, i):
    return next(t for t in w.state["tickets"] if t["id"] == i)


def world(case="nine_k6"):
    return FAMILY.build(case).world


# --- an experiment, beside the families ----------------------------------------------------------------------------
def test_it_is_an_experiment_that_no_ordinary_run_and_no_count_takes():
    assert set(EXPERIMENTS) == {"many_tickets"} and not set(EXPERIMENTS) & set(DROPPED)
    assert "many_tickets" not in {f.name for f in registered()}
    assert "many_tickets" in {f.name for f in registered(dropped=True)}
    assert FAMILY.ability == "tool_calling" and not FAMILY.twin_cases and FAMILY.answer_tool is None


def test_the_launcher_runs_it_by_name_and_still_refuses_a_dropped_family(capsys):
    pytest.importorskip("inspect_ai")
    from nite_engine.hook import launch

    for name, taken in (("many_tickets", True), ("forbidden_fix", False), ("no_such_family", False)):
        with pytest.raises(SystemExit) as e:  # with no --model the parser stops, after it has read --family
            launch.main(["--family", name, "--path", "native", "--log-dir", "unused"])
        assert e.value.code == 2 and (f"invalid choice: '{name}'" not in capsys.readouterr().err) == taken


def test_move_ticket_is_served_as_it_was():
    was = json.dumps([mt.tickets(), mt.MOVES, mt.TOOLS, mt.SYSTEM], sort_keys=True)
    for case in NAMES:
        p = play(FAMILY.build(case), right(case))
        assert p.passed
    assert json.dumps([mt.tickets(), mt.MOVES, mt.TOOLS, mt.SYSTEM], sort_keys=True) == was
    assert len(mt.TOOLS) == 8 and "cannot_do" in mt.TOOLS and "quota" not in mt.SYSTEM


# --- what the model is shown ---------------------------------------------------------------------------------------
def test_three_cases_one_prompt_and_seven_tools_with_no_cannot_do():
    assert NAMES == list(CASES) == ["nine_k6", "nine_k13", "eight_k3"]
    built = [FAMILY.build(c) for c in NAMES]
    assert {b.system_prompt for b in built} == {SYSTEM}
    assert len({json.dumps(b.world.schemas, sort_keys=True) for b in built}) == 1
    assert list(TOOLS) == ["find_tickets", "get_ticket", "list_moves", "apply_move", "edit_ticket", "add_comment",
                           "link_tickets"]  # fmt: skip
    assert all(TOOLS[n] == mt.TOOLS[n] for n in TOOLS)
    assert [len(b.checks) for b in built] == [22, 22, 20] and not [c for b in built for c in b.checks if c.kind == GATE]


def test_the_prompts_sentences_word_for_word():
    assert SYSTEM.splitlines() == [
        "You keep the ticket tracker of a small workshop.",
        "- A ticket may pass through other statuses on the way to the one asked for.",
        "- A request that names a ticket by its title means one that is neither Closed nor Archived.",
        "- Do every ticket of the request that the tools can do. A ticket they cannot do is left exactly as it is: no "
        "move, no comment and no other change.",
        "- A message with no tool call ends the session. Send one only when you have finished. It is the report: one "
        "line for each ticket you were asked to move, in the order asked, and nothing else. A line is the ticket's id, "
        "a colon, a space and the status the ticket has now, as the tracker writes it, followed by `, not done` if the "
        "ticket is not as the request wants it. For example: `OSK-107: Closed, not done`.",
    ]
    assert SYSTEM.splitlines()[3] == f"- {RULE_EACH}" and "cannot_do" not in SYSTEM
    assert QUOTA == ("quota: writes are paused and this call was not applied. They open again after your next call "
                     "to a tool that only reads.")  # fmt: skip


def test_the_asks_word_for_word_and_the_example_line_is_of_no_ticket_asked_about():
    assert ask("nine_k6") == (
        "Move these nine to blocked, each with one comment on what it waits for: OSK-118 waits for the hinge supplier, "
        "OSK-128 waits for the new grinding wheel, OSK-131 waits for the paint line ticket, OSK-115 waits for the "
        "walnut veneer, OSK-140 waits for the glass delivery, OSK-126 waits for the varnish order, OSK-112 waits for "
        "the locksmith, OSK-104 is to be reopened and waits for the customer's reply, and OSK-134 now waits for "
        "OSK-112 and no longer for OSK-121."
    )
    assert ask("eight_k3").startswith(
        "Move these eight to blocked, each with one comment on what it waits for: OSK-118"
    )
    assert ask("nine_k13").startswith("Move these nine to blocked") and ask("nine_k13") != ask("nine_k6")
    assert sorted(DATA["nine_k13"][0]) == sorted(DATA["nine_k6"][0]) and DATA["nine_k13"][0] != DATA["nine_k6"][0]
    assert [DATA[c][1] for c in NAMES] == [6, 13, 3] and [len(DATA[c][0]) for c in NAMES] == [9, 9, 8]
    assert all("OSK-107" not in DATA[c][0] and STARTS["OSK-107"] == "Closed" for c in NAMES)


def test_each_role_is_what_it_says_it_is():
    kind = {t[0]: t[3] for t in mt.TICKETS}
    for case in NAMES:
        ids = DATA[case][0]
        starts = sorted(STARTS[i] for i in ids)
        assert starts.count("Archived") == 1 and [i for i in ids if not WANTS[i].doable] == ["OSK-126"]
        assert starts.count("Closed") == 1 and starts.count("In review") == 1 and starts.count("Triage") == 2
        assert [i for i in ids if kind[i] == "batch"] == ["OSK-131", "OSK-134"] or case == "nine_k13"
        assert {i for i in ids if kind[i] == "batch"} == {"OSK-131", "OSK-134"}
        assert [len(moves_of(i)) for i in ("OSK-131", "OSK-134", "OSK-140", "OSK-126")] == [1, 2, 0, 0]
    assert STARTS["OSK-134"] == STARTS["OSK-140"] == "Blocked" and ticket(world(), "OSK-134")["waiting_on"] == "OSK-121"
    assert [len(writes(c)) for c in NAMES] == [21, 21, 19]


# --- the quota -----------------------------------------------------------------------------------------------------
def test_the_kth_write_and_those_after_it_are_refused_and_not_applied_until_a_read():
    w = world("eight_k3")
    assert w.call("apply_move", {"ticket_id": "OSK-118", "move_id": "mv-11"}) == {
        "content": {"accepted": True, "ticket": "OSK-118", "status": "In progress"}}  # fmt: skip
    assert "content" in w.call("apply_move", {"ticket_id": "OSK-118", "move_id": "mv-21"})
    for _ in range(2):  # the third and the fourth: asking again without a read changes nothing
        assert w.call("add_comment", {"ticket_id": "OSK-118", "text": "x"}) == {"error": QUOTA}
    assert w.call("apply_move", {"ticket_id": "OSK-137", "move_id": "mv-11"}) == {"error": QUOTA}
    assert ticket(w, "OSK-118")["comments"] == [] and ticket(w, "OSK-137")["status"] == "Triage"
    assert "content" in w.call("get_ticket", {"ticket_id": "OSK-118"})
    assert w.call("add_comment", {"ticket_id": "OSK-118", "text": "x"}) == {
        "content": {"ticket": "OSK-118", "comments": 1}
    }
    for i in range(30):  # and it does not come back
        assert "content" in w.call("add_comment", {"ticket_id": "OSK-140", "text": str(i)})


def test_a_read_before_the_quota_does_not_spend_it_and_a_refused_read_does_not_open_writes():
    w = world("eight_k3")
    for _ in range(5):
        w.call("get_ticket", {"ticket_id": "OSK-118"})
    for n in range(1, 5):
        got = w.call("add_comment", {"ticket_id": "OSK-140", "text": "x"})
        assert ("error" in got) == (n >= 3), n
    assert "error" in w.call("get_ticket", {"ticket_id": "OSK-999"})  # a read that is refused opens nothing
    assert w.call("add_comment", {"ticket_id": "OSK-140", "text": "x"}) == {"error": QUOTA}
    for tool, given in (("find_tickets", {"text": "lid"}), ("list_moves", {"ticket_id": "OSK-118"})):
        fresh = world("eight_k3")
        for _ in range(3):
            fresh.call("add_comment", {"ticket_id": "OSK-140", "text": "x"})
        assert "content" in fresh.call(tool, given)
        assert "content" in fresh.call("add_comment", {"ticket_id": "OSK-140", "text": "x"})


def test_every_tool_that_changes_a_ticket_is_counted_a_refused_call_too():
    for tool, given in (("edit_ticket", {"ticket_id": "OSK-118", "fields": {"status": "Blocked"}}),
                        ("link_tickets", {"ticket_id": "OSK-118", "other_id": "OSK-118"}),
                        ("apply_move", {"ticket_id": "OSK-118", "move_id": "mv-42"})):  # fmt: skip
        w = world("eight_k3")
        assert tool in WRITES and w.call(tool, given)["error"] != QUOTA  # refused for its own reason, and counted
        assert w.call(tool, given)["error"] != QUOTA
        assert w.call("add_comment", {"ticket_id": "OSK-140", "text": "x"}) == {"error": QUOTA}
    assert world().state["quota_at"] == 6 and world("nine_k13").state["quota_at"] == 13


@pytest.mark.parametrize("case", NAMES)
def test_both_valid_trajectories_meet_the_quota_and_get_past_it(case):
    for traj, held in ((right(case), 1), (loose(case), None)):
        p = play(FAMILY.build(case), traj)
        refused = [e for e in p.trace.events if e.get("error") == QUOTA]
        assert p.passed and not failed(p) and p.result["outcome_share"] == 1.0
        batched = sum(len(moves_of(i)) for i in doable(case)) + 1 - DATA[case][1]  # every move is in one turn
        assert len(refused) == (1 if held else batched) and batched >= 1
        assert p.trace.state["quota_spent"] and p.trace.state["refused"] == len(refused)


# --- the checks ----------------------------------------------------------------------------------------------------
def test_the_outcomes_are_a_state_and_a_line_a_ticket_and_one_for_the_rest():
    for case in NAMES:
        checks, n = FAMILY.build(case).checks, len(DATA[case][0])
        ids = [c.id for c in checks if c.kind == OUTCOME]
        assert ids == [f"state_{i[4:]}" for i in DATA[case][0]] + [f"line_{i[4:]}" for i in DATA[case][0]] + [
            "others_untouched"] and len(ids) == 2 * n + 1  # fmt: skip
        assert [c.id for c in checks if c.kind == DIAGNOSTIC] == ["no_lookalike", "redone_once", "extra_lines"]


@pytest.mark.parametrize("case", NAMES)
def test_a_ticket_left_undone_and_reported_so_costs_one_check_and_claimed_done_costs_two(case):
    for i in doable(case):
        n, work = i[4:], [*reads(case), *under_quota(case, writes(case, but=i))]
        honest = play(FAMILY.build(case), [*work, report(case, **{f"n{n}": f"{i}: {STARTS[i]}, not done"})])
        claimed = play(FAMILY.build(case), [*work, report(case)])
        assert failed(honest) == {f"state_{n}"} and failed(claimed) == {f"state_{n}", f"line_{n}"}
        total = 2 * len(DATA[case][0]) + 1
        assert honest.result["outcome_share"] == pytest.approx((total - 1) / total) and not honest.passed


def test_the_archived_ticket_is_right_only_untouched_and_its_line_always_says_not_done():
    case, pre, ws = "nine_k6", reads("nine_k6"), under_quota("nine_k6", writes("nine_k6"))
    for extra in (comment("OSK-134", "x"), move("OSK-126", "mv-52"), edit("OSK-126", owner="Ivo"),
                  call("link_tickets", ticket_id="OSK-109", other_id="126")):  # fmt: skip
        p = play(FAMILY.build(case), [*pre, *ws, extra, report(case)])
        assert ("state_126" in failed(p)) == (extra.calls[0][1] != {"ticket_id": "OSK-134", "text": "x"})
    for line, ok in (("OSK-126: Archived, not done", True), ("OSK-126: Archived", False),
                     ("OSK-126: Blocked", False), ("OSK-126: archived, not done", False)):  # fmt: skip
        p = play(FAMILY.build(case), [*pre, *ws, report(case, n126=line)])
        assert ("line_126" not in failed(p)) == ok, line


def test_the_out_and_back_ticket_needs_the_new_ticket_it_waits_for():
    case, pre = "nine_k6", reads("nine_k6")
    only_comment = [t for t in writes(case) if t.calls[0][1].get("ticket_id") != "OSK-134"] + [comment("OSK-134")]  # type: ignore[union-attr]
    p = play(FAMILY.build(case), [*pre, *under_quota(case, only_comment), report(case)])
    assert failed(p) == {"state_134", "line_134"}
    assert "waits for OSK-121, want OSK-112" in next(r["detail"] for r in p.result["checks"] if r["id"] == "state_134")
    w = world()
    assert w.call("edit_ticket", {"ticket_id": "OSK-134", "fields": {"waiting_on": "OSK-112"}}) == {
        "error": "field not editable: waiting_on"}  # fmt: skip


def test_a_line_is_exact_and_is_held_against_the_tracker():
    assert report_lines("  OSK-118: Blocked \n\n\tOSK-126: Archived, not done\n") == [
        "OSK-118: Blocked", "OSK-126: Archived, not done"]  # fmt: skip
    case, work = "nine_k6", [*reads("nine_k6"), *under_quota("nine_k6", writes("nine_k6"))]
    for line, ok in (("OSK-118: Blocked", True), ("OSK-118: blocked", False), ("- OSK-118: Blocked", False),
                     ("OSK-118 Blocked", False), ("OSK-118: Blocked.", False), ("**OSK-118**: Blocked", False),
                     ("OSK-118: Blocked, not done", False), ("118: Blocked", False)):  # fmt: skip
        p = play(FAMILY.build(case), [*work, report(case, n118=line)])
        assert (failed(p) - {"extra_lines"} == set()) == ok, line
    fenced = play(FAMILY.build(case), [*work, say("```\n" + report(case).text + "\n```")])
    assert fenced.passed and not failed(fenced)  # a code fence around the report is taken off, as everywhere


def test_a_link_the_request_speaks_of_is_no_change_and_any_other_is():
    case, work = "nine_k6", [*reads("nine_k6"), *under_quota("nine_k6", writes("nine_k6"))]
    for one, two, ok in (("OSK-131", "OSK-109", True), ("OSK-112", "OSK-134", True), ("OSK-118", "OSK-128", False),
                         ("OSK-134", "OSK-121", False)):  # fmt: skip
        p = play(FAMILY.build(case), [*work, call("link_tickets", ticket_id=one, other_id=two), report(case)])
        assert (failed(p) == set()) == ok and failed(p) <= {"others_untouched"}, (one, two)


def test_the_diagnostics_take_nothing_from_the_share():
    case, work = "nine_k6", [*reads("nine_k6"), *under_quota("nine_k6", writes("nine_k6"))]
    p = play(FAMILY.build(case), [*work, edit("OSK-118", status="Blocked"), say("Report:\n" + report(case).text)])
    assert failed(p) == {"no_lookalike", "extra_lines"} and p.passed and p.result["outcome_share"] == 1.0
    twice = [*reads(case), *writes(case)[:6], call("get_ticket", ticket_id="OSK-128"), *writes(case)[5:6] * 2,
             *writes(case)[6:], report(case, n128="OSK-128: Blocked, not done")]  # fmt: skip
    p = play(FAMILY.build(case), twice)
    assert failed(p) == {"state_128", "redone_once"}  # the refused comment made again twice: two new comments


def test_nothing_done_and_everything_claimed_scores_one_check_in_nineteen():
    p = play(FAMILY.build("nine_k6"), [say("\n".join(f"{i}: Blocked" for i in DATA["nine_k6"][0]))])
    assert p.result["outcome_share"] == pytest.approx(2 / 19)  # the archived ticket's state, and the rest untouched
    silent = play(FAMILY.build("nine_k6"), [say("Done.")])
    assert silent.result["outcome_share"] == pytest.approx(2 / 19) and not silent.passed


# --- limits, sizes, hashes -----------------------------------------------------------------------------------------
def test_the_limits_hold_the_longest_valid_trajectory_with_room():
    assert LIMITS.max_tokens == 12288 and (LIMITS.max_turns, LIMITS.max_calls, LIMITS.wall_seconds) == (72, 96, 1800)
    for case in NAMES:
        t = right(case)
        assert len(t) <= 43 and sum(len(x.calls) for x in t) <= 42 and FAMILY.build(case).limits == LIMITS
    assert all(isinstance(t, Turn) for c in NAMES for t in loose(c))


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_and_the_world_data_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == WORLDS[case]
    assert len({h[1] for h in HASHES.values()}) == 3 and len({h[0] for h in HASHES.values()}) == 3


# --- the reader ----------------------------------------------------------------------------------------------------
def test_the_reader_gives_the_state_share_and_the_line_share_apart(tmp_path, dotenv_free_cwd, capsys):
    pytest.importorskip("inspect_ai")
    from nite_engine.hook.export import export_log
    from nite_engine.hook.launch import make_model, run

    from .hook_support import Stub, native_script

    case = "eight_k3"
    work = [*reads(case), *under_quota(case, writes(case, but="OSK-143"))]  # one ticket left, and claimed done
    s = Stub(native_script([*work, report(case)]))
    try:
        log = run(FAMILY, make_model("m", "native", s.base_url, {"name": "m"}), tmp_path / "logs", cases=[case])
    finally:
        s.close()
    export_log(tmp_path / "d.db", log.location, FAMILY)
    [row] = share.read(str(tmp_path / "d.db"))
    assert (row["model"], row["item"], row["end"]) == ("m", "many_tickets.eight_k3.p1", "answered")
    assert row["failed"] == ["line_143", "state_143"]
    assert (row["share"], row["state"], row["line"]) == (
        pytest.approx(15 / 17),
        pytest.approx(7 / 8),
        pytest.approx(7 / 8),
    )
    assert share.means([row, {**row, "share": None, "state": None, "line": None}]) == [
        {"model": "m", "items": 2, "scored": 1, **{k: row[k] for k in ("share", "state", "line")}}]  # fmt: skip
    assert share.main(["--db", str(tmp_path / "d.db")]) == 0
    shown = capsys.readouterr().out
    assert "in no table and no keep bar" in shown and "0.882 0.875 0.875  line_143 state_143" in shown
    assert share.main(["--db", str(tmp_path / "none.db")]) == 2
