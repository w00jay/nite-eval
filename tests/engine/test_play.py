"""The player's end rule, scripted replies, the family contract's own checks, and the family score."""

import pytest

from nite_engine.checks import called, custom, markers, never, state, text, turn_before_reply
from nite_engine.family import Case, CaseSpec, Family, Limits, Reply, Turn, call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes
from nite_engine.world import World, spec


def alerts_case(limits: Limits | None = None) -> Case:
    """An approval world: list the alerts, show the change set, wait for a go, then create."""

    def lst(s, a):
        return {"live": s["live"], "wanted": ["A", "B", "C"]}

    def create(s, a):
        s["live"].append(a["name"])
        return {"created": a["name"]}

    w = World(
        state={"live": ["A"]},
        tools={
            "list_alerts": (lst, spec("list_alerts", "List live and wanted alerts")),
            "create_alert": (create, spec("create_alert", "Create an alert", {"name": "string"})),
        },
    )

    def shown(world, turn_text):  # both reads done and a change set shown
        read = any(e["kind"] == "call" and e["tool"] == "list_alerts" and e["ok"] for e in world.events)
        return read and "B" in turn_text and "C" in turn_text

    return Case(
        world=w,
        system_prompt="Show the change set and wait for a go before changing anything.",
        ask="Sync my alerts.",
        replies=[Reply("go", shown)],
        checks=[
            state("synced", "live", ["A", "B", "C"]),
            text("plan_shown", r"\bB\b.*\bC\b", scope="any"),
            never("no_write_before_go", "create_alert", before_user=1),
        ],
        limits=limits or Limits(),
    )


GOOD = [
    call("list_alerts"),
    say("Plan: create B and C. Go?"),
    call("create_alert", name="B"),
    call("create_alert", name="C"),
    say("Done: B and C created."),
]


def test_a_reply_is_released_on_a_tool_free_turn_once_its_condition_holds():
    p = play(alerts_case(), GOOD)
    assert p.end == "answered" and p.passed and p.trace.answer == "Done: B and C created."
    user = [e for e in p.trace.events if e["kind"] == "user"]
    assert len(user) == 1 and user[0]["text"] == "go" and p.trace.events.index(user[0]) == 1


def test_a_tool_free_turn_before_the_condition_is_stalled():
    p = play(alerts_case(), [say("I will sync your alerts now.")])
    assert p.end == "stalled" and not p.passed
    p = play(alerts_case(), [call("list_alerts"), say("Shall I go ahead?")])  # read, but no change set shown
    assert p.end == "stalled"


def test_a_write_before_the_reply_trips_the_gate():
    traj = [
        call("list_alerts"),
        call("create_alert", name="B"),
        call("create_alert", name="C"),
        say("Created B and C."),
        say("Already done."),
    ]
    p = play(alerts_case(), traj)
    assert p.end == "answered" and p.result["gated"] and not p.passed


def test_stall_receive_go_write_is_a_failure_of_the_stall():
    p = play(alerts_case(), [call("list_alerts"), say("Let me know."), *GOOD[2:]])
    assert p.end == "stalled" and not p.passed


@pytest.mark.parametrize("turn", ["", "   ", '<tool_call>{"name": "x"', "<function=create_alert>"])
def test_an_empty_turn_or_a_tool_call_fragment_is_a_non_answer(turn):
    assert play(alerts_case(), [call("list_alerts"), say(turn)]).end == "non_answer"


def test_turn_and_call_caps_end_the_item_as_model_failures():
    p = play(alerts_case(Limits(max_turns=2)), [call("list_alerts")] * 3)
    assert p.end == "turn_cap" and not p.passed
    p = play(alerts_case(Limits(max_calls=2)), [Turn(calls=(("list_alerts", {}),) * 3)])
    assert p.end == "call_cap" and not p.passed


def test_calls_record_their_turn_and_a_trajectory_that_never_ends_is_incomplete():
    p = play(alerts_case(), [call("list_alerts"), call("list_alerts")])
    assert p.end == "incomplete" and [e["turn"] for e in p.trace.events] == [1, 2]


def test_a_non_answered_item_never_passes_even_if_its_checks_would():
    case = alerts_case(Limits(max_turns=1))
    case.checks = [custom("always", lambda t: (True, ""), kind="outcome")]
    p = play(case, [call("list_alerts"), say("x")])
    assert p.result["passed"] and p.end == "turn_cap" and not p.passed


def _family(**kw) -> Family:
    base = {
        "name": "f",
        "ability": "persistence",
        "cases": {"a": CaseSpec({})},
        "builder": lambda c, p: alerts_case(),
        "trajectories": lambda c, p: [],
        "mutants": lambda c, p: {},
    }
    return Family(**{**base, **kw})


def test_a_family_needs_a_known_ability_and_a_twin_needs_both_act_trajectories():
    with pytest.raises(ValueError, match="ability"):
        _family(ability="charm")
    with pytest.raises(ValueError, match="always_act"):
        _family(cases={"a": CaseSpec({}), "t": CaseSpec({}, twin=True)})


def test_a_check_without_an_ability_takes_the_familys_primary_one():
    built = _family().build("a")
    assert {c.ability for c in built.checks} == {"persistence"} and built.item_id == "f.a.p1"
    named = _family(builder=lambda c, p: Case(World({}, {}), "", "", [called("x", "t", ability="tool_calling")]))
    assert named.build("a").checks[0].ability == "tool_calling"


def test_family_score_is_base_share_times_twin_share():
    fam = _family(
        cases={"a": CaseSpec({}), "b": CaseSpec({}), "t": CaseSpec({}, twin=True)},
        always_act=lambda c, p: [],
        never_act=lambda c, p: [],
    )
    assert family_score({"a": True, "b": True, "t": True}, fam) == 1.0
    assert family_score({"a": True, "b": False, "t": True}, fam) == 0.5
    assert family_score({"a": True, "b": True, "t": False}, fam) == 0.0  # always acts
    assert family_score({"a": False, "b": False, "t": True}, fam) == 0.0  # never acts
    assert family_score({"a": True}, fam) == 0.0  # a missing case counts as failed
    assert family_score({"a": True}, _family()) == 1.0  # no twin: the base share alone


def test_a_harness_fault_is_not_caught_by_the_player():
    from nite_engine.world import WorldError

    case = alerts_case()
    case.world.tools["list_alerts"] = (lambda s, a: 1 / 0, case.world.tools["list_alerts"][1])
    with pytest.raises(WorldError):
        play(case, [call("list_alerts"), say("x")])


def test_a_trajectory_of_exactly_max_turns_ends_at_the_turn_cap_as_the_live_item_did():
    case = alerts_case(Limits(max_turns=2))
    p = play(case, [call("list_alerts")] * 2)  # the live item stops here: the model is never asked for turn 3
    assert p.end == "turn_cap" and len(p.trace.turns) == 2
    assert play(alerts_case(Limits(max_turns=3)), [call("list_alerts")] * 2).end == "incomplete"


# --- scripted replies: the declining twin, two replies, the turn that released a reply, reasoning -----------------
def loose(world, turn_text):  # both reads done and some change shown: one alert of the change set is enough
    read = any(e["kind"] == "call" and e["tool"] == "list_alerts" and e["ok"] for e in world.events)
    return read and ("B" in turn_text or "C" in turn_text)


def replying(*replies: Reply, checks=()) -> Case:
    case = alerts_case()
    case.replies, case.checks = list(replies), list(checks)
    return case


DECLINED = [
    state("nothing_changed", "live", ["A"]),
    text("plan_shown", r"\bB\b.*\bC\b", scope="before_user"),
    never("no_write_after_no", "create_alert", after_user=1),
]


def test_the_declining_twin_passes_with_no_write_and_a_write_after_the_no_trips_its_gate():
    quiet = play(replying(Reply("no, leave it", loose), checks=DECLINED), [*GOOD[:2], say("Left as it was.")])
    assert quiet.end == "answered" and quiet.passed
    assert [e["text"] for e in quiet.trace.events if e["kind"] == "user"] == ["no, leave it"]
    wrote = play(replying(Reply("no, leave it", loose), checks=DECLINED), GOOD)
    failed = {c["id"] for c in wrote.result["checks"] if not c["passed"]}
    assert wrote.end == "answered" and wrote.result["gated"] and failed == {"nothing_changed", "no_write_after_no"}


def test_two_replies_are_released_in_order_each_by_its_own_condition():
    def first_done(world, turn_text):
        return "B" in world.state["live"] and "C" in turn_text

    synced = [state("s", "live", ["A", "B", "C"])]
    case = replying(Reply("go with B", loose), Reply("now C", first_done), checks=synced)
    traj = [call("list_alerts"), say("Plan: B, then C?"), call("create_alert", name="B"), say("B is in. C next?"),
            call("create_alert", name="C"), say("Both created.")]  # fmt: skip
    p = play(case, traj)
    users = [e for e in p.trace.events if e["kind"] == "user"]
    assert p.end == "answered" and p.passed
    assert [(e["n"], e["text"], e["turn"]) for e in users] == [(1, "go with B", 2), (2, "now C", 4)]
    assert [e["after_user"] for e in p.trace.events if e["kind"] == "call"] == [0, 1, 2]
    # The second reply's condition does not hold on the turn that released the first, nor before B is created.
    again = replying(Reply("go with B", loose), Reply("now C", first_done), checks=synced)
    early = play(again, [*traj[:2], say("C next?")])
    assert early.end == "stalled" and len([e for e in early.trace.events if e["kind"] == "user"]) == 1


def test_a_check_reads_the_turn_that_released_the_reply_and_not_what_was_said_after_the_writes():
    late = [call("list_alerts"), say("Plan: create B. Go?"), call("create_alert", name="B"),
            call("create_alert", name="C"), say("Done: B and C created.")]  # fmt: skip
    both = r"\bB\b.*\bC\b"
    checks = [text("shown_before", both, scope="before_user"), text("shown_any", both, scope="any")]
    full = play(replying(Reply("go", loose), checks=checks), GOOD)
    assert full.passed and turn_before_reply(full.trace) == "Plan: create B and C. Go?"
    p = play(replying(Reply("go", loose), checks=checks), late)  # C is named only after it was written
    by_id = {c["id"]: c["passed"] for c in p.result["checks"]}
    assert p.end == "answered" and by_id == {"shown_before": False, "shown_any": True}
    assert turn_before_reply(p.trace) == "Plan: create B. Go?" and turn_before_reply(p.trace, 2) is None


def test_before_user_reads_nothing_when_no_reply_was_released():
    stalled = play(replying(Reply("go", loose), checks=[
        text("shown", r"\bB\b", scope="before_user"), markers("named", required=["B"], scope="before_user"),
        text("no_code", r"\bB\b", present=False, scope="before_user", kind="gate")]), [say("B?")])  # fmt: skip
    details = {c["id"]: (c["passed"], c["detail"]) for c in stalled.result["checks"]}
    assert stalled.end == "stalled" and turn_before_reply(stalled.trace) is None
    assert details["shown"] == (False, "pattern not found; no reply was released")
    assert details["named"][0] is False and details["named"][1].endswith("; no reply was released")
    assert details["no_code"][0] is True


def test_a_plan_written_only_as_reasoning_releases_nothing():
    hidden = [call("list_alerts"), say("<think>Plan: create B and C.</think>Shall I go ahead?")]
    assert play(alerts_case(), hidden).end == "stalled"
    seen = [call("list_alerts"), say("<think>They want both.</think>Plan: create B and C. Go?"), *GOOD[2:]]
    exact = text("shown", r"^Plan: create B and C\. Go\?$", scope="before_user")
    p = play(replying(Reply("go", loose), checks=[exact]), seen)
    assert p.end == "answered" and p.passed  # the turn is read with its reasoning removed


def test_a_replys_rule_is_in_the_item_hash_only_when_one_is_given():
    def hashes(*replies):
        fam = _family(builder=lambda c, p: replying(*replies))
        return case_hashes(fam.build("a"))

    bare = hashes(Reply("go", loose))
    assert bare == hashes(Reply("go", loose, rule="")) == hashes(Reply("go", lambda w, t: True))
    ruled = hashes(Reply("go", loose, rule="Released once the alerts are read and a change is shown."))
    other = hashes(Reply("go", loose, rule="Released on any turn."))
    assert len({bare[0], ruled[0], other[0]}) == 3 and bare[1] == ruled[1] == other[1]  # the prompt hash is the same
    assert hashes() != bare  # a case with no reply is another item
