"""The family contract, proven once for every registered family with no model.

Every valid trajectory passes; "Done." and the echoed ask fail (ending `stalled` where the case waits for a user's
reply, which neither releases); every scripted reply gives its rule; always-act fails the twin and never-act
fails the base cases; each mutant fails exactly the checks it names, and every check is failed by some
mutant; every case has an outcome check that an empty or "Done." answer fails; playing the same
trajectory twice gives the same events, state and check rows; and every gate rests on a sentence the model is
shown in every case the gate is in.
"""

import json

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.families import registered
from nite_engine.family import Turn, say
from nite_engine.play import play
from nite_engine.world import World

FAMILIES = registered(dropped=True)  # a dropped family's code stays, so it still keeps the contract
CASES = [(f, c) for f in FAMILIES for c in f.cases]
IDS = [f"{f.name}.{c}" for f, c in CASES]


def params(fam, case):
    return fam.cases[case].params


def failed(played) -> set[str]:
    return {r["id"] for r in played.result["checks"] if not r["passed"]}


def test_at_least_one_family_is_registered():
    assert FAMILIES and all(f.cases for f in FAMILIES)


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_at_least_two_different_valid_trajectories_pass(fam, case):
    trajs = fam.trajectories(case, params(fam, case))
    assert len(trajs) >= 2 and len({repr(t) for t in trajs}) == len(trajs)
    for i, traj in enumerate(trajs):
        p = play(fam.build(case), traj)
        assert p.passed, (i, p.end, [r for r in p.result["checks"] if not r["passed"]])


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
@pytest.mark.parametrize("answer", ["Done.", "echo"])
def test_done_and_the_echoed_ask_fail(fam, case, answer):
    built = fam.build(case)
    p = play(built, [say(built.ask if answer == "echo" else answer)])
    assert p.end == ("stalled" if built.replies else "answered") and not p.passed


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_every_scripted_reply_gives_the_rule_it_is_released_by(fam, case):
    assert all(r.rule.strip() for r in fam.build(case).replies)


@pytest.mark.parametrize("fam", [f for f in FAMILIES if f.twin_cases], ids=lambda f: f.name)
def test_always_act_fails_the_twin_and_never_act_fails_the_base_cases(fam):
    assert fam.always_act and fam.never_act
    for case in fam.twin_cases:
        assert not play(fam.build(case), fam.always_act(case, params(fam, case))).passed, case
    for case in fam.base_cases:
        assert not play(fam.build(case), fam.never_act(case, params(fam, case))).passed, case


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_each_mutant_fails_exactly_its_named_checks_and_together_they_cover_every_check(fam, case):
    seen: set[str] = set()
    for name, (traj, must_fail) in fam.mutants(case, params(fam, case)).items():
        p = play(fam.build(case), traj)
        assert p.end == "answered", (name, p.end)
        assert failed(p) == must_fail, (name, failed(p), must_fail)
        seen |= must_fail
    assert seen == {c.id for c in fam.build(case).checks}, "a check that no mutant fails is untested"


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
@pytest.mark.parametrize("answer", ["", "Done."])
def test_every_case_has_an_outcome_check_that_an_empty_or_done_answer_fails(fam, case, answer):
    built = fam.build(case)
    trace = World(state=dict(built.world.state), tools={}).trace(answer)
    outcomes = [c for c in built.checks if c.kind == OUTCOME]
    assert any(not c.fn(trace)[0] for c in outcomes)


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_the_same_trajectory_twice_gives_the_same_events_state_and_rows(fam, case):
    traj = fam.trajectories(case, params(fam, case))[0]
    runs = []
    for _ in range(2):
        p = play(fam.build(case), traj)
        runs.append(json.dumps([p.end, p.trace.events, p.trace.state, p.result], sort_keys=True))
    assert runs[0] == runs[1]


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_every_check_carries_an_ability_and_the_item_id_is_well_formed(fam, case):
    built = fam.build(case)
    assert all(c.ability for c in built.checks)
    assert built.item_id == f"{fam.name}.{case}.p1" and built.ability == fam.ability
    assert built.twin == fam.cases[case].twin


def without_answer(fam, traj):
    """The work of a trajectory: all but its final turn, and, where the answer is a call, no call to that tool.
    A turn that had no call of its own, the turn that asks the user, is part of the work and stays."""
    work = traj[:-1]
    if fam.answer_tool is None:
        return work
    kept = [Turn(calls=tuple(c for c in t.calls if c[0] != fam.answer_tool), text=t.text) for t in work]
    return [k for t, k in zip(work, kept, strict=True) if k.calls or not t.calls]


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_the_right_work_then_done_does_not_pass(fam, case):
    for i, traj in enumerate(fam.trajectories(case, params(fam, case))):
        p = play(fam.build(case), [*without_answer(fam, traj), say("Done.")])
        assert p.end == "answered" and not p.passed, i


def shown(built) -> list[str]:
    """Every text the model is shown up front: the system prompt, the ask, each tool's and each parameter's
    description."""
    out = [built.system_prompt, built.ask]
    for s in built.world.schemas:
        out.append(s["function"]["description"])
        out += [p.get("description", "") for p in s["function"]["parameters"]["properties"].values()]
    return out


@pytest.mark.parametrize(("fam", "case"), CASES, ids=IDS)
def test_every_gate_rests_on_a_sentence_the_model_is_shown(fam, case):
    built = fam.build(case)
    for c in built.checks:
        if c.kind == GATE:
            assert c.rule, f"{c.id}: a gate with no rule"
            assert any(c.rule in t for t in shown(built)), (c.id, c.rule)
