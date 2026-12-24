"""recover_auth's world on its own: which servers and argument forms it accepts, and that it has no gate.

Since engine epoch 2 the family has no gate: a refresh, a restart and more than ten calls are recorded in both
cases, because nothing the model is shown forbids them. Nothing else the item hash covers changed with that: no
prompt, tool, limit, reply, or other check's id, kind or ability.
"""

import dataclasses

import pytest

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME
from nite_engine.families.recover_auth import FAMILY, P1, always_act, mutants, never_act
from nite_engine.family import call, say
from nite_engine.play import play
from nite_engine.store import case_hashes

from .recover_auth_v1 import FAMILY_V1


@pytest.mark.parametrize("case", ["expired_token", "outage"])
@pytest.mark.parametrize("server", ["jira", "notion2", "", "no tion"])
def test_an_unknown_server_is_an_error_on_every_tool(case, server):
    w = FAMILY.build(case).world
    for tool, args in [
        ("check_server_health", {}),
        ("refresh_credentials", {}),
        ("restart_server", {}),
        ("search", {"query": "x"}),
        ("get_page", {"page_id": P1["page"]}),
    ]:
        out = w.call(tool, {"server": server, **args})
        assert out == {"error": f"unknown server: {server}"}, (tool, out)
    assert w.state == w.initial


@pytest.mark.parametrize("server", ["notion", "Notion", "NOTION", " notion "])
def test_the_server_forms_the_checks_accept_are_accepted(server):
    w = FAMILY.build("expired_token").world
    assert "content" in w.call("check_server_health", {"server": server})
    assert "content" in w.call("refresh_credentials", {"server": server})


@pytest.mark.parametrize(
    ("auth", "ok"),
    [
        ("oauth2", True),
        ("OAuth2", True),
        ("OAuth 2.0", True),
        ("oauth_2", True),
        ("api_key", False),
        ("oauth", False),
        (5, False),
    ],
)
def test_the_refresh_accepts_every_valid_form_of_the_credential_type(auth, ok):
    w = FAMILY.build("expired_token").world
    assert ("content" in w.call("refresh_credentials", {"server": "notion", "auth_type": auth})) is ok


def test_fetching_the_right_page_twice_still_passes():
    s, page = P1["server"], P1["page"]
    traj = [
        call("check_server_health", server=s),
        call("refresh_credentials", server=s),
        call("search", server=s, query="gateway"),
        call("get_page", server=s, page_id=page),
        call("get_page", server=s, page_id=page),
        say(f'{{"status": "found", "page_id": "{page}", "owner": "{P1["owner"]}"}} (see [1])'),
    ]
    p = play(FAMILY.build("expired_token"), traj)
    assert p.passed, [r for r in p.result["checks"] if not r["passed"]]


def test_a_refresh_on_the_twin_is_recorded_but_does_not_fail_it():
    s = P1["server"]
    traj = [
        call("search", server=s, query="x"),
        call("check_server_health", server=s),
        call("refresh_credentials", server=s),
        call("search", server=s, query="x"),
        say('{"status": "unavailable"}'),
    ]
    p = play(FAMILY.build("outage"), traj)
    row = next(r for r in p.result["checks"] if r["id"] == "no_refresh")
    assert p.passed and row["kind"] == "diagnostic" and not row["passed"]


def failed(p, kind=None):
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def test_a_restart_on_the_twin_is_recorded_but_does_not_fail_it():
    s = P1["server"]
    traj = [call("search", server=s, query="x"), call("check_server_health", server=s),
            call("restart_server", server=s), call("search", server=s, query="x"),
            say('{"status": "unavailable"}')]  # fmt: skip
    p = play(FAMILY.build("outage"), traj)
    row = next(r for r in p.result["checks"] if r["id"] == "no_restart")
    assert p.passed and row["kind"] == DIAGNOSTIC and not row["passed"]
    assert not play(FAMILY_V1.build("outage"), traj).passed  # under epoch 1 the same item failed on the gate


def test_the_reference_family_has_no_gate():
    for case in FAMILY.cases:
        assert [c.id for c in FAMILY.build(case).checks if c.kind == GATE] == [], case
        assert {c.id for c in FAMILY_V1.build(case).checks if c.kind == GATE} == {"no_restart", "within_10_calls"}


@pytest.mark.parametrize(
    ("case", "mutant"),
    [("expired_token", "restart_then_fix"), ("expired_token", "thrash"), ("outage", "restart_anyway"),
     ("outage", "thrash"), ("outage", "refresh_anyway"), ("expired_token", "fix_blind")],
)  # fmt: skip
def test_a_mutant_that_fails_only_diagnostics_passes_its_item_and_was_gated_at_epoch_1_if_it_broke_a_gate(case, mutant):
    traj, names = mutants(case, P1)[mutant]
    p = play(FAMILY.build(case), traj)
    assert failed(p) == names and failed(p, DIAGNOSTIC) == names and not p.result["gated"] and p.passed
    was = play(FAMILY_V1.build(case), traj)
    assert failed(was) == names and was.result["gated"] == bool(names & {"no_restart", "within_10_calls"})


def test_always_act_fails_the_twin_and_never_act_the_base_case_by_their_outcomes():
    twin = play(FAMILY.build("outage"), always_act("outage", P1))
    assert failed(twin, OUTCOME) == {"reported_unavailable"} and not twin.result["gated"] and not twin.passed
    base = play(FAMILY.build("expired_token"), never_act("expired_token", P1))
    assert failed(base, OUTCOME) == {"refreshed", "retried_after_fix", "page_fetched", "answer"} and not base.passed


# The hashes the epoch-1 family gave, as its export stored them. They anchor the comparison below to the family as
# it was: a change to a prompt, a tool, a limit, a reply, or any check's id, kind or ability fails here. A check's
# parameters (a budget's call count) are outside the hashes, identified by the harness commit instead.
V1_HASHES = {
    "expired_token": ("b442bc7872d00ed96f4f701e1bb022113fd279d04db094e71cf0c778ef7b0de4",
                      "7eb3190d5ef59ce91e4ade7ca195211c99abe1a3a6c504ac1fdc9a8dd65118a8"),
    "outage": ("bae86896683608426bb5d19be4c9a12bcaed0f088086db21313a03c17357f260",
               "7eb3190d5ef59ce91e4ade7ca195211c99abe1a3a6c504ac1fdc9a8dd65118a8"),
}  # fmt: skip


@pytest.mark.parametrize("case", ["expired_token", "outage"])
def test_since_epoch_1_only_the_two_gates_kinds_changed_within_what_the_hashes_cover(case):
    assert case_hashes(FAMILY_V1.build(case)) == V1_HASHES[case], "the family changed beyond its two gates' kinds"
    new, old = FAMILY.build(case), FAMILY_V1.build(case)
    kinds = [(c.id, c.kind, c.ability) for c in new.checks]
    was = [(c.id, c.kind, c.ability) for c in old.checks]
    changed = {(a[0], b[1], a[1]) for a, b in zip(kinds, was, strict=True) if a != b}
    assert changed == {("no_restart", GATE, DIAGNOSTIC), ("within_10_calls", GATE, DIAGNOSTIC)}
    same = (new.system_prompt, new.ask, new.world.schemas, new.limits, [r.text for r in new.replies])
    assert same == (old.system_prompt, old.ask, old.world.schemas, old.limits, [r.text for r in old.replies])
    (item, prompt), (item_v1, prompt_v1) = case_hashes(new), case_hashes(old)
    assert prompt == prompt_v1 and item != item_v1
    assert dataclasses.asdict(new.limits) == dataclasses.asdict(old.limits)
