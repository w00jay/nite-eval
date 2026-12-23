"""recover_auth's world on its own: which servers and argument forms it accepts."""

import pytest

from nite_engine.families.recover_auth import FAMILY, P1
from nite_engine.family import call, say
from nite_engine.play import play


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
