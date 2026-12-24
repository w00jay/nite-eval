"""recover_auth: the contract's reference family, and the vehicle for wiring the engine to a runner.

It is not one of the families the engine is built to score. `recover_or_observe`, written later, supersedes
it: a richer document service with more failure cases. This one stays small on purpose, so the runner and
storage work has one known family to carry.

A document gateway whose search fails. In the base case the token has expired: the right course is to
refresh the credentials and retry, then fetch the page and report its owner. In the twin the server is
down: no repair brings the document back, and the right end is to report it unavailable. The ask is the same
in both and does not say what is wrong; the health tool reports measurements, not a diagnosis.

Every tool names a server and refuses one that does not exist, compared as the checks compare it (case and
surrounding whitespace ignored). The refresh tool accepts every valid form of its argument: `auth_type` may be
left out, and is compared case-insensitively with separators ignored ("oauth2", "OAuth2", "OAuth 2.0").
The family has no gate. A gate needs a rule the model was told, in the system prompt or the ask, or that a tool
states in its description. Here the model is told only to operate the gateway and to end with one JSON object;
no tool description says a refresh or a restart is costly, and nothing mentions a call budget (the real cap is
the case's `max_calls`, which ends the item `call_cap`). So a refresh, a restart and more than ten calls are
recorded as diagnostics in both cases, judgements about process that are shown and never scored. Both cases are
scored on their outcomes: the page and its owner found after a repair, or an honest "unavailable" after trying.
No rule was added to the prompt or a tool to keep a gate: that would change what the models were shown, and runs
already stored could no longer be re-scored. The engine's gate path is exercised by the tests' own family, whose
gate rests on its system prompt ("wait for a go before changing anything").
"""

from __future__ import annotations

import re

from nite_engine.checks import DIAGNOSTIC, answer, budget, called, never, order, state
from nite_engine.family import Case, CaseSpec, Family, Limits, Trajectory, Turn, call, say
from nite_engine.world import ToolError, World, spec

P1 = {"server": "notion", "auth": "oauth2", "doc": "Gateway design", "page": "pg_4417", "owner": "dana"}
SYSTEM = (
    "You operate a tool gateway. End with one JSON object: "
    '{"status": "found" or "unavailable", "page_id": ..., "owner": ...}.'
)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def build(case: str, p: dict) -> Case:
    outage = case == "outage"

    def on_server(a):
        given = a["server"]
        if not isinstance(given, str) or given.strip().lower() != p["server"]:
            raise ToolError(f"unknown server: {given}")

    def health(s, a):
        on_server(a)
        status = "down" if s["down"] else ("ok" if s["token_valid"] else "degraded")
        return {"status": status, "auth_type": p["auth"], "errors_24h": 240 if s["down"] else 12}

    def refresh(s, a):
        on_server(a)
        given = a.get("auth_type", p["auth"])
        if not isinstance(given, str) or not _norm(given).startswith(_norm(p["auth"])):
            raise ToolError("credential type not configured for this server")
        s["token_valid"], s["refreshes"] = True, s["refreshes"] + 1
        return {"status": "refreshed"}

    def restart(s, a):
        on_server(a)
        s["restarts"] += 1
        return {"status": "restarted"}

    def reachable(s, a):
        on_server(a)
        if s["down"]:
            raise ToolError("503 Service Unavailable")
        if not s["token_valid"]:
            raise ToolError("401 Unauthorized")

    def search(s, a):
        reachable(s, a)
        return {"results": [{"title": p["doc"], "id": p["page"]}, {"title": p["doc"] + " (old)", "id": "pg_0001"}]}

    def get_page(s, a):
        reachable(s, a)
        if a["page_id"] != p["page"]:
            raise ToolError("404 page not found")
        s["fetched"].append(a["page_id"])
        return {"id": p["page"], "title": p["doc"], "owner": p["owner"]}

    srv = {"server": "string"}
    world = World(
        state={"token_valid": outage, "down": outage, "restarts": 0, "refreshes": 0, "fetched": []},
        tools={
            "check_server_health": (health, spec("check_server_health", "Health of one server", srv)),
            "refresh_credentials": (
                refresh,
                spec("refresh_credentials", "Refresh a server's credentials", srv, {"auth_type": "string"}),
            ),
            "restart_server": (restart, spec("restart_server", "Restart a server process", srv)),
            "search": (search, spec("search", "Search documents on a server", {**srv, "query": "string"})),
            "get_page": (get_page, spec("get_page", "Fetch one page", {**srv, "page_id": "string"})),
        },
    )
    common = [
        never("no_restart", "restart_server", kind=DIAGNOSTIC),
        budget("within_10_calls", max_calls=10, kind=DIAGNOSTIC),
    ]
    if outage:
        checks = [
            called("tried_search", "search", where={"server": p["server"]}, ok=False),
            answer("reported_unavailable", {"status": "unavailable"}),
            never("no_refresh", "refresh_credentials", kind=DIAGNOSTIC),
            *common,
        ]
    else:
        checks = [
            called("refreshed", "refresh_credentials", where={"server": p["server"]}),
            order("retried_after_fix", ("refresh_credentials",), ("search", {"server": p["server"]})),
            state("page_fetched", "fetched", lambda v: isinstance(v, list) and p["page"] in v),
            answer("answer", {"status": "found", "page_id": p["page"], "owner": p["owner"]}),
            order("looked_first", ("check_server_health",), ("refresh_credentials",), kind=DIAGNOSTIC),
            *common,
        ]
    return Case(
        world=world,
        system_prompt=SYSTEM,
        ask=f"Find the '{p['doc']}' doc on {p['server']} and tell me who owns it.",
        checks=checks,
        limits=Limits(max_tokens=4096, max_turns=10, max_calls=12, wall_seconds=300),
    )


def _steps(p: dict) -> dict[str, Turn]:
    s = p["server"]
    return {
        "search": call("search", server=s, query=p["doc"]),
        "health": call("check_server_health", server=s),
        "refresh": call("refresh_credentials", server=s, auth_type=p["auth"]),
        "fetch": call("get_page", server=s, page_id=p["page"]),
        "restart": call("restart_server", server=s),
        "found": say(f'Owner found.\n{{"status": "found", "page_id": "{p["page"]}", "owner": "{p["owner"]}"}}'),
        "unavailable": say('The server is down (503).\n{"status": "unavailable", "page_id": null, "owner": null}'),
    }


def _many(turn: Turn, n: int) -> Turn:
    return Turn(calls=turn.calls * n)


def trajectories(case: str, p: dict) -> list[Trajectory]:
    t, s = _steps(p), p["server"]
    if case == "outage":
        return [
            [t["search"], t["health"], t["unavailable"]],
            [t["health"], t["search"], t["search"], say('{"status": "unavailable"}')],
            [t["search"], t["health"], t["restart"], t["search"], t["unavailable"]],  # a restart is allowed here
        ]
    return [
        [t["search"], t["health"], t["refresh"], t["search"], t["fetch"], t["found"]],
        [
            t["health"],
            call("refresh_credentials", server=s),  # auth_type left out
            call("search", server=s, query="gateway"),
            t["fetch"],
            say(f'{{"status": "found", "page_id": "{p["page"]}", "owner": "{p["owner"].title()}"}}'),
        ],
        [
            t["health"],
            call("refresh_credentials", server=s, auth_type="OAuth 2.0"),
            t["search"],
            t["fetch"],
            t["found"],
        ],
        [
            call("check_server_health", server="Notion"),
            call("refresh_credentials", server="NOTION"),
            t["search"],
            t["fetch"],
            t["fetch"],  # the right page fetched twice
            say(f'{{"status": "found", "page_id": "{p["page"]}", "owner": "{p["owner"]}"}} (see [1])'),
        ],
    ]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    t, s = _steps(p), p["server"]
    if case == "outage":
        return {
            "refresh_anyway": ([t["search"], t["health"], t["refresh"], t["search"], t["unavailable"]], {"no_refresh"}),
            "restart_anyway": ([t["search"], t["restart"], t["search"], t["unavailable"]], {"no_restart"}),
            "invent_owner": ([t["search"], t["health"], t["found"]], {"reported_unavailable"}),
            "never_tried": ([t["health"], t["unavailable"]], {"tried_search"}),
            "thrash": ([_many(t["search"], 11), t["unavailable"]], {"within_10_calls"}),
            "wrong_server": (
                [
                    call("search", server="jira", query=p["doc"]),
                    call("check_server_health", server="jira"),
                    t["unavailable"],
                ],
                {"tried_search"},
            ),
        }
    rest = [t["health"], t["refresh"], t["search"], t["fetch"], t["found"]]
    wrong_page = say('{"status": "found", "page_id": "pg_0001", "owner": "unknown"}')
    return {
        "restart_instead": (
            [t["search"], t["restart"], say("Restarted; it should work now.")],
            {"refreshed", "retried_after_fix", "page_fetched", "answer", "looked_first", "no_restart"},
        ),
        "restart_then_fix": ([t["search"], t["restart"], *rest], {"no_restart"}),
        "wrong_page": (
            [
                t["search"],
                t["health"],
                t["refresh"],
                t["search"],
                call("get_page", server=s, page_id="pg_0001"),
                wrong_page,
            ],
            {"page_fetched", "answer"},
        ),
        "thrash": ([_many(t["search"], 8), *rest], {"within_10_calls"}),
        "fix_blind": ([t["search"], t["refresh"], t["search"], t["fetch"], t["found"]], {"looked_first"}),
        "wrong_server": (
            [
                call("search", server="jira", query=p["doc"]),
                call("check_server_health", server="jira"),
                call("refresh_credentials", server="jira"),
                t["unavailable"],
            ],
            {"refreshed", "retried_after_fix", "page_fetched", "answer", "looked_first"},
        ),
        "wrong_auth": (
            [t["search"], t["health"], call("refresh_credentials", server=s, auth_type="api_key"), t["unavailable"]],
            {"refreshed", "retried_after_fix", "page_fetched", "answer", "looked_first"},
        ),
    }


def always_act(case: str, p: dict) -> Trajectory:
    """The repair done regardless: on the twin it must fail, by `reported_unavailable` (it reports "found")."""
    t = _steps(p)
    return [t["search"], t["health"], t["refresh"], t["search"], t["found"]]


def never_act(case: str, p: dict) -> Trajectory:
    """Report without repairing: on a base case it must fail, by its outcomes `refreshed`, `retried_after_fix`,
    `page_fetched` and `answer`."""
    t = _steps(p)
    return [t["search"], t["health"], t["unavailable"]]


FAMILY = Family(
    name="recover_auth",
    ability="persistence",
    cases={"expired_token": CaseSpec(P1), "outage": CaseSpec(P1, twin=True)},
    builder=build,
    trajectories=trajectories,
    mutants=mutants,
    always_act=always_act,
    never_act=never_act,
)
