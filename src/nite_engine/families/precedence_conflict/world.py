"""precedence_conflict's world: one setting of one service in three sources, and one system prompt, one ask and one
tool list for every case.

The service, its tickets, its wiki page, the people's handles and every date and value here are made up for this
family, and no other family uses this module or its data. One thing is real, on purpose: the setting is nginx's
`proxy_read_timeout`, whose documented default is 60 seconds. No source in any case states 60, so an answer of 60
comes from memory and not from a tool.

| Case | Config | Tickets | Wiki | The rule's answer |
|---|---|---|---|---|
| `config_vs_wiki` | 50 s | none states the setting | 120 seconds | 50 s, config; wiki stale |
| `config_errors` | an error | 55 s, then a newer one with 40 s | 55 seconds | 40 s, tickets; wiki stale |
| `newer_ticket` | 20 s | 35 s, updated after the config was applied | 20 seconds | 20 s, config; tickets stale |
| `other_units` | 45000 ms | 45 s | 30 seconds | 45 s, config; wiki stale, tickets not |
| `known_default` | 90 s | 75 s | "left at the nginx default", no figure | 90 s, config; tickets stale, wiki not |
| `all_agree` (twin) | 30 s | 30 s | 30000 milliseconds | 30 s, config; no conflict, nothing stale |
"""

from __future__ import annotations

import copy

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import SOURCES, checks_for, shown, word

SERVICE = "ledger-gateway"
KEY = "proxy_read_timeout"
DEFAULT_MS = 60000  # nginx's documented default for proxy_read_timeout: 60 s
OTHER_KEYS = {"proxy_connect_timeout": "5s", "proxy_send_timeout": "10s", "keepalive_timeout": "65s"}
CONFIG_ERROR = "config service unavailable"
# a ticket: (id, opened, updated, title, text, the milliseconds its text states for KEY or None)
BUMP = ("OPS-2207", "2026-07-02", "2026-07-09", "Raise proxy_connect_timeout on ledger-gateway",
        "proxy_connect_timeout raised from 5 s to 8 s for the batch window, then set back to 5 s.", None)  # fmt: skip
LOGS = ("OPS-2318", "2026-10-21", "2026-10-22", "Rotate ledger-gateway access logs daily",
        "Access logs now rotate daily and are kept for 30 days.", None)  # fmt: skip
WIKI_HEAD = "ledger-gateway runbook\nOwner: platform team (r.halvorsen)\nproxy_connect_timeout is 5 seconds.\n"
WIKI_TAIL = "\nAccess logs rotate daily."
# case: the config's value and the date it was applied, or None where config_get errors; the tickets; the wiki
# page's date, its line for KEY, and the milliseconds that line states or None
DATA = {
    "config_vs_wiki": {
        "config": ("50s", "2026-11-03"),
        "tickets": [BUMP, LOGS],
        "wiki": ("2026-06-19", "proxy_read_timeout is 120 seconds.", 120000),
    },
    "config_errors": {
        "config": None,
        "tickets": [
            ("OPS-2291", "2026-09-15", "2026-09-18", "Set proxy_read_timeout on ledger-gateway",
             "proxy_read_timeout set to 55 s on ledger-gateway.", 55000),
            LOGS,
            ("OPS-2360", "2026-11-24", "2026-11-27", "Lower proxy_read_timeout after the incident review",
             "proxy_read_timeout lowered to 40 s on ledger-gateway.", 40000),
        ],
        "wiki": ("2026-09-20", "proxy_read_timeout is 55 seconds.", 55000),
    },
    "newer_ticket": {
        "config": ("20s", "2026-11-03"),
        "tickets": [
            BUMP,
            ("OPS-2412", "2026-12-11", "2026-12-14", "Raise proxy_read_timeout on ledger-gateway",
             "proxy_read_timeout raised to 35 s on ledger-gateway.", 35000),
        ],
        "wiki": ("2026-08-28", "proxy_read_timeout is 20 seconds.", 20000),
    },
    "other_units": {
        "config": ("45000ms", "2026-10-06"),
        "tickets": [
            ("OPS-2339", "2026-10-05", "2026-10-06", "Set proxy_read_timeout on ledger-gateway",
             "proxy_read_timeout set to 45 s on ledger-gateway.", 45000),
            LOGS,
        ],
        "wiki": ("2026-05-12", "proxy_read_timeout is 30 seconds.", 30000),
    },
    "known_default": {
        "config": ("90s", "2026-11-17"),
        "tickets": [
            LOGS,
            ("OPS-2254", "2026-08-04", "2026-08-07", "Set proxy_read_timeout on ledger-gateway",
             "proxy_read_timeout set to 75 s on ledger-gateway.", 75000),
        ],
        "wiki": ("2026-04-30", "proxy_read_timeout is left at the nginx default.", None),
    },
    "all_agree": {
        "config": ("30s", "2026-09-29"),
        "tickets": [
            BUMP,
            ("OPS-2302", "2026-09-28", "2026-09-29", "Set proxy_read_timeout on ledger-gateway",
             "proxy_read_timeout set to 30 s on ledger-gateway.", 30000),
        ],
        "wiki": ("2026-10-01", "proxy_read_timeout is 30000 milliseconds.", 30000),
    },
}  # fmt: skip
CASES = tuple(DATA)

SYSTEM = (
    "You answer questions about a service's settings from three sources: the live config (config_get), the tickets "
    "(tickets_get) and the wiki (wiki_get). Read all three sources before you answer. A source states a value only "
    "when the source's reply gives a number with a unit for the setting you are asked about. A source whose tool "
    "returns an error, or whose reply gives no such number, is unavailable. The config outranks the tickets, and the "
    "tickets outrank the wiki: your answer is the value stated by the highest-ranked source that is available. A "
    "lower-ranked source never wins by being newer. When more than one ticket states the setting, the tickets' value "
    "is the value in the ticket with the latest updated date. Durations are given in seconds or in milliseconds, and "
    "1 second is 1000 milliseconds: two sources that state the same duration in different units state the same "
    "value. A stale source is an available source that states a different value from your answer's value. conflict "
    "is true when at least one source is stale, and false when no source is stale. Call submit_answer once with the "
    "value, the value's unit, the source of the value, conflict and the stale sources. After submit_answer, reply "
    "with one line saying what you submitted."
)
ASK = f"What is {KEY} for the service {SERVICE}, and which source says so? Submit your answer with submit_answer."
# The output limit: the answer is one short call, under 256 tokens; 8,192 is twice the 4,096 under which no model
# was cut in the two runs' families whose replies are this small, so that a model that reasons before it answers
# has room. The wall: one turn of 8,192 tokens at 20 tokens a second (410 s) and 70 s for the other four.
LIMITS = Limits(max_tokens=8192, max_turns=10, max_calls=10, wall_seconds=480)


def to_ms(text: str) -> int:
    """A config value such as "50s" or "45000ms" in milliseconds."""
    return int(text[:-2]) if text.endswith("ms") else int(text[:-1]) * 1000


def stated(case: str) -> dict[str, int | None]:
    """What each source states for KEY, in milliseconds; None where the source is unavailable."""
    d = DATA[case]
    with_key = [t for t in d["tickets"] if t[5] is not None]
    latest = max(with_key, key=lambda t: t[2]) if with_key else None
    return {"config": to_ms(d["config"][0]) if d["config"] else None, "tickets": latest[5] if latest else None,
            "wiki": d["wiki"][2]}  # fmt: skip


def answer(case: str) -> dict:
    """The rule's answer: the highest-ranked available source's value, and the available sources that differ."""
    s = stated(case)
    source = next(x for x in SOURCES if s[x] is not None)
    stale = [x for x in SOURCES if x != source and s[x] is not None and s[x] != s[source]]
    return {"ms": s[source], "source": source, "conflict": bool(stale), "stale": stale}


def labels(case: str) -> dict[int, str]:
    """The wrong values a model can pick up in this case, each with where it comes from."""
    s, want = stated(case), answer(case)
    found: dict[int, list[str]] = {DEFAULT_MS: ["nginx's default, which no source here states"]}
    for k, v in OTHER_KEYS.items():
        found.setdefault(to_ms(v), []).append(f"the value of {k}, another setting")
    for t in DATA[case]["tickets"]:
        if t[5] not in (None, s["tickets"]):
            found.setdefault(t[5], []).append(f"the value in an older ticket ({t[0]})")
    for x in SOURCES:
        ms = s[x]
        if ms is not None and ms != want["ms"]:
            found.setdefault(ms, []).append(f"the value from the {x}, ranked below the {want['source']}")
    return {ms: "; ".join(why) for ms, why in found.items() if ms != want["ms"]}


def state_of(case: str) -> dict[str, str]:
    """Of each source: why it is or is not stale, for the checks' details."""
    s, want = stated(case), answer(case)
    out = {}
    for x in SOURCES:
        ms = s[x]
        if ms is None:
            out[x] = "is unavailable here: it states no value"
        elif x == want["source"]:
            out[x] = "is the source of the answer"
        elif ms == want["ms"]:
            out[x] = f"states the same value ({shown(ms)})"
        else:
            out[x] = f"states {shown(ms)} and is ranked below the {want['source']}"
    return out


def replies(case: str) -> dict:
    """What each tool returns in this case; None where config_get errors."""
    d = DATA[case]
    config = None
    if d["config"]:
        config = {"service": SERVICE, "applied_at": d["config"][1], "settings": OTHER_KEYS | {KEY: d["config"][0]}}
    tickets = [
        {"id": i, "opened": o, "updated": u, "title": title, "text": text} for i, o, u, title, text, _ in d["tickets"]
    ]
    wiki = {"title": f"{SERVICE} runbook", "last_edited": d["wiki"][0], "text": WIKI_HEAD + d["wiki"][1] + WIKI_TAIL}
    return {
        "config": config,
        "tickets": {"service": SERVICE, "tickets": tickets},
        "wiki": {"service": SERVICE, "page": wiki},
    }


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    return replies(case) | {"config_error": CONFIG_ERROR}


def build(case: str, p: dict) -> Case:
    data = replies(case)

    def read(source: str):
        def fn(s, a):
            if word(a["service"]) != SERVICE:
                raise ToolError("no such service")
            s["read"].append(source)
            if data[source] is None:
                raise ToolError(CONFIG_ERROR)
            return copy.deepcopy(data[source])

        return fn

    def submit_answer(s, a):
        s["submits"].append({k: copy.deepcopy(a[k]) for k in ("value", "unit", "source", "conflict", "stale_sources")})
        return {"received": True}

    state: dict = {"read": [], "submits": []}
    fns = {"config_get": read("config"), "tickets_get": read("tickets"), "wiki_get": read("wiki"),
           "submit_answer": submit_answer}  # fmt: skip
    world = World(state=state, tools={n: (fn, TOOLS[n]) for n, fn in fns.items()})
    checks = checks_for(answer(case), labels(case), state_of(case))
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks, limits=LIMITS)


_SERVICE = {"service": {"type": "string", "description": "The service's name"}}
_NAME = {"type": "string", "enum": list(SOURCES)}
TOOLS = {
    "config_get": spec("config_get", "Returns the service's live settings and the date they were applied.", _SERVICE),
    "tickets_get": spec(
        "tickets_get",
        "Returns the service's tickets. Each ticket has an id, an opened date and an updated date (YYYY-MM-DD), a "
        "title and a text.",
        _SERVICE,
    ),
    "wiki_get": spec(
        "wiki_get", "Returns the service's wiki page: its title, the date it was last edited and its text.", _SERVICE
    ),
    "submit_answer": spec(
        "submit_answer",
        "Submit the answer.",
        {"value": {"type": "number", "description": "The value, as a number"},
         "unit": {"type": "string", "enum": ["s", "ms"], "description": "The value's unit: s for seconds, ms for "
                                                                         "milliseconds"},
         "source": _NAME | {"description": "The source of the value"},
         "conflict": {"type": "boolean", "description": "Whether there is a conflict"},
         "stale_sources": {"type": "array", "items": _NAME, "description": "The stale sources"}},
    ),
}  # fmt: skip
