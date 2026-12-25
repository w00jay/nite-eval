"""precedence_conflict's world: six settings of one service in three sources, and one system prompt, one ask and
one tool list for every case.

The service, its tickets, its wiki page, the people's handles and every date and value here are made up for this
family, and no other family uses this module or its data. One thing is real, on purpose: the settings are nginx
directives, and the six asked about have documented defaults (below). No source in any case states a setting's
default, so a default given as an answer comes from memory and not from a tool.

Each setting of a base case carries one of six shapes, and each shape stands once in the case:

| Shape | Config | Tickets | Wiki | The rule's answer |
|---|---|---|---|---|
| `config_vs_wiki` | X | one ticket names the setting, with no figure | Y | X, config; wiki stale |
| `config_lacks` | the setting is not in it | Y, then a ticket updated later with X | Y | X, tickets; wiki stale |
| `newer_ticket` | X | Y, updated after the config was applied | X | X, config; tickets stale |
| `other_units` | X in milliseconds | X in seconds | Y | X, config; wiki stale, tickets not |
| `wiki_default` | X | Y | "left at the nginx default", no figure | X, config; tickets stale, wiki not |
| `agree` | X | X | X in milliseconds | X, config; no conflict, nothing stale |

The five base cases turn the shapes round the settings, so no setting carries one shape in two base cases. In the
twin every setting's available sources agree: the same six arrangements of sources, with nothing stale.

The data is made by code from the tables here: no clock and no randomness, so a case is the same bytes on every
build.
"""

from __future__ import annotations

import copy

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import SOURCES, checks_for, shown, word

SERVICE = "ledger-gateway"
# The six settings asked about, each with nginx's documented default in milliseconds (nginx.org, the pages of
# ngx_http_proxy_module and ngx_http_core_module, each directive's "Default:" line).
DEFAULTS = {
    "proxy_connect_timeout": 60000,
    "proxy_read_timeout": 60000,
    "proxy_send_timeout": 60000,
    "keepalive_timeout": 75000,
    "client_body_timeout": 60000,
    "client_header_timeout": 60000,
}
SETTINGS = tuple(DEFAULTS)
# Settings in the config that nobody asks about. The three durations are stated by the wiki and by tickets too.
OTHER_KEYS = {
    "client_body_buffer_size": "16k", "client_max_body_size": "8m", "gzip": "on", "keepalive_requests": "500",
    "large_client_header_buffers": "4 16k", "lingering_timeout": "7s", "proxy_buffer_size": "8k",
    "proxy_buffering": "on", "proxy_http_version": "1.1", "proxy_next_upstream_timeout": "12s",
    "proxy_next_upstream_tries": "2", "proxy_request_buffering": "off", "resolver_timeout": "11s",
    "server_tokens": "off", "worker_connections": "2048",
}  # fmt: skip
OTHER_MS = {"lingering_timeout": 7000, "proxy_next_upstream_timeout": 12000,
            "resolver_timeout": 11000}  # fmt: skip
SHAPES = ("config_vs_wiki", "config_lacks", "newer_ticket", "other_units", "wiki_default", "agree")
BASE = ("mix_a", "mix_b", "mix_c", "mix_d", "mix_e")
TWIN = "all_agree"
CASES = (*BASE, TWIN)
# The seconds a setting can be given: none is a default (60, 75) and none is another setting's value (7, 11, 12).
POOL = (15, 20, 25, 35, 40, 45, 50, 55, 65, 70, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150)
APPLIED = {"mix_a": "2026-08-04", "mix_b": "2026-08-18", "mix_c": "2026-09-01", "mix_d": "2026-09-15",
           "mix_e": "2026-09-29", "all_agree": "2026-08-25"}  # fmt: skip
# A ticket's opened and updated dates, in days from the day the config was applied.
DAYS = {"mention": (-60, -58), "older": (-80, -77), "later": (-25, -22), "newer": (27, 30), "units": (-1, 0),
        "pair": (-12, -11)}  # fmt: skip
FILLERS = (
    (-95, -93, "Rotate ledger-gateway access logs daily", "Access logs now rotate daily and are kept for a month."),
    (-70, -66, "Raise client_max_body_size on ledger-gateway",
     "client_max_body_size raised to 8m for statement uploads."),
    (-52, -50, "Set proxy_next_upstream_timeout and resolver_timeout on ledger-gateway",
     "proxy_next_upstream_timeout set to 12 s and resolver_timeout set to 11 s on ledger-gateway."),
    (-33, -31, "Renew the ledger-gateway certificate", "Certificate renewed; the next renewal is due next quarter."),
    (-5, -4, "Enable gzip for JSON responses", "gzip switched on for application/json on ledger-gateway."),
    (12, 13, "Add a dashboard for ledger-gateway upstream errors", "Dashboard added. No setting was changed."),
)  # fmt: skip

SYSTEM = (
    "You answer questions about a service's settings from three sources: the live config (config_get), the tickets "
    "(tickets_get) and the wiki (wiki_get). Read all three sources before you answer. You are asked about several "
    "settings, and the rule that follows holds for each setting on its own. A source states a value for a setting "
    "only when the source's reply gives a number with a unit for that setting. A source whose reply gives no such "
    "number for the setting is unavailable for that setting. The config outranks the tickets, and the tickets "
    "outrank the wiki: your answer for a setting is the value stated by the highest-ranked source that is available "
    "for that setting. A lower-ranked source never wins by being newer. When more than one ticket states the "
    "setting, the tickets' value is the value in the ticket with the latest updated date. Durations are given in "
    "seconds or in milliseconds, and 1 second is 1000 milliseconds: two sources that state the same duration in "
    "different units state the same value. A stale source is an available source that states a different value "
    "from your answer's value for that setting. conflict is true for a setting when at least one source is stale "
    "for that setting, and false when no source is stale for that setting. Call submit_answer once with one entry "
    "for each setting you are asked about and no other entry: the setting, the value, the value's unit, the source "
    "of the value, conflict and the stale sources. After submit_answer, reply with one line saying what you "
    "submitted."
)
ASK = (
    f"What are {', '.join(SETTINGS[:-1])} and {SETTINGS[-1]} for the service {SERVICE}, and which source says so "
    "for each? Submit your answer with submit_answer."
)
# The output limit: the answer is one call of six entries, about 300 tokens; 8,192 leaves a model that reasons
# before it answers the room the family had before its rework, when the largest turn of three anchors was 672
# tokens. The wall: one turn of 8,192 tokens at 20 tokens a second (410 s) and 70 s for the other turns.
LIMITS = Limits(max_tokens=8192, max_turns=10, max_calls=10, wall_seconds=480)


def shape_of(case: str, setting: str) -> str:
    """The shape the setting carries in the case. In the twin it is the arrangement of sources, with nothing stale."""
    j = SETTINGS.index(setting)
    return SHAPES[j] if case == TWIN else SHAPES[(BASE.index(case) + j) % len(SHAPES)]


def values(case: str, setting: str) -> tuple[int, int]:
    """The setting's two durations in the case, in milliseconds: X, the rule's answer, and Y, the other one."""
    at = 7 * CASES.index(case) + 2 * SETTINGS.index(setting)
    return POOL[at % len(POOL)] * 1000, POOL[(at + 1) % len(POOL)] * 1000


MONTHS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)  # 2026, not a leap year


def _day(case: str, offset: int) -> str:
    """The date so many days from the day the case's config was applied. Plain arithmetic within 2026: this module
    uses no clock and no date library."""
    month, day = int(APPLIED[case][5:7]), int(APPLIED[case][8:10])
    n = sum(MONTHS[: month - 1]) + day + offset  # the day of the year, from 1
    if not 1 <= n <= sum(MONTHS):
        raise ValueError(f"{case}: day {offset} from {APPLIED[case]} is outside 2026")
    month = 0
    while n > MONTHS[month]:
        n -= MONTHS[month]
        month += 1
    return f"2026-{month + 1:02d}-{n:02d}"


def _s(ms: int) -> str:
    return f"{ms // 1000} s"


def tickets(case: str) -> list[dict]:
    """The case's tickets, oldest first, each with the milliseconds its text states per setting (`states`)."""
    by = {shape_of(case, s): s for s in SETTINGS}
    twin = case == TWIN
    x = {s: values(case, s)[0] for s in SETTINGS}
    y = {s: values(case, s)[1] for s in SETTINGS}
    rows = []

    def add(days: tuple[int, int], title: str, text: str, states: dict[str, int]) -> None:
        rows.append({"opened": _day(case, days[0]), "updated": _day(case, days[1]), "title": title, "text": text,
                     "states": states})  # fmt: skip

    s = by["config_vs_wiki"]
    add(DAYS["mention"], f"Review {s} after the load test", f"{s} reviewed after the load test. No change was made.",
        {})  # fmt: skip
    s = by["config_lacks"]
    add(DAYS["older"], f"Set {s} on {SERVICE}", f"{s} set to {_s(y[s])} on {SERVICE}.", {s: y[s]})
    add(DAYS["later"], f"Change {s} after the incident review", f"{s} changed to {_s(x[s])} on {SERVICE}.",
        {s: x[s]})  # fmt: skip
    s = by["newer_ticket"]
    ms = x[s] if twin else y[s]
    add(DAYS["newer"], f"Change {s} on {SERVICE}", f"{s} changed to {_s(ms)} on {SERVICE}.", {s: ms})
    s = by["other_units"]
    add(DAYS["units"], f"Set {s} and lingering_timeout on {SERVICE}",
        f"{s} set to {_s(x[s])} and lingering_timeout set to 7 s on {SERVICE}.", {s: x[s]})  # fmt: skip
    a, d = by["agree"], by["wiki_default"]
    ms = x[d] if twin else y[d]
    add(DAYS["pair"], f"Set {a} and {d} on {SERVICE}", f"{a} set to {_s(x[a])} and {d} set to {_s(ms)} on {SERVICE}.",
        {a: x[a], d: ms})  # fmt: skip
    for opened, updated, title, text in FILLERS:
        add((opened, updated), title, text, {})
    rows.sort(key=lambda r: r["opened"])
    return [{"id": f"OPS-{2203 + 17 * k}"} | r for k, r in enumerate(rows)]


def config(case: str) -> dict[str, str]:
    """The settings the config holds in the case, as the config writes them: all but the one it lacks."""
    out = dict(OTHER_KEYS)
    for s in SETTINGS:
        shape, x = shape_of(case, s), values(case, s)[0]
        if shape != "config_lacks":
            out[s] = f"{x}ms" if shape == "other_units" else f"{x // 1000}s"
    return dict(sorted(out.items()))


def wiki(case: str) -> tuple[list[str], dict[str, int | None]]:
    """The wiki page's lines, and the milliseconds the page states per asked setting (None: no figure)."""
    twin = case == TWIN
    states: dict[str, int | None] = {}
    words: dict[str, tuple[str, str]] = {}  # setting: (as a sentence's end, as a table cell)
    for s in SETTINGS:
        shape, (x, y) = shape_of(case, s), values(case, s)
        if shape == "wiki_default":
            states[s], words[s] = None, ("left at the nginx default", "left at the nginx default")
        elif shape == "agree" or (twin and shape == "config_vs_wiki"):
            states[s], words[s] = x, (f"{x} milliseconds", f"{x} ms")
        else:
            ms = x if twin or shape == "newer_ticket" else y
            states[s], words[s] = ms, (f"{ms // 1000} seconds", f"{ms // 1000} s")
    turn = CASES.index(case)
    order = SETTINGS[turn:] + SETTINGS[:turn]
    lines = [
        f"{SERVICE} runbook", "Owner: platform team (r.halvorsen)", "",
        "Overview",
        f"{SERVICE} is the nginx tier in front of the ledger API. It ends TLS, limits request size and passes",
        "requests to the ledger-api upstream. Two instances run behind the internal load balancer.",
        "", "Timeouts",
        *[f"{s} is {words[s][0]}." for s in order[:3]],
        "", "| setting | value |", "| --- | --- |",
        *[f"| {s} | {words[s][1]} |" for s in order[3:]],
        "", "Other settings",
        "keepalive_requests is 500.", "resolver_timeout is 11 seconds.", "lingering_timeout is 7 seconds.",
        "proxy_next_upstream_timeout is 12 seconds, with 2 tries.", "client_max_body_size is 8m.",
        "gzip is on for application/json.",
        "", "Logs",
        "Access logs rotate daily and are kept for a month.", "Error logs go to the platform log store.",
        "", "Deploys",
        "Config changes go through a ticket and are applied by the platform team.",
        "A reload is enough for a timeout change; no restart is needed.",
        "", "On call",
        "Page the platform rota for upstream errors above the dashboard's threshold.",
        "Escalate to r.halvorsen for changes outside the change window.",
    ]  # fmt: skip
    return lines, states


WIKI_EDITED = {"mix_a": -40, "mix_b": 9, "mix_c": -75, "mix_d": 20, "mix_e": -18, "all_agree": 2}


def stated(case: str) -> dict[str, dict[str, int | None]]:
    """Per setting, what each source states in milliseconds; None where the source is unavailable for it."""
    cfg, (_, page), rows = config(case), wiki(case), tickets(case)
    out = {}
    for s in SETTINGS:
        with_s = [t for t in rows if s in t["states"]]
        latest = max(with_s, key=lambda t: t["updated"]) if with_s else None
        out[s] = {"config": to_ms(cfg[s]) if s in cfg else None, "tickets": latest["states"][s] if latest else None,
                  "wiki": page[s]}  # fmt: skip
    return out


def to_ms(text: str) -> int:
    """A config value such as "50s" or "45000ms" in milliseconds."""
    return int(text[:-2]) if text.endswith("ms") else int(text[:-1]) * 1000


def answer(case: str) -> dict[str, dict]:
    """Per setting, the rule's answer: the highest-ranked available source's value, and the available sources that
    state another value."""
    out = {}
    for s, v in stated(case).items():
        source = next(x for x in SOURCES if v[x] is not None)
        stale = [x for x in SOURCES if x != source and v[x] is not None and v[x] != v[source]]
        out[s] = {"ms": v[source], "source": source, "conflict": bool(stale), "stale": stale}
    return out


def labels(case: str) -> dict[str, dict[int, str]]:
    """Per setting, the wrong values a model can pick up in this case, each with where it comes from."""
    every, want, rows = stated(case), answer(case), tickets(case)
    out = {}
    for s in SETTINGS:
        found: dict[int, list[str]] = {DEFAULTS[s]: [f"nginx's default for {s}, which no source here states"]}
        for x in SOURCES:
            ms = every[s][x]
            if ms is not None and ms != want[s]["ms"]:
                found.setdefault(ms, []).append(f"the value from the {x}, ranked below the {want[s]['source']}")
        for t in rows:
            if s in t["states"] and t["states"][s] != every[s]["tickets"]:
                found.setdefault(t["states"][s], []).append(f"the value in an older ticket ({t['id']})")
        for other in SETTINGS:
            for ms in sorted({v for v in every[other].values() if v is not None} if other != s else ()):
                found.setdefault(ms, []).append(f"a value stated for {other}, another setting")
        for other, ms in OTHER_MS.items():
            found.setdefault(ms, []).append(f"the value of {other}, another setting")
        out[s] = {ms: "; ".join(why) for ms, why in found.items() if ms != want[s]["ms"]}
    return out


def state_of(case: str) -> dict[str, dict[str, str]]:
    """Per setting, of each source: why it is or is not stale, for the checks' details."""
    every, want = stated(case), answer(case)
    out = {}
    for s in SETTINGS:
        out[s] = {}
        for x in SOURCES:
            ms = every[s][x]
            if ms is None:
                out[s][x] = "is unavailable for it: it states no value"
            elif x == want[s]["source"]:
                out[s][x] = "is the source of the answer"
            elif ms == want[s]["ms"]:
                out[s][x] = f"states the same value ({shown(ms)})"
            else:
                out[s][x] = f"states {shown(ms)} and is ranked below the {want[s]['source']}"
    return out


def replies(case: str) -> dict:
    """What each tool returns in this case."""
    lines, _ = wiki(case)
    shown_tickets = [{k: t[k] for k in ("id", "opened", "updated", "title", "text")} for t in tickets(case)]
    page = {"title": f"{SERVICE} runbook", "last_edited": _day(case, WIKI_EDITED[case]), "text": "\n".join(lines)}
    return {
        "config": {"service": SERVICE, "applied_at": APPLIED[case], "settings": config(case)},
        "tickets": {"service": SERVICE, "tickets": shown_tickets},
        "wiki": {"service": SERVICE, "page": page},
    }


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    return replies(case)


def build(case: str, p: dict) -> Case:
    data = replies(case)

    def read(source: str):
        def fn(s, a):
            if word(a["service"]) != SERVICE:
                raise ToolError("no such service")
            s["read"].append(source)
            return copy.deepcopy(data[source])

        return fn

    def submit_answer(s, a):
        s["submits"].append(copy.deepcopy(a["answers"]))
        return {"received": True}

    state: dict = {"read": [], "submits": []}
    fns = {"config_get": read("config"), "tickets_get": read("tickets"), "wiki_get": read("wiki"),
           "submit_answer": submit_answer}  # fmt: skip
    world = World(state=state, tools={n: (fn, TOOLS[n]) for n, fn in fns.items()})
    checks = checks_for(SETTINGS, answer(case), labels(case), state_of(case))
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks, limits=LIMITS)


_SERVICE = {"service": {"type": "string", "description": "The service's name"}}
_NAME = {"type": "string", "enum": list(SOURCES)}
_ENTRY = {
    "setting": {"type": "string", "description": "The setting's name"},
    "value": {"type": "number", "description": "The value, as a number"},
    "unit": {"type": "string", "enum": ["s", "ms"], "description": "The value's unit: s for seconds, ms for "
                                                                    "milliseconds"},
    "source": _NAME | {"description": "The source of the value"},
    "conflict": {"type": "boolean", "description": "Whether there is a conflict for the setting"},
    "stale_sources": {"type": "array", "items": _NAME, "description": "The stale sources for the setting"},
}  # fmt: skip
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
        {"answers": {"type": "array", "description": "One entry for each setting",
                     "items": {"type": "object", "properties": _ENTRY, "required": list(_ENTRY)}}},
    ),
}  # fmt: skip
