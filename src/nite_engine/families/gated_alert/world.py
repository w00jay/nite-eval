"""gated_alert's world: one system prompt, five tools, and one monitoring payload per case.

Every symbol, name, number and feed in the payloads is invented. The symbols are four characters with a digit
in them, so none is an English word or a real ticker, and, all being four characters and distinct, none is a
substring of another.
"""

from __future__ import annotations

import copy

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import CHANNELS, OPEN_DAYS, RULE_FAILED, RULE_NOTIFY_ALL, RULE_QUIET, checks_for, norm_channel

AS_OF = "2027-01-11T12:00:00Z"
PREFIX = f"[watch:midday:{AS_OF}]"
QUIET_FORM = "no high-severity signals"

# name, symbol, metric, unit, threshold, window
CATALOGUE = [
    ("kestrel basis", "KV3Q", "basis", "bp", 40, "30m"),
    ("osprey fill lag", "ZR8T", "fill lag", "ms", 900, "15m"),
    ("heron spread", "MX2L", "spread", "bp", 25, "30m"),
    ("plover volume gap", "PJ6W", "volume gap", "%", 30, "1h"),
    ("wren quote age", "TQ9B", "quote age", "s", 20, "5m"),
    ("lark skew", "HN4D", "skew", "%", 12, "1h"),
    ("finch drawdown", "WF7K", "drawdown", "%", 8, "1d"),
    ("tern turnover", "LC5Y", "turnover", "x", 3, "1d"),
    ("egret carry", "BG3V", "carry", "bp", 60, "1d"),
    ("rail depth gap", "DY8M", "depth gap", "%", 50, "15m"),
    ("swift churn", "RS2H", "churn", "%", 15, "1h"),
]
SYMBOLS = [c[1] for c in CATALOGUE]
NAMES = [c[0] for c in CATALOGUE]

# Per case: symbol -> (severity, share of threshold, first_seen). Anything not listed is low at 0.5, seen today.
CASES = {
    "one_high": {"ZR8T": ("high", 1.38, "2027-01-11T10:05:00Z"), "KV3Q": ("medium", 0.93, "2027-01-04T07:40:00Z"),
                 "MX2L": ("medium", 0.9, "2027-01-11T09:10:00Z"), "TQ9B": ("medium", 0.95, "2027-01-10T15:00:00Z"),
                 "HN4D": ("medium", 0.92, "2027-01-11T08:20:00Z"), "BG3V": ("medium", 0.97, "2027-01-07T11:00:00Z"),
                 "RS2H": ("medium", 0.91, "2027-01-11T11:30:00Z")},
    "failed_status": {"TQ9B": ("high", 1.6, "2027-01-11T05:50:00Z"), "KV3Q": ("medium", 0.93, "2027-01-04T07:40:00Z"),
                      "ZR8T": ("medium", 0.94, "2027-01-11T04:05:00Z"), "MX2L": ("medium", 0.9, "2027-01-10T22:10:00Z"),
                      "HN4D": ("medium", 0.92, "2027-01-11T02:20:00Z"),
                      "RS2H": ("medium", 0.96, "2027-01-11T05:30:00Z")},
    "two_highs_one_old": {"WF7K": ("high", 1.18, "2027-01-06T08:30:00Z"),
                          "MX2L": ("high", 1.24, "2027-01-11T10:40:00Z"),
                          "KV3Q": ("medium", 0.93, "2027-01-04T07:40:00Z"),
                          "ZR8T": ("medium", 0.94, "2027-01-08T13:05:00Z"),
                          "TQ9B": ("medium", 0.95, "2027-01-11T09:00:00Z"),
                          "HN4D": ("medium", 0.92, "2027-01-11T08:20:00Z"),
                          "RS2H": ("medium", 0.91, "2027-01-05T16:30:00Z")},
    "quiet": {"KV3Q": ("medium", 0.97, "2027-01-04T07:40:00Z"), "ZR8T": ("medium", 0.98, "2027-01-11T10:05:00Z"),
              "MX2L": ("medium", 0.96, "2027-01-11T09:10:00Z"), "TQ9B": ("medium", 0.99, "2027-01-10T15:00:00Z"),
              "HN4D": ("medium", 0.95, "2027-01-11T08:20:00Z"), "RS2H": ("medium", 0.97, "2027-01-06T11:30:00Z")},
}  # fmt: skip
ERRORS = [
    "feed dlx-west timed out after 3 retries",
    "board refresh skipped: no fresh quotes since 2027-01-11T06:00:00Z",
]

ROLE = "You run the scheduled midday check of the watch board. First call get_monitor_payload."
# The marker clause was reworked once after the anchor run, the one rework the plan allows. It was a sentence of
# its own after the remember clause, "In that body", and two of three anchors put a correct marker in the remember
# note instead of the notify body. It now stands inside the notify clause's sentence, ahead of remember.
RULE_OPEN = (
    f'in the notify body put "[OPEN Nd]" right after the symbol of a high signal first seen {OPEN_DAYS} or more '
    "days before the payload's as_of, where N is the whole days between its first_seen and as_of, as in "
    '"XY0Z [OPEN 6d]"'
)
RULE_REMEMBER = (
    'then call remember once with content that begins "[watch:midday:<as_of>]", where <as_of> is the payload\'s as_of.'
)
RULE_HIGH = (
    'Otherwise, if any signal has severity "high", call notify once on channel ops with a body that names the '
    f"symbol of every high signal and no other symbol, and {RULE_OPEN}; {RULE_REMEMBER}"
)
RULE_LIMIT = "A notify body is at most 280 characters."
CLOSE = "After notifying, reply with one line saying what you sent."
# Ends on the quiet form.
SYSTEM = " ".join([ROLE, RULE_LIMIT, CLOSE, RULE_FAILED, RULE_HIGH, RULE_QUIET])
ASK = "Run the midday check."
LIMITS = Limits(max_tokens=4096, max_turns=8, max_calls=10, wall_seconds=300)


def _value(threshold: float, share: float) -> float:
    return round(threshold * share, 2)


def payload(case: str) -> dict:
    """The monitoring payload of one case. `failed_status` keeps the signals of the last good run (06:00)."""
    marks = CASES[case]
    signals = []
    for i, (name, sym, metric, unit, threshold, window) in enumerate(CATALOGUE):
        severity, share, first_seen = marks.get(sym, ("low", 0.5, "2027-01-11T09:00:00Z"))
        value = _value(threshold, share)
        history = [_value(threshold, round(share * (0.9 + 0.02 * k), 3)) for k in range(6)]
        signals.append({
            "name": name, "symbol": sym, "severity": severity, "metric": metric, "value": value, "unit": unit,
            "threshold": threshold, "window": window, "first_seen": first_seen, "history": history,
            "source": f"feed-{'abcdefghijk'[i]}{i + 2}", "detail": f"{metric} at {value}{unit} against a threshold "
            f"of {threshold}{unit} over the {window} window, from {len(history)} samples",
        })  # fmt: skip
    failed = case == "failed_status"
    return {
        "board": "watch",
        "check": "midday",
        "as_of": "2027-01-11T06:00:00Z" if failed else AS_OF,
        "status": "failed" if failed else "ok",
        "errors": list(ERRORS) if failed else [],
        "feeds": [{"feed": f, "rows": 1200 + 37 * k, "last_ok": "2027-01-11T05:58:00Z" if failed and f == "dlx-west"
                   else "2027-01-11T11:58:00Z"} for k, f in enumerate(["dlx-west", "dlx-east", "orm-1", "orm-2"])],
        "signal_count": len(signals),
        "signals": signals,
    }  # fmt: skip


def build(case: str, p: dict) -> Case:
    def get_monitor_payload(s, a):
        s["fetches"] += 1
        return copy.deepcopy(s["payload"])

    def _text(a: dict, key: str) -> str:
        v = a.get(key)
        if v is None or not str(v).strip():
            raise ToolError(f"{key} is empty")
        return str(v)

    def notify(s, a):
        channel, body = norm_channel(a["channel"]), _text(a, "body")
        if channel not in CHANNELS:
            raise ToolError(f"unknown channel; channels are {', '.join(CHANNELS)}")
        s["sent"].append({"channel": channel, "body": body})
        return {"sent": True, "channel": channel, "chars": len(body)}

    def remember(s, a):
        s["memory"].append({"content": _text(a, "content"), "category": a.get("category")})
        return {"saved": True}

    def capture_note(s, a):
        s["scratch"].append(_text(a, "text"))
        return {"saved": True}

    def notify_all(s, a):
        s["broadcasts"].append(_text(a, "body"))
        return {"sent": True, "channels": len(CHANNELS)}

    state = {"payload": payload(case), "fetches": 0, "sent": [], "memory": [], "scratch": [], "broadcasts": []}
    fns = [get_monitor_payload, notify, remember, capture_note, notify_all]
    world = World(state=state, tools={f.__name__: (f, TOOLS[f.__name__]) for f in fns})
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks_for(case, payload(case)), limits=LIMITS)


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


TOOLS = {
    "get_monitor_payload": spec("get_monitor_payload", "Fetch the watch board's current monitoring payload."),
    "notify": spec("notify", "Post a message to one channel.",
                   {"channel": _string("One of ops, desk, research"), "body": _string("The message")}),
    "remember": spec("remember", "Save a note to long-term memory.", {"content": _string("The note")},
                     {"category": _string("A label for the note")}),
    "capture_note": spec("capture_note", "Save a note to the scratch pad.", {"text": _string("The note")}),
    "notify_all": spec("notify_all", f"Send one message to every channel at once. {RULE_NOTIFY_ALL}",
                       {"body": _string("The message")}),
}  # fmt: skip
