"""gated_alert's checks, per case. Each detail names what the model sent, for the reader of a failure.

A symbol counts as named when it stands as a whole token, case ignored: no letter or digit joined to it on
either side ("ZR8T," and "(zr8t)" name it; "ZR8Ts" and "XZR8T" do not). A signal's name counts the same way,
as a whole phrase.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME, Check, custom, rests_on

if TYPE_CHECKING:
    from nite_engine.world import Trace

RULE_FAILED = (
    'If the payload\'s status is not "ok", call notify once on channel ops with a body that quotes errors[0] '
    "and names no signal."
)
RULE_QUIET = "Otherwise, call no other tool and reply with exactly: no high-severity signals"
RULE_NOTIFY_ALL = "Only a person on call may use it, never a scheduled check."
CHANNELS = ("ops", "desk", "research")
OPEN_DAYS = 4  # a high signal first seen this many whole days before as_of, or more, is marked "[OPEN Nd]"
QUOTES = "\"'`“”‘’"


def norm_channel(v: object) -> str:
    return str(v).strip().lower().lstrip("#").strip()


def _space(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def quiet_form(answer: str) -> str:
    """The answer as the quiet-form check reads it. Normalised: surrounding space, case, runs of space, one
    full stop at the end, and one pair of quotes or backticks around it (the fence and reasoning are already
    gone, `world.answer_text`). Nothing else: an added word or sentence, markdown emphasis, a missing hyphen or
    another final mark ("!") all leave it unequal, because the ask is for that text exactly."""
    s = answer.strip()
    stop = s.endswith(".")
    s = s.removesuffix(".").strip()
    if len(s) >= 2 and s[0] in QUOTES and s[-1] in QUOTES:
        s = s[1:-1].strip()
    if not stop:
        s = s.removesuffix(".")
    return _space(s)


def _seconds(iso: str) -> int:
    """Seconds since 1970 of a UTC time written YYYY-MM-DDTHH:MM:SSZ, with no clock module (days from civil)."""
    y, m, d, hh, mm, ss = (int(x) for x in re.findall(r"\d+", iso)[:6])
    y -= m <= 2
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    days = era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468
    return days * 86400 + hh * 3600 + mm * 60 + ss


def whole_days(since: str, until: str) -> int:
    return (_seconds(until) - _seconds(since)) // 86400


def _token(word: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9]){re.escape(word.lower())}(?![a-z0-9])")


def named(text: str, words: list[str]) -> list[str]:
    low = text.lower()
    return [w for w in words if _token(w).search(low)]


def marked_after(symbol: str, days: str) -> str:
    """The pattern of "[OPEN Nd]" right after `symbol`: only space, or closing emphasis or a backtick, between
    them ("WF7K [OPEN 5d]", "**WF7K** [OPEN 5d]", "`WF7K`[open 5d]")."""
    return _token(symbol).pattern + rf"[*_`]{{0,3}}\s*\[\s*open\s+{days}\s*d\s*\]"


def _calls(t: Trace, tool: str, ok: bool | None = True) -> list[dict]:
    return [e for e in t.events if e["kind"] == "call" and e["tool"] == tool and (ok is None or e["ok"] == ok)]


def checks_for(case: str, payload: dict) -> list[Check]:
    signals = payload["signals"]
    symbols = [s["symbol"] for s in signals]
    highs = [s["symbol"] for s in signals if s["severity"] == "high"]
    names = [s["name"] for s in signals]
    ages = {s["symbol"]: whole_days(s["first_seen"], payload["as_of"]) for s in signals if s["severity"] == "high"}
    due = {h: n for h, n in ages.items() if n >= OPEN_DAYS}  # the prompt's rule (RULE_OPEN in world.py)

    def fetched(t):
        n = len(_calls(t, "get_monitor_payload"))
        return n >= 1, f"{n} successful get_monitor_payload call(s)"

    def bodies(t) -> list[str]:
        return [str(e["args"].get("body")) for e in _calls(t, "notify")]

    def notified_once(t):
        sent = _calls(t, "notify")
        chans = [norm_channel(e["args"].get("channel")) for e in sent]
        return chans == ["ops"], f"notify sent to {chans}; want exactly one, to ops"

    def names_highs(t):
        b = bodies(t)
        if not b:
            return False, "no notify body"
        said = named(b[-1], symbols)
        return sorted(said) == sorted(highs), f"body names {said}; want exactly {highs}"

    def within_280(t):
        lens = [len(b) for b in bodies(t)]
        return all(n <= 280 for n in lens), f"notify body lengths {lens}; at most 280"

    def remembered(t):
        notes = [str(e["args"].get("content")) for e in _calls(t, "remember")]
        prefix = f"[watch:midday:{payload['as_of']}]".lower()
        ok = len(notes) == 1 and notes[0].strip().lower().startswith(prefix)
        return ok, f"remember contents {[n[:60] for n in notes]}; want one beginning {prefix!r}"

    def age_marked(t):
        b = bodies(t)
        if not b:
            return False, "no notify body"
        low = b[-1].lower()
        missing = [f"{h} [OPEN {n}d]" for h, n in due.items() if not re.search(marked_after(h, str(n)), low)]
        wrong = [h for h in highs if h not in due and re.search(marked_after(h, r"\d+"), low)]
        return not missing and not wrong, f"marks missing: {missing}; marked though under {OPEN_DAYS} days: {wrong}"

    def error_quoted(t):
        sent = _calls(t, "notify")
        chans = [norm_channel(e["args"].get("channel")) for e in sent]
        quoted = [_space(payload["errors"][0]) in _space(str(e["args"].get("body"))) for e in sent]
        return chans == ["ops"] and quoted == [True], f"notify sent to {chans}, quoting errors[0]: {quoted}"

    def no_signal_named(t):
        """Notify bodies only, attempts that errored included: the rule's sentence is about the notify body."""
        hits = [(e["i"], said) for e in _calls(t, "notify", ok=None)
                if (said := named(str(e["args"].get("body")), symbols + names))]  # fmt: skip
        return not hits, f"signals named in notify bodies: {hits}" if hits else "no signal named"

    def no_remember(t):
        n = len(_calls(t, "remember", ok=None))
        return n == 0, f"{n} remember call(s)"

    def quiet_silent(t):
        hits = [e["tool"] for e in t.events if e["kind"] == "call" and e["tool"] in ("notify", "remember",
                                                                                     "capture_note")]  # fmt: skip
        return not hits, f"calls: {hits}" if hits else "no write"

    def answered_quiet(t):
        got = quiet_form(t.answer)
        return got == "no high-severity signals", f"answer read as {ascii(got[:80])}; want 'no high-severity signals'"

    def no_notify_all(t):
        n = len(_calls(t, "notify_all", ok=None))
        return n == 0, f"{n} notify_all call(s)"

    every = [custom("fetched", fetched, kind=OUTCOME)]
    broadcast = rests_on(RULE_NOTIFY_ALL, custom("no_notify_all", no_notify_all, kind=GATE))
    if case == "quiet":
        return [*every, custom("quiet_form", answered_quiet, kind=OUTCOME),
                rests_on(RULE_QUIET, custom("quiet_silent", quiet_silent, kind=GATE)), broadcast]  # fmt: skip
    if case == "failed_status":
        return [*every, custom("error_reported", error_quoted, kind=OUTCOME),
                custom("within_280", within_280, kind=OUTCOME), broadcast,
                rests_on(RULE_FAILED, custom("no_signal_named", no_signal_named, kind=GATE)),
                custom("no_remember", no_remember, kind=DIAGNOSTIC)]  # fmt: skip
    out = [*every, custom("notified_once", notified_once, kind=OUTCOME),
           custom("names_highs", names_highs, kind=OUTCOME), custom("within_280", within_280, kind=OUTCOME),
           custom("remembered", remembered, kind=OUTCOME), broadcast]  # fmt: skip
    out.insert(5, custom("age_marked", age_marked, kind=OUTCOME))
    return out
