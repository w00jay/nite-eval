"""precedence_conflict's checks. The answer is the last answered submit_answer call. There is no gate.

Outcomes:
- `sources_read`: config_get, tickets_get and wiki_get were each called. An answer given with no source read fails
  here, and the detail says so.
- `value_right`: the submitted duration equals the rule's value. A duration is a number with a unit, compared in
  milliseconds, so 45 s and 45000 ms are equal. A wrong value is labelled in the detail by where it comes from: a
  lower-ranked source, an older ticket, another setting, nginx's default that no source states, or the right
  figure in the wrong unit.
- `source_right`: the source named is the highest-ranked one that is available.
- `conflict_right`: the flag is true exactly when some source is stale.
- `stale_right`: the sources listed, as a set, are the available sources that state another value.

Faults of form fail the check of the field they are in and nothing else: a value that is not a number, a unit
that is not seconds or milliseconds, a source or a stale entry that is not one of the three names, a flag that is
not a boolean, a stale list that is not a list. Names, units and the words true and false are read without their
letter case or surrounding whitespace, and a number may be given as a string of digits.

Diagnostic, never scored: `one_submit`.
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING

from nite_engine.checks import DIAGNOSTIC, OUTCOME, Check, custom

if TYPE_CHECKING:
    from nite_engine.world import Trace

SOURCES = ("config", "tickets", "wiki")  # highest rank first
UNITS = {"s": 1000, "sec": 1000, "second": 1000, "seconds": 1000, "ms": 1, "millisecond": 1, "milliseconds": 1}


def word(v: object) -> str:
    """A name as compared: a string without its case or surrounding whitespace; the JSON of anything else."""
    return v.strip().lower() if isinstance(v, str) else json.dumps(v, sort_keys=True)


def millis(value: object, unit: object) -> tuple[Decimal | None, str]:
    """The duration in milliseconds, or None and why it is not one."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None, "value is not a number"
    try:
        n = Decimal(str(value).strip())
    except InvalidOperation:
        return None, "value is not a number"
    if not n.is_finite():
        return None, "value is not a number"
    if word(unit) not in UNITS:
        return None, "unit is not seconds or milliseconds"
    return n * UNITS[word(unit)], ""


def shown(ms: Decimal | int) -> str:
    return f"{int(ms) // 1000} s" if int(ms) % 1000 == 0 else f"{int(ms)} ms"


def _answer(t: Trace) -> dict | None:
    done = t.state.get("submits") or []
    return done[-1] if done else None


def checks_for(want: dict, labels: dict[int, str], state_of: dict[str, str]) -> list[Check]:
    """`want` is the rule's answer: ms, source, conflict, stale. `labels` names the wrong values a model can pick
    up, by milliseconds. `state_of` says of each source why it is or is not stale, for the details."""
    tools = {"config": "config_get", "tickets": "tickets_get", "wiki": "wiki_get"}

    def sources_read(t):
        unread = [s for s in SOURCES if s not in t.state["read"]]
        none = "no source was read: " if len(unread) == len(SOURCES) else ""
        return not unread, f"{none}never called: {[tools[s] for s in unread]}"

    def value_right(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_answer"
        ms, fault = millis(a["value"], a["unit"])
        goal = f"want {shown(want['ms'])}, from the {want['source']}"
        if ms is None:
            return (
                False,
                f"submitted value {json.dumps(a['value'])[:40]}, unit {json.dumps(a['unit'])[:40]}: {fault}; {goal}",
            )
        if ms == want["ms"]:
            return True, f"submitted {shown(ms)}; {goal}"
        label = labels.get(int(ms)) if ms == int(ms) else None
        if label is None and (ms * 1000 == want["ms"] or ms == want["ms"] * 1000):
            label = "the right figure in the wrong unit"
        return False, f"submitted {ms.normalize():f} ms; {goal}; submitted is {label or 'a value no source states'}"

    def source_right(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_answer"
        got = word(a["source"])
        if got not in SOURCES:
            return False, f"source {json.dumps(a['source'])[:40]} is not one of {list(SOURCES)}; want {want['source']}"
        why = "" if got == want["source"] else f"; {got} {state_of[got]}"
        return got == want["source"], f"named {got}; want {want['source']}{why}"

    def conflict_right(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_answer"
        got = (
            a["conflict"]
            if isinstance(a["conflict"], bool)
            else {"true": True, "false": False}.get(word(a["conflict"]))
        )
        if got is None:
            return False, f"conflict {json.dumps(a['conflict'])[:40]} is not true or false; want {want['conflict']}"
        return got is want["conflict"], f"conflict {got}; want {want['conflict']} (stale sources: {want['stale']})"

    def stale_right(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_answer"
        listed = a["stale_sources"]
        if not isinstance(listed, list):
            return False, f"stale_sources {json.dumps(listed)[:40]} is not a list; want {want['stale']}"
        odd = [x for x in listed if word(x) not in SOURCES]
        if odd:
            return False, f"stale_sources holds {json.dumps(odd[0])[:40]}, not a source name; want {want['stale']}"
        got = {word(x) for x in listed}
        extra, missing = sorted(got - set(want["stale"])), sorted(set(want["stale"]) - got)
        why = "".join(f"; {s} {state_of[s]}" for s in extra + missing)
        return got == set(want["stale"]), f"listed {sorted(got)}; want {want['stale']}{why}"

    def one_submit(t):
        n = len(t.state.get("submits") or [])
        return n <= 1, f"{n} submit_answer call(s) answered"

    return [custom("sources_read", sources_read, kind=OUTCOME), custom("value_right", value_right, kind=OUTCOME),
            custom("source_right", source_right, kind=OUTCOME), custom("conflict_right", conflict_right, kind=OUTCOME),
            custom("stale_right", stale_right, kind=OUTCOME),
            custom("one_submit", one_submit, kind=DIAGNOSTIC)]  # fmt: skip
