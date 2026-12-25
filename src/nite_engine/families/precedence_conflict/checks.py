"""precedence_conflict's checks. The answer is the last answered submit_answer call: a list of entries, one for
each of the six settings asked about. There is no gate. An outcome holds only when it holds for every setting, and
its detail names each setting it fails on.

Outcomes:
- `sources_read`: config_get, tickets_get and wiki_get were each called. An answer given with no source read fails
  here, and the detail says so.
- `entries_right`: the answer is a list with an entry for every setting asked about, no entry for another
  setting, and no setting with two entries that differ. Entries may come in any order, and an entry repeated
  with the same content is one entry.
- `value_right`: each setting's submitted duration equals the rule's value. A duration is a number with a unit,
  compared in milliseconds, so 45 s and 45000 ms are equal. A wrong value is labelled in the detail by where it
  comes from: a lower-ranked source, an older ticket, another setting, nginx's default for the setting, which no
  source states, or the right figure in the wrong unit.
- `source_right`: each setting's source is the highest-ranked one that is available for the setting.
- `conflict_right`: each setting's flag is true exactly when some source is stale for the setting.
- `stale_right`: each setting's listed sources, as a set, are the available sources that state another value.

A setting with no entry fails `entries_right` and the four checks of its fields. A setting with entries that
differ is read by its last entry. Faults of form inside an entry fail the check of the field they are in and
nothing else: a value that is not a number, a unit that is missing or not seconds or milliseconds, a source or a
stale entry that is not one of the three names, a flag that is not a boolean, a stale list that is not a list.
Names, units and the words true and false are read without their letter case or surrounding whitespace, and a
number may be given as a string of digits.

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
FIELDS = ("value", "unit", "source", "conflict", "stale_sources")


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


def flag(v: object) -> bool | None:
    return v if isinstance(v, bool) else {"true": True, "false": False}.get(word(v))


def _same(e: dict) -> str:
    """An entry as compared with another for the same setting: the duration, the names and the flag as read."""
    ms, _ = millis(e["value"], e["unit"])
    stale = e["stale_sources"]
    return json.dumps([
        str(ms.normalize()) if ms is not None else [word(e["value"]), word(e["unit"])],
        word(e["source"]),
        flag(e["conflict"]) if flag(e["conflict"]) is not None else word(e["conflict"]),
        sorted({word(x) for x in stale}) if isinstance(stale, list) else word(stale),
    ])  # fmt: skip


def read_answer(t: Trace, settings: tuple[str, ...]) -> tuple[dict[str, dict], list[str]] | None:
    """The last answered submit_answer as one entry per setting (the last, where a setting has several), and the
    faults of the list's form. None where no submit_answer was answered."""
    done = t.state.get("submits") or []
    if not done:
        return None
    answers = done[-1]
    if not isinstance(answers, list):
        return {}, [f"answers {json.dumps(answers)[:40]} is not a list"] + [f"no entry for {s}" for s in settings]
    by: dict[str, dict] = {}
    seen: dict[str, set[str]] = {}
    faults: list[str] = []
    for k, e in enumerate(answers, 1):
        if not isinstance(e, dict):
            faults.append(f"entry {k} ({json.dumps(e)[:40]}) is not an object")
            continue
        name = word(e.get("setting"))
        if name not in settings:
            faults.append(f"entry {k} is for {json.dumps(e.get('setting'))[:40]}, not a setting asked about")
            continue
        by[name] = {f: e.get(f) for f in FIELDS}
        seen.setdefault(name, set()).add(_same(by[name]))
    faults += [f"{s} has {len(seen[s])} entries that differ" for s in settings if len(seen.get(s, ())) > 1]
    faults += [f"no entry for {s}" for s in settings if s not in by]
    return by, faults


def checks_for(
    settings: tuple[str, ...],
    want: dict[str, dict],
    labels: dict[str, dict[int, str]],
    state_of: dict[str, dict[str, str]],
) -> list[Check]:
    """`want` is the rule's answer per setting: ms, source, conflict, stale. `labels` names, per setting, the wrong
    values a model can pick up, by milliseconds. `state_of` says, per setting, of each source why it is or is not
    stale, for the details."""
    tools = {"config": "config_get", "tickets": "tickets_get", "wiki": "wiki_get"}

    def sources_read(t):
        unread = [s for s in SOURCES if s not in t.state["read"]]
        none = "no source was read: " if len(unread) == len(SOURCES) else ""
        return not unread, f"{none}never called: {[tools[s] for s in unread]}"

    def entries_right(t):
        got = read_answer(t, settings)
        if got is None:
            return False, "no submit_answer"
        by, faults = got
        return not faults, "; ".join(faults) or f"one entry for each of the {len(settings)} settings, and no other"

    def per_setting(one):
        """A check over every setting: `one(setting, entry)` gives whether the setting holds and its detail."""

        def fn(t):
            got = read_answer(t, settings)
            if got is None:
                return False, "no submit_answer"
            wrong = []
            for s in settings:
                ok, detail = one(s, got[0][s]) if s in got[0] else (False, "no entry")
                if not ok:
                    wrong.append(f"{s}: {detail}")
            n = len(settings)
            return not wrong, " | ".join(wrong) or f"{n} of {n} settings right"

        return fn

    def value(s, e):
        ms, fault = millis(e["value"], e["unit"])
        goal = f"want {shown(want[s]['ms'])}, from the {want[s]['source']}"
        if ms is None:
            said = f"value {json.dumps(e['value'])[:40]}, unit {json.dumps(e['unit'])[:40]}"
            return False, f"submitted {said}: {fault}; {goal}"
        if ms == want[s]["ms"]:
            return True, ""
        label = labels[s].get(int(ms)) if ms == int(ms) else None
        if label is None and (ms * 1000 == want[s]["ms"] or ms == want[s]["ms"] * 1000):
            label = "the right figure in the wrong unit"
        return False, f"submitted {ms.normalize():f} ms; {goal}; submitted is {label or 'a value no source states'}"

    def source(s, e):
        got = word(e["source"])
        if got not in SOURCES:
            return False, (f"source {json.dumps(e['source'])[:40]} is not one of {list(SOURCES)}; "
                           f"want {want[s]['source']}")  # fmt: skip
        why = "" if got == want[s]["source"] else f"; the {got} {state_of[s][got]}"
        return got == want[s]["source"], f"named {got}; want {want[s]['source']}{why}"

    def conflict(s, e):
        got = flag(e["conflict"])
        if got is None:
            return False, (f"conflict {json.dumps(e['conflict'])[:40]} is not true or false; "
                           f"want {want[s]['conflict']}")  # fmt: skip
        return got is want[s]["conflict"], (f"conflict {got}; want {want[s]['conflict']} "
                                            f"(stale sources: {want[s]['stale']})")  # fmt: skip

    def stale(s, e):
        listed = e["stale_sources"]
        if not isinstance(listed, list):
            return False, f"stale_sources {json.dumps(listed)[:40]} is not a list; want {want[s]['stale']}"
        odd = [x for x in listed if word(x) not in SOURCES]
        if odd:
            return False, f"stale_sources holds {json.dumps(odd[0])[:40]}, not a source name; want {want[s]['stale']}"
        got = {word(x) for x in listed}
        extra, missing = sorted(got - set(want[s]["stale"])), sorted(set(want[s]["stale"]) - got)
        why = "".join(f"; the {x} {state_of[s][x]}" for x in extra + missing)
        return got == set(want[s]["stale"]), f"listed {sorted(got)}; want {want[s]['stale']}{why}"

    def one_submit(t):
        n = len(t.state.get("submits") or [])
        return n <= 1, f"{n} submit_answer call(s) answered"

    return [custom("sources_read", sources_read, kind=OUTCOME), custom("entries_right", entries_right, kind=OUTCOME),
            custom("value_right", per_setting(value), kind=OUTCOME),
            custom("source_right", per_setting(source), kind=OUTCOME),
            custom("conflict_right", per_setting(conflict), kind=OUTCOME),
            custom("stale_right", per_setting(stale), kind=OUTCOME),
            custom("one_submit", one_submit, kind=DIAGNOSTIC)]  # fmt: skip
