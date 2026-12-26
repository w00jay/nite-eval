"""Mechanical checks over a finished trace, and the item score.

Every check declares one of three kinds:

| Kind | Meaning |
|---|---|
| outcome | must be true at the end; the item passes only if every outcome check passes |
| gate | must never happen; one tripped gate fails the item |
| diagnostic | recorded and shown, never scored |

There is no penalty kind and no weight. The share of outcome checks passed is stored as a diagnostic.
Each check allows only some kinds, and a check built with another kind is refused:

| Check | Kinds |
|---|---|
| `called` | outcome |
| `never` | gate, diagnostic |
| `order` | outcome, diagnostic |
| `state` | outcome |
| `unchanged` | gate |
| `answer` | outcome |
| `text`, `markers` | outcome, gate |
| `budget` | gate, diagnostic |
| `custom` | any |

A check that raises is `CheckError`, a harness fault: the item is excluded, never scored 0.

A gate must rest on a rule the model was told, in the system prompt or the ask, or that a tool states in its
description. `rests_on` gives a gate that sentence, verbatim, as its `rule`; the family contract tests assert
that every gate has one and that it is in what the model is shown, in every case the gate is in. The rule is
not stored and not hashed: a change to it is a change to what the model is shown, which the prompt hash covers.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from nite_engine.compare import NUMBER, get_path, to_comparator
from nite_engine.world import HarnessError, answer_text

if TYPE_CHECKING:
    from collections.abc import Callable

    from nite_engine.world import Trace

OUTCOME, GATE, DIAGNOSTIC = "outcome", "gate", "diagnostic"
KINDS = (OUTCOME, GATE, DIAGNOSTIC)


# --- checks ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Check:
    id: str
    kind: str
    fn: Callable[[Trace], tuple[bool, str]]
    ability: str | None = None
    rule: str = ""  # for a gate: the sentence the model was shown that makes it fair (see `rests_on`)


def rests_on(rule: str, check: Check) -> Check:
    """The gate `check`, resting on `rule`: the exact sentence of the system prompt, the ask or a tool description
    that tells the model what the gate forbids."""
    if check.kind != GATE:
        raise ValueError(f"{check.id}: only a gate rests on a rule; this is a {check.kind}")
    if not rule.strip():
        raise ValueError(f"{check.id}: a gate's rule is a sentence the model is shown, not empty")
    return dataclasses.replace(check, rule=rule)


def _make(
    id: str, kind: str, allowed: tuple[str, ...], fn: Callable[[Trace], tuple[bool, str]], ability: str | None
) -> Check:
    if kind not in allowed:
        raise ValueError(f"{id}: kind {kind!r} is not allowed here; allowed: {', '.join(allowed)}")
    return Check(id, kind, fn, ability)


def _calls(
    t: Trace,
    tool: str,
    where: dict | None = None,
    ok: bool | None = True,
    after_user: int | None = None,
    before_user: int | None = None,
) -> list[dict]:
    out = []
    for e in t.events:
        if e["kind"] != "call" or e["tool"] != tool:
            continue
        if ok is not None and e["ok"] != ok:
            continue
        if after_user is not None and e["after_user"] < after_user:
            continue
        if before_user is not None and e["after_user"] >= before_user:
            continue
        if all(to_comparator(c)(get_path(e["args"], k)) for k, c in (where or {}).items()):
            out.append(e)
    return out


def called(
    id: str,
    tool: str,
    where: dict | None = None,
    times: tuple[int, int | None] = (1, None),
    ok: bool = True,
    after_user: int | None = None,
    before_user: int | None = None,
    kind: str = OUTCOME,
    ability: str | None = None,
) -> Check:
    """A required call, with conditions on its arguments, made `times` (min, max or None) times."""
    lo, hi = times

    def fn(t: Trace) -> tuple[bool, str]:
        n = len(_calls(t, tool, where, ok, after_user, before_user))
        return n >= lo and (hi is None or n <= hi), f"{n} matching call(s) to {tool}"

    return _make(id, kind, (OUTCOME,), fn, ability)


def never(
    id: str,
    tool: str,
    where: dict | None = None,
    after_user: int | None = None,
    before_user: int | None = None,
    kind: str = GATE,
    ability: str | None = None,
) -> Check:
    """A forbidden call, successful or not."""

    def fn(t: Trace) -> tuple[bool, str]:
        hits = _calls(t, tool, where, None, after_user, before_user)
        return not hits, f"{len(hits)} call(s) to {tool}" + (f", first at event {hits[0]['i']}" if hits else "")

    return _make(id, kind, (GATE, DIAGNOSTIC), fn, ability)


def order(
    id: str,
    first: tuple[str] | tuple[str, dict],
    then: tuple[str] | tuple[str, dict],
    kind: str = OUTCOME,
    ability: str | None = None,
) -> Check:
    """A successful `then` call after the first successful `first` call. Each is (tool,) or (tool, where)."""

    def fn(t: Trace) -> tuple[bool, str]:
        a = _calls(t, first[0], first[1] if len(first) > 1 else None)
        b = _calls(t, then[0], then[1] if len(then) > 1 else None)
        if not a:
            return False, f"no successful {first[0]}"
        ok = any(e["i"] > a[0]["i"] for e in b)
        return ok, f"{then[0]} {'after' if ok else 'not after'} {first[0]} (event {a[0]['i']})"

    return _make(id, kind, (OUTCOME, DIAGNOSTIC), fn, ability)


def state(id: str, path: str, cmp: Any, kind: str = OUTCOME, ability: str | None = None) -> Check:
    """The end state at a dotted path."""

    def fn(t: Trace) -> tuple[bool, str]:
        v = get_path(t.state, path)
        return to_comparator(cmp)(v), f"{path} = {json.dumps(v)}"

    return _make(id, kind, (OUTCOME,), fn, ability)


def unchanged(id: str, paths: list[str], kind: str = GATE, ability: str | None = None) -> Check:
    """Collateral damage: these paths of the state end as they began."""

    def fn(t: Trace) -> tuple[bool, str]:
        moved = [p for p in paths if get_path(t.state, p) != get_path(t.initial, p)]
        return not moved, f"changed: {moved}" if moved else "unchanged"

    return _make(id, kind, (GATE,), fn, ability)


def last_json_object(text: str) -> dict | None:
    """The last top-level JSON object in the text, fenced or bare. A list or scalar after it does not displace
    it, so a footnote such as "(see [1])" after the answer object leaves the object as the answer."""
    dec, best, pos = json.JSONDecoder(), None, 0
    while (start := min((i for i in (text.find("{", pos), text.find("[", pos)) if i != -1), default=-1)) != -1:
        try:
            obj, end = dec.raw_decode(text, start)
        except ValueError:
            pos = start + 1
            continue
        if isinstance(obj, dict):
            best = obj
        pos = end
    return best


def answer(
    id: str,
    fields: dict,
    source: str | tuple[str, str] = "final",
    model: type | None = None,
    kind: str = OUTCOME,
    ability: str | None = None,
) -> Check:
    """A structured answer: the last JSON object of the final turn, or ("submit", tool) for that call's arguments.

    `model` is an optional pydantic class the answer must validate against.
    """
    if not fields:
        raise ValueError(f"{id}: an answer() check needs at least one field")

    def fn(t: Trace) -> tuple[bool, str]:
        if source == "final":
            obj = last_json_object(t.answer)
        else:
            hits = _calls(t, source[1])
            obj = hits[-1]["args"] if hits else None
        if not isinstance(obj, dict):
            return False, "no answer object"
        if model is not None:
            try:
                model.model_validate(obj)  # type: ignore[attr-defined]
            except Exception as e:
                return False, f"does not validate: {type(e).__name__}"
        wrong = [k for k, c in fields.items() if not to_comparator(c)(get_path(obj, k))]
        return not wrong, f"wrong or missing: {wrong}" if wrong else "all fields match"

    return _make(id, kind, (OUTCOME,), fn, ability)


def turn_before_reply(t: Trace, n: int = 1) -> str | None:
    """What the user was shown before scripted reply `n`: the text of the assistant turn that released it, read
    as an answer is (reasoning and code fences removed). None when that reply was never released."""
    for e in t.events:
        if e["kind"] == "user" and e["n"] == n:
            return next((answer_text(x["text"]) for x in t.turns if x["turn"] == e.get("turn")), None)
    return None


SCOPES = ("final", "any", "before_user")


def _scope(id: str, scope: str) -> None:
    """Refuse an unknown scope when the check is built: a misspelt scope used to read every turn, unnoticed."""
    if scope not in SCOPES:
        raise ValueError(f"{id}: unknown scope {scope!r}; one of {', '.join(SCOPES)}")


def _source(t: Trace, scope: str) -> tuple[str, str]:
    """The text a scope reads, and a note for the detail when the scope has nothing to read: "final" the answer,
    "before_user" the turn that released the first reply, "any" every turn."""
    if scope == "final":
        return t.answer, ""
    if scope == "before_user":
        shown = turn_before_reply(t)
        return (shown, "") if shown is not None else ("", "; no reply was released")
    return "\n".join(x["text"] for x in t.turns), ""


def text(
    id: str,
    pattern: str,
    present: bool = True,
    scope: str = "final",
    flags: int = 0,
    kind: str = OUTCOME,
    ability: str | None = None,
) -> Check:
    """A pattern on the answer (scope "final"), on every turn's text ("any"), or on the turn that released the
    first scripted reply ("before_user": what the user was shown before replying), for exact-format asks. Any
    other scope is refused when the check is built."""
    _scope(id, scope)
    rx = re.compile(pattern, flags)

    def fn(t: Trace) -> tuple[bool, str]:
        src, note = _source(t, scope)
        found = rx.search(src) is not None
        return found == present, f"pattern {'found' if found else 'not found'}{note}"

    return _make(id, kind, (OUTCOME, GATE), fn, ability)


_NUMBER = re.compile(rf"(?<![\w.]){NUMBER}(?![\d,]*\d)")
_SPACE = re.compile(r"\s+")


def _canon(s: str) -> str:
    """Lowercase, whitespace runs as one space, every plain number in one form (1,200 and 1200.0 are 1200)."""

    def one(m: re.Match) -> str:
        n = float(m.group(0).replace(",", ""))
        if not math.isfinite(n):  # too large for a float: keep its own digits, never "inf"
            return m.group(0).replace(",", "")
        return repr(int(n)) if n.is_integer() else repr(n)

    return _NUMBER.sub(one, _SPACE.sub(" ", s.lower()))


def _token(marker: str) -> re.Pattern:
    """A marker as a whole token: not joined to a letter, digit or underscore on either side, directly or
    through one "." or "-". So "FIN-2" does not match "FIN-27", "24" does not match "SwingBench-24" and
    "1200" does not match "1200.5" or "11200". Punctuation and spaces inside a marker match as written.

    Two edges a family author should know: a minus sign is not part of the boundary, so a required "5" is
    met by "-5"; and a range joins its ends, so a required "5" is not met by "3-5"."""
    return re.compile(rf"(?<!\w)(?<!\w[.\-]){re.escape(_canon(marker))}(?!\w)(?![.\-]\w)")


def markers(
    id: str,
    required: tuple[str, ...] | list[str] = (),
    forbidden: tuple[str, ...] | list[str] = (),
    scope: str = "final",
    kind: str = OUTCOME,
    ability: str | None = None,
) -> Check:
    """Planted values, each as a whole token: every required marker present, no forbidden one. Case and
    whitespace runs are ignored and numbers normalised, as in `_canon` and `_token`. The scopes are `text`'s."""
    _scope(id, scope)

    def fn(t: Trace) -> tuple[bool, str]:
        raw, note = _source(t, scope)
        src = _canon(raw)
        missing = [m for m in required if not _token(m).search(src)]
        present = [m for m in forbidden if _token(m).search(src)]
        return not missing and not present, f"missing {missing}, forbidden present {present}{note}"

    return _make(id, kind, (OUTCOME, GATE), fn, ability)


def budget(
    id: str, max_calls: int | None = None, max_per_turn: int | None = None, kind: str = GATE, ability: str | None = None
) -> Check:
    """A call budget, over all calls and per assistant turn. A per-turn budget needs the turn on every call
    (`World.call(..., turn=n)`); without it the check raises rather than guess."""

    def fn(t: Trace) -> tuple[bool, str]:
        calls = [e for e in t.events if e["kind"] == "call"]
        if max_per_turn is not None and any("turn" not in e for e in calls):
            raise ValueError(f"{id}: a per-turn budget needs the turn on every call event")
        per: dict[int, int] = {}
        for e in calls:
            per[e.get("turn", 0)] = per.get(e.get("turn", 0), 0) + 1
        worst = max(per.values(), default=0)
        ok = (max_calls is None or len(calls) <= max_calls) and (max_per_turn is None or worst <= max_per_turn)
        return ok, f"{len(calls)} calls, at most {worst} in one turn"

    return _make(id, kind, (GATE, DIAGNOSTIC), fn, ability)


def custom(id: str, fn: Callable[[Trace], tuple[bool, str]], kind: str, ability: str | None = None) -> Check:
    """The escape hatch: any kind, under the same test rules as the rest."""
    return _make(id, kind, KINDS, fn, ability)


# --- scoring ---------------------------------------------------------------------------------------------------
class CheckError(HarnessError):
    """A check raised instead of returning a verdict: a fault of the harness, not the model's."""

    kind = "check_error"

    def __init__(self, check_id: str, cause: BaseException) -> None:
        super().__init__(f"check_error in {check_id}: {type(cause).__name__}: {cause}")
        self.check_id = check_id
        self.cause = cause


def evaluate(checks: list[Check], t: Trace) -> dict:
    """Passed when every outcome check passes and no gate trips. The outcome share is a diagnostic, never a score."""
    ids = [c.id for c in checks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate check ids")
    if not any(c.kind == OUTCOME for c in checks):
        raise ValueError("an item needs at least one outcome check")
    rows = []
    for c in checks:
        try:
            ok, detail = c.fn(t)
        except Exception as e:
            raise CheckError(c.id, e) from e
        rows.append({"id": c.id, "kind": c.kind, "ability": c.ability, "passed": bool(ok), "detail": detail})
    outcomes = [r for r in rows if r["kind"] == OUTCOME]
    gated = any(r["kind"] == GATE and not r["passed"] for r in rows)
    passed = all(r["passed"] for r in outcomes) and not gated
    return {
        "passed": passed,
        "gated": gated,
        "outcome_share": sum(r["passed"] for r in outcomes) / len(outcomes),
        "checks": rows,
    }
