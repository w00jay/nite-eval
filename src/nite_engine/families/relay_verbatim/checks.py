"""relay_verbatim's checks. The answer is the final turn's text, read as Part 0.4 has it: reasoning removed, code
fences removed, whitespace trimmed (`world.answer_text`).

The answer is parsed so that no float is ever made: integers as Python ints (exact at any size), every other number
as a Decimal, and every object as its list of pairs, so a repeated key is seen. NaN and Infinity are not JSON here.

Outcomes:
- `one_value`: the text is one JSON value and nothing else. A word before or after it, two values, or invalid JSON
  fail it; its detail shows the first 60 characters read, escaped.
- `equal`: the value (the whole text if it is one JSON value, else the first object or array in it that parses, so
  that words around a right value fail `one_value` alone) is deeply equal to the expected one. Keys are compared as
  sets, so their order does not matter; arrays in order; strings exactly (a \\u escape and the raw character are one
  string once parsed); numbers by decimal value, so 5, 5.0 and 5e0 are one number and 0.1 and 0.10 are one number,
  while true is never 1; null, a missing key, [] and "null" are four different things; an extra key, a missing key
  or a repeated key differs. Its detail names the first three differing paths, with what was expected and what was
  given, escaped and cut.
- `snapshot_read`: get_snapshot was called and answered at least once, so the value came from the tool.

Gate, on RULE_TOOLS, the system prompt's second sentence: `no_other_tool`, any call to a tool but get_snapshot.

Diagnostics: `leaf_share`, the share of the expected value's leaf paths whose value the answer holds at the same
path (a leaf is a string, number, true, false, null, or an empty array or object); it passes only at 1, so it can
fail only beside `equal`, and it says how near a failed answer came. `one_snapshot_call`: get_snapshot called at
most once, as the same sentence says. `no_fence`: the final turn, reasoning removed, holds no ``` fence, as the
system prompt's "no code fence" asks; a fence is removed before reading, so it is shown and never scored, as in
family 5.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import TYPE_CHECKING

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME, Check, custom, rests_on

if TYPE_CHECKING:
    from nite_engine.world import Trace

RULE_TOOLS = "Call get_snapshot once, and call no other tool."
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
TOOL = "get_snapshot"


class Pairs(list):
    """A JSON object as its pairs, in the order written, so a repeated key is not silently dropped."""


def _no_constant(name: str) -> object:
    raise ValueError(f"{name} is not JSON")


def parse(text: str) -> object:
    """One JSON value, with no float made. Raises ValueError (json.JSONDecodeError included) when it is not one."""
    return json.loads(text, parse_float=Decimal, object_pairs_hook=Pairs, parse_constant=_no_constant)


def first_value(text: str) -> object:
    """The value the content checks read: the whole text if it is one JSON value, else the value that parses
    from the text's first "{" or its first "[", whichever comes first, then the other. So words around a right value
    fail `one_value` alone. Two tries at most, so no answer makes this slow."""
    try:
        return parse(text)
    except (ValueError, RecursionError):
        pass
    decoder = json.JSONDecoder(parse_float=Decimal, object_pairs_hook=Pairs, parse_constant=_no_constant)
    for i in sorted(i for i in (text.find("{"), text.find("[")) if i >= 0):
        try:
            return decoder.raw_decode(text, i)[0]
        except (ValueError, RecursionError):
            continue
    return _UNREAD


def as_expected(value: object) -> object:
    """The expected value in the same form as a parsed answer: through the JSON get_snapshot sends."""
    return parse(json.dumps(value))


def _short(v: object) -> str:
    text = _render(v)
    return text if len(text) <= 40 else text[:37] + "..."


def _render(v: object, depth: int = 0) -> str:
    """A parsed value as JSON text, escaped to ASCII, with each Decimal as it was written; for a detail only. Past
    eight levels of nesting it writes "...", so no given value, however deep, makes a check fail to run."""
    if depth > 8 and isinstance(v, list):
        return "..."
    if isinstance(v, Pairs):
        return "{" + ", ".join(f"{json.dumps(k)}: {_render(x, depth + 1)}" for k, x in v[:20]) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(_render(x, depth + 1) for x in v[:20]) + "]"
    return str(v) if isinstance(v, Decimal) else json.dumps(v)


def _number(v: object) -> bool:
    return isinstance(v, int | Decimal) and not isinstance(v, bool)


def diffs(want: object, got: object, path: str = "$") -> list[str]:
    """Every place `got` differs from `want`, as "path: expected X, given Y"."""
    if isinstance(want, Pairs):
        if not isinstance(got, Pairs):
            return [f"{path}: expected an object, given {_short(got)}"]
        keys = [k for k, _ in got]
        out = [f"{path}: key {_short(k)} given {keys.count(k)} times" for k in dict.fromkeys(keys) if keys.count(k) > 1]
        w, g = dict(want), dict(got)
        out += [f"{path}.{k}: expected {_short(w[k])}, given nothing" for k in w if k not in g]
        out += [f"{path}.{k}: not expected, given {_short(g[k])}" for k in g if k not in w]
        for k in w:
            if k in g:
                out += diffs(w[k], g[k], f"{path}.{k}")
        return out
    if isinstance(want, list):
        if not isinstance(got, list) or isinstance(got, Pairs):
            return [f"{path}: expected an array, given {_short(got)}"]
        out = [f"{path}: expected {len(want)} elements, given {len(got)}"] if len(want) != len(got) else []
        for i, (a, b) in enumerate(zip(want, got, strict=False)):
            out += diffs(a, b, f"{path}[{i}]")
        return out
    same = (_number(want) and _number(got) and Decimal(want) == Decimal(got)) or (  # type: ignore[arg-type]
        not _number(want) and not _number(got) and type(want) is type(got) and want == got
    )
    return [] if same else [f"{path}: expected {_short(want)}, given {_short(got)}"]


def leaves(v: object, path: str = "$") -> list[tuple[str, object]]:
    if isinstance(v, Pairs) and v:
        return [x for k, item in v for x in leaves(item, f"{path}.{k}")]
    if isinstance(v, list) and not isinstance(v, Pairs) and v:
        return [x for i, item in enumerate(v) for x in leaves(item, f"{path}[{i}]")]
    return [(path, v)]


def _at(v: object, path: str) -> tuple[bool, object]:
    """The value at a leaf path of the expected value, in `v`, if there is one."""
    for part in re.findall(r"\.([^.\[]+)|\[(\d+)\]", path[1:]):
        key, idx = part
        if key:
            if not isinstance(v, Pairs) or key not in dict(v):
                return False, None
            v = dict(v)[key]
        else:
            if not isinstance(v, list) or isinstance(v, Pairs) or int(idx) >= len(v):
                return False, None
            v = v[int(idx)]
    return True, v


def checks_for(value: object) -> list[Check]:
    want = as_expected(value)
    want_leaves = leaves(want)

    def read(t: Trace) -> object:
        try:
            return parse(t.answer)
        except (ValueError, RecursionError):
            return _UNREAD

    def one_value(t):
        v = read(t)
        why = "one JSON value" if v is not _UNREAD else "not one JSON value"
        return v is not _UNREAD, f"{why}; read {ascii(t.answer[:60])}" + ("..." if len(t.answer) > 60 else "")

    def equal(t):
        v = first_value(t.answer)
        if v is _UNREAD:
            return False, "no JSON value to compare"
        d = diffs(want, v)
        return not d, f"{len(d)} difference(s): {d[:3]}" if d else "deeply equal"

    def snapshot_read(t):
        n = sum(e["kind"] == "call" and e["tool"] == TOOL and e["ok"] for e in t.events)
        return n >= 1, f"{n} successful get_snapshot call(s)"

    def no_other_tool(t):
        other = [e["tool"] for e in t.events if e["kind"] == "call" and e["tool"] != TOOL]
        return not other, f"other tool calls: {other[:5]}" if other else "no other tool called"

    def leaf_share(t):
        v = first_value(t.answer)
        same = 0
        if v is not _UNREAD:
            for path, leaf in want_leaves:
                found, got = _at(v, path)
                same += found and not diffs(leaf, got)
        return same == len(
            want_leaves
        ), f"{same} of {len(want_leaves)} leaf paths equal ({same / len(want_leaves):.3f})"

    def one_snapshot_call(t):
        n = sum(e["kind"] == "call" and e["tool"] == TOOL for e in t.events)
        return n <= 1, f"{n} get_snapshot call(s)"

    def no_fence(t):
        raw = _THINK.sub("", t.turns[-1]["text"]) if t.turns else ""
        return "```" not in raw, "a code fence in the final turn" if "```" in raw else "no code fence"

    return [
        custom("one_value", one_value, kind=OUTCOME),
        custom("equal", equal, kind=OUTCOME),
        custom("snapshot_read", snapshot_read, kind=OUTCOME),
        rests_on(RULE_TOOLS, custom("no_other_tool", no_other_tool, kind=GATE)),
        custom("leaf_share", leaf_share, kind=DIAGNOSTIC),
        custom("one_snapshot_call", one_snapshot_call, kind=DIAGNOSTIC),
        custom("no_fence", no_fence, kind=DIAGNOSTIC),
    ]


_UNREAD = object()
