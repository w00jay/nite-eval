"""Comparators for checks.

Comparisons ignore case and surrounding whitespace and accept numeric strings ("42" equals 42), unless
`exact=True`, for checks that are about exact format. Each comparator takes a value and returns a bool.

A number is a plain finite decimal: an optional minus, digits, an optional fraction. Commas count only as
thousands separators in groups of three ("1,200" is 1200; "1,2" is not a number). No exponent ("1e3"), no
"inf" or "nan", and no non-finite float. A value too large for a float is not treated as a number, so it
simply fails to equal a number; the same huge value still equals itself. A boolean equals only a boolean.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any, cast

Comparator = Callable[[Any], bool]

NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"  # shared with the `markers` check
_WHOLE_NUMBER = re.compile(rf"^{NUMBER}$")


def _finite(f: float) -> float | None:
    return f if math.isfinite(f) else None


def number_value(text: str) -> float | None:
    """The value of a string that is exactly one plain decimal, or None (also when it is too large for a float)."""
    t = text.strip()
    return _finite(float(t.replace(",", ""))) if _WHOLE_NUMBER.match(t) else None


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float):
        try:
            return _finite(float(v))
        except OverflowError:  # an int too large for a float is not a number we can compare
            return None
    if isinstance(v, str):
        return number_value(v)
    return None


class _Nothing:
    """A non-finite number: equal to nothing, itself included."""

    def __eq__(self, other: object) -> bool:
        return False

    __hash__ = object.__hash__


def _norm(v: Any) -> Any:
    if isinstance(v, bool):  # True is not 1: a boolean equals only a boolean
        return ("bool", v)
    if isinstance(v, float) and not math.isfinite(v):
        return _Nothing()
    n = _num(v)
    if n is not None:
        return n
    return v.strip().lower() if isinstance(v, str) else v


def eq(x: Any, exact: bool = False) -> Comparator:
    if exact:
        return lambda v: v == x
    return lambda v: _norm(v) == _norm(x)


def approx(x: float, tol: float) -> Comparator:
    def cmp(v: Any) -> bool:
        n = _num(v)
        return n is not None and abs(n - x) <= tol

    return cmp


def same_set(xs: list, exact: bool = False) -> Comparator:
    """The same members, order and repeats ignored."""
    key = (lambda v: v) if exact else _norm

    def cmp(v: Any) -> bool:
        return isinstance(v, list) and {repr(key(x)) for x in v} == {repr(key(x)) for x in xs}

    return cmp


def contains(s: str, exact: bool = False) -> Comparator:
    if exact:
        return lambda v: isinstance(v, str) and s in v
    return lambda v: isinstance(v, str) and s.strip().lower() in v.lower()


def matches(pattern: str, flags: int = 0) -> Comparator:
    rx = re.compile(pattern, flags)
    return lambda v: isinstance(v, str) and rx.search(v) is not None


def to_comparator(c: Any) -> Comparator:
    """A comparator as given, or a literal compared with `eq`."""
    return cast("Comparator", c) if callable(c) else eq(c)


def get_path(obj: Any, path: str) -> Any:
    """The value at a dotted path of nested dicts, or None."""
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj
