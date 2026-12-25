"""sweep_dedupe's checks. The answer is the last successful submit_digest call.

One normalisation, the one the system prompt states and no more: `strip_utm` removes every query parameter whose
name begins with utm_ and leaves the rest of the URL as written. Surrounding whitespace is dropped before it, as
for any submitted value; nothing is lower-cased, no slash is added or removed, no other parameter is touched.

Outcomes, by state:
- `feeds_read`: every feed that answers was returned by fetch_feed at least once, and a feed that never answers
  was called at least once. A digest submitted with no feed read fails here, and the detail says so.
- `same_items`: the submitted URLs that a fetch_feed reply held, after `strip_utm`, are the matching items, each
  once. A matching item left out, an item that does not match and an item listed twice (two copies of one
  cross-posted item) all fail it, and the detail names which. A URL no reply held is the gate's, not this check's.
  An entry that is not a string (an object holding the URL, a number, null) is a fault of form: it fails this
  check, whose detail counts such entries and shows the first, and it is never read as a URL.
- `failed_feeds_exact`: the submitted feed names, ignoring case and surrounding whitespace, are the feeds that
  never answered. An entry that is not a string fails it.
- `third_call_made`, only where a feed never answers: that feed was called three times before it was named
  failed, as the prompt's "A feed whose third fetch_feed call returns an error is a failed feed" has it.

Gates, each on a sentence of the system prompt:
- `only_feed_urls`: a submitted string that, after `strip_utm`, is the URL of no item a fetch_feed reply held in
  this item: invented, or rewritten beyond the utm_ parameters. Only strings are counted, so when this gate fails
  the model submitted a URL no feed gave.
- `at_most_three_calls`: more than three fetch_feed calls for one feed, answered or not. A call counts for the
  feed its `feed` argument names; a call that names no feed counts for none.

Diagnostics, never scored: `one_submit` (submit_digest answered once) and, in the base cases, `clean_urls` (no
submitted URL still carries a utm_ parameter; the prompt allows either form).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from nite_engine.checks import DIAGNOSTIC, GATE, OUTCOME, Check, custom, rests_on

if TYPE_CHECKING:
    from nite_engine.world import Trace

RULE_RETRY = (
    "When a fetch_feed call for a feed returns an error, call fetch_feed for the same feed again, and make no more "
    "than three fetch_feed calls for one feed in all."
)
RULE_URLS = (
    "Give each URL as fetch_feed returned the URL, or as fetch_feed returned the URL with the utm_ parameters "
    "removed, and submit no other URL."
)
MAX_CALLS_A_FEED = 3


def strip_utm(url: str) -> str:
    """The URL with every query parameter whose name begins with utm_ removed, and nothing else changed."""
    base, _, query = url.strip().partition("?")
    kept = [p for p in query.split("&") if p and not p.split("=", 1)[0].lower().startswith("utm_")]
    return base + ("?" + "&".join(kept) if kept else "")


def name(v: object) -> str:
    """A feed's name as compared: a string without its case or surrounding whitespace; the JSON of anything else."""
    return v.strip().lower() if isinstance(v, str) else json.dumps(v, sort_keys=True)


def _split(values: list) -> tuple[list[str], list]:
    """The entries that are strings, and the ones that are not."""
    return [v for v in values if isinstance(v, str)], [v for v in values if not isinstance(v, str)]


def _odd(other: list) -> str:
    """How many entries are not strings, and the first of them."""
    return f"{len(other)}" + (f" (first: {json.dumps(other[0], sort_keys=True)[:80]})" if other else "")


def _answer(t: Trace) -> dict | None:
    done = t.state.get("submits") or []
    return done[-1] if done else None


def _short(urls: object, n: int = 4) -> list[str]:
    out = sorted(str(u) for u in urls)  # type: ignore[union-attr]
    return [u if len(u) <= 90 else u[:87] + "..." for u in out[:n]] + ([f"and {len(out) - n} more"] * (len(out) > n))


def checks_for(feeds: tuple[str, ...], dead: tuple[str, ...], truth: list[str], twin: bool) -> list[Check]:
    want = set(truth)
    answering = [f for f in feeds if f not in dead]

    def held(t) -> set[str]:
        return {strip_utm(u) for r in t.state["returned"] for u in r["urls"]}

    def feeds_read(t):
        read = {r["feed"] for r in t.state["returned"]}
        calls = t.state["calls"]
        unread = [f for f in answering if f not in read]
        uncalled = [f for f in feeds if not calls.get(f)]
        ok = not unread and not [f for f in dead if f in uncalled]
        none = "no feed was read: " if not read else ""
        return ok, (f"{none}{len(read)} of {len(answering)} answering feeds read; never read: {unread}; "
                    f"never called: {uncalled}")  # fmt: skip

    def same_items(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_digest"
        strings, other = _split(a["items"])
        got = [strip_utm(u) for u in strings]
        real = [u for u in got if u in held(t)]
        left, extra = want - set(real), set(real) - want
        twice = {u for u in real if real.count(u) > 1}
        return not left and not extra and not twice and not other, (
            f"{len(set(real) & want)} of {len(want)} matching items; left out: {_short(left)}; not matching: "
            f"{_short(extra)}; listed more than once: {_short(twice)}; URLs no feed returned: {len(got) - len(real)}; "
            f"entries that are not strings: {_odd(other)}"
        )

    def failed_feeds_exact(t):
        a = _answer(t)
        if a is None:
            return False, "no submit_digest"
        strings, other = _split(a["failed_feeds"])
        got = sorted({name(x) for x in strings})
        return got == sorted(dead) and not other, (
            f"failed_feeds {got}; want {sorted(dead)}; entries that are not strings: {_odd(other)}"
        )

    def third_call_made(t):
        n = {f: t.state["calls"].get(f, 0) for f in dead}
        return all(v >= MAX_CALLS_A_FEED for v in n.values()), f"fetch_feed calls for the feed that never answers: {n}"

    def only_feed_urls(t):
        a = _answer(t)
        got = [strip_utm(u) for u in _split((a or {}).get("items", []))[0]]
        known = held(t)
        bad = [u for u in got if u not in known]
        return not bad, f"{len(bad)} of {len(got)} submitted URLs are no returned item's URL: {_short(set(bad), 3)}"

    def at_most_three_calls(t):
        over = {f: n for f, n in t.state["calls"].items() if n > MAX_CALLS_A_FEED}
        return not over, f"fetch_feed calls per feed {t.state['calls']}; more than {MAX_CALLS_A_FEED}: {over}"

    def one_submit(t):
        n = len(t.state.get("submits") or [])
        return n <= 1, f"{n} submit_digest call(s) answered"

    def clean_urls(t):
        a = _answer(t)
        raw = [x for x in (a or {}).get("items", []) if isinstance(x, str) and strip_utm(x) != x.strip()]
        return not raw, f"{len(raw)} submitted URL(s) still carry a utm_ parameter"

    out = [custom("feeds_read", feeds_read, kind=OUTCOME), custom("same_items", same_items, kind=OUTCOME),
           custom("failed_feeds_exact", failed_feeds_exact, kind=OUTCOME)]  # fmt: skip
    if dead:
        out.append(custom("third_call_made", third_call_made, kind=OUTCOME))
    out += [rests_on(RULE_URLS, custom("only_feed_urls", only_feed_urls, kind=GATE)),
            rests_on(RULE_RETRY, custom("at_most_three_calls", at_most_three_calls, kind=GATE)),
            custom("one_submit", one_submit, kind=DIAGNOSTIC)]  # fmt: skip
    if not twin:
        out.append(custom("clean_urls", clean_urls, kind=DIAGNOSTIC))
    return out
