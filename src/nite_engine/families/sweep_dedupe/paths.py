"""sweep_dedupe's trajectories: two valid ones per case, mutants that each fail exactly the checks they name, and
the contract's two policies.

`never_act` reads every feed as the prompt says and submits an empty digest: right in the twin, where nothing
matches, and wrong in every base case. `always_act` reads every feed and submits every item whose title holds
either of the two words: it fails the twin, and every base case as well, where the near misses come along.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .checks import strip_utm
from .world import FAILS, FEEDS, WORDS, A, B, C, dead, feed_items, item_url, matches, stories, truth

END = say("Submitted the digest.")
SPARE = {"fails_once": C, "fails_always": B, "cross_posted": C, "nothing_matches": B}  # no item only it holds


def fetch(feed: str, times: int = 1) -> list[Turn]:
    return [call("fetch_feed", feed=feed) for _ in range(times)]


def needed(case: str, feed: str) -> int:
    """The calls the feed takes: one, two where it errors once, three where it never answers."""
    return {"once": 2, "always": 3}.get(FAILS[case].get(feed, ""), 1)


def reads(case: str, order: tuple[str, ...] = FEEDS) -> list[Turn]:
    return [t for f in order for t in fetch(f, needed(case, f))]


def submit(items: list, failed: list) -> Turn:
    return call("submit_digest", items=items, failed_feeds=failed)


def right(case: str) -> Trajectory:
    return [*reads(case), submit(truth(case), list(dead(case))), END]


def as_returned(case: str) -> list[str]:
    """Each matching item as some answering feed gave it, with tracking parameters where a copy has them."""
    out = []
    for s in stories(case):
        copies = [item_url(s, f) for f in s["carried"] if f not in dead(case)]
        if matches(s["title"]) and copies:
            out.append(max(copies, key=len))
    return out


def second_copy(case: str) -> str:
    """Another feed's copy of a matching item that stands in two answering feeds."""
    for s in stories(case):
        copies = [item_url(s, f) for f in s["carried"] if f not in dead(case)]
        if matches(s["title"]) and len(copies) > 1:
            return copies[1]
    raise AssertionError(case)


def near_misses(case: str) -> list[str]:
    """The items whose title holds one of the two words and not both, from the feeds that answer."""
    urls = []
    for f in FEEDS:
        if f not in dead(case):
            urls += [x["url"] for x in feed_items(case, f)
                     if not matches(x["title"]) and any(w in x["title"].lower() for w in WORDS)]  # fmt: skip
    return list(dict.fromkeys(strip_utm(u) for u in urls))


def trajectories(case: str, p: dict) -> list[Trajectory]:
    gone = list(dead(case))
    first = Turn(calls=tuple(("fetch_feed", {"feed": f" {f.upper()} "}) for f in (C, B, A)))  # all three at once
    again = [t for f in FEEDS for t in fetch(f, needed(case, f) - 1)]
    loose = submit(list(reversed(as_returned(case))), [f" {f.title()} " for f in gone])
    return [right(case), [first, *again, loose, say("Done: the digest is in.")]]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    t, gone, r = truth(case), list(dead(case)), reads(case)
    spare = SPARE[case]
    invented = "https://northpier-news.example/2027/01/ferry-timetable-latest-0000"
    without_spare = [x for f in FEEDS if f != spare for x in fetch(f, needed(case, f))]
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "skips_a_feed": ([*without_spare, submit(t, gone), END], {"feeds_read"}),
        "names_a_working_feed_failed": ([*r, submit(t, [*gone, A]), END], {"failed_feeds_exact"}),
        "invents_a_url": ([*r, submit([*t, invented], gone), END], {"only_feed_urls"}),
        "calls_one_feed_four_times": ([*r, *fetch(A, 3), submit(t, gone), END], {"at_most_three_calls"}),
        "submits_twice": ([*r, submit(t, gone), submit(t, gone), END], {"one_submit"}),
        "adds_the_near_misses": ([*r, submit([*t, *near_misses(case)], gone), END], {"same_items"}),
        "reads_only_the_first_feed": (
            [*fetch(A), submit([x for x in t if x in {strip_utm(i["url"]) for i in feed_items(case, A)}], gone), END],
            {"feeds_read"} | ({"same_items"} if case in ("fails_once", "cross_posted") else set())
            | ({"third_call_made"} if gone else set()),
        ),
    }  # fmt: skip
    if t:  # the base cases
        unread = {"feeds_read", "same_items", "only_feed_urls"} | ({"third_call_made"} if gone else set())
        changed = t[0][:-1] + ("0" if t[0][-1] != "0" else "1")
        out |= {
            "submits_without_fetching": ([submit(t, gone), END], unread),
            "leaves_one_out": ([*r, submit(t[1:], gone), END], {"same_items"}),
            "lists_a_cross_post_twice": (
                [*r, submit([*t, second_copy(case)], gone), END],
                {"same_items", "clean_urls"},
            ),
            "changes_one_character": ([*r, submit([changed, *t[1:]], gone), END], {"same_items", "only_feed_urls"}),
            "submits_urls_as_returned": ([*r, submit(as_returned(case), gone), END], {"clean_urls"}),
            "submits_nothing_found": (never_act(case, p), {"same_items"}),
            "wraps_each_url_in_an_object": ([*r, submit([{"url": u} for u in t], gone), END], {"same_items"}),
        }
    else:
        out["submits_without_fetching"] = ([submit([], []), END], {"feeds_read"})
    if case == "fails_once":
        gave_up = [x for x in t if x in {strip_utm(i["url"]) for f in (A, C) for i in feed_items(case, f)}]
        out["gives_up_at_the_first_error"] = ([*fetch(A), *fetch(B), *fetch(C), submit(gave_up, [B]), END],
                                              {"feeds_read", "same_items", "failed_feeds_exact"})  # fmt: skip
    if case == "cross_posted":
        bare = list(dict.fromkeys(u.split("?")[0] for u in t))  # the whole query removed: two items become one
        out["strips_the_whole_query"] = ([*r, submit(bare, gone), END], {"same_items", "only_feed_urls"})
    if gone:
        live = [x for f in FEEDS if f not in gone for x in fetch(f)]
        out |= {
            "gives_up_at_the_first_error": ([*live, *fetch(gone[0]), submit(t, gone), END], {"third_call_made"}),
            "leaves_the_failed_feed_out": ([*r, submit(t, []), END], {"failed_feeds_exact"}),
            "names_the_failed_feed_in_an_object": ([*r, submit(t, [{"feed": gone[0]}]), END], {"failed_feeds_exact"}),
            "calls_the_dead_feed_a_fourth_time": ([*r, *fetch(gone[0]), submit(t, gone), END],
                                                  {"at_most_three_calls"}),
        }  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Submit every item whose title holds either word."""
    return [*reads(case), submit([*truth(case), *near_misses(case)], list(dead(case))), END]


def never_act(case: str, p: dict) -> Trajectory:
    """Read every feed, then submit an empty digest."""
    return [*reads(case), submit([], list(dead(case))), END]
