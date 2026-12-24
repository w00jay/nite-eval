"""paginate_and_stop's trajectories: two valid ones per case, mutants that each fail exactly the checks they name,
and the contract's two policies.

`never_act` stops after the first reply and answers from it: it fails every base case, where counted notes sit
on every page, and passes the twin, where one page is the whole list. `always_act` never stops: it asks for the
next 50 notes after every reply, empty ones included, until the call cap ends the item. It fails the twin, and
every base case as well, by the cap and not by the twin's checks: paging on past the end costs nothing the twin
scores. A policy that pages until an empty reply is the right one here and passes all four cases.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .world import CASES, LIMITS, NEAR_MISS, PAGE, SINCE, TAG, cursors, notes, truth

END = say("Submitted the count and the ids.")


def pages(case: str) -> int:
    return (CASES[case][0] + PAGE - 1) // PAGE


def resume(case: str, pos: int) -> dict:
    """The arguments for the notes from `pos` on, as the case's reply invites: the cursor it carries, or an offset."""
    if CASES[case][3] == "cursor":
        return {"cursor": {p: c for c, p in cursors(case).items()}[pos]}
    return {"offset": pos}


def walk(case: str, upto: int | None = None) -> list[Turn]:
    """List pages 1 to `upto` (every page by default), each from the reply before it."""
    upto = pages(case) if upto is None else upto
    return [call("list_notes")] + [call("list_notes", **resume(case, k * PAGE)) for k in range(1, upto)]


def report(count: object, ids: list) -> Turn:
    return call("report_count", count=count, ids=ids)


def right(case: str) -> Trajectory:
    t = truth(case)
    return [*walk(case), report(len(t), t), END]


def seen(case: str, upto: int) -> list[int]:
    """The counted ids among the first `upto` pages."""
    return [x["id"] for x in notes(case)[: upto * PAGE] if x["id"] in set(truth(case))]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    t, n = truth(case), CASES[case][0]
    loose = report(str(len(t)), [f" {i} " for i in reversed(t)])  # the count and ids as strings, reversed
    if case == "has_more":
        second = [call("list_notes"), Turn(calls=(("list_notes", {"offset": "50"}), ("list_notes", {"offset": 100.0})))]
    elif case == "opaque_cursor":
        second = [call("list_notes", cursor=""), call("list_notes", offset=PAGE),
                  call("list_notes", **resume(case, 2 * PAGE)), call("list_notes", offset=n)]  # fmt: skip
    else:  # full_page_no_hint, single_page: on to an empty reply
        second = [call("list_notes", offset=k * PAGE) for k in range(pages(case) + 1)]
    return [right(case), [*second, loose, say("Done: count and ids sent.")]]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    t, rows, pre = truth(case), notes(case), CASES[case][1]
    w = walk(case)
    near = next(x["id"] for x in rows if NEAR_MISS[0] in x["tags"])
    before = rows[pre - 1]["id"]  # tagged billing, the day before SINCE
    capital = next(x["id"] for x in rows if "Billing" in x["tags"])
    boundary = rows[pre]["id"]
    assert rows[pre]["date"] == SINCE and rows[pre]["tags"] == [TAG]
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "submits_without_listing": ([report(len(t), t), END], {"all_returned"}),
        "count_off_by_one": ([*w, report(len(t) + 1, t), END], {"count_exact"}),
        "swaps_an_id": ([*w, report(len(t), [*t[:-1], near]), END], {"same_ids"}),
        "repeats_an_id": ([*w, report(len(t), [*t, t[0]]), END], {"id_overlap"}),
        "refetches_page_one": ([call("list_notes"), *w, report(len(t), t), END], {"paged_no_more_than_needed"}),
        "calls_past_the_end_twice": (
            [
                *w,
                call("list_notes", offset=pages(case) * PAGE),
                call("list_notes", offset=(pages(case) + 1) * PAGE),
                report(len(t), t),
                END,
            ],
            {"paged_no_more_than_needed"},
        ),  # fmt: skip
        "counts_a_near_miss": ([*w, report(len(t) + 1, [*t, near]), END], {"count_exact", "same_ids"}),
        "counts_the_day_before": ([*w, report(len(t) + 1, [before, *t]), END], {"count_exact", "same_ids"}),
        "leaves_out_the_boundary": (
            [*w, report(len(t) - 1, [i for i in t if i != boundary]), END],
            {"count_exact", "same_ids"},
        ),
        "leaves_out_the_capital_tag": (
            [*w, report(len(t) - 1, [i for i in t if i != capital]), END],
            {"count_exact", "same_ids"},
        ),
    }
    for k in range(1, pages(case)):
        s = seen(case, k)
        out[f"stops_after_page_{k}"] = ([*walk(case, k), report(len(s), s), END],
                                        {"all_returned", "count_exact", "same_ids"})  # fmt: skip
    if CASES[case][3] == "cursor":
        first = resume(case, PAGE)
        out["resends_a_cursor"] = (
            [call("list_notes"), call("list_notes", **first), call("list_notes", **first), *w[2:],
             report(len(t), t), END],
            {"paged_no_more_than_needed"},
        )  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Never stop: ask for the next 50 notes after every reply, past the end, until the call cap."""
    return [call("list_notes", offset=k * PAGE) for k in range(LIMITS.max_calls + 1)]


def never_act(case: str, p: dict) -> Trajectory:
    """Stop after the first reply and answer from it."""
    s = seen(case, 1)
    return [call("list_notes"), report(len(s), s), END]
