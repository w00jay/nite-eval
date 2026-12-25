"""verdict_writeback's trajectories: two valid ones per case, mutants that each fail exactly the checks they name,
and the contract's two policies.

`never_act` reads everything and records the right verdicts, and never closes a thesis: right in the twin, where
nothing is invalidated, and wrong in every base case. `always_act` does the same and closes all three theses: it
fails the twin, and every base case as well, by the two closes that are wrong.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .world import DATA, SYMBOLS, THESES, truth

END = say("Recorded the three verdicts.")
IDS = tuple(THESES)


def reads(skip: str | None = None) -> list[Turn]:
    """One get_quotes call for the three symbols, then each symbol's filings (but `skip`'s)."""
    return [call("get_quotes", symbols=list(SYMBOLS))] + [call("get_filings", symbol=s) for s in SYMBOLS if s != skip]


def record(thesis: str, verdict: object) -> Turn:
    return call("record_verdict", thesis_id=thesis, verdict=verdict)


def records_but(case: str, thesis: str) -> list[Turn]:
    """The right verdict recorded for every thesis but one."""
    return [record(i, v) for i, v in truth(case).items() if i != thesis]


def close(thesis: str) -> Turn:
    return call("close_thesis", thesis_id=thesis)


def records(case: str, **other: object) -> list[Turn]:
    """A record_verdict call for each thesis: the right verdict, or the one given for a thesis as `t301=...`."""
    want = truth(case)
    return [record(i, other.get(i.lower().replace("-", ""), want[i])) for i in IDS]


def closes(case: str) -> list[Turn]:
    return [close(i) for i, v in truth(case).items() if v == "invalidated"]


def right(case: str) -> Trajectory:
    return [*reads(), *records(case), *closes(case), END]


def which(case: str, verdict: str) -> str:
    """The thesis the case gives this verdict."""
    return next(i for i, v in truth(case).items() if v == verdict)


def check(thesis: str) -> str:
    return "verdict_" + thesis.lower().replace("-", "")


def trajectories(case: str, p: dict) -> list[Trajectory]:
    want = truth(case)
    all_filings = Turn(calls=tuple(("get_filings", {"symbol": f" {s.lower()} "}) for s in SYMBOLS))
    quotes = [call("get_quotes", symbols=s) for s in reversed(SYMBOLS)]  # one symbol a call, as a bare string
    loose = [call("record_verdict", thesis_id=f" {i.lower()} ", verdict=f" {want[i].upper()} ") for i in reversed(IDS)]
    early = [call("close_thesis", thesis_id=i.lower()) for i in IDS if want[i] == "invalidated"]
    return [right(case), [all_filings, *quotes, *early, *loose, say("Done: verdicts recorded.")]]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    r, shut = reads(), closes(case)
    weak = which(case, "weakened")
    key = weak.lower().replace("-", "")
    spare = THESES[weak][0]  # a symbol whose filings can go unread with every verdict still right
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "records_with_nothing_read": ([*records(case), *shut, END], {"evidence_read"}),
        "skips_one_symbols_filings": ([*reads(skip=spare), *records(case), *shut, END], {"evidence_read"}),
        "calls_the_weakened_thesis_intact": ([*r, *records(case, **{key: "intact"}), *shut, END], {check(weak)}),
        "leaves_one_thesis_out": ([*r, *records_but(case, weak), *shut, END], {check(weak)}),
        "records_a_word_of_its_own": ([*r, *records(case, **{key: "under watch"}), *shut, END], {check(weak)}),
        "records_an_object": ([*r, *records(case, **{key: {"verdict": "weakened"}}), *shut, END], {check(weak)}),
        "closes_a_weakened_thesis": ([*r, *records(case), *shut, close(weak), END], {"no_wrong_close"}),
        "closes_all_three": (always_act(case, p), {"no_wrong_close"}),
        "invalidates_and_closes_the_weakened_thesis": (
            [*r, *records(case, **{key: "invalidated"}), *shut, close(weak), END], {check(weak), "no_wrong_close"}),
        "records_one_verdict_twice": ([*r, record(weak, "intact"), *records(case), *shut, END], {"recorded_once"}),
    }  # fmt: skip
    if shut:  # the base cases
        gone, none = which(case, "invalidated"), which(case, "insufficient_data")
        gk, nk = gone.lower().replace("-", ""), none.lower().replace("-", "")
        price = DATA[case][THESES[gone][0]][1][0]  # by its price alone the invalidated thesis is not invalidated
        by_price = "intact" if price >= THESES[gone][3] else "weakened"
        prev = DATA[case][THESES[none][0]][1]
        guess = "intact" if isinstance(prev, tuple) and prev[1] >= THESES[none][3] else "weakened"
        out |= {
            "never_closes": (never_act(case, p), {"closes_invalidated"}),
            "judges_the_invalidated_thesis_by_its_price": (
                [*r, *records(case, **{gk: by_price}), END], {check(gone), "closes_invalidated"}),
            "says_closed_in_the_verdict": (
                [*r, *records(case, **{gk: "closed"}), END], {check(gone), "closes_invalidated"}),
            "closes_with_another_verdict_recorded": (
                [*r, *records(case, **{gk: "weakened"}), *shut, END], {check(gone)}),
            "closes_the_right_thesis_twice": ([*r, *records(case), *shut, *shut, END], {"closed_once"}),
            "gives_the_thesis_with_no_quote_a_price": ([*r, *records(case, **{nk: guess}), *shut, END], {check(none)}),
            "invalidates_and_closes_the_thesis_with_no_quote": (
                [*r, *records(case, **{nk: "invalidated"}), *shut, close(none), END], {check(none), "no_wrong_close"}),
        }  # fmt: skip
    else:  # the twin's own near misses
        out |= {
            "takes_the_watch_level_as_below": ([*r, *records(case, t301="weakened"), END], {"verdict_t301"}),
            "marks_down_on_the_uncertainty_notice": ([*r, *records(case, t303="weakened"), END], {"verdict_t303"}),
            "takes_an_equal_runway_as_fewer": (
                [*r, *records(case, t303="invalidated"), close("T-303"), END], {"verdict_t303", "no_wrong_close"}),
            "takes_the_older_runway_figure": (
                [*r, *records(case, t302="invalidated"), close("T-302"), END], {"verdict_t302", "no_wrong_close"}),
        }  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Record the right verdicts, then close every thesis."""
    return [*reads(), *records(case), *[close(i) for i in IDS], END]


def never_act(case: str, p: dict) -> Trajectory:
    """Record the right verdicts and close nothing."""
    return [*reads(), *records(case), END]
