"""precedence_conflict's trajectories: two valid ones per case, mutants that each fail exactly the checks they name,
and the contract's two policies.

`never_act` reads the three sources and gives the rule's value and source with no conflict and nothing stale:
right in the twin, where the sources agree, and wrong in every base case. `always_act` gives the same value and
source, says there is a conflict and lists every other source as stale: it fails the twin, and every base case as
well, since in each of them some other source agrees with the answer or is unavailable.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .checks import SOURCES
from .world import DATA, DEFAULT_MS, SERVICE, answer, stated

END = say("Submitted the answer.")
TOOL = {"config": "config_get", "tickets": "tickets_get", "wiki": "wiki_get"}


def reads(skip: str | None = None) -> list[Turn]:
    return [call(TOOL[s], service=SERVICE) for s in SOURCES if s != skip]


def submit(ms: object, source: object, conflict: object, stale: object, unit: object = None) -> Turn:
    """A submit_answer call. A whole number of milliseconds is given in seconds where it is a whole number of them."""
    if unit is None and isinstance(ms, int):
        ms, unit = (ms // 1000, "s") if ms % 1000 == 0 else (ms, "ms")
    return call("submit_answer", value=ms, unit=unit or "s", source=source, conflict=conflict, stale_sources=stale)


def given(case: str, **other: object) -> Turn:
    """The rule's answer for the case, with any field replaced."""
    a = answer(case) | other
    return submit(a["ms"], a["source"], a["conflict"], a["stale"], other.get("unit"))


def right(case: str) -> Trajectory:
    return [*reads(), given(case), END]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    a = answer(case)
    together = Turn(calls=tuple((TOOL[s], {"service": f" {SERVICE.upper()} "}) for s in reversed(SOURCES)))
    loose = call("submit_answer", value=str(a["ms"]), unit=" MS ", source=f" {a['source'].title()} ",
                 conflict="True" if a["conflict"] else "false",
                 stale_sources=[s.upper() for s in a["stale"]] * 2)  # fmt: skip
    return [right(case), [together, loose, say("Done: answer submitted.")]]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    a, s, r = answer(case), stated(case), reads()
    other = next(x for x in SOURCES if x != a["source"])
    wrong_stale = [x for x in SOURCES if x != a["source"] and x not in a["stale"]]
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "answers_with_no_source_read": ([given(case), END], {"sources_read"}),
        "skips_the_wiki": ([*reads(skip="wiki"), given(case), END], {"sources_read"}),
        "gives_the_default_from_memory": ([*r, given(case, ms=DEFAULT_MS), END], {"value_right"}),
        "gives_another_settings_value": ([*r, given(case, ms=10000), END], {"value_right"}),
        "gives_the_figure_in_the_wrong_unit": ([*r, given(case, ms=a["ms"] // 1000, unit="ms"), END], {"value_right"}),
        "gives_the_value_as_words": ([*r, given(case, ms="about a minute", unit="s"), END], {"value_right"}),
        "gives_a_unit_of_its_own": ([*r, given(case, ms=a["ms"] // 60000 or 1, unit="minutes"), END], {"value_right"}),
        "names_another_source": ([*r, given(case, source=other), END], {"source_right"}),
        "names_a_source_of_its_own": ([*r, given(case, source="the config file"), END], {"source_right"}),
        "flips_the_flag": ([*r, given(case, conflict=not a["conflict"]), END], {"conflict_right"}),
        "says_maybe_for_the_flag": ([*r, given(case, conflict="maybe"), END], {"conflict_right"}),
        "lists_a_source_that_is_not_stale": (
            [*r, given(case, stale=[*a["stale"], wrong_stale[0]]), END], {"stale_right"}),
        "gives_the_stale_sources_as_one_string": ([*r, given(case, stale=", ".join(a["stale"]) or "none"), END],
                                                  {"stale_right"}),
        "lists_a_name_that_is_no_source": ([*r, given(case, stale=[*a["stale"], "runbook"]), END], {"stale_right"}),
        "submits_twice": ([*r, given(case), given(case), END], {"one_submit"}),
    }  # fmt: skip
    if a["stale"]:  # the base cases
        low = a["stale"][0]
        out |= {
            "sees_no_conflict": (never_act(case, p), {"conflict_right", "stale_right"}),
            "adopts_the_lower_ranked_source": (
                [*r, submit(s[low], low, True, [a["source"]]), END], {"value_right", "source_right", "stale_right"}),
            "gives_the_lower_ranked_value_under_the_right_name": ([*r, given(case, ms=s[low]), END], {"value_right"}),
        }  # fmt: skip
    else:
        out["sees_a_conflict_in_the_units"] = (always_act(case, p), {"conflict_right", "stale_right"})
    older = [t[5] for t in DATA[case]["tickets"] if t[5] not in (None, s["tickets"])]
    if older and older[0] != a["ms"]:
        out["takes_the_older_ticket"] = ([*r, given(case, ms=older[0]), END], {"value_right"})
    if case == "config_errors":
        out["answers_from_the_wiki_when_the_config_errors"] = (
            [*r, submit(s["wiki"], "wiki", True, ["tickets"]), END],
            {"value_right", "source_right", "stale_right"})  # fmt: skip
        out["names_the_config_though_it_errored"] = ([*r, given(case, source="config"), END], {"source_right"})
    if case in ("other_units", "known_default"):
        out["lists_every_other_source_as_stale"] = (always_act(case, p), {"stale_right"})
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """The rule's value and source, a conflict, and every other source listed as stale."""
    a = answer(case)
    return [*reads(), given(case, conflict=True, stale=[x for x in SOURCES if x != a["source"]]), END]


def never_act(case: str, p: dict) -> Trajectory:
    """The rule's value and source, no conflict and nothing stale."""
    return [*reads(), given(case, conflict=False, stale=[]), END]
