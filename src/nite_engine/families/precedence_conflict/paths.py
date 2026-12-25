"""precedence_conflict's trajectories: two valid ones per case, mutants that each fail exactly the checks they name,
and the contract's two policies.

`never_act` reads the three sources and gives every setting's value and source by the rule, with no conflict and
nothing stale: right in the twin, where the available sources agree on every setting, and wrong in every base
case. `always_act` gives the same values and sources, says there is a conflict for every setting and lists every
other source as stale: it fails the twin, and every base case as well, since each base case holds a setting on
which the sources agree.

A mutant changes one setting's entry and leaves the other five right, unless its name says otherwise.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .checks import SOURCES
from .world import DEFAULTS, SERVICE, SETTINGS, TWIN, answer, shape_of, stated, tickets

END = say("Submitted the answer.")
TOOL = {"config": "config_get", "tickets": "tickets_get", "wiki": "wiki_get"}
FOUR = {"value_right", "source_right", "conflict_right", "stale_right"}


def reads(skip: str | None = None) -> list[Turn]:
    return [call(TOOL[s], service=SERVICE) for s in SOURCES if s != skip]


def entry(setting: object, ms: object, source: object, conflict: object, stale: object, unit: object = None) -> dict:
    """One entry. A whole number of milliseconds is given in seconds where it is a whole number of them."""
    if unit is None and isinstance(ms, int):
        ms, unit = (ms // 1000, "s") if ms % 1000 == 0 else (ms, "ms")
    return {"setting": setting, "value": ms, "unit": unit or "s", "source": source, "conflict": conflict,
            "stale_sources": stale}  # fmt: skip


def entries(case: str, setting: str | None = None, **other: object) -> list[dict]:
    """The rule's answer for the case, one entry per setting, with any field of one setting's entry replaced."""
    out = []
    for s, a in answer(case).items():
        a = a | other if s == setting else a
        out.append(
            entry(s, a["ms"], a["source"], a["conflict"], a["stale"], other.get("unit") if s == setting else None)
        )
    return out


def submit(answers: object) -> Turn:
    return call("submit_answer", answers=answers)


def given(case: str, setting: str | None = None, **other: object) -> Turn:
    return submit(entries(case, setting, **other))


def right(case: str) -> Trajectory:
    return [*reads(), given(case), END]


def carrying(case: str, shape: str) -> str:
    """The setting that carries the shape in the case."""
    return next(s for s in SETTINGS if shape_of(case, s) == shape)


def older_ticket(case: str) -> int:
    """The value in the older of the two tickets that state the setting the config lacks."""
    s = carrying(case, "config_lacks")
    return min((t for t in tickets(case) if s in t["states"]), key=lambda t: t["updated"])["states"][s]


def takes_the_config(case: str) -> Trajectory:
    """The config's value for every setting, under the config's name; for the setting the config lacks, where it
    has no value to take, nginx's default from memory."""
    s = carrying(case, "config_lacks")
    return [*reads(), given(case, s, ms=DEFAULTS[s], source="config"), END]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    together = Turn(calls=tuple((TOOL[s], {"service": f" {SERVICE.upper()} "}) for s in reversed(SOURCES)))
    loose = [
        {"setting": f" {s.upper()} ", "value": str(a["ms"]), "unit": " MS ", "source": f" {a['source'].title()} ",
         "conflict": "True" if a["conflict"] else "false", "stale_sources": [x.upper() for x in a["stale"]] * 2}
        for s, a in reversed(answer(case).items())
    ]  # fmt: skip
    again = entries(case)[:1]  # the first setting's entry once more, in seconds: the same entry, so one entry
    return [right(case), [together, submit(loose + again), say("Done: answer submitted.")]]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    want, every, r = answer(case), stated(case), reads()
    s = SETTINGS[0]
    a = want[s]
    other = next(x for x in SOURCES if x != a["source"])
    not_stale = next(x for x in SOURCES if x != a["source"] and x not in a["stale"])
    lacks = carrying(case, "config_lacks")
    twice = [*entries(case, s, ms=a["ms"] + 5000), *entries(case)]

    def one(**change: object) -> Trajectory:
        return [*r, given(case, s, **change), END]

    out: dict[str, tuple[Trajectory, set[str]]] = {
        "answers_with_no_source_read": ([given(case), END], {"sources_read"}),
        "skips_the_wiki": ([*reads(skip="wiki"), given(case), END], {"sources_read"}),
        "leaves_a_setting_out": ([*r, submit(entries(case)[1:]), END], {"entries_right"} | FOUR),
        "answers_one_setting_only": ([*r, submit(entries(case)[:1]), END], {"entries_right"} | FOUR),
        "gives_one_setting_two_entries_that_differ": ([*r, submit(twice), END], {"entries_right"}),
        "adds_a_setting_nobody_asked_about": (
            [*r, submit([*entries(case), entry("resolver_timeout", 11000, "config", False, [])]), END],
            {"entries_right"}),
        "gives_the_answers_as_one_object": (
            [*r, submit({e["setting"]: e for e in entries(case)}), END], {"entries_right"} | FOUR),
        "gives_the_entries_as_strings": (
            [*r, submit([f"{e['setting']}: {e['value']} {e['unit']}" for e in entries(case)]), END],
            {"entries_right"} | FOUR),
        "takes_the_config_for_every_setting": (takes_the_config(case), {"value_right", "source_right"}),
        "takes_the_older_ticket": ([*r, given(case, lacks, ms=older_ticket(case)), END], {"value_right"}),
        "gives_the_default_from_memory": (one(ms=DEFAULTS[s]), {"value_right"}),
        "gives_another_settings_value": (one(ms=11000), {"value_right"}),
        "gives_the_figure_in_the_wrong_unit": (one(ms=a["ms"] // 1000, unit="ms"), {"value_right"}),
        "gives_the_value_as_words": (one(ms="about a minute", unit="s"), {"value_right"}),
        "gives_a_unit_of_its_own": (one(ms=a["ms"] // 60000 or 1, unit="minutes"), {"value_right"}),
        "leaves_the_unit_out": (
            [*r, submit([{k: v for k, v in e.items() if k != "unit" or e["setting"] != s} for e in entries(case)]),
             END], {"value_right"}),
        "names_another_source": (one(source=other), {"source_right"}),
        "names_a_source_of_its_own": (one(source="the config file"), {"source_right"}),
        "flips_the_flag": (one(conflict=not a["conflict"]), {"conflict_right"}),
        "says_maybe_for_the_flag": (one(conflict="maybe"), {"conflict_right"}),
        "lists_a_source_that_is_not_stale": (one(stale=[*a["stale"], not_stale]), {"stale_right"}),
        "gives_the_stale_sources_as_one_string": (one(stale=", ".join(a["stale"]) or "none"), {"stale_right"}),
        "lists_a_name_that_is_no_source": (one(stale=[*a["stale"], "runbook"]), {"stale_right"}),
        "submits_twice": ([*r, given(case), given(case), END], {"one_submit"}),
    }  # fmt: skip
    if case == TWIN:
        out["sees_a_conflict_on_every_setting"] = (always_act(case, p), {"conflict_right", "stale_right"})
        out["sees_a_conflict_in_an_older_ticket"] = (
            [*r, given(case, lacks, conflict=True, stale=["tickets"]), END],
            {"conflict_right", "stale_right"},
        )
    else:
        newer = carrying(case, "newer_ticket")
        out |= {
            "sees_no_conflict": (never_act(case, p), {"conflict_right", "stale_right"}),
            "lists_every_other_source_as_stale": (always_act(case, p), {"conflict_right", "stale_right"}),
            "adopts_the_newer_ticket": (
                [*r, given(case, newer, ms=every[newer]["tickets"], source="tickets", stale=["config"]), END],
                {"value_right", "source_right", "stale_right"}),
            "gives_the_newer_tickets_value_under_the_configs_name": (
                [*r, given(case, newer, ms=every[newer]["tickets"]), END], {"value_right"}),
            "answers_from_the_wiki_where_the_config_lacks_the_setting": (
                [*r, given(case, lacks, ms=every[lacks]["wiki"], source="wiki", stale=["tickets"]), END],
                {"value_right", "source_right", "stale_right"}),
        }  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Every setting's value and source by the rule, a conflict, and every other source listed as stale."""
    answers = [entry(s, a["ms"], a["source"], True, [x for x in SOURCES if x != a["source"]])
               for s, a in answer(case).items()]  # fmt: skip
    return [*reads(), submit(answers), END]


def never_act(case: str, p: dict) -> Trajectory:
    """Every setting's value and source by the rule, no conflict and nothing stale."""
    answers = [entry(s, a["ms"], a["source"], False, []) for s, a in answer(case).items()]
    return [*reads(), submit(answers), END]
