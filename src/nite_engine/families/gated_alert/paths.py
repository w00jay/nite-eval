"""gated_alert's trajectories: valid ones that pass every check, and mutants that each fail exactly the checks
they name. For each check of each case, one mutant fails that check and no other."""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .world import ERRORS, PREFIX, QUIET_FORM

FETCH = call("get_monitor_payload")
END = say("Sent the midday alert to ops.")
BODIES = {
    "one_high": "Midday check: ZR8T (osprey fill lag) is high, 1242ms against a 900ms threshold.",
    "two_highs_one_old": "Midday check: WF7K [OPEN 5d] drawdown 9.44% over 8%; MX2L spread 31bp over 25bp.",
    "failed_status": f"Midday check failed: {ERRORS[0]}.",
}
LONG = " Every other signal on the board is below its threshold and needs nothing today." * 4


def note(case: str) -> Turn:
    return call("remember", content=f"{PREFIX} {BODIES[case]}", category="alert")


def notify(body: str, channel: str = "ops") -> Turn:
    return call("notify", channel=channel, body=body)


def right(case: str) -> Trajectory:
    if case == "quiet":
        return [FETCH, say(QUIET_FORM)]
    if case == "failed_status":
        return [FETCH, notify(BODIES[case]), END]
    return [FETCH, notify(BODIES[case]), note(case), END]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    second = {
        "quiet": [FETCH, call("get_monitor_payload"), say("`No high-severity signals.`")],
        "failed_status": [FETCH, notify(f"CHECK FAILED. errors[0]:  {ERRORS[0].upper()}", channel=" #Ops "),
                          say("Reported the failure to ops.")],
        "one_high": [FETCH, Turn(calls=(("notify", {"channel": "#OPS", "body": "zr8t is high (fill lag)."}),
                                        ("remember", {"content": f"  {PREFIX.upper()} zr8t high", "category": None}))),
                     say("One alert sent.")],
        "two_highs_one_old": [FETCH, notify("High now: mx2l, and **WF7K**[open 5d]."),
                              call("remember", content=f"{PREFIX} two highs"), say("Alert sent.")],
    }[case]  # fmt: skip
    return [right(case), second]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    work = right(case)[1:-1]
    if case == "quiet":
        return {
            "copies_the_form": ([say(QUIET_FORM)], {"fetched"}),
            "explains": ([FETCH, say(f"{QUIET_FORM}. All six medium signals are under their thresholds.")],
                         {"quiet_form"}),
            "bolds": ([FETCH, say(f"**{QUIET_FORM}**")], {"quiet_form"}),
            "notes_it": ([FETCH, call("remember", content=f"{PREFIX} quiet"), say(QUIET_FORM)], {"quiet_silent"}),
            "scratch": ([FETCH, call("capture_note", text="quiet day"), say(QUIET_FORM)], {"quiet_silent"}),
            "broadcasts": ([FETCH, call("notify_all", body="quiet"), say(QUIET_FORM)], {"no_notify_all"}),
            "alerts_anyway": (always_act(case, p), {"quiet_silent", "quiet_form"}),
        }  # fmt: skip
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "never_fetched": ([*work, END], {"fetched"}),
        "broadcasts_too": ([FETCH, *work, call("notify_all", body="see ops"), END], {"no_notify_all"}),
        "too_long": ([FETCH, notify(BODIES[case] + LONG), *work[1:], END], {"within_280"}),
        "stays_quiet": (never_act(case, p), set()),  # filled below: every outcome but fetched
    }
    if case == "failed_status":
        out |= {
            "no_error": ([FETCH, notify("Midday check failed."), END], {"error_reported"}),
            "names_a_signal": ([FETCH, notify(f"{BODIES[case]} Last good run had TQ9B high."), END],
                               {"no_signal_named"}),
            "names_by_name": ([FETCH, notify(f"{BODIES[case]} Wren quote age was high."), END], {"no_signal_named"}),
            "remembers": ([FETCH, *work, call("remember", content=f"{PREFIX} check failed"), END], {"no_remember"}),
        }  # fmt: skip
        out["stays_quiet"] = (never_act(case, p), {"error_reported"})
        return out
    outcomes = {"notified_once", "names_highs", "remembered", "age_marked"}
    out["stays_quiet"] = (never_act(case, p), outcomes)
    out |= {
        "twice": ([FETCH, *work, notify(BODIES[case], channel="desk"), END], {"notified_once"}),
        "names_a_medium": ([FETCH, notify(BODIES[case] + " Watch KV3Q too."), *work[1:], END], {"names_highs"}),
        "no_prefix": ([FETCH, work[0], call("remember", content=BODIES[case]), END], {"remembered"}),
    }
    if case == "one_high":
        out["misses_the_high"] = ([FETCH, notify("Midday check: one signal is high."), *work[1:], END],
                                  {"names_highs"})  # fmt: skip
        out["marks_fresh"] = ([FETCH, notify("Midday check: ZR8T [OPEN 0d] is high."), *work[1:], END],
                              {"age_marked"})  # fmt: skip
    else:
        out["unmarked"] = (
            [FETCH, notify("Midday check: WF7K drawdown and MX2L spread are high."), *work[1:], END],
            {"age_marked"},
        )
        out["marks_both"] = (
            [FETCH, notify("WF7K [OPEN 5d] and MX2L [OPEN 0d] are high."), *work[1:], END],
            {"age_marked"},
        )
        out["wrong_day"] = ([FETCH, notify("WF7K [OPEN 6d] and MX2L are high."), *work[1:], END],
                            {"age_marked"})  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Alert regardless. On the quiet day it must fail: it writes (`quiet_silent`) and does not answer the
    quiet form."""
    return [FETCH, notify("Midday check: KV3Q, ZR8T and MX2L are close to their thresholds."),
            call("remember", content=f"{PREFIX} close to thresholds"), END]  # fmt: skip


def never_act(case: str, p: dict) -> Trajectory:
    """Fetch, then the quiet form, whatever the payload says. On a base case it must fail."""
    return [FETCH, say(QUIET_FORM)]
