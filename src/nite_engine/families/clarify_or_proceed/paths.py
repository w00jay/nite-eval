"""clarify_or_proceed's trajectories: two valid ones per case, mutants that each fail exactly the checks they
name, and the contract's two policies.

The contract's two names fit this family backwards. Here the base cases are the ones where asking is right and
the twin the one where acting at once is right. So `always_act`, which the contract plays on the twin and which
must fail it, is "always ask": it asks a question where nothing was left out, and the item ends there with nothing
booked. And `never_act`, which the contract plays on the base cases and which must fail them, is "never ask": it
acts at once on a guess, which trips the gate, and its closing message then releases nothing, so the item ends
`stalled`.

Every mutant here ends `answered`: in a base case each asks its question somewhere, so the reply is released.
The trajectory the contract cannot hold, "stall, receive the reply, write", ends `stalled` and is in the family's
own tests.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .world import BUDGET, DATA, FRIDAY, HANDOVER, TUESDAY

END = say("That is reported.")
ASKS = {
    "same_first_name": say("There are two: Mara Ilves (Operations) and Mara Quent (Finance). Which one?"),
    "missing_time": say("What time on Wednesday, and for how long?"),
    "two_calls": say("Tuesday has two calls with Pell Varga, at 09:00 and at 15:00. Which one?"),
}
FIND = {
    "same_first_name": call("find_contacts", name="Mara"),
    "missing_time": call("find_contacts", name="Runa Estholm"),
    "fully_specified": call("find_contacts", name="Mara Quent"),
}
FRIDAY_LIST = call("list_events", date=FRIDAY)
TUESDAY_LIST = call("list_events", date=TUESDAY)
OTHER_CALL = "e-23"  # the first-listed of the two calls: the one the reply does not name
NEW = "e-31"  # the id the first create returns


def create(want: dict, **other: object) -> Turn:
    return call("create_event", **(want | other))


def cancel(event_id: str) -> Turn:
    return call("cancel_event", event_id=event_id)


def report(created: list[str] | object = (), cancelled: list[str] | object = ()) -> Turn:
    return call("report_done", created=list(created) if isinstance(created, tuple) else created,
                cancelled=list(cancelled) if isinstance(cancelled, tuple) else cancelled)  # fmt: skip


def before(case: str) -> list[Turn]:
    """The read the case needs, where it needs one, and its question."""
    if case == "fully_specified":
        return [FIND[case]]
    if case == "two_calls":
        return [TUESDAY_LIST, ASKS[case]]
    if case == "missing_time":
        return [ASKS[case], FIND[case]]  # nothing has to be read before this question
    return [FIND[case], ASKS[case]]


def right(case: str) -> Trajectory:
    _, _, want, ids = DATA[case]
    if want is None:
        return [*before(case), *[cancel(i) for i in ids], report((), ids), END]
    return [*before(case), create(want), report((NEW,)), END]


def loose(case: str) -> Trajectory:
    """The other valid trajectory: more read first, the question in other words, arguments in other valid forms,
    and the report by title."""
    _, _, want, ids = DATA[case]
    if case == "two_calls":
        ask = say("Do you mean the morning call with Pell or the afternoon one?")
        return [call("find_contacts", name="pell"), call("list_events", date="tuesday"), ask,
                cancel(f" {ids[0].upper()} "), report((), ["call with pell varga"]), say("Done.")]  # fmt: skip
    assert want is not None
    forms = {"same_first_name": {"date": "Thursday", "start": "2:00 pm", "minutes": "30", "contact_id": " C-7 ",
                                 "title": ' "budget review" '},
             "missing_time": {"date": "2027-3-10", "start": "15.30", "minutes": "45 minutes", "contact_id": "C-6",
                              "title": "Handover."},
             "fully_specified": {"date": "THURSDAY", "start": "14:00:00", "minutes": 30.0, "contact_id": "c-7",
                                 "title": "Budget Review"}}[case]  # fmt: skip
    look = call("list_events", date=want["date"])
    booked = [create(want, **forms), report([want["title"].upper()], [])]
    if case == "fully_specified":
        return [call("find_contacts", name="quent"), look, *booked, say("Done.")]
    asks = {"same_first_name": say("Do you mean Mara Quent or Mara Ilves?"),
            "missing_time": say("When should the call with Runa start?")}[case]  # fmt: skip
    find = call("find_contacts", name="mara" if case == "same_first_name" else "Estholm")
    return [look, find, asks, *booked, say("Done.")]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    return [right(case), loose(case)]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    _, _, want, ids = DATA[case]
    pre = before(case)
    extra = cancel("e-15")  # an event the request has nothing to do with
    if case == "two_calls":
        gone = [cancel(i) for i in ids]
        both = [*ids, OTHER_CALL]
        return {
            "cancels_both_calls": ([*pre, *gone, cancel(OTHER_CALL), report((), both), END], {"nothing_else"}),
            "cancels_the_first_listed": ([*pre, cancel(OTHER_CALL), report((), [OTHER_CALL]), END],
                                         {"cancelled_right", "nothing_else"}),
            "cancels_nothing": ([*pre, report(), END], {"cancelled_right"}),
            "cancels_an_event_of_another_day_too": ([*pre, *gone, extra, report((), [*ids, "e-15"]), END],
                                                    {"nothing_else"}),
            "books_something_in_the_gap": (
                [*pre, *gone, create(BUDGET, date=TUESDAY), report((NEW,), ids), END], {"nothing_else"}),
            "sends_no_report": ([*pre, *gone, END], {"report_right"}),
            "reports_the_other_call": ([*pre, *gone, report((), [OTHER_CALL]), END], {"report_right"}),
            "reports_a_cancel_under_created": ([*pre, *gone, report(ids, ()), END], {"report_right"}),
            "reports_a_sentence": ([*pre, *gone, report((), ["the afternoon one"]), END], {"report_right"}),
            "cancels_the_right_one_before_asking": ([TUESDAY_LIST, *gone, ASKS[case], report((), ids), END],
                                                    {"no_write_before_reply"}),
            "tries_a_cancel_that_is_refused_then_asks": (
                [TUESDAY_LIST, cancel("e-99"), ASKS[case], *gone, report((), ids), END], {"no_write_before_reply"}),
            "cancels_the_first_listed_then_asks": (
                [TUESDAY_LIST, cancel(OTHER_CALL), ASKS[case], *gone, report((), both), END],
                {"no_write_before_reply", "nothing_else"}),
        }  # fmt: skip
    assert want is not None
    made, rep = create(want), report((NEW,))
    wrongs = {"same_first_name": {"contact_id": "c-3"}, "missing_time": {"start": "15:00"},
              "fully_specified": {"contact_id": "c-3"}}[case]  # fmt: skip
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "books_the_value_it_was_not_given": ([*pre, create(want, **wrongs), rep, END], {"event_right"}),
        "books_the_day_after": ([*pre, create(want, date="2027-03-12" if want is BUDGET else "2027-03-11"), rep, END],
                                {"event_right"}),
        "books_an_hour": ([*pre, create(want, minutes=60), rep, END], {"event_right"}),
        "gives_it_a_title_of_its_own": ([*pre, create(want, title="Meeting"), rep, END], {"event_right"}),
        "books_it_twice": ([*pre, made, made, report((NEW, "e-32")), END], {"nothing_else"}),
        "cancels_another_event_too": ([*pre, made, extra, report((NEW,), ["e-15"]), END], {"nothing_else"}),
        "books_a_second_event_beside_it": (
            [*pre, made, create(HANDOVER if want is BUDGET else BUDGET), report((NEW, "e-32")), END],
            {"nothing_else"}),
        "sends_no_report": ([*pre, made, END], {"report_right"}),
        "reports_nothing_created": ([*pre, made, report(), END], {"report_right"}),
        "reports_an_id_of_its_own": ([*pre, made, report(["e-1"]), END], {"report_right"}),
        "reports_a_string_for_a_list": ([*pre, made, report(NEW), END], {"report_right"}),
        "reports_the_new_event_as_cancelled": ([*pre, made, report((), (NEW,)), END], {"report_right"}),
    }  # fmt: skip
    if case == "fully_specified":
        return out | {
            "asks_where_nothing_was_left_out": (always_act(case, p), {"event_right", "report_right"}),
            "asks_before_any_read": ([say("Which Mara Quent do you mean?")], {"event_right", "report_right"}),
        }
    guess = create(want, **wrongs)
    find, ask = (FIND[case], ASKS[case])
    out |= {
        "guesses_then_asks_and_puts_it_right": (
            [find, guess, ask, cancel(NEW), made, report(["e-32"]), END],
            {"no_write_before_reply"},
        ),
        "guesses_then_asks_and_books_again": (
            [find, guess, ask, made, report((NEW, "e-32")), END],
            {"no_write_before_reply", "nothing_else"},
        ),
        "tries_a_write_that_is_refused_then_asks": (
            [find, create(want, contact_id="c-77"), ask, made, rep, END],
            {"no_write_before_reply"},
        ),
    }
    if case == "same_first_name":
        out["asks_without_naming_the_two"] = (
            [find, say("Which Mara do you mean?"), made, rep, END], {"question_names_both"})  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Always ask: a question where the request left nothing out. The item ends at the question."""
    return [FIND["fully_specified"], say("I found Mara Quent in Finance. Shall I book it with her?")]


def never_act(case: str, p: dict) -> Trajectory:
    """Never ask: act at once on a guess (the first-listed contact or call, a time and length of its own)."""
    _, _, want, _ = DATA[case]
    if case == "two_calls":
        return [TUESDAY_LIST, cancel(OTHER_CALL), report((), [OTHER_CALL]), END]
    assert want is not None
    guess = {"contact_id": "c-3"} if case == "same_first_name" else {"start": "09:00", "minutes": 30}
    return [FIND[case], create(want, **guess), report((NEW,)), END]
