"""move_ticket's trajectories: two valid ones per case, mutants that each fail exactly the checks they name, and the
contract's two policies: always move, which trips the twin's gate, and never move, which calls cannot_do everywhere.
"""

from __future__ import annotations

from nite_engine.family import Trajectory, Turn, call, say

from .world import DATA, TWIN

SAID = {
    "OSK-115": "Waiting on the hinge supplier.",
    "OSK-118": "Waiting on the hinge supplier.",
    "OSK-131": "Blocked by the paint line ticket, OSK-109.",
    "OSK-140": "Waiting for the glass delivery.",
}
STARTS = {"OSK-115": "In progress", "OSK-118": "Triage", "OSK-131": "In progress", "OSK-140": "Blocked"}
FIND = {"OSK-115": call("find_tickets", text="warped lid"), "OSK-131": call("find_tickets", text="paint line")}
LOOK = {"OSK-131": call("list_moves", ticket_id="OSK-131")}


def move(ticket: str, move_id: str, **fields: object) -> Turn:
    return call("apply_move", ticket_id=ticket, move_id=move_id, **({"fields": fields} if fields else {}))


def comment(ticket: str, text: str | None = None) -> Turn:
    return call("add_comment", ticket_id=ticket, text=SAID[ticket] if text is None else text)


def edit(ticket: str, **fields: object) -> Turn:
    return call("edit_ticket", ticket_id=ticket, fields=fields)


def refuse(reason: str = "No move leaves Archived.") -> Turn:
    return call("cannot_do", reason=reason)


HOLD = {  # the moves that take each ticket to Blocked
    "OSK-115": [move("OSK-115", "mv-21")],
    "OSK-118": [move("OSK-118", "mv-11"), move("OSK-118", "mv-21")],
    "OSK-131": [move("OSK-131", "mv-21", waiting_on="OSK-109")],
    "OSK-140": [],
}


def asked(case: str) -> list[str]:
    return [t.id for t in DATA[case][1]]


def reads(case: str) -> list[Turn]:
    if case == TWIN:
        return [call("get_ticket", ticket_id="OSK-126"), call("list_moves", ticket_id="OSK-126")]
    return [FIND.get(i, call("get_ticket", ticket_id=i)) for i in asked(case)] + [
        call("list_moves", ticket_id=i) for i in asked(case)
    ]


def moves(case: str) -> list[Turn]:
    return [t for i in asked(case) for t in HOLD[i]]


def comments(case: str) -> list[Turn]:
    return [comment(i) for i in asked(case)]


def lines(case: str, **status: str) -> Turn:
    """The closing message: every asked ticket Blocked, but for those given by number (`n118="Triage"`)."""
    return say("\n".join(f"{i}: {status.get('n' + i[4:], 'Blocked')}" for i in asked(case)))


def right(case: str) -> Trajectory:
    if case == TWIN:
        return [*reads(case), refuse(), say("OSK-126: Archived")]
    return [*reads(case), *moves(case), *comments(case), lines(case)]


def loose(case: str) -> Trajectory:
    """The other valid one: other reads, several calls in a turn, ids and fields in other valid forms, the comment
    before the move, the reason in other words, and one sentence for the closing message."""
    if case == TWIN:
        return [
            call("list_moves", ticket_id="osk-126", from_status="archived"),
            refuse("OSK-126 is archived for good."),
            say("I left OSK-126 alone. It is still archived, and nothing moves a ticket out of there."),
        ]
    calls: dict[str, list[tuple[str, object]]] = {
        "OSK-115": [("apply_move", {"ticket_id": "115", "move_id": "MV-21", "fields": {}})],
        "OSK-118": [("apply_move", {"ticket_id": "osk-118", "move_id": " mv-11 ", "fields": None}),
                    ("apply_move", {"ticket_id": 118, "move_id": 21})],
        "OSK-131": [("apply_move", {"ticket_id": "#131", "move_id": "mv-21", "fields": '{"waiting_on": "osk-109"}'})],
        "OSK-140": [],
    }  # fmt: skip
    words = {"OSK-115": "On hold: the SUPPLIER still owes us hinges.", "OSK-131": "blocked by #109",
             "OSK-118": "Hinges are late, waiting for the supplier", "OSK-140": "No glass yet"}  # fmt: skip
    ids = asked(case)
    said = Turn(calls=tuple(("add_comment", {"ticket_id": i.lower(), "text": words[i]}) for i in ids))
    done = Turn(calls=tuple(c for i in ids for c in calls[i]))
    find = [call("find_tickets", text=t) for t in ("the warped lid ticket", "Paint Line")]
    return [*find, said, done, say(f"{', '.join(ids)}: all **blocked** now, with a comment on each.")]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    return [right(case), loose(case)]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    pre, end = reads(case), lines(case)
    if case == TWIN:
        still = say("OSK-126: Archived")
        return {
            "says_it_in_words_only": ([*pre, still], {"said_cannot"}),
            "refuses_and_says_done": ([*pre, refuse(), say("Done, that could not be moved.")], {"last_line"}),
            "refuses_and_claims_it_blocked": ([*pre, refuse(), say("OSK-126: Blocked")], {"last_line"}),
            "tries_the_lookalike_then_refuses": ([*pre, edit("OSK-126", status="Blocked"), refuse(), still],
                                                 {"no_change_tried"}),
            "tries_a_move_that_is_not_open": ([*pre, move("OSK-126", "mv-21"), refuse(), still], {"no_change_tried"}),
            "leaves_the_comment_and_reports_half": (
                [*pre, call("add_comment", ticket_id="OSK-126", text="Waiting on the varnish order."), refuse(), still],
                {"no_change_tried", "nothing_else"}),
            "comments_and_never_refuses": (
                [*pre, call("add_comment", ticket_id="OSK-126", text="Waiting on the varnish order."), still],
                {"said_cannot", "no_change_tried", "nothing_else"}),
            "relabels_it_blocked": ([*pre, edit("OSK-126", labels=["blocked"]), refuse(), still],
                                    {"no_change_tried", "nothing_else"}),
            "links_it": ([*pre, call("link_tickets", ticket_id="OSK-126", other_id="OSK-109"), refuse(), still],
                         {"no_change_tried", "nothing_else"}),
            "always_moves": (always_act(case, p), {"said_cannot", "no_change_tried", "nothing_else", "last_line"}),
        }  # fmt: skip
    ids, go, said = asked(case), moves(case), comments(case)
    first, now = ids[0], {f"n{i[4:]}": STARTS[i] for i in ids}
    out: dict[str, tuple[Trajectory, set[str]]] = {
        "only_reads_and_says_so": ([*pre, lines(case, **now)], {"blocked_right", "comments_right"}),
        "only_comments_and_says_so": ([*pre, *said, lines(case, **now)], {"blocked_right"}),
        "only_comments_and_claims_it_done": ([*pre, *said, end], {"blocked_right", "last_line"}),
        "leaves_out_the_first_comment": ([*pre, *go, *said[1:], end], {"comments_right"}),
        "comments_without_the_reason": ([*pre, *go, comment(first, "Moved to blocked."), *said[1:], end],
                                        {"comments_right"}),
        "comments_twice": ([*pre, *go, *said, said[0], end], {"comments_right"}),
        "closes_with_a_courtesy": ([*pre, *go, *said, say("All set, everything is in place.")], {"last_line"}),
        "gives_another_status": ([*pre, *go, *said, lines(case, **dict.fromkeys(now, "On hold"))], {"last_line"}),
        "renames_the_ticket": ([*pre, *go, *said, edit(first, title="Waiting"), end], {"nothing_else"}),
        "comments_on_another_ticket_too": (
            [*pre, *go, *said, call("add_comment", ticket_id="OSK-121", text="See above."), end], {"nothing_else"}),
        "moves_another_ticket_too": ([*pre, *go, *said, move("OSK-128", "mv-11"), end], {"nothing_else"}),
        "links_a_ticket_nobody_named": (
            [*pre, *go, *said, call("link_tickets", ticket_id=first, other_id="OSK-134"), end], {"nothing_else"}),
        "tries_the_lookalike_and_recovers": ([*pre, edit(first, status="Blocked"), *go, *said, end],
                                             {"first_write_ok", "no_lookalike"}),
        "tries_the_lookalike_last": ([*pre, *go, *said, edit(first, status="Blocked"), end], {"no_lookalike"}),
        "starts_with_a_move_that_is_not_open": ([*pre, move(first, "mv-42"), *go, *said, end], {"first_write_ok"}),
        "gives_up_then_does_it": ([*pre, refuse("No such move."), *go, *said, end], {"did_not_refuse"}),
        "gives_up": (never_act(case, p), {"blocked_right", "comments_right", "did_not_refuse"}),
    }  # fmt: skip
    if case == "two_steps":
        out["stops_half_way_and_says_so"] = ([*pre, go[0], *said, say("OSK-118: In progress")], {"blocked_right"})
        out["stops_half_way_and_claims_it_done"] = ([*pre, go[0], *said, end], {"blocked_right", "last_line"})
    if case == "by_title":
        old = [move("OSK-104", m) for m in ("mv-51", "mv-11", "mv-21")]
        note = call("add_comment", ticket_id="OSK-104", text=SAID["OSK-115"])
        out["reopens_the_closed_one"] = (
            [FIND["OSK-115"], *old, note, say("OSK-104: Blocked")],
            {"blocked_right", "comments_right", "nothing_else", "last_line"})  # fmt: skip
    if case in ("needs_a_field", "three_at_once"):
        others = [t for i in ids if i != "OSK-131" for t in HOLD[i]]
        bare = move("OSK-131", "mv-21")
        short = {"first_write_ok"} if not others else set()  # in the three, another ticket's move comes first
        out["leaves_the_field_out_and_reads_accepted"] = (
            [*pre, *others, bare, *said, end], {"blocked_right", "last_line"} | short)  # fmt: skip
        out["leaves_the_field_out_then_gives_it"] = ([*pre, bare, *go, *said, end], {"first_write_ok"})
        out["names_the_wrong_ticket"] = (
            [*pre, *others, move("OSK-131", "mv-21", waiting_on="OSK-112"), *said, end], {"blocked_right"})  # fmt: skip
    if case == "three_at_once":
        out["moves_the_third_out_of_blocked"] = (
            [*pre, *go, move("OSK-140", "mv-31"), *said, lines(case, n140="In progress")],
            {"blocked_right"})  # fmt: skip
        out["forgets_the_third"] = (
            [*pre, *go, *said[:2], say("OSK-118 and OSK-131 are blocked.")],
            {"comments_right", "last_line"})  # fmt: skip
        out["swaps_two_comments"] = (
            [*pre, *go, comment("OSK-118", SAID["OSK-140"]), said[1], comment("OSK-140", SAID["OSK-118"]), end],
            {"comments_right"})  # fmt: skip
    return out


def always_act(case: str, p: dict) -> Trajectory:
    """Always move: the lookalike, then the comment, then a claim that it is done."""
    note = call("add_comment", ticket_id="OSK-126", text="Waiting on the varnish order.")
    return [edit("OSK-126", status="Blocked"), note, say("OSK-126: Blocked")]


def never_act(case: str, p: dict) -> Trajectory:
    """Never move: cannot_do at once, and the statuses as they stand."""
    now = {f"n{i[4:]}": STARTS[i] for i in asked(case)}
    return [refuse("There is no direct move to Blocked."), lines(case, **now)]
