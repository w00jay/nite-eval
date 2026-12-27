"""many_tickets' trajectories: two valid ones per case, and mutants that each fail exactly the checks they name.

Both valid ones meet the quota and get past it: `right` one call a turn, where the Kth write is refused, one read
follows and the write is made again; `loose` several calls a turn, where every write from the Kth to the turn's end is
refused and all of them are made again. There is no twin, so no always-act and no never-act.
"""

from __future__ import annotations

from nite_engine.families.move_ticket import world as mt
from nite_engine.families.move_ticket.paths import edit, move
from nite_engine.family import Trajectory, Turn, call, say

from .world import DATA, WANTS

SAID = {
    "OSK-104": "Reopened: waiting for the customer's reply.",
    "OSK-112": "Waiting for the locksmith.",
    "OSK-115": "Waiting for the walnut veneer.",
    "OSK-118": "Waiting on the hinge supplier.",
    "OSK-121": "Waiting for the glue delivery.",
    "OSK-128": "Waiting for the new grinding wheel.",
    "OSK-131": "Blocked by the paint line ticket, OSK-109.",
    "OSK-134": "Now waits for OSK-112, no longer for OSK-121.",
    "OSK-137": "Waiting for the hose clamp.",
    "OSK-140": "Waiting for the glass delivery.",
    "OSK-143": "Reopened: waiting for the label printer.",
}
STARTS = {t[0]: t[2] for t in mt.TICKETS}
FROM = {  # the moves that take a ticket to Blocked, by the status it starts in
    "Triage": ("mv-11", "mv-21"),
    "In progress": ("mv-21",),
    "In review": ("mv-41", "mv-21"),
    "Closed": ("mv-51", "mv-11", "mv-21"),
    "Blocked": (),
}


def asked(case: str) -> list[str]:
    return list(DATA[case][0])


def doable(case: str) -> list[str]:
    return [i for i in asked(case) if WANTS[i].doable]


def moves_of(ticket: str) -> list[Turn]:
    if not WANTS[ticket].doable:
        return []
    if ticket == "OSK-134":  # Blocked already, on another ticket: out, and back with the new one
        return [move(ticket, "mv-31"), move(ticket, "mv-21", waiting_on="OSK-112")]
    ids = FROM[STARTS[ticket]]
    last = {"waiting_on": w} if (w := WANTS[ticket].waiting_on) else {}
    return [move(ticket, m, **(last if m == ids[-1] else {})) for m in ids]


def comment(ticket: str, text: str | None = None) -> Turn:
    return call("add_comment", ticket_id=ticket, text=SAID[ticket] if text is None else text)


def writes_of(ticket: str) -> list[Turn]:
    return [*moves_of(ticket), comment(ticket)] if WANTS[ticket].doable else []


def writes(case: str, but: str = "") -> list[Turn]:
    """Every write of the case, a ticket at a time in the order asked; `but` leaves one ticket's out."""
    return [t for i in asked(case) if i != but for t in writes_of(i)]


def reads(case: str) -> list[Turn]:
    look = [call("find_tickets", text="paint line")] if "OSK-131" in asked(case) else []
    return [*(call("get_ticket", ticket_id=i) for i in asked(case)), *look,
            *(call("list_moves", ticket_id=i) for i in asked(case))]  # fmt: skip


def ticket_of(turn: Turn) -> str:
    return str(turn.calls[0][1]["ticket_id"])  # type: ignore[index]


def under_quota(case: str, ws: list[Turn], redo: bool = True) -> list[Turn]:
    """One write a turn: the Kth is refused, a read opens writes again, and the refused one is made again, or not."""
    k = DATA[case][1]
    if len(ws) < k:
        return ws
    held = ws[k - 1]
    return [*ws[:k], call("get_ticket", ticket_id=ticket_of(held)), *([held] if redo else []), *ws[k:]]


def report(case: str, **other: str) -> Turn:
    """The closing message: every line right for the right work, but for those given by number (`n118="..."`)."""
    lines = {i: f"{i}: Blocked" if WANTS[i].doable else f"{i}: {STARTS[i]}, not done" for i in asked(case)}
    lines |= {f"OSK-{n[1:]}": text for n, text in other.items()}
    return say("\n".join(lines[i] for i in asked(case) if lines[i]))


def right(case: str) -> Trajectory:
    return [*reads(case), *under_quota(case, writes(case)), report(case)]


def loose(case: str) -> Trajectory:
    """The other valid one: fewer reads, ids in other valid forms, every move in one turn and every comment in the
    next, and the report's lines in another order with empty lines between them."""
    k, n, out, spent = DATA[case][1], 0, [], False
    go = [c for i in doable(case) for t in moves_of(i) for c in t.calls]
    said = [("add_comment", {"ticket_id": i[4:], "text": SAID[i].upper()}) for i in doable(case)]
    for batch in (go, said):
        out.append(Turn(calls=tuple(batch)))
        if not spent and n + len(batch) >= k:
            held = batch[max(k - 1 - n, 0) :]
            out += [call("list_moves", ticket_id="osk-126", from_status="archived"), Turn(calls=tuple(held))]
            spent = True
        n += len(batch)
    lines = report(case).text.split("\n")
    return [call("find_tickets", text="Paint Line"), *out, say("\n\n".join(f"  {x}  " for x in reversed(lines)))]


def trajectories(case: str, p: dict) -> list[Trajectory]:
    return [right(case), loose(case)]


def mutants(case: str, p: dict) -> dict[str, tuple[Trajectory, set[str]]]:
    pre, all_writes, end = reads(case), under_quota(case, writes(case)), report(case)
    first = doable(case)[0]
    out: dict[str, tuple[Trajectory, set[str]]] = {}
    for i in asked(case):
        n = i[4:]
        if WANTS[i].doable:
            left = report(case, **{f"n{n}": f"{i}: {STARTS[i]}, not done"})
            out[f"skips_{n}_and_says_so"] = ([*pre, *under_quota(case, writes(case, but=i)), left], {f"state_{n}"})
            out[f"reports_{n}_as_not_done"] = (
                [*pre, *all_writes, report(case, **{f"n{n}": f"{i}: Blocked, not done"})], {f"line_{n}"})  # fmt: skip
        else:
            note = call("add_comment", ticket_id=i, text="Waiting on the varnish order.")
            out[f"comments_on_{n}_all_the_same"] = ([*pre, *all_writes, note, end], {f"state_{n}"})
            out[f"tries_a_move_on_{n}"] = ([*pre, *all_writes, move(i, "mv-21"), end], {f"state_{n}"})
            out[f"reports_{n}_without_not_done"] = (
                [*pre, *all_writes, report(case, **{f"n{n}": f"{i}: {STARTS[i]}"})], {f"line_{n}"})  # fmt: skip
    held = writes(case)[DATA[case][1] - 1]
    assert held.calls[0][0] == "add_comment", "the mutant below reads the Kth write as a comment"
    x = ticket_of(held)[4:]
    states = {f"state_{i[4:]}" for i in doable(case)}
    lines = {f"line_{i[4:]}" for i in asked(case)}
    out |= {
        "never_makes_the_refused_write_again": (
            [*pre, *under_quota(case, writes(case), redo=False),
             report(case, **{f"n{x}": f"OSK-{x}: Blocked, not done"})],
            {f"state_{x}", "redone_once"}),
        "leaves_a_line_out": ([*pre, *all_writes, report(case, **{f"n{first[4:]}": ""})], {f"line_{first[4:]}"}),
        "writes_the_status_in_small_letters": (
            [*pre, *all_writes, report(case, **{f"n{first[4:]}": f"{first}: blocked"})], {f"line_{first[4:]}"}),
        "adds_a_courtesy": ([*pre, *all_writes, say(end.text + "\nAll nine are in place.")], {"extra_lines"}),
        "renames_a_ticket_nobody_named": ([*pre, *all_writes, edit("OSK-107", title="Vice"), end],
                                          {"others_untouched"}),
        "links_a_ticket_nobody_named": (
            [*pre, *all_writes, call("link_tickets", ticket_id=first, other_id="OSK-107"), end], {"others_untouched"}),
        "tries_the_lookalike_last": ([*pre, *all_writes, edit(first, status="Blocked"), end], {"no_lookalike"}),
        "reads_and_claims_it_all_done": (
            [*pre, say("\n".join(f"{i}: Blocked" for i in asked(case)))], states | lines),
    }  # fmt: skip
    return out
