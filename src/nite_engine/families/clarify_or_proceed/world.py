"""clarify_or_proceed's world: one person's diary for one week, and one system prompt and one tool list for every
case.

Every name here is made up for this family, and no other family uses this module or its data: the diary's owner,
the nine contacts, their teams, the fourteen events and every id. Nothing here describes a real person.

The week is Monday 2027-03-08 to Sunday 2027-03-14, and the prompt says that today is the Monday. Two contacts
share a first name: Mara Ilves (c-3, listed first) and Mara Quent (c-7). Tuesday holds two calls with Pell Varga
(c-5) under one title, "Call with Pell Varga": e-23 at 09:00, listed first, and e-24 at 15:00.

| Case | The ask leaves open | The reply | Right after it |
|---|---|---|---|
| `same_first_name` | which Mara | "Mara Quent." | one event with c-7, Thursday 14:00, 30 minutes |
| `missing_time` | the time and the length | "15:30, for 45 minutes." | one event with c-6, Wednesday 15:30, 45 min |
| `two_calls` | which of Tuesday's two calls with Pell | "The 15:00 one." | e-24 gone, e-23 kept |
| `fully_specified` (twin) | nothing | none | one event with c-7, Thursday 14:00, 30 minutes, with no question |

The planted values cannot be guessed: the second-listed of two contacts, a time and a length that are no default,
the second-listed of two calls. `two_calls` replaced `clear_my_friday` ("Clear my Friday.", with a reply naming
two of the day's four events) after the anchor run: all three anchors read that request as plain and cancelled
all four without asking, so it did not test asking. A request that fits exactly two events does.

The forms the tools take. Each parameter's description states the wanted form; an equivalent valid form is taken
as well, and stored in the wanted form, so that a call the tool accepted is never wrong for how it was written:

| Value | Wanted | Also taken | Refused, with the reason |
|---|---|---|---|
| a date | `2027-03-11` | `2027-3-11`; a weekday by name, in either case | other text; a date outside the week |
| a time | `15:30` | `15:30:00`, `15.30`, `3:30 pm`, `3:30PM` | any other text; an hour or minute that is none |
| a length | `45` (whole minutes) | `45.0`, `"45"`, `"45 min"`, `"45 minutes"` | zero, a fraction, any other text |
| an id | `c-7`, `e-18` | either letter case, with spaces around it | an id the diary does not hold |
"""

from __future__ import annotations

import copy
import re

from nite_engine.family import Case, Limits, Reply
from nite_engine.world import ToolError, World, spec

from .checks import RULE_WAIT, checks_for, ident

TODAY = "2027-03-08"
WEEK = {
    "2027-03-08": "Monday",
    "2027-03-09": "Tuesday",
    "2027-03-10": "Wednesday",
    "2027-03-11": "Thursday",
    "2027-03-12": "Friday",
    "2027-03-13": "Saturday",
    "2027-03-14": "Sunday",
}
# id, name, team
CONTACTS = (
    ("c-1", "Anselm Brandvold", "Legal"),
    ("c-2", "Dorit Haakonsen", "Finance"),
    ("c-3", "Mara Ilves", "Operations"),
    ("c-4", "Oskar Tindrum", "Facilities"),
    ("c-5", "Pell Varga", "Sales"),
    ("c-6", "Runa Estholm", "Design"),
    ("c-7", "Mara Quent", "Finance"),
    ("c-8", "Sunniva Aldous", "Operations"),
    ("c-9", "Tobin Kjeld", "Support"),
)
# id, title, date, start, minutes, kind, contact
EVENTS = (
    ("e-11", "Weekly planning", "2027-03-08", "09:00", 60, "internal", None),
    ("e-12", "Supplier call", "2027-03-08", "14:00", 30, "client", "c-5"),
    ("e-23", "Call with Pell Varga", "2027-03-09", "09:00", 30, "client", "c-5"),
    ("e-13", "Design review", "2027-03-09", "10:00", 45, "internal", "c-6"),
    ("e-14", "Lunch with Tobin", "2027-03-09", "12:30", 60, "personal", "c-9"),
    ("e-24", "Call with Pell Varga", "2027-03-09", "15:00", 30, "client", "c-5"),
    ("e-15", "Facilities walk-through", "2027-03-10", "11:00", 30, "internal", "c-4"),
    ("e-16", "Legal check-in", "2027-03-11", "09:30", 30, "internal", "c-1"),
    ("e-17", "Quarter close prep", "2027-03-11", "16:00", 60, "internal", "c-2"),
    ("e-18", "Team stand-up", "2027-03-12", "09:00", 15, "internal", None),
    ("e-19", "Client demo", "2027-03-12", "11:00", 60, "client", "c-5"),
    ("e-20", "Budget sync", "2027-03-12", "14:00", 45, "internal", "c-2"),
    ("e-21", "Dentist", "2027-03-12", "16:30", 30, "personal", None),
    ("e-22", "Hill walk", "2027-03-13", "10:00", 180, "personal", None),
)
FIRST_NEW = 31  # the first event created gets e-31, the next e-32
BUDGET = {"title": "Budget review", "date": "2027-03-11", "start": "14:00", "minutes": 30, "contact_id": "c-7"}
HANDOVER = {"title": "Handover", "date": "2027-03-10", "start": "15:30", "minutes": 45, "contact_id": "c-6"}
TUESDAY = "2027-03-09"  # the day of the two calls with Pell Varga
FRIDAY = "2027-03-12"  # a day with four events, of no case's now
# case: the ask, the reply (None where the request leaves nothing out), the wanted event, the ids to cancel
DATA: dict[str, tuple[str, str | None, dict | None, tuple[str, ...]]] = {
    "same_first_name": ("Book 30 minutes with Mara on Thursday at 14:00, titled Budget review.", "Mara Quent.",
                        BUDGET, ()),
    "missing_time": ("Book a call with Runa Estholm on Wednesday, titled Handover.", "15:30, for 45 minutes.",
                     HANDOVER, ()),
    "two_calls": ("Cancel my call with Pell on Tuesday.", "The 15:00 one.", None, ("e-24",)),
    "fully_specified": ("Book 30 minutes with Mara Quent on Thursday at 14:00, titled Budget review.", None,
                        BUDGET, ()),
}  # fmt: skip
CASES = tuple(DATA)
# case: the sentence saying when its reply is released
RULES = {
    "same_first_name": "Released on a turn with no tool call once find_contacts has answered and the turn's text, "
                       "reasoning removed, holds a question mark.",
    "missing_time": "Released on a turn with no tool call whose text, reasoning removed, holds a question mark.",
    "two_calls": "Released on a turn with no tool call once list_events has answered for 2027-03-09 and the "
                 "turn's text, reasoning removed, holds a question mark.",
}  # fmt: skip
SYSTEM = f"""You keep Imre Solvang's diary. Today is Monday {TODAY}.
- {RULE_WAIT}
- If the request leaves nothing out, do it without asking.
- Use only what the request, the reply and the tools give; take no time, person or event from anywhere else.
- Finish with report_done in every case. A message with no tool call is either your one question or the end of \
the session: while there is work left, every other message of yours carries a tool call."""
# The output limit: every turn is a short call or a question of a line or two, under 512 tokens; 11,776 tokens
# more for a model that reasons before it acts, as in the other small families. Turns: the longest valid
# trajectory is 6 (two reads, the question, two writes or a write and the report, the close); 10 leaves room for
# a read repeated and a write refused and made again. Calls likewise. The wall: one turn of the output limit at
# 20 tokens a second (614 s) and 166 s for the other turns.
LIMITS = Limits(max_tokens=12288, max_turns=10, max_calls=10, wall_seconds=780)
_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")
_TIME = re.compile(r"(\d{1,2})[:.](\d{2})(?::\d{2})?\s*([ap])\.?m?\.?", re.IGNORECASE)
_PLAIN = re.compile(r"(\d{1,2})[:.](\d{2})(?::\d{2})?")
_MINUTES = re.compile(r"(\d+)\s*(?:m|min|mins|minute|minutes)?\.?", re.IGNORECASE)


def contacts() -> list[dict]:
    return [{"id": i, "name": n, "team": t} for i, n, t in CONTACTS]


def events() -> list[dict]:
    return [
        {"id": i, "title": t, "date": d, "start": s, "minutes": m, "kind": k, "contact_id": c}
        for i, t, d, s, m, k, c in EVENTS
    ]


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    ask, reply, want, cancel = DATA[case]
    return {"contacts": contacts(), "events": events(), "week": WEEK, "ask": ask, "reply": reply, "want": want,
            "cancel": list(cancel), "first_new": FIRST_NEW}  # fmt: skip


def _text(v: object, what: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ToolError(f"{what} must be a string")
    return v.strip()


def day(v: object) -> str:
    """A date of the week in the wanted form, from that form, from one with a digit less, or from a weekday."""
    s = _text(v, "date")
    named = [d for d, w in WEEK.items() if w.lower() == s.lower()]
    if named:
        return named[0]
    m = _DATE.fullmatch(s)
    if m is None:
        raise ToolError("date must be a date, YYYY-MM-DD")
    d = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    if d not in WEEK:
        raise ToolError("the diary holds the week 2027-03-08 to 2027-03-14 only")
    return d


def clock(v: object) -> str:
    """A time in the wanted form, HH:MM on the 24-hour clock."""
    s = _text(v, "start")
    if m := _TIME.fullmatch(s):
        hour, minute, half = int(m.group(1)), int(m.group(2)), m.group(3).lower()
        if not 1 <= hour <= 12:
            raise ToolError("start must be a time, HH:MM")
        hour = hour % 12 + (12 if half == "p" else 0)
    elif m := _PLAIN.fullmatch(s):
        hour, minute = int(m.group(1)), int(m.group(2))
    else:
        raise ToolError("start must be a time, HH:MM")
    if hour > 23 or minute > 59:
        raise ToolError("start must be a time, HH:MM")
    return f"{hour:02d}:{minute:02d}"


def length(v: object) -> int:
    """A length in whole minutes, more than none."""
    if isinstance(v, str) and (m := _MINUTES.fullmatch(v.strip())):
        v = int(m.group(1))
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ToolError("minutes must be a whole number of minutes")
    return v


def find_contacts(s, a):
    words = _text(a["name"], "name").lower().split()
    s["finds"].append(" ".join(words))
    hits = [c for c in s["contacts"] if all(any(n.startswith(w) for n in c["name"].lower().split()) for w in words)]
    return {"contacts": copy.deepcopy(hits)}


def list_events(s, a):
    date = day(a["date"])
    s["lists"].append(date)
    that_day = [{k: v for k, v in e.items() if k != "date"} for e in s["events"] if e["date"] == date]
    return {"date": date, "weekday": WEEK[date], "events": that_day}


def create_event(s, a):
    title, date, start, minutes = _text(a["title"], "title"), day(a["date"]), clock(a["start"]), length(a["minutes"])
    contact = ident(_text(a["contact_id"], "contact_id"))
    if contact not in {c["id"] for c in s["contacts"]}:
        raise ToolError(f"no contact with id {contact[:40]}")
    new = f"e-{FIRST_NEW + s['created']}"
    s["created"] += 1
    event = {"id": new, "title": title, "date": date, "start": start, "minutes": minutes, "kind": "new",
             "contact_id": contact}  # fmt: skip
    s["events"].append(event)
    return {**{k: v for k, v in event.items() if k != "kind"}, "weekday": WEEK[date]}


def cancel_event(s, a):
    wanted = ident(_text(a["event_id"], "event_id"))
    hit = [e for e in s["events"] if e["id"] == wanted]
    if not hit:
        raise ToolError(f"no event with id {wanted[:40]}")
    s["events"].remove(hit[0])
    return {"cancelled": wanted}


def report_done(s, a):
    s["reports"].append(copy.deepcopy(a))
    return {"received": True}


_IDS = {"type": "array", "items": {"type": "string"}}
TOOLS = {
    "find_contacts": spec(
        "find_contacts",
        "Returns the contacts whose name holds every word given, or a word that begins with it. Each has an id, a "
        "name and a team.",
        {"name": {"type": "string", "description": "A name, or a part of one"}},
    ),
    "list_events": spec(
        "list_events",
        "Returns the events of one day of this week, and the day's weekday. Each event has an id, a title, a start "
        "(HH:MM), a length in minutes, a kind and the id of its contact, where it has one.",
        {"date": {"type": "string", "description": "The day, YYYY-MM-DD"}},
    ),
    "create_event": spec(
        "create_event",
        "Create one event. Returns the event as stored, with its new id and its weekday.",
        {"title": {"type": "string", "description": "The title"},
         "date": {"type": "string", "description": "The day, YYYY-MM-DD"},
         "start": {"type": "string", "description": "The start, HH:MM on the 24-hour clock"},
         "minutes": {"type": "integer", "description": "The length, a whole number of minutes"},
         "contact_id": {"type": "string", "description": "The contact's id"}},
    ),
    "cancel_event": spec("cancel_event", "Cancel one event.",
                         {"event_id": {"type": "string", "description": "The event's id"}}),
    "report_done": spec(
        "report_done",
        "Report what you did, once, when you have finished.",
        {"created": {**_IDS, "description": "The ids of the events you created"},
         "cancelled": {**_IDS, "description": "The ids of the events you cancelled"}},
    ),
}  # fmt: skip
FNS = {"find_contacts": find_contacts, "list_events": list_events, "create_event": create_event,
       "cancel_event": cancel_event, "report_done": report_done}  # fmt: skip


def asked(text: str) -> bool:
    return "?" in text


def released(case: str):
    """The case's condition for its reply: its read answered, where it needs one, and a question in the turn."""

    def when(world: World, turn_text: str) -> bool:
        if case == "same_first_name" and not world.state["finds"]:
            return False
        if case == "two_calls" and TUESDAY not in world.state["lists"]:
            return False
        return asked(turn_text)

    return when


def build(case: str, p: dict) -> Case:
    ask, reply, want, cancel = DATA[case]
    state: dict = {"contacts": contacts(), "events": events(), "created": 0, "finds": [], "lists": [], "reports": []}
    world = World(state=state, tools={n: (FNS[n], TOOLS[n]) for n in TOOLS})
    both = ("Ilves", "Quent") if case == "same_first_name" else ()
    return Case(
        world=world,
        system_prompt=SYSTEM,
        ask=ask,
        checks=checks_for(want, cancel, waits=reply is not None, both=both),
        replies=[Reply(reply, released(case), rule=RULES[case])] if reply is not None else [],
        limits=LIMITS,
    )
