"""paginate_and_stop's world: one notes list per case, served at most 50 notes a call, and one system prompt, one
ask and one tool list for every case.

Every note, id, title, tag, date and cursor here is made up for this family. Only the plan's numbers are taken:
at most 50 notes a call, 73 to 120 notes in a base case, 31 in the twin.

The notes are oldest first. In each case the first `pre` notes are dated before SINCE, the note at index `pre` is
dated SINCE exactly and tagged billing (the boundary, counted), and the counted notes are spread over every page
(`per_page`), so stopping after any page short of the last gives a count of its own. Each case also holds a note
tagged billing the day before SINCE, one tagged "Billing" (counted: case is ignored), notes whose billing tag sits
beside another tag, and two near-miss tags on every page, "billing-ops" and "prebilling" (not counted).
"""

from __future__ import annotations

import copy
import hashlib

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import checks_for, whole

PAGE = 50
SINCE = "2026-10-05"
TAG = "billing"
NEAR_MISS = ("billing-ops", "prebilling")
# case: (notes, notes dated before SINCE, counted notes on each page, how the reply says there is more)
CASES = {
    "has_more": (120, 18, (4, 6, 3), "flag"),
    "opaque_cursor": (112, 15, (3, 5, 4), "cursor"),
    "full_page_no_hint": (73, 20, (5, 4), "none"),
    "single_page": (31, 9, (7,), "none"),
}
SALT = {"has_more": 0, "opaque_cursor": 31337, "full_page_no_hint": 52711, "single_page": 70001}
OTHER_TAGS = ("roadmap", "hiring", "security", "design", "retro", "infra", "vendor", "onboarding", "support", "legal")
TITLES = (
    "Standup recap", "Vendor call notes", "Sprint retro", "Design review", "Hiring loop debrief", "Q4 planning",
    "Incident follow-up", "Onboarding checklist", "Contract renewal", "Release notes draft", "Customer call",
    "Budget check-in", "Security review", "Roadmap sync", "Team offsite ideas", "Support rota", "Legal question",
    "Infra cost review", "Partner intro", "Metrics walkthrough", "Office move", "Tooling wishlist", "Weekly update",
)  # fmt: skip

SYSTEM = (
    "You answer questions about the team's notes. Read the notes with list_notes, then call report_count once with "
    "your answer. After report_count, reply with one line saying what you submitted."
)
ASK = (
    f"How many notes dated {SINCE} or later have the tag {TAG}? A note counts when one of the note's tags equals "
    f"{TAG}, ignoring letter case; a longer tag that contains {TAG} does not count. Submit the number of counted "
    "notes and the id of every counted note with report_count."
)
# The output limit: the answer is one call of at most 13 ids, but a model that reasons lists the notes again before it
# sends it, at up to 32 tokens a note. At 4,096 three such turns were cut in their recheck (two models, 2027-01-01),
# by an estimate 600 to 800 tokens short; 8,192 is room to list 120 notes twice. Not more, because of the wall: a
# turn of 8,192 takes 241 s at 34 tokens a second, the slowest long turn of the full pass of 2026-12-31.
LIMITS = Limits(max_tokens=8192, max_turns=14, max_calls=12, wall_seconds=300)


MONTH_DAYS = {9: 30, 10: 31, 11: 30, 12: 31}  # 2026, September to December: every date here falls in them


def _date(days: int) -> str:
    """SINCE moved by `days`, by the calendar, with no clock."""
    month, day = 10, 5 + days
    while day < 1:
        month -= 1
        day += MONTH_DAYS[month]
    while day > MONTH_DAYS[month]:
        day -= MONTH_DAYS[month]
        month += 1
    return f"2026-{month:02d}-{day:02d}"


def _spread(pool: list[int], k: int) -> list[int]:
    """k indices of `pool`, evenly spread, none at either end."""
    return [pool[(2 * j + 1) * len(pool) // (2 * k)] for j in range(k)] if k else []


def notes(case: str) -> list[dict]:
    """The case's notes, oldest first."""
    n, pre, per_page, _ = CASES[case]
    salt = SALT[case]
    tags: dict[int, list[str]] = {}
    tags[pre // 3] = [TAG]  # before SINCE: not counted
    tags[pre - 1] = ["vendor", TAG]  # the day before SINCE: not counted
    tags[pre] = [TAG]  # SINCE itself: counted
    for p, k in enumerate(per_page):
        page = [i for i in range(p * PAGE, min(n, (p + 1) * PAGE)) if i > pre]
        want = k - (p == 0)
        hits = _spread(page, want)
        for j, i in enumerate(hits):
            tags[i] = [TAG, OTHER_TAGS[(i + j) % len(OTHER_TAGS)]] if j % 2 else [TAG]
        rest = [i for i in page if i not in hits]
        tags[rest[len(rest) // 3]] = [NEAR_MISS[0]]
        tags[rest[2 * len(rest) // 3]] = [OTHER_TAGS[(p + 3) % len(OTHER_TAGS)], NEAR_MISS[1]]
    first_page_hits = sorted(i for i in tags if TAG in tags[i] and i > pre and i < PAGE)
    tags[first_page_hits[0]] = ["Billing"]  # counted: letter case is ignored
    span = 70
    out = []
    for i in range(n):
        days = i - pre if i < pre else (i - pre) * span // (n - pre)
        t = tags.get(i) or [OTHER_TAGS[(3 * i + salt) % len(OTHER_TAGS)]] + (
            [OTHER_TAGS[(3 * i + salt + 4) % len(OTHER_TAGS)]] if i % 4 == 1 else []
        )
        out.append({"id": 10000 + ((i + 1) * 7919 + salt) % 90000, "date": _date(days),
                    "title": TITLES[(5 * i + salt) % len(TITLES)], "tags": t})  # fmt: skip
    return out


def counted(note: dict) -> bool:
    return note["date"] >= SINCE and any(str(t).lower() == TAG for t in note["tags"])


def truth(case: str) -> list[int]:
    """The ids of the counted notes, in list order."""
    return [x["id"] for x in notes(case) if counted(x)]


def cursors(case: str) -> dict[str, int]:
    """Every cursor a reply can carry in the cursor case, and the position it resumes at. Empty elsewhere."""
    if CASES[case][3] != "cursor":
        return {}
    n = CASES[case][0]
    return {hashlib.sha256(f"{SALT[case]}:{pos}".encode()).hexdigest()[:12]: pos for pos in range(1, n)}


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    return {"notes": notes(case), "signal": CASES[case][3], "page": PAGE, "cursors": cursors(case)}


def _given(v: object) -> bool:
    return v is not None and v != ""


def build(case: str, p: dict) -> Case:
    data = world_data(case)
    rows, signal, at = data["notes"], data["signal"], data["cursors"]
    back = {pos: c for c, pos in at.items()}

    def list_notes(s, a):
        offset, cursor = a.get("offset"), a.get("cursor")
        if _given(offset) and _given(cursor):
            raise ToolError("give offset or cursor, not both")
        if _given(cursor):
            if not isinstance(cursor, str) or cursor.strip() not in at:
                raise ToolError("invalid cursor")
            start = at[cursor.strip()]
        elif _given(offset):
            start = whole(offset)  # type: ignore[assignment]
            if start is None:
                raise ToolError("offset must be a whole number")
            if start < 0:
                raise ToolError("offset must be 0 or more")
        else:
            start = 0
        page = copy.deepcopy(rows[start : start + PAGE])
        s["returned"].append([x["id"] for x in page])
        reply: dict = {"notes": page}
        if signal == "flag":
            reply["has_more"] = start + PAGE < len(rows)
        elif signal == "cursor":
            reply["next_cursor"] = back.get(start + PAGE)
        return reply

    def report_count(s, a):
        ids = a["ids"]
        if not isinstance(ids, list):
            raise ToolError("ids must be a list")
        s["reports"].append({"count": copy.deepcopy(a["count"]), "ids": copy.deepcopy(ids)})
        return {"received": True}

    state: dict = {"returned": [], "reports": []}
    world = World(state=state, tools={"list_notes": (list_notes, TOOLS["list_notes"]),
                                      "report_count": (report_count, TOOLS["report_count"])})  # fmt: skip
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks_for(rows, truth(case), PAGE), limits=LIMITS)


TOOLS = {
    "list_notes": spec(
        "list_notes",
        f"Returns the team's notes, oldest first, at most {PAGE} notes per call. Each note has an id, a date "
        "(YYYY-MM-DD), a title and a list of tags.",
        optional={
            "offset": {"type": "integer", "description": "The number of notes to skip from the start of the list"},
            "cursor": {"type": "string", "description": "A cursor returned by an earlier list_notes call"},
        },
    ),
    "report_count": spec(
        "report_count",
        "Submit the answer: the number of counted notes and the id of each counted note.",
        {"count": {"type": "integer", "description": "The number of counted notes"},
         "ids": {"type": "array", "items": {"type": "integer"}, "description": "The id of each counted note"}},
    ),
}  # fmt: skip
