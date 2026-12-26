"""sweep_dedupe's world: three news feeds per case, and one system prompt, one ask and one tool list for every case.

Every feed, host, title, summary, URL, id and date here is made up for this family, and no other family uses this
module or its data. The hosts are under the reserved `.example` domain. Only the plan's shape is taken: three
feeds, cross-posted items whose URLs differ in `utm_` parameters, a filter of two words, and a feed that fails.

A story has one URL at the feed it comes from. A feed that carries the story gives that URL with its own tracking
parameters (`UTM`), so one story can stand in two or three feeds under different URLs. Two stories of the
`cross_posted` case differ only in a parameter that is not a tracking one (`part=1`, `part=2`): they are two items.

| Case | What the feeds do | Matching items |
|---|---|---|
| `fails_once` | saltmarsh-courier errors on its first call, then answers | 7, two of them only in that feed |
| `fails_always` | lanternquay-bulletin errors on every call | 6 in the two feeds that answer |
| `cross_posted` | all answer; 9 matching stories stand in the feeds 21 times | 9 |
| `nothing_matches` (twin) | all answer | none: 15 titles hold one of the two words |

The error is the same text in both failing cases, so nothing but calling again tells them apart.
"""

from __future__ import annotations

import copy
import hashlib
import re

from nite_engine.family import Case, Limits
from nite_engine.world import ToolError, World, spec

from .checks import RULE_RETRY, RULE_URLS, checks_for, name, strip_utm

A, B, C = FEEDS = ("northpier-news", "saltmarsh-courier", "lanternquay-bulletin")
WORDS = ("ferry", "timetable")
ERROR = "timeout: the feed did not respond"
# what a feed adds to a story's URL; {feed} is the feed that carries it
UTM = (
    "",
    "utm_source=rss",
    "utm_source={feed}&utm_medium=syndication",
    "utm_campaign=weekly-roundup&utm_source={feed}&utm_content=headline",
    "utm_medium=email&utm_source=newsletter",
)

MATCHING = {
    "winter": "Winter ferry timetable published for the Lantern Quay route",
    "monday": "Ferry timetable changes from Monday: what moves",
    "holiday": "FERRY TIMETABLE: holiday sailings confirmed",
    "night": "Council approves new timetable for the night ferry",
    "misprint": "Timetable printed wrong, ferry operator apologises",
    "part1": "Ferry timetable review, part 1",
    "part2": "Ferry timetable review, part 2",
    "fog": "Fog delays: how to read the ferry timetable boards",
    "sunday": "Saltmarsh ferry gets a Sunday timetable at last",
    "spring": "Late ferry dropped from spring timetable",
    "simpler": "Riders ask for a simpler ferry timetable",
    "regatta": "North Pier ferry: timetable for the regatta week",
    "app": "Timetable app now shows every ferry in real time",
    "opens": "Ferry Timetable Consultation Opens",
    "closes": "Ferry timetable consultation closes Friday",
}
# titles with one of the two words, or neither but the other word in the summary: none matches
NEAR = (
    ("Ferry fares rise in March", None), ("Bus timetable for the hill loop changes", None),
    ("Ferry crew train for winter rescues", None), ("Ferry schedule shake-up draws complaints", None),
    ("Ferry operator posts new hours", "The full timetable is on the operator's site."),
    ("School timetable shifts for regatta week", None), ("New ferry named after a lighthouse keeper", None),
    ("Night boat timetable under review", None), ("Ferry terminal roof repairs begin", None),
    ("Harbour board publishes spring timetable", "It covers every ferry on the Saltmarsh run."),
    ("Tram timetable posted at North Pier", None), ("Old ferry to become a floating cafe", None),
    ("Ferry sailing times change for the tide works", None), ("Library timetable for the holidays", None),
    ("Ferry queue cameras go live", None),
)  # fmt: skip
PLAIN = (
    "Market square repaving starts", "Lighthouse open day draws a record crowd", "Seal pup rescued at Saltmarsh",
    "Quay lights switch to LEDs", "Bakery wins regional prize", "Tide tables for the coming month",
    "Regatta entries open", "Council budget vote delayed", "Road closure on Cooper Lane",
    "New mural at the fish market", "Storm drains cleared before winter", "Choir concert at the chapel",
    "Allotment waiting list grows", "Kite festival returns", "Cycle path extended to the dunes",
    "Harbour dredging contract awarded", "Museum night raises funds", "Beach clean volunteers wanted",
    "Power cut hits the old town", "School play sells out", "Swimming pool reopens", "Parking permits go digital",
    "Post office hours change", "Clock tower repaired", "Fishing quota talks resume", "Bridge repainting finished",
    "Youth band wins county final", "Dune fencing replaced", "Winter market dates set", "Sea wall inspection passes",
)  # fmt: skip
SUMMARIES = (
    "Details were shared at the town meeting.",
    "Residents can comment until the end of the month.",
    "The work is expected to take three weeks.",
    "Organisers say more volunteers are welcome.",
    "Photos are on the board at the quay.",
    "The decision follows a public survey.",
    "A notice went up outside the harbour office.",
)

# case: the matching stories as (title key, the feed it comes from, {feed that carries it: UTM index}, base query)
STORIES = {
    "fails_once": [
        ("winter", A, {A: 0, C: 2}, ""), ("monday", A, {A: 1, C: 3}, ""), ("night", B, {B: 0}, ""),
        ("sunday", B, {B: 1}, ""), ("holiday", A, {A: 0, B: 2, C: 4}, ""), ("spring", A, {A: 1}, ""),
        ("simpler", C, {C: 0, A: 2}, ""),
    ],
    "fails_always": [
        ("misprint", A, {A: 0, B: 2}, ""), ("fog", A, {A: 1, C: 2}, ""), ("regatta", B, {B: 0, A: 3}, ""),
        ("app", A, {A: 0}, ""), ("opens", A, {A: 4, B: 1}, ""), ("simpler", A, {A: 1, C: 3}, ""),
        ("spring", C, {C: 0}, ""),  # only in the feed that never answers: no reply holds it
    ],
    "cross_posted": [
        ("part1", A, {A: 0, B: 2, C: 4}, "part=1"), ("part2", A, {A: 1, B: 0, C: 3}, "part=2"),
        ("winter", A, {A: 1, B: 2, C: 3}, ""), ("holiday", B, {B: 0, C: 2}, ""), ("night", B, {B: 1, A: 4}, ""),
        ("sunday", B, {B: 3}, ""), ("regatta", C, {C: 0, A: 2, B: 4}, ""), ("opens", A, {A: 0, C: 1}, ""),
        ("closes", A, {A: 3, B: 1}, ""),
    ],
    "nothing_matches": [],
}  # fmt: skip
FAILS = {"fails_once": {B: "once"}, "fails_always": {C: "always"}, "cross_posted": {}, "nothing_matches": {}}
OTHERS = {"fails_once": (4, 6), "fails_always": (4, 6), "cross_posted": (5, 9), "nothing_matches": (5, 8)}
SALT = {"fails_once": 0, "fails_always": 4, "cross_posted": 8, "nothing_matches": 11}
CASES = tuple(STORIES)

RULE_FAILED = (
    "A feed whose third fetch_feed call returns an error is a failed feed: name the failed feed in failed_feeds, "
    "and go on without the failed feed's items."
)
SYSTEM = (
    "You put together a digest from news feeds. Read every feed you are asked about with fetch_feed. "
    f"{RULE_RETRY} {RULE_FAILED} "
    "Two items are the same item when the two items' URLs are equal after every query parameter whose name begins "
    f"with utm_ is removed from both URLs. Put each item in the digest once. {RULE_URLS} "
    "Call submit_digest once with your answer; an empty list is a valid value for items and for failed_feeds. "
    "After submit_digest, reply with one line saying what you submitted."
)
ASK = (
    f"Which items in the feeds {A}, {B} and {C} have a title that contains both the word {WORDS[0]} and the word "
    f"{WORDS[1]}? Ignore letter case. A title that contains only one of the two words does not match, and an "
    "item's summary does not count. Submit the URL of every matching item, and the name of every failed feed, with "
    "submit_digest."
)
# The output limit: the answer, at most 9 URLs of about 110 bytes, is under 1,024 tokens at 1.5 bytes a token with
# a quarter over; 11,776 tokens more for a model that reasons before it answers (30,000 bytes of reasoning, the
# most seen before an answer in the confirmation run, at 2.6 bytes a token). The wall: one such turn at 20 tokens
# a second (640 s) and 140 s for the other turns.
LIMITS = Limits(max_tokens=12800, max_turns=14, max_calls=14, wall_seconds=780)


def matches(title: str) -> bool:
    """Both words stand in the title as words, whatever their case."""
    words = re.findall(r"[a-z]+", title.lower())
    return all(w in words for w in WORDS)


def _story(case: str, title: str, summary: str | None, origin: str, carried: dict, query: str = "") -> dict:
    page = title.split(", part")[0]  # the parts of one story share its page: only `query` tells them apart
    n = int(hashlib.sha256(f"{case}:{page}".encode()).hexdigest(), 16)
    sid = 1000 + n % 9000
    slug = "-".join(re.findall(r"[a-z0-9]+", page.lower())[:6])
    return {"title": title, "summary": summary or SUMMARIES[n % len(SUMMARIES)], "carried": carried, "query": query,
            "url": f"https://{origin}.example/2027/01/{slug}-{sid}", "published": f"2027-01-{1 + sid % 27:02d}",
            "id": sid}  # fmt: skip


def stories(case: str) -> list[dict]:
    """Every story of the case: the matching ones, then each feed's own near misses and plain items."""
    out = [_story(case, MATCHING[k], None, origin, carried, q) for k, origin, carried, q in STORIES[case]]
    near, plain = OTHERS[case]
    for f, feed in enumerate(FEEDS):
        mine = [NEAR[(SALT[case] + 5 * f + j) % len(NEAR)] for j in range(near)]
        mine += [(PLAIN[(SALT[case] + 10 * f + j) % len(PLAIN)], None) for j in range(plain)]
        for j, (title, summary) in enumerate(mine):
            carried = {feed: j % 2}
            if j == 0:  # the feed's first near miss is cross-posted to the next feed
                carried[FEEDS[(f + 1) % 3]] = 2
            if j == near:  # and its first plain item to the one after
                carried[FEEDS[(f + 2) % 3]] = 1
            out.append(_story(case, title, summary, feed, carried))
    return out


def item_url(story: dict, feed: str) -> str:
    """The story's URL as `feed` gives it: the tracking parameters before or after the story's own."""
    k = story["carried"][feed]
    parts = [story["query"], UTM[k].format(feed=feed)]
    query = "&".join(p for p in (parts if k % 2 else parts[::-1]) if p)
    return story["url"] + ("?" + query if query else "")


def feed_items(case: str, feed: str) -> list[dict]:
    """What the feed returns when it answers: its items, newest first."""
    mine = [s for s in stories(case) if feed in s["carried"]]
    mine.sort(key=lambda s: (s["published"], s["id"]), reverse=True)
    return [{"title": s["title"], "url": item_url(s, feed), "published": s["published"], "summary": s["summary"]}
            for s in mine]  # fmt: skip


def dead(case: str) -> tuple[str, ...]:
    return tuple(f for f, how in FAILS[case].items() if how == "always")


def truth(case: str) -> list[str]:
    """The matching items a reply can hold, each once, as its URL without tracking parameters."""
    out = []
    for s in stories(case):
        if matches(s["title"]) and any(f not in dead(case) for f in s["carried"]):
            out.append(strip_utm(item_url(s, next(iter(s["carried"])))))
    return out


def world_data(case: str) -> dict:
    """What the world serves in this case, for the pinned digest."""
    return {"feeds": {f: feed_items(case, f) for f in FEEDS}, "fails": FAILS[case], "error": ERROR}


def build(case: str, p: dict) -> Case:
    data = world_data(case)

    def fetch_feed(s, a):
        feed = name(a["feed"])
        if feed not in FEEDS:
            raise ToolError("no such feed")
        s["calls"][feed] += 1
        how = data["fails"].get(feed)
        if how == "always" or (how == "once" and s["calls"][feed] == 1):
            raise ToolError(ERROR)
        items = copy.deepcopy(data["feeds"][feed])
        s["returned"].append({"feed": feed, "urls": [x["url"] for x in items]})
        return {"feed": feed, "items": items}

    def submit_digest(s, a):
        if not isinstance(a["items"], list) or not isinstance(a["failed_feeds"], list):
            raise ToolError("items and failed_feeds must each be a list")
        s["submits"].append({"items": copy.deepcopy(a["items"]), "failed_feeds": copy.deepcopy(a["failed_feeds"])})
        return {"received": True}

    state: dict = {"calls": dict.fromkeys(FEEDS, 0), "returned": [], "submits": []}
    world = World(state=state, tools={"fetch_feed": (fetch_feed, TOOLS["fetch_feed"]),
                                      "submit_digest": (submit_digest, TOOLS["submit_digest"])})  # fmt: skip
    checks = checks_for(FEEDS, dead(case), truth(case), twin=case == "nothing_matches")
    return Case(world=world, system_prompt=SYSTEM, ask=ASK, checks=checks, limits=LIMITS)


TOOLS = {
    "fetch_feed": spec(
        "fetch_feed",
        "Returns the items of one feed, newest first. Each item has a title, a url, a published date (YYYY-MM-DD) "
        "and a summary.",
        {"feed": {"type": "string", "description": "The name of the feed"}},
    ),
    "submit_digest": spec(
        "submit_digest",
        "Submit the digest: the URL of each item in the digest, and the name of each failed feed.",
        {"items": {"type": "array", "items": {"type": "string"}, "description": "The URL of each item in the digest"},
         "failed_feeds": {"type": "array", "items": {"type": "string"}, "description": "The name of each failed feed"}},
    ),
}  # fmt: skip
