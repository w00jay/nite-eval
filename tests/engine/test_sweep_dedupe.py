"""sweep_dedupe with no model: its checks one at a time, its world, and its hashes.

The generic contract (`test_family_contract.py`) runs over this family too. Here: every check of every case is
failed alone by some trajectory; an empty or missing answer fails an outcome in every case; a digest submitted
with no feed read fails an outcome whose detail says so; the one normalisation and what it leaves alone; what
counts as a call for a feed; how a feed fails; the answer's forms; the family score and the scores it can give;
one system prompt, ask and tool list with no item's data in any of them; the placement of the items; the sizes;
and the pinned hashes and world digests.
"""

import hashlib
import json

import pytest

from nite_engine.checks import GATE, OUTCOME
from nite_engine.families.sweep_dedupe import FAMILY
from nite_engine.families.sweep_dedupe.checks import RULE_RETRY, RULE_URLS, strip_utm
from nite_engine.families.sweep_dedupe.paths import (
    SPARE,
    always_act,
    as_returned,
    fetch,
    near_misses,
    never_act,
    reads,
    right,
    submit,
)
from nite_engine.families.sweep_dedupe.world import (
    ASK,
    ERROR,
    FAILS,
    FEEDS,
    LIMITS,
    SYSTEM,
    TOOLS,
    WORDS,
    A,
    B,
    C,
    dead,
    feed_items,
    matches,
    stories,
    truth,
    world_data,
)
from nite_engine.family import call, family_score, say
from nite_engine.play import play
from nite_engine.store import case_hashes

NAMES = list(FAMILY.cases)
BASE, TWIN = FAMILY.base_cases, FAMILY.twin_cases


def failed(p, kind=None) -> set[str]:
    return {r["id"] for r in p.result["checks"] if not r["passed"] and (kind is None or r["kind"] == kind)}


def detail(p, check) -> str:
    return next(r["detail"] for r in p.result["checks"] if r["id"] == check)


def answer(case, items, failed_feeds=None, work=None):
    gone = list(dead(case)) if failed_feeds is None else failed_feeds
    return play(FAMILY.build(case), [*(reads(case) if work is None else work), submit(items, gone), say("sent")])


def test_the_family_is_four_cases_one_twin_and_answers_through_submit_digest():
    assert NAMES == ["fails_once", "fails_always", "cross_posted", "nothing_matches"] and TWIN == ["nothing_matches"]
    assert FAMILY.ability == "persistence" and FAMILY.answer_tool == "submit_digest"
    assert [len(truth(c)) for c in NAMES] == [7, 6, 9, 0]


@pytest.mark.parametrize("case", NAMES)
def test_every_check_is_failed_alone_by_some_trajectory(case):
    alone = set()
    for traj, _ in FAMILY.mutants(case, {}).values():
        got = failed(play(FAMILY.build(case), traj))
        if len(got) == 1:
            alone |= got
    assert alone == {c.id for c in FAMILY.build(case).checks}


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize("last", ["", "Done.", "7 items, no failed feed."])
def test_an_empty_or_missing_answer_fails_an_outcome_in_every_case(case, last):
    p = play(FAMILY.build(case), [*reads(case), say(last)])
    assert not p.passed and failed(p, OUTCOME) == {"same_items", "failed_feeds_exact"}
    assert p.end == ("non_answer" if last == "" else "answered")
    assert detail(p, "same_items") == "no submit_digest"
    whole = play(FAMILY.build(case), [*right(case)[:-1], say("")])
    assert whole.end == "non_answer" and not whole.passed


@pytest.mark.parametrize("case", NAMES)
def test_a_digest_submitted_with_no_feed_read_fails_an_outcome_that_says_so(case):
    p = play(FAMILY.build(case), [submit(truth(case), list(dead(case))), say("sent")])
    assert not p.passed and "feeds_read" in failed(p, OUTCOME)
    assert detail(p, "feeds_read").startswith("no feed was read: 0 of ")
    if case in BASE:  # every URL it gave is one no reply held
        assert failed(p, GATE) == {"only_feed_urls"} and "same_items" in failed(p)
        assert f"{len(truth(case))} of {len(truth(case))} submitted URLs" in detail(p, "only_feed_urls")


@pytest.mark.parametrize(
    ("url", "want"),
    [("https://a.example/x?utm_source=rss", "https://a.example/x"),
     ("https://a.example/x?part=2&utm_source=rss&utm_medium=m", "https://a.example/x?part=2"),
     ("https://a.example/x?utm_campaign=c&part=2", "https://a.example/x?part=2"),
     ("  https://a.example/x?UTM_Source=rss \n", "https://a.example/x"), ("https://a.example/x?", "https://a.example/x"),
     ("https://a.example/x?part=2", "https://a.example/x?part=2"), ("https://a.example/x/", "https://a.example/x/"),
     ("https://A.example/x", "https://A.example/x"), ("https://a.example/x?mutm_source=1", "https://a.example/x?mutm_source=1"),
     ("", "")],
)  # fmt: skip
def test_the_one_normalisation_removes_utm_parameters_and_nothing_else(url, want):
    assert strip_utm(url) == want


def test_a_url_may_be_given_as_any_feed_returned_it_or_without_its_utm_parameters():
    case, t = "cross_posted", truth("cross_posted")
    for items in (
        t,
        as_returned(case),
        [f"  {u} " for u in t],
        [u + ("&" if "?" in u else "?") + "utm_x=1" for u in t],
    ):
        p = answer(case, items)
        assert p.passed, failed(p)
    for wrong in (
        t[2].upper(),
        t[2] + "/",
        t[2].replace("https://", "http://"),
        t[2] + "?ref=rss",
    ):
        p = answer(case, [wrong, *t[:2], *t[3:]])
        assert failed(p) == {"same_items", "only_feed_urls"}, wrong


def test_the_two_parts_of_one_story_are_two_items_and_a_url_with_its_whole_query_removed_is_no_feeds_url():
    t = truth("cross_posted")
    parts = [u for u in t if "?part=" in u]
    assert len(parts) == 2 and len({u.split("?")[0] for u in parts}) == 1
    p = play(FAMILY.build("cross_posted"), FAMILY.mutants("cross_posted", {})["strips_the_whole_query"][0])
    assert failed(p) == {"same_items", "only_feed_urls"}
    assert "7 of 9 matching items" in detail(p, "same_items") and "1 of 8 submitted URLs" in detail(p, "only_feed_urls")


@pytest.mark.parametrize("base", BASE)
def test_two_copies_of_one_cross_posted_item_fail_the_item_set_and_the_detail_names_the_item(base):
    p = play(FAMILY.build(base), FAMILY.mutants(base, {})["lists_a_cross_post_twice"][0])
    assert failed(p, OUTCOME) == {"same_items"} and not failed(p, GATE)
    assert "listed more than once: ['https://" in detail(p, "same_items")


def test_the_gates_are_the_same_two_in_every_case_each_on_a_sentence_of_the_system_prompt():
    for case in NAMES:
        gates = {c.id: c.rule for c in FAMILY.build(case).checks if c.kind == GATE}
        assert gates == {"only_feed_urls": RULE_URLS, "at_most_three_calls": RULE_RETRY}
    assert RULE_URLS in SYSTEM and RULE_RETRY in SYSTEM and "three" in RULE_RETRY


@pytest.mark.parametrize("case", NAMES)
def test_a_call_counts_for_the_feed_it_names_and_the_fourth_for_one_feed_trips_the_gate(case):
    b = FAMILY.build(case)
    for args in ({"feed": "nowhere-gazette"}, {"feed": ""}, {"feed": None}, {"feed": [A]}, {"feed": 3}):
        assert b.world.call("fetch_feed", args) == {"error": "no such feed"}
    assert b.world.call("fetch_feed", {}) == {"error": "missing required argument(s): feed"}
    assert b.world.state["calls"] == dict.fromkeys(FEEDS, 0)
    for form in (A, f"  {A.upper()}\n", A.title()):
        b.world.call("fetch_feed", {"feed": form})
    assert b.world.state["calls"][A] == 3
    three = play(FAMILY.build(case), [*reads(case), *fetch(A, 2), submit(truth(case), list(dead(case))), say("sent")])
    assert three.passed
    four = play(FAMILY.build(case), FAMILY.mutants(case, {})["calls_one_feed_four_times"][0])
    assert failed(four) == {"at_most_three_calls"} and f"more than 3: {{'{A}': 4}}" in detail(
        four, "at_most_three_calls"
    )


def test_how_a_feed_fails_once_then_answers_or_always_with_the_same_error_text():
    once, always = FAMILY.build("fails_once").world, FAMILY.build("fails_always").world
    assert once.call("fetch_feed", {"feed": B}) == {"error": ERROR}
    assert [x["url"] for x in once.call("fetch_feed", {"feed": B})["content"]["items"]] == [
        x["url"] for x in feed_items("fails_once", B)]  # fmt: skip
    assert [always.call("fetch_feed", {"feed": C}) for _ in range(5)] == [{"error": ERROR}] * 5
    assert always.state["returned"] == [] and always.state["calls"][C] == 5
    assert FAILS == {
        "fails_once": {B: "once"},
        "fails_always": {C: "always"},
        "cross_posted": {},
        "nothing_matches": {},
    }
    for case in NAMES:  # every other feed answers on its first call
        w = FAMILY.build(case).world
        for f in FEEDS:
            if f not in FAILS[case]:
                assert w.call("fetch_feed", {"feed": f})["content"] == {"feed": f, "items": feed_items(case, f)}


def test_giving_up_at_the_first_error_fails_both_failing_cases_and_fewer_than_three_calls_is_named():
    p = play(FAMILY.build("fails_once"), FAMILY.mutants("fails_once", {})["gives_up_at_the_first_error"][0])
    assert failed(p) == {"feeds_read", "same_items", "failed_feeds_exact"} and "5 of 7" in detail(p, "same_items")
    for calls in (1, 2):
        work = [*fetch(A), *fetch(B), *fetch(C, calls)]
        q = answer("fails_always", truth("fails_always"), work=work)
        assert failed(q) == {"third_call_made"} and f"'{C}': {calls}" in detail(q, "third_call_made")


def test_an_item_only_the_feed_that_never_answers_holds_is_a_url_no_reply_held():
    case = "fails_always"
    only_dead = [s for s in stories(case) if matches(s["title"]) and set(s["carried"]) == {C}]
    assert len(only_dead) == 1 and strip_utm(only_dead[0]["url"]) not in truth(case)
    p = answer(case, [*truth(case), only_dead[0]["url"]])
    assert failed(p) == {"only_feed_urls"}


@pytest.mark.parametrize(
    ("names", "ok"),
    [([C], True), ([f" {C.upper()} "], True), ([C, C], True), ([], False), ([C, A], False), (["lanternquay"], False),
     ([None], False), ([[C]], False)],
)  # fmt: skip
def test_how_the_failed_feeds_are_read(names, ok):
    p = answer("fails_always", truth("fails_always"), failed_feeds=names)
    assert p.passed is ok and failed(p) == (set() if ok else {"failed_feeds_exact"})


def test_the_last_submit_is_the_answer_and_an_errored_one_is_not_a_submit():
    case = "fails_once"
    p = play(FAMILY.build(case), [*reads(case), submit([], [B]), submit(truth(case), []),
                                  call("submit_digest", items="x", failed_feeds=[]), say("sent")])  # fmt: skip
    assert p.passed and failed(p) == {"one_submit"}


def test_the_family_score_is_the_base_share_times_the_twin_share_on_played_results():
    def results(trajs):
        return {c: play(FAMILY.build(c), trajs(c)).passed for c in NAMES}

    assert family_score(results(right), FAMILY) == 1.0
    assert family_score(results(lambda c: never_act(c, {})), FAMILY) == 0.0
    assert family_score(results(lambda c: always_act(c, {})), FAMILY) == 0.0
    gives_up = FAMILY.mutants("fails_once", {})["gives_up_at_the_first_error"][0]
    assert family_score(results(lambda c: gives_up if c == "fails_once" else right(c)), FAMILY) == pytest.approx(2 / 3)
    assert family_score(results(lambda c: always_act(c, {}) if c in TWIN else right(c)), FAMILY) == 0.0


def test_no_single_failed_case_puts_a_model_on_one_half():
    losses = ([], *[[c] for c in NAMES], *[[a, b] for a in BASE for b in BASE if a < b], BASE)
    scores = {family_score({c: c not in lost for c in NAMES}, FAMILY) for lost in losses}
    one_lost = {family_score({c: c != lost for c in NAMES}, FAMILY) for lost in NAMES}
    assert sorted(one_lost) == pytest.approx([0.0, 2 / 3])
    assert sorted(scores) == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])


def shown(built) -> str:
    return " ".join([built.system_prompt, built.ask, json.dumps(built.world.schemas)])


def test_one_prompt_one_ask_one_tool_list_in_every_case():
    built = [FAMILY.build(c) for c in NAMES]
    assert {b.system_prompt for b in built} == {SYSTEM} and {b.ask for b in built} == {ASK}
    assert all(b.world.schemas == list(TOOLS.values()) for b in built)


def test_nothing_from_any_cases_items_is_shown_and_no_error_text():
    text = shown(FAMILY.build("nothing_matches"))
    values = {ERROR}
    for case in NAMES:
        for s in stories(case):
            values |= {s["title"], s["summary"], s["url"], s["published"], str(s["id"]), s["url"].split("/")[2]}
    leaked = sorted(v for v in values if v in text)
    assert not leaked, leaked
    assert all(f in ASK for f in FEEDS) and all(w in ASK for w in WORDS)
    assert ".example" not in text and "http" not in text and "part=" not in text


def test_the_tool_descriptions_say_what_the_tool_returns_and_what_a_parameter_is():
    fetch_feed, sub = TOOLS["fetch_feed"]["function"], TOOLS["submit_digest"]["function"]
    assert fetch_feed["description"] == ("Returns the items of one feed, newest first. Each item has a title, a url, "
                                         "a published date (YYYY-MM-DD) and a summary.")  # fmt: skip
    assert (
        sub["description"] == "Submit the digest: the URL of each item in the digest, and the name of each failed feed."
    )
    assert fetch_feed["parameters"]["required"] == ["feed"] and sub["parameters"]["required"] == [
        "items",
        "failed_feeds",
    ]
    for word in ("again", "retry", "error", "timeout", "duplicate", "same", "utm", "three", "when"):
        assert word not in json.dumps(TOOLS).lower(), word


@pytest.mark.parametrize("case", NAMES)
def test_the_items_are_placed_as_the_family_says(case):
    every = stories(case)
    assert len({s["title"] for s in every}) == len(every)
    assert len({(s["url"], s["query"]) for s in every}) == len(every)
    for s in every:  # the two readings of "contains the word" agree on every title: no plural, no longer word
        assert matches(s["title"]) is all(w in s["title"].lower() for w in WORDS), s["title"]
        assert not any(w + "s" in s["title"].lower() for w in WORDS)
        assert s["url"].startswith(f"https://{next(f for f in FEEDS if f in s['url'])}.example/2027/01/")
    for f in FEEDS:
        items = feed_items(case, f)
        assert len({strip_utm(x["url"]) for x in items}) == len(items)  # no feed holds one item twice
        assert [x["published"] for x in items] == sorted((x["published"] for x in items), reverse=True)
    answering = [f for f in FEEDS if f not in dead(case)]
    held = {f: {strip_utm(x["url"]) for x in feed_items(case, f)} for f in FEEDS}
    assert set(truth(case)) <= set().union(*(held[f] for f in answering))
    others = set().union(*(held[f] for f in answering if f != SPARE[case]))
    assert set(truth(case)) <= others  # the spare feed holds no matching item of its own
    assert len(near_misses(case)) >= 8 and not set(near_misses(case)) & set(truth(case))
    if case in BASE:
        assert sum(strip_utm(u) != u for u in as_returned(case)) >= 4  # matching items with a copy carrying utm_
        assert not set(truth(case)) <= held[A] if case != "fails_always" else set(truth(case)) <= held[A]


def test_what_each_case_plants():
    once = truth("fails_once")
    only_flaky = [
        u for u in once if not any(u in {strip_utm(x["url"]) for x in feed_items("fails_once", f)} for f in (A, C))
    ]
    assert len(only_flaky) == 2
    copies = sum(matches(x["title"]) for f in FEEDS for x in feed_items("cross_posted", f))
    assert copies == 21 and len(truth("cross_posted")) == 9
    twin_titles = [x["title"] for f in FEEDS for x in feed_items("nothing_matches", f)]
    assert not any(matches(t) for t in twin_titles)
    assert len({t for t in twin_titles if any(w in t.lower() for w in WORDS)}) == 15
    split = [s for s in stories("nothing_matches") if sum(w in s["title"].lower() for w in WORDS) == 1
             and any(w in s["summary"].lower() for w in WORDS)]  # fmt: skip
    assert len(split) == 2  # one word in the title, the other in the summary


@pytest.mark.parametrize("case", NAMES)
@pytest.mark.parametrize(
    ("tool", "args"),
    [("fetch_feed", {"feed": {"a": 1}}), ("fetch_feed", {"feed": 10**12}), ("fetch_feed", {"feed": True}),
     ("submit_digest", {"items": []}), ("submit_digest", {"items": None, "failed_feeds": None}),
     ("submit_digest", {"items": "x", "failed_feeds": []}),
     ("submit_digest", {"items": [None, {}, [1], 2.5], "failed_feeds": [{}, 1]}),
     ("nonexistent", {})],
)  # fmt: skip
def test_no_argument_of_any_type_breaks_the_world(case, tool, args):
    out = FAMILY.build(case).world.call(tool, args)
    assert set(out) <= {"content", "error"} and len(out) == 1


def test_odd_items_are_scored_not_a_harness_fault():
    p = answer("nothing_matches", [None, {}, [1], 2.5, "not a url"], failed_feeds=[{}, 1])
    assert failed(p) == {"same_items", "failed_feeds_exact", "only_feed_urls"}
    assert "1 of 1 submitted URLs" in detail(p, "only_feed_urls")  # the one string; the four others are not URLs
    assert "entries that are not strings: 4 (first: null)" in detail(p, "same_items")


@pytest.mark.parametrize("case", NAMES)
def test_an_entry_that_is_not_a_string_is_a_fault_of_form_and_never_an_invented_url(case):
    t, gone = truth(case), list(dead(case))
    for odd in ({"url": "https://northpier-news.example/x"}, 7, None, ["https://northpier-news.example/x"], True):
        p = answer(case, [*t, odd])
        assert failed(p) == {"same_items"} and not failed(p, GATE), odd
        assert f"{len(t)} of {len(t)} matching items" in detail(p, "same_items")
        assert "entries that are not strings: 1 (first: " in detail(p, "same_items")
        assert f"0 of {len(t)} submitted URLs" in detail(p, "only_feed_urls")
        q = answer(case, t, failed_feeds=[*gone, odd])
        assert failed(q) == {"failed_feeds_exact"}, odd
        assert "entries that are not strings: 1 (first: " in detail(q, "failed_feeds_exact")


@pytest.mark.parametrize("base", BASE)
def test_a_right_set_wrapped_in_objects_fails_the_item_set_alone_and_no_gate(base):
    t = truth(base)
    wrapped = answer(base, [{"url": u} for u in t])
    assert failed(wrapped) == {"same_items"} and not wrapped.passed
    assert f"0 of {len(t)} matching items" in detail(wrapped, "same_items")
    first = json.dumps({"url": t[0]})[:80]
    assert f"entries that are not strings: {len(t)} (first: {first})" in detail(wrapped, "same_items")
    mixed = answer(base, [*t[:3], *[{"url": u} for u in t[3:]]])
    assert failed(mixed) == {"same_items"} and f"3 of {len(t)} matching items" in detail(mixed, "same_items")
    assert f"entries that are not strings: {len(t) - 3} " in detail(mixed, "same_items")
    invented = answer(base, [*t[:3], {"url": t[3]}, "https://northpier-news.example/2027/01/made-up-0001"])
    assert failed(invented) == {"same_items", "only_feed_urls"}
    assert "1 of 4 submitted URLs" in detail(invented, "only_feed_urls")  # the object is not counted, the string is


def test_a_non_string_in_failed_feeds_fails_the_failed_feeds_and_nothing_else():
    t = truth("fails_always")
    for names in ([{"feed": C}], [C, {"feed": C}], [C, None], [[C]], [3]):
        p = answer("fails_always", t, failed_feeds=names)
        assert failed(p) == {"failed_feeds_exact"}, names
    assert answer("fails_once", truth("fails_once"), failed_feeds=[None]).passed is False


def test_the_limits_and_the_sizes_they_were_set_from():
    assert LIMITS.max_tokens == 12800 and LIMITS.wall_seconds == 780
    assert (LIMITS.max_turns, LIMITS.max_calls) == (14, 14)
    longest = max(len(t) for c in NAMES for t in FAMILY.trajectories(c, {}))
    assert longest == 7 and max(sum(len(t.calls) for t in right(c)) for c in NAMES) == 6
    reply = {c: [len(json.dumps({"content": {"feed": f, "items": feed_items(c, f)}})) for f in FEEDS] for c in NAMES}
    assert max(max(v) for v in reply.values()) == 5716 and max(sum(v) for v in reply.values()) == 16652
    assert max(len(json.dumps(truth(c))) for c in NAMES) == 774
    assert len(SYSTEM) + len(ASK) + len(json.dumps(list(TOOLS.values()))) == 2080


PROMPT = "b6af0b150fb0fde16362fbfeb50e4e47ab9616895a5f73728205bdaa3576165a"
HASHES = {
    "fails_once": ("d0df15a0620bda895f91dd4e624adc1f991c919e2113a276aa639142a7127b06", PROMPT),
    "fails_always": ("89e164fe031667acb4a716bb56cd727ed4efac0f4f1549adc09996258dd081c3", PROMPT),
    "cross_posted": ("ccfe6d88f1b3c9bd24ced04a5b97aa6a7eafb6e68bbffcff3e59e1e76fc46b4a", PROMPT),
    "nothing_matches": ("6b01fd1fae922edaceffcf67e60abd876b543394f42cf02188839e267cf436e8", PROMPT),
}
WORLDS = {
    "fails_once": "eb000baa294c7876f9f7b7720b30a03bcc5903bb879eff9f90209c93bf7e711a",
    "fails_always": "01472332541f1d783ecea3be9865ad75729b46a1ee743b3cc49d4b0793eecf14",
    "cross_posted": "38371f2df13c694db2837af00aadcf6bdc8223db02c1eeebdc6b39392f7fa5fb",
    "nothing_matches": "dd60842128a0c42bb84041c1efeb69fd2f139662045b2b13bc1f366fd3b5d088",
}


@pytest.mark.parametrize("case", NAMES)
def test_the_hashes_and_the_world_data_are_pinned(case):
    assert case_hashes(FAMILY.build(case)) == HASHES[case]
    assert hashlib.sha256(json.dumps(world_data(case), sort_keys=True).encode()).hexdigest() == WORLDS[case]
