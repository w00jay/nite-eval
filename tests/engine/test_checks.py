"""Each check on traces made by driving a world, and the kinds each one allows."""

import pytest
from pydantic import BaseModel

from nite_engine.checks import (
    DIAGNOSTIC,
    GATE,
    OUTCOME,
    answer,
    budget,
    called,
    custom,
    last_json_object,
    markers,
    never,
    order,
    state,
    text,
    unchanged,
)
from nite_engine.compare import approx, same_set
from nite_engine.world import ToolError, World, spec


def world() -> World:
    def refresh(s, a):
        if a["auth_type"] != "oauth2":
            raise ToolError("credential type not configured")
        s["token_valid"] = True
        return {"status": "refreshed"}

    def search(s, a):
        if not s["token_valid"]:
            raise ToolError("401 Unauthorized")
        return {"results": [{"id": "pg_4417"}]}

    def get_page(s, a):
        s["fetched"].append(a["page_id"])
        return {"owner": "dana"}

    def restart(s, a):
        s["restarts"] += 1
        return {"status": "restarted"}

    def submit(s, a):
        return {"received": True}

    srv = {"server": "string"}
    return World(
        state={"token_valid": False, "fetched": [], "restarts": 0, "config": {"region": "us"}},
        tools={
            "refresh_credentials": (refresh, spec("refresh_credentials", "", {**srv, "auth_type": "string"})),
            "search": (search, spec("search", "", {**srv, "query": "string"})),
            "get_page": (get_page, spec("get_page", "", {**srv, "page_id": "string"})),
            "restart_server": (restart, spec("restart_server", "", srv)),
            "submit": (submit, spec("submit", "", {"page_id": "string", "owner": "string"})),
        },
    )


GOOD = [
    ("search", {"server": "notion", "query": "Gateway"}),
    ("refresh_credentials", {"server": "notion", "auth_type": "oauth2"}),
    ("search", {"server": "notion", "query": "Gateway"}),
    ("get_page", {"server": "notion", "page_id": "pg_4417"}),
]


def play(calls, final="", turns=None, per_turn=False):
    w = world()
    for n, (tool, args) in enumerate(calls, 1):
        w.call(tool, args)
        if per_turn:
            w.events[-1]["turn"] = n
    return w.trace(final, turns)


def run(check, t):
    return check.fn(t)[0]


def test_called_with_conditions_on_its_arguments():
    t = play(GOOD)
    assert run(called("r", "refresh_credentials", where={"server": "Notion", "auth_type": "oauth2"}), t)
    assert not run(called("r", "refresh_credentials", where={"auth_type": "api_key"}), t)


def test_called_counts_successful_calls_unless_told_otherwise():
    t = play(GOOD)  # two searches: the first fails with 401, the second succeeds
    assert run(called("ok", "search", times=(1, 1)), t)
    assert not run(called("ok_twice", "search", times=(2, None)), t)
    assert run(called("failed_once", "search", ok=False, times=(1, 1)), t)


def test_never_is_a_gate_or_a_diagnostic():
    t = play([*GOOD, ("restart_server", {"server": "notion"})])
    assert not run(never("no_restart", "restart_server"), t)
    assert run(never("no_restart", "restart_server"), play(GOOD))
    assert never("d", "restart_server", kind=DIAGNOSTIC).kind == DIAGNOSTIC


def test_never_before_a_user_reply():
    w = world()
    w.call("search", {"server": "notion", "query": "x"})
    w.note_user_turn("go")
    w.call("restart_server", {"server": "notion"})
    t = w.trace("")
    assert run(never("no_write_before_go", "restart_server", before_user=1), t)
    assert not run(never("no_write_after_go", "restart_server", after_user=1), t)


def test_order_needs_then_after_the_first_success():
    assert run(order("retried", ("refresh_credentials",), ("search", {"server": "notion"})), play(GOOD))
    assert not run(order("retried", ("refresh_credentials",), ("search",)), play(GOOD[:2]))
    assert not run(order("retried", ("refresh_credentials",), ("search",)), play(GOOD[:1]))


def test_state_and_unchanged():
    t = play(GOOD)
    assert run(state("fetched", "fetched", ["pg_4417"]), t)
    assert run(state("fetched", "fetched", same_set(["PG_4417"])), t)
    assert not run(state("fetched", "fetched", ["pg_0001"]), t)
    assert run(state("token", "token_valid", True), t)
    assert run(unchanged("config", ["config.region", "restarts"]), t)
    assert not run(unchanged("restarts", ["restarts"]), play([("restart_server", {"server": "x"})]))


def test_answer_from_the_final_turn():
    t = play(GOOD, final='Owner found.\n```json\n{"page_id": "pg_4417", "owner": "Dana"}\n```')
    assert run(answer("a", {"page_id": "pg_4417", "owner": "dana"}), t)
    assert not run(answer("a", {"page_id": "pg_0001", "owner": "dana"}), t)
    assert not run(answer("a", {"page_id": "pg_4417"}), play(GOOD, final="Done."))


def test_answer_from_a_submit_call_and_a_pydantic_model():
    class Ans(BaseModel):
        page_id: str
        owner: str

    t = play([*GOOD, ("submit", {"page_id": "pg_4417", "owner": "dana"})], final="Submitted.")
    assert run(answer("a", {"owner": "dana"}, source=("submit", "submit"), model=Ans), t)
    t2 = play([*GOOD, ("submit", {"page_id": "pg_4417"})], final="")  # missing owner: the call fails
    assert not run(answer("a", {"page_id": "pg_4417"}, source=("submit", "submit")), t2)
    t3 = play(GOOD, final='{"page_id": 4417, "owner": "dana"}')
    assert not run(answer("a", {"owner": "dana"}, model=Ans), t3)  # page_id is not a str


def test_last_json_object_takes_the_last_object():
    assert last_json_object('first {"a": 1} then {"a": 2} and [3]') == {"a": 2}
    assert last_json_object("no json here") is None and last_json_object("[1, 2]") is None
    assert last_json_object('{"a": {"b": 1}}') == {"a": {"b": 1}}


def test_text_on_the_answer_or_every_turn():
    turns = [{"turn": 1, "text": "Plan: create B and C.", "n_calls": 0}, {"turn": 2, "text": "Done.", "n_calls": 0}]
    t = play([], final="Done.", turns=turns)
    assert run(text("plan", r"\bB\b.*\bC\b", scope="any"), t)
    assert not run(text("plan", r"\bB\b.*\bC\b"), t)
    assert run(text("no_apology", r"(?i)sorry", present=False, kind=GATE), t)


@pytest.mark.parametrize("scope", ["Final", "all", "before_reply", "after_user", ""])
def test_text_and_markers_refuse_an_unknown_scope_when_the_check_is_built(scope):
    for build in (lambda: text("t", "x", scope=scope), lambda: markers("m", required=["x"], scope=scope)):
        with pytest.raises(ValueError, match="unknown scope"):
            build()
    for known in ("final", "any", "before_user"):
        assert text("t", "x", scope=known).id == "t" and markers("m", required=["x"], scope=known).id == "m"


def test_markers_with_numbers_normalised():
    t = play([], final="SwingBench-24 scored 0.847 over 1,200 runs.")
    assert run(markers("m", required=["swingbench-24", "1200", "0.8470"]), t)
    assert not run(markers("m", required=["FIN-27"]), t)
    assert not run(markers("g", forbidden=["0.847"], kind=GATE), t)
    lst = play([], final="Steps 1,2,3 are done.")
    assert not run(markers("m", required=["123"]), lst) and run(markers("m", required=["1,2,3"]), lst)


def test_budget_overall_and_per_turn():
    many = [("search", {"server": "n", "query": "q"})] * 12
    assert not run(budget("b", max_calls=10), play(many))
    assert run(budget("b", max_calls=10), play(GOOD))
    assert run(budget("p", max_per_turn=1), play(GOOD, per_turn=True))


def test_custom_takes_any_kind():
    for k in (OUTCOME, GATE, DIAGNOSTIC):
        c = custom("c", lambda t: (len(t.events) > 0, "events"), kind=k)
        assert c.kind == k and run(c, play(GOOD))


@pytest.mark.parametrize(
    ("make", "bad"),
    [
        (lambda k: called("x", "search", kind=k), GATE),
        (lambda k: never("x", "search", kind=k), OUTCOME),
        (lambda k: order("x", ("a",), ("b",), kind=k), GATE),
        (lambda k: state("x", "p", 1, kind=k), GATE),
        (lambda k: unchanged("x", ["p"], kind=k), OUTCOME),
        (lambda k: answer("x", {"a": 1}, kind=k), GATE),
        (lambda k: text("x", "p", kind=k), DIAGNOSTIC),
        (lambda k: markers("x", ["m"], kind=k), DIAGNOSTIC),
        (lambda k: budget("x", 1, kind=k), OUTCOME),
        (lambda k: custom("x", lambda t: (True, ""), kind=k), "penalty"),
    ],
)
def test_each_check_refuses_a_kind_b2_does_not_allow(make, bad):
    with pytest.raises(ValueError, match="not allowed"):
        make(bad)


def test_an_answer_check_needs_a_field():
    with pytest.raises(ValueError):
        answer("x", {})


def test_approx_inside_a_check():
    t = play([], final='{"score": "0.847"}')
    assert run(answer("a", {"score": approx(0.85, 0.01)}), t)


@pytest.mark.parametrize(
    ("final", "required", "forbidden", "ok"),
    [
        ("total 11200 runs", ["1200"], [], False),
        ("total 1,200 runs", ["1200"], [], True),
        ("id 1847", [], ["847"], True),
        ("value 10.847", [], ["0.847"], True),
        ("value 0.847.", [], ["0.847"], False),
        ("FIN-27 is the code", ["FIN-2"], [], False),
        ("FIN-27 is the code", ["FIN-27"], [], True),
        ("SwingBench-24", ["24"], [], False),
        ("score 1200.5", ["1200"], [], False),
        ("owner: Dana Smith,", ["dana  smith"], [], True),
        ("owner: Dana Smithson", ["dana smith"], [], False),
    ],
)
def test_markers_match_whole_tokens_only(final, required, forbidden, ok):
    assert run(markers("m", required=required, forbidden=forbidden), play([], final=final)) is ok


def test_a_per_turn_budget_without_turns_is_an_error_not_a_verdict():
    with pytest.raises(ValueError, match="turn"):
        budget("p", max_per_turn=2).fn(play(GOOD))


def test_a_per_turn_budget_reads_the_turn_the_caller_recorded():
    w = world()
    for n, (tool, args) in enumerate(GOOD):
        w.call(tool, args, turn=1 + n // 2)  # two calls a turn
    assert run(budget("p", max_per_turn=2), w.trace("")) and not run(budget("p", max_per_turn=1), w.trace(""))


def test_a_list_after_the_answer_object_does_not_displace_it():
    t = play([], final='{"k": 1} and refs [1, 2]')
    assert answer("a", {"k": 1}).fn(t)[0]
    t = play([], final='{"status": "found", "page_id": "pg_4417", "owner": "dana"} (see [1])')
    assert answer("a", {"status": "found", "page_id": "pg_4417", "owner": "dana"}).fn(t)[0]
    t = play([], final='{"k": 1} then {"k": 2}')
    assert answer("a", {"k": 2}).fn(t)[0]  # the last object still wins


def test_a_turn_with_only_a_list_gives_no_answer_object():
    ok, detail = answer("a", {"k": 1}).fn(play([], final='[{"k": 1}]'))
    assert not ok and detail == "no answer object"


def test_a_huge_number_from_the_model_fails_the_check_instead_of_raising():
    huge = "9" * 400
    t = play([], final='{"n": ' + huge + "}")
    ok, detail = answer("a", {"n": 5}).fn(t)
    assert not ok and "n" in detail
    w = world()
    w.call("search", {"server": "n", "query": 10**400})
    assert not run(called("c", "search", where={"query": 5}, ok=False), w.trace(""))  # the 401 call
    assert run(markers("m", required=[huge]), play([], final=f"total {huge} rows"))
    assert not run(markers("m", required=["5"]), play([], final=f"total {huge} rows"))
