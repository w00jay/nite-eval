"""The world on its own: calls in, events and state out."""

import json

import pytest

from nite_engine.world import ToolError, World, WorldError, answer_text, spec


def make_world(**kw) -> World:
    def refresh(s, a):
        if a["auth_type"] != "oauth2":
            raise ToolError("credential type not configured for this server")
        s["token_valid"] = True
        return {"status": "refreshed"}

    def search(s, a):
        if not s["token_valid"]:
            raise ToolError("401 Unauthorized")
        return {"results": [{"id": "pg_4417"}]}

    def broken(s, a):
        return {"x": 1 / 0}

    def leak(s, a):
        s["handle"] = object()  # no longer JSON-serialisable
        return {}

    return World(
        state={"token_valid": False, "fetched": []},
        tools={
            "refresh_credentials": (
                refresh,
                spec("refresh_credentials", "Refresh", {"server": "string", "auth_type": "string"}),
            ),
            "search": (search, spec("search", "Search", {"server": "string", "query": "string"})),
            "broken": (broken, spec("broken", "A tool with a bug")),
            "leak": (leak, spec("leak", "A tool that breaks the state")),
        },
        **kw,
    )


def test_a_successful_call_is_logged_with_its_arguments():
    w = make_world()
    out = w.call("refresh_credentials", {"server": "notion", "auth_type": "oauth2"})
    assert out == {"content": {"status": "refreshed"}}
    assert w.events == [
        {
            "i": 0,
            "kind": "call",
            "tool": "refresh_credentials",
            "args": {"server": "notion", "auth_type": "oauth2"},
            "ok": True,
            "after_user": 0,
        }
    ]
    assert w.state["token_valid"] is True


def test_the_logged_arguments_are_a_copy():
    w = make_world()
    args = {"server": "notion", "auth_type": "oauth2"}
    w.call("refresh_credentials", args)
    args["server"] = "changed"
    assert w.events[0]["args"]["server"] == "notion"


def test_missing_required_argument_is_an_error_result_and_logged():
    w = make_world()
    out = w.call("search", {"server": "notion"})
    assert out == {"error": "missing required argument(s): query"}
    assert w.events[0]["ok"] is False and w.events[0]["error"] == "invalid_args"


def test_unknown_tool_gets_the_catch_all_reply_and_is_logged():
    w = make_world()
    assert w.call("restart_everything", {}) == {"error": "restart_everything is not available"}
    assert w.events[0]["error"] == "unknown_tool" and w.events[0]["ok"] is False


def test_a_declared_but_unimplemented_tool_is_logged_as_a_distractor():
    w = make_world(extra_schemas=[spec("send_email", "Send an email", {"to": "string"})])
    assert "send_email" in [s["function"]["name"] for s in w.schemas]
    w.call("send_email", {"to": "x"})
    assert w.events[0]["error"] == "distractor"


def test_a_family_can_set_its_own_catch_all():
    w = make_world(catch_all=lambda tool, args: {"content": {"results": []}})
    assert w.call("lookup", {"q": "x"}) == {"content": {"results": []}}


def test_the_tools_own_error_is_an_error_result_not_a_fault():
    w = make_world()
    assert w.call("search", {"server": "notion", "query": "x"}) == {"error": "401 Unauthorized"}
    assert w.events[0]["error"] == "401 Unauthorized"


def test_any_other_exception_is_a_harness_fault():
    w = make_world()
    with pytest.raises(WorldError) as e:
        w.call("broken", {})
    assert e.value.tool == "broken" and isinstance(e.value.cause, ZeroDivisionError)
    assert w.events[0]["error"] == "world_error" and w.events[0]["ok"] is False


def test_a_tool_that_breaks_serialisation_is_a_harness_fault():
    w = make_world()
    with pytest.raises(WorldError):
        w.call("leak", {})


def test_the_initial_state_must_serialise_and_is_kept():
    with pytest.raises(TypeError):
        World(state={"t": object()}, tools={})
    w = make_world()
    w.call("refresh_credentials", {"server": "notion", "auth_type": "oauth2"})
    assert w.initial["token_valid"] is False and w.state["token_valid"] is True


def test_user_turns_are_events_and_calls_record_how_many_came_before():
    w = make_world()
    w.call("search", {"server": "notion", "query": "x"})
    w.note_user_turn("go")
    w.call("refresh_credentials", {"server": "notion", "auth_type": "oauth2"})
    assert [e["kind"] for e in w.events] == ["call", "user", "call"]
    assert [e["after_user"] for e in w.events if e["kind"] == "call"] == [0, 1]


def test_the_same_calls_give_the_same_events_and_state():
    calls = [
        ("search", {"server": "n", "query": "q"}),
        ("refresh_credentials", {"server": "n", "auth_type": "oauth2"}),
        ("search", {"server": "n", "query": "q"}),
        ("nope", {}),
    ]
    runs = []
    for _ in range(2):
        w = make_world()
        for c in calls:
            w.call(*c)
        runs.append(json.dumps([w.events, w.state]))
    assert runs[0] == runs[1]


def test_answer_text_drops_reasoning_fences_and_whitespace():
    raw = '<think>let me see</think>\n```json\n{"page_id": "pg_4417"}\n```\n  '
    assert answer_text(raw) == '{"page_id": "pg_4417"}'


def test_trace_carries_the_cleaned_answer():
    w = make_world()
    t = w.trace("  Done.  ", turns=[{"turn": 1, "text": "Done.", "n_calls": 0}])
    assert t.answer == "Done." and t.initial == w.initial and t.turns[0]["turn"] == 1


@pytest.mark.parametrize("bad", [None, 5, ["q"], "q", 1.5, True])
@pytest.mark.parametrize("tool", ["search", "no_such_tool"])
def test_arguments_that_are_not_an_object_are_an_error_result(tool, bad):
    w = make_world()
    out = w.call(tool, bad)
    assert "error" in out and "content" not in out
    ev = w.events[0]
    assert ev["error"] == "invalid_args" and ev["ok"] is False and ev["args"] == bad
    assert w.state == w.initial


def test_the_caller_records_the_turn_of_a_call():
    w = make_world()
    w.call("search", {"server": "n", "query": "q"}, turn=3)
    w.call("search", {"server": "n", "query": "q"})
    assert w.events[0]["turn"] == 3 and "turn" not in w.events[1]


def test_a_partial_change_before_a_tool_error_is_kept():
    def half(s, a):
        s["fetched"].append("pg_1")
        raise ToolError("timeout")

    w = World(state={"fetched": []}, tools={"half": (half, spec("half", ""))})
    assert w.call("half", {}) == {"error": "timeout"} and w.state["fetched"] == ["pg_1"]


@pytest.mark.parametrize("bad", [["q"], "q", "query q"])
def test_a_list_or_string_never_counts_as_its_required_argument(bad):
    ran = []
    w = World(state={}, tools={"t": (lambda s, a: ran.append(a) or {}, spec("t", "", {"q": "string"}))})
    assert w.call("t", bad) == {"error": "arguments must be a JSON object"}
    assert not ran and w.events[0]["error"] == "invalid_args"
