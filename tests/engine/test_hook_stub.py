"""What the hook sends and how it treats a server's errors, against a stub server on 127.0.0.1.

Every request is sent at temperature 0 with the item's own output-token limit, `cache_prompt: false` and the
model's chat-template arguments, once and never retried; `tools` go only on the native path, and on the native
path every tool result names its call. A 500 refusing the model's output ends the item as a model failure; any
other server error is a harness fault, and the next item still runs. The wall time cuts off a request in flight.
The launcher's log holds every turn's raw request and response. The model is loaded once, before any item's
request and outside every item; a model that does not load runs no item. A non-empty `.env` that Inspect would
load is refused before anything is sent or logged, by every door into Inspect; an empty one, or none, is not.
"""

import dataclasses
import json
import os
import threading
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai.log import read_eval_log  # noqa: E402

from nite_engine.families.recover_auth import FAMILY, P1  # noqa: E402
from nite_engine.hook.launch import (  # noqa: E402
    DotenvError,
    default_base_url,
    dotenv_in_reach,
    item_results,
    launch,
    main,
    make_model,
    model_entry,
    request_config,
    run,
)
from nite_engine.hook.task import STORE_KEY  # noqa: E402

from .hook_support import REJECTION, chat, native_script, text_script  # noqa: E402

pytestmark = pytest.mark.usefixtures("dotenv_free_cwd")

CONFIG = Path(__file__).resolve().parents[2] / "config" / "eval_config.yaml"
CASE = "expired_token"
TRAJECTORY = FAMILY.trajectories(CASE, P1)[0]  # search, health, refresh, search, fetch, answer
ENTRY = {"name": "m", "chat_template_kwargs": {"reasoning_effort": "medium"}}
NEXT_CASE = "outage"  # the item after the one that is cut off
CUT_AFTER = 10.0  # the cut item's wall time: its one request must be sent within it, and the test waits it out
MARK = " [the item to cut]"


def go(stub_server, path, tmp_path, **kw):
    model = make_model("m", path, stub_server.base_url, ENTRY)
    return run(FAMILY, model, tmp_path, cases=[CASE], **kw)


@pytest.mark.parametrize("path", ["native", "text"])
def test_every_request_carries_the_house_settings_and_is_sent_once(path, stub, tmp_path):
    s = stub((native_script if path == "native" else text_script)(TRAJECTORY))
    log = go(s, path, tmp_path)
    [row] = item_results(log)
    assert row["end"] == "answered" and row["passed"] is True
    assert len(s.bodies) == len(TRAJECTORY)  # one request per turn: nothing retried
    limit = FAMILY.build(CASE).limits.max_tokens
    for b in s.bodies:
        assert b["temperature"] == 0 and b["max_tokens"] == limit and b["cache_prompt"] is False
        assert b["chat_template_kwargs"] == ENTRY["chat_template_kwargs"]
        assert ("tools" in b) is (path == "native")
    tool_msgs = [m for m in s.bodies[-1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == sum(len(t.calls) for t in TRAJECTORY)
    if path == "native":
        assert {t["function"]["name"] for t in s.bodies[0]["tools"]} == set(FAMILY.build(CASE).world.tools)
        ids = [c["id"] for m in s.bodies[-1]["messages"] if m["role"] == "assistant" for c in m.get("tool_calls", [])]
        assert [m["tool_call_id"] for m in tool_msgs] == ids and len(set(ids)) == len(ids)
    else:
        assert "<tools>" in s.bodies[0]["messages"][0]["content"]
        assert all(m["content"].startswith("<tool_response>") and "tool_call_id" not in m for m in tool_msgs)


@pytest.mark.parametrize("path", ["native", "text"])
def test_a_server_refusing_the_models_output_is_a_model_failure_asked_once(path, stub, tmp_path):
    s = stub([(500, REJECTION)])
    [row] = item_results(go(s, path, tmp_path))
    assert row["end"] == "malformed_output" and row["kind"] == "model_failure" and row["passed"] is False
    assert len(s.bodies) == 1


@pytest.mark.parametrize("path", ["native", "text"])
def test_any_other_server_error_is_a_harness_fault_and_the_next_item_runs(path, stub, tmp_path):
    good = (native_script if path == "native" else text_script)(TRAJECTORY)
    s = stub([(500, {"error": {"code": 500, "message": "slot unavailable"}}), *good])
    rows = sorted(item_results(go(s, path, tmp_path, epochs=2)), key=lambda r: r["epoch"])
    assert [r["kind"] for r in rows] == ["harness_fault", "answered"]
    assert rows[0]["passed"] is None and rows[1]["passed"] is True


def test_the_wall_time_cuts_off_a_request_in_flight_and_the_next_item_runs(stub, tmp_path):
    # No clock is read. The first item's one response is held until the eval has returned, so only its wall time
    # can end it, however slow the host. The second item keeps the case's own wall time, so a slow host does not
    # cut it too: one wall time of a second for both, and a bound on the whole eval, made this test fail under load.
    def builder(case, params):
        built = FAMILY.builder(case, params)
        if case == CASE:  # marked, so the stub knows this item's request whenever it arrives
            built.ask, built.limits = built.ask + MARK, dataclasses.replace(built.limits, wall_seconds=CUT_AFTER)
        return built

    family, release = dataclasses.replace(FAMILY, builder=builder), threading.Event()
    answered = FAMILY.trajectories(NEXT_CASE, P1)[0]
    s = stub(native_script(answered), hold=(lambda body: MARK in json.dumps(body), release))
    try:
        log = run(family, make_model("m", "native", s.base_url, ENTRY), tmp_path, cases=[CASE, NEXT_CASE])
        finished_before_release = s.finished
    finally:
        release.set()
    rows = {r["item_id"]: r for r in item_results(log)}
    cut, after = rows[family.build(CASE).item_id], rows[family.build(NEXT_CASE).item_id]
    assert s.held == 1, f"the first item's request was not sent within its {CUT_AFTER} s: nothing was in flight"
    assert cut["end"] == "time_limit" and cut["kind"] == "model_failure"
    assert after["end"] == "answered" and after["passed"] is True
    assert finished_before_release == len(answered) == len(s.bodies) - 1  # the held response never went out


@pytest.mark.parametrize("path", ["native", "text"])
def test_the_launchers_log_holds_every_turns_raw_request_and_response(path, stub, tmp_path):
    s = stub((native_script if path == "native" else text_script)(TRAJECTORY))
    log = read_eval_log(go(s, path, tmp_path).location, resolve_attachments=True)
    [sample] = log.samples or []
    calls = [e.call for e in sample.events if e.event == "model"]
    assert len(calls) == len(TRAJECTORY) == len(sample.store[STORE_KEY]["trace"]["turns"])
    for c, body in zip(calls, s.bodies, strict=True):
        assert c is not None and c.response is not None and isinstance(c.request, dict)
        sent = c.request["messages"]
        assert isinstance(sent, list) and sent[-1] == body["messages"][-1]


def test_the_house_settings_come_from_the_models_config_entry():
    entry = model_entry("qwen3.8-27b", CONFIG)
    cfg = request_config(entry)
    assert cfg.temperature == 0 and cfg.max_retries == 0
    assert cfg.extra_body == {"cache_prompt": False, "chat_template_kwargs": {"reasoning_effort": "medium"}}
    assert request_config(model_entry("gemma4-26b-a4b", CONFIG)).extra_body == {"cache_prompt": False}
    assert default_base_url(CONFIG).startswith("http://127.0.0.1:") and default_base_url(CONFIG).endswith("/v1")


LOAD = {"role": "user", "content": "Say OK."}


def is_load(body: dict) -> bool:
    return body["messages"] == [LOAD]


def cli(s, tmp_path, *extra):
    return main(["--family", "recover_auth", "--model", "qwen3.8-27b", "--path", "native", "--base-url",
                 s.base_url, "--log-dir", str(tmp_path), "--cases", CASE, "--config", str(CONFIG), *extra])  # fmt: skip


def test_main_loads_the_model_once_before_any_item_and_prints_one_row_per_item(stub, tmp_path, capsys):
    s = stub([(200, chat("OK")), *native_script(TRAJECTORY)])
    assert cli(s, tmp_path) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "success" and out["model"] == "qwen3.8-27b" and out["load_seconds"] >= 0
    assert [(r["item_id"], r["epoch"], r["end"], r["passed"]) for r in out["items"]] == [
        ("recover_auth.expired_token.p1", 1, "answered", True)
    ]
    assert is_load(s.bodies[0]) and s.bodies[0]["max_tokens"] == 4 and s.bodies[0]["model"] == "qwen3.8-27b"
    assert sum(is_load(b) for b in s.bodies) == 1 and len(s.bodies) == 1 + len(TRAJECTORY)
    assert s.bodies[0]["temperature"] == 0 and s.bodies[1]["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    [sample] = read_eval_log(out["log"], resolve_attachments=True).samples or []
    calls = [e.call for e in sample.events if e.event == "model"]
    assert len(calls) == len(TRAJECTORY) == len(sample.store[STORE_KEY]["trace"]["turns"])
    assert not any(c is not None and isinstance(c.request, dict) and c.request.get("messages") == [LOAD] for c in calls)


def test_a_model_that_does_not_load_runs_no_item_and_exits_2(stub, tmp_path, capsys):
    s = stub([(503, {"error": {"code": 503, "message": "loading failed"}})])
    assert cli(s, tmp_path) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "load_failed" and out["items"] == [] and "qwen3.8-27b" in out["error"]
    assert len(s.bodies) == 1 and is_load(s.bodies[0])
    assert not list(tmp_path.glob("*.eval")), "an item ran or a log was written"


def test_a_native_call_whose_arguments_fail_to_parse_gets_an_error_and_the_item_goes_on(stub, tmp_path):
    broken = chat(None, [("search", {})], turn=1)
    broken["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"server": "notion", "query": '
    s = stub([(200, broken), *native_script(TRAJECTORY)[:-1], (200, chat(TRAJECTORY[-1].text, turn=9))])
    log = go(s, "native", tmp_path)
    [row] = item_results(log)
    assert row["end"] == "answered" and row["kind"] == "answered"
    [sample] = log.samples or []
    first = sample.store[STORE_KEY]["trace"]["events"][0]
    assert first["tool"] == "search" and first["args"] is None and first["error"] == "invalid_args"
    sent = [m for m in s.bodies[1]["messages"] if m["role"] == "tool"]
    assert len(sent) == 1 and "arguments must be a JSON object" in sent[0]["content"]


MARKER = "NITE_DOTENV_TEST_MARKER"


@pytest.fixture
def under_a_dotenv(tmp_path, monkeypatch):
    """A working directory with no `.env` of its own under a folder whose `.env` sets MARKER: a fresh clone."""
    (tmp_path / ".env").write_text(f"{MARKER}=loaded\n")
    clone = tmp_path / "clone"
    clone.mkdir()
    monkeypatch.chdir(clone)
    monkeypatch.delenv(MARKER, raising=False)
    yield clone
    os.environ.pop(MARKER, None)  # set by Inspect's own loader, which monkeypatch does not see


def full_script():
    return [(200, chat("OK")), *native_script(TRAJECTORY)]


def test_main_refuses_a_non_empty_dotenv_above_it_and_sends_and_logs_nothing(stub, under_a_dotenv, capsys):
    s, logs = stub(full_script()), under_a_dotenv / "logs"
    assert cli(s, logs) == 3
    printed = capsys.readouterr().out
    out = json.loads(printed)
    assert out["status"] == "dotenv_refused" and out["items"] == []
    assert Path(out["dotenv"]).resolve() == (under_a_dotenv.parent / ".env").resolve()
    assert MARKER not in printed and "loaded" not in printed, "the file's contents were printed"
    assert s.bodies == [] and not logs.exists() and MARKER not in os.environ


def test_every_door_into_inspect_refuses_it_run_and_launch_alike(stub, under_a_dotenv):
    s, logs = stub(full_script()), under_a_dotenv / "logs"
    with pytest.raises(DotenvError):
        run(FAMILY, make_model("m", "native", s.base_url, ENTRY), logs, cases=[CASE])
    with pytest.raises(DotenvError):
        launch(FAMILY, "m", "native", s.base_url, ENTRY, logs, cases=[CASE])
    assert s.bodies == [] and not logs.exists() and MARKER not in os.environ


def test_an_empty_dotenv_in_the_working_directory_is_accepted_and_ends_the_walk(stub, under_a_dotenv, capsys):
    (under_a_dotenv / ".env").write_text("")
    assert dotenv_in_reach() is None
    assert cli(stub(full_script()), under_a_dotenv / "logs") == 0
    assert MARKER not in os.environ


def test_with_no_dotenv_found_at_all_the_run_goes(stub, tmp_path, monkeypatch, capsys):
    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.chdir(bare)
    found = [d / ".env" for d in (bare, *bare.parents) if (d / ".env").exists()]
    if found:
        pytest.skip(f"a .env lies above the test's folder: {found[0]}")
    assert dotenv_in_reach() is None
    assert cli(stub(full_script()), tmp_path / "logs") == 0


def test_allow_dotenv_lets_one_through_on_purpose_and_inspect_then_loads_it(stub, under_a_dotenv, capsys):
    assert cli(stub(full_script()), under_a_dotenv / "logs", "--allow-dotenv") == 0
    assert os.environ.get(MARKER) == "loaded", "Inspect's walk did not reach the folder's .env"
