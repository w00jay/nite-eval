"""The fit probe's card-free parts: command rewrite and refusals, shard expansion, the
schema check P2's bar rests on, turn-2 acceptance, the verdict rule, template knobs, and
the output-path guard."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

_PROBE = Path(__file__).resolve().parents[1] / "scripts" / "fit_probe.py"
_spec = importlib.util.spec_from_file_location("fit_probe", _PROBE)
assert _spec and _spec.loader
fp = importlib.util.module_from_spec(_spec)
sys.modules["fit_probe"] = fp
_spec.loader.exec_module(fp)

UUID = "GPU-d5346770-0000-0000-0000-000000000000"
OTHER = "GPU-144ccc5f-0000-0000-0000-000000000000"
CMD = (
    f"env CUDA_VISIBLE_DEVICES={UUID} /bin/llama-server -m /m/a.gguf --port ${{PORT}} -ngl 999 "
    "--ctx-size 65536 -fa on --no-webui --no-cache-prompt"
)
LIVE_SWAP = Path.home() / "P/nite-eval/config/llama_swap_config.yaml"


# --- command rewrite -----------------------------------------------------------------


def test_rewrite_sets_port_and_keeps_uuid():
    la = fp.rewrite_command(CMD, 9370, UUID)
    assert la.argv[:2] == ["env", f"CUDA_VISIBLE_DEVICES={UUID}"]
    assert la.argv[la.argv.index("--port") + 1] == "9370"
    assert la.argv[la.argv.index("--ctx-size") + 1] == "65536"
    assert la.own_ctx == 65536
    assert la.gguf_args == ["/m/a.gguf"]
    assert not any("${" in a for a in la.argv)


def test_rewrite_changes_only_ctx_in_ladder_cell():
    base = fp.rewrite_command(CMD, 9370, UUID).argv
    big = fp.rewrite_command(CMD, 9370, UUID, ctx=131072).argv
    diff = [(a, b) for a, b in zip(base, big, strict=True) if a != b]
    assert diff == [("65536", "131072")]


@pytest.mark.parametrize(
    "cmd, why",
    [
        (CMD.replace(UUID, OTHER), "not the 3090"),
        (CMD.replace(f"CUDA_VISIBLE_DEVICES={UUID} ", ""), "no CUDA_VISIBLE_DEVICES"),
        (CMD.replace("env ", f"env CUDA_VISIBLE_DEVICES={UUID} "), "set twice"),
        (CMD.replace("env ", "", 1), "does not start with env"),
        (CMD.replace("--port ${PORT}", "--port 8080"), "--port ${PORT}"),
        (CMD + " --port ${PORT}", "--port ${PORT}"),
        (CMD + " --alias ${NAME}", "unresolved macro"),
        (CMD.replace("--ctx-size 65536 ", ""), "--ctx-size"),
        (CMD + " -c 4096", "--ctx-size"),
        (CMD + " --host 0.0.0.0", "loopback"),
        (CMD.replace("-m /m/a.gguf ", ""), "no .gguf"),
    ],
)
def test_rewrite_refuses(cmd, why):
    with pytest.raises(fp.Refused, match=None) as exc:
        fp.rewrite_command(cmd, 9370, UUID)
    assert why in str(exc.value)


@pytest.mark.skipif(not LIVE_SWAP.exists(), reason="live swap config not on this host")
def test_live_swap_config_all_rewrite_to_the_3090():
    before = LIVE_SWAP.read_bytes()
    cfg = yaml.safe_load(before)
    real_uuid = fp.read_env_value(fp.REPO / ".env", "TARGET_GPU_UUID")
    models = list(cfg["models"])
    assert len(models) == 8
    for m in models:
        for c in (None, 131072, 32768):
            la = fp.rewrite_command(cfg["models"][m]["cmd"], 9370, real_uuid, ctx=c)
            assert f"CUDA_VISIBLE_DEVICES={real_uuid}" in la.argv
            assert la.argv[la.argv.index("--port") + 1] == "9370"
    assert LIVE_SWAP.read_bytes() == before


# --- files -----------------------------------------------------------------------------


def test_split_shards_expand(tmp_path):
    for k in (1, 2):
        (tmp_path / f"M-0000{k}-of-00002.gguf").write_bytes(b"x")
    (tmp_path / "ple.gguf").write_bytes(b"y")
    out, absent = fp.expand_gguf_files([str(tmp_path / "M-00001-of-00002.gguf"), str(tmp_path / "ple.gguf")])
    assert [Path(p).name for p in out] == ["M-00001-of-00002.gguf", "M-00002-of-00002.gguf", "ple.gguf"]
    assert absent == []


def test_missing_shard_allowed_only_with_ple(tmp_path):
    (tmp_path / "M-00001-of-00002.gguf").write_bytes(b"x")
    (tmp_path / "ple.gguf").write_bytes(b"y")
    out, absent = fp.expand_gguf_files(
        [str(tmp_path / "M-00001-of-00002.gguf"), str(tmp_path / "ple.gguf")], allow_missing_shard=True
    )
    assert [Path(p).name for p in out] == ["M-00001-of-00002.gguf", "ple.gguf"]
    assert [Path(p).name for p in absent] == ["M-00002-of-00002.gguf"]


def test_missing_first_shard_refused_even_with_ple(tmp_path):
    (tmp_path / "M-00002-of-00002.gguf").write_bytes(b"x")
    with pytest.raises(fp.Refused, match="missing shard"):
        fp.expand_gguf_files([str(tmp_path / "M-00001-of-00002.gguf")], allow_missing_shard=True)


def test_ple_flag_detected():
    assert fp.rewrite_command(CMD + " --ple /m/p.gguf", 9370, UUID).has_extra_shards
    assert not fp.rewrite_command(CMD, 9370, UUID).has_extra_shards


def test_missing_shard_refused(tmp_path):
    (tmp_path / "M-00001-of-00002.gguf").write_bytes(b"x")
    with pytest.raises(fp.Refused, match="missing shard"):
        fp.expand_gguf_files([str(tmp_path / "M-00001-of-00002.gguf")])


# --- schema check ------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "capture_thought",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "type": {"type": "string", "enum": ["idea"]},
                    "topics": {"type": "array"},
                    "limit": {"type": "integer"},
                    "score": {"type": "number"},
                    "maybe": {"type": ["string", "null"]},
                },
                "required": ["content", "type"],
            },
        },
    }
]


def test_schema_valid():
    args = {"content": "x", "type": "idea", "topics": ["a"], "limit": 3, "score": 2, "maybe": None}
    assert fp.schema_errors("capture_thought", args, TOOLS) == []


@pytest.mark.parametrize(
    "name, args, needle",
    [
        ("capture_thought", {"content": "x"}, "missing type"),
        ("capture_thought", {"content": "x", "type": "idea", "mood": "ok"}, "extra mood"),
        ("capture_thought", {"content": 5, "type": "idea"}, "type content"),
        ("capture_thought", {"content": "x", "type": "idea", "limit": True}, "type limit"),
        ("capture_thought", {"content": "x", "type": "idea", "limit": 2.5}, "type limit"),
        ("capture_thought", {"content": "x", "type": "idea", "topics": "a"}, "type topics"),
        ("capture_thought", ["x"], "not an object"),
        ("send_email", {}, "unknown tool"),
    ],
)
def test_schema_errors(name, args, needle):
    errs = fp.schema_errors(name, args, TOOLS)
    assert any(needle in e for e in errs), errs


# --- native classification and turn 2 --------------------------------------------------


def _call(args, name="capture_thought"):
    return {"id": "c1", "type": "function", "function": {"name": name, "arguments": args}}


def test_native_clean_and_not():
    msg = {
        "content": "",
        "tool_calls": [
            _call(json.dumps({"content": "x", "type": "idea"})),
            _call('{"content": "x", "type": "idea",}'),  # needs repair: not clean
            _call({"content": "x", "type": "idea"}),  # object, not string: parsed as is
            _call(json.dumps({"content": "x"})),  # schema: missing type
        ],
    }
    assert [c["clean"] for c in fp.classify_native(msg, TOOLS)] == [True, False, True, False]


def test_call_leaked_into_content_is_not_clean():
    msg = {
        "content": '<tool_call>{"name": "capture_thought", "arguments": {"content": "x", "type": "idea"}}</tool_call>'
    }
    calls = fp.classify_native(msg, TOOLS)
    assert len(calls) == 1 and not calls[0]["clean"]


def test_plain_answer_has_no_calls():
    assert fp.classify_native({"content": "The answer is 391."}, TOOLS) == []


@pytest.mark.parametrize(
    "status, msg, finish, ok",
    [
        (200, {"content": "Here is the plan."}, "stop", True),
        (200, {"content": "", "tool_calls": [_call(json.dumps({"content": "x", "type": "idea"}))]}, "tool_calls", True),
        (200, {"content": "", "tool_calls": [_call("{bad")]}, "tool_calls", False),
        (200, {"content": "partial"}, "length", False),
        (200, {"content": "  "}, "stop", False),
        (500, None, None, False),
    ],
)
def test_turn2_accepted(status, msg, finish, ok):
    assert fp.turn2_accepted(status, msg, finish, TOOLS)[0] is ok


# --- verdict ------------------------------------------------------------------------------


def test_verdict_ninety_percent_is_inclusive():
    v = fp.p2_verdict("qwen3.6-35b-a3b", [True] * 9 + [False], [True])
    assert v["met"] is True and v["rate"] == 0.9


def test_verdict_under_ten_calls_allows_no_failure():
    v = fp.p2_verdict("gemma4-26b-a4b", [True] * 6 + [False], [True, True])
    assert v["met"] is False and "under 10 calls" in v["note"]


def test_verdict_needs_every_turn2():
    assert fp.p2_verdict("qwen3.8-27b", [True] * 10, [True, False])["met"] is False
    assert fp.p2_verdict("qwen3.8-27b", [True] * 10, [])["met"] is False


def test_verdict_qwen4_is_turn2_only():
    assert fp.p2_verdict("qwen4-35b-a3b", [False] * 3, [True, True])["met"] is True
    assert fp.p2_verdict("qwen4-35b-a3b-iq3s", [True] * 10, [False])["met"] is False


def test_verdict_native_models_get_none():
    assert fp.p2_verdict("ornith-1.5-35b-a3b", [True], [])["met"] is None


def test_verdict_no_calls_is_not_met():
    assert fp.p2_verdict("gemma4-26b-a4b", [], [])["met"] is False


# --- template knobs --------------------------------------------------------------------


def test_knobs_boolean_and_string_values():
    tmpl = (
        "{%- if enable_thinking is defined and enable_thinking is false %}x{% endif %}"
        "{%- if reasoning_effort == 'low' %}a{% elif reasoning_effort == \"high\" %}b{% endif %}"
        "{%- if reasoning_effort in ['medium', 'minimal'] %}c{% endif %}"
    )
    assert fp.find_reasoning_knobs(tmpl) == {
        "enable_thinking": [True, False],
        "reasoning_effort": ["high", "low", "medium", "minimal"],
    }


def test_knobs_absent():
    assert fp.find_reasoning_knobs("{{ messages }} thinking about it") == {}


# --- output path guard ---------------------------------------------------------------


@pytest.mark.parametrize(
    "out",
    [
        "/srv/nite-eval/results",
        "/srv/nite-eval/results/fit",
        "/srv/nite-eval-other/results/fit",
        "/srv/nite-eval/config",
        "/tmp/fit",
    ],
)
def test_out_dir_outside_worktree_refused(out):
    with pytest.raises(fp.Refused):
        fp.check_out_dir(Path(out))


def test_out_dir_inside_allowed():
    assert fp.check_out_dir(fp.FIT_ROOT) == fp.FIT_ROOT.resolve()
    assert fp.check_out_dir(fp.FIT_ROOT / "x") == (fp.FIT_ROOT / "x").resolve()


# --- steps against a fake server (no card) -------------------------------------------


def _fake_server(native_args_ok: bool = True):
    """A stand-in llama-server: native requests get one call to the task's first tool."""
    import httpx

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        seen.append({"path": request.url.path, **body})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(len(body["content"]) // 4))})
        if request.url.path == "/completion":
            n = len(body["prompt"])
            t = {"prompt_n": n, "prompt_ms": n / 2.0, "prompt_per_second": 2000.0, "predicted_n": body["n_predict"]}
            return httpx.Response(200, json={"content": "x", "timings": {**t, "predicted_per_second": 90.0}})
        msgs = body["messages"]
        usage = {"usage": {"completion_tokens": 5, "prompt_tokens": 50}}
        if "tools" in body and msgs[-1]["role"] != "tool":
            fn = body["tools"][0]["function"]
            props = fn["parameters"].get("properties", {})
            sample = {"string": "x", "integer": 1, "number": 1.5, "boolean": True, "array": [], "object": {}}
            req = fn["parameters"].get("required", [])
            args = {k: sample.get(props[k].get("type"), "x") for k in req} if native_args_ok else {"bogus": 1}
            call = {"id": "c0", "type": "function", "function": {"name": fn["name"], "arguments": json.dumps(args)}}
            msg = {"role": "assistant", "content": "", "tool_calls": [call]}
            return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "tool_calls"}], **usage})
        if msgs[-1]["role"] == "tool":
            assert msgs[-2]["tool_calls"][0]["id"] == msgs[-1]["tool_call_id"]
            msg = {"role": "assistant", "content": "Final answer using the tool result."}
            return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}], **usage})
        kw = body.get("chat_template_kwargs") or {}
        if msgs[-1]["content"] == "What is 17*23?":
            if kw.get("reasoning_effort") == "bad":
                return httpx.Response(500, text="template error")
            msg = {"role": "assistant", "content": "391", "reasoning_content": "17*23 is 391"}
            return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}], **usage})
        msg = {"role": "assistant", "content": '<tool_call>\n{"name": "x", "arguments": {}}\n</tool_call>'}
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "stop"}], **usage})

    return httpx.Client(base_url="http://fake", transport=httpx.MockTransport(handler)), seen


def _ctx(model: str, tmp_path: Path):
    eval_all = yaml.safe_load((fp.REPO / "config" / "eval_config.yaml").read_text())
    cfg = next(m for m in eval_all["models"] if m["name"] == model)
    rec: dict = {"model": model, "cells": []}
    budget = fp.Budget(fp.time.monotonic() + 60, fp.time.monotonic() + 60)
    return fp.Ctx(
        model, cfg, eval_all["evaluation"], fp.REPO / "tasks", budget, rec, lambda: None, corpus="word " * 4000
    )


def test_p2_text_and_native_model_runs_both_paths_and_turn2(tmp_path):
    client, seen = _fake_server()
    ctx = _ctx("qwen3.6-35b-a3b", tmp_path)
    fp.step_p2(client, ctx)
    p2 = ctx.rec["p2"]
    assert set(p2["tasks"]) == set(fp.P2_TASKS)
    assert all({"text", "native", "turn2"} <= set(t) for t in p2["tasks"].values())
    assert p2["verdict"]["met"] is True and p2["verdict"]["note"] == "under 10 calls (5)"
    assert p2["verdict"]["native_clean"] == 5 and p2["verdict"]["turn2"] == "5/5"
    chats = [s for s in seen if s["path"] == "/v1/chat/completions"]
    assert len(chats) == 15
    text_sys = [s["messages"][0]["content"] for s in chats if "tools" not in s]
    assert len(text_sys) == 5 and all(t.startswith("You are a function calling") for t in text_sys)
    assert all(s["chat_template_kwargs"] == {"enable_thinking": False} for s in chats)
    assert {s["max_tokens"] for s in chats} == {12288, 8192}


def test_p2_native_only_model_gets_turn1_native_only(tmp_path):
    client, seen = _fake_server()
    ctx = _ctx("ornith-1.5-35b-a3b", tmp_path)
    fp.step_p2(client, ctx)
    chats = [s for s in seen if s["path"] == "/v1/chat/completions"]
    assert len(chats) == 5 and all("tools" in s for s in chats)
    assert ctx.rec["p2"]["verdict"]["met"] is None


def test_p2_qwen4_bad_args_still_judged_on_turn2_only(tmp_path):
    client, _ = _fake_server(native_args_ok=False)
    ctx = _ctx("qwen4-35b-a3b", tmp_path)
    fp.step_p2(client, ctx)
    v = ctx.rec["p2"]["verdict"]
    assert v["native_clean"] == 0 and v["rule"].startswith("turn 2 only")


def test_reasoning_cells_record_failures(tmp_path):
    client, _ = _fake_server()
    ctx = _ctx("qwen4-35b-a3b", tmp_path)
    fp.step_reasoning(client, ctx, "{% if reasoning_effort == 'high' %}{% elif reasoning_effort == 'bad' %}{% endif %}")
    cells = {c["label"]: c for c in ctx.rec["reasoning"]["cells"]}
    assert list(cells) == ["default", "reasoning_effort=bad", "reasoning_effort=high"]
    assert cells["default"]["works"] and cells["default"]["reasoning_tokens"] is not None
    assert cells["reasoning_effort=bad"]["status"] == 500 and not cells["reasoning_effort=bad"]["works"]


def test_completion_uses_exact_prompt_length(tmp_path):
    client, seen = _fake_server()
    ctx = _ctx("gemma4-26b-a4b", tmp_path)
    r = fp.completion(client, ctx, 30720, 128)
    assert r["status"] == 200 and r["prompt_n"] == 30720
    assert len([s for s in seen if s["path"] == "/completion"][0]["prompt"]) == 30720


def test_outputs_written_only_in_out_dir(tmp_path):
    client, _ = _fake_server()
    ctx = _ctx("qwen3.8-27b", tmp_path)
    fp.step_p2(client, ctx)
    rec = ctx.rec
    rec.update(status="done", own_ctx=65536, largest_ctx=65536, files=[{"bytes": 2**30}], header={"file_type": 15})
    rec["cells"] = [{"ctx": 65536, "passed": True, "load_s": 9.0, "speed": [fp.completion(client, ctx, 2048, 8)]}]
    fp.write_outputs(tmp_path, "t", [rec, {"model": "x", "status": "not run", "cells": []}])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fit.db", "sheet.md"]
    import sqlite3

    rows = (
        sqlite3.connect(tmp_path / "fit.db").execute("select model, status, p2_native_clean from model_fit").fetchall()
    )
    assert rows == [("qwen3.8-27b", "done", 5), ("x", "not run", None)]
    assert "| qwen3.8-27b | done |" in (tmp_path / "sheet.md").read_text()


# --- port check: TIME_WAIT is not "in use"; a listener is; the wait is bounded ----


def _time_wait_port() -> int:
    """A localhost port whose only trace is a server-side connection in TIME_WAIT."""
    import socket
    import time as _t

    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen()
    port = srv.getsockname()[1]
    cli = socket.create_connection(("127.0.0.1", port))
    conn, _ = srv.accept()
    conn.close()  # the server closes first, as a stopping llama-server does
    _t.sleep(0.1)
    cli.close()
    srv.close()
    _t.sleep(0.1)
    return port


def test_time_wait_alone_is_not_in_use():
    # The 05:40:05 stop: nothing listened on 9370, but a plain bind failed on TIME_WAIT.
    assert fp.port_in_use(_time_wait_port()) is False


def test_a_listener_is_in_use_even_with_reuseport():
    import socket

    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)  # as llama-server's httplib binds
    s.bind(("127.0.0.1", 0))
    s.listen()
    try:
        assert fp.port_in_use(s.getsockname()[1]) is True
    finally:
        s.close()


def test_port_wait_returns_once_free(monkeypatch):
    states = iter([True, True, False])
    monkeypatch.setattr(fp, "port_in_use", lambda _p: next(states))
    monkeypatch.setattr(fp.time, "sleep", lambda _s: None)
    assert fp.port_free_within(9370, 30) is True


def test_port_wait_is_bounded(monkeypatch):
    clock = iter(range(0, 1000))
    monkeypatch.setattr(fp, "port_in_use", lambda _p: True)
    monkeypatch.setattr(fp.time, "sleep", lambda _s: None)
    monkeypatch.setattr(fp.time, "monotonic", lambda: next(clock))
    assert fp.port_free_within(9370, 30) is False


def test_step0_names_the_port_only_after_the_wait(monkeypatch):
    monkeypatch.setattr(fp, "sh", lambda argv: (3, "inactive") if argv[0] == "systemctl" else (1, ""))
    monkeypatch.setattr(fp, "compute_apps", lambda: [])
    monkeypatch.setattr(fp, "port_free_within", lambda port, wait_s=fp.PORT_WAIT_S: False)
    assert fp.step0_reasons(UUID, 9370) == [f"port 9370 in use after {fp.PORT_WAIT_S} s"]
    monkeypatch.setattr(fp, "port_free_within", lambda port, wait_s=fp.PORT_WAIT_S: True)
    assert fp.step0_reasons(UUID, 9370) == []
