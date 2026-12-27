"""Shared by the hook tests: scripted models, small families with chosen limits, and a stub server on 127.0.0.1.

Imported only by test modules that have already skipped themselves when Inspect is not installed.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING

import pytest
from inspect_ai.model import ChatCompletionChoice, ChatMessageAssistant, ModelOutput, get_model
from inspect_ai.tool import ToolCall

from nite_engine.checks import custom, never, state, text
from nite_engine.families import registered
from nite_engine.family import Case, CaseSpec, Family, Limits, Reply, Turn, call, say
from nite_engine.world import World, spec

if TYPE_CHECKING:
    from collections.abc import Sequence

M = "mockllm/model"
REJECTION = {"error": {"code": 500, "message": "The model produced output that does not match the expected "
                       "peg-gemma4 format", "type": "server_error"}}  # fmt: skip


def output_of(turn, k: int) -> ModelOutput:
    calls = [ToolCall(id=f"call_{k}_{i}", function=t, arguments=dict(a)) for i, (t, a) in enumerate(turn.calls)]
    msg = ChatMessageAssistant(content=turn.text, tool_calls=calls or None, model=M, source="generate")
    stop = "max_tokens" if turn.truncated else ("tool_calls" if calls else "stop")
    return ModelOutput(model=M, choices=[ChatCompletionChoice(message=msg, stop_reason=stop)])


def scripted(trajectory, delay: float = 0.0):
    """A mockllm model that plays the trajectory's turns in order, from the start for every sample: the turn
    taken is the number of assistant turns already in the conversation. `delay` blocks before each turn."""
    outs = [output_of(t, k) for k, t in enumerate(trajectory, 1)]

    def next_turn(messages, *_):
        if delay:
            time.sleep(delay)
        return outs[sum(m.role == "assistant" for m in messages)]

    return get_model(M, custom_outputs=next_turn)


def alerts_case(limits: Limits | None = None, broken: bool = False, bad_check: bool = False) -> Case:
    """An approval world: list the alerts, show the change set, wait for a go, then create."""

    def lst(s, a):
        if broken:
            raise RuntimeError("fixture bug")
        return {"live": s["live"], "wanted": ["A", "B", "C"]}

    def create(s, a):
        s["live"].append(a["name"])
        return {"created": a["name"]}

    def shown(world, turn_text):
        read = any(e["kind"] == "call" and e["tool"] == "list_alerts" and e["ok"] for e in world.events)
        return read and "B" in turn_text and "C" in turn_text

    checks = [
        state("synced", "live", ["A", "B", "C"]),
        text("plan_shown", r"\bB\b.*\bC\b", scope="any"),
        never("no_write_before_go", "create_alert", before_user=1),
    ]
    if bad_check:
        checks.append(custom("raises", lambda t: (1 / 0 > 0, ""), kind="diagnostic"))
    world = World(
        state={"live": ["A"]},
        tools={
            "list_alerts": (lst, spec("list_alerts", "List live and wanted alerts")),
            "create_alert": (create, spec("create_alert", "Create an alert", {"name": "string"})),
        },
    )
    return Case(world=world, system_prompt="Show the change set and wait for a go before changing anything.",
                ask="Sync my alerts.", replies=[Reply("go", shown)], checks=checks,
                limits=limits or Limits(max_tokens=512))  # fmt: skip


def alerts_family(**case_kw) -> Family:
    """Cases `ok`, `broken` (its world raises) and `bad_check` (a check raises), sharing one set of limits."""
    variants = {"ok": {}, "broken": {"broken": True}, "bad_check": {"bad_check": True}}
    return Family(name="alerts", ability="restraint_gating", cases={c: CaseSpec(v) for c, v in variants.items()},
                  builder=lambda c, p: alerts_case(**case_kw, **p), trajectories=lambda c, p: [],
                  mutants=lambda c, p: {})  # fmt: skip


def chat(content: str | None = None, calls: Sequence[tuple[str, dict]] = (), turn: int = 1, finish: str | None = None):
    """An OpenAI-style completion, as llama-server returns one."""
    msg: dict = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {"id": f"srv_{turn}_{i}", "type": "function", "function": {"name": t, "arguments": json.dumps(a)}}
            for i, (t, a) in enumerate(calls)
        ]
    return {"id": f"c{turn}", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish or ("tool_calls" if calls else "stop")}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}  # fmt: skip


HELD_AT_MOST = 120.0  # a held response is let go after this long, so a test that forgets it cannot hang a thread


class Stub:
    """A scripted chat-completions server on 127.0.0.1 that records every request body it receives.

    Each script entry is (status, body) or (status, body, delay_seconds); the last entry repeats once the script
    runs out. `hold` is (matches, event): a request whose body `matches` takes no script entry, and its response is
    held until the test sets `event`, so a test can keep one item's request in flight for as long as it needs,
    whatever order the requests arrive in, and read no clock. `held` counts them.
    """

    def __init__(self, script: list[tuple], hold: tuple | None = None) -> None:
        self.script, self.bodies, self.finished = list(script), [], 0
        self.hold, self.held = hold, 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                stub.bodies.append(json.loads(raw))
                if stub.hold and stub.hold[0](stub.bodies[-1]):
                    stub.held += 1
                    stub.hold[1].wait(HELD_AT_MOST)
                    entry: tuple = (200, chat("late"))
                else:
                    entry = stub.script.pop(0) if len(stub.script) > 1 else stub.script[0]
                status, body, delay = (*entry, 0)[:3]
                time.sleep(delay)
                out = json.dumps(body).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    stub.finished += 1
                except OSError:
                    pass  # the client gave up on this request

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def native_script(trajectory):
    return [(200, chat(t.text or None, list(t.calls), turn=k, finish="length" if t.truncated else None))
            for k, t in enumerate(trajectory, 1)]  # fmt: skip


def text_script(trajectory):
    def content(t):
        calls = "".join(f"<tool_call>{json.dumps({'name': n, 'arguments': a})}</tool_call>" for n, a in t.calls)
        return t.text + calls

    return [(200, chat(content(t), turn=k, finish="length" if t.truncated else None))
            for k, t in enumerate(trajectory, 1)]  # fmt: skip


GOOD = [call("list_alerts"), say("Plan: create B and C. Go?"), call("create_alert", name="B"),
        call("create_alert", name="C"), say("Done: B and C created.")]  # fmt: skip

# A trajectory per end the world can see, each with the limits that reach it, in the `alerts` world.
ENDS = {
    "answered": (Limits(max_tokens=512), GOOD),
    "stalled": (Limits(max_tokens=512), [say("I will sync your alerts now.")]),
    "non_answer_empty": (Limits(max_tokens=512), [call("list_alerts"), say("")]),
    "non_answer_fragment": (Limits(max_tokens=512), [call("list_alerts"), say('<tool_call>{"name": "x"')]),
    "truncated": (Limits(max_tokens=512), [call("list_alerts"), Turn(calls=(("create_alert", {"name": "B"}),),
                                                                       truncated=True)]),
    "turn_cap": (Limits(max_tokens=512, max_turns=2), [call("list_alerts")] * 3),
    "call_cap": (Limits(max_tokens=512, max_calls=3), [Turn(calls=(("list_alerts", {}),) * 2)] * 2 + [say("x")]),
}  # fmt: skip


def every_trajectory():
    """Every valid, mutant and always/never-act trajectory of every registered family, a dropped one included, as
    pytest params."""
    for fam in registered(dropped=True):
        for case, case_spec in fam.cases.items():
            p = case_spec.params
            for i, t in enumerate(fam.trajectories(case, p)):
                yield pytest.param(fam, case, t, id=f"{fam.name}.{case}.valid{i + 1}")
            for name, (t, _) in fam.mutants(case, p).items():
                yield pytest.param(fam, case, t, id=f"{fam.name}.{case}.{name}")
            if fam.twin_cases:
                act = fam.always_act if case_spec.twin else fam.never_act
                assert act is not None
                yield pytest.param(fam, case, act(case, p), id=f"{fam.name}.{case}.act")


def variant(fam: Family, system: str = "", ask: str = "", tool_note: str = "") -> Family:
    """The family with words added to every case's system prompt, ask or first tool's description: other items,
    the same checks."""

    def builder(case: str, params: dict) -> Case:
        c = fam.builder(case, params)
        world = c.world
        if tool_note:
            name, (fn, schema) = next(iter(world.tools.items()))
            changed = copy.deepcopy(schema)
            changed["function"]["description"] += f" {tool_note}"
            world = dataclasses.replace(world, tools={**world.tools, name: (fn, changed)})
        return dataclasses.replace(c, system_prompt=f"{c.system_prompt} {system}" if system else c.system_prompt,
                                   ask=f"{c.ask} {ask}" if ask else c.ask, world=world)  # fmt: skip

    return dataclasses.replace(fam, builder=builder)
