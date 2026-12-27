"""Shared by the hosted-path tests: a stub of Anthropic's Messages API on 127.0.0.1. No test reaches the real one.

Imported only by test modules that have already skipped themselves when Inspect is not installed.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = "claude-haiku-5-5"
ERRORS = {429: "rate_limit_error", 529: "overloaded_error", 500: "api_error", 400: "invalid_request_error"}
USAGE = {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def reply(turn, k: int, usage: dict | None = None, stop: str | None = None) -> dict:
    """A Messages API reply for one trajectory turn: an empty thinking block, its text, then its calls."""
    content: list[dict] = [{"type": "thinking", "thinking": "", "signature": f"sig{k}"}]
    if turn.text:
        content.append({"type": "text", "text": turn.text})
    for i, (tool, args) in enumerate(turn.calls):
        content.append({"type": "tool_use", "id": f"toolu_{k}_{i}", "name": tool, "input": dict(args)})
    stop = stop or ("max_tokens" if turn.truncated else "tool_use" if turn.calls else "end_turn")
    return {"id": f"msg_{k}", "type": "message", "role": "assistant", "model": MODEL, "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": usage or USAGE}  # fmt: skip


def refusal(k: int = 1) -> dict:
    return {"id": f"msg_{k}", "type": "message", "role": "assistant", "model": MODEL, "content": [],
            "stop_reason": "refusal", "stop_sequence": None, "usage": USAGE | {"output_tokens": 0},
            "stop_details": {"type": "refusal", "category": "cyber", "explanation": "declined"}}  # fmt: skip


def script_of(trajectory, **kw) -> list:
    return [reply(t, k, **kw) for k, t in enumerate(trajectory, 1)]


def _sse(message: dict) -> bytes:
    """The reply as the event stream the API sends when asked to stream."""
    start = dict(message, content=[], stop_reason=None, usage=dict(message["usage"], output_tokens=0))
    events: list[tuple[str, dict]] = [("message_start", {"type": "message_start", "message": start})]
    for i, block in enumerate(message["content"]):
        if block["type"] == "text":
            first, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
        elif block["type"] == "thinking":
            first = {"type": "thinking", "thinking": "", "signature": ""}
            delta = {"type": "signature_delta", "signature": block["signature"]}
        else:
            first = dict(block, input={})
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        events.append(("content_block_start", {"type": "content_block_start", "index": i, "content_block": first}))
        events.append(("content_block_delta", {"type": "content_block_delta", "index": i, "delta": delta}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    end = {"stop_reason": message["stop_reason"], "stop_sequence": None}
    if message.get("stop_details"):
        end["stop_details"] = message["stop_details"]
    out = {"output_tokens": message["usage"]["output_tokens"]}
    events.append(("message_delta", {"type": "message_delta", "delta": end, "usage": out}))
    events.append(("message_stop", {"type": "message_stop"}))
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


class ApiStub:
    """A scripted Messages API. Each entry is a reply (a dict) or a status to fail with; the last one repeats.
    It records every request's body and headers."""

    def __init__(self, script: list) -> None:
        self.script, self.bodies, self.headers = list(script), [], []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append(body)
                stub.headers.append({k.lower(): v for k, v in self.headers.items()})
                entry = stub.script.pop(0) if len(stub.script) > 1 else stub.script[0]
                if isinstance(entry, int):
                    kind = ERRORS[entry]
                    out = json.dumps({"type": "error", "error": {"type": kind, "message": f"stub {kind}"}}).encode()
                    self.send_response(entry)
                    self.send_header("retry-after", "0")
                    self.send_header("Content-Type", "application/json")
                elif body.get("stream"):
                    out = _sse(entry)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                else:
                    out = json.dumps(entry).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
