#!/usr/bin/env python3
"""Fit probe for the 3090, with P2's tool-path check inside it.

Per model, on one card, one server at a time:
  1. size and sha256 of every GGUF the command loads (split shards and --ple included),
     and architecture, quant, trained context and template hash from the header;
  2. a cell at the model's own --ctx-size: load time, memory, headroom, /props;
     then P2 (tool path), the reasoning switch, speed at 2k and 30k, and a 90% fill;
  3. a cell at 131,072, and one at 32,768 only if the own size failed.

The swap config is read, never written or copied. Output goes only under
<this worktree>/results/fit/<UTC stamp>/. Run with `uv run --with gguf`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING

import httpx
import yaml

from nite_eval.hermes_parser import extract_tool_calls, format_tool_definitions, format_tool_response
from nite_eval.mock_tools import MockToolEnv
from nite_eval.orchestrator import resolve_max_tokens
from nite_eval.task_loader import load_task

if TYPE_CHECKING:
    from collections.abc import Callable

try:  # only needed for the header step; tests run without it
    import gguf  # pyright: ignore[reportMissingImports]
except ImportError:  # pragma: no cover
    gguf = None

REPO = Path(__file__).resolve().parents[1]
FIT_ROOT = REPO / "results" / "fit"
LOCK_DIR = Path.home() / ".local/state/nite-eval/locks"
MIN_FREE_MIB = 1024
FILL_SHARE = 0.9
P2_CLEAN_SHARE = 0.9
LADDER_BIG = 131072
LADDER_SMALL = 32768
MODEL_CAP_S = 45 * 60
PROBE_CAP_S = 6 * 3600
LOAD_TIMEOUT_S = 15 * 60
REQUEST_CAP_S = 20 * 60
PORT_WAIT_S = 30
SPEED_TOKENS = (2048, 30720)
REASONING_MAX_TOKENS = 4096
MAX_REASONING_CELLS = 6
P2_TASKS = (
    "research_wine_medium_01",
    "planning_finance_hard_01",
    "agentic_brain_easy_01",
    "agentic_finance_hard_01",
    "agentic_wine_medium_01",
)
TEXT_AND_NATIVE = {"gemma4-26b-a4b", "qwen3.6-35b-a3b", "qwen3.8-27b"}
QWEN4 = {"qwen4-35b-a3b", "qwen4-35b-a3b-iq3s"}
TURN2 = TEXT_AND_NATIVE | QWEN4
REASONING_KNOBS = ("enable_thinking", "reasoning_effort", "reasoning_strength")
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
ACTIVE_STATES = {"active", "activating", "reloading", "deactivating"}


class Refused(Exception):  # noqa: N818
    """A command or a path the probe will not use."""


class ProbeStop(Exception):  # noqa: N818
    """Stop the whole probe: a step-0 condition failed or the card did not clear."""


class ModelCut(Exception):  # noqa: N818
    """The model's 45 min or the probe's 6 h ran out."""


# --------------------------------------------------------------------------- pure parts


@dataclass
class Launch:
    argv: list[str]
    own_ctx: int
    binary: str
    gguf_args: list[str]
    has_extra_shards: bool = False


def rewrite_command(cmd: str, port: int, gpu_uuid: str, ctx: int | None = None) -> Launch:
    """Turn a swap-config cmd into an argv on `port`, refusing anything not pinned to `gpu_uuid`.

    Only ${PORT} and, in ladder cells, the --ctx-size value change.
    """
    argv = shlex.split(cmd)
    if not argv or argv[0] != "env":
        raise Refused("command does not start with env")
    envs: dict[str, str] = {}
    i = 1
    while i < len(argv) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[i]):
        key, value = argv[i].split("=", 1)
        if key in envs:
            raise Refused(f"{key} set twice")
        envs[key] = value
        i += 1
    if "CUDA_VISIBLE_DEVICES" not in envs:
        raise Refused("no CUDA_VISIBLE_DEVICES")
    if envs["CUDA_VISIBLE_DEVICES"] != gpu_uuid:
        raise Refused(f"CUDA_VISIBLE_DEVICES is {envs['CUDA_VISIBLE_DEVICES'][:12]}…, not the 3090")
    rest = argv[i:]
    if not rest:
        raise Refused("no binary")
    port_at = [j for j, a in enumerate(rest) if a == "--port"]
    if len(port_at) != 1 or port_at[0] + 1 >= len(rest) or rest[port_at[0] + 1] != "${PORT}":
        raise Refused("expected exactly one --port ${PORT}")
    rest[port_at[0] + 1] = str(port)
    if any("${" in a for a in rest):
        raise Refused("unresolved macro left in command")
    host_at = [j for j, a in enumerate(rest) if a == "--host"]
    if any(rest[j + 1] not in ("127.0.0.1", "localhost") for j in host_at if j + 1 < len(rest)):
        raise Refused("--host is not loopback")
    ctx_at = [j for j, a in enumerate(rest) if a in ("--ctx-size", "-c")]
    if len(ctx_at) != 1 or ctx_at[0] + 1 >= len(rest):
        raise Refused("expected exactly one --ctx-size")
    own_ctx = int(rest[ctx_at[0] + 1])
    if ctx is not None:
        rest[ctx_at[0] + 1] = str(ctx)
    ggufs = [a for a in rest if a.endswith(".gguf")]
    if not ggufs:
        raise Refused("no .gguf in command")
    return Launch(
        ["env", *[f"{k}={v}" for k, v in envs.items()], *rest],
        own_ctx,
        rest[0],
        ggufs,
        any(a in ("--ple", "--shard") for a in rest),
    )


def expand_gguf_files(paths: list[str], allow_missing_shard: bool = False) -> tuple[list[str], list[str]]:
    """Every file the server reads, and any split shard it is allowed to skip.

    Shards are listed from the -0000k-of-0000n name, as llama.cpp does. A missing shard is
    accepted only when the command passes --ple/--shard: the qwen4 fork skips a missing
    backbone split when an extra file holds only the per-layer embedding table
    (llama-model-loader.cpp, "GGUF split ... not found, assuming it only holds the
    per-layer embedding table"). Such a shard is returned in the second list, not dropped.
    """
    out: list[str] = []
    absent: list[str] = []
    for p in paths:
        m = SPLIT_RE.search(p)
        if not m:
            out.append(p)
            continue
        total = int(m.group(2))
        for k in range(1, total + 1):
            shard = p[: m.start()] + f"-{k:05d}-of-{total:05d}.gguf"
            if os.path.exists(shard):
                out.append(shard)
            elif k > 1 and allow_missing_shard:
                absent.append(shard)
            else:
                raise Refused(f"missing shard {shard}")
    for p in out:
        if not os.path.exists(p):
            raise Refused(f"missing file {p}")
    return out, absent


def _json_type_ok(value: object, json_type: str) -> bool:
    match json_type:
        case "string":
            return isinstance(value, str)
        case "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        case "number":
            return isinstance(value, int | float) and not isinstance(value, bool)
        case "boolean":
            return isinstance(value, bool)
        case "array":
            return isinstance(value, list)
        case "object":
            return isinstance(value, dict)
        case "null":
            return value is None
        case _:
            return True


def schema_errors(name: str | None, args: object, tools: list[dict]) -> list[str]:
    """Every required key present, no key outside properties, JSON types match."""
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    if name not in by_name:
        return [f"unknown tool {name!r}"]
    if not isinstance(args, dict):
        return ["arguments are not an object"]
    params = by_name[name].get("parameters") or {}
    props = params.get("properties") or {}
    errs = [f"missing {k}" for k in params.get("required", []) if k not in args]
    for key, value in args.items():
        if key not in props:
            errs.append(f"extra {key}")
            continue
        want = props[key].get("type")
        if want is None:
            continue
        kinds = want if isinstance(want, list) else [want]
        if not any(_json_type_ok(value, k) for k in kinds):
            errs.append(f"type {key}: want {want}, got {type(value).__name__}")
    return errs


def classify_native(msg: dict, tools: list[dict]) -> list[dict]:
    """One record per call on the native path; `clean` is the bar's unit.

    A structured call is clean if its arguments parse as JSON with no repair and pass the
    schema check. A call that arrived as text in `content` was not parsed by the native
    path, so it counts as a call that is not clean.
    """
    calls: list[dict] = []
    for entry in msg.get("tool_calls") or []:
        fn = entry.get("function") or {}
        name = fn.get("name")
        raw = fn.get("arguments")
        rec: dict = {"name": name, "clean": False, "entry": entry}
        if not name:
            rec["problem"] = "no function name"
            calls.append(rec)
            continue
        if isinstance(raw, str):
            try:
                args = json.loads(raw)
            except json.JSONDecodeError as exc:
                rec["problem"] = f"arguments not JSON: {exc}"
                calls.append(rec)
                continue
        else:
            args = raw
        errs = schema_errors(name, args, tools)
        rec.update(arguments=args, schema_errors=errs, clean=not errs)
        if errs:
            rec["problem"] = "; ".join(errs)
        calls.append(rec)
    leaked = extract_tool_calls(msg.get("content") or "", tools)
    for tc in leaked.tool_calls:
        calls.append({"name": tc.name, "clean": False, "problem": "call in content, not in tool_calls"})
    for _ in leaked.errors:
        calls.append({"name": None, "clean": False, "problem": "unparsed call text in content"})
    return calls


def turn2_accepted(status: int, msg: dict | None, finish: str | None, tools: list[dict]) -> tuple[bool, str]:
    """HTTP 200 with either a final answer or a call that parses clean."""
    if status != 200 or msg is None:
        return False, f"HTTP {status}"
    if finish == "length":
        return False, "truncated (finish=length)"
    calls = classify_native(msg, tools)
    if calls:
        bad = [c for c in calls if not c["clean"]]
        return (not bad), ("clean call" if not bad else f"call not clean: {bad[0].get('problem')}")
    if (msg.get("content") or "").strip():
        return True, "final answer"
    return False, "empty reply"


def p2_verdict(model: str, native_clean: list[bool], turn2: list[bool]) -> dict:
    """P2's bar: >=90% of native calls clean, and the second turn accepted.

    qwen4 gets the second-turn check only. The three already native get no
    verdict; their turn 1 is for the sheet.
    """
    n, clean = len(native_clean), sum(native_clean)
    rate = clean / n if n else None
    part1 = n > 0 and clean >= P2_CLEAN_SHARE * n
    part2 = len(turn2) > 0 and all(turn2)
    out = {"native_calls": n, "native_clean": clean, "rate": rate, "turn2": f"{sum(turn2)}/{len(turn2)}"}
    if model in QWEN4:
        out.update(met=part2, rule="turn 2 only (qwen4)")
    elif model in TEXT_AND_NATIVE:
        out.update(met=part1 and part2, rule=">=90% clean and turn 2 accepted")
    else:
        out.update(met=None, rule="already native; turn 1 for the sheet")
    if n < 10:
        out["note"] = f"under 10 calls ({n})"
    return out


def find_reasoning_knobs(template: str) -> dict[str, list]:
    """Reasoning switches the template actually reads, with the values it compares against."""
    knobs: dict[str, list] = {}
    for knob in REASONING_KNOBS:
        if not re.search(rf"\b{knob}\b", template):
            continue
        values: set[str] = set(re.findall(rf"{knob}\s*==\s*['\"]([\w-]+)['\"]", template))
        for m in re.finditer(rf"{knob}\s+in\s+[\[(]([^\])]*)[\])]", template):
            values |= set(re.findall(r"['\"]([\w-]+)['\"]", m.group(1)))
        knobs[knob] = sorted(values) if values else [True, False]
    return knobs


def check_out_dir(out: Path) -> Path:
    """Output must sit under this worktree's results/fit, nowhere else."""
    resolved = out.resolve()
    if resolved != FIT_ROOT and FIT_ROOT not in resolved.parents:
        raise Refused(f"--out {resolved} is not under {FIT_ROOT}")
    return resolved


def read_env_value(env_path: Path, key: str) -> str:
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise Refused(f"{key} not in {env_path}")


# --------------------------------------------------------------------------- host checks


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M:%S} UTC  {msg}", flush=True)


def sh(argv: list[str]) -> tuple[int, str]:
    p = subprocess.run(argv, capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def compute_apps() -> list[tuple[int, str, int]]:
    _, out = sh(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"])
    apps = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            apps.append((int(parts[0]), parts[1], int(parts[2]) if parts[2].isdigit() else -1))
    return apps


def gpu_memory(uuid: str) -> dict:
    _, out = sh(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"]
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[0] == uuid:
            return {"name": parts[1], "used": int(parts[2]), "free": int(parts[3]), "total": int(parts[4])}
    raise ProbeStop(f"GPU {uuid[:12]}… not listed by nvidia-smi")


def port_in_use(port: int) -> bool:
    """True while something listens on the port.

    The test bind sets SO_REUSEADDR. Without it, a stopped server's connections in
    TIME_WAIT (60 s on Linux) failed the bind with nothing listening, which stopped the
    probe at 05:40:05 on 12-22. llama-server binds with SO_REUSEPORT and is not blocked by
    them. A listening socket still fails this bind, and the connect test catches it first.
    """
    with socket.socket() as s:
        s.settimeout(1)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return True
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def port_free_within(port: int, wait_s: float = PORT_WAIT_S) -> bool:
    """Wait up to `wait_s` for the port to free after a server stops."""
    end = time.monotonic() + wait_s
    while port_in_use(port):
        if time.monotonic() >= end:
            return False
        time.sleep(1)
    return True


def step0_reasons(uuid: str, port: int) -> list[str]:
    reasons = []
    for scope in ([], ["--user"]):
        _, state = sh(["systemctl", *scope, "is-active", "llm.service"])
        if state in ACTIVE_STATES:
            reasons.append(f"llm.service {' '.join(scope) or 'system'} is {state}")
    _, state = sh(["systemctl", "--user", "is-active", "nite-eval-nightly.service"])
    if state in ACTIVE_STATES:
        reasons.append(f"nite-eval-nightly.service is {state}")
    _, pids = sh(["pgrep", "-f", "nite_eval[.]orchestrator"])
    if pids:
        reasons.append(f"orchestrator running: {pids.split()}")
    on_card = [a for a in compute_apps() if a[1] == uuid]
    if on_card:
        reasons.append(f"compute app on the 3090: {on_card}")
    if not port_free_within(port):
        reasons.append(f"port {port} in use after {PORT_WAIT_S} s")
    return reasons


def take_lock(uuid: str, wait_s: int = 600):
    path = LOCK_DIR / f"{uuid[:12]}.lock"
    fd = open(path, "a")  # noqa: SIM115 - held for the life of the probe
    end = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd, path
        except BlockingIOError:
            if time.monotonic() > end:
                raise ProbeStop(f"3090 lock {path} not free within {wait_s} s") from None
            time.sleep(5)


def sha256_file(path: str, budget: Budget) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
            budget.check()
    return h.hexdigest()


def read_header(path: str) -> dict:
    if gguf is None:
        return {"error": "gguf package not importable"}
    try:
        reader = gguf.GGUFReader(path)
        fields = reader.fields

        def val(key):
            f = fields.get(key)
            return f.contents() if f is not None else None

        arch = val("general.architecture")
        ftype = val("general.file_type")
        try:
            ftype_name = gguf.LlamaFileType(ftype).name if ftype is not None else None
        except ValueError:
            ftype_name = None
        tmpl = val("tokenizer.chat_template")
        return {
            "architecture": arch,
            "file_type": ftype,
            "file_type_name": ftype_name,
            "trained_ctx": val(f"{arch}.context_length") if arch else None,
            "template_sha256": hashlib.sha256(tmpl.encode()).hexdigest() if tmpl else None,
            "template_len": len(tmpl) if tmpl else 0,
        }
    except Exception as exc:  # noqa: BLE001 - an unreadable header is a recorded result
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


# --------------------------------------------------------------------------- server and requests


@dataclass
class Budget:
    model_deadline: float
    probe_deadline: float

    def remaining(self) -> float:
        return min(self.model_deadline, self.probe_deadline) - time.monotonic()

    def check(self) -> None:
        if self.remaining() <= 0:
            which = "probe 6 h" if self.probe_deadline <= self.model_deadline else "model 45 min"
            raise ModelCut(which)

    def timeout(self, cap: float = REQUEST_CAP_S) -> float:
        self.check()
        return max(1.0, min(cap, self.remaining()))


@dataclass
class Server:
    argv: list[str]
    log_path: Path
    port: int
    proc: subprocess.Popen | None = None

    @property
    def p(self) -> subprocess.Popen:
        assert self.proc is not None, "server not started"
        return self.proc

    _log: IO[bytes] | None = None

    def start(self) -> None:
        self._log = open(self.log_path, "ab")  # noqa: SIM115
        self.proc = subprocess.Popen(
            self.argv, stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
        )
        log(f"server pid {self.proc.pid} started, log {self.log_path.name}")

    def wait_healthy(self, budget: Budget) -> tuple[bool, float, str]:
        t0 = time.monotonic()
        while True:
            if self.p.poll() is not None:
                return False, time.monotonic() - t0, f"exited rc={self.p.returncode}"
            if time.monotonic() - t0 > LOAD_TIMEOUT_S:
                return False, time.monotonic() - t0, f"not healthy in {LOAD_TIMEOUT_S} s"
            budget.check()
            try:
                r = httpx.get(f"http://127.0.0.1:{self.port}/health", timeout=5)
                if r.status_code == 200:
                    return True, time.monotonic() - t0, "ok"
            except httpx.HTTPError:
                pass
            time.sleep(1)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)
            log(f"server pid {self.proc.pid} stopped rc={self.proc.returncode}")
        if self._log:
            self._log.close()
            self._log = None

    def tail(self, n: int = 25) -> list[str]:
        try:
            return self.log_path.read_text(errors="replace").splitlines()[-n:]
        except OSError:
            return []


def wait_card_empty(uuid: str, timeout_s: int = 120) -> None:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if not [a for a in compute_apps() if a[1] == uuid]:
            return
        time.sleep(2)
    raise ProbeStop(f"3090 not empty {timeout_s} s after the server stopped: {compute_apps()}")


def post(client: httpx.Client, path: str, payload: dict, budget: Budget) -> tuple[int, dict | None, float, str]:
    t0 = time.monotonic()
    try:
        r = client.post(path, json=payload, timeout=budget.timeout())
    except httpx.TimeoutException:
        budget.check()
        return 0, None, time.monotonic() - t0, "timeout"
    except httpx.HTTPError as exc:
        return 0, None, time.monotonic() - t0, f"{type(exc).__name__}: {exc}"[:300]
    secs = time.monotonic() - t0
    try:
        body = r.json()
    except ValueError:
        body = None
    err = "" if r.status_code == 200 else (r.text[:300] if r.text else f"HTTP {r.status_code}")
    return r.status_code, body, secs, err


def _choice(body: dict | None) -> tuple[dict | None, str | None]:
    if not body or not body.get("choices"):
        return None, None
    c = body["choices"][0]
    return c.get("message") or {}, c.get("finish_reason")


def _trim(s: str | None, n: int = 4000) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + f"…[+{len(s) - n}]"


# --------------------------------------------------------------------------- steps


@dataclass
class Ctx:
    model: str
    model_cfg: dict
    eval_cfg: dict
    tasks_dir: Path
    budget: Budget
    rec: dict
    save: Callable[[], None]
    corpus: str = ""
    tokens: list[int] = field(default_factory=list)


def chat(client, ctx: Ctx, messages, max_tokens, tools=None, kwargs=None) -> dict:
    payload: dict = {"model": ctx.model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    tk = ctx.model_cfg.get("chat_template_kwargs") if kwargs is None else kwargs
    if tk:
        payload["chat_template_kwargs"] = tk
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    status, body, secs, err = post(client, "/v1/chat/completions", payload, ctx.budget)
    msg, finish = _choice(body)
    usage = (body or {}).get("usage") or {}
    timings = (body or {}).get("timings") or {}
    return {
        "status": status,
        "error": err,
        "seconds": round(secs, 2),
        "finish": finish,
        "msg": msg,
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "decode_tps": timings.get("predicted_per_second"),
    }


def _record(resp: dict) -> dict:
    msg = resp.get("msg") or {}
    out = {k: v for k, v in resp.items() if k != "msg"}
    out["content"] = _trim(msg.get("content"))
    out["reasoning_len"] = len(msg.get("reasoning_content") or "")
    if msg.get("tool_calls"):
        out["tool_calls"] = [
            {
                **e,
                "function": {
                    **(e.get("function") or {}),
                    "arguments": _trim(str((e.get("function") or {}).get("arguments")), 2000),
                },
            }
            for e in msg["tool_calls"]
        ]
    return out


def step_p2(client, ctx: Ctx) -> None:
    model = ctx.model
    native_only = model not in TEXT_AND_NATIVE
    suffix = (ctx.model_cfg.get("system_suffix") or "").strip()
    p2: dict = {"tasks": {}, "native_clean": [], "turn2": []}
    ctx.rec["p2"] = p2
    for task_id in P2_TASKS:
        path = next(ctx.tasks_dir.glob(f"*/{task_id}.yaml"))
        task = load_task(path)
        max_tokens = resolve_max_tokens(task.max_tokens, ctx.model_cfg, ctx.eval_cfg)
        tr: dict = {"max_tokens": max_tokens}
        p2["tasks"][task_id] = tr

        def system(native: bool, task=task) -> str:
            s = (
                task.system_prompt.rstrip()
                if native
                else format_tool_definitions(task.tools) + "\n\n" + task.system_prompt.rstrip()
            )
            return s.rstrip() + "\n\n" + suffix if suffix else s

        if not native_only:
            msgs = [{"role": "system", "content": system(False)}, {"role": "user", "content": task.user_message}]
            r = chat(client, ctx, msgs, max_tokens)
            msg = r.get("msg") or {}
            text = msg.get("content") or ""
            if not text.strip():
                text = msg.get("reasoning_content") or ""
            parsed = extract_tool_calls(text, task.tools)
            tr["text"] = {
                **_record(r),
                "calls": len(parsed.tool_calls),
                "repaired": parsed.repaired,
                "parse_errors": len(parsed.errors),
                "schema_invalid": sum(
                    1 for tc in parsed.tool_calls if schema_errors(tc.name, tc.arguments, task.tools)
                ),
            }
            ctx.save()
            log(f"  P2 {task_id} text: HTTP {r['status']} calls {len(parsed.tool_calls)} repaired {parsed.repaired}")

        msgs = [{"role": "system", "content": system(True)}, {"role": "user", "content": task.user_message}]
        r = chat(client, ctx, msgs, max_tokens, tools=task.tools)
        msg = r.get("msg") or {}
        calls = classify_native(msg, task.tools) if r["status"] == 200 else []
        tr["native"] = {**_record(r), "calls": [{k: v for k, v in c.items() if k != "entry"} for c in calls]}
        p2["native_clean"].extend(c["clean"] for c in calls)
        ctx.save()
        log(f"  P2 {task_id} native: HTTP {r['status']} calls {len(calls)} clean {sum(c['clean'] for c in calls)}")

        if model in TURN2:
            first = next((c for c in calls if "entry" in c and isinstance(c.get("arguments"), dict)), None)
            if first is None:
                tr["turn2"] = {"skipped": "no structured call with object arguments on turn 1"}
                ctx.save()
                continue
            entry = dict(first["entry"])
            entry.setdefault("id", "call_0")
            entry.setdefault("type", "function")
            result = MockToolEnv.from_task_yaml(task.mock_responses).call(first["name"], first["arguments"])
            msgs2 = [
                *msgs,
                {"role": "assistant", "content": msg.get("content") or "", "tool_calls": [entry]},
                {"role": "tool", "content": format_tool_response(first["name"], result), "tool_call_id": entry["id"]},
            ]
            r2 = chat(client, ctx, msgs2, max_tokens, tools=task.tools)
            ok, why = turn2_accepted(r2["status"], r2.get("msg"), r2.get("finish"), task.tools)
            tr["turn2"] = {**_record(r2), "for_call": first["name"], "accepted": ok, "why": why}
            p2["turn2"].append(ok)
            ctx.save()
            log(f"  P2 {task_id} turn 2: HTTP {r2['status']} accepted={ok} ({why})")
    p2["verdict"] = p2_verdict(model, p2["native_clean"], p2["turn2"])
    ctx.save()


def step_reasoning(client, ctx: Ctx, template: str) -> None:
    knobs = find_reasoning_knobs(template)
    cells: list[tuple[str, dict]] = [("default", {})]
    for knob, values in knobs.items():
        cells += [(f"{knob}={v}", {knob: v}) for v in values]
    cells = cells[:MAX_REASONING_CELLS]
    out = {"knobs": knobs, "eval_uses": ctx.model_cfg.get("chat_template_kwargs"), "cells": []}
    ctx.rec["reasoning"] = out
    for label, kw in cells:
        r = chat(client, ctx, [{"role": "user", "content": "What is 17*23?"}], REASONING_MAX_TOKENS, kwargs=kw)
        msg = r.get("msg") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        rtoks = None
        if reasoning:
            st, body, _, _ = post(client, "/tokenize", {"content": reasoning, "add_special": False}, ctx.budget)
            rtoks = len(body.get("tokens", [])) if st == 200 and body else None
        cell = {
            "label": label,
            "status": r["status"],
            "error": r["error"],
            "finish": r["finish"],
            "seconds": r["seconds"],
            "reasoning_tokens": rtoks,
            "content_nonempty": bool(content.strip()),
            "has_391": "391" in content,
            "content": _trim(content, 300),
        }
        cell["works"] = cell["status"] == 200 and cell["content_nonempty"] and cell["has_391"]
        out["cells"].append(cell)
        ctx.save()
        log(f"  reasoning {label}: HTTP {r['status']} reasoning_tokens {rtoks} 391={cell['has_391']}")


def corpus_text() -> str:
    parts = []
    for pattern in ("README.md", "docs/**/*.md", "src/nite_eval/**/*.py", "tasks/**/*.yaml", "tests/*.py"):
        for p in sorted(REPO.glob(pattern)):
            parts.append(p.read_text(errors="replace"))
    return "\n\n".join(parts)


def tokens_for(client, ctx: Ctx, n: int) -> list[int]:
    if not ctx.tokens:
        st, body, _, err = post(client, "/tokenize", {"content": ctx.corpus, "add_special": False}, ctx.budget)
        if st != 200 or not body:
            raise RuntimeError(f"tokenize failed: {st} {err}")
        ctx.tokens = body["tokens"]
    toks = ctx.tokens
    while len(toks) < n:
        toks = toks + ctx.tokens
    return toks[:n]


def completion(client, ctx: Ctx, n_prompt: int, n_predict: int) -> dict:
    toks = tokens_for(client, ctx, n_prompt)
    status, body, secs, err = post(
        client,
        "/completion",
        {"prompt": toks, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": False},
        ctx.budget,
    )
    t = (body or {}).get("timings") or {}
    return {
        "prompt_tokens": n_prompt,
        "status": status,
        "error": err,
        "seconds": round(secs, 2),
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "prompt_tps": t.get("prompt_per_second"),
        "predicted_n": t.get("predicted_n"),
        "decode_tps": t.get("predicted_per_second"),
    }


def guarded(ctx: Ctx, cell: dict, name: str, fn) -> None:
    """Run one step; an unexpected error is recorded on the cell and the next step runs.

    A cap (ModelCut) or a stop (ProbeStop) still propagates.
    """
    try:
        fn()
    except (ModelCut, ProbeStop):
        raise
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        cell.setdefault("step_errors", {})[name] = f"{type(exc).__name__}: {exc}"[:500]
        log(f"  step {name} error: {cell['step_errors'][name]}")
    finally:
        ctx.save()


def run_cell(ctx: Ctx, launch: Launch, cell_ctx: int, uuid: str, port: int, out_dir: Path, full: bool) -> dict:
    reasons = step0_reasons(uuid, port)
    if reasons:
        raise ProbeStop(f"before cell {ctx.model} ctx {cell_ctx}: {reasons}")
    cell: dict = {"ctx": cell_ctx, "argv": launch.argv, "started": dt.datetime.now(dt.UTC).isoformat()}
    ctx.rec["cells"].append(cell)
    server = Server(launch.argv, out_dir / f"{ctx.model}-ctx{cell_ctx}.log", port)
    server.start()
    try:
        ok, load_s, why = server.wait_healthy(ctx.budget)
        cell.update(loaded=ok, load_s=round(load_s, 1), load_result=why)
        if not ok:
            cell.update(passed=False, reason=f"load failed: {why}", log_tail=server.tail())
            log(f"  cell ctx {cell_ctx}: load failed ({why})")
            return cell
        mine = [a for a in compute_apps() if a[0] == server.p.pid]
        cell["gpu_rows"] = [[a[0], a[1][:12] + "…", a[2]] for a in mine]
        if not mine or any(a[1] != uuid for a in mine):
            raise ProbeStop(f"server pid {server.p.pid} not on the 3090 alone: {cell['gpu_rows']}")
        cell["process_mib"] = sum(a[2] for a in mine)
        cell["free_mib_at_load"] = gpu_memory(uuid)["free"]
        try:
            props = httpx.get(f"http://127.0.0.1:{port}/props", timeout=30).json()
            models = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=30).json()
        except (httpx.HTTPError, ValueError) as exc:
            cell.setdefault("step_errors", {})["props"] = str(exc)[:300]
            props, models = {}, {}
        tmpl = props.get("chat_template") or ""
        cell["props"] = {
            "slot_n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
            "total_slots": props.get("total_slots"),
            "build_info": props.get("build_info"),
            "template_sha256": hashlib.sha256(tmpl.encode()).hexdigest() if tmpl else None,
            "model_meta": ((models.get("data") or [{}])[0]).get("meta"),
        }
        ctx.save()
        log(
            f"  cell ctx {cell_ctx}: loaded in {cell['load_s']} s, {cell['process_mib']} MiB, "
            f"{cell['free_mib_at_load']} MiB free, slots {cell['props']['total_slots']} x {cell['props']['slot_n_ctx']}"
        )
        with httpx.Client(base_url=f"http://127.0.0.1:{port}") as client:
            if full:
                guarded(ctx, cell, "p2", lambda: step_p2(client, ctx))
                guarded(ctx, cell, "reasoning", lambda: step_reasoning(client, ctx, tmpl))

                def speed():
                    cell["speed"] = [completion(client, ctx, n, 128) for n in SPEED_TOKENS]
                    log(f"  speed: {[(s['prompt_tokens'], s['prompt_tps'], s['decode_tps']) for s in cell['speed']]}")

                guarded(ctx, cell, "speed", speed)
            n_fill = int(FILL_SHARE * cell_ctx)
            fill = {"status": 0, "error": "fill not run", "predicted_n": 0}

            def do_fill():
                nonlocal fill
                fill = completion(client, ctx, n_fill, 16)

            guarded(ctx, cell, "fill", do_fill)
            cell["fill"] = fill
        cell["free_mib_after_fill"] = gpu_memory(uuid)["free"]
        answered = fill["status"] == 200 and (fill["predicted_n"] or 0) >= 1
        free_ok = min(cell["free_mib_at_load"], cell["free_mib_after_fill"]) >= MIN_FREE_MIB
        ctx_ok = cell["props"]["slot_n_ctx"] == cell_ctx
        cell["passed"] = bool(answered and free_ok)
        cell["reason"] = (
            f"fill {'answered' if answered else 'not answered: ' + (fill['error'] or str(fill['status']))}; "
            f"min free {min(cell['free_mib_at_load'], cell['free_mib_after_fill'])} MiB; "
            f"slot ctx {'equals' if ctx_ok else 'differs from'} the cell"
        )
        log(f"  cell ctx {cell_ctx}: passed={cell['passed']} ({cell['reason']})")
        return cell
    finally:
        server.stop()
        cell["finished"] = dt.datetime.now(dt.UTC).isoformat()
        ctx.save()
        wait_card_empty(uuid)


def probe_model(model, swap_cfg, eval_cfg, models_cfg, uuid, port, out_dir, probe_deadline) -> dict:
    rec: dict = {"model": model, "started": dt.datetime.now(dt.UTC).isoformat(), "status": "running", "cells": []}
    json_path = out_dir / f"{model}.json"

    def save():
        json_path.write_text(json.dumps(rec, indent=1, default=str))

    budget = Budget(time.monotonic() + MODEL_CAP_S, probe_deadline)
    model_cfg = next((m for m in models_cfg if m.get("name") == model), None)
    if model_cfg is None:
        rec["status"] = "refused: not in eval_config models"
        save()
        return rec
    ctx = Ctx(model, model_cfg, eval_cfg, REPO / "tasks", budget, rec, save, corpus=corpus_text())
    try:
        own = rewrite_command(swap_cfg["models"][model]["cmd"], port, uuid)
        files, absent = expand_gguf_files(own.gguf_args, own.has_extra_shards)
        rec["absent_shards"] = absent
        rec["files"] = []
        for f in files:
            real = os.path.realpath(f)
            rec["files"].append({"path": f, "realpath": real, "bytes": os.path.getsize(real)})
            save()
            rec["files"][-1]["sha256"] = sha256_file(real, budget)
            save()
        rec["header"] = read_header(os.path.realpath(files[0]))
        rec["own_ctx"] = own.own_ctx
        save()
        head = rec["header"].get("architecture") or rec["header"].get("error")
        log(f"{model}: {len(files)} files hashed, header {head}")
        first = run_cell(ctx, own, own.own_ctx, uuid, port, out_dir, full=True)
        big = rewrite_command(swap_cfg["models"][model]["cmd"], port, uuid, ctx=LADDER_BIG)
        run_cell(ctx, big, LADDER_BIG, uuid, port, out_dir, full=False)
        if not first.get("passed") and own.own_ctx != LADDER_SMALL:
            small = rewrite_command(swap_cfg["models"][model]["cmd"], port, uuid, ctx=LADDER_SMALL)
            run_cell(ctx, small, LADDER_SMALL, uuid, port, out_dir, full=False)
        rec["status"] = "done"
    except ModelCut as cut:
        rec["status"] = f"cut: {cut} cap"
        log(f"{model}: cut by the {cut} cap")
    except Refused as exc:
        rec["status"] = f"refused: {exc}"
        log(f"{model}: refused: {exc}")
    except ProbeStop as stop:
        rec["status"] = f"stopped: {stop}"
        rec["probe_stop"] = True
        log(f"{model}: probe stop: {stop}")
    except Exception as exc:  # noqa: BLE001 - a model's failure is a recorded result
        rec["status"] = f"error: {type(exc).__name__}: {exc}"[:500]
        log(f"{model}: error: {rec['status']}")
    passed = [c["ctx"] for c in rec["cells"] if c.get("passed")]
    rec["largest_ctx"] = max(passed) if passed else None
    rec["finished"] = dt.datetime.now(dt.UTC).isoformat()
    save()
    return rec


# --------------------------------------------------------------------------- outputs


DB_COLUMNS = (
    "probe_id",
    "model",
    "status",
    "started",
    "finished",
    "own_ctx",
    "largest_ctx",
    "load_s",
    "process_mib",
    "free_mib",
    "total_slots",
    "slot_n_ctx",
    "pp_2k",
    "pp_30k",
    "decode_tps",
    "s_30k_prompt",
    "reasoning_works",
    "p2_met",
    "p2_native_clean",
    "p2_native_calls",
    "p2_turn2",
    "record_json",
)


def sheet_row(rec: dict) -> dict:
    own = next((c for c in rec.get("cells", []) if c["ctx"] == rec.get("own_ctx")), {})
    speed = {s["prompt_tokens"]: s for s in own.get("speed", [])}
    s2k, s30k = speed.get(SPEED_TOKENS[0], {}), speed.get(SPEED_TOKENS[1], {})
    rs = rec.get("reasoning", {}).get("cells", [])
    verdict = rec.get("p2", {}).get("verdict", {})
    return {
        "model": rec["model"],
        "status": rec.get("status"),
        "gib": round(sum(f["bytes"] for f in rec.get("files", [])) / 2**30, 2) if rec.get("files") else None,
        "quant": rec.get("header", {}).get("file_type_name") or rec.get("header", {}).get("file_type"),
        "own_ctx": rec.get("own_ctx"),
        "largest_ctx": rec.get("largest_ctx"),
        "load_s": own.get("load_s"),
        "process_mib": own.get("process_mib"),
        "free_mib": own.get("free_mib_at_load"),
        "total_slots": own.get("props", {}).get("total_slots"),
        "slot_n_ctx": own.get("props", {}).get("slot_n_ctx"),
        "pp_2k": s2k.get("prompt_tps"),
        "pp_30k": s30k.get("prompt_tps"),
        "decode_tps": s2k.get("decode_tps"),
        "s_30k_prompt": round(s30k["prompt_ms"] / 1000, 1) if s30k.get("prompt_ms") else None,
        "reasoning_works": ",".join(c["label"] for c in rs if c.get("works")),
        "p2_met": verdict.get("met"),
        "p2_native_clean": verdict.get("native_clean"),
        "p2_native_calls": verdict.get("native_calls"),
        "p2_turn2": verdict.get("turn2"),
    }


def write_outputs(out_dir: Path, probe_id: str, records: list[dict]) -> None:
    db = sqlite3.connect(out_dir / "fit.db")
    db.execute(f"CREATE TABLE IF NOT EXISTS model_fit ({', '.join(DB_COLUMNS)})")
    db.execute("DELETE FROM model_fit WHERE probe_id = ?", (probe_id,))
    for rec in records:
        row = sheet_row(rec)
        vals = [probe_id, *(row.get(c) for c in DB_COLUMNS[1:-1]), json.dumps(rec, default=str)]
        vals[DB_COLUMNS.index("started")] = rec.get("started")
        vals[DB_COLUMNS.index("finished")] = rec.get("finished")
        db.execute(f"INSERT INTO model_fit VALUES ({', '.join('?' * len(DB_COLUMNS))})", vals)
    db.commit()
    db.close()
    cols = [
        "model",
        "status",
        "gib",
        "quant",
        "own_ctx",
        "largest_ctx",
        "process_mib",
        "free_mib",
        "total_slots",
        "slot_n_ctx",
        "load_s",
        "pp_2k",
        "pp_30k",
        "decode_tps",
        "s_30k_prompt",
        "reasoning_works",
        "p2_met",
        "p2_native_clean",
        "p2_native_calls",
        "p2_turn2",
    ]
    lines = [f"# Fit probe {probe_id}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for rec in records:
        row = sheet_row(rec)
        lines.append("| " + " | ".join("—" if row.get(c) is None else str(row.get(c)) for c in cols) + " |")
    (out_dir / "sheet.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- main


def _on_signal(signum, _frame):
    raise ProbeStop(f"signal {signum}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "fit probe").splitlines()[0])
    ap.add_argument("--swap-config", required=True, type=Path)
    ap.add_argument("--port", type=int, default=9370)
    ap.add_argument("--out", type=Path, default=FIT_ROOT)
    ap.add_argument(
        "--dry-run", action="store_true", help="print every rewritten command and step-0 state; start nothing"
    )
    ap.add_argument("models", nargs="+")
    args = ap.parse_args(argv)

    out_root = check_out_dir(args.out)
    swap_path = args.swap_config.resolve()
    swap_bytes = swap_path.read_bytes()
    swap_cfg = yaml.safe_load(swap_bytes)
    eval_path = REPO / "config" / "eval_config.yaml"
    eval_all = yaml.safe_load(eval_path.read_text())
    uuid = read_env_value(REPO / ".env", "TARGET_GPU_UUID")
    if uuid == read_env_value(REPO / ".env", "JUDGE_GPU_UUID"):
        raise Refused("TARGET_GPU_UUID equals JUDGE_GPU_UUID")
    card = gpu_memory(uuid)
    if "3090" not in card["name"]:
        raise Refused(f"TARGET_GPU_UUID is a {card['name']}, not the 3090")
    for m in args.models:
        if m not in swap_cfg.get("models", {}):
            raise Refused(f"{m} not in {swap_path}")

    if args.dry_run:
        print(f"swap config {swap_path} sha256 {hashlib.sha256(swap_bytes).hexdigest()}")
        print(f"target card {card['name']} {uuid[:12]}… from .env TARGET_GPU_UUID; port {args.port}")
        for m in args.models:
            cmd = swap_cfg["models"][m]["cmd"]
            own = rewrite_command(cmd, args.port, uuid)
            files, absent = expand_gguf_files(own.gguf_args, own.has_extra_shards)
            ladder = [LADDER_BIG] + ([LADDER_SMALL] if own.own_ctx != LADDER_SMALL else [])
            print(f"\n== {m}  own ctx {own.own_ctx}; ladder {ladder} (32768 only if own fails)")
            for c in [None, *ladder]:
                la = rewrite_command(cmd, args.port, uuid, ctx=c)
                cvd = next(a for a in la.argv if a.startswith("CUDA_VISIBLE_DEVICES="))
                checks = (
                    f"CVD==3090 exact: {cvd.split('=', 1)[1] == uuid}; --port {la.argv[la.argv.index('--port') + 1]}"
                )
                print(f"  [{c or own.own_ctx}] {checks}")
                print("    " + shlex.join(la.argv))
            for f in files:
                print(f"  file {f} -> {os.path.realpath(f)} {os.path.getsize(os.path.realpath(f))} bytes")
            for f in absent:
                print(f"  absent shard {f} (allowed: the command passes --ple/--shard)")
        print(f"\nstep 0 now: {step0_reasons(uuid, args.port) or 'all clear'}")
        print(f"output would go to {out_root}/<UTC stamp>/")
        return 0

    signal.signal(signal.SIGTERM, _on_signal)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d-%H%M%S")
    out_dir = out_root / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    probe_deadline = time.monotonic() + PROBE_CAP_S
    log(f"fit probe {stamp} pid {os.getpid()}; out {out_dir}")
    lock_fd, lock_path = take_lock(uuid)
    log(f"lock held: {lock_path}")
    reasons = step0_reasons(uuid, args.port)
    if reasons:
        log(f"REFUSE: {reasons}")
        return 3
    _, head = sh(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    _, dirty = sh(["git", "-C", str(REPO), "status", "--short"])
    meta = {
        "stamp": stamp,
        "pid": os.getpid(),
        "argv": sys.argv,
        "head": head,
        "worktree_status": dirty,
        "swap_config": str(swap_path),
        "swap_config_sha256": hashlib.sha256(swap_bytes).hexdigest(),
        "eval_config_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "card": card,
        "port": args.port,
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1))
    records: list[dict] = []
    rc = 0
    try:
        for m in args.models:
            if time.monotonic() >= probe_deadline:
                records.append({"model": m, "status": "not run: probe 6 h cap", "cells": []})
                continue
            log(f"== {m}")
            rec = probe_model(
                m,
                swap_cfg,
                eval_all.get("evaluation", {}),
                eval_all.get("models", []),
                uuid,
                args.port,
                out_dir,
                probe_deadline,
            )
            records.append(rec)
            write_outputs(out_dir, stamp, records)
            if rec.get("probe_stop"):
                rc = 2
                break
    except ProbeStop as stop:
        log(f"STOP: {stop}")
        rc = 2
    finally:
        done = {r["model"] for r in records}
        records += [{"model": m, "status": "not run", "cells": []} for m in args.models if m not in done]
        write_outputs(out_dir, stamp, records)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
    log(f"PROBE DONE rc={rc}; sheet {out_dir / 'sheet.md'}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
