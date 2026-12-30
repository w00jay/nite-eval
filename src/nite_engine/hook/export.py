"""Export a family run's Inspect log into a results database: legacy rows by the legacy code, the rest by `store`.

    python -m nite_engine.hook.export --db PATH LOG [LOG ...]

Each epoch of a log becomes a run of its own (`fam-<created>-<eval id>`, `-e<N>` past the first), so a run holds
each item once under its plain item id. The run and its items get the legacy rows through `ResultsDB`: one
`eval_runs` row, and one `task_results` row per item, `completed` when it answered and `failed` with an `error`
otherwise (`<end>: <detail>` for a model failure and for an item that does not fit,
`harness_fault[:<end>]: <detail>` for a harness fault), with `weighted_score` NULL. The engine's rows hold
every model call (a request that never became a turn included),
every call of every turn (whether it ran, and the result sent back), and the live scoring as seq 1, under the
engine epoch the hook recorded when it scored the items (1 for a log from before the record carried it).

Settings are read from each request as logged. On the native path that is the OpenAI SDK's arguments, with
`cache_prompt` and `chat_template_kwargs` under `extra_body`; on the text path it is the wire body, with them at
the top level. A log already exported is refused before anything is written. The whole log is read and checked
before the first write; a failure while writing leaves the run's `eval_runs.status` at `running`, and a
re-score refuses such a run.

The log is always read from its file, so the launcher's `--db` stores what an export of the file stores. An
item's hashes and limits are the ones its sample's metadata kept when it ran. A log from before they were kept
gets this tree's, only when its system prompt as sent, ask and tools equal this tree's case; otherwise the
export is refused, naming the item, what differs and the commit the log ran at. The run's provenance says
which (`item_hashes`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import TYPE_CHECKING, Any

from inspect_ai.log import EvalLog, read_eval_log

from nite_engine import store
from nite_engine.episode import UNSCORED
from nite_engine.families import registered
from nite_engine.hook import api_store
from nite_engine.hook.task import REFUSAL, STORE_KEY, TRUNCATED, tool_infos
from nite_eval.results_db import ResultsDB

if TYPE_CHECKING:
    from pathlib import Path

    from nite_engine.family import Family

TIMINGS = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "cache_n")
NOT_SETTINGS = ("messages", "tools", "model", "extra_headers", "extra_body", "system")  # system: the api path's


HASHES = {True: "logged: as the item ran",
          False: "stamped at export from this tree; the system prompt, ask and tools as sent were checked equal, the "
                 "limits, user replies and checks are not in the log and were not"}  # fmt: skip


class ExportError(RuntimeError):
    pass


def model_and_path(model: str) -> tuple[str, str]:
    # openai-api: Inspect's own class, which the native path used before `native_path`
    prefixes = (("nite-native/local/", "native"), ("openai-api/local/", "native"), ("nite-text/", "text"),
                ("nite-api/", api_store.PATH))  # fmt: skip
    for prefix, path in prefixes:
        if model.startswith(prefix):
            return model.removeprefix(prefix), path
    return model, "other"


def run_id_of(log: EvalLog, epoch: int) -> str:
    stamp = "".join(ch for ch in log.eval.created[:19] if ch.isdigit() or ch == "T")
    return f"fam-{stamp}-{log.eval.eval_id[:8]}" + ("" if epoch == 1 else f"-e{epoch}")


def commit_of(log: EvalLog) -> str:
    rev = log.eval.revision
    return "unknown" if rev is None else rev.commit + ("+dirty" if getattr(rev, "dirty", False) else "")


def settings_of(request: dict) -> dict:
    return {k: v for k, v in request.items() if k not in NOT_SETTINGS} | (request.get("extra_body") or {})


def _text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


def _turn_row(event: Any, turn: int | None) -> dict:
    resp = (event.call.response if event.call else None) or {}
    usage, timings = resp.get("usage") or {}, resp.get("timings") or {}
    out_usage = event.output.usage if event.output else None
    choice = (resp.get("choices") or [{}])[0]
    stop = event.output.stop_reason if turn is not None else None
    return {
        "turn": turn,
        "text": event.output.message.text if turn is not None else None,
        "n_calls": len(event.output.message.tool_calls or []) if turn is not None else 0,
        "finish_reason": choice.get("finish_reason"),
        "stop_reason": stop,
        "truncated": int(stop in TRUNCATED),
        "error": None if event.error is None else str(event.error),
        "prompt_tokens": usage.get("prompt_tokens", out_usage.input_tokens if out_usage else None),
        "completion_tokens": usage.get("completion_tokens", out_usage.output_tokens if out_usage else None),
    } | {k: timings.get(k) for k in TIMINGS}


def _conversation(messages: list) -> list[dict]:
    """Per assistant turn: its message, the tool results sent back after it, and the user reply released."""
    turns: list[dict] = []
    for m in messages[2:]:
        if m.role == "assistant":
            turns.append({"msg": m, "results": [], "reply": None})
        elif turns and m.role == "tool":
            turns[-1]["results"].append(m.text)
        elif turns and m.role == "user":
            turns[-1]["reply"] = m.text
    return turns


def _shown(sample: Any, events: list, case: Any, path: str) -> list[str]:
    """What the log shows the model was sent that this tree's case would not send: the system prompt as sent (on
    the text path, the end of the system message, after the tool definitions), the ask, the tools. Raises when
    the log shows no request to check against."""
    first = next((e for e in events if e.call is not None and e.call.request), None)
    if first is None:
        raise ExportError(f"{sample.id}: the log has no hashes and no request to check this tree's case against")
    msgs = first.call.request.get("messages") or [{}, {}]
    system, ask = _text(msgs[0].get("content")), _text(msgs[1].get("content")) if len(msgs) > 1 else None
    same_system = system == case.system_prompt if path != "text" else (
        isinstance(system, str) and system.endswith("\n\n" + case.system_prompt.rstrip()))  # fmt: skip
    sent = [t.model_dump() for t in first.tools or []]
    differ = [name for name, same in (("system prompt", same_system), ("ask", ask == case.ask),
                                      ("tools", sent == [t.model_dump() for t in tool_infos(case.world.schemas)]))
              if not same]  # fmt: skip
    return differ


def _item(sample: Any, family: Family, key: dict, wall_seconds: float | None, path: str, commit: str) -> dict:
    """One sample's rows: the item, its live score, its model calls, its tool calls, its legacy result, settings.

    The item and prompt hashes and the limits are the ones the log kept when the item ran. A log written before
    they were kept gets this tree's, and only when what the log shows was sent equals what this tree's case sends;
    otherwise the export is refused, naming the commit the log was run at."""
    condition = sample.metadata.get("condition", "")  # a log from before there were any has none
    case = family.build(sample.metadata["case"], sample.metadata["paramset"], condition)
    logged = "item_hash" in (sample.metadata or {})
    record = sample.store.get(STORE_KEY) if sample.error is None else None
    if record is None:
        record = {"end": "harness_fault", "kind": "harness_fault", "fault": sample.error.message if sample.error
                  else "no record", "result": None, "trace": None, "passed": False}  # fmt: skip
    events = [e for e in sample.events if e.event == "model"]
    done = [e for e in events if e.error is None and e.output is not None and e.output.choices
            and e.output.stop_reason != REFUSAL]  # a refusal is a reply but not a turn  # fmt: skip
    conv = _conversation(sample.messages)
    trace = record["trace"]
    if len(done) != len(conv) or (trace is not None and len(trace["turns"]) != len(conv)):
        raise ExportError(f"{key['task_id']}: {len(done)} completed model calls, {len(conv)} assistant messages")
    turns, calls, k = [], [], 0
    for seq, e in enumerate(events, 1):
        is_turn = e in done
        k += is_turn
        turns.append(
            key
            | {"seq": seq, "reply": conv[k - 1]["reply"] if is_turn else None}
            | _turn_row(e, k if is_turn else None)
        )
    for k, c in enumerate(conv, 1):
        if trace is not None and trace["turns"][k - 1]["text"] != c["msg"].text:
            raise ExportError(f"{key['task_id']} turn {k}: the stored text differs from the logged message")
        ran = [ev for ev in (trace or {}).get("events", []) if ev["kind"] == "call" and ev.get("turn") == k]
        for i, tc in enumerate(c["msg"].tool_calls or []):
            did = i < len(ran) if trace is not None else i < len(c["results"])
            calls.append(key | {
                "turn": k, "call_index": i, "tool": tc.function, "args_json": json.dumps(tc.arguments),
                "parse_error": tc.parse_error, "tool_call_id": tc.id, "ran": int(did),
                "ok": int(ran[i]["ok"]) if did and trace is not None else None,
                "error": ran[i].get("error") if did and trace is not None else None,
                "result_json": c["results"][i] if did and i < len(c["results"]) else None,
            })  # fmt: skip
    first = next((e for e in events if e.call is not None), None)
    req = first.call.request if first else {}
    msgs = req.get("messages") or [{"content": m.text} for m in sample.messages[:2]]
    hosted = path == api_store.PATH  # its request keeps the system prompt apart from the messages
    system, ask = api_store.prompt_of(req) if hosted and req else (_text(msgs[0].get("content")),
                                                                   _text(msgs[1].get("content")))  # fmt: skip
    if logged:
        item_hash, prompt_hash, limits = (sample.metadata[k] for k in ("item_hash", "prompt_hash", "limits"))
    else:
        if differ := _shown(sample, events, case, path):
            raise ExportError(f"{key['task_id']}: the log was sent another {', '.join(differ)} than this tree's "
                              f"case; export it with the tree it ran at, {commit}")  # fmt: skip
        (item_hash, prompt_hash), limits = store.case_hashes(case), dataclasses.asdict(case.limits)
    item = key | {
        "family": family.name, "case_name": case.case, "paramset": case.paramset,
        "condition": condition, "ability": case.ability,
        "twin": int(case.twin), "item_hash": item_hash, "prompt_hash": prompt_hash,
        "system_prompt": system, "ask": ask,
        "tools_json": json.dumps(req["tools"]) if req.get("tools") else None,
        "limits_json": json.dumps(limits | ({"wall_seconds": wall_seconds} if wall_seconds else {})),
        "sample_uuid": sample.uuid,
    }  # fmt: skip
    result = record["result"]
    kind, end = record["kind"], record["end"]
    live_epoch = record.get("engine_epoch", 1) if record.get("trace") is not None else None
    score = key | {
        "end_reason": end, "kind": kind, "passed": None if kind in UNSCORED else int(record["passed"]),
        "gated": int(result["gated"]) if result else None, "outcome_share": result["outcome_share"] if result else None,
        "end_source": "live", "detail": record["fault"], "checks": result["checks"] if result else [],
    }  # fmt: skip
    fault = (record["fault"] or "")[:1000]
    prefix = "harness_fault" if end == "harness_fault" else f"harness_fault:{end}"
    error = None if kind == "answered" else (f"{prefix}: {fault}" if kind == "harness_fault" else
                                             f"{end}: {fault}" if fault else end)  # fmt: skip
    legacy = {
        "final_response": (trace or {}).get("answer", ""), "total_turns": len(conv),
        "total_tool_calls": sum(c["ran"] for c in calls), "total_latency_ms": (sample.working_time or 0) * 1000,
        "reached_max_turns": end == "turn_cap", "error": error,
        "completion_tokens": _sum(turns, "completion_tokens"), "prompt_tokens": _sum(turns, "prompt_tokens"),
        "predicted_ms": _sum(turns, "predicted_ms"), "predicted_n": _sum(turns, "predicted_n"),
        "tools_declared": len(case.world.schemas), "provider": "local",
    }  # fmt: skip
    api = {}
    if hosted:
        api = {"api_turns": api_store.turn_rows(key, events, key["model_name"]), "api_request": req}
        legacy |= {"provider": api_store.PROVIDER, "cost_usd": _sum(api["api_turns"], "cost_usd")}
    settings = [settings_of(e.call.request) for e in events if e.call is not None and e.call.request]
    if any(s != settings[0] for s in settings):
        raise ExportError(f"{key['task_id']}: the request settings differ between calls")
    return {"item": item, "score": score, "turns": turns, "calls": calls, "legacy": legacy, "epoch": live_epoch,
            "settings": settings[0] if settings else {}, "logged": logged} | api  # fmt: skip


def _sum(rows: list[dict], col: str) -> Any:
    vals = [r[col] for r in rows if r[col] is not None]
    return sum(vals) if vals else None


def plan(log: EvalLog, family: Family | None = None) -> list[dict]:
    """Read and check a whole log, writing nothing: one entry per epoch."""
    family = family or next((f for f in registered(dropped=True) if f.name == log.eval.task), None)
    if family is None:
        raise ExportError(f"family {log.eval.task!r} is not registered; pass it")
    model, path = model_and_path(log.eval.model)
    steps = log.plan.steps if log.plan else []
    wall = next((st.params.get("wall_seconds") for st in steps if st.solver == "family_loop"), None)  # --wall-seconds
    runs: dict[int, dict] = {}
    for s in log.samples or []:
        run_id = run_id_of(log, s.epoch)
        run = runs.setdefault(s.epoch, {"run_id": run_id, "model": model, "path": path, "items": []})
        key = {"run_id": run_id, "model_name": model, "task_id": str(s.id)}
        run["items"].append(_item(s, family, key, wall, path, commit_of(log)))
    cases = {c: spec.twin for c, spec in family.cases.items()}
    for epoch, run in runs.items():
        settings = [i["settings"] for i in run["items"] if i["settings"]]
        starts = [str(s.started_at) for s in log.samples or [] if s.epoch == epoch and s.started_at]
        started = min(starts) if starts else log.eval.created  # to the microsecond: `owed` orders runs by it
        run["fam_run"] = {"run_id": run["run_id"], "family": family.name, "model_name": model, "epoch": epoch,
                          "path": path, "started": started, "log_path": log.location,
                          "eval_id": log.eval.eval_id, "cases_json": json.dumps(cases),
                          "settings_json": json.dumps(settings[0]) if settings else None}  # fmt: skip
        run["settings"] = settings[0] if settings else {}
        epochs = {i["epoch"] for i in run["items"] if i["epoch"] is not None}
        if len(epochs) > 1:
            raise ExportError(f"{run['run_id']}: items scored under engine epochs {sorted(epochs)}")
        # With no record at all (every sample errored) no check ran, so no epoch's rule applied: the current one.
        run["live_epoch"] = epochs.pop() if epochs else store.ENGINE_EPOCH
    return [runs[e] for e in sorted(runs)]


def export_log(db_path: str | Path, log: EvalLog | str | Path, family: Family | None = None) -> list[str]:
    """Write a log's runs into the database; returns their run ids. Refuses a log already exported.

    The log is always read from its file, attachments resolved: a log passed in memory (the launcher's `--db`)
    is read again from where it was written, so the two routes store the same rows. In memory, Inspect keeps the
    prompt, ask and tools as attachment references."""
    location = log.location if isinstance(log, EvalLog) else str(log)
    if not location:
        raise ExportError("the log has no file to read; it was never written")
    log = read_eval_log(location, resolve_attachments=True)
    runs = plan(log, family)
    db = ResultsDB(db_path)  # the legacy code makes and migrates the legacy tables
    try:
        have = [r["run_id"] for r in runs if db.get_run_status(r["run_id"]) is not None]
        if have:
            raise ExportError(f"{log.location} is already exported: {', '.join(have)}")
        commit = commit_of(log)
        for r in runs:
            prov = {"harness_commit": commit, "inspect_ai": (log.eval.packages or {}).get("inspect_ai"),
                    "path": r["path"], "log": log.location, "eval_id": log.eval.eval_id,
                    "engine_epoch": r["live_epoch"],
                    "item_hashes": HASHES[all(i["logged"] for i in r["items"])],
                    **{k: v for k, v in (log.eval.metadata or {}).items() if k == "served"}}  # fmt: skip
            db.create_run(r["run_id"], [r["model"]], r["settings"] or None, prov)
            tasks = [(i["item"]["task_id"], "family", "twin" if i["item"]["twin"] else "base") for i in r["items"]]
            db.register_tasks(r["run_id"], [r["model"]], tasks)
            for i in r["items"]:
                db.save_task_result(r["run_id"], r["model"], i["item"]["task_id"], weighted_score=None,  # pyright: ignore[reportArgumentType]
                                    native_tools=r["path"] in ("native", api_store.PATH), **i["legacy"])  # fmt: skip
        conn = store.connect(db_path)
        try:
            for r in runs:
                with conn:
                    store.insert(conn, "fam_runs", r["fam_run"])
                    for i in r["items"]:
                        store.insert(conn, "fam_items", i["item"])
                        for row in i["turns"]:
                            store.insert(conn, "fam_turns", row)
                        for row in i["calls"]:
                            store.insert(conn, "fam_calls", row)
                    if r["path"] == api_store.PATH:
                        cap = (log.eval.model_args or {}).get("max_cost")
                        api_store.write(conn, r["run_id"], r["model"], r["items"], cap)
                store.add_scoring(conn, r["run_id"], "live", commit, [i["score"] for i in r["items"]],
                                  epoch=r["live_epoch"])  # fmt: skip
        finally:
            conn.close()
        for r in runs:
            db.finish_run(r["run_id"], "completed")
    finally:
        db.close()
    return [r["run_id"] for r in runs]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export family runs' Inspect logs into a results database.")
    p.add_argument("--db", required=True)
    p.add_argument("logs", nargs="+")
    a = p.parse_args(argv)
    out, rc = {}, 0
    for path in a.logs:
        try:
            out[path] = export_log(a.db, path)
        except ExportError as e:
            out[path], rc = {"refused": str(e)}, 1
            print(e, file=sys.stderr)
    print(json.dumps(out, indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
