"""A family as an Inspect task: one sample per case, each run through the same `Episode` as `play()`.

The loop asks the model for one turn at a time, hands the turn to the episode, and sends back what the episode
returns: a result per call that ran, each with its call's id, or a released user reply. So the end rule is the
episode's: replaying an item's stored turns through `play()` gives the same end for every end the world can
see. Four ends come from outside the world, and cannot be reproduced by replaying turns, so a re-score has to
carry them from the record:

- the case's wall time, cut through a request in flight: `time_limit`, a model failure;
- the server refusing the model's output (llama-server's 500 naming the format the output did not match):
  `malformed_output`, a model failure;
- a hosted model's provider marking its reply as a refusal: `refused`, a model failure. No turn is taken, and the
  refusing reply is kept in the log as a request that did not become one;
- the server refusing a request because its prompt is larger than the model's context (llama-server's 400 of
  type `exceed_context_size_error`): `does_not_fit`, with no verdict, in no count;
- a `WorldError` or `CheckError`: a harness fault, recorded with its kind and excluded from scoring.

Any other error is left to Inspect as a sample error. The launcher runs with errors not failing the run, so the
other samples finish, and `launch.item_results()` reports the sample as a harness fault, excluded.
"""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING

from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageTool, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import solver
from inspect_ai.tool import ToolInfo, ToolParams
from inspect_ai.util import LimitExceededError, time_limit

from nite_engine import store
from nite_engine.checks import evaluate
from nite_engine.episode import DOES_NOT_FIT, UNSCORED, Episode, kind_of
from nite_engine.world import HarnessError

if TYPE_CHECKING:
    from inspect_ai.solver import Generate, TaskState

    from nite_engine.family import Family

STORE_KEY = "nite_engine"
TRUNCATED = ("max_tokens", "model_length")
REJECTIONS = ("model produced output that does not match",)
REFUSAL = "content_filter"  # Inspect's stop reason for a reply the model's provider marks as a refusal
TOO_LONG = "exceed_context_size_error"  # llama-server's error type for a prompt at or over the slot's context


def tool_infos(schemas: list[dict]) -> list[ToolInfo]:
    return [
        ToolInfo(
            name=s["function"]["name"],
            description=s["function"]["description"],
            parameters=ToolParams.model_validate(s["function"]["parameters"]),
        )
        for s in schemas
    ]


def does_not_fit(e: BaseException) -> str | None:
    """The server's words when the error is its refusal of a prompt larger than the context, else None: a 400
    whose error object has the type `exceed_context_size_error`. The type is read from the body (the OpenAI client
    keeps the error object as `body`; the text path keeps the body's text), never looked for in the message."""
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    body = getattr(e, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    error = body.get("error", body) if isinstance(body, dict) else None
    if status != 400 or not isinstance(error, dict) or error.get("type") != TOO_LONG:
        return None
    return f"{TOO_LONG}: {error.get('message') or 'no message'}"


def rejection(exc: BaseException) -> tuple[str, str] | None:
    """(`malformed_output`, the error's text) when the server refused the model's output; (`does_not_fit`, the
    server's words) when it refused the prompt as larger than the context; else None.

    A refused output is a 500 whose body names the format the output did not match. Inspect wraps the provider's
    error in its retry error, so the whole chain is searched: causes, contexts and a retry's last attempt.
    """
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
        if status == 500 and any(r in str(e) for r in REJECTIONS):
            return "malformed_output", str(exc)
        if words := does_not_fit(e):
            return DOES_NOT_FIT, words
        last = getattr(e, "last_attempt", None)
        if last is not None and last.failed:
            stack.append(last.exception())
        stack += [e.__cause__, e.__context__]
    return None


def refusal_words(out) -> str:
    """What a refusing reply says of itself: the provider's category and explanation where it gives them, and any
    text."""
    details = getattr(out.choices[0], "stop_details", None) if out.choices else None
    parts = [getattr(details, k, None) for k in ("category", "explanation")] + [out.message.text]
    return "; ".join(str(p) for p in parts if p) or "the model refused"


@solver
def family_loop(family: Family, wall_seconds: float | None = None):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        case = family.build(state.metadata["case"], state.metadata["paramset"], state.metadata["condition"])
        episode, model = Episode(case), get_model()
        tools, config = tool_infos(case.world.schemas), GenerateConfig(max_tokens=case.limits.max_tokens)
        state.messages = [ChatMessageSystem(content=case.system_prompt), ChatMessageUser(content=case.ask)]
        fault: str | None = None
        try:
            with time_limit(wall_seconds or case.limits.wall_seconds):
                while episode.next_turn():
                    try:
                        out = await model.generate(state.messages, tools=tools, config=config)
                    except Exception as e:
                        refused = rejection(e)
                        if refused is None:
                            raise
                        episode.stop(refused[0])
                        fault = refused[1]
                        break
                    if out.stop_reason == REFUSAL:  # no turn is taken: the item ends as the model's refusal
                        episode.stop("refused")
                        fault = refusal_words(out)
                        break
                    msg = out.message
                    state.messages.append(msg)
                    tcs = msg.tool_calls or []
                    calls = [(tc.function, None if tc.parse_error else tc.arguments) for tc in tcs]
                    step = episode.turn(calls, msg.text, truncated=out.stop_reason in TRUNCATED)
                    for tc, result in zip(tcs, step.results, strict=False):
                        state.messages.append(
                            ChatMessageTool(content=json.dumps(result), tool_call_id=tc.id, function=tc.function)
                        )
                    if step.reply is not None:
                        state.messages.append(ChatMessageUser(content=step.reply))
        except LimitExceededError as e:
            if e.type != "time":
                raise
            episode.stop("time_limit")
        except HarnessError as e:
            episode.stop(e.kind)
            fault = str(e)
        state.store.set(STORE_KEY, _record(case, episode, fault))
        return state

    return solve


def _record(case, episode: Episode, fault: str | None) -> dict:
    """The item as stored: its end, kind, trace and check rows; a check that raises makes it a harness fault. An
    item with no verdict (a harness fault, a prompt the context does not hold) has no check rows."""
    end = episode.end or "harness_fault"
    trace, result = episode.trace(), None
    if kind_of(end) not in UNSCORED:
        try:
            result = evaluate(case.checks, trace)
        except HarnessError as e:
            end, fault = e.kind, str(e)
    kind = kind_of(end)
    return {
        "item_id": case.item_id,
        "engine_epoch": store.ENGINE_EPOCH,  # the epoch of the checks that scored it, for the export
        "twin": case.twin,
        "end": end,
        "kind": kind,
        "passed": bool(kind == "answered" and result and result["passed"]),
        "fault": fault,
        "result": result,
        "trace": {"events": trace.events, "state": trace.state, "answer": trace.answer, "turns": trace.turns},
    }


@scorer(metrics=[])
def family_scorer():
    """1 for a passed item, 0 for a failed one; a harness fault is "excluded" and an item that does not fit is
    "does_not_fit", never 0."""

    async def score(state: TaskState, target: object) -> Score:
        r = state.store.get(STORE_KEY)
        value = {"harness_fault": "excluded", DOES_NOT_FIT: DOES_NOT_FIT}.get(r["kind"], int(r["passed"]))
        return Score(value=value, answer=r["end"], explanation=r["fault"], metadata={"kind": r["kind"]})

    return score


def as_run(case) -> dict:
    """What a sample's metadata keeps of its item as it runs: the item and prompt hashes and the limits. The export
    stores these, not ones from the code exporting it. A log written before they were kept has none of the three."""
    item_hash, prompt_hash = store.case_hashes(case)
    return {"item_hash": item_hash, "prompt_hash": prompt_hash, "limits": dataclasses.asdict(case.limits)}


def family_task(
    family: Family,
    cases: list[str] | None = None,
    epochs: int = 1,
    wall_seconds: float | None = None,
    condition: str = "",
) -> Task:
    """One sample per case (all of them by default), id `<family>.<case>.p1`, with `@<condition>` when they are built
    under one. `wall_seconds` overrides every case's own wall time."""
    samples = []
    for name in cases or list(family.cases):
        built = family.build(name, condition=condition)
        meta = {"case": name, "paramset": built.paramset, "condition": condition} | as_run(built)
        samples.append(Sample(input=built.ask, id=built.item_id, metadata=meta))
    return Task(
        dataset=samples,
        solver=family_loop(family, wall_seconds),
        scorer=family_scorer(),
        epochs=epochs,
        name=family.name,
    )
