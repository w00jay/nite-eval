"""Count the tokens of every item's first request on a hosted model, plain and under the large catalogue.

    python -m nite_engine.hook.api_key run --scan OUT.json -- \\
        python -m nite_engine.hook.api_count --out OUT.json [--models M ...] [--conditions plain cat72]

It asks Anthropic's token-counting endpoint, which is free and generates nothing: no message is created, no model
answers and nothing is billed. It is the step before any paid run, and it answers three things a paid run would
otherwise find out the expensive way:

- the credential works and each model id exists;
- the API accepts every tool schema an item declares, the catalogue's `pattern`, `format`, `anyOf`, lists of types
  and bounds included. A refusal is recorded against the item with the API's own words, and the count goes on;
- how many tokens a first request really is on each model, which replaces the tokenizer guess in `api_prices`
  (pass the file to it with `--counts`).

What is counted is an item's first request as the Messages API takes it: the system prompt, the ask as the one
user message, and the declared tools in their order, each as `name`, `description` and `input_schema`. It is built
here with Anthropic's SDK, not by the runner: a paid run goes through Inspect, which may shape a schema
differently, so a count here does not prove what Inspect sends. Under `cat72` only the families read against the
catalogue are built, as in a run; the others are listed under `not_built`.

The key is read from the environment (`ANTHROPIC_API_KEY`), which `hook.api_key run` sets; this module never reads
the key file and refuses to start without the variable. A rejected credential or an unreachable API stops the run
at once. An unknown model id is recorded and that model's other items are skipped.

Exit status: 0 when every item was counted, 1 when any was refused or skipped, 2 when nothing could be asked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import anthropic

from nite_engine import cat72
from nite_engine.families import registered
from nite_engine.hook.api_key import ENV_VAR
from nite_engine.hook.api_prices import PRICES

if TYPE_CHECKING:
    from nite_engine.family import Case

PLAIN = "plain"
CONDITIONS = (PLAIN, cat72.NAME)
CANDIDATES = ("claude-sonnet-5-6", "claude-haiku-5-5", "claude-fable-5-2")


class StopCountingError(RuntimeError):
    """Nothing more can be asked: the credential was rejected or the API was not reached."""


def cases(conditions: tuple[str, ...] | list[str] = CONDITIONS) -> tuple[list[Case], list[str]]:
    """(every case to count, the item ids a condition could not build). Kept families only, in registry order."""
    built, not_built = [], []
    for family in registered():
        for name in family.cases:
            if PLAIN in conditions:
                built.append(family.build(name))
            if cat72.NAME in conditions:
                if family.name in cat72.REVIEWED:
                    built.append(family.build(name, condition=cat72.NAME))
                else:
                    not_built.append(f"{family.name}.{name}.p1@{cat72.NAME}")
    return built, not_built


def request_of(case: Case) -> dict[str, Any]:
    """A case's first request, in the Messages API's shape."""
    tools = [
        {
            "name": s["function"]["name"],
            "description": s["function"]["description"],
            "input_schema": s["function"]["parameters"],
        }
        for s in case.world.schemas
    ]
    return {"system": case.system_prompt, "messages": [{"role": "user", "content": case.ask}], "tools": tools}


def count(client: Any, models: list[str], to_count: list[Case]) -> dict[str, dict[str, dict]]:
    """model -> item id -> {"input_tokens": n} or {"error": ..., "status": ...}."""
    out: dict[str, dict[str, dict]] = {}
    for model in models:
        rows: dict[str, dict] = {}
        out[model] = rows
        unknown: str | None = None
        for case in to_count:
            if unknown:
                rows[case.item_id] = {"error": f"skipped: {unknown}", "status": 404}
                continue
            req = request_of(case)
            try:
                reply = client.messages.count_tokens(
                    model=model, system=req["system"], messages=req["messages"], tools=cast("Any", req["tools"])
                )
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                raise StopCountingError(f"the credential was rejected ({e.status_code})") from e
            except anthropic.NotFoundError as e:
                unknown = f"{model} was not found"
                rows[case.item_id] = {"error": e.message, "status": e.status_code}
            except anthropic.APIStatusError as e:  # a 400 names the schema or field the API refused
                rows[case.item_id] = {"error": e.message, "status": e.status_code}
            except anthropic.APIConnectionError as e:
                raise StopCountingError(f"the API was not reached: {type(e).__name__}") from e
            else:
                rows[case.item_id] = {"input_tokens": reply.input_tokens}
    return out


def summary(counts: dict[str, dict[str, dict]]) -> dict[str, dict[str, int]]:
    """Per model: items counted, items refused or skipped, and the tokens counted in all."""
    return {
        model: {
            "counted": sum("input_tokens" in r for r in rows.values()),
            "refused": sum("error" in r for r in rows.values()),
            "input_tokens": sum(r.get("input_tokens", 0) for r in rows.values()),
        }
        for model, rows in counts.items()
    }


def main(argv: list[str] | None = None, client: Any = None) -> int:
    p = argparse.ArgumentParser(
        description="Count every item's first request on a hosted model. Free; sends no message."
    )
    p.add_argument("--out", required=True, type=Path, help="where the counts are written, as JSON")
    p.add_argument("--models", nargs="+", default=list(CANDIDATES), choices=sorted(PRICES))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    a = p.parse_args(argv)
    if client is None:
        if not os.environ.get(ENV_VAR):
            print(f"{ENV_VAR} is not set; start this through `python -m nite_engine.hook.api_key run`", file=sys.stderr)
            return 2
        client = anthropic.Anthropic()
    to_count, not_built = cases(a.conditions)
    try:
        counts = count(client, a.models, to_count)
    except StopCountingError as e:
        print(f"stopped, nothing written: {e}", file=sys.stderr)
        return 2
    result = {
        "counted_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sdk": anthropic.__version__,
        "catalogue_sha256": cat72.digest() if cat72.NAME in a.conditions else None,
        "conditions": a.conditions,
        "not_built": not_built,
        "summary": summary(counts),
        "counts": counts,
    }
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    for model, s in result["summary"].items():
        print(f"{model}: {s['counted']} counted, {s['refused']} refused or skipped, {s['input_tokens']} tokens")
    for model, rows in counts.items():
        for item_id, row in rows.items():
            if "error" in row:
                print(f"  {model} {item_id}: {row['status']} {row['error']}")
    return 1 if any(s["refused"] for s in result["summary"].values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
