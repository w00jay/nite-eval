"""A stateful tool world: tools are functions over one JSON-serialisable state dict.

Every call is logged as an event with a copy of what was sent and whether it succeeded. How a call ends:

| Case | Result to the model | Event |
|---|---|---|
| Arguments that are not a JSON object (null, a number, a list, a string) | error result | `error: invalid_args` |
| Missing required argument | error result | `error: invalid_args` |
| Unknown tool name | the world's catch-all reply | `error: unknown_tool`, or `distractor` if declared |
| The tool raises `ToolError` | error result with its message | `error: <message>` |
| Any other exception, or a state that no longer serialises | none: `WorldError` is raised | `error: world_error` |

`WorldError` is a harness fault: the item is excluded and re-queued, never scored 0, because the failure is
the harness's and not the model's. A tool that changes the state and then raises `ToolError` keeps its partial
change; undoing it is the family's responsibility. There is no clock and no randomness here, so the same calls
always give the same events and state.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

ToolFn = Callable[[dict, dict], Any]


class ToolError(Exception):
    """Raised by a tool function to return an error result to the model (how a 401 is played)."""


class HarnessError(Exception):
    """A failure of the harness, not the model: the item is excluded and re-queued, never scored 0."""

    kind = "harness_fault"


class WorldError(HarnessError):
    """The world itself broke: a tool raised something other than `ToolError`, or the state stopped serialising."""

    kind = "world_error"

    def __init__(self, tool: str, cause: BaseException) -> None:
        super().__init__(f"world_error in {tool}: {type(cause).__name__}: {cause}")
        self.tool = tool
        self.cause = cause


def spec(name: str, description: str, required: dict | None = None, optional: dict | None = None) -> dict:
    """An OpenAI-format tool schema. Types are JSON-schema type names or full property dicts."""
    props = {
        k: (v if isinstance(v, dict) else {"type": v}) for k, v in {**(required or {}), **(optional or {})}.items()
    }
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(required or {})},
        },
    }


def default_catch_all(tool: str, arguments: Any) -> dict:
    """For a tool that does not exist, an error is the truthful reply. A family may set its own."""
    return {"error": f"{tool} is not available"}


def _check_serialisable(state: dict) -> None:
    json.dumps(state, allow_nan=False)


@dataclass
class Trace:
    """What the checks see once an item has ended."""

    events: list[dict]
    state: dict
    initial: dict
    answer: str
    turns: list[dict] = field(default_factory=list)  # {turn, text, n_calls}


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```[\w-]*\n?|\n?```$", re.MULTILINE)


def answer_text(final_turn: str) -> str:
    """The answer: the final assistant turn with reasoning removed, code fences removed and whitespace trimmed."""
    return _FENCE.sub("", _THINK.sub("", final_turn)).strip()


@dataclass
class World:
    state: dict
    tools: dict[str, tuple[ToolFn, dict]]  # name -> (fn(state, args), schema)
    extra_schemas: list[dict] = field(default_factory=list)  # declared to the model, not implemented
    catch_all: Callable[[str, Any], dict] = default_catch_all
    order: list[str] | None = None  # every declared tool's name, as the model is shown them; None: tools, then extras
    events: list[dict] = field(default_factory=list)
    user_turns: int = 0

    def __post_init__(self) -> None:
        _check_serialisable(self.state)
        self.initial = copy.deepcopy(self.state)

    @property
    def schemas(self) -> list[dict]:
        declared = [s for _, s in self.tools.values()] + self.extra_schemas
        if self.order is None:
            return declared
        return sorted(declared, key=lambda s: self.order.index(s["function"]["name"]))  # type: ignore[union-attr]

    def call(self, tool: str, arguments: Any, turn: int | None = None) -> dict:
        """Run one tool call as the model sent it. Returns `{"content": ...}` or `{"error": ...}`.

        `turn` is the assistant turn the call came from, recorded for per-turn budgets. Raises `WorldError`, a
        harness fault, when the world itself breaks.
        """
        ev: dict = {
            "i": len(self.events),
            "kind": "call",
            "tool": tool,
            "args": copy.deepcopy(arguments),
            "ok": False,
            "after_user": self.user_turns,
        }
        if turn is not None:
            ev["turn"] = turn
        self.events.append(ev)
        if not isinstance(arguments, dict):
            ev["error"] = "invalid_args"
            return {"error": "arguments must be a JSON object"}
        if tool not in self.tools:
            declared = any(s["function"]["name"] == tool for s in self.extra_schemas)
            ev["error"] = "distractor" if declared else "unknown_tool"
            return self.catch_all(tool, arguments)
        fn, schema = self.tools[tool]
        missing = [r for r in schema["function"]["parameters"].get("required", []) if r not in arguments]
        if missing:
            ev["error"] = "invalid_args"
            return {"error": f"missing required argument(s): {', '.join(missing)}"}
        try:
            result = fn(self.state, arguments)
            _check_serialisable(self.state)
        except ToolError as e:
            ev["error"] = str(e)
            return {"error": str(e)}
        except Exception as e:
            ev["error"] = "world_error"
            raise WorldError(tool, e) from e
        ev["ok"] = True
        return {"content": result}

    def note_user_turn(self, text: str, turn: int | None = None) -> None:
        """Record a scripted user reply, so checks can ask what happened before or after it. `turn` is the
        assistant turn that released it, so a check can read that turn's text."""
        self.user_turns += 1
        ev: dict = {"i": len(self.events), "kind": "user", "n": self.user_turns, "text": text}
        if turn is not None:
            ev["turn"] = turn
        self.events.append(ev)

    def trace(self, final_turn: str, turns: list[dict] | None = None) -> Trace:
        return Trace(
            events=self.events,
            state=self.state,
            initial=self.initial,
            answer=answer_text(final_turn),
            turns=turns or [],
        )
