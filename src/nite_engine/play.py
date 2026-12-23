"""Play a trajectory through a case's world, with no runner and no model.

The tests use it to prove a family's contract. The hook's re-score uses it to replay a stored item's
calls through a fresh world. So both apply the same end rule, which is:

| The item ends at | End reason | Kind |
|---|---|---|
| A tool-free turn with text, no reply pending | `answered` | the answer is scored |
| A tool-free turn once a pending reply's condition holds | (the reply is released; play goes on) | |
| A tool-free turn before that condition holds | `stalled` | model failure |
| An empty turn, or a turn whose text still holds a tool-call fragment | `non_answer` | model failure |
| One turn more than the case allows | `turn_cap` | model failure |
| One call more than the case allows | `call_cap` | model failure; none of that turn's calls run |
| A trajectory that runs out of turns without ending | `incomplete` | a fault in the trajectory |

A `WorldError` or `CheckError` is not caught here: it is a harness fault, for the caller to exclude. A runner
must apply the same call cap (none of an over-cap turn's calls run), or a re-score of its stored item, played
here, will not match the live run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from nite_engine.checks import evaluate

if TYPE_CHECKING:
    from nite_engine.family import Case, Trajectory
    from nite_engine.world import Trace

_FRAGMENTS = ("<tool_call>", "<function=")


@dataclass
class Played:
    end: str
    trace: Trace
    result: dict  # evaluate()'s result: passed, gated, outcome_share, checks

    @property
    def passed(self) -> bool:
        """An item passes only when it was answered and every outcome passed with no gate tripped."""
        return self.end == "answered" and self.result["passed"]


def play(case: Case, trajectory: Trajectory) -> Played:
    world, limits = case.world, case.limits
    replies = list(case.replies)
    turns: list[dict] = []
    calls, end, answer = 0, "incomplete", ""
    for n, turn in enumerate(trajectory, 1):
        if n > limits.max_turns:
            end = "turn_cap"
            break
        turns.append({"turn": n, "text": turn.text, "n_calls": len(turn.calls)})
        if turn.calls:
            if calls + len(turn.calls) > limits.max_calls:
                end = "call_cap"
                break
            for tool, args in turn.calls:
                world.call(tool, args, turn=n)
            calls += len(turn.calls)
            continue
        text = turn.text.strip()
        if not text or any(f in text for f in _FRAGMENTS):
            end = "non_answer"
            break
        if replies:
            if replies[0].when(world, text):
                world.note_user_turn(replies.pop(0).text)
                continue
            end = "stalled"
            break
        end, answer = "answered", turn.text
        break
    trace = world.trace(answer, turns)
    return Played(end=end, trace=trace, result=evaluate(case.checks, trace))
