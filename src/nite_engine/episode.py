"""One item's run through a case's world, turn by turn: the one end rule every driver applies.

`play()` drives it from a scripted trajectory; the runner hook drives it from a live model. Both call
`next_turn()` before each assistant turn and `turn()` with what that turn said and called. So the ends the
world can see (answered, stalled, non_answer, truncated, turn_cap, call_cap) come out the same when an item's
stored turns are replayed through `play()`. The ends that come through `stop()` (the wall time, a server
rejection, a prompt the context does not hold, a harness fault) cannot be reproduced by replaying turns:
a re-score has to carry them from the record.

| The item ends at | End reason | Kind |
|---|---|---|
| A tool-free turn with text, no reply pending | `answered` | the answer is scored |
| A tool-free turn once a pending reply's condition holds | (the reply is released; the item goes on) | |
| A tool-free turn before that condition holds | `stalled` | model failure |
| An empty turn, or a turn whose text still holds a tool-call fragment | `non_answer` | model failure |
| A turn cut off at the output-token limit | `truncated` | model failure; none of its calls run |
| One turn more than the case allows | `turn_cap` | model failure; that turn is never taken |
| One call more than the case allows | `call_cap` | model failure; none of that turn's calls run |
| The wall time; the server refusing the output | `time_limit`; `malformed_output` | model failure, via `stop()` |
| A `WorldError` or `CheckError` | its own kind | harness fault: the item is excluded, never scored 0 |
| The server refusing a prompt larger than the context | `does_not_fit` | does not fit, via `stop()`: no verdict |

A reply is released by its `when(world, turn_text)` condition and by nothing else. The condition is given the
turn's text as an answer is read: reasoning and code fences removed. So a plan written only inside a `<think>`
block shows the user nothing and releases nothing. The reply's event carries the turn that released it.
An item that does not fit is in no count: it is not a model failure, not a harness fault, and not owed a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from nite_engine.world import answer_text

if TYPE_CHECKING:
    from collections.abc import Sequence

    from nite_engine.family import Case
    from nite_engine.world import Trace

MODEL_FAILURES = frozenset(
    {"stalled", "non_answer", "truncated", "turn_cap", "call_cap", "time_limit", "malformed_output", "refused"}
)
HARNESS_FAULTS = frozenset({"harness_fault", "world_error", "check_error"})
DOES_NOT_FIT = "does_not_fit"  # an end and a kind: the prompt is larger than the model's context
UNSCORED = frozenset({"harness_fault", DOES_NOT_FIT})  # the kinds with no verdict
FRAGMENTS = ("<tool_call>", "<function=")


def kind_of(end: str) -> str:
    """`answered`, `model_failure`, `harness_fault` or `does_not_fit`; any other end (a trajectory that ran out) is
    `incomplete`."""
    if end == "answered":
        return "answered"
    if end == DOES_NOT_FIT:
        return DOES_NOT_FIT
    if end in MODEL_FAILURES:
        return "model_failure"
    if end in HARNESS_FAULTS:
        return "harness_fault"
    return "incomplete"


@dataclass
class Step:
    """What one assistant turn produced: a result per call that ran, in order, or a released user reply."""

    results: list[dict] = field(default_factory=list)
    reply: str | None = None


class Episode:
    def __init__(self, case: Case) -> None:
        self.world, self.limits = case.world, case.limits
        self.replies = list(case.replies)
        self.turns: list[dict] = []
        self.calls = 0
        self.end: str | None = None
        self.answer = ""

    def next_turn(self) -> bool:
        """Whether another assistant turn may be taken. Past the turn cap the item ends `turn_cap` instead."""
        if self.end is not None:
            return False
        if len(self.turns) >= self.limits.max_turns:
            self.end = "turn_cap"
            return False
        return True

    def turn(self, calls: Sequence[tuple[str, object]], text: str, truncated: bool = False) -> Step:
        """Apply one assistant turn: its calls, in order, then its text. A `WorldError` propagates."""
        n = len(self.turns) + 1
        self.turns.append({"turn": n, "text": text, "n_calls": len(calls)})
        if truncated:
            self.end = "truncated"
            return Step()
        if calls:
            if self.calls + len(calls) > self.limits.max_calls:
                self.end = "call_cap"
                return Step()
            results = [self.world.call(tool, args, turn=n) for tool, args in calls]
            self.calls += len(calls)
            return Step(results=results)
        stripped = text.strip()
        if not stripped or any(f in stripped for f in FRAGMENTS):
            self.end = "non_answer"
        elif self.replies:
            if self.replies[0].when(self.world, answer_text(stripped)):
                reply = self.replies.pop(0).text
                self.world.note_user_turn(reply, turn=n)
                return Step(reply=reply)
            self.end = "stalled"
        else:
            self.end, self.answer = "answered", text
        return Step()

    def stop(self, end: str) -> None:
        """End the item for a reason the world cannot see: the wall time, a server rejection, a harness fault."""
        if self.end is None:
            self.end = end

    def trace(self) -> Trace:
        return self.world.trace(self.answer, self.turns)
