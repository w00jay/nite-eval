"""Classify a conversation that ended without an answer (cut-over 1, A.8).

A non-answer used to be stored as completed and scored, usually to 0.0, and
cost judge calls on the way. It is now a failure with a kind, recorded in
`task_results.error` as `non_answer:<kind>`:

- `empty`: the final text is empty.
- `tool_call_fragment`: the final text still holds a tool-call opening tag, so
  the model's last turn was a call that never parsed, not an answer.
- `no_work`: a sandbox task that ended with zero tool calls, so nothing was
  written or run.

The "[No final answer produced: …]" stand-in (every turn ended in a call) is
none of these. A coding task in that shape still wrote code, which is scored.
"""

from __future__ import annotations

# Opening tags of the two call dialects the parser reads: Hermes and the
# `<function=name>` form some Qwen templates emit.
TOOL_CALL_OPENERS = ("<tool_call>", "<function=")

NON_ANSWER_PREFIX = "non_answer:"


def classify_non_answer(final_response: str, total_tool_calls: int, sandboxed: bool) -> str | None:
    """The non-answer kind, or None for an answer that should be scored."""
    text = (final_response or "").strip()
    if not text:
        return "empty"
    if any(opener in text for opener in TOOL_CALL_OPENERS):
        return "tool_call_fragment"
    if sandboxed and total_tool_calls == 0:
        return "no_work"
    return None
