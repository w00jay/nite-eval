"""The text a research, planning or agentic judge scores: every turn, not just the last.

`final_response` is the last tool-free turn. Text a model writes in an earlier
turn alongside a tool call never reached a judge. Proven 2026-09-13 on qwen3.6 /
planning_wine_easy_01: turn 1 was the whole 5572-char plan with a tool call
appended, turns 2-5 bare calls, turn 6 an 852-char coda, and the judge scored
the coda.

The opposite failure is also real. Prose alongside a tool call is usually
narration ("Let me write the config now:"), and scoring narration as the answer
is how coding_artemis_medium_01 came to be judged on "Let me check the
environment and fix:" (see `_extract_best_final_response`). So an earlier
passage is admitted only above SUBSTANTIVE_PROSE_CHARS, labelled with the turn
it came from, and the final answer stays last under its own label.

Coding does not use this. Its judges see the code via `build_code_evidence`,
and coding narration is exactly the noise the old bug scored.

`final_response` in the DB keeps its meaning; this is a separate value handed
only to judges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nite_eval.conversation_runner import ConversationResult, TurnResult

# Dimensions whose judges get the assembled text. Coding is left out on purpose.
JUDGE_TEXT_DIMENSIONS = frozenset({"research", "planning", "agentic"})

# Below this, prose written alongside a tool call is treated as narration.
# Before turn_texts the only tool-call turns the DB kept were the last raw turn
# of failed tasks: 11 of them, measured 2026-12-12, with at most 114 chars of
# prose ("I'll fix it to read the body once, then decode from the bytes:"), and
# the 2026-09-13 investigation put narration under 200. The proven missed plan
# was 5572. 300 clears every observed narration line by 2.6x and is still well
# below a paragraph of real analysis. The sample is small and biased to
# failures; revisit it against turn_texts once a few runs have filled it.
SUBSTANTIVE_PROSE_CHARS = 300

FINAL_LABEL = "[Final answer]"


def earlier_label(turn: int) -> str:
    return f"[Written in turn {turn}, alongside a tool call]"


def _cut_note(not_shown: int) -> str:
    return f"\n[... {not_shown} more chars of this passage not shown to fit the judge's context ...]"


def turn_prose(turn: TurnResult) -> str:
    """What the model wrote for the reader in one turn.

    Tool-call blocks, scratch pads and Gemma thought channels are removed by the
    parser already (`ParsedResponse.text`); on the native path calls never sit
    in the text at all. A turn whose text is the server's reasoning_content,
    substituted because content was empty, has no prose.
    """
    if turn.from_reasoning:
        return ""
    return turn.parsed.text.strip()


@dataclass(frozen=True)
class EarlierPassage:
    turn: int
    text: str


@dataclass(frozen=True)
class JudgeText:
    final: str
    earlier: tuple[EarlierPassage, ...] = ()

    def render(self, room: int) -> str:
        """The judge's response block, fitted to `room` characters.

        With no earlier passages this is `final`, byte for byte. Otherwise the
        final answer is kept whole first, then earlier passages are added
        longest-first; the first that does not fit whole is cut to fill what is
        left, and the rest are named in an omission line at the head. Kept
        passages render in turn order, final last.

        If the final alone exceeds `room`, it is returned with every earlier
        passage omitted and the judge's own tail truncation applies, as it does
        today. The omission line sits at the head so that truncation cannot
        remove it.
        """
        if not self.earlier:
            return self.final

        everything = {i: p.text for i, p in enumerate(self.earlier)}
        if len(self._compose(everything)) <= room:
            return self._compose(everything)

        kept: dict[int, str] = {}
        by_length = sorted(everything, key=lambda i: (-len(self.earlier[i].text), i))
        for i in by_length:
            whole = {**kept, i: self.earlier[i].text}
            if len(self._compose(whole)) <= room:
                kept = whole
                continue
            cut = self._cut_to_fit(kept, i, room)
            if cut is not None:
                kept = {**kept, i: cut}
            break
        return self._compose(kept)

    def _cut_to_fit(self, kept: dict[int, str], i: int, room: int) -> str | None:
        text = self.earlier[i].text
        base = len(self._compose({**kept, i: ""}))
        keep = room - base - len(_cut_note(len(text)))
        if keep < SUBSTANTIVE_PROSE_CHARS:
            return None
        return text[:keep] + _cut_note(len(text) - keep)

    def _compose(self, kept: dict[int, str]) -> str:
        parts: list[str] = []
        omitted = [p for i, p in enumerate(self.earlier) if i not in kept]
        if omitted:
            listed = ", ".join(f"turn {p.turn} ({len(p.text)} chars)" for p in omitted)
            parts.append(f"[Omitted to fit the judge's context: text written in {listed}]")
        parts.extend(f"{earlier_label(self.earlier[i].turn)}\n{kept[i]}" for i in sorted(kept))
        parts.append(f"{FINAL_LABEL}\n{self.final}")
        return "\n\n".join(parts)


def build_judge_text(conv: ConversationResult) -> JudgeText:
    """The final answer plus every substantive passage written alongside a tool call."""
    earlier: list[EarlierPassage] = []
    for turn in conv.turns:
        if not turn.parsed.tool_calls:
            continue
        text = turn_prose(turn)
        if len(text) < SUBSTANTIVE_PROSE_CHARS:
            continue
        # The empty-response nudge keeps its reply verbatim as the final, so a
        # nudge that also called a tool would otherwise be shown twice.
        if text in conv.final_response:
            continue
        earlier.append(EarlierPassage(turn=turn.turn, text=text))
    return JudgeText(final=conv.final_response, earlier=tuple(earlier))
