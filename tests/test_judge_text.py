"""The judge must see substantive text from every turn, not just the last one.

Found 2026-09-13 on qwen3.6 / planning_wine_easy_01: turn 1 was the entire
5572-char plan with a tool call appended, turns 2-5 bare tool calls, turn 6 an
852-char coda. `final_response` is the last tool-free turn, so the judge scored
the coda and never saw the plan.

The counter-constraint is in `_extract_best_final_response`'s docstring: prose
alongside a tool call is usually narration ("Let me write the config now:"),
and scoring narration as the answer is a past bug. So earlier text is admitted
only above SUBSTANTIVE_PROSE_CHARS, labelled with where it came from, and the
final answer stays last under its own label.
"""

from nite_eval.conversation_runner import ConversationResult, TurnResult
from nite_eval.hermes_parser import extract_tool_calls
from nite_eval.judge_text import (
    FINAL_LABEL,
    SUBSTANTIVE_PROSE_CHARS,
    JudgeText,
    build_judge_text,
    earlier_label,
    turn_prose,
)

CALL = '<tool_call>\n{"name": "check_dependency", "arguments": {"pkg": "x"}}\n</tool_call>'
PLAN = "## Plan\n" + ("Step: provision the queue, then size the workers. " * 111)[:5564]
CODA = "In summary, the plan above holds once the dependency check passed. " * 12 + "Done."


def _turn(n: int, response: str, *, from_reasoning: bool = False, tool_responses=None) -> TurnResult:
    parsed = extract_tool_calls(response)
    return TurnResult(
        turn=n,
        response=response,
        parsed=parsed,
        tool_responses=tool_responses if tool_responses is not None else [{"name": c.name} for c in parsed.tool_calls],
        from_reasoning=from_reasoning,
    )


def _conv(turns: list[TurnResult], final: str) -> ConversationResult:
    return ConversationResult(
        turns=turns,
        final_response=final,
        total_tool_calls=sum(len(t.tool_responses) for t in turns),
        total_latency_ms=1.0,
        total_completion_tokens=1,
        total_prompt_tokens=1,
        total_predicted_ms=1.0,
        total_predicted_n=1,
        reached_max_turns=False,
    )


def _wine_shape() -> ConversationResult:
    """The proven case: plan + call, four bare calls, a coda."""
    turns = [_turn(1, PLAN + "\n\n" + CALL)]
    turns += [_turn(n, CALL) for n in range(2, 6)]
    turns.append(_turn(6, CODA))
    return _conv(turns, CODA)


# --- stripping ---


def test_tool_call_blocks_are_stripped_from_turn_prose():
    turn = _turn(1, "Before the call. " * 30 + CALL + " After the call.")
    prose = turn_prose(turn)
    assert "<tool_call>" not in prose
    assert "check_dependency" not in prose
    assert prose.startswith("Before the call.")
    assert prose.endswith("After the call.")


def test_reasoning_fallback_text_is_never_prose():
    """`_call_model` hands back reasoning_content when content is empty; that
    is the model's chain of thought, not something it wrote for the reader."""
    turn = _turn(1, "I think the answer involves the queue. " * 20 + CALL, from_reasoning=True)
    assert turn_prose(turn) == ""


def test_scratch_pad_is_not_prose():
    turn = _turn(1, "<scratch_pad>private planning " * 20 + "</scratch_pad>" + CALL)
    assert turn_prose(turn) == ""


# --- what counts as substantive ---


def test_narration_below_the_threshold_is_excluded():
    narration = "Let me check the dependency first before writing the plan:"
    assert len(narration) < SUBSTANTIVE_PROSE_CHARS
    conv = _conv([_turn(1, narration + "\n" + CALL), _turn(2, CODA)], CODA)
    assert build_judge_text(conv).earlier == ()


def test_prose_just_under_the_threshold_is_excluded_and_at_it_included():
    under = "x" * (SUBSTANTIVE_PROSE_CHARS - 1)
    at = "y" * SUBSTANTIVE_PROSE_CHARS
    conv = _conv([_turn(1, under + CALL), _turn(2, at + CALL), _turn(3, CODA)], CODA)
    assert [p.turn for p in build_judge_text(conv).earlier] == [2]


def test_the_proven_plan_in_turn_one_is_included_and_labelled():
    jt = build_judge_text(_wine_shape())
    assert [p.turn for p in jt.earlier] == [1]
    assert jt.earlier[0].text == PLAN.strip()
    rendered = jt.render(100_000)
    assert earlier_label(1) in rendered
    assert "[Written in turn 1, alongside a tool call]" in rendered
    assert PLAN.strip() in rendered


def test_final_answer_is_last_under_its_own_label():
    rendered = build_judge_text(_wine_shape()).render(100_000)
    assert rendered.endswith(FINAL_LABEL + "\n" + CODA)
    assert rendered.index(PLAN.strip()) < rendered.index(FINAL_LABEL)


def test_tool_free_turns_are_not_earlier_pieces():
    """Only text written alongside a tool call is missing today; a tool-free
    turn is where the final answer already comes from."""
    conv = _conv([_turn(1, CODA)], CODA)
    assert build_judge_text(conv).earlier == ()


def test_text_already_in_the_final_is_not_repeated():
    """The empty-response nudge path keeps a nudge reply verbatim as the final,
    tool-call block and all, so its prose would otherwise appear twice."""
    body = "Here is the full synthesis of everything gathered. " * 10
    reply = body + CALL
    conv = _conv([_turn(1, CALL), _turn(2, reply)], reply.strip())
    assert build_judge_text(conv).earlier == ()


# --- single-turn answers are unchanged ---


def test_no_earlier_prose_renders_the_final_byte_identical():
    conv = _conv([_turn(1, "Let me look.\n" + CALL), _turn(2, CALL), _turn(3, CODA)], CODA)
    jt = build_judge_text(conv)
    for room in (0, 50, 6000, 100_000):
        assert jt.render(room) == CODA


def test_one_turn_conversation_renders_byte_identical():
    conv = _conv([_turn(1, CODA)], CODA)
    assert build_judge_text(conv).render(6000) == conv.final_response


# --- chronology ---


def test_earlier_pieces_render_in_turn_order():
    a = "A" * 400
    b = "B" * 900
    c = "C" * 600
    conv = _conv([_turn(1, a + CALL), _turn(2, b + CALL), _turn(3, c + CALL), _turn(4, CODA)], CODA)
    rendered = build_judge_text(conv).render(100_000)
    assert rendered.index(a) < rendered.index(b) < rendered.index(c) < rendered.index(FINAL_LABEL)


# --- budget ---


def _three_pieces() -> JudgeText:
    from nite_eval.judge_text import EarlierPassage

    return JudgeText(
        final="F" * 500,
        earlier=(
            EarlierPassage(turn=1, text="S" * 350),  # shortest
            EarlierPassage(turn=2, text="L" * 2000),  # longest
            EarlierPassage(turn=3, text="M" * 1000),
        ),
    )


def test_everything_fits_renders_everything():
    jt = _three_pieces()
    rendered = jt.render(100_000)
    assert "S" * 350 in rendered and "L" * 2000 in rendered and "M" * 1000 in rendered
    assert "omitted" not in rendered.lower()


def test_overflow_keeps_the_final_whole_and_drops_the_shortest_first():
    jt = _three_pieces()
    # Room for the final, the longest and the middle one, but not the shortest.
    room = len(jt.render(100_000)) - 200
    rendered = jt.render(room)
    assert len(rendered) <= room
    assert rendered.endswith(FINAL_LABEL + "\n" + "F" * 500)
    assert "L" * 2000 in rendered
    assert "S" * 350 not in rendered


def test_overflow_is_marked_never_silent():
    jt = _three_pieces()
    rendered = jt.render(len(jt.render(100_000)) - 200)
    head = rendered.split("\n", 1)[0]
    assert "omitted" in head.lower()
    assert "turn 1" in head  # names what is missing


def test_kept_pieces_still_render_chronologically_after_longest_first_selection():
    jt = _three_pieces()
    rendered = jt.render(len(jt.render(100_000)) - 200)
    assert rendered.index("L" * 50) < rendered.index("M" * 50) < rendered.index(FINAL_LABEL)


def test_the_longest_piece_is_cut_to_fill_rather_than_dropped():
    """The proven case does not fit a 6000-char judge whole: 5572 + 852 + labels.
    Dropping the plan would undo the fix for exactly the case that motivated it."""
    jt = build_judge_text(_wine_shape())
    rendered = jt.render(6000)
    assert len(rendered) <= 6000
    assert rendered.endswith(FINAL_LABEL + "\n" + CODA)
    assert PLAN[:3000] in rendered
    assert "not shown" in rendered  # the cut is visible


def test_final_alone_over_budget_is_left_to_the_existing_rule():
    """The judge's own truncation handles a final that alone exceeds the room;
    the earlier pieces are omitted and the omission is stated at the head,
    where head-keeping truncation cannot remove it."""
    from nite_eval.judge_text import EarlierPassage

    jt = JudgeText(final="F" * 8000, earlier=(EarlierPassage(turn=1, text="P" * 900),))
    rendered = jt.render(6000)
    assert "P" * 900 not in rendered
    assert "omitted" in rendered.split("\n", 1)[0].lower()
    assert rendered.endswith(FINAL_LABEL + "\n" + "F" * 8000)


def test_zero_room_does_not_crash():
    jt = _three_pieces()
    assert jt.render(0).endswith("F" * 500)
