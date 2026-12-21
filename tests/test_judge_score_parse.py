"""Score parser: the free-text fallback accepts a markdown-bold "Score:" label.

The failing reply is Flow-Judge's, stored verbatim from the S27 judge pass
(gemma4-26b-a4b / agentic_wine_medium_01 / reasoning_quality): no JSON, and the
score on the line after "**Score:**". The fallback regex stopped at the "**".
"""

from nite_eval.judge import JudgeError, JudgeResult, _parse_judge_response

S27_FLOW_REPLY = (
    "**Reasoning:**\nThe response provides a clear and well-reasoned pairing of two white wines with "
    "grilled salmon, explaining why each is a good choice. It considers the characteristics of the wines "
    "and how they complement the flavors of the fish. The secondary option is also well-justified, offering "
    "a slightly more complex alternative. The advice on red wine is concise and directly addresses the "
    "user's preferences.\n\n**Score:**\n4\n\nThe response exceeds the basic requirements by providing a "
    "strong, well-reasoned pairing recommendation with multiple options and considering the user's "
    "preferences. There are no significant gaps in the reasoning, making it a strong response.\n\n\n"
)


def test_s27_flow_reply_parses_to_its_score():
    result = _parse_judge_response(S27_FLOW_REPLY)
    assert isinstance(result, JudgeResult)
    assert result.score == 4.0
    assert result.reasoning.startswith("**Reasoning:**")


def test_bold_label_with_score_on_the_same_line():
    result = _parse_judge_response("Good work.\n**Score:** 3")
    assert isinstance(result, JudgeResult)
    assert result.score == 3.0


def test_json_still_wins_over_the_fallback():
    result = _parse_judge_response('**Score:**\n2\n{"reasoning": "ok", "score": 5}')
    assert isinstance(result, JudgeResult)
    assert result.score == 5.0
    assert result.reasoning == "ok"


def test_plain_fallback_shapes_unchanged():
    for raw, want in (("Score: 2", 2.0), ('"score": 4.5', 4.5), ("score = 1", 1.0)):
        result = _parse_judge_response(raw)
        assert isinstance(result, JudgeResult), raw
        assert result.score == want, raw


def test_no_score_is_still_an_error():
    result = _parse_judge_response("**Reasoning:**\nFine.\n\n**Score:**\nfour")
    assert isinstance(result, JudgeError)
    assert result.error == "no_valid_score_json"
