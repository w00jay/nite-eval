"""Cut-over 1, changes 1, 2 and 6: the judge runs with reasoning off and a 256-token limit,
and every judgment that yields no score is counted by kind and recorded on its row.

Kinds: overflow (the prompt exceeded the judge's context), truncated (finish_reason
"length"), unparsable, transport (HTTP errors after retries), empty (no content after
retries), checklist_length (a checklist reply with the wrong number of answers). `label`
is counted beside them although the score stands: the regex fallback read an explicit
"score: N" out of free text. Counting it keeps every such read visible and under the
run's 2% line.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import yaml

from nite_eval.judge import JudgeClient, JudgeError, JudgeResult, build_judge
from nite_eval.scoring import score_checklist_with_judge, score_with_judge

CONFIG = Path(__file__).resolve().parents[1] / "config" / "eval_config.yaml"
VALID = '{"reasoning": "fine", "score": 4}'
OVERFLOW_BODY = {
    "error": {
        "code": 400,
        "message": "request (5000 tokens) exceeds the available context size (4096 tokens), try increasing it",
        "type": "exceed_context_size_error",
    }
}


def _reply(content: str, finish: str | None = "stop") -> httpx.Response:
    choice: dict = {"message": {"content": content}}
    if finish is not None:
        choice["finish_reason"] = finish
    return httpx.Response(200, json={"choices": [choice]})


def _client(responses: list[httpx.Response | Exception], **kw) -> tuple[JudgeClient, list[dict]]:
    bodies: list[dict] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        item = queue.pop(0) if queue else _reply(VALID)
        if isinstance(item, Exception):
            raise item
        return item

    judge = JudgeClient(base_url="http://judge/v1", model="m", **kw)
    judge._client = httpx.Client(transport=httpx.MockTransport(handler))
    return judge, bodies


def _no_sleep(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)


# --- change 1 and 2: the request ------------------------------------------------------


def test_request_carries_the_template_kwargs_when_configured():
    judge, bodies = _client([], chat_template_kwargs={"enable_thinking": False})
    judge.evaluate("accuracy", "rubric", "task", "answer")
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_no_template_kwargs_sends_none():
    judge, bodies = _client([])
    judge.evaluate("accuracy", "rubric", "task", "answer")
    assert "chat_template_kwargs" not in bodies[0]


def test_checklist_request_carries_the_template_kwargs_too():
    judge, bodies = _client([_reply('{"met": [true]}')], chat_template_kwargs={"enable_thinking": False})
    judge.evaluate_checklist(["a"], "task", "answer")
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_shipped_config_turns_reasoning_off_and_limits_output_to_256():
    judge_cfg = yaml.safe_load(CONFIG.read_text())["judge"]
    assert judge_cfg["max_tokens"] == 256
    assert judge_cfg["chat_template_kwargs"] == {"enable_thinking": False}
    routed = build_judge(judge_cfg)
    assert routed._flow is None  # Flow-Judge retired (change 7)
    assert routed._reward.max_tokens == 256
    assert routed._reward.chat_template_kwargs == {"enable_thinking": False}


# --- change 6: one call, by kind ------------------------------------------------------


def test_truncated_reply_is_a_failure_not_a_score():
    # A reply cut at max_tokens may still contain a parsable score; it is not used.
    judge, bodies = _client([_reply('{"reasoning": "cut", "score": 4} and more', finish="length")])
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "truncated"
    assert result.counts == {"truncated": 1}
    assert len(bodies) == 1  # not retried: the same seed block would only repeat the run-on


def test_overflow_is_counted_and_not_retried(monkeypatch):
    _no_sleep(monkeypatch)
    judge, bodies = _client([httpx.Response(400, json=OVERFLOW_BODY)])
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "overflow"
    assert result.counts == {"overflow": 1}
    assert len(bodies) == 1


def test_transport_error_after_retries(monkeypatch):
    _no_sleep(monkeypatch)
    judge, bodies = _client([httpx.Response(503, text="busy")] * 3)
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "transport"
    assert result.counts == {"transport": 1}
    assert len(bodies) == 3


def test_transport_error_recovered_by_a_retry_counts_nothing(monkeypatch):
    _no_sleep(monkeypatch)
    judge, _ = _client([httpx.ConnectError("refused"), _reply(VALID)])
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeResult)
    assert result.counts == {}


def test_empty_after_retries(monkeypatch):
    _no_sleep(monkeypatch)
    judge, _ = _client([_reply("")] * 3)
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "empty"
    assert result.counts == {"empty": 1}


def test_unparsable():
    judge, _ = _client([_reply("I cannot decide.")])
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "unparsable"
    assert result.counts == {"unparsable": 1}


def test_label_fallback_keeps_its_score_and_is_counted():
    # dc57159's Flow-Judge reply: no JSON, an explicit bold label.
    judge, _ = _client([_reply("The response is thorough.\n\n**Score:**\n4")])
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeResult)
    assert result.score == 4.0
    assert result.counts == {"label": 1}


def test_json_reply_counts_nothing():
    judge, _ = _client([_reply(VALID)])
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert isinstance(result, JudgeResult)
    assert result.counts == {}


# --- change 6: averaging no longer hides a failed sample ------------------------------


def test_a_failed_sample_among_three_is_counted_and_the_rest_averaged():
    judge, _ = _client(
        [
            _reply('{"reasoning": "a", "score": 4}'),
            _reply('{"reasoning": "b", "score": 5}', finish="length"),
            _reply('{"reasoning": "c", "score": 2}'),
        ]
    )
    result = judge.evaluate_with_averaging("accuracy", "rubric", "task", "answer", n_runs=3)
    assert isinstance(result, JudgeResult)
    assert result.score == 3.0  # (4 + 2) / 2, unchanged rule
    assert result.counts == {"truncated": 1}


def test_all_samples_failed_sums_their_kinds(monkeypatch):
    _no_sleep(monkeypatch)
    judge, _ = _client([_reply("x", finish="length"), _reply("no score here"), _reply("y", finish="length")])
    result = judge.evaluate_with_averaging("accuracy", "rubric", "task", "answer", n_runs=3)
    assert isinstance(result, JudgeError)
    assert result.error == "all_3_runs_failed"
    assert result.counts == {"truncated": 2, "unparsable": 1}


def test_label_uses_are_summed_across_samples():
    judge, _ = _client([_reply("score: 3"), _reply(VALID), _reply("Score: 5")])
    result = judge.evaluate_with_averaging("accuracy", "rubric", "task", "answer", n_runs=3)
    assert isinstance(result, JudgeResult)
    assert result.counts == {"label": 2}


# --- change 6: the checklist no longer pads ---------------------------------------------


def test_short_checklist_is_a_failure_not_padded_with_false():
    judge, _ = _client([_reply('{"met": [true, true]}')])
    result = judge.evaluate_checklist(["a", "b", "c"], "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "checklist_length"
    assert result.counts == {"checklist_length": 1}


def test_long_checklist_is_a_failure_not_trimmed():
    judge, _ = _client([_reply('{"met": [true, false, true]}')])
    result = judge.evaluate_checklist(["a", "b"], "task", "answer")
    assert isinstance(result, JudgeError)
    assert result.kind == "checklist_length"


def test_checklist_of_the_right_length_is_unchanged():
    judge, _ = _client([_reply('{"met": [true, false]}')])
    assert judge.evaluate_checklist(["a", "b"], "task", "answer") == [True, False]


def test_checklist_truncated_and_unparsable_kinds():
    judge, _ = _client([_reply('{"met": [true, ', finish="length")])
    result = judge.evaluate_checklist(["a", "b"], "task", "answer")
    assert isinstance(result, JudgeError) and result.kind == "truncated"
    judge, _ = _client([_reply("both are met")])
    result = judge.evaluate_checklist(["a", "b"], "task", "answer")
    assert isinstance(result, JudgeError) and result.kind == "unparsable"


# --- change 6: recorded per row -----------------------------------------------------------


def test_clean_rubric_row_details_keep_their_keys():
    # A row with nothing to count is stored exactly as before, so re-scores compare.
    judge, _ = _client([])
    sr = score_with_judge(judge, "accuracy", "rubric", "task", "answer", use_averaging=True)
    assert set(sr.details) == {"raw_score", "reasoning", "confidence"}


def test_rubric_row_records_its_counts():
    judge, _ = _client([_reply(VALID), _reply("x", finish="length"), _reply("score: 2")])
    sr = score_with_judge(judge, "accuracy", "rubric", "task", "answer", use_averaging=True)
    assert sr.details["failed_judgments"] == {"truncated": 1, "label": 1}
    assert "error" not in sr.details


def test_failed_rubric_row_records_its_counts(monkeypatch):
    _no_sleep(monkeypatch)
    judge, _ = _client([httpx.Response(400, json=OVERFLOW_BODY)] * 3)
    sr = score_with_judge(judge, "accuracy", "rubric", "task", "answer", use_averaging=True)
    assert sr.details["error"] == "all_3_runs_failed"
    assert sr.details["failed_judgments"] == {"overflow": 3}


def test_checklist_row_records_its_counts():
    judge, _ = _client([_reply('{"met": [true]}')])
    score, details = score_checklist_with_judge(judge, ["a", "b"], "task", "answer")
    assert score == 0.0
    assert details["error"].startswith("checklist_length")
    assert details["failed_judgments"] == {"checklist_length": 1}


def test_clean_checklist_row_details_keep_their_keys():
    judge, _ = _client([_reply('{"met": [true, false]}')])
    score, details = score_checklist_with_judge(judge, ["a", "b"], "task", "answer")
    assert score == 0.5
    assert set(details) == {"criteria", "met", "unmet"}
