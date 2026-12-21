"""A judge seed is sent per request, distinct per sample and per retry, or not at all."""

import json
import logging
from pathlib import Path

import httpx
import yaml

from nite_eval.judge import JudgeClient, build_judge

VALID = '{"reasoning": "fine", "score": 4}'


def _client(replies: list[str], seed: int | None) -> tuple[JudgeClient, list[dict]]:
    bodies: list[dict] = []
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        content = queue.pop(0) if queue else VALID
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    judge = JudgeClient(base_url="http://judge/v1", model="m", temperature=0.1, seed=seed)
    judge._client = httpx.Client(transport=httpx.MockTransport(handler))
    return judge, bodies


def test_no_seed_sends_no_seed_key():
    judge, bodies = _client([], seed=None)
    judge.evaluate_with_averaging("accuracy", "rubric", "task", "answer", n_runs=3)
    assert len(bodies) == 3
    assert all("seed" not in b for b in bodies)


def test_each_sample_gets_its_own_seed():
    judge, bodies = _client([], seed=7)
    judge.evaluate_with_averaging("accuracy", "rubric", "task", "answer", n_runs=3)
    # base + sample * max_retries + (attempt - 1), max_retries 3
    assert [b["seed"] for b in bodies] == [7, 10, 13]
    assert all(b["temperature"] == 0.1 for b in bodies)


def test_a_retry_after_an_empty_reply_gets_a_new_seed(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    judge, bodies = _client(["", VALID], seed=7)
    result = judge.evaluate("accuracy", "rubric", "task", "answer")
    assert [b["seed"] for b in bodies] == [7, 8]
    assert result.score == 4


def test_retries_of_a_later_sample_do_not_reuse_an_earlier_samples_seeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    judge, bodies = _client([VALID, "", "", VALID], seed=7)
    judge.evaluate_with_averaging("accuracy", "rubric", "task", "answer", n_runs=2)
    assert [b["seed"] for b in bodies] == [7, 10, 11, 12]


def test_checklist_call_is_seeded_as_sample_zero():
    judge, bodies = _client(['{"met": [true, false]}'], seed=7)
    judge.evaluate_checklist(["a", "b"], "task", "answer")
    assert [b["seed"] for b in bodies] == [7]


def test_build_judge_passes_the_seed_to_both_local_judges():
    routed = build_judge({"base_url": "http://judge/v1", "temperature": 0.1, "seed": 5})
    assert routed._flow.seed == 5 and routed._reward.seed == 5
    assert build_judge({"base_url": "http://judge/v1"})._reward.seed is None


def test_the_shipped_config_seeds_both_local_judges_with_1():
    # The orchestrator hands cfg["judge"] to build_judge as loaded (scoring epoch 6).
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "eval_config.yaml").read_text())
    routed = build_judge(cfg["judge"])
    assert routed._flow.seed == 1 and routed._reward.seed == 1


def test_a_checklist_retry_after_an_empty_reply_is_logged(monkeypatch, caplog):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    judge, bodies = _client(["", '{"met": [true, false]}'], seed=7)
    with caplog.at_level(logging.WARNING, logger="nite_eval.judge"):
        assert judge.evaluate_checklist(["a", "b"], "task", "answer") == [True, False]
    assert [b["seed"] for b in bodies] == [7, 8]
    messages = [r.getMessage() for r in caplog.records]
    assert any("empty content" in m and "attempt 1/3" in m for m in messages), messages
