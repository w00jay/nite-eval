"""What `score_task` hands the judges, end to end through the real prompt builder.

The judges are real JudgeClient instances with the HTTP call replaced, so these
tests see the exact prompt each criterion would have sent. That is what
"byte-identical" has to mean: not that a helper returned the same string, but
that the judge input did not change.
"""

from nite_eval.conversation_runner import ConversationResult, TurnResult
from nite_eval.hermes_parser import extract_tool_calls
from nite_eval.judge import JudgeClient, JudgeResult, RoutedJudgeClient
from nite_eval.judge_text import FINAL_LABEL
from nite_eval.orchestrator import EVIDENCE_DIMENSIONS, score_task
from nite_eval.rubrics import get_rubric
from nite_eval.task_loader import TaskDefinition

CALL = '<tool_call>\n{"name": "check_dependency", "arguments": {"pkg": "x"}}\n</tool_call>'
WRITE = '<tool_call>\n{"name": "write_file", "arguments": {"path": "a.py", "content": "x = 1"}}\n</tool_call>'
PLAN = "## Plan\n" + ("Provision the queue, then size the workers against the limit. " * 90)
CODA = "In summary, the plan above holds. " * 25


class _Capture(JudgeClient):
    """A real JudgeClient whose transport records the prompt instead of sending it."""

    def __init__(self):
        super().__init__(base_url="http://localhost:0", model="capture")
        self.prompts: list[str] = []

    def _call(self, prompt: str, max_retries: int = 3, sample: int = 0):
        self.prompts.append(prompt)
        return JudgeResult(reasoning="ok", score=3.0, raw_response="{}")

    def _call_raw(self, prompt: str, max_retries: int = 3):
        self.prompts.append(prompt)
        return '{"met": [true]}'


def _routed() -> tuple[RoutedJudgeClient, _Capture]:
    cap = _Capture()
    return RoutedJudgeClient(base_url="http://localhost:0", overrides={"*": cap}), cap


def _turn(n: int, response: str) -> TurnResult:
    parsed = extract_tool_calls(response)
    return TurnResult(
        turn=n,
        response=response,
        parsed=parsed,
        tool_responses=[{"name": c.name, "arguments": c.arguments, "result": {"ok": True}} for c in parsed.tool_calls],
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


def _task(dimension: str, tools: list[dict] | None = None) -> TaskDefinition:
    return TaskDefinition(
        id=f"{dimension}_test_01",
        dimension=dimension,
        difficulty="easy",
        description="",
        system_prompt="s",
        tools=tools or [{"type": "function", "function": {"name": "check_dependency"}}],
        user_message="Plan the rollout of the wine pipeline.",
        scoring={
            "specificity": {"method": "judge_rubric", "weight": 0.4},
            "constraint_handling": {"method": "judge_rubric", "weight": 0.3},
            "completeness": {"method": "checklist", "weight": 0.3, "criteria": ["Names a queue"]},
        },
    )


def _expected_prompts(task: TaskDefinition, conv: ConversationResult, response: str) -> list[str]:
    """The prompts today's code builds: every judge sees `response` verbatim."""
    from nite_eval.evidence import build_code_evidence, build_tool_evidence

    judge = _Capture()
    evidence = build_tool_evidence(conv, tools=task.tools)
    code = build_code_evidence(conv, tools=task.tools)
    out = []
    for dim, cfg in task.scoring.items():
        if cfg["method"] == "judge_rubric":
            prompt = judge._build_prompt(
                dim,
                get_rubric(dim),
                task.user_message,
                response,
                evidence if dim in EVIDENCE_DIMENSIONS else "",
                code,
            )
            out.extend([prompt] * 3)
        elif cfg["method"] == "checklist":
            judge.evaluate_checklist(cfg["criteria"], task.user_message, response)
            out.append(judge.prompts.pop())
    return out


def _wine() -> ConversationResult:
    turns = [_turn(1, PLAN + "\n\n" + CALL)] + [_turn(n, CALL) for n in range(2, 6)] + [_turn(6, CODA)]
    return _conv(turns, CODA.strip())


# --- unchanged cases ---


def test_single_turn_answer_judge_input_is_byte_identical():
    conv = _conv([_turn(1, CODA)], CODA.strip())
    task = _task("planning")
    judge, cap = _routed()
    score_task(task, conv, judge)
    assert cap.prompts == _expected_prompts(task, conv, conv.final_response)


def test_narration_only_earlier_turns_judge_input_is_byte_identical():
    conv = _conv(
        [_turn(1, "Let me check the dependency first:\n" + CALL), _turn(2, CALL), _turn(3, CODA)],
        CODA.strip(),
    )
    task = _task("planning")
    judge, cap = _routed()
    score_task(task, conv, judge)
    assert cap.prompts == _expected_prompts(task, conv, conv.final_response)


def test_coding_judge_input_is_byte_identical_even_with_substantive_earlier_prose():
    """Coding judges see the code through build_code_evidence; coding narration
    is the noise the 2026-09-06 bug scored."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {"properties": {"path": {}, "content": {}}},
            },
        }
    ]
    conv = _conv([_turn(1, PLAN + WRITE), _turn(2, "Wrote a.py. " * 5)], ("Wrote a.py. " * 5).strip())
    task = _task("coding", tools=tools)
    task.scoring = {"code_quality": {"method": "judge_rubric", "weight": 1.0}}
    judge, cap = _routed()
    score_task(task, conv, judge)
    assert cap.prompts == _expected_prompts(task, conv, conv.final_response)
    assert all("Provision the queue" not in p for p in cap.prompts)


# --- the fix ---


def test_planning_judges_see_the_plan_written_alongside_a_tool_call():
    judge, cap = _routed()
    score_task(_task("planning"), _wine(), judge)
    assert cap.prompts
    for prompt in cap.prompts:
        assert "[Written in turn 1, alongside a tool call]" in prompt
        assert "Provision the queue" in prompt
        assert FINAL_LABEL in prompt


def test_the_final_answer_survives_the_judges_own_truncation():
    """The assembled text is fitted to the room the judge actually leaves, so
    `_fit_budget` and MAX_RESPONSE_CHARS — which both cut from the tail — never
    reach the final answer that is rendered last."""
    judge, cap = _routed()
    score_task(_task("planning"), _wine(), judge)
    for prompt in cap.prompts:
        response = prompt.split("## Response to Evaluate\n", 1)[-1]
        assert "truncated" not in response.split(FINAL_LABEL, 1)[-1]
        assert CODA.strip() in prompt


def test_evidence_criteria_fit_too():
    """constraint_handling carries tool evidence, which shrinks the room."""
    judge, cap = _routed()
    score_task(_task("planning"), _wine(), judge)
    evidence_prompts = [p for p in cap.prompts if 'scoring "constraint_handling"' in p]
    assert len(evidence_prompts) == 3
    for prompt in evidence_prompts:
        assert "## Tool Results" in prompt
        assert CODA.strip() in prompt


def test_research_and_agentic_also_get_all_turns():
    for dim in ("research", "agentic"):
        judge, cap = _routed()
        score_task(_task(dim), _wine(), judge)
        assert all("[Written in turn 1" in p for p in cap.prompts), dim


def test_contains_check_still_reads_the_final_response():
    """Deterministic criteria are not judges; their input is unchanged."""
    task = _task("planning")
    task.scoring = {"grounding": {"method": "contains_check", "weight": 1.0, "criteria": ["Provision the queue"]}}
    judge, _ = _routed()
    scores, _, _ = score_task(task, _wine(), judge)
    assert scores[0].score == 0.0
