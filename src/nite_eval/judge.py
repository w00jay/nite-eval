"""Client for the judge model running on RTX 3060 (port 9091).

Sends rubric-based evaluation prompts to the judge and parses structured responses.
Supports retry with averaging for variance reduction.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)

# The judge runs at --ctx-size 4096 (run_nightly.sh). That is a choice, not a
# memory limit: 16384 fits the 3060 and was measured and held out (CLAUDE.md,
# "The judge's context"). At a conservative 3.2 characters per token, since code
# is denser than prose, 9600 characters is about 3000 tokens of prompt, leaving
# the rest of the window for the reply (judge.max_tokens) and the template.
MAX_PROMPT_CHARS = 9600
# The fixed scaffolding — scale, the absent-work anchor, section headers and the
# JSON instruction — measured at about 1600 characters. The rubric is added on
# top of this because it varies per dimension.
PROMPT_BOILERPLATE_CHARS = 1900

# Match JSON blocks, including nested braces (greedy from first { to last })
JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
# Fallback: extract score from patterns like "score": 4, **Score: 4** or
# "**Score:**\n4" (Flow-Judge, S27: the bold closer sat between colon and digit).
SCORE_FALLBACK_RE = re.compile(r"(?:\"score\"|score)\s*[:=]\s*\**\s*(\d(?:\.\d)?)", re.IGNORECASE)

DEFAULT_JUDGE_URL = "http://127.0.0.1:9091/v1"
# Matches the model name run_nightly.sh serves on DEFAULT_JUDGE_URL. Was
# "selene-1-mini", whose GGUF is gone and which no launcher has served since
# the pipeline moved to the RewardAnything/Flow-Judge pair — so any caller
# relying on this default (scripts/smoke_test.py) was asking port 9091 for a
# model that was not loaded there.
DEFAULT_JUDGE_MODEL = "reward-anything"


# Failed judgments, counted by kind (cut-over 1, change 6). Each is one judge call
# that produced no score: the prompt exceeded the judge's context (`overflow`), the
# reply hit max_tokens (`truncated`, read from finish_reason), no score could be read
# (`unparsable`), HTTP errors outlasted the retries (`transport`), the reply stayed
# empty (`empty`), or a checklist reply answered the wrong number of criteria
# (`checklist_length`). `label` is counted beside them although its score stands:
# the regex fallback read an explicit "score: N" out of a reply with no JSON. It is
# kept (dc57159), but counted, so every such read is visible and under the 2% line.
LABEL_KIND = "label"

# llama-server's error type for a prompt longer than the context (server-common.cpp).
OVERFLOW_ERROR_TYPE = "exceed_context_size_error"


@dataclass
class JudgeResult:
    reasoning: str
    score: float
    raw_response: str
    confidence: float | None = None
    # Counted kinds behind this result: `label` uses, and for an averaged result the
    # samples that failed. Empty when there is nothing to count.
    counts: dict[str, int] = field(default_factory=dict)


@dataclass
class JudgeError:
    error: str
    raw_response: str
    kind: str = ""
    counts: dict[str, int] = field(default_factory=dict)


def _failure(kind: str, error: str, raw: str = "") -> JudgeError:
    return JudgeError(error=error, raw_response=raw, kind=kind, counts={kind: 1})


def _merge_counts(*counts: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in counts:
        for kind, n in c.items():
            out[kind] = out.get(kind, 0) + n
    return out


def _is_overflow(resp: httpx.Response) -> bool:
    if resp.status_code != 400:
        return False
    try:
        err = (resp.json() or {}).get("error") or {}
    except ValueError:
        return False
    return isinstance(err, dict) and err.get("type") == OVERFLOW_ERROR_TYPE


def _extract_json_object(raw: str, required_key: str) -> dict:
    """Find the first JSON object in `raw` containing `required_key`.

    Judges wrap JSON in prose or fences often enough that a bare json.loads on
    the whole response is unreliable.
    """
    for candidate in JSON_BLOCK_RE.findall(raw):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and required_key in parsed:
            return parsed

    parsed = json.loads(raw.strip())
    if not isinstance(parsed, dict) or required_key not in parsed:
        raise ValueError(f"no JSON object with key '{required_key}'")
    return parsed


def _parse_judge_response(raw: str) -> JudgeResult | JudgeError:
    """Extract structured score from judge response.

    Tries multiple strategies:
    1. Find JSON with 'score' key (simple regex for non-nested)
    2. Try parsing the entire response as JSON
    3. Try json.loads on the largest {...} block found via bracket matching
    4. Fallback: extract score from "score": N or "Score: N" patterns
    """
    # Strategy 1: Simple regex for non-nested JSON blocks
    matches = JSON_BLOCK_RE.findall(raw)
    for match in matches:
        try:
            parsed = json.loads(match)
            if "score" in parsed:
                return JudgeResult(
                    reasoning=parsed.get("reasoning", ""),
                    score=float(parsed["score"]),
                    raw_response=raw,
                )
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    # Strategy 2: Try parsing the full response as JSON
    try:
        parsed = json.loads(raw.strip())
        if "score" in parsed:
            return JudgeResult(
                reasoning=parsed.get("reasoning", ""),
                score=float(parsed["score"]),
                raw_response=raw,
            )
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Strategy 3: Bracket-matched extraction for nested JSON
    for i, ch in enumerate(raw):
        if ch == "{":
            depth = 0
            for j in range(i, len(raw)):
                if raw[j] == "{":
                    depth += 1
                elif raw[j] == "}":
                    depth -= 1
                    if depth == 0:
                        block = raw[i : j + 1]
                        try:
                            parsed = json.loads(block)
                            if "score" in parsed:
                                return JudgeResult(
                                    reasoning=parsed.get("reasoning", ""),
                                    score=float(parsed["score"]),
                                    raw_response=raw,
                                )
                        except (json.JSONDecodeError, ValueError, TypeError):
                            pass
                        break

    # Strategy 4: Regex fallback for score patterns in free text
    score_match = SCORE_FALLBACK_RE.search(raw)
    if score_match:
        score = float(score_match.group(1))
        # Extract reasoning as everything before the score
        reasoning = raw[: score_match.start()].strip()
        logger.warning("Used fallback score extraction: %.1f from raw response", score)
        return JudgeResult(
            reasoning=reasoning,
            score=score,
            raw_response=raw,
            counts={LABEL_KIND: 1},
        )

    logger.error("Failed to parse judge response: %s", raw[:200])
    return _failure("unparsable", "no_valid_score_json", raw)


class JudgeClient:
    """Client for the persistent judge model."""

    def __init__(
        self,
        base_url: str = DEFAULT_JUDGE_URL,
        model: str = DEFAULT_JUDGE_MODEL,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: float = 60.0,
        seed: int | None = None,
        chat_template_kwargs: dict | None = None,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        # Cut-over 1, change 1: {"enable_thinking": false} from judge config, sent
        # with every request alongside the server's --reasoning off.
        self.chat_template_kwargs = chat_template_kwargs
        self._client = httpx.Client(timeout=timeout)

    def evaluate(
        self,
        dimension: str,
        rubric: str,
        task_description: str,
        model_response: str,
        evidence: str = "",
        code_evidence: str = "",
        sample: int = 0,
    ) -> JudgeResult | JudgeError:
        """Send a single evaluation request to the judge."""
        prompt = self._build_prompt(dimension, rubric, task_description, model_response, evidence, code_evidence)
        return self._call(prompt, sample=sample)

    def evaluate_with_averaging(
        self,
        dimension: str,
        rubric: str,
        task_description: str,
        model_response: str,
        n_runs: int = 3,
        evidence: str = "",
        code_evidence: str = "",
    ) -> JudgeResult | JudgeError:
        """Run evaluation n times and average scores for variance reduction."""
        results: list[JudgeResult] = []
        errors: list[JudgeError] = []

        for i in range(n_runs):
            result = self.evaluate(
                dimension, rubric, task_description, model_response, evidence, code_evidence, sample=i
            )
            if isinstance(result, JudgeError):
                errors.append(result)
                logger.warning("Judge run %d/%d failed: %s", i + 1, n_runs, result.error)
            else:
                results.append(result)

        # A failed sample used to be averaged away with nothing kept; its kind is
        # now counted on the row even when the other samples score it.
        counts = _merge_counts(*(r.counts for r in results), *(e.counts for e in errors))
        if not results:
            return JudgeError(
                error=f"all_{n_runs}_runs_failed",
                raw_response="; ".join(e.raw_response for e in errors),
                kind=errors[0].kind if errors else "",
                counts=counts,
            )

        avg_score = sum(r.score for r in results) / len(results)
        score_variance = sum((r.score - avg_score) ** 2 for r in results) / len(results) if len(results) > 1 else 0.0

        return JudgeResult(
            reasoning=results[0].reasoning,  # Use first run's reasoning
            score=avg_score,
            raw_response=results[0].raw_response,
            confidence=1.0 - min(score_variance / 2.0, 1.0),  # High variance = low confidence
            counts=counts,
        )

    # Max characters for model response in judge prompt (~1500 tokens ≈ 6000 chars).
    # Leaves room for system prompt (~200 tokens), rubric, task description, and
    # judge output (max_tokens) within the judge's 4096 context window.
    MAX_RESPONSE_CHARS = 6000

    @staticmethod
    def _variable_budget(rubric: str) -> int:
        return MAX_PROMPT_CHARS - PROMPT_BOILERPLATE_CHARS - len(rubric)

    def response_room(self, rubric: str, task_description: str, evidence: str = "", code_evidence: str = "") -> int:
        """How long a response can be before this judge cuts any of it.

        `_fit_budget` trims the response first and `_build_prompt` then caps it
        at MAX_RESPONSE_CHARS, both from the tail. A caller assembling text whose
        last part matters most — the final answer, after earlier turns — fits it
        to this number so neither cut reaches it.
        """
        others = len(task_description) + len(evidence) + len(code_evidence)
        return max(0, min(self.MAX_RESPONSE_CHARS, self._variable_budget(rubric) - others))

    def _fit_budget(
        self, rubric: str, task_description: str, model_response: str, evidence: str, code_evidence: str
    ) -> tuple[str, str, str, str]:
        """Trim the variable blocks so the assembled prompt fits the judge context.

        The per-block caps above are independent, so three full blocks assemble
        to roughly 18000 characters — past the judge's 4096-token window.
        `coding_mcp_hard_01` wrote 67181 characters of file content in one run,
        so this is reachable, not theoretical. The marker appended to a trimmed
        block is not counted against the budget, so the next non-empty block is
        trimmed by its length too.

        Trim order is deliberate: the closing prose goes first. It is the
        model's description of its own work, and scoring that description
        instead of the work is the defect this whole path exists to fix. The
        artifacts — the tool results and the code — are the evidence, and they
        are given up last. The task description is trimmed only if sacrificing
        everything else still is not enough, because without it the judge does
        not know what was asked.
        """
        budget = self._variable_budget(rubric)
        blocks = {
            "response": model_response,
            "evidence": evidence,
            "code": code_evidence,
            "task": task_description,
        }
        for name in ("response", "evidence", "code", "task"):
            over = sum(len(v) for v in blocks.values()) - budget
            if over <= 0:
                break
            if not blocks[name]:
                continue
            keep = max(0, len(blocks[name]) - over)
            blocks[name] = blocks[name][:keep] + "\n\n[... truncated to fit judge context ...]" if keep else ""
        return blocks["response"], blocks["evidence"], blocks["code"], blocks["task"]

    def _build_prompt(
        self,
        dimension: str,
        rubric: str,
        task_description: str,
        model_response: str,
        evidence: str = "",
        code_evidence: str = "",
    ) -> str:
        model_response, evidence, code_evidence, task_description = self._fit_budget(
            rubric, task_description, model_response, evidence, code_evidence
        )

        # Truncate long responses to fit judge context window
        if len(model_response) > self.MAX_RESPONSE_CHARS:
            model_response = (
                model_response[: self.MAX_RESPONSE_CHARS] + "\n\n[... response truncated for evaluation ...]"
            )

        # Criteria like no_hallucination and data_accuracy ask whether the
        # response's facts match what the tools actually returned. Without the
        # tool results the judge can only guess, so those criteria were
        # unjudgeable and previously fell through to a free 1.0.
        evidence_block = ""
        if evidence:
            if len(evidence) > self.MAX_RESPONSE_CHARS:
                evidence = evidence[: self.MAX_RESPONSE_CHARS] + "\n\n[... evidence truncated ...]"
            evidence_block = (
                "\n## Tool Results (ground truth)\n"
                "These are the actual values the tools returned. Any figure in the\n"
                "response that contradicts these, or that appears nowhere in them,\n"
                "is fabricated.\n\n"
                f"{evidence}\n"
            )

        # The files the model actually wrote. Coding criteria were previously
        # scored from the closing prose alone — code is written through
        # write_file calls, which appear nowhere in `model_response` — so the
        # judge was scoring a self-description. Empty when the model wrote
        # nothing, and that emptiness has to reach the prompt as an absence
        # rather than as a missing section, or the judge fills it from the task
        # description: on coding_wine_medium_01 a 22-character response scored
        # 4/5 three times, the reasoning describing an implementation that did
        # not exist.
        code_block = ""
        if code_evidence:
            if len(code_evidence) > self.MAX_RESPONSE_CHARS:
                code_evidence = code_evidence[: self.MAX_RESPONSE_CHARS] + "\n\n[... code truncated ...]"
            code_block = (
                "\n## Code the Model Wrote\n"
                "These are the files the model actually created, and they are the\n"
                "work you are scoring. Judge these, not the summary below.\n\n"
                f"{code_evidence}\n"
            )

        return f"""You are a strict evaluator scoring "{dimension}" on a 5-point scale.

Be critical. Reserve 5 for work with no meaningful gaps, and 1 for clear
failures. Use the full range: 2 and 4 exist for responses that sit between
the anchors, which most do.

## Scoring Scale
1 = Poor — clear failures, major gaps
2 = Weak — meets some requirements, notable gaps
3 = Acceptable — adequate, meets basic requirements
4 = Strong — exceeds requirements, minor gaps only
5 = Excellent — no meaningful gaps

Pick the single integer from 1 to 5 that best fits. Do not default to 3;
if a response is better than "adequate" but short of "strong", score 4.

## Absent Work Scores 1
The task description below states what was asked for. It is NOT evidence that
any of it was done. Score only what the model actually produced.

If the work being scored is missing — no code, no answer, or a response that
merely names a file or restates the request — score 1. Do not reconstruct what
the model "must have meant" from the task description or specification, and do
not credit requirements just because the task listed them.

## Rubric for {dimension}
{rubric}

## Task
{task_description}
{evidence_block}{code_block}
## Response to Evaluate
{model_response}

First write 2-3 sentences of reasoning, then output your score.
Output ONLY valid JSON: {{"reasoning": "your 2-3 sentence analysis", "score": N}}"""

    def _request_body(self, prompt: str, sample: int, attempt: int, max_retries: int) -> dict:
        """The chat request, with a seed when one is configured.

        The seed is `seed + sample * max_retries + (attempt - 1)`: each of the
        averaged samples and each retry gets its own. One seed for all would make
        the 3 samples equal, and a retry after an empty reply would repeat the
        same generation, which is how a greedy run-on failed all 3 attempts.
        """
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            body["seed"] = self.seed + sample * max_retries + (attempt - 1)
        if self.chat_template_kwargs:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        return body

    def _post(self, prompt: str, sample: int, max_retries: int, what: str = "Judge") -> str | JudgeError:
        """One judgment's reply text, or the kind of failure that stopped it.

        HTTP errors and empty replies are retried, each retry on its own seed. An
        overflow is not: the same prompt overflows again. Neither is a truncated
        reply: it is a failure even when a score could be read from the part that
        arrived, because the judge had not finished.
        """
        last: JudgeError = _failure("transport", "")
        for attempt in range(1, max_retries + 1):
            try:
                resp = self._client.post(
                    f"{self.base_url}/chat/completions",
                    json=self._request_body(prompt, sample, attempt, max_retries),
                )
                if _is_overflow(resp):
                    return _failure("overflow", f"overflow: {resp.json()['error'].get('message', '')}"[:300])
                resp.raise_for_status()
            except httpx.HTTPError as e:
                last = _failure("transport", f"http_error: {e}")
                if attempt < max_retries:
                    wait = 5 * attempt
                    logger.warning(
                        "%s call failed (attempt %d/%d), retrying in %ds: %s", what, attempt, max_retries, wait, e
                    )
                    time.sleep(wait)
                    continue
                return last
            choice = resp.json()["choices"][0]
            raw = choice["message"]["content"] or ""
            if choice.get("finish_reason") == "length":
                logger.warning("%s reply truncated at max_tokens=%d", what, self.max_tokens)
                return _failure("truncated", f"truncated: finish_reason=length at max_tokens={self.max_tokens}", raw)
            if raw.strip():
                return raw
            last = _failure("empty", "empty_response")
            if attempt < max_retries:
                wait = 2 * attempt
                logger.warning(
                    "%s returned empty content (attempt %d/%d), retrying in %ds", what, attempt, max_retries, wait
                )
                time.sleep(wait)
        return last

    def _call(self, prompt: str, max_retries: int = 3, sample: int = 0) -> JudgeResult | JudgeError:
        raw = self._post(prompt, sample, max_retries)
        if isinstance(raw, JudgeError):
            return raw
        return _parse_judge_response(raw)

    def evaluate_checklist(
        self,
        criteria: list[str],
        task_description: str,
        model_response: str,
    ) -> list[bool] | JudgeError:
        """Ask the judge which checklist criteria the response actually meets.

        One call for the whole checklist rather than one per criterion. Replaces
        substring matching, which counted a criterion as met if any word longer
        than three characters from it appeared anywhere in the response — so
        "Addresses embedding strategy" was satisfied by the word "strategy".

        Returns a list of booleans aligned with `criteria`.
        """
        if not criteria:
            return []

        numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(criteria))
        prompt = f"""You are checking whether a response addresses specific requirements.

For each numbered requirement, decide whether the response genuinely addresses
it. Mentioning a keyword is not enough — the response must actually cover the
substance of the requirement.

## Task Given To The Model
{task_description}

## Requirements
{numbered}

## Response To Check
{model_response[: self.MAX_RESPONSE_CHARS]}

Output ONLY valid JSON, an object with a "met" array of {len(criteria)} booleans
in the same order as the requirements:
{{"met": [true, false, ...]}}"""

        raw_result = self._call_raw(prompt)
        if isinstance(raw_result, JudgeError):
            return raw_result

        try:
            parsed = _extract_json_object(raw_result, "met")
            met = parsed["met"]
            if not isinstance(met, list):
                raise ValueError("'met' is not a list")
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            return _failure("unparsable", f"checklist_parse_error: {e}", raw_result)

        # A miscounted reply is a failed judgment. It used to be padded with False
        # (or trimmed), which scored criteria the judge never answered as unmet.
        if len(met) != len(criteria):
            return _failure(
                "checklist_length", f"checklist_length: {len(met)} answers for {len(criteria)} criteria", raw_result
            )
        return [bool(x) for x in met]

    def _call_raw(self, prompt: str, max_retries: int = 3) -> str | JudgeError:
        """Send a prompt and return the raw text, for non-score judge calls."""
        return self._post(prompt, 0, max_retries, what="Checklist judge")

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "JudgeClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


# Dimensions routed to Flow-Judge: none since cut-over 1, change 7. It judged
# agentic_wine_medium_01's reasoning_quality and practical_output (16 of 435
# judged rows on the 12-19 night), and change 4 needs the 3060 memory it held.
# Those two criteria now go to RewardAnything with every other rubric criterion.
FLOW_JUDGE_DIMENSIONS: frozenset[str] = frozenset()

DEFAULT_FLOW_JUDGE_MODEL = "flow-judge"
DEFAULT_REWARD_ANYTHING_MODEL = "reward-anything"


class RoutedJudgeClient:
    """Routes evaluation dimensions to a judge model.

    RewardAnything judges every local rubric criterion. A second local judge is
    built only for dimensions named in `flow_judge_dimensions`, empty by default
    since Flow-Judge was retired (cut-over 1, change 7); `overrides` (the
    frontier judge) still take priority.

    Supports both shared-port (llama-swap) and split-port (direct servers)
    configurations via separate base_url per judge.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_JUDGE_URL,
        flow_judge_model: str = DEFAULT_FLOW_JUDGE_MODEL,
        reward_anything_model: str = DEFAULT_REWARD_ANYTHING_MODEL,
        flow_judge_url: str | None = None,
        reward_anything_url: str | None = None,
        flow_judge_dimensions: frozenset[str] = FLOW_JUDGE_DIMENSIONS,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        overrides: dict[str, JudgeClient] | None = None,
        seed: int | None = None,
        chat_template_kwargs: dict | None = None,
    ):
        self._flow_dims = flow_judge_dimensions
        # Dimension → judge, taking priority over the local routing below.
        # The key "*" routes every dimension.
        self._overrides = overrides or {}
        self._flow = (
            JudgeClient(
                base_url=flow_judge_url or base_url,
                model=flow_judge_model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                seed=seed,
                chat_template_kwargs=chat_template_kwargs,
            )
            if flow_judge_dimensions
            else None
        )
        self._reward = JudgeClient(
            base_url=reward_anything_url or base_url,
            model=reward_anything_model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            seed=seed,
            chat_template_kwargs=chat_template_kwargs,
        )

    def _select(self, dimension: str) -> JudgeClient:
        if dimension in self._overrides:
            return self._overrides[dimension]
        if "*" in self._overrides:
            return self._overrides["*"]
        if self._flow is not None and dimension in self._flow_dims:
            return self._flow
        return self._reward

    def evaluate(
        self,
        dimension: str,
        rubric: str,
        task_description: str,
        model_response: str,
        evidence: str = "",
        code_evidence: str = "",
    ) -> JudgeResult | JudgeError:
        """Route to the best judge for this dimension."""
        judge = self._select(dimension)
        logger.debug("Routing %s → %s", dimension, judge.model)
        return judge.evaluate(dimension, rubric, task_description, model_response, evidence, code_evidence)

    def response_room(
        self, dimension: str, rubric: str, task_description: str, evidence: str = "", code_evidence: str = ""
    ) -> int:
        """Response room on the judge this dimension routes to."""
        return self._select(dimension).response_room(rubric, task_description, evidence, code_evidence)

    def checklist_room(self) -> int:
        """Response room on the checklist judge, which keeps the head and drops the rest."""
        return self._select("coverage").MAX_RESPONSE_CHARS

    def evaluate_checklist(
        self,
        criteria: list[str],
        task_description: str,
        model_response: str,
    ) -> list[bool] | JudgeError:
        """Route a checklist check. Coverage is a conservative judgement, so it
        goes to the conservative judge rather than the excellence-recognising one."""
        judge = self._select("coverage")
        return judge.evaluate_checklist(criteria, task_description, model_response)

    def evaluate_with_averaging(
        self,
        dimension: str,
        rubric: str,
        task_description: str,
        model_response: str,
        n_runs: int = 3,
        evidence: str = "",
        code_evidence: str = "",
    ) -> JudgeResult | JudgeError:
        """Route to the best judge for this dimension, with variance reduction."""
        judge = self._select(dimension)
        logger.debug("Routing %s → %s (n=%d)", dimension, judge.model, n_runs)
        return judge.evaluate_with_averaging(
            dimension, rubric, task_description, model_response, n_runs, evidence, code_evidence
        )

    def close(self) -> None:
        if self._flow is not None:
            self._flow.close()
        self._reward.close()
        for judge in {id(j): j for j in self._overrides.values()}.values():
            judge.close()

    def __enter__(self) -> "RoutedJudgeClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class ApiJudgeClient(JudgeClient):
    """Judge backed by a frontier API model.

    Subclasses the local judge so every rubric prompt, budget fit, and score
    parser is shared — only the transport changes. Unlocks dimensions the 8B
    local judges score poorly (and the deferred Arena-Hard-Auto layer), at
    per-call cost, so every call is priced into the same run budget the models
    under test draw from.
    """

    # Frontier context windows are large; the 6000-char truncation exists for a
    # local judge's 4096-token window and would throw away evidence here.
    MAX_RESPONSE_CHARS = 24000

    def __init__(self, backend, max_tokens: int = 1024, tracker=None):
        self._backend = backend
        self.model = backend.model_id
        self.max_tokens = max_tokens
        self._tracker = tracker
        self.base_url = ""
        self.temperature = 0.0

    def _generate(self, prompt: str, max_retries: int) -> str | JudgeError:
        from nite_eval.conversation_runner import Message

        last_error = ""
        last_kind = "transport"
        for attempt in range(1, max_retries + 1):
            try:
                reply = self._backend.generate([Message(role="user", content=prompt)], self.max_tokens)
            except Exception as e:  # SDKs already retry transient errors internally
                logger.warning("API judge %s failed (attempt %d/%d): %s", self.model, attempt, max_retries, e)
                last_error = f"api_error: {e}"
                last_kind = "transport"
                continue
            if self._tracker is not None:
                self._tracker.record(
                    self._backend.model_id, reply.prompt_tokens, reply.completion_tokens, self._backend.provider
                )
            if not reply.text.strip():
                last_error = "empty_response"
                logger.warning("API judge %s returned empty content (attempt %d/%d)", self.model, attempt, max_retries)
                last_kind = "empty"
                continue
            if reply.truncated:
                error = f"truncated: finish_reason=length at max_tokens={self.max_tokens}"
                return _failure("truncated", error, reply.text)
            return reply.text
        return _failure(last_kind, last_error)

    def _call(self, prompt: str, max_retries: int = 3, sample: int = 0) -> JudgeResult | JudgeError:
        raw = self._generate(prompt, max_retries)
        if isinstance(raw, JudgeError):
            return raw
        return _parse_judge_response(raw)

    def _call_raw(self, prompt: str, max_retries: int = 3) -> str | JudgeError:
        return self._generate(prompt, max_retries)

    def close(self) -> None:
        self._backend.close()


def build_judge(judge_cfg: dict, tracker=None) -> RoutedJudgeClient:
    """Construct the judge stack from the `judge:` config block.

    The local RewardAnything judge is the default. An optional `frontier`
    block routes named dimensions (or all of them, via `dimensions: ["*"]`) to
    an API model instead — the prerequisite for Arena-Hard-Auto-style scoring.
    """
    from nite_eval.providers import build_backend

    overrides: dict[str, JudgeClient] = {}
    frontier = judge_cfg.get("frontier")
    if frontier:
        backend = build_backend(
            {
                "name": frontier.get("name", frontier.get("api_model", "frontier-judge")),
                "provider": frontier["provider"],
                "api_model": frontier.get("api_model"),
                "api_key_env": frontier.get("api_key_env"),
                "base_url": frontier.get("base_url"),
                "params": frontier.get("params"),
            }
        )
        if backend is None:
            raise ValueError("judge.frontier must name a non-local provider")
        api_judge = ApiJudgeClient(backend, max_tokens=frontier.get("max_tokens", 1024), tracker=tracker)
        for dimension in frontier.get("dimensions") or ["*"]:
            overrides[dimension] = api_judge
        logger.info("Frontier judge %s handling dimensions: %s", backend.model_id, sorted(overrides))

    return RoutedJudgeClient(
        base_url=judge_cfg["base_url"],
        flow_judge_model=judge_cfg.get("flow_judge_model", DEFAULT_FLOW_JUDGE_MODEL),
        reward_anything_model=judge_cfg.get("reward_anything_model", DEFAULT_REWARD_ANYTHING_MODEL),
        flow_judge_url=judge_cfg.get("flow_judge_url"),
        reward_anything_url=judge_cfg.get("reward_anything_url"),
        temperature=judge_cfg.get("temperature", 0.1),
        max_tokens=judge_cfg.get("max_tokens", 2048),
        overrides=overrides,
        seed=judge_cfg.get("seed"),
        chat_template_kwargs=judge_cfg.get("chat_template_kwargs"),
    )
