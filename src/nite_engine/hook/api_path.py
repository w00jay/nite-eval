"""The api path: a hosted Anthropic model behind Inspect's own Anthropic model class, with a cap on what it spends.

A local path asks llama-swap; this one asks Anthropic's API, and so it has nothing to load, no chat template and
no context to fit. What it adds to Inspect's class, and nothing else:

- **A cap.** The model is built with `max_cost` dollars and cannot be built without one, nor for a model with no
  price (`api_prices`). Every reply's usage is priced as it arrives, cache fields included. Before the first
  request of an item (a conversation with no assistant turn yet) the cap is checked, and once it is reached that
  request is not sent: `BudgetExceededError`, which the runner records as a harness fault, excluded and owed. So
  an item that has started is finished, and the run stops before the next one.
- **Its own retry rule.** A request is sent again only after a 429, a 529 or an error connecting, never after a
  reply and never after another status. The SDK's own retries are off, so every retry is Inspect's, and each
  attempt is a model call of its own in the log, where the export counts it. A timeout is not retried: the
  request may have been answered and billed.
- **No fallback.** Nothing here names a fallback model, so a refusal comes back as a refusal (`task.py` ends the
  item `refused`) and the model that answers is always the one named.

Request settings, all explicit: the effort level, which is required and is what the run is stored under; prompt
caching off, so that one request's price does not depend on the one before it; one request at a time. No
temperature is sent, because the current models reject it: a hosted run is one sample, not a repeatable one.

The key comes from the environment and only by way of `hook.api_key run`, which marks the environment it makes
(`api_key.WRAPPED_VAR`). Without that mark `make` refuses, so a key exported in a shell, or left in a `.env`, does
not start a run that the leak search would then never follow.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from anthropic import APIConnectionError, APIStatusError, APITimeoutError
from inspect_ai.model import GenerateConfig, Model, ModelOutput, get_model, modelapi
from inspect_ai.model._providers.anthropic import AnthropicAPI, _normalize_stream_error

from nite_engine.hook.api_key import ENV_VAR, WRAPPED_VAR
from nite_engine.hook.api_prices import Budget, price_of

if TYPE_CHECKING:
    from inspect_ai.model import ChatMessage
    from inspect_ai.tool import ToolChoice, ToolInfo

NAME = "nite-api"
PROVIDER = "anthropic"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
RETRIED = (429, 529)
MAX_RETRIES = 4


class CredentialError(RuntimeError):
    """The key is not in the environment, or was not put there by the key wrapper. Nothing has been sent."""


@modelapi(name=NAME)
class HostedAPI(AnthropicAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),  # noqa: B008  (Inspect's own signature)
        max_cost: float | None = None,
        **model_args: Any,
    ):
        if max_cost is None:
            raise ValueError(f"{model_name}: a hosted model is built with max_cost, the dollars it may spend")
        price_of(model_name)  # an unpriced model is refused here, before any request
        self.budget = Budget(float(max_cost))
        self.priced_as = model_name
        super().__init__(model_name, base_url, api_key, config, max_retries=0, **model_args)

    def should_retry(self, ex: BaseException):  # type: ignore[override]
        if isinstance(ex, APIStatusError):
            if _normalize_stream_error(ex).status_code not in RETRIED:
                return False
        elif isinstance(ex, APITimeoutError) or not isinstance(ex, APIConnectionError):
            return False
        return super().should_retry(ex)

    async def generate(self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
                       config: GenerateConfig):  # fmt: skip
        if not any(m.role == "assistant" for m in input):
            self.budget.check()
        result = await super().generate(input, tools, tool_choice, config)
        output = result[0] if isinstance(result, tuple) else result
        usage = output.usage if isinstance(output, ModelOutput) else None  # a failed call is an exception here
        if usage is not None:
            self.budget.charge(self.priced_as, usage.input_tokens, usage.output_tokens,
                               usage.input_tokens_cache_read or 0, usage.input_tokens_cache_write or 0)  # fmt: skip
        return result


def require_wrapped_key() -> None:
    """Refuse unless the key is in the environment and the key wrapper put it there."""
    if not os.environ.get(ENV_VAR):
        raise CredentialError(f"{ENV_VAR} is not set; start the run through `python -m nite_engine.hook.api_key run`")
    if os.environ.get(WRAPPED_VAR) != "1":
        raise CredentialError(f"{ENV_VAR} was not set by `python -m nite_engine.hook.api_key run`; start the run "
                              "through it, so that the leak search follows")  # fmt: skip


def request_config(effort: str) -> GenerateConfig:
    if effort not in EFFORTS:
        raise ValueError(f"effort is one of {', '.join(EFFORTS)}, not {effort!r}")
    return GenerateConfig(effort=effort, cache_prompt=False, max_retries=MAX_RETRIES, max_connections=1)  # type: ignore[arg-type]


def make(name: str, effort: str, max_cost: float, base_url: str | None = None, api_key: str | None = None) -> Model:
    """The hosted model `name` at `effort`, capped at `max_cost` dollars. With no `api_key` given (a test gives
    one, with a stub's `base_url`), the key is the environment's and must have come through the key wrapper."""
    if api_key is None:
        require_wrapped_key()
    return get_model(f"{NAME}/{name}", base_url=base_url, api_key=api_key, config=request_config(effort),
                     max_cost=max_cost)  # fmt: skip


def spent(model: Model) -> dict[str, float]:
    """What a hosted model has spent and its cap, for the launcher's summary."""
    budget = model.api.budget  # type: ignore[attr-defined]
    return {"spent_usd": round(budget.spent_usd, 6), "max_cost_usd": budget.cap_usd}
