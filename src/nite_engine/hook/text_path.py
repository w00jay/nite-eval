"""The text path: a model that writes its tool calls as text, behind Inspect's model interface.

It is sent what the legacy runner sends such a model: the tool definitions as text at the head of the system
prompt and no `tools` field, and each tool result as a `tool` message holding `<tool_response>` text. Calls are
read from the reply by the legacy parser, `nite_eval.hermes_parser`, with its repairs. A call's id is
`call_<turn>_<index>`, so two runs of one item send the same bytes.

A reply that is not 200 raises `ServerError` with the body, which `task.rejection` reads; it is not retried.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    GenerateConfig,
    ModelAPI,
    ModelCall,
    ModelOutput,
    ModelUsage,
    modelapi,
)
from inspect_ai.tool import ToolCall

from nite_eval.hermes_parser import extract_tool_calls, format_tool_definitions, format_tool_response

if TYPE_CHECKING:
    from inspect_ai.model import ChatMessage
    from inspect_ai.tool import ToolChoice, ToolInfo

READ_TIMEOUT = 900.0


class ServerError(Exception):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"{status_code}: {body}")
        self.status_code, self.body = status_code, body


def schemas_of(tools: list[ToolInfo]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters.model_dump(exclude_none=True),
            },
        }
        for t in tools
    ]


def payload_messages(messages: list[ChatMessage], schemas: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m.role == "system":
            out.append({"role": "system", "content": format_tool_definitions(schemas) + "\n\n" + m.text.rstrip()})
        elif m.role == "tool":
            out.append({"role": "tool", "content": format_tool_response(m.function or "", json.loads(m.text))})
        elif m.role == "assistant":
            out.append({"role": "assistant", "content": (m.metadata or {}).get("raw", m.text)})
        else:
            out.append({"role": m.role, "content": m.text})
    return out


@modelapi(name="nite-text")
class TextPathAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),  # noqa: B008  (Inspect's own signature)
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, [], config)
        self.client = httpx.AsyncClient(timeout=READ_TIMEOUT)

    def should_retry(self, ex: Exception) -> bool:
        return False

    async def generate(
        self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice, config: GenerateConfig
    ) -> tuple[ModelOutput, ModelCall]:
        schemas = schemas_of(tools)
        payload = {
            "model": self.model_name,
            "messages": payload_messages(input, schemas),
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            **(config.extra_body or {}),
        }
        resp = await self.client.post(f"{self.base_url}/chat/completions", json=payload)
        if resp.status_code != 200:
            raise ServerError(resp.status_code, resp.text)
        data = resp.json()
        choice = data["choices"][0]
        raw = choice["message"].get("content") or ""
        parsed = extract_tool_calls(raw, schemas)
        turn = 1 + sum(m.role == "assistant" for m in input)
        calls = [
            ToolCall(id=f"call_{turn}_{i}", function=c.name, arguments=c.arguments)
            for i, c in enumerate(parsed.tool_calls)
        ]
        msg = ChatMessageAssistant(
            content=parsed.text if calls else raw,
            tool_calls=calls or None,
            model=self.model_name,
            source="generate",
            metadata={"raw": raw, "parse_errors": parsed.errors},
        )
        stop = "max_tokens" if choice.get("finish_reason") == "length" else ("tool_calls" if calls else "stop")
        usage = data.get("usage") or {}
        output = ModelOutput(
            model=self.model_name,
            choices=[ChatCompletionChoice(message=msg, stop_reason=stop)],
            usage=ModelUsage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
            ),
        )
        return output, ModelCall.create(request=payload, response=data)
