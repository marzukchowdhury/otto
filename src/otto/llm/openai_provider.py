"""GPT-4o and any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, OpenRouter...).

Local models are often weaker at native tool calling, so if a reply contains no tool calls
but its text holds a JSON object like ``{"tool": "click", "arguments": {...}}`` we parse
that instead. This one fallback makes small local models usable.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import openai

from otto.config import OttoSettings
from otto.core.retry import retry_async
from otto.errors import LLMError
from otto.llm.base import ImagePart, Message, TextPart, ToolSpec
from otto.llm.pricing import priced
from otto.types import LLMResponse, ToolCall, Usage


def _retryable(exc: BaseException) -> bool:
    if isinstance(
        exc, openai.APIConnectionError | openai.RateLimitError | openai.InternalServerError
    ):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code in {
        408,
        409,
        429,
        500,
        502,
        503,
        504,
    }


class OpenAIProvider:
    def __init__(
        self, settings: OttoSettings, *, model: str | None = None, compatible: bool = False
    ) -> None:
        self.model = model or settings.model
        self.settings = settings
        self.compatible = compatible
        kwargs: dict[str, Any] = {"max_retries": 0}
        if settings.api_key:
            kwargs["api_key"] = settings.api_key.get_secret_value()
        elif compatible:
            kwargs["api_key"] = "not-needed"  # most local servers ignore the key
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
        self.client = openai.AsyncOpenAI(**kwargs)

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        limit = min(max_tokens or self.settings.max_output_tokens, 16_000)
        req: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *[_to_openai(m) for m in messages]],
        }
        # Official OpenAI wants max_completion_tokens; most compatible servers still want max_tokens.
        req["max_tokens" if self.compatible else "max_completion_tokens"] = limit
        if tools:
            req["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
            req["tool_choice"] = "auto"

        async def call() -> Any:
            return await self.client.chat.completions.create(**req)

        try:
            response = await retry_async(
                call, attempts=self.settings.agent.llm_retries, is_retryable=_retryable
            )
        except openai.APIError as exc:
            raise LLMError(f"OpenAI API error: {exc}") from exc

        choice = response.choices[0]
        msg = choice.message
        calls = [
            ToolCall(
                id=tc.id or uuid.uuid4().hex[:12],
                name=tc.function.name,
                arguments=_loads(tc.function.arguments),
            )
            for tc in (msg.tool_calls or [])
            if getattr(tc, "function", None)
        ]
        text = msg.content or ""
        if not calls and tools:
            calls = _tool_calls_from_text(text, {t.name for t in tools})

        u = response.usage
        details = getattr(u, "prompt_tokens_details", None) if u else None
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        usage = Usage(
            input_tokens=(u.prompt_tokens - cached) if u else 0,
            output_tokens=u.completion_tokens if u else 0,
            cache_read_tokens=cached,
        )
        return LLMResponse(
            text=text.strip(),
            tool_calls=calls,
            usage=priced(usage, self.model, local=self.compatible),
            stop_reason=choice.finish_reason,
            model=self.model,
        )


def _to_openai(message: Message) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for part in message.parts:
        if isinstance(part, TextPart):
            content.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart):
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{part.media_type};base64,{part.b64}"},
                }
            )
    return {"role": message.role, "content": content}


def _loads(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {"value": value}
    except json.JSONDecodeError:
        return {"_raw": raw}


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _tool_calls_from_text(text: str, known: set[str]) -> list[ToolCall]:
    """Recover ``{"tool": ..., "arguments": {...}}`` (or a list of them) from plain text."""
    match = _JSON_BLOCK.search(text or "")
    if not match:
        return []
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = payload if isinstance(payload, list) else payload.get("actions", [payload])
    calls = []
    for item in items:
        if isinstance(item, dict) and item.get("tool") in known:
            calls.append(
                ToolCall(
                    id=uuid.uuid4().hex[:12],
                    name=item["tool"],
                    arguments=item.get("arguments") or {},
                )
            )
    return calls
