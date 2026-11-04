"""Claude via the official Anthropic SDK.

Choices worth knowing about:

* **Prompt caching.** Tools and the system prompt never change during a run, so a cache
  breakpoint on the system prompt caches both. Every step after the first reads them at
  roughly a tenth of the input price.
* **Adaptive thinking with summaries.** Claude 5.x models think adaptively; asking for
  ``display: "summarized"`` gives us a readable reasoning trace for the trajectory log.
  ``effort`` is the cost/quality dial.
* **Refusal fallbacks.** On models that support it, ``fallbacks="default"`` lets the API
  re-run a declined request on Anthropic's recommended fallback model instead of failing.
* **No forced tool choice.** Current models reject ``tool_choice: any``; the system prompt
  tells Claude to always act through tools, and the agent handles a text-only reply.
"""

from __future__ import annotations

import logging
from typing import Any

import anthropic

from otto.config import OttoSettings
from otto.core.retry import retry_async
from otto.errors import LLMError
from otto.llm.base import ImagePart, Message, TextPart, ToolSpec
from otto.llm.pricing import priced
from otto.types import LLMResponse, ToolCall, Usage

log = logging.getLogger(__name__)

# Models that predate adaptive thinking / effort. Everything newer gets both.
_LEGACY_PREFIXES = (
    "claude-3",
    "claude-haiku-4-5",
    "claude-sonnet-4-5",
    "claude-sonnet-4-0",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-opus-4-0",
)
# Models that accept server-side refusal fallbacks in the "default" form.
_FALLBACK_MODELS = ("claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _retryable(exc: BaseException) -> bool:
    if isinstance(
        exc, anthropic.APIConnectionError | anthropic.RateLimitError | anthropic.InternalServerError
    ):
        return True
    return isinstance(exc, anthropic.APIStatusError) and exc.status_code in {
        408,
        409,
        429,
        500,
        502,
        503,
        504,
        529,
    }


class AnthropicProvider:
    def __init__(self, settings: OttoSettings, *, model: str | None = None) -> None:
        self.model = model or settings.model
        self.settings = settings
        kwargs: dict[str, Any] = {"max_retries": 0}  # retries are ours, with jittered backoff
        if settings.api_key:
            kwargs["api_key"] = settings.api_key.get_secret_value()
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
        self.client = anthropic.AsyncAnthropic(**kwargs)
        self._modern = not self.model.startswith(_LEGACY_PREFIXES)
        self._fallbacks = self.model.startswith(_FALLBACK_MODELS) and not settings.base_url

    def _request(
        self, system: str, messages: list[Message], tools: list[ToolSpec] | None, max_tokens: int
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [_to_anthropic(m) for m in messages],
        }
        if tools:
            req["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
            req["tool_choice"] = {"type": "auto"}
        if self._modern:
            req["thinking"] = {"type": "adaptive", "display": "summarized"}
            req["output_config"] = {"effort": self.settings.effort}
        if self._fallbacks:
            req["betas"] = [_FALLBACK_BETA]
            req["fallbacks"] = "default"
        return req

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        req = self._request(system, messages, tools, max_tokens or self.settings.max_output_tokens)

        async def call() -> Any:
            return await self.client.beta.messages.create(**req)

        try:
            response = await retry_async(
                call, attempts=self.settings.agent.llm_retries, is_retryable=_retryable
            )
        except anthropic.APIError as exc:
            raise LLMError(f"Anthropic API error: {exc}") from exc

        text, thinking, calls = [], [], []
        for block in response.content:
            if block.type == "text":
                text.append(block.text)
            elif block.type == "thinking":
                thinking.append(getattr(block, "thinking", "") or "")
            elif block.type == "tool_use":
                calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {}))
                )

        u = response.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        served_by = getattr(response, "model", None) or self.model
        return LLMResponse(
            text="\n".join(t for t in text if t).strip(),
            thinking="\n".join(t for t in thinking if t).strip(),
            tool_calls=calls,
            usage=priced(usage, served_by),
            stop_reason=response.stop_reason,
            model=served_by,
        )


def _to_anthropic(message: Message) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for part in message.parts:
        if isinstance(part, TextPart):
            content.append({"type": "text", "text": part.text})
        elif isinstance(part, ImagePart):
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": part.media_type, "data": part.b64},
                }
            )
    return {"role": message.role, "content": content}
