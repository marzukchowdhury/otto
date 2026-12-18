"""OpenAI, OpenRouter and any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio...).

* **openai**: GPT models with an OPENAI_API_KEY.
* **openrouter**: hundreds of models (Claude, Gemini, GPT, Qwen...) behind one key
  (OPENROUTER_API_KEY). Costs come from OpenRouter's own per-request accounting, so budgets
  stay exact whatever the model.
* **openai_compatible**: anything else with an OpenAI-style API. It is only treated as free
  when it runs on this machine (localhost); remote servers are priced, never assumed free.

Local models are often weaker at native tool calling, so if a reply contains no tool calls
but its text holds a JSON object like ``{"tool": "click", "arguments": {...}}`` we parse
that instead. This one fallback makes small local models usable.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any, Literal
from urllib.parse import urlparse

import openai

from otto.config import OPENROUTER_BASE_URL, OttoSettings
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


Kind = Literal["openai", "openrouter", "openai_compatible"]
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def is_local_url(url: str | None) -> bool:
    host = (urlparse(url).hostname or "") if url else ""
    return host in _LOCAL_HOSTS or host.endswith(".localhost")


_HEADER_NAME = re.compile(r"^[A-Za-z0-9-]{1,64}$")


def extra_headers() -> dict[str, str]:
    """``OTTO_EXTRA_HEADERS``: a JSON object of HTTP headers to add to every request, for an
    app whose own server stands in for OpenRouter and wants to know something about the caller
    (its version, say). Anything that isn't a plain name and a short printable value is left
    out, and so are the headers that carry the key or say where the request goes."""
    try:
        raw = json.loads(os.getenv("OTTO_EXTRA_HEADERS") or "{}")
    except ValueError:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for name, value in list(raw.items())[:8]:
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        if not _HEADER_NAME.match(name) or name.lower() in {"authorization", "host", "cookie"}:
            continue
        if not value or len(value) > 200 or not value.isprintable():
            continue
        out[name] = value
    return out


class OpenAIProvider:
    def __init__(
        self,
        settings: OttoSettings,
        *,
        model: str | None = None,
        kind: Kind = "openai",
        compatible: bool | None = None,  # backwards compatible alias for kind="openai_compatible"
    ) -> None:
        if compatible:
            kind = "openai_compatible"
        self.model = model or settings.model
        self.settings = settings
        self.kind = kind
        base_url = settings.base_url or (OPENROUTER_BASE_URL if kind == "openrouter" else None)
        # Free only when the model runs on this machine; a remote "compatible" server costs money.
        self.local = kind == "openai_compatible" and is_local_url(base_url)
        self.compatible = (
            kind != "openai"
        )  # these servers take max_tokens, not max_completion_tokens
        kwargs: dict[str, Any] = {"max_retries": 0}
        if settings.api_key:
            kwargs["api_key"] = settings.api_key.get_secret_value()
        elif kind == "openrouter":
            kwargs["api_key"] = os.getenv("OPENROUTER_API_KEY") or "missing-openrouter-key"
        elif kind == "openai_compatible":
            kwargs["api_key"] = "not-needed"  # most local servers ignore the key
        if base_url:
            kwargs["base_url"] = base_url
        if kind == "openrouter":
            kwargs["default_headers"] = {
                "X-Title": "Otto",
                "HTTP-Referer": "https://github.com/marzukchowdhury/otto",
                **extra_headers(),
            }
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
        if self.kind == "openrouter":
            # Ask OpenRouter to report what this request actually cost.
            req["extra_body"] = {"usage": {"include": True}}
            if self.settings.no_training:
                req["extra_body"]["provider"] = {"data_collection": "deny", "zdr": True}
            if self.model.startswith("anthropic/") and system:
                # Claude through OpenRouter caches nothing unless a breakpoint says where the
                # unchanging part ends. The tools and the system prompt are the same on every
                # call of a run (measured: 51,000 tokens of them, read afresh and paid for in
                # full each time), so the breakpoint goes on the system prompt, which caches
                # both. A cached read costs a tenth, and the reply starts sooner.
                req["messages"][0] = {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
                    ],
                }

        async def call() -> Any:
            return await self.client.chat.completions.create(**req)

        try:
            response = await retry_async(
                call, attempts=self.settings.agent.llm_retries, is_retryable=_retryable
            )
        except openai.APIError as exc:
            name = "OpenRouter" if self.kind == "openrouter" else "OpenAI"
            raise LLMError(f"{name} API error: {exc}") from exc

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
        reported = _reported_cost(u)
        if reported is not None:
            usage = usage.model_copy(update={"cost_usd": reported})
        else:
            usage = priced(usage, self.model, local=self.local)
        return LLMResponse(
            text=text.strip(),
            tool_calls=calls,
            usage=usage,
            stop_reason=choice.finish_reason,
            model=getattr(response, "model", None) or self.model,
        )


def _reported_cost(usage: Any) -> float | None:
    """OpenRouter puts the real charge for a request in ``usage.cost`` (US dollars)."""
    if usage is None:
        return None
    cost = getattr(usage, "cost", None)
    if cost is None:
        extra = getattr(usage, "model_extra", None) or {}
        cost = extra.get("cost")
    try:
        return float(cost) if cost is not None else None
    except (TypeError, ValueError):
        return None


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
