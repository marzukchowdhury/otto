"""Provider-neutral LLM interface.

Otto sends one self-contained request per step (system prompt + one user message holding
the current state and screenshot), so the interface is small: no conversation objects, no
thinking-block replay, and identical behaviour across providers.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from otto.types import LLMResponse


@dataclass
class TextPart:
    text: str
    type: Literal["text"] = "text"


@dataclass
class ImagePart:
    data: bytes
    media_type: str = "image/jpeg"
    type: Literal["image"] = "image"

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode()


Part = TextPart | ImagePart


@dataclass
class Message:
    role: Literal["user", "assistant"]
    parts: list[Part] = field(default_factory=list)

    @classmethod
    def user(cls, *parts: Part | str) -> Message:
        return cls("user", [TextPart(p) if isinstance(p, str) else p for p in parts])


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call. ``parameters`` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@runtime_checkable
class LLMProvider(Protocol):
    model: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Run one model call. Implementations handle retries and fill ``usage.cost_usd``."""
        ...
