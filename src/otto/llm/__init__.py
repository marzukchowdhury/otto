"""LLM providers behind one small interface (see :mod:`otto.llm.base`)."""

from __future__ import annotations

from otto.config import OttoSettings
from otto.llm.base import ImagePart, LLMProvider, Message, TextPart, ToolSpec


def make_provider(settings: OttoSettings, *, model: str | None = None) -> LLMProvider:
    """Build the provider implied by ``settings`` (or a specific ``model``)."""
    name = settings.resolved_provider(model)
    if name == "anthropic":
        from otto.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(settings, model=model)
    if name in {"openai", "openai_compatible"}:
        from otto.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(settings, model=model, compatible=name == "openai_compatible")
    raise ValueError(f"Provider {name!r} must be constructed directly (e.g. ScriptedProvider).")


__all__ = ["ImagePart", "LLMProvider", "Message", "TextPart", "ToolSpec", "make_provider"]
