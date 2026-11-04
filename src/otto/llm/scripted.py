"""A deterministic, offline provider that replays a script of tool calls.

It powers the test suite and ``otto demo --offline``, exercising the whole stack (graph,
browser, guardrails, storage) without an API key. Element ids are dynamic, so arguments
may reference elements by visible name: ``{"element_id": "@Email"}`` resolves to the first
element in the current observation whose quoted name contains "Email".
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from typing import Any

from otto.llm.base import Message, TextPart, ToolSpec
from otto.types import LLMResponse, ToolCall, Usage

ScriptStep = Sequence[dict[str, Any]]
_ELEMENT_LINE = re.compile(r'^\[(\d+)\] [^"\n]*"([^"\n]*)"', re.MULTILINE)


class ScriptedProvider:
    def __init__(
        self,
        steps: Sequence[ScriptStep],
        *,
        plan: Sequence[str] = ("Do the task",),
        model: str = "scripted",
        tokens_per_call: int = 1_000,
    ) -> None:
        self.model = model
        self._steps = list(steps)
        self._plan = list(plan)
        self._tokens = tokens_per_call
        self.prompts: list[str] = []

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        prompt = "\n".join(p.text for m in messages for p in m.parts if isinstance(p, TextPart))
        self.prompts.append(prompt)
        names = {t.name for t in tools or []}
        usage = Usage(input_tokens=self._tokens, output_tokens=self._tokens // 10)

        if "submit_plan" in names and len(names) == 1:
            call = ToolCall(id=_id(), name="submit_plan", arguments={"steps": self._plan})
            return LLMResponse(
                tool_calls=[call], usage=usage, model=self.model, stop_reason="tool_use"
            )
        if "extract_result" in names and len(names) == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=_id(), name="extract_result", arguments={"data": {"text": prompt[-500:]}}
                    )
                ],
                usage=usage,
                model=self.model,
            )

        if not self._steps:
            step: ScriptStep = [
                {"tool": "done", "arguments": {"success": False, "summary": "Script exhausted."}}
            ]
        else:
            step = self._steps.pop(0)
        calls = [
            ToolCall(
                id=_id(),
                name=item["tool"],
                arguments=_resolve(item.get("arguments", {}), prompt, item["tool"]),
            )
            for item in step
        ]
        return LLMResponse(
            text="(scripted)",
            tool_calls=calls,
            usage=usage,
            model=self.model,
            stop_reason="tool_use",
        )


def _resolve(arguments: dict[str, Any], prompt: str, tool: str) -> dict[str, Any]:
    out = dict(arguments)
    if tool != "done":
        out.setdefault("status", "Following the script.")
    for key, value in arguments.items():
        if isinstance(value, str) and value.startswith("@"):
            needle = value[1:].lower()
            match = next(
                (
                    int(m.group(1))
                    for m in _ELEMENT_LINE.finditer(prompt)
                    if needle in m.group(2).lower()
                ),
                None,
            )
            if match is None:
                raise LookupError(f"Scripted element {value!r} not found in observation.")
            out[key] = match
    return out


def _id() -> str:
    return "call_" + uuid.uuid4().hex[:10]
