"""Core data types shared across the browser, agent, storage and UI layers."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

# --------------------------------------------------------------------------- perception


class BBox(BaseModel):
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2


class ElementInfo(BaseModel):
    """One interactive element on the page, addressed by a stable numeric id."""

    id: int
    tag: str
    role: str = ""
    name: str = ""
    type: str | None = None
    value: str | None = None
    placeholder: str | None = None
    href: str | None = None
    options: list[str] | None = None
    checked: bool | None = None
    disabled: bool = False
    sensitive: bool = False
    error: str | None = None
    in_viewport: bool = True
    bbox: BBox | None = None

    @model_validator(mode="before")
    @classmethod
    def _odd_text_dropped(cls, data: Any) -> Any:
        """A page can hand back an object where text belongs (an SVG link's href is one);
        that one detail is dropped rather than the whole page failing to read."""
        if isinstance(data, dict):
            data = dict(data)
            for key in ("type", "value", "placeholder", "href", "error"):
                if data.get(key) is not None and not isinstance(data[key], str):
                    data[key] = None
            for key in ("role", "name"):
                if data.get(key) is not None and not isinstance(data[key], str):
                    data[key] = ""
        return data

    def describe(self) -> str:
        """Compact single-line rendering used in prompts, e.g. ``[4] button "Sign in"``."""
        kind = self.role or self.tag
        if self.type and self.type not in {kind, "text"}:
            kind = f"{kind}:{self.type}"
        parts = [f"[{self.id}] {kind}"]
        if self.name:
            parts.append(f'"{_clip(self.name, 80)}"')
        if self.placeholder and self.placeholder != self.name:
            parts.append(f"placeholder={_clip(self.placeholder, 40)!r}")
        if self.value:
            parts.append("value=<hidden>" if self.sensitive else f"value={_clip(self.value, 60)!r}")
        if self.checked is not None:
            parts.append("checked" if self.checked else "unchecked")
        if self.options:
            parts.append("options=" + "|".join(_clip(o, 30) for o in self.options[:12]))
        if self.href and self.tag == "a":
            parts.append(f"-> {_clip(self.href, 70)}")
        if self.error:
            parts.append(f"invalid={_clip(self.error, 90)!r}")
        if self.disabled:
            parts.append("(disabled)")
        if self.sensitive:
            parts.append("(sensitive)")
        if not self.in_viewport:
            parts.append("(offscreen)")
        return " ".join(parts)


class TabInfo(BaseModel):
    index: int
    url: str
    title: str
    active: bool


def read_elements(raw: list[Any]) -> list[ElementInfo]:
    """The page's elements; one the model can't read is left out, never the whole page."""
    elements: list[ElementInfo] = []
    for item in raw:
        try:
            elements.append(ElementInfo.model_validate(item))
        except ValidationError:
            continue
    return elements


class PageObservation(BaseModel):
    """Everything the agent "sees" at one moment: text view plus an optional screenshot."""

    url: str
    title: str
    tabs: list[TabInfo] = Field(default_factory=list)
    elements: list[ElementInfo] = Field(default_factory=list)
    text: str = ""
    scroll_y: float = 0
    scroll_height: float = 0
    viewport_height: float = 0
    fingerprint: str = ""
    notices: list[str] = Field(default_factory=list, description="Dialogs, downloads, new tabs...")
    consent_button: int | None = Field(
        None, description="Unused: banners are now dismissed before observing."
    )
    visual_elements: int = Field(
        0, description="Unlabelled canvases, frames, videos and big images in the viewport."
    )
    screenshot: bytes | None = Field(default=None, exclude=True, repr=False)
    screenshot_media_type: str = "image/jpeg"
    screenshot_path: str | None = None

    def element(self, element_id: int) -> ElementInfo | None:
        return next((e for e in self.elements if e.id == element_id), None)

    def render(self, max_elements: int, text_chars: int) -> str:
        """Render the observation as compact text for the model."""
        above = int(self.scroll_y)
        below = max(0, int(self.scroll_height - self.scroll_y - self.viewport_height))
        lines = [
            f"URL: {self.url}",
            f"Title: {self.title}",
            f"Scroll: {above}px above, {below}px below the viewport",
        ]
        if len(self.tabs) > 1:
            lines.append(
                "Tabs: "
                + "; ".join(
                    f"{'*' if t.active else ''}{t.index}: {_clip(t.title or t.url, 40)}"
                    for t in self.tabs
                )
            )
        if self.notices:
            lines.append("Notices: " + " | ".join(self.notices))
        shown = self.elements[:max_elements]
        lines.append(f"\nInteractive elements ({len(shown)} of {len(self.elements)}):")
        lines.extend(e.describe() for e in shown) if shown else lines.append("(none found)")
        if self.text:
            lines.append(f"\nVisible text (truncated):\n{_clip(self.text, text_chars)}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- llm


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


class LLMResponse(BaseModel):
    text: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    stop_reason: str | None = None
    model: str = ""


# --------------------------------------------------------------------------- agent


class PlanItem(BaseModel):
    text: str
    status: Literal["pending", "in_progress", "done", "skipped"] = "pending"


class ActionOutcome(BaseModel):
    """The result of executing one tool call."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    message: str
    error_category: str | None = None
    data: Any = None
    target: dict[str, Any] | None = Field(
        None,
        description="The element acted on: id, name, role and bbox (viewport px). Powers walkthroughs.",
    )

    def summary(self) -> str:
        args = {k: v for k, v in self.arguments.items() if k != "status"}
        arg_text = ", ".join(f"{k}={_clip(str(v), 60)!r}" for k, v in args.items())
        mark = "ok" if self.ok else "FAILED"
        return f"{self.tool}({arg_text}) -> {mark}: {_clip(self.message, 240)}"


class StepRecord(BaseModel):
    index: int
    url: str = ""
    title: str = ""
    status: str = Field("", description="Otto's friendly narration for this step.")
    thought: str = ""
    actions: list[ActionOutcome] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    screenshot_path: str | None = None
    duration_ms: int = 0
    error: str | None = None
    started_at: float = Field(default_factory=time.time)


class RunStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    STOPPED = "stopped"
    BUDGET_EXCEEDED = "budget_exceeded"


class RunResult(BaseModel):
    run_id: str
    task: str
    status: RunStatus
    success: bool
    summary: str = ""
    data: Any = None
    steps: int = 0
    usage: Usage = Field(default_factory=Usage)
    duration_s: float = 0.0
    failure_category: str | None = None
    error: str | None = None
    outputs: list[str] = Field(default_factory=list)
    run_dir: str = ""


# --------------------------------------------------------------------------- events

EventType = Literal[
    "run_started",
    "plan",
    "status",
    "observation",
    "frame",
    "action",
    "step_finished",
    "confirm_request",
    "ask_human",
    "user_message",
    "warning",
    "run_finished",
]


class AgentEvent(BaseModel):
    """Streamed to the CLI and web UI so the user can watch Otto work."""

    type: EventType
    run_id: str
    data: dict[str, Any] = Field(default_factory=dict)
    ts: float = Field(default_factory=time.time)


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
