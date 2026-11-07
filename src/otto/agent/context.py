"""Runtime dependencies for one run, shared by the graph nodes and tools.

LangGraph state holds only plain, serialisable data (plan, findings, history). Live objects
such as the browser, the LLM client and the stores live here instead.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from otto.browser import ActionExecutor, BrowserSession
from otto.config import OttoSettings
from otto.core.budget import BudgetTracker
from otto.core.controls import RunControls
from otto.core.guardrails import Guardrails
from otto.llm.base import LLMProvider
from otto.storage import MemoryStore, TrajectoryStore
from otto.types import AgentEvent, EventType, LLMResponse, PageObservation, StepRecord


@dataclass
class AgentContext:
    run_id: str
    task: str
    settings: OttoSettings
    llm: LLMProvider
    extraction_llm: LLMProvider
    browser: BrowserSession
    executor: ActionExecutor
    guardrails: Guardrails
    controls: RunControls
    budget: BudgetTracker
    store: TrajectoryStore
    memory: MemoryStore | None
    run_dir: Path
    memories_text: str = ""
    strong_llm: LLMProvider | None = None
    """Takes over after repeated failures or loops (see AgentConfig.escalate_after_failures)."""

    # per-step scratch (not part of graph state because it holds bytes / live objects)
    observation: PageObservation | None = None
    current_step: StepRecord | None = None
    last_response: LLMResponse | None = None
    outputs: list[str] = field(default_factory=list)
    plan_task: asyncio.Task[list[str]] | None = None

    @property
    def outputs_dir(self) -> Path:
        return self.run_dir / "outputs"

    async def emit(self, type: EventType, **data: Any) -> None:
        event = AgentEvent(type=type, run_id=self.run_id, data=data)
        if (
            type != "frame"
        ):  # live frames are for viewers only; step screenshots are saved separately
            self.store.append_event(event)
        await self.controls.emit(event)
