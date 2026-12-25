"""Run controls: how a human watches, pauses, steers and approves a running agent.

The agent loop only talks to :class:`RunControls`; the CLI and web UI plug in their own
confirm/ask handlers and event sinks. That keeps the agent core UI-agnostic.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from otto.config import ConfirmPolicy
from otto.types import AgentEvent

log = logging.getLogger(__name__)

ConfirmHandler = Callable[[str, str], Awaitable[bool]]
"""``(action_description, reason) -> approved``"""
AskHandler = Callable[[str], Awaitable[str | None]]
"""``question -> answer`` (``None`` when nobody is around to answer)."""
EventSink = Callable[[AgentEvent], Awaitable[None] | None]


class RunControls:
    def __init__(
        self,
        *,
        confirm_policy: ConfirmPolicy = "ask",
        confirm_handler: ConfirmHandler | None = None,
        ask_handler: AskHandler | None = None,
    ) -> None:
        self.confirm_policy = confirm_policy
        self.want_frames = False  # set by UIs that show a live view
        self.confirm_handler = confirm_handler
        self.ask_handler = ask_handler
        # Asked with the run's result when it ends: True leaves the browser open for the user (a
        # form filled in for them to check). It is then here, and whoever set this closes it.
        self.leave_open: Callable[[Any], bool] | None = None
        self.left_open: Any = None
        self._sinks: list[EventSink] = []
        self._running = asyncio.Event()
        self._running.set()
        self._stop_requested = False
        self._messages: list[str] = []

    # ------------------------------------------------------------------ events
    def subscribe(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    async def emit(self, event: AgentEvent) -> None:
        for sink in self._sinks:
            try:
                result = sink(event)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # a broken UI must never kill a run
                log.exception("event sink failed")

    # ------------------------------------------------------------------ pause / stop
    def pause(self) -> None:
        self._running.clear()

    def resume(self) -> None:
        self._running.set()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def stop(self) -> None:
        self._stop_requested = True
        self._running.set()

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested

    async def wait_if_paused(self) -> None:
        await self._running.wait()

    # ------------------------------------------------------------------ steering
    def send_message(self, text: str) -> None:
        """Queue guidance from the user; Otto reads it at the start of its next step."""
        if text.strip():
            self._messages.append(text.strip())

    def drain_messages(self) -> list[str]:
        messages, self._messages = self._messages, []
        return messages

    # ------------------------------------------------------------------ approvals
    async def confirm(self, action: str, reason: str) -> bool:
        if self.confirm_policy == "allow":
            return True
        if self.confirm_policy == "deny" or self.confirm_handler is None:
            return False
        return await self.confirm_handler(action, reason)

    async def ask(self, question: str) -> str | None:
        if self.ask_handler is None:
            return None
        return await self.ask_handler(question)
