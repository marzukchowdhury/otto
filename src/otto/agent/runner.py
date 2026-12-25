"""Public entry point: :class:`Otto` wires settings, providers, browser and stores into a run."""

from __future__ import annotations

import base64
import logging
import time
from typing import Any

from langgraph.errors import GraphRecursionError

from otto.agent.context import AgentContext
from otto.agent.graph import build_graph, result_from_state
from otto.browser import ActionExecutor, BrowserSession
from otto.config import OttoSettings
from otto.core.budget import BudgetTracker
from otto.core.controls import RunControls
from otto.core.guardrails import Guardrails
from otto.errors import OttoError
from otto.llm import make_provider
from otto.llm.base import LLMProvider
from otto.storage import MemoryStore, TrajectoryStore, new_run_id
from otto.types import RunResult

log = logging.getLogger(__name__)


class Otto:
    """Runs browser tasks.

    Example::

        otto = Otto(OttoSettings(headless=False))
        result = await otto.run("Find the three newest posts on the Playwright blog")
        print(result.summary)

    Pass ``llm`` to use a custom provider (tests use :class:`~otto.llm.scripted.ScriptedProvider`),
    and ``controls`` to watch, pause, steer or approve from a UI.
    """

    def __init__(
        self,
        settings: OttoSettings | None = None,
        *,
        llm: LLMProvider | None = None,
        extraction_llm: LLMProvider | None = None,
        strong_llm: LLMProvider | None = None,
        controls: RunControls | None = None,
    ) -> None:
        self.settings = settings or OttoSettings()
        self._llm = llm
        self._extraction_llm = extraction_llm
        self._strong_llm = strong_llm
        self.controls = controls or RunControls(confirm_policy=self.settings.safety.confirm_policy)
        self.store = TrajectoryStore(self.settings.db_path, self.settings.runs_dir)
        self.memory = MemoryStore(self.settings.db_path)

    async def run(
        self,
        task: str,
        *,
        start_url: str | None = None,
        workflow: str | None = None,
        tags: list[str] | None = None,
        settings: OttoSettings | None = None,
    ) -> RunResult:
        """Run one task to completion (or until a budget, a stop request or an error ends it)."""
        s = settings or self.settings
        llm = self._llm or make_provider(s)
        extraction = self._extraction_llm or (
            make_provider(s, model=s.extraction_model) if s.extraction_model else llm
        )
        strong = self._strong_llm
        if strong is None and self._llm is None and (name := s.resolved_strong_model()):
            try:
                strong = make_provider(s, model=name)
            except Exception as exc:  # escalation is a bonus; never fail the run over it
                log.warning("no escalation model (%s): %s", name, exc)
        self.controls.confirm_policy = s.safety.confirm_policy

        run_id = new_run_id()
        run_dir = self.store.start_run(run_id, task, workflow=workflow, model=llm.model, tags=tags)
        guardrails = Guardrails(s.safety)
        budget = BudgetTracker(s.budget)
        memories = ""
        if s.memory.enabled and s.memory.top_k:
            found = self.memory.search(s.memory.scope, task, s.memory.top_k)
            memories = "\n".join(m.render() for m in found)

        started = time.time()
        state: dict[str, Any] = {}
        async with BrowserSession(s, guardrails, downloads_dir=run_dir / "downloads") as browser:
            ctx = AgentContext(
                run_id=run_id,
                task=task,
                settings=s,
                llm=llm,
                extraction_llm=extraction,
                browser=browser,
                executor=ActionExecutor(browser, guardrails),
                guardrails=guardrails,
                controls=self.controls,
                budget=budget,
                store=self.store,
                memory=self.memory,
                run_dir=run_dir,
                memories_text=memories,
                strong_llm=strong,
            )
            if self.controls.want_frames:

                async def frame(jpeg: bytes) -> None:
                    await ctx.emit("frame", image=base64.b64encode(jpeg).decode())

                ctx.executor.frame_hook = frame
            await ctx.emit(
                "run_started",
                task=task,
                model=llm.model,
                workflow=workflow,
                run_dir=str(run_dir),
                budget=budget.snapshot(),
                memories=memories,
            )
            await browser.overlay("status", "Hi! I'm getting started…")
            if start_url:
                try:
                    await browser.navigate(start_url)
                except OttoError as exc:
                    await ctx.emit("warning", message=f"Could not open the start page: {exc}")

            graph = build_graph(ctx)
            initial = {
                "task": task,
                "plan": [],
                "findings": {},
                "history": [],
                "final": None,
                "halt": None,
            }
            try:
                state = await graph.ainvoke(
                    initial, {"recursion_limit": s.budget.max_steps * 4 + 25}
                )
            except GraphRecursionError:
                state = {
                    "halt": {
                        "status": "budget_exceeded",
                        "reason": "graph recursion limit",
                        "category": "budget_exceeded",
                    }
                }
            except Exception as exc:  # last line of defence: never lose the trajectory
                log.exception("run %s crashed", run_id)
                state = {
                    "halt": {
                        "status": "failed",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "category": "crash",
                    }
                }

            result = result_from_state(ctx, state, started)
            await browser.overlay(
                "status", "All done!" if result.success else "I stopped. See my summary."
            )
            if self.controls.leave_open is not None and self.controls.leave_open(result):
                self.controls.left_open = await browser.leave_open()

        self.store.finish_run(result)
        await ctx.emit("run_finished", result=result.model_dump(mode="json"))
        return result
