"""Web UI backend.

One run at a time (one browser). Events fan out to every connected page over SSE, and a page
that connects mid-run first receives the run's events so far, so refreshing never loses the
thread. Approvals and questions from the agent become cards in the UI and are answered via
POST endpoints that resolve the waiting future.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from otto.agent.runner import Otto
from otto.config import OttoSettings
from otto.core.controls import RunControls
from otto.demo_site import DemoSite
from otto.report import render_run_html
from otto.storage import TrajectoryStore
from otto.types import AgentEvent, RunResult
from otto.workflows import list_workflows, load_workflow

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    task: str = ""
    workflow: str | None = None
    inputs: dict[str, str] = Field(default_factory=dict)
    start_url: str | None = None
    model: str | None = None
    max_steps: int | None = None
    max_cost_usd: float | None = None
    offline_demo: bool = False


class ControlRequest(BaseModel):
    action: str  # pause | resume | stop | message
    text: str = ""


class AnswerRequest(BaseModel):
    approved: bool | None = None
    text: str | None = None


class RunManager:
    def __init__(self, settings: OttoSettings) -> None:
        self.settings = settings
        self.store = TrajectoryStore(settings.db_path, settings.runs_dir)
        self.subscribers: set[asyncio.Queue[AgentEvent]] = set()
        self.backlog: list[AgentEvent] = []
        self.task: asyncio.Task[RunResult] | None = None
        self.controls: RunControls | None = None
        self.pending: asyncio.Future[Any] | None = None
        self.demo_site: DemoSite | None = None
        self._crash_note: asyncio.Future[None] | None = None

    @property
    def busy(self) -> bool:
        return self.task is not None and not self.task.done()

    async def broadcast(self, event: AgentEvent) -> None:
        if event.type != "frame":
            self.backlog.append(event)
        for queue in list(self.subscribers):
            with suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    async def _wait_for_user(self) -> Any:
        self.pending = asyncio.get_running_loop().create_future()
        try:
            return await self.pending
        finally:
            self.pending = None

    async def confirm(self, action: str, reason: str) -> bool:
        return bool(await self._wait_for_user())  # the UI shows the confirm_request event as a card

    async def ask(self, question: str) -> str | None:
        answer = await self._wait_for_user()
        return str(answer) if answer else None

    def ensure_demo_site(self) -> DemoSite:
        if self.demo_site is None:
            self.demo_site = DemoSite().start()
        return self.demo_site

    async def start(self, req: RunRequest) -> None:
        if self.busy:
            raise HTTPException(409, "Otto is already working on something.")
        s = self.settings
        update: dict[str, Any] = {}
        if req.model:
            update["model"] = req.model
        budget = {
            k: v
            for k, v in {"max_steps": req.max_steps, "max_cost_usd": req.max_cost_usd}.items()
            if v
        }
        update["budget"] = s.budget.model_copy(update=budget)
        s = s.model_copy(update=update)

        task, start_url, wf_name, llm = req.task.strip(), req.start_url, None, None
        if req.offline_demo or req.workflow == "demo_tour":
            req.workflow = "demo_tour"
            req.inputs = {"site": self.ensure_demo_site().url}
        if req.workflow:
            wf = load_workflow(req.workflow, s)
            try:
                task = wf.render_task(req.inputs) + (
                    f"\n\nAdditional instructions: {req.task}" if req.task else ""
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            start_url = start_url or wf.render_start_url(req.inputs)
            s = wf.apply(s, req.inputs)
            wf_name = wf.name
        if req.offline_demo:
            from otto.demo_site.scripted_demo import demo_provider

            llm = demo_provider()
        if not task:
            raise HTTPException(422, "Tell Otto what to do.")
        if llm is None and not _has_key(s):
            raise HTTPException(
                400, "No API key found for this model. Add one to .env, or try the offline demo."
            )

        self.backlog = []
        controls = RunControls(
            confirm_policy=s.safety.confirm_policy,
            confirm_handler=self.confirm,
            ask_handler=self.ask,
        )
        controls.want_frames = True
        controls.subscribe(self.broadcast)
        self.controls = controls
        otto = Otto(s, llm=llm, controls=controls)
        self.task = asyncio.create_task(otto.run(task, start_url=start_url, workflow=wf_name))
        self.task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task[RunResult]) -> None:
        if task.cancelled():
            return
        if exc := task.exception():
            log.error("run failed: %s", exc)
            event = AgentEvent(type="warning", run_id="", data={"message": f"Run crashed: {exc}"})
            self._crash_note = asyncio.ensure_future(self.broadcast(event))


def _has_key(s: OttoSettings) -> bool:
    env = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }.get(s.resolved_provider())
    return env is None or bool(s.api_key or os.getenv(env))


def create_app(settings: OttoSettings | None = None) -> FastAPI:
    settings = settings or OttoSettings()
    manager = RunManager(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        if manager.controls:
            manager.controls.stop()
        if manager.demo_site:
            manager.demo_site.stop()

    app = FastAPI(title="Otto", docs_url="/api/docs", lifespan=lifespan)
    app.state.manager = manager

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/config")
    async def config() -> dict[str, Any]:
        return {
            "model": settings.model,
            "has_key": _has_key(settings),
            "budget": settings.budget.model_dump(),
            "busy": manager.busy,
        }

    @app.get("/api/workflows")
    async def workflows() -> list[dict[str, Any]]:
        return [
            {
                "name": w.name,
                "title": w.title,
                "description": w.description,
                "inputs": {k: v.model_dump() for k, v in w.inputs.items()},
            }
            for w in list_workflows(settings).values()
        ]

    @app.post("/api/runs")
    async def start_run(req: RunRequest) -> dict[str, Any]:
        await manager.start(req)
        return {"ok": True}

    @app.post("/api/control")
    async def control(req: ControlRequest) -> dict[str, Any]:
        c = manager.controls
        if c is None or not manager.busy:
            raise HTTPException(409, "Nothing is running.")
        if req.action == "pause":
            c.pause()
        elif req.action == "resume":
            c.resume()
        elif req.action == "stop":
            c.stop()
            if manager.pending and not manager.pending.done():
                manager.pending.set_result(None)
        elif req.action == "message":
            c.send_message(req.text)
            if manager.backlog:
                await manager.broadcast(
                    AgentEvent(
                        type="user_message",
                        run_id=manager.backlog[0].run_id,
                        data={"message": req.text, "queued": True},
                    )
                )
        else:
            raise HTTPException(422, f"Unknown action {req.action!r}")
        return {"ok": True, "paused": c.paused}

    @app.post("/api/answer")
    async def answer(req: AnswerRequest) -> dict[str, Any]:
        if manager.pending is None or manager.pending.done():
            raise HTTPException(409, "Otto isn't waiting for an answer.")
        manager.pending.set_result(req.approved if req.approved is not None else req.text)
        return {"ok": True}

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        queue: asyncio.Queue[AgentEvent] = asyncio.Queue(maxsize=500)
        backlog = list(manager.backlog)
        manager.subscribers.add(queue)

        async def stream() -> Any:
            try:
                for event in backlog:
                    yield f"data: {event.model_dump_json()}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15)
                        yield f"data: {event.model_dump_json()}\n\n"
                    except TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                manager.subscribers.discard(queue)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/api/runs")
    async def runs(limit: int = 30) -> list[dict[str, Any]]:
        return manager.store.list_runs(limit)

    @app.get("/api/runs/{run_id}/report", response_class=HTMLResponse)
    async def report(run_id: str) -> str:
        run = manager.store.get_run(run_id)
        if not run:
            raise HTTPException(404, "No such run.")
        return render_run_html(run)

    @app.get("/api/file")
    async def file(path: str) -> FileResponse:
        """Serve a screenshot or output file, but only from inside the runs folder."""
        target = Path(path).resolve()
        if not target.is_relative_to(settings.runs_dir.resolve()) or not target.is_file():
            raise HTTPException(404, "Not found.")
        return FileResponse(target)

    @app.get("/api/stats")
    async def stats() -> dict[str, Any]:
        return json.loads(json.dumps(manager.store.stats(), default=str))

    return app
