"""The agent loop as a LangGraph state machine.

    START -> plan -> observe -> decide -> act --+--> finish -> END
                       ^                       |
                       |        +-- replan <---+  (stalled: repeated failures or a loop)
                       +--------+--------------+  (normal: look at the page again)

* **plan**    asks the model for a short plan (cheap, no screenshot).
* **observe** waits if paused, checks budget and stop requests, picks up user messages,
              then indexes the page and takes a set-of-marks screenshot.
* **decide**  one model call: state + page + screenshot -> 1..N tool calls.
* **act**     runs the calls through guardrails, records the step, detects loops.
* **replan**  when stuck, asks the planner for a different route.
* **finish**  turns whatever happened (done, budget, stop, error) into a RunResult.

Every route out of a node checks the budget, so a run can never silently overspend.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from otto.agent import prompts
from otto.agent.context import AgentContext
from otto.agent.tools import PAGE_CHANGING, PLAN_TOOL, TOOLS, ToolBox
from otto.errors import LLMError, StoppedByUserError
from otto.llm.base import ImagePart, Message, TextPart
from otto.types import ActionOutcome, RunResult, RunStatus, StepRecord, ToolCall

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    task: str
    plan: list[dict[str, Any]]
    findings: dict[str, Any]
    history: list[dict[str, Any]]
    pending: list[dict[str, Any]]
    user_messages: list[str]
    warnings: list[str]
    consecutive_failures: int
    idle_turns: int
    last_signature: str
    repeat_count: int
    needs_replan: bool
    final: dict[str, Any] | None
    halt: dict[str, str] | None  # {"status": RunStatus, "reason": str, "category": str}


def build_graph(ctx: AgentContext) -> Any:
    toolbox = ToolBox(ctx)
    cfg = ctx.settings.agent
    system = prompts.system_prompt(cfg.max_actions_per_step)

    # ------------------------------------------------------------------ nodes
    async def plan_node(state: AgentState) -> AgentState:
        await ctx.emit("status", message="Thinking about how to tackle this…")
        steps = await _make_plan(ctx, state["task"], context=ctx.memories_text)
        plan = [{"text": s, "status": "pending"} for s in steps]
        if plan:
            plan[0]["status"] = "in_progress"
        await _save_plan(ctx, plan)
        return {"plan": plan}

    async def observe_node(state: AgentState) -> AgentState:
        if ctx.controls.paused:
            await ctx.emit("status", message="Paused. Waiting for you…")
        await ctx.controls.wait_if_paused()
        if ctx.controls.stop_requested:
            return {
                "halt": _halt(
                    RunStatus.STOPPED, "Stopped by the user.", StoppedByUserError.category
                )
            }
        if reason := ctx.budget.exceeded():
            return {"halt": _halt(RunStatus.BUDGET_EXCEEDED, reason, "budget_exceeded")}

        messages = list(state.get("user_messages", []))
        for text in ctx.controls.drain_messages():
            messages.append(text)
            await ctx.emit("user_message", message=text)

        obs = await ctx.browser.observe(screenshot=True)
        ctx.observation = obs
        step_index = ctx.budget.steps + 1
        if obs.screenshot:
            obs.screenshot_path = ctx.store.save_screenshot(ctx.run_id, step_index, obs.screenshot)
            # A clean copy (no marks, no overlay) for human-facing replays and walkthroughs.
            if clean := await ctx.browser.screenshot(hide_overlay=True):
                ctx.store.save_screenshot(ctx.run_id, step_index, clean, suffix="clean")
        await ctx.emit(
            "observation",
            step=step_index,
            url=obs.url,
            title=obs.title,
            screenshot=obs.screenshot_path,
            elements=len(obs.elements),
            notices=obs.notices,
        )
        return {"user_messages": messages}

    async def decide_node(state: AgentState) -> AgentState:
        obs = ctx.observation
        assert obs is not None
        ctx.budget.record_step()
        step = StepRecord(
            index=ctx.budget.steps,
            url=obs.url,
            title=obs.title,
            screenshot_path=obs.screenshot_path,
        )
        ctx.current_step = step

        warnings = list(state.get("warnings", []))
        if ctx.budget.should_wrap_up():
            warnings.append("Budget nearly used up. Wrap up now: call done with what you have.")
        text = prompts.step_prompt(
            task=state["task"],
            plan=state.get("plan", []),
            findings=state.get("findings", {}),
            history=state.get("history", []),
            observation=obs,
            user_messages=state.get("user_messages", []),
            warnings=warnings,
            memories=ctx.memories_text,
            budget_line=ctx.budget.status_line(),
            history_window=cfg.history_window,
            max_elements=cfg.max_elements,
            page_text_chars=cfg.page_text_chars,
            vision=ctx.settings.vision,
        )
        parts: list[TextPart | ImagePart] = [TextPart(text)]
        if ctx.settings.vision and obs.screenshot:
            parts.append(ImagePart(obs.screenshot, obs.screenshot_media_type))

        try:
            response = await ctx.llm.complete(
                system=system, messages=[Message("user", parts)], tools=TOOLS
            )
        except LLMError as exc:
            step.error = str(exc)
            ctx.store.record_step(ctx.run_id, step)
            return {"halt": _halt(RunStatus.FAILED, str(exc), exc.category), "pending": []}

        ctx.last_response = response
        ctx.budget.record_usage(response.usage)
        step.usage = response.usage
        step.thought = response.thinking or response.text
        calls = response.tool_calls[:10]
        step.status = next(
            (str(c.arguments.get("status", "")) for c in calls if c.arguments.get("status")), ""
        )
        if step.status:
            await ctx.emit("status", message=step.status, step=step.index)
            await ctx.browser.overlay("status", step.status)

        # Warnings were shown once; user messages stay visible because they are standing instructions.
        update: AgentState = {"pending": [c.model_dump() for c in calls], "warnings": []}
        if not calls:
            idle = state.get("idle_turns", 0) + 1
            update["idle_turns"] = idle
            if response.stop_reason == "refusal":
                update["halt"] = _halt(
                    RunStatus.FAILED, "The model declined this request.", "refusal"
                )
            elif idle >= 2:
                update["halt"] = _halt(
                    RunStatus.FAILED, "The model stopped calling tools.", "no_action"
                )
            else:
                update["warnings"] = [
                    "You replied without a tool call. Always act through tools; call done when finished."
                ]
            step.error = "no tool calls"
            ctx.store.record_step(ctx.run_id, step)
        else:
            update["idle_turns"] = 0
        return update

    async def act_node(state: AgentState) -> AgentState:
        step = ctx.current_step
        assert step is not None
        started = time.monotonic()
        calls = [ToolCall.model_validate(c) for c in state.get("pending", [])]
        findings = dict(state.get("findings", {}))
        plan = list(state.get("plan", []))
        final: dict[str, Any] | None = None
        outcomes: list[ActionOutcome] = []

        limit = cfg.max_actions_per_step
        for i, call in enumerate(calls):
            if ctx.controls.stop_requested:
                break
            if i >= limit and call.name != "done":  # a trailing done() is always allowed
                outcomes.append(
                    ActionOutcome(
                        tool="(batch)",
                        ok=False,
                        error_category="skipped",
                        message=f"Skipped {len(calls) - i} action(s) over the limit of {limit} per step. Do them next.",
                    )
                )
                break
            outcome = await toolbox.execute(call)
            outcomes.append(outcome)
            await ctx.executor.send_frame()
            await ctx.emit(
                "action",
                step=step.index,
                tool=call.name,
                ok=outcome.ok,
                target=outcome.target,
                message=outcome.message,
                arguments={k: v for k, v in call.arguments.items() if k != "status"},
            )
            effects = outcome.data if isinstance(outcome.data, dict) else {}
            if finding := effects.get("finding"):
                findings[str(finding["key"])] = {
                    "value": finding["value"],
                    "source": finding.get("source"),
                }
            if "plan" in effects:
                plan = effects["plan"]
                await _save_plan(ctx, plan)
            if "final" in effects:
                final = effects["final"]
                break
            if not outcome.ok or call.name in PAGE_CHANGING:
                if len(outcomes) < len(calls):
                    outcomes.append(
                        ActionOutcome(
                            tool="(batch)",
                            ok=False,
                            error_category="skipped",
                            message=f"Skipped {len(calls) - len(outcomes)} remaining action(s): "
                            "the page may have changed, so look again before continuing.",
                        )
                    )
                break

        real = [o for o in outcomes if o.tool != "(batch)"]
        all_failed = bool(real) and all(not o.ok for o in real)
        failures = state.get("consecutive_failures", 0) + 1 if all_failed else 0

        # Loop detection: the same action(s) on an unchanged page, again and again.
        signature = json.dumps(
            [[c.name, {k: v for k, v in c.arguments.items() if k != "status"}] for c in calls],
            sort_keys=True,
        )
        fingerprint = ctx.observation.fingerprint if ctx.observation else ""
        signature = f"{fingerprint}|{signature}"
        repeats = (
            state.get("repeat_count", 0) + 1 if signature == state.get("last_signature") else 0
        )
        warnings: list[str] = []
        looping = repeats >= cfg.loop_window - 1
        if looping:
            warnings.append(
                "You are repeating the same action on an unchanged page. Try a different approach."
            )
        if all_failed:
            warnings.append(f"Your last action failed ({real[-1].message[:200]}).")

        step.actions = outcomes
        step.duration_ms = int((time.monotonic() - started) * 1000)
        ctx.store.record_step(ctx.run_id, step)
        history = [
            *state.get("history", []),
            {
                "index": step.index,
                "url": step.url,
                "status": step.status,
                "actions": [o.summary() for o in outcomes],
            },
        ]
        await ctx.emit(
            "step_finished", step=step.index, budget=ctx.budget.snapshot(), ok=not all_failed
        )

        update: AgentState = {
            "pending": [],
            "findings": findings,
            "plan": plan,
            "history": history,
            "final": final,
            "consecutive_failures": failures,
            "last_signature": signature,
            "repeat_count": repeats,
            "warnings": warnings,
            "needs_replan": final is None and (failures >= cfg.replan_after_failures or looping),
        }
        if final is None and ctx.controls.stop_requested:
            update["halt"] = _halt(
                RunStatus.STOPPED, "Stopped by the user.", StoppedByUserError.category
            )
        elif final is None and (reason := ctx.budget.exceeded()):
            update["halt"] = _halt(RunStatus.BUDGET_EXCEEDED, reason, "budget_exceeded")
        return update

    async def replan_node(state: AgentState) -> AgentState:
        await ctx.emit("status", message="That didn't work. Rethinking my approach…")
        recent = prompts.render_history(state.get("history", []), 6)
        context = (
            f"{prompts.REPLAN_NOTE}\n\nCurrent plan:\n{prompts.render_plan(state.get('plan', []))}\n\n"
            f"Recent steps:\n{recent}\n\nFindings:\n{prompts.render_findings(state.get('findings', {}))}"
        )
        steps = await _make_plan(ctx, state["task"], context=context)
        if not steps:
            return {"needs_replan": False, "consecutive_failures": 0, "repeat_count": 0}
        plan = [{"text": s, "status": "pending"} for s in steps]
        plan[0]["status"] = "in_progress"
        await _save_plan(ctx, plan)
        return {
            "plan": plan,
            "needs_replan": False,
            "consecutive_failures": 0,
            "repeat_count": 0,
            "warnings": [
                *state.get("warnings", []),
                "You have a revised plan. Take a different route than before.",
            ],
        }

    async def finish_node(state: AgentState) -> AgentState:
        return {}

    # ------------------------------------------------------------------ routing
    def after_observe(state: AgentState) -> Literal["decide", "finish"]:
        return "finish" if state.get("halt") else "decide"

    def after_decide(state: AgentState) -> Literal["act", "observe", "finish"]:
        if state.get("halt"):
            return "finish"
        return "act" if state.get("pending") else "observe"

    def after_act(state: AgentState) -> Literal["finish", "replan", "observe"]:
        if state.get("final") or state.get("halt") or ctx.controls.stop_requested:
            return "finish"
        if state.get("needs_replan"):
            return "replan"
        return "observe"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("observe", observe_node)
    graph.add_node("decide", decide_node)
    graph.add_node("act", act_node)
    graph.add_node("replan", replan_node)
    graph.add_node("finish", finish_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "observe")
    graph.add_conditional_edges("observe", after_observe)
    graph.add_conditional_edges("decide", after_decide)
    graph.add_conditional_edges("act", after_act)
    graph.add_edge("replan", "observe")
    graph.add_edge("finish", END)
    return graph.compile()


# ---------------------------------------------------------------------- helpers
async def _make_plan(ctx: AgentContext, task: str, *, context: str = "") -> list[str]:
    if ctx.budget.exceeded():
        return []
    prompt = f"Task: {task}"
    if ctx.observation is not None:
        prompt += f"\n\nCurrent page: {ctx.observation.url} ({ctx.observation.title})"
    if context:
        prompt += f"\n\n{context}"
    try:
        response = await ctx.llm.complete(
            system=prompts.PLANNER_SYSTEM,
            messages=[Message.user(prompt)],
            tools=[PLAN_TOOL],
            max_tokens=4_000,
        )
    except LLMError as exc:
        log.warning("planning failed, continuing without a plan: %s", exc)
        return []
    ctx.budget.record_usage(response.usage)
    call = next((c for c in response.tool_calls if c.name == "submit_plan"), None)
    steps = call.arguments.get("steps", []) if call else []
    if not steps and response.text:  # tolerate a plain numbered list
        steps = [
            line.lstrip("0123456789.-) ").strip()
            for line in response.text.splitlines()
            if line.strip()
        ]
    return [str(s).strip() for s in steps if str(s).strip()][:10]


async def _save_plan(ctx: AgentContext, plan: list[dict[str, Any]]) -> None:
    from otto.types import PlanItem

    ctx.store.update_plan(ctx.run_id, [PlanItem.model_validate(p) for p in plan])
    await ctx.emit("plan", steps=plan)


def _halt(status: RunStatus, reason: str, category: str) -> dict[str, str]:
    return {"status": status.value, "reason": reason, "category": category}


def result_from_state(ctx: AgentContext, state: AgentState, started: float) -> RunResult:
    """Translate the final graph state into a RunResult, degrading gracefully."""
    final = state.get("final")
    halt = state.get("halt")
    findings = state.get("findings", {})
    common = {
        "run_id": ctx.run_id,
        "task": ctx.task,
        "steps": ctx.budget.steps,
        "usage": ctx.budget.usage,
        "duration_s": round(time.time() - started, 2),
        "outputs": list(ctx.outputs),
        "run_dir": str(ctx.run_dir),
    }
    if final is not None:
        success = bool(final.get("success"))
        data = final.get("data")
        if data is None and findings:
            data = {"findings": findings}
        return RunResult(
            status=RunStatus.SUCCEEDED if success else RunStatus.FAILED,
            success=success,
            summary=final.get("summary", ""),
            data=data,
            failure_category=None if success else "agent_gave_up",
            **common,
        )
    halt = halt or _halt(RunStatus.FAILED, "The run ended unexpectedly.", "unknown")
    partial = (
        f" Here's what I found before stopping:\n{prompts.render_findings(findings)}"
        if findings
        else ""
    )
    return RunResult(
        status=RunStatus(halt["status"]),
        success=False,
        summary=f"I had to stop: {halt['reason'].rstrip('.')}.{partial}",
        data={"findings": findings} if findings else None,
        failure_category=halt["category"],
        error=halt["reason"],
        **common,
    )
