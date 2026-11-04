"""Otto's command-line interface.

otto run "Find Linear's pricing and summarise the plans" --headed
otto run -w company_outreach -i company=linear.app -i sender="I'm Sam, ..."
otto demo --offline          # watch a scripted run on the bundled demo site, no API key
otto runs list / show / report
otto eval --trials 3
otto ui                      # friendly web UI with live view, voice and controls
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from otto import __version__
from otto.config import OttoSettings, load_dotenv
from otto.core.controls import RunControls
from otto.types import AgentEvent, RunResult

load_dotenv()  # make API keys in .env visible to the provider SDKs
for _stream in (sys.stdout, sys.stderr):  # legacy Windows consoles default to cp1252
    if hasattr(_stream, "reconfigure") and (_stream.encoding or "").lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8", errors="replace")
app = typer.Typer(
    help="Otto: your friendly browser buddy.", no_args_is_help=True, rich_markup_mode="rich"
)
workflows_app = typer.Typer(help="List, inspect and create workflows.", no_args_is_help=True)
runs_app = typer.Typer(help="Inspect and replay past runs.", no_args_is_help=True)
memory_app = typer.Typer(help="Otto's long-term memory.", no_args_is_help=True)
app.add_typer(workflows_app, name="workflows")
app.add_typer(runs_app, name="runs")
app.add_typer(memory_app, name="memory")
console = Console()


# ---------------------------------------------------------------------- settings
def _settings(
    *,
    model: str | None = None,
    headed: bool | None = None,
    max_steps: int | None = None,
    max_cost: float | None = None,
    allow_domains: list[str] | None = None,
    yes: bool = False,
    no_vision: bool = False,
    effort: str | None = None,
    cdp_url: str | None = None,
    base_url: str | None = None,
) -> OttoSettings:
    s = OttoSettings()
    update: dict[str, Any] = {}
    if model:
        update["model"] = model
    if headed is not None:
        update["headless"] = not headed
    if no_vision:
        update["vision"] = False
    if effort:
        update["effort"] = effort
    if cdp_url:
        update["cdp_url"] = cdp_url
    if base_url:
        update["base_url"] = base_url
    budget = {
        k: v for k, v in {"max_steps": max_steps, "max_cost_usd": max_cost}.items() if v is not None
    }
    safety: dict[str, Any] = {}
    if allow_domains:
        safety["allowed_domains"] = allow_domains
    if yes:
        safety["confirm_policy"] = "allow"
    update["budget"] = s.budget.model_copy(update=budget)
    update["safety"] = s.safety.model_copy(update=safety)
    return s.model_copy(update=update)


# ---------------------------------------------------------------------- live console
class ConsoleBridge:
    """Renders events and lets the user steer from the terminal while Otto works.

    A background thread owns stdin. While Otto waits for an approval or an answer, the next
    line answers it; otherwise ``/pause``, ``/resume`` and ``/stop`` are commands and any
    other text is sent to Otto as guidance.
    """

    def __init__(self, controls: RunControls, *, interactive: bool) -> None:
        self.controls = controls
        self.loop = asyncio.get_running_loop()
        self.pending: asyncio.Future[str] | None = None
        self._last_url = ""
        controls.subscribe(self.render)
        if interactive:
            controls.confirm_handler = self.confirm
            controls.ask_handler = self.ask
            threading.Thread(target=self._read_stdin, daemon=True).start()

    def _read_stdin(self) -> None:
        for line in sys.stdin:
            text = line.strip()
            if self.pending is not None and not self.pending.done():
                self.loop.call_soon_threadsafe(self.pending.set_result, text)
            elif text == "/pause":
                self.controls.pause()
                console.print(
                    "[yellow]Paused.[/] Type /resume to continue, or a message to guide Otto."
                )
            elif text == "/resume":
                self.controls.resume()
                console.print("[green]Resuming.[/]")
            elif text == "/stop":
                self.controls.stop()
                console.print("[red]Stopping after the current action…[/]")
            elif text:
                self.controls.send_message(text)
                console.print(f"[cyan]Got it, I'll take that into account:[/] {text}")

    async def _prompt(self, label: str) -> str:
        self.pending = self.loop.create_future()
        console.print(label, end=" ")
        try:
            return await self.pending
        finally:
            self.pending = None

    async def confirm(self, action: str, reason: str) -> bool:
        console.print(
            Panel(f"[bold]{action}[/]\n{reason}", title="Otto needs your OK", border_style="yellow")
        )
        answer = await self._prompt("[yellow]Allow? [y/N][/]")
        return answer.lower() in {"y", "yes"}

    async def ask(self, question: str) -> str | None:
        console.print(Panel(question, title="Otto has a question", border_style="cyan"))
        answer = await self._prompt("[cyan]Your answer (empty to skip):[/]")
        return answer or None

    def render(self, event: AgentEvent) -> None:
        d = event.data
        t = event.type
        if t == "run_started":
            console.print(
                Panel(
                    f"[bold]{d['task']}[/]\n[dim]model {d['model']} · budget {d['budget']['max_steps']} steps / "
                    f"${d['budget']['max_cost_usd']:.2f}[/]",
                    title="Otto is on it",
                    border_style="magenta",
                )
            )
            if d.get("memories"):
                console.print(f"[dim]Remembering:\n{d['memories']}[/]")
        elif t == "plan":
            console.print("[bold]Plan[/]")
            for i, p in enumerate(d["steps"], 1):
                mark = {
                    "done": "[green]✓[/]",
                    "in_progress": "[magenta]›[/]",
                    "skipped": "[dim]-[/]",
                }.get(p["status"], " ")
                console.print(f"  {mark} {i}. {p['text']}")
        elif t == "status":
            console.print(f"[bold magenta]Otto[/] {d['message']}")
        elif t == "observation":
            if d.get("url") and d["url"] != self._last_url:
                self._last_url = d["url"]
                console.print(f"[dim]   at {d['url'][:100]}[/]")
            for notice in d.get("notices") or []:
                console.print(f"[dim]   note: {notice}[/]")
        elif t == "action":
            mark = "[green]✓[/]" if d["ok"] else "[red]✗[/]"
            console.print(f"   {mark} [dim]{d['tool']}[/] {d['message'][:160]}", highlight=False)
        elif t in {"warning", "user_message"}:
            console.print(f"[yellow]   {d.get('message')}[/]")
        elif t == "step_finished":
            b = d["budget"]
            console.print(
                f"[dim]   step {b['steps']}/{b['max_steps']} · ${b['cost_usd']:.4f} · {b['tokens']:,} tokens[/]"
            )


def _print_result(result: RunResult) -> None:
    color = "green" if result.success else "red"
    body = f"{result.summary}\n\n[dim]{result.status.value} · {result.steps} steps · ${result.usage.cost_usd:.4f} · {result.duration_s:.0f}s[/]"
    console.print(Panel(body, title="Otto's report", border_style=color))
    if result.data:
        text = json.dumps(result.data, indent=2, ensure_ascii=False)
        console.print(Panel(text[:3000], title="Result data", border_style="dim"))
    for path in result.outputs:
        console.print(f"[bold]Saved[/] {path}")
    console.print(f"[dim]Replay: otto runs report {result.run_id} --open[/]")


async def _run_with_console(otto: Any, task: str, **kwargs: Any) -> RunResult:
    interactive = sys.stdin.isatty()
    ConsoleBridge(otto.controls, interactive=interactive)
    if interactive:
        console.print("[dim]Type a message + Enter to guide Otto · /pause · /resume · /stop[/]")
    return await otto.run(task, **kwargs)


# ---------------------------------------------------------------------- commands
@app.command()
def run(
    task: str = typer.Argument(None, help="What you want done, in plain English."),
    workflow: str = typer.Option(
        None, "--workflow", "-w", help="Run a saved workflow by name or path."
    ),
    inputs: list[str] = typer.Option(
        [], "--input", "-i", help="Workflow input as key=value (repeatable)."
    ),
    start_url: str = typer.Option(None, "--start-url", "-u", help="Open this page first."),
    model: str = typer.Option(
        None, "--model", "-m", help="e.g. claude-opus-5-5, claude-sonnet-5-5, gpt-4o"
    ),
    effort: str = typer.Option(None, help="Claude effort: low, medium, high, xhigh, max."),
    headed: bool = typer.Option(
        False, "--headed", help="Show the browser window so you can watch."
    ),
    max_steps: int = typer.Option(None, help="Step budget."),
    max_cost: float = typer.Option(None, help="Dollar budget for model calls."),
    allow_domain: list[str] = typer.Option(
        [], "--allow-domain", "-d", help="Restrict browsing (repeatable)."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Auto-approve submit/send actions."),
    no_vision: bool = typer.Option(
        False, "--no-vision", help="Text-only observations (cheaper, local models)."
    ),
    cdp_url: str = typer.Option(
        None, "--attach", help="Attach to your Chrome, e.g. http://localhost:9222"
    ),
    base_url: str = typer.Option(
        None, "--base-url", help="OpenAI-compatible endpoint for local models."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Give Otto a task (or a workflow) and watch it work."""
    from otto.agent.runner import Otto
    from otto.workflows import load_workflow

    _logging(verbose)
    settings = _settings(
        model=model,
        headed=headed,
        max_steps=max_steps,
        max_cost=max_cost,
        allow_domains=allow_domain,
        yes=yes,
        no_vision=no_vision,
        effort=effort,
        cdp_url=cdp_url,
        base_url=base_url,
    )
    wf_name = None
    if workflow:
        wf = load_workflow(workflow, settings)
        given = dict(_kv(i) for i in inputs)
        try:
            task = wf.render_task(given) + (f"\n\nAdditional instructions: {task}" if task else "")
            start_url = start_url or wf.render_start_url(given)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        settings = wf.apply(settings, given)
        if yes:
            settings = settings.model_copy(
                update={"safety": settings.safety.model_copy(update={"confirm_policy": "allow"})}
            )
        wf_name = wf.name
    if not task:
        raise typer.BadParameter("Give Otto a task, or use --workflow.")
    _check_keys(settings)

    async def main() -> RunResult:
        otto = Otto(settings)
        return await _run_with_console(otto, task, start_url=start_url, workflow=wf_name)

    result = asyncio.run(main())
    _print_result(result)
    raise typer.Exit(0 if result.success else 1)


@app.command()
def demo(
    offline: bool = typer.Option(False, "--offline", help="Scripted run, no API key needed."),
    headed: bool = typer.Option(True, "--headed/--headless"),
    model: str = typer.Option(None, "--model", "-m"),
) -> None:
    """Run the demo tour on the bundled demo site and watch Otto work."""
    from otto.agent.runner import Otto
    from otto.demo_site import DemoSite
    from otto.demo_site.scripted_demo import demo_provider
    from otto.workflows import load_workflow

    settings = _settings(model=model, headed=headed)
    with DemoSite() as site:
        wf = load_workflow("demo_tour", settings)
        given = {"site": site.url}
        settings = wf.apply(settings, given)
        if offline:
            settings = settings.model_copy(update={"slow_mo_ms": 120 if headed else 0})
        else:
            _check_keys(settings)

        async def main() -> RunResult:
            otto = Otto(settings, llm=demo_provider() if offline else None)
            return await _run_with_console(
                otto, wf.render_task(given), start_url=site.url, workflow=wf.name
            )

        result = asyncio.run(main())
    _print_result(result)


@app.command("demo-site")
def demo_site(port: int = typer.Option(8765, help="Port to serve on.")) -> None:
    """Serve the bundled demo website (for trying workflows safely)."""
    from otto.demo_site import DemoSite

    site = DemoSite(port=port).start()
    console.print(f"Demo site running at [bold]{site.url}[/] (Ctrl+C to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        site.stop()


@app.command()
def ui(
    port: int = typer.Option(7860, help="Port for the web UI."),
    model: str = typer.Option(None, "--model", "-m"),
    headed: bool = typer.Option(False, "--headed", help="Also show the real browser window."),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help="Open the UI in your browser."
    ),
) -> None:
    """Open Otto's web UI: live view, narration, voice input and controls."""
    import uvicorn

    from otto.web.server import create_app

    settings = _settings(model=model, headed=headed)
    console.print(f"Otto UI on [bold]http://127.0.0.1:{port}[/]")
    if open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(create_app(settings), host="127.0.0.1", port=port, log_level="warning")


@app.command("eval")
def eval_cmd(
    trials: int = typer.Option(1, help="Trials per task."),
    task: list[str] = typer.Option([], "--task", "-t", help="Only these task ids (repeatable)."),
    model: str = typer.Option(None, "--model", "-m"),
    no_vision: bool = typer.Option(False, "--no-vision"),
) -> None:
    """Run the eval suite on the demo site: success rate, cost, steps, failure modes."""
    from otto.eval import TASKS, run_eval

    settings = _settings(model=model, no_vision=no_vision)
    _check_keys(settings)
    chosen = [t for t in TASKS if not task or t.id in task]
    console.print(
        f"Running {len(chosen)} task(s) × {trials} trial(s) with [bold]{settings.model}[/]…"
    )

    def on_trial(t: Any) -> None:
        mark = "[green]PASS[/]" if t.passed else "[red]FAIL[/]"
        console.print(
            f"  {mark} {t.task_id} #{t.trial}  {t.steps} steps  ${t.cost_usd:.4f}  {t.duration_s:.0f}s  [dim]{t.note}[/]"
        )

    report = asyncio.run(run_eval(settings, tasks=chosen, trials=trials, on_trial=on_trial))
    _print_eval(report.summary())


def _print_eval(summary: dict[str, Any]) -> None:
    table = Table(title=f"Eval {summary['suite_id']} · {summary['model']}")
    for col in ("task", "pass", "avg steps", "avg cost"):
        table.add_column(col)
    for task_id, row in summary["per_task"].items():
        table.add_row(
            task_id,
            f"{row['passed']}/{row['trials']}",
            str(row["avg_steps"]),
            f"${row['avg_cost_usd']:.4f}",
        )
    console.print(table)
    console.print(
        f"Success rate [bold]{summary['success_rate']:.0%}[/] · avg ${summary['avg_cost_usd']:.4f}/task · "
        f"avg {summary['avg_steps']} steps · false-success rate {summary['false_success_rate']:.0%}"
    )
    if summary["failure_modes"]:
        console.print(
            "Failure modes: " + ", ".join(f"{k} ×{v}" for k, v in summary["failure_modes"])
        )


@app.command()
def doctor() -> None:
    """Check your setup: API keys, browser install and effective config."""
    s = OttoSettings()
    rows = [
        ("Otto version", __version__),
        ("Model", f"{s.model} ({s.resolved_provider()})"),
        ("ANTHROPIC_API_KEY", "set" if os.getenv("ANTHROPIC_API_KEY") else "missing"),
        ("OPENAI_API_KEY", "set" if os.getenv("OPENAI_API_KEY") else "missing"),
        ("OPENROUTER_API_KEY", "set" if os.getenv("OPENROUTER_API_KEY") else "missing"),
        ("Data dir", str(s.data_dir.resolve())),
        (
            "Budget",
            f"{s.budget.max_steps} steps · ${s.budget.max_cost_usd:.2f} · {s.budget.max_tokens:,} tokens",
        ),
        ("Allowed domains", ", ".join(s.safety.allowed_domains) or "any (minus blocklist)"),
        ("Confirm policy", s.safety.confirm_policy),
    ]
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            path = p.chromium.executable_path
        rows.append(
            (
                "Chromium",
                "installed"
                if Path(path).exists()
                else "missing: run `playwright install chromium`",
            )
        )
    except Exception as exc:  # pragma: no cover - environment specific
        rows.append(("Chromium", f"error: {exc}"))
    table = Table(show_header=False)
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)


# ---------------------------------------------------------------------- workflows
@workflows_app.command("list")
def workflows_list() -> None:
    from otto.workflows import list_workflows

    table = Table(title="Workflows")
    for col in ("name", "title", "inputs"):
        table.add_column(col)
    for wf in list_workflows(OttoSettings()).values():
        req = ", ".join(f"{k}{'*' if v.required else ''}" for k, v in wf.inputs.items())
        table.add_row(wf.name, wf.title, req)
    console.print(table)
    console.print("[dim]* required · run with: otto run -w NAME -i key=value[/]")


@workflows_app.command("show")
def workflows_show(name: str) -> None:
    from otto.workflows import load_workflow

    wf = load_workflow(name, OttoSettings())
    console.print(
        Panel(
            f"{wf.description}\n\n[bold]Task template[/]\n{wf.task}", title=f"{wf.name}: {wf.title}"
        )
    )
    for key, spec in wf.inputs.items():
        extra = (
            f" (default: {spec.default})"
            if spec.default
            else (" (required)" if spec.required else "")
        )
        console.print(
            f"  [bold]{key}[/]{extra}: {spec.description}"
            + (f"  e.g. {spec.example}" if spec.example else "")
        )


@workflows_app.command("new")
def workflows_new(
    description: str = typer.Argument(..., help="Describe the workflow in plain English."),
    out: Path = typer.Option(Path("workflows"), help="Folder to save the YAML in."),
    model: str = typer.Option(None, "--model", "-m"),
) -> None:
    """Draft a new workflow YAML from a plain-English description."""
    from otto.llm import make_provider
    from otto.workflows import draft_workflow

    settings = _settings(model=model)
    _check_keys(settings)
    path = asyncio.run(draft_workflow(description, make_provider(settings), out))
    console.print(f"Drafted [bold]{path}[/]. Review it, then: otto run -w {path.stem} -i …")
    console.print(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- runs
def _store() -> Any:
    from otto.storage import TrajectoryStore

    s = OttoSettings()
    return TrajectoryStore(s.db_path, s.runs_dir)


@runs_app.command("list")
def runs_list(limit: int = typer.Option(15), tag: str = typer.Option(None)) -> None:
    table = Table(title="Recent runs")
    for col in ("id", "status", "steps", "cost", "task"):
        table.add_column(col)
    for r in _store().list_runs(limit, tag):
        color = {"succeeded": "green", "running": "cyan"}.get(r["status"], "red")
        table.add_row(
            r["id"],
            f"[{color}]{r['status']}[/]",
            str(r["steps"]),
            f"${r['cost_usd'] or 0:.4f}",
            (r["task"] or "")[:70],
        )
    console.print(table)


@runs_app.command("show")
def runs_show(run_id: str) -> None:
    run = _store().get_run(run_id)
    if not run:
        raise typer.BadParameter(f"No run {run_id!r}")
    console.print(
        Panel(
            f"{run['summary'] or ''}",
            title=f"{run['id']} · {run['status']} · ${run['cost_usd'] or 0:.4f}",
        )
    )
    for s in run["steps_detail"]:
        console.print(
            f"[bold]{s['idx']:>2}[/] [magenta]{s['status'] or ''}[/]  [dim]{(s['url'] or '')[:80]}[/]"
        )
        for a in s["actions"]:
            mark = "[green]✓[/]" if a["ok"] else "[red]✗[/]"
            console.print(f"     {mark} {a['tool']}: {a['message'][:140]}", highlight=False)


@runs_app.command("report")
def runs_report(
    run_id: str, open_: bool = typer.Option(False, "--open", help="Open in your browser.")
) -> None:
    """Write a self-contained HTML replay of a run."""
    from otto.report import write_run_report

    path = write_run_report(_store(), run_id)
    console.print(f"Report: [bold]{path}[/]")
    if open_:
        webbrowser.open(path.resolve().as_uri())


@runs_app.command("stats")
def runs_stats(tag: str = typer.Option(None, help="e.g. eval")) -> None:
    """Success rate, cost, steps and failure modes across past runs."""
    stats = _store().stats(tag)
    console.print_json(json.dumps(stats))


# ---------------------------------------------------------------------- memory
def _memory() -> Any:
    from otto.storage import MemoryStore

    return MemoryStore(OttoSettings().db_path)


@memory_app.command("list")
def memory_list(scope: str = typer.Option(None)) -> None:
    for m in _memory().all(scope):
        console.print(f"[dim]{m.scope}[/] [bold]{m.key}[/]: {m.content}")


@memory_app.command("search")
def memory_search(query: str, scope: str = typer.Option("default")) -> None:
    for m in _memory().search(scope, query, 10):
        console.print(f"[bold]{m.key}[/]: {m.content}")


@memory_app.command("forget")
def memory_forget(scope: str = typer.Option("default"), key: str = typer.Option(None)) -> None:
    n = _memory().forget(scope, key)
    console.print(f"Forgot {n} memor{'y' if n == 1 else 'ies'}.")


# ---------------------------------------------------------------------- helpers
def _kv(item: str) -> tuple[str, str]:
    if "=" not in item:
        raise typer.BadParameter(f"Expected key=value, got {item!r}")
    key, value = item.split("=", 1)
    return key.strip(), value.strip()


def _check_keys(settings: OttoSettings) -> None:
    provider = settings.resolved_provider()
    needed = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }.get(provider)
    if needed and not (settings.api_key or os.getenv(needed)):
        console.print(
            f"[red]{needed} is not set.[/] Add it to .env, or try [bold]otto demo --offline[/]."
        )
        raise typer.Exit(2)


def _logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


if __name__ == "__main__":  # pragma: no cover
    app()
