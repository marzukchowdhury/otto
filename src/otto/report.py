"""Render a run as one self-contained HTML replay (screenshots embedded, no server needed)."""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from otto.storage import TrajectoryStore

STYLE = """
:root{--bg:#f6f5fb;--card:#fff;--ink:#1f2937;--muted:#6b7280;--line:#e7e5f0;--brand:#7c3aed;--ok:#059669;--bad:#dc2626}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:32px 22px 80px}
.hero{display:flex;gap:18px;align-items:center}.face{width:54px;height:54px;border-radius:50%;background:linear-gradient(135deg,#a78bfa,#38bdf8);flex:none}
h1{font-size:22px;margin:0}.muted{color:var(--muted)}.chip{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:700}
.chip.ok{background:#d1fae5;color:#065f46}.chip.bad{background:#fee2e2;color:#991b1b}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.stat{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px}
.stat b{display:block;font-size:20px}.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:20px;margin:16px 0}
.summary{font-size:16px;white-space:pre-wrap}pre{background:#0f172a;color:#e2e8f0;padding:14px;border-radius:12px;overflow:auto;font-size:12.5px}
.step{display:grid;grid-template-columns:420px 1fr;gap:20px;align-items:start}.step img{width:100%;border-radius:10px;border:1px solid var(--line);cursor:zoom-in}
.say{font-size:16px;font-weight:600}.say:before{content:"Otto: ";color:var(--brand)}
.act{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;padding:6px 10px;border-radius:8px;margin:6px 0;background:#f8fafc;border-left:3px solid var(--ok)}
.act.fail{border-left-color:var(--bad);background:#fff7f7}details summary{cursor:pointer;color:var(--muted)}
ol.plan li.done{color:var(--muted);text-decoration:line-through}.url{font-size:12px;color:var(--muted);word-break:break-all}
@media(max-width:820px){.step{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,1fr)}}
"""


def _e(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _img(path: str | None) -> str:
    if not path or not Path(path).exists():
        return '<div class="muted">(no screenshot)</div>'
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<a href="data:image/jpeg;base64,{data}" target="_blank"><img src="data:image/jpeg;base64,{data}" alt="screenshot"></a>'


def _title(task: str, limit: int = 120) -> str:
    first = " ".join(task.split())
    return first if len(first) <= limit else first[: limit - 1].rsplit(" ", 1)[0] + "…"


def render_run_html(run: dict[str, Any]) -> str:
    ok = bool(run.get("success"))
    started = (
        datetime.fromtimestamp(run["started_at"]).strftime("%Y-%m-%d %H:%M")
        if run.get("started_at")
        else ""
    )
    duration = (
        (run.get("ended_at") or run["started_at"]) - run["started_at"]
        if run.get("started_at")
        else 0
    )
    plan = "".join(
        f'<li class="{_e(p.get("status"))}">{_e(p.get("text"))}</li>' for p in run.get("plan") or []
    )

    outputs_dir = Path(run.get("run_dir") or "") / "outputs"
    outputs = ""
    if outputs_dir.is_dir():
        for f in sorted(outputs_dir.iterdir()):
            content = f.read_text(encoding="utf-8", errors="replace")[:20_000]
            outputs += f"<details open><summary><b>{_e(f.name)}</b></summary><pre>{_e(content)}</pre></details>"

    steps_html = []
    for s in run.get("steps_detail", []):
        acts = "".join(
            f'<div class="act{"" if a.get("ok") else " fail"}">{"✓" if a.get("ok") else "✗"} <b>{_e(a.get("tool"))}</b> '
            f"{_e(json.dumps({k: v for k, v in (a.get('arguments') or {}).items() if k != 'status'}, ensure_ascii=False)[:300])}"
            f'<br><span class="muted">{_e(a.get("message"))[:600]}</span></div>'
            for a in s.get("actions", [])
        )
        thought = (
            f"<details><summary>Reasoning</summary><p>{_e(s.get('thought'))}</p></details>"
            if s.get("thought")
            else ""
        )
        steps_html.append(f"""<div class="card step"><div>{_img(s.get("screenshot_path"))}</div><div>
<div class="muted">Step {s["idx"]} · {(s.get("duration_ms") or 0) / 1000:.1f}s · ${s.get("cost_usd") or 0:.4f}</div>
<div class="say">{_e(s.get("status") or "…")}</div><div class="url">{_e(s.get("url"))}</div>{thought}{acts}
{f'<div class="act fail">{_e(s["error"])}</div>' if s.get("error") else ""}</div></div>""")

    data = run.get("data")
    data_html = (
        f"<div class='card'><h2>Result data</h2><pre>{_e(json.dumps(data, indent=2, ensure_ascii=False))}</pre></div>"
        if data
        else ""
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Otto run {_e(run["id"])}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{STYLE}</style></head><body><div class="wrap">
<div class="hero"><div class="face"></div><div><h1>{_e(_title(run["task"]))}</h1>
<div class="muted">Run {_e(run["id"])} · {_e(started)} · {_e(run.get("model"))} {f"· workflow {_e(run['workflow'])}" if run.get("workflow") else ""}</div></div></div>
<div class="grid"><div class="stat"><span class="muted">Result</span><b><span class="chip {"ok" if ok else "bad"}">{_e(run["status"])}</span></b></div>
<div class="stat"><span class="muted">Steps</span><b>{run.get("steps") or 0}</b></div>
<div class="stat"><span class="muted">Cost</span><b>${run.get("cost_usd") or 0:.4f}</b></div>
<div class="stat"><span class="muted">Duration</span><b>{duration:.0f}s</b></div></div>
{f'<div class="card"><details><summary>Full task</summary><p style="white-space:pre-wrap">{_e(run["task"])}</p></details></div>' if len(run["task"]) > 120 else ""}
<div class="card"><h2>Otto's summary</h2><div class="summary">{_e(run.get("summary"))}</div>
{f'<p class="muted">Failure category: {_e(run["failure_category"])}</p>' if run.get("failure_category") else ""}</div>
{f'<div class="card"><h2>Plan</h2><ol class="plan">{plan}</ol></div>' if plan else ""}
{f'<div class="card"><h2>Deliverables</h2>{outputs}</div>' if outputs else ""}
{data_html}<h2>Step by step</h2>{"".join(steps_html) or "<p class='muted'>No steps recorded.</p>"}
</div></body></html>"""


def write_run_report(store: TrajectoryStore, run_id: str) -> Path:
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(f"No run {run_id!r}")
    path = Path(run["run_dir"]) / "report.html"
    path.write_text(render_run_html(run), encoding="utf-8")
    return path
