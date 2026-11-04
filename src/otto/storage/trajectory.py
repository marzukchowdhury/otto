"""Trajectory store: every run, step, action, screenshot and event, replayable later.

Layout on disk::

    .otto/
      otto.db                      # runs + steps tables (queryable summary)
      runs/<run_id>/
        trajectory.jsonl           # every event in order (the full, raw record)
        result.json                # final RunResult
        screenshots/step_003.jpg   # what Otto saw at each step (with element marks)
        outputs/                   # files Otto wrote (drafts, CSVs...)
        downloads/                 # files the browser downloaded
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from otto.types import AgentEvent, PlanItem, RunResult, StepRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    workflow TEXT,
    model TEXT,
    status TEXT NOT NULL,
    success INTEGER,
    summary TEXT,
    data_json TEXT,
    plan_json TEXT,
    failure_category TEXT,
    error TEXT,
    steps INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    started_at REAL,
    ended_at REAL,
    run_dir TEXT,
    tags TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    url TEXT,
    title TEXT,
    status TEXT,
    thought TEXT,
    actions_json TEXT,
    screenshot_path TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    duration_ms INTEGER,
    error TEXT,
    started_at REAL,
    PRIMARY KEY (run_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_runs_started ON runs(started_at DESC);
"""


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


class TrajectoryStore:
    def __init__(self, db_path: Path, runs_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.runs_dir = Path(runs_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ writing
    def run_dir(self, run_id: str) -> Path:
        return self.runs_dir / run_id

    def start_run(
        self,
        run_id: str,
        task: str,
        *,
        workflow: str | None,
        model: str,
        tags: list[str] | None = None,
    ) -> Path:
        d = self.run_dir(run_id)
        for sub in ("screenshots", "outputs", "downloads"):
            (d / sub).mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                "INSERT INTO runs (id, task, workflow, model, status, started_at, run_dir, tags) VALUES (?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    task,
                    workflow,
                    model,
                    "running",
                    time.time(),
                    str(d),
                    ",".join(tags or []),
                ),
            )
        return d

    def save_screenshot(self, run_id: str, step: int, data: bytes, *, suffix: str = "") -> str:
        name = f"step_{step:03d}{'_' + suffix if suffix else ''}.jpg"
        path = self.run_dir(run_id) / "screenshots" / name
        path.write_bytes(data)
        return str(path)

    def append_event(self, event: AgentEvent) -> None:
        path = self.run_dir(event.run_id) / "trajectory.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

    def record_step(self, run_id: str, step: StepRecord) -> None:
        with self._conn() as c:
            c.execute(
                """INSERT OR REPLACE INTO steps (run_id, idx, url, title, status, thought, actions_json,
                   screenshot_path, input_tokens, output_tokens, cost_usd, duration_ms, error, started_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    step.index,
                    step.url,
                    step.title,
                    step.status,
                    step.thought,
                    json.dumps([a.model_dump(mode="json") for a in step.actions]),
                    step.screenshot_path,
                    step.usage.input_tokens + step.usage.cache_read_tokens,
                    step.usage.output_tokens,
                    step.usage.cost_usd,
                    step.duration_ms,
                    step.error,
                    step.started_at,
                ),
            )
            c.execute("UPDATE runs SET steps = MAX(steps, ?) WHERE id = ?", (step.index, run_id))

    def update_plan(self, run_id: str, plan: list[PlanItem]) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE runs SET plan_json = ? WHERE id = ?",
                (json.dumps([p.model_dump() for p in plan]), run_id),
            )

    def finish_run(self, result: RunResult) -> None:
        u = result.usage
        with self._conn() as c:
            c.execute(
                """UPDATE runs SET status=?, success=?, summary=?, data_json=?, failure_category=?, error=?,
                   steps=?, input_tokens=?, output_tokens=?, cache_read_tokens=?, cost_usd=?, ended_at=?
                   WHERE id=?""",
                (
                    result.status.value,
                    int(result.success),
                    result.summary,
                    json.dumps(result.data, default=str),
                    result.failure_category,
                    result.error,
                    result.steps,
                    u.input_tokens,
                    u.output_tokens,
                    u.cache_read_tokens,
                    u.cost_usd,
                    time.time(),
                    result.run_id,
                ),
            )
        (self.run_dir(result.run_id) / "result.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------ reading
    def list_runs(self, limit: int = 20, tag: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM runs"
        params: tuple[Any, ...] = ()
        if tag:
            query += " WHERE ',' || tags || ',' LIKE ?"
            params = (f"%,{tag},%",)
        with self._conn() as c:
            rows = c.execute(
                query + " ORDER BY started_at DESC LIMIT ?", (*params, limit)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM runs WHERE id = ? OR id LIKE ?", (run_id, f"{run_id}%")
            ).fetchone()
            if not row:
                return None
            run = dict(row)
            steps = c.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY idx", (run["id"],)
            ).fetchall()
        run["steps_detail"] = [
            {**dict(s), "actions": json.loads(s["actions_json"] or "[]")} for s in steps
        ]
        run["plan"] = json.loads(run["plan_json"] or "[]")
        run["data"] = json.loads(run["data_json"]) if run.get("data_json") else None
        return run

    def events(self, run_id: str) -> list[dict[str, Any]]:
        path = self.run_dir(run_id) / "trajectory.jsonl"
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def stats(self, tag: str | None = None, limit: int = 1000) -> dict[str, Any]:
        """Aggregate metrics: success rate, cost and steps, and the common failure modes."""
        runs = [r for r in self.list_runs(limit, tag) if r["status"] != "running"]
        if not runs:
            return {"runs": 0}
        n = len(runs)
        ok = [r for r in runs if r["success"]]
        return {
            "runs": n,
            "success_rate": len(ok) / n,
            "avg_cost_usd": sum(r["cost_usd"] or 0 for r in runs) / n,
            "avg_steps": sum(r["steps"] or 0 for r in runs) / n,
            "avg_duration_s": sum(
                (r["ended_at"] or r["started_at"]) - r["started_at"] for r in runs
            )
            / n,
            "failure_modes": Counter(
                r["failure_category"] or "unknown" for r in runs if not r["success"]
            ).most_common(),
        }
