"""Run eval tasks, verify them, and summarise success rate, cost, steps and failure modes."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from otto.agent.runner import Otto
from otto.config import OttoSettings
from otto.core.controls import RunControls
from otto.demo_site import DemoSite
from otto.eval.tasks import TASKS, EvalTask
from otto.llm.base import LLMProvider
from otto.storage import new_run_id


@dataclass
class TrialResult:
    task_id: str
    trial: int
    run_id: str
    passed: bool
    claimed_success: bool
    note: str
    failure_category: str | None
    steps: int
    cost_usd: float
    duration_s: float


@dataclass
class EvalReport:
    suite_id: str
    model: str
    trials: list[TrialResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return sum(t.passed for t in self.trials) / len(self.trials) if self.trials else 0.0

    def summary(self) -> dict[str, Any]:
        n = len(self.trials) or 1
        failures = Counter(
            t.failure_category or ("verification_failed" if t.claimed_success else "agent_gave_up")
            for t in self.trials
            if not t.passed
        )
        per_task: dict[str, dict[str, Any]] = {}
        for t in self.trials:
            row = per_task.setdefault(
                t.task_id, {"passed": 0, "trials": 0, "cost_usd": 0.0, "steps": 0}
            )
            row["trials"] += 1
            row["passed"] += int(t.passed)
            row["cost_usd"] += t.cost_usd
            row["steps"] += t.steps
        for row in per_task.values():
            row["avg_cost_usd"] = round(row.pop("cost_usd") / row["trials"], 4)
            row["avg_steps"] = round(row.pop("steps") / row["trials"], 1)
        return {
            "suite_id": self.suite_id,
            "model": self.model,
            "trials": len(self.trials),
            "success_rate": round(self.success_rate, 3),
            "avg_cost_usd": round(sum(t.cost_usd for t in self.trials) / n, 4),
            "total_cost_usd": round(sum(t.cost_usd for t in self.trials), 4),
            "avg_steps": round(sum(t.steps for t in self.trials) / n, 1),
            "avg_duration_s": round(sum(t.duration_s for t in self.trials) / n, 1),
            "false_success_rate": round(
                sum(t.claimed_success and not t.passed for t in self.trials) / n, 3
            ),
            "failure_modes": failures.most_common(),
            "per_task": per_task,
        }

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.suite_id}.json"
        path.write_text(
            json.dumps(
                {"summary": self.summary(), "trials": [asdict(t) for t in self.trials]}, indent=2
            )
        )
        return path


async def run_eval(
    settings: OttoSettings,
    *,
    tasks: list[EvalTask] | None = None,
    trials: int = 1,
    llm_factory: Callable[[EvalTask], LLMProvider] | None = None,
    on_trial: Callable[[TrialResult], None] | None = None,
) -> EvalReport:
    """Run each task ``trials`` times on a fresh demo site and verify the outcome."""
    tasks = tasks or TASKS
    suite_id = "eval-" + new_run_id()
    model = settings.model if llm_factory is None else "custom"
    report = EvalReport(suite_id=suite_id, model=model)

    for task in tasks:
        for trial in range(1, trials + 1):
            with DemoSite() as site:
                s = settings.model_copy(
                    update={
                        "safety": settings.safety.model_copy(
                            update={
                                "allowed_domains": ["127.0.0.1"],
                                "confirm_policy": "deny",
                                **task.safety,
                            }
                        ),
                        "budget": settings.budget.model_copy(update={"max_steps": task.max_steps}),
                        "memory": settings.memory.model_copy(update={"enabled": False}),
                    }
                )
                otto = Otto(
                    s,
                    llm=llm_factory(task) if llm_factory else None,
                    controls=RunControls(confirm_policy=s.safety.confirm_policy),
                )
                started = time.time()
                result = await otto.run(
                    task.task.format(site=site.url),
                    start_url=site.url + task.start_path,
                    workflow=f"eval:{task.id}",
                    tags=["eval", suite_id],
                )
                events = otto.store.events(result.run_id)
                passed, note = task.verify(result, site, events)
            trial_result = TrialResult(
                task_id=task.id,
                trial=trial,
                run_id=result.run_id,
                passed=passed,
                claimed_success=result.success,
                note=note,
                failure_category=None if passed else result.failure_category,
                steps=result.steps,
                cost_usd=result.usage.cost_usd,
                duration_s=round(time.time() - started, 1),
            )
            report.trials.append(trial_result)
            if on_trial:
                on_trial(trial_result)

    report.save(settings.data_dir / "evals")
    return report
