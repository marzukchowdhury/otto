"""Per-run budget tracking: steps, tokens, dollars and wall-clock time."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from otto.config import BudgetConfig
from otto.types import Usage


@dataclass
class BudgetTracker:
    """Accumulates spend and answers two questions: *must we stop?* and *should we wrap up?*

    The agent checks :meth:`exceeded` before every model call and every step, so a run can
    overshoot a limit by at most one model call.
    """

    config: BudgetConfig
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    started_at: float = field(default_factory=time.monotonic)

    def record_usage(self, usage: Usage) -> None:
        self.usage = self.usage + usage

    def record_step(self) -> None:
        self.steps += 1

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    def fractions(self) -> dict[str, float]:
        """How much of each budget has been used, from 0.0 to 1.0+."""
        c = self.config
        return {
            "steps": self.steps / c.max_steps,
            "cost": self.usage.cost_usd / c.max_cost_usd,
            "tokens": self.usage.total_tokens / c.max_tokens,
            "time": self.elapsed_s / c.max_wall_time_s,
        }

    def exceeded(self) -> str | None:
        """Return a human-readable reason if any hard limit is hit, else ``None``."""
        c = self.config
        if self.steps >= c.max_steps:
            return f"step limit reached ({self.steps}/{c.max_steps})"
        if self.usage.cost_usd >= c.max_cost_usd:
            return f"cost limit reached (${self.usage.cost_usd:.3f}/${c.max_cost_usd:.2f})"
        if self.usage.total_tokens >= c.max_tokens:
            return f"token limit reached ({self.usage.total_tokens:,}/{c.max_tokens:,})"
        if self.elapsed_s >= c.max_wall_time_s:
            return f"time limit reached ({self.elapsed_s:.0f}s/{c.max_wall_time_s:.0f}s)"
        return None

    def should_wrap_up(self) -> bool:
        return max(self.fractions().values()) >= self.config.warn_fraction

    def status_line(self) -> str:
        c = self.config
        return (
            f"step {self.steps}/{c.max_steps} | ${self.usage.cost_usd:.3f}/${c.max_cost_usd:.2f} | "
            f"{self.usage.total_tokens:,} tokens | {self.elapsed_s:.0f}s"
        )

    def snapshot(self) -> dict[str, float | int]:
        return {
            "steps": self.steps,
            "max_steps": self.config.max_steps,
            "cost_usd": round(self.usage.cost_usd, 5),
            "max_cost_usd": self.config.max_cost_usd,
            "tokens": self.usage.total_tokens,
            "max_tokens": self.config.max_tokens,
            "elapsed_s": round(self.elapsed_s, 1),
        }
