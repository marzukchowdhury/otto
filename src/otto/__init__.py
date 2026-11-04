"""Otto: a friendly, screen-aware browser agent.

The public entry point is :class:`otto.agent.runner.Otto`::

    from otto import Otto, OttoSettings

    async with Otto(OttoSettings()) as otto:
        result = await otto.run("Find Linear's pricing and summarise the plans")
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"
__all__ = ["Otto", "OttoSettings", "RunResult"]

if TYPE_CHECKING:
    from otto.agent.runner import Otto
    from otto.config import OttoSettings
    from otto.types import RunResult


def __getattr__(name: str) -> Any:
    # Lazy imports keep `import otto.config` cheap (no Playwright/LangGraph import).
    if name == "Otto":
        from otto.agent.runner import Otto

        return Otto
    if name == "OttoSettings":
        from otto.config import OttoSettings

        return OttoSettings
    if name == "RunResult":
        from otto.types import RunResult

        return RunResult
    raise AttributeError(name)
