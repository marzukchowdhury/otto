"""Exception hierarchy.

Every error carries a ``category`` used by the trajectory store and eval harness to
group failures ("what usually goes wrong?") without parsing messages.
"""

from __future__ import annotations


class OttoError(Exception):
    category = "unknown"

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint

    def for_model(self) -> str:
        """A short, actionable description to show the agent on its next step."""
        text = str(self)
        return f"{text} Hint: {self.hint}" if self.hint else text


class ElementNotFoundError(OttoError):
    category = "element_not_found"


class ActionFailedError(OttoError):
    category = "action_failed"


class NavigationError(OttoError):
    category = "navigation_error"


class GuardrailViolation(OttoError):
    category = "guardrail_blocked"


class BudgetExceededError(OttoError):
    category = "budget_exceeded"


class LLMError(OttoError):
    category = "llm_error"


class ModelRefusalError(LLMError):
    category = "refusal"


class StoppedByUserError(OttoError):
    category = "stopped_by_user"
