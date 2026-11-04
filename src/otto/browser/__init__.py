"""Browser layer: Playwright session, perception (DOM index + screenshots) and actions."""

from otto.browser.actions import ActionExecutor
from otto.browser.session import BrowserSession

__all__ = ["ActionExecutor", "BrowserSession"]
