"""A form filled in for the user to check stays on their screen after the run."""

from __future__ import annotations

import asyncio

import pytest

from otto.browser.session import BrowserSession
from otto.config import OttoSettings
from otto.core.guardrails import Guardrails

PAGE = "data:text/html,<title>Sign up</title><input id=name>"


@pytest.mark.browser
@pytest.mark.parametrize("own_profile", [False, True])
async def test_a_window_left_open_keeps_what_was_typed_and_goes_when_it_is_closed(
    tmp_path, own_profile
) -> None:
    profile = {"profile_dir": str(tmp_path / "p")} if own_profile else {}
    settings = OttoSettings(headless=True, **profile)
    async with BrowserSession(settings, Guardrails(settings.safety)) as browser:
        await browser.page.goto(PAGE)
        await browser.page.fill("#name", "Alex Rivera")
        browser.settings = settings.model_copy(
            update={"headless": False}
        )  # as if it were on screen
        assert await browser.leave_open() is browser
    assert browser.open and await browser.page.input_value("#name") == "Alex Rivera"
    for page in list(browser.pages):  # they close the window
        await page.close()
    for _ in range(50):
        if browser._pw is None:
            break
        await asyncio.sleep(0.1)
    assert browser._pw is None and not browser.open


@pytest.mark.browser
async def test_a_browser_nobody_can_see_is_closed_with_its_run() -> None:
    settings = OttoSettings(headless=True)
    async with BrowserSession(settings, Guardrails(settings.safety)) as browser:
        assert await browser.leave_open() is None
    assert not browser.open
