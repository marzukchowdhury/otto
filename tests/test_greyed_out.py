"""A control the page has switched off can't be clicked, and the click must say so."""

from __future__ import annotations

import pytest

from otto.browser.actions import ActionExecutor
from otto.browser.session import BrowserSession
from otto.core.guardrails import Guardrails
from otto.errors import ActionFailedError

pytestmark = pytest.mark.browser

PAGE = """<button id=a disabled onclick="document.title='a'">Previous week</button>
<button id=b onclick="document.title='b'">Next week</button>
<button id=c disabled>Continue</button><script>setTimeout(() => { c.disabled = false; }, 400)</script>"""


async def test_a_greyed_out_button_is_not_reported_as_clicked(settings):
    async with BrowserSession(settings, Guardrails(settings.safety)) as browser:
        await browser.page.set_content(PAGE)
        seen = {e.name: e for e in (await browser.observe()).elements}
        do = ActionExecutor(browser, Guardrails(settings.safety))
        assert seen["Previous week"].disabled
        with pytest.raises(ActionFailedError, match="greyed out"):
            await do.click(seen["Previous week"].id)
        assert "Clicked" in await do.click(seen["Next week"].id)
        assert await browser.page.title() == "b"
        assert "Clicked" in await do.click(seen["Continue"].id)  # switched on while we waited
