"""The browser reads pages nobody has vetted: Chrome's own sandbox stays on."""

from __future__ import annotations

import os

import pytest

from otto.browser.session import BrowserSession, _ways
from otto.config import OttoSettings
from otto.core.guardrails import Guardrails


def test_every_browser_is_tried_with_its_sandbox_before_any_without() -> None:
    ways = _ways([None, "chrome"])
    assert ways == [(None, True), ("chrome", True), (None, False), ("chrome", False)]


@pytest.mark.browser
@pytest.mark.parametrize("own_profile", [False, True])
async def test_the_browser_starts_with_its_sandbox(tmp_path, own_profile) -> None:
    psutil = pytest.importorskip("psutil")
    profile = {"profile_dir": str(tmp_path / "p")} if own_profile else {}
    settings = OttoSettings(headless=True, **profile)
    async with BrowserSession(settings, Guardrails(settings.safety)):
        started = [
            " ".join(p.cmdline())
            for p in psutil.Process(os.getpid()).children(recursive=True)
            if "chrom" in p.name().lower() or "headless" in p.name().lower()
        ]
    assert started and not any("--no-sandbox" in line for line in started)
