from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from otto.config import OttoSettings
from otto.demo_site import DemoSite


@pytest.fixture
def settings(tmp_path: Path) -> OttoSettings:
    """Isolated, headless settings: no .env, temp data dir, small budgets, memory on."""
    return OttoSettings(
        _env_file=None,
        data_dir=tmp_path / ".otto",
        headless=True,
        safety={"allowed_domains": ["127.0.0.1"], "confirm_policy": "allow"},
        budget={"max_steps": 15, "max_cost_usd": 1.0},
    )


@pytest.fixture
def site() -> Iterator[DemoSite]:
    with DemoSite() as s:
        yield s
