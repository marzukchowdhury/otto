"""Async retry with exponential backoff and full jitter."""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")
log = logging.getLogger(__name__)


def backoff_delay(attempt: int, base: float = 0.5, cap: float = 20.0) -> float:
    """Full-jitter backoff: a random delay in ``[0, min(cap, base * 2**attempt)]``.

    Full jitter spreads retries from many concurrent runs instead of having them
    hammer a rate-limited API in lockstep.
    """
    return random.uniform(0, min(cap, base * (2**attempt)))


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    is_retryable: Callable[[BaseException], bool],
    base_delay: float = 0.5,
    max_delay: float = 20.0,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> T:
    """Call ``fn`` up to ``attempts + 1`` times, retrying only errors ``is_retryable`` accepts."""
    for attempt in range(attempts + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= attempts or not is_retryable(exc):
                raise
            delay = backoff_delay(attempt, base_delay, max_delay)
            if on_retry:
                on_retry(attempt + 1, exc, delay)
            log.warning("retry %d/%d after %.2fs: %s", attempt + 1, attempts, delay, exc)
            await asyncio.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
