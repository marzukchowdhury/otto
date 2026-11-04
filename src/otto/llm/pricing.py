"""Per-model token pricing (USD per 1M tokens) used for cost tracking and budgets.

Prices are first-party list prices as of late 2026. Verify against the providers' pricing
pages before relying on the numbers for billing; budgets only need them to be close.
Unknown hosted models fall back to a conservative price so a budget still bites;
local models (OpenAI-compatible endpoints) are free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from otto.types import Usage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None  # defaults to 10% of input
    cache_write: float | None = None  # defaults to 125% of input (5-minute cache)

    def cost(self, usage: Usage) -> float:
        read = self.cache_read if self.cache_read is not None else self.input * 0.1
        write = self.cache_write if self.cache_write is not None else self.input * 1.25
        return (
            usage.input_tokens * self.input
            + usage.output_tokens * self.output
            + usage.cache_read_tokens * read
            + usage.cache_write_tokens * write
        ) / 1_000_000


PRICES: dict[str, Price] = {
    # Anthropic
    "claude-fable-5-1": Price(10.00, 50.00, cache_read=0.25),
    "claude-fable-5": Price(10.00, 50.00),
    "claude-opus-5-5": Price(4.00, 20.00, cache_read=0.20),
    "claude-opus-5": Price(5.00, 25.00),
    "claude-opus-4-8": Price(5.00, 25.00),
    "claude-opus-4-7": Price(5.00, 25.00),
    "claude-opus-4-6": Price(5.00, 25.00),
    "claude-sonnet-5-5": Price(2.00, 10.00, cache_read=0.20),
    "claude-sonnet-5": Price(2.00, 10.00),
    "claude-sonnet-4-6": Price(3.00, 15.00),
    "claude-haiku-5-5": Price(0.10, 0.50),
    "claude-haiku-4-5": Price(1.00, 5.00),
    # OpenAI (cached input is 50% of input)
    "gpt-4o": Price(2.50, 10.00, cache_read=1.25, cache_write=2.50),
    "gpt-4o-mini": Price(0.15, 0.60, cache_read=0.075, cache_write=0.15),
    "gpt-4.1": Price(2.00, 8.00, cache_read=0.50, cache_write=2.00),
    "gpt-4.1-mini": Price(0.40, 1.60, cache_read=0.10, cache_write=0.40),
}

CONSERVATIVE_DEFAULT = Price(5.00, 25.00)
FREE = Price(0.0, 0.0, 0.0, 0.0)


def normalise(model: str) -> str:
    """``anthropic/claude-haiku-5.5:batch`` -> ``claude-haiku-5-5`` (our table's spelling)."""
    name = model.split("/", 1)[-1].split(":", 1)[0].lower()
    head, _, tail = name.rpartition("-")
    if head and tail.replace(".", "").isdigit():  # version suffix like 5.5 -> 5-5
        name = f"{head}-{tail.replace('.', '-')}"
    return name


def price_for(model: str, *, local: bool = False) -> Price:
    if local or model.endswith(":free"):
        return FREE
    model = normalise(model) if "/" in model or ":" in model else model
    if model in PRICES:
        return PRICES[model]
    # Longest known prefix wins, so dated or suffixed ids still resolve.
    for known in sorted(PRICES, key=len, reverse=True):
        if model.startswith(known):
            return PRICES[known]
    log.warning("No price for %r; budgeting with a conservative default.", model)
    return CONSERVATIVE_DEFAULT


def priced(usage: Usage, model: str, *, local: bool = False) -> Usage:
    """Return ``usage`` with ``cost_usd`` filled in."""
    return usage.model_copy(update={"cost_usd": price_for(model, local=local).cost(usage)})
