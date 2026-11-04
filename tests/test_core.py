"""Budget, retry, pricing and provider-parsing units."""

from __future__ import annotations

import pytest

from otto.config import BudgetConfig, OttoSettings, infer_provider
from otto.core.budget import BudgetTracker
from otto.core.retry import retry_async
from otto.llm.base import ImagePart, Message, TextPart, ToolSpec
from otto.llm.openai_provider import _tool_calls_from_text
from otto.llm.pricing import CONSERVATIVE_DEFAULT, price_for, priced
from otto.types import Usage


# ---------------------------------------------------------------- budget
def test_budget_limits_trip_in_order():
    b = BudgetTracker(BudgetConfig(max_steps=3, max_cost_usd=0.10, max_tokens=10_000))
    assert b.exceeded() is None
    b.record_usage(Usage(input_tokens=4_000, output_tokens=1_000, cost_usd=0.05))
    assert not b.should_wrap_up()
    b.record_usage(Usage(input_tokens=3_500, cost_usd=0.03))
    assert b.should_wrap_up()  # tokens at 85%
    b.record_usage(Usage(cost_usd=0.03))
    assert "cost limit" in (b.exceeded() or "")


def test_step_limit():
    b = BudgetTracker(BudgetConfig(max_steps=2))
    b.record_step()
    b.record_step()
    assert "step limit" in (b.exceeded() or "")


# ---------------------------------------------------------------- retry
async def test_retry_recovers_from_transient_errors():
    calls = {"n": 0}

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("blip")
        return "ok"

    out = await retry_async(
        flaky, attempts=3, is_retryable=lambda e: isinstance(e, ConnectionError), base_delay=0.001
    )
    assert out == "ok" and calls["n"] == 3


async def test_retry_does_not_retry_permanent_errors():
    calls = {"n": 0}

    async def bad() -> None:
        calls["n"] += 1
        raise ValueError("400")

    with pytest.raises(ValueError):
        await retry_async(
            bad, attempts=5, is_retryable=lambda e: isinstance(e, ConnectionError), base_delay=0.001
        )
    assert calls["n"] == 1


# ---------------------------------------------------------------- pricing / providers
def test_pricing():
    assert price_for("claude-opus-5-5").input == 4.00
    assert price_for("gpt-4o-mini-2024-07-18").input == 0.15  # prefix match
    assert price_for("some-new-model") is CONSERVATIVE_DEFAULT
    assert priced(Usage(input_tokens=1_000_000), "llama3", local=True).cost_usd == 0
    u = priced(
        Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=1_000_000),
        "claude-sonnet-5-5",
    )
    assert u.cost_usd == pytest.approx(2.00 + 1.00 + 0.20)


@pytest.mark.parametrize(
    ("model", "base_url", "expected"),
    [
        ("claude-sonnet-5-5", None, "anthropic"),
        ("gpt-4o", None, "openai"),
        ("qwen2.5vl:7b", "http://localhost:11434/v1", "openai_compatible"),
    ],
)
def test_provider_inference(model, base_url, expected):
    assert infer_provider(model, "auto", base_url) == expected


def test_anthropic_request_shape():
    from otto.llm.anthropic_provider import AnthropicProvider

    s = OttoSettings(_env_file=None, api_key="test-key", model="claude-opus-5-5", effort="low")
    req = AnthropicProvider(s)._request(
        "system",
        [Message("user", [TextPart("hi"), ImagePart(b"\xff\xd8", "image/jpeg")])],
        [ToolSpec("done", "d", {"type": "object", "properties": {}})],
        1000,
    )
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req["thinking"]["type"] == "adaptive" and req["output_config"] == {"effort": "low"}
    assert req["tool_choice"] == {
        "type": "auto"
    }  # forced tool choice is rejected by current models
    assert req["fallbacks"] == "default"
    assert req["messages"][0]["content"][1]["source"]["media_type"] == "image/jpeg"
    assert "temperature" not in req

    legacy = AnthropicProvider(
        s.model_copy(update={"model": "claude-haiku-4-5"}), model="claude-haiku-4-5"
    )
    req = legacy._request("s", [Message.user("hi")], None, 100)
    assert "thinking" not in req and "fallbacks" not in req


def test_text_tool_call_fallback_for_local_models():
    calls = _tool_calls_from_text(
        'Sure! {"tool": "click", "arguments": {"element_id": 4, "status": "x"}}', {"click"}
    )
    assert calls[0].name == "click" and calls[0].arguments["element_id"] == 4
    assert _tool_calls_from_text("no json here", {"click"}) == []
    assert _tool_calls_from_text('{"tool": "rm_rf"}', {"click"}) == []
