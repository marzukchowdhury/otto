"""Configuration for Otto.

Settings resolve in this order (later wins): defaults -> ``otto.yaml`` -> ``.env`` ->
environment variables -> explicit keyword arguments. Environment variables use the
``OTTO_`` prefix and ``__`` for nesting, e.g. ``OTTO_BUDGET__MAX_COST_USD=0.50``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

Effort = Literal["low", "medium", "high", "xhigh", "max"]
ProviderName = Literal["auto", "anthropic", "openai", "openrouter", "openai_compatible", "scripted"]
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
ConfirmPolicy = Literal["ask", "allow", "deny"]


def _split_csv(value: object) -> object:
    """Accept ``"a.com, b.com"`` as well as a real list for list-valued settings."""
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


class BudgetConfig(BaseModel):
    """Hard limits for a single run. Any one of them ends the run gracefully."""

    max_steps: int = Field(40, ge=1, description="Agent decide/act cycles per run.")
    max_cost_usd: float = Field(1.50, gt=0, description="Total model spend per run.")
    max_tokens: int = Field(1_500_000, ge=1_000, description="Input + output tokens per run.")
    max_wall_time_s: float = Field(900, gt=0, description="Wall-clock limit per run.")
    warn_fraction: float = Field(
        0.8,
        gt=0,
        lt=1,
        description="When any budget passes this fraction, Otto is told to wrap up.",
    )


DEFAULT_SENSITIVE_PATTERNS = [
    r"\bsubmit\b",
    r"\bsend\b",
    r"\bpay\b",
    r"\bpurchase\b",
    r"\bbuy\b",
    r"\bcheckout\b",
    r"\bplace order\b",
    r"\bdelete\b",
    r"\bremove\b",
    r"\bconfirm\b",
    r"\bpublish\b",
    r"\bpost\b",
    r"\btransfer\b",
    r"\bsign up\b",
    r"\bsubscribe\b",
    r"\bunsubscribe\b",
    r"\bconnect\b",
    r"\binvite\b",
]


class SafetyConfig(BaseModel):
    """Guardrails applied to every browser action."""

    allowed_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Glob patterns like '*.example.com'. Empty means everything not blocklisted.",
    )
    blocked_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["*.bank", "*paypal.com", "*.gov"],
        description="Glob patterns that are never visited.",
    )
    confirm_policy: ConfirmPolicy = Field(
        "ask", description="What to do when Otto wants to submit, send, pay or delete."
    )
    allow_sensitive_inputs: bool = Field(
        False, description="Allow typing into password and payment-card fields."
    )
    sensitive_action_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SENSITIVE_PATTERNS)
    )
    upload_dir: Path | None = Field(
        None, description="Only files inside this directory may be uploaded. None disables uploads."
    )
    max_type_chars: int = Field(5_000, ge=1)
    auto_dismiss_consent: bool = Field(
        True, description="Dismiss cookie / consent banners before the model sees the page."
    )
    consent_accept_fallback: bool = Field(
        True,
        description="Reject is always preferred. When a banner offers no way to reject, accept it "
        "so it stops covering the page (False leaves such banners for the model).",
    )

    _split = field_validator("allowed_domains", "blocked_domains", mode="before")(_split_csv)


class AgentConfig(BaseModel):
    """Knobs for the agent loop itself."""

    max_actions_per_step: int = Field(6, ge=1, le=10)
    history_window: int = Field(10, ge=1, description="Recent steps shown verbatim in each prompt.")
    max_elements: int = Field(
        160, ge=10, description="Interactive elements listed per observation."
    )
    page_text_chars: int = Field(
        3_500, ge=200, description="Visible page text included when a screenshot is sent."
    )
    text_only_page_chars: int = Field(
        9_000,
        ge=200,
        description="Visible page text included when the page is read as text (no screenshot).",
    )
    escalate_after_failures: int = Field(
        2, ge=1, description="Failed or looping steps in a row before switching to strong_model."
    )
    escalation_steps: int = Field(
        4, ge=1, description="How many steps strong_model drives before handing back."
    )
    replan_after_failures: int = Field(2, ge=1)
    loop_window: int = Field(
        3, ge=2, description="Identical actions in a row that count as a loop."
    )
    llm_retries: int = Field(4, ge=0)
    action_retries: int = Field(2, ge=0)


class MemoryConfig(BaseModel):
    enabled: bool = True
    top_k: int = Field(5, ge=0)
    scope: str = Field("default", description="Namespace for long-term memories, e.g. a user id.")


class OttoSettings(BaseSettings):
    """All runtime settings for Otto."""

    model_config = SettingsConfigDict(
        env_prefix="OTTO_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
        yaml_file="otto.yaml",
    )

    # --- model ---------------------------------------------------------------
    model: str = "claude-opus-5-5"
    provider: ProviderName = "auto"
    base_url: str | None = None
    api_key: SecretStr | None = None
    effort: Effort = "medium"
    no_training: bool = Field(
        False,
        description="OpenRouter only: route requests only to providers that don't store what "
        "they are sent or train on it (OpenRouter's data_collection: deny, and zdr: only providers that keep nothing). Off by default, "
        "because some models have no such provider.",
    )
    vision: bool = Field(True, description="Allow sending labelled screenshots to the model.")
    vision_mode: Literal["always", "auto"] = Field(
        "auto",
        description="'auto' reads mostly-text pages as text and sends a screenshot only when the "
        "page is visual, has unlabelled controls, or the last action failed. 'always' sends one "
        "every step.",
    )
    strong_model: str | None = Field(
        "auto",
        description="Stronger model that takes over after repeated failures or loops, then hands "
        "back. 'auto' picks Sonnet when the main model is Haiku; empty disables escalation.",
    )
    max_output_tokens: int = Field(16_000, ge=256)
    extraction_model: str | None = Field(
        None, description="Model for the extract tool. Defaults to the main model."
    )

    # --- browser -------------------------------------------------------------
    headless: bool = True
    cdp_url: str | None = Field(None, description="Attach to an existing Chrome via CDP.")
    browser_channel: str | None = Field(
        None,
        description="Use an installed browser instead of Playwright's Chromium: 'chrome' or "
        "'msedge'. Left empty, Otto uses its own Chromium and falls back to these if it won't start.",
    )
    profile_dir: Path | None = Field(
        None,
        description="A browser profile of Otto's own, kept between runs (its cookies, so a site "
        "it signed in to stays signed in). Never a browser's everyday profile: Chrome's, Edge's "
        "or Chromium's own User Data folders are refused. Empty: a fresh throwaway profile each run.",
    )
    viewport_width: int = 1280
    viewport_height: int = 800
    slow_mo_ms: int = 0
    show_overlay: bool = Field(
        True, description="Draw Otto's highlight and status pill in the page."
    )
    locale: str = "en-US"
    navigation_timeout_ms: int = 30_000
    action_timeout_ms: int = 5_000

    # --- storage -------------------------------------------------------------
    data_dir: Path = Path(".otto")

    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    def resolved_strong_model(self) -> str | None:
        """The escalation model, or None when there is none (or it is the main model)."""
        return resolve_strong_model(self.model, self.strong_model)

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "otto.db"

    def resolved_provider(self, model: str | None = None) -> ProviderName:
        """Infer the provider from the model name when ``provider`` is ``auto``."""
        return infer_provider(model or self.model, self.provider, self.base_url)


def infer_provider(
    model: str, provider: ProviderName = "auto", base_url: str | None = None
) -> ProviderName:
    if provider != "auto":
        return provider
    name = model.lower()
    if base_url and "openrouter.ai" in base_url:
        return "openrouter"
    if "/" in name and not base_url:
        return "openrouter"  # OpenRouter ids look like "anthropic/claude-haiku-5.5"
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return "openai"
    return "openai_compatible" if base_url else "anthropic"


def resolve_strong_model(model: str, strong: str | None) -> str | None:
    """``"auto"``: a fast Claude model escalates to its Sonnet sibling, in the same spelling
    (``claude-haiku-5-5`` -> ``claude-sonnet-5-5``, ``anthropic/claude-haiku-5.5`` ->
    ``anthropic/claude-sonnet-5.5``). Anything else has no automatic escalation."""
    if not strong:
        return None
    if strong == "auto":
        if "claude-haiku" not in model.lower():
            return None
        strong = model.lower().replace("claude-haiku", "claude-sonnet")
    return None if strong == model else strong


def load_dotenv(path: Path | str = ".env") -> None:
    """Export ``KEY=value`` lines from ``.env`` into ``os.environ`` (existing values win).

    pydantic-settings reads ``.env`` for Otto's own fields, but provider SDKs look for
    ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY`` in the real environment.
    """
    file = Path(path)
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("\"'")
        if key and value and key not in os.environ:
            os.environ[key] = value
