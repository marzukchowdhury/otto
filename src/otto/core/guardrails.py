"""Safety guardrails.

Guardrails are deliberately deterministic code, not prompt instructions: the model is told
about them, but enforcement never depends on the model behaving.

* Domain allow/block lists for every navigation (including links that open new tabs).
* No typing into password or payment-card fields unless explicitly enabled.
* Irreversible-looking actions (submit, send, pay, delete...) need confirmation.
* Uploads only from one configured directory; written files stay inside the run folder.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from otto.config import SafetyConfig
from otto.errors import GuardrailViolation
from otto.types import ElementInfo

_ALWAYS_OK_SCHEMES = {"about", "data"}
_BLOCKED_SCHEMES = {"file", "chrome", "chrome-extension", "javascript", "view-source"}


@dataclass
class Guardrails:
    config: SafetyConfig

    def __post_init__(self) -> None:
        self._sensitive = [
            re.compile(p, re.IGNORECASE) for p in self.config.sensitive_action_patterns
        ]

    # ------------------------------------------------------------------ navigation
    def check_url(self, url: str) -> None:
        """Raise :class:`GuardrailViolation` if ``url`` may not be visited."""
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        if scheme in _ALWAYS_OK_SCHEMES:
            return
        if scheme in _BLOCKED_SCHEMES:
            raise GuardrailViolation(f"The {scheme}: scheme is not allowed.")
        if scheme not in {"http", "https"}:
            raise GuardrailViolation(f"Unsupported URL scheme {scheme!r} in {url!r}.")
        host = (parsed.hostname or "").lower()
        if not host:
            raise GuardrailViolation(f"URL has no host: {url!r}.")
        if any(_host_matches(host, p) for p in self.config.blocked_domains):
            raise GuardrailViolation(
                f"{host} is on the blocklist.", hint="Pick a different source for this information."
            )
        allowed = self.config.allowed_domains
        if allowed and not any(_host_matches(host, p) for p in allowed):
            raise GuardrailViolation(
                f"{host} is outside the allowed domains ({', '.join(allowed)}).",
                hint="Stay on the allowed domains, or finish with what you have.",
            )

    def is_url_allowed(self, url: str) -> bool:
        try:
            self.check_url(url)
        except GuardrailViolation:
            return False
        return True

    # ------------------------------------------------------------------ inputs
    def check_type(self, element: ElementInfo | None, text: str) -> None:
        if len(text) > self.config.max_type_chars:
            raise GuardrailViolation(
                f"Refusing to type {len(text)} characters (limit {self.config.max_type_chars})."
            )
        if element and element.sensitive and not self.config.allow_sensitive_inputs:
            raise GuardrailViolation(
                f"Element [{element.id}] is a password or payment field; Otto does not fill those.",
                hint="Use ask_human so the user can enter it themselves, or skip this field.",
            )

    def confirmation_reason(
        self, element: ElementInfo | None, *, submitting: bool = False
    ) -> str | None:
        """Return why an action on ``element`` needs the user's OK, or ``None`` if it doesn't."""
        if element is None:
            return "Pressing Enter may submit a form." if submitting else None
        # Judge by the label, not the element type: "Continue" and "Next" are submit buttons too,
        # and asking about every form page would train users to click "yes" without reading.
        label = " ".join(
            filter(
                None,
                [element.name, element.value if element.type in {"submit", "button"} else None],
            )
        )
        for pattern in self._sensitive:
            if label and pattern.search(label):
                return f'"{label}" looks irreversible (matched {pattern.pattern!r}).'
        if submitting:
            return "Pressing Enter in this field may submit a form."
        return None

    # ------------------------------------------------------------------ files
    def check_upload(self, path: str) -> Path:
        root = self.config.upload_dir
        if root is None:
            raise GuardrailViolation("File uploads are disabled (set safety.upload_dir to enable).")
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_relative_to(Path(root).expanduser().resolve()):
            raise GuardrailViolation(f"{path} is outside the upload directory {root}.")
        if not resolved.is_file():
            raise GuardrailViolation(f"{path} does not exist.")
        return resolved


def safe_output_path(base: Path, filename: str) -> Path:
    """Resolve ``filename`` inside ``base``, rejecting path traversal."""
    name = Path(filename).name
    if not name or name in {".", ".."}:
        raise GuardrailViolation(f"Invalid output filename {filename!r}.")
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()):
        raise GuardrailViolation(f"Output path {filename!r} escapes the run folder.")
    return target


def _host_matches(host: str, pattern: str) -> bool:
    pattern = pattern.lower().strip()
    if pattern.startswith("*."):
        bare = pattern[2:]
        return host == bare or host.endswith("." + bare)
    return fnmatch.fnmatch(host, pattern)
