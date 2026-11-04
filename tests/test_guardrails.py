from pathlib import Path

import pytest

from otto.config import SafetyConfig
from otto.core.guardrails import Guardrails, safe_output_path
from otto.errors import GuardrailViolation
from otto.types import ElementInfo


def guard(**kw) -> Guardrails:
    return Guardrails(SafetyConfig(**kw))


def test_allowlist_and_wildcards():
    g = guard(allowed_domains=["*.example.com", "127.0.0.1"])
    g.check_url("https://example.com/a")
    g.check_url("https://shop.example.com/a")
    g.check_url("http://127.0.0.1:8000/")
    with pytest.raises(GuardrailViolation):
        g.check_url("https://evil.example/collect")
    with pytest.raises(GuardrailViolation):
        g.check_url("https://notexample.com/")


def test_blocklist_and_schemes():
    g = guard(blocked_domains=["*linkedin.com"])
    with pytest.raises(GuardrailViolation):
        g.check_url("https://www.linkedin.com/in/someone")
    for bad in ("file:///etc/passwd", "javascript:alert(1)", "chrome://settings"):
        with pytest.raises(GuardrailViolation):
            g.check_url(bad)
    g.check_url("about:blank")


def test_csv_env_style_lists():
    assert SafetyConfig(allowed_domains="a.com, b.com").allowed_domains == ["a.com", "b.com"]


def test_sensitive_fields_are_never_typed_into():
    g = guard()
    pw = ElementInfo(id=1, tag="input", type="password", sensitive=True)
    with pytest.raises(GuardrailViolation):
        g.check_type(pw, "hunter2")
    g.check_type(ElementInfo(id=2, tag="input", name="Email"), "a@b.co")
    assert Guardrails(SafetyConfig(allow_sensitive_inputs=True)).check_type(pw, "x") is None


@pytest.mark.parametrize(
    ("name", "needs_ok"),
    [
        ("Continue", False),
        ("Next", False),
        ("Search", False),
        ("Submit application", True),
        ("Send message", True),
        ("Place order", True),
        ("Delete account", True),
    ],
)
def test_confirmation_is_based_on_what_the_button_does(name, needs_ok):
    g = guard()
    el = ElementInfo(id=3, tag="button", type="submit", name=name)
    assert (g.confirmation_reason(el) is not None) is needs_ok


def test_enter_in_a_form_needs_confirmation():
    assert guard().confirmation_reason(
        ElementInfo(id=1, tag="input", name="Email"), submitting=True
    )


def test_uploads_are_restricted(tmp_path: Path):
    allowed = tmp_path / "uploads"
    allowed.mkdir()
    (allowed / "cv.pdf").write_text("x")
    (tmp_path / "secret.txt").write_text("x")
    g = guard(upload_dir=allowed)
    assert g.check_upload(str(allowed / "cv.pdf")).name == "cv.pdf"
    with pytest.raises(GuardrailViolation):
        g.check_upload(str(tmp_path / "secret.txt"))
    with pytest.raises(GuardrailViolation):
        guard().check_upload(str(allowed / "cv.pdf"))


def test_output_paths_cannot_escape(tmp_path: Path):
    assert safe_output_path(tmp_path, "../../evil.md") == (tmp_path / "evil.md").resolve()
    with pytest.raises(GuardrailViolation):
        safe_output_path(tmp_path, "..")
