"""Speed and robustness: consent banners, text-first observations, batching, loops, escalation."""

from __future__ import annotations

import pytest

from otto import Otto
from otto.agent.graph import _needs_screenshot
from otto.browser import BrowserSession
from otto.config import OttoSettings, resolve_strong_model
from otto.core.guardrails import Guardrails
from otto.llm.scripted import ScriptedProvider
from otto.types import ElementInfo, PageObservation

ONETRUST = """<p>Article text.</p>
<div id="onetrust-banner-sdk" style="position:fixed;bottom:0">We use cookies.
<button id="onetrust-accept-btn-handler" onclick="window.choice='accept';this.parentNode.remove()">Accept All Cookies</button>
<button id="onetrust-reject-all-handler" onclick="window.choice='reject';this.parentNode.remove()">Reject All</button></div>"""
ACCEPT_ONLY = """<p>Article text.</p>
<div class="site-notice" style="position:fixed;bottom:0">This site uses cookies to work well.
<button onclick="window.choice='accept';this.parentNode.remove()">Accept all</button></div>"""
TERMS = """<form><p>Please read our terms of service.</p>
<button type="button" onclick="window.choice='agreed'">I agree</button></form>"""
IFRAME = """<p>Article text.</p><iframe style="position:fixed;bottom:0;width:600px;height:200px"
srcdoc="<p>We and our partners use cookies for personalised ads.</p>
<button onclick=&quot;parent.choice='necessary'&quot;>Only necessary</button>
<button onclick=&quot;parent.choice='accept'&quot;>Accept</button>"></iframe>"""


async def _choice(settings: OttoSettings, html: str) -> tuple[object, list[str]]:
    async with BrowserSession(settings, Guardrails(settings.safety)) as browser:
        await browser.page.set_content(html)
        obs = await browser.observe(screenshot=False)
        return await browser.page.evaluate("() => window.choice || null"), obs.notices


@pytest.mark.browser
async def test_consent_banners_are_dismissed_preferring_reject(settings):
    choice, notices = await _choice(settings, ONETRUST)
    assert choice == "reject"
    assert "privacy-preserving" in notices[0]

    choice, notices = await _choice(settings, IFRAME)
    assert choice == "necessary", "banners inside an iframe count too"

    choice, notices = await _choice(settings, ACCEPT_ONLY)
    assert choice == "accept" and "no way to decline" in notices[0]

    strict = settings.model_copy(
        update={"safety": settings.safety.model_copy(update={"consent_accept_fallback": False})}
    )
    assert (await _choice(strict, ACCEPT_ONLY))[0] is None


@pytest.mark.browser
async def test_agree_buttons_outside_a_consent_banner_are_never_clicked(settings):
    choice, notices = await _choice(settings, TERMS)
    assert choice is None and notices == []


def test_strong_model_auto_follows_the_main_models_spelling():
    assert resolve_strong_model("claude-haiku-5-5", "auto") == "claude-sonnet-5-5"
    assert (
        resolve_strong_model("anthropic/claude-haiku-5.5", "auto") == "anthropic/claude-sonnet-5.5"
    )
    assert resolve_strong_model("claude-opus-5-5", "auto") is None
    assert resolve_strong_model("gpt-4o", "gpt-5") == "gpt-5"
    assert resolve_strong_model("claude-haiku-5-5", None) is None


def _obs(text: str, names: list[str], visual: int = 0) -> PageObservation:
    elements = [
        ElementInfo(id=i, tag="button", role="button", name=n, in_viewport=True)
        for i, n in enumerate(names, 1)
    ]
    return PageObservation(url="u", title="t", text=text, elements=elements, visual_elements=visual)


def test_mostly_text_pages_are_read_without_a_screenshot():
    article = "Lots of words. " * 40
    assert not _needs_screenshot("auto", _obs(article, ["Home", "Next"]), stuck=False)
    assert _needs_screenshot("always", _obs(article, ["Home"]), stuck=False)
    assert _needs_screenshot("auto", _obs(article, ["Home"]), stuck=True), "look after a failure"
    assert _needs_screenshot("auto", _obs(article, ["Home"], visual=1), stuck=False)
    assert _needs_screenshot("auto", _obs("Hi", ["Home"]), stuck=False), "little text"
    assert _needs_screenshot("auto", _obs(article, ["", "", "Home"]), stuck=False), "icon buttons"


@pytest.mark.browser
async def test_a_click_that_stays_on_the_page_does_not_end_the_batch(settings, site):
    steps = [
        [
            {"tool": "click", "arguments": {"element_id": "@Search companies"}},
            {
                "tool": "type_text",
                "arguments": {"element_id": "@Search companies", "text": "lumen"},
            },
        ],
        [{"tool": "done", "arguments": {"success": True, "summary": "ok"}}],
    ]
    otto = Otto(settings, llm=ScriptedProvider(steps))
    events = []
    otto.controls.subscribe(events.append)
    await otto.run("Search", start_url=site.url + "/companies")
    first = [e.data["tool"] for e in events if e.type == "action" and e.data["step"] == 1]
    assert first == ["click", "type_text"]


@pytest.mark.browser
async def test_bouncing_between_pages_escalates_to_the_strong_model(settings, site):
    to_store = [{"tool": "navigate", "arguments": {"url": site.url + "/store"}}]
    to_outlet = [{"tool": "navigate", "arguments": {"url": site.url + "/outlet"}}]
    weak = ScriptedProvider([to_store, to_outlet] * 6)
    strong = ScriptedProvider(
        [[{"tool": "done", "arguments": {"success": True, "summary": "Outlet is cheaper."}}]],
        model="strong",
    )
    otto = Otto(settings, llm=weak, strong_llm=strong)
    result = await otto.run("Compare prices", start_url=site.url + "/store")
    assert result.success and result.summary == "Outlet is cheaper."
    assert result.steps <= 7, "an A/B/A/B loop is caught within a few steps"
    assert any("revised plan" in p or "repeating" in p for p in strong.prompts)


@pytest.mark.browser
async def test_loading_placeholders_get_a_moment_before_observing(settings):
    html = """<p id="news">Loading news...</p>
<script>setTimeout(() => document.getElementById('news').textContent = 'River data out', 800)</script>"""
    async with BrowserSession(settings, Guardrails(settings.safety)) as browser:
        await browser.page.set_content(html)
        obs = await browser.observe(screenshot=False)
    assert "River data out" in obs.text


def test_a_bot_check_says_go_elsewhere_once_then_stop() -> None:
    from otto.browser.session import BrowserSession
    from otto.config import OttoSettings
    from otto.core.guardrails import Guardrails

    s = OttoSettings()
    b = BrowserSession(s, Guardrails(s.safety))
    url = "https://www.vpl.ca/locations/central-library"
    first = b._bot_check_notice(url, "Just a moment...", "Performing security verification")
    assert first.startswith("BOT_CHECK: www.vpl.ca") and "another site" in first
    again = b._bot_check_notice(url, "Just a moment...", "")
    assert again.startswith("BOT_CHECK again")
    assert b._bot_check_notice(url, "Central Library | VPL", "Hours: 9:30 to 8:30") == ""


@pytest.mark.browser
async def test_a_page_with_svg_links_still_reads(settings):
    """Live, 6 December: an SVG <a> (its href is an object, not text) stopped a whole booking."""
    html = """<p>Clinic hours</p><svg width="200" height="60"><a href="/book"><text x="10" y="30">Book now</text></a></svg>
<a href="/contact">Contact</a>"""
    async with BrowserSession(settings, Guardrails(settings.safety)) as browser:
        await browser.page.set_content(html)
        obs = await browser.observe(screenshot=False)
    links = {e.name: e.href for e in obs.elements if e.role == "link"}
    assert links.get("Contact", "").endswith("/contact")
    assert links.get("Book now") == "/book"


def test_an_element_with_an_odd_field_is_kept_and_a_broken_one_left_out() -> None:
    from otto.types import read_elements

    got = read_elements(
        [{"id": 1, "tag": "a", "name": "Book", "href": {}}, {"id": "x", "tag": None}]
    )
    assert [(e.id, e.href) for e in got] == [(1, None)]
