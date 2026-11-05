"""Playwright browser session: lifecycle, tabs, dialogs, downloads and perception."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Any

from playwright.async_api import (
    Browser,
    BrowserContext,
    Dialog,
    Download,
    Page,
    Playwright,
    Route,
    async_playwright,
)
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeout

from otto.config import OttoSettings
from otto.core.guardrails import Guardrails
from otto.core.retry import retry_async
from otto.errors import NavigationError
from otto.types import ElementInfo, PageObservation, TabInfo

log = logging.getLogger(__name__)
_JS_DIR = Path(__file__).parent / "js"
SNAPSHOT_JS = (_JS_DIR / "snapshot.js").read_text(encoding="utf-8")
OVERLAY_JS = (_JS_DIR / "overlay.js").read_text(encoding="utf-8")


class BrowserSession:
    """Owns one browser context and tracks the active tab.

    Use as an async context manager::

        async with BrowserSession(settings, guardrails) as browser:
            await browser.navigate("https://example.com")
            obs = await browser.observe()
    """

    def __init__(
        self, settings: OttoSettings, guardrails: Guardrails, downloads_dir: Path | None = None
    ) -> None:
        self.settings = settings
        self.guardrails = guardrails
        self.downloads_dir = downloads_dir
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._notices: list[str] = []
        self._attached = False
        self._consent_tried: set[str] = set()
        self._background: set[asyncio.Future[None]] = set()  # strong refs so tasks aren't GC'd
        self.last_observation: PageObservation | None = None

    # ------------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> BrowserSession:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def _launch(self) -> Any:
        """Playwright's own Chromium, or an installed Chrome / Edge when that won't start.

        Some Windows setups refuse to start the bundled build ("spawn UNKNOWN", a side-by-side
        configuration error) while the Chrome or Edge already on the machine runs fine.
        """
        s = self.settings
        opts: dict[str, Any] = {
            "headless": s.headless,
            "slow_mo": s.slow_mo_ms,
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        channels = [s.browser_channel] if s.browser_channel else [None, "chrome", "msedge"]
        first: Exception | None = None
        for channel in channels:
            try:
                return await self._pw.chromium.launch(**opts, **({"channel": channel} if channel else {}))
            except PlaywrightError as exc:
                first = first or exc
                log.warning("browser %s wouldn't start: %s", channel or "chromium", str(exc).splitlines()[0])
        assert first is not None
        raise first

    async def start(self) -> None:
        s = self.settings
        self._pw = await async_playwright().start()
        if s.cdp_url:
            self._browser = await self._pw.chromium.connect_over_cdp(s.cdp_url)
            self._attached = True
            self._context = (
                self._browser.contexts[0]
                if self._browser.contexts
                else await self._browser.new_context()
            )
        else:
            self._browser = await self._launch()
            self._context = await self._browser.new_context(
                viewport={"width": s.viewport_width, "height": s.viewport_height},
                locale=s.locale,
                accept_downloads=True,
            )
        ctx = self._context
        ctx.set_default_timeout(s.action_timeout_ms)
        ctx.set_default_navigation_timeout(s.navigation_timeout_ms)
        if s.show_overlay:
            await ctx.add_init_script(OVERLAY_JS)
        await ctx.route("**/*", self._guard_route)
        ctx.on("page", self._on_new_page)
        page = ctx.pages[-1] if ctx.pages else await ctx.new_page()
        self._wire_page(page)
        self._page = page
        self._notices.clear()  # the initial tab is not news

    async def close(self) -> None:
        try:
            if self._context and not self._attached:
                await self._context.close()
            if self._browser and not self._attached:
                await self._browser.close()
        except PlaywrightError:
            pass
        finally:
            if self._pw:
                await self._pw.stop()
            self._pw = self._browser = self._context = self._page = None

    # ------------------------------------------------------------------ pages and tabs
    @property
    def page(self) -> Page:
        if self._page is None or self._page.is_closed():
            pages = self.pages
            if not pages:
                raise NavigationError("No open tabs.")
            self._page = pages[-1]
        return self._page

    @property
    def pages(self) -> list[Page]:
        return [p for p in (self._context.pages if self._context else []) if not p.is_closed()]

    def _wire_page(self, page: Page) -> None:
        page.on("dialog", self._on_dialog)
        page.on("download", self._on_download)

    def _on_new_page(self, page: Page) -> None:
        self._wire_page(page)
        self._page = page
        self._notices.append("A new tab opened and is now active.")

    def _on_dialog(self, dialog: Dialog) -> None:
        # Alerts are acknowledged; confirm/prompt/beforeunload are dismissed (the safe answer).
        self._notices.append(f"Browser {dialog.type} dialog: {dialog.message[:200]!r} (handled).")
        self._spawn(dialog.accept() if dialog.type == "alert" else dialog.dismiss())

    def _on_download(self, download: Download) -> None:
        async def save() -> None:
            if self.downloads_dir is None:
                await download.cancel()
                self._notices.append(
                    f"Download {download.suggested_filename} cancelled (downloads disabled)."
                )
                return
            self.downloads_dir.mkdir(parents=True, exist_ok=True)
            target = self.downloads_dir / Path(download.suggested_filename).name
            await download.save_as(target)
            self._notices.append(f"Downloaded {target.name}.")

        self._spawn(save())

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _guard_route(self, route: Route) -> None:
        """Enforce domain guardrails on every top-level navigation, including link clicks."""
        request = route.request
        if request.is_navigation_request() and not self.guardrails.is_url_allowed(request.url):
            self._notices.append(f"Blocked navigation to {request.url} (outside allowed domains).")
            await route.abort("blockedbyclient")
            return
        await route.continue_()

    async def switch_tab(self, index: int) -> None:
        pages = self.pages
        if not 0 <= index < len(pages):
            raise NavigationError(f"No tab {index}; there are {len(pages)} tabs.")
        self._page = pages[index]
        await self._page.bring_to_front()

    async def new_tab(self, url: str | None = None) -> None:
        assert self._context is not None
        page = await self._context.new_page()
        # Opening a tab on purpose is not news; drop the notice _on_new_page just added.
        self._notices = [n for n in self._notices if not n.startswith("A new tab")]
        self._page = page
        if url:
            await self.navigate(url)

    async def close_tab(self) -> None:
        if len(self.pages) <= 1:
            raise NavigationError("Refusing to close the last tab.")
        await self.page.close()
        self._page = self.pages[-1]

    # ------------------------------------------------------------------ navigation
    async def navigate(self, url: str) -> None:
        if "://" not in url and not url.startswith(("about:", "data:")):
            url = "https://" + url
        self.guardrails.check_url(url)

        async def go() -> None:
            await self.page.goto(url, wait_until="domcontentloaded")

        def retryable(exc: BaseException) -> bool:
            return isinstance(
                exc, PlaywrightTimeout | PlaywrightError
            ) and "ERR_BLOCKED_BY_CLIENT" not in str(exc)

        try:
            await retry_async(go, attempts=2, is_retryable=retryable, base_delay=1.0)
        except PlaywrightError as exc:
            raise NavigationError(
                f"Could not load {url}: {str(exc).splitlines()[0]}",
                hint="Check the URL, try go_back, or use a different source.",
            ) from exc
        await self.settle()

    async def settle(self, timeout_ms: int = 2500) -> None:
        """Best-effort wait for the page to go quiet; never raises."""
        try:
            await self.page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except PlaywrightError:
            pass

    async def dismiss_consent_banner(self, button: int | None = None) -> bool:
        """Click the most privacy-preserving button on a cookie banner, if one is showing.

        Runs on every observation, however Otto arrived (navigate, link click, redirect).
        Each banner is tried once per URL so a stubborn banner can't cause a loop.
        """
        if button is None:
            try:
                button = (await self.page.evaluate(SNAPSHOT_JS)).get("consent_button")
            except PlaywrightError:
                return False
        key = f"{self.page.url}#{button}"
        if button is None or key in self._consent_tried:
            return False
        self._consent_tried.add(key)
        try:
            await self.page.locator(f'[data-otto-id="{button}"]').first.click(timeout=2000)
            self._notices.append("Dismissed a cookie banner (chose the privacy-preserving option).")
            await asyncio.sleep(0.2)
            return True
        except PlaywrightError:
            return False

    # ------------------------------------------------------------------ overlay
    async def overlay(self, method: str, *args: Any) -> None:
        if not self.settings.show_overlay:
            return
        try:
            await self.page.evaluate(
                "([m, a]) => window.__otto && window.__otto[m](...a)", [method, list(args)]
            )
        except PlaywrightError:
            pass

    # ------------------------------------------------------------------ perception
    async def observe(self, *, screenshot: bool = True, max_text: int = 20_000) -> PageObservation:
        """Index the page and (optionally) take a set-of-marks screenshot."""
        page = self.page
        raw: dict[str, Any] = {}
        for attempt in range(3):  # the page may be mid-navigation
            try:
                raw = await page.evaluate(SNAPSHOT_JS)
                break
            except PlaywrightError:
                if attempt == 2:
                    raw = {"url": page.url, "title": "", "elements": [], "text": ""}
                await asyncio.sleep(0.4 * (attempt + 1))
                await self.settle(1500)
        if raw.get("consent_button") is not None and await self.dismiss_consent_banner(
            raw["consent_button"]
        ):
            try:
                raw = await page.evaluate(SNAPSHOT_JS)
            except PlaywrightError:
                pass

        elements = [ElementInfo.model_validate(e) for e in raw.get("elements", [])]
        elements.sort(key=lambda e: (not e.in_viewport,))  # stable: on-screen first, DOM order kept
        tabs = [
            TabInfo(index=i, url=p.url, title=await _safe_title(p), active=p is page)
            for i, p in enumerate(self.pages)
        ]
        text = (raw.get("text") or "")[:max_text]
        obs = PageObservation(
            url=raw.get("url") or page.url,
            title=raw.get("title") or "",
            tabs=tabs,
            elements=elements,
            text=text,
            scroll_y=raw.get("scroll_y") or 0,
            scroll_height=raw.get("scroll_height") or 0,
            viewport_height=raw.get("viewport_height") or 0,
            consent_button=raw.get("consent_button"),
            notices=self._drain_notices(),
            fingerprint=_fingerprint(raw.get("url", ""), elements, text),
        )
        if screenshot:
            obs.screenshot = await self.screenshot(marks=True)
        self.last_observation = obs
        return obs

    async def screenshot(self, *, marks: bool = False, hide_overlay: bool = False) -> bytes | None:
        try:
            if marks:
                await self.overlay("marks", True)
            elif hide_overlay:
                await self.overlay("setVisible", False)
            return await self.page.screenshot(type="jpeg", quality=70, full_page=False)
        except PlaywrightError as exc:
            log.warning("screenshot failed: %s", exc)
            return None
        finally:
            if marks:
                await self.overlay("marks", False)
            elif hide_overlay:
                await self.overlay("setVisible", True)

    def _drain_notices(self) -> list[str]:
        notices, self._notices = self._notices, []
        return notices


async def _safe_title(page: Page) -> str:
    try:
        return await page.title()
    except PlaywrightError:
        return ""


def _fingerprint(url: str, elements: list[ElementInfo], text: str) -> str:
    """A cheap hash of what is on screen, used to detect "nothing changed" loops."""
    h = hashlib.sha1()
    h.update(url.encode())
    h.update(str(len(elements)).encode())
    for e in elements[:60]:
        h.update(f"{e.id}:{e.name}:{e.value}:{e.checked}".encode())
    h.update(text[:2000].encode())
    return h.hexdigest()[:16]
