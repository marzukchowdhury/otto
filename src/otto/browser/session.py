"""Playwright browser session: lifecycle, tabs, dialogs, downloads and perception."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from playwright.async_api import (
    Browser,
    BrowserContext,
    Dialog,
    Download,
    Frame,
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
from otto.types import ElementInfo, PageObservation, TabInfo, read_elements

log = logging.getLogger(__name__)
_JS_DIR = Path(__file__).parent / "js"
SNAPSHOT_JS = (_JS_DIR / "snapshot.js").read_text(encoding="utf-8")
OVERLAY_JS = (_JS_DIR / "overlay.js").read_text(encoding="utf-8")
CONSENT_JS = (_JS_DIR / "consent.js").read_text(encoding="utf-8")


# Interstitials that mean "no automated browsers": Cloudflare, Akamai, PerimeterX and the like.
BOT_CHECK = re.compile(
    r"just a moment\.\.\.|performing security verification|verify(ing)? you are (a )?human|"
    r"checking (if the site connection is secure|your browser)|attention required! \| cloudflare|"
    r"press (and|&) hold|are you a robot|access denied.{0,40}(reference|akamai)",
    re.IGNORECASE,
)


async def _profile_released(profile: Path, wait_s: float = 5.0) -> bool:
    """Wait (up to ``wait_s``) until no browser holds the profile: Chrome keeps ``lockfile`` open
    while it runs, so it can't be removed until it has really exited. True when it's free."""
    lock = profile / "lockfile"
    deadline = asyncio.get_running_loop().time() + wait_s
    while True:
        try:
            lock.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            if asyncio.get_running_loop().time() > deadline:
                return False
            await asyncio.sleep(0.2)


def _ways(channels: list[str | None]) -> list[tuple[str | None, bool]]:
    """Each browser to try, with its sandbox. Playwright leaves the sandbox off unless told, and
    this browser reads pages nobody has vetted: it is on, and off only where no browser on the
    machine starts with it (a container run as root)."""
    return [(c, True) for c in channels] + [(c, False) for c in channels]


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
        self._consent_tried: dict[str, int] = {}
        self._loading_waits: dict[str, int] = {}
        self._bot_checks: dict[str, int] = {}  # host -> how many times its bot check was seen
        self._background: set[asyncio.Future[None]] = set()  # strong refs so tasks aren't GC'd
        self.last_observation: PageObservation | None = None
        self._theirs = False  # handed over to the user: see leave_open

    # ------------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> BrowserSession:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if not self._theirs:
            await self.close()

    async def leave_open(self) -> BrowserSession | None:
        """Hand the window over to the user: it stays when the run ends, their own dialogs are
        theirs to answer, and what runs behind it is put away once they close it. None when there
        is no window to see, which is closed with the run as ever."""
        if self.settings.headless or self._context is None or not self.pages:
            return None
        self._theirs = True
        context = self._context
        gone = asyncio.Event()

        def closed(_: object = None) -> None:
            if not self.pages:
                gone.set()

        context.on("close", lambda _: gone.set())
        context.on("page", lambda page: page.on("close", closed))
        for page in self.pages:
            page.on("close", closed)

        async def tidy() -> None:
            await gone.wait()
            await self.close()

        self._spawn(tidy())
        return self

    @property
    def open(self) -> bool:
        return self._context is not None and bool(self.pages)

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
        for channel, sandbox in _ways(channels):
            try:
                return await self._pw.chromium.launch(
                    chromium_sandbox=sandbox, **opts, **({"channel": channel} if channel else {})
                )
            except PlaywrightError as exc:
                first = first or exc
                log.warning(
                    "browser %s%s wouldn't start: %s",
                    channel or "chromium",
                    "" if sandbox else " without its sandbox",
                    str(exc).splitlines()[0],
                )
        assert first is not None
        raise first

    async def _launch_profile(self, profile: Path) -> Any:
        """A persistent context in Otto's own profile folder, with password saving off. None if
        that profile is busy (another run has it open): the caller uses a throwaway one."""
        s = self.settings
        check_profile_dir(profile)
        profile.mkdir(parents=True, exist_ok=True)
        _no_password_saving(profile)
        opts: dict[str, Any] = {
            "headless": s.headless,
            "slow_mo": s.slow_mo_ms,
            "args": ["--disable-blink-features=AutomationControlled"],
            "viewport": {"width": s.viewport_width, "height": s.viewport_height},
            "locale": s.locale,
            "accept_downloads": True,
        }
        channels = [s.browser_channel] if s.browser_channel else [None, "chrome", "msedge"]
        for channel, sandbox in _ways(channels):
            try:
                return await self._pw.chromium.launch_persistent_context(
                    str(profile),
                    chromium_sandbox=sandbox,
                    **opts,
                    **({"channel": channel} if channel else {}),
                )
            except PlaywrightError as exc:
                log.warning(
                    "profile %s with %s wouldn't start: %s",
                    profile.name,
                    channel or "chromium",
                    str(exc).splitlines()[0],
                )
        return None

    async def start(self) -> None:
        s = self.settings
        self._pw = await async_playwright().start()
        if s.profile_dir and not s.cdp_url:
            await _profile_released(Path(s.profile_dir), wait_s=1.5)  # another run may hold it
            context = await self._launch_profile(Path(s.profile_dir))
            if context is not None:
                self._context = context
                try:
                    await self._finish_start()
                    await asyncio.sleep(0.15)
                    if self._page is not None and not self._page.is_closed():
                        return
                except PlaywrightError as exc:
                    log.warning("profile browser closed as it opened: %s", str(exc).splitlines()[0])
                # It opened into a browser that was still closing (the last run's) and went down
                # with it: no tab left. Use a throwaway profile for this run instead.
                log.warning("profile browser has no tab; using a throwaway one")
                try:
                    await context.close()
                except PlaywrightError:
                    pass
                self._context = self._page = None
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
        await self._finish_start()

    async def _finish_start(self) -> None:
        s = self.settings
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
        persistent = self._browser is None and not self._attached and self._context is not None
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
        if persistent and self.settings.profile_dir:
            # Chrome lingers a moment after it says it closed; the next run must not open into it.
            await _profile_released(Path(self.settings.profile_dir))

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
        if self._theirs:
            return  # on their screen, for them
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

    async def dismiss_consent_banner(self) -> bool:
        """Dismiss a cookie / consent banner before the model ever sees the page.

        Looks in every frame (some consent platforms live in an iframe) for a known CMP
        button (OneTrust, Cookiebot, Didomi, Quantcast, Usercentrics, Sourcepoint, ...) or a
        button whose text matches, inside something that is clearly a consent banner. Reject /
        "necessary only" always wins; accept is used only when the banner offers no way to
        reject and ``safety.consent_accept_fallback`` allows it. Each banner button is tried at
        most twice per page so a stubborn banner can't cause a loop. Never raises.
        """
        allow_accept = self.settings.safety.consent_accept_fallback
        dismissed = False
        for _ in range(2):  # a second layer sometimes appears after the first click
            try:
                page = self.page
                frames = [page.main_frame, *[f for f in page.frames if f != page.main_frame]][:20]
            except (PlaywrightError, NavigationError):
                return dismissed
            results = await asyncio.gather(
                *(_eval_quick(f, CONSENT_JS, allow_accept) for f in frames)
            )
            hit = next(((f, r) for f, r in zip(frames, results, strict=True) if r), None)
            if hit is None:
                return dismissed
            frame, found = hit
            key = f"{page.url}#{found.get('label')}"
            self._consent_tried[key] = self._consent_tried.get(key, 0) + 1
            if self._consent_tried[key] > 2:
                return dismissed
            target = frame.locator(f'[data-otto-consent="{found["token"]}"]').first
            try:
                await target.click(timeout=1500)
            except PlaywrightError:
                try:
                    await target.evaluate("el => el.click()", timeout=1000)
                except PlaywrightError:
                    return dismissed
            dismissed = True
            choice = (
                "chose the privacy-preserving option"
                if found.get("kind") == "reject"
                else "accepted, because it offered no way to decline"
            )
            self._notices.append(f"Dismissed a cookie banner ({choice}: {found.get('label')!r}).")
            await asyncio.sleep(0.3)
        return dismissed

    async def wait_for_loading_text(self, timeout_s: float = 2.5) -> None:
        """If the page says it is still loading ("Loading news..."), give it a moment.

        Saves a whole model turn spent on calling ``wait``. Bounded, and done at most twice
        per URL so a page that always says "Loading" can't slow every step. Never raises.
        """
        try:
            page = self.page
            url = page.url
        except NavigationError:
            return
        if self._loading_waits.get(url, 0) >= 2:
            return
        # "Loading...", "Loading news…", "Loading results ..." (an ellipsis within a few words)
        check = (
            r"() => /\bloading\b[^.\n…]{0,40}(…|\.\.\.)/i"
            r".test(document.body?.innerText || '')"
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        waited = False
        while True:
            try:
                loading = await page.evaluate(check)
            except PlaywrightError:
                return
            if not loading or loop.time() >= deadline:
                break
            waited = True
            await asyncio.sleep(0.25)
        if waited:
            self._loading_waits[url] = self._loading_waits.get(url, 0) + 1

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
    def _bot_check_notice(self, url: str, title: str, text: str) -> str:
        """A site's bot check ("Just a moment...", "Performing security verification") is the
        site saying no to automated browsers. Otto doesn't try to get past it, and waiting on it
        only burns minutes, so say so at once: go elsewhere or finish."""
        if not BOT_CHECK.search(f"{title}\n{text[:1500]}"):
            return ""
        host = urlparse(url).hostname or url
        seen = self._bot_checks.get(host, 0) + 1
        self._bot_checks[host] = seen
        if seen == 1:
            return (
                f"BOT_CHECK: {host} is showing a bot check, so it doesn't let automated browsers "
                "in. Don't wait, reload or retry it. Get the answer from another site (search for "
                "it, or a trustworthy listing), or if nothing else will do, finish and say plainly "
                "that this site blocks automated browsers."
            )
        return (
            f"BOT_CHECK again on {host}: stop using this site now. Use another source or finish "
            "with what you have."
        )

    async def observe(self, *, screenshot: bool = True, max_text: int = 20_000) -> PageObservation:
        """Index the page and (optionally) take a set-of-marks screenshot."""
        if self.settings.safety.auto_dismiss_consent:
            await self.dismiss_consent_banner()
        await self.wait_for_loading_text()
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

        elements = read_elements(raw.get("elements") or [])
        elements.sort(key=lambda e: (not e.in_viewport,))  # stable: on-screen first, DOM order kept
        tabs = [
            TabInfo(index=i, url=p.url, title=await _safe_title(p), active=p is page)
            for i, p in enumerate(self.pages)
        ]
        text = (raw.get("text") or "")[:max_text]
        bot_check = self._bot_check_notice(raw.get("url") or page.url, raw.get("title") or "", text)
        obs = PageObservation(
            url=raw.get("url") or page.url,
            title=raw.get("title") or "",
            tabs=tabs,
            elements=elements,
            text=text,
            scroll_y=raw.get("scroll_y") or 0,
            scroll_height=raw.get("scroll_height") or 0,
            viewport_height=raw.get("viewport_height") or 0,
            visual_elements=raw.get("visual_elements") or 0,
            notices=[*self._drain_notices(), *([bot_check] if bot_check else [])],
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


async def _eval_quick(frame: Frame, script: str, arg: Any, timeout: float = 1.5) -> Any:
    """Evaluate in a frame, giving up quickly (ad iframes can be slow or detached)."""
    try:
        return await asyncio.wait_for(frame.evaluate(script, arg), timeout)
    except (PlaywrightError, TimeoutError):
        return None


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


def _everyday_profiles() -> list[Path]:
    """Where Chrome, Edge and Chromium keep people's own profiles (cookies, saved passwords)."""
    import os

    roots = [os.environ.get("LOCALAPPDATA"), os.environ.get("APPDATA")]
    names = [
        Path("Google") / "Chrome" / "User Data",
        Path("Google") / "Chrome Beta" / "User Data",
        Path("Microsoft") / "Edge" / "User Data",
        Path("Chromium") / "User Data",
        Path("BraveSoftware") / "Brave-Browser" / "User Data",
    ]
    home = Path.home()
    unix = [
        home / ".config" / "google-chrome",
        home / ".config" / "chromium",
        home / "Library" / "Application Support" / "Google" / "Chrome",
    ]
    return [Path(r) / n for r in roots if r for n in names] + unix


def check_profile_dir(profile: Path) -> None:
    """Refuse a browser's everyday profile: Otto never runs in the user's own browser profile."""
    target = Path(profile).resolve()
    for everyday in _everyday_profiles():
        try:
            everyday = everyday.resolve()
        except OSError:
            continue
        if target == everyday or everyday in target.parents:
            raise ValueError(
                f"{target} is a browser's own profile (cookies, saved passwords). Otto only runs "
                "in a profile of its own."
            )


def _no_password_saving(profile: Path) -> None:
    """The browser never offers to save a password or a card in Otto's profile, nor to restore the
    pages of a run that was cut short, over the page this one is on."""
    import json

    prefs_path = profile / "Default" / "Preferences"
    try:
        prefs = json.loads(prefs_path.read_text(encoding="utf-8")) if prefs_path.exists() else {}
    except (OSError, ValueError):
        prefs = {}
    prefs["credentials_enable_service"] = False
    prefs.setdefault("profile", {}).update(
        {"password_manager_enabled": False, "exit_type": "Normal", "exited_cleanly": True}
    )
    prefs.setdefault("autofill", {}).update(
        {"profile_enabled": False, "credit_card_enabled": False}
    )
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(json.dumps(prefs), encoding="utf-8")
