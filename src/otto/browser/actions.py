"""Low-level browser actions with layered fallback strategies.

Every element action resolves ``data-otto-id`` -> Playwright locator, highlights the element
(so a human watching can see what Otto is about to do), then tries progressively more
forceful strategies. Real pages are messy: overlays intercept clicks, elements animate,
custom widgets ignore ``fill``. Falling back here saves a full agent step (and its tokens)
compared to reporting failure and letting the model figure it out.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator

from otto.browser.session import BrowserSession
from otto.core.guardrails import Guardrails
from otto.errors import ActionFailedError, ElementNotFoundError
from otto.types import ElementInfo

log = logging.getLogger(__name__)

# Switched off by the page itself. (aria-disabled alone is only a claim: some sites still act on it.)
GREYED_OUT = (
    "el => !!el.closest('button:disabled, input:disabled, select:disabled, textarea:disabled')"
)
STALE_HINT = (
    "Element ids can change after the page updates; use an id from the latest element list."
)


class ActionExecutor:
    def __init__(
        self, browser: BrowserSession, guardrails: Guardrails, *, highlight_ms: int = 350
    ) -> None:
        self.browser = browser
        self.guardrails = guardrails
        self.highlight_ms = highlight_ms
        self.frame_hook: Callable[[bytes], Awaitable[None]] | None = None
        """Called with a JPEG of the page right after each highlight (used by the web UI's live view)."""

    async def send_frame(self) -> None:
        if self.frame_hook is None:
            return
        frame = await self.browser.screenshot()
        if frame:
            await self.frame_hook(frame)

    # ------------------------------------------------------------------ helpers
    def element_info(self, element_id: int) -> ElementInfo | None:
        obs = self.browser.last_observation
        return obs.element(element_id) if obs else None

    async def _resolve(self, element_id: int) -> Locator:
        loc = self.browser.page.locator(f'[data-otto-id="{int(element_id)}"]').first
        try:
            if await loc.count() == 0:
                raise ElementNotFoundError(
                    f"Element [{element_id}] is not on the page anymore.", hint=STALE_HINT
                )
        except PlaywrightError as exc:
            raise ElementNotFoundError(
                f"Could not look up element [{element_id}]: {exc}", hint=STALE_HINT
            ) from exc
        return loc

    async def _highlight(self, element_id: int, label: str) -> None:
        if not self.browser.settings.show_overlay:
            return
        await self.browser.overlay("highlight", element_id, label)
        if self.frame_hook is not None:
            await asyncio.sleep(0.22)  # let the highlight animation settle so viewers see the ring
            await self.send_frame()
        if not self.browser.settings.headless:
            await asyncio.sleep(self.highlight_ms / 1000)

    async def _first_success(
        self, element_id: int, strategies: list[tuple[str, Callable[[], Awaitable[object]]]]
    ) -> str:
        errors: list[str] = []
        for name, attempt in strategies:
            try:
                await attempt()
                if errors:
                    log.info("element [%s]: succeeded with fallback %r", element_id, name)
                return name
            except PlaywrightError as exc:
                errors.append(f"{name}: {str(exc).splitlines()[0][:160]}")
        raise ActionFailedError(
            f"All strategies failed on element [{element_id}]: " + " | ".join(errors),
            hint="The element may be covered or disabled. Scroll, close any popup, or try another element.",
        )

    # ------------------------------------------------------------------ actions
    async def click(self, element_id: int) -> str:
        loc = await self._resolve(element_id)
        info = self.element_info(element_id)
        await self._highlight(element_id, f"Clicking {_label(info)}")
        timeout = self.browser.settings.action_timeout_ms

        async def mouse_click() -> None:
            box = await loc.bounding_box()
            if not box:
                raise PlaywrightError("element has no bounding box")
            await self.browser.page.mouse.click(
                box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
            )

        async def scroll_then_force() -> None:
            # A greyed-out control ignores every click, and forcing one reports a success that
            # never happened: a run went back and forth on a dead "Previous week" until it ran out.
            if await loc.evaluate(GREYED_OUT):
                raise ActionFailedError(
                    f"{_label(info)} is greyed out, so nothing happened.",
                    hint="It can't be used now: there may be nothing further that way, or something "
                    "else on the page has to be filled in or chosen first.",
                )
            await loc.scroll_into_view_if_needed(timeout=timeout)
            await loc.click(timeout=timeout, force=True)

        used = await self._first_success(
            element_id,
            [
                ("click", lambda: loc.click(timeout=timeout)),
                ("scroll+force", scroll_then_force),
                ("dom-click", lambda: loc.evaluate("el => el.click()")),
                ("mouse", mouse_click),
            ],
        )
        await self.browser.settle(2000)
        suffix = "" if used == "click" else f" (via {used} fallback)"
        return f"Clicked {_label(info)}{suffix}. Now on: {self.browser.page.url}"

    async def type_text(
        self, element_id: int, text: str, *, clear: bool = True, press_enter: bool = False
    ) -> str:
        info = self.element_info(element_id)
        self.guardrails.check_type(info, text)
        loc = await self._resolve(element_id)
        await self._highlight(element_id, f"Typing into {_label(info)}")
        timeout = self.browser.settings.action_timeout_ms
        page = self.browser.page

        async def keyboard_type() -> None:
            await loc.click(timeout=timeout)
            if clear:
                await page.keyboard.press("ControlOrMeta+A")
                await page.keyboard.press("Delete")
            await page.keyboard.insert_text(text)

        async def append() -> None:
            await loc.click(timeout=timeout)
            await page.keyboard.press("End")
            await page.keyboard.insert_text(text)

        strategies = (
            [("fill", lambda: loc.fill(text, timeout=timeout))] if clear else [("append", append)]
        )
        used = await self._first_success(element_id, [*strategies, ("keyboard", keyboard_type)])

        note = ""
        if clear and info and info.tag in {"input", "textarea"} and not info.sensitive:
            try:
                actual = await loc.input_value(timeout=1000)
                if actual != text:
                    note = f" Note: the field now shows {actual[:80]!r} (it may reformat input)."
            except PlaywrightError:
                pass
        if press_enter:
            await loc.press("Enter")
            await self.browser.settle(2500)
        shown = "<hidden>" if info and info.sensitive else repr(text[:80])
        via = "" if used in {"fill", "append"} else f" (via {used})"
        return f"Typed {shown} into {_label(info)}{via}{' and pressed Enter' if press_enter else ''}.{note}"

    async def select_option(self, element_id: int, option: str) -> str:
        loc = await self._resolve(element_id)
        info = self.element_info(element_id)
        await self._highlight(element_id, f"Choosing {option!r}")
        if info and info.tag != "select":
            await loc.click()
            return f"{_label(info)} is a custom dropdown; opened it. Click the option {option!r} in the next step."
        for kwargs in ({"label": option}, {"value": option}):
            try:
                chosen = await loc.select_option(
                    **kwargs, timeout=self.browser.settings.action_timeout_ms
                )
                return (
                    f"Selected {option!r} in {_label(info)} (value={chosen[0] if chosen else '?'})."
                )
            except PlaywrightError:
                continue
        # Case-insensitive partial match against the visible labels.
        labels = info.options if info and info.options else []
        match = next((o for o in labels if option.lower() in o.lower()), None)
        if match:
            await loc.select_option(label=match)
            return f"Selected {match!r} in {_label(info)} (closest match to {option!r})."
        raise ActionFailedError(
            f"No option {option!r} in {_label(info)}.", hint=f"Options are: {labels[:15]}"
        )

    async def set_checked(self, element_id: int, checked: bool) -> str:
        loc = await self._resolve(element_id)
        info = self.element_info(element_id)
        await self._highlight(element_id, ("Ticking " if checked else "Unticking ") + _label(info))
        await self._first_success(
            element_id,
            [
                ("set_checked", lambda: loc.set_checked(checked)),
                ("force", lambda: loc.set_checked(checked, force=True)),
                ("click", lambda: loc.click()),
            ],
        )
        return f"{'Checked' if checked else 'Unchecked'} {_label(info)}."

    async def hover(self, element_id: int) -> str:
        loc = await self._resolve(element_id)
        await self._highlight(element_id, "Hovering")
        await loc.hover()
        await asyncio.sleep(0.3)
        return f"Hovering over {_label(self.element_info(element_id))}."

    async def scroll(
        self, direction: str = "down", amount: float = 0.8, element_id: int | None = None
    ) -> str:
        page = self.browser.page
        height = (page.viewport_size or {"height": 800})["height"]
        if direction in {"top", "bottom"}:
            await page.evaluate(
                f"window.scrollTo(0, {'0' if direction == 'top' else 'document.documentElement.scrollHeight'})"
            )
            return f"Scrolled to the {direction} of the page."
        dy = int(height * max(0.1, min(amount, 5.0))) * (-1 if direction == "up" else 1)
        if element_id is not None:
            loc = await self._resolve(element_id)
            await loc.evaluate("(el, dy) => el.scrollBy(0, dy)", dy)
            return f"Scrolled element [{element_id}] {direction}."
        await page.mouse.wheel(0, dy)
        await asyncio.sleep(0.4)
        return f"Scrolled {direction} by {abs(dy)}px."

    async def press_key(self, key: str) -> str:
        await self.browser.page.keyboard.press(key)
        await self.browser.settle(1500)
        return f"Pressed {key}."

    async def upload_file(self, element_id: int, path: str) -> str:
        resolved = self.guardrails.check_upload(path)
        loc = await self._resolve(element_id)
        await self._highlight(element_id, f"Uploading {resolved.name}")
        await loc.set_input_files(str(resolved))
        return f"Attached {resolved.name}."

    async def wait(self, seconds: float = 2.0, text: str | None = None) -> str:
        seconds = max(0.2, min(seconds, 15.0))
        if text:
            try:
                await self.browser.page.get_by_text(text, exact=False).first.wait_for(
                    timeout=seconds * 1000
                )
                return f"{text!r} appeared."
            except PlaywrightError:
                return f"{text!r} did not appear within {seconds:.0f}s."
        await asyncio.sleep(seconds)
        return f"Waited {seconds:.1f}s."


def _label(info: ElementInfo | None) -> str:
    if info is None:
        return "the element"
    name = (info.name or info.placeholder or info.role or info.tag)[:50]
    return f'[{info.id}] "{name}"'
