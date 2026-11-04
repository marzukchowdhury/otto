// Otto DOM indexer.
// Finds visible interactive elements (including inside open shadow roots), gives each a
// stable numeric id via the data-otto-id attribute, and returns a compact description.
// Ids are stable across observations: an element keeps its id for as long as it lives.
(() => {
  const SELECTOR = [
    "a[href]", "button", "input", "select", "textarea", "summary", "details",
    "[role=button]", "[role=link]", "[role=checkbox]", "[role=radio]", "[role=tab]",
    "[role=menuitem]", "[role=option]", "[role=switch]", "[role=combobox]", "[role=textbox]",
    "[role=searchbox]", "[role=slider]", "[contenteditable='']", "[contenteditable=true]",
    "[onclick]", "[tabindex]:not([tabindex='-1'])",
  ].join(",");
  const SENSITIVE = /(passw|card.?num|cc-?num|cvv|cvc|security.?code|ssn|social.?security|iban|routing)/i;

  if (window.__ottoNextId === undefined) window.__ottoNextId = 1;

  const isOverlay = (el) => el.closest && el.closest("[data-otto-overlay]");

  const collect = (root, out) => {
    root.querySelectorAll(SELECTOR).forEach((el) => out.add(el));
    root.querySelectorAll("*").forEach((el) => { if (el.shadowRoot) collect(el.shadowRoot, out); });
    return out;
  };

  const visible = (el) => {
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return null;
    const style = getComputedStyle(el);
    if (style.visibility === "hidden" || style.display === "none" || Number(style.opacity) === 0) return null;
    if (el.type === "hidden") return null;
    return rect;
  };

  const text = (s) => (s || "").replace(/\s+/g, " ").trim();

  const labelFor = (el) => {
    const aria = el.getAttribute("aria-label");
    if (aria) return text(aria);
    const by = el.getAttribute("aria-labelledby");
    if (by) {
      const t = by.split(/\s+/).map((id) => document.getElementById(id)?.innerText || "").join(" ");
      if (text(t)) return text(t);
    }
    if (el.id) {
      const lab = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lab && text(lab.innerText)) return text(lab.innerText);
    }
    const wrap = el.closest("label");
    if (wrap && text(wrap.innerText)) return text(wrap.innerText);
    if (el.tagName === "IMG" || el.getAttribute("alt")) return text(el.getAttribute("alt"));
    if (el.tagName === "SELECT" || el.tagName === "INPUT" || el.tagName === "TEXTAREA") {
      return text(el.getAttribute("title") || el.getAttribute("name") || el.id || "");
    }
    const inner = text(el.innerText || el.textContent);
    if (inner) return inner.slice(0, 160);
    const img = el.querySelector && el.querySelector("img[alt]");
    if (img) return text(img.getAttribute("alt"));
    return text(el.getAttribute("title") || el.getAttribute("name") || "");
  };

  const roleOf = (el) => {
    const explicit = el.getAttribute("role");
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute("type") || "").toLowerCase();
    if (tag === "a") return "link";
    if (tag === "button" || tag === "summary") return "button";
    if (tag === "select") return "combobox";
    if (tag === "textarea") return "textbox";
    if (tag === "input") {
      if (["checkbox", "radio"].includes(type)) return type;
      if (["submit", "button", "reset", "image"].includes(type)) return "button";
      if (type === "search") return "searchbox";
      if (type === "file") return "file";
      return "textbox";
    }
    if (el.isContentEditable) return "textbox";
    return tag;
  };

  const vw = window.innerWidth, vh = window.innerHeight;
  const elements = [];
  for (const el of collect(document, new Set())) {
    if (isOverlay(el)) continue;
    const rect = visible(el);
    if (!rect) continue;
    let id = el.getAttribute("data-otto-id");
    if (!id) { id = String(window.__ottoNextId++); el.setAttribute("data-otto-id", id); }
    const tag = el.tagName.toLowerCase();
    const type = el.getAttribute("type")?.toLowerCase() || null;
    const ident = [type, el.name, el.id, el.getAttribute("autocomplete"), el.getAttribute("placeholder")].join(" ");
    const sensitive = type === "password" || SENSITIVE.test(ident);
    const info = {
      id: Number(id), tag, role: roleOf(el), name: labelFor(el), type,
      placeholder: el.getAttribute("placeholder"),
      href: tag === "a" ? el.href : null,
      disabled: !!el.disabled || el.getAttribute("aria-disabled") === "true",
      sensitive,
      in_viewport: rect.bottom > 0 && rect.right > 0 && rect.top < vh && rect.left < vw,
      bbox: { x: rect.x, y: rect.y, width: rect.width, height: rect.height },
    };
    if (["input", "textarea", "select"].includes(tag) && type !== "file") {
      info.value = sensitive ? (el.value ? "***" : "") : (el.value || "").slice(0, 200);
    }
    if (type === "checkbox" || type === "radio" || el.getAttribute("aria-checked")) {
      info.checked = type ? !!el.checked : el.getAttribute("aria-checked") === "true";
    }
    // Native HTML5 validation bubbles are not in the DOM, so surface them explicitly.
    if (el.willValidate && el.value && el.validity && !el.validity.valid) info.error = el.validationMessage;
    if (tag === "select") info.options = Array.from(el.options).map((o) => text(o.text)).slice(0, 25);
    elements.push(info);
  }

  // Cookie / consent banners: find the most privacy-preserving button, if any.
  let consent = null;
  const consentBox = /(cookie|consent|gdpr|privacy-banner|onetrust|cmp)/i;
  const prefer = [/reject all/i, /decline/i, /only necessary|necessary only|essential only/i, /reject/i, /no,? thanks/i, /close/i];
  const candidates = elements.filter((e) => {
    const el = document.querySelector(`[data-otto-id="${e.id}"]`);
    let node = el;
    for (let i = 0; node && i < 8; i++, node = node.parentElement) {
      if (consentBox.test((node.id || "") + " " + (node.className?.toString() || "") + " " + (node.getAttribute?.("aria-label") || ""))) return true;
    }
    return false;
  });
  for (const pattern of prefer) {
    const hit = candidates.find((e) => pattern.test(e.name));
    if (hit) { consent = hit.id; break; }
  }

  return {
    url: location.href,
    title: document.title,
    elements,
    text: (document.body?.innerText || "").replace(/\n{3,}/g, "\n\n").slice(0, 20000),
    scroll_y: window.scrollY,
    scroll_height: document.documentElement.scrollHeight,
    viewport_height: vh,
    consent_button: consent,
  };
})();
