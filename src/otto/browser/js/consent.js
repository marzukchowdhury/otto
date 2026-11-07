// Otto cookie / consent banner finder. Runs in every frame (some CMPs live in an iframe).
// Finds the button that best dismisses a consent banner, preferring the privacy-preserving
// choice (reject / necessary only). Accept is used only when allowAccept is true AND the
// banner offers no way to reject. Marks the chosen button with data-otto-consent and returns
// {token, label, kind}; returns null when there is no banner.
(allowAccept) => {
  const KNOWN_REJECT = [
    "#onetrust-reject-all-handler", ".ot-pc-refuse-all-handler",
    "#CybotCookiebotDialogBodyButtonDecline", "#CybotCookiebotDialogBodyLevelButtonLevelOptinDeclineAll",
    "#didomi-notice-disagree-button", ".didomi-continue-without-agreeing",
    "[data-testid='uc-deny-all-button']",
    ".qc-cmp2-summary-buttons button[mode='secondary']",
    "#truste-consent-required", ".cky-btn-reject", ".osano-cm-denyAll", ".cmplz-deny",
    ".iubenda-cs-reject-btn", ".fc-cta-do-not-consent", "button.sp_choice_type_13",
    "#cookiescript_reject", ".cc-deny", "[data-cookiefirst-action='reject']",
    ".moove-gdpr-infobar-reject-btn", "#tarteaucitronAllDenied2", ".js-cookie-consent-reject",
  ];
  const KNOWN_ACCEPT = [
    "#onetrust-accept-btn-handler",
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll", "#CybotCookiebotDialogBodyButtonAccept",
    "#didomi-notice-agree-button", "[data-testid='uc-accept-all-button']",
    ".qc-cmp2-summary-buttons button[mode='primary']",
    "#truste-consent-button", ".cky-btn-accept", ".osano-cm-accept-all", ".cmplz-accept",
    ".iubenda-cs-accept-btn", ".fc-cta-consent", "button.sp_choice_type_11",
    "#cookiescript_accept", ".cc-allow", ".cc-dismiss", "[data-cookiefirst-action='accept']",
  ];
  // Ordered: earlier patterns are the better (more private) choice.
  const REJECT = [
    /\b(reject|decline|refuse|deny|disable) all\b/i,
    /\b(only|strictly) (necessary|essential|required)\b|\b(necessary|essential|required)( cookies)? only\b|\buse (necessary|essential)\b/i,
    /\b(reject|decline|refuse) (non-essential|optional|additional|unnecessary)/i,
    /\bcontinue without (accepting|agreeing|consent)/i,
    /^(reject|decline|refuse|deny|disagree)\b/i,
    /\b(do not|don't) (accept|agree|consent)\b|\bi disagree\b/i,
  ];
  const ACCEPT = [
    /^(accept|allow|agree to) all\b/i,
    /^(yes,? )?(i )?(accept|agree|consent)\b/i,
    /^allow( cookies)?$/i,
    /^(got it|ok|okay|understood|continue)!?$/i,
    /\baccept (all )?cookies\b|\bi agree\b/i,
  ];
  const CMP = /(cookie|consent|gdpr|onetrust|cybot|didomi|qc-cmp|usercentrics|sp_message|truste|osano|cky-|cmplz|iubenda|fc-consent|cmp-|cmp_|privacy-banner|cc-window|tarteaucitron)/i;
  const ABOUT = /\b(cookies?|consent|gdpr|personal data|your privacy|our partners|tracking technologies|privacy choices)\b/i;
  const CLICKABLE = "button, a, [role=button], input[type=button], input[type=submit], [onclick]";

  const visible = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const s = getComputedStyle(el);
    return s.visibility !== "hidden" && s.display !== "none" && Number(s.opacity) !== 0;
  };
  const label = (el) =>
    (el.innerText || el.value || el.getAttribute("aria-label") || el.getAttribute("title") || "")
      .replace(/\s+/g, " ").trim();

  const roots = [];
  const addRoots = (root) => {
    roots.push(root);
    root.querySelectorAll("*").forEach((el) => { if (el.shadowRoot) addRoots(el.shadowRoot); });
  };
  addRoots(document);
  const all = (sel) => roots.flatMap((r) => Array.from(r.querySelectorAll(sel)));

  // In a small iframe whose whole text is about cookies, the frame itself is the banner.
  const bodyText = (document.body?.innerText || "").slice(0, 6000);
  const frameIsBanner = window.top !== window && bodyText.length < 5000 && ABOUT.test(bodyText);

  const bannerOf = (el) => {
    let node = el;
    for (let i = 0; node && i < 12; i++) {
      if (node.nodeType === 1) {
        const ident = `${node.id || ""} ${node.className?.toString?.() || ""} ${node.getAttribute("aria-label") || ""}`;
        if (CMP.test(ident)) return node;
        const role = node.getAttribute("role");
        const pos = getComputedStyle(node).position;
        if (role === "dialog" || role === "alertdialog" || node.tagName === "DIALOG" || pos === "fixed" || pos === "sticky") {
          const t = (node.innerText || "").slice(0, 4000);
          if (ABOUT.test(t)) return node;
        }
      }
      node = node.parentNode || node.host; // climb out of shadow roots too
    }
    return frameIsBanner ? document.body : null;
  };

  const mark = (el, kind) => {
    const token = String(Date.now() % 1e9) + Math.floor(Math.random() * 1000);
    el.setAttribute("data-otto-consent", token);
    return { token, label: label(el).slice(0, 60) || kind, kind };
  };

  // 1) Known CMP buttons (most reliable).
  for (const sel of KNOWN_REJECT) {
    const el = all(sel).find(visible);
    if (el) return mark(el, "reject");
  }
  // 2) Text patterns, but only for buttons inside something that is clearly a consent banner,
  //    so an "I agree" on a terms page or a checkout form is never touched.
  const candidates = all(CLICKABLE).filter((el) => {
    if (!visible(el)) return false;
    const t = label(el);
    return t && t.length <= 50 && bannerOf(el);
  });
  for (const re of REJECT) {
    const el = candidates.find((c) => re.test(label(c)));
    if (el) return mark(el, "reject");
  }
  if (!allowAccept) return null;
  for (const sel of KNOWN_ACCEPT) {
    const el = all(sel).find(visible);
    if (el) return mark(el, "accept");
  }
  for (const re of ACCEPT) {
    const el = candidates.find((c) => re.test(label(c)));
    if (el) return mark(el, "accept");
  }
  return null;
}
