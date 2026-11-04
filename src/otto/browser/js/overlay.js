// Otto's on-page presence: a status pill, a highlight ring for the element being used,
// and numbered "set-of-marks" boxes drawn only while taking the model's screenshot.
// Installed with addInitScript so it survives navigations. Everything is pointer-events:none
// and tagged data-otto-overlay so the DOM indexer ignores it.
(() => {
  if (window.__otto) return;
  const ROOT_ID = "__otto_overlay_root";
  const css = `
    #${ROOT_ID}{position:fixed;inset:0;pointer-events:none;z-index:2147483647;font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
    #${ROOT_ID} .otto-pill{position:fixed;right:18px;bottom:18px;display:flex;align-items:center;gap:10px;max-width:420px;
      padding:10px 14px;border-radius:999px;background:rgba(17,24,39,.92);color:#f9fafb;font-size:13px;line-height:1.35;
      box-shadow:0 10px 30px rgba(0,0,0,.25);backdrop-filter:blur(6px);transition:opacity .25s}
    #${ROOT_ID} .otto-face{flex:none;width:22px;height:22px;border-radius:50%;background:linear-gradient(135deg,#a78bfa,#38bdf8);
      box-shadow:0 0 0 0 rgba(167,139,250,.7);animation:otto-pulse 1.6s infinite}
    #${ROOT_ID} .otto-ring{position:fixed;border:3px solid #8b5cf6;border-radius:10px;box-shadow:0 0 0 6px rgba(139,92,246,.25),0 0 24px rgba(139,92,246,.6);
      transition:all .2s ease-out;animation:otto-pop .2s ease-out}
    #${ROOT_ID} .otto-bubble{position:fixed;padding:4px 10px;border-radius:8px;background:#8b5cf6;color:#fff;font-size:12px;font-weight:600;white-space:nowrap;
      max-width:360px;overflow:hidden;text-overflow:ellipsis}
    #${ROOT_ID} .otto-mark{position:fixed;border:2px solid var(--c);border-radius:3px}
    #${ROOT_ID} .otto-mark span{position:absolute;top:-2px;left:-2px;transform:translateY(-100%);background:var(--c);color:#fff;font:700 11px/1.2 monospace;padding:1px 3px;border-radius:3px 3px 3px 0}
    @keyframes otto-pulse{0%{box-shadow:0 0 0 0 rgba(167,139,250,.7)}70%{box-shadow:0 0 0 10px rgba(167,139,250,0)}100%{box-shadow:0 0 0 0 rgba(167,139,250,0)}}
    @keyframes otto-pop{from{transform:scale(1.06);opacity:0}to{transform:scale(1);opacity:1}}
  `;
  const root = () => {
    let r = document.getElementById(ROOT_ID);
    if (!r && document.documentElement) {
      r = document.createElement("div");
      r.id = ROOT_ID;
      r.setAttribute("data-otto-overlay", "");
      const style = document.createElement("style");
      style.textContent = css;
      r.appendChild(style);
      document.documentElement.appendChild(r);
    }
    return r;
  };
  const el = (cls, parent) => { const d = document.createElement("div"); d.className = cls; d.setAttribute("data-otto-overlay", ""); parent.appendChild(d); return d; };
  const COLORS = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6", "#8b5cf6", "#ec4899", "#14b8a6", "#f97316"];

  window.__otto = {
    status(message) {
      const r = root(); if (!r) return;
      let pill = r.querySelector(".otto-pill");
      if (!pill) {
        pill = el("otto-pill", r);
        el("otto-face", pill);
        const t = document.createElement("div"); t.className = "otto-text"; pill.appendChild(t);
      }
      pill.querySelector(".otto-text").textContent = "Otto: " + message;
    },
    highlight(id, label) {
      const r = root(); if (!r) return false;
      r.querySelectorAll(".otto-ring,.otto-bubble").forEach((n) => n.remove());
      const target = document.querySelector(`[data-otto-id="${id}"]`);
      if (!target) return false;
      const b = target.getBoundingClientRect();
      const ring = el("otto-ring", r);
      Object.assign(ring.style, { left: b.left - 5 + "px", top: b.top - 5 + "px", width: b.width + 10 + "px", height: b.height + 10 + "px" });
      if (label) {
        const bubble = el("otto-bubble", r);
        bubble.textContent = label;
        const top = b.top > 34 ? b.top - 32 : b.bottom + 8;
        Object.assign(bubble.style, { left: Math.max(4, b.left) + "px", top: top + "px" });
      }
      clearTimeout(window.__ottoRingTimer);
      window.__ottoRingTimer = setTimeout(() => r.querySelectorAll(".otto-ring,.otto-bubble").forEach((n) => n.remove()), 2500);
      return true;
    },
    marks(on) {
      // While marks are on, Otto's own pill and ring are hidden so the model never sees them.
      const r = root(); if (!r) return;
      r.querySelectorAll(".otto-mark").forEach((n) => n.remove());
      r.querySelectorAll(".otto-pill,.otto-ring,.otto-bubble").forEach((n) => { n.style.visibility = on ? "hidden" : ""; });
      if (!on) return;
      const vw = innerWidth, vh = innerHeight;
      document.querySelectorAll("[data-otto-id]").forEach((node) => {
        const b = node.getBoundingClientRect();
        if (b.width < 2 || b.height < 2 || b.bottom < 0 || b.top > vh || b.right < 0 || b.left > vw) return;
        const id = node.getAttribute("data-otto-id");
        const m = el("otto-mark", r);
        m.style.setProperty("--c", COLORS[Number(id) % COLORS.length]);
        Object.assign(m.style, { left: b.left + "px", top: b.top + "px", width: b.width + "px", height: b.height + "px" });
        const tag = document.createElement("span"); tag.textContent = id; m.appendChild(tag);
      });
    },
    setVisible(visible) {
      const r = root(); if (r) r.style.display = visible ? "" : "none";
    },
  };
})();
