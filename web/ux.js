/* Shared UX helpers: toasts, safe API calls, theme, keyboard help, drag-and-drop, markdown, onboarding. */
(function (root) {
  "use strict";
  const doc = root.document;
  const $ = (s, el = doc) => el.querySelector(s);
  const h = (tag, attrs = {}, parent, text) => {
    const e = doc.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "on") Object.entries(v).forEach(([ev, fn]) => e.addEventListener(ev, fn));
      else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  };

  // ---------------------------------------------------------------- toasts
  function toast(message, kind = "info", opts = {}) {
    let box = $("#toasts");
    if (!box) box = h("div", {id: "toasts", role: "status", "aria-live": "polite"}, doc.body);
    const t = h("div", {class: "toast " + kind}, box);
    h("span", {class: "toast-msg"}, t, message);
    if (opts.action) h("button", {class: "toast-act", on: {click: () => { opts.action.run(); t.remove(); }}}, t, opts.action.label);
    h("button", {class: "toast-x", "aria-label": "dismiss", on: {click: () => t.remove()}}, t, "×");
    const ms = opts.ms ?? (kind === "error" ? 9000 : 4500);
    if (ms) setTimeout(() => t.remove(), ms);
    return t;
  }
  const friendly = e => {
    const m = String((e && e.message) || e || "unknown error");
    if (/Failed to fetch|NetworkError|Load failed/i.test(m)) return "Can't reach the NeuroForge server. Is it still running?";
    if (/timed out/i.test(m)) return m;
    return m.length > 300 ? m.slice(0, 300) + "…" : m;
  };

  // ---------------------------------------------------------------- api with timeout + retry for idempotent calls
  async function request(path, body, {method, timeout = 60000, retries} = {}) {
    if (root.NF_STATIC) return root.NFBrowser.handle(path, body);
    const verb = method || (body === undefined ? "GET" : "POST");
    const tries = retries ?? (verb === "GET" ? 2 : 0);
    for (let attempt = 0; ; attempt++) {
      const ctl = new AbortController(), timer = setTimeout(() => ctl.abort(), timeout);
      try {
        const r = await fetch(path, body === undefined ? {method: verb, signal: ctl.signal}
          : {method: verb, headers: {"content-type": "application/json"}, body: JSON.stringify(body), signal: ctl.signal});
        if (!r.ok) {
          const detail = (await r.json().catch(() => ({}))).detail;
          const err = new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `${r.status} ${r.statusText}`);
          err.status = r.status; throw err;
        }
        return await r.json();
      } catch (e) {
        if (e.name === "AbortError") e = new Error(`request to ${path} timed out after ${timeout / 1000}s`);
        if (attempt >= tries || (e.status && e.status < 500)) throw e;
        await new Promise(res => setTimeout(res, 400 * (attempt + 1)));
      } finally { clearTimeout(timer); }
    }
  }

  // ---------------------------------------------------------------- busy buttons
  async function busy(btn, label, fn) {
    const old = btn.textContent; btn.disabled = true; btn.classList.add("busy"); if (label) btn.textContent = label;
    try { return await fn(); } finally { btn.disabled = false; btn.classList.remove("busy"); btn.textContent = old; }
  }

  // ---------------------------------------------------------------- storage
  const store = {
    get(k, d) { try { const v = root.localStorage.getItem("neuroforge." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { root.localStorage.setItem("neuroforge." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
  };

  // ---------------------------------------------------------------- theme
  function applyTheme(t) {
    doc.documentElement.dataset.theme = t;
    const b = $("#btn-theme"); if (b) { b.textContent = t === "light" ? "☾" : "☀"; b.title = t === "light" ? "Dark theme" : "Light theme"; }
  }
  function initTheme() {
    const pref = store.get("theme", root.matchMedia && root.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
    applyTheme(pref);
    const b = $("#btn-theme"); if (b) b.onclick = () => { const t = doc.documentElement.dataset.theme === "light" ? "dark" : "light"; applyTheme(t); store.set("theme", t); };
  }

  // ---------------------------------------------------------------- modal + help
  function modal(title, build, {wide} = {}) {
    const back = h("div", {class: "modal-back", on: {click: ev => { if (ev.target === back) close(); }}}, doc.body);
    const box = h("div", {class: "modal" + (wide ? " wide" : ""), role: "dialog", "aria-modal": "true", "aria-label": title}, back);
    const head = h("div", {class: "modal-head"}, box);
    h("h2", {}, head, title);
    h("button", {class: "toast-x", "aria-label": "close", on: {click: () => close()}}, head, "×");
    const body = h("div", {class: "modal-body"}, box);
    const close = () => { back.remove(); doc.removeEventListener("keydown", esc); };
    const esc = ev => { if (ev.key === "Escape") close(); };
    doc.addEventListener("keydown", esc);
    build(body, close);
    const f = box.querySelector("button, input, select, textarea"); if (f) f.focus();
    return close;
  }
  const SHORTCUTS = [
    ["Ctrl/⌘ + Z", "undo"], ["Ctrl/⌘ + Shift + Z", "redo"], ["Ctrl + Y", "redo (alternative)"], ["Delete / Backspace", "delete the selected block or wire"],
    ["Ctrl/⌘ + D", "duplicate the selected block"], ["F", "fit the graph to the view"], ["L", "tidy the layout"],
    ["/", "search the block palette"], ["Esc", "cancel wiring / deselect / close dialogs"], ["?", "this help"],
    ["1 · 2 · 3 · 4 · 5", "switch tabs (Assistant, Studio, Guided, Research, Runs)"],
    ["Enter / Shift+Enter", "Assistant: send / new line"], ["/ (in the Assistant)", "slash commands: /build /train /research /pinn /code …"],
  ];
  function showHelp() {
    modal("Keyboard shortcuts & tips", body => {
      const t = h("table", {class: "keys"}, body);
      SHORTCUTS.forEach(([k, v]) => { const tr = h("tr", {}, t); h("td", {}, tr).appendChild(h("kbd", {}, null, k)); h("td", {}, tr, v); });
      h("h3", {}, body, "Tips");
      ["Drag blocks from the palette onto the canvas, or click them to add.",
       "Click a block's right dot, then another block's left dot, to wire them.",
       "Your Studio graph is saved in this browser automatically.",
       "Assistant: type / for commands, attach a CSV with the paperclip, and click any suggestion chip.",
       "Research tab: drop a CSV and let the agents read the literature, plan, experiment and report."].forEach(x => h("p", {class: "muted"}, body, x));
    });
  }

  // ---------------------------------------------------------------- drag & drop files
  function dropZone(el, onFile, accept = /\.(csv|tsv|txt|parquet)$/i) {
    const on = ev => { ev.preventDefault(); el.classList.add("drag"); };
    const off = () => el.classList.remove("drag");
    el.addEventListener("dragover", on); el.addEventListener("dragenter", on);
    el.addEventListener("dragleave", off);
    el.addEventListener("drop", ev => {
      ev.preventDefault(); off();
      const f = ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (!f) return;
      if (!accept.test(f.name)) { toast(`"${f.name}" isn't a CSV/TSV file.`, "error"); return; }
      if (f.size > 200 * 1024 * 1024) { toast("That file is over 200 MB; please sample it first.", "error"); return; }
      onFile(f);
    });
  }

  // ---------------------------------------------------------------- tiny, safe markdown (escapes HTML first)
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  function inline(s) {
    return esc(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/_([^_]+)_/g, "<i>$1</i>")
      .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
      .replace(/(^|\s)(https?:\/\/[^\s<]+)/g, '$1<a href="$2" target="_blank" rel="noopener">$2</a>');
  }
  function markdown(md) {
    const out = [], lines = String(md).split("\n");
    for (let i = 0; i < lines.length; i++) {
      const l = lines[i];
      if (/^\|/.test(l)) {
        const rows = [];
        while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]);
        i--;
        const cells = r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
        out.push("<table><thead><tr>" + cells(rows[0]).map(c => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
          rows.slice(2).map(r => "<tr>" + cells(r).map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>");
      } else if (/^#{1,4} /.test(l)) { const n = l.match(/^#+/)[0].length; out.push(`<h${n + 1}>${inline(l.slice(n + 1))}</h${n + 1}>`); }
      else if (/^- /.test(l)) {
        const items = [];
        while (i < lines.length && /^- /.test(lines[i])) items.push(lines[i++].slice(2));
        i--; out.push("<ul>" + items.map(x => `<li>${inline(x)}</li>`).join("") + "</ul>");
      } else if (/^> /.test(l)) out.push(`<blockquote>${inline(l.slice(2))}</blockquote>`);
      else if (l.trim()) out.push(`<p>${inline(l)}</p>`);
    }
    return out.join("\n");
  }

  // ---------------------------------------------------------------- copy & download that work in sandboxed viewers
  async function copyText(text, btn) {
    try { await root.navigator.clipboard.writeText(text); toast("Copied to the clipboard.", "ok", {ms: 2000}); if (btn) btn.textContent = "Copied ✓"; }
    catch (e) {
      const ta = h("textarea", {class: "copy-fallback"}, doc.body); ta.value = text; ta.select();
      try { doc.execCommand("copy"); toast("Copied.", "ok", {ms: 2000}); } catch (e2) { toast("Copying is blocked here; select the text and copy it manually.", "error"); }
      ta.remove();
    }
  }
  // Inside a claude.ai artifact the frame cannot download directly: files go through the host's "downloads"
  // capability, whose allowlist has no .py/.nfproj, so those are offered as .txt/.json.
  const hosted = () => !!(root.claude && typeof root.claude.use === "function");
  let dlNs = null;
  const dlCap = () => dlNs || (dlNs = Promise.resolve().then(() => root.claude.use("downloads")).catch(() => null));
  const SAVE_OK = /\.(txt|json|md|csv|html|svg|zip|pdf|png|jpe?g|xlsx|docx)$/i;
  async function hostSave(name, data) {
    const d = await dlCap();
    if (!d) { toast("Saving files isn't available in this view; use the Copy buttons instead.", "warn"); return; }
    const fn = SAVE_OK.test(name) ? name : name + (/\.(nfproj|json)$/i.test(name) ? ".json" : ".txt");
    try { await d.save({filename: fn, data}); toast(`Saved ${fn}.`, "ok", {ms: 2500}); }
    catch (e) { if (e && e.code !== "declined") toast(`Couldn't save ${fn}: ${e.message || e.code}`, "error"); }
  }
  function downloadText(name, text, type = "text/plain") {
    if (hosted()) { hostSave(name, text); return; }
    const a = h("a", {href: URL.createObjectURL(new Blob([text], {type})), download: name}, doc.body); a.click(); a.remove();
  }
  doc.addEventListener("click", ev => {
    const a = ev.target && ev.target.closest && ev.target.closest("a[download]");
    if (!a || !hosted() || !a.href) return;
    ev.preventDefault();
    fetch(a.href).then(r => r.blob()).then(b => hostSave(a.getAttribute("download") || a.href.split("/").pop() || "file.txt", b))
      .catch(e => toast("Couldn't read that file: " + friendly(e), "error"));
  }, true);

  // ---------------------------------------------------------------- onboarding
  function welcome() {
    if (store.get("welcomed", false)) return;
    modal("Welcome to NeuroForge", (body, close) => {
      [["Assistant", "Chat with NeuroForge: describe a model, drop in a CSV or ask a question. It builds, checks, trains, explains and exports for you, and shows every step as a live card."],
       ["Studio", "Draw a network from blocks (MLPs, CNNs, Transformers, GNNs, Neural ODEs, PINNs). It is type-checked as you go and turned into PyTorch code."],
       ["Guided", "Upload a CSV and get a trained, explained model with a health check and an honest baseline."],
       ["Research", "Agents read your dataset, search the literature, plan experiments, train and critique models, build an ensemble and write a cited report."],
       ["Runs", "Compare finished runs side by side."]].forEach(([t, d]) => { const p = h("p", {}, body); h("b", {}, p, t + ": "); p.append(d); });
      h("p", {class: "muted"}, body, "Press ? any time for keyboard shortcuts.");
      h("button", {class: "primary", on: {click: () => { store.set("welcomed", true); close(); }}}, body, "Let's go");
    });
  }

  // ---------------------------------------------------------------- global error net
  root.addEventListener("error", e => toast("Something went wrong: " + friendly(e.error || e.message), "error"));
  root.addEventListener("unhandledrejection", e => toast(friendly(e.reason), "error"));
  root.addEventListener("offline", () => toast("You are offline. The browser demo keeps working; server features will fail.", "warn"));

  root.NFUX = {$, h, toast, friendly, request, busy, store, initTheme, modal, showHelp, dropZone, markdown, esc, copyText, downloadText, welcome};
})(typeof globalThis !== "undefined" ? globalThis : this);
