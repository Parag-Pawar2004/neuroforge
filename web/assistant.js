/* NeuroForge Assistant: a chat interface that drives the whole platform through tools and renders each tool's
 * result as a rich, live card (graphs, diagnostics, code, data profiles, training curves, agent timelines,
 * physics solutions). Claude picks the tools when the Python app has ANTHROPIC_API_KEY; otherwise the offline
 * planner in web/agent.js does. Tools run here, against the same /api/* routes as the Studio, so the chat works
 * on the server and in the zero-install browser demo alike. */
(function (root) {
  "use strict";
  const U = root.NFUX, A = root.NFAgent, E = root.NFEngine, STATIC = !!root.NF_STATIC;
  const {h, $} = U;
  const NS = "http://www.w3.org/2000/svg";
  const api = (path, body, opts = {}) => U.request(path, body, opts);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const fmt = (v, d = 3) => v == null || Number.isNaN(+v) ? "–" : Math.abs(+v) >= 1e4 || (Math.abs(+v) < 1e-3 && +v !== 0) ? (+v).toExponential(2) : (+v).toFixed(d).replace(/\.?0+$/, m => m.includes(".") ? "" : m);
  const svgEl = (tag, attrs = {}, parent, text) => {
    const e = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => v !== undefined && v !== null && e.setAttribute(k, v));
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  };

  // ================================================================== workspace state
  const W = {
    health: {mode: STATIC ? "browser" : "server", llm: "offline"},
    forceOffline: U.store.get("assistant.offline", false),
    compile: null, dataset: null, lastRun: null, runIds: [], science: {}, samples: [], examples: [], ops: [],
    attachments: [], busy: false, stop: false, cancelers: [],
  };
  const studio = () => root.NFStudio;
  const currentGraph = () => (studio() ? studio().getGraph() : null);
  const hasModel = () => { const g = currentGraph(); return !!(g && g.nodes && g.nodes.length); };
  function setGraph(g) { if (studio()) studio().loadGraph(g); refreshWorkspace(); }
  const useClaude = () => W.health.llm === "claude" && !W.forceOffline;

  // ================================================================== tiny renderers: markdown, code, charts, graphs
  function md(text) {
    const esc = U.esc, out = [], lines = String(text || "").split("\n");
    const inline = s => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/(^|[^\w*])_([^_\n]+)_(?=[^\w]|$)/g, "$1<i>$2</i>").replace(/(^|[^*])\*([^*\n]+)\*(?=[^*]|$)/g, "$1<i>$2</i>")
      .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    for (let i = 0; i < lines.length; i++) {
      const l = lines[i];
      if (/^```/.test(l)) {
        const lang = l.slice(3).trim(), buf = [];
        while (++i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i]);
        out.push(`<pre class="code">${lang === "python" || lang === "py" ? highlightPy(buf.join("\n")) : esc(buf.join("\n"))}</pre>`);
      } else if (/^#{1,4} /.test(l)) { const n = l.match(/^#+/)[0].length; out.push(`<h${Math.min(6, n + 2)}>${inline(l.slice(n + 1))}</h${Math.min(6, n + 2)}>`); }
      else if (/^\s*[-*] /.test(l)) { const items = []; while (i < lines.length && /^\s*[-*] /.test(lines[i])) items.push(lines[i++].replace(/^\s*[-*] /, "")); i--; out.push("<ul>" + items.map(x => `<li>${inline(x)}</li>`).join("") + "</ul>"); }
      else if (/^\s*\d+[.)] /.test(l)) { const items = []; while (i < lines.length && /^\s*\d+[.)] /.test(lines[i])) items.push(lines[i++].replace(/^\s*\d+[.)] /, "")); i--; out.push("<ol>" + items.map(x => `<li>${inline(x)}</li>`).join("") + "</ol>"); }
      else if (/^\|/.test(l)) {
        const rows = []; while (i < lines.length && /^\|/.test(lines[i])) rows.push(lines[i++]); i--;
        const cells = r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
        out.push("<table><thead><tr>" + cells(rows[0]).map(c => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
          rows.slice(2).map(r => "<tr>" + cells(r).map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>");
      } else if (/^> /.test(l)) out.push(`<blockquote>${inline(l.slice(2))}</blockquote>`);
      else if (l.trim()) out.push(`<p>${inline(l)}</p>`);
    }
    return out.join("");
  }
  const PY_KW = new Set("def class return import from as if elif else for while in not and or is None True False with lambda self super pass raise try except finally yield".split(" "));
  function highlightPy(src) {  // one pass, so a replacement never re-matches its own markup
    const esc = U.esc;
    const re = /(#[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|\b(\d+\.?\d*(?:e-?\d+)?)\b|\b([A-Za-z_]\w*)\b/g;
    let out = "", last = 0, m;
    while ((m = re.exec(src))) {
      out += esc(src.slice(last, m.index)); last = re.lastIndex;
      const [tok, com, str, num, word] = m;
      out += com ? `<span class="c">${esc(com)}</span>` : str ? `<span class="s">${esc(str)}</span>` : num ? `<span class="n">${num}</span>`
        : PY_KW.has(word) ? `<span class="k">${word}</span>` : /^(nn|torch|F)$/.test(word) ? `<span class="m">${word}</span>` : esc(tok);
    }
    return out + esc(src.slice(last));
  }

  /** Line chart. series: [{name, values, color, dash}] (x = index, or xs). */
  function lineChart(parent, series, {height = 150, log = false, xs = null, vline = null, ylabel = "", xlabel = ""} = {}) {
    const w = 520, H = height, L = 46, R = 10, T = 10, B = 22;
    const svg = svgEl("svg", {viewBox: `0 0 ${w} ${H}`, class: "nf-chart", role: "img", "aria-label": series.map(s => s.name).join(", ")}, parent);
    const tf = v => log ? Math.log10(Math.max(v, 1e-12)) : v;
    const all = series.flatMap(s => s.values.filter(Number.isFinite).map(tf));
    if (!all.length) { svgEl("text", {x: w / 2, y: H / 2, "text-anchor": "middle", class: "nf-axis"}, svg, "waiting for data…"); return svg; }
    let lo = Math.min(...all), hi = Math.max(...all); if (hi - lo < 1e-12) { hi += 1; lo -= 1; }
    const n = Math.max(...series.map(s => s.values.length)), xv = xs || [...Array(n).keys()];
    const x0 = Math.min(...xv), x1 = Math.max(...xv, x0 + 1e-9);
    const X = v => L + (v - x0) / (x1 - x0 || 1) * (w - L - R), Y = v => T + (1 - (tf(v) - lo) / (hi - lo)) * (H - T - B);
    for (let k = 0; k <= 3; k++) {
      const yv = lo + (hi - lo) * k / 3, y = T + (1 - k / 3) * (H - T - B);
      svgEl("line", {x1: L, x2: w - R, y1: y, y2: y, class: "nf-grid"}, svg);
      svgEl("text", {x: L - 5, y: y + 3, "text-anchor": "end", class: "nf-axis"}, svg, log ? fmt(10 ** yv, 2) : fmt(yv, 2));
    }
    svgEl("text", {x: L, y: H - 4, class: "nf-axis"}, svg, fmt(x0, 2));
    svgEl("text", {x: w - R, y: H - 4, "text-anchor": "end", class: "nf-axis"}, svg, fmt(x1, 2) + (xlabel ? " " + xlabel : ""));
    if (ylabel) svgEl("text", {x: L + 4, y: T + 9, class: "nf-axis"}, svg, ylabel);
    if (vline != null) { svgEl("line", {x1: X(vline), x2: X(vline), y1: T, y2: H - B, class: "nf-vline"}, svg); svgEl("text", {x: X(vline) + 4, y: T + 9, class: "nf-axis"}, svg, "forecast →"); }
    series.forEach((s, si) => {
      const pts = s.values.map((v, i) => Number.isFinite(v) ? `${X(xv[i]).toFixed(1)},${Y(v).toFixed(1)}` : null).filter(Boolean).join(" ");
      svgEl("polyline", {points: pts, class: "nf-line", stroke: s.color || `var(--c${si % 6})`, "stroke-dasharray": s.dash ? "5 4" : null}, svg);
    });
    const leg = h("div", {class: "nf-legend"}, parent);
    series.forEach((s, si) => { const it = h("span", {}, leg); h("i", {style: `background:${s.color || `var(--c${si % 6})`}${s.dash ? ";opacity:.6" : ""}`}, it); it.append(s.name); });
    return svg;
  }
  function viridis(t) {
    const c = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], x = Math.min(0.9999, Math.max(0, t)) * 4, i = Math.floor(x), f = x - i;
    return c[i].map((v, k) => Math.round(v + (c[i + 1][k] - v) * f));
  }
  function heatmap(parent, grid, title, {lower, upper, vars} = {}) {
    const n = grid.length, m = grid[0].length, flat = grid.flat(), lo = Math.min(...flat), hi = Math.max(...flat);
    const box = h("figure", {class: "nf-heat"}, parent);
    const cv = h("canvas", {width: m, height: n}, box), ctx = cv.getContext("2d"), img = ctx.createImageData(m, n);
    for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
      const [r, g, b] = viridis((grid[i][j] - lo) / (hi - lo || 1)), k = ((n - 1 - i) * m + j) * 4;
      img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    const cap = h("figcaption", {}, box); h("b", {}, cap, title); cap.append(` ${fmt(lo, 3)} … ${fmt(hi, 3)}`);
    if (vars && lower) h("div", {class: "muted small"}, cap, `${vars[1]} → [${lower[1]}, ${upper[1]}], ${vars[0]} ↑ [${lower[0]}, ${upper[0]}]`);
  }
  function bars(parent, rows, {max = null, digits = 3, suffix = ""} = {}) {
    const box = h("div", {class: "nf-bars"}, parent), top = max ?? Math.max(...rows.map(r => Math.abs(r.value)), 1e-12);
    rows.forEach(r => {
      const row = h("div", {class: "nf-bar " + (r.cls || "")}, box);
      h("span", {class: "nf-bar-l", title: r.label}, row, r.label);
      const track = h("span", {class: "nf-bar-t"}, row); h("i", {style: `width:${Math.max(1.5, 100 * Math.abs(r.value) / top)}%`}, track);
      h("span", {class: "nf-bar-v"}, row, fmt(r.value, digits) + suffix);
    });
    return box;
  }
  function tiles(parent, items) {
    const box = h("div", {class: "nf-tiles"}, parent);
    items.filter(Boolean).forEach(([label, value, sub, cls]) => { const t = h("div", {class: "nf-tile " + (cls || "")}, box); h("div", {class: "l"}, t, label); h("div", {class: "v"}, t, value); if (sub) h("div", {class: "s"}, t, sub); });
    return box;
  }
  const CAT_COLORS = {io: "var(--c0)", layer: "var(--c1)", activation: "var(--c2)", norm: "var(--c3)", regularization: "var(--c4)", merge: "var(--c5)", sequence: "var(--c1)", graph: "var(--c3)", sciml: "var(--c4)", shape: "var(--muted)"};
  /** Layered left-to-right drawing of a graph with shapes on hover and errors outlined. */
  function graphView(parent, g, result, {fit = false} = {}) {
    const wrap = h("div", {class: "nf-graph"}, parent);
    if (!g || !g.nodes.length) { h("div", {class: "muted"}, wrap, "empty graph"); return wrap; }
    const ids = g.nodes.map(n => n.id), indeg = Object.fromEntries(ids.map(i => [i, 0])), depth = Object.fromEntries(ids.map(i => [i, 0]));
    g.edges.forEach(e => { if (e.dst.node in indeg) indeg[e.dst.node]++; });
    const q = ids.filter(i => !indeg[i]), seen = new Set();
    while (q.length) { const v = q.shift(); seen.add(v); g.edges.filter(e => e.src.node === v).forEach(e => { const d = e.dst.node; if (!(d in depth)) return; depth[d] = Math.max(depth[d], depth[v] + 1); if (--indeg[d] === 0) q.push(d); }); }
    ids.filter(i => !seen.has(i)).forEach((i, k) => depth[i] = k);  // cycles: still draw something
    const cols = {}; ids.forEach(i => (cols[depth[i]] = cols[depth[i]] || []).push(i));
    const NW = 118, NH = 40, GX = 34, GY = 12, nCols = Object.keys(cols).length, nRows = Math.max(...Object.values(cols).map(c => c.length));
    const Wd = nCols * (NW + GX) - GX + 16, Hd = nRows * (NH + GY) - GY + 16, pos = {};
    Object.entries(cols).forEach(([c, list]) => list.forEach((id, r) => { pos[id] = {x: 8 + c * (NW + GX), y: 8 + (Hd - 16 - (list.length * (NH + GY) - GY)) / 2 + r * (NH + GY)}; }));
    const svg = svgEl("svg", {viewBox: `0 0 ${Wd} ${Hd}`, class: "nf-graph-svg", role: "img", "aria-label": `${g.name}: ${g.nodes.length} blocks`}, wrap);
    if (Wd > 1150 && !fit) { svg.style.width = Math.round(Wd * 0.8) + "px"; svg.style.maxWidth = "none"; }
    const bad = new Set(), warn = new Set();
    (result && result.diagnostics || []).forEach(d => (d.nodes || []).forEach(n => (d.severity === "error" ? bad : warn).add(n)));
    const shapeOf = id => result && result.shapes && result.shapes[id] ? "[" + result.shapes[id].map(v => v === null ? "B" : v).join(", ") + "]" : "";
    g.edges.forEach(e => {
      const a = pos[e.src.node], b = pos[e.dst.node]; if (!a || !b) return;
      const x1 = a.x + NW, y1 = a.y + NH / 2, x2 = b.x, y2 = b.y + NH / 2 + (e.dst.port ? 8 : 0), mx = (x1 + x2) / 2;
      const p = svgEl("path", {d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`, class: "nf-edge" + (bad.has(e.dst.node) ? " bad" : "")}, svg);
      svgEl("title", {}, p, `${e.src.node} → ${e.dst.node}${e.dst.port ? " (input " + e.dst.port + ")" : ""}  ${shapeOf(e.src.node)}`);
    });
    g.nodes.forEach(n => {
      const p = pos[n.id], cat = (E.DATA.opsByName[n.op] || {}).category || "shape";
      const grp = svgEl("g", {class: "nf-node" + (bad.has(n.id) ? " bad" : warn.has(n.id) ? " warn" : ""), transform: `translate(${p.x},${p.y})`}, svg);
      svgEl("rect", {width: NW, height: NH, rx: 8}, grp);
      svgEl("rect", {width: 4, height: NH - 12, x: 5, y: 6, rx: 2, fill: CAT_COLORS[cat] || "var(--accent)", class: "nf-cat"}, grp);
      svgEl("text", {x: 15, y: 16, class: "nf-op"}, grp, n.op.length > 15 ? n.op.slice(0, 14) + "…" : n.op);
      svgEl("text", {x: 15, y: 31, class: "nf-shape"}, grp, shapeOf(n.id) || n.id);
      svgEl("title", {}, grp, `${n.id} · ${n.op} ${JSON.stringify(n.params)}${shapeOf(n.id) ? "\noutput " + shapeOf(n.id) : ""}`);
    });
    return wrap;
  }

  /** Compact summary of a graph for the side panel: its blocks in execution order as coloured chips. */
  function graphChips(parent, g, r) {
    const box = h("div", {class: "nf-chips"}, parent), order = (() => { try { return E.topoOrder(g); } catch (e) { return g.nodes.map(n => n.id); } })();
    const bad = new Set((r && r.diagnostics || []).filter(d => d.severity === "error").flatMap(d => d.nodes || []));
    (Array.isArray(order) && order.length ? order : g.nodes.map(n => n.id)).forEach((id, i) => {
      const n = g.nodes.find(x => x.id === id); if (!n) return;
      if (i) h("span", {class: "nf-arrow"}, box, "→");
      const cat = (E.DATA.opsByName[n.op] || {}).category || "shape";
      const c = h("span", {class: "nf-chip" + (bad.has(id) ? " bad" : ""), title: `${id}: ${n.op} ${JSON.stringify(n.params)}`}, box, n.op);
      c.style.setProperty("--cat", CAT_COLORS[cat] || "var(--accent)");
    });
    return box;
  }

  // ================================================================== chat DOM
  let el = {};
  function buildLayout() {
    const pane = $("#tab-assistant");
    pane.innerHTML = "";
    const side = h("aside", {class: "as-side", "aria-label": "Conversations"}, pane);
    h("button", {class: "as-new primary", on: {click: () => newChat()}}, side, "+  New chat");
    el.list = h("nav", {class: "as-list"}, side);
    const foot = h("div", {class: "as-foot"}, side);
    el.modeBox = h("div", {class: "as-mode"}, foot);
    const main = h("section", {class: "as-main"}, pane);
    const head = h("div", {class: "as-head"}, main);
    el.title = h("div", {class: "as-title"}, head, "New chat");
    el.badge = h("span", {class: "as-badge", title: "Who plans the tool calls"}, head);
    h("button", {class: "as-ws-toggle", title: "Show or hide the workspace panel", "aria-label": "Toggle workspace", on: {click: () => pane.classList.toggle("no-ws")}}, head, "◧ Workspace");
    el.scroll = h("div", {class: "as-scroll"}, main);
    el.log = h("div", {class: "as-log", role: "log", "aria-live": "polite"}, el.scroll);
    el.jump = h("button", {class: "as-jump", hidden: true, "aria-label": "Scroll to the latest message", on: {click: () => scrollDown(true)}}, main, "↓");
    el.scroll.addEventListener("scroll", () => { el.jump.hidden = nearBottom(); });
    const comp = h("div", {class: "as-composer"}, main);
    el.suggest = h("div", {class: "as-suggest"}, comp);
    const box = h("div", {class: "as-box"}, comp);
    el.att = h("div", {class: "as-att"}, box);
    el.input = h("textarea", {rows: 1, placeholder: "Ask NeuroForge to build, train, explain or solve something…", "aria-label": "Message"}, box);
    const row = h("div", {class: "as-row"}, box);
    const attach = h("button", {class: "as-icon", title: "Attach a CSV dataset or a .nfproj model", "aria-label": "Attach a file", on: {click: () => fileIn.click()}}, row, "📎");
    const fileIn = h("input", {type: "file", accept: ".csv,.tsv,.txt,.nfproj,.json", multiple: true, hidden: true, on: {change: ev => { [...ev.target.files].forEach(addAttachment); ev.target.value = ""; }}}, row);
    void attach;
    h("span", {class: "as-hint"}, row, "Enter to send · Shift+Enter for a new line · / for commands");
    el.send = h("button", {class: "as-send", "aria-label": "Send", title: "Send", on: {click: () => (W.busy ? stopTurn() : submit())}}, row, "↑");
    el.slash = h("div", {class: "as-slash", hidden: true, role: "listbox"}, comp);
    const ws = h("aside", {class: "as-ws", "aria-label": "Workspace"}, pane);
    el.ws = ws;
    // events
    el.input.addEventListener("input", () => { autosize(); slashMenu(); });
    el.input.addEventListener("keydown", ev => {
      if (!el.slash.hidden && ["ArrowDown", "ArrowUp", "Tab"].includes(ev.key)) { ev.preventDefault(); moveSlash(ev.key === "ArrowUp" ? -1 : 1); return; }
      const on = !el.slash.hidden && el.slash.querySelector(".on");
      if (on && ev.key === "Enter" && el.input.value.trim() !== on.dataset.cmd) { ev.preventDefault(); pickSlash(on.dataset.cmd); return; }
      if (ev.key === "Escape") el.slash.hidden = true;
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); if (!W.busy) submit(); }
    });
    ["dragover", "dragenter"].forEach(t => pane.addEventListener(t, ev => { if ([...(ev.dataTransfer.types || [])].includes("Files")) { ev.preventDefault(); pane.classList.add("drag"); } }));
    pane.addEventListener("dragleave", ev => { if (ev.target === pane || !pane.contains(ev.relatedTarget)) pane.classList.remove("drag"); });
    pane.addEventListener("drop", ev => { if (!ev.dataTransfer.files.length) return; ev.preventDefault(); pane.classList.remove("drag"); [...ev.dataTransfer.files].forEach(addAttachment); el.input.focus(); });
  }
  const nearBottom = () => el.scroll.scrollHeight - el.scroll.scrollTop - el.scroll.clientHeight < 80;
  function scrollDown(force) { if (force || nearBottom() || W.busy) requestAnimationFrame(() => { el.scroll.scrollTop = el.scroll.scrollHeight; }); }
  function autosize() { el.input.style.height = "auto"; el.input.style.height = Math.min(220, el.input.scrollHeight) + "px"; }

  const SLASH = [["/build", "design a model from a description"], ["/train", "train on the loaded data"], ["/research", "run the AutoResearch agents"], ["/compete", "competition mode: CV, ensembles, submission.csv"], ["/code", "show the generated PyTorch"],
    ["/fix", "apply the compiler's fix"], ["/explain", "explain a block or concept"], ["/export", "export and prove equivalence"], ["/data", "load a sample dataset (churn, houses…)"],
    ["/pinn", "solve a PDE (heat, burgers, poisson, oscillator, inverse)"], ["/ode", "fit dynamics (lotka, pendulum, spiral)"], ["/gnn", "graph learning (community, karate)"],
    ["/blocks", "list building blocks"], ["/compare", "compare the last two runs"], ["/studio", "open the visual editor"], ["/help", "what I can do"]];
  function slashMenu() {
    const v = el.input.value;
    if (!/^\/\w*$/.test(v)) { el.slash.hidden = true; return; }
    const items = SLASH.filter(([c]) => c.startsWith(v));
    el.slash.innerHTML = ""; el.slash.hidden = !items.length;
    items.forEach(([c, d], i) => { const b = h("button", {class: i ? "" : "on", "data-cmd": c, role: "option", on: {click: () => pickSlash(c)}}, el.slash); h("b", {}, b, c); h("span", {}, b, d); });
  }
  function moveSlash(d) { const bs = [...el.slash.querySelectorAll("button")]; let i = bs.findIndex(b => b.classList.contains("on")); bs.forEach(b => b.classList.remove("on")); i = (i + d + bs.length) % bs.length; bs[i].classList.add("on"); }
  function pickSlash(c) { el.input.value = c + " "; el.slash.hidden = true; el.input.focus(); autosize(); }

  function addAttachment(f) {
    const kind = /\.nfproj$|\.json$/i.test(f.name) ? "nfproj" : /\.(csv|tsv|txt)$/i.test(f.name) ? "csv" : null;
    if (!kind) { U.toast(`I can read CSV/TSV datasets and .nfproj models; "${f.name}" is neither.`, "warn"); return; }
    if (f.size > 200 * 1024 * 1024) { U.toast("That file is over 200 MB; please sample it first.", "error"); return; }
    W.attachments.push({kind, name: f.name, file: f, size: f.size});
    renderAttachments();
  }
  function renderAttachments() {
    el.att.innerHTML = "";
    W.attachments.forEach((a, i) => {
      const c = h("span", {class: "as-chip"}, el.att, (a.kind === "csv" ? "▦ " : "◇ ") + a.name + ` · ${(a.size / 1024).toFixed(a.size > 1e5 ? 0 : 1)} KB`);
      h("button", {"aria-label": "remove " + a.name, on: {click: () => { W.attachments.splice(i, 1); renderAttachments(); }}}, c, "×");
    });
  }

  // ================================================================== conversations
  const KEY = "assistant.chats.v1";
  let chats = U.store.get(KEY, []), chat = null;
  const save = () => { chats = chats.slice(0, 30); if (!U.store.set(KEY, chats)) { chats.forEach(c => { c.llm = c.llm.slice(-10); }); U.store.set(KEY, chats); } renderList(); };
  function newChat(render = true) {
    chat = {id: Date.now().toString(36), title: "New chat", created: Date.now(), items: [], llm: []};
    if (render) { el.log.innerHTML = ""; welcome(); renderList(); setSuggestions(); el.title.textContent = "New chat"; el.input.focus(); }
  }
  function openChat(id) {
    const c = chats.find(x => x.id === id); if (!c || W.busy) return;
    chat = c; el.log.innerHTML = ""; el.title.textContent = c.title;
    c.items.forEach(it => it.role === "user" ? userBubble(it.text, it.files) : replayAssistant(it));
    if (!c.items.length) welcome();
    renderList(); setSuggestions(); scrollDown(true);
  }
  function persist() {
    if (!chat.items.length) return;
    if (!chats.includes(chat)) chats.unshift(chat);
    chat.updated = Date.now(); chat.llm = chat.llm.slice(-40); save();
  }
  function renderList() {
    el.list.innerHTML = "";
    if (!chats.length) h("div", {class: "muted small as-empty"}, el.list, "Your conversations appear here.");
    chats.forEach(c => {
      const row = h("div", {class: "as-item" + (chat && c.id === chat.id ? " on" : "")}, el.list);
      const b = h("button", {class: "as-open", title: c.title, on: {click: () => openChat(c.id)}}, row);
      h("span", {}, b, c.title); h("small", {}, b, ago(c.updated || c.created));
      h("button", {class: "as-del", "aria-label": "Delete chat " + c.title, title: "Delete", on: {click: () => {
        chats = chats.filter(x => x !== c); save(); if (chat && chat.id === c.id) newChat(); }}}, row, "×");
    });
  }
  const ago = t => { const s = (Date.now() - t) / 1000; return s < 60 ? "just now" : s < 3600 ? Math.round(s / 60) + " min ago" : s < 86400 ? Math.round(s / 3600) + " h ago" : new Date(t).toLocaleDateString(); };

  // ================================================================== messages
  function welcome() {
    const w = h("div", {class: "as-welcome"}, el.log);
    h("div", {class: "as-logo", "aria-hidden": "true"}, w, "NF");
    h("h1", {}, w, "What shall we build today?");
    h("p", {class: "muted"}, w, "Describe a model, drop in a CSV, or ask about anything in deep learning. I build it, type-check it, train it, explain it and ship it with you.");
    const grid = h("div", {class: "as-cards"}, w);
    const science = W.health.mode === "server";
    [["⬡", "Design a model", "a small CNN for 10-class 32×32 images, then show the code"],
     ["▦", "Train on data", "train a model on the churn sample"],
     ["✦", "Let agents find the best model", "run AutoResearch on the houses sample"],
     ["∂", science ? "Solve a physics problem" : "Physics-informed networks", science ? "solve the heat equation with a PINN" : "build a PINN with Fourier features and explain it"],
     ["🏆", "Kaggle-style competition", "run competition mode on the churn sample"],
     ["?", "Learn a concept", "what is overfitting and how do I avoid it?"]].forEach(([icon, t, prompt]) => {
      const b = h("button", {class: "as-card", on: {click: () => send(prompt)}}, grid);
      h("span", {class: "as-card-i"}, b, icon); const tx = h("span", {}, b); h("b", {}, tx, t); h("small", {}, tx, prompt);
    });
    if (STATIC) h("p", {class: "muted small as-note"}, w, "Running fully in your browser: nothing you upload leaves this page. The Python app adds Claude as the planner, ONNX export with an equivalence proof, live PINN / Neural ODE / GNN solving, and web research.");
  }
  function userBubble(text, files = []) {
    el.log.querySelector(".as-welcome")?.remove();
    const m = h("div", {class: "as-msg user"}, el.log), b = h("div", {class: "as-bubble"}, m);
    if (files.length) { const f = h("div", {class: "as-att in"}, b); files.forEach(n => h("span", {class: "as-chip"}, f, "▦ " + n)); }
    if (text) h("div", {}, b, text);
    scrollDown(true);
  }
  function assistantShell() {
    const m = h("div", {class: "as-msg bot"}, el.log);
    h("div", {class: "as-avatar", "aria-hidden": "true"}, m, "NF");
    const body = h("div", {class: "as-body"}, m);
    const thinking = h("div", {class: "as-thinking"}, body); h("i", {}, thinking); h("i", {}, thinking); h("i", {}, thinking);
    return {m, body, thinking, text(t) { if (!t || !t.trim()) return; thinking.remove(); const p = h("div", {class: "as-text"}, body); p.innerHTML = md(t); scrollDown(); return p; }};
  }
  function replayAssistant(it) {
    const s = assistantShell(); s.thinking.remove();
    (it.parts || []).forEach(p => {
      if (p.type === "text") s.text(p.text);
      else if (p.type === "tool") {
        const st = stepShell(s.body, p.tool, p.input); st.done(p.ok, p.label);
        if (p.static && p.static.graph) { graphView(st.card, p.static.graph, null); st.card.hidden = false; }
        else if (p.static && p.static.md) { const d = h("div", {class: "as-text"}, st.card); d.innerHTML = md(p.static.md); st.card.hidden = false; }
        else if (p.static && p.static.code) { const pre = h("pre", {class: "code"}, st.card); pre.innerHTML = highlightPy(p.static.code); st.card.hidden = false; }
        else st.card.hidden = true;
      }
    });
  }
  const TOOL_LABEL = {build_model: "Designing the model", edit_model: "Editing the model", load_example: "Loading the example", compile_model: "Type-checking",
    apply_fix: "Applying the compiler's fix", show_code: "Generating PyTorch code", explain: "Explaining", list_blocks: "Listing building blocks",
    load_dataset: "Reading the dataset", set_target: "Setting the target column", train_model: "Training", auto_research: "Running AutoResearch agents", compete: "Running Competition mode",
    solve_science: "Solving", export_model: "Exporting", compare_runs: "Comparing runs", open_studio: "Opening the Studio"};
  function stepShell(parent, tool, input) {
    const box = h("div", {class: "as-step running"}, parent);
    const head = h("button", {class: "as-step-h", "aria-expanded": "true"}, box);
    const icon = h("span", {class: "as-step-i"}, head);
    const label = h("span", {class: "as-step-l"}, head, TOOL_LABEL[tool] || tool);
    const arg = input && (input.request || input.topic || input.sample || input.problem || input.action || input.name || input.column);
    if (arg) h("span", {class: "as-step-a"}, head, String(arg).slice(0, 60));
    const time = h("span", {class: "as-step-t"}, head);
    const card = h("div", {class: "as-card-body"}, box);
    const t0 = performance.now();
    head.onclick = () => { card.hidden = !card.hidden; head.setAttribute("aria-expanded", String(!card.hidden)); };
    void icon;
    return {box, card, label, done(ok, text) { box.className = "as-step " + (ok ? "ok" : "fail"); if (text) label.textContent = text; time.textContent = ((performance.now() - t0) / 1000).toFixed(1) + " s"; }};
  }
  function setSuggestions(list) {
    el.suggest.innerHTML = "";
    const items = list || A.suggestions(suggestCtx());
    items.forEach(s => h("button", {class: "as-sug", on: {click: () => send(s)}}, el.suggest, s));
  }
  const suggestCtx = () => ({hasModel: hasModel(), modelErrors: W.compile && !W.compile.ok, hasDataset: !!W.dataset, hasRun: !!W.lastRun, mode: W.health.mode});

  // ================================================================== workspace panel
  function refreshWorkspace() {
    if (!el.ws) return;
    const ws = el.ws; ws.innerHTML = "";
    const g = currentGraph();
    const sec = (title, action) => { const s = h("section", {}, ws); const hd = h("h3", {}, s, title); if (action) h("button", {class: "as-link", on: {click: action[1]}}, hd, action[0]); return s; };
    const ms = sec("Model", hasModel() ? ["Open in Studio ↗", () => studio().showTab("studio")] : null);
    if (hasModel()) {
      let r = null; try { r = E.compileGraph(g); } catch (e) { r = null; }
      W.compile = r;
      const st = h("div", {class: "as-ws-row"}, ms);
      h("b", {}, st, g.name || "model");
      h("span", {class: "pill " + (r && r.ok ? "ok" : "bad")}, st, r && r.ok ? "compiles" : `${r ? r.diagnostics.filter(d => d.severity === "error").length : "?"} error(s)`);
      if (r && r.ok) h("div", {class: "muted small"}, ms, `${g.nodes.length} blocks · ${A.fmtInt(r.cost.params)} params · ${A.fmtInt(r.cost.flops)} FLOPs`);
      graphChips(ms, g, r);
    } else h("p", {class: "muted small"}, ms, "No model yet. Ask me to build one, or attach a .nfproj.");
    const ds = sec("Data");
    if (W.dataset) {
      const p = W.dataset.profile;
      h("div", {}, ds, W.dataset.name);
      h("div", {class: "muted small"}, ds, `${p.n_rows.toLocaleString()} rows × ${p.n_cols} cols · target ${W.dataset.target || "?"} · ${p.task || "task ?"}`);
    } else h("p", {class: "muted small"}, ds, "No dataset. Attach a CSV or say “load the churn sample”.");
    const rs = sec("Last run");
    if (W.lastRun) {
      const r = W.lastRun;
      h("div", {class: "muted small"}, rs, Object.entries(r.test || {}).slice(0, 3).map(([k, v]) => `${k} ${fmt(v)}`).join(" · "));
      if (r.comparison) h("div", {class: "small"}, rs, r.comparison);
    } else h("p", {class: "muted small"}, rs, "Nothing trained yet.");
    const mode = sec("Engine");
    h("div", {class: "small"}, mode, W.health.mode === "server" ? "Python server (PyTorch)" : "In-browser engine");
    h("div", {class: "muted small"}, mode, useClaude() ? "Planner: Claude (tool use)" : "Planner: offline rules");
  }
  function renderMode() {
    el.badge.textContent = useClaude() ? "Claude" : "Offline planner";
    el.badge.className = "as-badge " + (useClaude() ? "claude" : "offline");
    el.modeBox.innerHTML = "";
    h("div", {class: "small"}, el.modeBox, W.health.mode === "server" ? "● Python server" : "● Browser demo");
    if (W.health.llm === "claude") {
      const l = h("label", {class: "check small"}, el.modeBox);
      const cb = h("input", {type: "checkbox", on: {change: ev => { W.forceOffline = !ev.target.checked; U.store.set("assistant.offline", W.forceOffline); renderMode(); refreshWorkspace(); }}}, l);
      cb.checked = !W.forceOffline; l.append(" Use Claude to plan");
    } else h("div", {class: "muted small"}, el.modeBox, STATIC ? "Offline planner (rules). Set ANTHROPIC_API_KEY in the Python app to plan with Claude." : "Offline planner. Set ANTHROPIC_API_KEY to plan with Claude.");
  }

  // ================================================================== tools
  async function readAttachment(kind, prefer) {
    let i = -1;
    if (prefer) for (const re of prefer) { i = W.attachments.findIndex(a => a.kind === kind && re.test(a.name)); if (i >= 0) break; }
    if (i < 0) i = W.attachments.findIndex(a => a.kind === kind); if (i < 0) return null;
    const a = W.attachments.splice(i, 1)[0]; renderAttachments();
    return {name: a.name, text: await a.file.text()};
  }
  async function uploadDataset(name, text, target) {
    const q = new URLSearchParams({filename: name}); if (target) q.set("target", target);
    if (STATIC) return api("/api/datasets?" + q, {filename: name, text});
    const r = await fetch("/api/datasets?" + q, {method: "POST", body: new TextEncoder().encode(text)});
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }
  function guessTarget(cols) {
    const names = cols.map(c => c.name), l = names.map(n => n.toLowerCase());
    const pref = ["target", "label", "y", "class", "outcome", "churn", "churned", "price", "species", "survived", "default"];
    for (const p of pref) { const i = l.indexOf(p); if (i >= 0) return names[i]; }
    const j = l.findIndex(n => /target|label|churn|price|class/.test(n));
    return j >= 0 ? names[j] : names[names.length - 1];
  }
  function datasetCard(card, ds) {
    const p = ds.profile;
    tiles(card, [["Rows", p.n_rows.toLocaleString()], ["Columns", String(p.n_cols)], ["Task", p.task || "?", ds.target ? "predict " + ds.target : ""],
      ["Duplicates", String(p.duplicate_rows), "", p.duplicate_rows ? "warn" : ""]]);
    (ds.health || []).forEach(m => h("div", {class: "as-warn"}, card, m));
    const det = h("details", {class: "as-cols"}, card); h("summary", {}, det, "Columns and how I'll use them");
    const t = h("table", {}, det), hr = h("tr", {}, h("thead", {}, t)); ["column", "type", "missing", "unique", "role"].forEach(x => h("th", {}, hr, x));
    const tb = h("tbody", {}, t);
    p.columns.forEach(c => { const r = (ds.roles || {})[c.name] || {}; const tr = h("tr", {class: r.role === "target" ? "tgt" : ""}, tb);
      [c.name, c.kind, (c.missing_pct || 0) + "%", c.n_unique, r.role || ""].forEach((v, k) => { const td = h("td", {}, tr, String(v)); if (k === 4 && r.reason) td.title = r.reason; }); });
    const other = p.columns.map(c => c.name).filter(n => n !== ds.target).slice(0, 8);
    if (other.length) { const row = h("div", {class: "as-actions"}, card); h("span", {class: "muted small"}, row, "Predict something else:"); other.forEach(n => h("button", {class: "as-mini", on: {click: () => send(`predict ${n}`)}}, row, n)); }
  }

  function subscribe(kind, id, onEvent) {
    return new Promise(resolve => {
      const handle = e => { onEvent(e); if (e.stage === "finished") resolve(e); };
      if (STATIC) {
        if (kind === "runs") root.NFBrowser.subscribe(id, handle);
        else if (kind === "research") root.NFBrowser.subscribeResearch(id, handle);
        else if (kind === "compete") root.NFBrowser.subscribeCompete(id, handle);
        return;
      }
      const proto = location.protocol === "https:" ? "wss" : "ws";
      const ws = new WebSocket(`${proto}://${location.host}/ws/${kind}/${id}`);
      let done = false;
      ws.onmessage = m => { const e = JSON.parse(m.data); if (e.stage === "finished") done = true; handle(e); };
      ws.onclose = () => { if (!done) resolve({stage: "finished", status: "disconnected"}); };
    });
  }

  const TOOLS = {
    async build_model({request}, c) {
      const r = await api("/api/copilot", {prompt: request || "a small MLP", graph: null, n_rows: W.dataset ? W.dataset.profile.n_rows : null});
      if (!r.graph) {
        (r.diagnostics || []).forEach(d => h("pre", {class: "as-diag"}, c.card, d));
        throw new Error("I couldn't produce a model that compiles for that description. Try naming the architecture (MLP, CNN, Transformer, LSTM, GNN, PINN) and the sizes.");
      }
      r.graph.nodes.forEach(n => n.ui_position = null);
      setGraph(r.graph);
      const res = r.compile;
      tiles(c.card, [["Blocks", String(r.graph.nodes.length)], res && res.ok && ["Parameters", A.fmtInt(res.cost.params)], res && res.ok && ["FLOPs / example", A.fmtInt(res.cost.flops)],
        ["Compiler", res && res.ok ? "✓ clean" : "✗ errors", (r.attempts || 1) + " attempt(s)", res && res.ok ? "good" : "warn"]]);
      graphView(c.card, r.graph, res);
      graphActions(c.card);
      c.static = {graph: r.graph};
      const desc = A.describeModel(r.graph, res);
      return {summary: {ok: r.ok, name: r.graph.name, blocks: r.graph.nodes.length, params: res && res.cost && res.cost.params, log: r.log}, say: `${desc}\n\nEvery tensor shape on every edge has been checked by the compiler.`, label: `Designed ${r.graph.name}`};
    },
    async edit_model({action, value}, c) {
      const before = currentGraph();
      const {graph, notes} = A.editModel(before, action, value);
      const r = E.compileGraph(graph);
      setGraph(graph);
      const ul = h("ul", {class: "as-notes"}, c.card); notes.slice(0, 12).forEach(n => h("li", {}, ul, n)); if (notes.length > 12) h("li", {class: "muted"}, ul, `…and ${notes.length - 12} more`);
      tiles(c.card, [["Blocks", `${before.nodes.length} → ${graph.nodes.length}`], r.ok && ["Parameters", A.fmtInt(r.cost.params)], ["Compiler", r.ok ? "✓ clean" : "✗ errors", "", r.ok ? "good" : "warn"]]);
      graphView(c.card, graph, r); graphActions(c.card);
      c.static = {graph};
      const errs = r.diagnostics.filter(d => d.severity === "error");
      return {summary: {ok: r.ok, notes, errors: errs.map(d => d.message)}, label: "Edited: " + action.replace(/_/g, " "),
        say: `Done: ${notes.length === 1 ? notes[0] : notes.length + " changes"}. ${r.ok ? `It still compiles (${A.fmtInt(r.cost.params)} parameters).` : `It now has ${errs.length} compile error(s); say **fix it** and I'll apply the compiler's fix.`}`};
    },
    async load_example({name}, c) {
      let g;
      if (name === "@attachment") { const a = await readAttachment("nfproj"); if (!a) throw new Error("No .nfproj attachment found."); const p = JSON.parse(a.text); g = p.graph || p; name = a.name; }
      else {
        const known = W.examples.find(e => e === name) || W.examples.find(e => e.includes(String(name || "").toLowerCase().replace(/\s+/g, "_")));
        if (!known) throw new Error(`There's no example called "${name}". Examples: ${W.examples.join(", ")}.`);
        const p = await api("/api/examples/" + known); g = p.graph || p; name = known;
      }
      g = JSON.parse(JSON.stringify(g)); g.nodes.forEach(n => n.ui_position = null);
      setGraph(g);
      const r = E.compileGraph(g);
      graphView(c.card, g, r); graphActions(c.card); c.static = {graph: g};
      return {summary: {name, blocks: g.nodes.length, compiles: r.ok, errors: r.diagnostics.filter(d => d.severity === "error").map(d => d.message)}, label: "Loaded " + name,
        say: `Loaded **${name}** (${g.nodes.length} blocks). ${r.ok ? "It compiles cleanly." : "It has compile errors, which is the point of this one. Let's look."}`};
    },
    async compile_model(_, c) {
      const g = currentGraph(); if (!hasModel()) throw new Error("There's no model yet. Ask me to build one first.");
      const r = await api("/api/compile", {graph: g, n_rows: W.dataset ? W.dataset.profile.n_rows : null});
      W.compile = r;
      const errs = r.diagnostics.filter(d => d.severity === "error"), warns = r.diagnostics.filter(d => d.severity !== "error");
      tiles(c.card, [["Status", r.ok ? "✓ compiles" : `✗ ${errs.length} error(s)`, warns.length ? `${warns.length} note(s)` : "", r.ok ? "good" : "warn"],
        r.ok && ["Parameters", A.fmtInt(r.cost.params)], r.ok && ["FLOPs / example", A.fmtInt(r.cost.flops)],
        r.ok && ["Activation memory", (r.cost.activation_bytes / 1024).toFixed(1) + " KB", "per example"], r.fusions && r.fusions.length && ["Fusions", String(r.fusions.length), "Conv→BN→act chains"]]);
      let fixNo = 0;
      r.diagnostics.forEach(d => {
        const box = h("div", {class: "as-dg " + d.severity}, c.card);
        h("pre", {}, box, d.rendered || d.message);
        if (d.fix) { const k = ++fixNo; h("button", {class: "as-mini primary", on: {click: () => send(`apply fix ${k}`)}}, box, `Apply fix ${k}: ${d.fix.description}`); }
      });
      if (r.ok) {
        const det = h("details", {}, c.card); h("summary", {}, det, "Shape on every edge");
        const t = h("table", {class: "as-shapes"}, det);
        (r.graph || g).nodes.forEach(n => { const tr = h("tr", {}, t); h("td", {}, tr, n.id); h("td", {class: "muted"}, tr, n.op); h("td", {class: "mono"}, tr, "[" + (r.shapes[n.id] || []).map(v => v === null ? "B" : v).join(", ") + "]"); });
      }
      refreshWorkspace();
      return {summary: {ok: r.ok, params: r.cost && r.cost.params, flops: r.cost && r.cost.flops, diagnostics: r.diagnostics.map(d => ({severity: d.severity, code: d.code, message: d.message, fix: d.fix ? d.fix.description : null})),
        output_shapes: Object.fromEntries((g.outputs || []).map(o => [o, r.shapes[o]]))}, label: r.ok ? "Type-checked ✓" : `Type-checked: ${errs.length} error(s)`,
        say: r.ok ? (warns.length ? `It compiles, with ${warns.length} note(s) worth reading.` : "") : `The compiler found **${errs.length} error(s)**: ${errs[0].message.replace(/\.?$/, ".")}${fixNo ? " There's a fix available; say **fix it** or press the button." : ""}`};
    },
    async apply_fix({index}, c) {
      const g = currentGraph(); const r = await api("/api/compile", {graph: g});
      const fixes = r.diagnostics.filter(d => d.fix);
      if (!fixes.length) throw new Error(r.ok ? "Nothing to fix: the model already compiles." : "The compiler has no automatic fix for these errors. Describe what you want, or open the Studio to rewire it.");
      const d = fixes[Math.min(Math.max(0, index || 0), fixes.length - 1)];
      const out = await api("/api/fix", {graph: g, fix: d.fix});
      out.graph.nodes.forEach(n => n.ui_position = null);
      setGraph(out.graph);
      h("div", {class: "as-fixnote"}, c.card, "✓ " + d.fix.description);
      graphView(c.card, out.graph, out.result); graphActions(c.card); c.static = {graph: out.graph};
      return {summary: {applied: d.fix.description, now_compiles: out.result.ok}, label: "Applied the fix",
        say: `Applied the fix: ${d.fix.description}. ${out.result.ok ? "The model compiles now ✓" : "There are still errors; let's check again."}`};
    },
    async show_code(_, c) {
      if (!hasModel()) throw new Error("There's no model yet.");
      const r = await api("/api/codegen", {graph: currentGraph()});
      if (!r.ok) throw new Error("The model doesn't compile yet, so there's no code. Errors: " + (r.diagnostics || []).join(" | "));
      const name = (currentGraph().name || "model") + ".py", lines = r.source.split("\n").length;
      const bar = h("div", {class: "as-codebar"}, c.card); h("span", {class: "mono"}, bar, name); h("span", {class: "muted small"}, bar, `${lines} lines`);
      h("button", {class: "as-mini", on: {click: ev => U.copyText(r.source, ev.target)}}, bar, "Copy");
      h("button", {class: "as-mini", on: {click: () => U.downloadText(name, r.source, "text/x-python")}}, bar, "Download");
      const pre = h("pre", {class: "code"}, c.card); pre.innerHTML = highlightPy(r.source);
      c.static = {code: r.source};
      return {summary: {lines, file: name}, label: `Generated ${name}`, say: `Here's **${name}**: ${lines} lines of plain PyTorch, with the shape of every tensor in comments. It runs outside NeuroForge with just \`pip install torch\`.`};
    },
    async explain({topic}, c) {
      const t = String(topic || "").trim();
      if (!t || /^(model|my model|this model|current model)$/i.test(t)) {
        const g = currentGraph(), r = hasModel() ? E.compileGraph(g) : null, text = A.describeModel(g, r);
        const d = h("div", {class: "as-text"}, c.card); d.innerHTML = md(text); c.static = {md: text};
        return {summary: {text}, say: "", label: "Explained the model"};
      }
      const concept = A.GLOSSARY[t.toLowerCase()] ? t.toLowerCase() : A.findConcept(t);
      const op = W.ops.find(o => o.name.toLowerCase() === t.toLowerCase()) || W.ops.find(o => o.name === A.findOp(t));
      if (op && !(concept && A.GLOSSARY[concept] && !A.GLOSSARY[op.name.toLowerCase()] && /network|pinn|ode|gnn|cnn|rnn|mlp/.test(concept))) {
        const e = await api("/api/explain/" + op.name);
        const head = h("div", {class: "as-ophead"}, c.card); h("b", {}, head, op.name); h("span", {class: "chip"}, head, op.category);
        h("p", {class: "muted"}, c.card, op.description);
        const d = h("div", {class: "as-text"}, c.card); d.innerHTML = md(e.explanation);
        const props = (op.schema && op.schema.properties) || {};
        if (Object.keys(props).length) {
          const t2 = h("table", {class: "as-params"}, c.card), hr = h("tr", {}, h("thead", {}, t2)); ["setting", "default", "meaning"].forEach(x => h("th", {}, hr, x));
          const tb = h("tbody", {}, t2);
          Object.entries(props).forEach(([k, v]) => { const tr = h("tr", {}, tb); h("td", {class: "mono"}, tr, k); h("td", {class: "mono"}, tr, v.default === undefined ? "required" : JSON.stringify(v.default)); h("td", {class: "muted"}, tr, v.description || v.title || ""); });
        }
        c.static = {md: `**${op.name}**: ${e.explanation}`};
        return {summary: {op: op.name, explanation: e.explanation}, say: "", label: "Explained " + op.name};
      }
      if (concept && A.GLOSSARY[concept]) { const d = h("div", {class: "as-text"}, c.card); d.innerHTML = md(A.GLOSSARY[concept]); c.static = {md: A.GLOSSARY[concept]}; return {summary: {concept, text: A.GLOSSARY[concept]}, say: "", label: "Explained " + concept}; }
      throw new Error(`I don't have a write-up for "${t}" yet. I can explain any building block (say "list blocks") and core ideas like overfitting, learning rate, attention, residual connections, PINNs or Neural ODEs.`);
    },
    async list_blocks({category}, c) {
      const groups = {};
      W.ops.filter(o => !category || o.category === category).forEach(o => (groups[o.category] = groups[o.category] || []).push(o));
      Object.entries(groups).forEach(([cat, ops]) => { const row = h("div", {class: "as-cat"}, c.card); h("b", {}, row, cat); const chips = h("div", {}, row);
        ops.forEach(o => h("button", {class: "as-mini", title: o.description, on: {click: () => send("what is " + o.name + "?")}}, chips, o.name)); });
      const row = h("div", {class: "as-cat"}, c.card); h("b", {}, row, "examples"); const chips = h("div", {}, row);
      W.examples.forEach(e => h("button", {class: "as-mini", on: {click: () => send(`load the ${e} example`)}}, chips, e));
      return {summary: {categories: Object.fromEntries(Object.entries(groups).map(([k, v]) => [k, v.map(o => o.name)])), examples: W.examples}, say: `There are **${W.ops.length} building blocks**. Click any of them to learn what it does, or an example to load it.`, label: "Listed building blocks"};
    },
    async load_dataset({sample, target}, c) {
      let name, text, preferred = target;
      if (sample) {
        const s = W.samples.find(x => x.id === sample) || W.samples.find(x => x.id.includes(String(sample).toLowerCase()));
        if (!s) throw new Error(`There's no sample "${sample}". Samples: ${W.samples.map(x => x.id).join(", ")}.`);
        name = s.id + ".csv"; text = s.make(); preferred = preferred || s.target;
      } else {
        const a = await readAttachment("csv", [/train/i, /^(?!.*(test|sample|submission)).*$/i]);
        if (!a) throw new Error("Attach a CSV first (📎), or name a sample: " + W.samples.map(x => x.id).join(", ") + ".");
        name = a.name; text = a.text;
      }
      let ds = await uploadDataset(name, text, null);
      const tgt = preferred && ds.profile.columns.some(col => col.name === preferred) ? preferred : guessTarget(ds.profile.columns);
      ds = await uploadDataset(name, text, tgt);
      W.dataset = {...ds, id: ds.dataset_id, name, text, target: tgt};
      datasetCard(c.card, W.dataset); refreshWorkspace();
      const p = ds.profile, used = Object.values(ds.roles || {}).filter(r => ["numeric", "categorical", "boolean"].includes(r.role)).length;
      return {summary: {name, rows: p.n_rows, columns: p.columns.map(col => col.name), target: tgt, task: p.task, features_used: used, health: ds.health},
        label: `Loaded ${name}`, say: `Loaded **${name}**: ${p.n_rows.toLocaleString()} rows, ${p.n_cols} columns. I'll predict **${tgt}** (a ${p.task} task) from ${used} feature columns.${(ds.health || []).length ? ` I spotted ${ds.health.length} thing(s) worth knowing; see the card.` : ""}`};
    },
    async set_target({column}, c) {
      if (!W.dataset) throw new Error("Load a dataset first.");
      const col = W.dataset.profile.columns.find(x => x.name.toLowerCase() === String(column).toLowerCase());
      if (!col) throw new Error(`There's no column "${column}". Columns: ${W.dataset.profile.columns.map(x => x.name).join(", ")}.`);
      const ds = await uploadDataset(W.dataset.name, W.dataset.text, col.name);
      W.dataset = {...W.dataset, ...ds, id: ds.dataset_id, target: col.name};
      datasetCard(c.card, W.dataset); refreshWorkspace();
      return {summary: {target: col.name, task: ds.profile.task, health: ds.health}, label: "Target: " + col.name, say: `Now predicting **${col.name}** (${ds.profile.task}).`};
    },
    async train_model({epochs, lr, use_current_model}, c) {
      if (!W.dataset) throw new Error("Load a dataset first: attach a CSV or say “load the churn sample”.");
      const g = use_current_model && hasModel() ? currentGraph() : null;
      const nEpochs = epochs || 60;
      const r = await api("/api/runs", {dataset_id: W.dataset.id, target: W.dataset.target, epochs: nEpochs, lr: lr ?? null, graph: g});
      const id = r.run_id; W.cancelers.push(() => api(`/api/runs/${id}/cancel`, {}).catch(() => {}));
      const status = h("div", {class: "as-live"}, c.card), prog = h("div", {class: "as-prog"}, c.card), bar = h("i", {}, prog);
      const light = h("div", {class: "light"}, c.card, "starting…");
      const chartBox = h("div", {}, c.card), hist = [];
      const draw = () => { chartBox.innerHTML = ""; lineChart(chartBox, [{name: "train loss", values: hist.map(x => x.train_loss)}, {name: "validation loss", values: hist.map(x => x.val_loss)}], {xlabel: "epoch"}); };
      draw();
      const fin = await subscribe("runs", id, e => {
        if (e.stage === "epoch") { hist.push(e); draw(); bar.style.width = Math.min(100, 100 * (e.epoch + 1) / nEpochs) + "%"; status.textContent = `epoch ${e.epoch + 1} · validation ${e.metric_name} ${fmt(e.val_metric)}`; scrollDown(); }
        else if (e.stage === "advice") { light.className = "light " + e.light.light; light.textContent = `${e.light.label}: ${e.light.why}`; }
        else if (e.stage === "adapted") { const n = h("div", {class: "as-fixnote"}, c.card); n.textContent = "Fitted your model to the data: " + e.notes.join("; "); c.card.insertBefore(n, status); }
        else if (e.stage === "baseline") status.textContent = "baseline (gradient boosting): " + Object.entries(e.metrics).map(([k, v]) => `${k} ${fmt(v)}`).join(" · ");
        else if (e.stage === "error") status.textContent = "error: " + e.message;
        else if (!["finished", "done", "leakage", "health"].includes(e.stage)) status.textContent = e.stage.replace(/_/g, " ") + (e.model ? ": " + e.model : "") + (e.lr ? ` (lr ${(+e.lr).toExponential(1)})` : "");
      });
      const out = await api("/api/runs/" + id), res = out.result;
      if (!res) throw new Error(out.error || "Training was " + (fin.status || "stopped") + ".");
      bar.style.width = "100%"; prog.classList.add("done"); status.textContent = `finished after ${(res.history || []).length} epochs`;
      W.lastRun = {id, test: res.test, comparison: res.comparison}; W.runIds.push(id); refreshWorkspace();
      const metric = Object.keys(res.test)[0];
      h("p", {class: "as-verdict"}, c.card, res.comparison);
      const base = res.baseline && (res.baseline.test || res.baseline);
      const beats = !base || base[metric] == null || (metric === "rmse" ? res.test[metric] <= base[metric] : res.test[metric] >= base[metric]);
      tiles(c.card, [["Test " + metric, fmt(res.test[metric]), res.ci ? `95% CI ${fmt(res.ci[0])}–${fmt(res.ci[1])}` : "", beats ? "good" : ""],
        base && base[metric] != null && ["Baseline " + metric, fmt(base[metric]), res.baseline_name || "simple baseline"], ["Epochs", String((res.history || []).length)]]);
      const feats = Object.entries(res.top_features || {}).slice(0, 6);
      if (feats.length) { h("h4", {}, c.card, "What the model relies on"); bars(c.card, feats.map(([k, v]) => ({label: k, value: v * 100})), {digits: 1, suffix: "%"}); }
      (res.advice || []).forEach(a => h("div", {class: "as-warn"}, c.card, `${a.title}. ${a.evidence} ${a.suggestion}`));
      const dl = h("div", {class: "as-actions"}, c.card);
      const files = STATIC ? [["MODEL_CARD.md", "Model card"], ["model.py", "model.py"], ["weights.json", "weights"], ["predict.py", "predict.py"], ["graph.nfproj", ".nfproj"]]
        : [["MODEL_CARD.md", "Model card"], ["model/model.onnx", "ONNX"], ["model/model.py", "model.py"], ["graph.json", "graph"]];
      files.forEach(([f, label]) => { const href = STATIC ? root.NFBrowser.fileUrl(id, f) : `/api/runs/${id}/files/${f}`; if (href) h("a", {class: "dl", href, download: f.split("/").pop()}, dl, "⇩ " + label); });
      if (res.graph) h("button", {class: "as-mini", on: {click: () => { setGraph(res.graph); U.toast("Loaded the trained architecture as the current model.", "ok"); }}}, dl, "Use this architecture");
      return {summary: {test: res.test, ci: res.ci, baseline: base, comparison: res.comparison, top_features: Object.fromEntries(feats), advice: (res.advice || []).map(a => a.title), epochs: (res.history || []).length},
        label: `Trained: test ${metric} ${fmt(res.test[metric])}`, say: `**${res.comparison}**${feats.length ? ` The most influential column is **${feats[0][0]}**.` : ""}${(res.advice || []).length ? ` The Advisor has ${res.advice.length} tip(s) on the card.` : ""}`};
    },
    async compete({metric, folds, tune_trials, fast, cv, group_col, time_col, practice}, c) {
      if (!W.dataset) throw new Error("Load the training data first: attach train.csv (plus test.csv and sample_submission.csv for a submission file) or say “load the churn sample”.");
      // test / sample submission: newly attached files, else the ones from an earlier competition run on this dataset
      const take = async re => { const i = W.attachments.findIndex(a => a.kind === "csv" && re.test(a.name)); if (i < 0) return null; const a = W.attachments.splice(i, 1)[0]; renderAttachments(); return {name: a.name, text: await a.file.text()}; };
      const sA = await take(/sample|submission/i), tA = await take(/test/i) || (sA ? await take(/./) : null);
      const comp = W.competition && W.competition.dataset === W.dataset.id ? W.competition : {dataset: W.dataset.id};
      if (tA) comp.test = {id: (await uploadDataset(tA.name, tA.text, null)).dataset_id, name: tA.name};
      if (sA) comp.sample = {id: (await uploadDataset(sA.name, sA.text, null)).dataset_id, name: sA.name};
      W.competition = comp;
      const usePractice = !comp.test && practice !== false;
      const body = {dataset_id: W.dataset.id, target: W.dataset.target, test_id: comp.test ? comp.test.id : null, sample_id: comp.sample ? comp.sample.id : null,
        metric: metric || null, folds: folds || 5, tune_trials: tune_trials || 0, fast: !!fast, cv: cv || "auto", group_col: group_col || null, time_col: time_col || null, practice: usePractice ? 0.2 : 0};
      const r = await api("/api/compete", body);
      const id = r.compete_id; W.cancelers.push(() => api(`/api/compete/${id}/cancel`, {}).catch(() => {}));
      const planBox = h("div", {class: "as-plan"}, c.card), status = h("div", {class: "as-live"}, c.card, "planning…"), prog = h("div", {class: "as-prog"}, c.card), bar = h("i", {}, prog);
      const warnBox = h("div", {}, c.card), board = h("div", {}, c.card), scores = {};
      let plan = null, totalFolds = 1, doneFolds = 0, mInfo = null;
      const drawBoard = () => {
        board.innerHTML = ""; const rows = Object.values(scores).filter(x => x.folds.length);
        if (!rows.length || !mInfo) return;
        const gib = mInfo.greater_is_better, avg = x => x.folds.reduce((a, b) => a + b, 0) / x.folds.length;
        rows.sort((a, b) => gib ? avg(b) - avg(a) : avg(a) - avg(b));
        h("h4", {}, board, `Cross-validated ${mInfo.label} (${gib ? "higher" : "lower"} is better)`);
        bars(board, rows.map((x, i) => ({label: `${x.label}${x.folds.length < plan.cv.folds ? ` · fold ${x.folds.length}/${plan.cv.folds}` : ""}`, value: avg(x), cls: i === 0 ? "best" : ""})), {digits: 4});
      };
      const warn = text => h("div", {class: "as-warn"}, warnBox, text);
      await subscribe("compete", id, e => {
        const s = e.stage;
        if (s === "plan") {
          plan = e; mInfo = e.metric; totalFolds = Math.max(1, e.cv.folds * e.models.length);
          planBox.innerHTML = "";
          h("h4", {}, planBox, "Plan");
          const ul = h("ul", {class: "as-steps"}, planBox);
          [`**${e.task}** task on ${e.rows.toLocaleString()} rows${e.test_rows ? ` · test ${e.test_rows.toLocaleString()} rows` : body.practice ? " · 20% hidden as a practice leaderboard" : ""}`,
            `metric **${e.metric.label}**${metric ? "" : " (default for this task; ask for another, e.g. “use log loss”)"}`,
            e.cv.note, `models: ${e.models.map(m => m.label).join(", ")}`,
            ...(e.excluded.length ? [`left out: ${e.excluded.map(x => x.name).join(", ")}`] : []), ...(e.engineered.length ? [`new features from: ${e.engineered.map(x => x.name).join(", ")}`] : [])]
            .forEach(t => { const li = h("li", {}, ul); li.innerHTML = md(t).replace(/^<p>|<\/p>$/g, ""); });
          status.textContent = "auditing the data…";
        } else if (s === "audit") {
          (e.leaks || []).forEach(l => warn(l.message));
          if (e.shift && e.shift.sentence) (e.shift.level === "none" ? h("p", {class: "muted small"}, warnBox, "✓ " + e.shift.sentence) : warn(e.shift.sentence));
          if (e.duplicates && e.duplicates.train_test_overlap) warn(`${e.duplicates.train_test_overlap} test rows are exact copies of training rows.`);
        } else if (s === "tune_start") status.textContent = `tuning gradient boosting (${e.trials} trials)…`;
        else if (s === "tune_trial") status.textContent = `tuning: trial ${e.trial + 1}${e.pruned ? " (stopped early: not promising)" : ""} · ${fmt(e.value)}`;
        else if (s === "model_start") { scores[e.model] = {label: e.label, folds: []}; status.textContent = `training ${e.label}…`; }
        else if (s === "fold") { (scores[e.model] = scores[e.model] || {label: e.model, folds: []}).folds.push(e.score); doneFolds++; bar.style.width = Math.min(100, 100 * doneFolds / totalFolds) + "%"; status.textContent = `${scores[e.model].label}: fold ${e.fold}/${e.of} · ${fmt(e.score)}`; drawBoard(); scrollDown(); }
        else if (s === "model_failed") warn(`${e.model} failed: ${e.error}`);
        else if (s === "model_skipped") h("p", {class: "muted small"}, warnBox, `${e.model} skipped: ${e.reason}`);
        else if (s === "ensemble") status.textContent = `combining: chose ${e.chosen.method}`;
        else if (s === "note") h("p", {class: "muted small"}, warnBox, e.message);
        else if (s === "error") status.textContent = "error: " + e.message;
      });
      const out = await api("/api/compete/" + id), res = out.result;
      if (!res || res.stopped) throw new Error(out.error || "Competition mode was stopped.");
      bar.style.width = "100%"; prog.classList.add("done"); status.textContent = `finished in ${Math.round(res.seconds)} s`;
      const m = res.metric, best = res.leaderboard.filter(b => b.status === "done").reduce((a, b) => (m.greater_is_better ? b.cv_mean > a.cv_mean : b.cv_mean < a.cv_mean) ? b : a);
      tiles(c.card, [["Honest CV " + m.label, fmt(res.blend.honest), res.blend.method, "good"], ["Best single model", fmt(best.cv_mean), `${best.label} ± ${fmt(best.cv_std)}`],
        res.practice ? ["Practice leaderboard", fmt(res.practice.score), `CV said ${fmt(res.practice.cv)}`] : res.submission_rows ? ["submission.csv", res.submission_rows.toLocaleString() + " rows", res.submission_note] : ["Time", Math.round(res.seconds) + " s", ""]]);
      const opt = h("table", {class: "as-params"}, c.card), hr = h("tr", {}, h("thead", {}, opt)); ["combination", "honest score", "in-sample"].forEach(x => h("th", {}, hr, x));
      const tb = h("tbody", {}, opt);
      res.blend_options.forEach(o => { const tr = h("tr", {}, tb); h("td", {}, tr, o.method + (o.method === res.blend.method ? " ✓" : "")); h("td", {class: "mono"}, tr, fmt(o.honest)); h("td", {class: "mono muted"}, tr, fmt(o.oof_score)); });
      h("p", {class: "muted small"}, c.card, "Honest = weights chosen on half the rows and scored on the other half, so the choice can't flatter itself.");
      if (Object.keys(res.blend.weights).length > 1) h("p", {class: "small"}, c.card, "Weights: " + Object.entries(res.blend.weights).map(([k, v]) => `${k} ${(100 * v).toFixed(0)}%`).join(" · "));
      h("p", {class: "as-verdict"}, c.card, res.uncertainty.sentence);
      if (res.audit.label_issues && res.audit.label_issues.count) warn(res.audit.label_issues.sentence);
      (res.warnings || []).filter(w => !/adversarial|predicts the target/.test(w)).forEach(warn);
      const imp = Object.entries(res.importance || {}).slice(0, 6);
      if (imp.length) { h("h4", {}, c.card, "What drives predictions (score drop when a column is shuffled)"); bars(c.card, imp.map(([k, v]) => ({label: k, value: v})), {digits: 4}); }
      const dl = h("div", {class: "as-actions"}, c.card);
      const names = STATIC ? Object.keys(res.files || {}) : (res.files || []);
      const order = ["submission.csv", "MODEL_CARD.md", "oof_predictions.csv", "result.json"];
      order.filter(f => names.includes(f) && !(res.practice && f === "submission.csv")).forEach(f => {
        if (STATIC) { const file = root.NFBrowser.competeFile(id, f); h("button", {class: "as-mini" + (f === "submission.csv" ? " primary" : ""), on: {click: () => U.downloadText(f, file.text, file.type)}}, dl, "⇩ " + f); }
        else h("a", {class: "dl", href: `/api/compete/${id}/files/${f}`, download: f}, dl, "⇩ " + f);
      });
      if (res.card) h("button", {class: "as-mini", on: {click: () => U.modal("Model card", body2 => { const d = h("div", {class: "md"}, body2); d.innerHTML = md(res.card); }, {wide: true})}}, dl, "Read the model card");
      W.lastCompete = {id, score: res.blend.honest, metric: m.name};
      return {summary: {task: res.task, metric: m.name, honest_cv: res.blend.honest, chosen: res.blend.method, weights: res.blend.weights, best_single: {model: best.label, cv_mean: best.cv_mean, cv_std: best.cv_std},
          leaderboard: res.leaderboard.map(b => ({model: b.label, cv_mean: b.cv_mean, status: b.status})), practice: res.practice, uncertainty: res.uncertainty.sentence,
          audit: {leaks: (res.audit.leaks || []).map(l => l.column), shift: res.audit.shift && res.audit.shift.level, label_issues: res.audit.label_issues && res.audit.label_issues.count},
          top_features: Object.fromEntries(imp), submission_rows: res.submission_rows, warnings: res.warnings},
        label: `Competition: ${m.label} ${fmt(res.blend.honest)}`,
        say: `Honest cross-validated **${m.label}: ${fmt(res.blend.honest)}** using ${res.blend.method}` + (res.blend.method === "best single model" ? ` (${best.label})` : "") + `.` +
          (res.practice ? ` On the hidden practice rows it scored **${fmt(res.practice.score)}**, ${Math.abs(res.practice.gap) < Math.abs(0.05 * res.practice.cv) + 1e-9 ? "close to" : "different from"} the CV estimate.` : "") +
          (res.submission_rows && !res.practice ? ` **submission.csv** is ready (${res.submission_rows.toLocaleString()} rows; ${res.submission_note}).` : comp.test ? "" : " Attach **test.csv** (and **sample_submission.csv**) to get a real submission file.") +
          ((res.audit.leaks || []).length ? ` ⚠ Possible leak in **${res.audit.leaks[0].column}**.` : "") + (res.browser ? " The browser runs 3 models; the Python app adds LightGBM, XGBoost, CatBoost, Optuna tuning and stacking." : "")};
    },
    async auto_research({budget_s, rounds}, c) {
      if (!W.dataset) throw new Error("Load a dataset first: attach a CSV or say “load the houses sample”.");
      const r = await api("/api/research", {dataset_id: W.dataset.id, target: W.dataset.target, budget_s: budget_s || (STATIC ? 90 : 300), max_rounds: rounds || 2,
        sources: STATIC ? (location.protocol === "file:" ? ["playbook"] : ["playbook", "openalex"]) : ["playbook", "arxiv", "openalex"]});
      const id = r.research_id; W.cancelers.push(() => api(`/api/research/${id}/cancel`, {}).catch(() => {}));
      const AG = ["analyst", "research", "planner", "experimenter", "critic", "ensembler", "evaluator"], st = {};
      const pipe = h("div", {class: "as-pipe"}, c.card), dots = {};
      AG.forEach((a, i) => { const s = h("span", {class: "as-pipe-s"}, pipe); h("b", {}, s, String(i + 1)); s.append(a); dots[a] = s; });
      const mark = (a, v) => { if (!dots[a]) return; st[a] = v; dots[a].className = "as-pipe-s " + v; };
      const feed = h("div", {class: "as-feed"}, c.card), board = h("div", {}, c.card), results = {};
      let metric = null;
      const thought = (who, text) => { const t = h("div", {class: "as-th"}, feed); h("b", {}, t, who); t.append(" " + text); while (feed.children.length > 6) feed.firstChild.remove(); scrollDown(); };
      const drawBoard = () => {
        board.innerHTML = ""; const rows = Object.values(results).filter(x => x.primary != null);
        if (!rows.length) return;
        const higher = !(metric === "rmse" && !STATIC); rows.sort((a, b) => higher ? b.primary - a.primary : a.primary - b.primary);
        h("h4", {}, board, `Leaderboard (validation ${STATIC && metric === "rmse" ? "r2" : metric || "score"})`);
        bars(board, rows.slice(0, 6).map((x, i) => ({label: x.label + (x.baseline ? " (baseline)" : ""), value: x.primary, cls: i === 0 ? "best" : x.baseline ? "base" : ""})));
      };
      let report = null, mdText = "";
      mark("analyst", "running");
      await subscribe("research", id, e => {
        const s = e.stage;
        if (s === "card") { mark("analyst", "done"); mark("research", "running"); thought("analyst", `${e.card ? e.card.modality + " · " + e.card.task : "dataset analysed"}`); }
        else if (s === "research") { mark("analyst", "done"); mark("research", "running"); if (e.status === "queries") thought("research", "searching: " + e.queries.slice(0, 3).join("; ")); }
        else if (s === "thought") { thought(e.agent, e.text); if (dots[e.agent] && st[e.agent] !== "done") mark(e.agent, "running"); }
        else if (s === "evidence") { mark("research", "done"); thought("research", `${e.findings.length} findings ranked`); }
        else if (s === "plan" || s === "plan_approved") { metric = e.plan.metric; mark("planner", "done"); }
        else if (s === "round") { mark("planner", "done"); mark("experimenter", "running"); if (e.round > 1) mark("critic", "done"); }
        else if (s === "experiment") { results[e.id] = {...(results[e.id] || {}), ...e}; drawBoard(); }
        else if (s === "report") { report = e.report; mdText = e.markdown; AG.forEach(a => mark(a, "done")); }
        else if (s === "error") thought("system", "error: " + e.message);
      });
      if (!report) throw new Error("The research run stopped before writing a report.");
      const f = report.final, m = f.metric;
      tiles(c.card, [["Final system · test " + m, fmt(f.test[m]), f.system === "ensemble" ? "ensemble" : f.best_single.label, f.beats_baseline ? "good" : "warn"],
        f.baseline && ["Baseline · test " + m, fmt(f.baseline.test[m]), f.baseline.label], ["Time", Math.round(report.seconds) + " s", `${report.rounds.length} round(s)`]]);
      const act = h("div", {class: "as-actions"}, c.card);
      h("button", {class: "as-mini primary", on: {click: () => U.modal("AutoResearch report", body => { const d = h("div", {class: "md"}, body); d.innerHTML = md(mdText); }, {wide: true})}}, act, "Read the full report");
      h("button", {class: "as-mini", on: {click: () => U.downloadText(`research_${id}.md`, mdText, "text/markdown")}}, act, "Download REPORT.md");
      return {summary: {metric: m, final_test: f.test[m], system: f.system, best_single: f.best_single.label, baseline_test: f.baseline && f.baseline.test[m], beats_baseline: f.beats_baseline, rounds: report.rounds.length, seconds: Math.round(report.seconds)},
        label: `AutoResearch: test ${m} ${fmt(f.test[m])}`, say: `The agents finished in ${Math.round(report.seconds)} s over ${report.rounds.length} round(s). Final ${f.system === "ensemble" ? "ensemble" : "model (" + f.best_single.label + ")"}: test ${m} **${fmt(f.test[m])}**${f.baseline ? ` vs baseline ${fmt(f.baseline.test[m])}` : ""}. ${f.beats_baseline === false ? "It did not beat the baseline, and the report says why." : ""}`};
    },
    async solve_science({kind, problem, steps}, c) {
      const probs = W.science[kind] || {};
      if (STATIC) {
        const g = kind === "pinn" ? E.templates.pinn({inDim: /poisson|heat|burgers/.test(problem) ? 2 : 1}) : kind === "ode" ? E.templates.ode(2, 2) : E.templates.gnn(20, 8, 4, {layer: "GCNConv"});
        g.nodes.forEach(n => n.ui_position = null); setGraph(g);
        h("p", {}, c.card, `Solving ${probs[problem] || problem} needs PyTorch, which runs in the Python app. I've loaded the matching ${kind.toUpperCase()} architecture so you can inspect it:`);
        graphView(c.card, g, E.compileGraph(g)); graphActions(c.card);
        const cmd = kind === "gnn" ? `neuroforge gnn ${problem}` : `neuroforge ${kind} ${problem}`;
        const pre = h("pre", {class: "code"}, c.card, `pip install -e ".[server]"\nneuroforge serve        # then ask me again here\n# or straight from the terminal:\n${cmd}`); void pre;
        c.static = {graph: g};
        return {summary: {available: false, loaded_template: g.name, command: cmd}, label: `${kind.toUpperCase()} template (solver needs the Python app)`,
          say: `In the browser demo I can design the ${kind.toUpperCase()} but not train it. Run \`neuroforge serve\` and ask again, or run \`${cmd}\` in a terminal.`};
      }
      const r = await api("/api/science", {kind, problem, steps: steps || null});
      const id = r.science_id; W.cancelers.push(() => api(`/api/science/${id}/cancel`, {}).catch(() => {}));
      const eq = h("div", {class: "as-eq"}, c.card), status = h("div", {class: "as-live"}, c.card, "starting…"), prog = h("div", {class: "as-prog"}, c.card), bar = h("i", {}, prog);
      const chartBox = h("div", {}, c.card), losses = [], xs = [];
      let result = null;
      await subscribe("science", id, e => {
        if (e.stage === "start") eq.textContent = e.equation || e.description || "";
        else if (e.stage === "progress") {
          if (e.message) status.textContent = e.message;
          if (e.loss != null) { losses.push(e.loss); xs.push(e.step); status.textContent = `step ${e.step} / ${e.of} · loss ${fmt(e.loss)}`; bar.style.width = Math.min(100, 100 * e.step / e.of) + "%"; chartBox.innerHTML = ""; lineChart(chartBox, [{name: "training loss", values: losses}], {log: true, xs, xlabel: "step"}); scrollDown(); }
        } else if (e.stage === "result") result = e;
        else if (e.stage === "error") status.textContent = "error: " + e.message;
      });
      if (!result) { const s = await api(`/api/science/${id}`); result = s.result; if (!result || result.cancelled) throw new Error(s.error || "The solver was stopped."); }
      bar.style.width = "100%"; prog.classList.add("done"); status.textContent = "done";
      const m = result.metrics, p = result.plot;
      if (kind === "pinn") {
        tiles(c.card, [m.relative_l2_error != null && ["Relative L2 error", (100 * m.relative_l2_error).toFixed(2) + "%", "vs the exact solution", m.relative_l2_error < 0.05 ? "good" : "warn"],
          ["Mean |PDE residual|", fmt(m.mean_abs_residual)], ...Object.keys(m).filter(k => k.startsWith("learned_")).map(k => [k.replace("learned_", "learned "), fmt(m[k], 4), m["true_" + k.slice(8)] != null ? "true " + m["true_" + k.slice(8)] : "", "good"]),
          ["Time", m.seconds + " s", `${m.parameters} parameters`]]);
        if (p.type === "line") lineChart(c.card, [{name: "PINN", values: p.pred}, ...(p.exact ? [{name: "exact", values: p.exact, dash: true, color: "var(--c4)"}] : [])], {xs: p.x, xlabel: p.variables[0], height: 170});
        else { const row = h("div", {class: "as-heats"}, c.card); heatmap(row, p.pred, "PINN solution u", {lower: p.lower, upper: p.upper, vars: p.variables}); if (p.error) heatmap(row, p.error, "|error| vs exact", {lower: p.lower, upper: p.upper, vars: p.variables}); }
      } else if (kind === "ode") {
        tiles(c.card, [["Forecast MSE", fmt(m.extrapolation_mse), "on the unseen 25%", m.beats_baseline ? "good" : "warn"], ["Baseline (DMD) MSE", fmt(m.baseline_extrapolation_mse), "linear dynamics"], ["Solver evals / forward", fmt(m.nfe_per_forward, 0)]]);
        const dims = p.true[0].length;
        for (let k = 0; k < dims; k++) lineChart(c.card, [{name: `true y${k}`, values: p.true.map(r => r[k]), color: `var(--c${k})`}, {name: `Neural ODE y${k}`, values: p.pred.map(r => r[k]), color: "var(--c4)", dash: true}], {xs: p.t, vline: p.t_split, xlabel: "t", height: 120});
      } else {
        tiles(c.card, [["Best model", m.best_model, "test accuracy " + fmt(m.test_acc), m.beats_baseline ? "good" : "warn"], ["Edge-blind MLP", fmt(m.baseline_test_acc), "baseline"]]);
        bars(c.card, [...p.rows.map(r => ({label: r.model, value: r.test_acc, cls: r.model === m.best_model ? "best" : ""})), {label: "MLP (no edges)", value: m.baseline_test_acc, cls: "base"}], {max: 1});
      }
      return {summary: {kind, problem: result.problem, metrics: m}, label: `Solved ${result.problem}`,
        say: kind === "pinn" ? `Solved **${result.problem}**${m.relative_l2_error != null ? ` with a relative L2 error of **${(100 * m.relative_l2_error).toFixed(2)}%** against the exact solution` : ""}${Object.keys(m).some(k => k.startsWith("learned_")) ? `, and recovered the unknown constant(s): ${Object.keys(m).filter(k => k.startsWith("learned_")).map(k => `${k.slice(8)} = ${fmt(m[k], 4)} (true ${m["true_" + k.slice(8)]})`).join(", ")}` : ""}.`
          : kind === "ode" ? `The Neural ODE forecasts the unseen part with MSE **${fmt(m.extrapolation_mse)}** vs **${fmt(m.baseline_extrapolation_mse)}** for the linear-dynamics baseline${m.beats_baseline ? " (a clear win)" : " (it did not beat the baseline this time)"}.`
            : `**${m.best_model}** reaches test accuracy **${fmt(m.test_acc)}**, vs **${fmt(m.baseline_test_acc)}** for an MLP that ignores the edges: the graph structure ${m.beats_baseline ? "carries real signal" : "did not help here"}.`};
    },
    async export_model(_, c) {
      if (!hasModel()) throw new Error("There's no model to export.");
      const r = await api("/api/export", {graph: currentGraph()}, {timeout: 300000});
      if (r.browser) { h("p", {}, c.card, r.equivalence.summary); return {summary: r, say: "Downloaded **model.py**. ONNX and the equivalence proof need the Python app.", label: "Exported model.py"}; }
      tiles(c.card, [["Equivalence", r.equivalence.ok ? "✓ proven" : "✗ mismatch", `max |Δ| ${fmt(maxDiff(r.equivalence.max_abs_diff))}`, r.equivalence.ok ? "good" : "warn"], ["Files", String(Object.keys(r.files).length)]]);
      h("pre", {class: "code"}, c.card, r.equivalence.summary);
      const dl = h("div", {class: "as-actions"}, c.card);
      Object.entries(r.files).forEach(([k, v]) => { const n = String(v).split(/[\\/]/).pop(); h("a", {class: "dl", href: `/api/exports/${r.export_id}/${n}`, download: n}, dl, "⇩ " + n); void k; });
      return {summary: {files: Object.keys(r.files), equivalence: r.equivalence}, label: "Exported + verified", say: `Exported ${Object.keys(r.files).length} files. ${r.equivalence.ok ? "In-app model, generated `.py`, `torch.export` and ONNX all agree (max difference " + fmt(maxDiff(r.equivalence.max_abs_diff)) + ")." : "Warning: the exports disagree; see the card."}`};
    },
    async compare_runs(_, c) {
      const runs = (await api("/api/runs")).filter(r => r.status === "done");
      if (runs.length < 2) throw new Error("I need two finished runs to compare. Train another one first (for example, after 'make it deeper').");
      const [b, a] = runs.slice(0, 2), r = await api(`/api/runs/compare?a=${a.id}&b=${b.id}`);
      const t = h("table", {}, c.card), hr = h("tr", {}, h("thead", {}, t)); ["", "older run", "newer run"].forEach(x => h("th", {}, hr, x));
      const tb = h("tbody", {}, t), ta = (r.metrics.a || {}).test || {}, tbm = (r.metrics.b || {}).test || {};
      Object.keys({...ta, ...tbm}).forEach(k => { const tr = h("tr", {}, tb); h("td", {}, tr, k); h("td", {}, tr, fmt(ta[k])); h("td", {}, tr, fmt(tbm[k])); });
      const gd = r.graph_diff || {};
      h("p", {class: "muted small"}, c.card, gd.identical ? "Same architecture." : `Architecture: +${(gd.added_nodes || []).length} / −${(gd.removed_nodes || []).length} blocks, ${Object.keys(gd.changed_nodes || {}).length} changed.`);
      if (r.curves) lineChart(c.card, [{name: "older: validation loss", values: r.curves.a || []}, {name: "newer: validation loss", values: r.curves.b || []}], {xlabel: "epoch"});
      return {summary: {a: ta, b: tbm, graph_diff: gd, config_diff: r.config_diff}, label: "Compared the last two runs", say: ""};
    },
    async open_studio() {
      if (studio()) studio().showTab("studio");
      return {summary: {opened: true}, say: "Opened the Studio. Your chat is still here in the Assistant tab.", label: "Opened the Studio"};
    },
  };
  const maxDiff = d => d && typeof d === "object" ? Math.max(...Object.values(d).map(Number).filter(Number.isFinite), 0) : d;
  function graphActions(card) {
    const row = h("div", {class: "as-actions"}, card);
    [["Open in Studio", () => studio().showTab("studio")], ["Show code", () => send("show the code")], ["Explain it", () => send("explain this model")]].forEach(([t, fn]) => h("button", {class: "as-mini", on: {click: fn}}, row, t));
  }

  async function runTool(name, input, parentBody, part) {
    const step = stepShell(parentBody, name, input);
    const tool = TOOLS[name];
    try {
      if (!tool) throw new Error(`Unknown tool ${name}`);
      if (W.stop) throw new Error("Stopped.");
      const ctx = {card: step.card, static: null};
      const out = await tool(input || {}, ctx);
      step.done(true, out.label);
      Object.assign(part, {ok: true, label: out.label, static: ctx.static});
      setSuggestions();
      return {ok: true, ...out};
    } catch (e) {
      const msg = U.friendly(e);
      step.done(false, (TOOL_LABEL[name] || name) + " failed");
      h("div", {class: "as-err"}, step.card, msg);
      Object.assign(part, {ok: false, label: (TOOL_LABEL[name] || name) + " failed"});
      return {ok: false, error: msg};
    } finally { scrollDown(); }
  }

  // ================================================================== the agent loop
  function context() {
    const g = currentGraph(), r = hasModel() ? (() => { try { return E.compileGraph(g); } catch (e) { return null; } })() : null;
    const counts = {}; (g && g.nodes || []).forEach(n => counts[n.op] = (counts[n.op] || 0) + 1);
    return {
      mode: W.health.mode,
      model: hasModel() ? {name: g.name, blocks: g.nodes.length, ops: counts, inputs: g.nodes.filter(n => n.op === "Input").map(n => ({id: n.id, shape: n.params.shape})),
        compiles: r ? r.ok : null, params: r && r.ok ? r.cost.params : null, errors: r ? r.diagnostics.filter(d => d.severity === "error").slice(0, 3).map(d => d.message) : []} : null,
      dataset: W.dataset ? {name: W.dataset.name, rows: W.dataset.profile.n_rows, columns: W.dataset.profile.columns.map(c => c.name).slice(0, 60), target: W.dataset.target, task: W.dataset.profile.task} : null,
      last_run: W.lastRun, finished_runs: W.runIds.length,
      attachments: W.attachments.map(a => ({name: a.name, kind: a.kind})),
      samples: W.samples.map(s => ({id: s.id, name: s.name, target: s.target})), examples: W.examples, science_problems: W.science,
    };
  }
  function plannerCtx() {
    return {hasModel: hasModel(), modelOk: W.compile ? W.compile.ok : null, hasDataset: !!W.dataset, columns: W.dataset ? W.dataset.profile.columns.map(c => c.name) : [],
      target: W.dataset && W.dataset.target, samples: W.samples, examples: W.examples, attachments: W.attachments.map(a => ({kind: a.kind, name: a.name})), mode: W.health.mode};
  }
  function setBusy(b) {
    W.busy = b; el.send.textContent = b ? "■" : "↑"; el.send.title = b ? "Stop" : "Send"; el.send.setAttribute("aria-label", b ? "Stop" : "Send");
    el.send.classList.toggle("stop", b); if (!b) { W.stop = false; W.cancelers = []; }
  }
  function stopTurn() { W.stop = true; W.cancelers.forEach(f => f()); U.toast("Stopping…", "info", {ms: 1500}); }
  function submit() {
    const text = el.input.value.trim();
    if (!text && !W.attachments.length) return;
    el.input.value = ""; autosize(); el.slash.hidden = true;
    send(text);
  }
  async function send(text) {
    if (W.busy) { U.toast("I'm still working on the last request. Press ■ to stop it.", "info"); return; }
    if (!chat) newChat(false);
    const files = W.attachments.map(a => a.name);
    userBubble(text, files);
    chat.items.push({role: "user", text, files});
    if (chat.title === "New chat") { chat.title = (text || files.join(", ")).replace(/^\/\w+\s*/, "").slice(0, 48) || "Chat"; el.title.textContent = chat.title; }
    setBusy(true); el.suggest.innerHTML = "";
    const shell = assistantShell(), item = {role: "assistant", parts: []};
    chat.items.push(item);
    const say = t => { if (t && t.trim()) { shell.text(t); item.parts.push({type: "text", text: t}); } };
    const userContent = text + (files.length ? `\n\n[attached: ${W.attachments.map(a => `${a.name} (${a.kind})`).join(", ")}]` : "");
    let suggestionsOverride = null;
    try {
      let handled = false;
      if (useClaude()) handled = await claudeTurn(userContent, shell, item, say);
      if (!handled) suggestionsOverride = await offlineTurn(text, shell, item, say);
    } catch (e) {
      say("Something went wrong: " + U.friendly(e));
    } finally {
      shell.thinking.remove();
      setBusy(false); persist(); setSuggestions(suggestionsOverride); refreshWorkspace(); scrollDown();
    }
  }
  async function claudeTurn(userContent, shell, item, say) {
    const start = chat.llm.length;
    chat.llm.push({role: "user", content: userContent});
    for (let iter = 0; iter < 10 && !W.stop; iter++) {
      let r;
      try { r = await api("/api/chat", {messages: chat.llm, context: context()}, {timeout: 120000}); }
      catch (e) { r = {offline: true, error: U.friendly(e)}; }
      if (r.offline) {
        chat.llm.length = start;  // let the offline planner answer this turn
        if (iter === 0) { U.toast("Claude is unavailable right now" + (r.error ? ` (${r.error.slice(0, 80)})` : "") + "; using the offline planner.", "warn"); return false; }
        say("_(Claude stopped responding; here's where we got to.)_"); return true;
      }
      chat.llm.push({role: "assistant", content: r.content && r.content.length ? r.content : [{type: "text", text: r.text || "…"}]});
      say(r.text);
      if (!r.tool_calls || !r.tool_calls.length) return true;
      const results = [];
      for (const call of r.tool_calls) {
        const part = {type: "tool", tool: call.name, input: call.input}; item.parts.push(part);
        if (W.stop) { results.push({type: "tool_result", tool_use_id: call.id, content: "The user stopped this.", is_error: true}); continue; }
        shell.thinking.remove();
        const out = await runTool(call.name, call.input, shell.body, part);
        results.push({type: "tool_result", tool_use_id: call.id, content: JSON.stringify(out.ok ? out.summary : {error: out.error}), ...(out.ok ? {} : {is_error: true})});
      }
      chat.llm.push({role: "user", content: results});
      if (W.stop) { say("Stopped."); return true; }
    }
    return true;
  }
  async function offlineTurn(text, shell, item, say) {
    const p = A.plan(text, plannerCtx());
    if (p.reply) say(p.reply);
    const said = [];
    for (const s of p.steps) {
      if (W.stop) { said.push("Stopped."); break; }
      shell.thinking.remove();
      const part = {type: "tool", tool: s.tool, input: s.input}; item.parts.push(part);
      const out = await runTool(s.tool, s.input, shell.body, part);
      if (!out.ok) { said.push("I couldn't finish that step; the red note above says why."); break; }
      if (out.say) said.push(out.say);
    }
    say(said.join("\n\n"));
    chat.llm.push({role: "user", content: text}, {role: "assistant", content: (p.reply ? p.reply + "\n\n" : "") + said.join("\n\n") || "(done)"});
    return p.suggestions || null;
  }

  // ================================================================== boot
  async function init() {
    if (!$("#tab-assistant")) return;
    buildLayout();
    try { W.health = {...W.health, ...(await api("/api/health"))}; } catch (e) { /* keep defaults */ }
    try { W.ops = await api("/api/ops"); } catch (e) { W.ops = E.DATA.ops || []; }
    try { W.examples = await api("/api/examples"); } catch (e) { W.examples = []; }
    try { W.science = STATIC ? (root.NF_DATA.science_problems || {}) : await api("/api/science/problems"); } catch (e) { W.science = {}; }
    if (!STATIC && W.ops.length && !E.DATA.ops.length) E.init({ops: W.ops, preludes: {}});
    W.samples = root.NFSamples ? root.NFSamples.list : [];
    renderMode(); renderList(); newChat(); refreshWorkspace();
    if (studio()) studio().onChange(() => refreshWorkspace());
  }
  root.NFAssistant = {init, send, md, highlightPy, TOOLS, context};
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => init().catch(e => U.toast("Assistant failed to start: " + U.friendly(e), "error")));
  else setTimeout(() => init().catch(e => U.toast("Assistant failed to start: " + U.friendly(e), "error")), 0);
})(typeof globalThis !== "undefined" ? globalThis : this);
