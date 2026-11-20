/* NeuroForge Studio: dependency-free canvas + guided wizard.
 * Talks to the FastAPI backend, or to the in-browser engine when window.NF_STATIC is set (browser_backend.js). */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const NS = "http://www.w3.org/2000/svg";
const STATIC = !!window.NF_STATIC;
const api = async (path, body, method) => {
  if (STATIC) return window.NFBrowser.handle(path, body);
  const r = await fetch(path, body === undefined ? {} : {method: method || "POST", headers: {"content-type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};
const el = (tag, attrs = {}, parent, text) => {
  const e = document.createElementNS(tag === "div" || tag === "button" ? "http://www.w3.org/1999/xhtml" : NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
};
const html = (tag, attrs = {}, parent, text) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
};

// ---------------------------------------------------------------- state
const state = {
  graph: {ir_version: 2, name: "model", inputs: [], outputs: [], nodes: [], edges: [], meta: {}},
  ops: {}, selected: null, selectedEdge: null, armed: null, result: null,
};
const NODE_W = 150, NODE_H = 46;

document.querySelectorAll(".tab").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t === b));
  document.querySelectorAll(".tabpane").forEach(p => p.hidden = p.id !== "tab-" + b.dataset.tab);
  if (b.dataset.tab === "studio") setTimeout(fitView, 0);
  if (b.dataset.tab === "runs") loadRuns();
});

// ---------------------------------------------------------------- graph helpers
const nodeById = id => state.graph.nodes.find(n => n.id === id);
const incoming = id => state.graph.edges.filter(e => e.dst.node === id).sort((a, b) => a.dst.port - b.dst.port);
function nextId(base) {
  const b = base.toLowerCase().replace(/[^a-z0-9]/g, "");
  let i = 1; while (nodeById(b + i)) i++; return b + i;
}
function defaults(spec) {
  const out = {}, props = (spec.schema.properties || {});
  for (const [k, v] of Object.entries(props)) {
    if ("default" in v) out[k] = v.default;
    else if (v.type === "integer") out[k] = k.includes("shape") ? 1 : 8;
    else if (v.type === "array") out[k] = [8];
  }
  return out;
}
function addNode(op, x, y) {
  const spec = state.ops[op];
  const n = {id: nextId(op === "Input" ? "x" : op), op, params: defaults(spec), ui_position: [x ?? 60 + state.graph.nodes.length * 20, y ?? 60 + state.graph.nodes.length * 60]};
  state.graph.nodes.push(n);
  if (op === "Input") state.graph.inputs.push(n.id);
  state.selected = n.id; changed();
}
function removeNode(id) {
  const g = state.graph;
  g.nodes = g.nodes.filter(n => n.id !== id);
  g.edges = g.edges.filter(e => e.src.node !== id && e.dst.node !== id);
  g.inputs = g.inputs.filter(i => i !== id); g.outputs = g.outputs.filter(o => o !== id);
  state.selected = null; changed();
}
function connect(src, dst, port) {
  if (src === dst) return;
  const used = new Set(incoming(dst).map(e => e.dst.port));
  let p = port; if (p === undefined) { p = 0; while (used.has(p)) p++; }
  state.graph.edges = state.graph.edges.filter(e => !(e.dst.node === dst && e.dst.port === p));
  state.graph.edges.push({src: {node: src, port: 0}, dst: {node: dst, port: p}});
  changed();
}
function autoOutputs() {  // sinks are outputs
  const g = state.graph, srcs = new Set(g.edges.map(e => e.src.node));
  g.outputs = g.nodes.filter(n => !srcs.has(n.id) && n.op !== "Input").map(n => n.id);
}

// ---------------------------------------------------------------- compile loop
let timer = null;
function changed() { autoOutputs(); render(); clearTimeout(timer); timer = setTimeout(compile, 150); }
async function compile() {
  const pill = $("#compile-status");
  try {
    const r = await api("/api/compile", {graph: state.graph});
    state.result = r;
    pill.textContent = r.ok ? `ok · ${r.timings_ms.total.toFixed(1)} ms · ${r.cost.params.toLocaleString()} params` : `${r.diagnostics.filter(d => d.severity === "error").length} error(s)`;
    pill.className = "pill " + (r.ok ? "ok" : "bad");
    if (r.ok) { const c = await api("/api/codegen", {graph: state.graph}); $("#code").textContent = c.source || "–"; }
    else $("#code").textContent = "– fix the errors to see code –";
  } catch (e) { pill.textContent = e.message; pill.className = "pill bad"; }
  renderDiagnostics(); renderCost(); render();
}

// ---------------------------------------------------------------- rendering
const svg = $("#canvas");
function portY(i, n) { return NODE_H / (n + 1) * (i + 1); }
function inPorts(n) {
  const spec = state.ops[n.op]; if (!spec) return 1;
  if (spec.max_inputs === 0) return 0;
  if (spec.max_inputs === null) return Math.max(2, incoming(n.id).length + 1);
  return spec.max_inputs;
}
function render() {
  svg.innerHTML = "";
  const root = el("g", {transform: `translate(${view.x},${view.y}) scale(${view.k})`}, svg);
  const g = state.graph, errNodes = new Set(), warnNodes = new Set();
  (state.result?.diagnostics || []).forEach(d => d.nodes.forEach(n => (d.severity === "error" ? errNodes : warnNodes).add(n)));
  const shapes = state.result?.shapes || {};
  // edges
  g.edges.forEach((e, i) => {
    const a = nodeById(e.src.node), b = nodeById(e.dst.node); if (!a || !b) return;
    const [ax, ay] = a.ui_position || [0, 0], [bx, by] = b.ui_position || [0, 0];
    const x1 = ax + NODE_W, y1 = ay + NODE_H / 2, x2 = bx, y2 = by + portY(e.dst.port, inPorts(b));
    const path = el("path", {d: `M${x1},${y1} C${x1 + 60},${y1} ${x2 - 60},${y2} ${x2},${y2}`, class: "edge" + (state.selectedEdge === i ? " sel" : "") + (errNodes.has(b.id) ? " bad" : ""), "pointer-events": "stroke"}, root);
    path.style.cursor = "pointer"; path.onclick = ev => { ev.stopPropagation(); state.selectedEdge = i; state.selected = null; render(); };
    const s = shapes[a.id]; if (s) el("title", {}, path, `${a.id} → ${b.id}: [${s.join(", ")}]`);
  });
  // nodes
  g.nodes.forEach(n => {
    n.ui_position = n.ui_position || [40, 40];
    const [x, y] = n.ui_position;
    const grp = el("g", {class: "node" + (state.selected === n.id ? " sel" : "") + (errNodes.has(n.id) ? " err" : warnNodes.has(n.id) ? " warn" : ""), transform: `translate(${x},${y})`}, root);
    el("rect", {width: NODE_W, height: NODE_H}, grp);
    el("text", {x: 10, y: 19}, grp, n.id);
    el("text", {x: 10, y: 34, class: "op"}, grp, n.op + paramSummary(n));
    if (shapes[n.id]) el("text", {x: NODE_W - 6, y: 12, class: "shape", "text-anchor": "end"}, grp, "[" + shapes[n.id].slice(1).join(",") + "]");
    const nin = inPorts(n);
    for (let i = 0; i < nin; i++) {
      const p = el("circle", {cx: 0, cy: portY(i, nin), r: 5, class: "port" + (state.armed ? " armed" : "")}, grp);
      p.onclick = ev => { ev.stopPropagation(); if (state.armed) { connect(state.armed, n.id, i); state.armed = null; } };
    }
    const out = el("circle", {cx: NODE_W, cy: NODE_H / 2, r: 5, class: "port" + (state.armed === n.id ? " armed" : "")}, grp);
    out.onclick = ev => { ev.stopPropagation(); state.armed = state.armed === n.id ? null : n.id; render(); };
    grp.onmousedown = ev => startDrag(ev, n);
  });
  renderInspector();
}
function paramSummary(n) {
  const v = Object.entries(n.params || {}).filter(([k]) => k !== "shape").map(([k, v]) => `${k}=${v}`).join(",");
  return v ? " · " + v.slice(0, 18) : "";
}
// ---- view: pan (drag the background), zoom (wheel), fit
const view = {x: 0, y: 0, k: 1};
const toWorld = ev => { const r = svg.getBoundingClientRect(); return [(ev.clientX - r.left - view.x) / view.k, (ev.clientY - r.top - view.y) / view.k]; };
function fitView() {
  const ns = state.graph.nodes.filter(n => n.ui_position); if (!ns.length) return;
  const r = svg.getBoundingClientRect(); if (!r.width) return;
  const xs = ns.map(n => n.ui_position[0]), ys = ns.map(n => n.ui_position[1]);
  const x0 = Math.min(...xs) - 30, y0 = Math.min(...ys) - 40, x1 = Math.max(...xs) + NODE_W + 30, y1 = Math.max(...ys) + NODE_H + 30;
  view.k = Math.min(1.2, Math.max(0.25, Math.min(r.width / (x1 - x0), r.height / (y1 - y0))));
  view.x = (r.width - (x1 - x0) * view.k) / 2 - x0 * view.k; view.y = Math.max(10, (r.height - (y1 - y0) * view.k) / 2) - y0 * view.k;
  render();
}
let drag = null, pan = null;
function startDrag(ev, n) {
  if (ev.target.classList.contains("port")) return;
  ev.stopPropagation();
  state.selected = n.id; state.selectedEdge = null;
  const [wx, wy] = toWorld(ev);
  drag = {n, dx: wx - n.ui_position[0], dy: wy - n.ui_position[1]};
  render();
}
svg.addEventListener("mousedown", ev => { if (!drag) pan = {sx: ev.clientX, sy: ev.clientY, x: view.x, y: view.y, moved: false}; });
window.addEventListener("mousemove", ev => {
  if (drag) { const [wx, wy] = toWorld(ev); drag.n.ui_position = [wx - drag.dx, wy - drag.dy]; render(); }
  else if (pan) { const dx = ev.clientX - pan.sx, dy = ev.clientY - pan.sy; if (Math.abs(dx) + Math.abs(dy) > 3) pan.moved = true; view.x = pan.x + dx; view.y = pan.y + dy; if (pan.moved) render(); }
});
window.addEventListener("mouseup", () => { drag = null; setTimeout(() => { pan = null; }, 0); });
svg.addEventListener("wheel", ev => {
  ev.preventDefault();
  const r = svg.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top, k = Math.min(2.5, Math.max(0.2, view.k * Math.exp(-ev.deltaY * 0.0015)));
  view.x = mx - (mx - view.x) * k / view.k; view.y = my - (my - view.y) * k / view.k; view.k = k; render();
}, {passive: false});
svg.onclick = () => { if (pan && pan.moved) return; state.selected = null; state.selectedEdge = null; state.armed = null; render(); };
$("#btn-fit").onclick = fitView;
window.addEventListener("keydown", ev => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (ev.key === "Delete" || ev.key === "Backspace") {
    if (state.selected) removeNode(state.selected);
    else if (state.selectedEdge !== null) { state.graph.edges.splice(state.selectedEdge, 1); state.selectedEdge = null; changed(); }
  }
});

function renderInspector() {
  const body = $("#inspect-body"); body.innerHTML = "";
  const n = nodeById(state.selected);
  if (!n) { body.textContent = "Select a block."; return; }
  const spec = state.ops[n.op];
  html("div", {}, body, spec.description);
  const idRow = html("div", {class: "field"}, body); html("label", {}, idRow, "id");
  const idIn = html("input", {value: n.id}, idRow);
  idIn.onchange = () => renameNode(n, idIn.value.trim());
  for (const [k, v] of Object.entries(spec.schema.properties || {})) {
    const row = html("div", {class: "field"}, body); html("label", {}, row, k);
    const cur = n.params[k];
    let inp;
    if (v.type === "boolean") { inp = html("input", {type: "checkbox"}, row); inp.checked = !!cur; inp.onchange = () => setParam(n, k, inp.checked); }
    else { inp = html("input", {value: Array.isArray(cur) ? cur.join(",") : (cur ?? "")}, row);
      inp.onchange = () => setParam(n, k, v.type === "array" ? inp.value.split(",").map(Number) : (v.type === "integer" || v.type === "number" || (v.anyOf && inp.value !== "")) ? Number(inp.value) : inp.value); }
  }
  const learn = html("button", {}, body, "What is this?");
  const card = html("div", {class: "muted explain"}, body);
  learn.onclick = async () => { const e = await api("/api/explain/" + n.op); card.textContent = e.explanation; };
  const del = html("button", {}, body, "Delete block"); del.onclick = () => removeNode(n.id);
}
function setParam(n, k, v) { n.params[k] = v; changed(); }
function renameNode(n, name) {
  if (!name || nodeById(name) || (window.NFEngine && !window.NFEngine.isValidNodeId(name))) return render();
  const old = n.id; n.id = name;
  state.graph.edges.forEach(e => { if (e.src.node === old) e.src.node = name; if (e.dst.node === old) e.dst.node = name; });
  state.graph.inputs = state.graph.inputs.map(i => i === old ? name : i);
  state.selected = name; changed();
}

function renderDiagnostics() {
  const box = $("#diags"); box.innerHTML = "";
  const ds = state.result?.diagnostics || [];
  if (!ds.length) { box.textContent = "No diagnostics."; return; }
  ds.forEach(d => {
    const div = html("div", {class: "diag " + d.severity}, box);
    html("code", {}, div, `${d.severity}[${d.code}]`); div.append(" " + d.message);
    d.notes.forEach(nt => html("div", {class: "muted"}, div, "├─ " + nt));
    if (d.help) html("div", {class: "muted"}, div, "= help: " + d.help);
    if (d.fix) {
      html("pre", {}, div, d.fix.ops.map(o => describeOp(o)).join("\n"));
      const b = html("button", {}, div, "Apply fix: " + d.fix.description);
      b.onclick = async () => { const r = await api("/api/fix", {graph: state.graph, fix: d.fix}); state.graph = r.graph; layoutNew(); changed(); };
    }
    div.onclick = () => { if (d.nodes[0] && nodeById(d.nodes[0])) { state.selected = d.nodes[0]; render(); } };
  });
}
function describeOp(o) {
  if (o.kind === "add_node") return `+ node ${o.node.id} = ${o.node.op}(${Object.entries(o.node.params).map(([k, v]) => k + "=" + v).join(", ")})`;
  if (o.kind === "add_edge") return `+ edge ${o.edge.src.node} -> ${o.edge.dst.node}:${o.edge.dst.port}`;
  if (o.kind === "remove_edge") return `- edge ${o.edge.src.node} -> ${o.edge.dst.node}:${o.edge.dst.port}`;
  return o.kind;
}
function renderCost() {
  const c = state.result?.cost; if (!c) return;
  $("#cost").textContent = `${c.params.toLocaleString()} params · ${(c.flops / 1e6).toFixed(2)} MFLOPs/sample · ${(c.activation_bytes / 1024).toFixed(1)} KiB activations/sample`;
}

// place nodes that have no position (e.g. after a fix or a copilot graph) left-to-right by depth
function layoutNew() {
  const g = state.graph, depth = {};
  const visit = id => { if (depth[id] !== undefined) return depth[id]; const inc = incoming(id); return depth[id] = inc.length ? 1 + Math.max(...inc.map(e => visit(e.src.node))) : 0; };
  const cols = {};
  g.nodes.forEach(n => { const d = visit(n.id); (cols[d] = cols[d] || []).push(n); });
  // wrap long graphs into bands of at most PER_BAND columns so they stay readable when fitted
  const depths = Object.keys(cols).map(Number), PER_BAND = 6;
  let bandTop = 40;
  for (let band = 0; band * PER_BAND <= Math.max(...depths, 0); band++) {
    const ds = depths.filter(d => Math.floor(d / PER_BAND) === band);
    const tallest = Math.max(1, ...ds.map(d => cols[d].length));
    ds.forEach(d => cols[d].forEach((n, i) => { if (!n.ui_position) n.ui_position = [30 + (d % PER_BAND) * 200, bandTop + i * 80]; }));
    bandTop += tallest * 80 + 50;
  }
}

// ---------------------------------------------------------------- palette, examples, project IO
async function init() {
  if (STATIC) {
    $("#mode-banner").hidden = false;
    const m = location.hostname.match(/^([^.]+)\.github\.io$/), repo = location.pathname.split("/").filter(Boolean)[0];
    $("#repo-link").href = m && repo ? `https://github.com/${m[1]}/${repo}` : "https://github.com/";
  }
  const ops = await api("/api/ops"); ops.forEach(o => state.ops[o.name] = o);
  const list = $("#palette-list"); let cat = null;
  ops.forEach(o => {
    if (o.category !== cat) { cat = o.category; html("div", {class: "cat"}, list, cat); }
    const b = html("button", {title: o.description}, list, o.name); b.onclick = () => addNode(o.name);
  });
  const ex = await api("/api/examples");
  const exl = $("#example-list");
  ex.forEach(name => { const b = html("button", {}, exl, name); b.onclick = async () => { loadGraph(await api("/api/examples/" + name)); }; });
  if (ex.length) loadGraph(await api("/api/examples/" + ex[0])); else compile();
}
function loadGraph(proj) {
  state.graph = JSON.parse(JSON.stringify(proj.graph || proj)); layoutNew(); state.selected = null; changed(); fitView();
}
$("#btn-import").onclick = () => $("#file-import").click();
$("#file-import").onchange = async ev => { const f = ev.target.files[0]; if (f) loadGraph(JSON.parse(await f.text())); };
$("#btn-save").onclick = () => {
  const blob = new Blob([JSON.stringify({format: "nfproj", version: 1, graph: state.graph}, null, 2)], {type: "application/json"});
  const a = html("a", {href: URL.createObjectURL(blob), download: (state.graph.name || "model") + ".nfproj"}); a.click();
};
$("#btn-copilot").onclick = async () => {
  const log = $("#copilot-log"); log.textContent = "thinking…";
  try {
    const r = await api("/api/copilot", {prompt: $("#copilot-input").value, graph: state.graph.nodes.length ? state.graph : null});
    log.textContent = r.ok ? `compiled after ${r.attempts} attempt(s)` : "no valid graph: " + r.diagnostics.join(" | ");
    if (r.ok) { state.graph = r.graph; state.graph.nodes.forEach(n => n.ui_position = null); layoutNew(); changed(); fitView(); }
  } catch (e) { log.textContent = e.message; }
};
$("#btn-export").onclick = async () => {
  const out = $("#export-out"); out.textContent = "exporting…";
  try { const r = await api("/api/export", {graph: state.graph}); out.textContent = r.browser ? r.equivalence.summary : r.equivalence.summary + " · " + Object.keys(r.files).join(", "); }
  catch (e) { out.textContent = e.message; }
};

// ---------------------------------------------------------------- guided mode
let dataset = null, source = null, ws = null, runId = null;
$("#csv-file").onchange = async ev => {
  const f = ev.target.files[0]; if (!f) return;
  source = {name: f.name, file: f};
  await uploadCsv(null);
};
const sampleSel = $("#sample");
if (window.NFSamples) {
  window.NFSamples.list.forEach(s => html("option", {value: s.id}, sampleSel, s.name));
  sampleSel.onchange = async () => {
    const s = window.NFSamples.list.find(x => x.id === sampleSel.value); if (!s) return;
    const text = s.make();
    source = {name: s.id + ".csv", text};
    $("#csv-file").value = "";
    await uploadCsv(null, s.target);
  };
} else sampleSel.hidden = true;
async function uploadCsv(target, preferred) {
  const q = new URLSearchParams({filename: source.name}); if (target) q.set("target", target);
  try {
    if (STATIC) dataset = await api("/api/datasets?" + q, {filename: source.name, text: source.text ?? await source.file.text()});
    else {
      const payload = source.text !== undefined ? new TextEncoder().encode(source.text) : await source.file.arrayBuffer();
      const r = await fetch("/api/datasets?" + q, {method: "POST", body: payload});
      if (!r.ok) throw new Error((await r.json()).detail);
      dataset = await r.json();
    }
  } catch (e) { $("#profile").textContent = "Could not read the file: " + e.message; return; }
  const p = dataset.profile;
  $("#profile").innerHTML = ""; html("div", {class: "muted"}, $("#profile"), `${p.n_rows.toLocaleString()} rows × ${p.n_cols} columns · ${p.duplicate_rows} duplicate rows`);
  const sel = $("#target");
  if (!target) {
    sel.innerHTML = ""; p.columns.forEach(c => html("option", {value: c.name}, sel, c.name));
    sel.value = preferred && p.columns.some(c => c.name === preferred) ? preferred : p.columns[p.columns.length - 1].name;
    sel.onchange = () => uploadCsv(sel.value);
    return uploadCsv(sel.value);
  }
  showHealth(p.task, dataset.health, dataset.roles);
  $("#btn-train").disabled = false;
}
function showHealth(task, messages, roles) {
  const h = $("#health"); h.innerHTML = "";
  if (task) html("div", {class: "muted"}, h, `Detected task: ${task}`);
  if (roles) {
    const used = Object.values(roles).filter(r => ["numeric", "categorical", "boolean"].includes(r.role)).map(r => r.name);
    html("div", {class: "muted"}, h, `Features used (${used.length}): ${used.join(", ")}`);
  }
  messages.forEach(m => html("div", {class: "msg"}, h, m));
}
function trainingDone() { $("#btn-train").disabled = false; $("#btn-cancel").disabled = true; }
$("#btn-train").onclick = async () => {
  const lr = $("#lr").value === "auto" ? null : +$("#lr").value;
  $("#result").innerHTML = ""; $("#btn-train").disabled = true; $("#stage").textContent = "starting…";
  const r = await api("/api/runs", {dataset_id: dataset.dataset_id, target: $("#target").value, epochs: +$("#epochs").value, lr});
  runId = r.run_id; $("#btn-train").disabled = true; $("#btn-cancel").disabled = false;
  $("#result").innerHTML = ""; hist = []; drawCharts();
  const l = $("#light"); l.className = "light"; l.textContent = "training…";
  if (STATIC) { window.NFBrowser.subscribe(runId, onEvent); return; }
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/runs/${runId}`);
  ws.onmessage = m => onEvent(JSON.parse(m.data));
  ws.onclose = trainingDone;
};
$("#btn-cancel").onclick = () => runId && api(`/api/runs/${runId}/cancel`, {});
let hist = [];
function onEvent(e) {
  if (e.stage === "epoch") { hist.push(e); drawCharts(); $("#stage").textContent = `epoch ${e.epoch + 1} · val ${e.metric_name} ${e.val_metric?.toFixed(3)}`; }
  else if (e.stage === "advice") { const l = $("#light"); l.className = "light " + e.light.light; l.textContent = e.light.label + " — " + e.light.why; }
  else if (e.stage === "leakage") showHealth(dataset.profile.task, e.messages, dataset.roles);
  else if (e.stage === "baseline") $("#stage").textContent = "baseline: " + Object.entries(e.metrics).map(([k, v]) => `${k} ${v.toFixed(3)}`).join(" · ");
  else if (e.stage === "error") $("#stage").textContent = "error: " + e.message;
  else if (e.stage === "finished") { if (STATIC) trainingDone(); finish(); }
  else if (e.stage !== "done") $("#stage").textContent = e.stage + (e.model ? ": " + e.model : "") + (e.lr ? ` (lr ${e.lr.toExponential(1)})` : "");
}
async function finish() {
  const r = await api("/api/runs/" + runId); const res = r.result; if (!res) { if (r.error) $("#stage").textContent = "error: " + r.error; return; }
  $("#stage").textContent = `finished: ${res.history ? res.history.length + " epochs" : ""}`;
  const box = $("#result"); box.innerHTML = "";
  html("p", {class: "verdict"}, box, res.comparison);
  html("div", {class: "muted"}, box, "Test: " + Object.entries(res.test).map(([k, v]) => `${k} ${v.toFixed(3)}`).join(" · ") +
    (res.ci ? ` (95% CI ${res.ci[0].toFixed(3)}–${res.ci[1].toFixed(3)})` : ""));
  html("h3", {}, box, STATIC ? "Most influential columns (permutation importance)" : "Most influential columns");
  Object.entries(res.top_features).slice(0, 6).forEach(([k, v]) => { const row = html("div", {class: "imp"}, box); html("span", {}, row, `${k} ${(v * 100).toFixed(1)}%`); html("div", {class: "bar", style: `width:${Math.max(2, v * 240)}px`}, row); });
  res.advice.forEach(a => html("div", {class: "msg"}, box, `${a.title}. ${a.evidence} ${a.suggestion}`));
  html("h3", {}, box, "Download");
  const links = html("p", {class: "links"}, box);
  const files = STATIC
    ? [["MODEL_CARD.md", "Model card"], ["model.py", "PyTorch model.py"], ["weights.json", "Trained weights"], ["preprocessing.json", "Preprocessing"], ["predict.py", "predict.py"], ["graph.nfproj", "Graph (.nfproj)"]]
    : [["MODEL_CARD.md", "Model card"], ["model/model.onnx", "ONNX"], ["model/model.py", "PyTorch .py"], ["graph.json", "Graph"]];
  files.forEach(([f, label]) => {
    const href = STATIC ? window.NFBrowser.fileUrl(runId, f) : `/api/runs/${runId}/files/${f}`;
    html("a", {href, download: STATIC ? f : "", class: "dl"}, links, label);
  });
  if (STATIC) {  // some embedded viewers block downloads: offer copy as well
    const copyRow = html("p", {class: "links muted"}, box, "Copy: ");
    files.forEach(([f]) => {
      const b = html("button", {class: "copy"}, copyRow, f);
      b.onclick = async () => {
        try { await navigator.clipboard.writeText(res.files[f].text); b.textContent = f + " ✓"; }
        catch (e) { b.textContent = f + " (copy blocked)"; }
      };
    });
  }
  if (STATIC) {
    const open = html("button", {}, box, "Open this model in the Studio");
    open.onclick = () => { loadGraph(res.graph); document.querySelector('.tab[data-tab="studio"]').click(); };
  }
}
function drawCharts() {
  const chart = $("#loss-chart"); chart.innerHTML = "";
  if (hist.length) {
    const all = hist.flatMap(h => [h.train_loss, h.val_loss]).filter(Number.isFinite), hi = Math.max(...all), lo = Math.min(...all);
    const line = (key, color) => { const pts = hist.map((h, i) => `${10 + i * 380 / Math.max(hist.length - 1, 1)},${150 - (h[key] - lo) / (hi - lo || 1) * 135}`).join(" "); el("polyline", {points: pts, fill: "none", stroke: color, "stroke-width": 2}, chart); };
    line("train_loss", "#6ea8ff"); line("val_loss", "#f0b429");
    el("text", {x: 12, y: 12, fill: "#8b97a8", "font-size": 7}, chart, "train (blue) · validation (amber)");
  }
  const cv = $("#heat"), ctx = cv.getContext("2d"); ctx.clearRect(0, 0, cv.width, cv.height);
  const layers = [...new Set(hist.flatMap(h => Object.entries(h.telemetry || {}).filter(([, r]) => "update_ratio" in r).map(([l]) => l)))];
  const cw = cv.width / Math.max(hist.length, 1), ch = cv.height / Math.max(layers.length, 1);
  hist.forEach((h, i) => layers.forEach((l, j) => {
    const r = h.telemetry?.[l]?.update_ratio; if (r === undefined) return;
    const t = Math.min(1, Math.max(0, (Math.log10(r + 1e-12) + 6) / 5));  // 1e-6..1e-1
    ctx.fillStyle = `hsl(${220 - t * 190},70%,${25 + t * 30}%)`; ctx.fillRect(i * cw, j * ch, cw + 1, ch + 1);
  }));
  ctx.fillStyle = "#e6ebf2"; ctx.font = "10px sans-serif"; layers.forEach((l, j) => ctx.fillText(l, 3, j * ch + 11));
}

// ---------------------------------------------------------------- runs
async function loadRuns() {
  const rows = await api("/api/runs"), tb = $("#runs-table tbody"); tb.innerHTML = "";
  rows.forEach(r => {
    const tr = html("tr", {}, tb); const td = html("td", {}, tr); html("input", {type: "checkbox", value: r.id, style: "width:auto"}, td);
    [r.id, r.name, r.status, r.ir_hash, Object.entries(r.metrics.test || {}).map(([k, v]) => `${k} ${(+v).toFixed(3)}`).join(" · ")].forEach(t => html("td", {}, tr, t));
  });
}
$("#btn-refresh").onclick = loadRuns;
$("#btn-compare").onclick = async () => {
  const ids = [...document.querySelectorAll("#runs-table input:checked")].map(i => i.value);
  if (ids.length !== 2) { $("#compare-out").textContent = "select exactly two runs"; return; }
  $("#compare-out").textContent = JSON.stringify(await api(`/api/runs/compare?a=${ids[0]}&b=${ids[1]}`), null, 2);
};

init();
