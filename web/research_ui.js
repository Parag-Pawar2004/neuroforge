/* Research tab: dataset -> agents (analyst, researchers, planner, experimenter, critic, ensembler) -> report. */
(function (root) {
  "use strict";
  const U = root.NFUX, {$, h, toast} = U;
  const STATIC = !!root.NF_STATIC;
  const STEPS = [["analyst", "Analyse"], ["research", "Research"], ["planner", "Plan"], ["experimenter", "Experiment"],
                 ["critic", "Reflect"], ["ensembler", "Ensemble"], ["evaluator", "Report"]];
  const ICON = {analyst: "🔎", research: "📚", planner: "🧭", experimenter: "🧪", critic: "🤔", ensembler: "🤝", evaluator: "✅"};
  const S = {ds: null, card: null, rid: null, ws: null, poll: null, results: {}, findings: [], metric: null, source: null,
             plan: null, awaiting: false, sources: null};

  // ---------------------------------------------------------------- dataset
  function sampleList() {
    const list = [];
    (root.NFSamples ? root.NFSamples.list : []).forEach(s => list.push({id: s.id, name: s.name + " (tabular)", make: s.make, target: s.target}));
    const txt = root.NF_SAMPLE_TEXT || {};
    if (txt.support_tickets) list.push({id: "support_tickets", name: "Support tickets (text classification)", make: () => txt.support_tickets, target: "category"});
    if (txt.glyphic_translation) list.push({id: "glyphic_translation", name: "Glyphic → English (translation, synthetic)", make: () => txt.glyphic_translation, target: "english"});
    return list;
  }
  async function upload(name, text, file) {
    const q = new URLSearchParams({filename: name});
    if (STATIC) return root.NFBrowser.handle("/api/datasets?" + q, {filename: name, text: text ?? await file.text()});
    const payload = text !== undefined ? new TextEncoder().encode(text) : await file.arrayBuffer();
    const r = await fetch("/api/datasets?" + q, {method: "POST", body: payload});
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }
  async function loadData(name, text, file, preferredTarget) {
    $("#rs-card").innerHTML = '<div class="skeleton">Reading the data…</div>';
    try {
      S.ds = await upload(name, text, file);
      S.ds.name = name;
      let card = S.ds.card;
      if (preferredTarget && (!card || card.target !== preferredTarget) && S.ds.profile.columns.some(c => c.name === preferredTarget))
        card = await recard({target: preferredTarget});
      if (!card) card = await recard({});
      S.card = card; renderCard();
      $("#rs-start").disabled = false;
      toast(`Loaded ${name}: ${card.n_rows.toLocaleString()} rows. The analyst thinks this is ${taskWords(card)}.`, "ok");
    } catch (e) { $("#rs-card").textContent = ""; toast("Could not read the file: " + U.friendly(e), "error"); }
  }
  async function recard(over) {
    if (STATIC) return root.NFResearch.analyze(root.NFBrowser.table(S.ds.dataset_id), S.ds.name, over.target, over.task, over.source);
    return U.request(`/api/datasets/${S.ds.dataset_id}/card`, over);
  }
  const taskWords = c => ({translation: "a translation task", text_classification: "text classification", regression: "a regression task",
                           binary: "binary classification", multiclass: "multi-class classification"}[c.task] || c.task);
  function renderCard() {
    const c = S.card, box = $("#rs-card"); box.innerHTML = "";
    const chips = h("div", {class: "chips"}, box);
    [c.modality, c.task.replace("_", " "), `${c.n_rows.toLocaleString()} rows`, ...c.tags.filter(t => t !== c.modality && t !== c.task)]
      .forEach((t, i) => h("span", {class: "chip" + (i < 2 ? " strong" : "")}, chips, t));
    h("p", {class: "muted"}, box, c.observations.length ? "" : "Nothing unusual about this data.");
    if (c.observations.length) { const ul = h("ul", {class: "obs"}, box); c.observations.forEach(o => h("li", {}, ul, o)); }
    // overrides
    const grid = h("div", {class: "overrides"}, box);
    const cols = c.columns.map(x => x.name);
    const sel = (label, id, options, value, onchange) => {
      const l = h("label", {}, grid, label); const s = h("select", {id}, l);
      options.forEach(([v, t]) => { const o = h("option", {value: v}, s, t); if (v === value) o.selected = true; });
      s.onchange = () => onchange(s.value); return s;
    };
    sel("Task", "rs-task", [["", "auto-detect"], ["binary", "binary"], ["multiclass", "multi-class"], ["regression", "regression"],
      ["text_classification", "text classification"], ["translation", "translation"]], c.task, v => override({task: v || null}));
    sel(c.task === "translation" ? "Translate into" : "Predict", "rs-target", cols.map(x => [x, x]), c.target, v => override({target: v}));
    if (c.task === "translation") sel("Translate from", "rs-source", cols.map(x => [x, x]), c.source, v => override({source: v}));
    const det = h("details", {class: "cols"}, box); h("summary", {}, det, `Columns (${c.columns.length})`);
    const t = h("table", {}, det); const hr = h("tr", {}, h("thead", {}, t)); ["column", "kind", "unique", "missing", "example"].forEach(x => h("th", {}, hr, x));
    const tb = h("tbody", {}, t);
    c.columns.forEach(col => { const tr = h("tr", {}, tb); [col.name, col.kind, col.n_unique, col.missing_pct + "%", col.example].forEach(v => h("td", {}, tr, String(v))); });
    const est = c.modality === "translation" ? 900 : c.modality === "text" ? 60 : 120;
    if (!S.budgetTouched) { $("#rs-budget").value = est; budgetLabel(); }
  }
  async function override(o) {
    const cur = {task: S.card.task, target: S.card.target, source: S.card.source, ...o};
    if (o.task !== undefined && o.task !== "translation") cur.source = null;
    if (o.task === null) { cur.task = null; }
    try { S.card = await recard(cur); renderCard(); } catch (e) { toast(U.friendly(e), "error"); renderCard(); }
  }

  // ---------------------------------------------------------------- sources
  async function loadSources() {
    let info;
    try { info = STATIC ? root.NFResearch.sources() : await U.request("/api/research/sources"); }
    catch (e) { info = {sources: ["playbook"], available: {playbook: true}, notes: {}}; }
    S.sources = info;
    const box = $("#rs-sources"); box.innerHTML = "";
    const labels = {playbook: "Curated knowledge base (offline)", arxiv: "arXiv", openalex: "OpenAlex", semantic_scholar: "Semantic Scholar", claude_web: "Claude web search"};
    info.sources.forEach(s => {
      const l = h("label", {class: "check" + (info.available[s] ? "" : " off")}, box);
      const cb = h("input", {type: "checkbox", value: s}, l);
      cb.checked = s === "playbook" || (info.available[s] && s !== "claude_web" && !STATIC) || (s === "claude_web" && info.available[s]);
      cb.disabled = !info.available[s] || s === "playbook";
      l.append(" " + (labels[s] || s));
      if (info.notes && info.notes[s]) h("span", {class: "muted small"}, l, " · " + info.notes[s]);
    });
    $("#rs-llm").disabled = !info.llm_critic;
    if (!info.llm_critic) $("#rs-llm").parentElement.title = "Needs the Python app with ANTHROPIC_API_KEY";
  }
  const budgetLabel = () => { const v = +$("#rs-budget").value; $("#rs-budget-label").textContent = v >= 120 ? `${Math.round(v / 60)} min` : `${v} s`; };

  // ---------------------------------------------------------------- run
  function resetViews() {
    S.results = {}; S.findings = []; S.plan = null; S.awaiting = false;
    ["#rs-feed", "#rs-evidence", "#rs-tech", "#rs-plan", "#rs-report", "#rs-final"].forEach(s => { $(s).innerHTML = ""; });
    $("#rs-board tbody").innerHTML = ""; $("#rs-chart").innerHTML = ""; $("#rs-ev-count").textContent = "0";
    renderPipeline({});
  }
  async function start() {
    if (!S.ds) return toast("Load a dataset first.", "warn");
    const sources = [...document.querySelectorAll("#rs-sources input:checked")].map(i => i.value);
    const body = {dataset_id: S.ds.dataset_id, target: S.card.target, task: S.card.task, source: S.card.source, sources,
                  budget_s: +$("#rs-budget").value, max_rounds: +$("#rs-rounds").value, approve_plan: $("#rs-approve").checked,
                  use_llm: $("#rs-llm").checked};
    resetViews();
    $("#rs-start").disabled = true; $("#rs-cancel").disabled = false;
    try {
      const r = await U.request("/api/research", body);
      S.rid = r.research_id;
      thought("system", `Research run ${S.rid} started with ${sources.length} source(s) and a ${$("#rs-budget-label").textContent} budget.`);
      subscribe(S.rid);
    } catch (e) { toast(U.friendly(e), "error"); done(); }
  }
  function subscribe(rid) {
    if (STATIC) { root.NFBrowser.subscribeResearch(rid, onEvent); return; }
    let next = 0, opened = false;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    try {
      const ws = S.ws = new WebSocket(`${proto}://${location.host}/ws/research/${rid}`);
      ws.onopen = () => { opened = true; };
      ws.onmessage = m => { next++; onEvent(JSON.parse(m.data)); };
      ws.onclose = () => { if (!S.finished) poll(rid, next); };
      ws.onerror = () => { if (!opened) poll(rid, next); };
    } catch (e) { poll(rid, 0); }
  }
  function poll(rid, from) {  // fallback when WebSockets are blocked (some proxies)
    if (S.poll || S.finished) return;
    let next = from;
    S.poll = setInterval(async () => {
      try {
        const r = await U.request(`/api/research/${rid}/events?since=${next}`);
        next = r.next; r.events.forEach(onEvent);
        if (["done", "failed", "cancelled"].includes(r.status) && !r.events.length) { clearInterval(S.poll); S.poll = null; }
      } catch (e) { /* transient: keep polling */ }
    }, 1000);
  }
  function done() { $("#rs-start").disabled = !S.ds; $("#rs-cancel").disabled = true; }
  async function cancel() {
    if (!S.rid) return;
    try { await U.request(`/api/research/${S.rid}/cancel`, {}); toast("Stopping after the current step…", "warn"); } catch (e) { toast(U.friendly(e), "error"); }
  }

  // ---------------------------------------------------------------- events
  const stepState = {};
  function renderPipeline(st) {
    Object.assign(stepState, st);
    const box = $("#rs-pipeline"); box.innerHTML = "";
    STEPS.forEach(([k, label], i) => {
      const s = stepState[k] || "idle";
      const el = h("div", {class: "step " + s, title: `${label}: ${s}`}, box);
      h("span", {class: "dot"}, el, s === "done" ? "✓" : s === "failed" ? "!" : String(i + 1));
      h("span", {}, el, label);
    });
    if (!st || !Object.keys(st).length) Object.keys(stepState).forEach(k => delete stepState[k]);
  }
  function thought(agent, text) {
    const feed = $("#rs-feed"), row = h("div", {class: "thought " + agent}, feed);
    h("span", {class: "who"}, row, (ICON[agent] || "•") + " " + agent);
    h("span", {}, row, text);
    feed.scrollTop = feed.scrollHeight;
  }
  function onEvent(e) {
    const st = e.stage;
    if (st === "agent") {
      const step = e.agent;
      renderPipeline({[step]: e.status === "running" || e.status === "waiting" ? "running" : e.status});
      if (step === "analyst" && e.status === "done") { S.card = e.card; thought("analyst", e.summary); }
      if (step === "planner" && e.status === "waiting") showApproval();
    } else if (st === "research") {
      renderPipeline({research: "running", analyst: "done"});
      if (e.status === "queries") thought("research", "Searching for: " + e.queries.map(q => `“${q}”`).join(", "));
      else if (e.status === "found" && e.agent !== "playbook") thought("research", `${e.agent}: ${e.count} result(s) for “${e.query}”` + (e.titles && e.titles.length ? " — e.g. " + e.titles[0] : ""));
      else if (e.status === "error" || e.status === "failed") thought("research", `${e.agent} unavailable: ${String(e.message || "").slice(0, 140)}`);
    } else if (st === "thought") {
      thought(e.agent, e.text);
      const map = {research: "research", planner: "planner", experimenter: "experimenter", critic: "critic", ensembler: "ensembler", evaluator: "evaluator"};
      if (map[e.agent]) renderPipeline({[map[e.agent]]: e.agent === "evaluator" ? "done" : "running"});
    } else if (st === "evidence") {
      renderEvidence(e.findings); renderPipeline({research: "done"});
    } else if (st === "plan" || st === "plan_approved") {
      S.plan = e.plan; S.metric = e.plan.metric;
      renderPipeline({research: "done", planner: st === "plan_approved" || !$("#rs-approve").checked ? "done" : "running"});
      renderPlan(); renderTechniques();
    } else if (st === "round") {
      renderPipeline({planner: "done", experimenter: "running", critic: e.round > 1 ? "done" : "idle"});
      thought("experimenter", `Round ${e.round}: running ${e.candidates.length} experiment(s).`);
    } else if (st === "experiment") {
      const r = S.results[e.id] = {...(S.results[e.id] || {}), ...e};
      if (e.status === "progress") r.progress = e; else if (e.status !== "running") r.final = true;
      renderBoard();
      if (e.status === "failed") thought("experimenter", `${e.label} failed: ${e.error}`);
    } else if (st === "report") {
      S.finished = true; renderPipeline({ensembler: "done", evaluator: "done", experimenter: "done", critic: "done"});
      renderReport(e.report, e.markdown); done();
      toast("Research finished. The report is ready.", "ok");
    } else if (st === "error") {
      thought("system", "Error: " + e.message); toast("Research failed: " + e.message, "error");
    } else if (st === "finished") {
      S.finished = true; done();
      if (e.status === "cancelled") thought("system", "Cancelled.");
    }
    if (e.report && e.report.research) renderEvidence(e.report.research.findings);
  }

  // ---------------------------------------------------------------- views
  function renderTechniques() {
    const box = $("#rs-tech"); box.innerHTML = "";
    const ts = (S.plan && S.plan.techniques || []).slice(0, 10), mx = Math.max(1e-9, ...ts.map(t => t.score));
    ts.forEach(t => {
      const row = h("div", {class: "tech" + (t.runnable ? "" : " off"), title: (t.runnable ? "" : "not runnable here · ") + "evidence: " + t.evidence.join(", ")}, box);
      h("span", {class: "tname"}, row, t.name);
      h("div", {class: "bar", style: `width:${Math.max(4, 160 * t.score / mx)}px`}, row);
      h("span", {class: "muted small"}, row, t.score.toFixed(1) + (t.runnable ? "" : " · advice only"));
    });
  }
  function renderEvidence(findings) {
    if (!findings) return;
    S.findings = findings;
    $("#rs-ev-count").textContent = String(findings.length);
    const box = $("#rs-evidence"); box.innerHTML = "";
    const srcs = [...new Set(findings.map(f => f.source))];
    const filt = h("div", {class: "chips"}, box);
    let active = null;
    const list = h("div", {class: "cards"}, box);
    const draw = () => {
      list.innerHTML = "";
      findings.filter(f => !active || f.source === active).slice(0, 40).forEach(f => {
        const c = h("article", {class: "ev"}, list);
        const t = h("div", {class: "ev-title"}, c);
        if (f.url) h("a", {href: f.url, target: "_blank", rel: "noopener"}, t, f.title); else t.textContent = f.title;
        h("div", {class: "muted small"}, c, [f.source, f.year, f.venue, f.citations != null ? f.citations + " citations" : null].filter(Boolean).join(" · "));
        if (f.finding) h("p", {}, c, f.finding.length > 320 ? f.finding.slice(0, 320) + "…" : f.finding);
        const ch = h("div", {class: "chips"}, c); f.techniques.slice(0, 5).forEach(x => h("span", {class: "chip"}, ch, x.replace(/_/g, " ")));
      });
    };
    [null, ...srcs].forEach(s => { const b = h("button", {class: "chip-btn" + (s === active ? " on" : "")}, filt, s ? `${s} (${findings.filter(f => f.source === s).length})` : "all");
      b.onclick = () => { active = s; [...filt.children].forEach(x => x.classList.toggle("on", x === b)); draw(); }; });
    draw();
  }
  function renderPlan(editable) {
    const p = S.plan, box = $("#rs-plan"); box.innerHTML = "";
    h("p", {class: "muted"}, box, `Metric: ${p.metric} · ensemble: ${p.ensemble_rationale}`);
    const t = h("table", {class: "plan"}, box);
    const hr = h("tr", {}, h("thead", {}, t)); (editable ? ["run?", "candidate", "why"] : ["candidate", "why"]).forEach(x => h("th", {}, hr, x));
    const tb = h("tbody", {}, t);
    p.candidates.forEach(c => {
      const tr = h("tr", {}, tb);
      if (editable) { const td = h("td", {}, tr); const cb = h("input", {type: "checkbox", value: c.id, class: "rs-keep"}, td); cb.checked = true; }
      const name = h("td", {}, tr); h("b", {}, name, c.label); if (c.baseline) h("span", {class: "chip"}, name, "baseline");
      h("td", {class: "small"}, tr, c.rationale);
    });
    if (p.recommendations && p.recommendations.length) {
      h("h3", {}, box, "Recommended, but not automatic here");
      const ul = h("ul", {}, box); p.recommendations.forEach(r => h("li", {}, ul, `${r.name}: ${r.why_not_here} (evidence: ${r.evidence.join(", ")}).`));
    }
  }
  function showApproval() {
    if (S.awaiting) return; S.awaiting = true;
    renderPlan(true);
    const box = $("#rs-plan"), row = h("div", {class: "row"}, box);
    h("button", {class: "primary", on: {click: async ev => {
      const keep = new Set([...document.querySelectorAll(".rs-keep:checked")].map(i => i.value));
      const remove = S.plan.candidates.map(c => c.id).filter(id => !keep.has(id));
      if (!keep.size) return toast("Keep at least one candidate.", "warn");
      await U.busy(ev.target, "Approving…", () => U.request(`/api/research/${S.rid}/approve`, {remove}));
      S.awaiting = false; thought("planner", `Plan approved${remove.length ? ` without ${remove.join(", ")}` : ""}.`);
    }}}, row, "Approve plan and run experiments");
    thought("planner", "Waiting for you to review the plan below.");
    $("#rs-plan-box").open = true; $("#rs-plan-box").scrollIntoView({behavior: "smooth", block: "start"});
  }
  const fmt = (v, m) => v == null ? "–" : (m === "geo_mean" || m === "chrf++" || m === "bleu") ? v.toFixed(1) : m === "rmse" ? v.toPrecision(4) : v.toFixed(3);
  function renderBoard() {
    const tb = $("#rs-board tbody"); tb.innerHTML = "";
    const rows = Object.values(S.results), m = S.metric, higher = m !== "rmse";
    const scored = rows.filter(r => r.primary != null);
    const best = scored.length ? scored.reduce((a, b) => ((higher ? b.primary > a.primary : b.primary < a.primary) ? b : a)) : null;
    rows.forEach(r => {
      const tr = h("tr", {class: (r === best ? "best " : "") + (r.status || "")}, tb);
      h("td", {}, tr, String(r.round || ""));
      const name = h("td", {}, tr, r.label || r.id); if (r.baseline) h("span", {class: "chip"}, name, "baseline");
      const st = r.status === "running" ? (r.progress ? `epoch ${r.progress.epoch + 1}` : "running…") : r.status === "progress" ? `epoch ${(r.progress || {}).epoch + 1}` : r.status;
      h("td", {class: "st"}, tr, st);
      h("td", {}, tr, fmt(r.primary, m)); h("td", {class: "muted"}, tr, fmt(r.train_primary, m));
      h("td", {class: "muted"}, tr, r.seconds != null ? r.seconds + "s" : "");
    });
    $("#rs-board thead th.metric").textContent = `val ${m || ""}`;
    // bar chart of validation scores
    const svg = $("#rs-chart"); svg.innerHTML = "";
    const NS = "http://www.w3.org/2000/svg", W = 360, rowH = 16;
    svg.setAttribute("viewBox", `0 0 ${W} ${Math.max(1, scored.length) * rowH + 4}`);
    const vals = scored.map(r => r.primary), lo = Math.min(0, ...vals), hi = Math.max(...vals, 1e-9);
    scored.forEach((r, i) => {
      const w = higher ? (r.primary - lo) / (hi - lo || 1) : (hi - r.primary) / (hi - lo || 1) + 0.05;
      const rect = document.createElementNS(NS, "rect");
      Object.entries({x: 130, y: i * rowH + 2, width: Math.max(2, w * (W - 180)), height: rowH - 5, class: r === best ? "b best" : r.baseline ? "b base" : "b"}).forEach(([k, v]) => rect.setAttribute(k, v));
      svg.appendChild(rect);
      const t = document.createElementNS(NS, "text"); t.setAttribute("x", 126); t.setAttribute("y", i * rowH + 12); t.setAttribute("text-anchor", "end");
      t.textContent = (r.label || r.id).slice(0, 22); svg.appendChild(t);
      const v = document.createElementNS(NS, "text"); v.setAttribute("x", 134 + Math.max(2, w * (W - 180))); v.setAttribute("y", i * rowH + 12);
      v.textContent = fmt(r.primary, m); svg.appendChild(v);
    });
  }
  function renderReport(rep, md) {
    const f = rep.final, m = f.metric, box = $("#rs-final"); box.innerHTML = "";
    const tiles = h("div", {class: "tiles"}, box);
    const tile = (label, v, sub, cls) => { const t = h("div", {class: "tile " + (cls || "")}, tiles); h("div", {class: "tlabel"}, t, label); h("div", {class: "tval"}, t, v); if (sub) h("div", {class: "muted small"}, t, sub); };
    tile("Final system · test " + m, fmt(f.test[m], m), f.system === "ensemble" ? "ensemble (" + rep.plan.ensemble.replace(/_/g, " ") + ")" : f.best_single.label, f.beats_baseline ? "good" : f.beats_baseline === false ? "warn" : "");
    if (f.baseline) tile("Baseline · test " + m, fmt(f.baseline.test[m], m), f.baseline.label);
    tile("Best single model · test " + m, fmt(f.best_single.test[m], m), f.best_single.label);
    tile("Time", Math.round(rep.seconds) + " s", `${rep.rounds.length} round(s), ${rep.rounds.reduce((n, r) => n + r.results.length, 0)} experiments`);
    if (f.beats_baseline === false) h("p", {class: "msg"}, box, "The final system does not beat the baseline on the test set. The report explains what was tried.");
    const actions = h("div", {class: "row"}, box);
    h("button", {on: {click: ev => U.copyText(md, ev.target)}}, actions, "Copy report (Markdown)");
    h("button", {on: {click: () => U.downloadText(`research_${S.rid}.md`, md, "text/markdown")}}, actions, "Download REPORT.md");
    h("button", {on: {click: () => U.downloadText(`research_${S.rid}.json`, JSON.stringify(rep, null, 2), "application/json")}}, actions, "Download JSON");
    if (!STATIC && rep.files) Object.entries(rep.files).forEach(([k, v]) => {
      const name = String(v).split(/[\\/]/).pop();
      if (/\.(md|json|csv)$/.test(name)) h("a", {class: "dl", href: `/api/research/${S.rid}/files/${name}`, download: name}, actions, name);
    });
    if (STATIC && rep.command) { h("p", {class: "muted"}, box, "Run the full plan with the Python app:"); const pre = h("pre", {}, box, rep.command);
      h("button", {class: "copy", on: {click: ev => U.copyText(rep.command, ev.target)}}, box, "Copy command"); void pre; }
    $("#rs-report").innerHTML = U.markdown(md);
    $("#rs-report-box").open = true;
  }

  // ---------------------------------------------------------------- wiring
  function init() {
    if (!$("#tab-research")) return;
    const sel = $("#rs-sample"), samples = sampleList();
    samples.forEach(s => h("option", {value: s.id}, sel, s.name));
    sel.onchange = () => { const s = samples.find(x => x.id === sel.value); if (s) loadData(s.id + ".csv", s.make(), null, s.target); };
    $("#rs-browse").onclick = () => $("#rs-file").click();
    $("#rs-file").onchange = ev => { const f = ev.target.files[0]; if (f) loadData(f.name, undefined, f); };
    U.dropZone($("#rs-drop"), f => loadData(f.name, undefined, f));
    $("#rs-budget").oninput = () => { S.budgetTouched = true; budgetLabel(); };
    budgetLabel();
    $("#rs-start").onclick = start; $("#rs-cancel").onclick = cancel;
    renderPipeline({});
    loadSources();
  }
  root.NFResearchUI = {init, onEvent, state: S};
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})(typeof globalThis !== "undefined" ? globalThis : this);
