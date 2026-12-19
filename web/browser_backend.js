/* Serves the Studio's /api/* calls from the in-browser engine when the page runs without a server
 * (window.NF_STATIC, e.g. GitHub Pages). Same request/response shapes as neuroforge/server/app.py. */
(function (root) {
  "use strict";
  if (!root.NF_STATIC) return;
  const E = root.NFEngine, T = root.NFTrain;
  E.init(root.NF_DATA);
  const datasets = {}, runs = {}, research = {}, compete = {};
  let counter = 0;
  const id = () => (Date.now().toString(36) + (counter++).toString(36)).slice(-8);
  const notFound = msg => { const e = new Error(msg); e.status = 404; throw e; };
  const STORE = "neuroforge.runs.v1";
  try { Object.assign(runs, JSON.parse(localStorage.getItem(STORE) || "{}")); } catch (e) { /* storage unavailable */ }
  function persist() {
    try {
      const slim = {};
      Object.entries(runs).forEach(([k, r]) => { if (r.status !== "running") slim[k] = {...r, events: [], result: r.result && {...r.result, files: r.result.files, test_logits: undefined, test_rows: undefined}}; });
      localStorage.setItem(STORE, JSON.stringify(slim));
    } catch (e) { /* quota or disabled storage: runs stay in memory */ }
  }

  async function handle(path, body) {
    const url = new URL(path, "http://x"), p = url.pathname, q = url.searchParams;
    if (p === "/api/health") return {status: "ok", version: "2.4.0", mode: "browser", llm: "offline", features: ["compete"]};
    if (p === "/api/chat") return {offline: true};
    if (p === "/api/assistant/tools") return root.NF_DATA.assistant_tools || [];
    if (p === "/api/science/problems") return root.NF_DATA.science_problems || {};
    if (p.startsWith("/api/science")) { const e = new Error("Solving PINNs, Neural ODEs and GNNs needs PyTorch: run the Python app (neuroforge serve)."); e.status = 501; throw e; }
    if (p === "/api/compete/options") {
      const C = root.NFCompete;
      return {metrics: Object.fromEntries(C.METRICS.map(k => { const t = ["binary", "multiclass", "regression"].find(x => { try { C.getMetric(k, x); return true; } catch (e) { return false; } }); return [k, C.getMetric(k, t).dict]; })),
        models: Object.entries(C.ZOO).map(([name, z]) => ({name, label: z.label, family: z.family, available: true}))};
    }
    if (p === "/api/compete" && body) {
      const ds = datasets[body.dataset_id] || notFound("unknown dataset_id");
      const test = body.test_id ? (datasets[body.test_id] || notFound("unknown test dataset")).table : null;
      const sample = body.sample_id ? (datasets[body.sample_id] || notFound("unknown sample dataset")).table : null;
      if (!ds.table.columns.includes(body.target)) { const e = new Error(`target '${body.target}' is not a column`); e.status = 422; throw e; }
      const cid = "c" + id(), job = compete[cid] = {id: cid, status: "running", events: [], listeners: [], cancel: false, result: null, error: null};
      const push = ev => { job.events.push(ev); job.listeners.forEach(l => l(ev)); };
      setTimeout(async () => {
        try {
          job.result = await root.NFCompete.run({train: ds.table, target: body.target, test, sample, metric: body.metric || null, folds: body.folds || 5,
            models: body.models || null, practice: test ? 0 : (body.practice || 0), seed: body.seed || 0, fast: !!body.fast, onEvent: push, shouldStop: () => job.cancel});
          job.status = job.cancel ? "cancelled" : "done";
          if ((body.tune_trials || 0) > 0) push({stage: "note", message: "Optuna tuning needs the Python app; the browser used default settings."});
        } catch (err) { job.status = job.cancel ? "cancelled" : "failed"; job.error = String(err.message || err); push({stage: "error", message: job.error}); }
        push({stage: "finished", status: job.status});
      }, 0);
      return {compete_id: cid, plan: null};
    }
    let cm = p.match(/^\/api\/compete\/([^/]+)\/cancel$/);
    if (cm) { (compete[cm[1]] || notFound("unknown competition run")).cancel = true; return {status: "cancelling"}; }
    cm = p.match(/^\/api\/compete\/([^/]+)$/);
    if (cm) { const j = compete[cm[1]] || notFound("unknown competition run"); return {status: j.status, result: j.result, error: j.error, events: [], next: 0}; }
    if (p === "/api/research/sources") return root.NFResearch.sources();
    if (p === "/api/research" && body) {
      const ds = datasets[body.dataset_id] || notFound("unknown dataset_id"), rid = "r" + id();
      const job = research[rid] = {id: rid, status: "running", events: [], listeners: [], cancel: false};
      const push = ev => { job.events.push(ev); job.listeners.forEach(l => l(ev)); };
      if (body.approve_plan) push({stage: "thought", agent: "planner", text: "Plan review is a Python-app feature; the browser demo runs the plan as proposed."});
      setTimeout(async () => {
        try {
          await root.NFResearch.run({table: ds.table, name: ds.name, target: body.target, task: body.task, source: body.source,
            sources: (body.sources || ["playbook"]).filter(x => x === "playbook" || x === "openalex"), budget_s: body.budget_s || 120,
            max_rounds: body.max_rounds || 3, seed: body.seed || 0, onEvent: push, shouldStop: () => job.cancel});
          job.status = job.cancel ? "cancelled" : "done";
        } catch (err) { job.status = "failed"; push({stage: "error", message: String(err.message || err)}); }
        push({stage: "finished", status: job.status});
      }, 0);
      return {research_id: rid};
    }
    let rm = p.match(/^\/api\/research\/([^/]+)\/(cancel|approve)$/);
    if (rm) { const j = research[rm[1]] || notFound("unknown research run"); if (rm[2] === "cancel") j.cancel = true; return {status: rm[2] === "cancel" ? "cancelling" : "approved"}; }
    rm = p.match(/^\/api\/datasets\/([^/]+)\/card$/);
    if (rm) { const ds = datasets[rm[1]] || notFound("unknown dataset_id"); return root.NFResearch.analyze(ds.table, ds.name, body.target ?? null, body.task ?? null, body.source ?? null); }
    if (p === "/api/ops") return root.NF_DATA.ops;
    if (p === "/api/examples") return Object.keys(root.NF_DATA.examples).sort();
    if (p.startsWith("/api/examples/")) return root.NF_DATA.examples[decodeURIComponent(p.slice(14))] || notFound("unknown example");
    if (p.startsWith("/api/explain/")) {
      const op = E.DATA.opsByName[decodeURIComponent(p.slice(13))] || notFound("unknown op");
      return {op: op.name, summary: op.description, explanation: op.explain, category: op.category};
    }
    if (p === "/api/compile") return E.compileGraph(body.graph, body.n_rows);
    if (p === "/api/fix") { const g = E.applyFix(E.normalizeGraph(body.graph), body.fix); return {graph: g, result: E.compileGraph(g)}; }
    if (p === "/api/codegen") {
      const r = E.compileGraph(body.graph, body.n_rows);
      if (!r.ok) return {ok: false, source: null, diagnostics: r.diagnostics.filter(d => d.severity === "error").map(d => d.rendered)};
      return {ok: true, source: await E.generateSource(r.graph, r.shapes)};
    }
    if (p === "/api/export") {
      const r = E.compileGraph(body.graph);
      if (!r.ok) { const e = new Error("graph does not compile: " + r.diagnostics.filter(d => d.severity === "error").map(d => d.message).join("; ")); e.status = 422; throw e; }
      const src = await E.generateSource(r.graph, r.shapes);
      download((r.graph.name || "model") + ".py", src, "text/x-python");
      return {browser: true, files: {py: "downloaded"}, errors: {}, equivalence: {ok: null, summary: "Downloaded model.py. ONNX/.pt2/.safetensors export and the equivalence check need the Python app (neuroforge export)."}};
    }
    if (p === "/api/copilot") {
      const log = [];
      let attempts = 0;
      const g = E.ruleBasedCopilot(body.prompt || "");
      attempts++;
      const r = E.compileGraph(g, body.n_rows);
      log.push(`attempt 1: offline rule-based copilot (the Claude copilot needs the Python app with ANTHROPIC_API_KEY)`);
      return {ok: r.ok, attempts, log, diagnostics: r.diagnostics.map(d => d.rendered), graph: r.ok ? r.graph : undefined, compile: r};
    }
    if (p === "/api/datasets") {
      const table = T.parseCSV(body.text), did = id();
      datasets[did] = {table, name: body.filename};
      const target = q.get("target");
      const prof = T.profileTable(table, target && table.columns.includes(target) ? target : null);
      const roles = prof.target ? T.detectRoles(prof) : {};
      let card = null;
      try { card = root.NFResearch.analyze(table, body.filename, target && table.columns.includes(target) ? target : null); } catch (e) { /* card is optional */ }
      return {dataset_id: did, card, profile: T.publicProfile(prof), roles, health: prof.target ? T.healthCheck(prof, roles) : []};
    }
    if (p === "/api/runs" && body) {
      const ds = datasets[body.dataset_id] || notFound("unknown dataset_id"), rid = id();
      const run = runs[rid] = {id: rid, name: ds.name, status: "running", created: Date.now() / 1000, events: [], listeners: [], cancel: false, result: null, error: null};
      const push = ev => { run.events.push(ev); run.listeners.forEach(l => l(ev)); };
      setTimeout(async () => {
        try {
          const res = await T.runGuided({table: ds.table, target: body.target, epochs: body.epochs || 60, seed: body.seed || 0, lr: body.lr || null,
            graph: body.graph || null, onEvent: push, shouldStop: () => run.cancel});
          run.result = res; run.status = run.cancel ? "cancelled" : "done";
          run.name = res.graph.name; run.ir_hash = await E.contentHash(res.graph); run.metrics = {test: res.test, baseline: res.baseline};
        } catch (err) {
          run.status = "failed"; run.error = String(err.message || err);
          push({stage: "error", message: run.error});
        }
        push({stage: "finished", status: run.status});
        persist();
      }, 0);
      return {run_id: rid};
    }
    if (p === "/api/runs") return Object.values(runs).sort((a, b) => b.created - a.created).map(r => ({id: r.id, name: r.name, created: r.created, status: r.status, ir_hash: r.ir_hash || "", seed: 0, git_commit: null, metrics: r.metrics || {}}));
    if (p === "/api/runs/compare") {
      const a = runs[q.get("a")], b = runs[q.get("b")];
      if (!a || !b || !a.result || !b.result) notFound("both runs must be finished");
      const cfgDiff = {};
      new Set([...Object.keys(a.result.config), ...Object.keys(b.result.config)]).forEach(k => { if (a.result.config[k] !== b.result.config[k]) cfgDiff[k] = [a.result.config[k], b.result.config[k]]; });
      return {graph_diff: E.diffGraphs(a.result.graph, b.result.graph), config_diff: cfgDiff, metrics: {a: a.metrics, b: b.metrics},
        curves: {a: a.result.history.map(h => h.val_loss), b: b.result.history.map(h => h.val_loss)}};
    }
    let m = p.match(/^\/api\/runs\/([^/]+)\/cancel$/);
    if (m) { (runs[m[1]] || notFound("unknown run")).cancel = true; return {status: "cancelling"}; }
    m = p.match(/^\/api\/runs\/([^/]+)$/);
    if (m) { const r = runs[m[1]] || notFound("unknown run"); return {run_id: r.id, status: r.status, result: r.result, error: r.error, n_events: r.events.length}; }
    notFound("not available in the browser demo: " + p);
  }

  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], {type: type || "text/plain"}));
    a.download = name; document.body.appendChild(a); a.click(); a.remove();
  }

  root.NFBrowser = {
    handle,
    table(did) { return (datasets[did] || notFound("unknown dataset_id")).table; },
    subscribeCompete(cid, onEvent) {
      const job = compete[cid] || notFound("unknown competition run");
      job.events.forEach(onEvent);
      if (job.status === "running") job.listeners.push(onEvent);
    },
    competeFile(cid, name) {
      const f = compete[cid] && compete[cid].result && compete[cid].result.files[name];
      return f ? f : null;
    },
    subscribeResearch(rid, onEvent) {
      const job = research[rid] || notFound("unknown research run");
      job.events.forEach(onEvent);
      if (job.status === "running") job.listeners.push(onEvent);
    },
    subscribe(runId, onEvent) {  // replaces the WebSocket: replays past events, then streams new ones
      const run = runs[runId] || notFound("unknown run");
      run.events.forEach(onEvent);
      if (run.status === "running") run.listeners.push(onEvent);
    },
    fileUrl(runId, name) {
      const f = runs[runId] && runs[runId].result && runs[runId].result.files[name];
      return f ? URL.createObjectURL(new Blob([f.text], {type: f.type})) : null;
    },
    download,
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
