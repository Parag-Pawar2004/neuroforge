/* NeuroForge in-browser Guided mode: CSV -> profile -> health check -> leakage guards -> baseline ->
 * recommended MLP -> LR finder -> training with telemetry -> Advisor -> test metrics -> explanations -> files.
 *
 * A JavaScript port of guided.py for the zero-install demo. Differences from the Python app (stated in the UI):
 * the baseline is a linear model (logistic / linear regression) instead of gradient boosting; feature importance
 * is permutation importance instead of Integrated Gradients; training runs MLP graphs only (Dense, activations,
 * Dropout, LayerNorm, Add, Multiply, Concat). The trained weights load into the generated PyTorch model.py.
 */
(function (root) {
  "use strict";
  const E = root.NFEngine || (typeof require !== "undefined" ? require("./engine.js") : null);

  // ------------------------------------------------------------------ RNG
  function rng(seed) {
    let a = (seed >>> 0) + 0x9e3779b9;
    return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function shuffle(arr, r) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; }
  const range = n => Array.from({length: n}, (_, i) => i);
  const sleep = () => new Promise(r => setTimeout(r, 0));
  const fmtInt = n => n.toLocaleString("en-US");
  const pct0 = x => `${Math.round(x * 100)}%`;
  const pct1 = x => `${(x * 100).toFixed(1)}%`;

  // ------------------------------------------------------------------ CSV
  const NULLS = new Set(["", "NA", "N/A", "null", "NaN"]);
  function parseCSV(text) {
    const rows = [];
    let row = [], field = "", q = false, i = 0;
    const sep = text.slice(0, text.indexOf("\n") >>> 0).includes("\t") && !text.slice(0, text.indexOf("\n") >>> 0).includes(",") ? "\t" : ",";
    while (i < text.length) {
      const c = text[i];
      if (q) {
        if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else q = false; }
        else field += c;
      } else if (c === '"') q = true;
      else if (c === sep) { row.push(field); field = ""; }
      else if (c === "\n" || c === "\r") {
        if (c === "\r" && text[i + 1] === "\n") i++;
        row.push(field); field = "";
        if (row.length > 1 || row[0] !== "") rows.push(row);
        row = [];
      } else field += c;
      i++;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    if (!rows.length) throw new Error("the file is empty");
    const columns = rows[0].map(c => c.trim());
    const data = rows.slice(1).map(r => columns.map((_, j) => (r[j] === undefined || NULLS.has(r[j].trim()) ? null : r[j].trim())));
    const cols = {};
    columns.forEach((c, j) => cols[c] = data.map(r => r[j]));
    return {columns, n: data.length, cols};
  }

  // ------------------------------------------------------------------ profiling + roles (mirror profile.py / roles.py)
  const DATE_RE = /^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$/;
  function columnType(vals) {
    const nn = vals.filter(v => v !== null);
    if (!nn.length) return "String";
    if (nn.every(v => /^(true|false)$/i.test(v))) return "Boolean";
    if (nn.every(v => v !== "" && Number.isFinite(Number(v)))) return nn.every(v => /^[+-]?\d+$/.test(v)) ? "Int64" : "Float64";
    if (nn.every(v => DATE_RE.test(v) && !Number.isNaN(Date.parse(v)))) return "Date";
    return "String";
  }
  function typedValues(vals, dtype) {
    if (dtype === "Int64" || dtype === "Float64") return vals.map(v => (v === null ? null : Number(v)));
    if (dtype === "Boolean") return vals.map(v => (v === null ? null : /^true$/i.test(v)));
    if (dtype === "Date") return vals.map(v => (v === null ? null : Date.parse(v)));
    return vals;
  }
  const nUnique = vals => new Set(vals.map(v => (v === null ? "\u0000null" : String(v)))).size;

  function detectTask(vals, dtype) {
    const nn = vals.filter(v => v !== null), u = new Set(nn.map(String)).size;
    if (dtype === "Int64" || dtype === "Float64") {
      const integral = dtype === "Int64" || nn.every(v => v === Math.round(v));
      if (integral && u <= 10 && u / Math.max(nn.length, 1) < 0.05) return u === 2 ? "binary" : "multiclass";
      return "regression";
    }
    return u === 2 ? "binary" : "multiclass";
  }

  function profileTable(table, target) {
    const columns = table.columns.map(name => {
      const raw = table.cols[name], dtype = columnType(raw), vals = typedValues(raw, dtype);
      const nn = vals.filter(v => v !== null);
      let kind = {Boolean: "boolean", Date: "datetime", Int64: "numeric", Float64: "numeric"}[dtype] || "categorical";
      if (dtype === "String" && nn.length && new Set(nn).size > 0.5 * nn.length && nn.reduce((a, v) => a + v.length, 0) / nn.length > 30) kind = "text";
      let stats = {};
      if (kind === "numeric" && nn.length) {
        const mean = nn.reduce((a, b) => a + b, 0) / nn.length;
        const std = nn.length > 1 ? Math.sqrt(nn.reduce((a, b) => a + (b - mean) ** 2, 0) / (nn.length - 1)) : 0;
        stats = {mean, std, min: Math.min(...nn), max: Math.max(...nn)};
      } else if (kind === "categorical" || kind === "boolean") {
        const counts = {}; nn.forEach(v => counts[v] = (counts[v] || 0) + 1);
        stats = {top: Object.fromEntries(Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 5))};
      }
      return {name, dtype, kind, missing_pct: +(100 * (vals.length - nn.length) / Math.max(vals.length, 1)).toFixed(2), n_unique: nUnique(vals), stats, _vals: vals};
    });
    const keys = range(table.n).map(i => table.columns.map(c => table.cols[c][i]).join("\u0001"));
    const prof = {n_rows: table.n, n_cols: table.columns.length, columns, duplicate_rows: table.n - new Set(keys).size, target: null, task: null, class_balance: {}, fingerprint: fingerprint(table)};
    if (target !== null && target !== undefined) {
      const col = columns.find(c => c.name === target);
      if (!col) throw new Error(`target column '${target}' not in dataset`);
      prof.target = target;
      prof.task = detectTask(col._vals, col.dtype);
      if (prof.task !== "regression") {
        const counts = {}; col._vals.filter(v => v !== null).forEach(v => counts[String(v)] = (counts[String(v)] || 0) + 1);
        const total = Object.values(counts).reduce((a, b) => a + b, 0);
        prof.class_balance = Object.fromEntries(Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, +(v / total).toFixed(4)]));
      }
    }
    return prof;
  }
  function fingerprint(table) {
    let h = 2166136261;
    const s = table.columns.join(",") + "|" + table.n + "|" + range(Math.min(200, table.n)).map(i => table.columns.map(c => table.cols[c][i]).join(",")).join("\n");
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619) >>> 0;
    return h.toString(16).padStart(8, "0") + (table.n >>> 0).toString(16).padStart(8, "0");
  }
  const publicProfile = p => ({...p, columns: p.columns.map(({_vals, ...c}) => c)});

  function looksLikeId(name) { const l = name.toLowerCase(); return l === "id" || l.endsWith("_id") || l.startsWith("id_") || l.endsWith("id"); }

  function detectRoles(prof, overrides = {}) {
    const out = {}, n = prof.n_rows;
    prof.columns.forEach(c => {
      const R = (role, reason) => out[c.name] = {name: c.name, role, reason};
      if (c.name in overrides) return R(overrides[c.name], "set by you");
      if (c.name === prof.target) return R("target", "this is what the model predicts");
      if (c.n_unique <= 1) return R("constant", "has a single value, so it carries no information");
      if (c.kind === "datetime") return R("date", "date column: used for time-based splitting, not as a feature");
      if (c.kind === "text") return R("text", "free text: not used by tabular models in this version");
      if ((c.kind === "categorical" || c.kind === "numeric") && n > 20 && c.n_unique >= 0.98 * (n - Math.round(n * c.missing_pct / 100)) && (c.kind === "categorical" || looksLikeId(c.name))) {
        return R("id", `looks like an ID (unique in almost every row), so excluding '${c.name}'`);
      }
      if (c.kind === "numeric") return R("numeric", "numeric feature");
      if (c.kind === "boolean") return R("boolean", "yes/no feature");
      if (c.n_unique > 50) return R("categorical", `${c.n_unique} categories: rare values are grouped together`);
      return R("categorical", "category feature (one-hot encoded)");
    });
    return out;
  }

  function healthCheck(prof, roles) {
    const msgs = [];
    Object.values(roles).forEach(r => {
      if (["id", "constant", "text"].includes(r.role)) msgs.push(`Column '${r.name}': ${r.reason}.`);
      if (r.role === "date") msgs.push(`Column '${r.name}' is a date: we will split by time (train on the past, test on the future).`);
    });
    prof.columns.forEach(c => {
      if (c.missing_pct >= 20 && !["id", "constant"].includes((roles[c.name] || {}).role)) msgs.push(`Column '${c.name}' is ${Math.round(c.missing_pct)}% empty; missing values are filled with the median/most common value.`);
    });
    const bal = Object.values(prof.class_balance);
    if (bal.length && Math.min(...bal) < 0.1) msgs.push(`Only ${pct0(Math.min(...bal))} of rows belong to the rarest class; we will use class weights and judge by ROC-AUC as well as accuracy.`);
    if (prof.duplicate_rows) msgs.push(`${prof.duplicate_rows} duplicate rows found; check they are not copied between train and test.`);
    if (prof.n_rows < 1000) msgs.push(`Only ${fmtInt(prof.n_rows)} rows: a simple model (or the baseline) may be best; expect noisy results.`);
    return msgs;
  }

  // ------------------------------------------------------------------ split + preprocessing (fit on train only)
  function makeSplit(n, y, classification, seed, timeOrder) {
    if (timeOrder) {
      const order = range(n).sort((a, b) => timeOrder[a] - timeOrder[b] || a - b);
      const nt = Math.round(n * 0.15), nv = Math.round(n * 0.15);
      return {train: order.slice(0, n - nv - nt), val: order.slice(n - nv - nt, n - nt), test: order.slice(n - nt), method: "time"};
    }
    const r = rng(seed);
    const groups = {};
    if (classification) range(n).forEach(i => (groups[y[i]] = groups[y[i]] || []).push(i));
    const strat = classification && Object.values(groups).every(g => g.length >= 3);
    const parts = strat ? Object.keys(groups).sort().map(k => groups[k]) : [range(n)];
    const train = [], val = [], test = [];
    parts.forEach(idx => {
      shuffle(idx, r);
      const nt = Math.max(strat ? 1 : 0, Math.round(idx.length * 0.15)), nv = Math.max(strat ? 1 : 0, Math.round(idx.length * 0.15));
      test.push(...idx.slice(0, nt)); val.push(...idx.slice(nt, nt + nv)); train.push(...idx.slice(nt + nv));
    });
    const s = a => a.sort((p, q) => p - q);
    return {train: s(train), val: s(val), test: s(test), method: strat ? "stratified" : "random"};
  }

  function median(a) { const s = a.slice().sort((x, y) => x - y), m = s.length >> 1; return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : 0; }

  function fitPreprocessor(cols, idx, roles) {
    const numeric = [], categorical = [], boolean = [];
    Object.values(roles).forEach(r => { if (r.role === "numeric") numeric.push(r.name); else if (r.role === "categorical") categorical.push(r.name); else if (r.role === "boolean") boolean.push(r.name); });
    const prep = {numeric: {}, boolean: {}, categorical: {}, order: {numeric, boolean, categorical}, feature_names: []};
    numeric.forEach(c => {
      const v = idx.map(i => cols[c][i]).filter(x => x !== null);
      const med = median(v), filled = idx.map(i => (cols[c][i] === null ? med : cols[c][i]));
      const mean = filled.reduce((a, b) => a + b, 0) / Math.max(filled.length, 1);
      const std = Math.sqrt(filled.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(filled.length, 1)) || 1;
      prep.numeric[c] = {median: med, mean, std, min: v.length ? Math.min(...v) : 0, max: v.length ? Math.max(...v) : 0};
      prep.feature_names.push(c);
    });
    boolean.forEach(c => {
      const v = idx.map(i => cols[c][i]).filter(x => x !== null), t = v.filter(Boolean).length;
      prep.boolean[c] = {fill: t >= v.length - t ? 1 : 0};
      prep.feature_names.push(c);
    });
    categorical.forEach(c => {
      const counts = {};
      idx.forEach(i => { const v = cols[c][i] === null ? "__missing__" : String(cols[c][i]); counts[v] = (counts[v] || 0) + 1; });
      const minCount = 0.01 * idx.length;
      let frequent = Object.keys(counts).filter(k => counts[k] >= minCount).sort((a, b) => counts[b] - counts[a] || (a < b ? -1 : 1));
      const hasRare = () => Object.keys(counts).length > frequent.length;
      if (frequent.length > 20 || (frequent.length === 20 && hasRare())) frequent = frequent.slice(0, 19);
      frequent.sort();
      const infrequent = hasRare();
      prep.categorical[c] = {categories: frequent, infrequent};
      frequent.forEach(k => prep.feature_names.push(`${c}_${k}`));
      if (infrequent) prep.feature_names.push(`${c}_infrequent_sklearn`);
    });
    return prep;
  }

  function transform(prep, cols, idx) {
    const F = prep.feature_names.length, X = new Float32Array(idx.length * F);
    idx.forEach((i, r) => {
      let j = r * F;
      prep.order.numeric.forEach(c => { const p = prep.numeric[c], v = cols[c][i]; X[j++] = ((v === null ? p.median : v) - p.mean) / p.std; });
      prep.order.boolean.forEach(c => { const v = cols[c][i]; X[j++] = v === null ? prep.boolean[c].fill : v ? 1 : 0; });
      prep.order.categorical.forEach(c => {
        const p = prep.categorical[c], v = cols[c][i] === null ? "__missing__" : String(cols[c][i]), k = p.categories.indexOf(v);
        if (k >= 0) X[j + k] = 1; else if (p.infrequent) X[j + p.categories.length] = 1;
        j += p.categories.length + (p.infrequent ? 1 : 0);
      });
    });
    return X;
  }
  const sourceColumn = (prep, feat) => prep.order.categorical.find(c => feat.startsWith(c + "_")) || feat;

  // ------------------------------------------------------------------ leakage guards (binned single-feature model ~ depth-4 tree)
  function detectTargetLeaks(cols, feats, tr, va, y, task) {
    const out = [];
    for (const c of feats) {
      const enc = {}, code = v => (v === null ? -1 : typeof v === "number" ? v : (enc[v] = enc[v] ?? Object.keys(enc).length));
      const a = tr.map(i => code(cols[c][i])), b = va.map(i => code(cols[c][i]));
      const uniq = [...new Set(a)].sort((p, q) => p - q);
      if (uniq.length < 2) continue;
      const edges = uniq.length <= 16 ? uniq : range(15).map(k => uniq[Math.floor((k + 1) * uniq.length / 16)]);
      const bin = v => { let lo = 0; while (lo < edges.length && v >= edges[lo]) lo++; return lo; };
      const groups = {};
      a.forEach((v, k) => (groups[bin(v)] = groups[bin(v)] || []).push(y.train[k]));
      let score, metric;
      if (task === "regression") {
        const mean = arr => arr.reduce((p, q) => p + q, 0) / arr.length, gm = mean(y.train);
        const pred = {}; Object.entries(groups).forEach(([k, g]) => pred[k] = g.length >= 5 ? mean(g) : gm);
        score = r2(y.val, b.map(v => pred[bin(v)] ?? gm)); metric = "R²";
      } else {
        const mode = arr => { const cnt = {}; arr.forEach(v => cnt[v] = (cnt[v] || 0) + 1); return +Object.entries(cnt).sort((p, q) => q[1] - p[1])[0][0]; };
        const gm = mode(y.train), pred = {};
        Object.entries(groups).forEach(([k, g]) => pred[k] = g.length >= 5 ? mode(g) : gm);
        score = balancedAccuracy(y.val, b.map(v => pred[bin(v)] ?? gm)); metric = "balanced accuracy";
      }
      if (score >= 0.97) out.push({column: c, score, metric, message: `Column '${c}' alone predicts the target with ${metric} ${pct1(score)}. That is suspiciously good: it may reveal the answer (a leak). If it would not be known at prediction time, exclude it.`});
    }
    return out.sort((p, q) => q.score - p.score);
  }

  // ------------------------------------------------------------------ metrics
  function r2(y, p) {
    const m = y.reduce((a, b) => a + b, 0) / y.length;
    const res = y.reduce((a, v, i) => a + (v - p[i]) ** 2, 0), tot = y.reduce((a, v) => a + (v - m) ** 2, 0);
    return tot === 0 ? 0 : 1 - res / tot;
  }
  function balancedAccuracy(y, p) {
    const cls = [...new Set(y)], recalls = cls.map(c => { const idx = y.map((v, i) => (v === c ? i : -1)).filter(i => i >= 0); return idx.filter(i => p[i] === c).length / idx.length; });
    return recalls.reduce((a, b) => a + b, 0) / recalls.length;
  }
  function aucBinary(y, s) {
    const idx = range(y.length).sort((a, b) => s[a] - s[b]), ranks = new Float64Array(y.length);
    for (let i = 0; i < idx.length;) { let j = i; while (j + 1 < idx.length && s[idx[j + 1]] === s[idx[i]]) j++; for (let k = i; k <= j; k++) ranks[idx[k]] = (i + j) / 2 + 1; i = j + 1; }
    const pos = y.filter(v => v === 1).length, neg = y.length - pos;
    if (!pos || !neg) return null;
    let sum = 0; y.forEach((v, i) => { if (v === 1) sum += ranks[i]; });
    return (sum - pos * (pos + 1) / 2) / (pos * neg);
  }
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  function toProbs(task, logits, K) {
    const n = logits.length / K, P = [];
    for (let i = 0; i < n; i++) {
      if (task === "binary") { const p = sigmoid(logits[i]); P.push([1 - p, p]); }
      else { const row = Array.from(logits.subarray(i * K, (i + 1) * K)), m = Math.max(...row), e = row.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); P.push(e.map(v => v / s)); }
    }
    return P;
  }
  const argmax = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);
  function score(task, y, logits, K) {
    if (task === "regression") return {r2: r2(y, Array.from(logits))};
    const P = toProbs(task, logits, K), pred = P.map(argmax);
    const out = {accuracy: pred.filter((p, i) => p === y[i]).length / y.length};
    if (task === "binary") { const a = aucBinary(y, P.map(p => p[1])); if (a !== null) out.roc_auc = a; }
    else {
      const aucs = range(P[0].length).map(c => aucBinary(y.map(v => (v === c ? 1 : 0)), P.map(p => p[c])));
      if (aucs.every(a => a !== null)) out.roc_auc = aucs.reduce((a, b) => a + b, 0) / aucs.length;
    }
    return out;
  }
  const metricName = task => (task === "regression" ? "r2" : "accuracy");

  // ------------------------------------------------------------------ network: graph executor with backprop (2-D tensors)
  const TRAINABLE = new Set(["Input", "Dense", "ReLU", "LeakyReLU", "GELU", "SiLU", "Mish", "Tanh", "Sigmoid", "Dropout", "LayerNorm", "Add", "Multiply", "Concat", "Identity"]);
  const ACTS = new Set(["ReLU", "LeakyReLU", "GELU", "SiLU", "Mish", "Tanh", "Sigmoid"]);
  function erf(x) {  // Abramowitz-Stegun 7.1.26, |err| < 1.5e-7
    const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
  }
  const softplus = x => (x > 20 ? x : Math.log1p(Math.exp(x)));

  class Network {
    constructor(compiled, seed) {
      this.g = compiled.graph; this.shapes = compiled.shapes;
      const unsupported = this.g.nodes.filter(n => !TRAINABLE.has(n.op) || this.shapes[n.id].length !== 2);
      if (unsupported.length) throw new Error(`the browser trainer supports flat (tabular) MLP graphs only; unsupported: ${unsupported.map(n => `${n.id} (${n.op})`).join(", ")}. Use the Python app for these.`);
      this.order = E.topoOrder(this.g);
      this.nodes = E.nodeMap(this.g);
      this.srcs = {}; this.order.forEach(id => this.srcs[id] = E.incoming(this.g, id).map(e => e.src.node));
      this.params = {}; this.p = {};
      const r = rng(seed);
      const U = (n, b) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = (r() * 2 - 1) * b; return a; };
      this.order.forEach(id => {
        const n = this.nodes[id];
        this.p[id] = E.parseParams(E.DATA.opsByName[n.op], n.params).params;
        if (n.op === "Dense") {
          const fin = this.shapes[this.srcs[id][0]][1], fout = this.p[id].out_features, b = 1 / Math.sqrt(fin);
          this.params[id] = {weight: U(fout * fin, b), fin, fout};
          if (this.p[id].bias) this.params[id].bias = U(fout, b);
        } else if (n.op === "LayerNorm") {
          const d = this.shapes[id][1];
          this.params[id] = {weight: new Float32Array(d).fill(1), bias: new Float32Array(d)};
        }
      });
      this.rand = rng(seed + 1);
    }
    width(id) { return this.shapes[id][1]; }
    tensors() { const out = []; Object.entries(this.params).forEach(([id, p]) => ["weight", "bias"].forEach(k => p[k] && out.push([id, k, p[k]]))); return out; }
    stateDict() {
      const sd = {};
      Object.entries(this.params).forEach(([id, p]) => {
        if (p.fin !== undefined) sd[`${id}.weight`] = range(p.fout).map(o => Array.from(p.weight.subarray(o * p.fin, (o + 1) * p.fin)));
        else sd[`${id}.weight`] = Array.from(p.weight);
        if (p.bias) sd[`${id}.bias`] = Array.from(p.bias);
      });
      return sd;
    }
    snapshot() { return this.tensors().map(t => t[2].slice()); }
    restore(s) { this.tensors().forEach((t, i) => t[2].set(s[i])); }

    forward(X, B, train) {
      const env = {}, cache = {};
      this.env = env; this.cache = cache; this.B = B;
      for (const id of this.order) {
        const n = this.nodes[id], ins = this.srcs[id].map(s => env[s]), w = this.width(id);
        let y;
        switch (n.op) {
          case "Input": y = X; break;
          case "Identity": y = ins[0]; break;
          case "Dense": {
            const p = this.params[id], x = ins[0], fin = p.fin, fout = p.fout;
            y = new Float32Array(B * fout);
            for (let i = 0; i < B; i++) for (let o = 0; o < fout; o++) {
              let s = p.bias ? p.bias[o] : 0; const wo = o * fin, xi = i * fin;
              for (let k = 0; k < fin; k++) s += x[xi + k] * p.weight[wo + k];
              y[i * fout + o] = s;
            }
            break;
          }
          case "Dropout": {
            const q = this.p[id].p, x = ins[0];
            if (!train || q === 0) { y = x; break; }
            const m = new Float32Array(x.length), sc = 1 / (1 - q);
            y = new Float32Array(x.length);
            for (let i = 0; i < x.length; i++) { m[i] = this.rand() >= q ? sc : 0; y[i] = x[i] * m[i]; }
            cache[id] = m; break;
          }
          case "LayerNorm": {
            const x = ins[0], p = this.params[id], xhat = new Float32Array(x.length), rstd = new Float32Array(B);
            y = new Float32Array(x.length);
            for (let i = 0; i < B; i++) {
              let m = 0; for (let k = 0; k < w; k++) m += x[i * w + k]; m /= w;
              let v = 0; for (let k = 0; k < w; k++) v += (x[i * w + k] - m) ** 2; v /= w;
              const rs = 1 / Math.sqrt(v + 1e-5); rstd[i] = rs;
              for (let k = 0; k < w; k++) { const h = (x[i * w + k] - m) * rs; xhat[i * w + k] = h; y[i * w + k] = h * p.weight[k] + p.bias[k]; }
            }
            cache[id] = {xhat, rstd}; break;
          }
          case "Add": y = ins[0].slice(); ins.slice(1).forEach(x => { for (let i = 0; i < y.length; i++) y[i] += x[i]; }); break;
          case "Multiply": y = ins[0].slice(); ins.slice(1).forEach(x => { for (let i = 0; i < y.length; i++) y[i] *= x[i]; }); break;
          case "Concat": {
            y = new Float32Array(B * w); let off = 0;
            this.srcs[id].forEach((s, j) => { const ws = this.width(s), x = ins[j]; for (let i = 0; i < B; i++) for (let k = 0; k < ws; k++) y[i * w + off + k] = x[i * ws + k]; off += ws; });
            break;
          }
          default: {  // activations
            const x = ins[0]; y = new Float32Array(x.length);
            const slope = n.op === "LeakyReLU" ? this.p[id].negative_slope : 0;
            for (let i = 0; i < x.length; i++) {
              const v = x[i];
              switch (n.op) {
                case "ReLU": y[i] = v > 0 ? v : 0; break;
                case "LeakyReLU": y[i] = v > 0 ? v : slope * v; break;
                case "GELU": y[i] = 0.5 * v * (1 + erf(v / Math.SQRT2)); break;
                case "SiLU": y[i] = v * sigmoid(v); break;
                case "Mish": y[i] = v * Math.tanh(softplus(v)); break;
                case "Tanh": y[i] = Math.tanh(v); break;
                case "Sigmoid": y[i] = sigmoid(v); break;
              }
            }
          }
        }
        env[id] = y;
      }
      return env[this.g.outputs[0]];
    }

    backward(dOut) {
      const B = this.B, env = this.env, grads = {[this.g.outputs[0]]: dOut};
      this.grads = {};
      const acc = (id, g) => { if (!grads[id]) grads[id] = g; else { const t = grads[id]; for (let i = 0; i < t.length; i++) t[i] += g[i]; } };
      for (let oi = this.order.length - 1; oi >= 0; oi--) {
        const id = this.order[oi], dy = grads[id], n = this.nodes[id], srcs = this.srcs[id];
        if (!dy || n.op === "Input") continue;
        const x = srcs.length ? env[srcs[0]] : null, w = this.width(id);
        switch (n.op) {
          case "Identity": acc(srcs[0], dy.slice()); break;
          case "Dense": {
            const p = this.params[id], fin = p.fin, fout = p.fout, dW = new Float32Array(p.weight.length), dx = new Float32Array(B * fin);
            const db = p.bias ? new Float32Array(fout) : null;
            for (let i = 0; i < B; i++) for (let o = 0; o < fout; o++) {
              const g = dy[i * fout + o]; if (g === 0) continue;
              if (db) db[o] += g;
              const wo = o * fin, xi = i * fin;
              for (let k = 0; k < fin; k++) { dW[wo + k] += g * x[xi + k]; dx[xi + k] += g * p.weight[wo + k]; }
            }
            this.grads[id] = {weight: dW, bias: db};
            acc(srcs[0], dx); break;
          }
          case "Dropout": { const m = this.cache[id]; if (!m) { acc(srcs[0], dy.slice()); break; } const dx = new Float32Array(dy.length); for (let i = 0; i < dy.length; i++) dx[i] = dy[i] * m[i]; acc(srcs[0], dx); break; }
          case "LayerNorm": {
            const p = this.params[id], {xhat, rstd} = this.cache[id], dx = new Float32Array(dy.length), dg = new Float32Array(w), dbeta = new Float32Array(w);
            for (let i = 0; i < B; i++) {
              let s1 = 0, s2 = 0;
              for (let k = 0; k < w; k++) { const j = i * w + k, dh = dy[j] * p.weight[k]; dg[k] += dy[j] * xhat[j]; dbeta[k] += dy[j]; s1 += dh; s2 += dh * xhat[j]; }
              for (let k = 0; k < w; k++) { const j = i * w + k, dh = dy[j] * p.weight[k]; dx[j] = rstd[i] * (dh - s1 / w - xhat[j] * s2 / w); }
            }
            this.grads[id] = {weight: dg, bias: dbeta};
            acc(srcs[0], dx); break;
          }
          case "Add": srcs.forEach(s => acc(s, dy.slice())); break;
          case "Multiply": srcs.forEach((s, j) => { const dx = dy.slice(); srcs.forEach((o, k) => { if (k !== j) { const v = env[o]; for (let i = 0; i < dx.length; i++) dx[i] *= v[i]; } }); acc(s, dx); }); break;
          case "Concat": {
            let off = 0;
            srcs.forEach(s => { const ws = this.width(s), dx = new Float32Array(B * ws); for (let i = 0; i < B; i++) for (let k = 0; k < ws; k++) dx[i * ws + k] = dy[i * w + off + k]; acc(s, dx); off += ws; });
            break;
          }
          default: {
            const y = env[id], dx = new Float32Array(dy.length), slope = n.op === "LeakyReLU" ? this.p[id].negative_slope : 0;
            for (let i = 0; i < dy.length; i++) {
              const v = x[i]; let d;
              switch (n.op) {
                case "ReLU": d = v > 0 ? 1 : 0; break;
                case "LeakyReLU": d = v > 0 ? 1 : slope; break;
                case "GELU": d = 0.5 * (1 + erf(v / Math.SQRT2)) + v * Math.exp(-0.5 * v * v) / Math.sqrt(2 * Math.PI); break;
                case "SiLU": { const s = sigmoid(v); d = s * (1 + v * (1 - s)); break; }
                case "Mish": { const sp = softplus(v), t = Math.tanh(sp); d = t + v * (1 - t * t) * sigmoid(v); break; }
                case "Tanh": d = 1 - y[i] * y[i]; break;
                case "Sigmoid": d = y[i] * (1 - y[i]); break;
              }
              dx[i] = dy[i] * d;
            }
            acc(srcs[0], dx);
          }
        }
      }
    }

    predict(X, n) {
      const F = this.width(this.g.inputs[0]), K = this.width(this.g.outputs[0]), out = new Float32Array(n * K);
      for (let i = 0; i < n; i += 1024) { const b = Math.min(1024, n - i); out.set(this.forward(X.subarray(i * F, (i + b) * F), b, false), i * K); }
      return out;
    }
  }

  // ------------------------------------------------------------------ loss / optimizer / trainer (mirror engine/trainer.py)
  function makeLoss(task, yTrain, K) {
    if (task === "regression") {
      return (z, y) => { let L = 0; const d = new Float32Array(z.length); for (let i = 0; i < z.length; i++) { const e = z[i] - y[i]; L += e * e; d[i] = 2 * e / z.length; } return [L / z.length, d]; };
    }
    if (task === "binary") {
      const pos = yTrain.filter(v => v === 1).length, neg = yTrain.length - pos, pw = pos > 0 && neg / Math.max(pos, 1) > 1.5 ? neg / pos : 1;
      return (z, y) => {
        let L = 0; const d = new Float32Array(z.length);
        for (let i = 0; i < z.length; i++) { const t = y[i], s = sigmoid(z[i]); L += pw * t * softplus(-z[i]) + (1 - t) * softplus(z[i]); d[i] = (pw * t * (s - 1) + (1 - t) * s) / z.length; }
        return [L / z.length, d];
      };
    }
    const counts = new Array(K).fill(0); yTrain.forEach(v => counts[v]++);
    const cl = counts.map(c => Math.max(c, 1)), weighted = Math.max(...cl) / Math.min(...cl) > 1.5;
    const wt = cl.map(c => (weighted ? yTrain.length / (K * c) : 1));
    return (z, y) => {
      const B = y.length, d = new Float32Array(z.length); let L = 0, W = 0;
      for (let i = 0; i < B; i++) {
        let m = -Infinity; for (let k = 0; k < K; k++) m = Math.max(m, z[i * K + k]);
        let s = 0; for (let k = 0; k < K; k++) s += Math.exp(z[i * K + k] - m);
        const w = wt[y[i]]; W += w; L += w * (Math.log(s) + m - z[i * K + y[i]]);
        for (let k = 0; k < K; k++) d[i * K + k] = w * (Math.exp(z[i * K + k] - m) / s - (k === y[i] ? 1 : 0));
      }
      for (let i = 0; i < d.length; i++) d[i] /= W;
      return [L / W, d];
    };
  }

  class AdamW {
    constructor(net, lr, wd) { this.net = net; this.lr = lr; this.wd = wd; this.t = 0; this.m = net.tensors().map(t => new Float32Array(t[2].length)); this.v = net.tensors().map(t => new Float32Array(t[2].length)); }
    step(clip) {
      const ts = this.net.tensors(), gs = ts.map(([id, k]) => this.net.grads[id] && this.net.grads[id][k]);
      let norm = 0; gs.forEach(g => { if (g) for (let i = 0; i < g.length; i++) norm += g[i] * g[i]; });
      norm = Math.sqrt(norm);
      const sc = clip && norm > clip ? clip / (norm + 1e-6) : 1;
      this.t++;
      const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
      ts.forEach(([, , p], j) => {
        const g = gs[j]; if (!g) return;
        const m = this.m[j], v = this.v[j];
        for (let i = 0; i < p.length; i++) {
          const gi = g[i] * sc;
          p[i] *= 1 - this.lr * this.wd;
          m[i] = b1 * m[i] + (1 - b1) * gi; v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          p[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
        }
      });
      return norm;
    }
  }

  function batchOf(X, y, idx, F, K, task) {
    const xb = new Float32Array(idx.length * F), yb = task === "regression" ? new Float32Array(idx.length) : new Int32Array(idx.length);
    idx.forEach((r, i) => { xb.set(X.subarray(r * F, (r + 1) * F), i * F); yb[i] = y[r]; });
    return [xb, yb];
  }

  function findLR(compiled, X, y, cfg, F, K) {
    const net = new Network(compiled, cfg.seed), loss = makeLoss(cfg.task, Array.from(y), K), opt = new AdamW(net, 1e-7, cfg.weight_decay);
    const r = rng(cfg.seed + 7), n = y.length, bs = Math.min(cfg.batch_size, n), steps = 100, gamma = (1 / 1e-7) ** (1 / (steps - 1));
    const lrs = [], losses = []; let avg = 0, best = Infinity, lr = 1e-7;
    for (let i = 0; i < steps; i++) {
      opt.lr = lr;
      const idx = shuffle(range(n), r).slice(0, bs), [xb, yb] = batchOf(X, y, idx, F, K, cfg.task);
      const [L, d] = loss(net.forward(xb, bs, true), yb); net.backward(d); opt.step(null);
      avg = 0.9 * avg + 0.1 * L; const smooth = avg / (1 - 0.9 ** (i + 1));
      lrs.push(lr); losses.push(smooth); best = Math.min(best, smooth);
      if (!Number.isFinite(smooth) || (smooth > 4 * best + 1e-9 && i > 10)) break;
      lr *= gamma;
    }
    if (losses.length < 5) return {lrs, losses, suggested: cfg.lr};
    const k = losses.indexOf(Math.min(...losses));
    return {lrs, losses, suggested: Math.min(1e-2, Math.max(1e-4, lrs[k] / 10))};
  }

  async function train(compiled, data, cfg, onEpoch, shouldStop) {
    const {F, K} = data, net = new Network(compiled, cfg.seed), loss = makeLoss(cfg.task, Array.from(data.yTr), K);
    const n = data.yTr.length, bs = Math.max(2, Math.min(cfg.batch_size, n)), steps = Math.max(1, Math.floor(n / bs));
    const total = steps * cfg.epochs, warm = Math.floor(cfg.warmup_frac * total), opt = new AdamW(net, cfg.lr, cfg.weight_decay);
    const sched = s => (s < warm ? (s + 1) / Math.max(warm, 1) : 0.5 * (1 + Math.cos(Math.PI * Math.min((s - warm) / Math.max(total - warm, 1), 1))) * 0.99 + 0.01);
    const r = rng(cfg.seed + 3), history = [];
    let best = Infinity, bestEpoch = -1, bad = 0, bestState = null, step = 0, reason = "max_epochs", diverged = false;
    const t0 = Date.now();
    const layers = Object.keys(net.params), acts = net.order.filter(id => ACTS.has(net.nodes[id].op));
    for (let epoch = 0; epoch < cfg.epochs; epoch++) {
      const perm = shuffle(range(n), r), tel = {};
      let running = 0, seen = 0;
      for (let b = 0; b < steps; b++) {
        const idx = perm.slice(b * bs, (b + 1) * bs);
        if (idx.length < 2) continue;
        const [xb, yb] = batchOf(data.xTr, data.yTr, idx, F, K, cfg.task);
        const [L, d] = loss(net.forward(xb, idx.length, true), yb);
        if (!Number.isFinite(L)) { diverged = true; break; }
        net.backward(d);
        const sample = b === 0 || step % cfg.telemetry_every === 0;
        let before = null;
        if (sample) {
          layers.forEach(id => {
            const g = net.grads[id]; if (!g) return;
            let s = 0; [g.weight, g.bias].forEach(a => { if (a) for (let i = 0; i < a.length; i++) s += a[i] * a[i]; });
            (tel[id] = tel[id] || {g: [], u: []}).g.push(Math.sqrt(s));
          });
          acts.forEach(id => {
            const y = net.env[id], w = net.width(id), B = idx.length; let dead = 0, mean = 0;
            for (let k = 0; k < w; k++) { let mx = 0; for (let i = 0; i < B; i++) { const v = Math.abs(y[i * w + k]); if (v > mx) mx = v; } if (mx < 1e-6) dead++; }
            for (let i = 0; i < y.length; i++) mean += y[i];
            mean /= y.length; let v2 = 0; for (let i = 0; i < y.length; i++) v2 += (y[i] - mean) ** 2;
            (tel[id] = tel[id] || {g: [], u: [], a: []}).a = (tel[id].a || []).concat([[mean, Math.sqrt(v2 / Math.max(y.length - 1, 1)), dead / w]]);
          });
          before = net.snapshot();
        }
        opt.lr = cfg.lr * sched(step);
        opt.step(cfg.grad_clip);
        if (sample) {
          const after = net.tensors(); let ti = 0;
          layers.forEach(id => {
            let dn = 0, wn = 0;
            ["weight", "bias"].forEach(k => { const p = net.params[id][k]; if (!p) return; const old = before[ti++]; for (let i = 0; i < p.length; i++) { dn += (p[i] - old[i]) ** 2; wn += p[i] * p[i]; } });
            if (tel[id]) tel[id].u.push(Math.sqrt(dn) / (Math.sqrt(wn) + 1e-12));
          });
          void after;
        }
        running += L * idx.length; seen += idx.length; step++;
      }
      if (diverged) {
        history.push({epoch, train_loss: NaN, val_loss: NaN, diverged: true});
        reason = "diverged (loss became NaN/Inf)"; onEpoch && onEpoch(history[history.length - 1]); break;
      }
      const vl = net.predict(data.xVa, data.yVa.length), [valLoss] = loss(vl, data.yVa), m = score(cfg.task, Array.from(data.yVa), vl, K);
      const telemetry = {};
      Object.entries(tel).forEach(([id, t]) => {
        const row = {}, mean = a => a.reduce((p, q) => p + q, 0) / a.length;
        if (t.g && t.g.length) row.grad_norm = mean(t.g);
        if (t.u && t.u.length) row.update_ratio = mean(t.u);
        if (t.a && t.a.length) { row.act_mean = mean(t.a.map(x => x[0])); row.act_std = mean(t.a.map(x => x[1])); row.dead_frac = mean(t.a.map(x => x[2])); }
        telemetry[id] = row;
      });
      const rec = {epoch, train_loss: running / Math.max(seen, 1), val_loss: valLoss, val_metric: m[metricName(cfg.task)], metric_name: metricName(cfg.task), lr: opt.lr, telemetry};
      history.push(rec);
      if (valLoss < best - 1e-9) { best = valLoss; bestEpoch = epoch; bad = 0; bestState = net.snapshot(); } else bad++;
      onEpoch && onEpoch(rec);
      await sleep();
      if (shouldStop && shouldStop()) { reason = "cancelled"; break; }
      if (bad >= cfg.patience) { reason = `early_stopping (no improvement for ${cfg.patience} epochs)`; break; }
    }
    if (bestState) net.restore(bestState);
    return {net, history, best_epoch: bestEpoch, stopped_reason: reason, diverged, device: "browser (JavaScript, CPU)", seconds: (Date.now() - t0) / 1000, config: cfg};
  }

  // ------------------------------------------------------------------ advisor (mirror engine/advisor.py)
  function meanOverLast(history, field, k = 3) {
    const out = {};
    history.slice(-k).forEach(rec => Object.entries(rec.telemetry || {}).forEach(([l, row]) => { if (field in row) (out[l] = out[l] || []).push(row[field]); }));
    return Object.fromEntries(Object.entries(out).map(([l, v]) => [l, v.reduce((a, b) => a + b, 0) / v.length]));
  }
  const medianOf = a => median(a);
  function advise(history) {
    const advice = [], A = (code, severity, title, evidence, suggestion, nodes = [], learn_more = null) => advice.push({code, severity, title, evidence, suggestion, nodes, learn_more});
    if (!history.length) return advice;
    const losses = history.map(h => h.train_loss ?? NaN);
    const bad = history.find(h => h.diverged || !Number.isFinite(h.train_loss ?? 0));
    if (bad) A("NF0403", "error", "Training blew up (loss became NaN or infinite)", `A non-finite loss was seen at epoch ${bad.epoch}.`, "Enable gradient clipping, lower the learning rate (try the LR finder), or use bf16 instead of fp16.");
    const ratios = meanOverLast(history, "update_ratio");
    const ordered = Object.keys(history[history.length - 1].telemetry || {}).filter(l => l in ratios);
    if (ordered.length >= 3) {
      const third = Math.max(1, Math.floor(ordered.length / 3)), first = ordered.slice(0, third), last = ordered.slice(-third);
      const rf = first.reduce((a, l) => a + ratios[l], 0) / first.length, rl = last.reduce((a, l) => a + ratios[l], 0) / last.length;
      if (rl > 1e-4 && rf < rl / 100) A("NF0401", "warning", "Early layers are barely learning (vanishing gradients)", `Update-to-weight ratio is ${rf.toExponential(1)} in the first layers vs ${rl.toExponential(1)} in the last.`, "Add residual connections or normalization, and prefer GELU/SiLU over Sigmoid/Tanh.", first, "Add");
    }
    const rv = Object.values(ratios);
    if (rv.length) {
      const med = medianOf(rv);
      if (med > 0.05) A("NF0406", "warning", "Weights are changing very fast (learning rate looks too high)", `Median update-to-weight ratio is ${med.toExponential(1)}; healthy is roughly 1e-3.`, "Lower the learning rate (run the LR finder) or increase gradient clipping.");
      else if (med < 1e-5 && history.length >= 3) A("NF0407", "warning", "Weights are barely changing (learning rate looks too low)", `Median update-to-weight ratio is ${med.toExponential(1)}; healthy is roughly 1e-3.`, "Run the LR finder and raise the learning rate.");
    }
    const dead = meanOverLast(history, "dead_frac"), badL = Object.keys(dead).filter(l => dead[l] > 0.5).sort();
    if (badL.length) A("NF0402", "warning", "Many neurons are dead (always output zero)", `${pct0(Math.max(...badL.map(l => dead[l])))} of units in ${badL.join(", ")} never activate.`, "Lower the learning rate, switch to LeakyReLU/GELU, or check input scaling.", badL, "LeakyReLU");
    const val = history.filter(h => "val_loss" in h).map(h => h.val_loss);
    if (val.length >= 5) {
      const b = val.indexOf(Math.min(...val));
      if (val.length - 1 - b >= 3 && val[val.length - 1] > val[b] * 1.05 && losses[losses.length - 1] < losses[b]) {
        A("NF0404", "warning", "The model is starting to memorize the training data (overfitting)", `Validation loss was best at epoch ${b} (${val[b].toFixed(3)}) and is now ${val[val.length - 1].toFixed(3)} while training loss keeps falling.`, "Use more Dropout or weight decay, a smaller model, or stop earlier (early stopping already restores the best epoch).", [], "Dropout");
      }
    }
    if (history.length >= 4) {
      const head = Math.max(3, Math.floor(history.length / 5)), f = losses[0], ref = losses[head - 1];
      if (f > 0 && (f - ref) / Math.abs(f) < 0.01 && (f - losses[losses.length - 1]) / Math.abs(f) < 0.02) A("NF0405", "error", "Training loss is flat from the start (not learning)", `Loss went from ${f.toFixed(3)} to ${losses[losses.length - 1].toFixed(3)} over ${history.length} epochs.`, "Run the LR finder, and check that the target column is aligned with the rows.");
    }
    return advice;
  }
  function trafficLight(advice) {
    const c = new Set(advice.map(a => a.code));
    if (c.has("NF0403")) return {light: "red", label: "diverged", why: "The loss became NaN/Inf."};
    if (c.has("NF0405")) return {light: "red", label: "stuck", why: "The loss is not decreasing."};
    if (c.has("NF0404")) return {light: "yellow", label: "overfitting", why: "Training keeps improving while validation gets worse."};
    if (["NF0401", "NF0402", "NF0406", "NF0407"].some(x => c.has(x))) return {light: "yellow", label: "learning, with warnings", why: "See the advice for specifics."};
    return {light: "green", label: "learning well", why: "Loss decreases and validation tracks training."};
  }

  // ------------------------------------------------------------------ explanations
  function compareSentence(task, nnM, base) {
    const m = metricName(task), diff = (nnM[m] - base.metrics[m]) * 100, label = m === "accuracy" ? "accuracy" : "R²";
    const a = nnM[m].toFixed(3), b = base.metrics[m].toFixed(3);
    if (Math.abs(diff) < 0.5) return `Your model ties the simple baseline (${base.name}) on ${label} (${a} vs ${b}).`;
    if (diff > 0) return `Your model beats the simple baseline (${base.name}) by ${diff.toFixed(1)} points of ${label} (${a} vs ${b}).`;
    return `The simple baseline (${base.name}) beats your model by ${(-diff).toFixed(1)} points of ${label} (${b} vs ${a}). On small tabular data simpler models often win; consider using it.`;
  }
  function confusionSentence(y, pred, classes) {
    const K = classes.length, cm = range(K).map(() => new Array(K).fill(0));
    y.forEach((t, i) => cm[t][pred[i]]++);
    let bi = -1, bj = -1, bv = 0;
    for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) if (i !== j && cm[i][j] > bv) { bv = cm[i][j]; bi = i; bj = j; }
    if (bi < 0) return "The model made no mistakes on the test set.";
    return `The model most often confuses ${classes[bi]} with ${classes[bj]} (${bv} of ${cm[bi].reduce((a, b) => a + b, 0)} ${classes[bi]} cases).`;
  }
  function ece(y, P, bins = 10) {
    let e = 0;
    for (let b = 0; b < bins; b++) {
      const lo = b / bins, hi = (b + 1) / bins, idx = P.map((p, i) => [Math.max(...p), i]).filter(([c]) => c > lo && c <= hi);
      if (!idx.length) continue;
      const acc = idx.filter(([, i]) => argmax(P[i]) === y[i]).length / idx.length, conf = idx.reduce((a, [c]) => a + c, 0) / idx.length;
      e += idx.length / y.length * Math.abs(acc - conf);
    }
    return e;
  }
  const calibrationSentence = e => (e < 0.05
    ? `Its confidence is well calibrated (expected calibration error ${e.toFixed(3)}): when it says 90%, it is right about 90% of the time.`
    : `Its confidence is off by about ${pct0(e)} on average (calibration error ${e.toFixed(3)}); treat its probabilities as rough.`);
  function bootstrapCI(task, y, logits, K, metric, seed, n = 200) {
    const r = rng(seed + 11), N = y.length, vals = [];
    for (let b = 0; b < n; b++) {
      const idx = range(N).map(() => Math.floor(r() * N));
      const sub = new Float32Array(N * K); idx.forEach((i, j) => sub.set(logits.subarray(i * K, (i + 1) * K), j * K));
      const s = score(task, idx.map(i => y[i]), sub, K)[metric];
      if (Number.isFinite(s)) vals.push(s);
    }
    vals.sort((a, b) => a - b);
    const q = p => vals[Math.min(vals.length - 1, Math.max(0, Math.round(p * (vals.length - 1))))];
    return [q(0.025), q(0.975)];
  }

  // ------------------------------------------------------------------ artifacts
  function modelCard(info) {
    const L = [`# Model card: ${info.name}`, "", "## Intended use", `Predict \`${info.target}\` from tabular features.`, "",
      "Not validated for use on populations or time periods different from the training data.", "",
      "## Data", `- Rows: ${fmtInt(info.n_rows)}  |  Features used: ${info.n_features}  |  Task: ${info.task}`,
      `- Dataset fingerprint: \`${info.fingerprint}\`  |  Split: ${info.split_method} (seed ${info.seed})`,
      `- Train / validation / test rows: ${info.n_train} / ${info.n_val} / ${info.n_test}`];
    if (Object.keys(info.class_balance).length) L.push("- Class balance: " + Object.entries(info.class_balance).map(([k, v]) => `${k}: ${pct1(v)}`).join(", "));
    info.excluded.forEach(e => L.push(`- Excluded \`${e.name}\`: ${e.reason}`));
    L.push("", "## Model", `- Architecture hash: \`${info.graph_hash}\`  |  Parameters: ${fmtInt(info.params)}`,
      `- Trained in: ${info.device}  |  Epochs run: ${info.epochs_run} (${info.stopped_reason})  |  Learning rate: ${info.lr.toExponential(1)}`, "",
      "## Test-set performance (95% bootstrap CI)");
    Object.entries(info.metrics).forEach(([k, v]) => L.push(`- **${k}**: ${v.toFixed(3)}${k === info.primary ? ` [${info.ci[0].toFixed(3)}, ${info.ci[1].toFixed(3)}]` : ""}`));
    if (Object.keys(info.per_class).length) {
      L.push("", "### Per-class", "| class | precision | recall | support |", "|---|---|---|---|");
      Object.entries(info.per_class).forEach(([c, r]) => L.push(`| ${c} | ${r.precision.toFixed(2)} | ${r.recall.toFixed(2)} | ${r.support} |`));
    }
    L.push("", "## Baseline comparison", info.comparison, "", "## What the model learned", ...info.explanations.map(s => `- ${s}`));
    if (Object.keys(info.top_features).length) {
      L.push("", "### Most influential columns (permutation importance on the test set)");
      Object.entries(info.top_features).slice(0, 8).forEach(([k, v], i) => L.push(`${i + 1}. \`${k}\` (${pct1(v)})`));
    }
    L.push("", "## Known limitations and warnings", ...(info.warnings.length ? info.warnings.map(w => `- ${w}`) : ["- No automated warnings were raised."]));
    L.push("", "## Use the model", "Download `model.py`, `weights.json`, `preprocessing.json` and `predict.py` into one folder, then:", "",
      "```bash", "pip install torch pandas numpy", "python predict.py new_rows.csv", "```", "",
      "---", "Generated by the NeuroForge browser demo. Review before relying on these numbers.");
    return L.join("\n") + "\n";
  }

  const PREDICT_PY = `"""Predict with a model trained in the NeuroForge browser demo.

    pip install torch pandas numpy
    python predict.py new_rows.csv            # prints one prediction per row

Needs model.py, weights.json and preprocessing.json in the same folder.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from model import Model  # noqa: E402

PREP = json.loads((HERE / "preprocessing.json").read_text())


def transform(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in PREP["order"]["numeric"]:
        p = PREP["numeric"][c]
        v = pd.to_numeric(df[c], errors="coerce").fillna(p["median"]).to_numpy(dtype=float)
        cols.append(((v - p["mean"]) / p["std"])[:, None])
    for c in PREP["order"]["boolean"]:
        s = df[c].map(lambda x: np.nan if pd.isna(x) else float(str(x).lower() in ("true", "1", "1.0", "yes")))
        cols.append(s.fillna(PREP["boolean"][c]["fill"]).to_numpy(dtype=float)[:, None])
    for c in PREP["order"]["categorical"]:
        p = PREP["categorical"][c]
        s = df[c].map(lambda x: "__missing__" if pd.isna(x) else str(x))
        block = np.zeros((len(df), len(p["categories"]) + int(p["infrequent"])))
        for i, v in enumerate(s):
            if v in p["categories"]:
                block[i, p["categories"].index(v)] = 1
            elif p["infrequent"]:
                block[i, -1] = 1
        cols.append(block)
    return np.concatenate(cols, axis=1).astype(np.float32)


def predict(df: pd.DataFrame) -> list:
    model = Model().eval()
    weights = json.loads((HERE / "weights.json").read_text())
    model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
    with torch.no_grad():
        out = model(torch.from_numpy(transform(df))).numpy()
    task = PREP["task"]
    if task == "regression":
        return (out.reshape(-1) * PREP["target_std"] + PREP["target_mean"]).tolist()
    if task == "binary":
        return [PREP["classes"][int(p >= 0.5)] for p in 1 / (1 + np.exp(-out.reshape(-1)))]
    return [PREP["classes"][i] for i in out.argmax(axis=1)]


if __name__ == "__main__":
    for p in predict(pd.read_csv(sys.argv[1])):
        print(p)
`;

  // ------------------------------------------------------------------ the pipeline
  async function runGuided({table, target, epochs = 60, seed = 0, overrides = {}, graph = null, lr = null, onEvent, shouldStop}) {
    const emit = onEvent || (() => {});
    emit({stage: "profile"});
    const keep = range(table.n).filter(i => table.cols[target][i] !== null);
    const t2 = {columns: table.columns, n: keep.length, cols: Object.fromEntries(table.columns.map(c => [c, keep.map(i => table.cols[c][i])]))};
    const prof = profileTable(t2, target), roles = detectRoles(prof, overrides), health = healthCheck(prof, roles), task = prof.task;
    const cols = Object.fromEntries(prof.columns.map(c => [c.name, c._vals]));
    emit({stage: "health", messages: health, profile: publicProfile(prof)});

    const dateCols = Object.values(roles).filter(r => r.role === "date").map(r => r.name);
    const yRaw = cols[target].map(String), classes = task === "regression" ? [] : [...new Set(yRaw)].sort();
    const split = makeSplit(t2.n, yRaw, task !== "regression", seed, dateCols.length ? cols[dateCols[0]] : null);
    const feats = Object.values(roles).filter(r => ["numeric", "categorical", "boolean"].includes(r.role)).map(r => r.name);
    if (!feats.length) throw new Error("no usable feature columns after automatic role detection");

    let tMean = 0, tStd = 1;
    if (task === "regression") {
      const v = split.train.map(i => cols[target][i]); tMean = v.reduce((a, b) => a + b, 0) / v.length;
      tStd = Math.sqrt(v.reduce((a, b) => a + (b - tMean) ** 2, 0) / v.length) || 1;
    }
    const enc = idx => (task === "regression" ? Float32Array.from(idx.map(i => (cols[target][i] - tMean) / tStd)) : Int32Array.from(idx.map(i => classes.indexOf(yRaw[i]))));
    const yTr = enc(split.train), yVa = enc(split.val), yTe = enc(split.test);

    const warnings = [];
    const leaks = detectTargetLeaks(cols, feats, split.train, split.val, {train: Array.from(yTr), val: Array.from(yVa)}, task);
    leaks.forEach(l => { health.push(l.message); warnings.push(l.message); });
    const key = i => feats.concat([target]).map(c => String(cols[c][i])).join("\u0001"), trKeys = new Set(split.train.map(key));
    const dup = split.test.filter(i => trKeys.has(key(i))).length;
    if (dup) { const m = `${dup} test ${dup === 1 ? "row is an exact copy" : "rows are exact copies"} of training rows, so test scores are optimistic.`; health.push(m); warnings.push(m); }
    emit({stage: "leakage", findings: leaks, messages: health});

    const prep = fitPreprocessor(cols, split.train, roles), F = prep.feature_names.length;
    const xTr = transform(prep, cols, split.train), xVa = transform(prep, cols, split.val), xTe = transform(prep, cols, split.test);
    const K = task === "multiclass" ? classes.length : 1, outF = K;
    const data = {xTr, yTr, xVa, yVa, F, K};
    const baseCfg = {task, epochs, seed, batch_size: Math.min(64, Math.max(8, Math.floor(split.train.length / 10))), lr: 1e-3, weight_decay: 1e-2, warmup_frac: 0.05, grad_clip: 1.0, patience: 15, telemetry_every: 5};

    // baseline: a linear model trained with the same machinery
    const linear = E.compileGraph(E.mlpGraph(F, outF, [], {name: "linear"}));
    const baseRun = await train(linear, data, {...baseCfg, lr: 1e-2, epochs: Math.min(epochs, 100), weight_decay: 1e-4}, null, shouldStop);
    const baseLogits = baseRun.net.predict(xTe, yTe.length);
    const base = {name: task === "regression" ? "linear regression" : "logistic regression", metrics: score(task, Array.from(yTe), baseLogits, K)};
    emit({stage: "baseline", metrics: base.metrics, seconds: baseRun.seconds});

    const recs = E.recommend(split.train.length, F, task, Math.max(classes.length, 1));
    emit({stage: "recommend", options: recs.map(r => ({name: r.name, reason: r.reason}))});
    if (graph) {  // fit a user's tabular graph to the encoded data (mirrors recommender.adapt_to_data)
      graph = JSON.parse(JSON.stringify(graph));
      const ins = graph.nodes.filter(n => n.op === "Input"), notes = [];
      if (ins.length !== 1 || (ins[0].params.shape || []).length !== 1)
        throw new Error(`this model expects inputs shaped ${ins.map(n => JSON.stringify(n.params.shape)).join(", ")}, but the data is a table of ${F} encoded features; use a model with one flat Input (an MLP), or let NeuroForge pick the architecture`);
      if (ins[0].params.shape[0] !== F) { notes.push(`input ${ins[0].id}: ${ins[0].params.shape[0]} -> ${F} features (after encoding)`); ins[0].params.shape = [F]; }
      graph.outputs.forEach(o => { const n = graph.nodes.find(x => x.id === o); if (n && n.op === "Dense" && n.params.out_features !== outF) { notes.push(`output ${o}: ${n.params.out_features} -> ${outF} unit(s)`); n.params.out_features = outF; } });
      if (notes.length) emit({stage: "adapted", notes});
    }
    const chosen = graph ? {name: "Your graph", graph, reason: "provided by you"} : recs[0];
    const comp = E.compileGraph(chosen.graph, split.train.length);
    if (!comp.ok) throw new Error("the graph does not compile: " + comp.diagnostics.filter(d => d.severity === "error").map(d => d.message).join("; "));
    comp.diagnostics.filter(d => d.severity === "warning").forEach(d => warnings.push(d.message));
    const cfg = {...baseCfg, lr: lr || findLR(comp, xTr, yTr, baseCfg, F, K).suggested};
    emit({stage: "lr_finder", lr: cfg.lr});
    emit({stage: "train", model: chosen.name, lr: cfg.lr});
    const result = await train(comp, data, cfg, rec => emit({stage: "epoch", ...rec}), shouldStop);
    const advice = advise(result.history), light = trafficLight(advice);
    emit({stage: "advice", advice, light});

    const logits = result.net.predict(xTe, yTe.length), yT = Array.from(yTe), metrics = score(task, yT, logits, K), primary = metricName(task);
    const ci = bootstrapCI(task, yT, logits, K, primary, seed), comparison = compareSentence(task, metrics, base), explanations = [comparison], perClass = {};
    if (task !== "regression") {
      const P = toProbs(task, logits, K), pred = P.map(argmax);
      explanations.push(confusionSentence(yT, pred, classes), calibrationSentence(ece(yT, P)));
      classes.forEach((c, i) => {
        const tp = pred.filter((p, j) => p === i && yT[j] === i).length, pp = pred.filter(p => p === i).length, sup = yT.filter(v => v === i).length;
        perClass[c] = {precision: pp ? tp / pp : 0, recall: sup ? tp / sup : 0, support: sup};
      });
      if (metrics.accuracy > 0.99) { const m = "Your test accuracy is above 99%: that's suspicious. Check whether a column reveals the answer."; warnings.push(m); health.push(m); }
    }
    advice.forEach(a => warnings.push(`${a.title}: ${a.evidence}`));

    // permutation importance per source column: increase in test loss when that column is shuffled
    const r = rng(seed + 5), lossFn = makeLoss(task, Array.from(yTr), K), baseLoss = lossFn(logits, yTe)[0], imp = {};
    feats.forEach(c => {
      let drop = 0;
      for (let rep = 0; rep < 3; rep++) {
        const shuffled = {...cols, [c]: cols[c].slice()}, perm = shuffle(split.test.slice(), r);
        split.test.forEach((i, j) => shuffled[c][i] = cols[c][perm[j]]);
        drop += lossFn(result.net.predict(transform(prep, shuffled, split.test), yT.length), yTe)[0] - baseLoss;
      }
      imp[c] = Math.max(0, drop / 3);
    });
    const tot = Object.values(imp).reduce((a, b) => a + b, 0);
    const top = Object.fromEntries(Object.entries(imp).map(([k, v]) => [k, tot ? v / tot : 1 / feats.length]).sort((a, b) => b[1] - a[1]));

    const excluded = Object.values(roles).filter(x => ["id", "constant", "text", "date"].includes(x.role)).map(x => ({name: x.name, reason: x.reason}));
    const hash = await E.contentHash(comp.graph), source = await E.generateSource(comp.graph, comp.shapes);
    const card = modelCard({
      name: chosen.graph.name, target, task, n_rows: prof.n_rows, n_features: F, fingerprint: prof.fingerprint, split_method: split.method, seed,
      n_train: split.train.length, n_val: split.val.length, n_test: split.test.length, class_balance: prof.class_balance, excluded, graph_hash: hash,
      params: comp.cost.params, device: result.device, epochs_run: result.history.length, stopped_reason: result.stopped_reason, lr: cfg.lr,
      metrics, primary, ci, per_class: perClass, comparison, explanations, top_features: top, warnings: [...new Set(warnings)],
    });
    const prepOut = {...prep, task, classes, target_mean: tMean, target_std: tStd, target};
    const files = {
      "MODEL_CARD.md": {text: card, type: "text/markdown"},
      "model.py": {text: source, type: "text/x-python"},
      "weights.json": {text: JSON.stringify(result.net.stateDict()), type: "application/json"},
      "preprocessing.json": {text: JSON.stringify(prepOut, null, 1), type: "application/json"},
      "predict.py": {text: PREDICT_PY, type: "text/x-python"},
      "graph.nfproj": {text: JSON.stringify({format: "nfproj", version: 1, graph: comp.graph}, null, 2), type: "application/json"},
      "history.json": {text: JSON.stringify(result.history), type: "application/json"},
      "metrics.json": {text: JSON.stringify({test: metrics, baseline: base.metrics, ci}, null, 2), type: "application/json"},
    };
    emit({stage: "done", test: metrics, comparison});
    const out = {
      summary: `Task: ${task} | rows: ${fmtInt(prof.n_rows)} | target: ${target}\n${comparison}`,
      test: metrics, baseline: base.metrics, baseline_name: base.name, comparison, light, advice, top_features: top, health,
      graph: comp.graph, history: result.history, config: cfg, params: comp.cost.params, ci, files,
      test_logits: Array.from(logits), test_rows: split.test, fingerprint: prof.fingerprint,
    };
    return out;
  }


  // ------------------------------------------------------------------ research: train several candidates on one split
  async function researchTabular({table, target, candidates, next, epochs = 80, seed = 0, onEvent, shouldStop, deadline}) {
    const emit = onEvent || (() => {}), stop = shouldStop || (() => false), until = deadline || Infinity;
    const keep = range(table.n).filter(i => table.cols[target][i] !== null);
    const t2 = {columns: table.columns, n: keep.length, cols: Object.fromEntries(table.columns.map(c => [c, keep.map(i => table.cols[c][i])]))};
    const prof = profileTable(t2, target), roles = detectRoles(prof), task = prof.task;
    const cols = Object.fromEntries(prof.columns.map(c => [c.name, c._vals]));
    const dateCols = Object.values(roles).filter(r => r.role === "date").map(r => r.name);
    const yRaw = cols[target].map(String), classes = task === "regression" ? [] : [...new Set(yRaw)].sort();
    const split = makeSplit(t2.n, yRaw, task !== "regression", seed, dateCols.length ? cols[dateCols[0]] : null);
    const feats = Object.values(roles).filter(r => ["numeric", "categorical", "boolean"].includes(r.role)).map(r => r.name);
    if (!feats.length) throw new Error("no usable feature columns after automatic role detection");
    let tMean = 0, tStd = 1;
    if (task === "regression") {
      const v = split.train.map(i => cols[target][i]); tMean = v.reduce((a, b) => a + b, 0) / v.length;
      tStd = Math.sqrt(v.reduce((a, b) => a + (b - tMean) ** 2, 0) / v.length) || 1;
    }
    const enc = idx => (task === "regression" ? Float32Array.from(idx.map(i => (cols[target][i] - tMean) / tStd)) : Int32Array.from(idx.map(i => classes.indexOf(yRaw[i]))));
    const yTr = enc(split.train), yVa = enc(split.val), yTe = enc(split.test);
    const prep = fitPreprocessor(cols, split.train, roles), F = prep.feature_names.length;
    const xTr = transform(prep, cols, split.train), xVa = transform(prep, cols, split.val), xTe = transform(prep, cols, split.test);
    const K = task === "multiclass" ? classes.length : 1;
    const data = {xTr, yTr, xVa, yVa, F, K}, metric = metricName(task);
    const baseCfg = {task, epochs, seed, batch_size: Math.min(64, Math.max(8, Math.floor(split.train.length / 10))), lr: 1e-3, weight_decay: 1e-2, warmup_frac: 0.05, grad_clip: 1.0, patience: 15, telemetry_every: 0};
    const asPred = logits => (task === "regression" ? Array.from(logits) : toProbs(task, logits, K));
    const results = [];
    let queue = candidates.slice(), round = 1;
    while (queue && queue.length) {
    for (const c of queue) {
      if (Date.now() > until || stop()) { results.push({...c, status: "skipped"}); emit({stage: "experiment", status: "skipped", id: c.id, label: c.label, round: c.round}); continue; }
      emit({stage: "experiment", status: "running", id: c.id, label: c.label, round: c.round});
      const t0 = Date.now();
      const g = c.kind === "linear" ? E.mlpGraph(F, K, [], {name: "linear"}) : E.mlpGraph(F, K, c.params.hidden || [64, 32], {dropout: c.params.dropout ?? 0.1, residual: !!c.params.residual, name: c.id});
      const comp = E.compileGraph(g);
      const cfg = {...baseCfg, epochs: c.params.epochs || epochs, weight_decay: c.params.weight_decay ?? (c.kind === "linear" ? 1e-4 : 1e-2),
                   lr: c.kind === "linear" ? 1e-2 : findLR(comp, xTr, yTr, baseCfg, F, K).suggested};
      const res = await train(comp, data, cfg, rec => emit({stage: "experiment", status: "progress", id: c.id, epoch: rec.epoch, val_loss: rec.val_loss}), stop);
      const out = {...c, status: "ok", seconds: +((Date.now() - t0) / 1000).toFixed(1),
        val: score(task, Array.from(yVa), res.net.predict(xVa, yVa.length), K), train: score(task, Array.from(yTr), res.net.predict(xTr, yTr.length), K),
        valPred: asPred(res.net.predict(xVa, yVa.length)), testPred: asPred(res.net.predict(xTe, yTe.length)), graph: comp.graph, epochs_run: res.history.length};
      out.primary = out.val[metric]; out.train_primary = out.train[metric];
      results.push(out);
      emit({stage: "experiment", status: "ok", id: c.id, label: c.label, round: c.round, primary: out.primary, train_primary: out.train_primary,
            seconds: out.seconds, baseline: !!c.baseline, val: out.val});
    }
    queue = next && Date.now() < until && !stop() ? await next(results.map(({valPred, testPred, ...r}) => r), round) : null;
    round++;
    }
    const scorePred = (y, pred) => {
      if (task === "regression") return {r2: r2(y, pred)};
      const lab = pred.map(argmax); return {accuracy: lab.filter((p, i) => p === y[i]).length / y.length};
    };
    // greedy ensemble selection with replacement (Caruana et al. 2004) on the validation split
    const ok = results.filter(r => r.status === "ok");
    const blend = (members, key) => {
      const ps = members.map(m => m[key]);
      return task === "regression" ? ps[0].map((_, i) => ps.reduce((a, p) => a + p[i], 0) / ps.length)
        : ps[0].map((row, i) => row.map((_, k) => ps.reduce((a, p) => a + p[i][k], 0) / ps.length));
    };
    const chosen = []; let bestVal = -Infinity;
    for (let it = 0; it < 15 && ok.length; it++) {
      let pick = null, pickVal = -Infinity;
      ok.forEach(r => { const v = scorePred(Array.from(yVa), blend([...chosen, r], "valPred"))[metric]; if (v > pickVal) { pickVal = v; pick = r; } });
      if (chosen.length && pickVal <= bestVal) break;
      chosen.push(pick); bestVal = pickVal;
    }
    const weights = {}; chosen.forEach(r => weights[r.id] = (weights[r.id] || 0) + 1 / chosen.length);
    const yT = Array.from(yTe);
    const testOf = r => scorePred(yT, r.testPred);
    return {task, metric, classes, split: {train: split.train.length, val: split.val.length, test: split.test.length, method: split.method},
      results: results.map(({valPred, testPred, ...r}) => ({...r, test: valPred ? testOf({testPred}) : null})),
      ensemble: chosen.length ? {weights, val: {[metric]: bestVal}, test: scorePred(yT, blend(chosen, "testPred"))} : null};
  }

  const api = {parseCSV, profileTable, publicProfile, detectRoles, healthCheck, runGuided, researchTabular, score, Network, advise, trafficLight, rng,
    fitPreprocessor, transform, train, toProbs, detectTargetLeaks};
  root.NFTrain = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
