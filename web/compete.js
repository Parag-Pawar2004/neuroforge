/* Competition mode in the browser: a JavaScript port of src/neuroforge/compete for the zero-install demo.
 *
 * Same pipeline and result shape as the Python app: audit -> K-fold out-of-fold training -> honest ensemble
 * choice (best single vs Caruana selection, scored by cross-fitting) -> conformal uncertainty -> permutation
 * importance -> submission.csv + model card. The browser zoo is smaller: a histogram gradient-boosting model
 * written here, a linear model and the NeuroForge MLP (compiled IR graph). LightGBM/XGBoost/CatBoost, Optuna
 * tuning and stacking need the Python app. tests/js/compete_runner.js checks this file under Node.
 */
(function (root) {
  "use strict";
  const T = root.NFTrain || (typeof require !== "undefined" ? require("./train.js") : null);
  const E = root.NFEngine || (typeof require !== "undefined" ? require("./engine.js") : null);

  const range = n => Array.from({length: n}, (_, i) => i);
  const mean = a => a.reduce((s, v) => s + v, 0) / Math.max(a.length, 1);
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v - m) ** 2))); };
  const argmax = r => r.reduce((b, v, i) => (v > r[b] ? i : b), 0);
  function rng(seed) { let a = (seed >>> 0) + 0x6d2b79f5; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function shuffle(a, r) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
  const fmt = (v, d = 5) => (v == null || Number.isNaN(v) ? "–" : Number(v).toPrecision(d).replace(/\.?0+(e|$)/, "$1"));

  // ------------------------------------------------------------------ metrics (mirror compete/metrics.py)
  function aucBinary(y, s) {
    const idx = range(y.length).sort((a, b) => s[a] - s[b]), ranks = new Float64Array(y.length);
    for (let i = 0; i < idx.length;) { let j = i; while (j + 1 < idx.length && s[idx[j + 1]] === s[idx[i]]) j++; for (let k = i; k <= j; k++) ranks[idx[k]] = (i + j) / 2 + 1; i = j + 1; }
    const pos = y.filter(v => v === 1).length, neg = y.length - pos;
    if (!pos || !neg) return NaN;
    let sum = 0; y.forEach((v, i) => { if (v === 1) sum += ranks[i]; });
    return (sum - pos * (pos + 1) / 2) / (pos * neg);
  }
  const labels = P => P.map(argmax);
  function f1(y, P) {
    const K = P[0].length, pred = labels(P);
    const one = c => { let tp = 0, fp = 0, fn = 0; y.forEach((v, i) => { if (pred[i] === c && v === c) tp++; else if (pred[i] === c) fp++; else if (v === c) fn++; }); return tp ? 2 * tp / (2 * tp + fp + fn) : 0; };
    return K === 2 ? one(1) : mean(range(K).map(one));
  }
  function qwk(y, P) {
    const K = P[0].length, pred = labels(P), O = range(K).map(() => new Array(K).fill(0));
    y.forEach((v, i) => O[v][pred[i]]++);
    const n = y.length, ha = range(K).map(i => O[i].reduce((a, b) => a + b, 0)), hb = range(K).map(j => O.reduce((a, r) => a + r[j], 0));
    let num = 0, den = 0;
    for (let i = 0; i < K; i++) for (let j = 0; j < K; j++) { const w = (i - j) ** 2 / Math.max((K - 1) ** 2, 1); num += w * O[i][j]; den += w * ha[i] * hb[j] / n; }
    return den ? 1 - num / den : 0;
  }
  const CLS = ["binary", "multiclass"], REG = ["regression"];
  const METRICS = {
    roc_auc: {label: "ROC AUC", gib: true, kind: "proba", tasks: CLS, fn: (y, P) => P[0].length === 2 ? aucBinary(y, P.map(p => p[1])) : mean(range(P[0].length).map(c => aucBinary(y.map(v => +(v === c)), P.map(p => p[c]))))},
    log_loss: {label: "log loss", gib: false, kind: "proba", tasks: CLS, fn: (y, P) => -mean(y.map((v, i) => Math.log(Math.min(Math.max(P[i][v], 1e-15), 1 - 1e-15))))},
    accuracy: {label: "accuracy", gib: true, kind: "label", tasks: CLS, fn: (y, P) => mean(labels(P).map((p, i) => +(p === y[i])))},
    balanced_accuracy: {label: "balanced accuracy", gib: true, kind: "label", tasks: CLS, fn: (y, P) => { const pred = labels(P), cls = [...new Set(y)]; return mean(cls.map(c => { const idx = range(y.length).filter(i => y[i] === c); return mean(idx.map(i => +(pred[i] === c))); })); }},
    f1: {label: "F1", gib: true, kind: "label", tasks: CLS, fn: f1},
    qwk: {label: "quadratic weighted kappa", gib: true, kind: "label", tasks: CLS, fn: qwk},
    rmse: {label: "RMSE", gib: false, kind: "value", tasks: REG, fn: (y, v) => Math.sqrt(mean(y.map((t, i) => (t - v[i]) ** 2)))},
    mae: {label: "MAE", gib: false, kind: "value", tasks: REG, fn: (y, v) => mean(y.map((t, i) => Math.abs(t - v[i])))},
    r2: {label: "R²", gib: true, kind: "value", tasks: REG, fn: (y, v) => { const m = mean(y), tot = y.reduce((a, t) => a + (t - m) ** 2, 0); return tot ? 1 - y.reduce((a, t, i) => a + (t - v[i]) ** 2, 0) / tot : 0; }},
    rmsle: {label: "RMSLE", gib: false, kind: "value", tasks: REG, fn: (y, v) => Math.sqrt(mean(y.map((t, i) => (Math.log1p(Math.max(v[i], 0)) - Math.log1p(Math.max(t, 0))) ** 2)))},
  };
  const ALIASES = {auc: "roc_auc", logloss: "log_loss", acc: "accuracy", f1_score: "f1", f1_macro: "f1", kappa: "qwk", quadratic_weighted_kappa: "qwk"};
  const DEFAULTS = {binary: "roc_auc", multiclass: "log_loss", regression: "rmse"};
  function getMetric(name, task) {
    let k = name ? String(name).trim().toLowerCase().replace(/[- ]/g, "_") : DEFAULTS[task];
    k = ALIASES[k] || k;
    const m = METRICS[k];
    if (!m) throw new Error(`The browser version knows these metrics: ${Object.keys(METRICS).join(", ")}. The Python app has more.`);
    if (!m.tasks.includes(task)) throw new Error(`${m.label} does not apply to a ${task} task. Use one of: ${Object.keys(METRICS).filter(x => METRICS[x].tasks.includes(task)).join(", ")}.`);
    const fn = (y, p) => m.fn(y, p);
    return {...m, name: k, call: fn, better: (a, b) => (Number.isNaN(b) ? !Number.isNaN(a) : m.gib ? a > b : a < b), sign: m.gib ? 1 : -1,
      dict: {name: k, label: m.label, greater_is_better: m.gib, kind: m.kind, tasks: m.tasks}};
  }
  const sub = (arr, idx) => idx.map(i => arr[i]);

  // ------------------------------------------------------------------ folds
  function makeFolds(n, task, y, k, seed) {
    const r = rng(seed + 11);
    if (task !== "regression") {
      const counts = {}; y.forEach(v => counts[v] = (counts[v] || 0) + 1);
      const smallest = Math.min(...Object.values(counts)), kk = Math.min(k, smallest);
      if (kk >= 2) {
        const fold = new Int32Array(n), byClass = {};
        range(n).forEach(i => (byClass[y[i]] = byClass[y[i]] || []).push(i));
        Object.keys(byClass).sort().forEach(c => shuffle(byClass[c], r).forEach((i, j) => fold[i] = j % kk));
        return {scheme: "stratified", splits: range(kk).map(f => [range(n).filter(i => fold[i] !== f), range(n).filter(i => fold[i] === f)]),
          note: `${kk}-fold stratified CV: each fold keeps the class balance of the full data.` + (kk < k ? ` (reduced from ${k}: the rarest class has only ${smallest} rows)` : "")};
      }
    }
    const perm = shuffle(range(n), r), fold = new Int32Array(n);
    perm.forEach((i, j) => fold[i] = j % k);
    return {scheme: "kfold", splits: range(k).map(f => [range(n).filter(i => fold[i] !== f), range(n).filter(i => fold[i] === f)]), note: `${k}-fold shuffled CV.`};
  }

  // ------------------------------------------------------------------ histogram gradient boosting (second-order, depth-limited)
  class GBDT {
    constructor(p = {}) { Object.assign(this, {lr: 0.08, rounds: 400, depth: 4, minLeaf: 12, lambda: 1, bins: 48, sub: 0.85, patience: 25, seed: 0}, p); }
    _edges(X, F, rows) {
      this.edges = range(F).map(f => {
        const v = rows.map(i => X[i][f]).filter(x => x === x).sort((a, b) => a - b);
        const e = []; for (let b = 1; b < this.bins; b++) { const q = v[Math.floor(b * v.length / this.bins)]; if (q !== undefined && (!e.length || q > e[e.length - 1])) e.push(q); }
        return e;
      });
    }
    _bin(x, f) { if (x !== x) return 0; const e = this.edges[f]; let lo = 0, hi = e.length; while (lo < hi) { const m = (lo + hi) >> 1; if (x < e[m]) hi = m; else lo = m + 1; } return lo + 1; }
    _binned(X, rows) { const F = this.F, B = rows.map(i => { const b = new Uint8Array(F); for (let f = 0; f < F; f++) b[f] = this._bin(X[i][f], f); return b; }); return B; }
    _tree(B, g, h, rows) {
      const F = this.F, nb = this.bins + 2, lam = this.lambda, minLeaf = this.minLeaf;
      const build = (idx, d) => {
        let G = 0, H = 0; idx.forEach(i => { G += g[i]; H += h[i]; });
        const leaf = {v: -G / (H + lam)};
        if (d >= this.depth || idx.length < 2 * minLeaf) return leaf;
        let best = null;
        const hg = new Float64Array(nb), hh = new Float64Array(nb), hc = new Int32Array(nb);
        for (let f = 0; f < F; f++) {
          hg.fill(0); hh.fill(0); hc.fill(0);
          idx.forEach(i => { const b = B[i][f]; hg[b] += g[i]; hh[b] += h[i]; hc[b]++; });
          let gl = 0, hl = 0, cl = 0;
          for (let b = 0; b < nb - 1; b++) {
            gl += hg[b]; hl += hh[b]; cl += hc[b];
            if (cl < minLeaf || idx.length - cl < minLeaf || !hc[b]) continue;
            const gr = G - gl, hr = H - hl, gain = gl * gl / (hl + lam) + gr * gr / (hr + lam) - G * G / (H + lam);
            if (gain > 1e-9 && (!best || gain > best.gain)) best = {gain, f, b};
          }
        }
        if (!best) return leaf;
        const L = [], R = []; idx.forEach(i => (B[i][best.f] <= best.b ? L : R).push(i));
        return {f: best.f, b: best.b, gain: best.gain, l: build(L, d + 1), r: build(R, d + 1)};
      };
      return build(rows, 0);
    }
    _walk(t, b) { while (t.v === undefined) t = b[t.f] <= t.b ? t.l : t.r; return t.v; }
    fit(X, y, task, K, onRound) {
      const n = X.length, r = rng(this.seed + 5); this.F = X[0].length; this.task = task; this.K = task === "multiclass" ? K : 1;
      const perm = shuffle(range(n), r), nVal = Math.max(1, Math.floor(n * 0.1)), va = perm.slice(0, nVal), tr = perm.slice(nVal);
      this._edges(X, this.F, tr);
      const B = this._binned(X, range(n)), C = this.K;
      if (task === "regression") this.base = [mean(sub(y, tr))];
      else if (task === "binary") { const p = Math.min(Math.max(mean(sub(y, tr)), 1e-4), 1 - 1e-4); this.base = [Math.log(p / (1 - p))]; }
      else this.base = range(C).map(c => { const p = Math.max(mean(tr.map(i => +(y[i] === c))), 1e-4); return Math.log(p); });
      const F_ = range(n).map(() => this.base.slice());
      this.trees = []; let bestLoss = Infinity, bestIter = 0, bad = 0;
      const loss = rows => {
        if (task === "regression") return mean(rows.map(i => (F_[i][0] - y[i]) ** 2));
        if (task === "binary") return -mean(rows.map(i => { const p = 1 / (1 + Math.exp(-F_[i][0])); return Math.log(Math.min(Math.max(y[i] ? p : 1 - p, 1e-12), 1)); }));
        return -mean(rows.map(i => { const m = Math.max(...F_[i]), s = F_[i].reduce((a, v) => a + Math.exp(v - m), 0); return F_[i][y[i]] - m - Math.log(s); }));
      };
      const g = new Float64Array(n), h = new Float64Array(n);
      for (let it = 0; it < this.rounds; it++) {
        const rows = tr.filter(() => r() < this.sub), round = [];
        for (let c = 0; c < C; c++) {
          tr.forEach(i => {
            if (task === "regression") { g[i] = F_[i][0] - y[i]; h[i] = 1; }
            else if (task === "binary") { const p = 1 / (1 + Math.exp(-F_[i][0])); g[i] = p - y[i]; h[i] = Math.max(p * (1 - p), 1e-6); }
            else { const m = Math.max(...F_[i]), s = F_[i].reduce((a, v) => a + Math.exp(v - m), 0), p = Math.exp(F_[i][c] - m) / s; g[i] = p - (y[i] === c ? 1 : 0); h[i] = Math.max(p * (1 - p), 1e-6); }
          });
          const t = this._tree(B, g, h, rows.length > 2 * this.minLeaf ? rows : tr);
          round.push(t);
        }
        round.forEach((t, c) => range(n).forEach(i => F_[i][c] += this.lr * this._walk(t, B[i])));
        this.trees.push(round);
        const l = loss(va);
        if (onRound) onRound(it, l);
        if (l < bestLoss - 1e-7) { bestLoss = l; bestIter = it + 1; bad = 0; } else if (++bad >= this.patience) break;
      }
      this.trees = this.trees.slice(0, Math.max(bestIter, 1));
      return this;
    }
    raw(X) { return X.map(row => { const b = new Uint8Array(this.F); for (let f = 0; f < this.F; f++) b[f] = this._bin(row[f], f); const out = this.base.slice(); this.trees.forEach(round => round.forEach((t, c) => out[c] += this.lr * this._walk(t, b))); return out; }); }
    predict(X) {
      const R = this.raw(X);
      if (this.task === "regression") return R.map(r => r[0]);
      if (this.task === "binary") return R.map(r => { const p = 1 / (1 + Math.exp(-r[0])); return [1 - p, p]; });
      return R.map(r => { const m = Math.max(...r), e = r.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); });
    }
  }

  // ------------------------------------------------------------------ linear model (ridge / multinomial logistic, full-batch Adam)
  function fitLinear(X, y, task, K, {l2 = 1e-3, iters = 300, lr = 0.05} = {}) {
    const n = X.length, F = X[0].length, C = task === "multiclass" ? K : 1;
    const W = range(C).map(() => new Float64Array(F + 1)), m1 = range(C).map(() => new Float64Array(F + 1)), m2 = range(C).map(() => new Float64Array(F + 1));
    const ym = task === "regression" ? mean(y) : 0, ys = task === "regression" ? (std(y) || 1) : 1;
    const yt = task === "regression" ? y.map(v => (v - ym) / ys) : y;
    const out = row => range(C).map(c => { let s = W[c][F]; for (let f = 0; f < F; f++) s += W[c][f] * row[f]; return s; });
    for (let t = 1; t <= iters; t++) {
      const G = range(C).map(() => new Float64Array(F + 1));
      for (let i = 0; i < n; i++) {
        const z = out(X[i]);
        let d;
        if (task === "regression") d = [z[0] - yt[i]];
        else if (task === "binary") d = [1 / (1 + Math.exp(-z[0])) - yt[i]];
        else { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); d = e.map((v, c) => v / s - (yt[i] === c ? 1 : 0)); }
        for (let c = 0; c < C; c++) { for (let f = 0; f < F; f++) G[c][f] += d[c] * X[i][f] / n; G[c][F] += d[c] / n; }
      }
      for (let c = 0; c < C; c++) for (let f = 0; f <= F; f++) {
        const gr = G[c][f] + (f < F ? l2 * W[c][f] : 0);
        m1[c][f] = 0.9 * m1[c][f] + 0.1 * gr; m2[c][f] = 0.999 * m2[c][f] + 0.001 * gr * gr;
        W[c][f] -= lr * (m1[c][f] / (1 - 0.9 ** t)) / (Math.sqrt(m2[c][f] / (1 - 0.999 ** t)) + 1e-8);
      }
    }
    return Xn => Xn.map(row => {
      const z = out(row);
      if (task === "regression") return z[0] * ys + ym;
      if (task === "binary") { const p = 1 / (1 + Math.exp(-z[0])); return [1 - p, p]; }
      const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s);
    });
  }

  // ------------------------------------------------------------------ data preparation
  function prepare(trainTable, target, testTable) {
    const cols = trainTable.columns.filter(c => c === target || !testTable || testTable.columns.includes(c));
    const nTr = trainTable.n, nTe = testTable ? testTable.n : 0;
    const table = {columns: cols, n: nTr + nTe, cols: {}};
    cols.forEach(c => table.cols[c] = trainTable.cols[c].concat(testTable ? (c === target ? new Array(nTe).fill(null) : testTable.cols[c]) : []));
    const prof = T.profileTable(table, target), roles = T.detectRoles(prof);
    const typed = Object.fromEntries(prof.columns.map(c => [c.name, c._vals]));
    const numeric = [], categorical = [], boolean = [], excluded = [];
    Object.values(roles).forEach(r => {
      if (r.role === "numeric") numeric.push(r.name); else if (r.role === "categorical") categorical.push(r.name); else if (r.role === "boolean") boolean.push(r.name);
      else if (r.role !== "target") excluded.push({name: r.name, reason: r.reason});
    });
    const feats = [...numeric, ...boolean, ...categorical];
    if (!feats.length) throw new Error("no usable feature columns after automatic role detection");
    const codes = {};
    categorical.forEach(c => { const m = {}; typed[c].forEach(v => { if (v !== null && !(String(v) in m)) m[String(v)] = Object.keys(m).length; }); codes[c] = m; });
    const treeX = range(table.n).map(i => feats.map(c => {
      const v = typed[c][i];
      if (v === null) return NaN;
      if (categorical.includes(c)) return codes[c][String(v)];
      return typeof v === "boolean" ? +v : v;
    }));
    return {table, typed, roles, prof, feats, numeric, categorical, boolean, excluded, treeX, nTr, nTe};
  }

  // ------------------------------------------------------------------ ensembles with honest (cross-fitted) scores
  function combine(preds, w, task) {
    const names = Object.keys(w).filter(k => w[k] > 0), n = preds[names[0]].length;
    if (task === "regression") return range(n).map(i => names.reduce((a, k) => a + w[k] * preds[k][i], 0));
    const K = preds[names[0]][0].length;
    return range(n).map(i => range(K).map(c => names.reduce((a, k) => a + w[k] * preds[k][i][c], 0)));
  }
  function caruana(preds, y, m, rows, task, iters = 30) {
    const names = Object.keys(preds), sc = n => m.call(sub(y, rows), sub(preds[n], rows));
    let best = names.reduce((a, b) => (m.better(sc(b), sc(a)) ? b : a)), cnt = Object.fromEntries(names.map(k => [k, 0]));
    cnt[best] = 1; let k = 1, bestScore = sc(best);
    for (let it = 1; it < iters; it++) {
      let cand = null;
      names.forEach(nm => { const w = {...cnt}; w[nm]++; const tot = k + 1; Object.keys(w).forEach(x => w[x] /= tot); const s = m.call(sub(y, rows), sub(combine(preds, w, task), rows)); if (!cand || m.better(s, cand[1])) cand = [nm, s]; });
      if (!m.better(cand[1], bestScore) && cand[1] !== bestScore) break;
      cnt[cand[0]]++; k++; bestScore = cand[1];
    }
    return Object.fromEntries(Object.entries(cnt).filter(([, c]) => c).map(([n, c]) => [n, c / k]));
  }
  function halves(rows, seed) { const p = shuffle(rows.slice(), rng(seed + 3)), h = p.length >> 1; return [[p.slice(0, h), p.slice(h)], [p.slice(h), p.slice(0, h)]]; }
  function buildBlend(preds, y, m, task, rows, seed) {
    const names = Object.keys(preds), hs = halves(rows, seed), opts = [];
    const pickBest = rs => names.reduce((a, b) => (m.better(m.call(sub(y, rs), sub(preds[b], rs)), m.call(sub(y, rs), sub(preds[a], rs))) ? b : a));
    const full = pickBest(rows);
    opts.push({method: "best single model", weights: {[full]: 1}, honest: mean(hs.map(([a, b]) => m.call(sub(y, b), sub(preds[pickBest(a)], b)))), oof_score: m.call(sub(y, rows), sub(preds[full], rows)), note: full + " alone"});
    if (names.length > 1) {
      const w = caruana(preds, y, m, rows, task);
      opts.push({method: "ensemble selection (Caruana)", weights: w, honest: mean(hs.map(([a, b]) => m.call(sub(y, b), sub(combine(preds, caruana(preds, y, m, a, task), task), b)))),
        oof_score: m.call(sub(y, rows), sub(combine(preds, w, task), rows)), note: "greedy weighted average of out-of-fold predictions"});
    }
    const win = opts.reduce((a, b) => (m.better(b.honest, a.honest) ? b : a));
    return {win, opts};
  }

  // ------------------------------------------------------------------ uncertainty and audit
  function qhat(s, alpha) { const v = s.slice().sort((a, b) => a - b), n = v.length, k = Math.min(n - 1, Math.ceil((n + 1) * (1 - alpha)) - 1); return v[Math.max(0, k)]; }
  function conformal(task, y, oof, rows, alpha, seed) {
    const hs = halves(rows, seed);
    if (task === "regression") {
      const s = range(y.length).map(i => Math.abs(y[i] - oof[i])), cov = hs.map(([a, b]) => { const q = qhat(sub(s, a), alpha); return mean(b.map(i => +(s[i] <= q))); });
      const q = qhat(sub(s, rows), alpha), c = mean(cov);
      return {kind: "interval", alpha, target_coverage: 1 - alpha, coverage: c, half_width: q, sentence: `Each prediction comes with ±${fmt(q, 4)}: on held-out rows this range contained the true value ${(100 * c).toFixed(1)}% of the time (target ${Math.round(100 * (1 - alpha))}%).`};
    }
    const s = range(y.length).map(i => (rows.includes(i) ? 1 - oof[i][y[i]] : 0));
    const cov = [], size = [];
    hs.forEach(([a, b]) => { const q = qhat(sub(s, a), alpha); cov.push(mean(b.map(i => +(oof[i][y[i]] >= 1 - q)))); size.push(mean(b.map(i => oof[i].filter(p => p >= 1 - q).length))); });
    const q = qhat(sub(s, rows), alpha), c = mean(cov), z = mean(size);
    return {kind: "set", alpha, target_coverage: 1 - alpha, coverage: c, threshold: 1 - q, mean_set_size: z,
      sentence: `Prediction sets (classes with probability ≥ ${(1 - q).toFixed(3)}) contained the true class ${(100 * c).toFixed(1)}% of the time (target ${Math.round(100 * (1 - alpha))}%), with ${z.toFixed(2)} classes per set on average.`};
  }
  function calibration(y, P) {
    const conf = P.map(p => Math.max(...p)), ok = P.map((p, i) => +(argmax(p) === y[i])); let ece = 0;
    for (let b = 0; b < 10; b++) { const idx = range(y.length).filter(i => conf[i] > b / 10 && conf[i] <= (b + 1) / 10); if (idx.length) ece += idx.length / y.length * Math.abs(mean(sub(conf, idx)) - mean(sub(ok, idx))); }
    return {ece};
  }
  function labelIssues(y, oof, rows, limit = 20) {
    const K = oof[rows[0]].length, thr = range(K).map(k => { const r = rows.filter(i => y[i] === k); return r.length ? mean(r.map(i => oof[i][k])) : 0.5; });
    const flag = rows.filter(i => oof[i][y[i]] < thr[y[i]] && argmax(oof[i]) !== y[i] && Math.max(...oof[i]) > 0.8).sort((a, b) => oof[a][y[a]] - oof[b][y[b]]);
    return {count: flag.length, share: flag.length / rows.length, rows: flag.slice(0, limit),
      sentence: flag.length ? `${flag.length} training rows (${(100 * flag.length / rows.length).toFixed(1)}%) carry a label the models confidently disagree with. Some may be mislabeled: worth a look before trusting them.` : "No training rows look confidently mislabeled."};
  }
  function adversarial(P, seed) {
    const n = P.treeX.length, lab = range(n).map(i => +(i >= P.nTr)), folds = makeFolds(n, "binary", lab, 3, seed);
    const oofP = new Array(n);
    folds.splits.forEach(([a, b]) => { const g = new GBDT({rounds: 60, depth: 3, seed}).fit(sub(P.treeX, a), sub(lab, a), "binary", 2); g.predict(sub(P.treeX, b)).forEach((p, j) => oofP[b[j]] = p[1]); });
    const auc = aucBinary(lab, oofP);
    const per = P.feats.slice(0, 20).map((f, j) => {
      const col = P.treeX.map(r => [r[j]]), op = new Array(n);
      folds.splits.forEach(([a, b]) => { const g = new GBDT({rounds: 25, depth: 2, seed}).fit(sub(col, a), sub(lab, a), "binary", 2); g.predict(sub(col, b)).forEach((p, k) => op[b[k]] = p[1]); });
      return {name: f, auc: aucBinary(lab, op)};
    }).sort((p, q) => q.auc - p.auc);
    const level = auc >= 0.75 ? "strong" : auc >= 0.6 ? "moderate" : "none";
    return {auc, level, top_features: per.slice(0, 5), sentence: {
      none: `Train and test look alike (adversarial AUC ${auc.toFixed(2)}): cross-validation should predict the test score well.`,
      moderate: `Test differs somewhat from train (adversarial AUC ${auc.toFixed(2)}); CV may be optimistic.`,
      strong: `Test is clearly different from train (adversarial AUC ${auc.toFixed(2)}). CV scores will likely not hold on the test set; check the columns below.`}[level]};
  }

  // ------------------------------------------------------------------ submission + card
  const csvCell = v => { const s = String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  function toCSV(cols, rows) { return [cols.map(csvCell).join(","), ...rows.map(r => r.map(csvCell).join(","))].join("\n") + "\n"; }
  function buildSubmission(P, testTable, pred, task, classes, m, target, idCol, sample) {
    const n = pred.length;
    if (sample && sample.columns.length >= 2) {
      const sid = sample.columns[0], pc = sample.columns.slice(1);
      const ids = testTable.cols[sid] || sample.cols[sid];
      if (ids.length !== n) throw new Error(`test has ${n} rows but the sample submission has ${ids.length}`);
      if (task !== "regression" && pc.length > 1 && pc.every(c => classes.includes(String(c)))) return {cols: [sid, ...pc], rows: range(n).map(i => [ids[i], ...pc.map(c => pred[i][classes.indexOf(String(c))])]), note: `one probability column per class (${pc.join(", ")})`};
      const c = pc[0];
      if (task === "regression") return {cols: [sid, c], rows: range(n).map(i => [ids[i], pred[i]]), note: `'${c}' holds the predicted value`};
      const looksFloat = sample.cols[c].some(v => v !== null && /[.eE]/.test(v));
      if (m.kind === "proba" && pred[0].length === 2 && looksFloat) return {cols: [sid, c], rows: range(n).map(i => [ids[i], pred[i][1]]), note: `'${c}' holds the probability of class '${classes[1]}'`};
      return {cols: [sid, c], rows: range(n).map(i => [ids[i], classes[argmax(pred[i])]]), note: `'${c}' holds the predicted class`};
    }
    const cols = [], idv = idCol && testTable.cols[idCol];
    if (idv) cols.push(idCol);
    const pre = i => (idv ? [idv[i]] : []);
    if (task === "regression") return {cols: [...cols, target], rows: range(n).map(i => [...pre(i), pred[i]]), note: `'${target}' holds the predicted value`};
    if (m.kind === "proba" && pred[0].length === 2) return {cols: [...cols, target], rows: range(n).map(i => [...pre(i), pred[i][1]]), note: `'${target}' holds the probability of class '${classes[1]}'`};
    if (m.kind === "proba") return {cols: [...cols, ...classes], rows: range(n).map(i => [...pre(i), ...pred[i]]), note: "one probability column per class"};
    return {cols: [...cols, target], rows: range(n).map(i => [...pre(i), classes[argmax(pred[i])]]), note: `'${target}' holds the predicted class`};
  }

  function card(r, target) {
    const m = r.metric, L = [`# Model card: ${target} (${r.task})`, "", "Generated by NeuroForge Competition mode (browser version). Every number below is out-of-fold, i.e. measured on rows the scoring model never saw.", "",
      "## 1. Intended purpose", `Predict \`${target}\` (${r.task}${r.classes.length ? ", classes: " + r.classes.slice(0, 12).join(", ") : ""}) from ${r.features.numeric.length + r.features.categorical.length + r.features.boolean.length} input columns. Built for offline evaluation and competition submissions; review the limitations before any use that affects people.`, "",
      "## 2. Data", `- Training rows: ${r.plan.rows.toLocaleString()}; test rows: ${r.plan.test_rows || "none"}.`];
    r.features.excluded.forEach(e => L.push(`- Excluded \`${e.name}\`: ${e.reason}.`));
    L.push("", "## 3. Validation protocol", `- ${r.cv.note}`, `- Metric: ${m.label} (${m.greater_is_better ? "higher" : "lower"} is better).`, "- Ensemble choices are scored by cross-fitting (choose on half the rows, score on the other half).", "",
      "## 4. Results", "", "| Model | CV mean | ± std | folds | time (s) | status |", "|---|---|---|---|---|---|");
    r.leaderboard.forEach(s => L.push(`| ${s.label} | ${fmt(s.cv_mean)} | ${fmt(s.cv_std, 2)} | ${s.folds.length} | ${s.seconds} | ${s.status} |`));
    L.push("", "| Combination rule | honest score | in-sample OOF score |", "|---|---|---|");
    r.blend_options.forEach(b => L.push(`| ${b.method}${b.method === r.blend.method ? " **(chosen)**" : ""} | ${fmt(b.honest)} | ${fmt(b.oof_score)} |`));
    if (r.practice) L.push("", "Practice check: " + r.practice.sentence);
    L.push("", "## 5. Uncertainty and calibration", "- " + r.uncertainty.sentence);
    if (r.uncertainty.calibration) L.push(`- Expected calibration error of the top class: ${r.uncertainty.calibration.ece.toFixed(3)} (0 is perfect).`);
    L.push("", "## 6. What drives predictions (permutation importance, gradient boosting)");
    Object.entries(r.importance).slice(0, 10).forEach(([k, v]) => L.push(`- \`${k}\`: ${v >= 0 ? "+" : ""}${fmt(v, 4)}`));
    L.push("", "## 7. Data audit");
    (r.audit.leaks || []).forEach(l => L.push("- LEAK? " + l.message));
    if (!(r.audit.leaks || []).length) L.push("- No single column predicts the target suspiciously well.");
    L.push(`- Duplicate training rows: ${r.audit.duplicates.train_duplicates}; test rows identical to a training row: ${r.audit.duplicates.train_test_overlap}.`);
    if (r.audit.shift && r.audit.shift.sentence) L.push("- " + r.audit.shift.sentence);
    if (r.audit.label_issues) L.push("- " + r.audit.label_issues.sentence);
    L.push("", "## 8. Limitations and human oversight", "- Scores assume the test data comes from the same process as the training data; the shift check above is the evidence for or against that.", "- A person should review the audit warnings and the largest errors before acting on predictions.");
    if (r.warnings.length) { L.push("", "### Warnings"); r.warnings.forEach(w => L.push("- " + w)); }
    L.push("", "## 9. Reproducibility", `- Seeded folds and models; runtime ${Math.round(r.seconds)} s. For LightGBM/XGBoost/CatBoost, Optuna tuning and stacking, run \`neuroforge compete\` in the Python app.`);
    return L.join("\n") + "\n";
  }

  // ------------------------------------------------------------------ the run
  const ZOO = {
    gbdt: {label: "Histogram gradient boosting", family: "gradient boosting"},
    linear: {label: "Logistic / ridge regression", family: "linear"},
    nf_mlp: {label: "NeuroForge MLP (compiled IR graph)", family: "neural network"},
  };
  const tick = () => new Promise(r => setTimeout(r, 0));

  async function run({train, target, test = null, sample = null, metric = null, folds = 5, models = null, practice = 0, alpha = 0.1, seed = 0, fast = false, onEvent, shouldStop}) {
    const emit = onEvent || (() => {}), stop = shouldStop || (() => false), t0 = Date.now(), warnings = [];
    const check = () => { if (stop()) throw new Error("stopped by the user"); };
    if (!train.columns.includes(target)) throw new Error(`target '${target}' is not a column`);
    const keep = range(train.n).filter(i => train.cols[target][i] !== null);
    let tr = {columns: train.columns, n: keep.length, cols: Object.fromEntries(train.columns.map(c => [c, sub(train.cols[c], keep)]))};
    let te = test, answers = null;
    if (!te && practice > 0) {
      const r = rng(seed + 7919), hold = range(tr.n).map(() => r() < practice), a = range(tr.n).filter(i => !hold[i]), b = range(tr.n).filter(i => hold[i]);
      answers = sub(tr.cols[target], b);
      te = {columns: tr.columns.filter(c => c !== target), n: b.length, cols: Object.fromEntries(tr.columns.filter(c => c !== target).map(c => [c, sub(tr.cols[c], b)]))};
      tr = {columns: tr.columns, n: a.length, cols: Object.fromEntries(tr.columns.map(c => [c, sub(tr.cols[c], a)]))};
    }
    const P = prepare(tr, target, te), task = P.prof.task, m = getMetric(metric, task);
    const yRaw = P.typed[target].slice(0, P.nTr);
    const classes = task === "regression" ? [] : [...new Set(yRaw.map(String))].sort();
    const y = task === "regression" ? yRaw.map(Number) : yRaw.map(v => classes.indexOf(String(v)));
    const K = Math.max(classes.length, 1);
    const idCol = (sample && sample.columns[0] && tr.columns.includes(sample.columns[0])) ? sample.columns[0] : (P.excluded.find(e => /id/i.test(e.name) && te && te.columns.includes(e.name)) || {}).name || null;
    const fo = makeFolds(P.nTr, task, y, folds, seed);
    const names = (models || (fast ? ["gbdt", "linear"] : ["gbdt", "linear", "nf_mlp"])).filter(k => {
      if (!ZOO[k]) { warnings.push(`${k} needs the Python app; skipped in the browser.`); return false; } return true; });
    const plan = {task, metric: m.dict, rows: P.nTr, test_rows: te ? te.n : null, id_col: idCol, cv: {scheme: fo.scheme, folds: fo.splits.length, note: fo.note},
      models: names.map(k => ({name: k, ...ZOO[k]})), features: P.feats.length, classes: classes.slice(0, 20), tune_trials: 0};
    emit({stage: "plan", ...plan, excluded: P.excluded, engineered: []});
    await tick();

    // audit
    check();
    const audit = {excluded: P.excluded, engineered: []};
    const [aTr, aVa] = fo.splits[fo.splits.length - 1];
    audit.leaks = T.detectTargetLeaks(P.typed, P.feats, aTr, aVa, {train: sub(y, aTr), val: sub(y, aVa)}, task);
    audit.leaks.forEach(l => warnings.push(l.message));
    const key = i => P.feats.map(c => String(P.typed[c][i])).join("\u0001"), trKeys = new Set();
    let dups = 0; range(P.nTr).forEach(i => { const k = key(i); if (trKeys.has(k)) dups++; trKeys.add(k); });
    audit.duplicates = {train_duplicates: dups, conflicting_groups: 0, train_test_overlap: range(P.nTe).filter(j => trKeys.has(key(P.nTr + j))).length};
    if (task !== "regression") {
      const counts = classes.map((_, k) => y.filter(v => v === k).length);
      audit.class_balance = Object.fromEntries(classes.map((c, k) => [c, counts[k]]));
      if (Math.min(...counts) / Math.max(...counts) < 0.1) warnings.push("Classes are very imbalanced: prefer ROC AUC or log loss over accuracy.");
    }
    if (te) { audit.shift = adversarial(P, seed); if (audit.shift.level !== "none") warnings.push(audit.shift.sentence); }
    emit({stage: "audit", ...audit});
    await tick();

    // out-of-fold training
    const trainIdx = range(P.nTr), testIdx = range(P.nTe).map(j => P.nTr + j);
    const oofs = {}, tests = {}, board = [], gbdtFolds = [];
    for (const k of names) {
      const ms = {name: k, label: ZOO[k].label, family: ZOO[k].family, folds: [], seconds: 0, status: "running", note: ""};
      board.push(ms); check();
      emit({stage: "model_start", model: k, label: ms.label});
      const t1 = Date.now(), oof = new Array(P.nTr);
      let tp = null;
      try {
        for (let f = 0; f < fo.splits.length; f++) {
          check();
          const [a, b] = fo.splits[f];
          let predict;
          if (k === "gbdt") {
            const g = new GBDT({seed: seed + f}).fit(sub(P.treeX, a), sub(y, a), task, K);
            predict = idx => g.predict(sub(P.treeX, idx)); gbdtFolds.push({g, b});
          } else {
            const prep = T.fitPreprocessor(P.typed, a, P.roles), F = prep.feature_names.length;
            const rows = idx => { const X = T.transform(prep, P.typed, idx); return idx.map((_, r) => Array.from(X.subarray(r * F, (r + 1) * F))); };
            if (k === "linear") { const fn = fitLinear(rows(a), sub(y, a), task, K); predict = idx => fn(rows(idx)); }
            else predict = await fitMLP(prep, P.typed, a, y, task, K, seed + f, stop);
          }
          const pv = predict(b); b.forEach((i, j) => oof[i] = pv[j]);
          const s = m.call(sub(y, b), pv); ms.folds.push(s);
          if (te) { const pt = predict(testIdx); tp = tp ? tp.map((v, i) => (task === "regression" ? v + pt[i] / fo.splits.length : v.map((x, c) => x + pt[i][c] / fo.splits.length))) : pt.map(v => (task === "regression" ? v / fo.splits.length : v.map(x => x / fo.splits.length))); }
          emit({stage: "fold", model: k, fold: f + 1, of: fo.splits.length, score: s});
          await tick();
        }
      } catch (err) {
        if (stop()) throw err;
        ms.status = "failed"; ms.note = String(err.message || err).slice(0, 300); ms.seconds = +((Date.now() - t1) / 1000).toFixed(2);
        emit({stage: "model_failed", model: k, error: ms.note}); continue;
      }
      ms.status = "done"; ms.seconds = +((Date.now() - t1) / 1000).toFixed(2); ms.cv_mean = mean(ms.folds); ms.cv_std = std(ms.folds);
      oofs[k] = oof; if (tp) tests[k] = tp;
      emit({stage: "model_done", ...ms});
    }
    if (!Object.keys(oofs).length) throw new Error("every model failed: " + board.map(b => `${b.name}: ${b.note}`).join("; "));
    board.forEach(b => { if (b.cv_mean === undefined) { b.cv_mean = NaN; b.cv_std = NaN; } });

    // ensemble
    check();
    const {win, opts} = buildBlend(oofs, y, m, task, trainIdx, seed);
    const finalOof = combine(oofs, win.weights, task), finalTest = te ? combine(tests, win.weights, task) : null;
    emit({stage: "ensemble", chosen: win, options: opts});
    const unc = conformal(task, y, finalOof, trainIdx, alpha, seed);
    if (task !== "regression") { unc.calibration = calibration(y, finalOof); audit.label_issues = labelIssues(y, finalOof, trainIdx); }
    emit({stage: "uncertainty", ...unc});

    // permutation importance on the gradient-boosting fold models
    const importance = {};
    if (gbdtFolds.length) {
      const r = rng(seed + 1);
      P.feats.slice(0, 30).forEach((f, j) => {
        importance[f] = mean(gbdtFolds.slice(0, 3).map(({g, b}) => {
          const X = sub(P.treeX, b), base = m.call(sub(y, b), g.predict(X)), perm = shuffle(range(b.length), r);
          const Xp = X.map((row, i) => { const c = row.slice(); c[j] = X[perm[i]][j]; return c; });
          return m.sign * (base - m.call(sub(y, b), g.predict(Xp)));
        }));
      });
    }
    const imp = Object.fromEntries(Object.entries(importance).sort((a, b) => b[1] - a[1]));
    emit({stage: "importance", model: ZOO.gbdt.label, importance: Object.fromEntries(Object.entries(imp).slice(0, 15))});

    // practice leaderboard + submission
    let practiceOut = null;
    if (answers && finalTest) {
      const keepA = range(answers.length).filter(i => task === "regression" ? answers[i] !== null : classes.includes(String(answers[i])));
      const ya = keepA.map(i => (task === "regression" ? Number(answers[i]) : classes.indexOf(String(answers[i]))));
      const hs = m.call(ya, sub(finalTest, keepA));
      practiceOut = {rows: keepA.length, score: hs, cv: win.honest, gap: hs - win.honest, sentence: `Practice leaderboard (hidden ${keepA.length.toLocaleString()} rows): ${m.label} ${fmt(hs)} vs honest CV ${fmt(win.honest)} (difference ${hs - win.honest >= 0 ? "+" : ""}${fmt(hs - win.honest, 3)}).`};
      emit({stage: "practice", ...practiceOut});
    }
    let submission = null, subNote = "";
    if (te && finalTest) { const s = buildSubmission(P, te, finalTest, task, classes, m, target, idCol, sample); submission = toCSV(s.cols, s.rows); subNote = s.note; }
    const oofCsv = toCSV(["row", "target", ...(task === "regression" ? ["oof"] : classes.map(c => "oof_" + c))], trainIdx.map(i => [i, yRaw[i], ...(task === "regression" ? [finalOof[i]] : finalOof[i])]));
    const result = {task, metric: m.dict, classes, cv: plan.cv, features: {numeric: P.numeric, categorical: P.categorical, boolean: P.boolean, excluded: P.excluded, engineered: []},
      leaderboard: board, blend: win, blend_options: opts, audit, uncertainty: unc, importance: Object.fromEntries(Object.entries(imp).slice(0, 15)), tuning: null, threshold: null,
      submission_preview: submission ? submission.split("\n").slice(1, 6).filter(Boolean).map(l => Object.fromEntries(l.split(",").map((v, i) => [submission.split("\n")[0].split(",")[i], v]))) : null,
      submission_rows: te ? te.n : null, submission_note: subNote, plan, warnings: [...new Set(warnings)], practice: practiceOut, seconds: (Date.now() - t0) / 1000, browser: true};
    const best = board.filter(b => b.status === "done").reduce((a, b) => (m.better(b.cv_mean, a.cv_mean) ? b : a));
    result.summary = `${m.label} (honest CV): ${fmt(win.honest)} with ${win.method}. Best single model: ${best.label} ${fmt(best.cv_mean)} ± ${fmt(best.cv_std, 2)} over ${best.folds.length} folds.`;
    result.card = card(result, target);
    result.files = {"MODEL_CARD.md": {text: result.card, type: "text/markdown"}, "oof_predictions.csv": {text: oofCsv, type: "text/csv"}, "result.json": {text: JSON.stringify({...result, card: undefined, files: undefined}, null, 2), type: "application/json"}};
    if (submission) result.files["submission.csv"] = {text: submission, type: "text/csv"};
    emit({stage: "done", summary: result.summary, score: win.honest, seconds: result.seconds});
    return result;
  }

  async function fitMLP(prep, typed, a, y, task, K, seed, stop) {
    const F = prep.feature_names.length, r = rng(seed), perm = shuffle(a.slice(), r), nVal = Math.max(2, Math.floor(0.12 * a.length));
    const va = perm.slice(0, nVal), tr = perm.slice(nVal);
    const reg = task === "regression", ym = reg ? mean(sub(y, tr)) : 0, ys = reg ? (std(sub(y, tr)) || 1) : 1;
    const enc = idx => (reg ? Float32Array.from(idx.map(i => (y[i] - ym) / ys)) : Int32Array.from(idx.map(i => y[i])));
    const Kout = task === "multiclass" ? K : 1;
    const g = E.mlpGraph(F, Kout, [Math.min(64, Math.max(16, Math.floor(tr.length / 30))), 32], {dropout: 0.15, name: "nf_mlp"});
    const comp = E.compileGraph(g);
    const data = {xTr: T.transform(prep, typed, tr), yTr: enc(tr), xVa: T.transform(prep, typed, va), yVa: enc(va), F, K: Kout};
    const cfg = {task, epochs: 40, seed, batch_size: 64, lr: 3e-3, weight_decay: 1e-2, warmup_frac: 0.05, grad_clip: 1.0, patience: 8, telemetry_every: 0};
    const res = await T.train(comp, data, cfg, null, stop);
    return idx => {
      const logits = res.net.predict(T.transform(prep, typed, idx), idx.length);
      return reg ? Array.from(logits).map(v => v * ys + ym) : T.toProbs(task, logits, Kout);
    };
  }

  const api = {run, getMetric, METRICS: Object.keys(METRICS), makeFolds, GBDT, fitLinear, caruana, buildBlend, conformal, labelIssues, buildSubmission, toCSV, ZOO};
  root.NFCompete = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
