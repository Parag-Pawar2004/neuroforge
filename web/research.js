/* AutoResearch in the browser: dataset analyst, queries, knowledge-base research, planner, critic, report.
 * Mirrors src/neuroforge/agents/{card,research,planner}.py (tests/test_agents.py checks the card, queries and
 * plan against Python). Experiments run in the browser for tabular data; text and translation plans are
 * handed to the Python app. */
(function (root) {
  "use strict";
  const T = root.NFTrain || (typeof require !== "undefined" ? require("./train.js") : null);
  const DATA = () => root.NF_DATA || {};

  const SRC_HINTS = ["source", "src", "transliteration", "translit", "akkadian", "sumerian", "glyphic", "original", "input", "foreign", "latin", "greek", "cuneiform"];
  const TGT_HINTS = ["target", "tgt", "translation", "english", "en", "reference", "output"];
  const LANGS = ["akkadian", "sumerian", "hittite", "egyptian", "coptic", "latin", "greek", "sanskrit", "aramaic", "hebrew", "english", "french", "german", "spanish", "arabic", "turkish", "chinese", "glyphic"];
  const ANCIENT = ["akkadian", "sumerian", "hittite", "egyptian", "coptic"];
  const words = name => name.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  const hint = (name, hints) => { const ws = words(name); return hints.some(hh => ws.includes(hh) || (hh.length > 3 && name.toLowerCase().includes(hh))); };
  const fmtInt = n => n.toLocaleString("en-US");
  const pct1 = x => (100 * x).toFixed(1) + "%";

  // ---------------------------------------------------------------- analyst
  function analyze(table, name = "dataset", target = null, task = null, source = null) {
    const prof = T.profileTable(table, null), n = table.n;
    const cols = prof.columns.map(c => {
      let kind = c.kind, avg = null;
      const nn = c._vals.filter(v => v !== null);
      if (c.dtype === "String") {
        avg = nn.length ? nn.reduce((a, v) => a + v.length, 0) / nn.length : 0;
        if (kind === "categorical" && avg >= 12 && c.n_unique > 0.3 * Math.max(nn.length, 1)) kind = "text";
      }
      if (c.n_unique <= 1) kind = "constant";
      else if ((kind === "categorical" || kind === "numeric") && n > 20 && c.n_unique >= 0.98 * n &&
               (kind === "categorical" || ["id", "index"].includes(c.name.toLowerCase()) || c.name.toLowerCase().endsWith("_id"))) kind = "id";
      return {name: c.name, kind, n_unique: c.n_unique, missing_pct: c.missing_pct, avg_len: avg, example: nn.length ? String(table.cols[c.name].find(v => v !== null)).slice(0, 80) : ""};
    });
    const texts = cols.filter(c => c.kind === "text"), obs = [], tags = [];
    const langs = [...new Set([...LANGS.filter(l => cols.some(c => c.name.toLowerCase().includes(l))), ...LANGS.filter(l => name.toLowerCase().includes(l))])].sort();
    let cardTask = task, src = source, tgt = target, textCol = null, modality, nClasses = null, minority = null;
    const colOf = nm => cols.find(c => c.name === nm);
    if (cardTask === null && texts.length >= 2 && (tgt === null || texts.includes(colOf(tgt)))) {
      let cs = src || (texts.find(c => hint(c.name, SRC_HINTS) && c.name !== tgt) || {}).name || null;
      let ct = tgt || (texts.find(c => hint(c.name, TGT_HINTS) && c.name !== cs) || {}).name || null;
      if (cs === null || ct === null) { cs = cs || texts[0].name; ct = ct || texts.find(c => c.name !== cs).name; }
      cardTask = "translation"; src = cs; tgt = ct;
    }
    if (cardTask === "translation") {
      if (!src || !tgt) throw new Error("translation needs both a source and a target column");
      modality = "translation"; tags.push("translation");
      if (langs.some(l => [...ANCIENT, "glyphic"].includes(l)) || cols.some(c => c.name === src && (c.example || "").includes("-"))) {
        tags.push("transliteration", "low_resource");
        obs.push(`'${src}' looks like transliterated text (hyphenated syllables): character/byte-level models suit it.`);
      }
      if (langs.some(l => ANCIENT.includes(l))) tags.push("ancient_language", langs.includes("akkadian") ? "akkadian" : langs[0]);
      if (n < 50000) { tags.push("low_resource"); obs.push(`Only ${fmtInt(n)} sentence pairs: low-resource MT, where ensembles and consensus decoding pay off.`); }
    } else {
      if (tgt === null) { const c = [...cols].reverse().find(c => ["categorical", "boolean", "numeric"].includes(c.kind)); tgt = c ? c.name : cols[cols.length - 1].name; }
      const tcol = colOf(tgt), detected = T.profileTable(table, tgt).task;
      if (cardTask === null && texts.length && tcol.kind !== "text" && detected !== "regression") {
        textCol = texts.reduce((a, b) => ((b.avg_len || 0) > (a.avg_len || 0) ? b : a)).name; cardTask = "text_classification";
      }
      cardTask = cardTask || detected;
      if (cardTask === "text_classification") {
        modality = "text"; textCol = textCol || (texts.length ? texts.reduce((a, b) => ((b.avg_len || 0) > (a.avg_len || 0) ? b : a)).name : null);
        if (!textCol) throw new Error("text classification needs a text column");
        tags.push("text_classification");
      } else { modality = "tabular"; tags.push(cardTask === "regression" ? "regression" : "classification"); }
      if (cardTask !== "regression") {
        const counts = {}; table.cols[tgt].filter(v => v !== null).forEach(v => counts[v] = (counts[v] || 0) + 1);
        const vs = Object.values(counts), tot = vs.reduce((a, b) => a + b, 0);
        nClasses = vs.length; minority = Math.min(...vs) / Math.max(tot, 1);
        if (minority < 0.15) { tags.push("imbalanced"); obs.push(`Imbalanced: the rarest class is ${pct1(minority)} of rows; use class weights and macro metrics.`); }
      }
      if (n < 2000) obs.push(`Small dataset (${fmtInt(n)} rows): favour simple, regularised models and ensembles; neural nets may overfit.`);
      const missing = cols.filter(c => c.missing_pct > 5).map(c => c.name);
      if (missing.length) obs.push(`Missing values in ${missing.length} column(s) (${missing.slice(0, 4).join(", ")}).`);
      if (cols.some(c => c.kind === "id")) obs.push("ID-like columns are excluded from features.");
    }
    const timeCol = (cols.find(c => c.kind === "datetime") || {}).name || null;
    if (timeCol) { tags.push("time_series"); obs.push(`'${timeCol}' is a date: validate on later dates than training (time-ordered split).`); }
    const kw = new Set([...cols.flatMap(c => words(c.name).filter(w => w.length > 2 && !/^\d+$/.test(w))),
                        ...words(name).filter(w => w.length > 2 && !["csv", "tsv", "data", "dataset"].includes(w))]);
    return {name, n_rows: n, columns: cols, modality, task: cardTask, target: tgt, source: src, text_column: textCol, time_column: timeCol,
      n_classes: nClasses, minority_share: minority, languages: langs, keywords: [...kw].sort().slice(0, 12), observations: obs, tags: [...new Set(tags)].sort()};
  }
  function summary(c) {
    const nf = c.columns.filter(x => ![c.target, c.source, c.text_column, c.time_column].includes(x.name) && !["id", "constant"].includes(x.kind)).length;
    const what = {translation: `translate '${c.source}' into '${c.target}'`, text_classification: `classify the text in '${c.text_column}' into ${c.n_classes} classes of '${c.target}'`,
                  regression: `predict the number '${c.target}' from ${nf} columns`}[c.task] || `predict '${c.target}' (${c.task}, ${c.n_classes} classes) from ${nf} columns`;
    return `${c.name}: ${fmtInt(c.n_rows)} rows; task: ${what}.` + (c.languages.length ? ` Languages mentioned: ${c.languages.join(", ")}.` : "");
  }

  // ---------------------------------------------------------------- research
  function queries(card, max = 4) {
    const q = [], langs = card.languages.filter(l => l !== "english");
    if (card.modality === "translation") {
      const tgt = card.languages.includes("english") || ["english", "en"].includes(String(card.target).toLowerCase()) ? "English" : "";
      langs.slice(0, 2).forEach(l => q.push(`${l} to ${tgt || "English"} neural machine translation`.trim()));
      q.push("low-resource neural machine translation ensemble minimum Bayes risk decoding");
      if (card.tags.includes("transliteration")) q.push("byte-level character-level model transliterated text translation");
      q.push("Kaggle machine translation competition winning solution ensemble");
    } else if (card.modality === "text") {
      q.push(`short text classification ${card.n_classes} classes strong baselines`);
      q.push("text classification tf-idf linear model versus transformer small dataset");
      if (card.tags.includes("imbalanced")) q.push("imbalanced text classification class weights");
    } else {
      const kind = card.task === "regression" ? "regression" : "classification";
      const domain = card.keywords.filter(k => !["target", "label", "class"].includes(k)).join(" ").slice(0, 60);
      if (domain) q.push(`${domain} ${kind} machine learning`);
      q.push(`tabular data ${kind} gradient boosting versus deep learning benchmark`);
      q.push("tabular ensemble stacking neural network gradient boosting");
      if (card.tags.includes("imbalanced")) q.push("imbalanced classification tabular class weighting");
      if (card.tags.includes("time_series")) q.push("time series forecasting gradient boosting lag features competition");
    }
    return [...new Set(q)].slice(0, max);
  }
  function playbookFindings(card, limit = 6) {
    const pb = DATA().playbook, tags = new Set([...card.tags, ...card.languages]), out = [];
    pb.findings.forEach(e => {
      if (!e.applies_to.includes(card.modality) && !(card.modality === "text" && e.applies_to.includes("text"))) return;
      const overlap = (e.tags || []).filter(t => tags.has(t)).length;
      out.push({id: e.id, title: e.title, url: e.url, finding: e.finding, source: "playbook", year: e.year, venue: e.venue || "", authors: e.authors || "",
                citations: null, techniques: e.techniques.slice(), relevance: +(1 + 0.35 * overlap).toFixed(4), query: "(knowledge base)"});
    });
    return out.sort((a, b) => b.relevance - a.relevance).slice(0, Math.max(limit, 12));
  }
  function extractTechniques(text) {
    const low = " " + text.toLowerCase() + " ", out = [];
    Object.entries(DATA().playbook.techniques).forEach(([tid, t]) => {
      if (t.keywords.some(kw => new RegExp("(?<![a-z0-9])" + kw.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).test(low))) out.push(tid);
    });
    return out;
  }
  async function openalex(query, limit) {  // best effort from the browser (CORS permitting)
    const r = await fetch(`https://api.openalex.org/works?search=${encodeURIComponent(query)}&per-page=${limit}`);
    if (!r.ok) throw new Error("HTTP " + r.status);
    const data = await r.json();
    return (data.results || []).filter(w => w.display_name).map(w => {
      const inv = w.abstract_inverted_index || {}, pos = [];
      Object.entries(inv).forEach(([wd, idx]) => idx.forEach(i => pos.push([i, wd])));
      const abs = pos.sort((a, b) => a[0] - b[0]).map(p => p[1]).join(" ").slice(0, 600);
      return {id: "openalex:" + String(w.id).split("/").pop(), title: w.display_name, url: w.doi || w.id, finding: abs, source: "openalex",
              year: w.publication_year, venue: ((w.primary_location || {}).source || {}).display_name || "", authors: "", citations: w.cited_by_count, techniques: [], relevance: 0, query};
    });
  }
  function relevance(f, card) {
    const text = (f.title + " " + f.finding).toLowerCase();
    const terms = new Set([...card.tags, ...card.languages, card.modality, card.task, ...card.tags.map(t => t.replace(/_/g, " "))]);
    if (card.modality === "translation") ["translation", "machine translation", "low-resource", "nmt"].forEach(t => terms.add(t));
    if (card.modality === "tabular") ["tabular", "structured data", card.task].forEach(t => terms.add(t));
    if (card.modality === "text") ["text classification", "classification"].forEach(t => terms.add(t));
    const overlap = [...terms].filter(t => t && text.includes(String(t).toLowerCase())).length;
    let rel = 0.7 * (0.4 + 0.6 * Math.min(overlap, 5) / 5 + 0.1 * Math.min(f.techniques.length, 4));
    if (f.citations) rel *= 1 + 0.08 * Math.log10(1 + f.citations);
    if (f.year && f.year >= 2021) rel *= 1.05;
    return +rel.toFixed(4);
  }
  async function research(card, sources, emit) {
    const qs = queries(card), t0 = Date.now(), errors = {}, perSource = {};
    emit({stage: "research", agent: "planner", status: "queries", queries: qs});
    let found = [];
    for (const s of sources) {
      emit({stage: "research", agent: s, status: "running"});
      try {
        let got = [];
        if (s === "playbook") got = playbookFindings(card);
        else if (s === "openalex") for (const q of qs.slice(0, 3)) { const r = await openalex(q, 4); got = got.concat(r); emit({stage: "research", agent: s, status: "found", query: q, count: r.length, titles: r.slice(0, 3).map(x => x.title)}); }
        else throw new Error("needs the Python app");
        perSource[s] = got.length; found = found.concat(got);
        emit({stage: "research", agent: s, status: "done", count: got.length});
      } catch (e) { errors[s] = String(e.message || e); perSource[s] = 0; emit({stage: "research", agent: s, status: "failed", count: 0, message: errors[s]}); }
    }
    const seen = new Map();
    found.forEach(f => {
      const key = f.title.toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 80); if (!key) return;
      if (!f.techniques.length) f.techniques = extractTechniques(f.title + " " + f.finding);
      if (f.source !== "playbook") f.relevance = relevance(f, card);
      if (!seen.has(key) || seen.get(key).relevance < f.relevance) seen.set(key, f);
    });
    const findings = [...seen.values()].sort((a, b) => b.relevance - a.relevance);
    return {queries: qs, findings, errors, per_source: perSource, seconds: (Date.now() - t0) / 1000};
  }

  // ---------------------------------------------------------------- planner (mirror planner.py)
  function scoreTechniques(findings, modality) {
    const tech = DATA().playbook.techniques, score = new Map(), ev = new Map();
    findings.forEach(f => f.techniques.forEach(t => { if (!tech[t]) return; score.set(t, (score.get(t) || 0) + f.relevance); ev.set(t, [...(ev.get(t) || []), f.id]); }));
    return [...score.entries()].map(([t, s]) => ({id: t, name: tech[t].name, family: tech[t].family, score: Math.round(s * 1000) / 1000, evidence: ev.get(t), runnable: tech[t].runnable.includes(modality)}))
      .sort((a, b) => b.score - a.score);
  }
  const WHY_NOT = {pretrained_transformer: "needs a pretrained checkpoint download (e.g. ByT5/mT5 via Hugging Face) and ideally a GPU",
    back_translation: "needs target-language monolingual text; add it as extra rows and re-run",
    data_curation: "depends on your sources: extracting and cleaning more pairs usually matters most",
    lag_features: "add lag/rolling columns for your time series and re-run (tabular models will use them)",
    message_passing: "graph data: use `neuroforge gnn` / neuroforge.graphs"};
  function plan(card, res, maxCandidates = 6) {
    const ranked = scoreTechniques(res.findings, card.modality), sc = Object.fromEntries(ranked.map(t => [t.id, t])), has = t => t in sc;
    const cands = [], small = card.n_rows < 2000, imb = card.tags.includes("imbalanced");
    const cite = tids => { let ids = []; tids.forEach(t => { if (sc[t]) ids = ids.concat(sc[t].evidence.slice(0, 3)); }); ids = [...new Set(ids)]; return [ids.length ? ` Evidence: ${ids.join(", ")}.` : "", ids]; };
    const add = (id, kind, label, params, tids, why, baseline = false) => { const [c, ids] = cite(tids); cands.push({id, kind, label, params, techniques: tids, rationale: why + c, evidence: ids, baseline, round: 1}); };
    let ensemble, whyE, metric;
    if (card.modality === "tabular") {
      const cw = imb && card.task !== "regression" ? {class_weight: "balanced"} : {};
      add("linear", "linear", "Regularised linear model", {...cw}, ["linear"], "Honest baseline: if nothing beats a linear model, the signal is simple.", true);
      add("gbdt", "gbdt", "Gradient-boosted trees", {learning_rate: 0.06, max_iter: 400, ...cw}, ["gbdt"], "Tree ensembles are the strongest single model family on typical tabular data.");
      if (has("random_forest") || cands.length < maxCandidates) add("forest", "random_forest", "Random forest", {n_estimators: 400, ...cw}, ["random_forest"], "A second, decorrelated tree ensemble adds diversity for the final blend.");
      add("mlp", "mlp", "MLP (NeuroForge graph)", {hidden: [64, 32], dropout: small ? 0.3 : 0.1, weight_decay: small ? 1e-3 : 1e-4, epochs: 120}, ["mlp", "regularization"],
          "A regularised MLP: weaker alone than trees, but its errors differ, which helps ensembles.");
      if (has("resnet_mlp") || !small) add("resmlp", "mlp", "ResNet-style MLP", {hidden: [64, 64, 64], residual: true, dropout: 0.2, weight_decay: 1e-4, epochs: 120}, ["resnet_mlp"],
          "ResNet-like MLPs are a strong simple deep baseline for tabular data.");
      ensemble = "ensemble_selection"; whyE = "Greedy ensemble selection on the validation set over all trained models (trees + nets).";
      metric = card.task === "regression" ? "rmse" : imb ? "macro_f1" : "accuracy";
    } else if (card.modality === "text") {
      const cw = imb ? {class_weight: "balanced"} : {};
      add("word_lr", "tfidf_word", "TF-IDF word 1-2 grams + logistic regression", {...cw}, ["tfidf_linear"], "Linear models on word n-grams are the standard strong baseline for short texts.", true);
      add("char_lr", "tfidf_char", "TF-IDF character 2-5 grams + logistic regression", {...cw}, ["char_ngrams"], "Character n-grams are robust to typos and rare words in user-written text.");
      add("nbsvm", "nbsvm", "NB-SVM (log-count-ratio features)", {}, ["nbsvm"], "Naive-Bayes-weighted features often beat plain TF-IDF on short texts.");
      ensemble = "ensemble_selection"; whyE = "Average the probabilities of the selected text models (greedy selection on validation)."; metric = imb ? "macro_f1" : "accuracy";
    } else {
      add("retrieval", "retrieval", "Translation memory (nearest neighbour)", {}, ["retrieval_memory"], "Honest baseline for formulaic corpora: reuse the translation of the most similar training sentence.", true);
      const base = {d_model: 128, ff: 256, enc_layers: 2, dec_layers: 2, epochs: 40, dropout: 0.1, lr: 2e-3, label_smoothing: 0.1, average_last: has("checkpoint_averaging") ? 3 : 0};
      const srcTok = has("byte_level") || card.tags.includes("transliteration") ? "char" : "bpe";
      add("s2s_a", "seq2seq", `Transformer (${srcTok} source, BPE target)`, {...base, src_tokenizer: srcTok, tgt_tokenizer: "bpe", seed: 0},
          ["transformer_seq2seq", "byte_level", "label_smoothing", "checkpoint_averaging"], "Transformer encoder-decoder trained from scratch; character-level source for transliterated text.");
      add("s2s_b", "seq2seq", "Transformer (BPE both sides)", {...base, src_tokenizer: "bpe", tgt_tokenizer: "bpe", seed: 1}, ["transformer_seq2seq"],
          "Same model with subword source: tokenisation is a real choice, so test it instead of assuming.");
      ensemble = has("mbr_consensus") ? "mbr_consensus" : "none";
      whyE = "Consensus ensemble: pool greedy and epsilon-sampled candidates from every model and pick, per sentence, the candidate with the highest average chrF++ against the others (MBR).";
      metric = "geo_mean";
    }
    const recs = ranked.filter(t => !t.runnable && t.id in WHY_NOT && (t.id !== "message_passing" || card.tags.includes("graph")) && t.score > 0.8)
      .map(t => ({technique: t.id, name: t.name, score: t.score, evidence: t.evidence.slice(0, 4), why_not_here: WHY_NOT[t.id]})).slice(0, 5);
    return {techniques: ranked, candidates: cands.slice(0, maxCandidates), ensemble, ensemble_rationale: whyE, recommendations: recs, metric, notes: card.observations.slice()};
  }

  // ---------------------------------------------------------------- run (browser)
  const BROWSER_KINDS = new Set(["linear", "mlp"]);
  async function run({table, name, target, task, source, sources = ["playbook"], budget_s = 120, max_rounds = 3, seed = 0, onEvent, shouldStop}) {
    const emit = onEvent || (() => {}), stop = shouldStop || (() => false), t0 = Date.now(), deadline = t0 + budget_s * 1000;
    const think = (agent, text) => emit({stage: "thought", agent, text, t: (Date.now() - t0) / 1000});
    emit({stage: "agent", agent: "analyst", status: "running"});
    const card = analyze(table, name, target ?? null, task ?? null, source ?? null);
    emit({stage: "agent", agent: "analyst", status: "done", card, summary: summary(card)});
    card.observations.forEach(o => think("analyst", o));
    const res = await research(card, sources, emit);
    emit({stage: "evidence", findings: res.findings, queries: res.queries});
    think("research", `${res.findings.length} unique findings from ${Object.values(res.per_source).filter(Boolean).length} source(s)` + (Object.keys(res.errors).length ? `; unavailable: ${Object.keys(res.errors).join(", ")}` : ""));
    const p = plan(card, res);
    think("planner", "Best-supported techniques: " + p.techniques.slice(0, 5).map(t => `${t.name} (${t.score.toFixed(1)})`).join(", ") + ".");
    emit({stage: "plan", plan: p});
    const command = `neuroforge research ${name} --target ${card.target}` + (card.task === "translation" ? ` --task translation --source ${card.source}` : "") + ` --web --budget ${card.modality === "translation" ? 900 : 300}`;
    const report = {card, research: res, plan: p, rounds: [], ensemble: {method: p.ensemble, used: false}, final: null, seconds: 0, command, browser: true};
    if (card.modality !== "tabular") {
      think("experimenter", `Training ${card.modality === "translation" ? "translation Transformers" : "text models"} needs the Python app; here is the plan and the command to run it.`);
      report.seconds = (Date.now() - t0) / 1000;
      report.final = {metric: p.metric, system: "not run", test: {}, best_single: {label: "–", test: {}}, note: "run in Python"};
      emit({stage: "report", report, markdown: markdown(report)});
      return report;
    }
    const metric = card.task === "regression" ? "r2" : "accuracy";  // the browser trainer's metrics
    p.metric = metric;
    const runnable = p.candidates.filter(c => BROWSER_KINDS.has(c.kind));
    p.candidates.filter(c => !BROWSER_KINDS.has(c.kind)).forEach(c => think("experimenter", `${c.label} needs scikit-learn (Python app); skipping it in the browser.`));
    emit({stage: "round", round: 1, candidates: runnable.map(c => c.id)});
    const seen = new Set(runnable.map(c => c.id));
    const next = async (results, round) => {
      const ok = results.filter(r => r.status === "ok"); if (!ok.length || round >= max_rounds) return null;
      const best = ok.reduce((a, b) => (b.primary > a.primary ? b : a)), base = ok.find(r => r.baseline);
      think("critic", `Round ${round}: best is ${best.label} with validation ${metric} ${best.primary.toFixed(3)}` + (base && base !== best ? ` vs baseline ${base.primary.toFixed(3)}` : "") + ".");
      if (best.kind !== "mlp") { think("critic", "The simplest model (the baseline) is the best so far: the other candidates have not added signal."); }
      const mlp = ok.filter(r => r.kind === "mlp").sort((a, b) => b.primary - a.primary)[0];
      if (!mlp) return null;
      const gap = mlp.train_primary - mlp.primary, out = [];
      if (gap > 0.04) {
        const id = `${mlp.id}_reg${round}`;
        if (!seen.has(id)) { seen.add(id); out.push({...mlp, id, label: mlp.label + " + more regularisation", baseline: false, round: round + 1, params: {...mlp.params, dropout: Math.min(0.6, (mlp.params.dropout || 0.1) + 0.2), weight_decay: (mlp.params.weight_decay || 1e-4) * 10}}); }
        think("critic", `${mlp.label} overfits (train ${mlp.train_primary.toFixed(3)} vs validation ${mlp.primary.toFixed(3)})` + (out.length ? ": trying stronger regularisation." : "; the regularised variant was already tried."));
      } else {
        const id = `${mlp.id}_wide${round}`;
        if (!seen.has(id)) { seen.add(id); out.push({...mlp, id, label: mlp.label + " (wider)", baseline: false, round: round + 1, params: {...mlp.params, hidden: (mlp.params.hidden || [64, 32]).map(x => x * 2)}}); }
        think("critic", `${mlp.label} is not overfitting` + (out.length ? "; trying a larger version." : ", and a larger version was already tried."));
      }
      if (!out.length) { think("critic", "No further experiment looks promising; moving to the ensemble."); return null; }
      emit({stage: "round", round: round + 1, candidates: out.map(c => c.id)});
      return out;
    };
    const tr = await T.researchTabular({table, target: card.target, candidates: runnable, next, seed, onEvent: emit, shouldStop: stop, deadline: deadline - 2000});
    const ok = tr.results.filter(r => r.status === "ok");
    const best = ok.reduce((a, b) => (b.primary > a.primary ? b : a)), base = ok.find(r => r.baseline);
    emit({stage: "agent", agent: "ensembler", status: "running"});
    const ens = tr.ensemble, used = ens && ens.val[metric] > best.primary;
    if (ens) think("ensembler", `Greedy ensemble selection chose ${Object.entries(ens.weights).map(([k, v]) => `${k} x${v.toFixed(2)}`).join(", ")}: validation ${metric} ${ens.val[metric].toFixed(3)} vs best single ${best.primary.toFixed(3)}.`);
    emit({stage: "agent", agent: "ensembler", status: "done"});
    const final = {metric, best_single: {id: best.id, label: best.label, val: best.val, test: best.test}, system: used ? "ensemble" : "best_single"};
    if (base) final.baseline = {id: base.id, label: base.label, val: base.val, test: base.test};
    if (used) final.ensemble = {val: ens.val, test: ens.test};
    final.test = used ? ens.test : best.test;
    if (base) final.beats_baseline = final.test[metric] > base.test[metric];
    think("evaluator", `Test ${metric}: final system ${final.test[metric].toFixed(3)}` + (base ? ` vs baseline ${base.test[metric].toFixed(3)}` : "") + ".");
    const byRound = {};
    tr.results.forEach(r => (byRound[r.round] = byRound[r.round] || []).push({id: r.id, label: r.label, status: r.status, primary: r.primary ?? null, train_primary: r.train_primary ?? null, seconds: r.seconds ?? 0, baseline: !!r.baseline}));
    report.rounds = Object.entries(byRound).map(([k, v]) => ({round: +k, results: v, thoughts: []}));
    report.ensemble = {method: p.ensemble, used, ...(ens || {})};
    report.final = final; report.seconds = (Date.now() - t0) / 1000;
    emit({stage: "report", report, markdown: markdown(report)});
    return report;
  }

  function markdown(rep) {
    const c = rep.card, p = rep.plan, f = rep.final, m = f.metric, num = v => (v == null ? "–" : (+v).toFixed(m === "geo_mean" ? 1 : 3));
    const L = [`# AutoResearch report: ${c.name}`, "", `**Task.** ${summary(c)}`, ""];
    if (c.observations.length) L.push("**What the analyst noticed**", "", ...c.observations.map(o => `- ${o}`), "");
    L.push("## Result", "");
    if (f.system === "not run") L.push(`The experiments for this ${c.modality} task run in the Python app: \`${rep.command}\``, "");
    else {
      L.push(`| system | test ${m} |`, "|---|---|", `| Final system (${f.system.replace("_", " ")}) | ${num(f.test[m])} |`);
      if (f.baseline) L.push(`| Baseline: ${f.baseline.label} | ${num(f.baseline.test[m])} |`);
      L.push(`| Best single model: ${f.best_single.label} | ${num(f.best_single.test[m])} |`, "");
      L.push("Selection used the validation split only; the test split was scored once at the end." + (f.beats_baseline === false ? " The final system does NOT beat the baseline." : f.beats_baseline ? " The final system beats the baseline." : ""), "");
    }
    L.push("## Research", "", "Queries: " + rep.research.queries.map(q => "`" + q + "`").join("; "), "");
    L.push("| technique | score | evidence | runnable here |", "|---|---|---|---|", ...p.techniques.slice(0, 10).map(t => `| ${t.name} | ${t.score.toFixed(2)} | ${t.evidence.slice(0, 4).join(", ")} | ${t.runnable ? "yes" : "no"} |`), "");
    L.push("**Top findings**", "", ...rep.research.findings.slice(0, 8).map(fd => `- [${fd.title}](${fd.url}) (${fd.year || "n.d."}, ${fd.source}): ${fd.finding.slice(0, 260)}`), "");
    L.push("## Plan", "", `Metric: \`${p.metric}\` · ensemble: ${p.ensemble_rationale}`, "", ...p.candidates.map(cd => `- **${cd.label}**${cd.baseline ? " (baseline)" : ""}: ${cd.rationale}`), "");
    if (rep.rounds.length) { L.push("## Experiments", ""); rep.rounds.forEach(r => { L.push(`### Round ${r.round}`, "", `| candidate | status | validation ${m} | train ${m} | time |`, "|---|---|---|---|---|", ...r.results.map(x => `| ${x.label} | ${x.status} | ${num(x.primary)} | ${num(x.train_primary)} | ${x.seconds}s |`), ""); }); }
    if (p.recommendations.length) L.push("## Recommended next steps (not runnable automatically here)", "", ...p.recommendations.map(r => `- **${r.name}** (evidence ${r.evidence.join(", ")}): ${r.why_not_here}.`), "");
    L.push("## References", "", ...rep.research.findings.slice(0, 20).map(fd => `- ${fd.authors ? fd.authors + ". " : ""}${fd.title}. ${fd.venue ? fd.venue + ", " : ""}${fd.year || ""}. ${fd.url}`), "");
    L.push(`_Generated in the browser by NeuroForge AutoResearch in ${Math.round(rep.seconds)}s. Knowledge-base findings are curated paraphrases; check the sources._`);
    return L.join("\n") + "\n";
  }

  function sources() {
    return {sources: ["playbook", "openalex", "arxiv", "semantic_scholar", "claude_web"],
      available: {playbook: true, openalex: true, arxiv: false, semantic_scholar: false, claude_web: false}, llm_critic: false,
      notes: {playbook: "offline, curated", openalex: "from your browser (may be blocked)", arxiv: "Python app", semantic_scholar: "Python app", claude_web: "Python app + ANTHROPIC_API_KEY"}};
  }

  const api = {analyze, summary, queries, playbookFindings, extractTechniques, scoreTechniques, plan, run, markdown, sources};
  root.NFResearch = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
