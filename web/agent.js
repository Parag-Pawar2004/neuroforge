/* NeuroForge Assistant "brain", no DOM: the offline planner (message -> tool steps), precise graph edits,
 * a plain-English glossary and next-step suggestions. Used by web/assistant.js in the browser and by
 * tests/js/assistant_runner.js under Node. When Claude is available (Python app + ANTHROPIC_API_KEY) Claude picks
 * the tools instead of plan(); everything else here (edits, glossary, suggestions) is shared. */
(function (root) {
  "use strict";
  const E = root.NFEngine || (typeof require !== "undefined" ? require("./engine.js") : null);

  // ------------------------------------------------------------------ vocabulary
  const OP_ALIASES = [
    ["self-attention", "SelfAttention"], ["self attention", "SelfAttention"], ["multi-head attention", "SelfAttention"], ["attention", "SelfAttention"],
    ["transformer block", "TransformerBlock"], ["transformer", "TransformerBlock"],
    ["batch norm", "BatchNorm"], ["batchnorm", "BatchNorm"], ["batch normalization", "BatchNorm"],
    ["layer norm", "LayerNorm"], ["layernorm", "LayerNorm"], ["layer normalization", "LayerNorm"],
    ["dropout", "Dropout"], ["lstm", "LSTM"], ["gru", "GRU"],
    ["graph attention", "GATConv"], ["gatconv", "GATConv"], ["gat", "GATConv"], ["gcnconv", "GCNConv"], ["gcn", "GCNConv"], ["graph convolution", "GCNConv"],
    ["ginconv", "GINConv"], ["gin", "GINConv"], ["graphsage", "SAGEConv"], ["sageconv", "SAGEConv"], ["sage", "SAGEConv"],
    ["conv1d", "Conv1D"], ["1d convolution", "Conv1D"], ["conv2d", "Conv2D"], ["convolution", "Conv2D"], ["conv layer", "Conv2D"],
    ["max pool", "MaxPool2D"], ["maxpool", "MaxPool2D"], ["max pooling", "MaxPool2D"], ["global average pool", "GlobalAvgPool2D"], ["global avg pool", "GlobalAvgPool2D"],
    ["mean pool", "MeanPool"], ["meanpool", "MeanPool"], ["positional encoding", "PositionalEncoding"],
    ["fourier features", "FourierFeatures"], ["fourier feature", "FourierFeatures"], ["odeblock", "ODEBlock"], ["ode block", "ODEBlock"],
    ["leaky relu", "LeakyReLU"], ["leakyrelu", "LeakyReLU"], ["relu", "ReLU"], ["gelu", "GELU"], ["silu", "SiLU"], ["swish", "SiLU"], ["mish", "Mish"],
    ["tanh", "Tanh"], ["sigmoid", "Sigmoid"], ["sine activation", "Sine"], ["siren", "Sine"],
    ["dense layer", "Dense"], ["dense", "Dense"], ["fully connected", "Dense"], ["linear layer", "Dense"],
    ["flatten", "Flatten"], ["identity", "Identity"], ["concat", "Concat"], ["concatenate", "Concat"], ["multiply", "Multiply"], ["add block", "Add"],
  ];
  const ACTIVATIONS = ["ReLU", "GELU", "SiLU", "Mish", "LeakyReLU", "Tanh", "Sigmoid", "Sine"];
  const NORMS = ["LayerNorm", "BatchNorm"];
  const TRAILERS = new Set([...ACTIVATIONS, ...NORMS, "Dropout"]);
  const WIDTH_KEYS = ["out_features", "out_channels", "hidden"];

  const GLOSSARY = {
    "neural network": "A **neural network** is a stack of simple layers. Each layer multiplies its input by learned weights and bends the result with an activation. Training nudges the weights, a little at a time, so the outputs match the examples.",
    "overfitting": "**Overfitting** means the model memorised the training examples instead of learning the pattern: training loss keeps falling while validation loss rises. Cures: more data, Dropout, weight decay, a smaller model or early stopping (NeuroForge stops early and keeps the best weights automatically).",
    "underfitting": "**Underfitting** means the model is too simple, or trained too briefly, to capture the pattern: both training and validation loss stay high. Try a wider or deeper model, a higher learning rate or more epochs.",
    "learning rate": "The **learning rate** is the step size for each weight update. Too high and training diverges or bounces around; too low and it crawls. NeuroForge's **LR finder** tries a sweep of rates on a few batches and picks one for you.",
    "epoch": "An **epoch** is one full pass over the training data. Models usually need tens to hundreds of epochs; early stopping ends training once validation stops improving.",
    "batch size": "The **batch size** is how many examples the model sees before each weight update. Bigger batches are smoother and faster per epoch; smaller ones add noise that sometimes helps generalisation.",
    "loss": "The **loss** is the number training tries to make small: how wrong the model is on a batch. Cross-entropy for classification, mean squared error for regression.",
    "baseline": "A **baseline** is a simple, strong reference model. NeuroForge always trains gradient boosting first, and tells you honestly if the neural network does not beat it. On small tables, it often doesn't.",
    "gradient boosting": "**Gradient boosting** builds many small decision trees, each fixing the previous ones' mistakes. It is the strongest default for tabular data, which is why NeuroForge uses it as the baseline.",
    "validation": "The **validation set** is data held out from training and used to pick settings and stop early. The **test set** is touched only once, at the end, for the honest final score.",
    "data leakage": "**Data leakage** is when a column secretly contains the answer (for example `refund_issued` when predicting churn). Scores look amazing and then fail in the real world. NeuroForge's leak detector flags columns that predict the target suspiciously well.",
    "activation": "An **activation** is the non-linear bend after a layer (ReLU, GELU, Tanh…). Without it, stacking layers would collapse into one linear map.",
    "backpropagation": "**Backpropagation** computes how much each weight contributed to the loss (its gradient), so the optimizer knows which way to nudge it.",
    "vanishing gradients": "**Vanishing gradients**: in deep stacks, gradients can shrink layer by layer until early layers stop learning. Residual connections, normalization and GELU/ReLU instead of Sigmoid fix it. NeuroForge's telemetry watches each layer's update-to-weight ratio and warns you.",
    "residual connection": "A **residual (skip) connection** adds a block's input to its output (`x + f(x)`). Gradients get a shortcut, so much deeper networks still train. It is the idea behind ResNets and Transformers.",
    "cnn": "A **CNN** (convolutional network) slides small learned filters over an image to detect edges, then textures, then shapes. Pooling shrinks the picture as features get more abstract.",
    "rnn": "An **RNN** (LSTM/GRU) reads a sequence one step at a time and keeps a memory, which suits time series and text.",
    "gnn": "A **graph neural network** lets every node gather messages from its neighbours (GCN averages them, GAT weights them with attention, GIN sums them). It fits molecules, social networks and citation graphs.",
    "pinn": "A **physics-informed neural network** learns a function that satisfies a differential equation: the loss is the equation's residual plus boundary and initial conditions. It can also learn unknown physical constants from a few measurements (an inverse problem).",
    "neural ode": "A **Neural ODE** learns the *velocity* of a system (dy/dt = f(y)) and integrates it with an ODE solver. It is a natural fit for dynamics, and it can forecast beyond the data it saw.",
    "mlp": "An **MLP** (multi-layer perceptron) is a stack of Dense layers with activations: the default network for tables of numbers.",
    "onnx": "**ONNX** is a portable model format that runs in many runtimes (ONNX Runtime, browsers, phones). NeuroForge exports it and proves it gives the same outputs as the PyTorch model.",
    "confidence interval": "A **95% confidence interval** is the range the true score probably lies in, given a finite test set. If two models' intervals overlap a lot, the difference may be luck.",
    "feature importance": "**Feature importance** says which columns the model relies on most: permutation importance (in the browser) or Integrated Gradients (in the Python app).",
    "class imbalance": "**Class imbalance** means one answer is much rarer than the others (say 4% fraud). Accuracy then misleads, so NeuroForge reports per-class metrics and uses class weights.",
    "regularization": "**Regularization** (Dropout, weight decay, early stopping) discourages memorising and helps the model generalise to new data.",
    "ensemble": "An **ensemble** combines several models' predictions. It is usually more accurate and more stable than any single one; the Research agents build one automatically.",
    "cross-validation": "**Cross-validation** splits the data into K folds; each fold takes a turn as the validation set while the model trains on the rest. You get K scores (their mean and spread) and an **out-of-fold** prediction for every row, which is what competition ensembles are built from.",
    "out-of-fold": "An **out-of-fold (OOF) prediction** for a row comes from the model that did *not* see that row during cross-validation. Scoring OOF predictions estimates how the model will do on new data, and blending models on OOF predictions avoids fooling yourself.",
    "conformal prediction": "**Conformal prediction** wraps any model with honest uncertainty: from out-of-fold errors it picks a margin (regression) or a set of classes (classification) that contains the truth for, say, 90% of new rows. NeuroForge checks that coverage on held-out rows.",
    "competition mode": "**Competition mode** is NeuroForge's Kaggle workflow: audit the data (leaks, duplicates, label noise, train/test shift), K-fold cross-validate a zoo of models, choose between the best model, a Caruana ensemble or stacking by an *honest* score, add conformal uncertainty and importance, then write `submission.csv` and a model card.",
    "autoresearch": "**AutoResearch** is a team of agents: an analyst reads your data, researchers search the literature, a planner designs experiments, an experimenter trains them, a critic proposes the next round, an ensembler combines the best and an evaluator tests once on held-out data.",
  };
  const GLOSSARY_ALIASES = {"overfit": "overfitting", "lr": "learning rate", "epochs": "epoch", "leak": "data leakage", "leakage": "data leakage",
    "validation set": "validation", "test set": "validation", "skip connection": "residual connection", "residual": "residual connection", "resnet": "residual connection",
    "convolutional": "cnn", "lstm network": "rnn", "recurrent": "rnn", "graph neural network": "gnn", "physics-informed": "pinn", "physics informed": "pinn",
    "ode": "neural ode", "perceptron": "mlp", "auto research": "autoresearch", "ensembling": "ensemble", "imbalance": "class imbalance", "gradients": "vanishing gradients",
    "vanishing": "vanishing gradients", "backprop": "backpropagation", "neural net": "neural network", "boosting": "gradient boosting",
    "cross validation": "cross-validation", "k-fold": "cross-validation", "kfold": "cross-validation", "oof": "out-of-fold", "out of fold": "out-of-fold",
    "conformal": "conformal prediction", "kaggle": "competition mode", "compete": "competition mode"};

  // ------------------------------------------------------------------ helpers
  const lower = s => String(s || "").toLowerCase();
  const wordRe = w => new RegExp("(^|[^a-z0-9])" + w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "(?=$|[^a-z0-9])");
  function findOp(text) {
    const t = lower(text);
    let best = null;
    const names = E && E.DATA.ops ? E.DATA.ops.map(o => o.name) : [];
    for (const n of names) { const m = t.match(wordRe(lower(n))); if (m && (!best || m.index < best.i)) best = {op: n, i: m.index}; }
    if (best) return best.op;
    for (const [alias, op] of OP_ALIASES) if (wordRe(alias).test(t)) return op;
    return null;
  }
  function findConcept(text) {
    const t = lower(text);
    const keys = Object.keys(GLOSSARY).sort((a, b) => b.length - a.length);
    for (const k of keys) if (wordRe(k).test(t)) return k;
    for (const [a, k] of Object.entries(GLOSSARY_ALIASES).sort((x, y) => y[0].length - x[0].length)) if (wordRe(a).test(t)) return k;
    return null;
  }

  // ------------------------------------------------------------------ graph edits
  const clone = g => JSON.parse(JSON.stringify(g));
  const nodeOf = (g, id) => g.nodes.find(n => n.id === id);
  const outEdges = (g, id) => g.edges.filter(e => e.src.node === id);
  const inEdges = (g, id) => g.edges.filter(e => e.dst.node === id).sort((a, b) => a.dst.port - b.dst.port);
  const mkNode = (id, op, params = {}) => ({id, op, params, label: null, ui_position: null, tune: {}});
  const mkEdge = (src, dst, port = 0) => ({src: {node: src, port: 0}, dst: {node: dst, port}});
  function uid(g, base) { let i = 1, id = base; while (g.nodes.some(n => n.id === id)) id = `${base}_${++i}`; return id; }
  function bypass(g, id) {  // remove a single-input node, wiring its input to every consumer
    const src = inEdges(g, id)[0];
    g.edges.forEach(e => { if (e.src.node === id) e.src = {node: src.src.node, port: src.src.port}; });
    g.edges = g.edges.filter(e => e.dst.node !== id);
    g.nodes = g.nodes.filter(n => n.id !== id);
    g.outputs = g.outputs.map(o => o === id ? src.src.node : o);
  }
  function insertAfter(g, id, node) {  // node takes over id's consumers
    g.nodes.push(node);
    g.edges.forEach(e => { if (e.src.node === id) e.src = {node: node.id, port: 0}; });
    g.edges.push(mkEdge(id, node.id));
    g.outputs = g.outputs.map(o => o === id ? node.id : o);
  }
  const isOutput = (g, id) => g.outputs.includes(id);
  /** The "blocks" of a model: a learnable layer followed by its single-chain activation/norm/dropout trailers. */
  function blocks(g) {
    const out = [];
    for (const n of g.nodes) {
      if (["Input", "Add", "Concat", "Multiply", "Flatten", "Identity", "MeanPool", "PositionalEncoding", "GlobalAvgPool2D", "MaxPool2D", "FourierFeatures"].includes(n.op) || TRAILERS.has(n.op)) continue;
      if (isOutput(g, n.id)) continue;
      const members = [n.id];
      let cur = n.id;
      for (;;) {
        const outs = outEdges(g, cur);
        if (outs.length !== 1) break;
        const nxt = nodeOf(g, outs[0].dst.node);
        if (!nxt || !TRAILERS.has(nxt.op) || isOutput(g, nxt.id)) break;
        members.push(nxt.id); cur = nxt.id;
      }
      out.push({layer: n.id, op: n.op, members, last: cur});
    }
    return out;
  }

  function editModel(graph, action, value) {
    if (!graph || !graph.nodes || !graph.nodes.length) throw new Error("There is no model to edit yet. Ask me to build one first.");
    const g = clone(graph), notes = [];
    const bl = blocks(g);
    const actName = v => { const op = findOp(String(v || "")); if (!op || !ACTIVATIONS.includes(op)) throw new Error(`"${v}" is not an activation I know. Try ReLU, GELU, SiLU, Mish, LeakyReLU, Tanh or Sigmoid.`); return op; };
    switch (action) {
      case "deeper": {
        if (!bl.length) throw new Error("I couldn't find a repeatable layer to duplicate in this model.");
        const b = bl[bl.length - 1], idMap = {};
        let prev = b.last;
        const layer = nodeOf(g, b.layer);
        if (["LSTM", "GRU"].includes(layer.op)) layer.params.return_sequences = true;
        b.members.forEach(mid => {
          const src = nodeOf(g, mid), copy = mkNode(uid(g, mid), src.op, clone(src.params));
          if (mid === b.layer && ["LSTM", "GRU"].includes(src.op)) copy.params.return_sequences = false;
          idMap[mid] = copy.id; insertAfter(g, prev, copy); prev = copy.id;
        });
        inEdges(g, b.layer).filter(e => e.dst.port > 0).forEach(e => g.edges.push({src: {...e.src}, dst: {node: idMap[b.layer], port: e.dst.port}}));
        notes.push(`added another ${layer.op} block (${Object.values(idMap).join(", ")}) after ${b.last}`);
        break;
      }
      case "shallower": {
        const same = bl.filter(b => b.op === (bl[bl.length - 1] || {}).op);
        if (same.length < 2) throw new Error("The model only has one block of its kind, so removing it would leave no hidden layer.");
        const b = same[same.length - 1];
        if (inEdges(g, b.layer).length > 1) throw new Error("That block has several inputs; remove it in the Studio instead.");
        [...b.members].reverse().forEach(mid => bypass(g, mid));
        notes.push(`removed the last ${b.op} block (${b.members.join(", ")})`);
        break;
      }
      case "wider": case "narrower": {
        const f = action === "wider" ? 2 : 0.5;
        g.nodes.forEach(n => {
          if (isOutput(g, n.id)) return;
          WIDTH_KEYS.forEach(k => { if (typeof n.params[k] === "number") { const v = Math.max(4, Math.round(n.params[k] * f)); if (v !== n.params[k]) { notes.push(`${n.id}.${k} ${n.params[k]} → ${v}`); n.params[k] = v; } } });
        });
        if (!notes.length) throw new Error("No layer widths to change in this model.");
        break;
      }
      case "add_dropout": {
        const p = value !== undefined && value !== null && !isNaN(+value) ? Math.min(0.9, Math.max(0.01, +value)) : 0.2;
        g.nodes.filter(n => ACTIVATIONS.includes(n.op) && !isOutput(g, n.id)).forEach(n => {
          if (outEdges(g, n.id).some(e => nodeOf(g, e.dst.node).op === "Dropout")) return;
          const d = mkNode(uid(g, n.id.replace(/^act/, "drop") === n.id ? n.id + "_drop" : n.id.replace(/^act/, "drop")), "Dropout", {p});
          insertAfter(g, n.id, d); notes.push(`Dropout(p=${p}) after ${n.id}`);
        });
        if (!notes.length) { g.nodes.filter(n => n.op === "Dropout").forEach(n => { n.params.p = p; }); notes.push(`set every Dropout to p=${p}`); }
        break;
      }
      case "remove_dropout": case "remove_norm": {
        const ops = action === "remove_dropout" ? ["Dropout"] : NORMS;
        const ids = g.nodes.filter(n => ops.includes(n.op)).map(n => n.id);
        if (!ids.length) throw new Error(`There is no ${action === "remove_dropout" ? "Dropout" : "normalization"} to remove.`);
        ids.forEach(id => bypass(g, id)); notes.push(`removed ${ids.join(", ")}`);
        break;
      }
      case "add_layernorm": case "add_batchnorm": {
        const op = action === "add_layernorm" ? "LayerNorm" : "BatchNorm";
        bl.filter(b => !b.members.some(m => NORMS.includes(nodeOf(g, m).op))).forEach(b => {
          const nn = mkNode(uid(g, b.layer + "_norm"), op); insertAfter(g, b.layer, nn); notes.push(`${op} after ${b.layer}`);
        });
        if (!notes.length) throw new Error("Every block already has normalization.");
        break;
      }
      case "residual": {
        const r = E.compileGraph(g);
        if (!r.ok) throw new Error("The model has compile errors; fix them before adding skip connections.");
        bl.forEach(b => {
          const ins = inEdges(g, b.layer); if (ins.length !== 1) return;
          const src = ins[0].src.node, s1 = JSON.stringify(r.shapes[src]), s2 = JSON.stringify(r.shapes[b.last]);
          if (s1 !== s2 || nodeOf(g, src).op === "Input" || outEdges(g, b.last).some(e => nodeOf(g, e.dst.node).op === "Add")) return;
          const add = mkNode(uid(g, b.layer + "_res"), "Add");
          insertAfter(g, b.last, add); g.edges.push(mkEdge(src, add.id, 1)); notes.push(`skip ${src} → ${add.id}`);
        });
        if (!notes.length) throw new Error("No block keeps its input shape, so a plain skip connection doesn't fit. Make the hidden layers the same width first (e.g. 'make it wider' then try again), or let me rebuild it as a residual MLP.");
        break;
      }
      case "set_activation": {
        const op = actName(value), acts = g.nodes.filter(n => ACTIVATIONS.includes(n.op) && n.op !== op);
        if (!acts.length) throw new Error(`The model already uses ${op} everywhere (or has no activations).`);
        acts.forEach(n => { notes.push(`${n.id}: ${n.op} → ${op}`); n.op = op; n.params = op === "LeakyReLU" ? {negative_slope: 0.01} : op === "Sine" ? {w0: 1.0} : {}; });
        break;
      }
      case "set_outputs": {
        const k = parseInt(value, 10); if (!(k >= 1)) throw new Error("Tell me how many outputs, e.g. 'set outputs to 10'.");
        g.outputs.forEach(o => { const n = nodeOf(g, o); WIDTH_KEYS.forEach(key => { if (typeof n.params[key] === "number") { notes.push(`${o}.${key} ${n.params[key]} → ${k}`); n.params[key] = k; } }); });
        if (!notes.length) throw new Error("The output layer has no size I can change.");
        break;
      }
      case "set_inputs": {
        const k = parseInt(value, 10); if (!(k >= 1)) throw new Error("Tell me how many input features, e.g. 'it has 12 input features'.");
        const inp = g.nodes.find(n => n.op === "Input"); const s = inp.params.shape.slice(); s[s.length - 1] = k;
        notes.push(`${inp.id}.shape ${JSON.stringify(inp.params.shape)} → ${JSON.stringify(s)}`); inp.params.shape = s;
        break;
      }
      default: throw new Error(`Unknown edit "${action}".`);
    }
    g.nodes.forEach(n => n.ui_position = null);
    return {graph: g, notes};
  }

  // ------------------------------------------------------------------ planner
  const SCIENCE = [
    {kind: "pinn", problem: "inverse_oscillator", re: /inverse|unknown (damping|parameter|constant)|learn the damping|estimate .*(damping|parameter)/},
    {kind: "pinn", problem: "burgers_1d", re: /burgers?/},
    {kind: "pinn", problem: "poisson_2d", re: /poisson/},
    {kind: "pinn", problem: "heat_1d", re: /heat (equation|eq|diffusion)|diffusion equation|\bheat\b/},
    {kind: "pinn", problem: "damped_oscillator", re: /oscillator|spring|harmonic/},
    {kind: "ode", problem: "lotka_volterra", re: /lotka|predator|prey/},
    {kind: "ode", problem: "pendulum", re: /pendulum/},
    {kind: "ode", problem: "cubic_spiral", re: /spiral/},
    {kind: "gnn", problem: "karate", re: /karate/},
    {kind: "gnn", problem: "community_graphs", re: /graph classification|classify (whole )?graphs|community graphs/},
  ];
  const SCIENCE_DEFAULT = [
    {kind: "pinn", problem: "heat_1d", re: /\bpinn|physics[- ]informed|\bpde\b|partial differential/},
    {kind: "ode", problem: "lotka_volterra", re: /neural ode|\bode\b|dynamical system|dynamics/},
    {kind: "gnn", problem: "community", re: /\bgnn\b|graph neural|node classification/},
  ];
  const SOLVE_VERBS = /\b(solve|simulate|run|fit|forecast|demo|try|show me|learn|train|predict|recover|estimate|discover)\b/;
  const BUILD_VERBS = /\b(build|create|make|design|generate|draft|set up|give me|i want|i need|construct|new|propose|suggest)\b/;
  const ARCH_WORDS = /\b(model|network|net|classifier|regressor|cnn|convnet|resnet|mlp|perceptron|transformer|lstm|gru|rnn|gnn|gcn|gat|gin|graphsage|autoencoder|forecaster|pinn|neural ode|architecture)\b/;
  const EDIT_PATTERNS = [
    {action: "deeper", re: /\b(deeper|more layers|add (a|another|one more) (hidden )?(layer|block)|extra layer|increase (the )?depth)\b/},
    {action: "shallower", re: /\b(shallower|fewer layers|less deep|remove (a|one|the last) (hidden )?(layer|block)|reduce (the )?depth)\b/},
    {action: "wider", re: /\b(wider|bigger|larger|more (units|neurons|channels|capacity)|double the width)\b/},
    {action: "narrower", re: /\b(narrower|smaller|thinner|fewer (units|neurons|channels)|lighter|halve the width)\b/},
    {action: "remove_dropout", re: /\b(remove|drop|delete|without|no) (the |all )?dropout/},
    {action: "add_dropout", re: /\b(add|more|use|with|increase) (some |more )?dropout|regulari[sz]e|reduce overfitting|stop overfitting/},
    {action: "remove_norm", re: /\b(remove|drop|delete|without|no) (the |all )?(normali[sz]ation|norm|batchnorm|batch norm|layernorm|layer norm)\b/},
    {action: "add_layernorm", re: /\b(add|use|with) (a )?(layer ?norm|layer normali[sz]ation)\b/},
    {action: "add_batchnorm", re: /\b(add|use|with) (a )?(batch ?norm|batch normali[sz]ation)\b/},
    {action: "residual", re: /\b(add|use|with) (residual|skip)( connections?)?\b|\bmake it residual\b/},
  ];

  function sampleIn(t, samples) {
    const ids = (samples || []).map(s => s.id).sort((a, b) => b.length - a.length);
    if (/\bleak(y|ed|age)?\b/.test(t) && /\bchurn\b/.test(t) && ids.includes("churn_leaky")) return "churn_leaky";
    for (const id of ids) if (wordRe(lower(id).replace(/_/g, " ")).test(t) || wordRe(lower(id)).test(t)) return id;
    if (/\bleak(y|ed)?\b/.test(t) && ids.includes("churn_leaky")) return "churn_leaky";
    if (/\bchurn\b/.test(t) && ids.includes("churn")) return "churn";
    if (/\bhouse|housing|price/.test(t) && ids.includes("houses")) return "houses";
    if (/\bsample|example data|demo data|some data\b/.test(t) && ids.length) return ids[0];
    return null;
  }

  /** Competition-mode options mentioned in a sentence: metric, folds, tuning, speed. */
  function competeArgs(t) {
    const out = {};
    const m = t.match(/\b(roc[ _-]?auc|pr[ _-]?auc|auc|log[ _-]?loss|balanced[ _]accuracy|accuracy|f1|qwk|kappa|mcc|rmsle|rmse|mae|mape|smape|r2|r²)\b/);
    if (m) out.metric = m[1].replace(/[ -]/g, "_").replace("r²", "r2");
    const f = t.match(/\b(\d+)[- ]?folds?\b/);
    if (f) out.folds = Math.min(20, Math.max(2, +f[1]));
    if (/\b(tune|tuning|optuna|hyper ?param\w*|hpo)\b/.test(t)) { const n = t.match(/(\d+)\s*trials?/); out.tune_trials = n ? +n[1] : 20; }
    if (/\b(fast|quick|quickly)\b/.test(t)) out.fast = true;
    return out;
  }

  /** Turn one user message into tool steps. ctx: {hasModel, modelOk, hasDataset, columns, target, samples, examples, attachments, mode} */
  function plan(message, ctx = {}) {
    const raw = String(message || "").trim(), t = lower(raw), steps = [];
    const at = (re) => { const m = t.match(re); return m ? m.index : -1; };
    const push = (i, tool, input = {}) => { if (!steps.some(s => s.tool === tool && JSON.stringify(s.input) === JSON.stringify(input))) steps.push({i, tool, input}); };
    if (!t && !(ctx.attachments || []).length) return {steps: [], reply: "Type a request, or pick one of the suggestions below."};

    // slash commands
    const slash = t.match(/^\/(\w+)\s*(.*)$/);
    if (slash) {
      const [, cmd, rest] = slash, arg = raw.replace(/^\/\w+\s*/, "");
      const map = {build: ["build_model", {request: arg || "a small MLP"}], code: ["show_code", {}], fix: ["apply_fix", {}], compile: ["compile_model", {}], check: ["compile_model", {}],
        explain: ["explain", {topic: arg || "model"}], blocks: ["list_blocks", {}], ops: ["list_blocks", {}], export: ["export_model", {}], train: ["train_model", {}],
        research: ["auto_research", {}], compete: ["compete", competeArgs(lower(arg))], kaggle: ["compete", competeArgs(lower(arg))], compare: ["compare_runs", {}], studio: ["open_studio", {}], example: ["load_example", {name: arg}], data: ["load_dataset", arg ? {sample: arg} : {}]};
      if (["pinn", "ode", "gnn"].includes(cmd)) {
        const hit = rest.trim() && SCIENCE.find(s => s.kind === cmd && s.re.test(lower(rest)));
        const problem = hit ? hit.problem : rest.trim().replace(/\s+/g, "_") || SCIENCE_DEFAULT.find(s => s.kind === cmd).problem;
        return {steps: [{tool: "solve_science", input: {kind: cmd, problem}}]};
      }
      if (cmd === "help") return {steps: [], reply: helpText(ctx)};
      if (map[cmd]) { const [tool, input] = map[cmd]; const s = [{tool, input}]; if (tool === "build_model") s.push({tool: "compile_model", input: {}}); return {steps: s}; }
      return {steps: [], reply: `I don't know the command \`/${cmd}\`. ` + helpText(ctx)};
    }

    if (/^(hi|hello|hey|yo|hola|namaste|good (morning|afternoon|evening))\b[!. ]*$/.test(t) || /\b(what can you do|how do i (start|begin|use)|help me( get started)?|^help\b|capabilities)\b/.test(t))
      return {steps: [], reply: helpText(ctx)};
    if (/^(thanks|thank you|thx|great|awesome|nice|cool|perfect)\b/.test(t) && t.length < 40) return {steps: [], reply: "Happy to help! What would you like to do next?"};

    const hasSolveVerb = SOLVE_VERBS.test(t), hasBuild = BUILD_VERBS.test(t) && ARCH_WORDS.test(t);
    const askWhat = /^(what('s| is| are)|whats|explain|how (does|do)|tell me about|define|meaning of|why (do|does|is|are))\b/.test(t);

    // 1. explanations (unless the sentence is clearly an instruction to build/solve)
    if (askWhat && !hasBuild) {
      if (/\b(my|this|the current|current|the) (model|network|graph)\b/.test(t)) return {steps: [{tool: "explain", input: {topic: "model"}}]};
      const concept = findConcept(t), op = findOp(t);
      const conceptFirst = concept && (!op || /\b(neural network|pinn|neural ode|gnn|cnn|rnn|mlp|transformer)\b/.test(concept));
      if (conceptFirst && GLOSSARY[concept]) return {steps: [{tool: "explain", input: {topic: concept}}]};
      if (op) return {steps: [{tool: "explain", input: {topic: op}}]};
      if (concept) return {steps: [{tool: "explain", input: {topic: concept}}]};
    }

    // 2. science problems
    const sci = SCIENCE.find(s => s.re.test(t)) || (hasSolveVerb && !hasBuild ? SCIENCE_DEFAULT.find(s => s.re.test(t)) : null);
    if (sci && (hasSolveVerb || SCIENCE.includes(sci)) && !(hasBuild && !hasSolveVerb)) {
      const steps2 = [{tool: "solve_science", input: {kind: sci.kind, problem: sci.problem}}];
      return {steps: steps2};
    }

    // 3. data
    const sample = sampleIn(t, ctx.samples);
    const wantsData = /\b(load|use|open|upload|analy[sz]e|profile|look at|import)\b/.test(t) && /\b(data|dataset|csv|file|sample|table)\b/.test(t);
    if ((ctx.attachments || []).some(a => a.kind === "csv")) push(0, "load_dataset", {});
    else if (sample && (wantsData || /\b(train|predict|research|model|try)\b/.test(t) || sample)) push(Math.max(0, at(/\b(load|use|sample|churn|house|leak)/)), "load_dataset", {sample});
    else if (wantsData && !ctx.hasDataset) return {steps: [], reply: "Attach a CSV with the 📎 button (or drop it here), or say **load the churn sample** to try a built-in dataset.", suggestions: (ctx.samples || []).map(s => `Load the ${s.id.replace(/_/g, " ")} sample`)};
    const nfproj = (ctx.attachments || []).find(a => a.kind === "nfproj");
    if (nfproj) push(0, "load_example", {name: "@attachment"});

    // target
    const tg = t.match(/\b(?:predict|target(?: column)?(?: is| =|:)?|column to predict(?: is)?|forecast)\s+(?:the\s+)?[`"']?([a-z0-9_ .-]+?)[`"']?(?:\s+(?:column|from|using|with)|[.,!?]|$)/);
    const cols = ctx.columns || [];
    if (tg && cols.length) {
      const want = tg[1].trim().replace(/\s+/g, "_"), col = cols.find(c => lower(c) === want) || cols.find(c => lower(c).replace(/_/g, " ") === tg[1].trim());
      if (col && col !== ctx.target) push(at(/predict|target|forecast/), "set_target", {column: col});
    }

    // 4. model building / editing
    const example = (ctx.examples || []).find(e => wordRe(lower(e)).test(t) || (/\bexample\b/.test(t) && wordRe(lower(e).replace(/_/g, " ")).test(t)));
    if (example && /\b(load|open|show|use|example)\b/.test(t)) push(at(/load|open|show|use|example/), "load_example", {name: example});
    else if (/\b(broken|buggy) (model|example|graph)\b/.test(t) && (ctx.examples || []).includes("broken_skip")) push(0, "load_example", {name: "broken_skip"});
    let editing = false;
    if (ctx.hasModel && !hasBuild) {
      EDIT_PATTERNS.forEach(p => { const i = at(p.re); if (i >= 0) { push(i, "edit_model", {action: p.action}); editing = true; } });
      const act = t.match(/\b(?:use|switch to|change (?:the )?activations? to|replace \w+ with|with)\s+(relu|gelu|silu|swish|mish|leaky ?relu|tanh|sigmoid)\b/);
      if (act) { push(act.index, "edit_model", {action: "set_activation", value: act[1]}); editing = true; }
      const outs = t.match(/\b(?:set|change|make|use)\b.*?\b(\d+)\s*(classes|outputs|categories|labels)\b/) || t.match(/\b(\d+)\s*(classes|outputs)\s+instead\b/);
      if (outs) { push(outs.index, "edit_model", {action: "set_outputs", value: +outs[1]}); editing = true; }
      const ins = t.match(/\b(?:set|change|make|it has|there are|use)\b.*?\b(\d+)\s*(input features|features|inputs|columns)\b/);
      if (ins && !/\bclasses\b/.test(ins[0])) { push(ins.index, "edit_model", {action: "set_inputs", value: +ins[1]}); editing = true; }
    }
    if (!editing && (hasBuild || (ARCH_WORDS.test(t) && /\b(for|with|that|to classify|to predict)\b/.test(t) && !/\b(train|research)\b/.test(t)))) {
      push(Math.max(0, at(BUILD_VERBS)), "build_model", {request: raw});
    }

    // 5. other actions
    if (/\b(fix|repair|resolve|correct)\b/.test(t) && !/\bfixed\b/.test(t)) push(at(/\b(fix|repair|resolve|correct)\b/), "apply_fix", {});
    if (/\b(compile|type-?check|validate|check (it|the model|shapes)|shapes?\b|how many (params|parameters)|parameters|flops)\b/.test(t) && !/cross[- ]?validat/.test(t)) push(at(/compile|check|validate|shape|param|flops/), "compile_model", {});
    if (/\b(code|source|pytorch|python file|\.py)\b/.test(t) && !/\bexport\b/.test(t)) push(at(/code|source|pytorch|python|\.py/), "show_code", {});
    if (/\b(export|download|onnx|deploy|ship|save the model)\b/.test(t)) push(at(/export|download|onnx|deploy|ship|save/), "export_model", {});
    if (/\b(blocks|ops|layers are available|available layers|what layers|building blocks|operators|catalog(ue)?)\b/.test(t) && !steps.length) push(0, "list_blocks", {});
    if (/\b(compare|comparison|difference between)\b.*\b(runs?|models?|experiments?)\b/.test(t)) push(at(/compare|comparison|difference/), "compare_runs", {});
    if (/\b(studio|canvas|drag and drop|visual editor|open it|edit it visually)\b/.test(t)) push(at(/studio|canvas|drag|visual|open it/), "open_studio", {});

    const compete = /\b(kaggle|competitions?|compete|cross[- ]?validat\w*|k[- ]?fold|\d+[- ]fold|out[- ]of[- ]fold|oof|ensembl\w*|stacking|submission(\.csv)?|leaderboard)\b/.test(t) && !askWhat;
    if (compete) {
      if (!ctx.hasDataset && !steps.some(s => s.tool === "load_dataset"))
        return {steps: [], reply: "For Competition mode I need the training data. Attach **train.csv** (add **test.csv** and **sample_submission.csv** to get a submission file), or try a built-in sample:",
          suggestions: (ctx.samples || []).map(s => `Run Competition mode on the ${s.id.replace(/_/g, " ")} sample`)};
      push(at(/kaggle|compet|cross|fold|oof|ensembl|stack|submission|leaderboard/) + 1000, "compete", competeArgs(t));
    }
    const research = !compete && /\b(auto ?research|auto ?ml|research|best model|best possible|find the best|search for the best|experiments|agents|literature)\b/.test(t) && !askWhat;
    const train = /\b(train|fit|learn|predict|classify|forecast)\b/.test(t) && !research && !compete && !askWhat;
    if (research || train) {
      if (!ctx.hasDataset && !steps.some(s => s.tool === "load_dataset")) {
        return {steps: steps.filter(s => s.tool !== "build_model").map(({tool, input}) => ({tool, input})),
          reply: `To ${research ? "run AutoResearch" : "train"}, I need data. Attach a CSV (📎 or drag it in), or pick a built-in sample:`,
          suggestions: (ctx.samples || []).map(s => `${research ? "Run AutoResearch on" : "Train on"} the ${s.id.replace(/_/g, " ")} sample`)};
      }
      if (research) push(at(/research|auto|best|experiments|agents|literature/), "auto_research", {});
      else {
        const ep = t.match(/(\d+)\s*epochs?/), useCurrent = /\b(this|my|current|the) (model|network|graph|architecture)\b/.test(t) || steps.some(s => ["build_model", "edit_model", "load_example"].includes(s.tool));
        push(at(/train|fit|learn|predict|classify|forecast/) + 1000, "train_model", {...(ep ? {epochs: +ep[1]} : {}), use_current_model: useCurrent});
      }
    }

    // after building or editing, compile so the user sees shapes and errors
    const made = steps.filter(s => ["build_model", "edit_model", "load_example"].includes(s.tool));
    if (made.length && !steps.some(s => s.tool === "compile_model") && !steps.some(s => s.tool === "train_model"))
      push(Math.max(...made.map(s => s.i)) + 0.5, "compile_model", {});
    if (steps.some(s => s.tool === "apply_fix") && !steps.some(s => s.tool === "compile_model")) push(9998, "compile_model", {});

    if (!steps.length) {
      const op = findOp(t), concept = findConcept(t);
      if (concept && GLOSSARY[concept]) return {steps: [{tool: "explain", input: {topic: concept}}]};
      if (op) return {steps: [{tool: "explain", input: {topic: op}}]};
      if (ARCH_WORDS.test(t)) return {steps: [{tool: "build_model", input: {request: raw}}, {tool: "compile_model", input: {}}]};
      return {steps: [], reply: "I'm not sure what you'd like me to do with that. I can **build** a model from a description, **edit** the current one (\"make it deeper\", \"add dropout\"), **train** it on your data, run **AutoResearch**, **solve** physics and dynamics problems, or **explain** any concept. Try one of these:"};
    }
    steps.sort((a, b) => a.i - b.i);
    const order = ["load_dataset", "set_target", "load_example", "build_model", "edit_model", "apply_fix", "compile_model", "show_code", "explain", "train_model", "auto_research", "compete", "export_model", "compare_runs", "open_studio", "list_blocks"];
    const stable = steps.map((s, k) => ({...s, k}));
    stable.sort((a, b) => {  // data before models before checks before training: keep the user's order within a phase
      const pa = order.indexOf(a.tool), pb = order.indexOf(b.tool);
      const phase = x => x <= 1 ? 0 : x <= 5 ? 1 : x <= 8 ? 2 : 3;
      return phase(pa) - phase(pb) || a.i - b.i || a.k - b.k;
    });
    return {steps: stable.map(({tool, input}) => ({tool, input}))};
  }

  function helpText(ctx = {}) {
    const lines = [
      "Hi! I'm the **NeuroForge Assistant**. Tell me what you want in plain words, and I'll build, check, train and explain it with you.",
      "",
      "- **Design a model**: _\"a small CNN for 10 classes of 32×32 images\"_ or _\"a graph attention network for 7 classes\"_",
      "- **Edit it**: _\"make it deeper\"_, _\"add dropout\"_, _\"use GELU\"_, _\"fix it\"_, _\"show the code\"_",
      "- **Train on your data**: attach a CSV, or _\"train on the churn sample\"_",
      "- **Let agents find the best model**: _\"run AutoResearch on the houses sample\"_",
      "- **Kaggle-style competitions**: attach train.csv, test.csv and sample_submission.csv and say _\"run competition mode with AUC\"_ (cross-validation, ensembles, a data audit and `submission.csv`)",
      ctx.mode === "server" ? "- **Solve science problems**: _\"solve the heat equation with a PINN\"_, _\"forecast the Lotka-Volterra system with a Neural ODE\"_" : "- **Science models**: _\"build a PINN for the heat equation\"_ (solving it needs the Python app)",
      "- **Learn**: _\"what is overfitting?\"_, _\"explain attention\"_",
      "",
      "Type `/` for commands.",
    ];
    return lines.join("\n");
  }

  /** Next steps to offer as clickable chips. */
  function suggestions(ctx = {}) {
    const s = [];
    if (ctx.running) return ["What does the traffic light mean?", "What is overfitting?"];
    if (ctx.modelErrors) s.push("Fix it", "Why doesn't it compile?");
    if (ctx.hasDataset && !ctx.hasRun) s.push("Train a model", "Run Competition mode", "Run AutoResearch");
    if (ctx.hasRun) s.push("Train the current model", "Compare runs", "Export the model");
    if (ctx.hasModel && !ctx.modelErrors) s.push("Show the code", "Make it deeper", "Add dropout", "Explain this model");
    if (!ctx.hasDataset) s.push("Train on the churn sample");
    if (!ctx.hasModel) s.push("Build a small CNN for 10 classes", "Build a transformer for sequences");
    s.push(ctx.mode === "server" ? "Solve the heat equation with a PINN" : "What is a PINN?");
    s.push("What is overfitting?");
    return [...new Set(s)].slice(0, 5);
  }

  /** Plain-English description of a compiled graph (for "explain this model"). */
  function describeModel(graph, result) {
    if (!graph || !graph.nodes.length) return "There's no model yet.";
    const counts = {};
    graph.nodes.forEach(n => { counts[n.op] = (counts[n.op] || 0) + 1; });
    const has = op => counts[op] > 0, parts = [];
    const fam = has("TransformerBlock") || has("SelfAttention") ? "an attention-based sequence model (Transformer family)"
      : has("LSTM") || has("GRU") ? "a recurrent sequence model"
        : ["GCNConv", "GATConv", "GINConv", "SAGEConv"].some(has) ? "a graph neural network"
          : has("ODEBlock") ? "a Neural ODE classifier" : has("FourierFeatures") || has("Sine") ? "a coordinate network for physics-informed learning (PINN)"
            : has("Conv2D") || has("Conv1D") ? "a convolutional network (CNN)" : "a multi-layer perceptron (MLP)";
    parts.push(`**${graph.name || "This model"}** is ${fam} with ${graph.nodes.length} blocks.`);
    const ins = graph.nodes.filter(n => n.op === "Input").map(n => `\`${n.id}\` [${(n.params.shape || []).join(", ")}]`);
    if (ins.length) parts.push(`It takes ${ins.join(" and ")} per example (plus the batch dimension).`);
    if (result && result.ok) {
      const outs = graph.outputs.map(o => `\`${o}\` [${(result.shapes[o] || []).map(v => v === null ? "B" : v).join(", ")}]`);
      parts.push(`It produces ${outs.join(", ")} and has **${fmtInt(result.cost.params)} parameters** (${fmtInt(result.cost.flops)} FLOPs per example).`);
    } else if (result) parts.push("It does **not** compile yet; ask me to fix it.");
    const extras = [];
    if (has("Dropout")) extras.push("Dropout to fight overfitting");
    if (has("LayerNorm") || has("BatchNorm")) extras.push("normalization for stable training");
    if (has("Add")) extras.push("residual skip connections so gradients flow");
    if (has("PositionalEncoding")) extras.push("positional encoding so word order matters");
    if (extras.length) parts.push("It uses " + extras.join(", ") + ".");
    return parts.join(" ");
  }
  const fmtInt = n => n >= 1e9 ? (n / 1e9).toFixed(2) + "B" : n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e4 ? (n / 1e3).toFixed(1) + "k" : String(n);

  const api = {plan, competeArgs, editModel, blocks, suggestions, helpText, describeModel, findOp, findConcept, GLOSSARY, ACTIVATIONS, fmtInt};
  root.NFAgent = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
