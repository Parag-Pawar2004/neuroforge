/* NeuroForge in-browser engine.
 *
 * A JavaScript port of the Python compiler (validate -> shape inference -> canonicalize -> fusion -> cost ->
 * codegen) plus diagnostics/fixes and the offline copilot. It lets the Studio run with no server, e.g. on
 * GitHub Pages. The Python package stays the source of truth: tests/test_web_engine.py checks this port
 * against it (shapes, diagnostic codes, parameter/FLOP counts and generated code) on every example and on
 * randomly generated graphs.
 *
 * Works in browsers and in Node (module.exports).
 */
(function (root) {
  "use strict";

  const DATA = {ops: [], opsByName: {}, examples: {}};

  // ------------------------------------------------------------------ small utils
  const fmtShape = s => "[" + s.join(", ") + "]";
  const eqShape = (a, b) => a.length === b.length && a.every((d, i) => d === b[i]);
  const clone = x => JSON.parse(JSON.stringify(x));
  const prod = dims => dims.reduce((a, d) => {
    if (typeof d !== "number") throw new ShapeError("NF0201", `cannot take product over symbolic dim '${d}'`);
    return a * d;
  }, 1);
  const numel = s => prod(s.slice(1));
  const IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;
  const PY_KEYWORDS = new Set("False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "));
  const RESERVED = new Set(["self", "torch", "nn", "F", "Model", "Tensor"]);
  // attributes of nn.Module / nn.ModuleDict a node id must not shadow (ids become self.<id>)
  const MODULE_ATTRS = new Set(("T_destination add_module apply bfloat16 buffers call_super_init children compile cpu cuda double dump_patches eval extra_repr float forward get_buffer get_extra_state get_parameter get_submodule half ipu load_state_dict modules mtia named_buffers named_children named_modules named_parameters parameters register_backward_hook register_buffer register_forward_hook register_forward_pre_hook register_full_backward_hook register_full_backward_pre_hook register_load_state_dict_post_hook register_load_state_dict_pre_hook register_module register_parameter register_state_dict_post_hook register_state_dict_pre_hook requires_grad_ set_extra_state set_submodule share_memory smart_apply state_dict to to_empty train training type xpu zero_grad clear items keys pop update values").split(" "));

  function isValidNodeId(name) {
    return typeof name === "string" && IDENT.test(name) && !PY_KEYWORDS.has(name) && !RESERVED.has(name) && !(DATA.moduleAttrs || MODULE_ATTRS).has(name) && !name.startsWith("_");
  }

  /** Python float repr (0.2 -> "0.2", 0 -> "0.0", 1e-5 -> "1e-05"). */
  function pyFloat(x) {
    if (x !== 0 && (Math.abs(x) < 1e-4 || Math.abs(x) >= 1e16)) {
      return x.toExponential().replace(/e([+-])(\d)$/, "e$10$2");
    }
    if (Number.isInteger(x)) return x.toFixed(1);
    return String(x);
  }
  const pyBool = b => (b ? "True" : "False");
  const pyRepr = v => typeof v === "string" ? `'${v}'` : typeof v === "boolean" ? pyBool(v) : Array.isArray(v) ? "[" + v.map(pyRepr).join(", ") + "]" : String(v);

  class ShapeError extends Error {
    constructor(code, message, help) { super(message); this.code = code; this.help = help || null; }
  }

  // ------------------------------------------------------------------ params (from the pydantic JSON schema)
  function schemaTypeOk(v, prop) {
    const variants = prop.anyOf || [prop];
    return variants.some(t => {
      if (t.type === "null") return v === null;
      if (t.type === "integer") return Number.isInteger(v) && typeof v !== "boolean";
      if (t.type === "number") return typeof v === "number" && Number.isFinite(v);
      if (t.type === "boolean") return typeof v === "boolean";
      if (t.type === "array") return Array.isArray(v) && v.every(x => Number.isInteger(x));
      if (t.type === "string") return typeof v === "string";
      return true;
    }) ? variants.find(t => t.type !== "null") || prop : null;
  }

  function parseParams(spec, raw) {
    const schema = spec.schema || {};
    const props = schema.properties || {};
    const errors = [];
    const out = {};
    raw = raw || {};
    for (const k of Object.keys(raw)) if (!(k in props)) errors.push(`${k}: Extra inputs are not permitted`);
    for (const [k, prop] of Object.entries(props)) {
      if (!(k in raw)) {
        if ("default" in prop) out[k] = prop.default;
        else errors.push(`${k}: Field required`);
        continue;
      }
      const v = raw[k];
      const t = schemaTypeOk(v, prop);
      if (!t) { errors.push(`${k}: Input should be a valid ${(prop.anyOf ? prop.anyOf.map(x => x.type).join(" or ") : prop.type)}`); continue; }
      if (t.enum && !t.enum.includes(v)) {
        const opts = t.enum.map(x => `'${x}'`);
        errors.push(`${k}: Input should be ${opts.length > 1 ? opts.slice(0, -1).join(", ") + " or " + opts[opts.length - 1] : opts[0]}`);
        continue;
      }
      if (v !== null && typeof v === "number") {
        if (t.exclusiveMinimum !== undefined && !(v > t.exclusiveMinimum)) errors.push(`${k}: Input should be greater than ${t.exclusiveMinimum}`);
        if (t.minimum !== undefined && !(v >= t.minimum)) errors.push(`${k}: Input should be greater than or equal to ${t.minimum}`);
        if (t.exclusiveMaximum !== undefined && !(v < t.exclusiveMaximum)) errors.push(`${k}: Input should be less than ${t.exclusiveMaximum}`);
        if (t.maximum !== undefined && !(v <= t.maximum)) errors.push(`${k}: Input should be less than or equal to ${t.maximum}`);
      }
      out[k] = v;
    }
    return {params: out, errors};
  }

  // ------------------------------------------------------------------ op shape rules / cost / code templates
  function single(op, ins) {
    if (ins.length !== 1) throw new ShapeError("NF0102", `${op} takes exactly 1 input, got ${ins.length}`);
    return ins[0];
  }
  function requireRank(op, s, ranks) {
    if (!ranks.includes(s.length)) throw new ShapeError("NF0201", `${op} expects a rank-${ranks.join(" or ")} input but got rank ${s.length}: ${fmtShape(s)}`);
  }
  function convOut(size, p, op) {
    if (typeof size !== "number") throw new ShapeError("NF0201", `${op} needs concrete spatial dims`);
    const out = Math.floor((size + 2 * p.padding - p.kernel_size) / p.stride) + 1;
    if (size + 2 * p.padding < p.kernel_size || out <= 0) {
      throw new ShapeError("NF0202", `${op} kernel ${p.kernel_size} (padding ${p.padding}) does not fit a spatial size of ${size}`, "reduce kernel_size, add padding, or remove an earlier pooling/stride");
    }
    return out;
  }
  function elementwise(name) {
    return ins => {
      if (ins.length < 2) throw new ShapeError("NF0102", `${name} needs at least 2 inputs, got ${ins.length}`);
      ins.slice(1).forEach((s, j) => {
        if (!eqShape(s, ins[0])) throw new ShapeError("NF0203", `shape mismatch at ${name}: input 0 is ${fmtShape(ins[0])} but input ${j + 1} is ${fmtShape(s)}`, "make the shapes equal, e.g. with a projection layer on the skip path");
      });
      return ins[0].slice();
    };
  }
  const same = name => ins => single(name, ins).slice();

  const ACT_CLASSES = {ReLU: "ReLU", GELU: "GELU", SiLU: "SiLU", Mish: "Mish", Tanh: "Tanh", Sigmoid: "Sigmoid"};

  const RULES = {
    Input: {
      infer: (ins, p) => {
        if (!p.shape.length || p.shape.some(d => d <= 0)) throw new ShapeError("NF0105", `Input shape must be positive integers, got ${pyRepr(p.shape)}`);
        return ["B", ...p.shape];
      },
      code: () => ({init: null, call: "{a0}"}),
    },
    Dense: {
      infer: (ins, p) => {
        const s = single("Dense", ins); requireRank("Dense", s, [2, 3]);
        if (typeof s[s.length - 1] !== "number") throw new ShapeError("NF0201", "Dense needs a concrete last dimension");
        return [...s.slice(0, -1), p.out_features];
      },
      params: (ins, p) => ins[0][ins[0].length - 1] * p.out_features + (p.bias ? p.out_features : 0),
      flops: (ins, out, p) => 2 * ins[0][ins[0].length - 1] * p.out_features * (out.length > 2 ? prod(out.slice(1, -1)) : 1),
      code: (ins, p) => ({init: `nn.Linear(${ins[0][ins[0].length - 1]}, ${p.out_features}, bias=${pyBool(p.bias)})`, call: "{mod}({a0})"}),
    },
    MaxPool2D: {
      infer: (ins, p) => {
        const s = single("MaxPool2D", ins); requireRank("MaxPool2D", s, [4]);
        const st = p.stride || p.kernel_size;
        return [s[0], s[1], ...s.slice(2).map(d => {
          if (typeof d !== "number" || d < p.kernel_size) throw new ShapeError("NF0202", `MaxPool2D kernel ${p.kernel_size} does not fit spatial size ${d}`);
          return Math.floor((d - p.kernel_size) / st) + 1;
        })];
      },
      code: (ins, p) => ({init: `nn.MaxPool2d(${p.kernel_size}, ${p.stride || p.kernel_size})`, call: "{mod}({a0})"}),
    },
    GlobalAvgPool2D: {
      infer: ins => { const s = single("GlobalAvgPool2D", ins); requireRank("GlobalAvgPool2D", s, [4]); return [s[0], s[1]]; },
      code: () => ({init: "nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())", call: "{mod}({a0})"}),
    },
    BatchNorm: {
      infer: ins => { const s = single("BatchNorm", ins); requireRank("BatchNorm", s, [2, 3, 4]); return s.slice(); },
      params: ins => 2 * ins[0][1],
      flops: (ins, out) => 4 * numel(out),
      code: ins => ({init: `nn.${ins[0].length === 4 ? "BatchNorm2d" : "BatchNorm1d"}(${ins[0][1]})`, call: "{mod}({a0})"}),
    },
    LayerNorm: {
      infer: ins => { const s = single("LayerNorm", ins); requireRank("LayerNorm", s, [2, 3]); return s.slice(); },
      params: ins => 2 * ins[0][ins[0].length - 1],
      flops: (ins, out) => 5 * numel(out),
      code: ins => ({init: `nn.LayerNorm(${ins[0][ins[0].length - 1]})`, call: "{mod}({a0})"}),
    },
    Dropout: {infer: same("Dropout"), code: (ins, p) => ({init: `nn.Dropout(${pyFloat(p.p)})`, call: "{mod}({a0})"})},
    Flatten: {
      infer: ins => { const s = single("Flatten", ins); if (s.length < 2) throw new ShapeError("NF0201", "Flatten needs rank >= 2"); return [s[0], prod(s.slice(1))]; },
      code: () => ({init: "nn.Flatten()", call: "{mod}({a0})"}),
    },
    Identity: {infer: same("Identity"), code: () => ({init: "nn.Identity()", call: "{mod}({a0})"})},
    SelfAttention: {
      infer: (ins, p) => {
        const s = single("SelfAttention", ins); requireRank("SelfAttention", s, [3]);
        const d = s[s.length - 1];
        if (typeof d !== "number" || d % p.heads !== 0) throw new ShapeError("NF0205", `SelfAttention embedding dim ${d} is not divisible by heads=${p.heads}`, `choose heads that divide ${d}`);
        return s.slice();
      },
      params: ins => { const d = ins[0][2]; return 4 * d * d + 4 * d; },
      flops: (ins, out) => { const t = prod(out.slice(1, -1)), d = out[out.length - 1]; return 8 * t * d * d + 4 * t * t * d; },
      code: (ins, p) => ({init: `SelfAttention(${ins[0][ins[0].length - 1]}, ${p.heads})`, call: "{mod}({a0})"}),
    },
    Add: {infer: elementwise("Add"), flops: (ins, out) => numel(out) * (ins.length - 1), code: () => ({init: null, call: "{plus}"})},
    Multiply: {infer: elementwise("Multiply"), flops: (ins, out) => numel(out) * (ins.length - 1), code: () => ({init: null, call: "{times}"})},
    Concat: {
      infer: (ins, p) => {
        if (ins.length < 2) throw new ShapeError("NF0102", `Concat needs at least 2 inputs, got ${ins.length}`);
        const first = ins[0];
        if (p.axis >= first.length) throw new ShapeError("NF0204", `Concat axis ${p.axis} out of range for ${fmtShape(first)}`);
        let total = 0;
        ins.forEach((s, i) => {
          if (s.length !== first.length || s.some((d, k) => k !== p.axis && d !== first[k])) {
            throw new ShapeError("NF0204", `Concat inputs differ outside axis ${p.axis}: input 0 is ${fmtShape(first)}, input ${i} is ${fmtShape(s)}`);
          }
          total += s[p.axis];
        });
        const out = first.slice(); out[p.axis] = total; return out;
      },
      code: (ins, p) => ({init: null, call: `torch.cat({list}, dim=${p.axis})`}),
    },
    LeakyReLU: {infer: same("LeakyReLU"), code: (ins, p) => ({init: `nn.LeakyReLU(${pyFloat(p.negative_slope)})`, call: "{mod}({a0})"})},
  };
  for (const op of ["Conv1D", "Conv2D"]) {
    const rank = op === "Conv1D" ? 3 : 4, cls = op === "Conv1D" ? "Conv1d" : "Conv2d";
    RULES[op] = {
      infer: (ins, p) => { const s = single(op, ins); requireRank(op, s, [rank]); return [s[0], p.out_channels, ...s.slice(2).map(d => convOut(d, p, op))]; },
      params: (ins, p) => ins[0][1] * p.out_channels * p.kernel_size ** (rank - 2) + (p.bias ? p.out_channels : 0),
      flops: (ins, out, p) => 2 * ins[0][1] * p.kernel_size ** (out.length - 2) * prod(out.slice(1)),
      code: (ins, p) => ({init: `nn.${cls}(${ins[0][1]}, ${p.out_channels}, kernel_size=${p.kernel_size}, stride=${p.stride}, padding=${p.padding}, bias=${pyBool(p.bias)})`, call: "{mod}({a0})"}),
    };
  }
  // ---- advanced ops (mirror src/neuroforge/ops/advanced.py)
  const last = s => s[s.length - 1];
  const concreteLast = (op, s) => { const d = last(s); if (typeof d !== "number") throw new ShapeError("NF0201", `${op} needs a concrete last dimension`); return d; };
  const positions = s => (s.length > 2 ? prod(s.slice(1, -1)) : 1);
  RULES.TransformerBlock = {
    infer: (ins, p) => {
      const s = single("TransformerBlock", ins); requireRank("TransformerBlock", s, [3]);
      const d = concreteLast("TransformerBlock", s);
      if (d % p.heads) throw new ShapeError("NF0205", `TransformerBlock embedding dim ${d} is not divisible by heads=${p.heads}`, `choose heads that divide ${d}`);
      return s.slice();
    },
    params: (ins, p) => { const d = last(ins[0]), h = d * p.mlp_ratio; return 4 * d * d + 8 * d + 2 * d * h + h + d; },
    flops: (ins, out, p) => { const t = prod(out.slice(1, -1)), d = last(out); return 8 * t * d * d + 4 * t * t * d + 4 * t * d * d * p.mlp_ratio; },
    code: (ins, p) => ({init: `TransformerBlock(${last(ins[0])}, ${p.heads}, ${p.mlp_ratio}, ${pyFloat(p.dropout)})`, call: "{mod}({a0})"}),
  };
  RULES.PositionalEncoding = {
    infer: ins => {
      const s = single("PositionalEncoding", ins); requireRank("PositionalEncoding", s, [3]);
      if (typeof s[1] !== "number") throw new ShapeError("NF0201", "PositionalEncoding needs a concrete sequence length");
      concreteLast("PositionalEncoding", s); return s.slice();
    },
    flops: (ins, out) => numel(out),
    code: ins => ({init: `PositionalEncoding(${ins[0][1]}, ${ins[0][2]})`, call: "{mod}({a0})"}),
  };
  for (const kind of ["LSTM", "GRU"]) {
    const gates = kind === "LSTM" ? 4 : 3;
    RULES[kind] = {
      infer: (ins, p) => { const s = single(kind, ins); requireRank(kind, s, [3]); concreteLast(kind, s); return p.return_sequences ? [s[0], s[1], p.hidden] : [s[0], p.hidden]; },
      params: (ins, p) => gates * (ins[0][2] * p.hidden + p.hidden * p.hidden + 2 * p.hidden),
      flops: (ins, out, p) => 2 * ins[0][1] * gates * (ins[0][2] * p.hidden + p.hidden * p.hidden),
      code: (ins, p) => ({init: `Recurrent('${kind}', ${last(ins[0])}, ${p.hidden}, ${pyBool(p.return_sequences)})`, call: "{mod}({a0})"}),
    };
  }
  RULES.MeanPool = {
    infer: ins => { const s = single("MeanPool", ins); requireRank("MeanPool", s, [3]); return [s[0], s[2]]; },
    flops: ins => numel(ins[0]),
    code: () => ({init: null, call: "{a0}.mean(dim=1)"}),
  };
  RULES.FourierFeatures = {
    infer: (ins, p) => { const s = single("FourierFeatures", ins); requireRank("FourierFeatures", s, [2]); concreteLast("FourierFeatures", s); return [s[0], 2 * p.features]; },
    flops: (ins, out, p) => 2 * last(ins[0]) * p.features + 2 * p.features,
    code: (ins, p) => ({init: `FourierFeatures(${last(ins[0])}, ${p.features}, ${pyFloat(p.scale)})`, call: "{mod}({a0})"}),
  };
  RULES.Sine = {infer: same("Sine"), flops: (ins, out) => numel(out), code: (ins, p) => ({init: `Sine(${pyFloat(p.w0)})`, call: "{mod}({a0})"})};
  RULES.ODEBlock = {
    infer: ins => { const s = single("ODEBlock", ins); requireRank("ODEBlock", s, [2, 3]); concreteLast("ODEBlock", s); return s.slice(); },
    params: (ins, p) => { const d = last(ins[0]); return 2 * d * p.hidden + p.hidden + d; },
    flops: (ins, out, p) => p.steps * (p.method === "rk4" ? 4 : 1) * positions(out) * 4 * last(out) * p.hidden,
    code: (ins, p) => ({init: `ODEBlock(${last(ins[0])}, ${p.hidden}, ${p.steps}, '${p.method}')`, call: "{mod}({a0})"}),
  };
  const GRAPH_PARAMS = {
    GCNConv: (f, o) => f * o + o,
    SAGEConv: (f, o) => 2 * f * o + o,
    GINConv: (f, o) => f * o + o + o * o + o + 1,
    GATConv: (f, o) => f * o + 3 * o,
  };
  const GRAPH_FLOPS = {
    GCNConv: (n, f, o) => 2 * n * f * o + 2 * n * n * o,
    SAGEConv: (n, f, o) => 2 * n * n * f + 4 * n * f * o,
    GINConv: (n, f, o) => 2 * n * n * f + 2 * n * f * o + 2 * n * o * o,
    GATConv: (n, f, o) => 2 * n * f * o + 4 * n * n * o,
  };
  for (const op of Object.keys(GRAPH_PARAMS)) {
    RULES[op] = {
      infer: (ins, p) => {
        if (ins.length !== 2) throw new ShapeError("NF0102", `${op} takes 2 inputs (node features, adjacency), got ${ins.length}`, "connect node features to port 0 and the [N, N] adjacency matrix to port 1");
        const [x, adj] = ins; requireRank(op, x, [3]);
        const n = x[1];
        if (adj.length !== 3 || adj[1] !== n || adj[2] !== n) throw new ShapeError("NF0206", `${op} adjacency must be [B, ${n}, ${n}] to match ${n} nodes, got ${fmtShape(adj)}`, "port 1 takes the adjacency matrix; check the inputs aren't swapped");
        concreteLast(op, x);
        if (op === "GATConv" && p.out_features % p.heads) throw new ShapeError("NF0205", `GATConv out_features ${p.out_features} is not divisible by heads=${p.heads}`, `choose heads that divide ${p.out_features}`);
        return [x[0], x[1], p.out_features];
      },
      params: (ins, p) => GRAPH_PARAMS[op](last(ins[0]), p.out_features),
      flops: (ins, out, p) => GRAPH_FLOPS[op](ins[0][1], ins[0][2], p.out_features),
      code: (ins, p) => ({init: `${op}(${last(ins[0])}, ${p.out_features}${op === "GATConv" ? ", " + p.heads : ""})`, call: "{mod}({a0}, {a1})"}),
    };
  }

  for (const [op, cls] of Object.entries(ACT_CLASSES)) {
    RULES[op] = {infer: same(op), flops: (ins, out) => numel(out), code: () => ({init: `nn.${cls}()`, call: "{mod}({a0})"})};
  }

  // ------------------------------------------------------------------ diagnostics
  const diag = (code, severity, message, extra = {}) => ({code, severity, message, nodes: [], edges: [], notes: [], help: null, fix: null, ...extra});
  const error = (c, m, e) => diag(c, "error", m, e);
  const warning = (c, m, e) => diag(c, "warning", m, e);
  const info = (c, m, e) => diag(c, "info", m, e);

  function describePatch(op) {
    const ref = p => (p.port === 0 ? p.node : `${p.node}:${p.port}`);
    if (op.kind === "add_node") return `+ node ${op.node.id} = ${op.node.op}(${Object.entries(op.node.params).map(([k, v]) => `${k}=${pyRepr(v)}`).join(", ")})`;
    if (op.kind === "remove_node") return `- node ${op.node_id}`;
    if (op.kind === "add_edge") return `+ edge ${ref(op.edge.src)} -> ${ref(op.edge.dst)}`;
    if (op.kind === "remove_edge") return `- edge ${ref(op.edge.src)} -> ${ref(op.edge.dst)}`;
    if (op.kind === "set_param") return `~ ${op.node_id}.${op.key} = ${pyRepr(op.value)}`;
    if (op.kind === "set_outputs") return `~ outputs = ${pyRepr(op.outputs)}`;
    return op.kind;
  }

  function render(d) {
    const out = [`${d.severity}[${d.code}]: ${d.message}`];
    d.notes.forEach((n, i) => out.push(`  ${i === d.notes.length - 1 && !d.help ? "└─" : "├─"} ${n}`));
    if (d.help) out.push(`  = help: ${d.help}`);
    if (d.fix) out.push(`  = fix available: ${d.fix.description}`);
    return out.join("\n");
  }

  // ------------------------------------------------------------------ graph helpers
  const edge = (src, dst, port = 0) => ({src: {node: src, port: 0}, dst: {node: dst, port}});
  const nodeMap = g => Object.fromEntries(g.nodes.map(n => [n.id, n]));
  const incoming = (g, id) => g.edges.filter(e => e.dst.node === id).sort((a, b) => a.dst.port - b.dst.port);
  const outgoing = (g, id) => g.edges.filter(e => e.src.node === id);
  function uniqueId(g, base) {
    const taken = new Set(g.nodes.map(n => n.id));
    if (!taken.has(base) && isValidNodeId(base)) return base;
    let i = 1; while (taken.has(`${base}_${i}`)) i++;
    return `${base}_${i}`;
  }
  function normalizeGraph(raw) {
    let g = raw && raw.graph && !raw.nodes ? raw.graph : raw;
    g = clone(g || {});
    const v = g.ir_version === undefined ? 1 : g.ir_version;
    if (v > 2) throw new Error(`IR version ${v} is newer than this NeuroForge (2); please upgrade`);
    if (v === 1) {
      (g.nodes || []).forEach(n => { if (n.type && !n.op) { n.op = n.type; delete n.type; } });
      g.edges = (g.edges || []).map(e => Array.isArray(e) ? edge(e[0], e[1], e[2] || 0) : e);
    }
    return {
      ir_version: 2, name: g.name || "model", inputs: g.inputs || [], outputs: g.outputs || [],
      nodes: (g.nodes || []).map(n => ({id: n.id, op: n.op, params: n.params || {}, label: n.label ?? null, ui_position: n.ui_position ?? null, tune: n.tune || {}})),
      edges: (g.edges || []).map(e => ({src: {node: e.src.node, port: e.src.port || 0}, dst: {node: e.dst.node, port: e.dst.port || 0}})),
      meta: g.meta || {},
    };
  }

  function applyFix(graph, fix) {
    const g = clone(graph);
    const sameEdge = (a, b) => a.src.node === b.src.node && a.src.port === b.src.port && a.dst.node === b.dst.node && a.dst.port === b.dst.port;
    for (const op of fix.ops) {
      if (op.kind === "add_node") g.nodes.push({label: null, ui_position: null, tune: {}, ...clone(op.node)});
      else if (op.kind === "remove_node") { g.nodes = g.nodes.filter(n => n.id !== op.node_id); g.edges = g.edges.filter(e => e.src.node !== op.node_id && e.dst.node !== op.node_id); }
      else if (op.kind === "add_edge") g.edges.push(clone(op.edge));
      else if (op.kind === "remove_edge") g.edges = g.edges.filter(e => !sameEdge(e, op.edge));
      else if (op.kind === "set_param") g.nodes.forEach(n => { if (n.id === op.node_id) n.params[op.key] = op.value; });
      else if (op.kind === "set_outputs") g.outputs = op.outputs.slice();
    }
    return g;
  }

  function reroute(src, dst, port, node) {
    return [
      {kind: "remove_edge", edge: edge(src, dst, port)},
      {kind: "add_node", node},
      {kind: "add_edge", edge: edge(src, node.id)},
      {kind: "add_edge", edge: edge(node.id, dst, port)},
    ];
  }

  function suggestMergeProjection(g, nid, inShapes) {
    const target = inShapes[0];
    const ops = [], taken = new Set();
    for (let port = 1; port < inShapes.length; port++) {
      const shp = inShapes[port];
      if (eqShape(shp, target)) continue;
      if (shp.length !== target.length) return null;
      const src = incoming(g, nid)[port].src.node;
      let id = uniqueId(g, `${src}_proj`);
      while (taken.has(id)) id += "_x";
      taken.add(id);
      let proj;
      if (target.length === 4) {
        const [hIn, hOut, wIn, wOut] = [shp[2], target[2], shp[3], target[3]];
        const stride = Math.floor(hIn / hOut);
        if (stride < 1 || Math.floor(hIn / stride) !== hOut || Math.floor(wIn / stride) !== wOut) return null;
        proj = {id, op: "Conv2D", params: {out_channels: target[1], kernel_size: 1, stride}, label: null, ui_position: null, tune: {}};
      } else if (target.length === 2 || target.length === 3) {
        if (!eqShape(shp.slice(1, -1), target.slice(1, -1))) return null;
        proj = {id, op: "Dense", params: {out_features: target[target.length - 1]}, label: null, ui_position: null, tune: {}};
      } else return null;
      ops.push(...reroute(src, nid, port, proj));
    }
    if (!ops.length) return null;
    const first = ops.find(o => o.kind === "add_node").node;
    const what = first.op === "Conv2D" ? `1x1 Conv2D(${first.params.out_channels}, stride=${first.params.stride})` : `Dense(${first.params.out_features})`;
    return {description: `insert a projection (${what}) on the mismatched path`, ops};
  }

  function suggestFlatten(g, nid) {
    const inc = incoming(g, nid);
    if (inc.length !== 1) return null;
    const src = inc[0].src.node;
    return {description: "insert an explicit Flatten before this layer", ops: reroute(src, nid, 0, {id: uniqueId(g, `${src}_flatten`), op: "Flatten", params: {}, label: null, ui_position: null, tune: {}})};
  }

  // ------------------------------------------------------------------ passes
  function findCycle(g) {
    const ids = new Set(g.nodes.map(n => n.id));
    const adj = {}; ids.forEach(i => adj[i] = []);
    g.edges.forEach(e => { if (ids.has(e.src.node) && ids.has(e.dst.node)) adj[e.src.node].push(e.dst.node); });
    const color = {}, stack = [];
    ids.forEach(i => color[i] = 0);
    const dfs = u => {
      color[u] = 1; stack.push(u);
      for (const v of adj[u]) {
        if (color[v] === 1) return [...stack.slice(stack.indexOf(v)), v];
        if (color[v] === 0) { const f = dfs(v); if (f) return f; }
      }
      stack.pop(); color[u] = 2; return null;
    };
    for (const n of [...ids].sort()) if (color[n] === 0) { const c = dfs(n); if (c) return c; }
    return null;
  }

  function topoOrder(g) {
    const ids = g.nodes.map(n => n.id), indeg = {}, adj = {};
    ids.forEach(i => { indeg[i] = 0; adj[i] = []; });
    g.edges.forEach(e => { adj[e.src.node].push(e.dst.node); indeg[e.dst.node]++; });
    const ready = ids.filter(i => indeg[i] === 0), order = [];
    while (ready.length) {
      const u = ready.shift(); order.push(u);
      adj[u].forEach(v => { if (--indeg[v] === 0) ready.push(v); });
    }
    return order;
  }

  function validate(g) {
    const diags = [], ids = new Set();
    g.nodes.forEach(n => {
      if (!isValidNodeId(n.id)) diags.push(error("NF0105", `invalid node id '${n.id}': must be a non-reserved Python identifier`, {nodes: [String(n.id)]}));
      if (ids.has(n.id)) diags.push(error("NF0106", `duplicate node id '${n.id}'`, {nodes: [n.id]}));
      ids.add(n.id);
    });
    const specs = {};
    g.nodes.forEach(n => {
      const spec = DATA.opsByName[n.op];
      if (!spec) { diags.push(error("NF0104", `unknown op '${n.op}' at node '${n.id}'`, {nodes: [n.id], help: "available ops: " + Object.keys(DATA.opsByName).sort().join(", ")})); return; }
      specs[n.id] = spec;
      const {errors} = parseParams(spec, n.params);
      if (errors.length) diags.push(error("NF0105", `invalid parameters for ${n.op} node '${n.id}'`, {nodes: [n.id], notes: errors}));
    });
    let edgeOk = true;
    g.edges.forEach(e => {
      [[e.src, "source"], [e.dst, "destination"]].forEach(([ref, role]) => {
        if (!ids.has(ref.node)) { edgeOk = false; diags.push(error("NF0107", `edge ${e.src.node} -> ${e.dst.node} has unknown ${role} '${ref.node}'`, {edges: [{src: e.src.node, dst: e.dst.node, dst_port: e.dst.port}]})); }
      });
      if (e.src.port !== 0 && ids.has(e.src.node)) diags.push(error("NF0110", `node '${e.src.node}' has a single output; port ${e.src.port} does not exist`, {nodes: [e.src.node]}));
    });
    const nm = nodeMap(g);
    if (!g.inputs.length) diags.push(error("NF0108", "graph declares no inputs"));
    if (!g.outputs.length) diags.push(error("NF0108", "graph declares no outputs"));
    g.inputs.forEach(i => {
      if (!nm[i]) diags.push(error("NF0108", `declared input '${i}' does not exist`, {nodes: [i]}));
      else if (nm[i].op !== "Input") diags.push(error("NF0108", `declared input '${i}' is not an Input op`, {nodes: [i]}));
    });
    g.nodes.forEach(n => { if (n.op === "Input" && !g.inputs.includes(n.id)) diags.push(error("NF0108", `Input node '${n.id}' is not listed in graph.inputs`, {nodes: [n.id]})); });
    g.outputs.forEach(o => { if (!nm[o]) diags.push(error("NF0108", `declared output '${o}' does not exist`, {nodes: [o]})); });

    if (edgeOk) {
      g.nodes.forEach(n => {
        const spec = specs[n.id]; if (!spec) return;
        const inc = g.edges.filter(e => e.dst.node === n.id), ports = inc.map(e => e.dst.port);
        [...new Set(ports.filter(p => ports.filter(q => q === p).length > 1))].sort((a, b) => a - b).forEach(p => {
          diags.push(error("NF0109", `port ${p} of node '${n.id}' has more than one incoming edge`, {nodes: [n.id], edges: inc.filter(e => e.dst.port === p).map(e => ({src: e.src.node, dst: n.id, dst_port: p}))}));
        });
        const uniq = [...new Set(ports)].sort((a, b) => a - b), count = uniq.length;
        if (count < spec.min_inputs || (spec.max_inputs !== null && count > spec.max_inputs)) {
          const want = spec.max_inputs === spec.min_inputs ? `${spec.min_inputs}` : spec.max_inputs === null ? `at least ${spec.min_inputs}` : `${spec.min_inputs}-${spec.max_inputs}`;
          diags.push(error("NF0102", `${n.op} node '${n.id}' takes ${want} input(s) but has ${count}`, {nodes: [n.id], help: count < spec.min_inputs ? "connect the missing inputs" : null}));
        } else if (uniq.some((p, i) => p !== i)) {
          diags.push(error("NF0102", `node '${n.id}' has non-contiguous input ports ${pyRepr(uniq)}`, {nodes: [n.id]}));
        }
      });
      const cycle = findCycle(g);
      if (cycle) {
        diags.push(error("NF0101", "graph contains a cycle", {nodes: [...new Set(cycle)].sort(), notes: [cycle.join(" -> ")], help: "neural graphs must be acyclic; remove one of the edges on the cycle"}));
      } else if (g.outputs.every(o => nm[o])) {
        const reach = new Set(g.outputs), frontier = [...g.outputs];
        while (frontier.length) {
          const u = frontier.pop();
          g.edges.forEach(e => { if (e.dst.node === u && !reach.has(e.src.node)) { reach.add(e.src.node); frontier.push(e.src.node); } });
        }
        g.nodes.forEach(n => { if (!reach.has(n.id)) diags.push(warning("NF0103", `node '${n.id}' does not contribute to any output`, {nodes: [n.id], help: "connect it to an output or delete it"})); });
      }
    }
    return diags;
  }

  function inferShapes(g) {
    const shapes = {}, diags = [], nm = nodeMap(g);
    for (const nid of topoOrder(g)) {
      const node = nm[nid], inc = incoming(g, nid);
      if (inc.some(e => !(e.src.node in shapes))) continue;
      const inShapes = inc.map(e => shapes[e.src.node]);
      const {params} = parseParams(DATA.opsByName[node.op], node.params);
      try {
        shapes[nid] = RULES[node.op].infer(inShapes, params);
      } catch (exc) {
        if (!(exc instanceof ShapeError)) throw exc;
        diags.push(shapeDiag(g, nid, node.op, inShapes, exc));
      }
    }
    return {shapes, diags};
  }

  function shapeDiag(g, nid, op, inShapes, exc) {
    const inc = incoming(g, nid);
    const notes = inc.map((e, i) => `input ${i} from "${e.src.node}": ${fmtShape(inShapes[i])}`);
    let code = exc.code, fix = null, message = exc.message, help = exc.help;
    if (code === "NF0203") fix = suggestMergeProjection(g, nid, inShapes);
    else if (code === "NF0201" && op === "Dense" && inShapes.length && inShapes[0].length > 3) {
      code = "NF0210"; fix = suggestFlatten(g, nid);
      message = `Dense at '${nid}' received a rank-${inShapes[0].length} tensor ${fmtShape(inShapes[0])}; it needs a flat vector`;
      help = "flatten the feature map before the Dense layer";
    }
    return error(code, code === "NF0210" || message.includes(`"${nid}"`) ? message : `${message} (node "${nid}")`, {
      nodes: [nid], edges: inc.map(e => ({src: e.src.node, dst: nid, dst_port: e.dst.port})), notes,
      help: help || (fix ? fix.description : null), fix,
    });
  }

  function isNoop(g, nid) {
    const n = nodeMap(g)[nid];
    if (n.op === "Identity") return "Identity";
    if (n.op === "Dropout" && Number(n.params.p ?? 0.2) === 0) return "Dropout(p=0)";
    if (n.op === "Flatten") { const inc = incoming(g, nid); if (inc.length && nodeMap(g)[inc[0].src.node].op === "Flatten") return "Flatten after Flatten"; }
    return null;
  }

  function canonicalize(graph) {
    const g = clone(graph), diags = [];
    let changed = true;
    while (changed) {
      changed = false;
      for (const n of g.nodes.slice()) {
        const why = isNoop(g, n.id); if (!why) continue;
        const inc = incoming(g, n.id); if (inc.length !== 1) continue;
        const src = inc[0].src;
        g.edges = g.edges.filter(e => e.dst.node !== n.id).map(e => (e.src.node === n.id ? {src: clone(src), dst: e.dst} : e));
        g.outputs = g.outputs.map(o => (o === n.id ? src.node : o));
        g.nodes = g.nodes.filter(m => m.id !== n.id);
        diags.push(info("NF0304", `removed no-op node '${n.id}' (${why})`, {nodes: [n.id]}));
        changed = true; break;
      }
    }
    return {graph: g, diags};
  }

  const FUSE_ACTS = new Set(["ReLU", "SiLU", "GELU", "LeakyReLU", "Sigmoid", "Tanh", "Mish"]);
  function findFusions(g) {
    const nm = nodeMap(g), chains = [];
    g.nodes.forEach(n => {
      if (n.op !== "Conv1D" && n.op !== "Conv2D") return;
      const chain = [n.id]; let cur = n.id;
      for (const want of ["BatchNorm", null]) {
        const outs = outgoing(g, cur);
        if (outs.length !== 1 || g.outputs.includes(cur)) break;
        const nxt = nm[outs[0].dst.node];
        if (want === "BatchNorm" && nxt.op === "BatchNorm") { chain.push(nxt.id); cur = nxt.id; }
        else if (want === null && FUSE_ACTS.has(nxt.op)) chain.push(nxt.id);
        else break;
      }
      if (chain.length >= 2) chains.push(chain);
    });
    return chains;
  }

  function analyzeCost(g, shapes, nRows) {
    const cost = {params: 0, flops: 0, activation_bytes: 0, per_node: {}};
    g.nodes.forEach(node => {
      if (!(node.id in shapes)) return;
      const rule = RULES[node.op], {params} = parseParams(DATA.opsByName[node.op], node.params);
      const ins = incoming(g, node.id).map(e => shapes[e.src.node]), out = shapes[node.id];
      const nc = {
        params: ins.length && rule.params ? rule.params(ins, params) : 0,
        flops: ins.length && rule.flops ? rule.flops(ins, out, params) : 0,
        activation_bytes: numel(out) * 4,
      };
      cost.per_node[node.id] = nc;
      cost.params += nc.params; cost.flops += nc.flops; cost.activation_bytes += nc.activation_bytes;
    });
    const diags = [];
    if (nRows && cost.params > 10 * nRows) diags.push(warning("NF0301", `this model has ${cost.params.toLocaleString("en-US")} parameters for ${nRows.toLocaleString("en-US")} training rows; it will likely overfit`, {help: "shrink the layers, add Dropout/weight decay, or use a pretrained backbone"}));
    if (cost.activation_bytes > 64 * 1024 * 1024) diags.push(warning("NF0302", `activations need ${Math.round(cost.activation_bytes / 2 ** 20)} MiB per sample; training will need a very small batch size`));
    return {cost, diags};
  }

  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  function compileGraph(rawGraph, nRows) {
    const t0 = now(), timings = {};
    let t = t0;
    const lap = name => { const n = now(); timings[name] = +(n - t).toFixed(3); t = n; };
    const graph = normalizeGraph(rawGraph);
    const out = (g, diags, shapes = {}, cost = {params: 0, flops: 0, activation_bytes: 0, per_node: {}}, fusions = []) => {
      timings.total = +(now() - t0).toFixed(3);
      const ok = !diags.some(d => d.severity === "error");
      return {ok, graph: g, shapes, cost, fusions, diagnostics: diags.map(d => ({...d, rendered: render(d)})), timings_ms: timings};
    };
    let diags = validate(graph);
    lap("validate");
    if (diags.some(d => d.severity === "error")) return out(graph, diags);
    const inferred = inferShapes(graph);
    diags = diags.concat(inferred.diags);
    let shapes = inferred.shapes;
    lap("infer");
    if (diags.some(d => d.severity === "error")) return out(graph, diags, shapes);
    const canon = canonicalize(graph);
    diags = diags.concat(canon.diags);
    if (canon.diags.length) { const again = inferShapes(canon.graph); shapes = again.shapes; diags = diags.concat(again.diags); }
    lap("canonicalize");
    const fusions = findFusions(canon.graph);
    if (fusions.length) diags.push(info("NF0305", `${fusions.length} fusable chain(s) found (ONNX Runtime fuses these at load time)`, {nodes: fusions.flat(), notes: fusions.map(c => c.join(" -> "))}));
    lap("fusion");
    const c = analyzeCost(canon.graph, shapes, nRows);
    diags = diags.concat(c.diags);
    lap("cost");
    return out(canon.graph, diags, shapes, c.cost, fusions);
  }

  // ------------------------------------------------------------------ content hash + codegen (mirrors source_gen.py)
  function pyJson(v) {  // json.dumps(sort_keys=True) with Python's default separators
    if (v === null || v === undefined) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") return Number.isInteger(v) && Math.abs(v) < 2 ** 53 ? String(v) : pyFloat(v);
    if (typeof v === "string") return JSON.stringify(v).replace(/[\u007f-￿]/g, c => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
    if (Array.isArray(v)) return "[" + v.map(pyJson).join(", ") + "]";
    return "{" + Object.keys(v).sort().map(k => pyJson(k) + ": " + pyJson(v[k])).join(", ") + "}";
  }
  function cmpTuple(a, b) {
    for (let i = 0; i < a.length; i++) { if (a[i] < b[i]) return -1; if (a[i] > b[i]) return 1; }
    return 0;
  }
  async function sha256Hex(text) {
    const c = root.crypto && root.crypto.subtle ? root.crypto : (typeof require !== "undefined" ? require("crypto").webcrypto : null);
    if (c && c.subtle) {
      const buf = await c.subtle.digest("SHA-256", new TextEncoder().encode(text));
      return [...new Uint8Array(buf)].map(b => b.toString(16).padStart(2, "0")).join("");
    }
    let h = 2166136261; for (const ch of text) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;  // non-secure fallback
    return h.toString(16).padStart(16, "0");
  }
  async function contentHash(g) {
    const payload = {
      inputs: g.inputs, outputs: g.outputs,
      nodes: g.nodes.map(n => ({id: n.id, op: n.op, params: n.params})).sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)),
      edges: g.edges.map(e => [e.src.node, e.src.port, e.dst.node, e.dst.port]).sort(cmpTuple),
    };
    return (await sha256Hex(pyJson(payload))).slice(0, 16);
  }


  function formatCall(tpl, mod, args) {
    const keys = {mod, args: args.join(", "), plus: args.join(" + "), times: args.join(" * "), list: "[" + args.join(", ") + "]"};
    args.forEach((a, i) => keys["a" + i] = a);
    return tpl.replace(/\{(\w+)\}/g, (m, k) => (k in keys ? keys[k] : m));
  }

  /** Unformatted source, character-identical to Python's generate_source(..., format_code=False). */
  async function generateSource(g, shapes) {
    const nm = nodeMap(g), init = [], fwd = [];
    const preludes = new Set();
    for (const nid of topoOrder(g)) {
      const node = nm[nid];
      if (node.op === "Input") continue;
      const {params} = parseParams(DATA.opsByName[node.op], node.params);
      const srcs = incoming(g, nid).map(e => e.src.node);
      const tpl = RULES[node.op].code(srcs.map(s => shapes[s]), params);
      const pre = DATA.opsByName[node.op].prelude;
      if (pre) preludes.add(pre);
      if (tpl.init !== null) init.push(`self.${nid} = ${tpl.init}`);
      fwd.push(`${nid} = ${formatCall(tpl.call, "self." + nid, srcs)}  # ${fmtShape(shapes[nid])}${node.label ? "  # " + node.label : ""}`);
    }
    const inArgs = g.inputs.map(i => `${i}: torch.Tensor`).join(", ");
    const ret = g.outputs.length === 1 ? "torch.Tensor" : "tuple[torch.Tensor, ...]";
    const smoke = g.inputs.map(i => `torch.randn(2, ${shapes[i].slice(1).join(", ")})`).join(", ");
    let lines = [`"""${g.name}: generated by NeuroForge (graph hash ${await contentHash(g)})."""`, "", "import torch", "from torch import nn", ""];
    [...preludes].sort().forEach(name => lines.push(DATA.preludes[name]));
    lines = lines.concat(["", "class Model(nn.Module):", "    def __init__(self) -> None:", "        super().__init__()"]);
    lines = lines.concat(init.length ? init.map(l => "        " + l) : ["        pass"]);
    lines = lines.concat(["", `    def forward(self, ${inArgs}) -> ${ret}:`], fwd.map(l => "        " + l));
    lines = lines.concat([`        return ${g.outputs.join(", ")}`, "", "", 'if __name__ == "__main__":',
      "    model = Model().eval()", `    out = model(${smoke})`,
      '    print("ok", [tuple(o.shape) for o in out] if isinstance(out, tuple) else tuple(out.shape))', ""]);
    return lines.join("\n");
  }

  // ------------------------------------------------------------------ recommender + offline copilot (mirror recommender.py / copilot.py)
  const N = (id, op, params = {}) => ({id, op, params, label: null, ui_position: null, tune: {}});

  function mlpGraph(nFeatures, outFeatures, hidden, {dropout = 0.2, residual = false, activation = "GELU", norm = null, name = "mlp"} = {}) {
    const nodes = [N("x", "Input", {shape: [nFeatures]})], edges = [];
    let cur = "x", curW = nFeatures;
    hidden.forEach((w, i) => {
      const d = `fc${i + 1}`, a = `act${i + 1}`;
      nodes.push(N(d, "Dense", {out_features: w}), N(a, activation));
      edges.push(edge(cur, d), edge(d, a));
      let last = a;
      if (norm) { const n = `norm${i + 1}`; nodes.push(N(n, norm)); edges.push(edge(last, n)); last = n; }
      if (dropout > 0) { const dr = `drop${i + 1}`; nodes.push(N(dr, "Dropout", {p: dropout})); edges.push(edge(last, dr)); last = dr; }
      if (residual && curW === w && cur !== "x") { const add = `res${i + 1}`; nodes.push(N(add, "Add")); edges.push(edge(last, add, 0), edge(cur, add, 1)); last = add; }
      cur = last; curW = w;
    });
    nodes.push(N("out", "Dense", {out_features: outFeatures}));
    edges.push(edge(cur, "out"));
    return {ir_version: 2, name, inputs: ["x"], outputs: ["out"], nodes, edges, meta: {}};
  }

  function cnnGraph(channels, size, nClasses, width = 16, name = "small_cnn") {
    const nodes = [N("x", "Input", {shape: [channels, size, size]}), N("conv1", "Conv2D", {out_channels: width, kernel_size: 3, padding: 1}), N("bn1", "BatchNorm"), N("act1", "ReLU"),
      N("pool1", "MaxPool2D", {kernel_size: 2}), N("conv2", "Conv2D", {out_channels: width * 2, kernel_size: 3, padding: 1}), N("bn2", "BatchNorm"), N("act2", "ReLU"),
      N("gap", "GlobalAvgPool2D"), N("drop", "Dropout", {p: 0.2}), N("out", "Dense", {out_features: nClasses})];
    const edges = nodes.slice(1).map((n, i) => edge(nodes[i].id, n.id));
    return {ir_version: 2, name, inputs: ["x"], outputs: ["out"], nodes, edges, meta: {}};
  }

  // templates (mirror src/neuroforge/templates.py)
  function chainBuilder(inputs) {
    const ids = Object.keys(inputs);
    const c = {nodes: ids.map(k => N(k, "Input", {shape: inputs[k]})), edges: [], cur: ids[0]};
    c.add = (nid, op, params = {}, extra = []) => {
      c.nodes.push(N(nid, op, params));
      [c.cur, ...extra].forEach((src, port) => c.edges.push(edge(src, nid, port)));
      c.cur = nid; return c;
    };
    c.graph = name => ({ir_version: 2, name, inputs: ids, outputs: [c.cur], nodes: c.nodes, edges: c.edges, meta: {}});
    return c;
  }
  const templates = {
    transformer(seqLen, features, outputs, {dim = 32, depth = 2, heads = 4} = {}) {
      const c = chainBuilder({x: [seqLen, features]});
      c.add("embed", "Dense", {out_features: dim}).add("pos", "PositionalEncoding");
      for (let i = 0; i < depth; i++) c.add(`block${i + 1}`, "TransformerBlock", {heads, mlp_ratio: 2, dropout: 0.1});
      return c.add("norm", "LayerNorm").add("pool", "MeanPool").add("head", "Dense", {out_features: outputs}).graph("transformer");
    },
    recurrent(seqLen, features, outputs, {kind = "LSTM", hidden = 32} = {}) {
      const c = chainBuilder({x: [seqLen, features]});
      c.add("rnn1", kind, {hidden, return_sequences: true}).add("rnn2", kind, {hidden});
      return c.add("drop", "Dropout", {p: 0.1}).add("head", "Dense", {out_features: outputs}).graph(kind.toLowerCase());
    },
    gnn(nNodes, features, outputs, {layer = "GCNConv", hidden = 32, depth = 2, graphLevel = false} = {}) {
      const c = chainBuilder({x: [nNodes, features], adj: [nNodes, nNodes]});
      for (let i = 0; i < depth; i++) {
        const params = {out_features: hidden}; if (layer === "GATConv") params.heads = 4;
        c.add(`conv${i + 1}`, layer, params, ["adj"]).add(`act${i + 1}`, "ReLU");
      }
      if (graphLevel) c.add("readout", "MeanPool");
      return c.add("head", "Dense", {out_features: outputs}).graph(graphLevel ? "graph_level_gnn" : "node_gnn");
    },
    pinn({inDim = 2, outputs = 1, width = 64, depth = 3, fourier = 16} = {}) {
      const c = chainBuilder({coords: [inDim]});
      if (fourier) c.add("ff", "FourierFeatures", {features: fourier, scale: 1.0});
      for (let i = 0; i < depth; i++) c.add(`fc${i + 1}`, "Dense", {out_features: width}).add(`act${i + 1}`, "Sine", {w0: 1.0});
      return c.add("u", "Dense", {out_features: outputs}).graph("pinn");
    },
    ode(features, outputs, {hidden = 32, width = 16} = {}) {
      const c = chainBuilder({x: [features]});
      c.add("lift", "Dense", {out_features: width}).add("act", "Tanh").add("ode", "ODEBlock", {hidden, steps: 6, method: "rk4"});
      return c.add("head", "Dense", {out_features: outputs}).graph("neural_ode");
    },
  };

  function recommend(nRows, nFeatures, task, nClasses = 2) {
    const out = task === "binary" || task === "regression" ? 1 : nClasses;
    const cap = Math.max(8, Math.min(256, Math.floor(nRows / 20)));
    if (nRows < 10000) {
      const w1 = Math.min(32, cap);
      return [
        {name: "Small regularized MLP", graph: mlpGraph(nFeatures, out, [w1, Math.max(8, Math.floor(w1 / 2))], {dropout: 0.3, name: "small_mlp"}),
          reason: `Only ${nRows.toLocaleString("en-US")} rows: a small network with heavy Dropout is less likely to memorize. On small tables simpler models often win, so compare against the baseline.`},
        {name: "Tiny linear-ish model", graph: mlpGraph(nFeatures, out, [Math.min(16, cap)], {dropout: 0.1, name: "tiny_mlp"}),
          reason: "One small hidden layer: close to logistic/linear regression, a strong sanity check for little data."},
      ];
    }
    const w = Math.min(nRows < 100000 ? 128 : 256, cap * 2);
    return [
      {name: "Medium MLP with LayerNorm", graph: mlpGraph(nFeatures, out, [w, Math.floor(w / 2)], {dropout: 0.2, norm: "LayerNorm", name: "medium_mlp"}),
        reason: `${nRows.toLocaleString("en-US")} rows is enough data for a mid-sized network; LayerNorm stabilizes training.`},
      {name: "Residual MLP", graph: mlpGraph(nFeatures, out, [w, w, w, w], {dropout: 0.2, residual: true, norm: "LayerNorm", name: "residual_mlp"}),
        reason: "Skip connections let gradients flow, so a deeper stack still trains."},
    ];
  }

  function ruleBasedCopilot(prompt) {
    const req = prompt.toLowerCase();
    const num = (re, d) => { const m = req.match(re); return m ? parseInt(m[1], 10) : d; };
    const classes = num(/(\d+)\s*(?:classes|categories|labels)/, 2), feats = num(/(\d+)\s*(?:features|columns|inputs)/, 10);
    const small = ["small", "tiny", "simple", "light"].some(w => req.includes(w));
    if (["image", "cnn", "picture", "photo", "convolution"].some(w => req.includes(w))) return cnnGraph(3, 32, classes, small ? 8 : 16, "copilot_cnn");
    const out = classes === 2 && !req.includes("regress") ? 1 : classes;
    const steps = num(/(\d+)\s*(?:steps|timesteps|time steps)/, 16), nNodes = num(/(\d+)\s*nodes/, 20);
    if (["pinn", "physics", "pde", "differential equation"].some(w => req.includes(w))) return templates.pinn({inDim: req.includes("3d") || req.includes("2d") ? 3 : 2, width: small ? 32 : 64});
    if (/\bgraph\b|\bgnn\b|molecule|social network|citation/.test(req)) {
      const layer = /\bgat\b|attention/.test(req) ? "GATConv" : /\bgin\b|isomorphism/.test(req) ? "GINConv" : req.includes("sage") ? "SAGEConv" : "GCNConv";
      const graphLevel = ["graph classification", "molecule", "whole graph", "per graph"].some(w => req.includes(w));
      return templates.gnn(nNodes, feats, classes, {layer, hidden: small ? 16 : 32, graphLevel});
    }
    if (/\bode\b|neural ode|continuous/.test(req)) return templates.ode(feats, out, {hidden: small ? 16 : 32});
    if (/\blstm\b|\bgru\b|recurrent|\brnn\b|time series|forecast/.test(req)) return templates.recurrent(steps, feats, out, {kind: req.includes("gru") ? "GRU" : "LSTM", hidden: small ? 16 : 32});
    if (["attention", "transformer", "sequence"].some(w => req.includes(w))) return templates.transformer(steps, feats, classes, {depth: small ? 1 : 2});
    let hidden = small ? [16] : [64, 32];
    if (["deep", "residual", "skip"].some(w => req.includes(w))) hidden = [32, 32, 32, 32];
    return mlpGraph(feats, classes === 2 && !req.includes("regress") ? 1 : classes, hidden, {dropout: 0.2, residual: req.includes("residual") || req.includes("skip"), name: "copilot_mlp"});
  }

  function diffGraphs(a, b) {
    const na = nodeMap(a), nb = nodeMap(b), key = e => `${e.src.node}->${e.dst.node}:${e.dst.port}`;
    const ea = new Set(a.edges.map(key)), eb = new Set(b.edges.map(key));
    const changed = {};
    Object.keys(na).filter(i => nb[i] && (JSON.stringify(na[i].params) !== JSON.stringify(nb[i].params) || na[i].op !== nb[i].op)).forEach(i => changed[i] = {from: na[i].params, to: nb[i].params});
    return {
      added_nodes: Object.keys(nb).filter(i => !na[i]).sort(), removed_nodes: Object.keys(na).filter(i => !nb[i]).sort(), changed_nodes: changed,
      added_edges: [...eb].filter(e => !ea.has(e)).sort(), removed_edges: [...ea].filter(e => !eb.has(e)).sort(),
      identical: pyJson(a.nodes.map(n => [n.id, n.op, n.params])) === pyJson(b.nodes.map(n => [n.id, n.op, n.params])) && ea.size === eb.size && [...ea].every(e => eb.has(e)),
    };
  }

  // ------------------------------------------------------------------ public API
  function init(data) {
    DATA.ops = data.ops || [];
    DATA.preludes = data.preludes || {};
    DATA.opsByName = Object.fromEntries(DATA.ops.map(o => [o.name, o]));
    DATA.examples = data.examples || {};
    if (data.module_attrs) DATA.moduleAttrs = new Set(data.module_attrs);
  }

  root.NFEngine = Object.assign(root.NFEngine || {}, {
    init, DATA, compileGraph, applyFix, generateSource, contentHash, normalizeGraph, render, describePatch,
    recommend, mlpGraph, cnnGraph, templates, ruleBasedCopilot, diffGraphs, parseParams, topoOrder, incoming, nodeMap, isValidNodeId, pyFloat,
  });
  if (typeof module !== "undefined" && module.exports) module.exports = root.NFEngine;
})(typeof globalThis !== "undefined" ? globalThis : this);
