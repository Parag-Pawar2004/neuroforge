// Offline planner + graph edits (web/agent.js): prints [{name, got, want}] for tests/test_assistant.py.
const fs = require("fs"), path = require("path");
const ROOT = path.join(__dirname, "..", "..");
const E = require(path.join(ROOT, "web", "engine.js"));
const data = JSON.parse(fs.readFileSync(path.join(ROOT, "site", "data.json"), "utf8"));
data.examples = {};
for (const f of fs.readdirSync(path.join(ROOT, "examples")).filter(f => f.endsWith(".nfproj")))
  data.examples[f.replace(".nfproj", "")] = JSON.parse(fs.readFileSync(path.join(ROOT, "examples", f), "utf8"));
E.init(data);
const A = require(path.join(ROOT, "web", "agent.js"));

const samples = [{id: "churn", target: "churned"}, {id: "churn_leaky", target: "churned"}, {id: "houses", target: "price_k"}];
const base = {samples, examples: Object.keys(data.examples), mode: "browser"};
const withModel = {...base, hasModel: true, modelOk: true};
const withData = {...withModel, hasDataset: true, columns: ["tenure_months", "plan", "churned"], target: "churned"};
const tools = (msg, ctx) => A.plan(msg, ctx).steps.map(s => s.tool + (s.input.sample ? ":" + s.input.sample : "") + (s.input.action ? ":" + s.input.action : "")
  + (s.input.problem ? ":" + s.input.kind + "/" + s.input.problem : "") + (s.input.topic ? ":" + s.input.topic : "") + (s.input.column ? ":" + s.input.column : "")
  + (s.input.name ? ":" + s.input.name : "") + (s.input.use_current_model ? ":current" : ""));
const out = [];
const want = (name, got, w) => out.push({name, got, want: w});

// routing
want("greeting", A.plan("hello", base).steps.length === 0 && /NeuroForge Assistant/.test(A.plan("hello", base).reply), true);
want("build cnn", tools("Build a small CNN for 10 classes of images", base), ["build_model", "compile_model"]);
want("build + code", tools("create a transformer for sequences and show me the code", base), ["build_model", "compile_model", "show_code"]);
want("edit deeper", tools("make it deeper", withModel), ["edit_model:deeper", "compile_model"]);
want("edit two", tools("add dropout and use gelu", withModel), ["edit_model:add_dropout", "edit_model:set_activation", "compile_model"]);
want("edit outputs", tools("change it to 10 classes", withModel), ["edit_model:set_outputs", "compile_model"]);
want("no edit without model", tools("make it deeper", base), []);
want("fix", tools("fix it", withModel), ["apply_fix", "compile_model"]);
want("explain op", tools("what is dropout?", base), ["explain:Dropout"]);
want("explain concept", tools("What is overfitting?", base), ["explain:overfitting"]);
want("explain model", tools("explain my model", withModel), ["explain:model"]);
want("explain pinn concept", tools("what is a PINN?", base), ["explain:pinn"]);
want("science heat", tools("Solve the heat equation with a PINN", base), ["solve_science:pinn/heat_1d"]);
want("science inverse", tools("learn the unknown damping from noisy measurements", base), ["solve_science:pinn/inverse_oscillator"]);
want("science lotka", tools("forecast the Lotka-Volterra predator prey system", base), ["solve_science:ode/lotka_volterra"]);
want("science karate", tools("run a GNN on the karate club", base), ["solve_science:gnn/karate"]);
want("build pinn is a build", tools("build a PINN with fourier features", base), ["build_model", "compile_model"]);
want("train sample", tools("train on the churn sample", base), ["load_dataset:churn", "train_model"]);
want("compete sample", tools("run competition mode on the churn sample", base), ["load_dataset:churn", "compete"]);
want("compete kaggle", tools("make a kaggle submission", withData), ["compete"]);
want("compete cv words", tools("cross-validate and ensemble the models", withData), ["compete"]);
want("compete slash", A.plan("/compete auc 10 folds", withData).steps, [{tool: "compete", input: {metric: "auc", folds: 10}}]);
want("compete args", A.competeArgs("tune with optuna 30 trials, quick, rmse"), {metric: "rmse", tune_trials: 30, fast: true});
want("compete needs data", A.plan("kaggle", base).steps.length === 0 && /train\.csv/.test(A.plan("kaggle", base).reply), true);
want("explain cv", tools("what is cross-validation?", base), ["explain:cross-validation"]);
want("leaky sample", tools("load the leaky churn sample", base), ["load_dataset:churn_leaky"]);
want("train needs data", A.plan("train a model", base).steps.length === 0 && A.plan("train a model", base).suggestions.length === 3, true);
want("train current", tools("train my model for 30 epochs", withData), ["train_model:current"]);
want("research", tools("run AutoResearch on the houses sample", base), ["load_dataset:houses", "auto_research"]);
want("set target", tools("predict plan", withData), ["set_target:plan", "train_model"]);
want("example", tools("load the broken_skip example", base), ["load_example:broken_skip", "compile_model"]);
want("slash", tools("/pinn burgers", base), ["solve_science:pinn/burgers_1d"]);
want("slash code", tools("/code", withModel), ["show_code"]);
want("export", tools("export it to onnx", withModel), ["export_model"]);
want("blocks", tools("what building blocks are available", base), ["list_blocks"]);
want("compare", tools("compare the last two runs", withData), ["compare_runs"]);
want("attachment", tools("here is my data", {...base, attachments: [{kind: "csv", name: "x.csv"}]}), ["load_dataset"]);

// graph edits compile
const ok = g => E.compileGraph(g).ok;
const mlp = E.mlpGraph(8, 3, [32, 32], {dropout: 0.2});
const cnn = data.examples.small_cnn.graph || data.examples.small_cnn;
const lstm = data.examples.lstm_forecaster.graph || data.examples.lstm_forecaster;
const gnn = data.examples.gnn_node_classifier.graph || data.examples.gnn_node_classifier;
const tr = data.examples.transformer_classifier.graph || data.examples.transformer_classifier;
const cases = [[mlp, "deeper"], [mlp, "shallower"], [mlp, "wider"], [mlp, "narrower"], [mlp, "remove_dropout"], [mlp, "add_layernorm"], [mlp, "residual"],
  [mlp, "set_activation", "silu"], [mlp, "set_outputs", 10], [mlp, "set_inputs", 12], [E.mlpGraph(8, 1, [16], {dropout: 0}), "add_dropout"],
  [cnn, "deeper"], [cnn, "wider"], [cnn, "remove_norm"], [lstm, "deeper"], [gnn, "deeper"], [gnn, "set_activation", "gelu"], [tr, "deeper"], [tr, "shallower"]];
for (const [g, action, value] of cases) {
  let res;
  try { const r = A.editModel(g, action, value); res = {ok: ok(r.graph), changed: r.notes.length > 0}; } catch (e) { res = {error: e.message}; }
  want(`edit ${g.name} ${action}`, res, {ok: true, changed: true});
}
const deeper = A.editModel(mlp, "deeper").graph;
want("deeper adds a Dense", deeper.nodes.filter(n => n.op === "Dense").length, 4);
const res = A.editModel(mlp, "residual").graph;
want("residual adds Add", res.nodes.filter(n => n.op === "Add").length >= 1, true);
let err = null;
try { A.editModel(mlp, "set_activation", "banana"); } catch (e) { err = /not an activation/.test(e.message); }
want("bad activation explained", err, true);
want("describe", /multi-layer perceptron/.test(A.describeModel(mlp, E.compileGraph(mlp))), true);
want("suggestions errors", A.suggestions({hasModel: true, modelErrors: true})[0], "Fix it");
process.stdout.write(JSON.stringify(out));
