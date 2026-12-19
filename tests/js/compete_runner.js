// node compete_runner.js <data.json> <train.csv> <target> <out.json> [test.csv] [sample.csv] [metric] [practice]
// Runs the browser Competition mode and writes its result (plus metric self-checks) as JSON.
const fs = require("fs");
global.NFEngine = require("../../web/engine.js");
global.NFTrain = require("../../web/train.js");
const C = require("../../web/compete.js");
const [dataPath, trainCsv, target, out, testCsv, sampleCsv, metric, practice] = process.argv.slice(2);
NFEngine.init(JSON.parse(fs.readFileSync(dataPath, "utf8")));
const read = p => (p && p !== "-" ? NFTrain.parseCSV(fs.readFileSync(p, "utf8")) : null);
(async () => {
  const stages = [];
  const r = await C.run({train: read(trainCsv), target, test: read(testCsv), sample: read(sampleCsv), metric: metric && metric !== "-" ? metric : null,
    folds: 4, practice: practice ? +practice : 0, onEvent: e => stages.push(e.stage)});
  // metric checks against fixed inputs (compared with scikit-learn in the Python test)
  const y = [0, 1, 1, 0, 1], P = [[0.9, 0.1], [0.3, 0.7], [0.6, 0.4], [0.2, 0.8], [0.1, 0.9]];
  const checks = Object.fromEntries(["roc_auc", "log_loss", "accuracy", "f1", "balanced_accuracy"].map(k => [k, C.getMetric(k, "binary").call(y, P)]));
  const ym = [0, 1, 2, 2, 1, 0], Pm = [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6], [0.1, 0.5, 0.4], [0.3, 0.4, 0.3], [0.5, 0.4, 0.1]];
  checks.qwk = C.getMetric("qwk", "multiclass").call(ym, Pm);
  checks.mlogloss = C.getMetric("log_loss", "multiclass").call(ym, Pm);
  checks.rmse = C.getMetric("rmse", "regression").call([1, 2, 3], [1.5, 2, 2]);
  checks.r2 = C.getMetric("r2", "regression").call([1, 2, 3], [1.5, 2, 2]);
  fs.writeFileSync(out, JSON.stringify({result: {...r, files: Object.keys(r.files)}, submission: r.files["submission.csv"] ? r.files["submission.csv"].text : null, stages: [...new Set(stages)], checks}));
})().catch(e => { console.error(e); process.exit(1); });
