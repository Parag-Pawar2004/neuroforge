// node guided_runner.js <data.json> <csv> <target> <outdir>: runs the browser Guided pipeline and writes its files.
const fs = require("fs");
global.NFEngine = require("../../web/engine.js");
const T = require("../../web/train.js");
const [dataPath, csv, target, outdir] = process.argv.slice(2);
NFEngine.init(JSON.parse(fs.readFileSync(dataPath, "utf8")));
(async () => {
  const stages = [];
  const r = await T.runGuided({table: T.parseCSV(fs.readFileSync(csv, "utf8")), target, epochs: 60, seed: 0, onEvent: e => stages.push(e.stage)});
  fs.mkdirSync(outdir, {recursive: true});
  for (const [name, f] of Object.entries(r.files)) fs.writeFileSync(`${outdir}/${name}`, f.text);
  fs.writeFileSync(`${outdir}/result.json`, JSON.stringify({test: r.test, baseline: r.baseline, comparison: r.comparison, light: r.light,
    health: r.health, top_features: r.top_features, stages: [...new Set(stages)], test_rows: r.test_rows, test_logits: r.test_logits}));
})().catch(e => { console.error(e); process.exit(1); });
