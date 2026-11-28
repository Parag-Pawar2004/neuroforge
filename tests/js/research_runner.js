// Reads {"data": site data, "datasets": [{name, text, target?, task?, source?}]} from stdin and prints, for each,
// the browser agents' card, queries, technique ranking and plan (knowledge-base research only).
global.window = global;
require("../../web/engine.js");
global.NFEngine = window.NFEngine;
require("../../web/train.js");
let input = "";
process.stdin.on("data", c => (input += c));
process.stdin.on("end", () => {
  const {data, datasets} = JSON.parse(input);
  global.NF_DATA = data;
  const R = require("../../web/research.js");
  const out = datasets.map(d => {
    const t = window.NFTrain.parseCSV(d.text);
    const card = R.analyze(t, d.name, d.target ?? null, d.task ?? null, d.source ?? null);
    const findings = R.playbookFindings(card);
    const plan = R.plan(card, {findings});
    return {card, queries: R.queries(card), findings: findings.map(f => [f.id, f.relevance]), plan};
  });
  process.stdout.write(JSON.stringify(out));
});
