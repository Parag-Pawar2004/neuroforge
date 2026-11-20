// Reads {"data": ..., "graphs": [...]} from stdin; prints compile results + generated code per graph.
const E = require("../../web/engine.js");
let input = "";
process.stdin.on("data", c => (input += c));
process.stdin.on("end", async () => {
  const {data, graphs, n_rows} = JSON.parse(input);
  E.init(data);
  const out = [];
  for (const g of graphs) {
    const r = E.compileGraph(g, n_rows);
    const rec = {ok: r.ok, codes: r.diagnostics.map(d => d.code), shapes: r.shapes, params: r.cost.params, flops: r.cost.flops,
      activation_bytes: r.cost.activation_bytes, fusions: r.fusions, rendered: r.diagnostics.map(d => d.rendered), canonical_nodes: r.graph.nodes.map(n => n.id)};
    if (r.ok) rec.source = await E.generateSource(r.graph, r.shapes);
    const fix = r.diagnostics.find(d => d.fix);
    if (fix) { const g2 = E.applyFix(r.graph, fix.fix); rec.fixed_ok = E.compileGraph(g2).ok; }
    out.push(rec);
  }
  process.stdout.write(JSON.stringify(out));
});
