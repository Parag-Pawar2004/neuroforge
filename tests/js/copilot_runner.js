// Reads {"data": ..., "prompts": [...]} from stdin; prints the offline copilot's graph for each prompt.
const E = require("../../web/engine.js");
let input = "";
process.stdin.on("data", c => (input += c));
process.stdin.on("end", () => {
  const {data, prompts} = JSON.parse(input);
  E.init(data);
  process.stdout.write(JSON.stringify(prompts.map(p => E.ruleBasedCopilot(p))));
});
