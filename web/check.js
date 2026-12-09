// Checks that web/model.js computes the same log-likelihoods as the Python model.
// The reference values are written by experiments/export_web.py. Run: node web/check.js
import { readFileSync } from "node:fs";
import { conditionIndices, loadModel, logLikelihood } from "./model.js";

const dir = new URL("./models/", import.meta.url);
const reference = JSON.parse(readFileSync(new URL("reference.json", dir)));
const TOLERANCE = 1e-3; // nats per name; Python computes in float32, JavaScript in float64

let worst = 0;
for (const [task, rows] of Object.entries(reference)) {
  const model = loadModel(JSON.parse(readFileSync(new URL(`${task}.json`, dir))));
  for (const { name, condition, loglik } of rows) {
    const js = logLikelihood(model, name, conditionIndices(model, condition));
    worst = Math.max(worst, Math.abs(js - loglik));
    console.log(`${task.padEnd(12)} ${name.padEnd(15)} ${Object.values(condition).join(" / ").padEnd(40)} `
      + `python ${loglik.toFixed(5)}  js ${js.toFixed(5)}`);
  }
}
console.log(`largest difference: ${worst.toExponential(2)} nats`);
if (worst > TOLERANCE) {
  console.error(`FAILED: difference above ${TOLERANCE}`);
  process.exit(1);
}
