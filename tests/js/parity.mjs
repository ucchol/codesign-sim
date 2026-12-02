// Two independent implementations (Python with NumPy broadcasting, scalar JavaScript)
// must agree on every golden case. Run: node tests/js/parity.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import * as M from "../../site/js/model.js";
import * as G from "../../site/js/games.js";

const here = dirname(fileURLToPath(import.meta.url));
const gold = JSON.parse(readFileSync(join(here, "golden.json"), "utf8"));
const TOL = 1e-9;
let checks = 0, fails = 0;
function close(a, b, what) {
  checks++;
  const ok = (a === b) || (Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= TOL * Math.max(1, Math.abs(a), Math.abs(b)));
  if (!ok) { fails++; if (fails < 25) console.error(`MISMATCH ${what}: js=${a} py=${b}`); }
}
function same(a, b, what) { checks++; if (a !== b) { fails++; if (fails < 25) console.error(`MISMATCH ${what}: js=${a} py=${b}`); } }

for (const c of gold.serve) {
  const r = M.serve(M.TRANSFORMERS[c.model], M.PRESETS[c.hw], c.args);
  for (const k in c.out) close(r[k], c.out[k], `serve ${c.model} ${c.hw} ${JSON.stringify(c.args)} ${k}`);
  same(r.fits, c.fits, "serve fits");
}
for (const c of gold.train) {
  const r = M.trainStep(M.TRANSFORMERS[c.model], M.PRESETS[c.hw], c.args);
  for (const k in c.out) close(r[k], c.out[k], `train ${c.model} ${k}`);
}
for (const c of gold.dlrm) {
  const r = M.dlrmInfer(M.DLRMS["dlrm-dcnv2"], M.PRESETS[c.hw], c.args);
  for (const k in c.out) close(r[k], c.out[k], `dlrm ${c.hw} ${JSON.stringify(c.args)} ${k}`);
  same(r.fits, c.fits, "dlrm fits");
}
for (const c of gold.ppa) {
  const r = M.ppaEvaluate(...c.design);
  for (const k in c.out) close(r[k], c.out[k], `ppa ${k}`);
  same(r.feasible, c.feasible, "ppa feasible");
}
const W = G.defaultWorkloads();
const P = M.ppaParams();
const refCache = {};
for (const c of gold.leader) {
  const key = c.model + c.lam;
  refCache[key] = refCache[key] || G.referenceValues(W, P, c.model, c.lam);
  refCache[key].forEach((x, i) => close(x, c.ref[i], `ref ${key} ${i}`));
  close(G.leaderObjective(W, c.design, c.model, c.lam, refCache[key], P).value, c.value, `leader ${c.model} ${c.lam} ${c.design}`);
}
for (const c of gold.solve) {
  const s = await G.solveExhaustive(W, { model: c.model, lam: c.lam, P });
  same(JSON.stringify(s.design), JSON.stringify(c.design), `solve design ${c.model}`);
  close(s.value, c.value, `solve value ${c.model}`);
}
for (const c of gold.sharding) {
  close(G.optimalBnb(c.w, c.m).value, c.opt, "sharding opt (JS B&B vs Python MILP)");
  close(G.makespan(c.w, G.lpt(c.w, c.m), c.m), c.lpt, "sharding lpt");
}
console.log(`${checks} checks, ${fails} mismatches`);
process.exit(fails ? 1 : 0);
