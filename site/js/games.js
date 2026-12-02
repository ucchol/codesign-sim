// Port of codesign/games (Stackelberg co-design and the sharding game).
import * as M from "./model.js";

// ---------------------------------------------------------------- workloads
export function defaultWorkloads(weights = [1, 1, 1]) {
  return [
    { name: "llm-serve", kind: "llm_serve", model: M.TRANSFORMERS["llama3-70b"], weight: weights[0], params: { prompt: 2048, gen: 512, slo_tpot: 0.050, slo_ttft: 2.0 } },
    { name: "llm-train", kind: "llm_train", model: M.TRANSFORMERS["llama3-70b"], weight: weights[1], params: { devices: 1024, seq: 8192, global_batch: 1024 } },
    { name: "dlrm-infer", kind: "dlrm", model: M.DLRMS["dlrm-dcnv2"], weight: weights[2], params: { slo_latency: 0.005 } },
  ];
}

export function configs(w) {
  const p = w.params, out = [];
  if (w.kind === "llm_serve") {
    for (const wq of p.wq || ["bf16", "fp8"]) for (const tp of p.tp || [1, 2, 4, 8]) for (const b of p.batch || [1, 2, 4, 8, 16, 32, 64, 128, 256]) out.push({ tp, batch: b, wq });
  } else if (w.kind === "llm_train") {
    const n = p.devices || 1024, gb = p.global_batch || 1024;
    for (const rc of p.recompute || ["none", "selective", "full"]) for (const t of p.tp || [1, 2, 4, 8]) for (const pp of p.pp || [1, 2, 4, 8, 16]) for (const mb of p.mbs || [1, 2, 4]) {
      const dp = Math.floor(n / (t * pp));
      if (dp < 1 || gb % (dp * mb)) continue;
      out.push({ tp: t, pp, dp, mbs: mb, recompute: rc });
    }
  } else {
    for (const e of p.emb_dtype || ["fp16", "int8"]) for (const n of p.n_dev || [1, 2, 4, 8]) for (const b of p.batch || [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]) out.push({ batch: b, n_dev: n, emb_dtype: e });
  }
  return out;
}

function minFlopsPerUnit(w) {
  if (w.kind === "dlrm") return M.denseFlopsPerSample(w.model);
  const m = w.model;
  const fwd = 2 * (m.n_layers * (M.attnParams(m) + M.activeMlpParams(m)) + m.d_model * m.vocab);
  return w.kind === "llm_serve" ? fwd : 3 * fwd;
}

// Throughput of every config on one accelerator: [{cfg, thr, ok, fr, hr}]
export function throughputTable(w, hw) {
  const p = w.params;
  return configs(w).map((c) => {
    let thr, ok, fr, hr;
    if (w.kind === "llm_serve") {
      const r = M.serve(w.model, hw, { batch: c.batch, prompt: p.prompt, gen: p.gen, tp: c.tp, wq: c.wq, kvq: c.wq });
      thr = r.throughput_per_device; ok = r.fits && r.tpot_s <= p.slo_tpot && r.ttft_s <= p.slo_ttft; fr = r.flops_rate; hr = r.hbm_rate;
    } else if (w.kind === "llm_train") {
      const r = M.trainStep(w.model, hw, { seq: p.seq, global_batch: p.global_batch, tp: c.tp, pp: c.pp, dp: c.dp, mbs: c.mbs, vpp: 1, recompute: c.recompute });
      thr = r.tokens_per_s_per_device; ok = r.fits; fr = r.hw_flops_per_step / r.step_time_s / r.devices; hr = 0;
    } else {
      const r = M.dlrmInfer(w.model, hw, { batch: c.batch, n_dev: c.n_dev, emb_dtype: c.emb_dtype });
      thr = r.throughput_per_device; ok = r.fits && r.latency_s <= p.slo_latency; fr = r.flops_rate; hr = r.hbm_rate;
    }
    return { cfg: c, thr, ok: ok && thr > 0, fr, hr };
  });
}

// Follower and leader utilities for one design.
export function payoffRow(w, F, S, Hs, L, P) {
  const d = M.ppaEvaluate(F, S, Hs, L, P);
  const hw = M.designAccel(F, S, Hs, L);
  return throughputTable(w, hw).map((r) => {
    if (!r.ok) return { cfg: r.cfg, uf: -Infinity, ul: -Infinity, ok: false };
    const power = M.operatingPower(d, r.fr, r.hr, P);
    const tco = M.tcoPerHour(d, power, P);
    return { cfg: r.cfg, uf: Math.log(r.thr), ul: Math.log(r.thr * 3600 / tco), ok: true, thr: r.thr };
  });
}

const TIE = 1e-9;
export function followerValue(row, model = "sse", lam = 10) {
  const okRows = row.filter((r) => r.ok);
  if (!okRows.length) return { v: -Infinity, policy: row.map(() => 0) };
  if (model === "team") return { v: Math.max(...okRows.map((r) => r.ul)), policy: null };
  const best = Math.max(...okRows.map((r) => r.uf));
  if (model === "sse" || model === "wse") {
    const ties = row.filter((r) => r.ok && r.uf >= best - TIE).map((r) => r.ul);
    return { v: model === "sse" ? Math.max(...ties) : Math.min(...ties), policy: row.map((r) => (r.ok && r.uf >= best - TIE ? 1 : 0)) };
  }
  const z = row.map((r) => (r.ok ? Math.exp(lam * (r.uf - best)) : 0));
  const s = z.reduce((a, b) => a + b, 0);
  const pol = z.map((x) => x / s);
  let v = 0;
  row.forEach((r, i) => { if (r.ok) v += pol[i] * r.ul; });
  return { v, policy: pol };
}

export const REFERENCE = { tflops: 989.4, sram_mb: 50.0, hbm_stacks: 5.0, link_gbps: 450.0 };

export function referenceValues(W, P, model = "team", lam = 10) {
  const r = REFERENCE;
  return W.map((w) => followerValue(payoffRow(w, r.tflops, r.sram_mb, r.hbm_stacks, r.link_gbps, P), model, lam).v);
}

export const DEFAULT_SPACE = {
  tflops: Array.from({ length: 14 }, (_, i) => 400 + 200 * i),
  sram_mb: [16, 32, 64, 128, 256, 512], hbm_stacks: [2, 4, 6, 8], link_gbps: [225, 450, 900, 1800],
};

export function grid(space) {
  const out = [];
  for (const F of space.tflops) for (const S of space.sram_mb) for (const Hs of space.hbm_stacks) for (const L of space.link_gbps) out.push([F, S, Hs, L]);
  return out;
}

export function leaderObjective(W, design, model, lam, ref, P) {
  const wsum = W.reduce((s, w) => s + w.weight, 0);
  let total = 0;
  const parts = [];
  W.forEach((w, k) => {
    const row = payoffRow(w, ...design, P);
    const fv = followerValue(row, model, lam);
    parts.push({ row, ...fv });
    total += w.weight / wsum * (fv.v - ref[k]);
  });
  return { value: total, parts };
}

// Exhaustive solver with a progress callback, chunked so the page stays responsive.
export async function solveExhaustive(W, { model = "sse", lam = 10, space = DEFAULT_SPACE, P, onProgress } = {}) {
  P = P || M.ppaParams();
  const ref = referenceValues(W, P, model, lam);
  const g = grid(space);
  let best = { value: -Infinity, design: null };
  const values = new Array(g.length).fill(-Infinity);
  for (let i = 0; i < g.length; i++) {
    const d = g[i];
    if (!M.ppaEvaluate(...d, P).feasible) continue;
    const { value } = leaderObjective(W, d, model, lam, ref, P);
    values[i] = value;
    if (value > best.value) best = { value, design: d, index: i };
    if (i % 48 === 0 && onProgress) { onProgress(i / g.length); await new Promise((r) => setTimeout(r, 0)); }
  }
  if (onProgress) onProgress(1);
  return { ...best, values, grid: g, ref };
}

// ---------------------------------------------------------------- sharding game
export function loads(w, a, m) { const L = new Array(m).fill(0); a.forEach((j, i) => { L[j] += w[i]; }); return L; }
export function makespan(w, a, m) { return Math.max(...loads(w, a, m)); }
export function isNash(w, a, m) {
  const L = loads(w, a, m);
  for (let i = 0; i < w.length; i++) for (let k = 0; k < m; k++) if (k !== a[i] && L[k] + w[i] < L[a[i]] - 1e-12) return false;
  return true;
}
export function lpt(w, m) {
  const a = new Array(w.length).fill(0), L = new Array(m).fill(0);
  for (const i of w.map((x, i) => i).sort((x, y) => (w[y] - w[x]) || (x - y))) {
    let j = 0; for (let k = 1; k < m; k++) if (L[k] < L[j]) j = k;
    a[i] = j; L[j] += w[i];
  }
  return a;
}
export function mulberry32(seed) {
  return function () { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// Best response dynamics; returns the sequence of moves for animation.
export function bestResponse(w, m, rand, init = null) {
  const a = init ? init.slice() : w.map(() => Math.floor(rand() * m));
  const L = loads(w, a, m);
  const moves = [];
  for (let round = 0; round < 10000; round++) {
    let moved = false;
    const order = w.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    for (const i of order) {
      const j = a[i];
      let k = j, bestV = L[j];
      for (let q = 0; q < m; q++) if (q !== j && L[q] + w[i] < bestV - 1e-12) { bestV = L[q] + w[i]; k = q; }
      if (k !== j) { L[j] -= w[i]; L[k] += w[i]; a[i] = k; moves.push({ table: i, from: j, to: k }); moved = true; }
    }
    if (!moved) return { assign: a, moves };
  }
  throw new Error("no convergence");
}
// Exact minimum makespan by depth first branch and bound (same algorithm as Python optimal_bnb).
export function optimalBnb(w, m) {
  const order = w.map((x, i) => i).sort((x, y) => (w[y] - w[x]) || (x - y));
  const ws = order.map((i) => w[i]);
  let bestA = lpt(w, m), best = makespan(w, bestA, m);
  const lbGlobal = Math.max(ws[0], ws.reduce((s, x) => s + x, 0) / m);
  const L = new Array(m).fill(0), cur = new Array(w.length).fill(0);
  const suffix = new Array(ws.length + 1).fill(0);
  for (let k = ws.length - 1; k >= 0; k--) suffix[k] = suffix[k + 1] + ws[k];
  let nodes = 0;
  function dfs(k) {
    nodes++;
    if (best <= lbGlobal + 1e-12) return;
    if (k === ws.length) {
      const ms = Math.max(...L);
      if (ms < best - 1e-12) { best = ms; const a = new Array(w.length); order.forEach((i, q) => { a[i] = cur[q]; }); bestA = a; }
      return;
    }
    const lsum = L.reduce((s, x) => s + x, 0);
    if (Math.max(Math.max(...L), (lsum + suffix[k]) / m) >= best - 1e-12) return;
    const seen = new Set();
    const idx = L.map((x, i) => i).sort((x, y) => (L[x] - L[y]) || (x - y));
    for (const j of idx) {
      if (seen.has(L[j])) continue;
      seen.add(L[j]);
      if (L[j] + ws[k] >= best - 1e-12) continue;
      L[j] += ws[k]; cur[k] = j; dfs(k + 1); L[j] -= ws[k];
    }
  }
  dfs(0);
  return { value: best, assign: bestA, nodes };
}
export const poaBound = (m) => 2 - 2 / (m + 1);
export const lptBound = (m) => 4 / 3 - 1 / (3 * m);
