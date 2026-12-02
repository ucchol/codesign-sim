import * as M from "./model.js";
import * as G from "./games.js";
import * as C from "./charts.js";

const $ = (s, r = document) => r.querySelector(s);
const fmt = C.fmt;
const STATE = { opt: [1600, 128, 8, 450], gameLabel: "Chosen by the game (perfect tuning)" };
const REF = [G.REFERENCE.tflops, G.REFERENCE.sram_mb, G.REFERENCE.hbm_stacks, G.REFERENCE.link_gbps];
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function h(tag, attrs = {}, html = "") { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; }
function readout(items) {
  const dl = h("dl", { className: "readout" });
  for (const it of items) {
    const d = h("div");
    d.appendChild(h("dt", {}, it.label));
    d.appendChild(h("dd", { className: it.bad ? "bad" : "" }, `${it.value}${it.unit ? `<small>${it.unit}</small>` : ""}`));
    dl.appendChild(d);
  }
  return dl;
}
function block(title, sub, ...children) {
  const b = h("section", { className: "block" });
  b.appendChild(h("h2", {}, title));
  if (sub) b.appendChild(h("p", { className: "sub" }, sub));
  children.forEach((c) => c && b.appendChild(c));
  return b;
}
const designText = (d) => `${fmt.num(d[0])} TFLOP/s, ${fmt.num(d[1])} MB SRAM, ${d[2]} HBM3e stacks, ${fmt.num(d[3])} GB/s links`;
function hwFor(name) { return name === "game" ? Object.assign(M.designAccel(...STATE.opt), { name: "Game's chip" }) : M.PRESETS[name]; }

// ---------------------------------------------------------------- hero
function drawHero() {
  const r = C.floorplan($("#fp-ref"), REF);
  const o = C.floorplan($("#fp-opt"), STATE.opt);
  $("#fp-ref-cap").innerHTML = `<b>H100 class reference</b>${designText(REF)}. ${fmt.num(r.area_mm2)} mm² on ${r.n_dies} die, ${fmt.num(r.tdp_w)} W.`;
  $("#fp-opt-cap").innerHTML = `<b>${STATE.gameLabel}</b>${designText(STATE.opt)}. ${fmt.num(o.area_mm2)} mm² on ${o.n_dies} dies, ${fmt.num(o.tdp_w)} W.`;
}

// ---------------------------------------------------------------- tabs
function initTabs() {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const show = (t) => {
    tabs.forEach((x) => { const on = x === t; x.setAttribute("aria-selected", on); x.tabIndex = on ? 0 : -1; $("#" + x.getAttribute("aria-controls")).hidden = !on; });
    history.replaceState(null, "", "#" + t.id.slice(2));
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => show(t));
    t.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") { const n = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length]; n.focus(); show(n); }
    });
  });
  const start = tabs.find((t) => "#" + t.id.slice(2) === location.hash);
  if (start) show(start);
}

// ---------------------------------------------------------------- simulate
const OP_GROUP = { qkv_proj: "Matrix multiplies", o_proj: "Matrix multiplies", gate_up_proj: "Matrix multiplies", down_proj: "Matrix multiplies",
  experts: "Matrix multiplies", router: "Matrix multiplies", lm_head: "Output head", attention: "Attention over KV cache",
  attn_allreduce: "Tensor parallel all-reduce", mlp_allreduce: "Tensor parallel all-reduce", moe_alltoall: "Expert all-to-all",
  pp_p2p: "Pipeline hand-off", norm_in: "Norms and elementwise", rope_kv_write: "Norms and elementwise", residual_norm: "Norms and elementwise",
  swiglu: "Norms and elementwise", residual: "Norms and elementwise", embedding: "Norms and elementwise" };
const GROUP_COLOR = { "Matrix multiplies": "#3D5A80", "Attention over KV cache": "#8FB8D0", "Output head": "#5E7BA3", "Norms and elementwise": "#A9B2BC",
  "Tensor parallel all-reduce": "#B8892B", "Expert all-to-all": "#D4B46A", "Pipeline hand-off": "#6E7F73" };
function grouped(bd) {
  const g = {};
  for (const k in bd) { const n = OP_GROUP[k] || k; g[n] = (g[n] || 0) + bd[k]; }
  return Object.entries(g).map(([label, value]) => ({ label, value, color: GROUP_COLOR[label] }));
}
function fillHw(sel, withGame = true) {
  sel.innerHTML = "";
  for (const k in M.PRESETS) sel.appendChild(h("option", { value: k, textContent: k }));
  if (withGame) sel.appendChild(h("option", { value: "game", textContent: "Game's chip" }));
  sel.value = "H100-SXM";
}
function initSim() {
  const f = $("#sim-form");
  for (const k of ["llama3-8b", "llama3-70b", "llama3.1-405b", "mixtral-8x7b"]) f.model.appendChild(h("option", { value: k, textContent: { "llama3-8b": "Llama 3 8B", "llama3-70b": "Llama 3 70B", "llama3.1-405b": "Llama 3.1 405B", "mixtral-8x7b": "Mixtral 8x7B" }[k] }));
  f.model.value = "llama3-70b";
  fillHw(f.hw);
  f.addEventListener("input", runSim);
  f.addEventListener("change", runSim);
  runSim();
}
function runSim() {
  const f = $("#sim-form");
  const out = $("#sim-out");
  out.innerHTML = "";
  const m = M.TRANSFORMERS[f.model.value];
  const hw = hwFor(f.hw.value);
  const mode = f.mode.value;
  f.querySelector(".serve-only").hidden = mode !== "serve";
  f.querySelector(".train-only").hidden = mode !== "train";
  f.querySelector(".moe-only").hidden = m.n_experts === 0;
  if (mode === "serve") {
    const tp = +f.tp.value, pp = +f.pp.value, ep = m.n_experts > 0 && f.ep.value === "tp" ? tp : 1;
    const args = { batch: Math.max(1, +f.batch.value), prompt: Math.max(1, +f.prompt.value), gen: Math.max(1, +f.gen.value), tp, pp, ep, wq: f.wq.value, kvq: f.kvq.value };
    const r = M.serve(m, hw, args);
    if (!r.fits) out.appendChild(h("p", { className: "alert" }, `Does not fit. Each device needs ${fmt.bytes(r.memory_bytes)} and has ${fmt.bytes(hw.hbm_gb * 1e9)}. Add devices, cut the batch or quantise.`));
    out.appendChild(readout([
      { label: "Time to first token", value: fmt.time(r.ttft_s) },
      { label: "Time per output token", value: fmt.time(r.tpot_s) },
      { label: "Tokens per second per user", value: fmt.num(1 / r.tpot_s, 1) },
      { label: "Output tokens per second", value: fmt.num(r.throughput_tok_s), unit: `on ${r.devices} devices` },
      { label: "Per device", value: fmt.num(r.throughput_per_device), unit: "tok/s" },
      { label: "Memory per device", value: fmt.bytes(r.memory_bytes), unit: `of ${fmt.num(hw.hbm_gb)} GB`, bad: !r.fits },
    ]));
    out.appendChild(block("Where one decode step goes", `One step generates a token for all ${fmt.num(args.batch)} sequences at a mean context of ${fmt.num(args.prompt + args.gen / 2)} tokens.`,
      C.stackBar(grouped(r.decode_breakdown), { unit: fmt.time })));
    const mb = r.memory_breakdown;
    out.appendChild(block("Memory on each device", "Weights shard across tensor and pipeline groups. The KV cache grows with batch and context.",
      C.stackBar([{ label: "Weights", value: mb.weights, color: "#3D5A80" }, { label: "KV cache", value: mb.kv_cache, color: "#8FB8D0" },
        { label: "Prefill activations", value: mb.activations, color: "#A9B2BC" },
        { label: "Free", value: Math.max(hw.hbm_gb * 1e9 - r.memory_bytes, 0), color: "#E3E7EC" }], { unit: fmt.bytes, total: Math.max(hw.hbm_gb * 1e9, r.memory_bytes) })));
    const roof = [{ flops: hw.peak_tflops * 1e12, bw: hw.hbm_tbps * 1e12, color: "#1B2430", label: hw.name }];
    if (args.wq === "fp8" && hw.fp8_speedup > 1) roof.push({ flops: hw.peak_tflops * hw.fp8_speedup * 1e12, bw: hw.hbm_tbps * 1e12, color: "#8FB8D0", label: "FP8 peak", dash: "5 4", width: 1.5 });
    out.appendChild(block("Roofline", "Decode reads every weight once per step, so small batches sit on the bandwidth slope. Prefill reuses weights across the prompt and climbs toward the compute roof.",
      C.roofline(roof, [{ ai: r.decode_ai, rate: r.decode_rate, label: "decode", color: "#A23B3B" }, { ai: r.prefill_ai, rate: r.prefill_rate, label: "prefill", color: "#3D5A80", shape: "square" }])));
  } else {
    const args = { seq: +f.seq.value, global_batch: +f.gb.value, tp: +f.ttp.value, pp: +f.tpp.value, dp: Math.max(1, +f.tdp.value), mbs: +f.mbs.value, vpp: +f.vpp.value, recompute: f.rc.value };
    if (args.global_batch % (args.dp * args.mbs)) { out.appendChild(h("p", { className: "alert" }, "Global batch must be a multiple of data parallel × micro batch.")); return; }
    const r = M.trainStep(m, hw, args);
    if (!r.fits) out.appendChild(h("p", { className: "alert" }, `Does not fit. Each device needs ${fmt.bytes(r.memory_bytes)}. Try full recompute, more pipeline stages or more tensor parallelism.`));
    out.appendChild(readout([
      { label: "Step time", value: fmt.time(r.step_time_s) },
      { label: "Model FLOPs utilisation", value: fmt.num(100 * r.mfu, 1), unit: "%" },
      { label: "Tokens per second per device", value: fmt.num(r.tokens_per_s_per_device) },
      { label: "Devices", value: fmt.num(r.devices) },
      { label: "Memory per device", value: fmt.bytes(r.memory_bytes), unit: `of ${fmt.num(hw.hbm_gb)} GB`, bad: !r.fits },
    ]));
    const b = r.breakdown;
    out.appendChild(block("Where one training step goes", "Pipeline bubbles shrink with more micro batches or more interleaving. Data parallel traffic is assumed 90 percent hidden behind compute.",
      C.stackBar([{ label: "Compute", value: b.compute, color: "#3D5A80" }, { label: "Tensor parallel comm", value: b.tp_comm, color: "#B8892B" },
        { label: "Pipeline bubble", value: b.pp_bubble, color: "#A23B3B" }, { label: "Pipeline hand-off", value: b.pp_p2p, color: "#6E7F73" },
        { label: "Exposed data parallel comm", value: b.dp_exposed, color: "#D4B46A" }, { label: "Optimizer", value: b.optimizer, color: "#A9B2BC" }], { unit: fmt.time })));
    const mb = r.memory_breakdown;
    out.appendChild(block("Memory on each device", "BF16 weights, FP32 gradients, and Adam state sharded across data parallel ranks (ZeRO-1).",
      C.stackBar([{ label: "Weights", value: mb.weights, color: "#3D5A80" }, { label: "Gradients", value: mb.grads, color: "#5E7BA3" },
        { label: "Optimizer", value: mb.optimizer, color: "#B8892B" }, { label: "Activations", value: mb.activations, color: "#8FB8D0" },
        { label: "Free", value: Math.max(hw.hbm_gb * 1e9 - r.memory_bytes, 0), color: "#E3E7EC" }], { unit: fmt.bytes, total: Math.max(hw.hbm_gb * 1e9, r.memory_bytes) })));
  }
}

// ---------------------------------------------------------------- what-if
const WI_WORKLOADS = () => {
  const W = G.defaultWorkloads();
  return {
    "llm-serve": { label: "Llama 3 70B serving, 50 ms per token", w: W[0] },
    "llm-fast": { label: "Llama 3 70B serving, 15 ms per token", w: { ...W[0], name: "llm-fast", params: { prompt: 2048, gen: 512, slo_tpot: 0.015, slo_ttft: 0.5 } } },
    "moe": { label: "Mixtral 8x7B serving, 50 ms per token", w: { ...W[0], name: "moe", model: M.TRANSFORMERS["mixtral-8x7b"] } },
    "llm-train": { label: "Llama 3 70B training on 1,024 devices", w: W[1] },
    "dlrm": { label: "DLRM inference, 5 ms latency", w: W[2] },
  };
};
function bestOn(w, hw) {
  const t = G.throughputTable(w, hw);
  let best = null;
  for (const r of t) if (r.ok && (!best || r.thr > best.thr)) best = r;
  return best;
}
const cfgText = (c) => !c ? "none feasible" : c.wq ? `TP${c.tp}, ${c.batch} requests, ${c.wq.toUpperCase()}` :
  c.recompute ? `TP${c.tp} PP${c.pp} DP${c.dp}, micro batch ${c.mbs}, recompute ${c.recompute}` : `${c.n_dev} device${c.n_dev > 1 ? "s" : ""}, batch ${fmt.num(c.batch)}, ${c.emb_dtype.toUpperCase()} tables`;
function initWhatIf() {
  const f = $("#wi-form");
  fillHw(f.hw);
  const wl = WI_WORKLOADS();
  for (const k in wl) f.wl.appendChild(h("option", { value: k, textContent: wl[k].label }));
  f.addEventListener("input", runWhatIf);
  $("#wi-reset").addEventListener("click", () => { for (const k of ["compute", "bandwidth", "capacity", "interconnect", "sram"]) f[k].value = 0; runWhatIf(); });
  runWhatIf();
}
function runWhatIf() {
  const f = $("#wi-form"), out = $("#wi-out");
  const knobs = {};
  for (const k of ["compute", "bandwidth", "capacity", "interconnect", "sram"]) { knobs[k] = 2 ** +f[k].value; f["o_" + k].value = `${knobs[k].toFixed(2)}x`; }
  const base = hwFor(f.hw.value), w = WI_WORKLOADS()[f.wl.value].w;
  const b = bestOn(w, base), n = bestOn(w, M.scaled(base, knobs));
  const unit = w.kind === "dlrm" ? "samples/s" : "tok/s";
  out.innerHTML = "";
  out.appendChild(readout([
    { label: "Best per device, original", value: b ? fmt.sig(b.thr) : "n/a", unit },
    { label: "Best per device, modified", value: n ? fmt.sig(n.thr) : "n/a", unit },
    { label: "Speedup after re-tuning", value: b && n ? `${(n.thr / b.thr).toFixed(2)}x` : "n/a" },
  ]));
  const fixedRow = b ? G.throughputTable(w, M.scaled(base, knobs)).find((r) => JSON.stringify(r.cfg) === JSON.stringify(b.cfg)) : null;
  const tbl = h("table", { className: "data" });
  tbl.innerHTML = `<thead><tr><th>Chip</th><th>Best deployment</th><th class="num">Per device</th></tr></thead>`;
  const tb = h("tbody");
  tb.innerHTML = `<tr><td>Original</td><td>${cfgText(b?.cfg)}</td><td class="num">${b ? fmt.sig(b.thr) : "n/a"}</td></tr>
    <tr><td>Modified, same deployment</td><td>${cfgText(b?.cfg)}</td><td class="num">${fixedRow && fixedRow.ok ? fmt.sig(fixedRow.thr) : "infeasible"}</td></tr>
    <tr><td>Modified, re-tuned</td><td>${cfgText(n?.cfg)}</td><td class="num">${n ? fmt.sig(n.thr) : "n/a"}</td></tr>`;
  tbl.appendChild(tb);
  out.appendChild(block("Re-tuning matters", "Hardware changes shift which deployment is best. Comparing chips at a fixed configuration understates or misplaces the gain.", tbl));
  const rows = ["compute", "bandwidth", "capacity", "interconnect", "sram"].map((k) => {
    const r = bestOn(w, M.scaled(base, { [k]: 2 }));
    return { k, s: b && r ? r.thr / b.thr : NaN };
  });
  const t2 = h("table", { className: "data" });
  t2.innerHTML = `<thead><tr><th>Double only</th><th class="num">Speedup, re-tuned</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${{ compute: "Compute", bandwidth: "HBM bandwidth", capacity: "HBM capacity", interconnect: "Scale-up links", sram: "On chip SRAM" }[r.k]}</td><td class="num">${Number.isFinite(r.s) ? r.s.toFixed(2) + "x" : "n/a"}</td></tr>`).join("")}</tbody>`;
  out.appendChild(block("Which resource is the bottleneck", `Each row doubles one resource of ${base.name} and lets the workload re-tune.`, t2));
}

// ---------------------------------------------------------------- game
function initGame() {
  const f = $("#g-form");
  const sync = () => {
    for (const k of ["w0", "w1", "w2"]) f["o_" + k].value = f[k].value;
    f.o_lam.value = fmt.sig(10 ** +f.lam.value, 2);
    f.querySelector(".qse-only").hidden = f.fm.value !== "qse";
  };
  f.addEventListener("input", sync);
  sync();
  $("#g-run").addEventListener("click", runGame);
  const s = STATE;
  $("#g-out").appendChild(block("Solve to see the chip and each workload's response",
    "The leader maximises fleet work per dollar of total cost of ownership. Followers maximise their own throughput under latency and memory limits. Energy is paid by the leader alone, so the two objectives are close but not identical."));
}
async function runGame() {
  const f = $("#g-form"), out = $("#g-out"), btn = $("#g-run");
  const W = G.defaultWorkloads([+f.w0.value, +f.w1.value, +f.w2.value]);
  if (W.every((w) => w.weight === 0)) { out.innerHTML = ""; out.appendChild(h("p", { className: "alert" }, "Give at least one workload a positive weight.")); return; }
  const model = f.fm.value, lam = 10 ** +f.lam.value;
  btn.disabled = true;
  out.innerHTML = "";
  const bar = h("div", { className: "progress" }); const fill = h("i"); bar.appendChild(fill); out.appendChild(bar);
  const t0 = performance.now();
  const P = M.ppaParams();
  const s = await G.solveExhaustive(W, { model, lam, P, onProgress: (p) => { fill.style.width = `${100 * p}%`; } });
  const secs = (performance.now() - t0) / 1000;
  btn.disabled = false;
  out.innerHTML = "";
  if (!s.design) { out.appendChild(h("p", { className: "alert" }, "No design satisfies every workload. Lower a weight to zero or relax the mix.")); return; }
  STATE.opt = s.design;
  STATE.gameLabel = { sse: "Chosen by the game (perfect tuning)", qse: `Chosen by the game (quantal response, λ = ${fmt.sig(lam, 2)})`, team: "Chosen when the architect also deploys" }[model];
  drawHero();
  runSim();
  const d = M.ppaEvaluate(...s.design, P);
  out.appendChild(readout([
    { label: "Work per dollar vs reference", value: `${Math.exp(s.value).toFixed(2)}x` },
    { label: "Area", value: fmt.num(d.area_mm2), unit: `mm², ${d.n_dies} die${d.n_dies > 1 ? "s" : ""}` },
    { label: "Board power", value: fmt.num(d.tdp_w), unit: "W" },
    { label: "Cost per accelerator", value: `$${fmt.num(d.capex_usd / 1000, 1)}k`, unit: "incl. system share" },
  ]));
  out.appendChild(h("p", { className: "sub" }, `${designText(s.design)}. Solved exactly over ${fmt.num(s.grid.length)} designs in ${secs.toFixed(1)} s. The floorplan at the top now shows this chip.`));
  const { parts } = G.leaderObjective(W, s.design, model, lam, s.ref, P);
  const refParts = G.leaderObjective(W, REF, model, lam, s.ref, P).parts;
  const tbl = h("table", { className: "data" });
  tbl.innerHTML = `<thead><tr><th>Workload</th><th>Deployment it picks</th><th class="num">Gain vs reference</th></tr></thead>`;
  const tb = h("tbody");
  W.forEach((w, k) => {
    if (w.weight === 0) return;
    const p = parts[k];
    let j = 0; p.row.forEach((r, i) => { if (model === "team" ? r.ul > p.row[j].ul : (p.policy[i] > p.policy[j] || (p.policy[i] === p.policy[j] && r.ul > p.row[j].ul))) j = i; });
    const prob = model === "qse" ? ` (chosen with probability ${(100 * p.policy[j]).toFixed(0)}%)` : "";
    tb.appendChild(h("tr", {}, `<td>${{ "llm-serve": "Llama 3 70B serving", "llm-train": "Llama 3 70B training", "dlrm-infer": "DLRM inference" }[w.name]}</td><td>${cfgText(p.row[j].cfg)}${prob}</td><td class="num">${Math.exp(p.v - refParts[k].v).toFixed(2)}x</td></tr>`));
  });
  tbl.appendChild(tb);
  out.appendChild(block("Each follower's best response", "Gain is work per dollar on this chip divided by the same workload on the reference chip, under the same software behaviour.", tbl));
  const sp = G.DEFAULT_SPACE;
  const idx = (F, Hs) => { let best = -Infinity; s.grid.forEach((g, i) => { if (g[0] === F && g[2] === Hs && s.values[i] > best) best = s.values[i]; }); return best; };
  const mark = [sp.tflops.indexOf(s.design[0]), sp.hbm_stacks.indexOf(s.design[2])];
  out.appendChild(block("The leader's landscape", "Best achievable value for each pair of compute and HBM stacks, maximised over SRAM and links. Grey cells break the area or power budget. The outlined cell is the optimum.",
    C.heatmap(sp.tflops, sp.hbm_stacks, (i, j) => { const v = idx(sp.tflops[i], sp.hbm_stacks[j]); return Number.isFinite(v) ? Math.exp(v) : NaN; },
      { xlabel: "peak TFLOP/s", ylabel: "HBM stacks", fmtv: (v) => `${v.toFixed(2)}x work per dollar`, mark })));
}

// ---------------------------------------------------------------- sharding
const SH = { seed: 7, w: [], assign: [], opt: null, running: false };
function drawTables() {
  const f = $("#s-form");
  const n = +f.n.value, skew = +f.skew.value;
  const rand = G.mulberry32(SH.seed);
  SH.w = Array.from({ length: n }, () => {
    const pool = Math.min(200, Math.pow(1 - rand(), -1 / skew));
    const dim = [64, 128, 128, 256][Math.floor(rand() * 4)];
    return pool * dim / 128;
  });
  SH.assign = SH.w.map(() => 0);
  SH.opt = null;
  SH.label = "All tables start on device 1.";
  renderShard();
}
function renderShard(highlight = -1) {
  const f = $("#s-form"), out = $("#s-out"), m = +f.m.value;
  const ms = G.makespan(SH.w, SH.assign.map((a) => Math.min(a, m - 1)), m);
  const lb = Math.max(Math.max(...SH.w), SH.w.reduce((a, b) => a + b, 0) / m);
  out.innerHTML = "";
  out.appendChild(readout([
    { label: "Makespan", value: fmt.num(ms, 2) },
    { label: "Optimum", value: SH.opt ? fmt.num(SH.opt.value, 2) : "not solved" },
    { label: "Ratio to optimum", value: SH.opt ? `${(ms / SH.opt.value).toFixed(3)}` : "n/a" },
    { label: "Lower bound", value: fmt.num(lb, 2), unit: "max(largest, mean)" },
  ]));
  out.appendChild(block("Device loads", SH.label, C.loadBars(SH.w, SH.assign.map((a) => Math.min(a, m - 1)), m, { opt: SH.opt?.value, highlight })));
  out.appendChild(block("What the theory guarantees",
    `Every selfish equilibrium on ${m} identical devices is within ${G.poaBound(m).toFixed(3)} of the optimum, the pure price of anarchy 2 − 2/(m+1). LPT is within ${G.lptBound(m).toFixed(3)}, Graham's 4/3 − 1/(3m). Both bounds are tight on worst case instances and are checked numerically in the test suite.`));
}
async function runBrd() {
  if (SH.running) return;
  const m = +$("#s-form").m.value;
  SH.running = true;
  const rand = G.mulberry32(SH.seed * 31 + 1);
  const start = SH.w.map(() => Math.floor(rand() * m));
  SH.assign = start.slice();
  SH.label = "Random start. Each table moves to the device where it would finish soonest.";
  renderShard();
  const { assign, moves } = G.bestResponse(SH.w, m, rand, start);
  for (const mv of moves) {
    if (!reduceMotion) await new Promise((r) => setTimeout(r, 260));
    SH.assign[mv.table] = mv.to;
    SH.label = `Table ${mv.table + 1} moves from device ${mv.from + 1} to device ${mv.to + 1}.`;
    renderShard(mv.table);
  }
  SH.assign = assign;
  SH.label = `Equilibrium after ${moves.length} moves. No table can finish sooner by moving alone.`;
  renderShard();
  SH.running = false;
}
function initShard() {
  const f = $("#s-form");
  const sync = () => { f.o_n.value = f.n.value; f.o_m.value = f.m.value; f.o_skew.value = f.skew.value; };
  f.addEventListener("input", () => { sync(); if (!SH.running) drawTables(); });
  $("#s-new").addEventListener("click", () => { SH.seed += 1; drawTables(); });
  $("#s-brd").addEventListener("click", runBrd);
  $("#s-lpt").addEventListener("click", () => { const m = +f.m.value; SH.assign = G.lpt(SH.w, m); SH.label = "LPT places the largest table first, each on the least loaded device."; renderShard(); });
  $("#s-opt").addEventListener("click", () => { const m = +f.m.value; const t0 = performance.now(); SH.opt = G.optimalBnb(SH.w, m); SH.assign = SH.opt.assign; SH.label = `Exact optimum by branch and bound, ${fmt.num(SH.opt.nodes)} nodes in ${(performance.now() - t0).toFixed(0)} ms.`; renderShard(); });
  sync();
  drawTables();
}

// ---------------------------------------------------------------- verification
async function initVerify() {
  const out = $("#v-out");
  let s;
  try { s = await (await fetch("data/summary.json")).json(); } catch (e) { out.innerHTML = "<p>Open the page through a web server to load the verification summary.</p>"; return; }
  const parity = Object.values(s.parity_cases).reduce((a, b) => a + b, 0);
  const sse = s.codesign.sse, cpu = s.cpu;
  const l3best = (g) => s.llama3.filter((x) => x.gpus === g && x.fits).sort((a, b) => b.mfu - a.mfu)[0];
  const sen = s.sensitivity;
  const rob = s.codesign.robustness;
  out.innerHTML = `
  <h2>How the numbers are checked</h2>
  <p>Every claim on this page comes from code that is tested against something independent of it. That means a published number, a second implementation, a simulation of the algorithm itself, or a theorem.</p>
  <ul class="checks">
    <li><span><b>${s.tests} automated tests</b> run on every commit.</span></li>
    <li><span><b>Parameter counts are exact.</b> Llama 3 8B gives 8,030,261,248, Llama 3 70B gives 70,553,706,496 and Mixtral 8x7B gives 46,702,792,704, matching the published counts to the parameter.</span></li>
    <li><span><b>FLOP counts are exact.</b> The analytical count equals <code>torch.utils.flop_counter</code> on an independently written PyTorch decoder, for dense, grouped query, multi query and mixture of experts layers, in both prefill and decode with a KV cache.</span></li>
    <li><span><b>Collective costs match the algorithm.</b> Ring all-reduce is executed step by step on real arrays. The result equals the true sum, the elapsed time equals the closed form, and each link carries 2(p − 1)/p of the buffer.</span></li>
    <li><span><b>Two implementations agree.</b> This page runs a JavaScript port of the Python model. ${fmt.num(parity)} golden cases exported from Python, covering serving, training, DLRM, PPA, the leader objective, full game solutions and exact sharding optima, match to a relative error below 10⁻⁹.</span></li>
    <li><span><b>The fast solver is exact.</b> Branch and bound returns the same chip as exhaustive search for every follower model, after evaluating ${fmt.num(sse.bnb_evals)} of ${fmt.num(sse.exhaustive_evals)} feasible designs. Its bound rests on throughput being monotone in every resource, which is itself a test.</span></li>
    <li><span><b>Game theory facts hold numerically.</b> The strong, weak and team equilibria are ordered as theory requires. Quantal response converges to the strong equilibrium as λ grows and to the uniform average at λ = 0. The price of anarchy and LPT bounds hold on random instances and are tight on the classic worst cases.</span></li>
  </ul>
  <h3>Against measurements</h3>
  <p>The CPU validation calibrates three numbers (GEMM rate ${fmt.num(cpu.calibration.gemm_flops / 1e9)} GFLOP/s, streaming bandwidth ${fmt.num(cpu.calibration.mem_bw / 1e9, 1)} GB/s, launch cost ${fmt.num(cpu.calibration.launch_s * 1e6, 1)} µs) and then predicts everything else out of sample. Mean absolute errors are ${fmt.num(100 * cpu.refined.mape_gemm_test)} percent on held out GEMMs, ${fmt.num(100 * cpu.refined.mape_prefill)} percent on prefill and ${fmt.num(100 * cpu.refined.mape_decode)} percent on decode. The roofline is optimistic for skinny matrix products on CPU because OpenBLAS packs the weight panel when the batch is above one. The repository includes a Colab notebook that runs the same protocol on a GPU.</p>
  <p>For training at scale, the Llama 3 405B configurations reported by Meta reach 43 and 41 percent MFU on 8,192 and 16,384 H100s. With full recompute (the only setting that fits in 80 GB under this model's activation accounting) and eight interleaved stages, the model predicts ${fmt.num(100 * l3best(8192).mfu, 1)} and ${fmt.num(100 * l3best(16384).mfu, 1)} percent. It also reproduces the drop between the two, which comes from the larger pipeline bubble when each data parallel group gets fewer sequences.</p>
  <figure><img src="assets/llama3_check.png" alt="Predicted MFU against reported MFU for Llama 3 405B"><figcaption>Prediction across interleaving depth and recompute policy against the reported MFU.</figcaption></figure>
  <h3>Uncertainty in the silicon model</h3>
  <p>The PPA model has ${sen.n_priors} area, energy and cost coefficients with documented ranges. Sampling them ${sen.n} times, recalibrating to the H100 each time and re-solving the game, every draw still beats the reference (median ${sen.gain_p10_p50_p90[1].toFixed(2)}x, 10th to 90th percentile ${sen.gain_p10_p50_p90[0].toFixed(2)}x to ${sen.gain_p10_p50_p90[2].toFixed(2)}x). The nominal design is the most common answer, and ${fmt.num(100 * sen.share_max_hbm)} percent of draws choose the most HBM stacks allowed.</p>
  <figure><img src="assets/sensitivity.png" alt="Distribution of the optimal design across prior draws"><figcaption>Which design wins in each draw of the priors.</figcaption></figure>
  <h3>When software is not perfectly tuned</h3>
  <p>Modelling the deployment stack as a quantal responder changes the best chip once λ drops to about 5. The robust chip gives up a little compute for up to twice the scale-up bandwidth, because a noisy deployer often lands on wide tensor parallel configurations. The design that assumes perfect tuning loses ${fmt.num(rob[0].regret_pct, 1)} percent of work per dollar at λ = 1 and nothing from λ = 10 up. Across the prior draws the median loss at λ = 2 is ${fmt.num(100 * sen.qse_regret_p50_p90[0], 1)} percent.</p>
  <figure><img src="assets/codesign_design_vs_lambda.png" alt="Optimal design versus follower rationality"><figcaption>The leader's best design as the software becomes less rational.</figcaption></figure>
  <figure><img src="assets/codesign_mix.png" alt="Optimal chip across workload mixes"><figcaption>Training pulls toward interconnect, serving toward HBM, DLRM toward compute.</figcaption></figure>
  <h3>Embedding sharding</h3>
  <p>On the 26 Criteo tables, one table with pooling factor 100 bounds the embedding stage, so table wise sharding stops helping beyond four devices. That is the case for row wise sharding of hot tables. On random power law instances, LPT stays within ${fmt.num(100 * (s.sharding.summary["8"].lpt_max - 1), 1)} percent of optimal on eight devices, and the worst selfish equilibrium found is ${s.sharding.summary["8"].ne_worst_max.toFixed(2)} times optimal against a bound of ${s.sharding.summary["8"].poa_bound.toFixed(2)}.</p>
  <figure><img src="assets/sharding.png" alt="Sharding ratios against bounds"><figcaption>Observed ratios sit under the theoretical bounds.</figcaption></figure>
  <p>Full details, assumptions and sources are in the <a href="https://github.com/ucchol/codesign-sim/blob/main/docs/verification.md">verification report</a>.</p>`;
}

// ---------------------------------------------------------------- boot
initTabs();
drawHero();
initSim();
initWhatIf();
initGame();
initShard();
initVerify();
