// JavaScript port of the codesign Python package (scalar form).
// Every function mirrors its Python counterpart line for line; tests/js/parity.mjs
// checks agreement to 1e-9 relative error on golden cases exported from Python.

export const DTYPE_BYTES = { fp32: 4, bf16: 2, fp16: 2, fp8: 1, int8: 1, int4: 0.5 };

const HW_DEFAULTS = { gemm_eff: 0.80, mem_eff: 0.85, vector_ratio: 8.0, kernel_us: 3.0, link_us: 0.7,
  scaleout_us: 5.0, overlap: 1.0, gemm_m_half: 0.0 };

export function accel(o) { return Object.assign({}, HW_DEFAULTS, o); }

export const PRESETS = {
  "A100-SXM-80GB": accel({ name: "A100-SXM-80GB", peak_tflops: 312.0, fp8_speedup: 1.0, hbm_gb: 80, hbm_tbps: 2.039, sram_mb: 40, sram_tbps: 5.0, scaleup_gbps: 300, scaleup_domain: 8, scaleout_gbps: 25, tdp_w: 400 }),
  "H100-SXM": accel({ name: "H100-SXM", peak_tflops: 989.4, fp8_speedup: 2.0, hbm_gb: 80, hbm_tbps: 3.35, sram_mb: 50, sram_tbps: 5.5, scaleup_gbps: 450, scaleup_domain: 8, scaleout_gbps: 50, tdp_w: 700 }),
  "B200": accel({ name: "B200", peak_tflops: 2250.0, fp8_speedup: 2.0, hbm_gb: 180, hbm_tbps: 7.75, sram_mb: 126, sram_tbps: 12.0, scaleup_gbps: 900, scaleup_domain: 8, scaleout_gbps: 50, tdp_w: 1000 }),
  "MI300X": accel({ name: "MI300X", peak_tflops: 1307.4, fp8_speedup: 2.0, hbm_gb: 192, hbm_tbps: 5.3, sram_mb: 256, sram_tbps: 14.0, scaleup_gbps: 448, scaleup_domain: 8, scaleout_gbps: 50, tdp_w: 750 }),
  "L4": accel({ name: "L4", peak_tflops: 121.0, fp8_speedup: 2.0, hbm_gb: 24, hbm_tbps: 0.300, sram_mb: 48, sram_tbps: 2.0, scaleup_gbps: 32, scaleup_domain: 1, scaleout_gbps: 12.5, tdp_w: 72 }),
  "T4": accel({ name: "T4", peak_tflops: 65.0, fp8_speedup: 1.0, hbm_gb: 16, hbm_tbps: 0.320, sram_mb: 4, sram_tbps: 1.0, scaleup_gbps: 16, scaleup_domain: 1, scaleout_gbps: 12.5, tdp_w: 70 }),
};

export function scaled(hw, k = {}) {
  const c = k.compute ?? 1, b = k.bandwidth ?? 1, cap = k.capacity ?? 1, i = k.interconnect ?? 1, s = k.sram ?? 1;
  return Object.assign({}, hw, { name: hw.name + "*", peak_tflops: hw.peak_tflops * c, hbm_tbps: hw.hbm_tbps * b,
    hbm_gb: hw.hbm_gb * cap, scaleup_gbps: hw.scaleup_gbps * i, sram_mb: hw.sram_mb * s, sram_tbps: hw.sram_tbps * s });
}

const H = {
  flops: (hw) => hw.peak_tflops * 1e12, hbm_bw: (hw) => hw.hbm_tbps * 1e12, hbm_bytes: (hw) => hw.hbm_gb * 1e9,
  sram_bytes: (hw) => hw.sram_mb * 1e6, sram_bw: (hw) => hw.sram_tbps * 1e12,
};

// ---------------------------------------------------------------- models
export function tcfg(name, n_layers, d_model, n_heads, n_kv_heads, head_dim, ffn_dim, vocab, n_experts = 0, top_k = 0, tied = false) {
  return { name, n_layers, d_model, n_heads, n_kv_heads, head_dim, ffn_dim, vocab, n_experts, top_k, tied_embeddings: tied };
}
export const TRANSFORMERS = {
  "llama3-8b": tcfg("llama3-8b", 32, 4096, 32, 8, 128, 14336, 128256),
  "llama3-70b": tcfg("llama3-70b", 80, 8192, 64, 8, 128, 28672, 128256),
  "llama3.1-405b": tcfg("llama3.1-405b", 126, 16384, 128, 8, 128, 53248, 128256),
  "mixtral-8x7b": tcfg("mixtral-8x7b", 32, 4096, 32, 8, 128, 14336, 32000, 8, 2),
  "tiny-llama": tcfg("tiny-llama", 4, 1024, 16, 4, 64, 2816, 8192),
};
const isMoe = (m) => m.n_experts > 0;
const attnParams = (m) => m.d_model * m.n_heads * m.head_dim + 2 * m.d_model * m.n_kv_heads * m.head_dim + m.n_heads * m.head_dim * m.d_model;
const expertParams = (m) => 3 * m.d_model * m.ffn_dim;
const mlpParams = (m) => isMoe(m) ? m.n_experts * expertParams(m) + m.d_model * m.n_experts : expertParams(m);
const activeMlpParams = (m) => isMoe(m) ? m.top_k * expertParams(m) + m.d_model * m.n_experts : expertParams(m);
const normParams = (m) => 2 * m.d_model;
const embParams = (m) => m.vocab * m.d_model * (m.tied_embeddings ? 1 : 2);
export const paramCount = (m) => m.n_layers * (attnParams(m) + mlpParams(m) + normParams(m)) + embParams(m) + m.d_model;
export const activeParamCount = (m) => m.n_layers * (attnParams(m) + activeMlpParams(m) + normParams(m)) + embParams(m) + m.d_model;
export const kvBytesPerToken = (m, b = 2) => 2 * m.n_layers * m.n_kv_heads * m.head_dim * b;
export { attnParams, activeMlpParams, expertParams };

const CRITEO_ROWS = [40000000, 40000000, 40000000, 40000000, 40000000, 3067956, 590152, 405282, 39060, 20265, 17295, 12973, 11938, 7424, 7122, 2209, 1543, 976, 155, 108, 63, 36, 14, 10, 4, 3];
const POOLING = [100, 27, 12, 10, 9, 8, 7, 6, 6, 5, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
export const DLRMS = {
  "dlrm-dcnv2": { name: "dlrm-dcnv2", rows: CRITEO_ROWS, pool: POOLING, emb_dim: 128, dense_features: 13,
    bottom_mlp: [512, 256, 128], top_mlp: [1024, 1024, 512, 256, 1], cross_layers: 3, cross_rank: 512, zipf_alpha: 1.05 },
};
const interactionDim = (c) => c.rows.length * c.emb_dim + c.bottom_mlp[c.bottom_mlp.length - 1];
export function denseFlopsPerSample(c) {
  let f = 0, prev = c.dense_features;
  for (const w of c.bottom_mlp) { f += 2 * prev * w; prev = w; }
  const F = interactionDim(c);
  f += c.cross_layers * 2 * (2 * F * c.cross_rank);
  prev = F;
  for (const w of c.top_mlp) { f += 2 * prev * w; prev = w; }
  return f;
}
function denseParams(c) {
  let p = 0, prev = c.dense_features;
  for (const w of c.bottom_mlp) { p += prev * w + w; prev = w; }
  const F = interactionDim(c);
  p += c.cross_layers * (2 * F * c.cross_rank + F);
  prev = F;
  for (const w of c.top_mlp) { p += prev * w + w; prev = w; }
  return p;
}

// ---------------------------------------------------------------- comm
function allreduceTime(n, p, bw, a) { p = Math.max(p, 1); return p > 1 ? 2 * (p - 1) / p * n / bw + 2 * (p - 1) * a : 0; }
function allgatherTime(n, p, bw, a) { p = Math.max(p, 1); return p > 1 ? (p - 1) / p * n / bw + (p - 1) * a : 0; }
const alltoallTime = allgatherTime;
function p2pTime(n, bw, a, active) { return active ? n / bw + a : 0; }
function groupLink(hw, size, stride = 1) {
  const inside = size * stride <= hw.scaleup_domain;
  return [(inside ? hw.scaleup_gbps : hw.scaleout_gbps) * 1e9, (inside ? hw.link_us : hw.scaleout_us) * 1e-6];
}

// ---------------------------------------------------------------- ops
function op(name, kind, o) { return Object.assign({ name, kind, flops: 0, w_bytes: 0, io_bytes: 0, count: 1, mnk: null, collective: "", comm_bytes: 0, group: 1, stride: 1, fp8: false }, o); }

export function forwardOps(m, { batch, new_tokens, past = 0, tp = 1, ep = 1, w_bytes = 2, a_bytes = 2, kv_bytes = 2, fp8_compute = false, causal_skip = true, lm_head_tokens = null, layers = null }) {
  const B = batch, S = new_tokens, P = past, t = tp, e = ep, wb = w_bytes, ab = a_bytes, kvb = kv_bytes;
  const L = layers == null ? m.n_layers : layers;
  const d = m.d_model, dh = m.head_dim, f = m.ffn_dim, V = m.vocab;
  const moeEp = isMoe(m) && e > 1;
  const tAtt = moeEp ? 1 : t;
  const BAtt = moeEp ? B / e : B;
  const T = BAtt * S;
  const hT = m.n_heads / tAtt;
  const kvT = Math.ceil(m.n_kv_heads / tAtt);
  const qkvCols = (hT + 2 * kvT) * dh;
  const ops = [];
  ops.push(op("norm_in", "vector", { flops: 8 * T * d, io_bytes: 2 * T * d * ab, count: L }));
  ops.push(op("qkv_proj", "gemm", { flops: 2 * T * d * qkvCols, w_bytes: d * qkvCols * wb, io_bytes: T * d * ab + T * qkvCols * ab, count: L, mnk: [T, qkvCols, d], fp8: fp8_compute }));
  ops.push(op("rope_kv_write", "vector", { flops: 6 * T * (hT + kvT) * dh, io_bytes: 2 * T * (hT + kvT) * dh * ab + T * 2 * kvT * dh * kvb, count: L }));
  const cEff = P + (causal_skip ? (S + 1) / 2 : S);
  ops.push(op("attention", "attn", { flops: 4 * BAtt * S * cEff * hT * dh, io_bytes: BAtt * (P + S) * 2 * kvT * dh * kvb + 2 * T * hT * dh * ab, count: L }));
  ops.push(op("o_proj", "gemm", { flops: 2 * T * hT * dh * d, w_bytes: hT * dh * d * wb, io_bytes: T * hT * dh * ab + T * d * ab, count: L, mnk: [T, d, hT * dh], fp8: fp8_compute }));
  ops.push(op("attn_allreduce", "comm", { collective: "allreduce", comm_bytes: T * d * ab, group: tAtt, count: L }));
  ops.push(op("residual_norm", "vector", { flops: 8 * T * d, io_bytes: 4 * T * d * ab, count: L }));
  if (!isMoe(m)) {
    const fT = f / t;
    ops.push(op("gate_up_proj", "gemm", { flops: 2 * T * d * 2 * fT, w_bytes: 2 * d * fT * wb, io_bytes: T * d * ab + 2 * T * fT * ab, count: L, mnk: [T, 2 * fT, d], fp8: fp8_compute }));
    ops.push(op("swiglu", "vector", { flops: 5 * T * fT, io_bytes: 3 * T * fT * ab, count: L }));
    ops.push(op("down_proj", "gemm", { flops: 2 * T * fT * d, w_bytes: fT * d * wb, io_bytes: T * fT * ab + T * d * ab, count: L, mnk: [T, d, fT], fp8: fp8_compute }));
    ops.push(op("mlp_allreduce", "comm", { collective: "allreduce", comm_bytes: T * d * ab, group: t, count: L }));
  } else {
    const E = m.n_experts, k = m.top_k;
    ops.push(op("router", "gemm", { flops: 2 * T * d * E, w_bytes: d * E * wb, io_bytes: T * d * ab, count: L, mnk: [T, E, d] }));
    const TGlob = B * S;
    const pTouch = 1 - Math.pow(1 - k / E, TGlob);
    let expertsDev, split, tokDev;
    if (moeEp) { expertsDev = E / e; split = 1; tokDev = TGlob * k / e; } else { expertsDev = E; split = t; tokDev = TGlob * k; }
    const fS = f / split;
    const wTouch = expertsDev * pTouch * 3 * d * fS * wb;
    ops.push(op("experts", "gemm", { flops: 2 * tokDev * 3 * d * fS, w_bytes: wTouch, io_bytes: tokDev * (2 * d + 3 * fS) * ab, count: L, mnk: [tokDev / Math.max(expertsDev * pTouch, 1), 3 * fS, d], fp8: fp8_compute }));
    if (moeEp) ops.push(op("moe_alltoall", "comm", { collective: "alltoall", comm_bytes: 2 * (TGlob / e) * k * d * ab, group: e, count: L }));
    else ops.push(op("mlp_allreduce", "comm", { collective: "allreduce", comm_bytes: T * d * ab, group: t, count: L }));
  }
  ops.push(op("residual", "vector", { flops: T * d, io_bytes: 3 * T * d * ab, count: L }));
  if (layers == null || lm_head_tokens != null) {
    const nOut = lm_head_tokens == null ? BAtt : lm_head_tokens;
    const vT = V / tAtt;
    ops.push(op("embedding", "vector", { io_bytes: 2 * T * d * ab, count: 1 }));
    ops.push(op("lm_head", "gemm", { flops: 2 * nOut * d * vT, w_bytes: d * vT * wb, io_bytes: nOut * d * ab + nOut * vT * 4, count: 1, mnk: [nOut, vT, d], fp8: fp8_compute }));
  }
  return ops;
}

export function weightBytesPerDevice(m, tp = 1, ep = 1, pp = 1, wb = 2) {
  let attn, mlp, emb;
  if (isMoe(m) && ep > 1) {
    attn = attnParams(m); mlp = m.n_experts * expertParams(m) / ep + m.d_model * m.n_experts; emb = embParams(m);
  } else {
    const hT = m.n_heads / tp, kvT = Math.ceil(m.n_kv_heads / tp);
    attn = m.d_model * (hT + 2 * kvT) * m.head_dim + hT * m.head_dim * m.d_model;
    mlp = !isMoe(m) ? mlpParams(m) / tp : (m.n_experts * expertParams(m) / tp + m.d_model * m.n_experts);
    emb = embParams(m) / tp;
  }
  const perLayer = attn + mlp + normParams(m);
  return (m.n_layers * perLayer / pp + emb / pp + m.d_model) * wb;
}

const tileSize = (hw, eb) => Math.sqrt(Math.max(H.sram_bytes(hw), 1) / (3 * eb));

export function opTime(o, hw, wResident = 0, aBytes = 2) {
  if (o.kind === "comm") {
    const [bw, a] = groupLink(hw, o.group, o.stride);
    let t;
    if (o.collective === "allreduce") t = allreduceTime(o.comm_bytes, o.group, bw, a);
    else if (o.collective === "alltoall") t = alltoallTime(o.comm_bytes, o.group, bw, a);
    else if (o.collective === "p2p") t = p2pTime(o.comm_bytes, bw, a, o.group > 1);
    else throw new Error(o.collective);
    return [t, 0, 0];
  }
  const flops = o.flops;
  let rate;
  if (o.kind === "vector") rate = H.flops(hw) / hw.vector_ratio;
  else rate = H.flops(hw) * hw.gemm_eff * (o.fp8 ? hw.fp8_speedup : 1);
  const wres = Math.min(Math.max(wResident, 0), 1);
  let hbm = o.io_bytes + (1 - wres) * o.w_bytes;
  if (o.mnk) {
    const [M, N, K] = o.mnk;
    const a = tileSize(hw, aBytes);
    const compulsoryIn = (M * K + K * N) * aBytes;
    const tiledIn = 2 * M * N * K * aBytes / a;
    hbm += Math.max(tiledIn - compulsoryIn, 0);
    const skinny = Math.min(M, N);
    rate = rate * skinny / (skinny + hw.gemm_m_half);
  }
  const tc = flops / rate;
  const tm = Math.max(hbm / (H.hbm_bw(hw) * hw.mem_eff), wres * o.w_bytes / H.sram_bw(hw));
  const t = Math.max(tc, tm) + (1 - hw.overlap) * Math.min(tc, tm) + hw.kernel_us * 1e-6;
  return [t, hbm, flops];
}

export function timeOps(ops, hw, wResident = 0, aBytes = 2) {
  let total = 0, hbmT = 0, flT = 0;
  const bd = {};
  for (const o of ops) {
    const [t, hbm, fl] = opTime(o, hw, wResident, aBytes);
    bd[o.name] = (bd[o.name] || 0) + t * o.count;
    total += t * o.count; hbmT += hbm * o.count; flT += fl * o.count;
  }
  return [total, bd, hbmT, flT];
}

const weightResidency = (hw, wdev, usable = 0.75) => Math.min(Math.max(usable * H.sram_bytes(hw) / Math.max(wdev, 1), 0), 1);

export function matmulFlops(ops) { let t = 0; for (const o of ops) if (o.kind === "gemm" || o.kind === "attn") t += o.flops * o.count; return t; }

// ---------------------------------------------------------------- inference
export function step(m, hw, { batch, new_tokens, past, tp = 1, ep = 1, pp = 1, wq = "bf16", kvq = "bf16", causal_skip = true }) {
  const wb = DTYPE_BYTES[wq], kvb = DTYPE_BYTES[kvq], fp8 = wq === "fp8";
  const layers = m.n_layers / pp;
  const ops = forwardOps(m, { batch, new_tokens, past, tp, ep, w_bytes: wb, kv_bytes: kvb, fp8_compute: fp8, causal_skip, layers,
    lm_head_tokens: !(isMoe(m) && ep > 1) ? batch : batch / ep });
  const wdev = weightBytesPerDevice(m, tp, ep, pp, wb);
  const wres = weightResidency(hw, wdev);
  const layerOps = ops.filter((o) => o.name !== "embedding" && o.name !== "lm_head");
  const headOps = ops.filter((o) => o.name === "embedding" || o.name === "lm_head");
  const [tl, bd, hbmL, flL] = timeOps(layerOps, hw, wres);
  const [th, bdH, hbmH, flH] = timeOps(headOps, hw, wres);
  const [bw, a] = groupLink(hw, pp, tp);
  const act = batch * new_tokens * m.d_model * 2;
  const hop = p2pTime(act, bw, a, pp > 1);
  const total = pp * tl + th + (pp - 1) * hop;
  const stage = tl + th + (pp > 1 ? hop : 0);
  const out = {};
  for (const k in bd) out[k] = bd[k] * pp;
  Object.assign(out, bdH);
  out.pp_p2p = (pp - 1) * hop;
  return { time: total, stage_time: stage, breakdown: out, hbm_bytes: hbmL * pp + hbmH, flops: flL * pp + flH };
}

export function memoryPerDevice(m, { batch, max_ctx, tp = 1, ep = 1, pp = 1, wq = "bf16", kvq = "bf16", prefill_tokens = 0 }) {
  const wb = DTYPE_BYTES[wq], kvb = DTYPE_BYTES[kvq];
  const weights = weightBytesPerDevice(m, tp, ep, pp, wb);
  let kvT, seqs;
  if (isMoe(m) && ep > 1) { kvT = m.n_kv_heads; seqs = batch / ep; } else { kvT = Math.ceil(m.n_kv_heads / tp); seqs = batch; }
  const kv = seqs * max_ctx * 2 * (m.n_layers / pp) * kvT * m.head_dim * kvb;
  const width = Math.max(m.d_model, m.ffn_dim / tp);
  const act = 4 * prefill_tokens * width * 2;
  return [weights + kv + act, { weights, kv_cache: kv, activations: act }];
}

export function serve(m, hw, { batch, prompt = 2048, gen = 512, tp = 1, ep = 1, pp = 1, wq = "bf16", kvq = "bf16", mem_headroom = 0.92 }) {
  const B = batch;
  const pfB = step(m, hw, { batch: B, new_tokens: prompt, past: 0, tp, ep, pp, wq, kvq });
  const pf1 = step(m, hw, { batch: 1, new_tokens: prompt, past: 0, tp, ep, pp, wq, kvq });
  const meanCtx = prompt + gen / 2;
  const dec = step(m, hw, { batch: B / pp, new_tokens: 1, past: meanCtx, tp, ep, pp, wq, kvq });
  const tpot = pp * dec.stage_time;
  const devices = tp * pp;
  const totalTime = pfB.time + gen * tpot;
  const tput = B * gen / totalTime;
  const [mem, memBd] = memoryPerDevice(m, { batch: B, max_ctx: prompt + gen, tp, ep, pp, wq, kvq, prefill_tokens: prompt * B / pp });
  return {
    ttft_s: pf1.time, tpot_s: tpot, throughput_tok_s: tput, throughput_per_device: tput / devices, devices,
    memory_bytes: mem, memory_breakdown: memBd, fits: mem <= mem_headroom * H.hbm_bytes(hw),
    decode_breakdown: dec.breakdown, prefill_breakdown: pfB.breakdown,
    flops_rate: (pfB.flops + gen * pp * dec.flops) / totalTime / devices,
    hbm_rate: (pfB.hbm_bytes + gen * pp * dec.hbm_bytes) / totalTime / devices,
    decode_ai: dec.flops / dec.hbm_bytes, decode_rate: dec.flops / dec.time,
    prefill_ai: pfB.flops / pfB.hbm_bytes, prefill_rate: pfB.flops / pfB.time,
  };
}

// ---------------------------------------------------------------- training
function scaledOps(ops, fm, bm) {
  return ops.map((o) => o.kind === "comm" ? o : Object.assign({}, o, { flops: o.flops * fm * (o.kind === "attn" ? 1.25 : 1), w_bytes: o.w_bytes * bm, io_bytes: o.io_bytes * bm }));
}
export function modelFlopsPerToken(m, seq) {
  return 3 * matmulFlops(forwardOps(m, { batch: 1, new_tokens: seq, past: 0, causal_skip: false, lm_head_tokens: seq })) / seq;
}
export function trainStep(m, hw, { seq, global_batch, tp = 1, pp = 1, dp = 1, mbs = 1, vpp = 1, recompute = "none", dp_overlap = 0.9, grad_bytes = 2, wq = "bf16" }) {
  const t = tp, p = pp, d_ = dp, b = mbs, v = vpp;
  const nMb = global_batch / (d_ * b);
  const wb = DTYPE_BYTES[wq];
  const fwd = forwardOps(m, { batch: b, new_tokens: seq, past: 0, tp, w_bytes: wb, fp8_compute: wq === "fp8", layers: m.n_layers / p, lm_head_tokens: b * seq });
  fwd.forEach((o) => { o.stride = 1; });
  const bwd = scaledOps(fwd, 2, 2);
  const [tf, bdF, , flF] = timeOps(fwd, hw);
  const [tb, bdB, , flB] = timeOps(bwd, hw);
  let tr;
  if (recompute === "full") tr = tf; else if (recompute === "selective") tr = bdF.attention || 0; else if (recompute === "none") tr = 0; else throw new Error(recompute);
  const tMb = tf + tb + tr;
  let commMb = 0;
  for (const k of ["attn_allreduce", "mlp_allreduce"]) commMb += (bdF[k] || 0) + (bdB[k] || 0);
  const [bwPP, aPP] = groupLink(hw, p, t);
  const act = b * seq * m.d_model * 2 / t;
  const hop = p2pTime(act, bwPP, aPP, p > 1);
  const slots = nMb + (p - 1) / v;
  const ppOn = p > 1 ? 1 : 0;
  const tPipe = slots * (tMb + 2 * v * hop * ppOn);
  const bubble = (p - 1) / v * tMb;
  const paramsDev = weightBytesPerDevice(m, tp, 1, pp, 1);
  const [bwDP, aDP] = groupLink(hw, d_, t * p);
  const tDp = 2 * allgatherTime(paramsDev * grad_bytes, d_, bwDP, aDP);
  const exposed = (1 - dp_overlap) * tDp;
  const tOpt = 32 * paramsDev / d_ / (H.hbm_bw(hw) * hw.mem_eff);
  const stepTime = tPipe + exposed + tOpt;
  const tokens = global_batch * seq;
  const nDev = t * p * d_;
  const mf = modelFlopsPerToken(m, seq) * tokens;
  const weights = paramsDev * wb, grads = paramsDev * 4, optim = paramsDev * 12 / d_;
  let actTok = 2 * (4 * m.d_model + (2 * m.n_heads + 2 * m.n_kv_heads) * m.head_dim + 3 * m.ffn_dim) / t;
  if (recompute === "full") actTok = 2 * m.d_model / t;
  const inFlight = m.n_layers * (1 + (p - 1) / (p * v));
  const acts = inFlight * b * seq * actTok;
  const mem = weights + grads + optim + acts;
  return {
    step_time_s: stepTime, mfu: mf / (stepTime * nDev * H.flops(hw)), tokens_per_s_per_device: tokens / stepTime / nDev,
    tflops_per_device: mf / stepTime / nDev / 1e12, devices: nDev, memory_bytes: mem, fits: mem <= 0.92 * H.hbm_bytes(hw),
    breakdown: { compute: nMb * (tMb - commMb), tp_comm: nMb * commMb, pp_bubble: bubble, pp_p2p: slots * 2 * v * hop * ppOn, dp_exposed: exposed, optimizer: tOpt },
    memory_breakdown: { weights, grads, optimizer: optim, activations: acts },
    hw_flops_per_step: (flF + flB) * nMb * nDev,
  };
}

// ---------------------------------------------------------------- DLRM
export function zipfHitRate(cached, total, alpha) {
  let C = Math.max(cached, 1); const N = Math.max(total, 1); C = Math.min(C, N);
  if (Math.abs(alpha - 1) < 1e-9) return N > 1 ? Math.log(C) / Math.log(N) : 1;
  const num = Math.pow(C, 1 - alpha) - 1, den = Math.pow(N, 1 - alpha) - 1;
  return N > 1 ? num / (den === 0 ? 1 : den) : 1;
}
function argsortDesc(w) { return w.map((x, i) => i).sort((a, b) => (w[b] - w[a]) || (a - b)); }
function argmin(a) { let j = 0; for (let i = 1; i < a.length; i++) if (a[i] < a[j]) j = i; return j; }
export function lptAssignment(w, n) {
  const loads = new Array(n).fill(0), assign = new Array(w.length).fill(0);
  for (const i of argsortDesc(w)) { const j = argmin(loads); assign[i] = j; loads[j] += w[i]; }
  return assign;
}
export function dlrmInfer(c, hw, { batch, n_dev = 1, emb_dtype = "fp16", random_eff = 0.55, mem_headroom = 0.9 }) {
  const eb = DTYPE_BYTES[emb_dtype], n = n_dev, B = batch, nt = c.rows.length;
  const traffic = c.pool.map((p) => p * c.emb_dim);
  const assignment = lptAssignment(traffic, n);
  const cache = 0.5 * H.sram_bytes(hw);
  let tEmb = 0;
  const tableMem = new Array(n).fill(0);
  for (let j = 0; j < n; j++) {
    const idx = []; for (let i = 0; i < nt; i++) if (assignment[i] === j) idx.push(i);
    if (!idx.length) continue;
    const tsum = idx.reduce((s, i) => s + traffic[i], 0);
    let hbmB = 0, sramB = 0;
    for (const i of idx) {
      const rows = cache * (traffic[i] / tsum) / (c.emb_dim * eb);
      const hit = zipfHitRate(rows, c.rows[i], c.zipf_alpha);
      const g = B * c.pool[i] * c.emb_dim * eb;
      hbmB += g * (1 - hit); sramB += g * hit;
      tableMem[j] += c.rows[i] * c.emb_dim * eb;
    }
    const tj = Math.max(hbmB / (H.hbm_bw(hw) * random_eff), sramB / H.sram_bw(hw)) + idx.length * hw.kernel_us * 1e-6 / 8;
    tEmb = Math.max(tEmb, tj);
  }
  let maxTables = 0; for (let j = 0; j < n; j++) maxTables = Math.max(maxTables, assignment.filter((a) => a === j).length);
  const [bw, a] = groupLink(hw, n, 1);
  const tA2a = alltoallTime(B * maxTables * c.emb_dim * 2, n, bw, a);
  const F = interactionDim(c);
  const flops = denseFlopsPerSample(c) * B / n;
  const denseW = denseParams(c) * 2;
  const tc = flops / (H.flops(hw) * hw.gemm_eff);
  const tm = (denseW + B / n * F * 2 * 6) / (H.hbm_bw(hw) * hw.mem_eff);
  const tDense = Math.max(tc, tm) + 12 * hw.kernel_us * 1e-6;
  const latency = tEmb + tA2a + tDense;
  const mem = Math.max(...tableMem) + denseW + B / n * F * 2 * 8;
  const poolSum = c.pool.reduce((s, x) => s + x, 0);
  return {
    latency_s: latency, throughput_samples_s: B / latency, throughput_per_device: B / latency / n,
    fits: mem <= mem_headroom * H.hbm_bytes(hw), memory_bytes: mem,
    breakdown: { embedding: tEmb, alltoall: tA2a, dense: tDense },
    flops_rate: denseFlopsPerSample(c) * B / latency / n, hbm_rate: B * poolSum * c.emb_dim * eb / latency / n, devices: n,
  };
}

// ---------------------------------------------------------------- PPA
export const PRIORS = {
  sram_mm2_per_mb: 1.0, hbm_phy_mm2: 12.0, link_mm2_per_gbps: 0.12, uncore_mm2: 80.0, hbm_pj_per_bit: 3.5,
  link_pj_per_bit: 5.0, static_w_per_mm2: 0.08, wafer_usd: 17000.0, d0_per_cm2: 0.10,
  hbm_usd_per_stack: 360.0, package_usd_per_mm2: 1.0, system_usd: 10000.0, usd_per_kwh: 0.08, pue: 1.25, lifetime_years: 4.0,
};
export const PPA = { HBM_STACK_GB: 24.0, HBM_STACK_TBPS: 1.0, SRAM_TBPS_PER_MB: 0.11, RETICLE_MM2: 830.0, MAX_DIES: 2, D2D_MM2_PER_DIE: 30.0, MAX_POWER_W: 1200.0 };
export const H100_REF = { tflops: 989.4, sram_mb: 50.0, hbm_phys: 6, hbm_tbps: 3.35, link_gbps: 450.0, area_mm2: 814.0, tdp_w: 700.0 };

export function ppaParams(values = PRIORS) {
  const v = Object.assign({}, values), r = H100_REF;
  const other = r.sram_mb * v.sram_mm2_per_mb + r.hbm_phys * v.hbm_phy_mm2 + r.link_gbps * v.link_mm2_per_gbps + v.uncore_mm2;
  const tflops_per_mm2 = r.tflops / (r.area_mm2 - other);
  const pHbm = r.hbm_tbps * 1e12 * 8 * v.hbm_pj_per_bit * 1e-12;
  const pLink = 2 * r.link_gbps * 1e9 * 8 * v.link_pj_per_bit * 1e-12;
  const pStatic = r.area_mm2 * v.static_w_per_mm2;
  const pj_per_flop = (r.tdp_w - pHbm - pLink - pStatic) / (r.tflops * 1e12) * 1e12;
  return { values: v, tflops_per_mm2, pj_per_flop };
}
const DEFAULT_PPA = ppaParams();

export function ppaEvaluate(F, S, Hs, Lk, P = DEFAULT_PPA, hbmTbps = null) {
  const v = P.values;
  const areaCore = F / P.tflops_per_mm2 + S * v.sram_mm2_per_mb + Hs * v.hbm_phy_mm2 + Lk * v.link_mm2_per_gbps + v.uncore_mm2;
  let nDies = Math.ceil(areaCore / PPA.RETICLE_MM2);
  const area = areaCore + (nDies > 1 ? nDies * PPA.D2D_MM2_PER_DIE : 0);
  nDies = Math.ceil(area / PPA.RETICLE_MM2);
  const dieArea = area / nDies;
  const hbm = hbmTbps == null ? Hs * PPA.HBM_STACK_TBPS : hbmTbps;
  const pC = F * 1e12 * P.pj_per_flop * 1e-12, pH = hbm * 1e12 * 8 * v.hbm_pj_per_bit * 1e-12;
  const pL = 2 * Lk * 1e9 * 8 * v.link_pj_per_bit * 1e-12, pS = area * v.static_w_per_mm2;
  const tdp = pC + pH + pL + pS;
  const wafer = Math.PI * 150 * 150;
  const dpw = wafer / dieArea - Math.PI * 300 / Math.sqrt(2 * dieArea);
  const yld = Math.pow(1 + dieArea / 100 * v.d0_per_cm2 / 3, -3);
  const dieCost = v.wafer_usd / (dpw * yld);
  const capex = nDies * dieCost + Hs * v.hbm_usd_per_stack + area * v.package_usd_per_mm2 + v.system_usd;
  return { area_mm2: area, n_dies: nDies, die_area_mm2: dieArea, tdp_w: tdp,
    power_breakdown: { compute: pC, hbm: pH, link: pL, static: pS }, die_cost_usd: dieCost, yield: yld, capex_usd: capex,
    feasible: nDies <= PPA.MAX_DIES && tdp <= PPA.MAX_POWER_W, hbm_tbps: hbm, hbm_gb: Hs * PPA.HBM_STACK_GB,
    area_breakdown: { compute: F / P.tflops_per_mm2, sram: S * v.sram_mm2_per_mb, hbm_phy: Hs * v.hbm_phy_mm2, serdes: Lk * v.link_mm2_per_gbps, uncore: v.uncore_mm2 } };
}
export function operatingPower(d, flopsRate, hbmRate, P = DEFAULT_PPA) {
  const v = P.values;
  return Math.min(d.power_breakdown.static + flopsRate * P.pj_per_flop * 1e-12 + hbmRate * 8 * v.hbm_pj_per_bit * 1e-12, d.tdp_w);
}
export function tcoPerHour(d, powerW, P = DEFAULT_PPA) {
  const v = P.values;
  return d.capex_usd / (v.lifetime_years * 365 * 24) + powerW / 1000 * v.pue * v.usd_per_kwh;
}
export function designAccel(F, S, Hs, Lk) {
  return accel({ name: "design", peak_tflops: F, fp8_speedup: 2.0, hbm_gb: Hs * PPA.HBM_STACK_GB, hbm_tbps: Hs * PPA.HBM_STACK_TBPS,
    sram_mb: S, sram_tbps: S * PPA.SRAM_TBPS_PER_MB, scaleup_gbps: Lk, scaleup_domain: 8, scaleout_gbps: 50.0, tdp_w: 700.0 });
}
