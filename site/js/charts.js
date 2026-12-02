// Small SVG chart helpers. No dependencies.
import * as M from "./model.js";

const NS = "http://www.w3.org/2000/svg";
export function el(tag, attrs = {}, parent = null, text = null) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
export function svg(w, h, cls = "chart") {
  const s = el("svg", { viewBox: `0 0 ${w} ${h}`, class: cls, role: "img" });
  return s;
}
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const fmt = {
  num: (x, d = 0) => Number.isFinite(x) ? x.toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }) : "n/a",
  sig: (x, s = 3) => Number.isFinite(x) ? Number(x.toPrecision(s)).toLocaleString("en-US") : "n/a",
  time: (s) => !Number.isFinite(s) ? "n/a" : s >= 1 ? `${(s).toFixed(2)} s` : s >= 1e-3 ? `${(s * 1e3).toFixed(s >= 0.1 ? 0 : 1)} ms` : `${(s * 1e6).toFixed(0)} µs`,
  bytes: (b) => b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(0)} MB`,
};

// ---------------------------------------------------------------- die floorplan
// Draws the PPA model's area breakdown at a fixed millimetre scale so two designs compare honestly.
export function floorplan(target, design, { pxPerMm = 4.6, width = 380, height = 170 } = {}) {
  const [F, S, Hs, L] = design;
  const d = M.ppaEvaluate(F, S, Hs, L);
  const a = d.area_breakdown;
  target.innerHTML = "";
  target.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const n = d.n_dies;
  const side = Math.sqrt(d.die_area_mm2) * pxPerMm;
  const stackW = 7.5 * pxPerMm;
  const gap = 1.2 * pxPerMm;
  const total = n * side + (n - 1) * gap + 2 * (stackW + gap);
  const x0 = (width - total) / 2;
  const y0 = (height - side) / 2;
  const perSide = [Math.ceil(Hs / 2), Math.floor(Hs / 2)];
  const sh = (k) => (side - (k - 1) * gap) / Math.max(k, 1);
  // HBM stacks on the two outer shorelines
  perSide.forEach((k, s) => {
    const x = s === 0 ? x0 : x0 + total - stackW;
    for (let i = 0; i < k; i++) el("rect", { x, y: y0 + i * (sh(k) + gap), width: stackW, height: sh(k), rx: 2, fill: css("--hbm") }, target);
  });
  for (let j = 0; j < n; j++) {
    const dx = x0 + stackW + gap + j * (side + gap);
    const g = el("g", {}, target);
    el("rect", { x: dx, y: y0, width: side, height: side, fill: css("--sheet"), stroke: css("--ink"), "stroke-width": 1.2 }, g);
    const share = 1 / n;
    const mm2px = pxPerMm * pxPerMm;
    const serH = a.serdes * share * mm2px / side;
    const uncH = (a.uncore + (n > 1 ? M.PPA.D2D_MM2_PER_DIE : 0)) * share * mm2px / side;
    el("rect", { x: dx, y: y0, width: side, height: serH, fill: css("--serdes") }, g);
    el("rect", { x: dx, y: y0 + side - uncH, width: side, height: uncH, fill: css("--uncore") }, g);
    const innerH = side - serH - uncH;
    // PHYs sit on the edge that faces the stacks
    const phyEdges = n === 1 ? [0, 1] : (j === 0 ? [0] : [1]);
    const phyW = a.hbm_phy * share * mm2px / innerH / phyEdges.length;
    phyEdges.forEach((e) => el("rect", { x: e === 0 ? dx : dx + side - phyW, y: y0 + serH, width: phyW, height: innerH, fill: css("--hbm"), opacity: 0.55 }, g));
    const cx = dx + (phyEdges.includes(0) ? phyW : 0);
    const cw = side - phyW * phyEdges.length;
    const sramH = a.sram * share * mm2px / cw;
    const compH = innerH - sramH;
    const sy = y0 + serH + compH / 2;
    el("rect", { x: cx, y: sy, width: cw, height: sramH, fill: css("--sram") }, g);
    // compute tiles, roughly one per 25 TFLOP/s, split above and below the SRAM band
    const tiles = Math.max(4, Math.round(F * share / 25));
    const halves = [[y0 + serH, compH / 2], [sy + sramH, compH / 2]];
    const per = Math.ceil(tiles / 2);
    const cols = Math.max(1, Math.round(Math.sqrt(per * cw / Math.max(compH / 2, 1))));
    const rows = Math.ceil(per / cols);
    halves.forEach(([yy, hh]) => {
      const tw = cw / cols, th = hh / rows;
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++)
        el("rect", { x: cx + c * tw + 0.6, y: yy + r * th + 0.6, width: Math.max(tw - 1.2, 0.5), height: Math.max(th - 1.2, 0.5), fill: css("--compute") }, g);
    });
  }
  // scale bar
  el("line", { x1: 6, x2: 6 + 10 * pxPerMm, y1: height - 6, y2: height - 6, stroke: css("--ink"), "stroke-width": 1.5 }, target);
  el("text", { x: 6, y: height - 10, "font-size": 9, fill: css("--ink-2") }, target, "10 mm");
  return d;
}

// ---------------------------------------------------------------- horizontal stacked bar
const fit = (w) => Math.min(w, Math.max(300, (typeof window !== 'undefined' ? window.innerWidth : w) - 60));
export function stackBar(parts, { width = fit(760), total = null, unit = (x) => x, palette = null } = {}) {
  const s = svg(width, 64);
  const sum = total ?? parts.reduce((a, p) => a + p.value, 0);
  const cols = palette || ["#3D5A80", "#8FB8D0", "#B8892B", "#6E7F73", "#A9B2BC", "#5E7BA3", "#D4B46A", "#1B2430", "#A23B3B"];
  let x = 0;
  const visible = parts.filter((p) => p.value > 0);
  visible.forEach((p, i) => {
    const w = p.value / sum * width;
    el("rect", { x, y: 0, width: Math.max(w, 0), height: 22, fill: p.color || cols[i % cols.length] }, s).appendChild(el("title", {}, null, `${p.label}: ${unit(p.value)}`));
    x += w;
  });
  // legend
  let lx = 0, ly = 40;
  visible.forEach((p, i) => {
    const label = `${p.label} ${unit(p.value)}`;
    const tw = label.length * 6.1 + 22;
    if (lx + tw > width) { lx = 0; ly += 16; }
    el("rect", { x: lx, y: ly - 9, width: 10, height: 10, fill: p.color || cols[i % cols.length], rx: 2 }, s);
    el("text", { x: lx + 14, y: ly }, s, label);
    lx += tw;
  });
  s.setAttribute("viewBox", `0 0 ${width} ${ly + 8}`);
  return s;
}

// ---------------------------------------------------------------- log-log roofline
export function roofline(roofs, points, { width = fit(620), height = 320 } = {}) {
  const s = svg(width, height);
  const m = { l: 56, r: 16, t: 12, b: 40 };
  const xmin = -0.5, xmax = 4, ymin = Math.log10(0.05), ymax = Math.log10(Math.max(...roofs.map((r) => r.flops)) * 2 / 1e12);
  const X = (ai) => m.l + (Math.log10(ai) - xmin) / (xmax - xmin) * (width - m.l - m.r);
  const Y = (tf) => height - m.b - (Math.log10(tf) - ymin) / (ymax - ymin) * (height - m.t - m.b);
  const ax = el("g", { class: "axis" }, s);
  for (let e = Math.ceil(xmin); e <= xmax; e++) {
    el("line", { x1: X(10 ** e), x2: X(10 ** e), y1: m.t, y2: height - m.b }, ax);
    el("text", { x: X(10 ** e), y: height - m.b + 16, "text-anchor": "middle" }, s, `${10 ** e}`);
  }
  for (let e = Math.ceil(ymin); e <= ymax; e++) {
    el("line", { x1: m.l, x2: width - m.r, y1: Y(10 ** e), y2: Y(10 ** e) }, ax);
    el("text", { x: m.l - 6, y: Y(10 ** e) + 4, "text-anchor": "end" }, s, `${10 ** e}`);
  }
  el("text", { x: (m.l + width - m.r) / 2, y: height - 6, "text-anchor": "middle" }, s, "arithmetic intensity (FLOP per HBM byte)");
  el("text", { x: 14, y: (m.t + height - m.b) / 2, transform: `rotate(-90 14 ${(m.t + height - m.b) / 2})`, "text-anchor": "middle" }, s, "TFLOP/s per device");
  roofs.forEach((r) => {
    const ridge = r.flops / r.bw;
    const pts = [[10 ** xmin, 10 ** xmin * r.bw / 1e12], [ridge, r.flops / 1e12], [10 ** xmax, r.flops / 1e12]];
    el("polyline", { points: pts.map(([a, b]) => `${X(a)},${Y(b)}`).join(" "), fill: "none", stroke: r.color, "stroke-width": r.width || 2, "stroke-dasharray": r.dash || "" }, s);
    el("text", { x: width - m.r, y: Y(r.flops / 1e12) - 5, "text-anchor": "end", fill: r.color }, s, r.label);
  });
  points.forEach((p) => {
    if (!(p.ai > 0) || !(p.rate > 0)) return;
    const cx = X(Math.min(Math.max(p.ai, 10 ** xmin), 10 ** xmax)), cy = Y(Math.max(p.rate / 1e12, 10 ** ymin));
    el(p.shape === "square" ? "rect" : "circle", p.shape === "square" ? { x: cx - 5, y: cy - 5, width: 10, height: 10, fill: p.color } : { cx, cy, r: 5.5, fill: p.color }, s);
    el("text", { x: cx + 9, y: cy + 4, fill: css("--ink") }, s, p.label);
  });
  return s;
}

// ---------------------------------------------------------------- heat map
export function heatmap(xs, ys, value, { width = 620, height = 230, xlabel = "", ylabel = "", fmtv = (v) => v.toFixed(2), mark = null } = {}) {
  const s = svg(width, height);
  const m = { l: 64, r: 10, t: 8, b: 38 };
  const cw = (width - m.l - m.r) / xs.length, ch = (height - m.t - m.b) / ys.length;
  const vals = []; ys.forEach((y, j) => xs.forEach((x, i) => { const v = value(i, j); if (Number.isFinite(v)) vals.push(v); }));
  const lo = Math.min(...vals), hi = Math.max(...vals);
  ys.forEach((y, j) => xs.forEach((x, i) => {
    const v = value(i, j);
    const yy = m.t + (ys.length - 1 - j) * ch;
    const t = Number.isFinite(v) ? (v - lo) / (hi - lo || 1) : null;
    const fill = t == null ? "#dfe3e8" : `color-mix(in oklab, #3D5A80 ${Math.round(10 + 85 * t)}%, #F7F8FA)`;
    const r = el("rect", { x: m.l + i * cw, y: yy, width: cw - 1, height: ch - 1, fill }, s);
    r.appendChild(el("title", {}, null, t == null ? `${x}, ${y}: infeasible` : `${x}, ${y}: ${fmtv(v)}`));
    if (mark && mark[0] === i && mark[1] === j) el("rect", { x: m.l + i * cw + 1, y: yy + 1, width: cw - 3, height: ch - 3, fill: "none", stroke: "#B8892B", "stroke-width": 2.5 }, s);
  }));
  xs.forEach((x, i) => { if (i % Math.ceil(xs.length / 8) === 0) el("text", { x: m.l + (i + 0.5) * cw, y: height - m.b + 14, "text-anchor": "middle" }, s, x); });
  ys.forEach((y, j) => el("text", { x: m.l - 6, y: m.t + (ys.length - 1 - j + 0.5) * ch + 4, "text-anchor": "end" }, s, y));
  el("text", { x: (m.l + width - m.r) / 2, y: height - 6, "text-anchor": "middle" }, s, xlabel);
  el("text", { x: 12, y: (height - m.b) / 2, transform: `rotate(-90 12 ${(height - m.b) / 2})`, "text-anchor": "middle" }, s, ylabel);
  return s;
}

// ---------------------------------------------------------------- device load bars (sharding)
export function loadBars(w, assign, m, { width = 700, height = 230, opt = null, highlight = -1 } = {}) {
  const s = svg(width, height);
  const mL = 70, mR = 16, mT = 10, mB = 26;
  const loads = new Array(m).fill(0);
  const cur = new Array(m).fill(0); w.forEach((x, i) => { cur[assign[i]] += x; });
  const maxW = Math.max(w.reduce((a, b) => a + b, 0) / m * 1.9, Math.max(...w) * 1.15, Math.max(...cur) * 1.08);
  const scale = (width - mL - mR) / maxW;
  const bh = (height - mT - mB) / m;
  const pal = ["#3D5A80", "#5E7BA3", "#8FB8D0", "#B8892B", "#D4B46A", "#6E7F73"];
  for (let j = 0; j < m; j++) el("text", { x: mL - 8, y: mT + j * bh + bh / 2 + 4, "text-anchor": "end" }, s, `device ${j + 1}`);
  w.forEach((x, i) => {
    const j = assign[i];
    const r = el("rect", { x: mL + loads[j] * scale, y: mT + j * bh + 4, width: Math.max(x * scale - 1.5, 0.5), height: bh - 8,
      fill: pal[i % pal.length], stroke: i === highlight ? "#1B2430" : "none", "stroke-width": 2 }, s);
    r.appendChild(el("title", {}, null, `table ${i + 1}: cost ${x.toFixed(2)}`));
    loads[j] += x;
  });
  const ms = Math.max(...loads);
  el("line", { x1: mL + ms * scale, x2: mL + ms * scale, y1: mT, y2: height - mB, stroke: "#A23B3B", "stroke-width": 1.5 }, s);
  el("text", { x: mL + ms * scale + 4, y: height - 8, fill: "#A23B3B" }, s, "makespan");
  if (opt != null) {
    el("line", { x1: mL + opt * scale, x2: mL + opt * scale, y1: mT, y2: height - mB, stroke: "#2F6B4F", "stroke-width": 1.5, "stroke-dasharray": "4 3" }, s);
    el("text", { x: mL + opt * scale - 4, y: height - 8, "text-anchor": "end", fill: "#2F6B4F" }, s, "optimum");
  }
  return s;
}

// ---------------------------------------------------------------- simple line chart
export function lineChart(series, { width = 620, height = 220, logx = false, xlabel = "", ylabel = "", fmty = (v) => v.toFixed(2) } = {}) {
  const s = svg(width, height);
  const m = { l: 56, r: 14, t: 10, b: 38 };
  const xs = series.flatMap((d) => d.points.map((p) => p[0])), ys = series.flatMap((d) => d.points.map((p) => p[1])).filter(Number.isFinite);
  const tx = (x) => (logx ? Math.log10(x) : x);
  const x0 = Math.min(...xs.map(tx)), x1 = Math.max(...xs.map(tx));
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const pad = (y1 - y0) * 0.12; y0 -= pad; y1 += pad;
  const X = (x) => m.l + (tx(x) - x0) / (x1 - x0 || 1) * (width - m.l - m.r);
  const Y = (y) => height - m.b - (y - y0) / (y1 - y0) * (height - m.t - m.b);
  const ax = el("g", { class: "axis" }, s);
  for (let k = 0; k <= 4; k++) { const y = y0 + (y1 - y0) * k / 4; el("line", { x1: m.l, x2: width - m.r, y1: Y(y), y2: Y(y) }, ax); el("text", { x: m.l - 6, y: Y(y) + 4, "text-anchor": "end" }, s, fmty(y)); }
  [...new Set(xs)].forEach((x) => el("text", { x: X(x), y: height - m.b + 15, "text-anchor": "middle" }, s, x));
  el("text", { x: (m.l + width - m.r) / 2, y: height - 4, "text-anchor": "middle" }, s, xlabel);
  el("text", { x: 12, y: (height - m.b) / 2, transform: `rotate(-90 12 ${(height - m.b) / 2})`, "text-anchor": "middle" }, s, ylabel);
  series.forEach((d) => {
    el("polyline", { points: d.points.filter((p) => Number.isFinite(p[1])).map((p) => `${X(p[0])},${Y(p[1])}`).join(" "), fill: "none", stroke: d.color, "stroke-width": 2, "stroke-dasharray": d.dash || "" }, s);
    d.points.forEach((p) => Number.isFinite(p[1]) && el("circle", { cx: X(p[0]), cy: Y(p[1]), r: 3.5, fill: d.color }, s));
    const last = d.points[d.points.length - 1];
    if (d.label) el("text", { x: X(last[0]) - 4, y: Y(last[1]) - 8, "text-anchor": "end", fill: d.color }, s, d.label);
  });
  return s;
}
