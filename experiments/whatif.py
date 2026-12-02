"""Which resource matters? Double one resource of an H100 at a time and re-tune software.

For each workload the follower re-optimises its configuration on the modified chip
(that is the co-design point: a bandwidth upgrade can change the best batch or TP
degree). Also reports the speedup a fixed configuration would see, which is what a
naive per kernel analysis measures.

Writes results/whatif.json and figures/whatif.png, figures/roofline.png.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codesign import inference                 # noqa: E402
from codesign.games import stackelberg as SG    # noqa: E402
from codesign.hardware import PRESETS, get       # noqa: E402
from codesign.models import TRANSFORMERS         # noqa: E402

from plotstyle import save, setup               # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
KNOBS = ["compute", "bandwidth", "capacity", "interconnect", "sram"]


def workloads():
    W = SG.default_workloads()
    lat = SG.Workload("llm-serve-interactive", "llm_serve", TRANSFORMERS["llama3-70b"], 1.0,
                      dict(prompt=2048, gen=512, slo_tpot=0.015, slo_ttft=0.5))
    moe = SG.Workload("moe-serve", "llm_serve", TRANSFORMERS["mixtral-8x7b"], 1.0,
                      dict(prompt=2048, gen=512, slo_tpot=0.050, slo_ttft=2.0))
    return [W[0], lat, moe, W[1], W[2]]


def best(w, hw):
    cfgs, thr, ok, _, _ = SG.throughput_table(w, hw)
    v = np.where(ok[0], thr[0], -np.inf)
    j = int(np.argmax(v))
    return float(v[j]) if np.isfinite(v[j]) else 0.0, cfgs[j], cfgs, thr[0], ok[0]


def main():
    plt = setup()
    base = get("H100-SXM")
    out = {}
    for w in workloads():
        b, cfg, cfgs, thr0, ok0 = best(w, base)
        row = {"baseline_config": cfg, "baseline_throughput": b}
        for k in KNOBS:
            hw = base.scaled(**{k: 2.0})
            t, c, _, thr1, ok1 = best(w, hw)
            j = cfgs.index(cfg)
            fixed = float(thr1[j]) if ok1[j] else float("nan")
            row[k] = dict(retuned_speedup=t / b if b else float("nan"), fixed_speedup=fixed / b if b else float("nan"),
                          new_config=c)
        out[w.name] = row
        print(w.name, cfg, {k: round(row[k]["retuned_speedup"], 3) for k in KNOBS})
    with open(os.path.join(ROOT, "results", "whatif.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    names = list(out)
    M = np.array([[out[n][k]["retuned_speedup"] for k in KNOBS] for n in names])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    im = ax.imshow(M, cmap="Blues", vmin=1.0, vmax=2.0)
    ax.set_xticks(range(len(KNOBS)), [f"2x {k}" for k in KNOBS], rotation=20)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(KNOBS)):
            ax.text(j, i, f"{M[i, j]:.2f}x", ha="center", va="center", fontsize=8.5,
                    color="white" if M[i, j] > 1.6 else "black")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="throughput per device, re-tuned")
    ax.set_title("H100 what-if: double one resource, let software re-tune")
    save(fig, os.path.join(ROOT, "figures", "whatif.png"))

    # Roofline of the presets with Llama 3 70B operating points on H100.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ai = np.logspace(-0.5, 4, 200)
    colors = ["#6c757d", "#2a6f97", "#c1121f", "#e09f3e", "#588157", "#9d4edd"]
    for (name, hw), c in zip(PRESETS.items(), colors):
        ax.plot(ai, np.minimum(hw.flops, ai * hw.hbm_bw) / 1e12, color=c, lw=1.4, label=name)
    m = TRANSFORMERS["llama3-70b"]
    hw = base
    for B in (1, 8, 64, 256):
        r = inference.step(m, hw, batch=B, new_tokens=1, past=2048, tp=8)
        ax.scatter(r.flops / r.hbm_bytes, r.flops / r.time / 1e12, color="#c1121f", zorder=5, s=22)
        ax.annotate(f"decode B={B}", (r.flops / r.hbm_bytes, r.flops / r.time / 1e12), fontsize=7,
                    xytext=(4, -10), textcoords="offset points")
    r = inference.step(m, hw, batch=8, new_tokens=2048, past=0, tp=8)
    ax.scatter(r.flops / r.hbm_bytes, r.flops / r.time / 1e12, color="#2a6f97", marker="s", zorder=5)
    ax.annotate("prefill B=8", (r.flops / r.hbm_bytes, r.flops / r.time / 1e12), fontsize=7,
                xytext=(-50, 6), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("arithmetic intensity (FLOP / HBM byte)")
    ax.set_ylabel("TFLOP/s (dense)")
    ax.set_title("Rooflines, with Llama 3 70B per device on 8x H100 (TP8)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, os.path.join(ROOT, "figures", "roofline.png"))


if __name__ == "__main__":
    main()
