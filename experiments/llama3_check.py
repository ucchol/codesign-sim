"""Out of sample check against the Llama 3 405B pre-training configurations.

Meta reports BF16 MFU of 43% (8,192 H100s, TP8 PP16 DP64, 32 sequences per DP
group) and 41% (16,384 H100s, TP8 PP16 DP128, 16 sequences per DP group), both at
sequence length 8,192 (The Llama 3 Herd of Models, Table 4). The model is not
fitted to these numbers. The pipeline interleaving depth and recompute policy are
not fully specified in the table, so the prediction is reported over a range.

Writes results/llama3_check.json and figures/llama3_check.png.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codesign import training                   # noqa: E402
from codesign.hardware import get               # noqa: E402
from codesign.models import TRANSFORMERS        # noqa: E402

from plotstyle import save, setup               # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ROWS = [dict(gpus=8192, tp=8, pp=16, dp=64, per_dp=32, reported=0.43),
        dict(gpus=16384, tp=8, pp=16, dp=128, per_dp=16, reported=0.41)]


def main():
    plt = setup()
    m = TRANSFORMERS["llama3.1-405b"]
    hw = get("H100-SXM")
    out = []
    for r in ROWS:
        for v in (1, 2, 4, 8):
            for rc in ("none", "selective", "full"):
                s = training.train_step(m, hw, seq=8192, global_batch=r["dp"] * r["per_dp"], tp=r["tp"],
                                        pp=r["pp"], dp=r["dp"], mbs=1, vpp=v, recompute=rc)
                out.append(dict(r, vpp=v, recompute=rc, mfu=float(s["mfu"]), fits=bool(s["fits"]),
                                memory_gb=float(s["memory_bytes"]) / 1e9,
                                breakdown={k: float(x) for k, x in s["breakdown"].items()}))
    with open(os.path.join(ROOT, "results", "llama3_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for o in out:
        print(o["gpus"], o["vpp"], o["recompute"], round(o["mfu"], 3), o["fits"], round(o["memory_gb"], 1))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, r in zip(axs, ROWS):
        for rc, c in [("none", "#adb5bd"), ("selective", "#2a6f97"), ("full", "#495057")]:
            pts = [o for o in out if o["gpus"] == r["gpus"] and o["recompute"] == rc]
            fits = all(o["fits"] for o in pts)
            ax.plot([o["vpp"] for o in pts], [100 * o["mfu"] for o in pts], "o-", color=c,
                    label=f"model, recompute={rc}" + ("" if fits else " (exceeds 80 GB)"),
                    markerfacecolor=c if fits else "white")
        ax.axhline(100 * r["reported"], color="#c1121f", ls="--", label="reported (Llama 3, Table 4)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("interleaved stages per device (v)")
        ax.set_title(f"{r['gpus']:,} H100, TP{r['tp']} PP{r['pp']} DP{r['dp']}")
    axs[0].set_ylabel("BF16 MFU (%)")
    axs[0].legend(frameon=False, fontsize=7.5)
    save(fig, os.path.join(ROOT, "figures", "llama3_check.png"))


if __name__ == "__main__":
    main()
