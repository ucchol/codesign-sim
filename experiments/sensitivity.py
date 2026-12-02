"""Uncertainty quantification for the co-design conclusions.

Every PPA coefficient with a prior (ppa.PRIORS) is drawn log uniformly between its
bounds, the model is recalibrated to the H100 reference, and the leader problem
is solved again. A conclusion is reported as robust only if it holds in most draws.

Writes results/sensitivity.json and figures/sensitivity.png.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codesign import ppa                       # noqa: E402
from codesign.games import stackelberg as SG    # noqa: E402

from plotstyle import save, setup              # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
N = 120


def main():
    plt = setup()
    rng = np.random.default_rng(2026)
    space = SG.DesignSpace.default()
    W = SG.default_workloads()
    nominal = SG.solve_exhaustive(space, W, "sse")
    rows = []
    for k in range(N):
        P = ppa.PPAParams.sample(rng)
        s = SG.solve_exhaustive(space, W, "sse", params=P)
        q = SG.solve_exhaustive(space, W, "qse", 2.0, params=P)
        regret = float(np.exp(q.objective.max() - q.objective[s.index]) - 1)
        rows.append(dict(sample=k, params=P.values, design={a: float(b) for a, b in s.design.items()},
                         gain=float(np.exp(s.value)), qse_design={a: float(b) for a, b in q.design.items()},
                         qse_regret=regret))
    designs = Counter(tuple(r["design"].values()) for r in rows)
    summary = {
        "n": N,
        "n_priors": len(ppa.PRIORS),
        "nominal_design": {a: float(b) for a, b in nominal.design.items()},
        "nominal_gain": float(np.exp(nominal.value)),
        "most_common_designs": [dict(design=dict(zip(["tflops", "sram_mb", "hbm_stacks", "link_gbps"], d)),
                                     share=c / N) for d, c in designs.most_common(5)],
        "share_beats_reference": float(np.mean([r["gain"] > 1 for r in rows])),
        "gain_p10_p50_p90": [float(np.percentile([r["gain"] for r in rows], p)) for p in (10, 50, 90)],
        "share_max_hbm": float(np.mean([r["design"]["hbm_stacks"] == space.hbm_stacks.max() for r in rows])),
        "share_qse_design_differs": float(np.mean([r["qse_design"] != r["design"] for r in rows])),
        "qse_regret_p50_p90": [float(np.percentile([r["qse_regret"] for r in rows], p)) for p in (50, 90)],
        "tflops_p10_p50_p90": [float(np.percentile([r["design"]["tflops"] for r in rows], p)) for p in (10, 50, 90)],
        "samples": rows,
    }
    with open(os.path.join(ROOT, "results", "sensitivity.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print({k: v for k, v in summary.items() if k != "samples"})

    fig, axs = plt.subplots(1, 4, figsize=(13, 2.9))
    for ax, k, lab in zip(axs, ["tflops", "sram_mb", "hbm_stacks", "link_gbps"],
                          ["Peak TFLOP/s", "SRAM (MB)", "HBM stacks", "Scale-up GB/s"]):
        vals = [r["design"][k] for r in rows]
        u, c = np.unique(vals, return_counts=True)
        ax.bar([str(int(x)) for x in u], c / N, color="#2a6f97")
        ax.axvline(list(map(str, map(int, u))).index(str(int(nominal.design[k]))), color="#c1121f", ls="--")
        ax.set_title(lab)
        ax.set_ylabel("share of prior draws" if k == "tflops" else "")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(f"SSE optimal design across {N} draws of the PPA priors (dashed: nominal)", y=1.04)
    save(fig, os.path.join(ROOT, "figures", "sensitivity.png"))


if __name__ == "__main__":
    main()
