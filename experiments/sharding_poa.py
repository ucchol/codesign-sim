"""Embedding sharding: selfish placement versus planned placement.

Instances use DLRM style table costs whose pooling factors follow a power law, as
reported for production tables (DreamShard, Zha et al. 2022). For each instance:

* OPT     exact minimum makespan (MILP)
* LPT     greedy longest first, the usual planner heuristic
* NE      equilibria reached by best response dynamics from random placements
          (what independent, decentralised placement converges to)

The ratios are compared with the theoretical bounds 4/3 - 1/(3m) and 2 - 2/(m+1).
Writes results/sharding.json and figures/sharding.png.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codesign import dlrm                       # noqa: E402
from codesign.games import sharding as G         # noqa: E402
from codesign.hardware import get                # noqa: E402
from codesign.models import DLRMS                # noqa: E402

from plotstyle import save, setup               # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def instance(rng, n):
    pool = np.clip(rng.pareto(1.1, n) + 1, 1, 200)        # power law pooling factors
    dim = rng.choice([64, 128, 256], n, p=[0.3, 0.5, 0.2])
    return pool * dim * 2.0 * 4096                        # bytes per batch of 4096


def main():
    plt = setup()
    rng = np.random.default_rng(11)
    rows = []
    for m in (2, 4, 8):
        for _ in range(60):
            n = int(rng.integers(2 * m, 6 * m))
            w = instance(rng, n)
            opt, _ = G.optimal_milp(w, m, time_limit=20)
            lpt = G.makespan(w, G.lpt(w, m), m)
            ne = [G.makespan(w, G.best_response_dynamics(w, m, rng=rng)[0], m) for _ in range(20)]
            rows.append(dict(m=m, n=n, lpt=lpt / opt, ne_worst=max(ne) / opt, ne_mean=float(np.mean(ne)) / opt,
                             lb=max(w.max(), w.sum() / m) / opt))
    summary = {}
    for m in (2, 4, 8):
        r = [x for x in rows if x["m"] == m]
        summary[m] = dict(lpt_max=max(x["lpt"] for x in r), lpt_bound=G.lpt_bound(m),
                          ne_worst_max=max(x["ne_worst"] for x in r), ne_mean=float(np.mean([x["ne_mean"] for x in r])),
                          poa_bound=G.poa_bound(m),
                          share_lpt_optimal=float(np.mean([abs(x["lpt"] - 1) < 1e-9 for x in r])))
    # The real DLRM tables on 2 to 8 H100s: embedding stage latency under each placement.
    c = DLRMS["dlrm-dcnv2"]
    hw = get("H100-SXM")
    w = dlrm.table_costs(c, batch=65536, emb_bytes=2.0) / (hw.hbm_bw * 0.55)
    real = {}
    for m in (2, 4, 8):
        opt, _ = G.optimal_milp(w, m)
        real[m] = dict(opt_ms=opt * 1e3, lpt_ms=G.makespan(w, G.lpt(w, m), m) * 1e3,
                       ne_worst_ms=max(G.makespan(w, G.best_response_dynamics(w, m, rng=rng)[0], m)
                                       for _ in range(50)) * 1e3,
                       lower_bound_ms=max(w.max(), w.sum() / m) * 1e3)
    with open(os.path.join(ROOT, "results", "sharding.json"), "w") as fh:
        json.dump(dict(summary=summary, dlrm_tables=real, instances=rows), fh, indent=1)
    print(json.dumps(summary, indent=1))
    print(json.dumps(real, indent=1))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    ax = axs[0]
    for k, (m, col) in enumerate(zip((2, 4, 8), ("#2a6f97", "#e09f3e", "#c1121f"))):
        r = [x for x in rows if x["m"] == m]
        jit = rng.uniform(-0.12, 0.12, len(r))
        ax.scatter(k * 2 + jit, [x["lpt"] for x in r], s=9, color=col, alpha=0.6)
        ax.scatter(k * 2 + 1 + jit, [x["ne_worst"] for x in r], s=9, color=col, alpha=0.6, marker="^")
        ax.hlines(G.lpt_bound(m), k * 2 - 0.35, k * 2 + 0.35, color="k", lw=1.2)
        ax.hlines(G.poa_bound(m), k * 2 + 0.65, k * 2 + 1.35, color="k", lw=1.2, ls="--")
    ax.set_xticks(range(6), ["LPT\nm=2", "NE\nm=2", "LPT\nm=4", "NE\nm=4", "LPT\nm=8", "NE\nm=8"])
    ax.set_ylabel("makespan / optimum")
    ax.set_title("Observed ratios vs theoretical bounds (lines)")
    ax = axs[1]
    ms = [2, 4, 8]
    x = np.arange(3)
    for off, key, lab, col in [(-0.27, "opt_ms", "optimal (MILP)", "#2a6f97"), (0, "lpt_ms", "LPT", "#adb5bd"),
                               (0.27, "ne_worst_ms", "worst selfish NE", "#c1121f")]:
        ax.bar(x + off, [real[m][key] for m in ms], 0.27, label=lab, color=col)
    ax.set_xticks(x, [f"{m} x H100" for m in ms])
    ax.set_ylabel("embedding stage latency (ms)")
    ax.set_title("DLRM tables, batch 65,536")
    ax.legend(frameon=False)
    save(fig, os.path.join(ROOT, "figures", "sharding.png"))


if __name__ == "__main__":
    main()
