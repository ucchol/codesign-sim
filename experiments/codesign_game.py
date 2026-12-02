"""Co-design game experiments.

1. Solve the leader problem under TEAM, SSE, WSE and QSE for a range of follower
   rationality lam, with both exact solvers, and record solver cost.
2. Robustness. Evaluate the design that is optimal for perfectly tuned software
   (SSE) when the deployed software is boundedly rational (QSE at lam), and compare
   it with the design that anticipates that behaviour.
3. Workload mix. Sweep the weight on LLM serving, LLM training and DLRM.

Writes results/codesign.json and figures/codesign_*.png.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from codesign import ppa                       # noqa: E402
from codesign.games import stackelberg as SG    # noqa: E402

from plotstyle import save, setup              # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LAMS = [1, 2, 3, 5, 10, 20, 50, 100]


def fmt(d):
    return {k: float(v) for k, v in d.items()}


def main():
    plt = setup()
    space = SG.DesignSpace.fine()
    W = SG.default_workloads()
    out = {"space_size": len(space), "solvers": [], "lam": LAMS}

    # 1. solve every follower model with both solvers
    sols = {}
    for model, lam in [("team", 0), ("sse", 0), ("wse", 0)] + [("qse", l) for l in LAMS]:
        e = SG.solve_exhaustive(space, W, model, lam)
        b = SG.solve_branch_and_bound(space, W, model, lam)
        assert b.design == e.design, (model, lam)
        sols[(model, lam)] = e
        out["solvers"].append(dict(model=model, lam=lam, design=fmt(e.design), value=e.value,
                                   gain=float(np.exp(e.value)),
                                   exhaustive_evals=e.evaluated, exhaustive_s=e.seconds,
                                   bnb_evals=b.evaluated, bnb_bounds=b.perf_calls, bnb_s=b.seconds))
        print(model, lam, fmt(e.design), round(np.exp(e.value), 3), e.evaluated, b.evaluated)

    # 2. robustness of the SSE design when software is boundedly rational
    F, S, H, L = space.grid()
    i_sse = sols[("sse", 0)].index
    rob = []
    for lam in LAMS:
        obj = sols[("qse", lam)].objective
        rob.append(dict(lam=lam, qse_opt=float(obj.max()), sse_design_under_qse=float(obj[i_sse]),
                        regret_pct=float(100 * (np.exp(obj.max() - obj[i_sse]) - 1))))
    out["robustness"] = rob
    out["sse_detail"] = SG.best_response_detail(W, sols[("sse", 0)].design, "sse")
    out["reference_detail"] = SG.best_response_detail(W, SG.REFERENCE_DESIGN, "sse")

    # 3. workload mix sweep (SSE) on the default space
    mixes = []
    for a in np.linspace(0, 1, 11):
        for b in np.linspace(0, 1 - a, int(round((1 - a) * 10)) + 1):
            c = 1 - a - b
            Wm = SG.default_workloads((a + 1e-9, b + 1e-9, c + 1e-9))
            s = SG.solve_exhaustive(SG.DesignSpace.default(), Wm, "sse")
            mixes.append(dict(serve=a, train=b, dlrm=c, design=fmt(s.design), gain=float(np.exp(s.value))))
    out["mix"] = mixes

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "codesign.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)

    # ---------------- figures ----------------
    # (a) optimal design versus follower rationality
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.0))
    keys = [("tflops", "Peak TFLOP/s"), ("sram_mb", "SRAM (MB)"), ("hbm_stacks", "HBM stacks"),
            ("link_gbps", "Scale-up GB/s")]
    for ax, (k, lab) in zip(axs, keys):
        ys = [sols[("qse", l)].design[k] for l in LAMS]
        ax.plot(LAMS, ys, "o-", color="#2a6f97", label="QSE optimum")
        ax.axhline(sols[("sse", 0)].design[k], color="#c1121f", ls="--", label="SSE optimum")
        ax.set_xscale("log")
        ax.set_xlabel("follower rationality λ")
        ax.set_title(lab)
    axs[0].legend(frameon=False, fontsize=8)
    save(fig, os.path.join(ROOT, "figures", "codesign_design_vs_lambda.png"))

    # (b) regret of designing for perfect software
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(LAMS, [r["regret_pct"] for r in rob], "o-", color="#c1121f")
    ax.set_xscale("log")
    ax.set_xlabel("follower rationality λ")
    ax.set_ylabel("work per $ lost by the SSE design (%)")
    ax.set_title("Cost of assuming perfectly tuned software")
    save(fig, os.path.join(ROOT, "figures", "codesign_regret.png"))

    # (c) solver cost
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    lab = [f"{r['model'].upper()}" + (f" λ={r['lam']}" if r["model"] == "qse" else "") for r in out["solvers"]]
    x = np.arange(len(lab))
    ax.bar(x - 0.2, [r["exhaustive_evals"] for r in out["solvers"]], 0.4, label="exhaustive", color="#adb5bd")
    ax.bar(x + 0.2, [r["bnb_evals"] for r in out["solvers"]], 0.4, label="branch and bound", color="#2a6f97")
    ax.set_xticks(x, lab, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("designs evaluated exactly")
    ax.legend(frameon=False)
    ax.set_title(f"Exact solvers on {len(space):,} designs")
    save(fig, os.path.join(ROOT, "figures", "codesign_solver_cost.png"))

    # (d) workload mix: ternary-like scatter coloured by optimal design
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = np.array([m["serve"] + 0.5 * m["train"] for m in mixes])
    ys = np.array([m["train"] * np.sqrt(3) / 2 for m in mixes])
    for ax, k, lab in [(axs[0], "hbm_stacks", "HBM stacks"), (axs[1], "tflops", "Peak TFLOP/s")]:
        sc = ax.scatter(xs, ys, c=[m["design"][k] for m in mixes], s=140, cmap="viridis", edgecolor="k", lw=0.3)
        ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], color="k", lw=0.8)
        ax.text(-0.04, -0.06, "DLRM", ha="center", fontsize=9)
        ax.text(1.04, -0.06, "LLM serve", ha="center", fontsize=9)
        ax.text(0.5, np.sqrt(3) / 2 + 0.04, "LLM train", ha="center", fontsize=9)
        ax.set_axis_off()
        ax.set_aspect("equal")
        fig.colorbar(sc, ax=ax, shrink=0.8, label=lab)
    fig.suptitle("Optimal chip as the workload mix changes (SSE)")
    save(fig, os.path.join(ROOT, "figures", "codesign_mix.png"))


if __name__ == "__main__":
    main()
