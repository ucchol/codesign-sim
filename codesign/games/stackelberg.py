"""Hardware/software co-design as a Stackelberg game.

Leader   the accelerator architect. Commits to a design d = (TFLOPs, SRAM MB, HBM
         stacks, scale-up GB/s) subject to area (at most two reticle dies) and power.
Followers one per workload (LLM serving, LLM training, DLRM inference). Each sees the
         chip and picks a deployment configuration c (parallelism, batch, precision)
         that maximises its own utility, log throughput per device under its SLO.
Leader payoff  weighted sum over workloads of log(work per dollar of TCO), measured
         relative to an H100 like reference design, so exp(payoff) is the geometric
         mean improvement in work per dollar.

The follower ignores energy cost while the leader pays for it, so the two
objectives are aligned but not identical. Follower behaviour models:

    SSE    exact best response, ties broken in the leader's favour (strong Stackelberg)
    WSE    exact best response, ties broken against the leader (weak Stackelberg)
    QSE    quantal response, P(c) proportional to exp(lam * u_f(c)) over feasible c
    TEAM   the leader picks c as well (first best, an upper bound on any equilibrium)

QSE models a software stack that does not always find the best configuration
(autotuners, heuristics, limited engineering time). lam is in units of 1/log
throughput, so lam = 10 makes a configuration 10 percent slower about e^-1 as
likely to be deployed as the best one.

Two exact solvers are provided. ``solve_exhaustive`` evaluates every design and
configuration with NumPy broadcasting. ``solve_branch_and_bound`` orders designs
by a valid upper bound on the leader payoff (a compute roofline bound with the
cheapest possible TCO) and stops once no remaining design can beat the incumbent.
The tests check that both return the same design.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np

from .. import dlrm as dlrm_mod
from .. import inference, ppa, training
from ..models import DLRMConfig, TransformerConfig

TIE_TOL = 1e-9


# ---------------------------------------------------------------------------------------
# Design space
# ---------------------------------------------------------------------------------------
@dataclass
class DesignSpace:
    tflops: np.ndarray
    sram_mb: np.ndarray
    hbm_stacks: np.ndarray
    link_gbps: np.ndarray

    @classmethod
    def default(cls):
        return cls(np.arange(400.0, 3001.0, 200.0), np.array([16.0, 32, 64, 128, 256, 512]),
                   np.array([2.0, 4, 6, 8]), np.array([225.0, 450, 900, 1800]))

    @classmethod
    def fine(cls):
        return cls(np.arange(300.0, 3001.0, 50.0), np.array([8.0, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]),
                   np.array([2.0, 3, 4, 5, 6, 7, 8]), np.array([150.0, 225, 300, 450, 600, 900, 1200, 1800]))

    def grid(self):
        F, S, H, L = np.meshgrid(self.tflops, self.sram_mb, self.hbm_stacks, self.link_gbps, indexing="ij")
        return F.ravel(), S.ravel(), H.ravel(), L.ravel()

    def __len__(self):
        return len(self.tflops) * len(self.sram_mb) * len(self.hbm_stacks) * len(self.link_gbps)


REFERENCE_DESIGN = dict(tflops=989.4, sram_mb=50.0, hbm_stacks=5.0, link_gbps=450.0)


# ---------------------------------------------------------------------------------------
# Workloads and their follower configuration spaces
# ---------------------------------------------------------------------------------------
@dataclass
class Workload:
    name: str
    kind: str                       # llm_serve | llm_train | dlrm
    model: object
    weight: float = 1.0
    params: dict = field(default_factory=dict)

    def configs(self) -> list[dict]:
        p = self.params
        if self.kind == "llm_serve":
            return [dict(tp=t, batch=b, wq=w) for w in p.get("wq", ("bf16", "fp8"))
                    for t in p.get("tp", (1, 2, 4, 8)) for b in p.get("batch", (1, 2, 4, 8, 16, 32, 64, 128, 256))]
        if self.kind == "llm_train":
            n = p.get("devices", 1024)
            out = []
            for rc in p.get("recompute", ("none", "selective", "full")):
                for t in p.get("tp", (1, 2, 4, 8)):
                    for pp_ in p.get("pp", (1, 2, 4, 8, 16)):
                        for mb in p.get("mbs", (1, 2, 4)):
                            dp = n // (t * pp_)
                            if dp < 1 or p.get("global_batch", 1024) % (dp * mb):
                                continue
                            out.append(dict(tp=t, pp=pp_, dp=dp, mbs=mb, recompute=rc))
            return out
        if self.kind == "dlrm":
            return [dict(batch=b, n_dev=n, emb_dtype=e) for e in p.get("emb_dtype", ("fp16", "int8"))
                    for n in p.get("n_dev", (1, 2, 4, 8))
                    for b in p.get("batch", (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536))]
        raise ValueError(self.kind)

    def min_flops_per_unit(self) -> float:
        """Lower bound on FLOPs executed per unit of work (token or sample) on any device."""
        if self.kind in ("llm_serve", "llm_train"):
            m: TransformerConfig = self.model
            per_layer = m.attn_params + m.active_mlp_params
            fwd = 2.0 * (m.n_layers * per_layer + m.d_model * m.vocab)
            return fwd if self.kind == "llm_serve" else 3.0 * fwd
        return self.model.dense_flops_per_sample()


def default_workloads(weights=(1.0, 1.0, 1.0)) -> list[Workload]:
    from ..models import DLRMS, TRANSFORMERS
    return [
        Workload("llm-serve", "llm_serve", TRANSFORMERS["llama3-70b"], weights[0],
                 dict(prompt=2048, gen=512, slo_tpot=0.050, slo_ttft=2.0)),
        Workload("llm-train", "llm_train", TRANSFORMERS["llama3-70b"], weights[1],
                 dict(devices=1024, seq=8192, global_batch=1024)),
        Workload("dlrm-infer", "dlrm", DLRMS["dlrm-dcnv2"], weights[2], dict(slo_latency=0.005)),
    ]


# ---------------------------------------------------------------------------------------
# Payoff tables
# ---------------------------------------------------------------------------------------
@dataclass
class PayoffTable:
    """Follower and leader payoffs for one workload, shape (n_designs, n_configs)."""
    u_follower: np.ndarray
    u_leader: np.ndarray
    feasible: np.ndarray
    configs: list


def _work_per_dollar(throughput_per_dev, design, flops_rate, hbm_rate, params):
    power = ppa.operating_power(design, flops_rate, hbm_rate, params=params)
    tco = ppa.tco_usd_per_hour(design, power, params=params)
    return throughput_per_dev * 3600.0 / tco


def throughput_table(w: Workload, hw, n_d: int = 1):
    """Throughput per device of every configuration on ``hw`` (fields shaped (n_d, 1)).

    Returns (configs, throughput, feasible, flops_rate, hbm_rate), arrays of shape (n_d, n_configs).
    """
    cfgs = w.configs()
    n_c = len(cfgs)
    thr = np.zeros((n_d, n_c))
    ok = np.zeros((n_d, n_c), dtype=bool)
    fr = np.zeros((n_d, n_c))
    hr = np.zeros((n_d, n_c))
    p = w.params

    def put(idx, t, f, a, b):
        thr[:, idx] = np.broadcast_to(t, (n_d, len(idx)))
        ok[:, idx] = np.broadcast_to(f, (n_d, len(idx))) & (thr[:, idx] > 0)
        fr[:, idx] = np.broadcast_to(a, (n_d, len(idx)))
        hr[:, idx] = np.broadcast_to(b, (n_d, len(idx)))

    if w.kind == "llm_serve":
        for wq in sorted({c["wq"] for c in cfgs}):
            idx = [i for i, c in enumerate(cfgs) if c["wq"] == wq]
            tp = np.array([cfgs[i]["tp"] for i in idx], float)[None, :]
            bt = np.array([cfgs[i]["batch"] for i in idx], float)[None, :]
            r = inference.serve(w.model, hw, batch=bt, prompt=p["prompt"], gen=p["gen"], tp=tp, wq=wq, kvq=wq)
            feas = r["fits"] & (r["tpot_s"] <= p["slo_tpot"]) & (r["ttft_s"] <= p["slo_ttft"])
            put(idx, r["throughput_per_device"], feas, r["flops_rate"], r["hbm_rate"])
    elif w.kind == "llm_train":
        for rc in sorted({c["recompute"] for c in cfgs}):
            idx = [i for i, c in enumerate(cfgs) if c["recompute"] == rc]
            g = lambda k: np.array([cfgs[i][k] for i in idx], float)[None, :]
            r = training.train_step(w.model, hw, seq=p["seq"], global_batch=p["global_batch"],
                                    tp=g("tp"), pp=g("pp"), dp=g("dp"), mbs=g("mbs"), vpp=1, recompute=rc)
            t = r["tokens_per_s_per_device"]
            put(idx, t, r["fits"], r["hw_flops_per_step"] / r["step_time_s"] / r["devices"], 0.0 * t)
    elif w.kind == "dlrm":
        for e in sorted({c["emb_dtype"] for c in cfgs}):
            for n in sorted({c["n_dev"] for c in cfgs}):
                idx = [i for i, c in enumerate(cfgs) if c["emb_dtype"] == e and c["n_dev"] == n]
                bt = np.array([cfgs[i]["batch"] for i in idx], float)[None, :]
                r = dlrm_mod.infer(w.model, hw, batch=bt, n_dev=n, emb_dtype=e)
                feas = r["fits"] & (r["latency_s"] <= p["slo_latency"])
                put(idx, r["throughput_per_device"], feas, r["flops_rate"], r["hbm_rate"])
    else:
        raise ValueError(w.kind)
    return cfgs, thr, ok, fr, hr


def payoff_table(w: Workload, F, S, H, L, params: ppa.PPAParams | None = None) -> PayoffTable:
    """Evaluate every (design, config) pair for one workload with broadcasting."""
    params = params or ppa.PPAParams()
    col = lambda x: np.asarray(x, dtype=float).reshape(-1, 1)
    F, S, H, L = col(F), col(S), col(H), col(L)
    design = ppa.evaluate(F, S, H, L, params=params)
    hw = ppa.to_accelerator(F, S, H, L)
    cfgs, thr, ok, fr, hr = throughput_table(w, hw, F.shape[0])
    wpd = _work_per_dollar(thr, design, fr, hr, params)
    with np.errstate(divide="ignore", invalid="ignore"):
        uf = np.where(ok, np.log(thr), -np.inf)
        ul = np.where(ok, np.log(wpd), -np.inf)
    return PayoffTable(uf, ul, ok, cfgs)


# ---------------------------------------------------------------------------------------
# Follower responses
# ---------------------------------------------------------------------------------------
def follower_value(t: PayoffTable, model="sse", lam=10.0):
    """Leader's payoff from this follower for every design, plus the response policy."""
    uf, ul, ok = t.u_follower, t.u_leader, t.feasible
    any_ok = ok.any(axis=1)
    if model == "team":
        v = np.where(any_ok, np.max(np.where(ok, ul, -np.inf), axis=1), -np.inf)
        return v, None
    best = np.max(np.where(ok, uf, -np.inf), axis=1, keepdims=True)
    if model in ("sse", "wse"):
        ties = ok & (uf >= best - TIE_TOL)
        if model == "sse":
            v = np.max(np.where(ties, ul, -np.inf), axis=1)
        else:
            v = np.min(np.where(ties, ul, np.inf), axis=1)
        v = np.where(any_ok, v, -np.inf)
        return v, ties
    if model == "qse":
        z = np.where(ok, lam * (np.where(ok, uf, 0.0) - np.where(np.isfinite(best), best, 0.0)), -np.inf)
        pz = np.exp(z)
        pz /= np.where(any_ok, pz.sum(axis=1), 1.0)[:, None]
        v = np.where(any_ok, np.sum(pz * np.where(ok, ul, 0.0), axis=1), -np.inf)
        return v, pz
    raise ValueError(model)


def reference_values(workloads, params=None, model="team", lam=10.0) -> np.ndarray:
    """Per workload payoff of the H100 like reference design under the same follower model,
    so the leader objective compares chips at equal software maturity."""
    r = REFERENCE_DESIGN
    vals = []
    for w in workloads:
        t = payoff_table(w, [r["tflops"]], [r["sram_mb"]], [r["hbm_stacks"]], [r["link_gbps"]], params)
        vals.append(follower_value(t, model, lam)[0][0])
    return np.array(vals)


def leader_objective(tables, workloads, ref, model="sse", lam=10.0):
    total = 0.0
    wsum = sum(w.weight for w in workloads)
    for t, w, r in zip(tables, workloads, ref):
        v, _ = follower_value(t, model, lam)
        total = total + w.weight / wsum * (v - r)
    return total


# ---------------------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------------------
@dataclass
class Solution:
    design: dict
    value: float
    index: int
    evaluated: int
    total: int
    seconds: float
    objective: np.ndarray | None = None


def _ppa_feasible(F, S, H, L, params):
    return ppa.evaluate(F, S, H, L, params=params)["feasible"]


def solve_exhaustive(space: DesignSpace, workloads, model="sse", lam=10.0, params=None,
                     chunk=4096) -> Solution:
    params = params or ppa.PPAParams()
    t0 = time.perf_counter()
    F, S, H, L = space.grid()
    ref = reference_values(workloads, params, model, lam)
    obj = np.full(F.shape, -np.inf)
    ok = np.flatnonzero(_ppa_feasible(F, S, H, L, params))
    for a in range(0, len(ok), chunk):
        sl = ok[a:a + chunk]
        tabs = [payoff_table(w, F[sl], S[sl], H[sl], L[sl], params) for w in workloads]
        obj[sl] = leader_objective(tabs, workloads, ref, model, lam)
    i = int(np.argmax(obj))
    return Solution(dict(tflops=F[i], sram_mb=S[i], hbm_stacks=H[i], link_gbps=L[i]), float(obj[i]), i,
                    len(ok), len(F), time.perf_counter() - t0, obj)


def _tco_floor(F, S, H, L, params):
    """Cheapest possible TCO rate of each design: capex plus static power only."""
    design = ppa.evaluate(F, S, H, L, params=params)
    return ppa.tco_usd_per_hour(design, design["power_breakdown"]["static"], params), design["feasible"]


def _max_log_throughput(w: Workload, design_hi: tuple, params) -> float:
    t = payoff_table(w, *[[x] for x in design_hi], params=params)
    v = np.max(np.where(t.feasible, t.u_follower, -np.inf))
    return float(v)


def solve_branch_and_bound(space: DesignSpace, workloads, model="sse", lam=10.0, params=None,
                           leaf=64) -> Solution:
    """Exact best first branch and bound over boxes of the design grid.

    Bound. Achievable throughput is monotone non-decreasing in every resource
    (verified by ``tests/test_stackelberg.py::test_monotone_in_resources``), while
    every follower's realised throughput is at most its best one. So for a box with
    top corner d_hi, the leader payoff of any design d in the box satisfies

        V(d) <= sum_w a_w [ max_c log thr_w(d_hi, c) + log 3600 - min_{d in box} log TCO_floor(d) - ref_w ]

    The throughput term needs one performance evaluation per box. The TCO floor is
    analytic, so it is minimised over every design in the box exactly (capex is not
    monotone in area once a design splits into two dies, so no corner shortcut there).
    """
    import heapq

    params = params or ppa.PPAParams()
    t0 = time.perf_counter()
    axes = [space.tflops, space.sram_mb, space.hbm_stacks, space.link_gbps]
    ref = reference_values(workloads, params, model, lam)
    wsum = sum(w.weight for w in workloads)
    shape = tuple(len(a) for a in axes)
    Fg, Sg, Hg, Lg = np.meshgrid(*axes, indexing="ij")
    tco_floor, feas = _tco_floor(Fg, Sg, Hg, Lg, params)
    log_tco = np.where(feas, np.log(tco_floor), np.inf)
    perf_calls = 0

    def bound(box):
        nonlocal perf_calls
        sl = tuple(slice(lo, hi) for lo, hi in box)
        floor = np.min(log_tco[sl])
        if not np.isfinite(floor):
            return -np.inf
        hi = tuple(axes[k][box[k][1] - 1] for k in range(4))
        perf_calls += 1
        ub = 0.0
        for w, r in zip(workloads, ref):
            ub += w.weight / wsum * (_max_log_throughput(w, hi, params) + np.log(3600.0) - floor - r)
        return ub

    root = tuple((0, n) for n in shape)
    heap = [(-bound(root), 0, root)]
    counter, best_v, best_idx, evaluated = 1, -np.inf, None, 0
    while heap:
        neg_ub, _, box = heapq.heappop(heap)
        if -neg_ub <= best_v:
            break
        size = int(np.prod([hi - lo for lo, hi in box]))
        if size <= leaf:
            sl = tuple(slice(lo, hi) for lo, hi in box)
            F, S, H, L = Fg[sl].ravel(), Sg[sl].ravel(), Hg[sl].ravel(), Lg[sl].ravel()
            ok = feas[sl].ravel()
            if ok.any():
                tabs = [payoff_table(w, F[ok], S[ok], H[ok], L[ok], params) for w in workloads]
                v = leader_objective(tabs, workloads, ref, model, lam)
                evaluated += int(ok.sum())
                j = int(np.argmax(v))
                if v[j] > best_v:
                    best_v = float(v[j])
                    best_idx = (F[ok][j], S[ok][j], H[ok][j], L[ok][j])
            continue
        k = int(np.argmax([hi - lo for lo, hi in box]))
        lo, hi = box[k]
        mid = (lo + hi) // 2
        for part in ((lo, mid), (mid, hi)):
            child = tuple(part if i == k else box[i] for i in range(4))
            ub = bound(child)
            if ub > best_v:
                heapq.heappush(heap, (-ub, counter, child))
                counter += 1
    F, S, H, L = best_idx
    i = int(np.ravel_multi_index(
        tuple(int(np.where(axes[k] == x)[0][0]) for k, x in enumerate((F, S, H, L))), shape))
    sol = Solution(dict(tflops=F, sram_mb=S, hbm_stacks=H, link_gbps=L), best_v, i,
                   evaluated, len(space), time.perf_counter() - t0)
    sol.perf_calls = perf_calls
    return sol


def best_response_detail(workloads, design: dict, model="sse", lam=10.0, params=None):
    """Which configuration each follower picks on a given design (for reporting)."""
    out = {}
    for w in workloads:
        t = payoff_table(w, [design["tflops"]], [design["sram_mb"]], [design["hbm_stacks"]],
                         [design["link_gbps"]], params)
        v, pol = follower_value(t, model, lam)
        if model in ("sse", "wse"):
            j = int(np.argmax(np.where(pol[0], t.u_leader[0], -np.inf)))
            out[w.name] = dict(config=t.configs[j], throughput=float(np.exp(t.u_follower[0, j])))
        elif model == "qse":
            j = int(np.argmax(pol[0]))
            out[w.name] = dict(mode_config=t.configs[j], mode_prob=float(pol[0, j]),
                               entropy=float(-(pol[0][pol[0] > 0] * np.log(pol[0][pol[0] > 0])).sum()))
        else:
            j = int(np.argmax(t.u_leader[0]))
            out[w.name] = dict(config=t.configs[j], throughput=float(np.exp(t.u_follower[0, j])))
    return out
