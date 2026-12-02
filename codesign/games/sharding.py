"""Embedding table sharding as a weighted load balancing game.

Players are embedding tables, strategies are devices, and a table's cost is the
load of the device it sits on (total lookup time of the tables there). The
system cost is the makespan, which sets the embedding stage latency of a DLRM
batch. This is the classic game of Koutsoupias and Papadimitriou (1999) on
identical machines.

Facts used and checked numerically in ``tests/test_sharding.py``

* Phi = sum_j L_j^2 strictly decreases with every improving move, so best response
  dynamics reach a pure Nash equilibrium.
* Pure price of anarchy on m identical machines is 2 - 2/(m+1)
  (Finn and Horowitz 1979, Schuurman and Vredeveld 2007), tight for m = 2 at {2,2,1,1}.
* LPT (sort descending, place on least loaded) is within 4/3 - 1/(3m) of optimal
  (Graham 1969), tight on Graham's 2m+1 job instance.

Two exact solvers are included and cross checked: a MILP (scipy HiGHS) that also
handles per device memory capacity, and a depth first branch and bound.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def loads(w: np.ndarray, assign: np.ndarray, m: int) -> np.ndarray:
    return np.bincount(assign, weights=w, minlength=m)


def makespan(w, assign, m) -> float:
    return float(loads(np.asarray(w, float), np.asarray(assign), m).max())


def potential(w, assign, m) -> float:
    L = loads(np.asarray(w, float), np.asarray(assign), m)
    return float((L ** 2).sum())


def is_nash(w, assign, m, tol=1e-12) -> bool:
    w = np.asarray(w, float)
    L = loads(w, assign, m)
    for i, j in enumerate(assign):
        others = L + w[i]
        others[j] = L[j]
        if others.min() < L[j] - tol:
            return False
    return True


def best_response_dynamics(w, m, assign=None, rng=None, max_rounds=10_000):
    """Sequential best responses. Returns (assignment, moves, potential trace)."""
    w = np.asarray(w, float)
    rng = np.random.default_rng(rng)
    a = rng.integers(0, m, len(w)) if assign is None else np.array(assign, copy=True)
    L = loads(w, a, m)
    trace = [float((L ** 2).sum())]
    moves = 0
    for _ in range(max_rounds):
        moved = False
        for i in rng.permutation(len(w)):
            j = a[i]
            cand = L + w[i]
            cand[j] = L[j]
            k = int(np.argmin(cand))
            if cand[k] < L[j] - 1e-12:
                L[j] -= w[i]
                L[k] += w[i]
                a[i] = k
                moves += 1
                moved = True
                trace.append(float((L ** 2).sum()))
        if not moved:
            return a, moves, trace
    raise RuntimeError("best response dynamics did not converge")


def lpt(w, m) -> np.ndarray:
    w = np.asarray(w, float)
    a = np.zeros(len(w), dtype=int)
    L = np.zeros(m)
    for i in np.argsort(-w, kind="stable"):
        j = int(np.argmin(L))
        a[i] = j
        L[j] += w[i]
    return a


def optimal_milp(w, m, mem=None, cap=None, time_limit=60.0):
    """Minimum makespan, optionally with per device memory capacity. Returns (value, assignment)."""
    w = np.asarray(w, float)
    n = len(w)
    nv = n * m + 1                     # x_ij then T
    c = np.zeros(nv)
    c[-1] = 1.0
    rows, lo, hi = [], [], []
    for i in range(n):                 # each table on exactly one device
        r = np.zeros(nv)
        r[i * m:(i + 1) * m] = 1.0
        rows.append(r); lo.append(1.0); hi.append(1.0)
    for j in range(m):                 # load_j - T <= 0
        r = np.zeros(nv)
        r[j:n * m:m] = w
        r[-1] = -1.0
        rows.append(r); lo.append(-np.inf); hi.append(0.0)
    if mem is not None:
        mem = np.asarray(mem, float)
        for j in range(m):
            r = np.zeros(nv)
            r[j:n * m:m] = mem
            rows.append(r); lo.append(-np.inf); hi.append(float(cap))
    # symmetry breaking: the largest table goes to device 0
    big = int(np.argmax(w))
    r = np.zeros(nv)
    r[big * m] = 1.0
    if mem is None:
        rows.append(r); lo.append(1.0); hi.append(1.0)
    integrality = np.ones(nv)
    integrality[-1] = 0
    ub = np.ones(nv)
    ub[-1] = np.inf
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=integrality,
               bounds=Bounds(np.zeros(nv), ub), options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(res.message)
    x = res.x[:-1].reshape(n, m)
    a = x.argmax(axis=1)
    return makespan(w, a, m), a


def optimal_bnb(w, m):
    """Depth first branch and bound with symmetry breaking (independent of the MILP)."""
    w = np.asarray(w, float)
    order = np.argsort(-w, kind="stable")
    ws = w[order]
    best_a = lpt(w, m)
    best = makespan(w, best_a, m)
    lb_global = max(ws[0], ws.sum() / m)
    L = np.zeros(m)
    cur = np.zeros(len(w), dtype=int)
    suffix = np.concatenate([np.cumsum(ws[::-1])[::-1], [0.0]])

    def dfs(k):
        nonlocal best, best_a
        if best <= lb_global + 1e-12:
            return
        if k == len(ws):
            ms = L.max()
            if ms < best - 1e-12:
                best = ms
                a = np.empty(len(w), dtype=int)
                a[order] = cur
                best_a = a
            return
        if max(L.max(), (L.sum() + suffix[k]) / m) >= best - 1e-12:
            return
        seen = set()
        for j in np.argsort(L, kind="stable"):
            if L[j] in seen:            # devices with equal load are interchangeable
                continue
            seen.add(L[j])
            if L[j] + ws[k] >= best - 1e-12:
                continue
            L[j] += ws[k]
            cur[k] = j
            dfs(k + 1)
            L[j] -= ws[k]

    dfs(0)
    return best, best_a


def worst_and_best_nash(w, m):
    """Enumerate every assignment (small instances) and return the worst and best equilibrium makespans."""
    w = np.asarray(w, float)
    worst, best = -np.inf, np.inf
    for a in itertools.product(range(m), repeat=len(w)):
        a = np.array(a)
        if a[0] != 0:                    # device symmetry
            continue
        if is_nash(w, a, m):
            ms = makespan(w, a, m)
            worst, best = max(worst, ms), min(best, ms)
    return worst, best


def poa_bound(m: int) -> float:
    return 2.0 - 2.0 / (m + 1)


def lpt_bound(m: int) -> float:
    return 4.0 / 3.0 - 1.0 / (3.0 * m)


def graham_tight_instance(m: int) -> np.ndarray:
    """2m+1 jobs: 2m-1, 2m-1, 2m-2, 2m-2, ..., m+1, m+1, m, m, m. LPT/OPT = 4/3 - 1/(3m)."""
    jobs = []
    for v in range(2 * m - 1, m, -1):
        jobs += [v, v]
    jobs += [m, m, m]
    return np.array(jobs, dtype=float)
