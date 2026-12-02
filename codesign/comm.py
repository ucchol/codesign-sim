"""Collective communication cost model (alpha beta) and a reference simulator.

Closed forms (p ranks, n bytes, per direction link bandwidth B, per step latency a)

    ring all-reduce     2 (p-1)/p * n/B + 2 (p-1) a
    all-gather          (p-1)/p * n/B + (p-1) a       (n = full gathered size)
    reduce-scatter      (p-1)/p * n/B + (p-1) a       (n = full input size)
    all-to-all          (p-1)/p * n/B + (p-1) a       (n = bytes each rank sends in total)
    point to point      n/B + a

``simulate_ring_allreduce`` executes the ring algorithm on real arrays, step by
step, and returns the reduced data together with the time and the bytes that
crossed each link. The test suite checks that the closed form equals the
simulated time exactly and that the simulated data equals the true sum.
"""
from __future__ import annotations

import numpy as np


def _p(p):
    return np.maximum(np.asarray(p, dtype=float), 1.0)


def allreduce_time(n_bytes, p, bw, alpha):
    p = _p(p)
    return np.where(p > 1, 2 * (p - 1) / p * n_bytes / bw + 2 * (p - 1) * alpha, 0.0)


def allgather_time(n_bytes, p, bw, alpha):
    p = _p(p)
    return np.where(p > 1, (p - 1) / p * n_bytes / bw + (p - 1) * alpha, 0.0)


reducescatter_time = allgather_time


def alltoall_time(n_bytes, p, bw, alpha):
    p = _p(p)
    return np.where(p > 1, (p - 1) / p * n_bytes / bw + (p - 1) * alpha, 0.0)


def p2p_time(n_bytes, bw, alpha, active=True):
    return np.where(active, n_bytes / bw + alpha, 0.0)


def group_link(hw, group_size, stride=1):
    """Bandwidth and latency seen by a communication group.

    Ranks are laid out with the given stride (tensor parallel is innermost with
    stride 1). A group whose span ``stride * group_size`` fits inside one
    scale-up domain uses the scale-up fabric, otherwise the scale-out network is
    the bottleneck.
    """
    span = np.asarray(group_size, dtype=float) * np.asarray(stride, dtype=float)
    inside = span <= np.asarray(hw.scaleup_domain, dtype=float)
    bw = np.where(inside, np.asarray(hw.scaleup_gbps, float), np.asarray(hw.scaleout_gbps, float)) * 1e9
    alpha = np.where(inside, np.asarray(hw.link_us, float), np.asarray(hw.scaleout_us, float)) * 1e-6
    return bw, alpha


# ---------------------------------------------------------------------------------------
# Reference simulator
# ---------------------------------------------------------------------------------------
def simulate_ring_allreduce(data: np.ndarray, bw: float, alpha: float):
    """Run ring reduce-scatter followed by ring all-gather.

    ``data`` has shape (p, n_elems). Each step, every rank sends one chunk to its
    right neighbour concurrently, so a step costs alpha + chunk_bytes / bw.

    Returns (result, elapsed_seconds, bytes_sent_per_link).
    """
    p, n = data.shape
    if p == 1:
        return data.copy(), 0.0, 0
    chunks = np.array_split(np.arange(n), p)
    buf = data.astype(np.float64).copy()
    elapsed = 0.0
    sent = 0
    itemsize = data.dtype.itemsize
    # reduce-scatter: after p-1 steps rank r owns the full sum of chunk (r+1) % p
    for step in range(p - 1):
        msgs = []
        for r in range(p):
            c = (r - step) % p
            msgs.append((r, (r + 1) % p, c, buf[r, chunks[c]].copy()))
        step_bytes = max(len(chunks[c]) for _, _, c, _ in msgs) * itemsize
        for src, dst, c, payload in msgs:
            buf[dst, chunks[c]] += payload
        elapsed += alpha + step_bytes / bw
        sent += step_bytes
    # all-gather: circulate the reduced chunks
    for step in range(p - 1):
        msgs = []
        for r in range(p):
            c = (r + 1 - step) % p
            msgs.append((r, (r + 1) % p, c, buf[r, chunks[c]].copy()))
        step_bytes = max(len(chunks[c]) for _, _, c, _ in msgs) * itemsize
        for src, dst, c, payload in msgs:
            buf[dst, chunks[c]] = payload
        elapsed += alpha + step_bytes / bw
        sent += step_bytes
    return buf, elapsed, sent
