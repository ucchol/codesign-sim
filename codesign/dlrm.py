"""DLRM inference model with table wise sharding and on chip caching of hot rows.

Per batch of ``batch`` samples on ``n_dev`` devices (tables sharded table wise,
dense layers data parallel):

    embedding   max over devices of sum over its tables of gather bytes / bandwidth
    all-to-all  pooled embeddings return to the batch owners
    dense       bottom MLP, DCNv2 cross layers and top MLP on batch / n_dev samples

Gathers are random row reads, modelled at ``random_eff`` of peak HBM bandwidth.
Hot rows are cached in SRAM. With Zipf(alpha) popularity over N rows, caching the
top C rows serves a fraction (C^(1-a) - 1) / (N^(1-a) - 1) of lookups.
"""
from __future__ import annotations

import numpy as np

from . import comm
from .hardware import DTYPE_BYTES
from .models import DLRMConfig


def _f(x):
    return np.asarray(x, dtype=float)


def zipf_hit_rate(cached_rows, total_rows, alpha):
    C = np.clip(_f(cached_rows), 1.0, None)
    N = np.maximum(_f(total_rows), 1.0)
    C = np.minimum(C, N)
    if abs(alpha - 1.0) < 1e-9:
        return np.log(C) / np.where(N > 1, np.log(N), 1.0)
    num = C ** (1 - alpha) - 1.0
    den = N ** (1 - alpha) - 1.0
    return np.where(N > 1, num / np.where(den == 0, 1.0, den), 1.0)


def lpt_assignment(weights: np.ndarray, n_bins: int) -> np.ndarray:
    """Longest processing time first: Graham's 4/3 - 1/(3m) approximation for makespan."""
    order = np.argsort(-weights, kind="stable")
    loads = np.zeros(n_bins)
    assign = np.zeros(len(weights), dtype=int)
    for i in order:
        j = int(np.argmin(loads))
        assign[i] = j
        loads[j] += weights[i]
    return assign


def table_costs(cfg: DLRMConfig, batch=1.0, emb_bytes=2.0):
    """Bytes gathered per batch from each table (before caching)."""
    return _f(batch) * cfg.pool * cfg.emb_dim * emb_bytes


def infer(cfg: DLRMConfig, hw, *, batch, n_dev=1, emb_dtype="fp16", random_eff=0.55,
          assignment=None, mem_headroom=0.9) -> dict:
    eb = DTYPE_BYTES[emb_dtype]
    n = int(n_dev)
    B = _f(batch)
    if assignment is None:
        assignment = lpt_assignment(cfg.pool * cfg.emb_dim, n)
    # SRAM caching: each device splits half its SRAM across its tables in proportion to traffic.
    traffic = cfg.pool * cfg.emb_dim
    cache_bytes = 0.5 * hw.sram_bytes
    t_emb = 0.0
    table_mem = np.zeros(n)
    dev_times = []
    for j in range(n):
        mask = assignment == j
        if not mask.any():
            dev_times.append(0.0 * B)
            continue
        share = traffic[mask] / traffic[mask].sum()
        rows_cached = np.expand_dims(cache_bytes, -1) * share / (cfg.emb_dim * eb)
        hit = zipf_hit_rate(rows_cached, cfg.rows[mask], cfg.zipf_alpha)
        gathered = np.expand_dims(B, -1) * cfg.pool[mask] * cfg.emb_dim * eb
        hbm_t = (gathered * (1 - hit)).sum(-1) / (hw.hbm_bw * random_eff)
        sram_t = (gathered * hit).sum(-1) / hw.sram_bw
        dev_times.append(np.maximum(hbm_t, sram_t) + mask.sum() * np.asarray(hw.kernel_us, float) * 1e-6 / 8)
        table_mem[j] = (cfg.rows[mask] * cfg.emb_dim * eb).sum()
    t_emb = np.max(np.stack(np.broadcast_arrays(*dev_times)), axis=0)
    # All-to-all of pooled vectors (fp16), each device sends its tables' outputs for the batch.
    max_tables = max(int((assignment == j).sum()) for j in range(n))
    bw, alpha = comm.group_link(hw, n, 1)
    t_a2a = comm.alltoall_time(B * max_tables * cfg.emb_dim * 2.0, n, bw, alpha)
    # Dense part, data parallel.
    flops = cfg.dense_flops_per_sample() * B / n
    dense_w = cfg.dense_params() * 2.0
    t_dense_c = flops / (hw.flops * np.asarray(hw.gemm_eff, float))
    t_dense_m = (dense_w + B / n * cfg.interaction_dim * 2.0 * 6) / (hw.hbm_bw * np.asarray(hw.mem_eff, float))
    t_dense = np.maximum(t_dense_c, t_dense_m) + 12 * np.asarray(hw.kernel_us, float) * 1e-6
    latency = t_emb + t_a2a + t_dense
    mem = table_mem.max() + dense_w + B / n * cfg.interaction_dim * 2.0 * 8
    fits = mem <= mem_headroom * hw.hbm_bytes
    gathered_total = (B * cfg.pool.sum() * cfg.emb_dim * eb)
    return {
        "latency_s": latency,
        "throughput_samples_s": B / latency,
        "throughput_per_device": B / latency / n,
        "fits": fits,
        "memory_bytes": mem,
        "breakdown": {"embedding": t_emb, "alltoall": t_a2a, "dense": t_dense},
        "flops_rate": cfg.dense_flops_per_sample() * B / latency / n,
        "hbm_rate": gathered_total / latency / n,
        "devices": float(n),
    }
